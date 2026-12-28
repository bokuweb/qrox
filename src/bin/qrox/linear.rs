//! Recurrent block from the post-PLE residual to the post-FFN residual.
use super::{
    gdn,
    gguf::{Index, Matrix},
    moe,
    shared::quant,
};
use qrox::q8::{matvec, matvec6};
use std::{
    io::{self, Read, Seek},
    time::Instant,
};

pub type Residual = [[f32; 2048]; 4];
struct Mix {
    norm: Vec<f32>,
    down: Matrix,
    up: Matrix,
}
struct Branch {
    input: [f32; 2048],
    inject: [f32; 4],
}
fn sigmoid(x: f32) -> f32 {
    (1. + (-x).exp()).recip()
}

pub(super) fn multiply<const N: usize>(matrix: &Matrix, x: &[f32]) -> Vec<[f32; N]> {
    assert!(N == 1 || N == 6);
    assert_eq!(x.len(), N * matrix.width);
    let blocks = x.as_chunks::<32>().0.iter().map(quant).collect::<Vec<_>>();
    let mut out = vec![[0.; N]; matrix.rows];
    if N == 6 {
        assert!(matvec6(
            &matrix.blocks,
            &blocks,
            out.as_flattened_mut().as_chunks_mut::<6>().0
        ));
    } else {
        assert!(matvec(&matrix.blocks, &blocks, out.as_flattened_mut()));
    }
    out
}
impl Mix {
    fn load(r: &mut (impl Read + Seek), idx: &Index, layer: u32, kind: &str) -> io::Result<Self> {
        let name = |part: &str| format!("blk.{layer}.hc_{kind}_{part}.weight");
        let (_, raw) = idx.load(r, &name("norm"), None, [8192, 1, 1, 1])?;
        let norm = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let down = idx.q8(r, &name("down_inject"))?;
        let up = idx.q8(r, &name("up"))?;
        if (down.width, down.rows, up.width, up.rows) != (8192, 260, 256, 8192) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(Self { norm, down, up })
    }
    fn mix<const N: usize>(&self, residual: &[Residual; N]) -> [Branch; N] {
        let mut normed = Vec::with_capacity(8192 * N);
        for streams in residual {
            for (stream, weights) in streams.iter().zip(self.norm.chunks_exact(2048)) {
                let ss = stream.iter().map(|v| (*v * *v) as f64).sum::<f64>();
                let inv = ((ss / 2048.) as f32 + 1e-6).sqrt().recip();
                normed.extend(stream.iter().zip(weights).map(|(x, w)| x * inv * w));
            }
        }
        let low = multiply::<N>(&self.down, &normed);
        let mut hidden = Vec::with_capacity(N * 256);
        for i in 0..N {
            for row in &low[..256] {
                let v = row[i] * 0.25;
                hidden.push(v * sigmoid(v));
            }
        }
        let gate = multiply::<N>(&self.up, &hidden);
        std::array::from_fn(|i| {
            let mut input = [0.; 2048];
            for (k, row) in gate.iter().enumerate() {
                input[k % 2048] += normed[8192 * i + k] * sigmoid(row[i]);
            }
            for v in &mut input {
                *v *= 0.25
            }
            Branch {
                input,
                inject: std::array::from_fn(|k| 2. * sigmoid(low[256 + k][i] * 0.25)),
            }
        })
    }
}
impl Branch {
    fn combine(&self, residual: &mut Residual, output: &[f32; 2048]) {
        for (stream, scale) in residual.iter_mut().zip(self.inject) {
            for (v, x) in stream.iter_mut().zip(output) {
                *v += scale * x
            }
        }
    }
}
pub trait Attention: Sized {
    type Cache: Default;
    fn load(idx: &Index, r: &mut (impl Read + Seek), layer: u32) -> io::Result<Self>;
    fn step(&self, cache: &mut Self::Cache, x: &[f32; 2048]) -> [f32; 2048];
    fn step6(&self, caches: &mut [Self::Cache; 6], x: &[[f32; 2048]; 6]) -> [[f32; 2048]; 6];
}
impl Attention for gdn::Layer {
    type Cache = gdn::Cache;
    fn load(idx: &Index, r: &mut (impl Read + Seek), layer: u32) -> io::Result<Self> {
        if layer % 4 == 3 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Self::load(idx, r, layer)
    }
    fn step(&self, c: &mut Self::Cache, x: &[f32; 2048]) -> [f32; 2048] {
        self.step(c, x)
    }
    fn step6(&self, c: &mut [Self::Cache; 6], x: &[[f32; 2048]; 6]) -> [[f32; 2048]; 6] {
        self.step6(c, x)
    }
}
pub struct Linear<A: Attention> {
    attn_mix: Mix,
    attn: A,
    ffn_mix: Mix,
    ffn: moe::Layer,
}
impl<A: Attention> Linear<A> {
    pub fn load(r: &mut (impl Read + Seek), idx: &Index, layer: u32) -> io::Result<Self> {
        if layer >= 40 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            attn_mix: Mix::load(r, idx, layer, "attn")?,
            attn: A::load(idx, r, layer)?,
            ffn_mix: Mix::load(r, idx, layer, "ffn")?,
            ffn: moe::Layer::load(r, idx, layer)?,
        })
    }
    pub fn step(&self, cache: &mut A::Cache, res: &mut Residual) {
        let [a] = self.attn_mix.mix(std::array::from_ref(res));
        a.combine(res, &self.attn.step(cache, &a.input));
        let [f] = self.ffn_mix.mix(std::array::from_ref(res));
        f.combine(res, &self.ffn.step(&f.input));
    }
    pub fn step6(&self, caches: &mut [A::Cache; 6], res: &mut [Residual; 6]) {
        let a = self.attn_mix.mix(res);
        let y = self
            .attn
            .step6(caches, &std::array::from_fn(|i| a[i].input));
        for i in 0..6 {
            a[i].combine(&mut res[i], &y[i]);
        }
        let f = self.ffn_mix.mix(res);
        for i in 0..6 {
            f[i].combine(&mut res[i], &self.ffn.step(&f[i].input));
        }
    }
}
pub fn profile<A: Attention>(
    r: &mut (impl Read + Seek),
    idx: &Index,
    layer: u32,
) -> io::Result<()> {
    profile_inputs::<A>(r, idx, layer, &mut samples())
}

fn samples() -> Vec<Vec<Residual>> {
    (0..19)
        .map(|t| {
            let mut x = vec![[[0.; 2048]; 4]; 6];
            for (k, row) in x.as_flattened_mut().iter_mut().enumerate() {
                *row = gdn::sample(24 * t + k);
            }
            x
        })
        .collect()
}

// Feed all positions through each layer in turn, keeping a single layer resident.
// This measures the core block stack only. PLE is bypassed.
pub fn stack(r: &mut (impl Read + Seek), idx: &Index) -> io::Result<()> {
    let mut xs = samples();
    for layer in 0..40 {
        if layer % 4 == 3 {
            profile_inputs::<super::qsa::Layer>(r, idx, layer, &mut xs)?
        } else {
            profile_inputs::<gdn::Layer>(r, idx, layer, &mut xs)?
        }
    }
    Ok(())
}

fn profile_inputs<A: Attention>(
    r: &mut (impl Read + Seek),
    idx: &Index,
    layer: u32,
    xs: &mut [Vec<Residual>],
) -> io::Result<()> {
    let start = Instant::now();
    let model = Linear::<A>::load(r, idx, layer)?;
    let load = start.elapsed();
    let mut seq: [A::Cache; 6] = Default::default();
    let mut batch: [A::Cache; 6] = Default::default();
    let mut times: [Vec<_>; 2] = Default::default();
    let mut last = 0.;
    for (t, x) in xs.iter_mut().enumerate() {
        let mut y = x.clone();
        for i in [t % 2, 1 - t % 2] {
            let start = Instant::now();
            if i == 0 {
                for (cache, res) in seq.iter_mut().zip(x.iter_mut()) {
                    model.step(cache, res)
                }
            } else {
                model.step6(&mut batch, y.as_mut_slice().try_into().unwrap())
            }
            if t >= 2 {
                times[i].push(start.elapsed())
            }
        }
        assert!(*x == y, "residual mismatch layer={layer} step={t}");
        last = x
            .as_flattened()
            .as_flattened()
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(last.is_finite());
    }
    let [serial, shared] = times.map(|mut v| {
        v.sort();
        v[8].as_secs_f64() * 1e6
    });
    println!("layer={layer} load_ms={:.2} separate_us={serial:.2} shared_us={shared:.2} speedup={:.3} last_norm={last:.6}",load.as_secs_f64()*1e3,serial/shared);
    Ok(())
}

#[test]
fn zero_logits_average_normalized_streams_and_inject_once() {
    let matrix = |width, rows| Matrix {
        width,
        rows,
        blocks: vec![
            qrox::q8::Block {
                scale: [0; 2],
                values: [0; 32]
            };
            width * rows / 32
        ],
    };
    let mix = Mix {
        norm: vec![1.; 8192],
        down: matrix(8192, 260),
        up: matrix(256, 8192),
    };
    let mut x: [Residual; 6] =
        std::array::from_fn(|i| std::array::from_fn(|j| [if j < i { -2. } else { 2. }; 2048]));
    let batch = mix.mix(&x);
    for (i, (streams, b)) in x.iter_mut().zip(batch).enumerate() {
        assert_eq!(mix.mix(std::array::from_ref(streams))[0].input, b.input);
        let expected = 0.5 - 0.25 * i.min(4) as f32;
        assert!(b.input.iter().all(|v| (v - expected).abs() < 1e-6));
        b.combine(streams, &[1.; 2048]);
        for (j, s) in streams.iter().enumerate() {
            assert_eq!(*s, [if j < i { -1. } else { 3. }; 2048]);
        }
    }
}
