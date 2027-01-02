//! Qwen4 linear attention with one persistent state per layer and sequence.
use super::{
    gguf::{Index, Matrix},
    shared::quant,
};
#[cfg(feature = "runtime")]
use crate::parallel::{matvec, matvec6};
#[cfg(not(feature = "runtime"))]
use qrox::q8::{matvec, matvec6};
use std::{
    hint::black_box,
    io::{self, Read, Seek},
    time::Instant,
};

#[cfg(feature = "runtime")]
pub(crate) mod memo;

// Only benchmarks exercise four/five live convolution columns.
#[cfg(feature = "runtime")]
const CONV_CAP: usize = if cfg!(test) { 5 } else { 3 };

#[cfg(feature = "runtime")]
thread_local! {
    pub(super) static REUSE_CONV: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static CONV_REUSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // Only the caller owns these rows. Take before spawning channel work and
    // return after all heads finish. Neither the journal nor history borrows them.
    static CONV_ROWS: [std::cell::Cell<Vec<f32>>; CONV_CAP] =
        const { [const { std::cell::Cell::new(Vec::new()) }; CONV_CAP] };
    pub(super) static JOIN_BA: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static BA_JOINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static PAIR_REUSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static SHIFT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static SHORT_CALLS: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
    pub(super) static DIRECT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static PAIR_PROFILE: std::cell::Cell<Option<[(usize, std::time::Duration); 5]>> =
        const { std::cell::Cell::new(None) };
}

const D: usize = 128;
const H: usize = 32;
const V: usize = D * H;
const EPS: f32 = 1e-6;

#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[derive(Default)]
struct Projections {
    shifted: [Vec<qrox::q8::packed::Shift16>; 2],
    pair_rows: usize,
    pair_lanes: bool,
    short_panel: bool,
    six: usize,
    input: Projection<64>,
    output: Projection<128>,
}

#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
use super::panel::Projection;

pub struct Layer {
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    stripes: Projections,
    qkvz: Matrix,
    ba: Matrix,
    out: Matrix,
    conv: Vec<f32>,
    bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
}
#[derive(Default, Clone)]
pub struct History {
    #[cfg(feature = "runtime")]
    memo: Option<memo::Shared>,
    past: Vec<[f32; 3]>,
    #[cfg(feature = "runtime")]
    serial: bool,
}
#[derive(Clone)]
pub struct State(pub Vec<f32>);
impl Default for State {
    fn default() -> Self {
        Self(vec![0.; V * D])
    }
}
pub struct Input {
    pub qkv: Vec<f32>,
    pub g: [f32; H],
    pub beta: [f32; H],
    pub z: Vec<f32>,
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

impl Layer {
    pub fn load(idx: &Index, r: &mut (impl Read + Seek), layer: u32) -> io::Result<Self> {
        let name = |s: &str| format!("blk.{layer}.{s}");
        let mut matrix = |s: &str, w, h| -> io::Result<Matrix> {
            let m = idx.q8(r, &name(s))?;
            if (m.width, m.rows) != (w, h) {
                return Err(io::ErrorKind::InvalidData.into());
            }
            Ok(m)
        };
        let qkvz = matrix("attn_qkv_gate.weight", 2048, 12288)?;
        let ba = matrix("ssm_beta_alpha.weight", 2048, 64)?;
        let out = matrix("ssm_out.weight", 4096, 2048)?;
        let mut floats = |s: &str, w, h| -> io::Result<Vec<f32>> {
            let (_, bytes) = idx.load(r, &name(s), None, [w, h, 1, 1])?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect())
        };
        Ok(Self {
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            stripes: Default::default(),
            qkvz,
            ba,
            out,
            conv: floats("ssm_conv1d.weight", 4, 8192)?,
            bias: floats("ssm_dt.bias", 32, 1)?,
            a: floats("ssm_a", 32, 1)?,
            norm: floats("ssm_norm.weight", 128, 1)?,
        })
    }
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    // Only the final round can discard matrices: earlier rounds may
    // switch back to raw projections. Prefill needs the six-wide path.
    pub(super) fn release_raw_projections(&mut self) -> usize {
        if self.stripes.six == 0 {
            return 0;
        }
        let mut released = 0;
        for (enabled, matrix) in [
            (self.stripes.input.enabled, &mut self.qkvz),
            (self.stripes.output.enabled, &mut self.out),
        ] {
            if enabled {
                released += std::mem::size_of_val(&matrix.blocks[..]);
                matrix.blocks = Default::default();
            }
        }
        released
    }
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    pub(super) fn prepare_shifted(&mut self) -> usize {
        use qrox::q8::packed::Shift16;
        use rayon::prelude::*;
        for (dst, src) in self.stripes.shifted.iter_mut().zip([&self.qkvz.blocks, &self.out.blocks]) {
            if dst.is_empty() {
                assert_eq!(src.len() % 16, 0);
                *dst = src.par_chunks_exact(16).map(Shift16::pack).collect();
            }
        }
        self.stripes.shifted.iter().map(|v| std::mem::size_of_val(v.as_slice())).sum()
    }
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    pub(super) fn set_pair_rows(&mut self, rows: usize, lanes: bool, short: bool) {
        self.stripes.short_panel = short;
        self.stripes.pair_lanes = lanes;
        self.stripes.pair_rows = rows;
    }
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    pub(super) fn configure_projections(
        &mut self,
        input: bool,
        output: bool,
        panel6: bool,
    ) -> usize {
        self.stripes.six = if panel6 { 2 } else { 0 };
        self.stripe_projections(input || panel6, output)
    }
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    pub(super) fn stripe_projections(&mut self, input: bool, output: bool) -> usize {
        self.stripes.input.configure(input, &self.qkvz.blocks)
            + self.stripes.output.configure(output, &self.out.blocks)
    }
    fn input_projection(&self, x: &[qrox::q8::Block], y: &mut [f32]) {
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if self.stripes.input.enabled {
            return self.stripes.input.project(x, y);
        }
        assert!(matvec(&self.qkvz.blocks, x, y));
    }
    fn output_projection(&self, x: &[qrox::q8::Block], y: &mut [f32]) {
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if self.stripes.output.enabled {
            return self.stripes.output.project(x, y);
        }
        assert!(matvec(&self.out.blocks, x, y));
    }
    pub fn prepare(&self, h: &mut History, x: &[f32; 2048]) -> Input {
        let blocks = x.as_chunks::<32>().0.iter().map(quant).collect::<Vec<_>>();
        let mut ba = [0.; 64];
        let mut qkv = vec![0.; 12288];
        let project = |ba: &mut [f32; 64], qkv: &mut [f32]| {
            assert!(matvec(&self.ba.blocks, &blocks, ba));
            self.input_projection(&blocks, qkv);
        };
        #[cfg(feature = "runtime")]
        if let Some(mut memo) = h.memo.as_ref().and_then(|m| m.try_lock().ok()) {
            memo.one(&blocks, &mut ba, &mut qkv, project);
        } else {
            project(&mut ba, &mut qkv);
        }
        #[cfg(not(feature = "runtime"))]
        project(&mut ba, &mut qkv);
        self.convolve(h, ba, qkv)
    }
    fn unpack(&self, ba: [f32; 64], mut qkv: Vec<f32>) -> Input {
        let z = qkv.split_off(8192);
        self.make_input(ba, qkv, z)
    }
    fn make_input(&self, ba: [f32; 64], qkv: Vec<f32>, z: Vec<f32>) -> Input {
        let beta = std::array::from_fn(|i| sigmoid(ba[i]));
        let g = std::array::from_fn(|i| {
            let v = ba[i + H] + self.bias[i];
            (v.max(0.) + (-v.abs()).exp().ln_1p()) * self.a[i]
        });
        Input { qkv, g, beta, z }
    }
    fn channel(&self, i: usize, values: &mut [f32], history: &mut [[f32; 3]]) {
        let start = i * D;
        for ((v, hist), w) in values
            .iter_mut()
            .zip(history)
            .zip(self.conv[start * 4..].as_chunks::<4>().0)
        {
            let y = hist[0] * w[0] + hist[1] * w[1] + hist[2] * w[2] + *v * w[3];
            *hist = [hist[1], hist[2], *v];
            *v = y * sigmoid(y);
        }
        if start < 4096 {
            Self::normalize_channel(values);
        }
    }
    fn normalize_channel(values: &mut [f32]) {
        let scale = (values.iter().map(|x| x * x).sum::<f32>() + EPS)
            .sqrt()
            .recip();
        for x in values {
            *x *= scale
        }
    }
    #[cfg(feature = "runtime")]
    fn unpack6(&self, bas: &[[f32; 6]; 64], rows: &[[f32; 6]], defer: bool) -> [Input; 6] {
        // Transpose each projection once and write the output gates separately.
        fn columns(rows: &[[f32; 6]]) -> [Vec<f32>; 6] {
            let mut out = std::array::from_fn(|_| vec![0.; rows.len()]);
            let [a, b, c, d, e, f] = &mut out;
            for (i, &[v0, v1, v2, v3, v4, v5]) in rows.iter().enumerate() {
                a[i] = v0;
                b[i] = v1;
                c[i] = v2;
                d[i] = v3;
                e[i] = v4;
                f[i] = v5;
            }
            out
        }
        let (qkv, z) = rows.split_at(8192);
        let mut qkv = if defer {
            std::array::from_fn(|_| vec![0.; 8192])
        } else {
            columns(qkv)
        }
        .into_iter();
        let mut z = columns(z).into_iter();
        std::array::from_fn(|i| {
            self.make_input(
                bas.map(|row| row[i]),
                qkv.next().unwrap(),
                z.next().unwrap(),
            )
        })
    }
    #[cfg(feature = "runtime")]
    fn input_short<const N: usize>(
        &self,
        h: &mut History,
        bas: &[[f32; 6]; 64],
        rows: &[[f32; 6]],
    ) -> [Input; 6] {
        use rayon::prelude::*;
        assert!((2..=CONV_CAP).contains(&N));
        // The journal retains all projected rows for rollback. Only transpose
        // the live columns, with one worker owning each channel history.
        let (qkv, gates) = rows.split_at(8192);
        let reuse = REUSE_CONV.get();
        let mut inputs: [Input; 6] = std::array::from_fn(|i| {
            if i < N {
                self.make_input(
                    bas.map(|r| r[i]),
                    if reuse {
                        // Both window modes overwrite every channel before reading it.
                        let mut row = CONV_ROWS.with(|pool| pool[i].take());
                        if row.len() == 8192 && PAIR_PROFILE.get().is_some() {
                            CONV_REUSES.set(CONV_REUSES.get() + 1);
                        }
                        row.resize(8192, 0.);
                        row
                    } else {
                        vec![0.; 8192]
                    },
                    gates.iter().map(|r| r[i]).collect(),
                )
            } else {
                Input {
                    qkv: Vec::new(),
                    z: Vec::new(),
                    beta: [0.; H],
                    g: [0.; H],
                }
            }
        });
        h.past.resize(8192, [0.; 3]);
        let window = WINDOW6.get();
        let apply = |i: usize, hist: &mut [[f32; 3]], dst: &mut [&mut [f32]]| {
            let start = i * D;
            let src = &qkv[start..start + D];
            if window {
                let weights = self.conv[start * 4..][..4 * D].as_chunks::<4>().0;
                for j in 0..D {
                    let [mut p, mut q, mut r] = hist[j];
                    let [u, v, w, z] = weights[j];
                    for t in 0..N {
                        let x = src[j][t];
                        dst[t][j] = p * u + q * v + r * w + x * z;
                        (p, q, r) = (q, r, x);
                    }
                    hist[j] = [p, q, r];
                }
                for values in dst {
                    for x in values.iter_mut() {
                        *x *= sigmoid(*x);
                    }
                    if start < 4096 {
                        Self::normalize_channel(values);
                    }
                }
            } else {
                for (j, row) in src.iter().enumerate() {
                    for t in 0..N {
                        dst[t][j] = row[t];
                    }
                }
                for values in dst {
                    self.channel(i, values, hist);
                }
            }
        };
        let [a, b, c, d, e, _] = &mut inputs;
        let lanes = (
            h.past.par_chunks_mut(D),
            a.qkv.par_chunks_mut(D),
            b.qkv.par_chunks_mut(D),
        )
            .into_par_iter();
        if N == 2 {
            lanes.enumerate().for_each(|(i, (hist, a, b))| {
                apply(i, hist, &mut [a, b]);
            });
        } else if N == 3 {
            lanes
                .zip(c.qkv.par_chunks_mut(D))
                .enumerate()
                .for_each(|(i, ((hist, a, b), c))| {
                    apply(i, hist, &mut [a, b, c]);
                });
        } else {
            let lanes = (lanes, c.qkv.par_chunks_mut(D), d.qkv.par_chunks_mut(D))
                .into_par_iter();
            if N == 4 {
                lanes.enumerate().for_each(|(i, ((hist, a, b), c, d))| {
                    apply(i, hist, &mut [a, b, c, d]);
                });
            } else {
                lanes.zip_eq(e.qkv.par_chunks_mut(D)).enumerate()
                    .for_each(|(i, (((hist, a, b), c, d), e))| {
                        apply(i, hist, &mut [a, b, c, d, e]);
                    });
            }
        }
        inputs
    }
    #[cfg(feature = "runtime")]
    fn temporal_inputs(
        &self,
        h: &mut History,
        bas: &[[f32; 6]; 64],
        qkvzs: &[[f32; 6]],
        steps: usize,
    ) -> [Input; 6] {
        use rayon::prelude::*;
        match steps {
            2 if INPUT_PAIR.get() => return self.input_short::<2>(h, bas, qkvzs),
            3 if INPUT_PAIR.get() => return self.input_short::<3>(h, bas, qkvzs),
            #[cfg(test)]
            4 if INPUT_LONG.get() => return self.input_short::<4>(h, bas, qkvzs),
            #[cfg(test)]
            5 if INPUT_LONG.get() => return self.input_short::<5>(h, bas, qkvzs),
            _ => {}
        }
        let window = WINDOW6.get();
        let mut inputs = self.unpack6(bas, qkvzs, window);
        h.past.resize(8192, [0.; 3]);
        let [a, b, c, d, e, f] = inputs.each_mut().map(|x| x.qkv.par_chunks_mut(D));
        (h.past.par_chunks_mut(D), a, b, c, d, e, f)
            .into_par_iter()
            .enumerate()
            .for_each(|(i, (hist, a, b, c, d, e, f))| {
                if window {
                    let start = i * D;
                    let mut rows = [a, b, c, d, e, f];
                    let weights = self.conv[start * 4..][..4 * D].as_chunks::<4>().0;
                    for (j, ((h, w), v)) in hist
                        .iter_mut()
                        .zip(weights)
                        .zip(&qkvzs[start..])
                        .enumerate()
                    {
                        // Each row holds six consecutive projections of one channel.
                        // Keep the three previous samples local until all six are done.
                        let [mut p, mut q, mut r] = *h;
                        for (dst, &x) in rows[..steps].iter_mut().zip(v) {
                            dst[j] = p * w[0] + q * w[1] + r * w[2] + x * w[3];
                            (p, q, r) = (q, r, x);
                        }
                        *h = [p, q, r];
                    }
                    for row in rows.into_iter().take(steps) {
                        for y in row.iter_mut() {
                            *y *= sigmoid(*y);
                        }
                        if start < 4096 {
                            Self::normalize_channel(row);
                        }
                    }
                    return;
                }
                for values in [a, b, c, d, e, f].into_iter().take(steps) {
                    self.channel(i, values, hist);
                }
            });
        inputs
    }
    fn convolve(&self, h: &mut History, ba: [f32; 64], qkv: Vec<f32>) -> Input {
        let mut input = self.unpack(ba, qkv);
        let qkv = &mut input.qkv;
        h.past.resize(8192, [0.; 3]);
        let channels = |(i, (values, history)): (usize, (&mut [f32], &mut [[f32; 3]]))| {
            self.channel(i, values, history)
        };
        #[cfg(feature = "runtime")]
        if !h.serial && crate::parallel::active() {
            use rayon::prelude::*;
            qkv.par_chunks_mut(D)
                .zip(h.past.par_chunks_mut(D))
                .enumerate()
                .with_min_len(4)
                .for_each(channels);
            return input;
        }
        qkv.chunks_mut(D)
            .zip(h.past.chunks_mut(D))
            .enumerate()
            .for_each(channels);
        input
    }
    fn gate(&self, input: &Input, y: &mut [f32; V]) {
        for (row, z) in y.chunks_exact_mut(D).zip(input.z.chunks_exact(D)) {
            self.gate_head(row, z);
        }
    }
    fn gate_head(&self, row: &mut [f32], z: &[f32]) {
        self.gate_values(row, |i| z[i]);
    }
    #[inline(always)]
    fn gate_values(&self, row: &mut [f32], z: impl Fn(usize) -> f32) {
        let scale = (row.iter().map(|x| x * x).sum::<f32>() / D as f32 + EPS)
            .sqrt()
            .recip();
        for i in 0..D {
            row[i] = row[i] * scale * self.norm[i] * sigmoid(z(i))
        }
    }
    pub fn project(&self, input: &Input, y: &mut [f32; V]) -> [f32; 2048] {
        self.gate(input, y);
        let blocks = y.as_chunks::<32>().0.iter().map(quant).collect::<Vec<_>>();
        let mut out = [0.; 2048];
        self.output_projection(&blocks, &mut out);
        out
    }
}

#[inline(always)]
fn reduce(mut a: [f32; 16]) -> f32 {
    for i in 0..8 {
        a[i] += a[i + 8]
    }
    for i in 0..4 {
        a[i] += a[i + 4]
    }
    (a[0] + a[2]) + (a[1] + a[3])
}

#[inline(always)]
fn predict_delta(row: &mut [f32; D], k: &[f32; D], decay: f32, val: f32, beta: f32) -> f32 {
    let mut acc = [0.; 16];
    for i in (0..D).step_by(16) {
        for j in 0..16 {
            row[i + j] *= decay;
            acc[j] = row[i + j].mul_add(k[i + j], acc[j]);
        }
    }
    (val - reduce(acc)) * beta
}

#[inline(always)]
fn fused(row: &mut [f32; D], q: &[f32; D], k: &[f32; D], decay: f32, val: f32, beta: f32) -> f32 {
    let delta = predict_delta(row, k, decay, val, beta);
    let mut acc = [0.; 16];
    for i in (0..D).step_by(16) {
        for j in 0..16 {
            row[i + j] = k[i + j].mul_add(delta, row[i + j]);
            acc[j] = row[i + j].mul_add(q[i + j], acc[j]);
        }
    }
    reduce(acc)
}

#[cfg(feature = "runtime")]
thread_local! {
    pub static RECOVER_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PREFETCH_SIX: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static FIXED_TWO: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static KEEP_SIX: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static REG_ROWS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static REUSE_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static BORROW_Z: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static BORROW_Z_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    #[cfg(test)]
    static INPUT_LONG: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static INPUT_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static WINDOW6: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static QUAD_ROWS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PAIR_ROWS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
}

#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
#[inline(always)]
fn lane_sum(v: core::arch::x86_64::__m512) -> f32 {
    use core::arch::x86_64::*;
    // SAFETY: AVX-512F is enabled and only register operations are used.
    unsafe {
        // Match reduce's 8/4/2/1 tree without extracting individual lanes.

        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)));
        let a = _mm256_add_ps(_mm512_castps512_ps256(v), hi);
        let b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
        let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
        _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps::<0x55>(c, c)))
    }
}
// Reduce two independent rows in the same 8/4/2/1 order as lane_sum.
#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
#[inline(always)]
fn pair_sum([a, b]: [core::arch::x86_64::__m512; 2]) -> [f32; 2] {
    use core::arch::x86_64::*;
    // SAFETY: AVX-512F is enabled. All shuffles operate on registers.
    unsafe {
        let halves = _mm512_add_ps(
            _mm512_shuffle_f32x4::<0x44>(a, b),
            _mm512_shuffle_f32x4::<0xee>(a, b),
        );
        let quarters = _mm512_add_ps(halves, _mm512_shuffle_f32x4::<0xb1>(halves, halves));
        let x = _mm512_castps512_ps128(quarters);
        let y = _mm512_extractf32x4_ps::<2>(quarters);
        let pairs = _mm_add_ps(_mm_shuffle_ps::<0x44>(x, y), _mm_shuffle_ps::<0xee>(x, y));
        let sums = _mm_add_ps(pairs, _mm_shuffle_ps::<0xb1>(pairs, pairs));
        [
            _mm_cvtss_f32(sums),
            _mm_cvtss_f32(_mm_movehl_ps(sums, sums)),
        ]
    }
}

#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
#[test]
#[ignore]
fn profile_pair_sum() {
    let mut seed = 149u32;
    let mut value = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) * (0.08 / i32::MAX as f32)
    };
    let inputs = std::array::from_fn(|_| Input {
        qkv: (0..8192).map(|_| value()).collect(),
        g: std::array::from_fn(|_| -value().abs()),
        beta: std::array::from_fn(|_| 0.5 + value()),
        z: Vec::new(),
    });
    let state: Vec<_> = (0..H * D * D).map(|_| value()).collect();
    let mut rows = std::array::from_fn::<_, 4, _>(|_| state.clone());
    let mut outputs = std::array::from_fn::<_, 4, _>(|_| vec![[[0.; D]; 6]; H]);
    for (steps, fixed, separate) in [
        (2, true, true),
        (2, false, true),
        (3, false, true),
        (4, false, true),
        (5, false, true),
        (6, false, true),
        (6, false, false),
    ] {
        let mut times = std::array::from_fn::<_, 4, _>(|_| Vec::new());
        for i in 0..68 {
            for j in 0..4 {
                let mode = (i + j) % 4;
                if !separate {
                    rows[mode].copy_from_slice(&state);
                }
                let now = Instant::now();
                for (head, dst) in rows[mode].chunks_exact_mut(D * D).enumerate() {
                    let src = separate.then(|| &state[head * D * D..][..D * D]);
                    let y = &mut outputs[mode][head];
                    match (fixed, mode) {
                        (true, 0) => {
                            keep_six::<true, false, false>(&inputs, head, src, dst, y, steps)
                        }
                        (true, 1) => {
                            keep_six::<true, true, false>(&inputs, head, src, dst, y, steps)
                        }
                        (true, 2) => {
                            keep_six::<true, false, true>(&inputs, head, src, dst, y, steps)
                        }
                        (true, _) => {
                            keep_six::<true, true, true>(&inputs, head, src, dst, y, steps)
                        }
                        (false, 0) => {
                            keep_six::<false, false, false>(&inputs, head, src, dst, y, steps)
                        }
                        (false, 1) => {
                            keep_six::<false, true, false>(&inputs, head, src, dst, y, steps)
                        }
                        (false, 2) => {
                            keep_six::<false, false, true>(&inputs, head, src, dst, y, steps)
                        }
                        (false, _) => {
                            keep_six::<false, true, true>(&inputs, head, src, dst, y, steps)
                        }
                    }
                }
                black_box((&rows[mode], &outputs[mode]));
                if i >= 4 {
                    times[mode].push(now.elapsed().as_nanos());
                }
            }
            if i == 0 {
                for m in 1..4 {
                    assert!(rows[0]
                        .iter()
                        .zip(&rows[m])
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    let bits = |m: usize| {
                        outputs[m]
                            .iter()
                            .flatten()
                            .flatten()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(bits(0), bits(m));
                }
            }
        }
        for t in &mut times {
            t.sort_unstable();
        }
        println!(
            "pair_sum steps={steps} fixed={fixed} separate={separate} old_ns={} pair_ns={} late_ns={} both_ns={}",
            times[0][32], times[1][32], times[2][32], times[3][32]
        );
    }
}

// Carry two rows across all six causal positions before writing state back.
#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
fn keep_six<const TWO: bool, const PAIR_SUM: bool, const LATE: bool>(
    inputs: &[Input; 6],
    head: usize,
    source: Option<&[f32]>,
    rows: &mut [f32],
    y: &mut [[f32; D]; 6],
    steps: usize,
) {
    use core::arch::x86_64::*;
    const {
        assert!(D == 128);
    }
    assert_eq!(rows.len(), D * D);
    let start = (head % 16) * D;
    // Direct verification has exactly two live positions. Give LLVM a
    // constant trip count without changing the FP32 reductions or journal.
    let steps = if TWO {
        assert_eq!(steps, 2);
        2
    } else {
        steps
    };
    let args = std::array::from_fn::<_, 6, _>(|t| {
        let x = &inputs[t.min(steps - 1)];
        let q: &[f32; D] = x.qkv[start..][..D].try_into().unwrap();
        let k: &[f32; D] = x.qkv[2048 + start..][..D].try_into().unwrap();
        let v: &[f32; D] = x.qkv[4096 + head * D..][..D].try_into().unwrap();
        (q, k, v, x.g[head].exp(), x.beta[head])
    });
    // SAFETY: AVX-512F is a compile-time requirement. Each load/store is
    // a 16-float segment of a checked 128-float row, query or key.
    unsafe {
        let prefetch = PREFETCH_SIX.get();
        let source = source.map(|s| {
            assert_eq!(s.len(), rows.len());
            s.as_chunks::<D>().0.as_chunks::<2>().0
        });
        let pairs = rows.as_chunks_mut::<D>().0.as_chunks_mut::<2>().0;
        for j in 0..pairs.len() {
            // A pair takes six serial updates. Request the 16 cache lines
            // of a later pair while the current pair is in registers.
            if prefetch {
                if let Some(next) = source.unwrap_or(pairs).get(j + 2) {
                    for row in next {
                        for i in 0..8 {
                            _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().add(16 * i).cast());
                        }
                    }
                }
            }
            let pair = &mut pairs[j];
            let src = source.map_or(&*pair, |s| &s[j]);
            let mut live: [[__m512; 8]; 2] = std::array::from_fn(|r| {
                std::array::from_fn(|i| _mm512_loadu_ps(src[r].as_ptr().add(16 * i)))
            });
            for (&(q, k, v, decay, beta), dst) in args[..steps].iter().zip(y.iter_mut()) {
                // Keep invariant Q/K vectors out of the preheader. Hoisting
                // 32 vectors for two positions spills most of them to the stack.
                let (q, k) = if LATE {
                    (black_box(q), black_box(k))
                } else {
                    (q, k)
                };
                let mut pred = [_mm512_setzero_ps(); 2];
                for i in 0..8 {
                    let key = _mm512_loadu_ps(k.as_ptr().add(16 * i));
                    for r in 0..2 {
                        live[r][i] = _mm512_mul_ps(live[r][i], _mm512_set1_ps(decay));
                        pred[r] = _mm512_fmadd_ps(live[r][i], key, pred[r]);
                    }
                }
                let sums = if PAIR_SUM {
                    pair_sum(pred)
                } else {
                    pred.map(lane_sum)
                };
                let delta = [0, 1].map(|r| _mm512_set1_ps((v[j * 2 + r] - sums[r]) * beta));
                let mut out = [_mm512_setzero_ps(); 2];
                for i in 0..8 {
                    let key = _mm512_loadu_ps(k.as_ptr().add(16 * i));
                    let query = _mm512_loadu_ps(q.as_ptr().add(16 * i));
                    for r in 0..2 {
                        live[r][i] = _mm512_fmadd_ps(key, delta[r], live[r][i]);
                        out[r] = _mm512_fmadd_ps(live[r][i], query, out[r]);
                    }
                }
                let sums = if PAIR_SUM {
                    pair_sum(out)
                } else {
                    out.map(lane_sum)
                };
                for r in 0..2 {
                    dst[2 * j + r] = sums[r] * (D as f32).sqrt().recip();
                }
            }
            for r in 0..2 {
                for i in 0..8 {
                    _mm512_storeu_ps(pair[r].as_mut_ptr().add(16 * i), live[r][i]);
                }
            }
        }
    }
}
// D = 8 vectors. Keep decayed values live until delta is known, then
// store the new state only once. reduce() fixes the FP32 summation order.
#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
#[inline(always)]
fn registers<const N: usize>(
    rows: &mut [[f32; D]; N],
    q: &[f32; D],
    k: &[f32; D],
    decay: f32,
    val: [f32; N],
    beta: f32,
) -> [f32; N] {
    use core::arch::x86_64::*;
    const {
        assert!(D == 8 * 16 && (N == 1 || N == 2));
    }
    // SAFETY: AVX-512F is enabled at compile time. Each unaligned load/store
    // spans exactly 16 elements of one 128-element array.
    unsafe {
        let mut state = [[_mm512_setzero_ps(); 8]; N];
        let mut pred = [_mm512_setzero_ps(); N];
        for i in 0..8 {
            let key = _mm512_loadu_ps(k.as_ptr().add(i * 16));
            for r in 0..N {
                state[r][i] = _mm512_mul_ps(
                    _mm512_loadu_ps(rows[r].as_ptr().add(i * 16)),
                    _mm512_set1_ps(decay),
                );
                pred[r] = _mm512_fmadd_ps(state[r][i], key, pred[r]);
            }
        }
        let delta: [_; N] =
            std::array::from_fn(|r| _mm512_set1_ps((val[r] - lane_sum(pred[r])) * beta));
        let mut out = [_mm512_setzero_ps(); N];
        for i in 0..8 {
            let key = _mm512_loadu_ps(k.as_ptr().add(i * 16));
            let query = _mm512_loadu_ps(q.as_ptr().add(i * 16));
            for r in 0..N {
                let v = _mm512_fmadd_ps(key, delta[r], state[r][i]);
                _mm512_storeu_ps(rows[r].as_mut_ptr().add(i * 16), v);
                out[r] = _mm512_fmadd_ps(v, query, out[r]);
            }
        }
        out.map(lane_sum)
    }
}

// Fold four independent row sums in the same 8/4/2/1 order as reduce().
// After the first two additions each 128-bit lane belongs to one row.
#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
#[inline(always)]
fn fold_rows(acc: [[f32; 16]; 4]) -> [f32; 4] {
    use core::arch::x86_64::*;
    // SAFETY: AVX-512F is required at compile time. The arrays hold exactly
    // four 512-bit inputs and one 128-bit output, with no alignment requirement.
    unsafe {
        let [a, b, c, d] = acc.each_ref().map(|r| _mm512_loadu_ps(r.as_ptr()));
        let ab = _mm512_add_ps(
            _mm512_shuffle_f32x4::<0x44>(a, b),
            _mm512_shuffle_f32x4::<0xee>(a, b),
        );
        let cd = _mm512_add_ps(
            _mm512_shuffle_f32x4::<0x44>(c, d),
            _mm512_shuffle_f32x4::<0xee>(c, d),
        );
        let x = _mm512_add_ps(
            _mm512_shuffle_f32x4::<0x88>(ab, cd),
            _mm512_shuffle_f32x4::<0xdd>(ab, cd),
        );
        let y = _mm512_add_ps(x, _mm512_permute_ps::<0x4e>(x));
        let z = _mm512_add_ps(y, _mm512_permute_ps::<0xb1>(y));
        let mut out = [0.; 4];
        _mm_storeu_ps(
            out.as_mut_ptr(),
            _mm512_castps512_ps128(_mm512_maskz_compress_ps(0x1111, z)),
        );
        out
    }
}

#[cfg(feature = "runtime")]
#[inline(always)]
fn sum_rows<const N: usize>(acc: [[f32; 16]; N]) -> [f32; N] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if N == 4 {
        let sums = fold_rows(acc[..].try_into().unwrap());
        return std::array::from_fn(|i| sums[i]);
    }
    acc.map(reduce)
}

// Keep the dependency chains independent and reuse the same Q/K vectors.
// Preserve the exact per-lane FMA and reduction order of fused().
#[cfg(feature = "runtime")]
#[inline(always)]
fn row_group<const N: usize>(
    rows: &mut [[f32; D]; N],
    q: &[f32; D],
    k: &[f32; D],
    decay: f32,
    val: [f32; N],
    beta: f32,
) -> [f32; N] {
    let mut acc = [[0.; 16]; N];
    for i in (0..D).step_by(16) {
        for r in 0..N {
            for j in 0..16 {
                rows[r][i + j] *= decay;
                acc[r][j] = rows[r][i + j].mul_add(k[i + j], acc[r][j]);
            }
        }
    }
    let sums = sum_rows(acc);
    let delta: [f32; N] = std::array::from_fn(|r| (val[r] - sums[r]) * beta);
    acc = [[0.; 16]; N];
    for i in (0..D).step_by(16) {
        for r in 0..N {
            for j in 0..16 {
                rows[r][i + j] = k[i + j].mul_add(delta[r], rows[r][i + j]);
                acc[r][j] = rows[r][i + j].mul_add(q[i + j], acc[r][j]);
            }
        }
    }
    sum_rows(acc)
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn pair_rows_match() {
    compare_rows(false, true, false);
    compare_rows(false, false, true);
    if cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
        compare_rows(true, false, false);
        compare_rows(true, true, false);
    }
}
#[cfg(all(test, feature = "runtime"))]
fn compare_rows(reg: bool, paired: bool, quad: bool) {
    let mut w = sample(9).to_vec();
    let mut other = w.clone();
    for t in 0..16 {
        let buf = sample(t);
        let q = buf[..D].try_into().unwrap();
        let k = buf[D..2 * D].try_into().unwrap();
        let values = &buf[2 * D..];
        let mut out = [0.; 16];
        let mut baseline = out;
        for enabled in [false, true] {
            QUAD_ROWS.set(enabled && quad);
            PAIR_ROWS.set(enabled && paired);
            REG_ROWS.set(enabled && reg);
            let (rows, y) = if enabled {
                (&mut other, &mut out)
            } else {
                (&mut w, &mut baseline)
            };
            State::update_rows::<true>(q, k, values, -0.04, 0.35, rows, y);
        }
        assert_eq!(out.map(f32::to_bits), baseline.map(f32::to_bits));
        assert!(w
            .iter()
            .zip(&other)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    REG_ROWS.set(false);
    QUAD_ROWS.set(false);
    PAIR_ROWS.set(false);
}

impl State {
    #[inline(always)]
    fn head<const FAST: bool>(x: &Input, head: usize, rows: &mut [f32], dst: &mut [f32]) {
        let start = (head % 16) * D;
        let q: &[f32; D] = x.qkv[start..start + D].try_into().unwrap();
        let k: &[f32; D] = x.qkv[2048 + start..2048 + start + D].try_into().unwrap();
        Self::update_rows::<FAST>(
            q,
            k,
            &x.qkv[4096 + head * D..][..D],
            x.g[head],
            x.beta[head],
            rows,
            dst,
        );
    }
    #[inline(always)]
    fn update_rows<const FAST: bool>(
        q: &[f32; D],
        k: &[f32; D],
        values: &[f32],
        g: f32,
        beta: f32,
        rows: &mut [f32],
        dst: &mut [f32],
    ) {
        let decay = g.exp();
        #[cfg(feature = "runtime")]
        if FAST && QUAD_ROWS.get() && rows.len().is_multiple_of(4 * D) {
            for (j, rs) in rows
                .as_chunks_mut::<D>()
                .0
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .enumerate()
            {
                let val = values[4 * j..][..4].try_into().unwrap();
                let y = row_group(rs, q, k, decay, val, beta);
                for r in 0..4 {
                    dst[4 * j + r] = y[r] * (D as f32).sqrt().recip();
                }
            }
            return;
        }
        #[cfg(feature = "runtime")]
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if FAST && REG_ROWS.get() && !PAIR_ROWS.get() {
            for (j, row) in rows.as_chunks_mut::<D>().0.iter_mut().enumerate() {
                dst[j] = registers(std::array::from_mut(row), q, k, decay, [values[j]], beta)[0]
                    * (D as f32).sqrt().recip();
            }
            return;
        }
        #[cfg(feature = "runtime")]
        if FAST && PAIR_ROWS.get() && rows.len().is_multiple_of(2 * D) {
            for (j, rs) in rows
                .as_chunks_mut::<D>()
                .0
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                let val = [values[2 * j], values[2 * j + 1]];
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                let y = if REG_ROWS.get() {
                    registers(rs, q, k, decay, val, beta)
                } else {
                    row_group(rs, q, k, decay, val, beta)
                };
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                let y = row_group(rs, q, k, decay, val, beta);
                for r in 0..2 {
                    dst[2 * j + r] = y[r] * (D as f32).sqrt().recip();
                }
            }
            return;
        }
        for (j, row) in rows.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            let val = values[j];
            let sum = if FAST {
                // Fuse scaling with prediction, then update with readout.
                fused(row, q, k, decay, val, beta)
            } else {
                for v in row.iter_mut() {
                    *v *= decay
                }
                let pred = (0..D).map(|i| row[i] * k[i]).sum::<f32>();
                let delta = (val - pred) * beta;
                for i in 0..D {
                    row[i] += k[i] * delta
                }
                (0..D).map(|i| row[i] * q[i]).sum::<f32>()
            };
            dst[j] = sum * (D as f32).sqrt().recip();
        }
    }

    pub fn step<const FAST: bool>(&mut self, x: &Input) -> [f32; V] {
        self.update::<FAST, true>(x)
    }
    fn update<const FAST: bool, const PARALLEL: bool>(&mut self, x: &Input) -> [f32; V] {
        let mut out = [0.; V];
        let update = |(head, (rows, dst)): (usize, (&mut [f32], &mut [f32]))| {
            Self::head::<FAST>(x, head, rows, dst)
        };
        #[cfg(feature = "runtime")]
        if FAST && PARALLEL && crate::parallel::active() {
            use rayon::prelude::*;
            self.0
                .par_chunks_mut(D * D)
                .zip(out.par_chunks_mut(D))
                .enumerate()
                .for_each(update);
            return out;
        }
        self.0
            .chunks_mut(D * D)
            .zip(out.chunks_mut(D))
            .enumerate()
            .for_each(update);
        out
    }
}

pub fn sample(t: usize) -> [f32; 2048] {
    let mut seed = 12345u32.wrapping_add(t as u32);
    std::array::from_fn(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) * (1.732 / 2147483648.)
    })
}
pub fn profile(r: &mut (impl Read + Seek), idx: &Index, layer: u32) -> io::Result<()> {
    let w = Layer::load(idx, r, layer)?;
    let mut h = History::default();
    let mut slow = State::default();
    let mut fast = State::default();
    let mut times: [Vec<_>; 4] = Default::default();
    let mut err = 0f32;
    let mut norm = 0.;
    for t in 0..66 {
        let x = sample(t);
        let start = Instant::now();
        let inp = w.prepare(&mut h, &x);
        let prep = start.elapsed();
        let mut y = [[0.; V]; 2];
        for i in [t % 2, 1 - t % 2] {
            let start = Instant::now();
            y[i] = if i == 0 {
                slow.step::<false>(black_box(&inp))
            } else {
                fast.step::<true>(black_box(&inp))
            };
            if t >= 2 {
                times[i + 1].push(start.elapsed())
            }
        }
        for (a, b) in y[0].iter().zip(y[1].iter()) {
            assert!(a.is_finite() && b.is_finite());
            err = err.max((a - b).abs());
        }
        let start = Instant::now();
        let out = w.project(&inp, &mut y[1]);
        let proj = start.elapsed();
        if t >= 2 {
            times[0].push(prep);
            times[3].push(proj)
        }
        norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm.is_finite());
    }
    let [prep, scalar, fused, proj] = times.map(|mut values| {
        values.sort();
        (values[31] + values[32]).as_secs_f64() * 5e5
    });
    println!("layer={layer} prepare_us={prep:.2} scalar_us={scalar:.2} fused_us={fused:.2} project_us={proj:.2} max_abs={err:.8} last_norm={norm:.6}");
    Ok(())
}

#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
fn recover_pair(
    rows: &mut [f32],
    keys: &[[f32; D]; 6],
    values: &[[f32; D]; 6],
    decay: &[f32; 6],
    beta: &[f32; 6],
    keep: usize,
) {
    use core::arch::x86_64::*;
    const {
        assert!(D == 128);
    }
    assert_eq!(rows.len(), D * D);
    assert!((1..=6).contains(&keep));
    // SAFETY: Each 128-float row/key is accessed through eight disjoint
    // 16-float segments. AVX-512F is enabled at compile time.
    unsafe {
        let pairs = rows.as_chunks_mut::<D>().0.as_chunks_mut::<2>().0;
        for j in 0..pairs.len() {
            if let Some(next) = pairs.get(j + 2) {
                for row in next {
                    for i in 0..8 {
                        _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().add(16 * i).cast());
                    }
                }
            }
            let pair = &mut pairs[j];
            let mut live: [[__m512; 8]; 2] = std::array::from_fn(|r| {
                std::array::from_fn(|i| _mm512_loadu_ps(pair[r].as_ptr().add(16 * i)))
            });
            for t in 0..keep {
                let mut pred = [_mm512_setzero_ps(); 2];
                let scale = _mm512_set1_ps(decay[t]);
                for i in 0..8 {
                    let key = _mm512_loadu_ps(keys[t].as_ptr().add(16 * i));
                    for r in 0..2 {
                        live[r][i] = _mm512_mul_ps(live[r][i], scale);
                        pred[r] = _mm512_fmadd_ps(live[r][i], key, pred[r]);
                    }
                }
                let delta = [0, 1]
                    .map(|r| _mm512_set1_ps((values[t][2 * j + r] - lane_sum(pred[r])) * beta[t]));
                for i in 0..8 {
                    let key = _mm512_loadu_ps(keys[t].as_ptr().add(16 * i));
                    for r in 0..2 {
                        live[r][i] = _mm512_fmadd_ps(key, delta[r], live[r][i]);
                    }
                }
            }
            for r in 0..2 {
                for i in 0..8 {
                    _mm512_storeu_ps(pair[r].as_mut_ptr().add(16 * i), live[r][i]);
                }
            }
        }
    }
}

#[cfg(feature = "runtime")]
#[inline(always)]
fn recover_rust(
    rows: &mut [f32],
    keys: &[[f32; D]; 6],
    values: &[[f32; D]; 6],
    decay: &[f32; 6],
    beta: &[f32; 6],
    keep: usize,
) {
    for (j, row) in rows.as_chunks_mut::<D>().0.iter_mut().enumerate() {
        for t in 0..keep {
            let k = &keys[t];
            let delta = predict_delta(row, k, decay[t], values[t][j], beta[t]);
            for (x, &a) in row.iter_mut().zip(k) {
                *x = a.mul_add(delta, *x);
            }
        }
    }
}

#[cfg(all(feature = "runtime", qrox_blood))]
fn blood_recovery() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("QROX_BLOOD_RECOVER").as_deref() == Ok("1"))
}

#[cfg(all(feature = "runtime", qrox_blood))]
fn recover_blood(
    rows: &mut [f32],
    keys: &[[f32; D]; 6],
    values: &[[f32; D]; 6],
    decay: &[f32; 6],
    beta: &[f32; 6],
    keep: usize,
) {
    #[link(name = "qrox_template", kind = "static")]
    unsafe extern "C" {
        fn qrox_recover(
            state: *mut f32,
            n: usize,
            keys: *const f32,
            k: usize,
            values: *const f32,
            v: usize,
            decay: *const f32,
            d: usize,
            beta: *const f32,
            b: usize,
            keep: u64,
        );
        fn blood_last_trap_code() -> i32;
    }
    assert_eq!(rows.len(), D * D);
    // SAFETY: exclusive state and disjoint inputs are valid for this synchronous call.
    // Blood slice lengths are in f32 elements, including the nested arrays.
    unsafe {
        qrox_recover(
            rows.as_mut_ptr(),
            rows.len(),
            keys.as_flattened().as_ptr(),
            6 * D,
            values.as_flattened().as_ptr(),
            6 * D,
            decay.as_ptr(),
            6,
            beta.as_ptr(),
            6,
            keep as u64,
        );
        assert_eq!(blood_last_trap_code(), 0, "Blood GDN recovery trap");
    }
}

#[cfg(feature = "runtime")]
struct ProjectionStep {
    ba: [[f32; 6]; 64],
    qkv: Box<[[f32; 6]]>,
}
#[derive(Default, Clone)]
pub struct Cache {
    #[cfg(feature = "runtime")]
    pub(super) lazy_width: usize,
    #[cfg(feature = "runtime")]
    lane: usize,
    #[cfg(feature = "runtime")]
    steps: Vec<std::sync::Arc<ProjectionStep>>,
    history: History,
    state: State,
    #[cfg(feature = "runtime")]
    pub(super) pipeline: bool,
    #[cfg(feature = "runtime")]
    pub(super) pipeline32: bool,
    #[cfg(feature = "runtime")]
    pub(super) pipeline6: bool,
    #[cfg(feature = "runtime")]
    pub(super) temporal: bool,
    #[cfg(feature = "runtime")]
    pub(super) stripe: bool,
    #[cfg(feature = "runtime")]
    pub(super) recording: bool,
    #[cfg(feature = "runtime")]
    recorded: usize,
    #[cfg(feature = "runtime")]
    previous: Vec<f32>,
    // Spare history while the first (already committed) input runs in place.
    #[cfg(feature = "runtime")]
    first_history: Option<Vec<[f32; 3]>>,
    #[cfg(feature = "runtime")]
    projected: Vec<([[f32; 6]; 64], Vec<[f32; 6]>)>,
    #[cfg(feature = "runtime")]
    pair_scratch: Vec<[f32; 6]>,
}

#[cfg(feature = "runtime")]
impl Cache {
    fn needs_step(&self) -> bool {
        self.recording
            && self.recorded > usize::from(self.first_history.is_some())
            && self.recorded < self.lazy_width
    }

    fn record_column(&mut self, i: usize, bas: &[[f32; 6]; 64], qkvzs: &[[f32; 6]]) {
        let mut t = self.recorded;
        if let Some(history) = &mut self.first_history {
            if t == 0 {
                self.recorded = 1;
                return;
            }
            if t == 1 {
                history.clone_from(&self.history.past);
                std::mem::swap(&mut self.previous, &mut self.state.0);
            }
            t -= 1;
        }
        if self.lazy_width != 0 {
            debug_assert!(t < self.lazy_width);
            self.lane = i;
            self.recorded += 1;
            return;
        }
        if t.is_multiple_of(6) {
            self.projected.push(([[0.; 6]; 64], vec![[0.; 6]; 8192]));
        }
        let (b, q) = &mut self.projected[t / 6];
        let t = t % 6;
        for (dst, src) in b.iter_mut().zip(bas) {
            dst[t] = src[i];
        }
        for (dst, src) in q.iter_mut().zip(qkvzs) {
            dst[t] = src[i];
        }
        self.recorded += 1;
    }
}

#[cfg(all(test, feature = "runtime"))]
fn checkpoint<const N: usize>(
    current: &mut [[Cache; N]],
    saved: &mut Vec<[Cache; N]>,
    direct: bool,
) {
    checkpoint_at(current, saved, direct, false);
}

#[cfg(feature = "runtime")]
pub(super) fn checkpoint_at<const N: usize>(
    current: &mut [[Cache; N]],
    saved: &mut Vec<[Cache; N]>,
    direct: bool,
    after_first: bool,
) {
    use rayon::prelude::*;
    let direct = direct && crate::parallel::active();
    if saved.len() != current.len() {
        if !direct {
            *saved = current.par_iter().cloned().collect();
            return;
        }
        saved.resize_with(current.len(), || std::array::from_fn(|_| Cache::default()));
    }
    saved.par_iter_mut().zip_eq(current).for_each(|(dst, src)| {
        for (old, live) in dst.iter_mut().zip(src) {
            if direct && !live.history.serial && (N == 1 || !live.pipeline6) {
                // Keep the original matrix read-only until commit. Verification
                // fills the other buffer as it computes the first update.
                assert!(live.previous.is_empty());
                if after_first && N == 6 {
                    live.first_history = Some(std::mem::take(&mut old.history.past));
                    live.previous = std::mem::take(&mut old.state.0);
                    continue;
                }
                live.previous =
                    std::mem::replace(&mut live.state.0, std::mem::take(&mut old.state.0));
            } else {
                old.state.0.clone_from(&live.state.0);
            }
            old.history.past.clone_from(&live.history.past);
        }
    });
}

#[cfg(feature = "runtime")]
impl Cache {
    pub(super) fn restore(&mut self, saved: &mut Self) {
        std::mem::swap(&mut self.state, &mut saved.state);
        std::mem::swap(&mut self.history.past, &mut saved.history.past);
    }

    pub(super) fn set_fusion(&mut self, enabled: bool) {
        self.history.serial = !enabled;
    }
}

impl Layer {
    #[inline(always)]
    #[cfg(feature = "runtime")]
    fn pack_head(&self, inp: &Input, head: usize, rows: &mut [f32], dst: &mut [qrox::q8::Block]) {
        let mut y = [0.; D];
        State::head::<true>(inp, head, rows, &mut y);
        self.gate_head(&mut y, &inp.z[head * D..][..D]);
        for (block, x) in dst.iter_mut().zip(y.as_chunks::<32>().0) {
            *block = quant(x);
        }
    }
    // Each worker owns a complete head through normalization, gating and quantization.
    #[cfg(feature = "runtime")]
    fn packed_heads(&self, state: &mut State, inp: &Input) -> [qrox::q8::Block; V / 32] {
        use rayon::prelude::*;
        let mut blocks = [qrox::q8::Block {
            scale: [0; 2],
            values: [0; 32],
        }; V / 32];
        state
            .0
            .par_chunks_mut(D * D)
            .zip(blocks.par_chunks_mut(D / 32))
            .enumerate()
            .for_each(|(head, (rows, dst))| {
                self.pack_head(inp, head, rows, dst);
            });
        blocks
    }
    #[cfg(feature = "runtime")]
    fn striped_rows(
        inputs: &[Input; 6],
        head: usize,
        rows: &mut [f32],
        y: &mut [[f32; D]; 6],
        steps: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if KEEP_SIX.get() {
            return keep_six::<false, false, false>(inputs, head, None, rows, y, steps);
        }
        // Six causal updates on 8 KiB before moving to the next
        // rows. Gate only after a full head is available for RMS.
        const STRIPE: usize = 16;

        let start = (head % 16) * D;
        for (i, chunk) in rows.chunks_exact_mut(STRIPE * D).enumerate() {
            let j = i * STRIPE;
            for (inp, dst) in inputs[..steps].iter().zip(y.iter_mut()) {
                State::update_rows::<true>(
                    inp.qkv[start..][..D].try_into().unwrap(),
                    inp.qkv[2048 + start..][..D].try_into().unwrap(),
                    &inp.qkv[4096 + head * D + j..][..STRIPE],
                    inp.g[head],
                    inp.beta[head],
                    chunk,
                    &mut dst[j..][..STRIPE],
                );
            }
        }
    }
    #[cfg(feature = "runtime")]
    fn direct_heads<const T: usize>(
        &self,
        cache: &mut Cache,
        inputs: &[Input; T],
        steps: usize,
    ) -> [[qrox::q8::Block; V / 32]; T] {
        self.direct_heads_z(cache, inputs, steps, None)
    }
    #[cfg(feature = "runtime")]
    fn direct_heads_z<const T: usize>(
        &self,
        cache: &mut Cache,
        inputs: &[Input; T],
        steps: usize,
        gates: Option<&[[f32; 6]]>,
    ) -> [[qrox::q8::Block; V / 32]; T] {
        use rayon::prelude::*;
        const {
            assert!(T == 1 || T == 6);
        }
        let zero = qrox::q8::Block {
            scale: [0; 2],
            values: [0; 32],
        };
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        let fixed = T == 6 && steps == 2 && FIXED_TWO.get();
        let mut packed = [[[zero; D / 32]; T]; H];
        cache
            .state
            .0
            .par_chunks_mut(D * D)
            .zip_eq(cache.previous.par_chunks(D * D))
            .zip_eq(packed.par_iter_mut())
            .enumerate()
            .for_each(|(head, ((rows, old), blocks))| {
                let mut y = [[0.; D]; T];
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                let paired = T == 6;
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                let paired = false;
                if paired {
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                    {
                        let inputs = inputs.as_slice().try_into().unwrap();
                        let y = y.as_mut_slice().try_into().unwrap();
                        if fixed {
                            keep_six::<true, false, false>(inputs, head, Some(old), rows, y, steps);
                        } else {
                            keep_six::<false, false, false>(inputs, head, Some(old), rows, y, steps);
                        }
                    }
                } else {
                    let start = (head % 16) * D;
                    let args = std::array::from_fn::<_, T, _>(|t| {
                        let x = &inputs[t.min(steps - 1)];
                        let q = &x.qkv[start..][..D];
                        let k = &x.qkv[2048 + start..][..D];
                        let v = &x.qkv[4096 + head * D..][..D];
                        (
                            q.try_into().unwrap(),
                            k.try_into().unwrap(),
                            v,
                            x.g[head].exp(),
                            x.beta[head],
                        )
                    });
                    for (j, (src, dst)) in old
                        .as_chunks::<D>()
                        .0
                        .iter()
                        .zip(rows.as_chunks_mut::<D>().0)
                        .enumerate()
                    {
                        let mut row = *src;
                        for (&(q, k, v, decay, beta), out) in args[..steps].iter().zip(&mut y) {
                            out[j] = fused(&mut row, q, k, decay, v[j], beta)
                                * (D as f32).sqrt().recip();
                        }
                        *dst = row;
                    }
                }
                for (t, ((inp, dst), row)) in inputs[..steps].iter().zip(blocks).zip(&mut y).enumerate() {
                    if let Some(z) = gates {
                        let channels = &z[head * D..][..D];
                        self.gate_values(row, |i| channels[i][t]);
                    } else {
                        self.gate_head(row, &inp.z[head * D..][..D]);
                    }
                    for (block, x) in dst.iter_mut().zip(row.as_chunks::<32>().0) {
                        *block = quant(x);
                    }
                }
            });
        std::array::from_fn(|t| std::array::from_fn(|i| packed[i / (D / 32)][t][i % (D / 32)]))
    }

    // Keep one 64 KiB recurrent head on the same worker for six prompt positions.
    #[cfg(feature = "runtime")]
    fn temporal_heads(
        &self,
        state: &mut State,
        inputs: &[Input; 6],
        stripe: bool,
        steps: usize,
    ) -> [[qrox::q8::Block; V / 32]; 6] {
        use rayon::prelude::*;
        let zero = qrox::q8::Block {
            scale: [0; 2],
            values: [0; 32],
        };
        let mut packed = [[[zero; D / 32]; 6]; H];
        state
            .0
            .par_chunks_mut(D * D)
            .zip(packed.par_iter_mut())
            .enumerate()
            .for_each(|(head, (rows, blocks))| {
                if stripe {
                    let mut y = [[0.; D]; 6];
                    Self::striped_rows(inputs, head, rows, &mut y, steps);
                    for ((inp, dst), row) in inputs[..steps].iter().zip(blocks).zip(&mut y) {
                        self.gate_head(row, &inp.z[head * D..][..D]);
                        for (block, x) in dst.iter_mut().zip(row.as_chunks::<32>().0) {
                            *block = quant(x);
                        }
                    }
                    return;
                }
                for (inp, dst) in inputs[..steps].iter().zip(blocks) {
                    self.pack_head(inp, head, rows, dst);
                }
            });
        std::array::from_fn(|t| std::array::from_fn(|i| packed[i / (D / 32)][t][i % (D / 32)]))
    }
    // Two value heads share each Q/K pair. Each job owns their history and
    // recurrent state through Q8 packing, with one barrier before ssm_out.
    #[cfg(feature = "runtime")]
    fn pipeline(&self, cache: &mut Cache, x: &[f32; 2048]) -> [f32; 2048] {
        let input = x.as_chunks::<32>().0.iter().map(quant).collect::<Vec<_>>();
        let kernel = crate::parallel::single_kernel();
        let mut ba = [0.; 64];
        assert!(kernel(&self.ba.blocks, &input, &mut ba));
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        let packed = self
            .stripes
            .input
            .enabled
            .then(|| std::array::from_fn(|i| qrox::q8::Single::pack(&input[i])));
        let project = |i: usize| {
            let mut row = [0.; D];
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if let Some(x) = &packed {
                let panels = &self.stripes.input.panels[i * (D / 16)..][..D / 16];
                for (w, o) in panels.iter().zip(row.as_chunks_mut::<16>().0) {
                    w.score(x, o);
                }
                return row;
            }
            let span = D * input.len();
            assert!(kernel(
                &self.qkvz.blocks[i * span..][..span],
                &input,
                &mut row
            ));
            row
        };
        let blocks = self.pair_pipeline(cache, &ba, project);
        let mut out = [0.; 2048];
        self.output_projection(&blocks, &mut out);
        out
    }

    #[cfg(feature = "runtime")]
    fn pair_pipeline(
        &self,
        cache: &mut Cache,
        ba: &[f32; 64],
        project: impl Fn(usize) -> [f32; D] + Sync,
    ) -> [qrox::q8::Block; V / 32] {
        use rayon::prelude::*;
        cache.history.past.resize(8192, [0.; 3]);
        let mut blocks = [qrox::q8::Block {
            scale: [0; 2],
            values: [0; 32],
        }; V / 32];
        let value = |head: usize,
                     h: &mut [[f32; 3]],
                     rows: &mut [f32],
                     dst: &mut [qrox::q8::Block],
                     q: &[f32; D],
                     k: &[f32; D]| {
            let mut v = project(32 + head);
            let z = project(64 + head);
            self.channel(32 + head, &mut v, h);
            let t = ba[head + H] + self.bias[head];
            let g = (t.max(0.) + (-t.abs()).exp().ln_1p()) * self.a[head];
            let mut y = [0.; D];
            State::update_rows::<true>(q, k, &v, g, sigmoid(ba[head]), rows, &mut y);
            self.gate_head(&mut y, &z);
            for (block, x) in dst.iter_mut().zip(y.as_chunks::<32>().0) {
                *block = quant(x);
            }
        };
        // A Q/K pair feeds two value heads. Complete Q/K first so 32
        // independent tasks can each own one V/Z projection and state.
        if cache.pipeline32 {
            let (qkh, vh) = cache.history.past.split_at_mut(32 * D);
            let mut qk = [[0.; D]; 32];
            qk.par_iter_mut()
                .zip_eq(qkh.par_chunks_mut(D))
                .enumerate()
                .for_each(|(i, (row, h))| {
                    *row = project(i);
                    self.channel(i, row, h);
                });
            (
                vh.par_chunks_mut(D),
                cache.state.0.par_chunks_mut(D * D),
                blocks.par_chunks_mut(D / 32),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(head, (h, rows, dst))| {
                    let i = head % 16;
                    value(head, h, rows, dst, &qk[i], &qk[16 + i]);
                });
            return blocks;
        }
        let (qh, rest) = cache.history.past.split_at_mut(16 * D);
        let (kh, rest) = rest.split_at_mut(16 * D);
        let (va, vb) = rest.split_at_mut(16 * D);
        let (sa, sb) = cache.state.0.split_at_mut(16 * D * D);
        let (oa, ob) = blocks.split_at_mut(V / 64);
        (
            qh.par_chunks_mut(D),
            kh.par_chunks_mut(D),
            va.par_chunks_mut(D),
            vb.par_chunks_mut(D),
            sa.par_chunks_mut(D * D),
            sb.par_chunks_mut(D * D),
            oa.par_chunks_mut(D / 32),
            ob.par_chunks_mut(D / 32),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(i, (hq, hk, ha, hb, a, b, da, db))| {
                let mut q = project(i);
                let mut k = project(i + 16);
                self.channel(i, &mut q, hq);
                self.channel(i + 16, &mut k, hk);
                for (head, h, rows, dst) in [(i, ha, a, da), (i + 16, hb, b, db)] {
                    value(head, h, rows, dst, &q, &k);
                }
            });
        blocks
    }
    pub fn step(&self, cache: &mut Cache, x: &[f32; 2048]) -> [f32; 2048] {
        #[cfg(feature = "runtime")]
        if cache.pipeline && !cache.history.serial && crate::parallel::active() {
            return self.pipeline(cache, x);
        }
        let inp = self.prepare(&mut cache.history, x);
        #[cfg(feature = "runtime")]
        if !cache.history.serial && crate::parallel::active() {
            let blocks = self.packed_heads(&mut cache.state, &inp);
            let mut out = [0.; 2048];
            self.output_projection(&blocks, &mut out);
            return out;
        }
        let mut y = cache.state.step::<true>(&inp);
        self.project(&inp, &mut y)
    }

    /// One token per sequence. Only weights are shared across cache slots.
    pub fn step6(&self, caches: &mut [Cache; 6], xs: &[[f32; 2048]; 6]) -> [[f32; 2048]; 6] {
        self.batch6(caches, xs)
    }

    // Keep the exact quantized projections from verification. Reconstruct
    // only the causal recurrence on rejection, independent across layers.
    #[cfg(feature = "runtime")]
    pub(super) fn commit(&self, cache: &mut Cache, before: &mut Cache, keep: usize) {
        let width = if cache.recorded == 0 {
            6 * cache.projected.len()
        } else {
            cache.recorded
        };
        assert!((1..=width).contains(&keep));
        let one_tile = cache.projected.len() == 1 && (2..=6).contains(&width);
        cache.recording = false;
        cache.recorded = 0;
        if !cache.previous.is_empty() {
            before.state.0 = std::mem::take(&mut cache.previous);
        }
        let start = if let Some(history) = cache.first_history.take() {
            assert!(width >= 2);
            before.history.past = history;
            1
        } else {
            0
        };
        if keep < width {
            cache.restore(before);
            let keep = keep - start;
            // Recurrence crosses tile boundaries. Retain only the verified
            // prefix, with no repeated model projections or expert reads.
            if keep == 0 {
                // The saved checkpoint already includes the entire prefix.
            } else if !cache.steps.is_empty() {
                self.recover_lane(cache, keep);
            } else {
                let tiles = std::mem::take(&mut cache.projected);
                for (i, (bas, qkv)) in tiles.iter().take(keep.div_ceil(6)).enumerate() {
                    self.recover(cache, bas, qkv, (keep - 6 * i).min(6));
                }
                cache.projected = tiles;
            }
        }
        cache.steps.clear();
        if one_tile && cache.projected[0].1.len() == 12288 {
            cache.pair_scratch = std::mem::take(&mut cache.projected[0].1);
        }
        cache.projected.clear();
    }

    // Reading one lane directly saves a 192 KiB transpose on first-token
    // rejection. Multiple steps favor contiguous rows on EPYC.
    #[cfg(feature = "runtime")]
    fn recover_lane(&self, cache: &mut Cache, keep: usize) {
        if keep != 1 {
            return self.recover_copied_lane(cache, keep);
        }
        let steps = std::mem::take(&mut cache.steps);
        let step = &steps[0];
        let lane = cache.lane;
        let mut ba = [[0.; 6]; 64];
        for (dst, src) in ba.iter_mut().zip(&step.ba) {
            dst[0] = src[lane];
        }
        cache.history.past.resize(8192, [0.; 3]);
        for (history, row) in cache.history.past[..2048].iter_mut().zip(&step.qkv) {
            *history = [history[1], history[2], row[lane]];
        }
        let read = |row: usize, _: usize| step.qkv[row][lane];
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        let pair = RECOVER_PAIR.get();
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        let pair = false;
        if pair {
            self.recover_columns::<true>(cache, &ba, 1, read);
        } else {
            self.recover_columns::<false>(cache, &ba, 1, read);
        }
        cache.steps = steps;
    }

    #[cfg(feature = "runtime")]
    fn recover_copied_lane(&self, cache: &mut Cache, keep: usize) {
        // Materialize only the prefix of the lane that needs replay.
        let mut ba = [[0.; 6]; 64];
        let mut qkv = vec![[0.; 6]; 8192];
        for start in (0..keep).step_by(6) {
            let n = (keep - start).min(6);
            for (t, step) in cache.steps[start..start + n].iter().enumerate() {
                for (dst, src) in ba.iter_mut().zip(&step.ba) {
                    dst[t] = src[cache.lane];
                }
                for (dst, src) in qkv.iter_mut().zip(&step.qkv) {
                    dst[t] = src[cache.lane];
                }
            }
            self.recover(cache, &ba, &qkv, n);
        }
    }

    // Verification already consumed the readout. Only convolution history
    // and the recurrent matrix survive rejection. Keep each state row hot
    // through the accepted prefix, without materializing Q, Z or readouts.
    #[cfg(feature = "runtime")]
    fn recover(&self, before: &mut Cache, bas: &[[f32; 6]; 64], qkv: &[[f32; 6]], keep: usize) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if RECOVER_PAIR.get() {
            return self.recover_impl::<true>(before, bas, qkv, keep);
        }
        self.recover_impl::<false>(before, bas, qkv, keep);
    }

    #[cfg(feature = "runtime")]
    fn recover_impl<const PAIR: bool>(
        &self,
        before: &mut Cache,
        bas: &[[f32; 6]; 64],
        qkv: &[[f32; 6]],
        keep: usize,
    ) {
        assert!((1..=6).contains(&keep));
        before.history.past.resize(8192, [0.; 3]);
        let (qh, _) = before.history.past.split_at_mut(2048);
        for (history, projected) in qh.iter_mut().zip(qkv) {
            if keep >= 3 {
                history.copy_from_slice(&projected[keep - 3..keep]);
            } else {
                history.copy_within(keep.., 0);
                history[3 - keep..].copy_from_slice(&projected[..keep]);
            }
        }
        self.recover_columns::<PAIR>(before, bas, keep, |row, t| qkv[row][t]);
    }

    #[cfg(feature = "runtime")]
    #[inline(always)]
    fn recover_columns<const PAIR: bool>(
        &self,
        before: &mut Cache,
        bas: &[[f32; 6]; 64],
        keep: usize,
        read: impl Fn(usize, usize) -> f32,
    ) {
        let rest = &mut before.history.past[2048..];
        let (kh, vh) = rest.split_at_mut(2048);
        for pair in 0..16 {
            let mut keys = [[0.; D]; 6];
            let offset = pair * D;
            for (t, key) in keys[..keep].iter_mut().enumerate() {
                *key = std::array::from_fn(|j| read(2048 + offset + j, t));
                self.channel(16 + pair, key, &mut kh[offset..][..D]);
            }
            for head in [pair, pair + 16] {
                let offset = head * D;
                let mut values = [[0.; D]; 6];
                let mut decay = [0.; 6];
                let mut beta = [0.; 6];
                for (t, v) in values[..keep].iter_mut().enumerate() {
                    *v = std::array::from_fn(|j| read(4096 + offset + j, t));
                    self.channel(32 + head, v, &mut vh[offset..][..D]);
                    let a = bas[head + H][t] + self.bias[head];
                    decay[t] = ((a.max(0.) + (-a.abs()).exp().ln_1p()) * self.a[head]).exp();
                    beta[t] = sigmoid(bas[head][t]);
                }
                let rows = &mut before.state.0[offset * D..][..D * D];
                #[cfg(qrox_blood)]
                if blood_recovery() {
                    recover_blood(rows, &keys, &values, &decay, &beta, keep);
                    continue;
                }
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                if PAIR {
                    recover_pair(rows, &keys, &values, &decay, &beta, keep);
                    continue;
                }
                recover_rust(rows, &keys, &values, &decay, &beta, keep);
            }
        }
    }

    #[cfg(all(test, feature = "runtime"))]
    fn recover_reference(
        &self,
        before: &mut Cache,
        bas: &[[f32; 6]; 64],
        qkv: &[[f32; 6]],
        keep: usize,
    ) {
        let serial = before.history.serial;
        before.history.serial = true;
        for i in 0..keep {
            let input = self.convolve(
                &mut before.history,
                bas.map(|a| a[i]),
                qkv.iter().map(|a| a[i]).collect(),
            );
            before.state.update::<true, false>(&input);
        }
        before.history.serial = serial;
    }

    fn projection6(&self, input: bool, x: &[qrox::q8::Block], y: &mut [[f32; 6]]) {
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if self.stripes.six != 0 {
            if input && self.stripes.input.enabled {
                return if self.stripes.six == 2 {
                    if crate::parallel::GDN_ALIGN6.get() {
                        self.stripes.input.project6_aligned::<2>(x, y)
                    } else {
                        self.stripes.input.project6::<2>(x, y)
                    }
                } else {
                    self.stripes.input.project6::<4>(x, y)
                };
            }
            if !input && self.stripes.output.enabled {
                return if self.stripes.six == 2 {
                    if crate::parallel::GDN_ALIGN6.get() {
                        self.stripes.output.project6_aligned::<2>(x, y)
                    } else {
                        self.stripes.output.project6::<2>(x, y)
                    }
                } else {
                    self.stripes.output.project6::<4>(x, y)
                };
            }
        }
        let m = if input { &self.qkvz } else { &self.out };
        assert!(matvec6(&m.blocks, x, y));
    }

    // The recovery journal always stores six columns. Complete only the
    // live prefix and leave the unused suffix zeroed for the causal scan.
    fn project_live(&self, input: bool, x: &[qrox::q8::Block], y: &mut [[f32; 6]], live: usize) {
        #[cfg(feature = "runtime")]
        if live == 2 {
            if let Some(mut stats) = PAIR_PROFILE.get() {
                let start = Instant::now();
                self.project_live_inner(input, x, y, live);
                let slot = &mut stats[usize::from(!input)];
                slot.1 += start.elapsed();
                slot.0 += 1;
                PAIR_PROFILE.set(Some(stats));
                return;
            }
        }
        self.project_live_inner(input, x, y, live)
    }

    fn project_live_inner(
        &self,
        input: bool,
        x: &[qrox::q8::Block],
        y: &mut [[f32; 6]],
        live: usize,
    ) {
        #[cfg(feature = "runtime")]
        if live < 6 {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if (3..=5).contains(&live) && self.stripes.six != 0 && self.stripes.short_panel {
                if input && self.stripes.input.enabled {
                    if PAIR_PROFILE.get().is_some() {
                        let mut calls = SHORT_CALLS.get();
                        calls[live - 3] += 1;
                        SHORT_CALLS.set(calls);
                    }
                    return self.stripes.input.project_prefix(x, y, live);
                }
                if !input && self.stripes.output.enabled {
                    return self.stripes.output.project_prefix(x, y, live);
                }
            }
            #[cfg(all(
                target_arch = "x86_64", target_feature = "avx512vnni",
                target_feature = "avx512vl", target_feature = "f16c", target_feature = "fma"
            ))]
            if live == 2 && self.stripes.six != 0 && self.stripes.pair_rows != 0 {
                if input && self.stripes.input.enabled {
                    return if self.stripes.pair_lanes {
                        self.stripes.input.project2::<true, true>(x, y)
                    } else if self.stripes.pair_rows == 16 {
                        self.stripes.input.project2::<true, false>(x, y)
                    } else {
                        self.stripes.input.project2::<false, false>(x, y)
                    };
                }
                if !input && self.stripes.output.enabled {
                    return if self.stripes.pair_lanes {
                        self.stripes.output.project2::<true, true>(x, y)
                    } else if self.stripes.pair_rows == 16 {
                        self.stripes.output.project2::<true, false>(x, y)
                    } else {
                        self.stripes.output.project2::<false, false>(x, y)
                    };
                }
            }
            let w = if input {
                &self.qkvz.blocks
            } else {
                &self.out.blocks
            };
            if !w.is_empty() {
                if self.direct_prefix(live) {
                    if live == 2 && PAIR_PROFILE.get().is_some() {
                        DIRECT_CALLS.set(DIRECT_CALLS.get() + 1);
                    }
                    #[cfg(all(
                        target_arch = "x86_64", target_feature = "avx512vnni",
                        target_feature = "avx512vl", target_feature = "f16c", target_feature = "fma"
                    ))]
                    if live == 2 && crate::parallel::GDN_PAIR_ROWS.get() == 564 {
                        let packed = &self.stripes.shifted[usize::from(!input)];
                        if !packed.is_empty() {
                            if PAIR_PROFILE.get().is_some() { SHIFT_CALLS.set(SHIFT_CALLS.get() + 1); }
                            return crate::panel::shifted_pair(packed, x, y, input);
                        }
                    }
                    return crate::parallel::project_prefix(w, x, y, live);
                }
                fn project<const N: usize>(
                    w: &[qrox::q8::Block],
                    x: &[qrox::q8::Block],
                    y: &mut [[f32; 6]],
                ) {
                    let mut rows = vec![[0.; N]; y.len()];
                    assert!(crate::parallel::matvec_tail(
                        w,
                        &x[..x.len() / 6 * N],
                        &mut rows
                    ));
                    for (dst, row) in y.iter_mut().zip(rows) {
                        dst[..N].copy_from_slice(&row);
                    }
                }
                return match live {
                    2 => project::<2>(w, x, y),
                    3 => project::<3>(w, x, y),
                    4 => project::<4>(w, x, y),
                    5 => project::<5>(w, x, y),
                    _ => unreachable!(),
                };
            }
        }
        debug_assert!((2..=6).contains(&live));
        self.projection6(input, x, y)
    }

    // One cache means six successive positions in the same sequence.
    pub fn batch6(&self, caches: &mut [Cache], xs: &[[f32; 2048]; 6]) -> [[f32; 2048]; 6] {
        assert!(matches!(caches.len(), 1 | 6));
        self.mapped6(caches, xs, None, 6)
    }

    // Ragged prefill shares projections across sequences but must advance
    // repeated slots in token order. Never use this layout for draft replay.
    pub(super) fn mapped6(
        &self,
        caches: &mut [Cache],
        xs: &[[f32; 2048]; 6],
        slots: Option<&[usize]>,
        live: usize,
    ) -> [[f32; 2048]; 6] {
        self.mapped_steps(caches, xs, slots, live, live)
    }

    #[cfg(feature = "runtime")]
    fn direct_prefix(&self, live: usize) -> bool {
        (2..=5).contains(&live)
            && crate::parallel::GDN_PREFIX.get()
            && crate::parallel::TAIL_ROWS.get()[live - 2] == 0
            && !self.qkvz.blocks.is_empty()
            && !self.out.blocks.is_empty()
    }

    #[cfg(feature = "runtime")]
    fn short_inputs(&self, live: usize) -> bool {
        // A short BA and QKVZ input is safe only when neither projection
        // can fall back to a six-column matrix read after raw release.
        #[cfg(all(
            target_arch = "x86_64", target_feature = "avx512vnni",
            target_feature = "avx512vl", target_feature = "f16c", target_feature = "fma"
        ))]
        if self.stripes.short_panel && self.stripes.six != 0
            && self.stripes.input.enabled && self.stripes.output.enabled
            && crate::parallel::GDN_PREFIX.get()
            && ((live == 2 && self.stripes.pair_rows != 0) || (3..=5).contains(&live))
        {
            return true;
        }
        self.direct_prefix(live)
    }

    // Keep the journal layout independent from the recurrent scan width.
    // The comparison benchmark can still run six steps with live projections.
    fn mapped_steps(
        &self,
        caches: &mut [Cache],
        xs: &[[f32; 2048]; 6],
        slots: Option<&[usize]>,
        live: usize,
        steps: usize,
    ) -> [[f32; 2048]; 6] {
        assert!((live..=6).contains(&steps));
        assert!(live == 6 || ((2..6).contains(&live) && slots.is_none() && caches.len() == 1));
        #[cfg(feature = "runtime")]
        if slots.is_some() {
            assert!(caches.iter().all(|c| !c.recording));
        }
        let sequential = slots.is_none() && caches.len() == 1;
        #[cfg(feature = "runtime")]
        if steps < 6 && caches[0].recording {
            // A shortened single-sequence draft occupies exactly one tile.
            // Both history and state stop at steps, so commit can retain
            // them if every live position is accepted.
            assert!(caches[0].projected.is_empty() && caches[0].recorded == 0);
            caches[0].recorded = steps;
        }
        #[cfg(feature = "runtime")]
        let columns = if steps == live && self.short_inputs(live) {
            live
        } else {
            6
        };
        #[cfg(not(feature = "runtime"))]
        let columns = 6;
        let blocks = xs[..columns]
            .as_flattened()
            .as_chunks::<32>()
            .0
            .iter()
            .map(quant)
            .collect::<Vec<_>>();
        let mut bas = [[0.; 6]; 64];
        // Projection overwrites every live column. The convolution and
        // rollback only advance through the live prefix, even across widths.
        // Keep at most one allocation per cache, including full tiles.
        #[cfg(feature = "runtime")]
        let recycle = sequential
            && (2..=6).contains(&steps)
            && caches[0].projected.is_empty()
            && caches[0].recording
            && INPUT_PAIR.get()
            && REUSE_PAIR.get()
            && (caches[0].temporal || !caches[0].previous.is_empty())
            && !caches[0].history.serial
            && crate::parallel::active();
        #[cfg(feature = "runtime")]
        let mut qkvzs = if recycle && !caches[0].pair_scratch.is_empty() {
            if PAIR_PROFILE.get().is_some() {
                PAIR_REUSES.set(PAIR_REUSES.get() + 1);
            }
            std::mem::take(&mut caches[0].pair_scratch)
        } else {
            vec![[0.; 6]; 12288]
        };
        #[cfg(not(feature = "runtime"))]
        let mut qkvzs = vec![[0.; 6]; 12288];
        let project_inputs = |ba: &mut [[f32; 6]; 64], qkv: &mut [[f32; 6]]| {
            #[cfg(feature = "runtime")]
            if columns < 6 {
                if columns == 2 && JOIN_BA.get() && crate::parallel::active()
                    && crate::parallel::GDN_PAIR_ROWS.get() == 0
                {
                    // The small BA projection has no dependency on QKVZ. Keep
                    // QKVZ on the calling worker with its projection settings.
                    BA_JOINS.set(BA_JOINS.get() + 1);
                    rayon::join(
                        || self.project_live(true, &blocks, qkv, live),
                        || assert!(qrox::q8::matvec_prefix::<2, 6>(&self.ba.blocks, &blocks, ba)),
                    );
                    return;
                }
                crate::parallel::project_prefix(&self.ba.blocks, &blocks, ba, live);
                return self.project_live(true, &blocks, qkv, live);
            }
            assert!(matvec6(&self.ba.blocks, &blocks, ba));
            self.project_live(true, &blocks, qkv, live);
        };
        #[cfg(feature = "runtime")]
        // A partial projection must never populate a whole-tile memo.
        if live < 6 {
            project_inputs(&mut bas, &mut qkvzs);
        } else if let Some(mut memo) = caches[0]
            .history
            .memo
            .as_ref()
            .and_then(|m| m.try_lock().ok())
        {
            memo.six(&blocks, &mut bas, &mut qkvzs, project_inputs);
        } else {
            project_inputs(&mut bas, &mut qkvzs);
        }
        #[cfg(not(feature = "runtime"))]
        project_inputs(&mut bas, &mut qkvzs);
        #[cfg(feature = "runtime")]
        let record = |i: usize, cache: &mut Cache| {
            // Six independent sequences arrive column-wise, one time step
            // per call. Save the same layout as a single temporal tile.
            if !sequential && cache.recording {
                cache.record_column(i, &bas, &qkvzs);
            }
        };
        #[cfg(feature = "runtime")]
        let first_direct =
            sequential && !caches[0].previous.is_empty() && caches[0].projected.is_empty();
        // Only the first tile starts from the frozen checkpoint. Each later
        // tile must consume the recurrent state produced by its predecessor.
        #[cfg(feature = "runtime")]
        if sequential
            && (caches[0].temporal || first_direct)
            && !caches[0].history.serial
            && crate::parallel::active()
        {
            let start = (matches!(steps, 2 | 3) && PAIR_PROFILE.get().is_some()).then(Instant::now);
            // Only the short input path accepts QKV without Z. Borrow the
            // strided gates until the state workers finish, before journaling.
            let short = match steps {
                2 | 3 => INPUT_PAIR.get(),
                #[cfg(test)]
                4 | 5 => INPUT_LONG.get(),
                _ => false,
            };
            let (rows, gates) = if first_direct && short && BORROW_Z.get()
            {
                BORROW_Z_CALLS.set(BORROW_Z_CALLS.get() + 1);
                let (rows, z) = qkvzs.split_at(8192);
                (rows, Some(z))
            } else {
                (qkvzs.as_slice(), None)
            };
            let inputs = self.temporal_inputs(&mut caches[0].history, &bas, rows, steps);
            if let Some(start) = start {
                let mut stats = PAIR_PROFILE.get().unwrap();
                let conv = &mut stats[steps + 1];
                conv.1 += start.elapsed();
                conv.0 += 1;
                PAIR_PROFILE.set(Some(stats));
            }
            let packed = if !first_direct {
                self.temporal_heads(&mut caches[0].state, &inputs, caches[0].stripe, steps)
            } else {
                let start = (steps == 2 && PAIR_PROFILE.get().is_some()).then(Instant::now);
                let packed = self.direct_heads_z(&mut caches[0], &inputs, steps, gates);
                if let Some(start) = start {
                    let mut stats = PAIR_PROFILE.get().unwrap();
                    stats[2].1 += start.elapsed();
                    stats[2].0 += 1;
                    PAIR_PROFILE.set(Some(stats));
                }
                packed
            };

            if short && REUSE_CONV.get() {
                CONV_ROWS.with(|pool| {
                    for (slot, input) in pool.iter().zip(inputs).take(steps) {
                        slot.set(input.qkv);
                    }
                });
            }
            #[cfg(feature = "runtime")]
            if sequential && caches[0].recording {
                // Keep the gate initialized only for the reusable pair buffer.
                if !recycle {
                    qkvzs.truncate(8192);
                }
                caches[0].projected.push((bas, qkvzs));
            }
            return self.output6(packed.as_flattened(), live);
        }
        let project = |(i, cache): (usize, &mut Cache)| {
            #[cfg(feature = "runtime")]
            {
                record(i, cache);
                if !sequential
                    && cache.pipeline6
                    && !cache.history.serial
                    && crate::parallel::active()
                {
                    // Gather only the current 128 channels directly into the
                    // worker's scratch space, without a per-sequence transpose.
                    return self.pair_pipeline(cache, &bas.map(|row| row[i]), |head| {
                        let rows = &qkvzs[head * D..][..D];
                        std::array::from_fn(|j| rows[j][i])
                    });
                }
            }
            let inp = self.convolve(
                &mut cache.history,
                bas.map(|row| row[i]),
                qkvzs.iter().map(|row| row[i]).collect(),
            );
            #[cfg(feature = "runtime")]
            if !cache.history.serial && crate::parallel::active() {
                if cache.recorded == 1 + usize::from(cache.first_history.is_some())
                    && !cache.previous.is_empty()
                {
                    return self.direct_heads(cache, &[inp], 1)[0];
                }
                return self.packed_heads(&mut cache.state, &inp);
            }
            let mut y = if sequential {
                cache.state.step::<true>(&inp)
            } else {
                cache.state.update::<true, false>(&inp)
            };
            self.gate(&inp, &mut y);
            let chunks = y.as_chunks::<32>().0;
            std::array::from_fn::<_, { V / 32 }, _>(|j| quant(&chunks[j]))
        };
        let packed: Vec<_> = if let Some(order) = slots {
            assert!((1..=6).contains(&order.len()));
            let mut packed = Vec::with_capacity(6);
            for (i, &slot) in order.iter().enumerate() {
                packed.push(project((i, &mut caches[slot])));
            }
            // Only the output projection needs all six columns.
            packed.resize(6, packed[0]);
            packed
        } else if sequential {
            let mut packed: Vec<_> = (0..steps).map(|i| project((i, &mut caches[0]))).collect();
            packed.resize(6, packed[0]);
            packed
        } else {
            #[cfg(feature = "runtime")]
            if crate::parallel::active() {
                use rayon::prelude::*;
                caches.par_iter_mut().enumerate().map(project).collect()
            } else {
                caches.iter_mut().enumerate().map(project).collect()
            }
            #[cfg(not(feature = "runtime"))]
            {
                caches.iter_mut().enumerate().map(project).collect()
            }
        };
        #[cfg(feature = "runtime")]
        if sequential && caches[0].recording {
            // The output gate is not needed for state recovery.
            qkvzs.truncate(8192);
            caches[0].projected.push((bas, qkvzs));
        } else if !sequential && caches.iter().any(|c| c.needs_step()) {
            // Share each step across lanes. Only a full acceptance keeps
            // the final step, and it already has the correct live state.
            qkvzs.truncate(8192);
            let step = std::sync::Arc::new(ProjectionStep {
                ba: bas,
                qkv: qkvzs.into_boxed_slice(),
            });
            for c in caches.iter_mut().filter(|c| c.needs_step()) {
                c.steps.push(step.clone());
            }
        }

        self.output6(packed.as_flattened(), live)
    }

    fn output6(&self, packed: &[qrox::q8::Block], live: usize) -> [[f32; 2048]; 6] {
        let mut out = [[0.; 6]; 2048];
        self.project_live(false, packed, &mut out, live);
        std::array::from_fn(|i| std::array::from_fn(|j| out[j][i]))
    }
}
pub fn profile6(r: &mut (impl Read + Seek), idx: &Index, layer: u32) -> io::Result<()> {
    let w = Layer::load(idx, r, layer)?;
    let mut serial: [Cache; 6] = Default::default();
    let mut batch: [Cache; 6] = Default::default();
    let mut times: [Vec<_>; 2] = Default::default();
    let mut y = [[[0.; 2048]; 6]; 2];
    for t in 0..35 {
        let xs = std::array::from_fn(|i| sample(6 * t + i));
        for i in [t % 2, 1 - t % 2] {
            let start = Instant::now();
            y[i] = if i == 0 {
                std::array::from_fn(|j| w.step(&mut serial[j], black_box(&xs[j])))
            } else {
                w.step6(&mut batch, black_box(&xs))
            };
            if t >= 2 {
                times[i].push(start.elapsed())
            }
        }
        assert!(y[0].as_flattened().iter().all(|v| v.is_finite()));
        assert!(y[0] == y[1], "output mismatch layer={layer} step={t}");
    }
    for (a, b) in serial.iter().zip(&batch) {
        assert!(
            a.state.0 == b.state.0 && a.history.past == b.history.past,
            "cache mismatch layer={layer}"
        );
    }
    let [separate, shared] = times.map(|mut v| {
        v.sort();
        v[16].as_secs_f64() * 1e6
    });
    println!(
        "layer={layer} separate_us={separate:.2} shared_us={shared:.2} speedup={:.3}",
        separate / shared
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_keys_independent_value_heads_and_decay() {
        let mut s = State::default();
        let mut x = Input {
            qkv: vec![0.; 8192],
            g: [0.; H],
            beta: [1.; H],
            z: vec![],
        };
        x.qkv[3] = 1.;
        x.qkv[2048 + 3] = 1.;
        x.qkv[4096] = 2.;
        x.qkv[4096 + 16 * D] = 4.;
        let y = s.step::<true>(&x);
        assert_eq!(y[0], 2. / (D as f32).sqrt());
        assert_eq!(y[16 * D], 4. / (D as f32).sqrt());
        assert_eq!(y.iter().filter(|v| **v != 0.).count(), 2);
        x.beta.fill(0.);
        x.g[16] = 0.5f32.ln();
        let z = s.step::<true>(&x);
        assert_eq!(z[0], y[0]);
        assert_eq!(z[16 * D], y[0]);
        x.beta[0] = 0.5;
        x.qkv[4096] = 6.;
        assert_eq!(s.step::<true>(&x)[0], y[16 * D]);
    }
    #[test]
    fn impulse_tracks_convolution_history_and_sigmoid_output_gate() {
        use qrox::q8::Block;
        let matrix = |width, rows| Matrix {
            width,
            rows,
            blocks: crate::gguf::Blocks::Owned(vec![
                Block {
                    scale: 0x3c00u16.to_le_bytes(),
                    values: [0; 32]
                };
                width / 32 * rows
            ]),
        };
        let mut layer = Layer {
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            stripes: Default::default(),
            qkvz: matrix(2048, 12288),
            ba: matrix(2048, 64),
            out: matrix(4096, 2048),
            conv: vec![0.; 8192 * 4],
            bias: vec![0.; H],
            a: vec![-1.; H],
            norm: vec![1.; D],
        };
        for channel in [0, 2048, 4096] {
            layer.qkvz.blocks.make_mut()[channel * 64].values[0] = 1;
            layer.conv[channel * 4..channel * 4 + 4].copy_from_slice(&[4., 3., 2., 1.]);
        }
        layer.out.blocks.make_mut()[0].values[0] = 1;
        let mut hist = History::default();
        let mut x = [0.; 2048];
        x[0] = 127.;
        for expected in [127., 254., 381., 508., 0.] {
            let inp = layer.prepare(&mut hist, &x);
            x[0] = 0.;
            assert_eq!(inp.qkv[4096], expected);
            assert!((inp.qkv[0] - if expected > 0. { 1. } else { 0. }).abs() < 1e-6);
            assert_eq!(inp.qkv[2048], inp.qkv[0]);
            assert_eq!(inp.beta[0], 0.5);
            assert_eq!(inp.g[0], -std::f32::consts::LN_2);
            let mut y = [1.; V];
            let out = layer.project(&inp, &mut y);
            assert!((out[0] - 0.5).abs() < 0.001);
            assert!(out[1..].iter().all(|&v| v == 0.));
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn parallel_heads_preserve_state_and_readout() {
    let mut serial = State::default();
    let mut parallel = serial.clone();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for t in 0..3 {
        let x = Input {
            qkv: (0..4).flat_map(|j| sample(t * 4 + j)).collect(),
            g: std::array::from_fn(|i| -(i as f32) * 0.05),
            beta: std::array::from_fn(|i| i as f32 / 32.),
            z: vec![],
        };
        let expected = serial.step::<true>(&x);
        let got = pool.install(|| parallel.step::<true>(&x));
        assert_eq!(got, expected);
        assert_eq!(parallel.0, serial.0);
    }
}

#[cfg(all(test, feature = "runtime"))]
fn synthetic_layer() -> Layer {
    let empty = || Matrix {
        width: 0,
        rows: 0,
        blocks: Default::default(),
    };
    Layer {
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        stripes: Default::default(),
        qkvz: empty(),
        ba: empty(),
        out: empty(),
        conv: (0..16).flat_map(sample).collect(),
        bias: vec![0.1; H],
        a: vec![-0.5; H],
        norm: sample(20)[..D].to_vec(),
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "compare live convolution widths on synthetic projected rows"]
fn profile_live_convolution() {
    let layer = synthetic_layer();
    let bas = std::array::from_fn(|i| std::array::from_fn(|t| sample(t)[i]));
    let raw: Vec<_> = (0..36).flat_map(sample).collect();
    let projected = raw.as_chunks::<6>().0;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        for window in [false, true] {
            WINDOW6.set(window);
            for steps in 2..=5 {
                let mut histories: [History; 2] = Default::default();
                let mut times: [Vec<u128>; 2] = Default::default();
                for round in 0..112 {
                    for m in [round % 2, 1 - round % 2] {
                        INPUT_PAIR.set(m == 1);
                        INPUT_LONG.set(m == 1);
                        let now = Instant::now();
                        let inputs = layer.temporal_inputs(
                            &mut histories[m], &bas, black_box(projected), steps,
                        );
                        drop(black_box(inputs));
                        if round >= 12 {
                            times[m].push(now.elapsed().as_nanos());
                        }
                    }
                    assert_eq!(histories[0].past, histories[1].past);
                }
                let [full, live] = times.map(|mut t| {
                    t.sort_unstable();
                    t[t.len() / 2]
                });
                eprintln!("conv window={window} steps={steps} full_ns={full} live_ns={live}");
            }
        }
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn fused_convolution_and_packing_match_each_step() {
    let layer = synthetic_layer();
    let mut serial = Cache::default();
    let mut fused = Cache::default();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    // Four tiles exercise both the cold start and history carried over a boundary.
    for tile in 0..4 {
        let bas = std::array::from_fn(|i| std::array::from_fn(|t| sample(tile * 6 + t)[i]));
        let rows: Vec<_> = (0..36).flat_map(|j| sample(36 * tile + j)).collect();
        let before = serial.clone();
        let projected: Vec<[f32; 6]> = rows.as_chunks::<6>().0.to_vec();
        pool.broadcast(|_| {
            WINDOW6.set(tile % 2 == 1);
            KEEP_SIX.set(tile >= 2);
            PREFETCH_SIX.set(tile == 3);
        });
        let (packed, prefix) = pool.install(|| {
            let inputs = layer.temporal_inputs(&mut fused.history, &bas, &projected, 6);
            let packed = layer.temporal_heads(&mut fused.state, &inputs, tile != 0, 6);
            let mut draft = Cache {
                previous: before.state.0.clone(),
                ..Cache::default()
            };
            draft.state.0.fill(f32::NAN);
            let direct = layer.direct_heads(&mut draft, &inputs, 6);
            assert!(draft.state.0 == fused.state.0);
            for (a, b) in direct.iter().flatten().zip(packed.iter().flatten()) {
                assert_eq!(a.scale, b.scale);
                assert_eq!(a.values, b.values);
            }
            // Each tile exercises a different live width, with the same
            // checkpoint as the full scan and no writes to the suffix.
            let window = WINDOW6.get();
            let use_pair = INPUT_PAIR.get();
            let use_long = INPUT_LONG.get();
            for width in 2..=5 {
                INPUT_LONG.set(false);
                INPUT_PAIR.set(false);
                WINDOW6.set(false);
                let mut full_history = before.history.clone();
                let expected = layer.temporal_inputs(&mut full_history, &bas, &projected, width);
                let mut reused = projected.clone();
                for row in &mut reused {
                    row[width..].fill(f32::NAN);
                }
                INPUT_PAIR.set(true);
                INPUT_LONG.set(true);
                for fused in [false, true] {
                    WINDOW6.set(fused);
                    let mut pair_history = before.history.clone();
                    let pair = layer.temporal_inputs(&mut pair_history, &bas, &reused, width);
                    assert_eq!(pair_history.past, full_history.past);
                    let (rows, z) = reused.split_at(8192);
                    let mut borrowed_history = before.history.clone();
                    // A reused row contains a previous layer's activations. Poison
                    // every lane to catch a partial overwrite in either window mode.
                    let prior = REUSE_CONV.replace(true);
                    let mut buffers = [std::ptr::null(); 5];
                    CONV_ROWS.with(|pool| {
                        for i in 0..width {
                            let row = vec![f32::NAN; 8192];
                            buffers[i] = row.as_ptr();
                            pool[i].set(row);
                        }
                    });
                    let short = layer.temporal_inputs(&mut borrowed_history, &bas, rows, width);
                    REUSE_CONV.set(prior);
                    for i in 0..width {
                        assert_eq!(short[i].qkv.as_ptr(), buffers[i]);
                        assert_eq!(short[i].qkv, expected[i].qkv);
                    }
                    assert_eq!(borrowed_history.past, full_history.past);
                    assert!(short.iter().all(|input| input.z.is_empty()));
                    let reference = layer.direct_heads(&mut draft, &pair, width);
                    let state = draft.state.0.clone();
                    draft.state.0.fill(f32::NAN);
                    let actual = layer.direct_heads_z(&mut draft, &short, width, Some(z));
                    assert_eq!(state, draft.state.0);
                    for (a, b) in reference.iter().flatten().zip(actual.iter().flatten()) {
                        assert_eq!(a.scale, b.scale);
                        assert_eq!(a.values, b.values);
                    }
                    for (actual, reference) in pair[..width].iter().zip(&expected) {
                        assert_eq!(actual.qkv, reference.qkv);
                        assert_eq!(actual.z, reference.z);
                        assert_eq!(actual.g, reference.g);
                        assert_eq!(actual.beta, reference.beta);
                    }
                    assert!(
                        pair[width..]
                            .iter()
                            .all(|x| x.z.is_empty() && x.qkv.is_empty())
                    );
                }
            }
            WINDOW6.set(window);
            INPUT_PAIR.set(use_pair);
            INPUT_LONG.set(use_long);
            // Exercise both cold and carried checkpoints. Compare every
            // state bit and every packed block, including the unused suffix.
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            {
                WINDOW6.set(true);
                let pair = layer.input_short::<2>(&mut before.history.clone(), &bas, &projected);
                WINDOW6.set(window);
                let reference = layer.direct_heads(&mut draft, &pair, 2);
                let state = draft.state.0.clone();
                draft.state.0.fill(f32::NAN);
                FIXED_TWO.set(true);
                let fixed = layer.direct_heads(&mut draft, &pair, 2);
                FIXED_TWO.set(false);
                assert!(draft.state.0.iter().zip(&state).all(|(a, b)| {
                    a.is_finite() && a.to_bits() == b.to_bits()
                }));
                for (a, b) in fixed.iter().flatten().zip(reference.iter().flatten()) {
                    assert_eq!(a.scale, b.scale);
                    assert_eq!(a.values, b.values);
                }
            }
            INPUT_PAIR.set(true);
            let steps = tile + 2;
            let mut prefix = before.clone();
            // A shorter verification may reuse a buffer from a longer one.
            // Poison all stale columns, including the gate projection.
            let mut reused = projected.clone();
            for row in &mut reused {
                row[steps..].fill(f32::NAN);
            }
            let inputs = layer.temporal_inputs(&mut prefix.history, &bas, &reused, steps);
            let short = layer.temporal_heads(&mut prefix.state, &inputs, tile != 0, steps);
            draft.state.0.fill(f32::NAN);
            let short_direct = layer.direct_heads(&mut draft, &inputs, steps);
            assert!(draft.state.0 == prefix.state.0);
            for result in [&short, &short_direct] {
                for (a, b) in result[..steps]
                    .iter()
                    .flatten()
                    .zip(packed.iter().flatten())
                {
                    assert_eq!(a.scale, b.scale);
                    assert_eq!(a.values, b.values);
                }
                assert!(result[steps..]
                    .iter()
                    .flatten()
                    .all(|b| b.scale == [0; 2] && b.values == [0; 32]));
            }
            (packed, prefix)
        });
        for (t, blocks) in packed.iter().enumerate() {
            let inp = layer.convolve(
                &mut serial.history,
                bas.map(|r| r[t]),
                projected.iter().map(|r| r[t]).collect(),
            );
            let mut y = serial.state.step::<true>(&inp);
            if t + 1 == tile + 2 {
                assert!(serial.state.0 == prefix.state.0);
                assert!(serial.history.past == prefix.history.past);
            }
            for width in (t + 2)..=6 {
                let mut rejected = fused.clone();
                let mut rows = projected.clone();
                for row in &mut rows {
                    row[width..].fill(f32::NAN);
                }
                let allocation = rows.as_ptr();
                rejected.recorded = width;
                rejected.projected.push((bas, rows));
                layer.commit(&mut rejected, &mut before.clone(), t + 1);
                assert_eq!(rejected.pair_scratch.as_ptr(), allocation);
                assert_eq!(serial.history.past, rejected.history.past);
                assert_eq!(serial.state.0, rejected.state.0);
            }
            for direct in [false, true] {
                let mut recovered = fused.clone();
                recovered.projected.push((bas, projected.clone()));
                let mut saved = before.clone();
                if direct {
                    recovered.previous = std::mem::take(&mut saved.state.0);
                }
                layer.commit(&mut recovered, &mut saved, t + 1);
                assert!(recovered.previous.is_empty());
                assert_eq!(saved.state.0.len(), before.state.0.len());
                assert_eq!(serial.history.past, recovered.history.past);
                assert_eq!(serial.state.0, recovered.state.0);
            }
            layer.gate(&inp, &mut y);
            for (a, b) in blocks.iter().zip(y.as_chunks::<32>().0.iter().map(quant)) {
                assert_eq!(a.scale, b.scale);
                assert_eq!(a.values, b.values);
            }
        }
        assert_eq!(serial.history.past, fused.history.past);
        assert_eq!(serial.state.0, fused.state.0);
    }
    for t in 0..7 {
        let ba = sample(t)[..64].try_into().unwrap();
        let x: Vec<_> = (0..6).flat_map(|j| sample(6 * t + j)).collect();
        let inp = layer.convolve(&mut serial.history, ba, x.clone());
        let mut y = serial.state.step::<true>(&inp);
        layer.gate(&inp, &mut y);
        let got = pool.install(|| {
            let z = layer.convolve(&mut fused.history, ba, x);
            assert_eq!(inp.qkv, z.qkv);
            layer.packed_heads(&mut fused.state, &z)
        });
        for (a, b) in got.iter().zip(y.as_chunks::<32>().0.iter().map(quant)) {
            assert_eq!(a.scale, b.scale);
            assert_eq!(a.values, b.values);
        }
        assert_eq!(serial.history.past, fused.history.past);
        assert_eq!(serial.state.0, fused.state.0);
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD and release build for timings"]
fn profile_fusion() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    for layer in [0, 17, 38] {
        let m = Layer::load(&idx, &mut r, layer).unwrap();
        pool.install(|| {
            for mode in [
                "pipeline",
                "single",
                "prompt",
                "six",
                "temporal",
                "pipeline6",
                "stripe",
            ] {
                let mut caches: [[Cache; 6]; 2] = Default::default();
                for c in &mut caches[0] {
                    c.set_fusion(matches!(
                        mode,
                        "temporal" | "pipeline" | "pipeline6" | "stripe"
                    ));
                }
                for c in &mut caches[1] {
                    c.pipeline6 = mode == "pipeline6";
                }
                caches[1][0].pipeline = mode == "pipeline";
                caches[0][0].temporal = mode == "stripe";
                caches[1][0].temporal = matches!(mode, "temporal" | "stripe");
                caches[1][0].stripe = mode == "stripe";
                let mut times: [Vec<_>; 2] = Default::default();
                for t in 0..69 {
                    let xs = std::array::from_fn(|i| sample(t * 6 + i));
                    let mut outputs = [[[0.; 2048]; 6]; 2];
                    for i in [t % 2, 1 - t % 2] {
                        let now = Instant::now();
                        match mode {
                            "single" | "pipeline" => {
                                outputs[i][0] = m.step(&mut caches[i][0], &xs[0])
                            }
                            "prompt" | "temporal" | "stripe" => {
                                outputs[i] = m.batch6(&mut caches[i][..1], &xs)
                            }
                            _ => outputs[i] = m.step6(&mut caches[i], &xs),
                        }
                        if t >= 4 {
                            times[i].push(now.elapsed());
                        }
                    }
                    assert!(
                        outputs[0] == outputs[1]
                            && outputs[0].as_flattened().iter().all(|x| x.is_finite())
                    );
                }
                for (a, b) in caches[0].iter().zip(&caches[1]) {
                    assert!(a.state.0 == b.state.0 && a.history.past == b.history.past);
                }
                let [a, b] = times.map(|mut v| {
                    v.sort_unstable();
                    v[32].as_secs_f64() * 1e6
                });
                println!(
                    "gdn layer={layer} mode={mode} old_us={a:.2} fused_us={b:.2} speedup={:.3}",
                    a / b
                );
            }
        });
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic single-worker recurrent state timings"]
fn profile_row_pairs() {
    profile_rows(false, true, false);
    profile_rows(false, false, true);
    if cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
        profile_rows(true, false, false);
        profile_rows(true, true, false);
    }
}
#[cfg(all(test, feature = "runtime"))]
fn profile_rows(reg: bool, paired: bool, quad: bool) {
    let buf = sample(41);
    let q = buf[..D].try_into().unwrap();
    let k = buf[D..2 * D].try_into().unwrap();
    let values = &buf[2 * D..3 * D];
    for heads in [1, H * 30] {
        let mut a = vec![0.001; heads * D * D];
        let mut b = a.clone();
        let mut ns = [Vec::new(), Vec::new()];
        let reps = if heads == 1 { 512 } else { 1 };
        for round in 0..12 {
            for path in [round % 2, 1 - round % 2] {
                QUAD_ROWS.set(path == 1 && quad);
                PAIR_ROWS.set(path == 1 && paired);
                REG_ROWS.set(path == 1 && reg);
                let rows = if path == 0 { &mut a } else { &mut b };
                let now = Instant::now();
                for _ in 0..reps {
                    for head in rows.chunks_exact_mut(D * D) {
                        let mut out = [0.; D];
                        State::update_rows::<true>(q, k, values, -0.3, 0.01, head, &mut out);
                        black_box(&out);
                    }
                }
                if round >= 2 {
                    ns[path].push(now.elapsed().as_nanos() / (heads * reps) as u128);
                }
            }
        }
        REG_ROWS.set(false);
        QUAD_ROWS.set(false);
        PAIR_ROWS.set(false);
        assert!(a
            .iter()
            .zip(&b)
            .all(|(l, r)| l.is_finite() && l.to_bits() == r.to_bits()));
        let med = ns.map(|mut v| {
            v.sort_unstable();
            (v[4] + v[5]) / 2
        });
        println!(
            "gdn_heads={heads} registers={reg} paired={paired} quad={quad} per_head_ns={med:?} speedup={:.3}",
            med[0] as f64 / med[1] as f64
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD and a release build"]
fn profile_gdn_stages() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    for layer in [0, 17, 38] {
        let m = Layer::load(&idx, &mut r, layer).unwrap();
        pool.install(|| measure_stages(&m, layer));
    }
}

#[cfg(all(test, feature = "runtime"))]
fn measure_stages(m: &Layer, layer: u32) {
    let mut cache = Cache::default();
    let mut reference = Cache::default();
    let mut stages: [[Vec<f64>; 6]; 2] = Default::default();
    crate::parallel::SINGLE_ROWS.set(if cfg!(target_arch = "aarch64") { 2 } else { 4 });
    for t in 0..208 {
        let x = sample(t);
        let mode = usize::from(matches!(t % 4, 1 | 2));
        crate::parallel::PACK_SINGLE.set(mode == 1);
        let start = Instant::now();
        let blocks = x.as_chunks::<32>().0.iter().map(quant).collect::<Vec<_>>();
        let mut ba = [0.; 64];
        let mut qkv = vec![0.; 12288];
        assert!(matvec(&m.ba.blocks, &blocks, &mut ba));
        let a = Instant::now();
        assert!(matvec(&m.qkvz.blocks, &blocks, &mut qkv));
        let b = Instant::now();
        let inp = m.convolve(&mut cache.history, ba, qkv);
        let c = Instant::now();
        let packed = m.packed_heads(&mut cache.state, &inp);
        let d = Instant::now();
        let mut out = [0.; 2048];
        assert!(matvec(&m.out.blocks, &packed, &mut out));
        let end = Instant::now();
        crate::parallel::PACK_SINGLE.set(false);
        assert_eq!(out, m.step(&mut reference, &x));
        if t >= 8 {
            for (v, time) in
                stages[mode]
                    .iter_mut()
                    .zip([a - start, b - a, c - b, d - c, end - d, end - start])
            {
                v.push(time.as_secs_f64() * 1e6);
            }
        }
    }
    assert_eq!(cache.state.0, reference.state.0);
    assert_eq!(cache.history.past, reference.history.past);
    for (mode, stages) in stages.into_iter().enumerate() {
        let [ba, qkvz, conv, state, out, total] = stages.map(|mut v| {
            v.sort_unstable_by(f64::total_cmp);
            (v[49] + v[50]) * 0.5
        });
        println!("pack={mode} layer={layer} ba_us={ba:.2} qkvz_us={qkvz:.2} conv_us={conv:.2} state_us={state:.2} out_us={out:.2} total_us={total:.2}");
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "single-position GDN with real or synthetic projections"]
fn profile_gdn16() {
    let threads = std::env::var("QROX_THREADS")
        .map(|x| x.parse().unwrap())
        .unwrap_or_else(|_| std::thread::available_parallelism().unwrap().get().min(32));
    assert!((2..=32).contains(&threads));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    if let Some(path) = std::env::var_os("QROX_FIRST_SHARD") {
        let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        for id in [0, 17, 38] {
            println!("gdn16_layer={id}");
            profile_single_layer(&pool, Layer::load(&idx, &mut r, id).unwrap(), true);
        }
        return;
    }
    profile_single_layer(&pool, synthetic_projection_layer(513), false);
}
#[cfg(all(test, feature = "runtime"))]
fn synthetic_projection_layer(mut seed: u32) -> Layer {
    let mut matrix = |width: usize, rows: usize| Matrix {
        width,
        rows,
        blocks: (0..width / 32 * rows)
            .map(|_| qrox::q8::Block {
                scale: 0x1c00u16.to_le_bytes(),
                values: std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as i8
                }),
            })
            .collect(),
    };
    Layer {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        stripes: Default::default(),
        qkvz: matrix(2048, 12288),
        ba: matrix(2048, 64),
        out: matrix(4096, 2048),
        conv: vec![0.2; 8192 * 4],
        bias: vec![0.; H],
        a: vec![-1.; H],
        norm: vec![1.; D],
    }
}
#[cfg(all(test, feature = "runtime"))]
fn profile_single_layer(pool: &rayon::ThreadPool, mut layer: Layer, real: bool) {
    let threads = pool.current_num_threads();
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )))]
    let rows = 2;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    let rows = crate::parallel::vnni::probe_rows(&layer.qkvz.blocks, false).0;
    pool.broadcast(|_| crate::parallel::SINGLE_ROWS.set(rows));
    pool.install(|| measure_single_layer(&mut layer, real, threads, rows));
}

#[cfg(all(test, feature = "runtime"))]
fn measure_single_layer(layer: &mut Layer, real: bool, threads: usize, rows: usize) {
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )))]
    let count = 3;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    let count = {
        let start = Instant::now();
        assert_eq!(layer.stripe_projections(true, false), 26738688);
        println!("gdn16_pack_ms={:.2}", start.elapsed().as_secs_f64() * 1e3);
        let start = Instant::now();
        assert_eq!(layer.stripe_projections(true, true), 8912896);
        println!(
            "gdn_out16_pack_ms={:.2}",
            start.elapsed().as_secs_f64() * 1e3
        );
        12
    };
    let mut caches = vec![Cache::default(); count];
    let mut times = vec![Vec::new(); count];
    let mut ys = vec![[0.; 2048]; count];
    for rep in 0..66 {
        let x = sample(rep);
        for j in 0..count {
            let i = (rep + j) % count;
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            assert_eq!(layer.stripe_projections(i / 3 % 2 == 1, i >= 6), 0);
            caches[i].pipeline = i % 3 != 0;
            caches[i].pipeline32 = i % 3 == 2;
            let start = Instant::now();
            ys[i] = layer.step(&mut caches[i], &x);
            if rep >= 6 {
                times[i].push(start.elapsed().as_nanos());
            }
        }
        for i in 1..count {
            assert!(ys[0]
                .iter()
                .zip(&ys[i])
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
    }
    for c in &caches[1..] {
        assert_eq!(caches[0].history.past, c.history.past);
        assert!(caches[0]
            .state
            .0
            .iter()
            .zip(&c.state.0)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
    }
    let t = times
        .iter_mut()
        .map(|a| {
            a.sort_unstable();
            (a[29] + a[30]) / 2
        })
        .collect::<Vec<_>>();
    println!(
        "gdn16_step real={} threads={threads} rows={rows} plain_pair_split_by_original_input_output_both_ns={t:?}",
        real
    );
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic 30-layer state timings with per-layer barriers"]
fn profile_row_workers() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut states: [_; 4] = std::array::from_fn(|_| vec![State::default(); 30]);
    let mut outputs: [_; 4] = std::array::from_fn(|_| vec![[0.; V]; 30]);
    let mut times: [Vec<_>; 4] = Default::default();
    // Balance each mode's order and its immediate predecessor.
    let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    let avx = cfg!(all(target_arch = "x86_64", target_feature = "avx512f"));
    for t in 0..32 {
        let x = Input {
            qkv: (0..4).flat_map(|j| sample(t * 4 + j)).collect(),
            g: std::array::from_fn(|i| -(i as f32) * 0.05),
            beta: std::array::from_fn(|i| i as f32 / 32.),
            z: vec![],
        };
        for mode in orders[t % orders.len()] {
            pool.broadcast(|_| {
                QUAD_ROWS.set(mode == 3);
                REG_ROWS.set(avx && matches!(mode, 1 | 2));
                PAIR_ROWS.set(mode == 2);
            });
            let elapsed = pool.install(|| {
                let start = Instant::now();
                for (s, y) in states[mode].iter_mut().zip(&mut outputs[mode]) {
                    *y = s.step::<true>(&x);
                }
                start.elapsed().as_micros()
            });
            if t >= 8 {
                times[mode].push(elapsed);
            }
        }
        for mode in 1..4 {
            assert!(outputs[0]
                .as_flattened()
                .iter()
                .zip(outputs[mode].as_flattened())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
    }
    for mode in 1..4 {
        for (a, b) in states[0].iter().zip(&states[mode]) {
            assert!(a
                .0
                .iter()
                .zip(b.0.iter())
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
        }
    }
    let us = times.map(|mut v| {
        v.sort_unstable();
        (v[11] + v[12]) / 2
    });
    println!("gdn_workers=4 layers=30 avx512={avx} baseline_reg_pair_quad_us={us:?}");
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic six-position recurrence, four workers"]
fn profile_temporal_locality() {
    use rayon::prelude::*;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let inputs: [Input; 6] = std::array::from_fn(|t| Input {
        qkv: (0..4)
            .flat_map(|j| sample(4 * t + j))
            .map(|v| v * 0.075)
            .collect(),
        g: std::array::from_fn(|i| -(i as f32 + 1.) * 0.005),
        beta: std::array::from_fn(|i| (i as f32 + 1.) / 33.),
        z: vec![],
    });
    let count = if cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
        5
    } else {
        3
    };
    for layers in [1, 30] {
        let mut states = vec![vec![State::default(); layers]; count];
        let mut outputs = vec![vec![[[0.; D]; 6]; 30 * H]; count];
        let mut times = vec![vec![]; count];
        for round in 0..count * 5 {
            for i in 0..count {
                let mode = (round + i) % count;
                pool.broadcast(|_| {
                    KEEP_SIX.set(mode >= 3);
                    PREFETCH_SIX.set(mode == 4);
                });
                let elapsed = pool.install(|| {
                    let now = Instant::now();
                    for (l, out) in outputs[mode].chunks_exact_mut(H).enumerate() {
                        let state = &mut states[mode][l % layers];
                        let tasks =
                            |s: &mut State, dst: &mut [[[f32; D]; 6]], pos: Option<usize>| {
                                s.0.par_chunks_mut(D * D)
                                    .zip(dst.par_iter_mut())
                                    .enumerate()
                                    .for_each(|(h, (rows, y))| {
                                        if let Some(t) = pos {
                                            State::head::<true>(&inputs[t], h, rows, &mut y[t]);
                                        } else if mode == 1 {
                                            for (input, block) in inputs.iter().zip(y) {
                                                State::head::<true>(input, h, rows, block);
                                            }
                                        } else {
                                            Layer::striped_rows(&inputs, h, rows, y, 6);
                                        }
                                    });
                            };
                        if mode == 0 {
                            for t in 0..6 {
                                tasks(state, out, Some(t));
                            }
                        } else {
                            tasks(state, out, None);
                        }
                    }
                    now.elapsed().as_micros()
                });
                if round >= count {
                    times[mode].push(elapsed);
                }
            }
            for out in &outputs[1..] {
                assert!(outputs[0]
                    .as_flattened()
                    .as_flattened()
                    .iter()
                    .zip(out.as_flattened().as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        for state in &states[1..] {
            for (a, b) in states[0].iter().zip(state) {
                assert!(a
                    .0
                    .iter()
                    .zip(&b.0)
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
            }
        }
        let med: Vec<_> = times
            .into_iter()
            .map(|mut v| {
                v.sort_unstable();
                (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2
            })
            .collect();
        println!(
            "temporal_mib={} separate_head_stripe_keep_prefetch_us={med:?}",
            layers * 2
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "GDN with projections using real or synthetic weights"]
fn profile_temporal_layers() {
    profile_layers(false)
}
#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore = "VNNI activation bias versus weight bias"]
fn profile_bias6() {
    profile_layers(true)
}
#[cfg(all(test, feature = "runtime"))]
fn profile_layers(bias: bool) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let mut seed = 17u32;
    let mut matrix = |width: usize, rows: usize| Matrix {
        width,
        rows,
        blocks: (0..width * rows / 32)
            .map(|_| qrox::q8::Block {
                scale: (0x0a00u16 + ((seed >> 15) as u16 & 0x81ff)).to_le_bytes(),
                values: std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as i8
                }),
            })
            .collect(),
    };
    let file = std::env::var_os("QROX_FIRST_SHARD");
    #[allow(unused_mut)]
    let mut layers: Vec<_> = if let Some(path) = &file {
        let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        [0, 17, 38]
            .map(|i| Layer::load(&idx, &mut r, i).unwrap())
            .into()
    } else {
        (0..3)
            .map(|_| Layer {
                qkvz: matrix(2048, 12288),
                ba: matrix(2048, 64),
                out: matrix(4096, 2048),
                ..synthetic_layer()
            })
            .collect()
    };
    #[cfg(all(
        test,
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    if bias {
        use crate::parallel::BIAS6;
        pool.install(|| {
            for m in &mut layers {
                m.stripe_projections(true, true);
            }
        });
        for input in [true, false] {
            let matrix = |l: usize| {
                if input {
                    &layers[l].qkvz
                } else {
                    &layers[l].out
                }
            };
            let m = matrix(0);
            let x = &m.blocks[..m.width * 6 / 32];
            let mut ys = vec![vec![[0.; 6]; m.rows * 3]; 12];
            let mut times = vec![vec![]; 12];
            for t in 0..48 {
                for i in 0..12 {
                    let mode = (i + t) % 12;
                    pool.broadcast(|_| {
                        BIAS6.set(mode);
                        crate::parallel::GDN_ZMM4.set(mode == 5);
                    });
                    let us = pool.install(|| {
                        let start = Instant::now();
                        for (l, y) in ys[mode].chunks_exact_mut(m.rows).enumerate() {
                            match (mode, input) {
                                (8, true) => layers[l].stripes.input.project6::<2>(x, y),
                                (8, false) => layers[l].stripes.output.project6::<2>(x, y),
                                (9, true) => layers[l].stripes.input.project6::<4>(x, y),
                                (9, false) => layers[l].stripes.output.project6::<4>(x, y),
                                _ => layers[l].projection6(input, x, y),
                            }
                        }
                        start.elapsed().as_micros()
                    });
                    if t >= 12 {
                        times[mode].push(us);
                    }
                }
                for y in &ys[1..] {
                    assert!(ys[0]
                        .as_flattened()
                        .iter()
                        .zip(y.as_flattened())
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                }
            }
            let med = times
                .iter_mut()
                .map(|v| {
                    v.sort_unstable();
                    (v[17] + v[18]) / 2
                })
                .collect::<Vec<_>>();
            println!(
                "bias6_input={input} unpacked_zmm2_bias234_zmm4_ymm_zmm_panel4_panel8_stream4_stream6_us={med:?}"
            );
        }
    }
    let count = if bias {
        12
    } else if cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
        4
    } else {
        2
    };
    let mut caches = vec![vec![Cache::default(); 3]; count];
    let mut outputs = vec![vec![[[0.; 2048]; 6]; 3]; count];
    let mut times = vec![vec![]; count];
    for t in 0..count * 10 {
        let x = std::array::from_fn(|i| sample(t * 6 + i));
        for i in 0..count {
            let mode = (i + t) % count;
            pool.broadcast(|_| {
                KEEP_SIX.set(bias || mode >= 2);
                #[cfg(all(
                    test,
                    feature = "runtime",
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512vl",
                    target_feature = "f16c",
                    target_feature = "fma"
                ))]
                if bias {
                    crate::parallel::BIAS6.set(mode);
                    crate::parallel::GDN_ZMM4.set(mode == 5);
                }
                PREFETCH_SIX.set(bias || mode == 3);
            });
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if bias {
                for m in &mut layers {
                    m.stripes.six = match mode {
                        8 => 2,
                        9 => 4,
                        _ => 0,
                    };
                }
            }
            let elapsed = pool.install(|| {
                let start = Instant::now();
                for (l, m) in layers.iter().enumerate() {
                    let c = &mut caches[mode][l];
                    c.temporal = bias || mode > 0;
                    c.stripe = bias || mode >= 2;
                    outputs[mode][l] = m.batch6(std::slice::from_mut(c), &x);
                }
                start.elapsed().as_micros()
            });
            if t >= 2 * count {
                times[mode].push(elapsed);
            }
        }
        for out in &outputs[1..] {
            assert!(outputs[0]
                .as_flattened()
                .as_flattened()
                .iter()
                .zip(out.as_flattened().as_flattened())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
    }
    for caches_i in &caches[1..] {
        for (a, b) in caches[0].iter().zip(caches_i) {
            assert!(a
                .state
                .0
                .iter()
                .zip(&b.state.0)
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
            assert_eq!(a.history.past, b.history.past);
        }
    }
    let med: Vec<_> = times
        .into_iter()
        .map(|mut v| {
            v.sort_unstable();
            (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2
        })
        .collect();
    if bias {
        println!(
            "bias6_real={} layers=3 unpacked_zmm2_bias234_zmm4_ymm_zmm_panel4_panel8_stream4_stream6_us={med:?}",
            file.is_some()
        );
        return;
    }
    println!(
        "temporal_real={} layers=3 separate_head_keep_prefetch_us={med:?}",
        file.is_some()
    );
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "compare recovery of 30 speculative GDN layers"]
fn profile_recovery() {
    measure_recovery::<false>();
}

#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
#[test]
#[ignore = "compare prefetched two-row SIMD with existing state-only recovery"]
fn profile_recovery_pair() {
    measure_recovery::<true>();
}

#[cfg(all(test, feature = "runtime"))]
fn measure_recovery<const PAIR: bool>() {
    use rayon::prelude::*;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let layers: Vec<_> = (0..30).map(|_| synthetic_layer()).collect();
    let projections: Vec<_> = (0..30)
        .map(|i| {
            let data: Vec<_> = (0..36).flat_map(|j| sample(i * 36 + j)).collect();
            let bas: [[f32; 6]; 64] =
                std::array::from_fn(|j| std::array::from_fn(|t| sample(i * 6 + t)[j]));
            (bas, data.as_chunks::<6>().0.to_vec())
        })
        .collect();
    let mut caches = [vec![Cache::default(); 30], vec![Cache::default(); 30]];
    for keep in 1..=6 {
        let mut times = [Vec::new(), Vec::new()];
        for rep in 0..22 {
            for j in 0..2 {
                let mode = (rep + j) % 2;
                let us = pool.install(|| {
                    let start = Instant::now();
                    caches[mode].par_iter_mut().enumerate().for_each(|(i, c)| {
                        let (bas, x) = &projections[i];
                        if PAIR && mode == 1 {
                            layers[i].recover_impl::<true>(c, bas, x, keep)
                        } else if PAIR {
                            layers[i].recover_impl::<false>(c, bas, x, keep)
                        } else if mode == 0 {
                            layers[i].recover_reference(c, bas, x, keep)
                        } else {
                            layers[i].recover(c, bas, x, keep)
                        }
                    });
                    start.elapsed().as_micros()
                });
                if rep >= 2 {
                    times[mode].push(us);
                }
            }
        }
        for (a, b) in caches[0].iter().zip(&caches[1]) {
            assert!(a
                .state
                .0
                .iter()
                .zip(&b.state.0)
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
            assert_eq!(a.history.past, b.history.past);
        }
        let med = times.map(|mut v| {
            v.sort_unstable();
            (v[9] + v[10]) / 2
        });
        println!(
            "recover_keep={keep} layers=30 threads=4 pair={PAIR} baseline_candidate_us={med:?}"
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn checkpoint_preserves_each_lane_across_swaps() {
    let mut live = vec![[Cache::default(), Cache::default()]];
    let mut saved = Vec::new();
    for t in 0..4 {
        for (i, c) in live[0].iter_mut().enumerate() {
            c.state.0[0] = (t * 2 + i) as f32;
            c.history.past = vec![[t as f32; 3]; 2];
        }
        let ptr = saved
            .first()
            .map(|row: &[Cache; 2]| row[t % 2].state.0.as_ptr());
        checkpoint(&mut live, &mut saved, false);
        let c = &mut live[0][t % 2];
        c.state.0[0] = -1.;
        c.history.past.clear();
        c.pipeline = true;
        c.restore(&mut saved[0][t % 2]);
        assert_eq!(c.state.0[0], (t * 2 + t % 2) as f32);
        assert_eq!(c.history.past, [[t as f32; 3]; 2]);
        assert!(c.pipeline);
        if let Some(ptr) = ptr {
            assert_eq!(ptr, c.state.0.as_ptr());
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "compare allocation and copy time across 30 layers"]
fn profile_checkpoint() {
    fn run<const N: usize>() {
        let mut live: Vec<[Cache; N]> = (0..30)
            .map(|_| std::array::from_fn(|_| Cache::default()))
            .collect();
        for c in live.iter_mut().flatten() {
            c.state.0.fill(0.25);
            c.history.past.resize(8192, [0.5; 3]);
        }
        let mut saved = Vec::new();
        let mut times = [Vec::new(), Vec::new()];
        for rep in 0..12 {
            for j in 0..2 {
                let mode = (rep + j) % 2;
                let start = Instant::now();
                if mode == 0 {
                    drop(std::hint::black_box(live.clone()));
                } else {
                    checkpoint(&mut live, &mut saved, false);
                    std::hint::black_box(&saved);
                }
                if rep >= 2 {
                    times[mode].push(start.elapsed().as_micros());
                }
            }
        }
        let [old, new] = times.map(|mut a| {
            a.sort_unstable();
            (a[4] + a[5]) as f64 / 2.
        });
        println!(
            "snapshot_n={N} clone_us={old} reuse_us={new} speedup={:.3}",
            old / new
        );
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            run::<1>();
            run::<6>();
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "verify complete speculative GDN layer with both checkpoint strategies"]
fn profile_direct_checkpoint() {
    let file = std::env::var_os("QROX_FIRST_SHARD");
    let layer = if let Some(path) = &file {
        let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        Layer::load(&idx, &mut r, 0).unwrap()
    } else {
        synthetic_projection_layer(513)
    };
    fn run<const N: usize>(layer: &Layer, real: bool, tuned: bool, tiles: usize) {
        compare::<N>(layer, real, tuned, tiles, None);
    }
    fn compare<const N: usize>(
        layer: &Layer,
        real: bool,
        tuned: bool,
        tiles: usize,
        transpose: Option<bool>,
    ) {
        assert!(tiles == 1 || N == 1 || (N == 6 && tiles == 2 && transpose.is_none()));
        let mut live: [Vec<[Cache; N]>; 2] = std::array::from_fn(|_| {
            vec![std::array::from_fn(|_| Cache {
                temporal: tuned,
                stripe: tuned,
                ..Cache::default()
            })]
        });
        let mut saved = [Vec::new(), Vec::new()];
        let mut times = [Vec::new(), Vec::new()];
        let lazy = std::env::var("QROX_PROFILE_LAZY").ok();
        let shifted = std::env::var("QROX_PROFILE_AFTER_FIRST").ok();
        let mut reference = Vec::new();
        for rep in 0..20 {
            let xs: Vec<[[f32; 2048]; 6]> = (0..N * tiles)
                .map(|s| std::array::from_fn(|j| sample(rep * 36 + s * 6 + j)))
                .collect();
            for j in 0..2 {
                let m = (rep + j) % 2;
                let mut results = Vec::with_capacity(xs.len());
                let start = Instant::now();
                let direct = transpose.unwrap_or(lazy.is_some() || m == 1);
                checkpoint_at(
                    &mut live[m],
                    &mut saved[m],
                    direct,
                    m == 1 && shifted.is_some(),
                );
                for c in &mut live[m][0] {
                    c.recording = true;
                    c.lazy_width =
                        if lazy.is_some() && shifted.as_deref().map_or(m == 1, |v| v == "lazy") {
                            6 * tiles
                        } else {
                            0
                        };
                    c.temporal = tuned || (transpose.is_some() && m == 1);
                    assert_eq!(c.previous.is_empty(), !direct);
                }
                if transpose.is_some() && m == 1 {
                    for i in 0..6 {
                        let input = std::array::from_fn(|t| xs[t][i]);
                        results
                            .push(layer.batch6(std::slice::from_mut(&mut live[m][0][i]), &input));
                    }
                    for i in 1..6 {
                        let (a, b) = results.split_at_mut(i);
                        for j in 0..i {
                            std::mem::swap(&mut a[j][i], &mut b[0][j]);
                        }
                    }
                } else {
                    for input in &xs {
                        results.push(layer.batch6(&mut live[m][0], input));
                    }
                }
                for i in 0..N {
                    layer.commit(
                        &mut live[m][0][i],
                        &mut saved[m][0][i],
                        if lazy.as_deref() == Some("first") {
                            1
                        } else if lazy.as_deref() == Some("full")
                            || (lazy.as_deref() == Some("one") && i != rep % 6)
                        {
                            6 * tiles
                        } else if tiles == 2 && lazy.is_some() {
                            if lazy.as_deref() == Some("one") {
                                rep % 11 + 1
                            } else {
                                (rep + i) % 12 + 1
                            }
                        } else if tiles == 1 {
                            (rep + i) % 6 + 1
                        } else {
                            [1, 5, 6, 7, 6 * tiles - 1, 6 * tiles][rep % 6]
                        },
                    );
                }
                let elapsed = start.elapsed().as_micros();
                if rep >= 2 {
                    times[m].push(elapsed);
                }
                if j == 0 {
                    reference = results;
                } else {
                    assert!(reference
                        .iter()
                        .flatten()
                        .flatten()
                        .zip(results.iter().flatten().flatten())
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                }
            }
            for (a, b) in live[0][0].iter().zip(&live[1][0]) {
                assert_eq!(a.history.past, b.history.past);
                assert!(a
                    .state
                    .0
                    .iter()
                    .zip(&b.state.0)
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
            }
        }
        let [old, new] = times.map(|mut t| {
            t.sort_unstable();
            (t[8] + t[9]) as f64 / 2.
        });
        println!(
            "direct_real={real} tuned={tuned} n={N} tiles={tiles} layer_us={old} direct_us={new} speedup={:.3} transpose={transpose:?}",
            old / new
        );
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    if let Ok(mode) = std::env::var("QROX_PROFILE_LAZY") {
        println!("lazy={mode}");
        let tiles = if std::env::var_os("QROX_PROFILE_LAZY12").is_some() {
            2
        } else {
            1
        };
        pool.install(|| run::<6>(&layer, file.is_some(), false, tiles));
        return;
    }
    pool.install(|| {
        run::<1>(&layer, file.is_some(), false, 1);
        run::<6>(&layer, file.is_some(), false, 1);
        for tiles in [2, 5, 6] {
            run::<1>(&layer, file.is_some(), false, tiles);
        }
    });
    pool.broadcast(|_| {
        KEEP_SIX.set(true);
        PREFETCH_SIX.set(true);
    });
    pool.install(|| {
        run::<1>(&layer, file.is_some(), true, 1);
        run::<6>(&layer, file.is_some(), true, 1);
        for direct in [false, true] {
            compare::<6>(&layer, file.is_some(), true, 1, Some(direct));
        }
        for tiles in [2, 5, 6] {
            run::<1>(&layer, file.is_some(), true, tiles);
        }
    });
}

#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore = "stream all 30 synthetic GDN layers with separate recurrent states"]
fn profile_projection_stream() {
    assert!(std::env::var_os("QROX_FIRST_SHARD").is_none());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let mut layers: Vec<_> = (513..543).map(synthetic_projection_layer).collect();
    let rows = crate::parallel::vnni::probe_rows(&layers[0].qkvz.blocks, false).0;
    pool.broadcast(|_| crate::parallel::SINGLE_ROWS.set(rows));
    pool.install(|| {
        let mut caches = vec![vec![Cache::default(); 30]; 4];
        for c in caches.iter_mut().flatten() {
            c.pipeline = true;
            c.pipeline32 = true;
        }
        let start = Instant::now();
        let bytes: usize = layers
            .iter_mut()
            .map(|l| l.stripe_projections(true, true))
            .sum();
        let pack_ms = start.elapsed().as_millis();
        assert_eq!(bytes, 1020 << 20);
        let mut times = [const { Vec::new() }; 4];
        for rep in 0..20 {
            let inputs: Vec<_> = (0..30).map(|i| sample(rep * 30 + i)).collect();
            let mut expected: Option<Vec<[f32; 2048]>> = None;
            for j in 0..4 {
                let i = (rep + j) % 4;
                for l in &mut layers {
                    assert_eq!(l.stripe_projections(i & 1 != 0, i & 2 != 0), 0);
                }
                let mut output = Vec::with_capacity(30);
                let start = Instant::now();
                for ((l, c), x) in layers.iter().zip(&mut caches[i]).zip(&inputs) {
                    output.push(l.step(c, x));
                }
                let us = start.elapsed().as_micros();
                if rep >= 4 {
                    times[i].push(us);
                }
                if let Some(reference) = &expected {
                    assert!(reference
                        .iter()
                        .flatten()
                        .zip(output.iter().flatten())
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                } else {
                    expected = Some(output);
                }
            }
        }
        for others in &caches[1..] {
            for (a, b) in caches[0].iter().zip(others) {
                assert_eq!(a.history.past, b.history.past);
                assert!(a
                    .state
                    .0
                    .iter()
                    .zip(&b.state.0)
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
            }
        }
        let med = times.map(|mut v| {
            v.sort_unstable();
            (v[7] + v[8]) as f64 / 2.
        });
        println!("gdn16_stream threads=4 rows={rows} pack_ms={pack_ms} layouts_us={med:?}");
    });
}
#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
fn gdn_release_preserves_both_widths() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.install(|| {
        let mut m = synthetic_projection_layer(17);
        let xs = std::array::from_fn(sample);
        let run = |l: &Layer| {
            let mut one = Cache::default();
            let mut six = Default::default();
            let mut y = l.step(&mut one, &xs[0]).to_vec();
            y.extend(
                l.batch6(std::slice::from_mut(&mut one), &xs)
                    .into_iter()
                    .flatten(),
            );
            y.extend(l.step6(&mut six, &xs).into_iter().flatten());
            assert!(y.iter().all(|v| v.is_finite()));
            y.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let expected = run(&m);
        assert_eq!(m.configure_projections(true, true, false), 34 << 20);
        assert_eq!(m.release_raw_projections(), 0);
        for (output, bytes) in [(false, 51 << 19), (true, 17 << 19)] {
            assert_eq!(m.configure_projections(false, output, true), 0);
            assert_eq!(m.release_raw_projections(), bytes);
            assert_eq!(m.release_raw_projections(), 0);
            assert_eq!(m.out.blocks.is_empty(), output);
            assert!(m.qkvz.blocks.is_empty());
            assert!(run(&m) == expected);
        }
    });
}
#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore = "Independent and temporal GDN with VNNI projection panels"]
fn profile_six_panels() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let mut layers = [17, 73, 119].map(synthetic_projection_layer);
    let start = Instant::now();
    let bytes: usize = pool.install(|| {
        layers
            .iter_mut()
            .map(|m| m.stripe_projections(true, true))
            .sum()
    });
    let pack_us = start.elapsed().as_micros();
    for temporal in [false, true] {
        let mut caches: Vec<Vec<[Cache; 6]>> = (0..8)
            .map(|_| (0..3).map(|_| Default::default()).collect())
            .collect();
        let mut outputs = vec![vec![[[0.; 2048]; 6]; 3]; 8];
        let mut times: [_; 8] = std::array::from_fn(|_| Vec::new());
        for t in 0..40 {
            let x = std::array::from_fn(|i| sample(t * 6 + i));
            for j in 0..8 {
                let mode = (j + t) % 8;
                pool.broadcast(|_| {
                    crate::parallel::GDN_ALIGN6.set(mode >= 6);
                    crate::parallel::GDN_ZMM4.set(matches!(mode, 1..=3 | 6 | 7));
                    crate::parallel::BIAS6.set(if matches!(mode, 4 | 5) { mode + 6 } else { 0 });
                });
                for l in &mut layers {
                    assert_eq!(
                        l.configure_projections(
                            false,
                            matches!(mode, 3 | 7),
                            matches!(mode, 2 | 3 | 6 | 7)
                        ),
                        0
                    );
                }
                let elapsed = pool.install(|| {
                    let start = Instant::now();
                    for (i, l) in layers.iter().enumerate() {
                        outputs[mode][i] = if temporal {
                            let c = &mut caches[mode][i][0];
                            c.temporal = true;
                            c.stripe = true;
                            l.batch6(std::slice::from_mut(c), &x)
                        } else {
                            l.step6(&mut caches[mode][i], &x)
                        };
                    }
                    start.elapsed().as_micros()
                });
                if t >= 16 {
                    times[mode].push(elapsed);
                }
            }
            for out in &outputs[1..] {
                assert!(outputs[0]
                    .iter()
                    .flatten()
                    .flatten()
                    .zip(out.iter().flatten().flatten())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        for group in &caches[1..] {
            for (a, b) in caches[0].iter().flatten().zip(group.iter().flatten()) {
                assert_eq!(a.history.past, b.history.past);
                assert!(a
                    .state
                    .0
                    .iter()
                    .zip(&b.state.0)
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
            }
        }
        let med = times.map(|mut v| {
            v.sort_unstable();
            (v[11] + v[12]) / 2
        });
        println!("gdn_six temporal={temporal} layers=3 bytes={bytes} pack_us={pack_us} default_zmm4_input_both_stream4_stream6_alignedinput_alignedboth_us={med:?}");
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "profile Q8 scheduling on actual or synthetic GDN layers"]
fn profile_q8_tasks() {
    profile_schedule(false);
}
#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore = "compare raw Q8 rows with two rows per ZMM"]
fn profile_single_pairs() {
    profile_schedule(true);
}
#[cfg(all(test, feature = "runtime"))]
fn profile_schedule(pairs: bool) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let profile = |layer: Layer, id: usize| {
        for n in [1, 6] {
            if pairs && n == 6 {
                continue;
            }
            let modes = if pairs {
                &[1, 2, 4, 8, 16, 16][..]
            } else {
                &[1, 2, 4, 8, 16][..]
            };
            let mut times = vec![Vec::new(); modes.len()];
            let mut caches = vec![vec![Cache::default(); n]; modes.len()];
            for t in 0..40 {
                let xs = std::array::from_fn(|i| sample(t * 6 + i));
                let mut reference = None;
                for j in 0..modes.len() {
                    let i = (j + t) % modes.len();
                    let cache = &mut caches[i];
                    let (out, elapsed) = pool.install(|| {
                        crate::parallel::SINGLE_ROWS.set(if cfg!(target_arch = "aarch64") {
                            2
                        } else {
                            4
                        });
                        if pairs {
                            crate::parallel::Q8_TASKS.set(2);
                            crate::parallel::SINGLE_ROWS.set(if i % 2 == 0 { 8 } else { 16 });
                            crate::parallel::PACK_SINGLE.set(i >= 2);
                            crate::parallel::SINGLE_PAIRS.set(i >= 4);
                            crate::parallel::GROUP_SCALES.set(i == 5);
                        } else {
                            crate::parallel::Q8_TASKS.set(modes[i]);
                        }
                        let start = Instant::now();
                        let y = if n == 1 {
                            let mut out = [[0.; 2048]; 6];
                            out[0] = layer.step(&mut cache[0], &xs[0]);
                            out
                        } else {
                            layer.batch6(cache, &xs)
                        };
                        (y, start.elapsed().as_nanos())
                    });
                    if t >= 5 {
                        times[i].push(elapsed);
                    }
                    let baseline = reference.get_or_insert(out);
                    assert!(out
                        .as_flattened()
                        .iter()
                        .zip(baseline.as_flattened())
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                }
            }
            for other in &caches[1..] {
                for (a, b) in caches[0].iter().zip(other) {
                    assert_eq!(a.state.0, b.state.0);
                    assert_eq!(a.history.past, b.history.past);
                }
            }
            let us: Vec<_> = times
                .into_iter()
                .map(|mut v| {
                    v.sort_unstable();
                    v[v.len() / 2] / 1000
                })
                .collect();
            if pairs {
                println!("q8_pairs layer={id} us_raw8_raw16_pack8_pack16_pairs_group={us:?}");
            } else {
                println!("q8_tasks layer={id} n={n} us_1_2_4_8_16={us:?}");
            }
        }
    };
    if let Some(path) = std::env::var_os("QROX_FIRST_SHARD") {
        let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        for id in [0, 17, 38] {
            profile(Layer::load(&idx, &mut r, id).unwrap(), id as usize);
        }
    } else {
        profile(synthetic_projection_layer(513), 0);
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore]
fn profile_lazy_lane() {
    let layer = synthetic_layer();
    let steps: Vec<_> = (0..11)
        .map(|t| {
            let rows: Vec<_> = (0..24).flat_map(|i| sample(t * 24 + i)).collect();
            std::sync::Arc::new(ProjectionStep {
                ba: std::array::from_fn(|i| rows.as_chunks::<6>().0[i]),
                qkv: rows.as_chunks::<6>().0.into(),
            })
        })
        .collect();
    for keep in [1, 3, 5, 7, 11] {
        // Run both methods at the same addresses with identical starting
        // state. Distinct large allocations can bias even identical kernels.
        let mut live = Cache {
            steps: steps.clone(),
            ..Cache::default()
        };
        live.history.past.resize(8192, [0.; 3]);
        let mut initial = live.clone();
        let mut result = live.clone();
        let mut times = [Vec::new(), Vec::new()];
        for rep in 0..36 {
            let lane = rep % 6;
            for j in 0..2 {
                let m = (j + rep) % 2;
                let c = &mut live;
                c.state.0.copy_from_slice(&initial.state.0);
                c.history.past.copy_from_slice(&initial.history.past);
                c.lane = lane;
                let now = Instant::now();
                if m == 0 {
                    layer.recover_copied_lane(c, keep);
                } else {
                    layer.recover_lane(c, keep);
                }
                let elapsed = now.elapsed().as_nanos();
                if rep >= 5 {
                    times[m].push(elapsed);
                }
                if j == 0 {
                    result.state.0.copy_from_slice(&c.state.0);
                    result.history.past.copy_from_slice(&c.history.past);
                } else {
                    assert!(result.history.past == c.history.past);
                    assert!(result.state.0 == c.state.0);
                }
            }
            std::mem::swap(&mut result, &mut initial);
        }
        let [old, new] = times.map(|mut t| {
            t.sort_unstable();
            t[15]
        });
        println!(
            "lazy_lane keep={keep} copied_ns={old} adaptive_ns={new} speedup={:.3}",
            old as f64 / new as f64
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn short_batched_recovery_matches_serial() {
    let layer = synthetic_layer();
    let bas = std::array::from_fn(|i| std::array::from_fn(|t| sample(t)[i]));
    let rows: Vec<_> = (0..36).flat_map(sample).collect();
    let qkv = rows.as_chunks::<6>().0;
    let reverse = |mut r: [f32; 6]| {
        r.reverse();
        r
    };
    let tiles = [
        (bas, qkv.to_vec()),
        (bas.map(reverse), qkv.iter().copied().map(reverse).collect()),
    ];
    let advance = |c: &mut Cache, n: usize| {
        for (i, (b, q)) in tiles.iter().take(n.div_ceil(6)).enumerate() {
            layer.recover_reference(c, b, q, (n - i * 6).min(6));
        }
    };
    for width in [2usize, 3, 4, 5, 6, 12] {
        for keep in 1..=width {
            let mut saved = Cache::default();
            layer.recover_reference(&mut saved, &bas, qkv, 2);
            let mut expected = saved.clone();
            advance(&mut expected, keep);
            for lazy in [false, true] {
                let mut saved = saved.clone();
                let mut live = saved.clone();
                advance(&mut live, width);
                if lazy {
                    live.lane = keep % 6;
                    live.steps = (0..width - 1)
                        .map(|step| {
                            let t = step % 6;
                            let (bas, qkv) = &tiles[step / 6];
                            let scatter = |v: &[f32; 6]| {
                                let mut out = [f32::NAN; 6];
                                out[live.lane] = v[t];
                                out
                            };
                            std::sync::Arc::new(ProjectionStep {
                                ba: bas.each_ref().map(scatter),
                                qkv: qkv[..8192].iter().map(scatter).collect(),
                            })
                        })
                        .collect();
                } else {
                    for (b, q) in tiles.iter().take(width.div_ceil(6)) {
                        live.projected.push((*b, q[..8192].to_vec()));
                    }
                }
                live.recorded = width;
                live.recording = true;
                live.previous = std::mem::take(&mut saved.state.0);
                layer.commit(&mut live, &mut saved, keep);
                assert!(live.steps.is_empty());
                assert_eq!(live.recorded, 0);
                assert!(live.projected.is_empty() && live.previous.is_empty());
                assert!(live.history.past == expected.history.past);
                assert!(live.state.0 == expected.state.0);
            }
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn twelve_column_recovery_matches_serial_at_every_rejection() {
    let layer = synthetic_layer();
    let mut draft = Cache::default();
    let mut reference = Cache::default();
    let mut expected = Vec::new();
    let lane = 4;
    let mut shifted = Cache {
        first_history: Some(Vec::new()),
        previous: State::default().0,
        ..Cache::default()
    };
    for t in 0..12 {
        let values = sample(t);
        let scatter = |v| {
            let mut a = [f32::NAN; 6];
            a[lane] = v;
            a
        };
        let bas = std::array::from_fn(|i| scatter(values[i]));
        let qkv: Vec<_> = values
            .iter()
            .copied()
            .cycle()
            .take(12288)
            .map(scatter)
            .collect();
        draft.record_column(lane, &bas, &qkv);
        shifted.record_column(lane, &bas, &qkv);
        let serial = qkv.iter().map(|row| [row[lane]; 6]).collect::<Vec<_>>();
        layer.recover_reference(&mut reference, &bas.map(|row| [row[lane]; 6]), &serial, 1);
        expected.push(reference.clone());
        if t == 0 {
            shifted.state = reference.state.clone();
            shifted.history = reference.history.clone();
        }
    }
    assert_eq!(draft.projected.len(), 2);
    for (i, want) in expected.iter().enumerate().take(11) {
        let mut early = shifted.clone();
        layer.commit(&mut early, &mut Cache::default(), i + 1);
        assert!(early.state.0 == want.state.0 && early.history.past == want.history.past);
        assert!(early.first_history.is_none() && early.previous.is_empty());
        let mut live = draft.clone();
        layer.commit(&mut live, &mut Cache::default(), i + 1);
        assert!(
            live.state.0 == want.state.0 && live.history.past == want.history.past,
            "keep={}",
            i + 1
        );
        assert!(live.projected.is_empty() && live.recorded == 0);
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn wide_recovery_matches_serial_at_tile_boundaries() {
    let layer = synthetic_layer();
    let mut initial = Cache::default();
    let mut draft = Cache::default();
    for tile in 0..12 {
        let bas = std::array::from_fn(|i| std::array::from_fn(|t| sample(tile * 6 + t)[i]));
        let rows: Vec<_> = (0..36).flat_map(|j| sample(36 * tile + j)).collect();
        let qkv = rows.as_chunks::<6>().0.to_vec();
        if tile == 0 {
            layer.recover_reference(&mut initial, &bas, &qkv, 3);
        }
        draft.projected.push((bas, qkv[..8192].to_vec()));
    }
    let mut reference = initial.clone();
    for (i, (bas, qkv)) in draft.projected.iter().enumerate() {
        for n in [1, 5, 6] {
            let keep = 6 * i + n;
            let mut expected = reference.clone();
            let mut full = qkv.clone();
            full.resize(12288, [0.; 6]);
            layer.recover_reference(&mut expected, bas, &full, n);
            let mut live = draft.clone();
            if keep == 72 {
                live.state = expected.state.clone();
                live.history = expected.history.clone();
            }
            layer.commit(&mut live, &mut initial.clone(), keep);
            assert!(live.projected.is_empty());
            assert!(
                live.history.past == expected.history.past,
                "history at {keep}"
            );
            assert!(live.state.0 == expected.state.0, "state at {keep}");
            if n == 6 {
                reference = expected;
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512f"
))]
#[test]
fn recovery_pair_matches_rust() {
    check_recovery_kernel(recover_pair);
    let prev = RECOVER_PAIR.replace(true);
    short_batched_recovery_matches_serial();
    wide_recovery_matches_serial_at_tile_boundaries();
    RECOVER_PAIR.set(prev);
}

#[cfg(all(test, feature = "runtime", qrox_blood))]
#[test]
fn blood_recovery_matches_rust() {
    check_recovery_kernel(recover_blood);
}

#[cfg(all(
    test,
    feature = "runtime",
    any(qrox_blood, all(target_arch = "x86_64", target_feature = "avx512f"))
))]
fn check_recovery_kernel(
    candidate: impl Fn(&mut [f32], &[[f32; D]; 6], &[[f32; D]; 6], &[f32; 6], &[f32; 6], usize),
) {
    let keys = std::array::from_fn(|t| std::array::from_fn(|i| sample(t)[i]));
    let values = std::array::from_fn(|t| std::array::from_fn(|i| sample(t + 12)[i]));
    let decay = [0.97, 0.6, 0.5, 0.92, 0.8, 0.75];
    let beta = [0.7, 0.31, 0.8, 0.5, 0.3, 0.4];
    let mut a: Vec<_> = (0..8).flat_map(sample).collect();
    let mut b = a.clone();
    for keep in 1..=6 {
        recover_rust(&mut a, &keys, &values, &decay, &beta, keep);
        candidate(&mut b, &keys, &values, &decay, &beta, keep);
        assert!(
            a.iter()
                .zip(&b)
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
            "keep={keep}"
        );
    }
}

#[cfg(all(test, feature = "runtime", qrox_blood))]
#[test]
#[ignore = "paired SIMD head benchmark, one worker"]
fn profile_blood_head() {
    // GDN keys are normalized before the recurrent update.
    let keys = std::array::from_fn(|t| {
        let x = sample(t);
        let norm = x[..D].iter().map(|v| v * v).sum::<f32>().sqrt();
        std::array::from_fn(|i| x[i] / norm)
    });
    let values = std::array::from_fn(|t| std::array::from_fn(|i| sample(t + 12)[i]));
    let decay = [0.97, 0.6, 0.5, 0.92, 0.8, 0.75];
    let beta = [0.7, 0.31, 0.8, 0.5, 0.3, 0.4];
    let initial: Vec<_> = (0..8).flat_map(sample).collect();
    for keep in 1..=6 {
        let mut times = [Vec::new(), Vec::new()];
        for rep in 0..42 {
            let mut rows = [initial.clone(), initial.clone()];
            for j in 0..2 {
                let mode = (rep + j) % 2;
                let head = if mode == 0 {
                    recover_rust
                } else {
                    recover_blood
                };
                let start = Instant::now();
                for _ in 0..64 {
                    head(
                        std::hint::black_box(&mut rows[mode]),
                        &keys,
                        &values,
                        &decay,
                        &beta,
                        keep,
                    );
                }
                let ns = start.elapsed().as_nanos() / 64;
                if rep >= 2 {
                    times[mode].push(ns);
                }
            }
            assert!(rows[0]
                .iter()
                .zip(&rows[1])
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
        }
        let med = times.map(|mut t| {
            t.sort_unstable();
            (t[19] + t[20]) / 2
        });
        println!("keep={keep} rust_blood_ns={med:?}");
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore]
fn profile_unpack6() {
    use std::{hint::black_box, time::Instant};
    let layer = synthetic_layer();
    let bas = std::array::from_fn(|i| std::array::from_fn(|t| sample(t)[i]));
    let rows: Vec<_> = (0..36).flat_map(sample).collect();
    let projected = rows.as_chunks::<6>().0;
    let run = |new: bool| -> [Input; 6] {
        if new {
            layer.unpack6(&bas, projected, false)
        } else {
            std::array::from_fn(|i| {
                layer.unpack(bas.map(|r| r[i]), projected.iter().map(|r| r[i]).collect())
            })
        }
    };
    for (a, b) in run(false).into_iter().zip(run(true)) {
        assert_eq!(a.qkv, b.qkv);
        assert_eq!(a.z, b.z);
        assert_eq!(a.g, b.g);
        assert_eq!(a.beta, b.beta);
    }
    let mut times = [Vec::new(), Vec::new()];
    for rep in 0..44 {
        for j in 0..2 {
            let m = (rep + j) % 2;
            let start = Instant::now();
            for _ in 0..30 {
                black_box(run(m == 1));
            }
            if rep >= 4 {
                times[m].push(start.elapsed().as_nanos() / 30);
            }
        }
    }
    println!(
        "unpack6 old_new_ns={:?}",
        times.map(|mut t| {
            t.sort_unstable();
            (t[19] + t[20]) / 2
        })
    );
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires UD-Q4_K_M first shard"]
fn profile_window6() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    for id in [0, 9] {
        let m = Layer::load(&idx, &mut r, id).unwrap();
        for threads in [4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(8 << 20)
                .build()
                .unwrap();
            let mut cache = [Cache::default(), Cache::default()];
            for c in &mut cache {
                c.temporal = true;
            }
            let mut hist = [History::default(), History::default()];
            let mut times: [Vec<f64>; 6] = Default::default();
            for round in 0..108 {
                let xs = std::array::from_fn(|t| sample(round * 6 + t));
                let mut outputs = [[[0.; 2048]; 6]; 2];
                let mut pair = [[0.; 2]; 2];
                let raw: Vec<_> = (0..36).flat_map(|i| sample(round * 36 + i)).collect();
                let projected = raw.as_chunks::<6>().0;
                for mode in [round % 2, 1 - round % 2] {
                    pool.install(|| {
                        WINDOW6.set(mode == 1);
                        let start = Instant::now();
                        let input =
                            m.temporal_inputs(&mut hist[mode], &[[0.; 6]; 64], projected, 6);
                        pair[mode][0] = start.elapsed().as_secs_f64() * 1e6;
                        black_box(input);
                        let start = Instant::now();
                        outputs[mode] = m.batch6(std::slice::from_mut(&mut cache[mode]), &xs);
                        pair[mode][1] = start.elapsed().as_secs_f64() * 1e6;
                    });
                }
                for (a, b) in outputs[0]
                    .as_flattened()
                    .iter()
                    .zip(outputs[1].as_flattened())
                {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                if round >= 8 {
                    for j in 0..2 {
                        for i in 0..2 {
                            times[2 * i + j].push(pair[i][j]);
                        }
                        times[4 + j].push(pair[1][j] / pair[0][j]);
                    }
                }
            }
            for (a, b) in cache[0].state.0.iter().zip(&cache[1].state.0) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(cache[0].history.past, cache[1].history.past);
            let medians = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                (v[49] + v[50]) / 2.
            });
            eprintln!("layer={id} threads={threads} us_and_ratios={medians:.4?}");
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
pub(super) fn check_mapped_tail<A: super::linear::Attention + Sync>(m: &A, rounds: usize) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.install(|| {
        let mut single: [A::Cache; 6] = Default::default();
        let mut mapped: [A::Cache; 6] = Default::default();
        for width in (2..=6).rev() {
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..rounds {
                let slots = [[1, 2, 2, 3, 3, 3], [4, 4, 4, 4, 5, 5], [0, 0, 0, 0, 0, 1]][round % 3];
                let x = std::array::from_fn(|i| sample(6 * round + i));
                let mut out = [[[0.; 2048]; 6]; 2];
                for k in [round % 2, 1 - round % 2] {
                    let start = Instant::now();
                    out[k] = if k == 0 {
                        std::array::from_fn(|i| {
                            if i < width {
                                m.step(&mut single[slots[i]], &x[i])
                            } else {
                                [0.; 2048]
                            }
                        })
                    } else {
                        m.step_slots(&mut mapped, &slots[..width], &x)
                    };
                    if round >= 2 {
                        times[k].push(start.elapsed().as_secs_f64() * 1e3);
                    }
                }
                for (a, b) in out[0][..width]
                    .as_flattened()
                    .iter()
                    .zip(out[1].as_flattened())
                {
                    assert_eq!(a.to_bits(), b.to_bits(), "round {round} {a} vs {b}");
                }
            }
            for i in 0..6 {
                let x = sample(1000 + i);
                let a = m.step(&mut single[i], &x);
                let b = m.step(&mut mapped[i], &x);
                for (a, b) in a.iter().zip(b) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            if rounds > 3 {
                eprintln!(
                    "mapped_tail width={width} median ms {:?}",
                    times.map(|mut v| {
                        v.sort_by(f64::total_cmp);
                        v[v.len() / 2]
                    })
                );
            }
        }
    });
}
#[cfg(all(test, feature = "runtime"))]
#[test]
fn mapped_tail_repeated_slots() {
    check_mapped_tail(&synthetic_projection_layer(217), 2);
}
#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires UD-Q4_K_M first shard"]
fn profile_mapped_tail() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    use super::linear::Attention;
    eprintln!("QSA layer 3");
    check_mapped_tail(&super::qsa::Layer::load(&idx, &mut r, 3).unwrap(), 33);
    for id in [0, 9] {
        eprintln!("GDN layer {id}");
        check_mapped_tail(&Layer::load(&idx, &mut r, id).unwrap(), 33);
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "paired full GDN verification and checkpoint restoration"]
fn profile_live_gdn() {
    let model = if let Some(path) = std::env::var_os("QROX_FIRST_SHARD") {
        let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        Layer::load(&idx, &mut r, 0).unwrap()
    } else {
        synthetic_projection_layer(853)
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(16 << 20)
        .build()
        .unwrap();
    pool.install(|| profile_prefixes(&model));
}
#[cfg(all(test, feature = "runtime"))]
fn profile_prefixes(model: &Layer) {
    let join_ba = std::env::var_os("QROX_COMPARE_JOIN_BA").is_some();
    let reuse = std::env::var_os("QROX_COMPARE_REUSE_TILE").is_some();
    let conv = std::env::var_os("QROX_COMPARE_CONV_LONG").is_some();
    let long = conv || std::env::var_os("QROX_COMPARE_PACK_LONG").is_some();
    assert!(!long || !join_ba);
    let prefix = reuse || long || join_ba || std::env::var_os("QROX_COMPARE_GDN_PREFIX").is_some();
    let scan = std::env::var_os("QROX_COMPARE_SCAN").is_some();
    let include_commit = std::env::var_os("QROX_SCAN_COMMIT").is_some();
    let reject = std::env::var_os("QROX_SCAN_REJECT").is_some();
    eprintln!("include_commit={include_commit} reject_first={reject}");
    let compare_rows = std::env::var("QROX_COMPARE_TAIL_ROWS")
        .ok()
        .map(|s| s.parse::<usize>().unwrap());
    assert!(!prefix || (!scan && compare_rows.is_none()));
    for direct in [false, true] {
        let max_live = if reuse { 6 } else if join_ba { 2 } else { 5 };
        for live in (if long { 4 } else { 2 })..=max_live {
            let mut caches: [[[Cache; 1]; 1]; 2] = Default::default();
            let mut saved = [Vec::new(), Vec::new()];
            let mut times: [Vec<u128>; 2] = Default::default();
            for round in 0..26 {
                let x = std::array::from_fn(|i| sample(round * 6 + i));
                let mut outputs = [[[0.; 2048]; 6]; 2];
                for step in 0..2 {
                    let m = (round + step) % 2;
                    checkpoint(&mut caches[m], &mut saved[m], direct);
                    let c = &mut caches[m][0];
                    c[0].temporal = true;
                    c[0].recording = true;
                    let full_width = m == 0 && compare_rows.is_none() && !prefix;
                    JOIN_BA.set(join_ba && m == 1);
                    BA_JOINS.set(0);
                    crate::parallel::PACK_LONG_CALLS.set([0; 2]);
                    INPUT_LONG.set(conv && m == 1);
                    BORROW_Z.set(conv);
                    BORROW_Z_CALLS.set(0);
                    crate::parallel::PACK_LONG.set(long && !conv && m == 1);
                    if reuse {
                        INPUT_PAIR.set(true);
                        REUSE_PAIR.set(m == 1);
                    }
                    crate::parallel::GDN_PREFIX.set(prefix && (reuse || long || join_ba || m == 1));
                    if prefix && live < 6 {
                        assert_eq!(model.direct_prefix(live), reuse || long || join_ba || m == 1);
                    }
                    crate::parallel::TAIL_ROWS
                        .set([if m == 0 { 0 } else { compare_rows.unwrap_or(0) }; 4]);
                    let scratch = c[0].pair_scratch.as_ptr();
                    let now = Instant::now();
                    outputs[m] = if scan && m == 0 {
                        model.mapped_steps(c, &x, None, live, 6)
                    } else {
                        model.mapped6(c, &x, None, if full_width { 6 } else { live })
                    };
                    let elapsed = now.elapsed();
                    if reuse {
                        assert_eq!(c[0].projected[0].1.len(), if m == 1 { 12288 } else { 8192 });
                        if round > 0 && m == 1 {
                            assert_eq!(c[0].projected[0].1.as_ptr(), scratch);
                        }
                    }
                    if conv {
                        assert_eq!(BORROW_Z_CALLS.get(), if direct { m } else { 0 });
                    } else if long {
                        let counts = crate::parallel::PACK_LONG_CALLS.get();
                        assert_eq!(counts[live - 4], 2 * m);
                    }
                    if join_ba {
                        assert_eq!(BA_JOINS.get(), m);
                    }
                    model.commit(
                        &mut c[0],
                        &mut saved[m][0][0],
                        if reject { 1 } else { 1 + round % live },
                    );
                    if round >= 5 {
                        times[m].push(
                            if include_commit {
                                now.elapsed()
                            } else {
                                elapsed
                            }
                            .as_micros(),
                        );
                    }
                }
                let equal = |a: &[f32], b: &[f32]| {
                    a.len() == b.len()
                        && a.iter()
                            .zip(b)
                            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
                };
                assert!(
                    equal(
                        outputs[0][..live].as_flattened(),
                        outputs[1][..live].as_flattened()
                    ),
                    "output {live} {round}"
                );
                let [a, b] = caches.each_ref().map(|c| &c[0][0]);
                assert!(equal(&a.state.0, &b.state.0), "state {live} {round}");
                assert!(
                    equal(a.history.past.as_flattened(), b.history.past.as_flattened()),
                    "history {live} {round}"
                );
            }
            let [full, short] = times.map(|mut t| {
                t.sort_unstable();
                t[t.len() / 2]
            });
            if reuse {
                eprintln!("reuse_gdn direct={direct} width={live} fresh_us={full} reuse_us={short}");
                continue;
            }
            if prefix {
                eprintln!(
                    "prefix_gdn direct={direct} width={live} prior_us={full} prefix_us={short}"
                );
                continue;
            }
            if scan {
                eprintln!("scan_gdn direct={direct} width={live} prior_us={full} short_us={short}");
                continue;
            }
            if let Some(rows) = compare_rows {
                eprintln!("tail_gdn rows={rows} direct={direct} width={live} raw_us={full} packed_us={short}");
                continue;
            }
            eprintln!(
                "live_gdn direct={direct} width={live} full_us={full} short_us={short} ratio={:.3}",
                full as f64 / short as f64
            );
        }
    }
}

#[cfg(all(
    test, feature = "runtime", target_arch = "x86_64",
    target_feature = "avx512vnni", target_feature = "avx512vl",
    target_feature = "f16c", target_feature = "fma"
))]
#[test]
#[ignore = "AVX-512 synthetic QKVZ and output projection timings"]
fn gdn_mix_prefix_matches_full_tile() {
    rayon::ThreadPoolBuilder::new().num_threads(4).stack_size(8 << 20).build().unwrap().install(|| {
        let mut m = synthetic_projection_layer(37);
        m.configure_projections(true, true, true);
        assert_eq!(m.release_raw_projections(), 34 << 20);
        for (input, blocks, rows) in [(true, 64, 12288), (false, 128, 2048)] {
            let x: Vec<_> = (0..6 * blocks).map(|i| qrox::q8::Block {
                scale: (0x3100 + (i % 199) as u16).to_le_bytes(),
                values: std::array::from_fn(|j| (i * 73 + j * 31) as i8),
            }).collect();
            let mut expected = vec![[0.; 6]; rows];
            m.projection6(input, &x, &mut expected);
            let mut out = vec![[0.; 6]; rows];
            for live in 3..=5 {
                let mut times = [vec![], vec![]];
                for i in 0..48 {
                    let short = matches!(i % 4, 1 | 2);
                    m.stripes.short_panel = short;
                    out.fill([-7.; 6]);
                    let start = std::time::Instant::now();
                    m.project_live(input, &x, &mut out, live);
                    let elapsed = start.elapsed();
                    for (a, b) in out.iter().zip(&expected) {
                        for j in 0..6 {
                            let want = if short && j >= live { -7. } else { b[j] };
                            assert_eq!(a[j].to_bits(), want.to_bits());
                        }
                    }
                    if i >= 8 {
                        times[short as usize].push(elapsed);
                    }
                }
                let [full, prefix] = times.map(|mut t| {
                    t.sort_unstable();
                    (t[9] + t[10]).as_secs_f64() * 5e5
                });
                println!("gdn_short rows={rows} live={live} full_us={full:.2} prefix_us={prefix:.2}");
            }
        }

        // Check the committed recurrent state across mixed widths, including
        // first rejection, partial acceptance and full acceptance.
        crate::parallel::GDN_PREFIX.set(true);
        INPUT_PAIR.set(true);
        REUSE_PAIR.set(true);
        m.stripes.pair_rows = 16;
        for direct in [false, true] {
            let mut caches: [[[Cache; 1]; 1]; 2] = Default::default();
            let mut saved = [Vec::new(), Vec::new()];
            for (round, (live, keep)) in [(3, 1), (2, 2), (5, 3), (4, 4), (3, 2), (2, 1)].into_iter().enumerate() {
                let x = std::array::from_fn(|i| sample(round * 6 + i));
                let mut outputs = [[[0.; 2048]; 6]; 2];
                for mode in 0..2 {
                    m.stripes.short_panel = mode == 1;
                    assert_eq!(m.short_inputs(live), mode == 1);
                    checkpoint(&mut caches[mode], &mut saved[mode], direct);
                    let c = &mut caches[mode][0];
                    c[0].temporal = true;
                    c[0].recording = true;
                    outputs[mode] = m.mapped6(c, &x, None, live);
                    m.commit(&mut c[0], &mut saved[mode][0][0], keep);
                }
                let equal = |a: &[f32], b: &[f32]| a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits());
                let [a, b] = caches.each_ref().map(|c| &c[0][0]);
                assert!(equal(outputs[0][..live].as_flattened(), outputs[1][..live].as_flattened()));
                assert!(equal(&a.state.0, &b.state.0));
                assert!(equal(a.history.past.as_flattened(), b.history.past.as_flattened()));
            }
        }
    });
}
