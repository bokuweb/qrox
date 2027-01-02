//! Qwen4 35B DFlash2 CPU draft. Only the target verifier commits tokens.
use super::*;
use rayon::prelude::*;
const PANEL_AVAILABLE: bool = cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
));
const H: usize = 2048;
const KV: usize = 256;
const W: usize = 2048;
const T: usize = 5 * H;
const V: usize = 248320;
const B: usize = 6;
type Pair = ([f32; KV], [f32; KV]);

// Seek directly to each tensor so we never buffer the entire checkpoint.
struct Reader<R> {
    source: std::cell::RefCell<R>,
    start: u64,
    header: serde_json::Value,
}
impl<R: io::Read + io::Seek> Reader<R> {
    fn new(mut source: R) -> io::Result<Self> {
        let mut prefix = [0; 8];
        source.read_exact(&mut prefix)?;
        let len = u64::from_le_bytes(prefix);
        if len > 1024 * 1024 {
            return Err(invalid());
        }
        let mut h = vec![0; len as usize];
        source.read_exact(&mut h)?;
        Ok(Self {
            source: std::cell::RefCell::new(source),
            start: 8 + len,
            header: serde_json::from_slice(&h)?,
        })
    }
    // Metadata and JSON padding vary across exports of the same architecture.
    // Require exactly the expected contiguous tensor payload before loading it.
    fn validate_layout(&self, file_len: u64, count: usize, bytes: u64) -> io::Result<()> {
        if file_len.checked_sub(self.start) != Some(bytes) {
            return Err(invalid());
        }
        let mut ranges = Vec::new();
        for (name, tensor) in self.header.as_object().ok_or_else(invalid)? {
            if name == "__metadata__" {
                continue;
            }
            let offsets = tensor["data_offsets"].as_array().ok_or_else(invalid)?;
            let [lo, hi] = offsets.as_slice() else {
                return Err(invalid());
            };
            ranges.push((lo.as_u64().ok_or_else(invalid)?, hi.as_u64().ok_or_else(invalid)?));
        }
        ranges.sort_unstable();
        let mut end = 0;
        for &(lo, hi) in &ranges {
            if lo != end || hi <= lo {
                return Err(invalid());
            }
            end = hi;
        }
        if end != bytes || ranges.len() != count {
            return Err(invalid());
        }
        Ok(())
    }
    fn raw(&self, name: &str, dims: &[usize]) -> io::Result<Vec<u8>> {
        let t = &self.header[name];
        let o = &t["data_offsets"];
        let lo = o[0].as_u64().ok_or_else(invalid)?;
        let hi = o[1].as_u64().ok_or_else(invalid)?;
        let size = dims
            .iter()
            .try_fold(2usize, |n, d| n.checked_mul(*d))
            .ok_or_else(invalid)?;
        if t["dtype"] != "BF16"
            || t["shape"] != serde_json::json!(dims)
            || hi.checked_sub(lo) != Some(size as u64)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("incompatible DFlash2 tensor {name}"),
            ));
        }
        let mut source = self.source.borrow_mut();
        source.seek(io::SeekFrom::Start(
            self.start.checked_add(lo).ok_or_else(invalid)?,
        ))?;
        let mut b = vec![0; size];
        source.read_exact(&mut b)?;
        Ok(b)
    }
    fn vec(&self, name: &str, dims: &[usize]) -> io::Result<Vec<f32>> {
        Ok(self
            .raw(name, dims)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| bf(*x))
            .collect())
    }
    fn matrix(&self, name: &str, rows: usize, width: usize) -> io::Result<Matrix> {
        let blocks = self
            .raw(name, &[rows, width])?
            .as_chunks::<64>()
            .0
            .par_iter()
            .map(|b| quant(&std::array::from_fn(|i| bf([b[2 * i], b[2 * i + 1]]))))
            .collect();
        Ok(Matrix {
            blocks: crate::gguf::Blocks::Owned(blocks),
            rows,
            width,
        })
    }
}
fn bf(b: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(b) as u32) << 16)
}
struct Conv {
    base: Vec<f32>,
    proj: Matrix,
    norm: Vec<f32>,
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[derive(Default)]
struct LayerPanels {
    attention: Option<[crate::panel::Projection<64>; 2]>,
    up_gate: crate::panel::Projection<64>,
    down: crate::panel::Projection<192>,
}

struct Layer {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    panels: Option<LayerPanels>,
    a: Conv,
    m: Conv,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    qn: Vec<f32>,
    kn: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum DraftVocab {
    Fixed(usize),
    Auto,
}

impl DraftVocab {
    pub(super) fn load(key: &str) -> io::Result<Self> {
        match std::env::var_os(key) {
            None => Ok(Self::Fixed(V)),
            Some(v) if v == "auto" => Ok(Self::Auto),
            Some(v) => v.to_str().and_then(|s| s.parse().ok())
                .filter(|n| (32..=V).contains(n))
                .map(Self::Fixed).ok_or_else(invalid),
        }
    }

    pub(super) fn prefix(self, history: &[u64]) -> usize {
        if let Self::Fixed(n) = self {
            return n;
        }
        // Repeated IDs are already in the history supplement. Widen only
        // for two new IDs outside the current tier in the last 16 tokens.
        let mut high = 0;
        let mut second = 0;
        for i in history.len().saturating_sub(16)..history.len() {
            let id = history[i];
            if id < 4096 || id >= V as u64 || id <= second || history[..i].contains(&id) {
                continue;
            }
            second = second.max(high.min(id));
            high = high.max(id);
        }
        match second {
            0..=4095 => 4096,
            4096..=32767 => 32768,
            32768..=98303 => 98304,
            _ => V,
        }
    }
}

#[test]
fn draft_vocab_tracks_only_recent_first_occurrences() {
    let auto = DraftVocab::Auto;
    assert_eq!(auto.prefix(&[]), 4096);
    assert_eq!(auto.prefix(&[100000, 100000, V as u64]), 4096);
    assert_eq!(auto.prefix(&[4096, 100000]), 32768);
    assert_eq!(auto.prefix(&[100000, 32768, 40000]), 98304);
    assert_eq!(auto.prefix(&[100000, 98304]), V);
    let mut h = vec![100000, 98304];
    h.extend([0; 14]);
    assert_eq!(auto.prefix(&h), V);
    h.push(100000);
    assert_eq!(auto.prefix(&h), 4096);
    assert_eq!(DraftVocab::Fixed(32).prefix(&h), 32);
}

// Keep original vocabulary IDs for the successor codebook and the verifier.
pub(super) fn draft_pages(prefix: usize, history: &[u64]) -> Option<Vec<usize>> {
    use crate::parallel::DRAFT_PAGE;
    if prefix == V {
        return None;
    }
    let mut seen = vec![false; V.div_ceil(DRAFT_PAGE)];
    seen[..prefix.div_ceil(DRAFT_PAGE)].fill(true);
    for &id in history {
        if id < V as u64 {
            seen[id as usize / DRAFT_PAGE] = true;
        }
    }
    Some(
        seen.iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(i))
            .collect(),
    )
}

pub(super) struct Weights {
    layers: Vec<Layer>,
    pub(super) panel_enabled: bool,
    fc: Matrix,
    hn: Vec<f32>,
    norm: Vec<f32>,
    selector: Matrix,
    vocab: DraftVocab,
    sparse: bool,
    head5: bool,
    pred: Vec<u8>,
    succ: Vec<u8>,
}
impl Weights {
    pub fn load(path: std::ffi::OsString) -> io::Result<Self> {
        let mode = match std::env::var("QROX_DFLASH_PANEL").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        };
        Self::load_panels(path, mode)
    }

    fn load_panels(path: std::ffi::OsString, mode: u8) -> io::Result<Self> {
        let panel_enabled = mode > 0 && PANEL_AVAILABLE;
        let attention = mode == 2 && panel_enabled;
        let start = Instant::now();
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let r = Reader::new(file)?;
        r.validate_layout(file_len, 81, 790_317_568)?;
        let mut layers = Vec::new();
        for i in 0..5 {
            let mat = |s: &str, n, k| r.matrix(&format!("layers.{i}.{s}.weight"), n, k);
            let norm = |s: &str, n| r.vec(&format!("layers.{i}.{s}.weight"), &[n]);
            let conv = |s: &str, l: &str| -> io::Result<Conv> {
                Ok(Conv {
                    base: r.vec(&format!("layers.{i}.{s}_conv.base_kernel"), &[2, 2, H])?,
                    proj: mat(&format!("{s}_conv.kernel_projection"), 512, H)?,
                    norm: norm(l, H)?,
                })
            };
            layers.push(Layer {
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512vl",
                    target_feature = "f16c",
                    target_feature = "fma"
                ))]
                panels: None,
                a: conv("attention", "input_layernorm")?,
                m: conv("mlp", "post_attention_layernorm")?,
                q: mat("self_attn.q_proj", H, H)?,
                k: mat("self_attn.k_proj", KV, H)?,
                v: mat("self_attn.v_proj", KV, H)?,
                o: mat("self_attn.o_proj", H, H)?,
                qn: norm("self_attn.q_norm", 128)?,
                kn: norm("self_attn.k_norm", 128)?,
                gate: mat("mlp.gate_proj", 6144, H)?,
                up: mat("mlp.up_proj", 6144, H)?,
                down: mat("mlp.down_proj", H, 6144)?,
            });
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if panel_enabled {
                layers[i].pack_panels(attention);
            }
        }
        println!("dflash_mlp_panel={panel_enabled}");
        println!("dflash_attention_panel={attention}");
        let head5 = PANEL_AVAILABLE && std::env::var("QROX_DFLASH_HEAD5").as_deref() == Ok("1");
        let w = Self {
            panel_enabled,
            head5,
            sparse: std::env::var("QROX_DFLASH_SPARSE").as_deref() == Ok("1"),
            vocab: DraftVocab::load("QROX_DFLASH_VOCAB")?,
            layers,
            fc: r.matrix("fc.weight", H, T)?,
            hn: r.vec("hidden_norm.weight", &[H])?,
            norm: r.vec("norm.weight", &[H])?,
            selector: r.matrix("candidate_selector.hidden_projection.weight", 256, H)?,
            pred: r.raw("candidate_selector.predecessor_codebook", &[V, 256])?,
            succ: r.raw("candidate_selector.successor_codebook", &[V, 256])?,
        };
        println!(
            "dflash_load_ms={:.2}",
            start.elapsed().as_secs_f64() * 1000.
        );
        println!("dflash_head5={}", w.head5);
        Ok(w)
    }
}
fn norm(x: &mut [f32], w: &[f32]) {
    let scale = (x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32 + 1e-6)
        .sqrt()
        .recip();
    for (v, a) in x.iter_mut().zip(w) {
        *v *= scale * a
    }
}
// Q and K use the same absolute positions in every draft layer.
struct Rotation {
    sin: [f32; 64],
    cos: [f32; 64],
}
fn rotations(pos: usize) -> [Rotation; B] {
    static FREQ: std::sync::LazyLock<[f64; 64]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|j| 1e7f64.powf(-(j as f64) / 64.)));
    let freq = &*FREQ;
    std::array::from_fn(|i| {
        let mut r = Rotation {
            sin: [0.; 64],
            cos: [0.; 64],
        };
        for (j, &f) in freq.iter().enumerate() {
            let (sn, cs) = ((pos + i) as f64 * f).sin_cos();
            r.sin[j] = sn as f32;
            r.cos[j] = cs as f32;
        }
        r
    })
}
fn rotate(x: &mut [f32], w: &[f32], r: &Rotation) {
    for head in x.chunks_exact_mut(128) {
        norm(head, w);
        for j in 0..64 {
            let (a, b) = (head[j], head[j + 64]);
            head[j] = a * r.cos[j] - b * r.sin[j];
            head[j + 64] = b * r.cos[j] + a * r.sin[j];
        }
    }
}
fn mm(m: &Matrix, x: &[f32]) -> Vec<f32> {
    if x.len() == 3 * m.width {
        let y = multiply::<3>(m, x);
        return (0..3).flat_map(|t| y.iter().map(move |v| v[t])).collect();
    }
    let y = multiply::<B>(m, x);
    (0..B).flat_map(|t| y.iter().map(move |v| v[t])).collect()
}
#[cfg(test)]
thread_local! {
    static REFERENCE_CONV: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
}
impl Conv {
    fn pre(&self, r: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut x = r.to_vec();
        for row in x.chunks_exact_mut(H) {
            norm(row, &self.norm)
        }
        let p = mm(&self.proj, &x);
        #[cfg(test)]
        if REFERENCE_CONV.get() {
            return (self.apply(&x, &p, 0), p);
        }
        self.convolve::<false>(&mut x, &[], &p);
        (x, p)
    }

    // The pre-convolution overwrites x backwards so t-1 is still intact.
    // The post-convolution reads a separate projection and adds directly to r.
    fn convolve<const ADD: bool>(&self, dst: &mut [f32], src: &[f32], p: &[f32]) {
        assert!(dst.len() == B * H || dst.len() == 3 * H);
        if ADD {
            assert_eq!(src.len(), dst.len());
        }
        let side = if ADD { 2 } else { 0 };
        let base = &self.base[side * H..(side + 2) * H];
        for t in (0..dst.len() / H).rev() {
            let (past, rows) = dst.split_at_mut(t * H);
            let prev = if ADD { &src[..t * H] } else { &past[..] };
            let factors = &p[t * 512 + side * 128..t * 512 + side * 128 + 256];
            let row = &mut rows[..H];
            for (g, y) in row.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let c = g * 16;
                let input = if ADD {
                    &src[t * H + c..t * H + c + 16]
                } else {
                    &y[..]
                };
                // LLVM otherwise vectorizes across groups using strided gathers.
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                {
                    use std::arch::x86_64::*;
                    // Each input and output group has 16 channels. c+16 <= H,
                    // and base contains two full rows. Read y before overwriting it.
                    unsafe {
                        let mul = |a: &[f32], offset: usize, f: f32| {
                            _mm512_mul_ps(
                                _mm512_loadu_ps(a.as_ptr()),
                                _mm512_add_ps(
                                    _mm512_loadu_ps(base.as_ptr().add(offset)),
                                    _mm512_set1_ps(f),
                                ),
                            )
                        };
                        let mut v = _mm512_add_ps(_mm512_setzero_ps(), mul(input, c, factors[g]));
                        if t != 0 {
                            let last = &prev[(t - 1) * H + c..(t - 1) * H + c + 16];
                            v = _mm512_add_ps(v, mul(last, H + c, factors[128 + g]));
                        }
                        if ADD {
                            v = _mm512_add_ps(_mm512_loadu_ps(y.as_ptr()), v);
                        }
                        _mm512_storeu_ps(y.as_mut_ptr(), v);
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                {
                    let mut v = [0f32; 16];
                    for i in 0..16 {
                        v[i] += input[i] * (base[c + i] + factors[g]);
                    }
                    if t != 0 {
                        let last = &prev[(t - 1) * H + c..(t - 1) * H + c + 16];
                        for i in 0..16 {
                            v[i] += last[i] * (base[H + c + i] + factors[128 + g]);
                        }
                    }
                    if ADD {
                        for i in 0..16 {
                            y[i] += v[i];
                        }
                    } else {
                        *y = v;
                    }
                }
            }
        }
    }
    fn add(&self, r: &mut [f32], x: &[f32], p: &[f32]) {
        #[cfg(test)]
        if REFERENCE_CONV.get() {
            for (a, b) in r.iter_mut().zip(self.apply(x, p, 1)) {
                *a += b;
            }
            return;
        }
        self.convolve::<true>(r, x, p);
    }

    #[cfg(test)]
    fn apply(&self, x: &[f32], p: &[f32], side: usize) -> Vec<f32> {
        let mut y = vec![0.; x.len()];
        for t in 0..B {
            for j in 0..=t.min(1) {
                let k = side * 2 + j;
                for c in 0..H {
                    y[t * H + c] +=
                        x[(t - j) * H + c] * (self.base[k * H + c] + p[t * 512 + k * 128 + c / 16]);
                }
            }
        }
        y
    }
}
fn attention_per_head(q: &[f32], history: &[Pair], block: &[Pair]) -> Vec<f32> {
    let mut a = vec![0.; q.len()];
    a.par_chunks_mut(128).enumerate().for_each(|(h, y)| {
        let t = h / 16;
        let g = (h % 16 / 8) * 128;
        let query = &q[h * 128..][..128];
        let keys = history
            .iter()
            .chain(&block[..=t])
            .skip((history.len() + t + 1).saturating_sub(W));
        let mut scores: Vec<f32> = keys
            .clone()
            .map(|(k, _)| {
                query
                    .iter()
                    .zip(&k[g..g + 128])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / 128f32.sqrt()
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for s in &mut scores {
            *s = (*s - max).exp()
        }
        let sum = scores.iter().sum::<f32>();
        for ((_, v), s) in keys.zip(scores) {
            let w = s / sum;
            for (dst, val) in y.iter_mut().zip(&v[g..g + 128]) {
                *dst += val * w
            }
        }
    });

    a
}
fn attention(q: &[f32], history: &[Pair], block: &[Pair]) -> Vec<f32> {
    if history.len() < 128 {
        attention_per_head(q, history, block)
    } else {
        attention_grouped(q, history, block)
    }
}

// Eight query heads share one KV head. Vectorize across heads so that
// every dot product and weighted sum retains its scalar reduction order.
fn attention_grouped(q: &[f32], history: &[Pair], block: &[Pair]) -> Vec<f32> {
    grouped_keys::<4>(q, history, block)
}

fn grouped_keys<const K: usize>(q: &[f32], history: &[Pair], block: &[Pair]) -> Vec<f32> {
    let mut a = vec![0.; q.len()];
    a.par_chunks_exact_mut(1024)
        .enumerate()
        .for_each(|(group, y)| {
            let t = group / 2;
            let g = (group % 2) * 128;
            let query: [[f32; 8]; 128] =
                std::array::from_fn(|j| std::array::from_fn(|h| q[group * 1024 + h * 128 + j]));
            let skip = (history.len() + t + 1).saturating_sub(W);
            let keys = &history[skip..];
            let mut max = [f32::NEG_INFINITY; 8];
            let mut scores = Vec::with_capacity(keys.len() + t + 1);
            let mut push = |mut s: [f32; 8]| {
                for h in 0..8 {
                    s[h] /= 128f32.sqrt();
                    max[h] = max[h].max(s[h]);
                }
                scores.push(s);
            };
            // Independent accumulators overlap dependent adds without
            // changing the reduction order within a single dot product.
            let (chunks, tail) = keys.as_chunks::<K>();
            for chunk in chunks {
                let mut sums = [[0f32; 8]; K];
                for (j, row) in query.iter().enumerate() {
                    for (sum, (k, _)) in sums.iter_mut().zip(chunk) {
                        let v = k[g + j];
                        for h in 0..8 {
                            sum[h] += row[h] * v;
                        }
                    }
                }
                for s in sums {
                    push(s);
                }
            }
            for (k, _) in tail.iter().chain(&block[..=t]) {
                let mut s = [0f32; 8];
                for (row, &v) in query.iter().zip(&k[g..g + 128]) {
                    for h in 0..8 {
                        s[h] += row[h] * v;
                    }
                }
                push(s);
            }
            let mut sum = [0f32; 8];
            for s in &mut scores {
                for h in 0..8 {
                    s[h] = (s[h] - max[h]).exp();
                    sum[h] += s[h];
                }
            }
            // Reuse each output lane across K consecutive values before
            // storing it. The current block stays causal, even at a window edge.
            for (chunk, weights) in chunks.iter().zip(scores.chunks_exact(K)) {
                for (h, head) in y.chunks_exact_mut(128).enumerate() {
                    let w: [f32; K] = std::array::from_fn(|k| weights[k][h] / sum[h]);
                    for (j, dst) in head.iter_mut().enumerate() {
                        for k in 0..K {
                            *dst += chunk[k].1[g + j] * w[k];
                        }
                    }
                }
            }
            for ((_, v), s) in tail
                .iter()
                .chain(&block[..=t])
                .zip(&scores[chunks.len() * K..])
            {
                for (h, head) in y.chunks_exact_mut(128).enumerate() {
                    let w = s[h] / sum[h];
                    for (dst, val) in head.iter_mut().zip(&v[g..g + 128]) {
                        *dst += val * w;
                    }
                }
            }
        });
    a
}
fn packed_input(x: &[f32]) -> Vec<qrox::q8::Block> {
    assert_eq!(x.len(), B * H);
    x.as_chunks::<32>().0.iter().map(quant).collect()
}
impl Layer {
    fn kv(&self, x: &[qrox::q8::Block], rope: &[Rotation; B]) -> Vec<Pair> {
        let mut out = vec![[0.; B]; 2 * KV];
        // Separate projections stay below the row-splitting threshold.
        assert!(matvec6(&self.k.blocks, x, &mut out[..KV]));
        assert!(matvec6(&self.v.blocks, x, &mut out[KV..]));
        self.pairs(&out, rope)
    }
    fn pairs(&self, out: &[[f32; B]], rope: &[Rotation; B]) -> Vec<Pair> {
        let (k, v) = out.split_at(KV);
        (0..B)
            .map(|i| {
                let mut key = std::array::from_fn(|j| k[j][i]);
                rotate(&mut key, &self.kn, &rope[i]);
                (key, std::array::from_fn(|j| v[j][i]))
            })
            .collect()
    }
    fn project(m: &Matrix, x: &[qrox::q8::Block]) -> Vec<[f32; B]> {
        let mut out = vec![[0.; B]; m.rows];
        assert!(matvec6(&m.blocks, x, &mut out));
        out
    }

    fn silu_blocks(up: &[[f32; B]], gate: &[[f32; B]]) -> Vec<qrox::q8::Block> {
        assert_eq!(up.len(), gate.len());
        assert!(up.len().is_multiple_of(32));
        // Gather one down-projection block at a time. Keep the exact SiLU order.
        let width = up.len() / 32;
        (0..B * width)
            .into_par_iter()
            .with_min_len(16)
            .map(|i| {
                let t = i / width;
                let base = (i % width) * 32;
                quant(&std::array::from_fn(|j| {
                    let g = gate[base + j][t];
                    up[base + j][t] * (g / (1. + (-g).exp()))
                }))
            })
            .collect()
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    fn pack_panels(&mut self, attention: bool) {
        let mut panels = LayerPanels::default();
        panels
            .up_gate
            .configure_pair(true, &self.up.blocks, &self.gate.blocks);
        // Discard each original projection before packing the next.
        self.up.blocks = Default::default();
        self.gate.blocks = Default::default();
        panels.down.configure(true, &self.down.blocks);
        self.down.blocks = Default::default();
        if attention {
            // K/V also serve variable-width committed history, so keep them raw.
            let mut qo: [crate::panel::Projection<64>; 2] = Default::default();
            for (panel, matrix) in qo.iter_mut().zip([&mut self.q, &mut self.o]) {
                panel.configure(true, &matrix.blocks);
                matrix.blocks = Default::default();
            }
            panels.attention = Some(qo);
        }
        self.panels = Some(panels);
    }

    fn attention_projection<const OUTPUT: bool>(&self, input: &[qrox::q8::Block]) -> Vec<f32> {
        let matrix = if OUTPUT { &self.o } else { &self.q };
        let y = (|| {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if let Some(qo) = self.panels.as_ref().and_then(|p| p.attention.as_ref()) {
                let mut out = vec![[0.; B]; H];
                qo[OUTPUT as usize].project6::<2>(input, &mut out);
                return out;
            }
            Self::project(matrix, input)
        })();
        (0..B).flat_map(|t| y.iter().map(move |v| v[t])).collect()
    }

    fn paired_mlp(&self, x: &[f32]) -> Vec<f32> {
        let input = packed_input(x);
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if let Some(panels) = &self.panels {
            let mut both = vec![[0.; B]; self.up.rows + self.gate.rows];
            panels.up_gate.project6::<2>(&input, &mut both);
            let (up, gate) = both.split_at(self.up.rows);
            let packed = Self::silu_blocks(up, gate);
            let mut y = vec![[0.; B]; H];
            panels.down.project6::<2>(&packed, &mut y);
            return (0..B).flat_map(|t| y.iter().map(move |v| v[t])).collect();
        }
        let (up, gate) = rayon::join(
            || Self::project(&self.up, &input),
            || Self::project(&self.gate, &input),
        );
        let packed = Self::silu_blocks(&up, &gate);
        let y = Self::project(&self.down, &packed);
        (0..B).flat_map(|t| y.iter().map(move |v| v[t])).collect()
    }

    // Causal convolution and attention only read earlier rows. For capped
    // verification keep the anchor and both scores needed by weak_prefix.
    fn prefix3(&self, r: &mut [f32], history: &[Pair], rope: &[Rotation; B]) {
        assert_eq!(r.len(), 3 * H);
        let (x, p) = self.a.pre(r);
        let (mut q, (k, v)) = rayon::join(
            || mm(&self.q, &x),
            || rayon::join(|| multiply::<3>(&self.k, &x), || multiply::<3>(&self.v, &x)),
        );
        let block: [Pair; 3] = std::array::from_fn(|i| {
            let mut key = std::array::from_fn(|j| k[j][i]);
            rotate(&mut key, &self.kn, &rope[i]);
            rotate(&mut q[i * H..(i + 1) * H], &self.qn, &rope[i]);
            (key, std::array::from_fn(|j| v[j][i]))
        });
        let a = attention(&q, history, &block);
        self.a.add(r, &mm(&self.o, &a), &p);
        let (x, p) = self.m.pre(r);
        let (mut up, gate) = rayon::join(|| mm(&self.up, &x), || mm(&self.gate, &x));
        for (u, g) in up.iter_mut().zip(gate) {
            *u *= g / (1. + (-g).exp())
        }
        self.m.add(r, &mm(&self.down, &up), &p);
    }

    fn forward<const PAIRED: bool>(
        &self,
        r: &mut [f32],
        history: &[Pair],
        rope: &[Rotation; B],
        attend: impl Fn(&[f32], &[Pair], &[Pair]) -> Vec<f32>,
    ) {
        let (x, p) = self.a.pre(r);
        let (mut q, block) = if PAIRED {
            let input = packed_input(&x);
            rayon::join(
                || self.attention_projection::<false>(&input),
                || self.kv(&input, rope),
            )
        } else {
            let input = packed_input(&x);
            (
                self.attention_projection::<false>(&input),
                self.kv(&input, rope),
            )
        };
        for (i, row) in q.chunks_exact_mut(H).enumerate() {
            rotate(row, &self.qn, &rope[i])
        }

        let a = attend(&q, history, &block);
        self.a
            .add(r, &self.attention_projection::<true>(&packed_input(&a)), &p);
        let (x, p) = self.m.pre(r);
        if PAIRED {
            self.m.add(r, &self.paired_mlp(&x), &p);
            return;
        }
        let mut up = mm(&self.up, &x);
        for (u, g) in up.iter_mut().zip(mm(&self.gate, &x)) {
            *u *= g / (1. + (-g).exp())
        }
        self.m.add(r, &mm(&self.down, &up), &p);
    }
}
// Attention already skips history outside its causal window. Leave a
// short stale prefix so we move the live window only once per ~43 drafts.
const KV_SLACK: usize = 256;
fn append_history(cache: &mut Vec<Pair>, block: &[Pair]) {
    let end = cache.len() + block.len();
    if end > W + KV_SLACK {
        cache.drain(..end - W);
    } else if end > cache.capacity() && cache.capacity() * 2 > W + KV_SLACK {
        cache.reserve_exact(W + KV_SLACK - cache.len());
    }
    cache.extend_from_slice(block);
}

// Replaying target captures needs the vocabulary, not the 40-layer trunk.
struct DraftSource<'a> {
    idx: &'a Index,
    out: &'a Matrix,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    head16: Option<&'a (Vec<qrox::q8::Head16>, bool)>,
}

#[derive(Default)]
pub(super) struct State {
    pub(super) pack_fc: bool,
    pub(super) live_context: bool,
    pub(super) probe: Option<[usize; 16]>,
    pending: Vec<f32>,
    base: usize,
    kv: [Vec<Pair>; 5],
    ctx: Duration,
    layers: Duration,
    head: Duration,
    calls: usize,
    prefix_calls: usize,
    #[cfg(test)]
    ranks: [[u64; 16]; 5],
    pub(super) score_prefix: bool,
    conditional: [f32; 5],
    #[cfg(test)]
    wide: Vec<(f32, usize)>,
    #[cfg(test)]
    tree: Vec<(usize, u64, f32)>,
    #[cfg(test)]
    look: Option<Lookahead>,
    suffix: Option<Box<Suffix>>,
    pub(super) reuse_suffix: bool,
    pub(super) live_limit: usize,
    reused: usize,
    weak: usize,
    pauses: usize,
}
// Retain the unused selector inputs, never hidden states or KV entries.
// The new anchor may be a correction, so rerank every remaining position.
struct Suffix {
    pos: usize,
    lists: [[(f32, usize); 16]; 5],
    features: Vec<f32>,
}

impl Suffix {
    fn rank(&self, w: &Weights, offset: usize, anchor: u64) -> ([u64; 5], [f32; 5]) {
        assert!(offset < 5);
        let mut parent = anchor as usize;
        let mut ids = [0; 5];
        let mut gaps = [0.; 5];
        for i in offset..5 {
            let mut first = (f32::NEG_INFINITY, 0);
            let mut second = f32::NEG_INFINITY;
            for (mut score, id) in self.lists[i] {
                let read = |b: &[u8], token: usize, j| {
                    let k = (token * 256 + j) * 2;
                    bf([b[k], b[k + 1]])
                };
                for j in 0..256 {
                    score += read(&w.pred, parent, j)
                        * self.features[(i + 1) * 256 + j]
                        * read(&w.succ, id, j);
                }
                if score > first.0 {
                    second = first.0;
                    first = (score, id);
                } else {
                    second = second.max(score);
                }
            }
            if !first.0.is_finite() {
                gaps.fill(f32::NAN);
                break;
            }
            parent = first.1;
            ids[i - offset] = parent as u64;
            gaps[i - offset] = first.0 - second;
        }
        (ids, gaps)
    }
}

// Maximize expected accepted tokens for a two-guess chain. The second
// position's shortlist depends on the first token via the selector only.
#[cfg(test)]
#[derive(Debug, PartialEq)]
struct Lookahead {
    ids: [u64; 2],
    branches: usize,
}

#[cfg(test)]
fn lookahead(
    mut first: [(f32, u64); 16],
    next: impl Fn(u64) -> [(f32, usize); 16],
) -> Lookahead {
    first.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut result = Lookahead { ids: [0; 2], branches: 0 };
    let mut best = 0.;
    let max = first[0].0;
    for (score, parent) in first {
        let weight = (score - max).exp();
        // Even a certain continuation cannot improve this prefix.
        if 2. * weight <= best {
            break;
        }
        let children = next(parent);
        result.branches += 1;
        let (top, token) = children.iter().copied().reduce(|a, b| {
            if b.0 > a.0 { b } else { a }
        }).unwrap();
        let mass: f32 = children.iter().map(|c| (c.0 - top).exp()).sum();
        let value = weight * (1. + mass.recip());
        if value > best {
            best = value;
            result.ids = [parent, token as u64];
        }
    }
    result
}

#[cfg(test)]
#[test]
fn lookahead_prices_the_parent_and_prunes_weak_alternatives() {
    let mut first = [(-4., 0); 16];
    first[0] = (0., 4);
    first[1] = (-0.1, 5);
    let next = |id| {
        let mut row = [(0., 1); 16];
        if id == 5 {
            row[2] = (10., 7);
        }
        row
    };
    assert_eq!(lookahead(first, next), Lookahead { ids: [5, 7], branches: 2 });
    first[1].0 = -1.;
    assert_eq!(lookahead(first, next), Lookahead { ids: [4, 1], branches: 1 });
}

// Diagnostic only: best-first expansion by path probability, normalized
// over the selector shortlist. Node zero is the already known anchor.
#[cfg(test)]
fn proposal_tree(
    anchor: usize,
    scores: impl Fn(usize, usize) -> [(f32, usize); 16],
) -> Vec<(usize, u64, f32)> {
    let mut tree = Vec::new();
    let mut frontier = vec![(0f32, 0, anchor, 0)];
    while tree.len() < 15 {
        let best = frontier.iter().enumerate()
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0).then_with(|| b.0.cmp(&a.0)))
            .unwrap().0;
        let (logp, parent, token, depth) = frontier.remove(best);
        if depth > 0 {
            tree.push((parent, token as u64, logp.exp()));
        }
        if depth == 5 || tree.len() == 15 {
            continue;
        }
        let choices = scores(depth, token);
        let max = choices.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max);
        let norm = choices.iter().map(|x| (x.0 - max).exp()).sum::<f32>().ln();
        for (score, id) in choices {
            frontier.push((logp + (score - max) - norm, tree.len(), id, depth + 1));
        }
    }
    tree
}

#[cfg(test)]
fn tree_matches(tree: &[(usize, u64, f32)], gold: &[u64]) -> usize {
    let mut parent = 0;
    for (depth, &token) in gold.iter().enumerate() {
        let Some(index) = tree.iter().position(|&(p, id, _)| (p, id) == (parent, token)) else {
            return depth;
        };
        parent = index + 1;
    }
    gold.len()
}

#[test]
fn tree_uses_branch_parent_and_respects_budget() {
    let tree = proposal_tree(1, |depth, parent| {
        std::array::from_fn(|j| {
            let score = if j == 0 { 0. } else if j == 1 && depth == 0 { -0.2 } else { -20. };
            (score, parent * 2 + j)
        })
    });
    assert_eq!(tree_matches(&tree[..5], &[2, 4, 8, 16, 32]), 5);
    assert_eq!(tree_matches(&tree[..5], &[3, 7]), 0);
    assert_eq!(tree_matches(&tree[..10], &[3, 6, 12, 24, 48]), 5);
    assert_eq!(tree_matches(&tree, &[3, 4]), 1);
}

// Approximate conditional probabilities within the selector shortlist.
// Preserve the two-row floor used by the grouped verifier.
fn prefix_limit(probabilities: &[f32; 5], cap: usize, cutoff: f32) -> usize {
    let mut survival = 1.;
    for (i, &p) in probabilities.iter().take(cap.saturating_sub(1)).enumerate() {
        survival *= p;
        if !survival.is_finite() || survival < cutoff {
            return (i + 1).max(2).min(cap);
        }
    }
    cap
}

#[test]
fn shortlist_limit_preserves_pair_and_caps() {
    for cap in 0..=6 {
        assert_eq!(prefix_limit(&[1.; 5], cap, 0.4), cap);
        assert_eq!(prefix_limit(&[0.; 5], cap, 0.4), cap.min(2));
        assert_eq!(prefix_limit(&[0.8, 0.5, 0.9, 1., 1.], cap, 0.4), cap.min(3));
        assert_eq!(prefix_limit(&[1., 1., f32::NAN, 1., 1.], cap, 0.4), cap.min(3));
    }
}

impl State {
    #[cfg(test)]
    fn new(first_query: usize) -> Self {
        Self::with_history(first_query, W - 1)
    }
    // Only restrict the initial draft history. Later committed positions
    // refill the normal window, with absolute RoPE positions unchanged.
    pub fn with_history(first_query: usize, limit: usize) -> Self {
        assert!((1..W).contains(&limit));
        // The first query can only attend W-1 previous positions.
        // Allow a wide lookup and alignment padding before the first
        // projection, without doubling a nearly full context buffer.
        let visible = first_query.min(limit);
        let capacity = if visible >= 256 {
            (visible + 36).next_multiple_of(B) * T
        } else {
            0
        };
        Self {
            pending: Vec::with_capacity(capacity),
            base: first_query - visible,
            ..Self::default()
        }
    }
    pub fn begin_pass(&mut self, pos: usize) {
        // Only the pass start is committed. A later tile can be rejected,
        // so its cursor must never be used to evict earlier context.
        // Long runs of cheap lookup hits can postpone the learned draft.
        // Drop obsolete history in chunks, without shifting it every token.
        if pos.saturating_sub(self.base) >= W + 256 {
            self.trim(pos);
        }
    }
    pub fn capture(&mut self, l: usize, tile: &[Branch], pos: usize) {
        let skip = self.base.saturating_sub(pos);
        if skip >= tile.len() {
            return;
        }
        let tile = &tile[skip..];
        let offset = (pos + skip - self.base) * T;
        // Layers revisit the same tile in chunks. Preserve later chunks
        // already written by the previous layer.
        let end = offset + tile.len() * T;
        if end > self.pending.len() {
            self.pending.resize(end, 0.);
        }
        for (t, branch) in tile.iter().enumerate() {
            let start = offset + t * T + (l / 4 - 5) * H;
            self.pending[start..start + H].copy_from_slice(&branch.input);
        }
    }
    fn trim(&mut self, pos: usize) {
        let start = pos.saturating_sub(W - 1);
        if start > self.base {
            self.pending.drain(..(start - self.base) * T);
            self.base = start;
            for c in &mut self.kv {
                c.clear();
            }
        }
    }
    fn committed(&mut self, pos: usize) -> usize {
        self.trim(pos);
        // Only materialize KV for positions the verifier actually committed.
        let n = pos - self.base;
        self.pending.truncate(n * T);
        assert_eq!(self.pending.len(), n * T);
        if !self.live_context || n > 3 {
            self.pending.resize(n.next_multiple_of(B) * T, 0.);
        }
        n
    }
    fn context_fc(w: &Weights, group: &[f32], packed: bool) -> Vec<f32> {
        // The outer loop already distributes independent groups. Keep the
        // whole projection on this worker and transpose each input only once.
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "dotprod"),
            all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            )
        ))]
        if packed {
            assert_eq!(group.len(), B * T);
            let blocks: Vec<_> = group.as_chunks::<32>().0.iter().map(quant).collect();
            let x: Vec<_> = qrox::q8::packed::pack(&blocks).collect();
            let mut out = vec![[0.; B]; H];
            let kernel = crate::parallel::six_kernel(x.len());
            assert!(kernel(&w.fc.blocks, &x, &mut out));
            return (0..B).flat_map(|t| out.iter().map(move |v| v[t])).collect();
        }
        let _ = packed;
        mm(&w.fc, group)
    }
    fn context(&mut self, w: &Weights, pos: usize) {
        self.context_groups(w, pos, crate::parallel::active(), self.pack_fc)
    }
    // Only committed positions enter the draft cache. A short rejection
    // often leaves just the known anchor to project on the next call.
    fn short_context<const N: usize>(&mut self, w: &Weights) {
        let fc = multiply::<N>(&w.fc, &self.pending);
        let mut blocks = Vec::with_capacity(N * H / 32);
        let mut row = [0.; H];
        for t in 0..N {
            for (dst, src) in row.iter_mut().zip(&fc) {
                *dst = src[t];
            }
            norm(&mut row, &w.hn);
            blocks.extend(row.as_chunks::<32>().0.iter().map(quant));
        }
        let rope = rotations(self.base);
        let mut out = vec![[0.; N]; 2 * KV];
        for (layer, cache) in w.layers.iter().zip(&mut self.kv) {
            for (matrix, dst) in [&layer.k, &layer.v]
                .into_iter()
                .zip(out.chunks_exact_mut(KV))
            {
                assert!(qrox::q8::matvec_columns(&matrix.blocks, &blocks, dst));
            }
            let pairs: [Pair; N] = std::array::from_fn(|i| {
                let mut key = std::array::from_fn(|j| out[j][i]);
                rotate(&mut key, &layer.kn, &rope[i]);
                (key, std::array::from_fn(|j| out[KV + j][i]))
            });
            append_history(cache, &pairs);
        }
    }
    fn context_groups(&mut self, w: &Weights, pos: usize, parallel: bool, pack_fc: bool) {
        let n = self.committed(pos);
        if self.live_context && (1..=3).contains(&n) {
            match n {
                1 => self.short_context::<1>(w),
                2 => self.short_context::<2>(w),
                _ => self.short_context::<3>(w),
            }
            self.finish_context(pos);
            return;
        }
        let project = |group: &[f32]| {
            let mut x = Self::context_fc(w, group, pack_fc && parallel && n >= 96);
            for row in x.chunks_exact_mut(H) {
                norm(row, &w.hn)
            }
            packed_input(&x)
        };
        if parallel && n > B {
            // Bound queued KV payload to 32 * 6 positions * 5 layers * 2 KiB.
            // Indexed collection keeps position order across work stealing.
            const GROUPS: usize = 32;
            for (batch, chunk) in self.pending.chunks(GROUPS * B * T).enumerate() {
                let offset = batch * GROUPS * B;
                let groups: Vec<[Vec<Pair>; 5]> = chunk
                    .par_chunks_exact(B * T)
                    .enumerate()
                    .map(|(i, group)| {
                        let x = project(group);
                        let pos = self.base + offset + i * B;
                        let rope = rotations(pos);
                        std::array::from_fn(|j| w.layers[j].kv(&x, &rope))
                    })
                    .collect();
                for (i, pairs) in groups.into_iter().enumerate() {
                    let keep = B.min(n - offset - i * B);
                    for (cache, block) in self.kv.iter_mut().zip(pairs) {
                        append_history(cache, &block[..keep]);
                    }
                }
            }
        } else {
            for (i, group) in self.pending.chunks_exact(B * T).enumerate() {
                let x = project(group);
                let rope = rotations(self.base + i * B);
                for (l, cache) in w.layers.iter().zip(&mut self.kv) {
                    let pairs = l.kv(&x, &rope);
                    append_history(cache, &pairs[..B.min(n - i * B)]);
                }
            }
        }
        self.finish_context(pos);
    }
    fn finish_context(&mut self, pos: usize) {
        self.base = pos;
        // The projected KV now owns the context. Normal decode needs
        // only a few pending positions, even after a long prompt.
        if self.pending.capacity() > 256 * T {
            self.pending = Vec::new();
        } else {
            self.pending.clear();
        }
    }
    pub fn propose(
        &mut self,
        w: &Weights,
        model: &Model,
        r: &mut BufReader<File>,
        history: &[u64],
        pos: usize,
        prefix3: bool,
    ) -> io::Result<([u64; 5], [f32; 5])> {
        let source = DraftSource {
            idx: &model.idx,
            out: &model.out,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            head16: model.head16.as_ref(),
        };
        self.propose_from(w, &source, r, history, pos, prefix3)
    }
    fn propose_from(
        &mut self,
        w: &Weights,
        model: &DraftSource<'_>,
        r: &mut BufReader<File>,
        history: &[u64],
        pos: usize,
        prefix3: bool,
    ) -> io::Result<([u64; 5], [f32; 5])> {
        let start = Instant::now();
        let anchor = history[pos];
        self.context(w, pos);
        self.ctx += start.elapsed();
        self.live_limit = B;
        let start = Instant::now();
        // Always materialize committed context, including after a correction.
        // Reuse once, only when a fresh head would scan the full vocabulary.
        if let Some(saved) = self.suffix.take() {
            let offset = pos.saturating_sub(saved.pos);
            if self.reuse_suffix && !prefix3 && (1..5).contains(&offset)
                && anchor < V as u64 && w.vocab.prefix(&history[..=pos]) == V
            {
                let (mut ids, gaps) = saved.rank(w, offset, anchor);
                if gaps[0].is_finite() && gaps[0] >= 2. {
                    let end = 5 - offset;
                    let last = ids[end - 1];
                    ids[end..].fill(last);
                    if let Some(probe) = &mut self.probe {
                        *probe = saved.lists[offset].map(|(_, id)| id);
                    }
                    self.live_limit = end + 1;
                    self.head += start.elapsed();
                    self.reused += 1;
                    return Ok((ids, gaps));
                }
            }
            self.head += start.elapsed();
        }
        let start = Instant::now();
        let mut x = model.idx.token(r, anchor)?.to_vec();
        let mask = model.idx.token(r, 248077)?;
        // Panel packing releases the unpacked MLP weights.
        if prefix3 && w.panel_enabled {
            return Err(invalid());
        }
        let rows = if prefix3 { 3 } else { B };
        for _ in 1..rows {
            x.extend_from_slice(&mask)
        }
        let rope = rotations(pos);
        for (layer, history) in w.layers.iter().zip(&self.kv) {
            if prefix3 {
                layer.prefix3(&mut x, history, &rope);
            } else {
                layer.forward::<true>(&mut x, history, &rope, attention)
            }
        }
        for row in x.chunks_exact_mut(H) {
            norm(row, &w.norm)
        }
        self.layers += start.elapsed();
        let start = Instant::now();
        let hp = mm(&w.selector, &x);
        if prefix3 {
            self.prefix_calls += 1;
            // The vocabulary kernels still require six columns. Do not
            // select tokens from padding or feed it back into draft KV.
            x.extend_from_within(..);
        }
        if model.out.rows != V || model.out.width != H || anchor >= V as u64 {
            return Err(invalid());
        }
        let packed = packed_input(&x);
        let vocab = w.vocab.prefix(&history[..=pos]);
        let choices = (|| {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if let Some((panels, true)) = model.head16 {
                let pages = draft_pages(vocab, &history[..=pos]);
                use crate::parallel::vnni::panel_draft;
                use qrox::q8::Head16;
                if w.head5 {
                    return panel_draft(Head16::score5, panels, &packed, pages.as_deref());
                }
                return panel_draft(
                    Head16::score6_tile::<4, 16, 3>,
                    panels,
                    &packed,
                    pages.as_deref(),
                );
            }
            if w.sparse && vocab < V {
                let score = if prefix3 {
                    crate::parallel::draft_sparse::<true>
                } else {
                    crate::parallel::draft_sparse::<false>
                };
                return score(
                    &model.out.blocks,
                    &packed,
                    vocab.next_multiple_of(crate::parallel::DRAFT_PAGE),
                    &history[..=pos],
                );
            }
            let pages = draft_pages(vocab, &history[..=pos]);
            if prefix3 {
                return crate::parallel::draft_two(
                    &model.out.blocks,
                    &packed[H / 32..3 * H / 32],
                    pages.as_deref(),
                );
            }
            crate::parallel::draft_top16(&model.out.blocks, &packed, pages.as_deref())
        })()?;
        let mut prev = anchor as usize;
        let mut ids = [0; 5];
        let mut margins = [0.; 5];
        for i in 1..rows {
            let best = choices[i - 1];
            if i == 1 {
                if let Some(probe) = &mut self.probe {
                    *probe = best.map(|(_, id)| id);
                }
            }
            let code = |b: &[u8], id: usize, j: usize| {
                let k = (id * 256 + j) * 2;
                bf([b[k], b[k + 1]])
            };
            #[cfg(test)]
            if i == 1 && !prefix3 && std::env::var_os("QROX_REPLAY_WIDE").is_some() {
                // Recompute the first column independently, with the same sparse vocabulary.
                assert!(w.sparse);
                let width = H / 32;
                let input = &packed[width..2 * width];
                let prefix = vocab.next_multiple_of(crate::parallel::DRAFT_PAGE);
                let mut logits = vec![[0.0; 1]; prefix];
                assert!(qrox::q8::matvec_columns(&model.out.blocks[..prefix * width], input, &mut logits));
                self.wide = logits.into_iter().enumerate().map(|(id, [s])| (s, id)).collect();
                let mut extra: Vec<_> = history[..=pos].iter().map(|&t| t as usize)
                    .filter(|&id| id >= prefix).collect();
                extra.sort_unstable();
                extra.dedup();
                for id in extra {
                    let mut row = [[0.0; 1]];
                    assert!(qrox::q8::matvec_columns(&model.out.blocks[id * width..][..width], input, &mut row));
                    self.wide.push((row[0][0], id));
                }
                let order = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                self.wide.select_nth_unstable_by(256, order);
                self.wide.truncate(256);
                self.wide.sort_unstable_by(order);
                assert_eq!(self.wide[..16], best);
                for (s, id) in &mut self.wide {
                    for j in 0..256 {
                        *s += code(&w.pred, prev, j) * hp[256 + j] * code(&w.succ, *id, j);
                    }
                }
            }
            let mut top = (f32::NEG_INFINITY, 0);
            let mut second = f32::NEG_INFINITY;
            #[cfg(test)]
            let mut ranking = Vec::with_capacity(16);
            let mut scores = [0.; 16];
            for (slot, (mut s, id)) in best.into_iter().enumerate() {
                for j in 0..256 {
                    s += code(&w.pred, prev, j) * hp[i * 256 + j] * code(&w.succ, id, j)
                }
                if self.score_prefix { scores[slot] = s; }
                #[cfg(test)]
                ranking.push((s, id as u64));
                if s > top.0 {
                    second = top.0;
                    top = (s, id)
                } else {
                    second = second.max(s);
                }
            }
            if !top.0.is_finite() {
                return Err(invalid());
            }
            #[cfg(test)]
            {
                ranking.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                if i == 1 && std::env::var_os("QROX_REPLAY_LOOK").is_some() {
                    self.look = Some(lookahead(ranking.as_slice().try_into().unwrap(), |parent| {
                        choices[1].map(|(mut score, id)| {
                            for j in 0..256 {
                                score += code(&w.pred, parent as usize, j) * hp[512 + j]
                                    * code(&w.succ, id, j);
                            }
                            (score, id)
                        })
                    }));
                }
                if !self.score_prefix {
                    self.conditional[i - 1] = ranking.iter()
                        .map(|&(s, _)| (s - top.0).exp()).sum::<f32>().recip();
                }
                self.ranks[i - 1] = std::array::from_fn(|j| ranking[j].1);
                assert_eq!(self.ranks[i - 1][0], top.1 as u64);
            }
            if self.score_prefix {
                self.conditional[i - 1] = scores.iter()
                    .map(|s| (s - top.0).exp()).sum::<f32>().recip();
            }
            margins[i - 1] = top.0 - second;
            prev = top.1;
            ids[i - 1] = prev as u64;
        }
        if self.score_prefix {
            self.live_limit = prefix_limit(&self.conditional, rows, 0.4);
        }
        #[cfg(test)]
        if !prefix3 && std::env::var_os("QROX_REPLAY_TREE").is_some() {
            // Recompute the selector for each parent. The five hidden
            // states and head shortlists are independent of the branch.
            self.tree = proposal_tree(anchor as usize, |i, parent| {
                choices[i].map(|(mut score, id)| {
                    for j in 0..256 {
                        let read = |b: &[u8], token: usize| {
                            let k = (token * 256 + j) * 2;
                            bf([b[k], b[k + 1]])
                        };
                        score += read(&w.pred, parent) * hp[(i + 1) * 256 + j] * read(&w.succ, id);
                    }
                    (score, id)
                })
            });
            assert_eq!((self.tree[0].0, self.tree[0].1), (0, ids[0]));
        }
        if prefix3 {
            ids[2..].fill(prev as u64);
        }
        if !prefix3 && (self.reuse_suffix
            || (cfg!(test) && std::env::var_os("QROX_REPLAY_SUFFIX").is_some()))
        {
            self.suffix = Some(Box::new(Suffix { pos, lists: choices, features: hp }));
        }
        self.head += start.elapsed();
        self.calls += 1;
        Ok((ids, margins))
    }
    // A six-position verification that commits only one or two tokens
    // rarely pays for the additional forward pass on CPU.
    pub fn backoff(&mut self, committed: usize) -> usize {
        self.weak = if committed <= 2 { self.weak + 1 } else { 0 };
        if self.weak < 2 {
            return 0;
        }
        self.weak = 0;
        self.pauses += 1;
        24
    }
    pub fn report(&self) {
        if self.reuse_suffix {
            println!("dflash_reused={}", self.reused);
        }
        println!("dflash_pauses={}", self.pauses);
        println!(
            "dflash_calls={} ctx_ms={:.2} layers_ms={:.2} head_ms={:.2} prefix_calls={}",
            self.calls,
            self.ctx.as_secs_f64() * 1000.,
            self.layers.as_secs_f64() * 1000.,
            self.head.as_secs_f64() * 1000.,
            self.prefix_calls
        );
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn old_shortlist(m: &Matrix, x: &[f32]) -> [[(f32, usize); 16]; 5] {
        let logits = multiply::<B>(m, x);
        std::array::from_fn(|j| {
            let i = j + 1;
            let mut best = [(f32::NEG_INFINITY, 0); 16];
            for (id, s) in logits.iter().enumerate() {
                if s[i] > best[15].0 {
                    let p = best.partition_point(|&(v, _)| v >= s[i]);
                    best[p..].rotate_right(1);
                    best[p] = (s[i], id);
                }
            }
            best
        })
    }
    #[test]
    fn draft_ties_and_tail() {
        let m = Matrix {
            rows: 2051,
            width: 32,
            blocks: (0..2051)
                .map(|i| {
                    quant(&std::array::from_fn(|j| {
                        ((i % 29 * 17 + j * 7) % 31) as f32 - 15.
                    }))
                })
                .collect(),
        };
        let x: Vec<_> = (0..B * 32).map(|j| ((j * 17) % 131) as f32 - 65.).collect();
        let packed: Vec<_> = x.as_chunks::<32>().0.iter().map(quant).collect();
        let check = || {
            assert_eq!(
                old_shortlist(&m, &x),
                crate::parallel::draft_top16(&m.blocks, &packed, None).unwrap()
            );
            let pages = draft_pages(33, &[2050, 65, 2050, 0]).unwrap();
            assert_eq!(pages, [0, 1, 2, 64]);
            for selection in [None, Some(pages.as_slice())] {
                let two = crate::parallel::draft_two(&m.blocks, &packed[1..3], selection).unwrap();
                let full = crate::parallel::draft_top16(&m.blocks, &packed, selection).unwrap();
                assert_eq!(two[..2], full[..2]);
            }
            for n in [0, 1, 3, 4] {
                assert!(crate::parallel::draft_two(&m.blocks, &packed[..n], None).is_err());
            }
            let ids: Vec<_> = (0..96).chain(2048..2051).collect();
            let subset = Matrix {
                rows: ids.len(),
                width: 32,
                blocks: ids.iter().map(|&i| m.blocks[i]).collect(),
            };
            let mut want = old_shortlist(&subset, &x);
            for (_, id) in want.iter_mut().flatten() {
                *id = ids[*id];
            }
            assert_eq!(
                want,
                crate::parallel::draft_top16(&m.blocks, &packed, Some(&pages)).unwrap()
            );
            for bad in [&[][..], &[1, 1], &[3, 1], &[65]] {
                assert!(crate::parallel::draft_top16(&m.blocks, &packed, Some(bad)).is_err());
            }
            let ids: Vec<_> = (0..64).chain([65, 127, 130, 2049, 2050]).collect();
            let subset = Matrix {
                rows: ids.len(),
                width: 32,
                blocks: ids.iter().map(|&i| m.blocks[i]).collect(),
            };
            let mut want = old_shortlist(&subset, &x);
            for (_, id) in want.iter_mut().flatten() {
                *id = ids[*id];
            }
            assert_eq!(
                want,
                crate::parallel::draft_sparse::<false>(
                    &m.blocks,
                    &packed,
                    64,
                    &[2050, 2050, 130, 65, 127, 2049, 1, u64::MAX]
                )
                .unwrap()
            );
            let two = crate::parallel::draft_sparse::<true>(
                &m.blocks,
                &packed,
                64,
                &[2050, 2050, 130, 65, 127, 2049, 1, u64::MAX],
            )
            .unwrap();
            assert_eq!(want[..2], two[..2]);
            assert!(
                crate::parallel::draft_sparse::<true>(&m.blocks, &packed[..5], 64, &[]).is_err()
            );
            assert!(crate::parallel::draft_sparse::<false>(&m.blocks, &packed, 2052, &[]).is_err());
            assert!(draft_pages(V, &[]).is_none());
        };
        check();
        assert!(crate::parallel::draft_top16(&m.blocks, &packed[..5], None).is_err());
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                check();
                crate::parallel::PACK_MIN_ROWS.set(0);
                check();
            });
    }
    // One anchor plus zero to five proposals. The sum of the selected
    // path probabilities estimates the number of accepted proposals.
    // fixed includes the anchor, in units of an extra verification row.
    fn tree_width(prob: &[f32; 5], remaining: usize, fixed: f32) -> usize {
        let mut expected = 1.;
        let mut width = 1;
        for &p in prob.iter().take(remaining.saturating_sub(1)) {
            if p * (fixed + (width - 1) as f32) <= expected {
                break;
            }
            width += 1;
            expected += p;
        }
        // The grouped target needs at least two positions except at EOS.
        width.max(2).min(remaining)
    }

    // Exact minimum weighted cost among prefixes of a given ordered tree.
    // Only the diagnostic oracle gets to see the accepted lengths.
    fn tree_oracle(hits: &[[usize; 6]], fixed: usize) -> (usize, usize, usize) {
        let mut best = vec![(0, 0, 0); hits.len() + 1];
        for pos in (0..hits.len()).rev() {
            best[pos] = hits[pos].iter().take(hits.len() - pos).enumerate()
                .map(|(extra, &accepted)| {
                    assert!(accepted <= extra);
                    let (cost, calls, rows) = best[pos + 1 + accepted];
                    (cost + fixed + extra, calls + 1, rows + 1 + extra)
                }).min().unwrap();
        }
        best[0]
    }

    #[test]
    fn tree_budget_counts_anchor_and_sibling_costs() {
        let prob = [0.6, 0.4, 0.3, 0.15, 0.1];
        assert_eq!(tree_width(&prob, 6, 1.), 2);
        assert_eq!(tree_width(&prob, 6, 4.), 3);
        assert_eq!(tree_width(&prob, 2, 4.), 2);
        assert_eq!(tree_width(&prob, 1, 4.), 1);
        let hits = [[0, 0, 1, 1, 1, 1], [0; 6], [0; 6]];
        assert_eq!(tree_oracle(&hits, 1), (3, 3, 3));
        assert_eq!(tree_oracle(&hits, 4), (10, 2, 4));
        assert_eq!(tree_oracle(&[], 4), (0, 0, 0));
    }

    // Optimistic bound for this exact draft stream. An oracle may stop
    // early to land on a better next proposal, even after a correct guess.
    fn minimum_rounds(matches: &[usize]) -> usize {
        let mut rounds = vec![0; matches.len() + 1];
        for (pos, &hits) in matches.iter().enumerate().rev() {
            let end = (pos + hits + 1).min(matches.len());
            rounds[pos] = 1 + rounds[pos + 1..=end].iter().min().unwrap();
        }
        rounds[0]
    }

    #[test]
    fn oracle_can_skip_a_short_match_to_start_a_long_run() {
        assert_eq!(minimum_rounds(&[]), 0);
        assert_eq!(minimum_rounds(&[0; 4]), 4);
        assert_eq!(minimum_rounds(&[1, 5, 0, 0, 0, 0, 0]), 2);
        assert_eq!(minimum_rounds(&[5, 0]), 1);
    }

    // Optimistic traffic floor. Only charge correct positions and allow the
    // verifier to know how many tokens match before loading any expert.
    fn route_floor(layers: &[(u64, Vec<[u8; 8]>)], hits: &[usize], width: usize) -> (u64, usize) {
        target_floor(layers, hits, width, 0)
    }

    fn target_floor(
        layers: &[(u64, Vec<[u8; 8]>)],
        hits: &[usize],
        width: usize,
        fixed: u64,
    ) -> (u64, usize) {
        assert!(width > 0);
        let mut best = vec![(0u64, 0usize); hits.len() + 1];
        for i in (0..hits.len()).rev() {
            let n = width.min(hits[i] + 1).min(hits.len() - i);
            let mut increments = vec![0u64; n];
            for (size, rows) in layers {
                let mut used = [false; 256];
                for (inc, row) in increments.iter_mut().zip(&rows[i..i + n]) {
                    for &id in row {
                        if !std::mem::replace(&mut used[id as usize], true) {
                            *inc += size;
                        }
                    }
                }
            }
            let mut bytes = fixed;
            best[i] = increments
                .iter()
                .enumerate()
                .map(|(j, inc)| {
                    bytes += inc;
                    let (rest, calls) = best[i + j + 1];
                    (bytes + rest, calls + 1)
                })
                .min()
                .unwrap();
        }
        best[0]
    }

    // With perfect proposals, each pass gets one bonus token for free.
    // Re-optimize the partition for each price: the best cuts can change.
    fn priced_floor(
        layers: &[(u64, Vec<[u8; 8]>)],
        positions: usize,
        width: usize,
        fixed: u64,
        draft: u64,
    ) -> (u64, usize) {
        let (bytes, calls) = target_floor(layers, &vec![positions; positions], width, fixed - draft);
        (bytes + positions as u64 * draft, calls)
    }

    // Wider passes retain every narrower partition, so feasibility is monotonic.
    fn minimum_width(n: usize, fits: impl Fn(usize) -> bool) -> Option<usize> {
        let mut lo = 1;
        let mut hi = n + 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        (lo <= n).then_some(lo)
    }

    #[test]
    fn draft_price_changes_the_best_verified_partition() {
        let a = [0, 1, 2, 3, 4, 5, 6, 7];
        let b = [8, 9, 10, 11, 12, 13, 14, 15];
        let rows = [(1, vec![a, b, b, a])];
        assert_eq!(priced_floor(&rows, 4, 2, 10, 0), (52, 2));
        assert_eq!(priced_floor(&rows, 4, 2, 10, 5), (59, 3));
        assert_eq!(priced_floor(&rows, 4, 1, 10, 5), (72, 4));
        assert_eq!(priced_floor(&rows, 4, 6, 10, 5), (41, 1));
        let width = |budget| minimum_width(4, |w| priced_floor(&rows, 4, w, 10, 5).0 <= budget);
        assert_eq!(width(72), Some(1));
        assert_eq!(width(59), Some(2));
        assert_eq!(width(41), Some(4));
        assert_eq!(width(40), None);
    }

    #[test]
    fn route_floor_distinguishes_layer_reuse_and_misses() {
        let a = [0, 1, 2, 3, 4, 5, 6, 7];
        let b = [0, 1, 2, 3, 4, 5, 6, 255];
        let layers = [(10, vec![a, b, b]), (1, vec![a, a, a])];
        assert_eq!(route_floor(&layers, &[2, 1, 0], 1), (264, 3));
        assert_eq!(route_floor(&layers, &[0, 0, 0], 6), (264, 3));
        assert_eq!(route_floor(&layers, &[1, 1, 0], 6), (176, 2));
        assert_eq!(route_floor(&layers, &[5, 1, 0], 6), (98, 1));
        // A fixed charge changes the best partition when a cheaper
        // expert-only schedule needs more passes.
        let c = [8, 9, 10, 11, 12, 13, 14, 15];
        let rows = [(1, vec![a, c, c, a])];
        assert_eq!(target_floor(&rows, &[1; 4], 2, 0), (24, 3));
        assert_eq!(target_floor(&rows, &[1; 4], 2, 10), (52, 2));
    }

    // Upper bound for a fixed resident subset chosen with hindsight.
    // Charge the first load and allow a partial expert at the boundary.
    // Returns logical bytes only. No prompt-dependent IDs are printed.
    fn resident_routes(
        layers: &[(u64, Vec<[u8; 8]>)],
        positions: usize,
        mut capacity: u64,
    ) -> (u64, u64, u64) {
        let (mut total, mut consecutive, mut saved) = (0, 0, 0);
        let mut by_frequency = vec![0u64; positions + 1];
        for (size, rows) in layers {
            let mut counts = [0usize; 256];
            for (i, row) in rows[..positions].iter().enumerate() {
                for (j, &id) in row.iter().enumerate() {
                    assert!(!row[..j].contains(&id));
                    counts[id as usize] += 1;
                    total += size;
                    if i > 0 && rows[i - 1].contains(&id) {
                        consecutive += size;
                    }
                }
            }
            for count in counts {
                by_frequency[count] += size;
            }
        }
        for (freq, bytes) in by_frequency.into_iter().enumerate().skip(2).rev() {
            let keep = bytes.min(capacity);
            saved += keep * (freq as u64 - 1);
            capacity -= keep;
        }
        (total, consecutive, saved)
    }

    #[test]
    fn resident_limit_is_global_and_charges_first_load() {
        let a = [0, 1, 2, 3, 4, 5, 6, 7];
        let b = [8, 9, 10, 11, 12, 13, 14, 15];
        let layers = [(10, vec![a, b, a]), (1, vec![a, a, a])];
        assert_eq!(resident_routes(&layers, 3, 0), (264, 16, 0));
        assert_eq!(resident_routes(&layers, 3, 13), (264, 16, 21));
        assert_eq!(resident_routes(&layers, 3, u64::MAX), (264, 16, 96));
        assert_eq!(resident_routes(&layers, 2, 13), (176, 8, 8));
    }

    fn load_routes(path: std::ffi::OsString, len: usize, start: usize) -> Vec<(u64, Vec<[u8; 8]>)> {
        assert!(start < len);
        let text = std::fs::read_to_string(path).unwrap();
        let mut layers = Vec::new();
        let mut rows = Vec::new();
        let mut size = None;
        for line in text
            .lines()
            .filter_map(|l| l.strip_prefix("route_ids bytes="))
        {
            let (bytes, ids) = line.split_once(" ids=[").unwrap();
            let bytes = bytes.parse::<u64>().unwrap();
            assert_eq!(*size.get_or_insert(bytes), bytes);
            let ids: Vec<u8> = ids
                .strip_suffix(']')
                .unwrap()
                .split(", ")
                .map(|s| s.parse().unwrap())
                .collect();
            let (chunk, rem) = ids.as_chunks::<8>();
            assert!(rem.is_empty());
            rows.extend_from_slice(chunk);
            assert!(rows.len() <= len);
            if rows.len() == len {
                layers.push((size.take().unwrap(), rows.split_off(start)));
                rows.clear();
            }
        }
        assert!(rows.is_empty());
        assert_eq!(layers.len(), 40);
        layers
    }

    #[test]
    #[ignore = "requires QROX_REPLAY_ROUTES, QROX_REPLAY_IDS and QROX_REPLAY_PROMPT"]
    fn profile_resident_routes() {
        let len = std::fs::read_to_string(std::env::var_os("QROX_REPLAY_IDS").unwrap())
            .unwrap().split_whitespace().count();
        let prompt: usize = std::env::var("QROX_REPLAY_PROMPT").unwrap().parse().unwrap();
        assert!(prompt > 0 && prompt < len);
        let layers = load_routes(std::env::var_os("QROX_REPLAY_ROUTES").unwrap(), len, prompt - 1);
        let positions = len - prompt;
        for mib in [32, 128, 256, 512] {
            let (total, previous, saved) = resident_routes(&layers, positions, mib << 20);
            eprintln!("route_resident positions={positions} mib={mib} total={total} previous={previous} saved={saved}");
        }
    }

    // Best contiguous copy from the committed prefix, with an optional
    // perfect neural seed. Never include the seed in the source span.
    fn copy_oracle(prefix: &[u64], gold: &[u64], seed: usize) -> usize {
        let seed = seed.min(gold.len());
        seed + (0..prefix.len())
            .map(|i| {
                prefix[i..].iter().zip(&gold[seed..]).take_while(|(a, b)| a == b).count()
            })
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn copy_oracle_source_stays_in_committed_prefix() {
        assert_eq!(copy_oracle(&[1, 2], &[1, 2, 1, 2], 0), 2);
        assert_eq!(copy_oracle(&[1, 2], &[9, 1, 2, 9], 1), 3);
        assert_eq!(copy_oracle(&[], &[], 1), 0);
    }

    // Drop the second lane after "depth" layers. The first lane still
    // produces the exact token. If the dropped candidate was correct,
    // charge a separate scalar step to return to the same next round.
    struct CutPair {
        pct: u64,
        hit: bool,
        extra: [u64; 40],
    }

    impl CutPair {
        fn saving(&self, depth: usize, serial: u64) -> i64 {
            self.extra[depth..].iter().sum::<u64>() as i64
                - if self.hit { serial as i64 } else { 0 }
        }
    }

    #[test]
    fn cut_pair_charges_replay_and_sunk_layers() {
        let mut pair = CutPair {
            pct: 12,
            hit: false,
            extra: [7; 40],
        };
        assert_eq!(pair.saving(4, 500), 252);
        pair.hit = true;
        assert_eq!(pair.saving(4, 500), -248);
        assert_eq!(pair.saving(0, 500), -220);
    }

    fn profile_pair_cuts(samples: &[Vec<CutPair>], serial: u64) {
        let pairs = samples.iter().flatten();
        let total = pairs
            .clone()
            .map(|p| serial + p.extra.iter().sum::<u64>())
            .sum::<u64>();
        for depth in [0, 4, 8, 16, 24, 32] {
            let oracle = pairs
                .clone()
                .map(|p| p.saving(depth, serial).max(0))
                .sum::<i64>();
            // Train on whole prompts, never on adjacent tokens of the held-out sequence.
            let mut saved = 0i64;
            let mut dropped = 0;
            let mut replay = 0;
            for (held, test) in samples.iter().enumerate() {
                let mut best = (0, 0, 0);
                for pct in (5..=50).step_by(5) {
                    for mb in 0..=if depth == 0 { 0 } else { 12 } {
                        let gain = samples
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != held)
                            .flat_map(|(_, v)| v)
                            .filter(|p| {
                                p.pct < pct
                                    && p.extra[..depth].iter().sum::<u64>()
                                        >= mb * depth as u64 * 1_000_000
                            })
                            .map(|p| p.saving(depth, serial))
                            .sum::<i64>();
                        if gain > best.0 {
                            best = (gain, pct, mb);
                        }
                    }
                }
                for p in test {
                    if p.pct < best.1
                        && p.extra[..depth].iter().sum::<u64>() >= best.2 * depth as u64 * 1_000_000
                    {
                        saved += p.saving(depth, serial);
                        dropped += 1;
                        replay += usize::from(p.hit);
                    }
                }
            }
            eprintln!("verified_cut depth={depth} prompts={} pairs={} hits={} total={total} oracle={oracle} dropped={dropped} replay={replay} saved={saved}",samples.len(),pairs.clone().count(),pairs.clone().filter(|p| p.hit).count());
        }
    }

    // Replay only committed decode positions. A verification can log padding
    // or a rejected suffix, so the NEXT start determines the useful prefix.
    // One event per layer per verifier call. A repeated expert is a reuse
    // interval, charged only once even if multiple kept rows select it.
    #[derive(Default)]
    struct Reuse {
        serial: u64,
        grouped: u64,
        adjacent: u64,
        intervals: Vec<Vec<(usize, u64)>>,
    }

    impl Reuse {
        fn from_kept(layers: &[(u64, Vec<[u8; 8]>)], widths: &[usize]) -> Self {
            let mut result = Self {
                intervals: vec![Vec::new(); widths.len() * layers.len()],
                ..Self::default()
            };
            for (layer, (bytes, rows)) in layers.iter().enumerate() {
                let mut last = [None; 256];
                let mut pos = 0;
                result.serial += 8 * *bytes * rows.len() as u64;
                for (call, &width) in widths.iter().enumerate() {
                    assert!(width > 0);
                    let event = call * layers.len() + layer;
                    for &id in rows[pos..pos + width].iter().flatten() {
                        if let Some(prev) = last[id as usize].replace(event) {
                            if prev == event {
                                continue;
                            }
                            result.intervals[prev].push((event, *bytes));
                            if event - prev == layers.len() {
                                result.adjacent += *bytes;
                            }
                        }
                        result.grouped += *bytes;
                    }
                    pos += width;
                }
                assert_eq!(pos, rows.len());
            }
            result
        }

        // Offline upper bound with bypass, byte-granular retention, no
        // competition from other tensors, and knowledge of every next use.
        // Equal reward per byte: on overflow discard the latest end first.
        fn saved(&self, capacity: u64) -> u64 {
            let mut live = std::collections::BTreeMap::<usize, u64>::new();
            let (mut used, mut hits) = (0, 0);
            for (now, starts) in self.intervals.iter().enumerate() {
                let done = live.remove(&now).unwrap_or(0);
                used -= done;
                hits += done;
                for &(end, bytes) in starts {
                    *live.entry(end).or_default() += bytes;
                    used += bytes;
                }
                while used > capacity {
                    let (end, bytes) = live.pop_last().unwrap();
                    let drop = bytes.min(used - capacity);
                    used -= drop;
                    if bytes > drop {
                        live.insert(end, bytes - drop);
                    }
                }
            }
            assert_eq!(used, 0);
            hits
        }
    }

    #[test]
    fn kept_reuse_counts_only_distinct_layer_calls() {
        let a = [0, 1, 2, 3, 4, 5, 6, 7];
        let b = [8, 9, 10, 11, 12, 13, 14, 15];
        let reuse = Reuse::from_kept(&[(2, vec![a,a,a,b]), (3, vec![a,b,b,a])], &[2,1,1]);
        assert_eq!(reuse.serial, 160);
        assert_eq!(reuse.grouped, 144);
        assert_eq!(reuse.adjacent, 40);
        assert_eq!(reuse.saved(0), 0);
        assert_eq!(reuse.saved(13), 13);
        assert_eq!(reuse.saved(32), 32);
        assert_eq!(reuse.saved(64), 64);
        // Two consecutive short intervals outrank a single long one.
        let short = Reuse {
            intervals: vec![vec![(2, 8), (1, 6)], vec![(2, 6)], vec![]],
            ..Reuse::default()
        };
        assert_eq!(short.saved(8), 14);
    }

    #[test]
    fn kept_cache_matches_exhaustive_retention() {
        // All possible unit reuse intervals over five consecutive events.
        // Enumerate subsets, including simultaneous starts and expirations.
        let edges: Vec<_> = (0..4).flat_map(|i| (i + 1..5).map(move |j| (i, j))).collect();
        let mut best = [0u64; 7];
        for mask in 0usize..1 << edges.len() {
            let mut occupied = [0; 4];
            for (k, &(start, end)) in edges.iter().enumerate() {
                if mask & (1 << k) != 0 {
                    for count in &mut occupied[start..end] {
                        *count += 1;
                    }
                }
            }
            let need = occupied.into_iter().max().unwrap();
            best[need] = best[need].max(mask.count_ones() as u64);
        }
        let mut reuse = Reuse { intervals: vec![Vec::new(); 5], ..Reuse::default() };
        for (start, end) in edges {
            reuse.intervals[start].push((end, 1));
        }
        for cap in 0..best.len() {
            assert_eq!(reuse.saved(cap as u64), *best[..=cap].iter().max().unwrap());
        }
    }

    fn committed_routes(
        trace: &str,
        positions: usize,
        widths: &mut Vec<usize>,
        mut stats: Option<(&str, &mut Vec<CutPair>)>,
    ) -> Vec<(u64, Vec<[u8; 8]>)> {
        let mut layers = vec![(0u64, Vec::new()); 40];
        let mut next = 0;
        let mut metrics = stats
            .as_ref()
            .map_or("", |s| s.0)
            .lines()
            .filter(|l| l.starts_with("mtp_routes="));
        let mut tiles = trace.split("route_tile ").skip(1).peekable();
        let bounds = |tile: &str| {
            let mut fields = tile.lines().next().unwrap().split_whitespace();
            let mut get = |name: &str| {
                fields
                    .next()
                    .unwrap()
                    .strip_prefix(name)
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
            };
            (get("pos="), get("prompt="), get("end="))
        };
        while let Some(tile) = tiles.next() {
            let (pos, prompt, end) = bounds(tile);
            if pos < prompt {
                continue;
            }
            assert_eq!(pos, prompt + next);
            let stop = tiles.peek().map_or(prompt + positions, |s| bounds(s).0);
            assert!(pos < stop && stop <= end && stop <= prompt + positions);
            let kept = stop - pos;
            widths.push(kept);
            let mut routes = tile.lines().filter(|l| {
                l.starts_with("route_ids bytes=") || l.starts_with("scalar_route ids=")
            });
            let mut extra = [0; 40];
            let mut batch = false;
            for (j, (size, rows)) in layers.iter_mut().enumerate() {
                let (tag, list) = routes.next().unwrap().split_once(" ids=[").unwrap();
                if let Some(bytes) = tag.strip_prefix("route_ids bytes=") {
                    let bytes = bytes.parse::<u64>().unwrap();
                    assert!(*size == 0 || *size == bytes);
                    *size = bytes;
                }
                let ids: Vec<u8> = list
                    .strip_suffix(']')
                    .unwrap()
                    .split(", ")
                    .map(|id| id.parse().unwrap())
                    .collect();
                let (chunk, rem) = ids.as_chunks::<8>();
                assert!(rem.is_empty());
                if let [first, second, ..] = chunk {
                    batch = true;
                    extra[j] = second.iter().filter(|v| !first.contains(v)).count() as u64 * *size;
                }
                for row in &chunk[..kept] {
                    assert!(row.iter().enumerate().all(|(i, id)| !row[..i].contains(id)));
                    rows.push(*row);
                }
            }
            assert!(routes.next().is_none(), "expected one route per layer");
            if let (true, Some((_, pairs))) = (batch, &mut stats) {
                let line = metrics.next().unwrap();
                let field = |k: &str| {
                    line.split_whitespace()
                        .find_map(|s| s.strip_prefix(k))
                        .unwrap()
                        .parse::<u64>()
                        .unwrap()
                };
                assert_eq!(field("kept="), kept as u64);
                if field("mtp_routes=") == 2 {
                    let added = extra.iter().sum::<u64>();
                    assert_eq!(field("unique_bytes="), field("row_bytes=") + added);
                    assert_eq!(field("discarded_bytes="), if kept == 1 { added } else { 0 });
                    pairs.push(CutPair {
                        pct: field("first_pct="),
                        hit: kept == 2,
                        extra,
                    });
                }
            }
            next += kept;
        }
        assert!(metrics.next().is_none());
        assert_eq!(next, positions);
        assert!(layers.iter().all(|(size, _)| *size > 0));
        layers
    }

    #[test]
    fn route_replay_drops_prompt_and_rejected_suffix() {
        let mut trace =
            String::from("route_tile pos=0 prompt=5 end=5\nroute_tile pos=5 prompt=5 end=11\n");
        trace.push_str(
            &"route_ids bytes=17 ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]\n"
                .repeat(40),
        );
        trace.push_str("route_tile pos=6 prompt=5 end=7\n");
        trace.push_str(&"scalar_route ids=[7, 6, 5, 4, 3, 2, 1, 0]\n".repeat(40));
        let mut pairs = Vec::new();
        let log = "mtp_routes=2 first_pct=8 kept=1 row_bytes=5440 unique_bytes=10880 discarded_bytes=5440";
        let mut widths = Vec::new();
        let layers = committed_routes(&trace, 2, &mut widths, Some((log, &mut pairs)));
        assert_eq!(widths, [1, 1]);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].saving(8, 6000), 32 * 8 * 17);
        assert_eq!(pairs[0].pct, 8);
        assert_eq!(layers[39].1[1][0], 7);
        assert_eq!(target_floor(&layers, &[1, 0], 2, 10), (40 * 8 * 17 + 10, 1));
    }

    #[test]
    #[ignore = "requires QROX_VERIFIED_ROUTES and QROX_TARGET_SHARDS"]
    fn profile_verified_routes() {
        let cuts = std::env::var("QROX_PROFILE_PAIR_CUTS").as_deref() == Ok("1");
        let mut samples = Vec::new();
        let mut serial = None;
        for path in std::env::split_paths(&std::env::var_os("QROX_VERIFIED_ROUTES").unwrap()) {
            let trace = std::fs::read_to_string(&path).unwrap();
            let log = std::fs::read_to_string(path.with_extension("raw")).unwrap();
            let mut runs = log.lines().filter(|l| l.starts_with("threads="));
            let mut sequences = log.lines().filter(|l| l.starts_with("seq=0 ids="));
            let mut first = None;
            let mut reference = None;
            for run in trace.split("route_tile pos=0 ").skip(1) {
                let n = runs
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .find_map(|f| f.strip_prefix("predicted="))
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
                    - 1;
                let ids = sequences.next().unwrap();
                assert!(
                    *first.get_or_insert(ids) == ids,
                    "generation changed across runs"
                );
                assert_eq!(ids.trim_end_matches(']').split(',').count(), n + 1);
                let mut pairs = Vec::new();
                let first_log = log.split("threads=").next().unwrap();
                let metrics = (reference.is_none() && cuts)
                    .then_some((first_log, &mut pairs));
                let mut widths = Vec::new();
                let layers = committed_routes(run, n, &mut widths, metrics);
                if std::env::var("QROX_PROFILE_KEPT_CACHE").as_deref() == Ok("1") {
                    let reuse = Reuse::from_kept(&layers, &widths);
                    let saved = [32, 96, 256, 512].map(|mib| reuse.saved(mib << 20));
                    eprintln!("kept_cache n={n} calls={} serial={} grouped={} adjacent={} saved_mib_32_96_256_512={saved:?}",
                        widths.len(), reuse.serial, reuse.grouped, reuse.adjacent);
                }
                if let Some(prev) = &reference {
                    assert!(prev == &layers, "committed routes changed across runs");
                    continue;
                }
                let fixed = target_fixed_bytes(&layers);
                let bytes = fixed + layers.iter().map(|(size, _)| size * 8).sum::<u64>();
                assert_eq!(*serial.get_or_insert(bytes), bytes);
                if !pairs.is_empty() {
                    samples.push(pairs);
                }
                let perfect = vec![n; n];
                for width in 1..=8 {
                    let (bytes, calls) = target_floor(&layers, &perfect, width, fixed);
                    eprintln!(
                        "verified_floor path={} n={n} width={width} bytes={bytes} calls={calls}",
                        path.display()
                    );
                }
                // A hypothetical width beyond six measures required reuse,
                // not an available verifier. Ignore rejected rows and KV.
                if let Ok(prices) = std::env::var("QROX_PROFILE_DRAFT_BYTES") {
                    let budget = bytes * n as u64 / 4;
                    for price in prices.split(',') {
                        let draft = price.parse::<u64>().unwrap();
                        assert!(draft <= fixed);
                        let cost = |width| priced_floor(&layers, n, width, fixed, draft);
                        let limit = minimum_width(n, |w| cost(w).0 <= budget);
                        let (six, _) = cost(6);
                        let (best, calls) = cost(limit.unwrap_or(n));
                        let width = limit.unwrap_or(0);
                        eprintln!("priced_floor n={n} draft_bytes={draft} budget={budget} six={six} min_width={width} bytes={best} calls={calls}");
                    }
                }
                // Optional teacher-forced ranks on the same sequence. Grant a
                // free oracle reranker, with no charge for rejected candidates.
                let branch_path = path.with_extension("branch");
                if branch_path.try_exists().unwrap() {
                    let branch = std::fs::read_to_string(branch_path).unwrap();
                    assert!(branch
                        .lines()
                        .filter(|l| l.starts_with("seq=0 ids="))
                        .eq([ids]));
                    let mut ranks = Vec::new();
                    for line in branch.lines().filter(|l| l.starts_with("mtp_branch=")) {
                        let (prefix, values) = line.split_once(" ranks=[").unwrap();
                        let i = ranks.len();
                        assert!(i < n);
                        assert_eq!(prefix, format!("mtp_branch={i} depth={}", (n - i).min(5)));
                        let row: [u8; 5] = values
                            .strip_suffix(']')
                            .unwrap()
                            .split(", ")
                            .map(|v| v.parse().unwrap())
                            .collect::<Vec<_>>()
                            .try_into()
                            .unwrap();
                        ranks.push(row);
                    }
                    assert_eq!(ranks.len(), n);
                    for k in [1, 2, 5, 128] {
                        let hits: Vec<_> = ranks
                            .iter()
                            .map(|row| {
                                row.iter()
                                    .take_while(|&&rank| (1..=k).contains(&rank))
                                    .count()
                            })
                            .collect();
                        let (bytes, calls) = target_floor(&layers, &hits, 6, fixed);
                        eprintln!(
                            "verified_rank path={} n={n} k={k} bytes={bytes} calls={calls}",
                            path.display()
                        );
                    }
                }
                reference = Some(layers);
            }
            assert!(reference.is_some() && runs.next().is_none() && sequences.next().is_none());
        }
        if cuts {
            assert!(samples.len() >= 2, "pair cuts need at least two prompt traces");
            profile_pair_cuts(&samples, serial.unwrap());
        }
    }

    fn target_fixed_bytes(layers: &[(u64, Vec<[u8; 8]>)]) -> u64 {
        let mut groups = [0u64; 6];
        for path in std::env::split_paths(&std::env::var_os("QROX_TARGET_SHARDS").unwrap()) {
            let idx = Index::scan(&mut BufReader::new(File::open(path).unwrap())).unwrap();
            for (sum, size) in groups.iter_mut().zip(idx.target_matrices()) {
                *sum += size;
            }
        }
        assert_eq!(groups[5], layers.iter().map(|l| l.0 * 256).sum::<u64>());
        assert!(groups.iter().all(|&n| n > 0));
        eprintln!("target_matrices groups={groups:?}");
        groups[..5].iter().sum()
    }

    #[test]
    #[ignore = "requires QROX_REPLAY_{ROUTES,IDS,PROMPT} and QROX_TARGET_SHARDS"]
    fn profile_target_floor() {
        let ids: Vec<u64> = std::fs::read_to_string(std::env::var_os("QROX_REPLAY_IDS").unwrap())
            .unwrap()
            .split_whitespace()
            .map(|id| id.parse().unwrap())
            .collect();
        let len = ids.len();
        let prompt: usize = std::env::var("QROX_REPLAY_PROMPT").unwrap().parse().unwrap();
        assert!(prompt > 0 && prompt < len);
        let layers = load_routes(std::env::var_os("QROX_REPLAY_ROUTES").unwrap(), len, prompt - 1);
        let fixed = target_fixed_bytes(&layers);
        let positions = len - prompt;
        let perfect = vec![positions; positions];
        let serial = target_floor(&layers, &perfect, 1, fixed).0;
        for seed in [0, 1] {
            let hits: Vec<_> = (prompt..len)
                .map(|i| copy_oracle(&ids[..i], &ids[i..], seed))
                .collect();
            for width in [6, 12, 24] {
                let (bytes, passes) = target_floor(&layers, &hits, width, fixed);
                eprintln!("copy_floor seed={seed} width={width} passes={passes} ratio={:.3}", serial as f64 / bytes as f64);
            }
        }
        for width in 2..=positions {
            let (bytes, passes) = target_floor(&layers, &perfect, width, fixed);
            if width <= 6 || width % 8 == 0 || bytes * 4 <= serial || width == positions {
                eprintln!("target_floor width={width} passes={passes} ratio={:.3}", serial as f64 / bytes as f64);
            }
            if bytes * 4 <= serial {
                break;
            }
        }
    }

    // Shadow starts after the first sampled token. DFlash also has a window
    // on the final prompt token, so discard that window before pairing.
    fn shadow_hits(log: &str, output: &[u64]) -> Option<Vec<usize>> {
        let mut hits = Vec::new();
        let mut sequence = None;
        for line in log.lines() {
            if let Some(s) = line.strip_prefix("seq=0 ids=[") {
                if sequence.is_some() {
                    return None;
                }
                sequence = Some(
                    s.strip_suffix(']')?
                        .split(',')
                        .map(|v| v.trim().parse::<u64>().ok())
                        .collect::<Option<Vec<_>>>()?,
                );
            }
            if let Some(s) = line.strip_prefix("mtp_shadow=") {
                let mut parts = s.split_whitespace();
                if parts.next()?.parse::<usize>().ok()? != hits.len() {
                    return None;
                }
                let depth = parts
                    .next()?
                    .strip_prefix("depth=")?
                    .parse::<usize>()
                    .ok()?;
                let n = parts.next()?.strip_prefix("hits=")?.parse::<usize>().ok()?;
                if depth != output.len().checked_sub(hits.len() + 1)?.min(5) || n > depth {
                    return None;
                }
                hits.push(n);
            }
        }
        (sequence? == output && hits.len() + 1 == output.len()).then_some(hits)
    }

    #[test]
    fn shadow_hits_requires_identical_sequence_and_order() {
        let log = "mtp_shadow=0 depth=2 hits=2 rank=1\nmtp_shadow=1 depth=1 hits=0 rank=4\nseq=0 ids=[7, 3, 5]";
        assert_eq!(shadow_hits(log, &[7, 3, 5]), Some(vec![2, 0]));
        assert_eq!(shadow_hits(log, &[7, 4, 5]), None);
        for bad in [
            log.replace("=1 depth", "=0 depth"),
            log.replace("hits=2", "hits=3"),
            log.replace("depth=2", "depth=1"),
            format!("{log}\n{log}"),
        ] {
            assert_eq!(shadow_hits(&bad, &[7, 3, 5]), None);
        }
    }

    // The selector only sees MTP's first confidence. Consult the reference
    // after choosing the draft, then resume at the first uncommitted row.
    fn replay_switch(mtp: &[usize], df: &[usize], scores: &[f32], width: usize, cutoff: f32)
        -> [usize; 4]
    {
        assert_eq!(mtp.len(), df.len());
        assert_eq!(mtp.len(), scores.len());
        assert!((2..=6).contains(&width));
        let (mut pos, mut calls, mut switches, mut rejected) = (0, 0, 0, 0);
        while pos < mtp.len() {
            let rows = width.min(mtp.len() - pos);
            let switch = rows > 1 && scores[pos] < cutoff;
            let hits = if switch { df[pos] } else { mtp[pos] };
            let advance = (1 + hits).min(rows);
            rejected += rows - advance;
            switches += usize::from(switch);
            calls += 1;
            pos += advance;
        }
        [calls, switches, pos - calls, rejected]
    }

    #[test]
    fn replay_switch_skips_accepted_positions_and_clips_tail() {
        let m = [0, 0, 0, 5, 0, 0, 0];
        let d = [2, 0, 0, 0, 0, 0, 0];
        let p = [0., 0., 0., 0.5, 0., 0., 0.];
        assert_eq!(replay_switch(&m, &d, &p, 3, 0.5), [3, 1, 4, 0]);
        assert_eq!(replay_switch(&m, &d, &p, 3, 0.), [5, 0, 2, 6]);
    }

    fn compare_shadow(output: &[u64], start: usize, dflash: &[usize], log: &str) {
        let mtp = shadow_hits(log, output).expect("MTP trace must match every output ID");
        let df = &dflash[1..];
        let mtp = &mtp[..df.len()];
        let scores: Option<Vec<f32>> = log.lines()
            .filter(|l| l.starts_with("mtp_shadow="))
            .take(df.len())
            .map(|l| l.split_once("prefix=[")?.1.split_once(',')?.0.parse::<f32>().ok()
                .filter(|p| (0.0..=1.0).contains(p)))
            .collect();
        if let Some(scores) = scores {
            let mut overlap = [0usize; 4];
            for (&m, &d) in mtp.iter().zip(df) {
                overlap[usize::from(m > 0) + 2 * usize::from(d > 0)] += 1;
            }
            eprintln!("first_neither_mtp_df_both={overlap:?}");
            for width in [2, 3, 6] {
                for cutoff in [0., 0.25, 0.5, 0.75, 1.01] {
                    let [calls, switches, accepted, rejected] =
                        replay_switch(mtp, df, &scores, width, cutoff);
                    eprintln!("switch_width={width} cutoff={cutoff} calls={calls} df={switches} accepted={accepted} rejected={rejected}");
                }
            }
        }
        let either: Vec<_> = df.iter().zip(mtp).map(|(&d, &m)| d.max(m)).collect();
        let routes = std::env::var_os("QROX_REPLAY_ROUTES").unwrap();
        let layers = load_routes(routes, start + output.len(), start);
        let fixed = target_fixed_bytes(&layers);
        let serial = target_floor(&layers, df, 1, fixed).0;
        for (name, h) in [("mtp", mtp), ("dflash", df), ("either", &either[..])] {
            let first = h.iter().filter(|&&n| n > 0).count();
            for width in [2, 3, 6] {
                let (bytes, calls) = target_floor(&layers, h, width, fixed);
                eprintln!("hybrid={name} width={width} first={first}/{} bytes={bytes} calls={calls} ratio={:.3}",
                        h.len(), serial as f64 / bytes as f64);
            }
        }
    }

    fn replay_floor(path: std::ffi::OsString, len: usize, start: usize, hits: &[usize]) {
        let layers = load_routes(path, len, start);
        let perfect = vec![hits.len(); hits.len()];
        let single = route_floor(&layers, hits, 1);
        if std::env::var_os("QROX_TARGET_SHARDS").is_some() {
            let fixed = target_fixed_bytes(&layers);
            for width in 1..=6 {
                let draft = target_floor(&layers, hits, width, fixed);
                let ideal = target_floor(&layers, &perfect, width, fixed);
                eprintln!("target_replay width={width} draft={draft:?} perfect={ideal:?}");
            }
        }
        for width in [2, 3, 4, 5, 6] {
            let draft = route_floor(&layers, hits, width);
            let ideal = route_floor(&layers, &perfect, width);
            eprintln!("route_floor width={width} bytes_calls_single={single:?} draft={draft:?} perfect={ideal:?}");
        }
        // Counterfactual: perfect proposals longer than this drafter supports.
        let mut threshold = None;
        for width in 7..=hits.len() {
            let (bytes, calls) = route_floor(&layers, &perfect, width);
            if bytes * 4 <= single.0 && threshold.is_none() {
                threshold = Some(width);
            }
            if matches!(width, 8 | 12 | 16 | 24 | 32) || width == hits.len() {
                eprintln!("route_perfect width={width} bytes={bytes} calls={calls}");
            }
        }
        eprintln!("route_perfect first_width_quarter_bytes={threshold:?}");
    }

    // Teacher-forced diagnostic. Capture all positions in one llama.cpp
    // prefill, then reveal only the committed prefix to each proposal.
    #[test]
    #[ignore = "needs Q6 first shard, DFlash2 and llama-residual capture"]
    fn profile_dflash_replay() {
        let path = |key| std::env::var_os(key).unwrap();
        let ids: Vec<u64> = std::fs::read_to_string(path("QROX_REPLAY_IDS"))
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let first: usize = std::env::var("QROX_REPLAY_PROMPT")
            .unwrap()
            .parse()
            .unwrap();
        assert!((1..=512).contains(&first) && (first + 5..=512).contains(&ids.len()));
        assert!(ids.iter().all(|&i| i < V as u64));
        let mut r = BufReader::new(File::open(path("QROX_FIRST_SHARD")).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        let (head, out) = load_head(&idx, &mut r).unwrap();
        let source = DraftSource {
            idx: &idx,
            out: &out,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            head16: None,
        };
        let mut capture = BufReader::new(File::open(path("QROX_REFERENCE")).unwrap());
        let stride = std::mem::size_of::<Residual>();
        assert_eq!(
            capture.get_ref().metadata().unwrap().len(),
            (40 * ids.len() * stride) as u64
        );
        // Scale each tap before the shared context projection. This affects
        // draft KV only, never the reference stream or the verified targets.
        let gains: [f32; 5] = std::env::var("QROX_REPLAY_TAP_GAINS")
            .map(|s| {
                s.split(',').map(|v| v.parse::<f32>().unwrap())
                    .collect::<Vec<_>>().try_into().unwrap()
            })
            .unwrap_or([1.; 5]);
        assert!(gains.iter().all(|g| g.is_finite() && *g >= 0.));
        assert!(gains.iter().any(|&g| g > 0.));
        eprintln!("tap_gains={gains:?}");
        let mut taps = Vec::new();
        for l in [20usize, 24, 28, 32, 36] {
            let mix = Mix::load(&mut r, &idx, l as u32, "attn").unwrap();
            capture
                .seek(std::io::SeekFrom::Start(
                    ((l - 1) * ids.len() * stride) as u64,
                ))
                .unwrap();
            let mut rows = Vec::new();
            let mut bytes = vec![0; stride];
            for _ in &ids {
                capture.read_exact(&mut bytes).unwrap();
                let mut row: Residual = [[0.; H]; 4];
                for (x, b) in row.as_flattened_mut().iter_mut().zip(bytes.chunks_exact(4)) {
                    *x = f32::from_le_bytes(b.try_into().unwrap());
                    assert!(x.is_finite());
                }
                rows.extend(mix.mix(&[row]));
            }
            let gain = gains[taps.len()];
            if gain != 1. {
                for row in &mut rows {
                    for x in &mut row.input {
                        *x *= gain;
                    }
                }
            }
            taps.push((l, rows));
        }
        let mut w = Weights::load(path("QROX_DFLASH")).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .stack_size(8 << 20)
            .build()
            .unwrap();
        pool.install(|| {
            let auto = w.vocab == DraftVocab::Auto;
            for vocab in if auto { vec![0] } else { vec![8192, 32768, V] } {
                if !auto {
                    w.vocab = DraftVocab::Fixed(vocab);
                }
                let mut tiers = [0usize; 4];
                let mut scan_rows = Vec::new();
                w.sparse = true;
                let mut state = State::new(first - 1);
                let mut short = State::new(first - 1);
                short.score_prefix = true;
                let mut observations = Vec::new();
                let mut confidence = Vec::new();
                let mut alternatives = Vec::new();
                let mut witnesses = Vec::new();
                let mut wide = Vec::new();
                let mut look = Vec::new();
                let mut suffixes = Vec::new();
                state.probe = Some([0; 16]);
                let mut trees = Vec::new();
                let mut tree_hits = Vec::new();
                let mut tree_prob = Vec::new();
                let mut chain_prob = Vec::new();
                let mut hist = [0usize; 6];
                let mut miss = [0usize; 4];
                let mut next = first - 1;
                let mut rounds = 0;
                let mut tokens = 0;
                for pos in first - 1..ids.len() - 5 {
                    for (l, rows) in &taps {
                        state.capture(*l, &rows[state.base..pos], state.base);
                    }
                    let prefix = w.vocab.prefix(&ids[..=pos]);
                    let mut extra: Vec<_> = ids[..=pos].iter().copied().filter(|&id| id >= prefix as u64).collect();
                    extra.sort_unstable();
                    extra.dedup();
                    scan_rows.push(prefix + extra.len());
                    if auto {
                        tiers[[4096, 32768, 98304, V].iter().position(|&n| n == prefix).unwrap()] += 1;
                    }
                    let (draft, full_margins) = state.propose_from(&w, &source, &mut r, &ids[..=pos], pos, false).unwrap();
                    for (l, rows) in &taps {
                        short.capture(*l, &rows[short.base..pos], short.base);
                    }
                    let (pair, margins) = short.propose_from(&w, &source, &mut r, &ids[..=pos], pos, true).unwrap();
                    assert_eq!(pair[..2], draft[..2]);
                    assert_eq!(margins.map(f32::to_bits)[..2], full_margins.map(f32::to_bits)[..2]);
                    assert_eq!(state.ranks[..2], short.ranks[..2]);
                    assert_eq!(short.live_limit, prefix_limit(&state.conditional, 3, 0.4));
                    assert!(state.kv == short.kv);
                    let gold = &ids[pos + 1..pos + 6];
                    let n = draft.iter().zip(gold).take_while(|(a, b)| a == b).count();
                    observations.push((n, full_margins));
                    confidence.push(state.conditional);
                    assert_eq!(state.ranks.map(|row| row[0]), draft);
                    alternatives.push(state.ranks);
                    if let Some(suffix) = state.suffix.take() {
                        let (same, gaps) = suffix.rank(&w, 0, ids[pos]);
                        assert_eq!(same, draft);
                        assert_eq!(gaps.map(f32::to_bits), full_margins.map(f32::to_bits));
                        suffixes.push(suffix);
                    }
                    assert_eq!(state.look, short.look);
                    if let Some(plan) = &state.look {
                        let hits = plan.ids.iter().zip(gold).take_while(|(a, b)| a == b).count();
                        look.push((hits, plan.branches, plan.ids[0] != draft[0]));
                    }
                    wide.push(state.wide.clone());
                    let probe = state.probe.unwrap();
                    assert!(state.ranks[0].iter().all(|&id| probe.contains(&(id as usize))));
                    witnesses.push((draft, gold[0], probe.contains(&(gold[0] as usize))));
                    if !state.tree.is_empty() {
                        tree_hits.push(std::array::from_fn(|k| tree_matches(&state.tree[..k], gold)));
                        let mut path = 1.;
                        chain_prob.push(state.conditional.map(|p| { path *= p; path }));
                        tree_prob.push(std::array::from_fn(|k| state.tree[k].2));
                        trees.push([n, tree_matches(&state.tree[..5], gold),
                            tree_matches(&state.tree[..9], gold), tree_matches(&state.tree, gold)]);
                    }
                    hist[n] += 1;
                    if n < 5 {
                        let rank = state.ranks[n].iter().position(|&id| id == gold[n]);
                        miss[match rank { Some(1) => 0, Some(2..=3) => 1, Some(_) => 2, None => 3 }] += 1;
                    }
                    if pos == next {
                        rounds += 1;
                        tokens += n + 1;
                        next += n + 1;
                    }
                }
                eprintln!("vocab={vocab} matches={hist:?} miss_rank_2_34_516_other={miss:?} rounds={rounds} committed={tokens} mean={:.3}", tokens as f64 / rounds as f64);
                if auto {
                    eprintln!("auto_vocab windows_per_tier={tiers:?}");
                }
                let hits: Vec<_> = observations.iter().map(|&(n, _)| n).collect();
                if let Some(path) = std::env::var_os("QROX_REPLAY_MTP_LOG") {
                    compare_shadow(&ids[first..], first, &hits, &std::fs::read_to_string(path).unwrap());
                }
                eprintln!("oracle tokens={} min_calls={}", hits.len(), minimum_rounds(&hits));
                if let Some(path) = std::env::var_os("QROX_REPLAY_ROUTES") {
                    replay_floor(path, ids.len(), first - 1, &hits);
                }
                if std::env::var_os("QROX_REPLAY_LENS").is_some() {
                    // After the first incorrect draft token the teacher-forced
                    // residuals are no longer valid. Never inspect those rows.
                    // Layer 40 may only contain the last prompt row.
                    for depth in [8, 12, 16, 20, 24, 28, 32, 36, 38, 39] {
                        capture.seek(std::io::SeekFrom::Start(
                            (((depth - 1) * ids.len() + first - 1) * stride) as u64,
                        )).unwrap();
                        let mut bytes = vec![0; stride];
                        let mut packed = Vec::new();
                        for _ in &observations {
                            capture.read_exact(&mut bytes).unwrap();
                            let mut row: Residual = [[0.; H]; 4];
                            for (x, b) in row.as_flattened_mut().iter_mut().zip(bytes.chunks_exact(4)) {
                                *x = f32::from_le_bytes(b.try_into().unwrap());
                            }
                            assert!(row.as_flattened().iter().any(|x| *x != 0.));
                            let [mixed] = head.mix(&[row]);
                            packed.push(mixed.input.as_chunks::<32>().0.iter()
                                .map(crate::shared::quant).collect::<Vec<_>>());
                        }
                        let evidence: Vec<_> = observations.iter().enumerate().map(|(at, &(n, gaps))| {
                            let width = draft_live(gaps, 6.min(hits.len() - at));
                            (0..(n+1).min(width-1)).map(|i| {
                                let input = &packed[at+i];
                                let scores = alternatives[at][i].map(|id| {
                                    let mut value = [0.];
                                    let start = id as usize * input.len();
                                    assert!(qrox::q8::matvec(&out.blocks[start..start+input.len()], input, &mut value));
                                    value[0]
                                });
                                scores[1..].iter().copied().fold(f32::NEG_INFINITY, f32::max) - scores[0]
                            }).collect::<Vec<_>>()
                        }).collect();
                        for weight in [0., 0.5, 1., 2., 4.] {
                            for threshold in [f32::INFINITY, 0., 0.5, 1., 2., 3., 4., 5., 6.] {
                                let (mut at, mut calls, mut layers, mut cuts, mut lost) = (0, 0, 0, 0, 0);
                                while at < hits.len() {
                                    let (n, gaps) = observations[at];
                                    let width = draft_live(gaps, 6.min(hits.len() - at));
                                    let keep = evidence[at].iter().enumerate()
                                        .position(|(i, &d)| d > threshold + weight * gaps[i])
                                        .map_or(width, |i| i+1);
                                    cuts += usize::from(keep < width);
                                    lost += (n+1).min(width) - (n+1).min(keep);
                                    layers += width * depth + keep * (40-depth);
                                    calls += 1;
                                    at += (n+1).min(keep);
                                }
                                assert_eq!(at, hits.len());
                                assert!(calls >= minimum_rounds(&hits) && layers >= 40 * hits.len());
                                eprintln!("lens depth={depth} threshold={threshold} calls={calls} layers={layers} cuts={cuts} lost={lost} weight={weight}");
                            }
                        }
                    }
                }
                if !suffixes.is_empty() {
                    assert_eq!(suffixes.len(), observations.len());
                    // Use only the immediately preceding *visited* window.
                    // Recondition its unused suffix on the committed token.
                    for weight in [0., -0.5, -0.25, 0.25, 0.5, 1.] {
                        let (mut at, mut prev) = (0, None::<usize>);
                        let (mut calls, mut verified, mut changed, mut wins, mut losses) =
                            (0, 0, 0, 0, 0);
                        let (mut outside_vocab, mut outside_top, mut runner_up) = (0, 0, 0);
                        while at < suffixes.len() {
                            let pos = first - 1 + at;
                            let src = &suffixes[at];
                            let mut adjusted = Suffix {
                                pos, lists: src.lists, features: src.features.clone(),
                            };
                            if let Some(start) = prev.filter(|&start| at - start < 5) {
                                let (old, gaps) = suffixes[start].rank(&w, at - start, ids[pos]);
                                for (score, id) in &mut adjusted.lists[0] {
                                    if *id as u64 == old[0] {
                                        *score += weight * gaps[0].min(4.);
                                    }
                                }
                            }
                            let (proposal, gaps) = adjusted.rank(&w, 0, ids[pos]);
                            let gold = ids[pos + 1];
                            let original = witnesses[at].0[0];
                            if original != gold {
                                let prefix = w.vocab.prefix(&ids[..=pos])
                                    .next_multiple_of(crate::parallel::DRAFT_PAGE);
                                if gold as usize >= prefix && !ids[..=pos].contains(&gold) {
                                    outside_vocab += 1;
                                } else if !alternatives[at][0].contains(&gold) {
                                    outside_top += 1;
                                } else {
                                    runner_up += 1;
                                }
                            }
                            if weight == 0. {
                                assert_eq!(proposal, witnesses[at].0);
                                assert_eq!(gaps.map(f32::to_bits), observations[at].1.map(f32::to_bits));
                            }
                            changed += usize::from(original != proposal[0]);
                            wins += usize::from(original != gold && proposal[0] == gold);
                            losses += usize::from(original == gold && proposal[0] != gold);
                            let n = proposal.iter().zip(&ids[pos + 1..])
                                .take_while(|(a, b)| a == b).count();
                            let live = draft_live(gaps, 6.min(suffixes.len() - at));
                            verified += live;
                            calls += 1;
                            prev = Some(at);
                            at += live.min(n + 1);
                        }
                        eprintln!("suffix_vote weight={weight} calls={calls} verified={verified} changed={changed} wins={wins} losses={losses} outside_vocab={outside_vocab} outside_top={outside_top} runner_up={runner_up}");
                    }
                    // The anchor is known to the transformer. Later positions
                    // only see masks, so ablate these transitions separately.
                    for (head, tail) in [
                        (1., 1.), (0., 0.), (0., 1.), (1., 0.),
                        (0.5, 1.), (1.5, 1.), (1., 0.5), (1., 1.5),
                    ] {
                        let mut first_hits = 0;
                        let mut prefix_hits = 0;
                        let (mut at, mut calls, mut verified) = (0, 0, 0);
                        for (index, original) in suffixes.iter().enumerate() {
                            let pos = first - 1 + index;
                            assert_eq!(original.pos, pos);
                            let mut scaled = Suffix {
                                pos, lists: original.lists, features: original.features.clone(),
                            };
                            for (i, row) in scaled.features.chunks_exact_mut(256).enumerate().skip(1) {
                                for x in row { *x *= if i == 1 { head } else { tail }; }
                            }
                            let (proposal, gaps) = scaled.rank(&w, 0, ids[pos]);
                            let n = proposal.iter().zip(&ids[pos + 1..])
                                .take_while(|(a, b)| a == b).count();
                            if head == 1. && tail == 1. {
                                assert_eq!(proposal, witnesses[index].0);
                                assert_eq!(n, observations[index].0);
                                assert_eq!(gaps.map(f32::to_bits), observations[index].1.map(f32::to_bits));
                            }
                            first_hits += usize::from(n > 0);
                            prefix_hits += n;
                            if index == at {
                                let live = draft_live(gaps, 6.min(suffixes.len() - at));
                                verified += live;
                                calls += 1;
                                at += live.min(n + 1);
                            }
                        }
                        assert_eq!(at, suffixes.len());
                        eprintln!("selector head={head} tail={tail} first={first_hits} prefix={prefix_hits} calls={calls} verified={verified}");
                    }
                    for (threshold, full_only) in [(f32::INFINITY, false), (1., false), (2., false), (4., false), (8., false), (2., true)] {
                        let (mut cursor, mut cached) = (0usize, None::<usize>);
                        let (mut calls, mut drafts, mut verified, mut accepted, mut rows) =
                            (0, 0, 0, 0, 0);
                        while cursor < observations.len() {
                            let pos = first - 1 + cursor;
                            let left = observations.len() - cursor;
                            // Only the committed anchor is known when selecting the suffix.
                            let reuse = cached.take().and_then(|start| {
                                let offset = cursor - start;
                                if offset >= 5 || left < 2 || !threshold.is_finite() || (full_only && w.vocab.prefix(&ids[..=pos]) != V) {
                                    return None;
                                }
                                let (ids2, gaps) = suffixes[start].rank(&w, offset, ids[pos]);
                                if !gaps[0].is_finite() || gaps[0] < threshold {
                                    return None;
                                }
                                let width = draft_live(gaps, left.min(6 - offset));
                                Some((ids2, width))
                            });
                            let (advance, width) = if let Some((tail, width)) = reuse {
                                let n = tail[..width - 1].iter().zip(&ids[pos + 1..])
                                    .take_while(|(a, b)| a == b).count();
                                accepted += n;
                                (n + 1, width)
                            } else {
                                cached = Some(cursor);
                                drafts += 1;
                                rows += scan_rows[cursor];
                                let (hits, gaps) = observations[cursor];
                                let width = draft_live(gaps, left.min(6));
                                ((hits + 1).min(width), width)
                            };
                            cursor += advance;
                            calls += 1;
                            verified += width;
                        }
                        assert_eq!(cursor, observations.len());
                        eprintln!("suffix={threshold} full_only={full_only} tokens={cursor} drafts={drafts} calls={calls} verified={verified} reused_hits={accepted} rows={rows}");
                    }
                }
                if !look.is_empty() {
                    assert_eq!(look.len(), observations.len());
                    for rerank in [false, true] {
                        let (mut cursor, mut calls, mut branches, mut swaps) = (0, 0, 0, 0);
                        let (mut wins, mut losses) = (0, 0);
                        while cursor < look.len() {
                            let (hits, tested, changed) = look[cursor];
                            let base = observations[cursor].0.min(2);
                            let budget = (look.len() - cursor).min(3);
                            let advance = |n: usize| (1 + n).min(budget);
                            if rerank {
                                branches += tested - 1;
                                swaps += usize::from(changed);
                                wins += usize::from(advance(hits) > advance(base));
                                losses += usize::from(advance(hits) < advance(base));
                            }
                            cursor += advance(if rerank { hits } else { base });
                            calls += 1;
                        }
                        eprintln!("lookahead={rerank} tokens={cursor} calls={calls} extra_branches={branches} swaps={swaps} wins={wins} losses={losses}");
                    }
                }
                // Teacher forcing has no router output for rejected branches.
                // Sweep assumed new expert fractions rather than charging
                // those branches the correct continuation's route.
                if std::env::var_os("QROX_REPLAY_ROUTE_WIDTH").is_some() {
                    for (bounded, marginal) in [false, true].into_iter()
                        .flat_map(|b| [25, 50, 75].map(|m| (b, m)))
                    {
                        let mut policy = RouteWidth::default();
                        let (mut cursor, mut calls, mut verified) = (0, 0, 0);
                        while cursor < observations.len() {
                            let (matches, gaps) = observations[cursor];
                            let cap = 6.min(observations.len() - cursor);
                            let width = if bounded {
                                policy.choose(gaps, cap)
                            } else {
                                policy.estimate(gaps, cap)
                            };
                            let kept = (matches + 1).min(width);
                            let mut bytes = [marginal; 6];
                            bytes[0] = 100;
                            policy.observe(gaps, width, kept, bytes);
                            cursor += kept;
                            calls += 1;
                            verified += width;
                        }
                        eprintln!("assumed_route_pct={marginal} bounded={bounded} tokens={cursor} calls={calls} verified={verified}");
                    }
                }
                // Offline lower bound. A verified prefix of length n permits
                // advancing by any width up to n+1 without wasting a row.
                let end = observations.len();
                let mut optimal = vec![0usize; end + 1];
                for pos in (0..end).rev() {
                    let last = (pos + observations[pos].0 + 1).min(end);
                    optimal[pos] = 1 + optimal[pos + 1..=last].iter().min().unwrap();
                }
                eprintln!("width_oracle tokens={end} calls={} verified={end}", optimal[0]);
                for cutoff in [0., 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] {
                    for mode in ["first", "chain", "pair"] {
                        let (mut at, mut calls, mut verified, mut single) = (0, 0, 0, 0);
                        while at < end {
                            let (matches, gaps) = observations[at];
                            let cap = draft_live(gaps, 6.min(end - at));
                            let mut width = cap;
                            let mut survival = 1.;
                            for (i, p) in confidence[at].iter().take(cap - 1).enumerate() {
                                survival *= p;
                                if survival < cutoff {
                                    width = if mode == "pair" { (i + 1).max(2) } else { i + 1 };
                                    break;
                                }
                                if mode == "first" { break; }
                            }
                            if mode == "pair" {
                                assert_eq!(width, prefix_limit(&confidence[at], cap, cutoff));
                            }
                            single += usize::from(width == 1 && cap > 1);
                            verified += width;
                            calls += 1;
                            at += width.min(matches + 1);
                        }
                        assert!(calls >= optimal[0] && verified >= end);
                        eprintln!("width_conf cutoff={cutoff} mode={mode} calls={calls} verified={verified} single={single}");
                    }
                }
                // Stop all policies at exactly the same output length.
                for mode in ["trim", "short", "adaptive", "cost1", "cost2", "cost4", "conservative"] {
                    let mut policy = DraftWidth::default();
                    let (mut cursor, mut calls, mut small, mut verified) = (0, 0, 0, 0);
                    let mut rows = 0;
                    let mut starts = Vec::new();
                    let (mut misses, mut cross, mut probed, mut suffix) = (0, 0, 0, 0);
                    while cursor < observations.len() {
                        rows += scan_rows[cursor];
                        let (matches, margins) = observations[cursor];
                        let narrow = mode == "short" || (mode == "adaptive" && policy.short());
                        let cap = if narrow { 3 } else { 6 };
                        let budget = cap.min(observations.len() - cursor);
                        let live = match mode {
                            "conservative" => draft_conservative_width(margins, budget),
                            "cost1" => draft_expected_width(margins, budget, 1.0),
                            "cost2" => draft_expected_width(margins, budget, 2.0),
                            "cost4" => draft_expected_width(margins, budget, 4.0),
                            _ => draft_live(margins, budget),
                        };
                        let advance = (matches + 1).min(live);
                        if live > 1 {
                            starts.push(cursor);
                        }
                        if matches == 0 && live > 1 {
                            let (draft, gold, hint) = &witnesses[cursor];
                            let duplicate = draft[1..live - 1].contains(gold);
                            misses += 1;
                            cross += usize::from(duplicate);
                            probed += usize::from(*hint || duplicate);
                            if *hint || duplicate {
                                suffix += live - 1;
                            }
                        }
                        policy.observe(advance);
                        cursor += advance;
                        verified += live;
                        calls += 1;
                        small += usize::from(narrow);
                    }
                    if mode == "trim" && !wide[0].is_empty() {
                        for k in [16, 32, 64, 128, 256] {
                            let (mut covered, mut gained, mut lost) = (0, 0, 0);
                            for &at in &starts {
                                let (draft, gold, _) = &witnesses[at];
                                let rows = &wide[at][..k];
                                let winner = rows.iter().copied().reduce(|a,b| if b.0 > a.0 { b } else { a }).unwrap().1 as u64;
                                if k == 16 { assert_eq!(winner, draft[0]); }
                                covered += usize::from(rows.iter().any(|&(_, id)| id as u64 == *gold));
                                gained += usize::from(winner == *gold && draft[0] != *gold);
                                lost += usize::from(winner != *gold && draft[0] == *gold);
                            }
                            eprintln!("wide k={k} starts={} covered={covered} gained={gained} lost={lost}", starts.len());
                        }
                    }
                    eprintln!("mode={mode} tokens={cursor} calls={calls} short={small} verified={verified} rows={rows} misses={misses} cross={cross} probed={probed} suffix={suffix}");
                }
                if !trees.is_empty() {
                    assert_eq!(trees.len(), observations.len());
                    let linear: Vec<_> = observations.iter()
                        .map(|&(hits, _)| std::array::from_fn(|k| hits.min(k))).collect();
                    for fixed in [2, 3, 4, 6, 8] {
                        let (mut pos, mut calls, mut rows, mut forks) = (0, 0, 0, 0);
                        while pos < trees.len() {
                            let width = tree_width(&tree_prob[pos], trees.len() - pos, fixed as f32);
                            forks += usize::from(tree_hits[pos][width - 1] > linear[pos][width - 1]);
                            pos += 1 + tree_hits[pos][width - 1];
                            rows += width;
                            calls += 1;
                        }
                        let cost = (fixed - 1) * calls + rows;
                        for keep_long in [false, true] {
                            let (mut i, mut rounds, mut slots) = (0, 0, 0);
                            while i < trees.len() {
                                let remaining = (trees.len() - i).min(6);
                                let (accepted, gaps) = observations[i];
                                let width = if keep_long && draft_live(gaps, 6) == 6 {
                                    remaining
                                } else {
                                    tree_width(&chain_prob[i], remaining, fixed as f32)
                                };
                                i += (accepted + 1).min(width);
                                rounds += 1;
                                slots += width;
                            }
                            let score = (fixed - 1) * rounds + slots;
                            eprintln!("chain_budget fixed={fixed} keep_long={keep_long} calls={rounds} rows={slots} cost={score}");
                        }
                        let chain = tree_oracle(&linear, fixed);
                        let tree = tree_oracle(&tree_hits, fixed);
                        assert!(cost >= tree.0);
                        eprintln!("tree_budget fixed={fixed} calls={calls} rows={rows} wins={forks} cost={cost} oracle_chain={chain:?} oracle_tree={tree:?}");
                    }
                    for (mode, width) in [6, 6, 10, 16].into_iter().enumerate() {
                        let (mut cursor, mut calls) = (0, 0);
                        while cursor < trees.len() {
                            cursor += (trees[cursor][mode] + 1).min(trees.len() - cursor);
                            calls += 1;
                        }
                        let hits: usize = trees.iter().map(|row| row[mode]).sum();
                        eprintln!("tree mode={mode} width={width} hits={hits} tokens={cursor} calls={calls} slots={}", width * calls);
                    }
                }
                state.report();
                short.report();
            }
        });
    }

    #[test]
    #[ignore = "needs Qwen4 first shard"]
    fn profile_dflash_sparse() {
        let mut r =
            BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        let (_, out) = load_head(&idx, &mut r).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let history: Vec<u64> = include_str!("../../../profiles/m1-qwen4/variable.ids")
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        for n in [history.len(), 956, 4127, 5780] {
            let h: Vec<u64> = if n == history.len() {
                history.clone()
            } else {
                (0..n)
                    .map(|i| {
                        if i % 3 == 0 {
                            ((i / 3 * 7919) % V) as u64
                        } else {
                            (i % 256) as u64
                        }
                    })
                    .collect()
            };
            let mut ids = h.clone();
            ids.sort_unstable();
            ids.dedup();
            let nr = 8192 + ids.iter().filter(|&&id| id >= 8192).count();
            let pages = draft_pages(8192, &h).unwrap().len() * crate::parallel::DRAFT_PAGE;
            pool.install(|| {
                let mut times = [vec![], vec![]];
                for round in 0..7 {
                    let x: Vec<f32> = (0..B * H)
                        .map(|j| (((j * 17 + round * 31) % 131) as f32 - 65.) / 47.)
                        .collect();
                    let packed = packed_input(&x);
                    let mut scores = [None, None];
                    for mode in [0, 1, 1, 0] {
                        let start = Instant::now();
                        let got = if mode == 0 {
                            crate::parallel::draft_top16(
                                &out.blocks,
                                &packed,
                                draft_pages(8192, &h).as_deref(),
                            )
                        } else {
                            crate::parallel::draft_sparse::<false>(&out.blocks, &packed, 8192, &h)
                        }
                        .unwrap();
                        if round > 0 {
                            times[mode].push(start.elapsed().as_secs_f64() * 1e3);
                        }
                        if let Some(prev) = scores[mode] {
                            assert_eq!(prev, got);
                        }
                        scores[mode] = Some(got);
                    }
                }
                let [a, b] = times.map(|mut t| {
                    t.sort_by(f64::total_cmp);
                    (t[5] + t[6]) / 2.
                });
                eprintln!("history={n} rows={pages}/{nr} pages_ms={a:.3} sparse_ms={b:.3}");
            });
        }
    }
    #[test]
    #[ignore = "needs Qwen4 first shard"]
    fn profile_dflash_pages() {
        let mut r =
            BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        let (_, out) = load_head(&idx, &mut r).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let history: Vec<u64> = include_str!("../../../profiles/m1-qwen4/variable.ids")
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        pool.install(|| {
            let mut times = [vec![], vec![]];
            let mut rows = 0;
            for i in 0..28 {
                let mode = [0, 1, 1, 0][i % 4];
                let x: Vec<f32> = (0..B * H)
                    .map(|j| (((j * 17 + i / 4 * 31) % 131) as f32 - 65.) / 47.)
                    .collect();
                let start = Instant::now();
                let pages = draft_pages([V, 8192][mode], &history);
                let got =
                    crate::parallel::draft_top16(&out.blocks, &packed_input(&x), pages.as_deref())
                        .unwrap();
                if i >= 4 {
                    times[mode].push(start.elapsed().as_secs_f64() * 1e3);
                }
                if let Some(p) = pages {
                    rows = p.len() * crate::parallel::DRAFT_PAGE;
                    assert!(got
                        .iter()
                        .flatten()
                        .all(|(_, id)| p.contains(&(id / crate::parallel::DRAFT_PAGE))));
                }
                std::hint::black_box(got);
            }
            let [a, b] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[5] + t[6]) / 2.
            });
            println!("rows={rows} full_ms={a:.3} pages_ms={b:.3}");
        });
    }
    #[test]
    #[ignore = "needs Qwen4 first shard"]
    fn profile_dflash_head() {
        let mut r =
            BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        let (_, out) = load_head(&idx, &mut r).unwrap();
        compare_draft_heads(out);
    }

    #[test]
    #[ignore = "synthetic 248320-row vocabulary"]
    fn profile_dflash_synthetic_two() {
        let mut seed = 93u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        compare_draft_heads(Matrix {
            rows: V,
            width: H,
            blocks: (0..V * H / 32)
                .map(|_| qrox::q8::Block {
                    scale: [next(), 0x26],
                    values: std::array::from_fn(|_| next() as i8),
                })
                .collect(),
        });
    }

    fn compare_draft_heads(out: Matrix) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .stack_size(8 << 20)
            .build()
            .unwrap();
        pool.install(|| {
            let mut times = [vec![], vec![], vec![]];
            let mut reference = None;
            for i in 0..36 {
                let mode = [0, 1, 2, 2, 1, 0][i % 6];
                if i % 6 == 0 {
                    reference = None;
                }
                let x: Vec<f32> = (0..B * H)
                    .map(|j| (((j * 17 + i / 6 * 31) % 131) as f32 - 65.) / 47.)
                    .collect();
                let start = Instant::now();
                let got = if mode == 0 {
                    old_shortlist(&out, &x)
                } else if mode == 2 {
                    crate::parallel::draft_two(&out.blocks, &packed_input(&x)[H / 32..3 * H / 32], None).unwrap()
                } else {
                    crate::parallel::draft_top16(&out.blocks, &packed_input(&x), None).unwrap()
                };
                times[mode].push(start.elapsed().as_secs_f64() * 1e3);
                let n = if mode == 2 { 2 } else { 5 };
                assert_eq!(got[..n], reference.get_or_insert(got)[..n]);
            }
            let [a, b, c] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[5] + t[6]) / 2.
            });
            println!("old_ms={a:.3} stream_ms={b:.3} two_ms={c:.3}");
        });
    }
    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_kv() {
        let w = Weights::load(std::env::var_os("QROX_DFLASH").unwrap()).unwrap();
        let x: Vec<_> = (0..B * H)
            .map(|i| ((i * 17 % 93) as f32 - 46.) / 30.)
            .collect();
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        pool.install(|| {
            let mut times = [vec![], vec![]];
            let mut reference = None;
            for i in 0..100 {
                let mode = [0, 1, 1, 0][i % 4];
                let start = Instant::now();
                let rope = rotations(956);
                let out: Vec<_> = if mode == 0 {
                    w.layers
                        .iter()
                        .map(|l| {
                            let mut out = vec![[0.; B]; 2 * KV];
                            multiply_into(&l.k.blocks, &x, &mut out[..KV]);
                            multiply_into(&l.v.blocks, &x, &mut out[KV..]);
                            l.pairs(&out, &rope)
                        })
                        .collect()
                } else {
                    let packed = packed_input(&x);
                    w.layers.iter().map(|l| l.kv(&packed, &rope)).collect()
                };
                times[mode].push(start.elapsed().as_secs_f64() * 1e6);
                assert!(&out == reference.get_or_insert_with(|| out.clone()));
            }
            let [a, b] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[24] + t[25]) / 2.
            });
            println!(
                "threads={} separate_us={a:.1} shared_us={b:.1}",
                pool.current_num_threads()
            );
        });
    }
    #[test]
    fn initial_history_keeps_absolute_positions() {
        let mut s = State::with_history(4127, 256);
        assert_eq!(s.base, 3871);
        s.pending.resize((256 + 6) * T, 1.);
        assert_eq!(s.committed(4127), 256);
        s.finish_context(4127);
        s.pending.resize(B * T, 2.);
        assert_eq!(s.committed(4130), 3);
        assert_eq!(s.base, 4127);
        assert_eq!(State::with_history(12, 256).base, 0);
    }

    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_initial_history() {
        let w = Weights::load(std::env::var_os("QROX_DFLASH").unwrap()).unwrap();
        for pos in [956usize, 4127] {
            let n = pos.min(W - 1);
            let input: Vec<_> = (0..n * T)
                .map(|i| ((i * 17 % 997) as f32 - 498.) / 300.)
                .collect();
            let mut times = [vec![], vec![]];
            let mut reference = None;
            for round in 0..16 {
                let mode = [0, 1, 1, 0][round % 4];
                let mut state = State::with_history(pos, [W - 1, 256][mode]);
                let len = pos - state.base;
                state.pending.extend_from_slice(&input[(n - len) * T..]);
                let start = Instant::now();
                state.context_groups(&w, pos, true, false);
                times[mode].push(start.elapsed().as_secs_f64() * 1000.);
                let prev = reference.get_or_insert_with(|| state.kv.clone());
                for (layer, old) in state.kv.iter().zip(prev.iter()) {
                    assert_eq!(layer.len(), len);
                    for ((k, v), (pk, pv)) in layer.iter().zip(&old[n - len..]) {
                        assert!(k
                            .iter()
                            .chain(v)
                            .zip(pk.iter().chain(pv))
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                }
            }
            println!(
                "pos={pos} median_ms={:?}",
                times.map(|mut t| {
                    t.sort_by(f64::total_cmp);
                    (t[3] + t[4]) / 2.
                })
            );
        }
    }

    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_short_context() {
        let w = Weights::load(std::env::var_os("QROX_DFLASH").unwrap()).unwrap();
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        pool.install(|| {
            for n in 1..=3 {
                let mut states = [State::new(0), State::new(0)];
                states[1].live_context = true;
                let mut times = [vec![], vec![]];
                for step in 0..36 {
                    let input: Vec<_> = (0..B * T)
                        .map(|i| (((i * 17 + step * 97) % 997) as f32 - 498.) / 300.)
                        .collect();
                    for mode in [step % 2, 1 - step % 2] {
                        let state = &mut states[mode];
                        state.pending.extend_from_slice(&input);
                        let start = Instant::now();
                        state.context(&w, (step + 1) * n);
                        if step >= 5 {
                            times[mode].push(start.elapsed().as_secs_f64() * 1e6);
                        }
                        assert_eq!(state.base, (step + 1) * n);
                        assert!(state.pending.is_empty());
                    }
                    for (a, b) in states[0].kv.iter().zip(&states[1].kv) {
                        assert_eq!(a.len(), (step + 1) * n);
                        assert_eq!(b.len(), a.len());
                        for ((k, v), (pk, pv)) in a.iter().zip(b).rev().take(n) {
                            assert!(
                                k.iter()
                                    .chain(v)
                                    .zip(pk.iter().chain(pv))
                                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                                "n={n} step={step}"
                            );
                        }
                    }
                }
                let [a, b] = times.map(|mut t| {
                    t.sort_by(f64::total_cmp);
                    t[t.len() / 2]
                });
                println!(
                    "context_n={n} padded_us={a:.2} live_us={b:.2} gain={:.3}",
                    a / b
                );
            }
        });
    }

    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_context() {
        let w = Weights::load(std::env::var_os("QROX_DFLASH").unwrap()).unwrap();
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        for pos in [97, 956, 4127] {
            let n = pos.min(W - 1);
            let input: Vec<_> = (0..n * T)
                .map(|i| ((i * 17 % 997) as f32 - 498.) / 300.)
                .collect();
            let mut times = [vec![], vec![], vec![]];
            let mut reference = None;
            pool.install(|| {
                for step in 0..18 {
                    let mode = [0, 1, 2, 2, 1, 0][step % 6];
                    let mut state = State::new(pos);
                    state.pending = input.clone();
                    let start = Instant::now();
                    state.context_groups(&w, pos, mode != 0, mode == 2);
                    times[mode].push(start.elapsed().as_secs_f64() * 1000.);
                    assert_eq!(state.base, pos);
                    assert!(state.kv.iter().all(|c| c.len() == n));
                    let prev = reference.get_or_insert_with(|| state.kv.clone());
                    for (layer, old) in state.kv.iter().zip(prev.iter()) {
                        for ((k, v), (pk, pv)) in layer.iter().zip(old) {
                            assert!(k
                                .iter()
                                .chain(v)
                                .zip(pk.iter().chain(pv))
                                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
                        }
                    }
                }
            });
            let [a, b, c] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[2] + t[3]) / 2.
            });
            println!(
                "threads={} pos={pos} sequential_ms={a:.3} parallel_ms={b:.3} packed_ms={c:.3}",
                pool.current_num_threads()
            );
        }
    }
    #[test]
    #[ignore = "needs Qwen4 first shard"]
    fn profile_dflash_capture() {
        let mut r =
            BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        let mixes = [20, 24, 28, 32, 36].map(|l| Mix::load(&mut r, &idx, l, "attn").unwrap());
        let samples = samples();
        let pool = rayon::ThreadPoolBuilder::new()
            .stack_size(8 << 20)
            .build()
            .unwrap();
        pool.install(|| {
            let mut times = [vec![], vec![]];
            let mut reference = None;
            for i in 0..24 {
                let mode = [0, 1, 1, 0][i % 4];
                let mut state = State::new(B);
                let rows: &[Residual; B] = samples[i / 4].as_slice().try_into().unwrap();
                if i % 4 == 0 {
                    reference = None;
                }
                let start = Instant::now();
                for (j, m) in mixes.iter().enumerate() {
                    if mode == 0 {
                        for (pos, row) in rows.iter().enumerate() {
                            state.capture(20 + j * 4, &m.mix(std::array::from_ref(row)), pos);
                        }
                    }
                    let branches = m.mix6_parallel(rows);
                    if mode == 1 {
                        state.capture(20 + j * 4, &branches, 0);
                    }
                    std::hint::black_box(&branches);
                }
                times[mode].push(start.elapsed().as_secs_f64() * 1e3);
                assert!(&state.pending == reference.get_or_insert_with(|| state.pending.clone()));
            }
            let [a, b] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[5] + t[6]) / 2.
            });
            println!(
                "threads={} duplicate_ms={a:.3} reuse_ms={b:.3}",
                pool.current_num_threads()
            );
        });
    }
    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_layers() {
        compare_layers(LayerProfile::Heads);
    }

    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_paired() {
        compare_layers(LayerProfile::Paired);
    }

    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_keys() {
        compare_layers(LayerProfile::Keys);
    }
    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_fused_layers() {
        compare_layers(LayerProfile::Conv);
    }
    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_panels() {
        assert!(PANEL_AVAILABLE, "requires AVX-512 VNNI");
        compare_layers(LayerProfile::Panels);
        compare_layers(LayerProfile::Attention);
    }
    #[test]
    #[ignore = "needs pinned DFlash2 weights"]
    fn profile_dflash_prefix3() {
        compare_layers(LayerProfile::Prefix3);
    }
    enum LayerProfile {
        Prefix3,
        Panels,
        Attention,
        Conv,
        Heads,
        Paired,
        Keys,
    }

    fn compare_layers(profile: LayerProfile) {
        let prefix = matches!(profile, LayerProfile::Prefix3);
        let attention_panel = matches!(profile, LayerProfile::Attention);
        let panels = attention_panel || matches!(profile, LayerProfile::Panels);
        let conv = matches!(profile, LayerProfile::Conv);
        let paired = matches!(profile, LayerProfile::Paired);
        let keys = matches!(profile, LayerProfile::Keys);
        let load = |enabled| {
            Weights::load_panels(std::env::var_os("QROX_DFLASH").unwrap(), enabled).unwrap()
        };
        let w = load(u8::from(attention_panel));
        let alternative = panels.then(|| load(if attention_panel { 2 } else { 1 }));
        let val = |i: usize| ((i * 127 % 331) as f32 - 165.) / 100.;
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        for pos in [96, 956, 4127] {
            let history: Vec<Pair> = (0..pos.min(W))
                .map(|i| {
                    (
                        std::array::from_fn(|j| val(i * KV + j)),
                        std::array::from_fn(|j| val(i + j * 17)),
                    )
                })
                .collect();
            let mut times = [Vec::new(), Vec::new()];
            let mut reference = None;
            pool.install(|| {
                for step in 0..24 {
                    let mode = [0, 1, 1, 0][step % 4];
                    let mut x: Vec<_> = (0..B * H).map(val).collect();
                    let start = Instant::now();
                    let rope = rotations(pos);
                    REFERENCE_CONV.set(conv && mode == 0);
                    let weights = if mode == 1 {
                        alternative.as_ref().unwrap_or(&w)
                    } else {
                        &w
                    };
                    if prefix && mode == 1 {
                        x.truncate(3 * H);
                    }
                    for l in &weights.layers {
                        if prefix && mode == 1 {
                            l.prefix3(&mut x, &history, &rope)
                        } else if keys {
                            l.forward::<true>(
                                &mut x,
                                &history,
                                &rope,
                                [grouped_keys::<1>, attention_grouped][mode],
                            );
                        } else if prefix || panels || conv || (paired && mode == 1) {
                            l.forward::<true>(&mut x, &history, &rope, attention)
                        } else if paired {
                            l.forward::<false>(&mut x, &history, &rope, attention)
                        } else {
                            l.forward::<false>(
                                &mut x,
                                &history,
                                &rope,
                                [attention_per_head, attention_grouped][mode],
                            )
                        }
                    }
                    REFERENCE_CONV.set(false);
                    times[mode].push(start.elapsed().as_secs_f64() * 1000.);
                    if prefix {
                        // Also compare selector scores outside the layer timer.
                        let raw = x[..3 * H].to_vec();
                        for row in x.chunks_exact_mut(H) {
                            norm(row, &w.norm);
                        }
                        let hp = mm(&w.selector, &x);
                        x.truncate(3 * H);
                        x.extend_from_slice(&hp[..3 * 256]);
                        x.extend(raw);
                    }
                    let bits: Vec<_> = x.iter().map(|v| v.to_bits()).collect();
                    let expected = reference.get_or_insert_with(|| bits.clone());
                    assert_eq!(bits.len(), expected.len());
                    assert_eq!(bits.iter().zip(expected).position(|(a, b)| *a != *b), None);
                    assert!(x.iter().all(|v| v.is_finite()));
                }
            });
            let [before, after] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[5] + t[6]) / 2.
            });
            if prefix {
                println!(
                    "threads={} pos={pos} six_ms={before:.3} prefix_ms={after:.3}",
                    pool.current_num_threads()
                );
            } else if attention_panel {
                println!(
                    "threads={} pos={pos} mlp_ms={before:.3} mlp_attention_ms={after:.3}",
                    pool.current_num_threads()
                );
            } else if panels {
                println!(
                    "threads={} pos={pos} original_ms={before:.3} panel_ms={after:.3}",
                    pool.current_num_threads()
                );
            } else if conv {
                println!(
                    "threads={} pos={pos} original_ms={before:.3} fused_ms={after:.3}",
                    pool.current_num_threads()
                );
            } else if keys {
                println!(
                    "threads={} pos={pos} original_ms={before:.3} keys_ms={after:.3}",
                    pool.current_num_threads()
                );
            } else if paired {
                println!(
                    "threads={} pos={pos} original_ms={before:.3} paired_ms={after:.3}",
                    pool.current_num_threads()
                );
            } else {
                println!(
                    "threads={} pos={pos} scalar_ms={before:.3} grouped_ms={after:.3}",
                    pool.current_num_threads()
                );
            }
        }
    }

    #[test]
    fn silu_blocks_match_token_major_quantization() {
        let values = |seed: usize| {
            (0..6144)
                .map(|row| {
                    std::array::from_fn(|t| ((row * seed + t * 31) % 509) as f32 / 25. - 10.)
                })
                .collect::<Vec<[f32; B]>>()
        };
        let up = values(13);
        let gate = values(83);
        let packed = Layer::silu_blocks(&up, &gate);
        assert_eq!(packed.len(), B * 192);
        for t in 0..B {
            let mut row: Vec<_> = up.iter().map(|v| v[t]).collect();
            for (u, g) in row.iter_mut().zip(gate.iter().map(|v| v[t])) {
                *u *= g / (1. + (-g).exp());
            }
            for (block, input) in packed[t * 192..].iter().zip(row.as_chunks::<32>().0) {
                let expected = quant(input);
                assert_eq!(block.scale, expected.scale);
                assert_eq!(block.values, expected.values);
            }
        }
    }

    #[test]
    fn grouped_matches_scalar_attention() {
        let val = |i: usize| ((i * 19 % 127) as f32 - 63.) / 31.;
        let q: Vec<_> = (0..H * B).map(val).collect();
        let pairs: Vec<Pair> = (0..W + KV_SLACK + B)
            .map(|i| {
                (
                    std::array::from_fn(|j| val(i * KV + j)),
                    std::array::from_fn(|j| val(i + j * 13)),
                )
            })
            .collect();
        let block = &pairs[W + KV_SLACK..];
        for n in [
            0,
            17,
            127,
            128,
            129,
            130,
            131,
            W - 3,
            W - 1,
            W,
            W + KV_SLACK,
        ] {
            let history = &pairs[..n];
            let a = attention_per_head(&q, history, block);
            assert_eq!(a, attention_grouped(&q, history, block));
            assert_eq!(a, grouped_keys::<1>(&q, history, block));
            assert_eq!(a, attention(&q, history, block));
            assert_eq!(a[..3 * H], attention(&q[..3 * H], history, &block[..3]));
        }
    }
    #[test]
    fn only_consecutive_weak_batches_pause() {
        let mut state = State::default();
        assert_eq!(
            [1, 6, 2, 1, 2, 3].map(|n| state.backoff(n)),
            [0, 0, 0, 24, 0, 0]
        );
        assert_eq!(state.pauses, 1);
    }
    #[test]
    fn history_compaction_preserves_visible_positions() {
        let mut cache = Vec::new();
        let mut end = 0;
        for step in 0..850 {
            let count = 1 + step % B;
            let block: Vec<Pair> = (end..end + count)
                .map(|i| ([i as f32; KV], [-(i as f32); KV]))
                .collect();
            append_history(&mut cache, &block);
            end += count;
            assert!(cache.len() <= W + KV_SLACK);
            let visible = &cache[cache.len().saturating_sub(W)..];
            assert_eq!(visible.len(), end.min(W));
            for (i, (key, value)) in (end - visible.len()..end).zip(visible) {
                assert_eq!((key[0], value[0]), (i as f32, -(i as f32)));
            }
        }
    }

    #[test]
    #[ignore = "synthetic history update benchmark"]
    fn profile_dflash_history() {
        let block = vec![([1.; KV], [2.; KV]); B];
        let mut times = [Vec::new(), Vec::new()];
        for mode in [0, 1, 1, 0].into_iter().cycle().take(24) {
            let mut layers = [(); 5].map(|_| {
                let mut cache = Vec::with_capacity(W + KV_SLACK);
                cache.resize(W, ([0.; KV], [0.; KV]));
                cache
            });
            let start = Instant::now();
            for _ in 0..172 {
                for cache in &mut layers {
                    if mode == 0 {
                        cache.extend_from_slice(&block);
                        cache.drain(..B);
                    } else {
                        append_history(cache, &block);
                    }
                }
                std::hint::black_box(&layers);
            }
            times[mode].push(start.elapsed().as_secs_f64() * 1e6 / 172.);
        }
        let [old, new] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            (t[5] + t[6]) / 2.
        });
        eprintln!("history old_us={old:.3} new_us={new:.3}");
    }

    #[test]
    fn capture_preserves_all_layers_across_chunks() {
        let mut state = State::new(W + 2);
        for layer in 0..5 {
            let rows: Vec<_> = (0..13)
                .map(|t| Branch {
                    input: [(100 * layer + t) as f32; H],
                    inject: [0.; 4],
                })
                .collect();
            for (i, chunk) in rows.chunks(B).enumerate() {
                state.capture(20 + 4 * layer, chunk, i * B);
            }
        }
        assert_eq!(state.base, 3);
        assert_eq!(state.committed(12), 9);
        for t in 3..12 {
            for layer in 0..5 {
                let offset = (t - 3) * T + layer * H;
                assert!(state.pending[offset..offset + H]
                    .iter()
                    .all(|&v| v == (100 * layer + t) as f32));
            }
        }
    }
    #[test]
    fn wide_lookup_rejection_keeps_the_learned_window() {
        let pos = W + 255;
        let mut state = State::new(0);
        state.pending = vec![0.; (pos + 36) * T];
        let oldest = pos + 1 - (W - 1);
        state.pending[oldest * T] = 7.;
        state.begin_pass(pos);
        let rows: Vec<_> = (0..B)
            .map(|_| Branch {
                input: [3.; H],
                inject: [0.; 4],
            })
            .collect();
        for l in [20, 24, 28, 32, 36] {
            for offset in (0..36).step_by(B) {
                state.capture(l, &rows, pos + offset);
            }
        }
        assert_eq!(state.base, 0);
        // First guess rejected. The anchor alone enters the learned context.
        assert_eq!(state.committed(pos + 1), W - 1);
        assert_eq!(state.base, oldest);
        assert_eq!(state.pending[0], 7.);
        assert!(state.pending[(W - 2) * T..(W - 1) * T]
            .iter()
            .all(|&v| v == 3.));
        assert!(state.pending[(W - 1) * T..].iter().all(|&v| v == 0.));
    }
    #[test]
    fn rate_warmup_excludes_only_invisible_prompt_positions() {
        let prompt = 4127;
        let mut state = State::new(prompt + 3);
        let base = prompt + 3 - (W - 1);
        let rows: Vec<_> = (0..B)
            .map(|i| Branch {
                input: [i as f32; H],
                inject: [0.; 4],
            })
            .collect();
        for layer in [20, 24, 28, 32, 36] {
            state.capture(layer, &rows, base - 3);
        }
        assert_eq!(state.base, base);
        assert_eq!(state.pending.len(), 3 * T);
        for (i, row) in state.pending.chunks_exact(T).enumerate() {
            assert!(row.iter().all(|&v| v == (i + 3) as f32));
        }
    }
    #[test]
    fn long_prompt_storage_is_released_after_projection() {
        for prompt in [956, 4127] {
            let mut state = State::new(prompt);
            let pos = prompt + 3;
            let cap = state.pending.capacity();
            state.pending.resize((pos - state.base) * T, 1.);
            assert_eq!(state.committed(pos), pos.min(W - 1));
            assert_eq!(state.pending.capacity(), cap);
            state.finish_context(pos);
            assert_eq!(state.pending.capacity(), 0);
            let row = Branch {
                input: [2.; H],
                inject: [0.; 4],
            };
            state.capture(20, &[row], pos);
            assert_eq!(state.committed(pos + 1), 1);
            assert_eq!(state.pending[0], 2.);
            state.finish_context(pos + 1);
            assert!(state.pending.capacity() >= B * T);
        }
    }
    #[test]
    #[ignore = "synthetic DFlash2 capture storage profile"]
    fn profile_capture_storage() {
        let prompt: usize = std::env::var("PROFILE_PROMPT").unwrap().parse().unwrap();
        let old = std::env::var_os("PROFILE_RETAIN").is_some();
        let guard = std::env::var_os("PROFILE_GUARD").is_some();
        let rows: Vec<_> = (0..B)
            .map(|_| Branch {
                input: [2.; H],
                inject: [0.; 4],
            })
            .collect();
        let mut times = vec![];
        for _ in 0..7 {
            let now = Instant::now();
            let mut state = if old {
                State {
                    base: prompt.saturating_sub(W - 1),
                    ..Default::default()
                }
            } else {
                State::new(prompt + if guard { 3 } else { 0 })
            };
            for l in [20, 24, 28, 32, 36] {
                for pos in (0..prompt + 3).step_by(B) {
                    state.capture(l, &rows[..B.min(prompt + 3 - pos)], pos);
                }
            }
            state.committed(prompt + 3);
            let cap = state.pending.capacity();
            assert_eq!(std::hint::black_box(&state.pending)[0], 2.);
            if old {
                state.pending.clear();
            } else {
                state.finish_context(prompt + 3);
            }
            times.push(now.elapsed().as_secs_f64() * 1000.);
            if times.len() == 7 {
                times.sort_by(f64::total_cmp);
                println!(
                    "prompt={prompt} retain={old} guard={guard} capacity={} after={} median_ms={:.2}",
                    cap * 4,
                    state.pending.capacity() * 4,
                    times[3]
                );
            }
        }
    }
    #[test]
    fn rejected_tail_is_not_context() {
        for (keep, live) in (1..=B).flat_map(|n| [(n, false), (n, true)]) {
            let mut state = State::new(W + 8);
            state.live_context = live;
            state.pending = vec![1.; B * T];
            state.pending[keep * T..].fill(99.);
            assert_eq!(state.committed(state.base + keep), keep);
            let width = if live && keep <= 3 { keep } else { B };
            assert_eq!(state.pending.len(), width * T);
            assert!(state.pending[..keep * T].iter().all(|x| *x == 1.));
            assert!(state.pending[keep * T..].iter().all(|x| *x == 0.));
        }
    }
    #[test]
    fn safetensors_layout_accepts_metadata_but_rejects_aliases_and_gaps() {
        for (lo, valid) in [(2, false), (4, true), (6, false)] {
            let h = serde_json::json!({
                "__metadata__": {"format": "pt"},
                "second": {"data_offsets": [lo, 8]},
                "first": {"data_offsets": [0, 4]},
            }).to_string();
            let mut data = (h.len() as u64).to_le_bytes().to_vec();
            data.extend(h.as_bytes());
            data.extend([0; 8]);
            let len = data.len() as u64;
            let r = Reader::new(io::Cursor::new(data)).unwrap();
            assert_eq!(r.validate_layout(len, 2, 8).is_ok(), valid);
            assert!(r.validate_layout(len - 1, 2, 8).is_err());
            assert!(r.validate_layout(len + 1, 2, 8).is_err());
            assert!(r.validate_layout(len, 1, 8).is_err());
        }
    }
    #[test]
    fn safetensors_bounds_and_shape() {
        let h = br#"{"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut data = (h.len() as u64).to_le_bytes().to_vec();
        data.extend(h);
        data.extend([128, 63, 0, 192]);
        let r = Reader::new(io::Cursor::new(&data)).unwrap();
        assert_eq!(r.vec("x", &[2]).unwrap(), [1., -2.]);
        assert!(r.raw("x", &[1, 2]).is_err());
        assert!(r.raw("y", &[2]).is_err());
        data.pop();
        assert!(Reader::new(io::Cursor::new(&data))
            .unwrap()
            .raw("x", &[2])
            .is_err());
        assert!(Reader::new(io::Cursor::new([255; 8])).is_err());
    }
    #[test]
    fn causal_grouped_conv() {
        let mut c = Conv {
            base: vec![0.; 4 * H],
            proj: Matrix {
                blocks: Default::default(),
                rows: 0,
                width: 0,
            },
            norm: vec![],
        };
        c.base[H..2 * H].fill(2.);
        c.base[2 * H..3 * H].fill(-1.);
        let mut x = vec![1.; B * H];
        x[..H].fill(3.);
        let mut p = vec![0.; 512 * B];
        p[512 + 1] = 4.;
        let mut y = x.clone();
        c.convolve::<false>(&mut y, &[], &p);
        assert_eq!(
            (y[0], y[H + 15], y[H + 16], y[H + 31], y[H + 32]),
            (0., 6., 10., 10., 6.)
        );
        c.add(&mut y, &x, &p);
        assert_eq!(y[0], -3.);
    }
    fn conv_case(rounds: usize) {
        let values = |n, seed| {
            (0..n)
                .map(|i: usize| ((i * seed % 503usize) as f32 - 251.) / 101.)
                .collect::<Vec<_>>()
        };
        let c = Conv {
            base: values(4 * H, 73usize),
            proj: Matrix {
                blocks: Default::default(),
                rows: 0,
                width: 0,
            },
            norm: vec![],
        };
        let mut x = values(B * H, 97usize);
        x[0] = -0.;
        let p = values(B * 512, 83usize);
        let r = values(B * H, 59usize);
        let mut times = [vec![], vec![]];
        for step in 0..rounds {
            let mut reference = None;
            for mode in [step % 2, 1 - step % 2] {
                let mut y = x.clone();
                let mut z = r.clone();
                let start = Instant::now();
                if mode == 0 {
                    y = c.apply(&y, &p, 0);
                    for (a, b) in z.iter_mut().zip(c.apply(&y, &p, 1)) {
                        *a += b;
                    }
                } else {
                    c.convolve::<false>(&mut y, &[], &p);
                    c.add(&mut z, &y, &p);
                }
                times[mode].push(start.elapsed().as_nanos());
                if step == 0 {
                    let mut short = x[..3 * H].to_vec();
                    let mut added = r[..3 * H].to_vec();
                    c.convolve::<false>(&mut short, &[], &p[..3 * 512]);
                    c.add(&mut added, &short, &p[..3 * 512]);
                    assert_eq!(short, y[..3 * H]);
                    assert_eq!(added, z[..3 * H]);
                }
                let bits: Vec<_> = y.iter().chain(&z).map(|a| a.to_bits()).collect();
                assert_eq!(&bits, reference.get_or_insert_with(|| bits.clone()));
            }
        }
        if rounds > 1 {
            let [before, after] = times.map(|mut v| {
                v.sort_unstable();
                v[rounds / 2]
            });
            println!("conv rounds={rounds} original_ns={before} fused_ns={after}");
        }
    }
    #[test]
    fn in_place_conv_bits() {
        conv_case(2);
    }
    #[test]
    #[ignore = "time DFlash2 convolution pair"]
    fn profile_dflash_conv() {
        conv_case(1000);
    }

    #[test]
    fn shared_rotations_match_per_head_bits() {
        fn reference(x: &mut [f32], w: &[f32], pos: usize) {
            for head in x.chunks_exact_mut(128) {
                norm(head, w);
                for j in 0..64 {
                    let (sn, cs) = (pos as f64 * 1e7f64.powf(-(j as f64) / 64.)).sin_cos();
                    let (a, b) = (head[j], head[j + 64]);
                    head[j] = a * cs as f32 - b * sn as f32;
                    head[j + 64] = b * cs as f32 + a * sn as f32;
                }
            }
        }

        let weights: [f32; 128] = std::array::from_fn(|i| (i as f32 - 71.) / 63.);
        for pos in [0, 956, 2047, 4127, 131072] {
            for (i, r) in rotations(pos).iter().enumerate() {
                let mut x: [f32; H] = std::array::from_fn(|j| ((j * 17 % 93) as f32 - 46.) / 30.);
                let mut y = x;
                reference(&mut x, &weights, pos + i);
                rotate(&mut y, &weights, r);
                assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
            }
        }
    }
    #[test]
    fn neox_pairs_split_at_64() {
        let mut x = [0.; 256];
        x[0] = 1.;
        x[128] = 1.;
        rotate(&mut x, &[1.; 128], &rotations(1)[0]);
        assert!((x[64] / x[0] - 1f32.tan()).abs() < 1e-5);
        assert_eq!(x[..128], x[128..]);
    }
}
