//! Text-only Qwen4 GQA with four-token pool selection. Positions are consecutive.
use super::{
    gguf::{Index, Matrix},
    linear::{multiply, multiply_quantized_into, quantize_input, Attention},
};
use std::io::{self, Read, Seek};

const POOLS: usize = 512;

// A partial four-token pool is always visible. Bound the entire batch because
// caches may be cloned from a shorter sequence when sharing a prefix.
#[cfg(feature = "runtime")]
pub(super) fn dense_only(ids: &[Vec<u64>], count: usize) -> bool {
    ids.iter()
        .all(|row| row.len().saturating_add(count.saturating_sub(1)) / 4 <= POOLS)
}
pub struct Layer {
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    panels: (super::panel::Projection<64>, super::panel::Projection<128>),
    qkv: Matrix,
    // If present, qkv contains only Q. K and V live in separate GGUF ranges.
    separate_kv: Option<[Matrix; 2]>,
    fused_qkv: bool,
    out: Matrix,
    qnorm: Vec<f32>,
    knorm: Vec<f32>,
    iq: Vec<f32>,
    ik: Vec<f32>,
    iqnorm: Vec<f32>,
    iknorm: Vec<f32>,
}

#[derive(Default)]
struct Prefix {
    parent: Option<std::sync::Arc<Prefix>>,
    start: usize,
    keys: Vec<[f32; 512]>,
    values: Vec<[f32; 512]>,
}
impl Prefix {
    fn len(&self) -> usize {
        self.start + self.keys.len()
    }

    // Each fork adds a nonempty span and consumes a new lane (at most five).
    #[inline]
    fn segment(&self, i: usize) -> &Self {
        let mut node = self;
        while i < node.start {
            node = node.parent.as_deref().unwrap();
        }
        node
    }
    #[inline]
    fn key(&self, i: usize) -> &[f32; 512] {
        let node = self.segment(i);
        &node.keys[i - node.start]
    }
    #[inline]
    fn value(&self, i: usize) -> &[f32; 512] {
        let node = self.segment(i);
        &node.values[i - node.start]
    }
}

#[derive(Default, Clone)]
pub struct Cache {
    prefix: std::sync::Arc<Prefix>,
    untiled: bool,
    pub(super) dense: bool,
    pub(super) share_keys: bool,
    pub(super) four_keys: bool,
    pub(super) index_four: bool,
    pub(super) share_values: bool,
    #[cfg(feature = "runtime")]
    pub(super) serial: bool,
    #[cfg(feature = "runtime")]
    pub(super) parallel_rows: bool,
    #[cfg(feature = "runtime")]
    pub(super) causal_rows: bool,
    #[cfg(feature = "runtime")]
    pub(super) batch_heads: bool,
    keys: Vec<[f32; 512]>,
    values: Vec<[f32; 512]>,
    pooled: Vec<[f32; 128]>,
    pending: Vec<[f32; 128]>,
    #[cfg(feature = "runtime")]
    pub(super) draft_keys: Option<Vec<[f32; 128]>>,
}

// Complete pools and KV rows are append-only. A draft can consume the unfinished pool.
#[cfg(feature = "runtime")]
impl Cache {
    // The prefix lives in its own allocation. A cloned branch may already
    // contain private rows. reserve_exact takes an additional row count.
    pub(super) fn reserve_to(&mut self, end: usize) {
        let extra = end.saturating_sub(self.prefix.len() + self.keys.len());
        self.keys.reserve_exact(extra);
        self.values.reserve_exact(extra);
        if !self.dense {
            self.pooled
                .reserve_exact((end / 4).saturating_sub(self.pooled.len()));
        }
    }

    // Move the common KV rows once. Each branch owns its pooling state and tail.
    pub(super) fn freeze_prefix(&mut self) {
        let start = self.prefix.len();
        assert!(!self.keys.is_empty());
        self.prefix = std::sync::Arc::new(Prefix {
            start,
            parent: (start != 0).then(|| self.prefix.clone()),
            keys: std::mem::take(&mut self.keys),
            values: std::mem::take(&mut self.values),
        });
    }
    pub(super) fn checkpoint(&self) -> Vec<[f32; 128]> {
        self.pending.clone()
    }
    pub(super) fn commit(&mut self, start: usize, keep: usize, mut pending: Vec<[f32; 128]>) {
        if self.dense {
            self.rewind(start + keep, pending);
            return;
        }
        let keys = self.draft_keys.take().unwrap();
        assert!(matches!(keys.len(), 2..=6 | 12 | 18 | 24 | 30 | 36 | 72));
        if keep == keys.len() {
            return;
        }
        pending.extend_from_slice(&keys[..keep]);
        let end = start + keep;
        let tail = pending.len() - end % 4;
        self.rewind(end, pending.split_off(tail));
    }
    pub(super) fn rewind(&mut self, pos: usize, pending: Vec<[f32; 128]>) {
        assert_eq!(pending.len(), if self.dense { 0 } else { pos % 4 });
        let tail = pos.checked_sub(self.prefix.len()).unwrap();
        self.keys.truncate(tail);
        self.values.truncate(tail);
        self.pooled.truncate(pos / 4);
        self.pending = pending;
    }
}

// Accumulate independent SIMD lanes, then reduce once.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % 8, 0);
    let mut s = [0f32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for j in 0..8 {
            s[j] += x[j] * y[j]
        }
    }
    s.iter().sum()
}
// For a single query head, interleave four independent dot products. Each
// result retains dot's eight lanes and reduction order, including sparse KV.
#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
#[inline(always)]
fn dot_four<const D: usize>(q: &[f32; D], keys: [&[f32; D]; 4]) -> [f32; 4] {
    assert_eq!(D % 8, 0);
    use std::arch::x86_64::*;
    // AVX is enabled for this build. All inputs have D/8 full unaligned
    // vectors. Keep multiply and add separate to preserve dot's rounding.
    unsafe {
        let mut sums = [_mm256_setzero_ps(); 4];
        for i in (0..D).step_by(8) {
            let x = _mm256_loadu_ps(q.as_ptr().add(i));
            for k in 0..4 {
                let y = _mm256_loadu_ps(keys[k].as_ptr().add(i));
                sums[k] = _mm256_add_ps(sums[k], _mm256_mul_ps(x, y));
            }
        }
        sums.map(|v| {
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), v);
            lanes.iter().sum::<f32>()
        })
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
#[inline]
fn dot_four<const D: usize>(q: &[f32; D], keys: [&[f32; D]; 4]) -> [f32; 4] {
    assert_eq!(D % 8, 0);
    let mut sums = [[0f32; 8]; 4];
    for i in (0..D).step_by(8) {
        for k in 0..4 {
            for j in 0..8 {
                sums[k][j] += q[i + j] * keys[k][i + j];
            }
        }
    }
    sums.map(|row| row.iter().sum::<f32>())
}

#[inline]
fn score_four(q: &[f32; 256], keys: [&[f32; 256]; 4]) -> [f32; 4] {
    dot_four(q, keys).map(|v| v / 16.)
}

// Accumulate in the same eight lanes as dot, loading each key chunk once.
fn score_group<const H: usize>(heads: &[f32], key: &[f32; 256], scores: &mut [f32], stride: usize) {
    let heads: &[[f32; 512]; H] = heads.as_chunks::<512>().0.try_into().unwrap();
    let mut acc = [[0f32; 8]; H];
    for k in 0..32 {
        for h in 0..H {
            for lane in 0..8 {
                acc[h][lane] += heads[h][8 * k + lane] * key[8 * k + lane];
            }
        }
    }
    for h in 0..H {
        scores[h * stride] = acc[h].iter().sum::<f32>() / 16.;
    }
}
// Keep one strip of H output heads in registers for a tile of KV rows.
// Iterate the rows in the original order, including across a frozen prefix.
fn value_group<const H: usize, const D: usize>(
    output: &mut [f32],
    values: &[&[f32; 256]],
    scores: &[f32],
    stride: usize,
) {
    let dst: &mut [[f32; 256]; H] = output.as_chunks_mut::<256>().0.try_into().unwrap();
    for start in (0..256).step_by(D) {
        let mut acc = [[0f32; D]; H];
        for h in 0..H {
            acc[h].copy_from_slice(&dst[h][start..start + D]);
        }
        for (r, row) in values.iter().enumerate() {
            let x = &row[start..start + D];
            for h in 0..H {
                let w = scores[h * stride + r];
                for j in 0..D {
                    acc[h][j] += x[j] * w;
                }
            }
        }
        for h in 0..H {
            dst[h][start..start + D].copy_from_slice(&acc[h]);
        }
    }
}

fn project<const D: usize>(parallel: bool, four: bool, w: &[f32], x: &[f32; 2048]) -> [f32; D] {
    assert_eq!(w.len(), D * 2048);
    if four {
        let mut output = [0.; D];
        assert_eq!(D % 4, 0);
        let rows = w.as_chunks::<2048>().0.as_chunks::<4>().0;
        let compute = |(y, weights): (&mut [f32; 4], &[[f32; 2048]; 4])| {
            *y = dot_four(x, weights.each_ref());
        };
        let groups = output.as_chunks_mut::<4>().0;
        #[cfg(feature = "runtime")]
        if parallel {
            use rayon::prelude::*;
            groups
                .par_iter_mut()
                .zip(rows)
                .with_min_len(8)
                .for_each(compute);
            return output;
        }
        groups.iter_mut().zip(rows).for_each(compute);
        return output;
    }
    #[cfg(feature = "runtime")]
    if parallel {
        use rayon::prelude::*;
        let mut output = [0.; D];
        output
            .par_iter_mut()
            .with_min_len(32)
            .enumerate()
            .for_each(|(i, y)| *y = dot(&w[i * 2048..][..2048], x));
        return output;
    }
    #[cfg(not(feature = "runtime"))]
    let _ = parallel;
    std::array::from_fn(|i| dot(&w[i * 2048..][..2048], x))
}
struct Rotation {
    sin: [f32; 32],
    cos: [f32; 32],
}

// Text uses one position across all mRoPE sections and query/key heads.
fn rotation(pos: usize) -> Rotation {
    let mut r = Rotation {
        sin: [0.; 32],
        cos: [0.; 32],
    };
    let mut theta = pos as f32;
    let step = 10_000_000f32.powf(-2. / 64.);
    for i in 0..32 {
        (r.sin[i], r.cos[i]) = theta.sin_cos();
        theta *= step;
    }
    r
}

// Match the input precision of CPU Flash Attention for diagnostic replays.
// Storage and accumulation remain f32.
static FLASH_INPUTS: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("QROX_QSA_FLASH_INPUTS").as_deref() == Ok("1"));

// Keep the query in FP32 independently of the FP16 KV cache. In particular,
// all heads sharing a key must see the same query precision across tile widths.
static F32_QUERY: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("QROX_QSA_F32_QUERY").as_deref() == Ok("1"));

fn round_flash_inputs(row: &mut [f32]) {
    let (chunks, tail) = row.as_chunks_mut::<8>();
    assert!(tail.is_empty());
    for chunk in chunks {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let p = chunk.as_mut_ptr();
            let mut lo = vld1q_f32(p);
            let mut hi = vld1q_f32(p.add(4));
            core::arch::asm!(
                "fcvtn {tmp:v}.4h, {lo:v}.4s",
                "fcvtn2 {tmp:v}.8h, {hi:v}.4s",
                "fcvtl {lo:v}.4s, {tmp:v}.4h",
                "fcvtl2 {hi:v}.4s, {tmp:v}.8h",
                lo = inout(vreg) lo, hi = inout(vreg) hi, tmp = out(vreg) _,
                options(pure, nomem, nostack)
            );
            vst1q_f32(p, lo);
            vst1q_f32(p.add(4), hi);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
        unsafe {
            use core::arch::x86_64::*;
            let p = chunk.as_mut_ptr();
            let h = _mm256_cvtps_ph::<0>(_mm256_loadu_ps(p));
            _mm256_storeu_ps(p, _mm256_cvtph_ps(h));
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "f16c")
        )))]
        for v in chunk {
            let h = super::shared::scale_bits(v.abs());
            *v = qrox::q8::half(h.to_le_bytes()).copysign(*v);
        }
    }
}

#[test]
fn flash_inputs_match_binary16() {
    // Every finite half, plus both signs of the midpoint to the next half.
    for base in (0..0x7c00u16).step_by(8) {
        let row =
            std::array::from_fn::<_, 8, _>(|i| qrox::q8::half((base + i as u16).to_le_bytes()));
        let next = std::array::from_fn::<_, 8, _>(|i| {
            if base + i as u16 == 0x7bff {
                65536.
            } else {
                qrox::q8::half((base + i as u16 + 1).to_le_bytes())
            }
        });
        for sign in [1., -1.] {
            let mut actual = row.map(|v| v * sign);
            round_flash_inputs(&mut actual);
            assert_eq!(actual.map(f32::to_bits), row.map(|v| (sign * v).to_bits()));
            for i in 0..8 {
                actual[i] = sign * (row[i] + next[i]) * 0.5;
            }
            let expected = actual.map(|v| {
                qrox::q8::half(super::shared::scale_bits(v.abs()).to_le_bytes()).copysign(v)
            });
            round_flash_inputs(&mut actual);
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

fn norm_rope(head: &mut [f32], scale: &[f32], r: &Rotation) {
    assert_eq!(head.len(), scale.len());
    let mean = head.iter().map(|v| (*v * *v) as f64).sum::<f64>() / head.len() as f64;
    let inv = (mean as f32 + 1e-6).sqrt().recip();
    for (v, g) in head.iter_mut().zip(scale) {
        *v = *v * inv * g
    }
    for i in 0..32 {
        let (s, c) = (r.sin[i], r.cos[i]);
        let (a, b) = (head[i], head[i + 32]);
        head[i] = a * c - b * s;
        head[i + 32] = a * s + b * c;
    }
}

fn selected(pooled: &[[f32; 128]], query: &[f32; 512], tokens: usize) -> Vec<usize> {
    assert_eq!(pooled.len(), tokens / 4);
    if pooled.len() <= POOLS {
        return (0..tokens).collect();
    }
    let mut scores: Vec<_> = pooled
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let score = query
                .chunks_exact(128)
                .map(|q| dot(q, k).max(0.))
                .sum::<f32>();
            (score, i)
        })
        .collect();
    scores.select_nth_unstable_by(POOLS, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    // Restore chronological order without sorting the 512 winners.
    let mut mask = vec![0u64; pooled.len().div_ceil(64)];
    for &(_, i) in &scores[..POOLS] {
        mask[i / 64] |= 1 << (i % 64);
    }
    let mut rows = Vec::with_capacity(4 * POOLS + tokens % 4);
    for (word, mut bits) in mask.into_iter().enumerate() {
        while bits != 0 {
            let i = (word * 64 + bits.trailing_zeros() as usize) * 4;
            rows.extend_from_slice(&[i, i + 1, i + 2, i + 3]);
            bits &= bits - 1;
        }
    }
    rows.extend(pooled.len() * 4..tokens);
    rows
}
impl Layer {
    fn join_qkv(&mut self) {
        if let Some([k, v]) = self.separate_kv.take() {
            self.qkv.rows += k.rows + v.rows;
            let blocks = self.qkv.blocks.make_mut();
            blocks.reserve_exact(k.blocks.len() + v.blocks.len());
            blocks.extend_from_slice(&k.blocks);
            blocks.extend_from_slice(&v.blocks);
        }
    }

    #[cfg(feature = "runtime")]
    pub(super) fn set_fused_qkv(&mut self, enabled: bool) {
        if enabled {
            self.join_qkv();
        }
        self.fused_qkv = enabled;
    }

    fn append(
        &self,
        cache: &mut Cache,
        x: &[f32; 2048],
        mut k: [f32; 512],
        v: [f32; 512],
    ) -> (usize, bool, Rotation) {
        let shared = cache.prefix.len();
        let pos = shared + cache.keys.len();
        #[cfg(feature = "runtime")]
        let parallel = !cache.serial && pos >= 128 && crate::parallel::active();
        #[cfg(not(feature = "runtime"))]
        let parallel = false;
        if cache.dense {
            assert!((pos + 1) / 4 <= POOLS);
        } else {
            let key = project(parallel, cache.index_four, &self.ik, x);
            #[cfg(feature = "runtime")]
            if let Some(keys) = &mut cache.draft_keys {
                keys.push(key);
            }
            cache.pending.push(key);
            if cache.pending.len() == 4 {
                let mut pool =
                    std::array::from_fn(|j| cache.pending.iter().map(|a| a[j]).sum::<f32>() * 0.25);
                norm_rope(&mut pool, &self.iknorm, &rotation(pos - 3));
                cache.pooled.push(pool);
                cache.pending.clear();
            }
        }
        let r = rotation(pos);
        for h in k.chunks_exact_mut(256) {
            norm_rope(h, &self.knorm, &r)
        }
        let mut v = v;
        if *FLASH_INPUTS {
            round_flash_inputs(&mut k);
            round_flash_inputs(&mut v);
        }
        cache.keys.push(k);
        cache.values.push(v);
        (pos, parallel, r)
    }
    #[cfg(all(
        feature = "runtime",
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    pub(super) fn configure_panels(&mut self, enabled: bool, release: bool) -> (usize, usize) {
        if enabled {
            self.join_qkv();
        }
        let mut packed = 0;
        let mut freed = 0;
        for (bytes, m) in [
            (
                self.panels.0.configure(enabled, &self.qkv.blocks),
                &mut self.qkv,
            ),
            (
                self.panels.1.configure(enabled, &self.out.blocks),
                &mut self.out,
            ),
        ] {
            packed += bytes;
            if release && enabled {
                freed += std::mem::size_of_val(&m.blocks[..]);
                m.blocks = Default::default();
            }
        }
        (packed, freed)
    }

    fn output<const N: usize>(&self, x: &[f32]) -> Vec<[f32; N]> {
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if self.panels.1.enabled {
            return self.panels.1.apply(x, 0);
        }
        multiply(&self.out, x)
    }
    // All three projections share the same normalized activation and Q8_0 layout.
    fn projections<const N: usize>(&self, xs: &[[f32; 2048]; N], kv_only: bool) -> Vec<[f32; N]> {
        let first = if kv_only { 8192 } else { 0 };
        #[cfg(all(
            feature = "runtime",
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if self.panels.0.enabled {
            return self.panels.0.apply(xs.as_flattened(), first);
        }
        let packed = quantize_input(xs.as_flattened());
        let x = packed.as_slice();
        if let Some([k, v]) = &self.separate_kv {
            let mut out = vec![[0.; N]; 9216 - first];
            let (q, kv) = out.split_at_mut(8192 - first);
            if !kv_only {
                multiply_quantized_into(&self.qkv.blocks, x, q);
            }
            multiply_quantized_into(&k.blocks, x, &mut kv[..512]);
            multiply_quantized_into(&v.blocks, x, &mut kv[512..]);
            return out;
        }
        let weights = &self.qkv.blocks[first * 64..];
        let mut out = vec![[0.; N]; self.qkv.rows - first];
        if self.fused_qkv {
            multiply_quantized_into(weights, x, &mut out);
        } else {
            for rows in [0..8192, 8192..8704, 8704..9216] {
                if rows.start >= first {
                    let range = rows.start - first..rows.end - first;
                    multiply_quantized_into(
                        &weights[range.start * 64..range.end * 64],
                        x,
                        &mut out[range],
                    );
                }
            }
        }
        out
    }
    #[cfg(feature = "runtime")]
    pub(super) fn cache_only<const N: usize>(&self, caches: &mut [Cache], xs: &[[f32; 2048]; N]) {
        assert!(caches.len() == 1 || caches.len() == N);
        let kv = self.projections(xs, true);
        let (k, v) = kv.split_at(512);
        let sequential = caches.len() == 1;
        for i in 0..N {
            self.append(
                &mut caches[if sequential { 0 } else { i }],
                &xs[i],
                std::array::from_fn(|j| k[j][i]),
                std::array::from_fn(|j| v[j][i]),
            );
        }
    }
    #[cfg(test)]
    fn attend(
        &self,
        cache: &mut Cache,
        x: &[f32; 2048],
        q: [f32; 8192],
        k: [f32; 512],
        v: [f32; 512],
    ) -> [f32; 4096] {
        self.attend_row(cache, x, q, k, v, 1)
    }
    fn attend_row(
        &self,
        cache: &mut Cache,
        x: &[f32; 2048],
        q: [f32; 8192],
        k: [f32; 512],
        v: [f32; 512],
        _concurrent: usize,
    ) -> [f32; 4096] {
        let state = self.append(cache, x, k, v);
        self.read_row(cache, x, q, state, _concurrent)
    }

    fn read_row(
        &self,
        cache: &Cache,
        x: &[f32; 2048],
        mut q: [f32; 8192],
        (pos, parallel, r): (usize, bool, Rotation),
        _concurrent: usize,
    ) -> [f32; 4096] {
        let shared = cache.prefix.len();
        // A later row of the same tile may already have completed a pool.
        // Only pools complete at this query position may enter selection.
        let pools = if cache.dense {
            &[][..]
        } else {
            &cache.pooled[..(pos + 1) / 4]
        };
        let mut iq = [0.; 512];
        if pools.len() > POOLS {
            iq = project(parallel, cache.index_four, &self.iq, x);
            for h in iq.chunks_exact_mut(128) {
                norm_rope(h, &self.iqnorm, &r)
            }
        }
        let rows = if cache.dense {
            (0..=pos).collect()
        } else {
            selected(pools, &iq, pos + 1)
        };
        let mut y = [0.; 4096];
        let n = rows.len();
        let tile_size = if cache.untiled { n } else { 32 };
        let compute = |first: usize, heads: &mut [f32], output: &mut [f32]| {
            let off = (first / 8) * 256;
            let mut scores = vec![0.; n * (heads.len() / 512)];
            for head in heads.chunks_exact_mut(512) {
                norm_rope(&mut head[..256], &self.qnorm, &r);
                if *FLASH_INPUTS && !*F32_QUERY {
                    round_flash_inputs(&mut head[..256]);
                }
            }
            // Reuse each KV tile across the assigned heads before moving on.
            if cache.share_keys && heads.len() >= 1024 {
                let width = (heads.len() / 512).min(4);
                for (group, queries) in heads.chunks_exact(width * 512).enumerate() {
                    for (t, &i) in rows.iter().enumerate() {
                        let key = if i < shared {
                            cache.prefix.key(i)
                        } else {
                            &cache.keys[i - shared]
                        };
                        let key = key[off..off + 256].try_into().unwrap();
                        let dst = &mut scores[group * width * n + t..];
                        if width == 4 {
                            score_group::<4>(queries, key, dst, n);
                        } else {
                            score_group::<2>(queries, key, dst, n);
                        }
                    }
                }
            } else {
                for (tile, ids) in rows.chunks(tile_size).enumerate() {
                    for (head, score) in heads.chunks_exact(512).zip(scores.chunks_exact_mut(n)) {
                        let key = |i: usize| -> &[f32; 256] {
                            let row = if i < shared {
                                cache.prefix.key(i)
                            } else {
                                &cache.keys[i - shared]
                            };
                            row[off..off + 256].try_into().unwrap()
                        };
                        let scores = &mut score[tile * tile_size..][..ids.len()];
                        let full = if cache.four_keys { ids.len() / 4 * 4 } else { 0 };
                        if full > 0 {
                            let q = head[..256].try_into().unwrap();
                            for (dst, group) in scores[..full].as_chunks_mut::<4>().0.iter_mut()
                                .zip(ids[..full].as_chunks::<4>().0)
                            {
                                *dst = score_four(q, group.map(key));
                            }
                        }
                        for (s, &i) in scores[full..].iter_mut().zip(&ids[full..]) {
                            *s = dot(&head[..256], key(i)) / 16.;
                        }
                    }
                }
            }
            for score in scores.chunks_exact_mut(n) {
                let max = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.;
                for s in &mut *score {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for s in score {
                    *s /= sum;
                }
            }

            if cache.share_values {
                let width = (output.len() / 256).min(4);
                for (tile, ids) in rows.chunks(32).enumerate() {
                    let mut values: [&[f32; 256]; 32] = [&[0.; 256]; 32];
                    for (slot, &i) in values.iter_mut().zip(ids) {
                        let row = if i < shared {
                            cache.prefix.value(i)
                        } else {
                            &cache.values[i - shared]
                        };
                        *slot = row[off..off + 256].try_into().unwrap();
                    }
                    for (group, dst) in output.chunks_exact_mut(width * 256).enumerate() {
                        let weights = &scores[group * width * n + tile * 32..];
                        if width == 4 {
                            value_group::<4, 16>(dst, &values[..ids.len()], weights, n);
                        } else if width == 2 {
                            value_group::<2, 16>(dst, &values[..ids.len()], weights, n);
                        } else {
                            value_group::<1, 64>(dst, &values[..ids.len()], weights, n);
                        }
                    }
                }
            } else {
                for (tile, ids) in rows.chunks(tile_size).enumerate() {
                    for (dst, score) in output.chunks_exact_mut(256).zip(scores.chunks_exact(n)) {
                        for (&i, &weight) in ids.iter().zip(&score[tile * tile_size..]) {
                            let row = if i < shared {
                                cache.prefix.value(i)
                            } else {
                                &cache.values[i - shared]
                            };
                            let value = &row[off..off + 256];
                            for j in 0..256 {
                                dst[j] += value[j] * weight;
                            }
                        }
                    }
                }
            }
            for (dst, head) in output.chunks_exact_mut(256).zip(heads.chunks_exact(512)) {
                for j in 0..256 {
                    dst[j] *= (1. + (-head[256 + j]).exp()).recip();
                }
            }
        };
        #[cfg(feature = "runtime")]
        if parallel {
            use rayon::prelude::*;
            // Never split a head's reduction, or span two KV groups.
            // Independent rows already provide parallel work. Budget threads
            // per row so a task can reuse KV across neighboring query heads.
            let workers = rayon::current_num_threads().div_ceil(_concurrent);
            let count = (16 / workers.next_power_of_two()).clamp(1, 8);
            q.par_chunks_mut(count * 512)
                .zip(y.par_chunks_mut(count * 256))
                .enumerate()
                .for_each(|(i, (heads, output))| compute(i * count, heads, output));
            return y;
        }
        for (i, (heads, output)) in q
            .chunks_exact_mut(4096)
            .zip(y.chunks_exact_mut(2048))
            .enumerate()
        {
            compute(i * 8, heads, output);
        }
        y
    }
    fn run<const N: usize>(&self, caches: &mut [Cache], xs: &[[f32; 2048]; N]) -> [[f32; 2048]; N] {
        assert!(caches.len() == 1 || caches.len() == N);
        self.run_slots(caches, xs, None)
    }
    fn run_slots<const N: usize>(
        &self,
        caches: &mut [Cache],
        xs: &[[f32; 2048]; N],
        slots: Option<&[usize]>,
    ) -> [[f32; 2048]; N] {
        let sequential = caches.len() == 1 && slots.is_none();
        let projections = self.projections(xs, false);
        let (q, kv) = projections.split_at(8192);
        let (k, v) = kv.split_at(512);
        let mut gated = vec![0.; N * 4096];
        // Append in causal order, then read the distinct visible prefixes
        // concurrently. No KV copies or per-query cache snapshots are needed.
        #[cfg(feature = "runtime")]
        if sequential
            && N >= 2
            && caches[0].causal_rows
            && !caches[0].serial
            && crate::parallel::active()
        {
            use rayon::prelude::*;
            let cache = &mut caches[0];
            let states: [_; N] = std::array::from_fn(|i| {
                self.append(
                    cache,
                    &xs[i],
                    std::array::from_fn(|j| k[j][i]),
                    std::array::from_fn(|j| v[j][i]),
                )
            });
            gated
                .par_chunks_exact_mut(4096)
                .zip(states.into_par_iter())
                .enumerate()
                .for_each(|(i, (dst, state))| {
                    dst.copy_from_slice(&self.read_row(
                        cache,
                        &xs[i],
                        std::array::from_fn(|j| q[j][i]),
                        state,
                        N,
                    ));
                });
            let y = self.output::<N>(&gated);
            return std::array::from_fn(|i| std::array::from_fn(|j| y[j][i]));
        }
        #[cfg(feature = "runtime")]
        let across =
            slots.is_none() && !sequential && caches[0].parallel_rows && crate::parallel::active();
        #[cfg(not(feature = "runtime"))]
        let across = false;
        #[cfg(feature = "runtime")]
        let concurrent = if across && caches[0].batch_heads {
            N
        } else {
            1
        };
        #[cfg(not(feature = "runtime"))]
        let concurrent = 1;
        let attend_row = |i: usize, cache: &mut Cache, dst: &mut [f32]| {
            dst.copy_from_slice(&self.attend_row(
                cache,
                &xs[i],
                std::array::from_fn(|j| q[j][i]),
                std::array::from_fn(|j| k[j][i]),
                std::array::from_fn(|j| v[j][i]),
                concurrent,
            ));
        };
        if across {
            #[cfg(feature = "runtime")]
            {
                use rayon::prelude::*;
                caches
                    .par_iter_mut()
                    .zip(gated.par_chunks_exact_mut(4096))
                    .enumerate()
                    .for_each(|(i, (cache, dst))| attend_row(i, cache, dst));
            }
        } else {
            for (i, dst) in gated
                .chunks_exact_mut(4096)
                .take(slots.map_or(N, |s| s.len()))
                .enumerate()
            {
                let slot = slots
                    .as_ref()
                    .map_or(if sequential { 0 } else { i }, |order| order[i]);
                attend_row(i, &mut caches[slot], dst);
            }
        }
        let y = self.output::<N>(&gated);
        std::array::from_fn(|i| std::array::from_fn(|j| y[j][i]))
    }
}

impl Attention for Layer {
    type Cache = Cache;
    fn load(idx: &Index, r: &mut (impl Read + Seek), layer: u32) -> io::Result<Self> {
        // Block 40 is the MTP layer. It has the same attention as the trunk.
        if layer != 40 && (layer > 40 || layer % 4 != 3) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        let mut matrix = |s, width, rows| -> io::Result<Matrix> {
            let m = idx.q8(r, &name(s))?;
            if (m.width, m.rows) != (width, rows) {
                return Err(io::ErrorKind::InvalidData.into());
            }
            Ok(m)
        };
        let qkv = matrix("attn_q", 2048, 8192)?;
        let k = matrix("attn_k", 2048, 512)?;
        let v = matrix("attn_v", 2048, 512)?;
        let out = matrix("attn_output", 4096, 2048)?;
        let mut norm = |s, len| -> io::Result<Vec<f32>> {
            let (_, data) = idx.load(r, &name(s), None, [len, 1, 1, 1])?;
            Ok(data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect())
        };
        let mut layer = Self {
            qkv,
            separate_kv: Some([k, v]),
            #[cfg(all(
                feature = "runtime",
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            panels: Default::default(),
            fused_qkv: false,
            out,
            qnorm: norm("attn_q_norm", 256)?,
            knorm: norm("attn_k_norm", 256)?,
            iqnorm: norm("indexer.q_norm", 128)?,
            iknorm: norm("indexer.k_norm", 128)?,
            iq: idx.bf16(r, &name("indexer.q_proj"), 512)?,
            ik: idx.bf16(r, &name("indexer.k_proj"), 128)?,
        };
        #[cfg(feature = "runtime")]
        if idx.map_q8 {
            return Ok(layer);
        }
        layer.join_qkv();
        Ok(layer)
    }
    fn step(&self, c: &mut Cache, x: &[f32; 2048]) -> [f32; 2048] {
        self.run(std::array::from_mut(c), std::array::from_ref(x))[0]
    }
    #[cfg(feature = "runtime")]
    fn verify_prefix(
        &self,
        c: &mut [Cache],
        x: &[[f32; 2048]; 6],
        live: usize,
    ) -> [[f32; 2048]; 6] {
        assert_eq!(c.len(), 1);
        // Packed panels support only one or six columns and may own the only copy.
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if self.panels.0.enabled || self.panels.1.enabled {
            return self.step6(c, x);
        }
        fn prefix<const N: usize>(
            layer: &Layer,
            c: &mut [Cache],
            x: &[[f32; 2048]; 6],
        ) -> [[f32; 2048]; 6] {
            let mut out = [[0.; 2048]; 6];
            out[..N].copy_from_slice(&layer.run::<N>(c, x.first_chunk().unwrap()));
            out
        }
        match live {
            2 => prefix::<2>(self, c, x),
            3 => prefix::<3>(self, c, x),
            4 => prefix::<4>(self, c, x),
            5 => prefix::<5>(self, c, x),
            _ => self.step6(c, x),
        }
    }
    fn step6(&self, c: &mut [Cache], x: &[[f32; 2048]; 6]) -> [[f32; 2048]; 6] {
        self.run(c, x)
    }
    #[cfg(feature = "runtime")]
    fn step_slots(
        &self,
        c: &mut [Cache],
        slots: &[usize],
        x: &[[f32; 2048]; 6],
    ) -> [[f32; 2048]; 6] {
        self.run_slots(c, x, Some(slots))
    }
}

pub fn long(r: &mut (impl Read + Seek), idx: &Index, layer: u32) -> io::Result<()> {
    let model = Layer::load(idx, r, layer)?;
    #[cfg(feature = "runtime")]
    if let Ok(raw) = std::env::var("QROX_THREADS") {
        let threads = raw
            .parse::<usize>()
            .ok()
            .filter(|t| (2..=256).contains(t))
            .ok_or(io::ErrorKind::InvalidInput)?;
        return rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(8 << 20)
            .build()
            .map_err(io::Error::other)?
            .install(|| compare(&model, layer, true));
    }
    compare(&model, layer, false)
}
fn compare(model: &Layer, layer: u32, parallel: bool) -> io::Result<()> {
    let keys = std::env::var("QROX_QSA_KEYS").as_deref() == Ok("1");
    let values = std::env::var("QROX_QSA_VALUES").as_deref() == Ok("1");
    let index_four = std::env::var("QROX_QSA_INDEX_FOUR").as_deref() == Ok("1");
    let (before, after) = if index_four {
        ("index_one", "index_four")
    } else if values {
        ("ordinary", "grouped")
    } else if keys {
        ("separate", "shared")
    } else if parallel {
        ("serial", "parallel")
    } else {
        ("untiled", "tiled")
    };
    let mut caches = [
        Cache {
            untiled: !parallel && !keys && !values && !index_four,
            #[cfg(feature = "runtime")]
            serial: !keys && !values && !index_four,
            ..Default::default()
        },
        Cache {
            index_four,
            share_keys: keys && !index_four,
            share_values: values && !index_four,
            ..Default::default()
        },
    ];
    let mut times: [Vec<_>; 2] = Default::default();
    for t in 0..4127 {
        let x = super::gdn::sample(t);
        let mut out = [[0.; 2048]; 2];
        for i in [t % 2, 1 - t % 2] {
            let start = std::time::Instant::now();
            out[i] = model.step(&mut caches[i], &x);
            times[i].push(start.elapsed());
        }
        assert!(
            out[0] == out[1] && out[0].iter().all(|v| v.is_finite()),
            "QSA mismatch at {t}"
        );
        let c = &caches[1];
        assert_eq!(c.pooled.len(), (t + 1) / 4);
        assert_eq!(c.pending.len(), (t + 1) % 4);
        if matches!(t + 1, 956 | 2051 | 2072 | 4127) {
            let [base, tiled] = times.each_mut().map(|v| {
                let batch = &mut v[t - 20..=t];
                batch.sort_unstable();
                batch[10].as_secs_f64() * 1e6
            });
            println!(
                "layer={layer} tokens={} pools={} kept={} {before}_us={base:.2} {after}_us={tiled:.2} speedup={:.3}",
                t + 1, c.pooled.len(), c.pooled.len().min(POOLS) * 4 + c.pending.len(),base/tiled
            );
        }
    }
    Ok(())
}

#[test]
fn selection_boundary_and_tail() {
    let mut pools = vec![[0.; 128]; POOLS + 1];
    let q = [1.; 512];
    for (i, k) in pools.iter_mut().enumerate() {
        k[0] = i as f32
    }
    assert_eq!(
        selected(&pools[..POOLS], &q, 2051),
        (0..2051).collect::<Vec<_>>()
    );
    assert_eq!(selected(&pools, &q, 2052), (4..2052).collect::<Vec<_>>());
    assert_eq!(selected(&pools, &q, 2055), (4..2055).collect::<Vec<_>>());
    pools[0][0] = 999.;
    let ids = selected(&pools, &q, 2055);
    assert_eq!(&ids[..5], &[0, 1, 2, 3, 8]);
    assert_eq!(ids.len(), 2051);
}

#[cfg(test)]
fn test_layer() -> Layer {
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
        panels: Default::default(),
        qkv: empty(),
        separate_kv: None,
        fused_qkv: false,
        out: empty(),
        qnorm: vec![1.; 256],
        knorm: vec![1.; 256],
        iq: vec![],
        ik: vec![0.; 128 * 2048],
        iqnorm: vec![1.; 128],
        iknorm: vec![1.; 128],
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn parallel_heads_match_both_kv_groups_with_partial_tile() {
    let layer = test_layer();
    let run = |share_keys, share_values, concurrent| {
        let mut cache = Cache {
            share_keys,
            share_values,
            ..Default::default()
        };
        for t in 0..128 {
            let row = super::gdn::sample(t);
            cache.keys.push(row[..512].try_into().unwrap());
            cache.values.push(row[512..1024].try_into().unwrap());
        }
        cache.pooled.resize(32, [0.; 128]);
        let q = std::array::from_fn(|j| ((j * 97) % 131) as f32 / 67. - 1.);
        layer.attend_row(
            &mut cache,
            &[1.; 2048],
            q,
            [1.; 512],
            [0.5; 512],
            concurrent,
        )
    };
    let reference = run(false, false, 1);
    assert_eq!(reference, run(true, true, 1));
    assert_ne!(reference[..2048], reference[2048..]);
    for n in [2, 3, 6, 9] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .stack_size(8 << 20)
            .build()
            .unwrap();
        for share_keys in [false, true] {
            for share_values in [false, true] {
                for concurrent in [1, 6] {
                    assert_eq!(
                        reference,
                        pool.install(|| run(share_keys, share_values, concurrent))
                    );
                }
            }
        }
    }
}

#[test]
fn zero_queries_average_values_per_group_before_gating() {
    let layer = test_layer();
    let mut cache = Cache::default();
    let mut value = [4.; 512];
    value[256..].fill(-2.);
    for count in 1..=2 {
        let y = layer.attend(&mut cache, &[0.; 2048], [0.; 8192], [0.; 512], value);
        assert!(y[..2048].iter().all(|&v| v == 2. / count as f32));
        assert!(y[2048..].iter().all(|&v| v == -1. / count as f32));
        value.fill(0.);
    }
}

#[test]
fn text_rope_rotates_only_first_64_after_rms() {
    let mut head = [1.; 128];
    norm_rope(&mut head, &[2.; 128], &rotation(1));
    let a = 2. / (1f32 + 1e-6).sqrt();
    let (s, c) = 1f32.sin_cos();
    assert!((head[0] - a * (c - s)).abs() < 1e-6);
    assert!((head[32] - a * (c + s)).abs() < 1e-6);
    assert!(head[64..].iter().all(|&v| (v - a).abs() < 1e-6));
}

#[cfg(feature = "runtime")]
#[test]
fn rewind_restores_partial_pool_after_two_boundaries() {
    let mut cache = Cache {
        keys: vec![[1.; 512]; 7],
        values: vec![[2.; 512]; 7],
        pending: vec![[3.; 128]; 3],
        pooled: vec![[4.; 128]],
        ..Cache::default()
    };
    let saved = cache.checkpoint();
    cache.keys.resize(13, [5.; 512]);
    cache.values.resize(13, [6.; 512]);
    cache.pooled.resize(3, [7.; 128]);
    cache.pending = vec![[8.; 128]];
    cache.rewind(7, saved);
    assert_eq!(cache.keys, vec![[1.; 512]; 7]);
    assert_eq!(cache.values, vec![[2.; 512]; 7]);
    assert_eq!(cache.pending, vec![[3.; 128]; 3]);
    assert_eq!(cache.pooled, vec![[4.; 128]]);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn frozen_rows_match_private_cache_across_pool_boundaries() {
    let layer = test_layer();
    let step = |cache: &mut Cache, t| {
        let x = super::gdn::sample(t);
        let q = std::array::from_fn(|i| x[i % 2048]);
        layer.attend(
            cache,
            &x,
            q,
            x[..512].try_into().unwrap(),
            x[512..1024].try_into().unwrap(),
        )
    };
    let mut original = Cache::default();
    for t in 0..7 {
        step(&mut original, t);
    }
    let mut shared = original.clone();
    shared.freeze_prefix();
    for (offset, four) in [(0, false), (30, false), (0, true), (30, true)] {
        let mut reference = original.clone();
        let mut branch = shared.clone();
        branch.share_keys = !four;
        branch.four_keys = four;
        branch.share_values = true;
        assert!(std::sync::Arc::ptr_eq(&shared.prefix, &branch.prefix));
        let saved = branch.checkpoint();
        for t in 7..14 {
            assert_eq!(
                step(&mut branch, t + offset),
                step(&mut reference, t + offset)
            );
        }
        assert_eq!(branch.keys.len(), 7);
        assert_eq!(branch.values.len(), 7);
        assert_eq!(branch.pooled, reference.pooled);
        assert_eq!(branch.pending, reference.pending);
        branch.rewind(7, saved);
        assert!(branch.keys.is_empty() && branch.values.is_empty());
        assert_eq!(step(&mut branch, 70), step(&mut original.clone(), 70));
    }
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires QROX_FIRST_SHARD for real QSA projections"]
fn cache_only_preserves_sparse_attention() {
    use std::time::{Duration, Instant};
    let path = std::env::var_os("QROX_FIRST_SHARD").unwrap();
    let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let idx = Index::scan(&mut r).unwrap();
    let mut model = Layer::load(&idx, &mut r, 3).unwrap();
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            let mut full = Cache::default();
            let mut kv = Cache::default();
            let mut times = [Duration::ZERO; 2];
            for t in 0..344 {
                let x: [[f32; 2048]; 6] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| (((6 * t + i) * 79 + j * 31) % 997) as f32 / 499. - 1.)
                });
                for k in [t % 2, 1 - t % 2] {
                    model.fused_qkv = k == 1;
                    let start = Instant::now();
                    if k == 0 {
                        std::hint::black_box(model.run(std::slice::from_mut(&mut full), &x));
                    } else {
                        model.cache_only(std::slice::from_mut(&mut kv), &x);
                    }
                    times[k] += start.elapsed();
                }
                assert_eq!(kv.pending, full.pending);
                if t == 8 {
                    full.freeze_prefix();
                    kv.freeze_prefix();
                }
            }
            assert_eq!(kv.prefix.keys, full.prefix.keys);
            assert_eq!(kv.prefix.values, full.prefix.values);
            assert_eq!(kv.keys, full.keys);
            assert_eq!(kv.values, full.values);
            assert_eq!(kv.pooled, full.pooled);
            assert!(kv.pooled.len() > POOLS);
            let next = std::array::from_fn(|i| (i % 29) as f32 / 29. - 0.5);
            model.fused_qkv = false;
            let reference = model.step(&mut full, &next);
            model.fused_qkv = true;
            assert_eq!(reference, model.step(&mut kv, &next));
            println!(
                "QSA 2064 split_full_ms={} fused_cache_only_ms={}",
                times[0].as_millis(),
                times[1].as_millis()
            );
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn partial_commit_keeps_exact_index_tail() {
    for width in [2, 3, 4, 5, 6, 12, 18, 24, 30, 36, 72] {
        for start in 0..12 {
            let keys: Vec<_> = (0..start + width).map(|i| [i as f32; 128]).collect();
            let pending = &keys[start / 4 * 4..start];
            for keep in 1..=width {
                let end = start + keep;
                let mut cache = Cache {
                    keys: vec![[0.; 512]; start + width],
                    values: vec![[0.; 512]; start + width],
                    pooled: vec![[0.; 128]; (start + width) / 4],
                    pending: keys[(start + width) / 4 * 4..].to_vec(),
                    draft_keys: Some(keys[start..].to_vec()),
                    ..Default::default()
                };
                cache.commit(start, keep, pending.to_vec());
                assert_eq!(cache.keys.len(), end);
                assert_eq!(cache.values.len(), end);
                assert_eq!(cache.pooled.len(), end / 4);
                assert_eq!(cache.pending, keys[end / 4 * 4..end]);
                assert!(cache.draft_keys.is_none());
            }
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "times shared Q8 activations on synthetic split Q/K/V weights"]
fn profile_shared_qkv() {
    use super::linear::multiply_into;
    let mut layer = synthetic_qsa();
    let kv = |start: usize| Matrix {
        width: 2048,
        rows: 512,
        blocks: layer.qkv.blocks[start * 64..(start + 512) * 64]
            .iter()
            .copied()
            .collect(),
    };
    layer.separate_kv = Some([kv(8192), kv(8704)]);
    layer.qkv.blocks = layer.qkv.blocks[..8192 * 64].iter().copied().collect();
    layer.qkv.rows = 8192;
    layer.fused_qkv = false;
    fn check<const N: usize>(layer: &Layer) {
        let xs: [_; N] = std::array::from_fn(crate::gdn::sample);
        let [k, v] = layer.separate_kv.as_ref().unwrap();
        for kv in [false, true] {
            let mut times = [vec![], vec![]];
            for i in 0..44 {
                let mut outputs = [vec![], vec![]];
                for mode in [i % 2, 1 - i % 2] {
                    let start = std::time::Instant::now();
                    outputs[mode] = if mode == 0 {
                        let rows = if kv { 0 } else { 8192 };
                        let mut out = vec![[0.; N]; rows + 1024];
                        let x = xs.as_flattened();
                        if !kv {
                            multiply_into(&layer.qkv.blocks, x, &mut out[..rows]);
                        }
                        multiply_into(&k.blocks, x, &mut out[rows..rows + 512]);
                        multiply_into(&v.blocks, x, &mut out[rows + 512..]);
                        out
                    } else {
                        layer.projections(&xs, kv)
                    };
                    if i >= 4 {
                        times[mode].push(start.elapsed().as_nanos());
                    }
                }
                assert_eq!(outputs[0].len(), outputs[1].len());
                assert!(outputs[0]
                    .as_flattened()
                    .iter()
                    .zip(outputs[1].as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
            let [old, new] = times.map(|mut t| {
                t.sort_unstable();
                (t[19] + t[20]) / 2
            });
            println!("shared_qkv={N} kv_only={kv} old_ns={old} new_ns={new}");
        }
    }
    rayon::ThreadPoolBuilder::new()
        .build()
        .unwrap()
        .install(|| {
            check::<1>(&layer);
            check::<2>(&layer);
            check::<5>(&layer);
            check::<6>(&layer);
        });
}

#[cfg(all(test, feature = "runtime"))]
pub(super) fn synthetic_qsa() -> Layer {
    let mut seed = 12345u32;
    let mut matrix = |rows, width| Matrix {
        rows,
        width,
        blocks: (0..rows * (width / 32))
            .map(|i| qrox::q8::Block {
                scale: (0x1800u16 + (i % 1024) as u16).to_le_bytes(),
                values: std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as i8
                }),
            })
            .collect(),
    };
    let mut layer = test_layer();
    layer.qkv = matrix(9216, 2048);
    layer.out = matrix(2048, 4096);
    layer.fused_qkv = true;
    layer.iq = vec![0.; 512 * 2048];
    layer
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD or QROX_SYNTHETIC_QSA and release build for timings"]
fn profile_qsa_rows() {
    let m = if std::env::var_os("QROX_SYNTHETIC_QSA").is_some() {
        synthetic_qsa()
    } else {
        let mut r = std::io::BufReader::new(
            std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
        );
        let idx = Index::scan(&mut r).unwrap();
        Layer::load(&idx, &mut r, 3).unwrap()
    };
    let batch = std::env::var("QROX_PROFILE_QSA_BATCH")
        .ok()
        .map(|t| t.parse::<usize>().unwrap());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(batch.unwrap_or(4))
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.install(|| {
        let groups = std::env::var_os("PROFILE_SUBGROUP_KV").is_some();
        for start in [64, 956, 4096] {
            let mut base: [Cache; 6] = Default::default();
            for (i, c) in base.iter_mut().enumerate() {
                for t in 0..start + i {
                    let lane = if groups && t < start / 2 {
                        0
                    } else if groups && t < start {
                        i % 2
                    } else {
                        i
                    };
                    let x = super::gdn::sample(t + 17 * lane);
                    c.keys.push(x[..512].try_into().unwrap());
                    c.values.push(x[512..1024].try_into().unwrap());
                    if t % 4 == 3 {
                        c.pooled.push(x[1024..1152].try_into().unwrap());
                    } else if t >= (start + i) / 4 * 4 {
                        c.pending.push(x[1024..1152].try_into().unwrap());
                    }
                }
            }
            if batch.is_some() {
                assert!(!groups);
                for c in &mut base {
                    c.parallel_rows = true;
                    c.share_keys = std::env::var_os("QROX_QSA_KEYS").is_some();
                    c.share_values = std::env::var_os("QROX_QSA_VALUES").is_some();
                }
            }
            let mut caches = [base.clone(), base];
            if groups {
                for (shared, lanes) in caches.iter_mut().enumerate() {
                    let mut root = Cache::default();
                    root.keys = lanes[0].keys[..start / 2].to_vec();
                    root.values = lanes[0].values[..start / 2].to_vec();
                    root.freeze_prefix();
                    for (i, c) in lanes.iter_mut().enumerate() {
                        c.keys.drain(..start / 2);
                        c.values.drain(..start / 2);
                        c.prefix = root.prefix.clone();
                        if shared == 1 {
                            let k = c.keys.split_off(start - start / 2);
                            let v = c.values.split_off(start - start / 2);
                            if i < 2 {
                                c.freeze_prefix();
                            }
                            c.keys = k;
                            c.values = v;
                        }
                    }
                    if shared == 1 {
                        for i in 2..6 {
                            lanes[i].prefix = lanes[i % 2].prefix.clone();
                        }
                    }
                    for c in lanes {
                        c.reserve_to(start + 42);
                    }
                }
            } else {
                for c in &mut caches[1] {
                    c.parallel_rows = true;
                    c.batch_heads = batch.is_some();
                }
            }
            let mut times = [vec![], vec![]];
            for t in 0..36 {
                let xs = std::array::from_fn::<_, 6, _>(|i| super::gdn::sample(6 * t + i));
                let mut y = Vec::new();
                for j in [t % 2, 1 - t % 2] {
                    let now = std::time::Instant::now();
                    let out = m.run(&mut caches[j], &xs);
                    let us = now.elapsed().as_secs_f64() * 1e6;
                    if t >= 5 {
                        times[j].push(us);
                    }
                    assert!(out.as_flattened().iter().all(|x| x.is_finite()));
                    y.push(out);
                }
                assert!(y[0]
                    .as_flattened()
                    .iter()
                    .zip(y[1].as_flattened())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            for (a, b) in caches[0].iter().zip(&caches[1]) {
                assert!(
                    (if groups {
                        a.keys[start - start / 2..] == b.keys
                            && a.values[start - start / 2..] == b.values
                    } else {
                        a.keys == b.keys && a.values == b.values
                    }) && a.pooled == b.pooled
                        && a.pending == b.pending
                );
            }
            let [a, b] = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[15]
            });
            if let Some(threads) = batch {
                eprintln!(
                    "threads={threads} start={start} rows_us={a:.1} batch_us={b:.1} ratio={:.3}",
                    a / b
                );
            } else if groups {
                eprintln!("start={start} private_us={a:.1} shared_us={b:.1}");
            } else {
                eprintln!(
                    "start={start} heads_us={a:.1} rows_us={b:.1} ratio={:.3}",
                    a / b
                );
            }
        }
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic per-worker timings; use release with target-cpu=native"]
fn profile_qsa_values() {
    fn measure<const H: usize, const D: usize>() {
        const N: usize = 2049;
        let data: Vec<[f32; 512]> = (0..N)
            .map(|t| super::gdn::sample(t)[..512].try_into().unwrap())
            .collect();
        let scores: Vec<_> = (0..N * H).map(|i| (i % 97) as f32 / 997.).collect();
        let mut times = [vec![], vec![]];
        for t in 0..36 {
            let mut ys = [vec![0.125; H * 256], vec![0.125; H * 256]];
            for mode in [t % 2, 1 - t % 2] {
                let now = std::time::Instant::now();
                let off = (t % 2) * 256;
                for (tile, rows) in data.chunks(32).enumerate() {
                    let w = &scores[tile * 32..];
                    if mode == 0 {
                        for (h, dst) in ys[mode].chunks_exact_mut(256).enumerate() {
                            for (i, row) in rows.iter().enumerate() {
                                let weight = w[h * N + i];
                                for k in 0..256 {
                                    dst[k] += row[off + k] * weight;
                                }
                            }
                        }
                    } else {
                        let mut values: [&[f32; 256]; 32] = [&[0.; 256]; 32];
                        for (slot, row) in values.iter_mut().zip(rows) {
                            *slot = row[off..off + 256].try_into().unwrap();
                        }
                        value_group::<H, D>(&mut ys[mode], &values[..rows.len()], w, N);
                    }
                }
                let us = now.elapsed().as_secs_f64() * 1e6;
                if t >= 5 {
                    times[mode].push(us);
                }
            }
            assert!(ys[0] == ys[1]);
        }
        let [a, b] = times.map(|mut x| {
            x.sort_by(f64::total_cmp);
            x[15]
        });
        eprintln!(
            "qsa_values heads={H} strip={D} ordinary_us={a:.2} grouped_us={b:.2} ratio={:.3}",
            a / b
        );
    }
    measure::<1, 64>();
    measure::<2, 16>();
    measure::<4, 16>();
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn dense_index_bound_and_draft_recovery() {
    let mut ids = [vec![1; 956], vec![1; 2046]];
    assert!(dense_only(&ids, 6));
    ids[1].push(1);
    assert!(!dense_only(&ids, 6));
    assert!(!dense_only(&ids, usize::MAX));
    let mut base = Cache {
        dense: true,
        keys: vec![[0.; 512]; 7],
        values: vec![[0.; 512]; 7],
        ..Default::default()
    };
    base.freeze_prefix();
    for keep in 1..=6 {
        let mut cache = base.clone();
        cache.keys.resize(6, [0.; 512]);
        cache.values.resize(6, [0.; 512]);
        cache.commit(7, keep, cache.checkpoint());
        assert_eq!((cache.keys.len(), cache.values.len()), (keep, keep));
        cache.rewind(7, Vec::new());
        assert!(cache.keys.is_empty() && cache.values.is_empty());
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD and release build for timings"]
fn profile_dense_index() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    let m = Layer::load(&idx, &mut r, 3).unwrap();
    fn run<const N: usize>(m: &Layer, start: usize) {
        let mut pair: [[Cache; N]; 2] =
            std::array::from_fn(|_| std::array::from_fn(|_| Cache::default()));
        for c in &mut pair[1] {
            c.dense = true;
        }
        let [normal, dense] = &mut pair;
        for (i, (a, b)) in normal.iter_mut().zip(dense).enumerate() {
            for t in 0..start {
                let x = super::gdn::sample(t + 17 * i);
                a.keys.push(x[..512].try_into().unwrap());
                a.values.push(x[512..1024].try_into().unwrap());
                if t % 4 == 3 {
                    a.pooled.push(x[1024..1152].try_into().unwrap());
                } else if t >= start / 4 * 4 {
                    a.pending.push(x[1024..1152].try_into().unwrap());
                }
            }
            b.keys = a.keys.clone();
            b.values = a.values.clone();
        }
        let mut timings = [vec![], vec![]];
        for t in 0..105 {
            let x = std::array::from_fn::<_, N, _>(|i| super::gdn::sample(N * t + i));
            let mut reference: Option<[[f32; 2048]; N]> = None;
            for j in [t % 2, 1 - t % 2] {
                let now = std::time::Instant::now();
                let out = m.run(&mut pair[j], &x);
                if t >= 5 {
                    timings[j].push(now.elapsed().as_secs_f64() * 1e6);
                }
                if let Some(prev) = reference {
                    assert!(out
                        .as_flattened()
                        .iter()
                        .zip(prev.as_flattened())
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
                reference = Some(out);
            }
            if t == 22 {
                for c in pair.iter_mut().flatten() {
                    c.freeze_prefix();
                }
            }
        }
        for (a, b) in pair[0].iter().zip(&pair[1]) {
            assert_eq!(a.keys, b.keys);
            assert_eq!(a.values, b.values);
            assert!(b.pooled.is_empty() && b.pending.is_empty() && !a.pooled.is_empty());
        }
        let [a, b] = timings.map(|mut ts| {
            ts.sort_by(f64::total_cmp);
            (ts[49] + ts[50]) * 0.5
        });
        eprintln!(
            "start={start} batch={N} indexed_us={a:.1} dense_us={b:.1} ratio={:.3}",
            a / b
        );
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            for start in [0, 956, 1946] {
                run::<1>(&m, start);
                run::<6>(&m, start);
            }
        });
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "release timing, optional QROX_FIRST_SHARD"]
fn profile_qkv() {
    fn measure<const N: usize>(layer: &mut Layer, real: bool) {
        for kv_only in [false, true] {
            let mut times = [vec![], vec![]];
            for t in 0..44 {
                let x: [_; N] = std::array::from_fn(|i| crate::gdn::sample(t * N + i));
                let mut results = [vec![], vec![]];
                for mode in [t % 2, 1 - t % 2] {
                    layer.fused_qkv = mode == 1;
                    let start = std::time::Instant::now();
                    results[mode] = layer.projections(&x, kv_only);
                    if t >= 4 {
                        times[mode].push(start.elapsed().as_nanos());
                    }
                }
                for (a, b) in results[0]
                    .as_flattened()
                    .iter()
                    .zip(results[1].as_flattened())
                {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            let [split, fused] = times.map(|mut v| {
                v.sort_unstable();
                (v[19] + v[20]) / 2
            });
            eprintln!("qkv real={real} n={N} kv_only={kv_only} split_ns={split} fused_ns={fused}");
        }
        if real {
            let x: [_; N] = std::array::from_fn(crate::gdn::sample);
            let mut run = |fused| {
                layer.fused_qkv = fused;
                layer.run(&mut [Cache::default()], &x)
            };
            assert_eq!(run(false), run(true));
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.broadcast(|_| {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        {
            crate::parallel::PACK_MIN_ROWS.set(0);
            crate::parallel::vnni::ZMM.set(true);
        }
    });
    pool.install(|| {
        let path = std::env::var_os("QROX_FIRST_SHARD");
        let real = path.is_some();
        let mut layer = if let Some(path) = path {
            let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
            let idx = Index::scan(&mut r).unwrap();
            Layer::load(&idx, &mut r, 3).unwrap()
        } else {
            let mut layer = test_layer();
            let mut seed = 12345u32;
            layer.qkv = Matrix {
                width: 2048,
                rows: 9216,
                blocks: (0..9216 * 64)
                    .map(|_| qrox::q8::Block {
                        scale: 0x2100u16.to_le_bytes(),
                        values: std::array::from_fn(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            (seed >> 24) as i8
                        }),
                    })
                    .collect(),
            };
            layer
        };
        measure::<1>(&mut layer, real);
        measure::<6>(&mut layer, real);
    });
}

#[cfg(test)]
fn reference_norm(head: &mut [f32], scale: &[f32], pos: usize) {
    let mean = head.iter().map(|v| (*v * *v) as f64).sum::<f64>() / head.len() as f64;
    let inv = (mean as f32 + 1e-6).sqrt().recip();
    for (v, g) in head.iter_mut().zip(scale) {
        *v = *v * inv * g
    }
    let mut theta = pos as f32;
    for i in 0..32 {
        let (s, c) = theta.sin_cos();
        let (a, b) = (head[i], head[i + 32]);
        head[i] = a * c - b * s;
        head[i + 32] = a * s + b * c;
        theta *= 10_000_000f32.powf(-2. / 64.);
    }
}

#[test]
fn shared_rotation_matches_per_head() {
    for pos in [0, 1, 956, 2051, 2052, 4127, 32767] {
        let r = rotation(pos);
        let x = super::gdn::sample(pos);
        for n in [128, 256] {
            for head in x.chunks_exact(n) {
                let mut a = head.to_vec();
                let mut b = a.clone();
                reference_norm(&mut a, &x[..n], pos);
                norm_rope(&mut b, &x[..n], &r);
                assert!(a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits()));
            }
        }
    }
}

#[test]
#[ignore = "release microbenchmark of serial QSA normalization and rotation"]
fn profile_shared_rotation() {
    use std::{hint::black_box, time::Instant};
    for start in [956, 4127] {
        let mut runs = [vec![], vec![]];
        let input = super::gdn::sample(start);
        let scale = [1.; 256];
        for trial in 0..41 {
            for mode in [trial % 2, 1 - trial % 2] {
                let mut x = [input; 3];
                let now = Instant::now();
                for pos in start..start + 256 {
                    let r = (mode == 1).then(|| rotation(black_box(pos)));
                    for h in x.as_flattened_mut()[..4608].chunks_exact_mut(256) {
                        if let Some(r) = &r {
                            norm_rope(h, &scale[..256], r)
                        } else {
                            reference_norm(h, &scale[..256], black_box(pos))
                        }
                    }
                    if start > 2051 {
                        for h in x[2][512..1024].chunks_exact_mut(128) {
                            if let Some(r) = &r {
                                norm_rope(h, &scale[..128], r)
                            } else {
                                reference_norm(h, &scale[..128], black_box(pos))
                            }
                        }
                    }
                    black_box(&x);
                }
                if trial >= 4 {
                    runs[mode].push(now.elapsed().as_nanos() / 256);
                }
            }
        }
        for run in &mut runs {
            run.sort_unstable();
        }
        let [a, b] = runs.map(|v| v[v.len() / 2]);
        eprintln!(
            "rotation start={start} old_ns={a} shared_ns={b} ratio={:.3}",
            a as f64 / b as f64
        );
    }
}
#[cfg(test)]
fn selected_reference(pooled: &[[f32; 128]], query: &[f32; 512], tokens: usize) -> Vec<usize> {
    assert_eq!(pooled.len(), tokens / 4);
    if pooled.len() <= POOLS {
        return (0..tokens).collect();
    }
    let mut scores: Vec<_> = pooled
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let score = query
                .chunks_exact(128)
                .map(|q| dot(q, k).max(0.))
                .sum::<f32>();
            (score, i)
        })
        .collect();
    scores.select_nth_unstable_by(POOLS, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scores.truncate(POOLS);
    scores.sort_unstable_by_key(|x| x.1);
    scores
        .into_iter()
        .flat_map(|(_, i)| 4 * i..4 * i + 4)
        .chain(pooled.len() * 4..tokens)
        .collect()
}

#[test]
fn index_mask_preserves_ties_and_tail() {
    let q: [f32; 512] = super::gdn::sample(7)[..512].try_into().unwrap();
    let mut pools = vec![[0.; 128]; 1031];
    for (i, k) in pools.iter_mut().enumerate() {
        *k = super::gdn::sample(i % 87)[..128].try_into().unwrap();
    }
    for n in [512, 513, 575, 576, 577, 1031] {
        for tokens in n * 4..n * 4 + 4 {
            assert_eq!(
                selected(&pools[..n], &q, tokens),
                selected_reference(&pools[..n], &q, tokens)
            );
        }
    }
}

#[test]
#[ignore = "release timing of sparse index scoring and selection"]
fn profile_index_mask() {
    use std::{hint::black_box, time::Instant};
    for n in [513, 1031, 2048] {
        let pools: Vec<[f32; 128]> = (0..n)
            .map(|i| super::gdn::sample(i)[..128].try_into().unwrap())
            .collect();
        let mut times = [vec![], vec![]];
        for t in 0..107 {
            let q = super::gdn::sample(t + 4127)[..512].try_into().unwrap();
            let mut rows = [vec![], vec![]];
            for m in [t % 2, 1 - t % 2] {
                let f = black_box([selected_reference, selected][m]);
                let now = Instant::now();
                rows[m] = f(&pools, &q, 4 * n + 3);
                if t >= 6 {
                    times[m].push(now.elapsed().as_nanos());
                }
            }
            assert_eq!(rows[0], rows[1]);
        }
        for v in &mut times {
            v.sort_unstable();
        }
        let [a, b] = times.map(|v| v[50]);
        eprintln!(
            "index pools={n} old_ns={a} mask_ns={b} ratio={:.3}",
            a as f64 / b as f64
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn reserve_accounts_for_shared_and_cloned_rows() {
    let mut c = Cache::default();
    c.reserve_to(17);
    c.keys.resize(17, [1.; 512]);
    c.values.resize(17, [2.; 512]);
    c.freeze_prefix();
    c.reserve_to(64);
    c.keys.resize(8, [3.; 512]);
    c.values.resize(8, [4.; 512]);
    let mut branch = c.clone();
    branch.reserve_to(70);
    assert_eq!((branch.keys.capacity(), branch.values.capacity()), (53, 53));
    assert_eq!(branch.pooled.capacity(), 17);
    assert_eq!(branch.keys[7][0], 3.);
    assert_eq!(branch.prefix.values[16][0], 2.);
    assert_eq!(c.keys.capacity(), 47);
    branch.dense = true;
    branch.rewind(20, vec![]);
    branch.reserve_to(70);
    assert_eq!(branch.keys.capacity(), 53);
    assert_eq!(branch.values.len(), 3);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore]
fn profile_kv_reserve() {
    for (input, count) in [(956, 906), (4127, 1653)] {
        let n = input + count - 1;
        let mut times = [vec![], vec![]];
        for run in 0..14 {
            let i = (run + run / 2) % 2;
            let mut c = Cache::default();
            let start = std::time::Instant::now();
            if i == 1 {
                c.reserve_to(n);
            }
            let mut growths = 0;
            for j in 0..n {
                growths += usize::from(c.keys.len() == c.keys.capacity());
                c.keys.push([j as f32; 512]);
                c.values.push([-(j as f32); 512]);
            }
            std::hint::black_box(&c);
            let us = start.elapsed().as_secs_f64() * 1e6;
            times[i].push(us);
            if run < 2 {
                println!(
                    "rows={n} planned={i} capacity={} growths={growths}",
                    c.keys.capacity()
                );
            }
            assert_eq!(c.values[n - 1][0], -((n - 1) as f32));
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        println!(
            "rows={n} dynamic_us={:.1} planned_us={:.1}",
            times[0][3], times[1][3]
        );
    }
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
#[ignore]
fn profile_qsa_panels() {
    fn run<const N: usize>(layer: &mut Layer) {
        let mut times = [vec![], vec![]];
        for kv_only in [false, true] {
            for t in 0..44 {
                let x = std::array::from_fn::<_, N, _>(|i| crate::gdn::sample(6 * t + i));
                let mut outputs = [vec![], vec![]];
                for mode in [t % 2, 1 - t % 2] {
                    layer.configure_panels(mode == 1, false);
                    let begin = std::time::Instant::now();
                    outputs[mode] = layer.projections(&x, kv_only);
                    if t >= 4 {
                        times[mode].push(begin.elapsed().as_nanos());
                    }
                }
                for (a, b) in outputs[0]
                    .as_flattened()
                    .iter()
                    .zip(outputs[1].as_flattened())
                {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            let [raw, panel] = std::mem::take(&mut times).map(|mut v| {
                v.sort_unstable();
                (v[19] + v[20]) / 2
            });
            eprintln!("qsa_projection n={N} kv_only={kv_only} raw_ns={raw} panel_ns={panel}");
        }
        let x = std::array::from_fn::<_, N, _>(crate::gdn::sample);
        let mut caches: [Vec<Cache>; 2] = std::array::from_fn(|_| vec![Cache::default(); N]);
        for t in 0..44 {
            let mut outputs = [[[0.; 2048]; N]; 2];
            for mode in [t % 2, 1 - t % 2] {
                layer.configure_panels(mode == 1, false);
                let begin = std::time::Instant::now();
                outputs[mode] = layer.run(&mut caches[mode], &x);
                if t >= 4 {
                    times[mode].push(begin.elapsed().as_nanos());
                }
            }
            for (a, b) in outputs[0]
                .as_flattened()
                .iter()
                .zip(outputs[1].as_flattened())
            {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        let [raw, panel] = times.map(|mut v| {
            v.sort_unstable();
            (v[19] + v[20]) / 2
        });
        eprintln!("qsa_layer n={N} raw_ns={raw} panel_ns={panel}");
        for (a, b) in caches[0].iter().zip(&caches[1]) {
            assert_eq!(a.keys, b.keys);
            assert_eq!(a.values, b.values);
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.broadcast(|_| {
        crate::parallel::PACK_MIN_ROWS.set(0);
        crate::parallel::vnni::ZMM.set(true);
    });
    pool.install(|| {
        let mut layer = synthetic_qsa();
        let bytes = (9216 * 64 + 2048 * 128) * 34;
        assert_eq!(layer.configure_panels(true, false), (bytes, 0));
        run::<1>(&mut layer);
        run::<6>(&mut layer);
        let x = std::array::from_fn::<_, 6, _>(crate::gdn::sample);
        layer.configure_panels(false, false);
        let expected = layer.run(&mut [Cache::default()], &x);
        let kv = layer.projections(&x, true);
        let one = layer.step(&mut Cache::default(), &x[0]);
        assert_eq!(layer.configure_panels(true, true), (0, bytes));
        assert_eq!(expected, layer.run(&mut [Cache::default()], &x));
        assert_eq!(kv, layer.projections(&x, true));
        assert_eq!(one, layer.step(&mut Cache::default(), &x[0]));
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn nested_forks_preserve_rows_and_rewind() {
    let layer = test_layer();
    let step = |cache: &mut Cache, t| {
        let x = super::gdn::sample(t);
        layer.attend(
            cache,
            &x,
            std::array::from_fn(|i| x[i % 2048]),
            x[..512].try_into().unwrap(),
            x[512..1024].try_into().unwrap(),
        )
    };
    let mut reference = Cache::default();
    let mut branch = Cache::default();
    for t in 0..31 {
        if [3, 10, 16, 22, 29].contains(&t) {
            let parent = branch.prefix.clone();
            branch.freeze_prefix();
            if t > 3 {
                assert!(std::sync::Arc::ptr_eq(
                    branch.prefix.parent.as_ref().unwrap(),
                    &parent
                ));
            }
            let mut sibling = branch.clone();
            assert!(sibling.keys.is_empty() && sibling.values.is_empty());
            let pending = sibling.checkpoint();
            step(&mut sibling, t + 70);
            sibling.rewind(t, pending);
            assert_eq!(step(&mut sibling, t), step(&mut reference.clone(), t));
        }
        branch.share_values = t % 2 == 0;
        branch.share_keys = t % 3 == 0;
        assert_eq!(step(&mut branch, t), step(&mut reference, t));
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore]
fn profile_subgroup_kv() {
    use std::time::Instant;
    for (global, split, end) in [(600, 944, 963), (600, 4000, 5779)] {
        for share in [false, true, true, false, false, true, true, false] {
            let mut root = Cache::default();
            root.keys.resize(global, [1.; 512]);
            root.values.resize(global, [2.; 512]);
            root.freeze_prefix();
            let mut lanes: [Cache; 6] = std::array::from_fn(|_| root.clone());
            for i in [0, 1] {
                let c = &mut lanes[i];
                c.reserve_to(if share { split } else { end });
                c.keys.resize(split - global, [3.; 512]);
                c.values.resize(split - global, [4.; 512]);
                c.pooled.resize(split / 4, [5.; 128]);
            }
            let now = Instant::now();
            for i in [0, 1] {
                if share {
                    lanes[i].freeze_prefix();
                    lanes[i].reserve_to(end);
                }
                for j in [i + 2, i + 4] {
                    lanes[j] = lanes[i].clone();
                    lanes[j].reserve_to(end);
                }
            }
            let elapsed = now.elapsed();
            let rows = global
                + if share { 2 * (split - global) } else { 0 }
                + lanes.iter().map(|c| c.keys.capacity()).sum::<usize>();
            std::hint::black_box(&lanes);
            println!(
                "split={split} share={share} fork_us={} kv_mib_10={:.2}",
                elapsed.as_micros(),
                rows as f64 * 10. / 256.
            );
        }
    }
}

#[test]
#[cfg(feature = "runtime")]
#[ignore = "requires immutable Qwen4 GGUF, set QROX_FIRST_SHARD"]
fn mapped_qkv() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let mut idx = Index::scan(&mut r).unwrap();
    let start = std::time::Instant::now();
    let regular = Layer::load(&idx, &mut r, 3).unwrap();
    let copied = start.elapsed();
    // SAFETY: the test fixture must remain immutable while the layers are live.
    idx.expert_map = Some(std::sync::Arc::new(unsafe {
        memmap2::Mmap::map(r.get_ref()).unwrap()
    }));
    idx.map_q8 = true;
    let start = std::time::Instant::now();
    let mut mapped = Layer::load(&idx, &mut r, 3).unwrap();
    eprintln!("layer=3 copy={copied:?} mapped={:?}", start.elapsed());
    assert!(mapped.separate_kv.is_some());
    fn check<const N: usize>(regular: &Layer, mapped: &Layer) {
        let x: [_; N] = std::array::from_fn(crate::gdn::sample);
        for kv in [false, true] {
            let mut times = [vec![], vec![]];
            for i in 0..24 {
                let mut outputs = [vec![], vec![]];
                for j in [i % 2, 1 - i % 2] {
                    let now = std::time::Instant::now();
                    outputs[j] = [regular, mapped][j].projections(&x, kv);
                    if i >= 4 {
                        times[j].push(now.elapsed().as_nanos());
                    }
                }
                assert!(outputs[0]
                    .as_flattened()
                    .iter()
                    .zip(outputs[1].as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
            let ns = times.map(|mut t| {
                t.sort_unstable();
                (t[9] + t[10]) / 2
            });
            eprintln!(
                "n={N} kv={kv} fused={} copy_vs_mapped_ns={ns:?}",
                mapped.fused_qkv
            );
        }
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            check::<1>(&regular, &mapped);
            check::<6>(&regular, &mapped);
            mapped.set_fused_qkv(true);
            assert!(mapped.separate_kv.is_none());
            check::<1>(&regular, &mapped);
            check::<6>(&regular, &mapped);
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "QROX_FIRST_SHARD or QROX_SYNTHETIC_QSA, release timing"]
fn profile_causal_qsa() {
    let layer = if std::env::var_os("QROX_SYNTHETIC_QSA").is_some() {
        synthetic_qsa()
    } else {
        let mut r = std::io::BufReader::new(
            std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
        );
        let idx = Index::scan(&mut r).unwrap();
        Layer::load(&idx, &mut r, 3).unwrap()
    };
    let threads = std::env::var("QROX_PROFILE_QSA_BATCH").map_or(4, |s| s.parse().unwrap());
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            for (start, dense) in [
                (0, false),
                (956, true),
                (956, false),
                (2049, false),
                (4096, false),
            ] {
                let base = profile_cache(start, dense);
                let mut rows = [base.clone(), base];
                rows[1].causal_rows = true;
                for c in &mut rows {
                    c.reserve_to(start + 144);
                }
                let mut samples = [vec![], vec![]];
                for t in 0..24 {
                    let x: [_; 6] = std::array::from_fn(|i| super::gdn::sample(start + t * 6 + i));
                    let mut reference = None::<[[f32; 2048]; 6]>;
                    for j in [t % 2, 1 - t % 2] {
                        let now = std::time::Instant::now();
                        let y = layer.run(std::slice::from_mut(&mut rows[j]), &x);
                        if t >= 4 {
                            samples[j].push(now.elapsed().as_nanos());
                        }
                        if let Some(prev) = reference {
                            assert!(y
                                .as_flattened()
                                .iter()
                                .zip(prev.as_flattened())
                                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                        }
                        reference = Some(y);
                    }
                }
                assert_eq!(rows[0].keys, rows[1].keys);
                assert_eq!(rows[0].values, rows[1].values);
                assert_eq!(rows[0].pending, rows[1].pending);
                assert_eq!(rows[0].pooled, rows[1].pooled);
                let ns = samples.map(|mut s| {
                    s.sort_unstable();
                    (s[9] + s[10]) / 2
                });
                eprintln!(
                    "causal threads={threads} start={start} dense={dense} ns={ns:?} ratio={:.3}",
                    ns[0] as f64 / ns[1] as f64
                );
            }
        });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn future_rows_are_invisible_after_six_appends() {
    let layer = test_layer();
    for dense in [false, true] {
        let mut cache = Cache {
            dense,
            ..Default::default()
        };
        for t in 0..7 {
            let x = super::gdn::sample(t);
            layer.append(
                &mut cache,
                &x,
                x[..512].try_into().unwrap(),
                x[512..1024].try_into().unwrap(),
            );
        }
        cache.freeze_prefix();
        let mut serial = cache.clone();
        let mut queries = Vec::new();
        for t in 7..13 {
            let x = super::gdn::sample(t);
            let q = std::array::from_fn(|i| x[i % 2048]);
            let k = x[..512].try_into().unwrap();
            let v = x[512..1024].try_into().unwrap();
            let expected = layer.attend(&mut serial, &x, q, k, v);
            let state = layer.append(&mut cache, &x, k, v);
            queries.push((x, q, state, expected));
        }
        for (x, q, state, expected) in queries.into_iter().rev() {
            assert_eq!(layer.read_row(&cache, &x, q, state, 6), expected);
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn mapped_tail_qsa() {
    super::gdn::check_mapped_tail(&synthetic_qsa(), 3);
}

#[cfg(all(test, feature = "runtime"))]
fn profile_cache(start: usize, dense: bool) -> Cache {
    let mut base = Cache {
        dense,
        ..Default::default()
    };
    for t in 0..start {
        let x = super::gdn::sample(t);
        base.keys.push(x[..512].try_into().unwrap());
        base.values.push(x[512..1024].try_into().unwrap());
        if !dense {
            if t % 4 == 3 {
                base.pooled.push(x[1024..1152].try_into().unwrap());
            } else if t >= start / 4 * 4 {
                base.pending.push(x[1024..1152].try_into().unwrap());
            }
        }
    }
    if start > 0 {
        base.freeze_prefix();
    }
    base
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "release QSA prefix comparison on synthetic or QROX_FIRST_SHARD weights"]
fn profile_live_qsa() {
    let layer = if let Some(path) = std::env::var_os("QROX_FIRST_SHARD") {
        let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        Layer::load(&idx, &mut r, 3).unwrap()
    } else {
        synthetic_qsa()
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(16 << 20)
        .build()
        .unwrap()
        .install(|| profile_prefixes(&layer));
}

#[cfg(all(test, feature = "runtime"))]
fn profile_prefixes(layer: &Layer) {
    let compare_rows = std::env::var("QROX_COMPARE_TAIL_ROWS")
        .ok()
        .map(|s| s.parse::<usize>().unwrap());

    for (start, dense) in [(956, true), (4097, false)] {
        let base = profile_cache(start, dense);
        for live in 2..=5 {
            let mut caches = [base.clone(), base.clone()];
            let mut pos = start;
            let mut times: [Vec<u128>; 2] = Default::default();
            for round in 0..26 {
                let x = std::array::from_fn(|i| super::gdn::sample(pos + i));
                let keep = 1 + round % live;
                let mut outputs = [[[0.; 2048]; 6]; 2];
                let mut next = [[0.; 2048]; 2];
                for mode in [round % 2, 1 - round % 2] {
                    let cache = &mut caches[mode];
                    cache.causal_rows = round >= 2;
                    let pending = cache.checkpoint();
                    if !dense {
                        cache.draft_keys = Some(Vec::with_capacity(6));
                    }
                    let c = std::slice::from_mut(cache);
                    let full_width = mode == 0 && compare_rows.is_none();
                    crate::parallel::TAIL_ROWS.set(
                        [if mode == 0 {
                            0
                        } else {
                            compare_rows.unwrap_or(0)
                        }; 4],
                    );
                    let now = std::time::Instant::now();
                    outputs[mode] = if full_width {
                        layer.step6(c, &x)
                    } else {
                        layer.verify_prefix(c, &x, live)
                    };
                    if round >= 5 {
                        times[mode].push(now.elapsed().as_micros());
                    }
                    assert_eq!(
                        cache.keys.len() + cache.prefix.len(),
                        pos + if full_width { 6 } else { live }
                    );
                    cache.commit(pos, keep, pending);
                    next[mode] = layer.step(cache, &super::gdn::sample(pos + keep + 97));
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
                    "prefix {start} {live} {round}"
                );
                assert!(equal(&next[0], &next[1]), "next {start} {live} {round}");
                let [a, b] = &caches;
                assert_eq!(a.keys, b.keys);
                assert_eq!(a.values, b.values);
                assert_eq!(a.pending, b.pending);
                assert_eq!(a.pooled, b.pooled);
                pos += keep + 1;
            }
            let [full, short] = times.map(|mut v| {
                v.sort_unstable();
                v[v.len() / 2]
            });
            if let Some(rows) = compare_rows {
                eprintln!("tail_qsa rows={rows} start={start} width={live} raw_us={full} packed_us={short}");
                continue;
            }
            eprintln!(
                "live_qsa start={start} width={live} full_us={full} short_us={short} ratio={:.3}",
                full as f64 / short as f64
            );
        }
    }
}

#[test]
fn four_keys_match_individual_scores() {
    let mut seed = 123u32;
    let mut row = || std::array::from_fn::<_, 256, _>(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) * 1e-9
    });
    for _ in 0..32 {
        let q = row();
        let keys = [row(), row(), row(), row()];
        let expected = keys.each_ref().map(|k| dot(&q, k) / 16.);
        assert_eq!(score_four(&q, keys.each_ref()), expected);
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic single-position attention, excludes projection and FFN"]
fn profile_four_keys() {
    use std::{hint::black_box, time::Instant};
    let layer = test_layer();
    let q = std::array::from_fn(|j| ((j * 97) % 131) as f32 / 67. - 1.);
    for n in [65, 957, 2048] {
        let mut cache = profile_cache(n - 2, true);
        for i in n - 2..n {
            let row = super::gdn::sample(i);
            cache.keys.push(row[..512].try_into().unwrap());
            cache.values.push(row[512..1024].try_into().unwrap());
        }
        let run = |cache: &Cache| {
            layer.read_row(cache, &[1.; 2048], q, (n - 1, false, rotation(n - 1)), 1)
        };
        let expected = run(&cache);
        let mut samples = [vec![], vec![]];
        for round in 0..9 {
            for mode in [round % 2, 1 - round % 2] {
                cache.four_keys = mode == 1;
                assert_eq!(run(&cache), expected);
                let start = Instant::now();
                for _ in 0..8 {
                    black_box(run(black_box(&cache)));
                }
                if round > 0 {
                    samples[mode].push(start.elapsed().as_secs_f64() * 1e6 / 8.);
                }
            }
        }
        let [base, four] = samples.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[3] + v[4]) / 2.
        });
        eprintln!("four_keys n={n} base_us={base:.2} four_us={four:.2}");
    }
}

#[test]
fn index_four_matches_independent_rows() {
    let w: Vec<_> = (0..128).flat_map(super::gdn::sample).collect();
    let x = super::gdn::sample(143);
    let expected = project::<128>(false, false, &w, &x).map(f32::to_bits);
    for parallel in [false, true] {
        assert_eq!(
            project::<128>(parallel, true, &w, &x).map(f32::to_bits),
            expected
        );
    }
}

#[test]
#[ignore = "synthetic QSA index projections"]
fn profile_index_four() {
    use std::{hint::black_box, time::Instant};

    fn measure<const D: usize>(parallel: bool) {
        let w: Vec<_> = (0..D).flat_map(super::gdn::sample).collect();
        let x = super::gdn::sample(571);
        let run = |four| project::<D>(parallel, four, black_box(&w), black_box(&x));
        assert_eq!(run(false).map(f32::to_bits), run(true).map(f32::to_bits));
        let mut times = [vec![], vec![]];
        for round in 0..17 {
            for mode in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                for _ in 0..32 {
                    black_box(run(mode == 1));
                }
                if round > 0 {
                    times[mode].push(start.elapsed().as_secs_f64() * 1e6 / 32.);
                }
            }
        }
        let [base, four] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[7] + v[8]) / 2.
        });
        eprintln!("index_four rows={D} parallel={parallel} base_us={base:.2} four_us={four:.2}");
    }

    for parallel in [false, true] {
        measure::<128>(parallel);
        measure::<512>(parallel);
    }
}
