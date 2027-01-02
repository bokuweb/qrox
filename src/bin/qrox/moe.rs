//! One FFN with synthetic input, unit router scale and optional shared expert.
#[cfg(feature = "runtime")]
#[path = "pair_tune.rs"]
pub(super) mod pair_tune;
use super::gguf::Index;
use qrox::{
    q45,
    q6::{self, Input},
};
use std::{
    hint::black_box,
    io::{self, Read, Seek},
    time::Instant,
};

#[cfg(test)]
thread_local! {
    static LEGACY_PACK: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
}

fn quant(x: &[f32; 256]) -> Input {
    #[cfg(test)]
    if LEGACY_PACK.get() {
        return quant_impl::<false>(x);
    }
    quant_impl::<true>(x)
}

fn quant_impl<const PACK: bool>(x: &[f32; 256]) -> Input {
    let max = if crate::shared::SIMD_QUANT.get() {
        let peak = crate::shared::peak(x);
        if peak == 0. {
            return Input::new(0., [0; 256]);
        }
        // Preserve the first sign in case of equal absolute maxima.
        let mut v = peak;
        for a in x.as_chunks::<16>().0 {
            #[cfg(target_arch = "aarch64")]
            if PACK {
                // Skip a whole group before resolving equal peaks in input order.
                // SAFETY: the four loads cover exactly the current 16 floats.
                let found = unsafe {
                    use core::arch::aarch64::*;
                    let p = a.as_ptr();
                    let f = |j| vabsq_f32(vld1q_f32(p.add(j)));
                    let hi = vmaxnmq_f32(vmaxnmq_f32(f(0), f(4)), vmaxnmq_f32(f(8), f(12)));
                    vmaxnmvq_f32(hi) == peak
                };
                if !found {
                    continue;
                }
                if let Some(&value) = a.iter().find(|b| b.abs() == peak) {
                    v = value;
                    break;
                }
                continue;
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            if PACK {
                // SAFETY: the load covers the 16 floats in this chunk.
                let mask = unsafe {
                    use core::arch::x86_64::*;
                    _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(
                        _mm512_abs_ps(_mm512_loadu_ps(a.as_ptr())),
                        _mm512_set1_ps(peak),
                    )
                };
                if mask != 0 {
                    v = a[mask.trailing_zeros() as usize];
                    break;
                }
                continue;
            }
            let mut mask = 0u16;
            for (j, b) in a.iter().enumerate() {
                mask |= ((b.abs() == peak) as u16) << j;
            }
            if mask != 0 {
                v = a[mask.trailing_zeros() as usize];
                break;
            }
        }
        v
    } else {
        x.iter()
            .copied()
            .fold(0f32, |a, v| if v.abs() > a.abs() { v } else { a })
    };
    if max == 0. {
        return Input::new(0., [0; 256]);
    }
    let scale = -127. / max;
    if PACK && crate::shared::SIMD_QUANT.get() && scale.is_finite() && scale != 0. {
        #[cfg(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx512f")
        ))]
        return pack_activation(x, scale);
    }
    Input::new(
        scale.recip(),
        x.map(|v| (v * scale).round_ties_even() as i8),
    )
}

// max and scale have already been checked. Finite scaled values have
// magnitude <= 128. Keep ties-to-even, including the sign of the first peak.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx512f")
))]
fn pack_activation(x: &[f32; 256], scale: f32) -> Input {
    let mut result = Input {
        d: scale.recip(),
        q: [0; 256],
        sums: [0; 16],
    };
    for (i, a) in x.as_chunks::<16>().0.iter().enumerate() {
        let dst = &mut result.q.as_chunks_mut::<16>().0[i];
        // SAFETY: both slices contain 16 elements. All loads and stores
        // allow unaligned pointers and the ISA is selected at compile time.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::*;
            let v = _mm512_mul_ps(_mm512_loadu_ps(a.as_ptr()), _mm512_set1_ps(scale));
            let valid = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(v, v);
            let ints =
                _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
            let q = _mm512_maskz_cvtsepi32_epi8(valid, ints);
            _mm_storeu_si128(dst.as_mut_ptr().cast(), q);
            // Bias the signed bytes by 128 for PSADBW, then undo it.
            let s = _mm_sad_epu8(_mm_xor_si128(q, _mm_set1_epi8(-128)), _mm_setzero_si128());
            result.sums[i] =
                _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128::<8>(s))) as i16 - 2048;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let half = |j| {
                let p = a.as_ptr().add(j);
                let lo = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p), scale));
                let hi = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p.add(4)), scale));
                vqmovn_s16(vcombine_s16(vmovn_s32(lo), vmovn_s32(hi)))
            };
            let q = vcombine_s8(half(0), half(8));
            vst1q_s8(dst.as_mut_ptr(), q);
            result.sums[i] = vaddlvq_s8(q);
        }
    }
    result
}

// Descending f32::total_cmp and ascending expert ID in a single key.
// Keep the original score for softmax, including signed zeros.
fn top_indices(scores: &[f32; 256]) -> [usize; 8] {
    let mut keys: [u64; 256] = std::array::from_fn(|i| {
        let bits = scores[i].to_bits();
        let mask = ((bits as i32 >> 31) as u32) | 0x8000_0000;
        (u64::from(!(bits ^ mask)) << 32) | i as u64
    });
    keys.select_nth_unstable(7);
    keys[..7].sort_unstable();
    std::array::from_fn(|i| keys[i] as u8 as usize)
}

fn select(scores: [f32; 256]) -> [(usize, f32); 8] {
    let mut top = top_indices(&scores).map(|i| (i, scores[i]));
    let max = top[0].1;
    let sum = top
        .iter_mut()
        .map(|(_, v)| {
            *v = (*v - max).exp();
            *v
        })
        .sum::<f32>();
    for (_, v) in &mut top {
        *v /= sum;
    }
    top
}
pub(super) fn route(w: &[f32], x: &[f32; 2048]) -> [(usize, f32); 8] {
    select(std::array::from_fn(|i| {
        let row = &w[i * 2048..(i + 1) * 2048];
        let mut partial = [0f32; 8];
        for (a, b) in row.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
            for j in 0..8 {
                partial[j] += a[j] * b[j];
            }
        }
        partial.iter().sum()
    }))
}
// Keep the same eight accumulation lanes as route(). Assign complete rows
// to workers so the six projections read a router row while it is hot.
#[cfg(feature = "runtime")]
fn route_rows<const N: usize>(w: &[f32], x: [&[f32; 2048]; N]) -> [[(usize, f32); 8]; N] {
    use rayon::prelude::*;
    assert_eq!(w.len(), 256 * 2048);
    let mut scores = [[0.; N]; 256];
    scores
        .par_iter_mut()
        .with_min_len(4)
        .zip(w.par_chunks_exact(2048))
        .for_each(|(dst, row)| {
            *dst = std::array::from_fn(|i| crate::qsa::dot(row, x[i]));
        });
    std::array::from_fn(|i| select(std::array::from_fn(|j| scores[j][i])))
}
// Reuse one 8-lane input across four rows for decode, or one weight
// across six inputs. Keep the reduction and rounding of route().
#[cfg(feature = "runtime")]
fn route_tile<const R: usize, const N: usize>(
    w: &[f32],
    x: [&[f32; 2048]; N],
) -> [[(usize, f32); 8]; N] {
    tile::<R, N, _>(w, x, |v| v)
}

// Route two live positions through the same FP32 weights. Each half of
// the vector keeps the eight independent partial sums of route().
#[cfg(all(feature = "runtime", target_arch = "x86_64"))]
fn route_pair<const R: usize>(w: &[f32], x: [&[f32; 2048]; 2]) -> [[(usize, f32); 8]; 2] {
    use rayon::prelude::*;
    assert_eq!(w.len(), 256 * 2048);
    assert!(matches!(R, 4 | 8));
    if !std::is_x86_feature_detected!("avx512f") {
        return route_tile::<2, 2>(w, x);
    }
    let mut scores = [[0.; 2]; 256];
    scores
        .par_chunks_exact_mut(R)
        .zip(w.par_chunks_exact(R * 2048))
        .for_each(|(out, weights)| {
            let rows = weights.as_chunks::<2048>().0.try_into().unwrap();
            // SAFETY: AVX-512F checked above. Array types bound every load.
            out.copy_from_slice(&unsafe { pair_logits::<R>(rows, x) });
        });
    std::array::from_fn(|i| select(std::array::from_fn(|j| scores[j][i])))
}

#[cfg(all(feature = "runtime", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn pair_logits<const R: usize>(
    rows: &[[f32; 2048]; R],
    x: [&[f32; 2048]; 2],
) -> [[f32; 2]; R] {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_ps(); R];
    for k in (0..2048).step_by(8) {
        // SAFETY: the last eight-float read spans 2040..2048.
        let load = |v: &[f32; 2048]| unsafe { _mm256_loadu_ps(v.as_ptr().add(k)) };
        let inputs = _mm512_insertf64x4::<1>(
            _mm512_castpd256_pd512(_mm256_castps_pd(load(x[0]))),
            _mm256_castps_pd(load(x[1])),
        );
        for r in 0..R {
            let w = _mm512_broadcast_f64x4(_mm256_castps_pd(load(&rows[r])));
            // Do not contract to FMA. The scalar reference rounds twice.
            let product = _mm512_mul_ps(_mm512_castpd_ps(w), _mm512_castpd_ps(inputs));
            acc[r] = _mm512_add_ps(acc[r], product);
        }
    }
    acc.map(|v| {
        let mut lanes = [0f32; 16];
        // SAFETY: lanes holds a full unaligned vector.
        unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), v) };
        [lanes[..8].iter().sum(), lanes[8..].iter().sum()]
    })
}

enum Router {
    Full(Vec<f32>),
    #[cfg(feature = "runtime")]
    Compact(Vec<u16>),
}
impl Router {
    #[cfg(feature = "runtime")]
    fn compact(&mut self, enable: bool) -> bool {
        match self {
            Self::Full(w) if enable && w.iter().all(|v| v.to_bits() & 65535 == 0) => {
                *self = Self::Compact(w.iter().map(|v| (v.to_bits() >> 16) as u16).collect());
            }
            Self::Compact(w) if !enable => {
                *self = Self::Full(w.iter().copied().map(expand).collect());
            }
            _ => {}
        }
        matches!(self, Self::Compact(_))
    }
    // The verifier pads a short draft to six positions. Preserve the lane
    // order, including non-prefix masks when other sequences have finished.
    #[cfg(feature = "runtime")]
    fn live<const N: usize>(
        &self,
        x: [&[f32; 2048]; 6],
        lanes: &[usize; N],
        tiled: bool,
    ) -> Vec<[(usize, f32); 8]> {
        let rows = lanes.map(|i| x[i]);
        match self {
            // A two-position verification shares each router weight while
            // keeping the original eight accumulation lanes for each dot.
            Self::Full(w) if tiled && N == 2 => route_tile::<2, N>(w, rows).to_vec(),
            Self::Full(w) => route_rows(w, rows).to_vec(),
            Self::Compact(w) => tile::<4, N, _>(w, rows, expand).to_vec(),
        }
    }
    fn one(&self, x: &[f32; 2048]) -> [(usize, f32); 8] {
        match self {
            Self::Full(w) => route(w, x),
            #[cfg(feature = "runtime")]
            Self::Compact(w) => tile::<4, 1, _>(w, [x], expand)[0],
        }
    }
}
#[cfg(feature = "runtime")]
fn expand(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

#[cfg(feature = "runtime")]
fn compact_six(w: &[u16], x: [&[f32; 2048]; 6]) -> [[(usize, f32); 8]; 6] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // Four rows use 24 accumulators. Only request this tile when
        // the build can allocate the high YMM registers via EVEX.
        if cfg!(target_feature = "avx512vl") {
            return compact_rows::<4, false>(w, x);
        }
        return compact_rows::<2, false>(w, x);
    }
    tile::<1, 6, _>(w, x, expand)
}

#[cfg(all(feature = "runtime", target_arch = "x86_64"))]
fn paired_router<const R: usize>(w: &[u16], x: [&[f32; 2048]; 6]) -> [[(usize, f32); 8]; 6] {
    use rayon::prelude::*;
    assert!(matches!(R, 4 | 8));
    assert_eq!(w.len(), 256 * 2048);
    if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("avx2") {
        return compact_six(w, x);
    }
    let mut scores = [[0.; 6]; 256];
    scores
        .par_chunks_exact_mut(R)
        .zip(w.par_chunks_exact(R * 2048))
        .for_each(|(out, weights)| {
            let rows: &[[u16; 2048]; R] = weights.as_chunks::<2048>().0.try_into().unwrap();
            // SAFETY: both instruction sets checked before dispatch.
            out.copy_from_slice(&unsafe { paired_logits(rows, x) });
        });
    std::array::from_fn(|i| select(std::array::from_fn(|j| scores[j][i])))
}

#[cfg(all(feature = "runtime", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn paired_logits<const R: usize>(
    rows: &[[u16; 2048]; R],
    x: [&[f32; 2048]; 6],
) -> [[f32; 6]; R] {
    use std::arch::x86_64::*;
    assert!(matches!(R, 4 | 8));
    let mut sums = [[_mm512_setzero_ps(); 6]; 4];
    for k in (0..2048).step_by(8) {
        // Duplicate each input in both halves. Separate products and sums
        // preserve the eight-lane reduction of each independent router row.
        // SAFETY: every read covers k..k+8, at most 2040..2048.
        let inputs = x.map(|a| unsafe {
            let v = _mm256_loadu_ps(a.as_ptr().add(k));
            _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_castps_pd(v)))
        });
        for p in 0..R / 2 {
            let load = |r: usize| unsafe { _mm_loadu_si128(rows[r].as_ptr().add(k).cast()) };
            let pair =
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(load(2 * p)), load(2 * p + 1));
            let w = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(pair)));
            for i in 0..6 {
                sums[p][i] = _mm512_add_ps(sums[p][i], _mm512_mul_ps(w, inputs[i]));
            }
        }
    }
    let mut out = [[0.; 6]; R];
    for p in 0..R / 2 {
        for i in 0..6 {
            let mut lanes = [0.; 16];
            unsafe {
                _mm512_storeu_ps(lanes.as_mut_ptr(), sums[p][i]);
            }
            out[2 * p][i] = lanes[..8].iter().sum();
            out[2 * p + 1][i] = lanes[8..].iter().sum();
        }
    }
    out
}

#[cfg(all(feature = "runtime", target_arch = "x86_64"))]
fn compact_rows<const R: usize, const OLD: bool>(
    w: &[u16],
    x: [&[f32; 2048]; 6],
) -> [[(usize, f32); 8]; 6] {
    use rayon::prelude::*;
    assert!(std::is_x86_feature_detected!("avx2"));
    assert_eq!(w.len(), 256 * 2048);
    assert!(matches!(R, 1 | 2 | 4));
    let mut scores = [[0.; 6]; 256];
    scores
        .par_chunks_exact_mut(R)
        .with_min_len((4 / R).max(1))
        .zip(w.par_chunks_exact(R * 2048))
        .for_each(|(out, weights)| {
            let rows: &[[u16; 2048]; R] = weights.as_chunks::<2048>().0.try_into().unwrap();
            // AVX2 is checked before parallel dispatch. Each row has 256 full vectors.
            out.copy_from_slice(&unsafe { compact_dot6::<R, OLD>(rows, x) });
        });
    std::array::from_fn(|i| select(std::array::from_fn(|j| scores[j][i])))
}

#[cfg(all(feature = "runtime", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn compact_dot6<const R: usize, const OLD: bool>(
    rows: &[[u16; 2048]; R],
    x: [&[f32; 2048]; 6],
) -> [[f32; 6]; R] {
    use std::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_ps(); 6]; R];
    for k in (0..2048).step_by(8) {
        // The final loads span elements 2040..2048. Keep multiply and
        // add separate, with the same eight accumulation lanes as route().
        let weights = rows.each_ref().map(|row| unsafe {
            let bits = _mm_loadu_si128(row.as_ptr().add(k).cast());
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(bits)))
        });
        for i in 0..6 {
            let v = unsafe { _mm256_loadu_ps(x[i].as_ptr().add(k)) };
            for r in 0..R {
                acc[r][i] = _mm256_add_ps(acc[r][i], _mm256_mul_ps(weights[r], v));
            }
        }
    }
    let sum = |v| {
        let mut lanes = [0f32; 8];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), v) };
        lanes.iter().sum()
    };
    #[cfg(test)]
    if OLD {
        return acc.map(|a| a.map(sum));
    }
    // Nested array::map made LLVM store every accumulator to the stack
    // on every iteration of the four-row loop on znver4. Name each sum.
    let reduce = |a: [__m256; 6]| {
        [
            sum(a[0]),
            sum(a[1]),
            sum(a[2]),
            sum(a[3]),
            sum(a[4]),
            sum(a[5]),
        ]
    };
    let mut out = [[0.; 6]; R];
    out[0] = reduce(acc[0]);
    if R >= 2 {
        out[1] = reduce(acc[1]);
    }
    if R == 4 {
        out[2] = reduce(acc[2]);
        out[3] = reduce(acc[3]);
    }
    out
}

#[cfg(feature = "runtime")]
fn tile<const R: usize, const N: usize, W: Sync + Copy>(
    w: &[W],
    x: [&[f32; 2048]; N],
    decode: impl Fn(W) -> f32 + Sync,
) -> [[(usize, f32); 8]; N] {
    use rayon::prelude::*;
    assert_eq!(w.len(), 256 * 2048);
    assert!(R > 0 && 256 % R == 0);
    let mut scores = [[0.; N]; 256];
    scores
        .par_chunks_exact_mut(R)
        .with_min_len((4 / R).max(1))
        .zip(w.par_chunks_exact(2048 * R))
        .for_each(|(dst, weights)| {
            let rows: &[[W; 2048]; R] = weights.as_chunks::<2048>().0.try_into().unwrap();
            let mut acc = [[[0f32; 8]; N]; R];
            let blocks = rows.each_ref().map(|row| row.as_chunks::<8>().0);
            let inputs = x.map(|v| v.as_chunks::<8>().0);
            for k in 0..256 {
                for r in 0..R {
                    let vals = blocks[r][k].map(&decode);
                    for i in 0..N {
                        let src = &inputs[i][k];
                        for lane in 0..8 {
                            acc[r][i][lane] += vals[lane] * src[lane];
                        }
                    }
                }
            }
            for r in 0..R {
                dst[r] = std::array::from_fn(|i| acc[r][i].iter().sum());
            }
        });
    std::array::from_fn(|i| select(std::array::from_fn(|j| scores[j][i])))
}

#[cfg(feature = "runtime")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SixPipe {
    Off,
    Local,
    Halves,
    Tail,
}

// Retain only one large allocation per pool. A stolen or nested job
// takes an empty Vec while the buffer is in use, never a borrowed row.
#[cfg(feature = "runtime")]
pub(super) type PromptBuffer = std::sync::Arc<std::sync::Mutex<Vec<[f32; 2048]>>>;

#[cfg(feature = "runtime")]
fn take_prompt() -> Vec<[f32; 2048]> {
    PROMPT_BUFFER.with_borrow(|slot| match slot {
        Some(buf) => std::mem::take(&mut *buf.lock().unwrap()),
        None => Vec::new(),
    })
}

#[cfg(feature = "runtime")]
fn return_prompt(rows: Vec<[f32; 2048]>) {
    PROMPT_BUFFER.with_borrow(|slot| {
        if let Some(buf) = slot {
            let mut cached = buf.lock().unwrap();
            if rows.len() > cached.len() {
                *cached = rows;
            }
        }
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn prompt_buffer_reuses_across_workers_without_aliasing() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let cache = PromptBuffer::default();
    pool.broadcast(|_| PROMPT_BUFFER.set(Some(cache.clone())));
    pool.broadcast(|ctx| {
        if ctx.index() == 0 {
            return_prompt(vec![[7.; 2048]; 3]);
        }
    });
    pool.broadcast(|ctx| {
        if ctx.index() == 1 {
            let held = take_prompt();
            assert_eq!(held.len(), 3);
            assert!(take_prompt().is_empty());
            return_prompt(vec![[8.; 2048]; 2]);
            assert_eq!(held[0][0], 7.);
            return_prompt(held);
            return_prompt(vec![[9.; 2048]; 1]);
        }
    });
    assert_eq!(cache.lock().unwrap().len(), 3);
    assert_eq!(cache.lock().unwrap()[0][0], 7.);
}

// Group counts describe the logical weight footprint. They do not measure
// DRAM traffic: a kernel can reload a row, or hit a resident cache line.
#[cfg(feature = "runtime")]
#[derive(Clone, Copy, Debug)]
pub(super) enum LiveJoin {
    Routed,
    RouterFirst,
    Shared,
    Serial,
}

#[cfg(feature = "runtime")]
#[derive(Default, Copy, Clone)]
pub(super) struct ExpertWidth {
    pub calls: usize,
    pub unique: u64,
    pub separate: u64,
    // Extra logical Q5_K bytes if a group is evaluated in pairs plus
    // a scalar tail, relative to one shared pass. Not measured DRAM I/O.
    pub q5_pair_extra: u64,
    pub setup: std::time::Duration,
    pub reduce: std::time::Duration,
    pub dispatch: std::time::Duration,
}

#[cfg(feature = "runtime")]
#[derive(Default, Copy, Clone)]
pub(super) struct LiveExpertProfile {
    pub calls: usize,
    pub routes: usize,
    pub groups: usize,
    pub singletons: usize,
    pub flat_calls: usize,
    pub local_groups: [usize; 2],
    // Logical matrix bytes, not DRAM traffic. Index by live positions minus two.
    pub widths: [ExpertWidth; 5],
    // Width-two logical matrix bytes by projection and number of users.
    pub pair_bytes: [[u64; 2]; 3],
    pub dispatch: std::time::Duration,
    pub shared_calls: usize,
    pub shared: std::time::Duration,
    pub router_time: std::time::Duration,
    pub join_wall: std::time::Duration,
    pub shared_tail: std::time::Duration,
    pub routed_tail: std::time::Duration,
    pub shared_last: usize,
}

// Rayon may run consecutive layers on different workers. Share one counter
// per pool round and drain it after the single sequence's verifier joins.
#[cfg(feature = "runtime")]
#[derive(Default)]
pub(super) struct ExpertTraffic(
    [std::sync::atomic::AtomicU64; 6],
    std::sync::atomic::AtomicBool,
);

#[cfg(feature = "runtime")]
impl ExpertTraffic {
    pub(super) fn verifying(&self, active: bool) {
        self.1.store(active, std::sync::atomic::Ordering::Relaxed);
    }

    fn record(&self, first_use: [u64; 6]) {
        for (counter, bytes) in self.0.iter().zip(first_use) {
            if bytes != 0 {
                counter.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    pub(super) fn drain(&self) -> [u64; 6] {
        self.0.each_ref().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed))
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn traffic_drains_first_use_per_position() {
    let t = ExpertTraffic::default();
    t.record([100, 60, 30, 0, 0, 0]);
    t.record([90, 70, 40, 0, 0, 0]);
    assert_eq!(t.drain(), [190, 130, 70, 0, 0, 0]);
    assert_eq!(t.drain(), [0; 6]);
    t.record([80, 40, 0, 0, 0, 0]);
    assert_eq!(t.drain(), [80, 40, 0, 0, 0, 0]);
    t.record([80, 40, 0, 0, 0, 0]);
    assert_eq!(t.drain(), [80, 40, 0, 0, 0, 0]);
    t.record([10, 20, 30, 40, 50, 60]);
    assert_eq!(t.drain(), [10, 20, 30, 40, 50, 60]);
}

#[cfg(feature = "runtime")]
thread_local! {
    pub(super) static FULL_SPLIT: std::cell::RefCell<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> = const { std::cell::RefCell::new(None) };
    pub(super) static LIVE_TRAFFIC: std::cell::RefCell<Option<std::sync::Arc<ExpertTraffic>>> = const { std::cell::RefCell::new(None) };
    pub(super) static LIVE_EXPERT_PROFILE: std::cell::Cell<Option<LiveExpertProfile>> = const {std::cell::Cell::new(None)};
    pub(super) static LIVE_JOIN: std::cell::Cell<LiveJoin> = const {std::cell::Cell::new(LiveJoin::Routed)};
    pub(super) static LIVE_DIRECT_ADD: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_SHARED_ROWS: std::cell::Cell<crate::shared::SharedRows> = const {std::cell::Cell::new(crate::shared::SharedRows::Off)};
    pub(super) static LIVE_BUSY_SPLIT: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_FLAT_TWO: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    #[cfg(test)]
    static LIVE_HALF_QUEUE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    #[cfg(test)]
    static LIVE_HALF_SINGLE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_DOWN8: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_QUEUE_LOCAL: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static LIVE_SPLIT_TAIL: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_Q6_TWO: std::cell::Cell<[bool; 2]> = const {std::cell::Cell::new([false; 2])};
    pub(super) static LIVE_LOCAL_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static DIRECT_ROWS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static LIVE_DIRECT_GROUP: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_STAGE_DOWN: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_STACK_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_GROUP_SPLIT: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static LIVE_SPLIT: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static BALANCE_EXPERTS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static HOT_ROWS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static GROUP_QUARTERS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static GROUP_HALVES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static JOIN_PROJECTIONS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static REUSE_OUTPUTS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static PROMPT_BUFFER: std::cell::RefCell<Option<PromptBuffer>> = const {std::cell::RefCell::new(None)};
    static OUTPUTS: std::cell::Cell<Vec<[f32;2048]>> = const {std::cell::Cell::new(Vec::new())};
    pub(super) static DOWN_SUM: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static TILE_SUM: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    // [gate/up, down]. 1 reloads the input per row, 2/4 test offset widths.
    pub(super) static Q6_SEEDS: std::cell::Cell<[usize;2]> = const {std::cell::Cell::new([0;2])};
    pub(super) static Q6_TWO: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static Q6_GFNI_PACKED: std::cell::Cell<[bool; 2]> = const {std::cell::Cell::new([false; 2])};
    pub(super) static Q6_PACKED_GROUP: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_SEED_GATE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_PACKED_PF4: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_PACKED_CALLS: std::cell::Cell<[usize; 2]> = const {std::cell::Cell::new([0; 2])};
    pub(super) static Q6_GFNI_DOWN: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static TUNED_TRIPLE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static TRIPLE_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static EARLY_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static ALIGN_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static PF16_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static AHEAD_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static SCALE_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static TUNED_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static EARLY_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static ALIGN_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static PF16_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static AHEAD_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static TUNED_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static Q6_GFNI_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static Q6_SHUFFLE_DOWN: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_SPARSE_DOWN: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_ROW_GATE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_STREAM: std::cell::Cell<[bool; 2]> = const {std::cell::Cell::new([false; 2])};
    pub(super) static Q6_BLOCKS4: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    #[cfg(test)]
    static Q6_SCALES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    #[cfg(test)]
    static Q6_ALIGNED: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_FUSED: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_FOLD: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_PACKED: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_CENTERED: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static IQ4_FOLD: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static IQ4_PACK: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static IQ4_BLOCKS4: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static IQ4_PLANES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static SHARE_IQ4: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q45_COLUMNS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q45_SHARED_PLANES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q45_PLANES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q45_BLOCKS4: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static Q45_TWO: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static Q45_FOLD: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q45_LANES16: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q45_LANES32: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static Q6_LANES32: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static IQ4_LANES32: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static IQ4_LANES16: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static PANEL_MIN: std::cell::Cell<usize> = const {std::cell::Cell::new(16)};
    pub(super) static LANES16: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static ROW_CACHE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_ROUTER_TILE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_ROUTER: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static LIVE_COLUMNS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static SHARED_COLUMNS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static ROUTER_GROUPS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static PROMPT_PAR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static SHARED_TAIL: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static SIX_SPLIT: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static SIX_PIPE: std::cell::Cell<SixPipe> = const {std::cell::Cell::new(SixPipe::Off)};
    pub(super) static SIX_FINISH: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static SIX_BALANCE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static SIX_QUEUE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static EXPERT_LPT: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(super) static EXPERT_QUEUE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static IQ4_8: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static EXPERT8: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static SHARE_Q45: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static FIXED_K: std::cell::Cell<[bool; 2]> = const { std::cell::Cell::new([false; 2]) };
}

fn project_k<const N: usize>(w: &[u8], x: &[Input], y: &mut [f32]) -> bool {
    #[cfg(feature = "runtime")]
    if Q45_BLOCKS4.get() != 0 {
        match x.len() {
            8 if Q45_BLOCKS4.get() & 1 != 0 => {
                return q45::matvec_blocks4::<N, 8>(w, x.try_into().unwrap(), y)
            }
            2 if Q45_BLOCKS4.get() & 2 != 0 => {
                return q45::matvec_blocks4::<N, 2>(w, x.try_into().unwrap(), y)
            }
            _ => {}
        }
    }
    #[cfg(feature = "runtime")]
    if Q45_PLANES.get() {
        match x.len() {
            2 => return q45::matvec_planes::<N, 2, true>(w, x.try_into().unwrap(), y),
            8 => return q45::matvec_planes::<N, 8, true>(w, x.try_into().unwrap(), y),
            _ => {}
        }
    }
    #[cfg(feature = "runtime")]
    if FIXED_K.get()[usize::from(N == 176)] {
        match x.len() {
            2 => return q45::matvec_fixed::<N, 2>(w, x.try_into().unwrap(), y),
            8 => return q45::matvec_fixed::<N, 8>(w, x.try_into().unwrap(), y),
            _ => {}
        }
    }
    q45::matvec::<N>(w, x, y)
}

struct Matrix(u32, super::gguf::ExpertData);
// Four columns already fill a complete reduction in a single block.
#[cfg(feature = "runtime")]
pub(super) const PAIRED_WIDTHS: usize = (1 << 2) | (1 << 3) | (1 << 5) | (1 << 6);
#[cfg(feature = "runtime")]
fn centered_q6<const K: usize, const N: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    if matches!(N, 2 | 3 | 5 | 6) && Q6_TWO.get() & (1 << N) != 0 {
        macro_rules! paired {
            ($m:literal) => {{
                match Q6_SEEDS.get()[usize::from(K == 2)] {
                    1 => return q6::matvec_two_seeded::<K, N, $m, 0, true>(w, x, y),
                    #[cfg(test)]
                    2 => return q6::matvec_two_seeded::<K, N, $m, 2, false>(w, x, y),
                    #[cfg(test)]
                    4 => return q6::matvec_two_seeded::<K, N, $m, 4, false>(w, x, y),
                    _ => {}
                }
                q6::matvec_two_blocks::<K, N, $m>(w, x, y)
            }};
        }
        return match N {
            2 => paired!(4),
            3 => paired!(6),
            5 => paired!(10),
            6 => paired!(12),
            _ => unreachable!(),
        };
    }
    if Q6_FUSED.get() {
        if Q6_FOLD.get() {
            return q6::matvec_fused::<K, N, true>(w, x, y);
        }
        q6::matvec_fused::<K, N, false>(w, x, y)
    } else if Q6_PACKED.get() {
        #[cfg(test)]
        if Q6_FOLD.get() {
            return q6::matvec_packed_reduce::<K, N, true>(w, x, y);
        }
        q6::matvec_packed(w, x, y)
    } else {
        q6::matvec_centered(w, x, y)
    }
}

impl Matrix {
    fn apply(&self, x: &[Input], y: &mut [f32]) {
        self.apply_rows(&self.1, x, y);
    }
    fn apply_rows(&self, w: &[u8], x: &[Input], y: &mut [f32]) {
        assert!(match self.0 {
            #[cfg(feature = "runtime")]
            23 if IQ4_PLANES.get() && IQ4_BLOCKS4.get() && x.len() == 8 =>
                qrox::iq4::matvec_planes_reduce::<8, 1, true>(
                    w,
                    std::array::from_ref(x.try_into().unwrap()),
                    [y]
                ),
            #[cfg(feature = "runtime")]
            23 if IQ4_PLANES.get() && x.len() == 8 => qrox::iq4::matvec_planes::<8, 1>(
                w,
                std::array::from_ref(x.try_into().unwrap()),
                [y]
            ),
            23 => qrox::iq4::matvec(w, x, y),
            12 => project_k::<144>(w, x, y),
            13 => project_k::<176>(w, x, y),
            #[cfg(feature = "runtime")]
            14 if Q6_BLOCKS4.get() && matches!(x.len(), 2 | 8) => match x.len() {
                #[cfg(test)]
                2 if Q6_SCALES.get() => q6::matvec_blocks4_scales::<2>(w, x.try_into().unwrap(), y),
                #[cfg(test)]
                8 if Q6_SCALES.get() => q6::matvec_blocks4_scales::<8>(w, x.try_into().unwrap(), y),
                #[cfg(test)]
                8 if Q6_ALIGNED.get() =>
                    q6::matvec_blocks4_layout::<8, true>(w, x.try_into().unwrap(), y),
                2 | 8 if Q6_GFNI_PACKED.get()[usize::from(x.len() == 2)] => {
                    let mut calls = Q6_PACKED_CALLS.get();
                    calls[usize::from(x.len() == 2)] += 1;
                    Q6_PACKED_CALLS.set(calls);
                    if x.len() == 8 && Q6_SEED_GATE.get() {
                        q6::matvec_gfni_seed_gate(w, x.try_into().unwrap(), y)
                    } else if Q6_PACKED_GROUP.get() {
                        if x.len() == 8 {
                            q6::matvec_gfni_group::<8>(w, x.try_into().unwrap(), y)
                        } else {
                            q6::matvec_gfni_group::<2>(w, x.try_into().unwrap(), y)
                        }
                    } else if Q6_PACKED_PF4.get() {
                        if x.len() == 8 {
                            q6::matvec_gfni_packed_pf4::<8>(w, x.try_into().unwrap(), y)
                        } else {
                            q6::matvec_gfni_packed_pf4::<2>(w, x.try_into().unwrap(), y)
                        }
                    } else if x.len() == 8 {
                        q6::matvec_gfni_packed::<8>(w, x.try_into().unwrap(), y)
                    } else {
                        q6::matvec_gfni_packed::<2>(w, x.try_into().unwrap(), y)
                    }
                }
                8 if Q6_ROW_GATE.get() => q6::matvec::<false>(w, x, y),
                2 if Q6_GFNI_DOWN.get() => {
                    Q6_GFNI_CALLS.set(Q6_GFNI_CALLS.get() + 1);
                    q6::matvec_gfni_down(w, x.try_into().unwrap(), y)
                }
                2 if Q6_SHUFFLE_DOWN.get() => q6::matvec_shuffle_down(w, x.try_into().unwrap(), y),
                2 if Q6_SPARSE_DOWN.get() => q6::matvec_sparse_down(w, x.try_into().unwrap(), y),
                2 if Q6_STREAM.get()[1] => q6::matvec_stream::<2>(w, x.try_into().unwrap(), y),
                8 if Q6_STREAM.get()[0] => q6::matvec_stream::<8>(w, x.try_into().unwrap(), y),
                2 => q6::matvec_blocks4::<2>(w, x.try_into().unwrap(), y),
                _ => q6::matvec_blocks4::<8>(w, x.try_into().unwrap(), y),
            },
            #[cfg(feature = "runtime")]
            14 if Q6_CENTERED.get() >= 1 && matches!(x.len(), 2 | 8) => match x.len() {
                2 => centered_q6::<2, 1>(w, std::array::from_ref(x.try_into().unwrap()), [y]),
                _ => centered_q6::<8, 1>(w, std::array::from_ref(x.try_into().unwrap()), [y]),
            },
            14 => q6::matvec::<false>(w, x, y),
            _ => false,
        });
    }
}
#[cfg(feature = "runtime")]
impl Matrix {
    fn project_group<const K: usize, const R: usize>(
        &self,
        x: &[[Input; K]],
        out: &mut [[f32; R]],
        wide: bool,
    ) {
        // Finish all activation passes on a small panel while it is cache-hot.
        // Keep each dot product and its quantization blocks intact.
        const PANEL: usize = 128;
        if x.len() > 6 && R > PANEL && R.is_multiple_of(PANEL) && ROW_CACHE.get() {
            let bytes = self.1.len() / (R / PANEL);
            assert_eq!(bytes * (R / PANEL), self.1.len());
            let mut tmp = vec![[0.; PANEL]; x.len()];
            for (i, w) in self.1.chunks_exact(bytes).enumerate() {
                self.project_rows(w, x, &mut tmp, wide);
                for (dst, src) in out.iter_mut().zip(&tmp) {
                    dst[i * PANEL..(i + 1) * PANEL].copy_from_slice(src);
                }
            }
        } else {
            self.project_rows(&self.1, x, out, wide);
        }
    }
    fn project_rows<const K: usize, const R: usize>(
        &self,
        weights: &[u8],
        x: &[[Input; K]],
        out: &mut [[f32; R]],
        wide: bool,
    ) {
        let mut offset = 0;
        // Preserve six-wide passes for 9 and 10 inputs so that every
        // remaining pass has at least three inputs.
        let eight = x.len() >= 7
            && if self.0 == 23 {
                IQ4_8.get()
            } else {
                EXPERT8.get()
            };
        if q6::HAS_LANES16
            && matches!(K, 2 | 8)
            && x.len() >= 9
            && match self.0 {
                12 | 13 => Q45_LANES16.get(),
                14 => LANES16.get(),
                23 => IQ4_LANES16.get(),
                _ => false,
            }
        {
            if matches!(self.0, 12 | 13) && Q45_LANES32.get()
                || self.0 == 14 && Q6_LANES32.get()
                || self.0 == 23 && IQ4_LANES32.get()
            {
                while x.len() - offset >= 32 {
                    let end = offset + 32;
                    let src = &x[offset..end];
                    let dst = &mut out[offset..end];
                    assert!(if self.0 == 23 {
                        qrox::iq4::matvec_lanes32(weights, src, dst)
                    } else if self.0 == 14 {
                        q6::matvec_lanes32(weights, src, dst)
                    } else if self.0 == 12 {
                        q45::matvec_lanes32::<144, K, R>(weights, src, dst)
                    } else {
                        q45::matvec_lanes32::<176, K, R>(weights, src, dst)
                    });
                    offset = end;
                }
            }
            let min = PANEL_MIN.get();
            while x.len() - offset >= min {
                let end = (offset + 16).min(x.len());
                let src = &x[offset..end];
                let dst = &mut out[offset..end];
                assert!(match self.0 {
                    12 => q45::matvec_lanes16::<144, K, R>(weights, src, dst),
                    13 => q45::matvec_lanes16::<176, K, R>(weights, src, dst),
                    14 => q6::matvec_lanes16(weights, src, dst),
                    23 => qrox::iq4::matvec_lanes16(weights, src, dst),
                    _ => unreachable!(),
                });
                offset = end;
            }
        }
        if self.0 == 14 {
            if x.len() == 3 && TUNED_TRIPLE.get() && matches!(K, 2 | 8) {
                TRIPLE_CALLS.set(TRIPLE_CALLS.get() + 1);
                assert!(q6::matvec_tuned_triple(
                    weights,
                    x.first_chunk::<3>().unwrap(),
                    out.first_chunk_mut::<3>().unwrap().each_mut().map(|r| r.as_mut_slice()),
                ));
                return;
            }
            macro_rules! project_q6 {
                ($n:literal) => {{
                    let src = x[offset..].first_chunk::<$n>().unwrap();
                    let dst = out[offset..].first_chunk_mut::<$n>().unwrap();
                    assert!(
                        if $n <= 6 && Q6_CENTERED.get() >= $n && matches!(K, 2 | 8) {
                            centered_q6(weights, src, dst.each_mut().map(|r| r.as_mut_slice()))
                        } else {
                            q6::matvec_group(weights, src, dst)
                        }
                    );
                    offset += $n;
                }};
            }
            // Share each weight block across up to six activations. Split
            // seven as 4+3 so the last input need not reread the matrix alone.
            const WIDE_Q6: bool = cfg!(any(
                all(target_arch = "aarch64", target_feature = "dotprod"),
                all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512bw",
                    target_feature = "avx2"
                )
            ));
            while x.len() - offset >= 3 {
                match x.len() - offset {
                    7 if eight => project_q6!(7),
                    8 | 11.. if eight => project_q6!(8),
                    4 | 7 if WIDE_Q6 => project_q6!(4),
                    5 if WIDE_Q6 => project_q6!(5),
                    6.. if WIDE_Q6 => project_q6!(6),
                    4 => break, // Two pairs on the portable fallback.
                    _ => project_q6!(3),
                }
            }
        }
        if (matches!(self.0, 12 | 13) && SHARE_Q45.get()) || (self.0 == 23 && SHARE_IQ4.get()) {
            macro_rules! apply_shared {
                ($c:literal) => {{
                    let q = x[offset..].first_chunk::<$c>().unwrap();
                    let dst = out[offset..].first_chunk_mut::<$c>().unwrap();
                    assert!(if self.0 == 23 && IQ4_PLANES.get() && matches!(K, 2 | 8) {
                        if $c > 1 && IQ4_PACK.get() && IQ4_FOLD.get() {
                            qrox::iq4::matvec_layout::<K, $c, true, true>(
                                weights,
                                q,
                                dst.each_mut().map(|r| r.as_mut_slice()),
                            )
                        } else if IQ4_FOLD.get() {
                            qrox::iq4::matvec_planes_reduce::<K, $c, true>(
                                weights,
                                q,
                                dst.each_mut().map(|r| r.as_mut_slice()),
                            )
                        } else {
                            qrox::iq4::matvec_planes(
                                weights,
                                q,
                                dst.each_mut().map(|r| r.as_mut_slice()),
                            )
                        }
                    } else if self.0 == 23 {
                        qrox::iq4::matvec_shared::<K, R, $c>(weights, q, dst)
                    } else if K == 8
                        && matches!($c, 2 | 3 | 5 | 6)
                        && Q45_TWO.get() & (1 << $c) != 0
                    {
                        if self.0 == 12 {
                            q45::matvec_two_blocks::<144, K, R, $c, { 2 * $c }>(weights, q, dst)
                        } else {
                            q45::matvec_two_blocks::<176, K, R, $c, { 2 * $c }>(weights, q, dst)
                        }
                    } else if Q45_COLUMNS.get() {
                        if self.0 == 12 {
                            q45::matvec_bias::<144, K, R, $c, true, true>(weights, q, dst)
                        } else {
                            q45::matvec_bias::<176, K, R, $c, true, true>(weights, q, dst)
                        }
                    } else if Q45_SHARED_PLANES.get() {
                        if self.0 == 12 {
                            q45::matvec_layout::<144, K, R, $c, true, false, true>(weights, q, dst)
                        } else {
                            q45::matvec_layout::<176, K, R, $c, true, false, true>(weights, q, dst)
                        }
                    } else if Q45_FOLD.get() {
                        if self.0 == 12 {
                            q45::matvec_reduced::<144, K, R, $c, true>(weights, q, dst)
                        } else {
                            q45::matvec_reduced::<176, K, R, $c, true>(weights, q, dst)
                        }
                    } else if self.0 == 12 {
                        q45::matvec_shared::<144, K, R, $c>(weights, q, dst)
                    } else {
                        q45::matvec_shared::<176, K, R, $c>(weights, q, dst)
                    });
                    offset += $c;
                }};
            }
            while x.len() - offset >= 2 {
                match x.len() - offset {
                    7 if eight => apply_shared!(7),
                    8 | 11.. if eight => apply_shared!(8),
                    2 => apply_shared!(2),
                    3 => apply_shared!(3),
                    4 | 7 => apply_shared!(4),
                    5 => apply_shared!(5),
                    _ => apply_shared!(6),
                }
            }
        }
        if wide && (self.0 == 13 || (self.0 == 12 && (K == 2 || cfg!(target_arch = "x86_64")))) {
            macro_rules! project {
                ($c:literal) => {{
                    let q = x[offset..].first_chunk::<$c>().unwrap();
                    let dst = out[offset..].first_chunk_mut::<$c>().unwrap();
                    assert!(if self.0 == 12 {
                        q45::matvec_group::<144, K, R, $c>(weights, q, dst)
                    } else {
                        q45::matvec_group::<176, K, R, $c>(weights, q, dst)
                    });
                    offset += $c;
                }};
            }
            while x.len() - offset >= 3 {
                match x.len() - offset {
                    3 | 5 | 6 => project!(3),
                    _ => project!(4),
                }
            }
        }
        let (pairs, rem) = x[offset..].as_chunks::<2>();
        let (rows, tail) = out[offset..].as_chunks_mut::<2>();
        for (q, dst) in pairs.iter().zip(rows) {
            assert!(match self.0 {
                23 => qrox::iq4::matvec_pair(weights, q, dst),
                12 => q45::matvec_pair::<144, K, R>(weights, q, dst),
                13 => q45::matvec_pair::<176, K, R>(weights, q, dst),
                14 if Q6_CENTERED.get() >= 2 && matches!(K, 2 | 8) =>
                    centered_q6(weights, q, dst.each_mut().map(|r| r.as_mut_slice())),
                14 => q6::matvec_pair(weights, q, dst),
                _ => false,
            });
        }
        if let Some(q) = rem.first() {
            self.apply_rows(weights, q, &mut tail[0]);
        }
    }
}
#[cfg(feature = "runtime")]
#[derive(Default)]
struct GroupScratch {
    q: Vec<[Input; 8]>,
    a: Vec<[f32; 512]>,
    b: Vec<[f32; 512]>,
    h: Vec<[Input; 2]>,
    tmp: Vec<[f32; 1024]>,
}
#[cfg(feature = "runtime")]
thread_local! {
    pub(super) static BORROW_INPUTS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    #[cfg(test)]
    static INLINE_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(super) static REUSE_GROUPS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    static SCRATCH: std::cell::Cell<GroupScratch> = const {std::cell::Cell::new(GroupScratch {
        q: Vec::new(), a: Vec::new(), b: Vec::new(), h: Vec::new(), tmp: Vec::new()
    })};
}
#[cfg(feature = "runtime")]
fn paired_q6<const K: usize>(w: &[u8], q: &[[Input; K]; 2], y: [&mut [f32]; 2]) -> bool {
    if TUNED_PAIR.get() {
        TUNED_CALLS.set(TUNED_CALLS.get() + 1);
        if K == 2 && PF16_PAIR.get() {
            PF16_CALLS.set(PF16_CALLS.get() + 1);
            return q6::matvec_pair_down_pf16(w, q, y);
        }
        if K == 8 && EARLY_PAIR.get() {
            EARLY_CALLS.set(EARLY_CALLS.get() + 1);
            return q6::matvec_early_gate_pair(w, q, y);
        }
        if K == 8 && ALIGN_PAIR.get() {
            ALIGN_CALLS.set(ALIGN_CALLS.get() + 1);
            return q6::matvec_aligned_gate_pair(w, q, y);
        }
        if K == 8 && AHEAD_PAIR.get() {
            AHEAD_CALLS.set(AHEAD_CALLS.get() + 1);
            q6::matvec_pair_prefetch(w, q, y)
        } else if SCALE_PAIR.get() {
            q6::matvec_pair_scales::<K, true>(w, q, y)
        } else {
            q6::matvec_tuned_pair(w, q, y)
        }
    } else {
        q6::matvec_two_blocks::<K, 2, 4>(w, q, y)
    }
}

#[cfg(feature = "runtime")]
fn pair_rows<const K: usize, const R: usize>(
    m: &Matrix, w: &[u8], q: &[[Input; K]; 2], y: &mut [[f32; R]; 2],
    wide: bool, two: bool,
) {
    if two && m.0 == 14 {
        // Fold two adjacent Q6 blocks across both tokens in one reduction.
        assert!(paired_q6(w, q, y.each_mut().map(|r| r.as_mut_slice())));
    } else {
        m.project_rows(w, q, y, wide);
    }
}

#[cfg(feature = "runtime")]
fn local_pair(
    [gate, up, down]: &[Matrix; 3],
    q: &[[Input; 8]; 2],
    out: &mut [[f32; 2048]; 2],
    wide: bool,
    two: [bool; 2],
) {
    // While whole Experts are queued, one worker can own both tokens
    // through all three projections without nested joins or scratch copies.
    let mut a = [[0.; 512]; 2];
    let mut b = [[0.; 512]; 2];
    pair_rows(gate, &gate.1, q, &mut a, wide, two[0]);
    pair_rows(up, &up.1, q, &mut b, wide, two[0]);
    let h = std::array::from_fn(|i| {
        crate::silu::apply(&mut a[i], &b[i]);
        std::array::from_fn::<_, 2, _>(|j| quant(&a[i].as_chunks::<256>().0[j]))
    });
    pair_rows(down, &down.1, &h, out, wide, two[1]);
}

#[cfg(feature = "runtime")]
fn quarter_pair(
    [gate, up, down]: &[Matrix; 3],
    q: &[[Input; 8]; 2],
    [left, right]: &mut [[f32; 2048]; 2],
    wide: bool,
    two: [bool; 2],
    stage_down: bool,
) {
    use rayon::prelude::*;
    let h = pair_hidden::<false>(gate, up, q, wide, two[0]);
    left.par_chunks_exact_mut(512)
        .zip(right.par_chunks_exact_mut(512))
        .zip(down.1.par_chunks_exact(down.1.len() / 4))
        .for_each(|((a, b), w)| {
            pair_down(down, w, &h, a, b, wide, two[1], stage_down);
        });
}

#[cfg(feature = "runtime")]
fn pair_hidden<const BUSY: bool>(
    gate: &Matrix,
    up: &Matrix,
    q: &[[Input; 8]; 2],
    wide: bool,
    two: bool,
) -> [[Input; 2]; 2] {
    // Keep each worker's two rows local. Each hidden half owns a complete
    // quantization block, and each down task writes both final slices.
    let hidden = |half: usize| {
        let project = |m: &Matrix| {
            let size = m.1.len() / 2;
            let mut y = [[0.; 256]; 2];
            pair_rows(m, &m.1[half * size..(half + 1) * size], q, &mut y, wide, two);
            y
        };
        let (mut a, b) = if BUSY && rayon_core::current_thread_has_pending_tasks() == Some(true) {
            (project(gate), project(up))
        } else {
            rayon::join(|| project(gate), || project(up))
        };
        std::array::from_fn::<_, 2, _>(|i| {
            crate::silu::apply(&mut a[i], &b[i]);
            quant(&a[i])
        })
    };
    let (l, r) = rayon::join(|| hidden(0), || hidden(1));
    [[l[0], r[0]], [l[1], r[1]]]
}

#[cfg(feature = "runtime")]
fn pair_down(
    down: &Matrix,
    w: &[u8],
    h: &[[Input; 2]; 2],
    a: &mut [f32],
    b: &mut [f32],
    wide: bool,
    two: bool,
    stage_down: bool,
) {
    if down.0 == 14 && (two || !stage_down) {
        // Keep project_rows' kernel choice while avoiding the 4 KiB
        // staging buffer and copy for each quarter of the pair.
        assert!(if two {
            paired_q6(w, h, [a, b])
        } else if Q6_CENTERED.get() >= 2 {
            centered_q6(w, h, [a, b])
        } else {
            q6::matvec_group_rows::<2, 512, 2>(w, h, [a.try_into().unwrap(), b.try_into().unwrap()])
        });
        return;
    }
    let mut y = [[0.; 512]; 2];
    down.project_rows(w, h, &mut y, wide);
    a.copy_from_slice(&y[0]);
    b.copy_from_slice(&y[1]);
}

// All two-position experts share a single down queue. Keep the quantized
// hidden blocks alive until every quarter finishes. No reduction is split.
#[cfg(feature = "runtime")]
fn flat_two<const BUSY: bool, const QUEUE: bool>(
    groups: Vec<ExpertGroup<'_>>,
    experts: &[[Matrix; 3]],
    inputs: &[[Input; 8]],
    wide: bool,
    two: [bool; 2],
    stage_down: bool,
) {
    use rayon::prelude::*;
    enum Hidden {
        One([Input; 2]),
        Both([[Input; 2]; 2]),
    }
    let hidden: Vec<_> = if QUEUE {
        // Each ticket owns a full 256-value scale block. Both projections
        // stay on the same worker, even at the tail of the Rayon queue.
        let halves: Vec<_> = (0..2 * groups.len())
            .into_par_iter()
            .map(|ticket| {
                let g = groups[ticket / 2].0;
                let [gate, up, _] = &experts[g[0].0];
                let rows = |m: &Matrix| {
                    let n = m.1.len() / 2;
                    let start = ticket % 2 * n;
                    start..start + n
                };
                if g.len() == 1 {
                    let q = &inputs[g[0].1 / 8];
                    let mut a = [0.; 256];
                    let mut b = [0.; 256];
                    gate.apply_rows(&gate.1[rows(gate)], q, &mut a);
                    up.apply_rows(&up.1[rows(up)], q, &mut b);
                    crate::silu::apply(&mut a, &b);
                    [quant(&a); 2]
                } else {
                    let q = inputs.try_into().unwrap();
                    let mut a = [[0.; 256]; 2];
                    let mut b = [[0.; 256]; 2];
                    pair_rows(gate, &gate.1[rows(gate)], q, &mut a, wide, two[0]);
                    pair_rows(up, &up.1[rows(up)], q, &mut b, wide, two[0]);
                    std::array::from_fn(|i| {
                        crate::silu::apply(&mut a[i], &b[i]);
                        quant(&a[i])
                    })
                }
            })
            .collect();
        groups
            .iter()
            .zip(halves.chunks_exact(2))
            .map(|((g, _), h)| {
                let first = [h[0][0], h[1][0]];
                if g.len() == 1 {
                    Hidden::One(first)
                } else {
                    Hidden::Both([first, [h[0][1], h[1][1]]])
                }
            })
            .collect()
    } else {
        groups
            .par_iter()
            .map(|(g, _)| {
                let weights = &experts[g[0].0];
                if g.len() == 1 {
                    Hidden::One(split_hidden_mode::<BUSY, false>(
                        &inputs[g[0].1 / 8],
                        weights,
                    ))
                } else {
                    Hidden::Both(pair_hidden::<BUSY>(
                        &weights[0],
                        &weights[1],
                        inputs.try_into().unwrap(),
                        wide,
                        two[0],
                    ))
                }
            })
            .collect()
    };
    let mut jobs = Vec::with_capacity(groups.len() * 4);
    for ((g, dst), h) in groups.into_iter().zip(&hidden) {
        let down = &experts[g[0].0][2];
        let (first, rest) = dst.split_first_mut().unwrap();
        let mut second = rest.as_flattened_mut().chunks_exact_mut(512);
        for (w, a) in down
            .1
            .chunks_exact(down.1.len() / 4)
            .zip(first.chunks_exact_mut(512))
        {
            jobs.push((down, w, h, a, second.next()));
        }
    }
    jobs.into_par_iter().for_each(|(down, w, h, a, b)| match h {
        Hidden::One(q) => down.apply_rows(w, q, a),
        Hidden::Both(q) => pair_down(down, w, q, a, b.unwrap(), wide, two[1], stage_down),
    });
}

#[cfg(feature = "runtime")]
fn direct_down<const N: usize>(down: &Matrix, h: &[[Input; 2]], out: &mut [[f32; 2048]]) {
    use rayon::prelude::*;
    let h: &[_; N] = h.try_into().unwrap();
    let out: &mut [[f32; 2048]; N] = out.try_into().unwrap();
    DIRECT_ROWS.set(DIRECT_ROWS.get() + N);
    // Give each worker disjoint columns of every destination, keeping the
    // same weight traversal and reduction order as the contiguous kernel.
    let mut chunks = out.each_mut().map(|row| row.chunks_exact_mut(512));
    let tiles: [[&mut [f32; 512]; N]; 4] = std::array::from_fn(|_| {
        chunks.each_mut().map(|it| it.next().unwrap().try_into().unwrap())
    });
    tiles.into_par_iter().zip(down.1.par_chunks_exact(down.1.len() / 4))
        .for_each(|(rows, w)| assert!(q6::matvec_group_rows(w, h, rows)));
}
#[cfg(feature = "runtime")]
fn quarter_group(
    [gate, up, down]: &[Matrix; 3],
    q: &[[Input; 8]],
    out: &mut [[f32; 2048]],
    wide: bool,
) {
    use rayon::prelude::*;
    // Two independent 256-row blocks, each with its own activation scale.
    // Never split a reduction or let two workers unpack the same weight.
    let hidden = |half: usize| {
        let project = |m: &Matrix| {
            let size = m.1.len() / 2;
            let mut y = vec![[0.; 256]; q.len()];
            m.project_rows(&m.1[half * size..(half + 1) * size], q, &mut y, wide);
            y
        };
        let (mut a, b) = rayon::join(|| project(gate), || project(up));
        a.iter_mut()
            .zip(b)
            .map(|(row, u)| {
                crate::silu::apply(row, &u);
                quant(row)
            })
            .collect::<Vec<_>>()
    };
    let (l, r) = rayon::join(|| hidden(0), || hidden(1));
    let h: Vec<_> = l.into_iter().zip(r).map(|(a, b)| [a, b]).collect();
    if LIVE_DIRECT_GROUP.get() && down.0 == 14 && Q6_CENTERED.get() < q.len() {
        match q.len() {
            2 => return direct_down::<2>(down, &h, out),
            3 if !TUNED_TRIPLE.get() => return direct_down::<3>(down, &h, out),
            4 => return direct_down::<4>(down, &h, out),
            5 => return direct_down::<5>(down, &h, out),
            6 => return direct_down::<6>(down, &h, out),
            _ => {}
        }
    }
    let mut tmp = vec![[0.; 512]; 4 * q.len()];
    tmp.par_chunks_mut(q.len())
        .zip(down.1.par_chunks_exact(down.1.len() / 4))
        .for_each(|(y, w)| down.project_rows(w, &h, y, wide));
    for (i, row) in out.iter_mut().enumerate() {
        for (j, dst) in row.chunks_exact_mut(512).enumerate() {
            dst.copy_from_slice(&tmp[j * q.len() + i]);
        }
    }
}
#[cfg(feature = "runtime")]
fn consecutive_inputs<'a>(
    jobs: &[(usize, usize)],
    inputs: &'a [[Input; 8]],
) -> Option<&'a [[Input; 8]]> {
    // The low three bits select a router rank. Check every position:
    // callers may supply repeated or out-of-order slots.
    let start = jobs.first()?.1 / 8;
    let rows = inputs.get(start..)?.get(..jobs.len())?;
    jobs.iter()
        .enumerate()
        .all(|(i, &(_, slot))| slot / 8 == start + i)
        .then_some(rows)
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn consecutive_expert_rows_respect_router_order() {
    let inputs: Vec<_> = (0..6).map(|i| [quant(&quant_fixture(i)); 8]).collect();
    for mask in 1..64 {
        let jobs: Vec<_> = (0..6)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| (3, 8 * i + (7 - i)))
            .collect();
        let borrowed = consecutive_inputs(&jobs, &inputs);
        let start = jobs[0].1 / 8;
        assert_eq!(
            borrowed.is_some(),
            jobs.last().unwrap().1 / 8 + 1 == start + jobs.len()
        );
        if let Some(rows) = borrowed {
            assert!(std::ptr::eq(rows, &inputs[start..start + jobs.len()]));
        }
    }
    for slots in [[0, 7, 16], [16, 8, 0], [32, 40, 48]] {
        assert!(consecutive_inputs(&slots.map(|slot| (0, slot)), &inputs).is_none());
    }
}

#[cfg(feature = "runtime")]
fn group_run(
    weights: &[Matrix; 3],
    jobs: &[(usize, usize)],
    inputs: &[[Input; 8]],
    out: &mut [[f32; 2048]],
    wide: bool,
    finish: bool,
) {
    if jobs.len() == 1 {
        run(&inputs[jobs[0].1 / 8], std::slice::from_ref(weights), out);
        return;
    }
    // Keep explicit work-stealing policies intact. Only serial pairs can
    // own both activations for the whole lifetime of the projections.
    #[cfg(test)]
    if jobs.len() == 2 && INLINE_PAIR.get() && inputs.len() <= 6 && !finish
        && !GROUP_HALVES.get() && !JOIN_PROJECTIONS.get() && !matches!(HOT_ROWS.get(), 1 | 2)
    {
        let dst = out.try_into().unwrap();
        if let Some(q) = consecutive_inputs(jobs, inputs) {
            local_pair(weights, q.try_into().unwrap(), dst, wide, [false; 2]);
        } else {
            let q = [inputs[jobs[0].1 / 8], inputs[jobs[1].1 / 8]];
            local_pair(weights, &q, dst, wide, [false; 2]);
        }
        return;
    }
    let [gate, up, down] = weights;
    // A worker can re-enter group_run during join. Take ownership across both joins.
    let reuse = jobs.len() <= 30 && REUSE_GROUPS.get();
    let mut scratch = if reuse {
        SCRATCH.take()
    } else {
        GroupScratch::default()
    };
    let GroupScratch { q, a, b, h, tmp } = &mut scratch;
    let q = if BORROW_INPUTS.get() {
        consecutive_inputs(jobs, inputs)
    } else {
        None
    }
    .unwrap_or_else(|| {
        q.clear();
        q.extend(jobs.iter().map(|&(_, slot)| inputs[slot / 8]));
        q.as_slice()
    });
    if a.len() < q.len() {
        a.resize(q.len(), [0.; 512]);
        b.resize(q.len(), [0.; 512]);
    }
    let a = &mut a[..q.len()];
    let b = &mut b[..q.len()];
    let halves = finish || (GROUP_HALVES.get() && jobs.len() <= 6);
    // Expose up to a stealing worker without splitting any quantization block.
    let threshold = HOT_ROWS.get();
    let hot = threshold != 0 && jobs.len() >= threshold;
    if halves || hot || JOIN_PROJECTIONS.get() {
        rayon::join(
            || gate.project_group(q, a, wide),
            || up.project_group(q, b, wide),
        );
    } else {
        gate.project_group(q, a, wide);
        up.project_group(q, b, wide);
    }
    h.clear();
    h.reserve(q.len());
    for (row, u) in a.iter_mut().zip(b.iter()) {
        crate::silu::apply(row, u);
        let blocks = row.as_chunks::<256>().0;
        h.push([quant(&blocks[0]), quant(&blocks[1])]);
    }
    if halves {
        down_halves(down, h, out, wide, tmp);
    } else if hot {
        // Only cut between complete projection passes. Leave the final tail
        // with the right half so it keeps the original kernel selection.
        let pass = group_alignment(
            [down.0; 3],
            EXPERT8.get(),
            q6::HAS_LANES16 && LANES16.get(),
            q6::HAS_LANES16 && Q45_LANES16.get(),
        );
        let cut = h.len() / (2 * pass) * pass;
        if cut > 0 {
            let (left, right) = out.split_at_mut(cut);
            rayon::join(
                || down.project_group(&h[..cut], left, wide),
                || down.project_group(&h[cut..], right, wide),
            );
        } else {
            down.project_group(h, out, wide);
        }
    } else {
        down.project_group(h, out, wide);
    }
    if reuse {
        SCRATCH.set(scratch);
    }
}
#[cfg(feature = "runtime")]
type ExpertGroup<'a> = (&'a [(usize, usize)], &'a mut [[f32; 2048]]);

#[cfg(feature = "runtime")]
fn expert_cut(len: usize, limit: usize) -> usize {
    // A seven-position remainder is projected as 4+3. Keep this boundary
    // across task splits instead of adding a one-position matrix scan.
    if len == limit + 1 {
        limit - 2
    } else {
        limit
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn expert_cuts_preserve_six_way_passes() {
    for limit in (6..=240).step_by(6) {
        for len in limit + 1..=240 {
            let mut left = len;
            let mut passes = 0;
            while left > limit {
                let n = expert_cut(left, limit);
                assert!((2..=limit).contains(&n));
                passes += n.div_ceil(6);
                left -= n;
            }
            assert!(left >= 2);
            assert_eq!(passes + left.div_ceil(6), len.div_ceil(6));
        }
    }
}

// Align each split with complete matrix passes for gate, up and down.
// IQ4_XS and K-quants have independent eight-column switches.
#[cfg(feature = "runtime")]
fn group_alignment(kinds: [u32; 3], eight: bool, q6: bool, q45: bool) -> usize {
    let iq8 = IQ4_8.get();
    let widths = kinds.map(|k| match k {
        23 if IQ4_LANES16.get() => 16,
        23 if iq8 => 8,
        14 if q6 => 16,
        12 | 13 if q45 => 16,
        12..=14 if eight => 8,
        _ => 6,
    });
    let largest = *widths.iter().max().unwrap();
    if largest > 6 && widths.contains(&6) {
        largest * 3
    } else {
        largest
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn mixed_projection_alignment() {
    for eight in [false, true] {
        assert_eq!(group_alignment([14; 3], eight, true, false), 16);
        assert_eq!(group_alignment([23, 23, 14], eight, true, true), 48);
        assert_eq!(
            group_alignment([12, 13, 14], eight, false, true),
            if eight { 16 } else { 48 }
        );
    }
    assert_eq!(group_alignment([23, 23, 14], true, false, false), 24);
    let old = IQ4_8.replace(true);
    assert_eq!(group_alignment([23, 23, 13], false, false, false), 24);
    assert_eq!(group_alignment([23, 23, 13], true, false, false), 8);
    assert_eq!(group_alignment([23, 23, 14], true, true, false), 16);
    IQ4_8.set(old);
    let prev = IQ4_LANES16.replace(true);
    assert_eq!(group_alignment([23, 23, 13], true, false, true), 16);
    IQ4_LANES16.set(prev);
    assert_eq!(group_alignment([12, 13, 14], true, false, false), 8);
    assert_eq!(group_alignment([12, 13, 14], false, false, false), 6);
}

#[cfg(feature = "runtime")]
fn down_halves(
    down: &Matrix,
    h: &[[Input; 2]],
    out: &mut [[f32; 2048]],
    wide: bool,
    tmp: &mut Vec<[f32; 1024]>,
) {
    // Keep all activations together so splitting output rows never
    // repeats weight unpacking. Each half owns complete dot products.
    let (lo, hi) = down.1.split_at(down.1.len() / 2);
    if tmp.len() < 2 * h.len() {
        tmp.resize(2 * h.len(), [0.; 1024]);
    }
    let (left, right) = tmp[..2 * h.len()].split_at_mut(h.len());
    rayon::join(
        || down.project_rows(lo, h, left, wide),
        || down.project_rows(hi, h, right, wide),
    );
    for ((dst, l), r) in out.iter_mut().zip(left).zip(right) {
        dst[..1024].copy_from_slice(l);
        dst[1024..].copy_from_slice(r);
    }
}

#[cfg(feature = "runtime")]
fn project_six(
    groups: Vec<ExpertGroup<'_>>,
    experts: &[[Matrix; 3]],
    inputs: &[[Input; 8]],
    wide: bool,
    mode: SixPipe,
) {
    use rayon::prelude::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };
    // Two tickets per Expert. The first projection to finish leaves its
    // result for the other worker, which owns the entire down projection.
    let slots: Vec<_> = groups
        .into_iter()
        .map(|(g, dst)| {
            let q: std::borrow::Cow<'_, [[Input; 8]]> = if BORROW_INPUTS.get() {
                consecutive_inputs(g, inputs)
            } else {
                None
            }
            .map(std::borrow::Cow::Borrowed)
            .unwrap_or_else(|| {
                std::borrow::Cow::Owned(g.iter().map(|&(_, slot)| inputs[slot / 8]).collect())
            });
            (&experts[g[0].0], q, Mutex::new((None, Some(dst))))
        })
        .collect();
    let count = 2 * slots.len();
    let next = AtomicUsize::new(0);
    (0..count.min(rayon::current_num_threads()))
        .into_par_iter()
        .with_max_len(1)
        .for_each(|_| loop {
            let ticket = next.fetch_add(1, Ordering::Relaxed);
            let Some((weights, q, slot)) = slots.get(ticket / 2) else {
                break;
            };
            let kind = ticket % 2;
            let mut rows = vec![[0.; 512]; q.len()];
            weights[kind].project_group(q, &mut rows, wide);
            let (other, dst) = {
                let mut state = slot.lock().unwrap();
                let Some(other) = state.0.take() else {
                    state.0 = Some(rows);
                    continue;
                };
                (other, state.1.take().unwrap())
            };
            let (mut gate, up) = if kind == 0 {
                (rows, other)
            } else {
                (other, rows)
            };
            let h: Vec<_> = gate
                .iter_mut()
                .zip(&up)
                .map(|(a, b)| {
                    crate::silu::apply(a, b);
                    let [lo, hi] = a.as_chunks::<256>().0.first_chunk::<2>().unwrap();
                    [quant(lo), quant(hi)]
                })
                .collect();
            if mode == SixPipe::Halves
                || (mode == SixPipe::Tail && next.load(Ordering::Relaxed) >= count)
            {
                down_halves(&weights[2], &h, dst, wide, &mut Vec::new());
            } else {
                weights[2].project_group(&h, dst, wide);
            }
        });
}

#[cfg(feature = "runtime")]
fn dispatch_groups(
    mut groups: Vec<ExpertGroup<'_>>,
    experts: &[[Matrix; 3]],
    inputs: &[[Input; 8]],
    wide: bool,
    chunk: bool,
    spread: bool,
    split_live: bool,
) {
    use rayon::prelude::*;
    let balance = BALANCE_EXPERTS.get() && inputs.len() > 6;
    if chunk || balance {
        let target = (inputs.len() * 8)
            .div_ceil(6 * rayon::current_num_threads())
            .max(12);
        let original = groups.len();
        for i in 0..original {
            if !chunk && groups[i].0.len() <= target {
                continue;
            }
            let width = if chunk {
                6
            } else {
                let kinds = experts[groups[i].0[0].0].each_ref().map(|m| m.0);
                group_alignment(
                    kinds,
                    EXPERT8.get(),
                    q6::HAS_LANES16 && LANES16.get(),
                    q6::HAS_LANES16 && Q45_LANES16.get(),
                )
            };
            let limit = if chunk {
                6
            } else {
                target.next_multiple_of(width)
            };
            if groups[i].0.len() <= limit {
                continue;
            }
            let (mut g, mut dst) = std::mem::take(&mut groups[i]);
            while g.len() > limit {
                let n = match width {
                    6 => expert_cut(g.len(), limit),
                    8 if g.len() <= limit + 2 => limit - 2,
                    _ => limit,
                };
                let (rows, rest) = dst.split_at_mut(n);
                groups.push((&g[..n], rows));
                g = &g[n..];
                dst = rest;
            }
            groups[i] = (g, dst);
        }
    }
    groups.sort_unstable_by_key(|(g, _)| std::cmp::Reverse(g.len()));
    if inputs.len() == 6 && SIX_PIPE.get() != SixPipe::Off {
        return project_six(groups, experts, inputs, wide, SIX_PIPE.get());
    }
    let threshold = GROUP_QUARTERS.get();
    // Read the policy before dispatch. A stolen job may run on another worker.
    let live_parts = if split_live { LIVE_GROUP_SPLIT.get() } else { 0 };
    let busy_split = split_live && LIVE_BUSY_SPLIT.get();
    #[cfg(test)]
    let half_single = split_live && inputs.len() == 2 && LIVE_HALF_SINGLE.get();
    let down8 = split_live && LIVE_DOWN8.get();
    let split_single = split_live || (inputs.len() == 6 && SIX_SPLIT.get());
    let two = LIVE_Q6_TWO.get();
    let stage_down = LIVE_STAGE_DOWN.get();
    let stack_pair = live_parts == 4 && LIVE_STACK_PAIR.get();
    let local = stack_pair && LIVE_LOCAL_PAIR.get();
    let queue_local = if split_live { LIVE_QUEUE_LOCAL.get() } else { 0 };
    if split_live && inputs.len() == 2 && live_parts == 4 && LIVE_FLAT_TWO.get()
        && groups.iter().all(|(g, _)| consecutive_inputs(g, inputs).is_some())
    {
        if let Some(mut stats) = LIVE_EXPERT_PROFILE.get() {
            stats.flat_calls += 1;
            LIVE_EXPERT_PROFILE.set(Some(stats));
        }
        // Experimental only. Coalescing the projections regressed several
        // sharing ratios on M1. Keep production scheduling unchanged.
        #[cfg(test)]
        if busy_split {
            return flat_two::<true, false>(groups, experts, inputs, wide, two, stage_down);
        }
        #[cfg(test)]
        if LIVE_HALF_QUEUE.get() {
            return flat_two::<false, true>(groups, experts, inputs, wide, two, stage_down);
        }
        return flat_two::<false, false>(groups, experts, inputs, wide, two, stage_down);
    }
    let apply_job = |(g, dst): ExpertGroup<'_>, finish: bool| {
        let weights = &experts[g[0].0];
        // Check the executing worker, since a stolen job may have an empty
        // deque. A stale hint only changes partitioning, never ownership.
        if g.len() <= queue_local && rayon_core::current_thread_has_pending_tasks() == Some(true) {
            if let Some(q) = consecutive_inputs(g, inputs) {
                if let Some(mut stats) = LIVE_EXPERT_PROFILE.get() {
                    stats.local_groups[g.len() - 1] += 1;
                    LIVE_EXPERT_PROFILE.set(Some(stats));
                }
                if g.len() == 1 {
                    run(&q[0], std::slice::from_ref(weights), dst);
                } else {
                    local_pair(weights, q.try_into().unwrap(), dst.try_into().unwrap(), wide, two);
                }
                return;
            }
        }
        // A singleton has no other activations to share weights with.
        // Let idle workers steal disjoint rows, retaining whole Q8 blocks.
        if (split_single || finish) && g.len() == 1 {
            let q = &inputs[g[0].1 / 8];
            #[cfg(test)]
            if half_single {
                return split_rows::<2>(q, weights, &mut dst[0]);
            }
            if busy_split && !down8 {
                split_rows_mode::<4, true>(q, weights, &mut dst[0]);
            } else if down8 {
                split_rows::<8>(q, weights, &mut dst[0]);
            } else {
                split_expert(q, weights, &mut dst[0]);
            }
        } else if stack_pair && g.len() == 2 {
            let dst = dst.try_into().unwrap();
            if let Some(q) = consecutive_inputs(g, inputs) {
                quarter_pair(weights, q.try_into().unwrap(), dst, wide, two, stage_down);
            } else {
                let q = [inputs[g[0].1 / 8], inputs[g[1].1 / 8]];
                quarter_pair(weights, &q, dst, wide, two, stage_down);
            }
        } else if live_parts == 4 {
            // Keep every activation for this Expert together. Split only
            // across complete output rows, preserving one pass over weights.
            if let Some(q) = consecutive_inputs(g, inputs) {
                quarter_group(weights, q, dst, wide);
            } else {
                let q: Vec<_> = g.iter().map(|&(_, slot)| inputs[slot / 8]).collect();
                quarter_group(weights, &q, dst, wide);
            }
        } else if inputs.len() == 6 && threshold != 0 && g.len() >= threshold {
            let q: Vec<_> = g.iter().map(|&(_, slot)| inputs[slot / 8]).collect();
            quarter_group(weights, &q, dst, wide);
        } else {
            group_run(weights, g, inputs, dst, wide, finish || live_parts == 2)
        }
    };
    let apply = |job| apply_job(job, false);
    let finish = SIX_FINISH.get();
    if split_live && LIVE_SPLIT_TAIL.get() && groups.len() > rayon::current_num_threads().div_ceil(4) {
        // Count starts, not sorted indices. Work stealing can start the
        // smallest Expert before the largest one. Keep the last wave splittable.
        use std::sync::atomic::{AtomicUsize, Ordering};
        let workers = rayon::current_num_threads();
        let remaining = AtomicUsize::new(groups.len());
        groups.into_par_iter().with_max_len(1).for_each(|(g, dst)| {
            let left = remaining.fetch_sub(1, Ordering::Relaxed);
            if local && left > workers && g.len() == 2 {
                if let Some(q) = consecutive_inputs(g, inputs) {
                    local_pair(&experts[g[0].0], q.try_into().unwrap(), dst.try_into().unwrap(), wide, two);
                    return;
                }
            }
            if left > workers {
                group_run(&experts[g[0].0], g, inputs, dst, wide, false);
            } else if left > workers.div_ceil(4) && live_parts == 4 && g.len() > 1 {
                // Use two partitions for larger groups at intermediate
                // occupancy. Keep singletons on the stack-based split kernel.
                group_run(&experts[g[0].0], g, inputs, dst, wide, true);
            } else {
                apply((g, dst));
            }
        });
    } else if inputs.len() == 6 && (SIX_BALANCE.get() || finish != 0) && !SIX_QUEUE.get() {
        // Each index has exactly one consumer. The per-job mutex transfers
        // ownership of the output slice without a shared dequeue lock.
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex,
        };
        let next = AtomicUsize::new(0);
        let slots: Vec<_> = groups
            .into_iter()
            .map(|job| Mutex::new(Some(job)))
            .collect();
        let workers = rayon::current_num_threads();
        // Once the queue is nearly empty, let idle workers steal disjoint
        // rows within the last Experts. Keep earlier jobs entirely local.
        let tail = if finish == 0 {
            0
        } else {
            workers.div_ceil(finish)
        };
        (0..slots.len().min(workers))
            .into_par_iter()
            .with_max_len(1)
            .for_each(|_| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                let job = slot.lock().unwrap().take().unwrap();
                apply_job(job, slots.len() - i <= tail);
            });
    } else if inputs.len() > 6 && EXPERT_LPT.get() != 0 {
        let local = EXPERT_LPT.get() == 2;
        let n = groups.len().min(rayon::current_num_threads());
        let mut bins: Vec<_> = (0..n).map(|_| (0usize, Vec::new())).collect();
        // Largest groups first. Charge a fixed weight-read cost per eight rows.
        for job in groups {
            let (load, bin) = bins.iter_mut().min_by_key(|(load, _)| *load).unwrap();
            let rows = job.0.len();
            *load += rows + 3 * rows.div_ceil(8);
            bin.push(job);
        }
        bins.into_par_iter()
            .with_max_len(1)
            .for_each(|(_, mut bin)| {
                if local {
                    bin.sort_unstable_by_key(|(g, _)| g[0].0);
                }
                bin.into_iter().for_each(apply);
            });
    } else if (inputs.len() > 6 && EXPERT_QUEUE.get()) || (inputs.len() == 6 && SIX_QUEUE.get()) {
        // Pull the largest remaining job as soon as a worker is ready.
        // The iterator lock covers only dequeue, never the projections.
        groups.into_iter().par_bridge().for_each(apply);
    } else if spread && groups.len() > 1 {
        // Rayon recursively halves indexed ranges. Send the largest jobs
        // to the start of distinct subranges before workers steal tails.
        let mut order: Vec<_> = groups.into_iter().enumerate().collect();
        order.sort_unstable_by_key(|(rank, _)| rank.reverse_bits());
        order.into_par_iter().map(|(_, job)| job).for_each(apply);
    } else {
        groups.into_par_iter().for_each(apply);
    }
}

type Pair = Vec<[f32; 2048]>;
enum Job {
    Routed([Input; 8], Pair),
    Shared(Box<[f32; 2048]>),
}
struct Worker {
    send: std::sync::mpsc::SyncSender<Job>,
    recv: std::sync::mpsc::Receiver<Pair>,
}
fn run(q: &[Input; 8], batch: &[[Matrix; 3]], outputs: &mut [[f32; 2048]]) {
    for ([gate, up, down], y) in batch.iter().zip(outputs) {
        let (mut a, mut b) = ([0.; 512], [0.; 512]);
        #[cfg(feature = "runtime")]
        let join = JOIN_PROJECTIONS.get();
        #[cfg(not(feature = "runtime"))]
        let join = false;
        if join {
            #[cfg(feature = "runtime")]
            rayon::join(|| gate.apply(q, &mut a), || up.apply(q, &mut b));
        } else {
            gate.apply(q, &mut a);
            up.apply(q, &mut b);
        }
        crate::silu::apply(&mut a, &b);
        let h = a.as_chunks::<256>().0;
        down.apply(&[quant(&h[0]), quant(&h[1])], y);
    }
}
// Each half of gate/up feeds one complete 256-element activation block.
// Preserve its scale and reduction order even when workers steal subtrees.
#[cfg(feature = "runtime")]
fn split_hidden(q: &[Input; 8], weights: &[Matrix; 3]) -> [Input; 2] {
    split_hidden_mode::<false, false>(q, weights)
}

#[cfg(feature = "runtime")]
fn split_hidden_mode<const BUSY: bool, const HALF: bool>(q: &[Input; 8], [gate, up, _]: &[Matrix; 3]) -> [Input; 2] {
    let hidden = |half: usize| {
        let projection = |m: &Matrix| {
            let mut y = [0.; 256];
            let size = m.1.len() / 2;
            m.apply_rows(&m.1[half * size..(half + 1) * size], q, &mut y);
            y
        };
        // Recheck after stealing a half. Other experts in this worker's
        // deque already expose parallelism, so keep both projections local.
        // With two tasks, each owns one complete gate/up quantization block.
        let (mut a, b) = if HALF || (BUSY && rayon_core::current_thread_has_pending_tasks() == Some(true)) {
            (projection(gate), projection(up))
        } else {
            rayon::join(|| projection(gate), || projection(up))
        };
        crate::silu::apply(&mut a, &b);
        quant(&a)
    };
    let (l, r) = rayon::join(|| hidden(0), || hidden(1));
    [l, r]
}
#[cfg(feature = "runtime")]
fn split_expert(q: &[Input; 8], weights: &[Matrix; 3], dst: &mut [f32; 2048]) {
    split_rows::<4>(q, weights, dst);
}
#[cfg(feature = "runtime")]
fn split_rows<const PARTS: usize>(q: &[Input; 8], weights: &[Matrix; 3], dst: &mut [f32; 2048]) {
    split_rows_mode::<PARTS, false>(q, weights, dst);
}

#[cfg(feature = "runtime")]
fn split_rows_mode<const PARTS: usize, const BUSY: bool>(
    q: &[Input; 8], weights: &[Matrix; 3], dst: &mut [f32; 2048],
) {
    use rayon::prelude::*;
    const { assert!(matches!(PARTS, 2 | 4 | 8)) };
    let h = if PARTS == 2 {
        split_hidden_mode::<false, true>(q, weights)
    } else {
        split_hidden_mode::<BUSY, false>(q, weights)
    };
    let down = &weights[2];
    if PARTS == 2 {
        let (a, b) = dst.split_at_mut(1024);
        let (l, r) = down.1.split_at(down.1.len() / 2);
        rayon::join(|| down.apply_rows(l, &h, a), || down.apply_rows(r, &h, b));
        return;
    }
    if BUSY && rayon_core::current_thread_has_pending_tasks() == Some(true) {
        return down.apply(&h, dst);
    }
    dst.par_chunks_mut(2048 / PARTS)
        .zip(down.1.par_chunks_exact(down.1.len() / PARTS))
        .for_each(|(y, w)| down.apply_rows(w, &h, y));
}
// Each output strip has one owner and visits experts in router order.
// Only the quantized hidden blocks cross the synchronization point.
#[cfg(feature = "runtime")]
fn down_sum(
    q: &[Input; 8],
    experts: &[[Matrix; 3]],
    top: &[(usize, f32); 8],
    out: &mut [f32; 2048],
) {
    use rayon::prelude::*;
    const ROWS: usize = 64;
    let mut hidden = [[q[0]; 2]; 8];
    hidden
        .par_iter_mut()
        .zip(top)
        .for_each(|(h, &(id, _))| *h = split_hidden(q, &experts[id]));
    out.par_chunks_exact_mut(ROWS)
        .enumerate()
        .for_each(|(i, dst)| {
            let mut tmp = [0.; ROWS];
            for (&(id, p), h) in top.iter().zip(&hidden) {
                let down = &experts[id][2];
                let size = down.1.len() / (2048 / ROWS);
                down.apply_rows(&down.1[i * size..(i + 1) * size], h, &mut tmp);
                for (v, t) in dst.iter_mut().zip(&tmp) {
                    *v += t * p;
                }
            }
        });
}
fn execute(
    weights: &[[Matrix; 3]],
    top: &[(usize, f32); 8],
    x: &[f32; 2048],
    workers: &[Worker],
    outputs: &mut [Pair; 4],
) -> [f32; 2048] {
    let input = x.as_chunks::<256>().0;
    let q: [Input; 8] = std::array::from_fn(|i| quant(&input[i]));
    if workers.is_empty() {
        for (w, buf) in weights.as_chunks::<2>().0.iter().zip(outputs.iter_mut()) {
            run(&q, w, buf);
        }
    } else {
        for (worker, buf) in workers.iter().zip(&mut outputs[1..]) {
            worker
                .send
                .send(Job::Routed(q, std::mem::take(buf)))
                .unwrap();
        }
        run(&q, &weights[..2], &mut outputs[0]);
        for (worker, buf) in workers.iter().zip(&mut outputs[1..]) {
            *buf = worker.recv.recv().unwrap();
        }
    }
    // Preserve summation order even when workers complete out of order.
    let mut out = [0.; 2048];
    for (y, &(_, p)) in outputs.iter().flatten().zip(top) {
        for (v, t) in out.iter_mut().zip(y) {
            *v += t * p;
        }
    }
    out
}
pub(super) fn load_router(
    r: &mut (impl Read + Seek),
    idx: &Index,
    layer: u32,
) -> io::Result<Vec<f32>> {
    let (_, data) = idx.load(
        r,
        &format!("blk.{layer}.ffn_gate_inp.weight"),
        None,
        [2048, 256, 1, 1],
    )?;
    let router: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    Ok(router)
}
fn load_expert(
    r: &mut (impl Read + Seek),
    idx: &Index,
    layer: u32,
    id: usize,
) -> io::Result<[Matrix; 3]> {
    let mut read = |part: &str, cols, rows| {
        idx.expert_data(
            r,
            &format!("blk.{layer}.ffn_{part}_exps.weight"),
            id as u64,
            [cols, rows, 256, 1],
        )
        .map(|(k, w)| Matrix(k, w))
    };
    Ok([
        read("gate", 2048, 512)?,
        read("up", 2048, 512)?,
        read("down", 512, 2048)?,
    ])
}
// Hold a small destination tile in registers across all eight Experts.
// The slot order matters for FP32 even after jobs were sorted by Expert.
#[cfg(feature = "runtime")]
fn tile_sum(out: &mut [f32; 2048], rows: [&[f32; 2048]; 8], top: &[(usize, f32); 8]) {
    for (i, dst) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let mut acc = [0.; 16];
        for j in 0..8 {
            let src = &rows[j].as_chunks::<16>().0[i];
            for k in 0..16 {
                acc[k] += src[k] * top[j].1;
            }
        }
        *dst = acc;
    }
}

pub struct Layer {
    #[cfg(feature = "runtime")]
    pub parallel_router: bool,
    #[cfg(feature = "runtime")]
    pub tiled_router: bool,
    #[cfg(feature = "runtime")]
    pub paired_router: bool,
    #[cfg(feature = "runtime")]
    pub split_experts: bool,
    #[cfg(feature = "runtime")]
    pub wide_q45: bool,
    #[cfg(feature = "runtime")]
    pub chunk_groups: bool,
    #[cfg(feature = "runtime")]
    pub spread_groups: bool,
    #[cfg(all(unix, feature = "runtime"))]
    pub prefetch: bool,
    router: Router,
    pub(super) shared: super::shared::Shared,
    experts: Vec<[Matrix; 3]>,
}
// Stable scatter preserves the slot tie-break of sorting (expert, slot).
// Produce the inverse permutation in the same pass as the sorted jobs.
#[cfg(feature = "runtime")]
fn bucket_jobs(top: &[[(usize, f32); 8]], jobs: &mut [(usize, usize)], index: &mut [usize]) {
    let mut cursor = [0usize; 256];
    for &(expert, _) in top.as_flattened() {
        cursor[expert] += 1;
    }
    let mut start = 0;
    for pos in &mut cursor {
        let count = *pos;
        *pos = start;
        start += count;
    }
    for (slot, &(expert, _)) in top.as_flattened().iter().enumerate() {
        let pos = &mut cursor[expert];
        jobs[*pos] = (expert, slot);
        index[slot] = *pos;
        *pos += 1;
    }
}

#[cfg(feature = "runtime")]
fn sort_jobs(top: &[[(usize, f32); 8]], jobs: &mut [(usize, usize)], index: &mut [usize]) {
    for (i, job) in jobs.iter_mut().enumerate() {
        *job = (top[i / 8][i % 8].0, i);
    }
    jobs.sort_unstable();
    for (j, &(_, slot)) in jobs.iter().enumerate() {
        index[slot] = j;
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn bucket_dispatch_preserves_experts_and_slots() {
    let data = include_bytes!("../../../profiles/m1-qwen4/six.routes");
    for n in [1, 2, 3, 4, 5, 6, 12, 30, 60, 119, 120, 239, 240, 476, 480] {
        for ids in [data.as_slice(), &[255], &[0, 255, 0, 1]] {
            let top: Vec<_> = (0..n)
                .map(|r| std::array::from_fn(|i| (ids[(8 * r + i) % ids.len()] as usize, 1.)))
                .collect();
            let mut jobs = vec![(usize::MAX, usize::MAX); 8 * n];
            let mut index = vec![usize::MAX; 8 * n];
            bucket_jobs(&top, &mut jobs, &mut index);
            assert!(jobs.windows(2).all(|w| w[0] < w[1]));
            for (slot, &(id, _)) in top.as_flattened().iter().enumerate() {
                assert_eq!(jobs[index[slot]], (id, slot));
            }
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "CPU timings for scheduling recorded expert routes"]
fn profile_job_order() {
    use std::hint::black_box;
    for n in [1, 2, 3, 4, 5, 6, 12, 30, 60, 120, 240, 480] {
        let (data, stride): (&[u8], usize) = if n <= 6 {
            (include_bytes!("../../../profiles/m1-qwen4/six.routes"), 6)
        } else {
            (
                include_bytes!("../../../profiles/m1-qwen4/ledger.routes"),
                512,
            )
        };
        let top: Vec<_> = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|row| row.map(|id| (id as usize, 1.)))
            .collect();
        let mut jobs = [vec![(0, 0); n * 8], vec![(0, 0); n * 8]];
        let mut index = [vec![0; n * 8], vec![0; n * 8]];
        let mut samples = [vec![], vec![]];
        let repeats = 1 + 768 / n;
        for round in 0..69 {
            for i in 0..2 {
                let m = (i + round) % 2;
                let now = std::time::Instant::now();
                for j in 0..repeats {
                    let record = (round * 7919 + j) % (top.len() / stride);
                    let start = record * stride + (round + j) % (stride - n + 1);
                    let rows = black_box(&top[start..start + n]);
                    if m == 0 {
                        sort_jobs(rows, &mut jobs[m], &mut index[m]);
                    } else {
                        bucket_jobs(rows, &mut jobs[m], &mut index[m]);
                    }
                    black_box((&jobs[m], &index[m]));
                }
                if round >= 6 {
                    samples[m].push(now.elapsed().as_nanos() / repeats as u128);
                }
            }
            assert_eq!(jobs[0], jobs[1]);
            assert_eq!(index[0], index[1]);
        }
        let [sort, bucket] = samples.map(|mut s| {
            s.sort_unstable();
            s[s.len() / 2]
        });
        eprintln!("job_order n={n} sort_ns={sort} bucket_ns={bucket}");
    }
}

impl Layer {
    #[cfg(feature = "runtime")]
    pub fn compact_router(&mut self, enable: bool) -> bool {
        self.router.compact(enable)
    }
    #[cfg(feature = "runtime")]
    fn choose<const N: usize>(&self, x: [&[f32; 2048]; N]) -> [[(usize, f32); 8]; N] {
        use rayon::prelude::*;
        if self.tiled_router || matches!(self.router, Router::Compact(_)) {
            let mut t = [[(0, 0.); 8]; N];
            assert_eq!(N % 6, 0);
            let route_group = |group: &[&[f32; 2048]; 6]| match &self.router {
                Router::Compact(w) if self.paired_router => {
                    #[cfg(target_arch = "x86_64")]
                    {
                        paired_router::<8>(w, *group)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        compact_six(w, *group)
                    }
                }
                Router::Compact(w) => compact_six(w, *group),
                Router::Full(w) => route_tile::<1, 6>(w, *group),
            };
            // Make all six-position tiles stealable before waiting on their
            // router rows. The indexed zip preserves each token's output slot.
            let dst = t.as_chunks_mut::<6>().0;
            let groups = x.as_chunks::<6>().0;
            if N >= 12 && ROUTER_GROUPS.get() {
                dst.par_iter_mut()
                    .zip(groups.par_iter())
                    .for_each(|(d, g)| *d = route_group(g));
            } else {
                for (d, g) in dst.iter_mut().zip(groups) {
                    *d = route_group(g);
                }
            }
            t
        } else if self.parallel_router {
            let Router::Full(w) = &self.router else {
                unreachable!()
            };
            route_rows(w, x)
        } else {
            let mut t = [[(0, 0.); 8]; N];
            t.par_iter_mut()
                .zip(x.par_iter())
                .for_each(|(d, a)| *d = self.router.one(a));
            t
        }
    }
    // Hint only the selected weight ranges, in projection order. Failed
    // advice never affects the ordinary demand-paged computation.
    #[cfg(all(unix, feature = "runtime"))]
    fn prefetch_experts(&self, ids: impl Iterator<Item = usize> + Clone) {
        for projection in 0..3 {
            for id in ids.clone() {
                if let super::gguf::ExpertData::Mapped(map, range) = &self.experts[id][projection].1
                {
                    let _ = map.advise_range(memmap2::Advice::WillNeed, range.start, range.len());
                }
            }
        }
    }

    pub fn load(r: &mut (impl Read + Seek), idx: &Index, layer: u32) -> io::Result<Self> {
        Ok(Self {
            #[cfg(feature = "runtime")]
            parallel_router: false,
            #[cfg(feature = "runtime")]
            tiled_router: false,
            #[cfg(feature = "runtime")]
            paired_router: false,
            #[cfg(feature = "runtime")]
            split_experts: false,
            #[cfg(feature = "runtime")]
            wide_q45: false,
            #[cfg(feature = "runtime")]
            chunk_groups: false,
            #[cfg(feature = "runtime")]
            spread_groups: false,
            #[cfg(all(unix, feature = "runtime"))]
            prefetch: false,
            router: Router::Full(load_router(r, idx, layer)?),
            shared: super::shared::Shared::load(idx, r, layer)?,
            experts: (0..256)
                .map(|id| load_expert(r, idx, layer, id))
                .collect::<io::Result<_>>()?,
        })
    }
    #[cfg(feature = "runtime")]
    fn routed(&self, x: &[f32; 2048], q: &[Input; 8], out: &mut [f32; 2048]) {
        let top = match &self.router {
            Router::Full(w) if self.tiled_router => route_tile::<4, 1>(w, [x])[0],
            Router::Full(w) if self.parallel_router => route_rows(w, [x])[0],
            _ => self.router.one(x),
        };
        // Keep scalar events distinct from grouped route replay files.
        // Like grouped IDs, these can reveal information about the input.
        static TRACE_SCALAR: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("QROX_TRACE_SCALAR_ROUTES").as_deref() == Ok("1")
        });
        if *TRACE_SCALAR {
            eprintln!("scalar_route ids={:?}", top.map(|(id, _)| id));
        }
        #[cfg(all(unix, feature = "runtime"))]
        if self.prefetch {
            self.prefetch_experts(top.iter().map(|v| v.0));
        }
        if DOWN_SUM.get() {
            return down_sum(q, &self.experts, &top, out);
        }
        self.combine_experts(q, &top, out);
    }
    #[cfg(feature = "runtime")]
    fn combine_experts(&self, q: &[Input; 8], top: &[(usize, f32); 8], out: &mut [f32; 2048]) {
        use rayon::prelude::*;
        // Take ownership before starting nested Rayon jobs. Every projection
        // overwrites all rows, even when a larger grouped buffer was cached.
        let reuse = REUSE_OUTPUTS.get();
        let mut buf = if reuse { OUTPUTS.take() } else { Vec::new() };
        if buf.len() < 8 {
            buf = vec![[0.; 2048]; 8];
        }
        let outputs = &mut buf[..8];
        outputs
            .par_iter_mut()
            .zip(top.par_iter())
            .for_each(|(dst, &(id, _))| {
                if self.split_experts {
                    return split_expert(q, &self.experts[id], dst);
                }
                run(
                    q,
                    std::slice::from_ref(&self.experts[id]),
                    std::slice::from_mut(dst),
                )
            });
        if TILE_SUM.get() {
            tile_sum(out, std::array::from_fn(|j| &outputs[j]), top);
        } else {
            // Reduce in router order to preserve floating-point results.
            for (y, (_, p)) in outputs.iter().zip(top) {
                for (v, t) in out.iter_mut().zip(y) {
                    *v += t * p
                }
            }
        }
        if reuse {
            OUTPUTS.set(buf);
        }
    }
    #[cfg(feature = "runtime")]
    fn expert_jobs<const J: usize>(
        &self,
        top: &[[(usize, f32); 8]],
        inputs: &[[Input; 8]],
    ) -> Vec<[f32; 2048]> {
        self.run_jobs::<J>(top, inputs, J)
    }
    #[cfg(feature = "runtime")]
    #[inline]
    fn run_jobs<const J: usize>(
        &self,
        top: &[[(usize, f32); 8]],
        inputs: &[[Input; 8]],
        count: usize,
    ) -> Vec<[f32; 2048]> {
        use rayon::prelude::*;
        assert_eq!(count, top.len() * 8);
        assert!(count <= J);
        assert_eq!(inputs.len(), top.len());
        // Only grouped_live uses the 48-slot array with a partial tile.
        let live = J == 48 && (2..=5).contains(&inputs.len());
        // A full tile also runs during prefill. Count it only inside the
        // verifier, without changing split dispatch for partial tiles.
        let timing = (J == 48 && LIVE_EXPERT_PROFILE.get().is_some()
            && (live || (inputs.len() == 6 && LIVE_TRAFFIC.with_borrow(|t| {
                t.as_ref().is_some_and(|t| t.1.load(std::sync::atomic::Ordering::Relaxed))
            }))))
            .then(Instant::now);

        let mut slots = [(0, 0); J];
        let jobs = &mut slots[..count];
        let mut index = [0; J];
        // A single top-eight list is cheaper to sort than scanning 256 counts.
        if top.len() >= 2 {
            bucket_jobs(top, jobs, &mut index[..count]);
        } else {
            sort_jobs(top, jobs, &mut index[..count]);
        }
        #[cfg(unix)]
        if self.prefetch {
            self.prefetch_experts(
                jobs.iter()
                    .enumerate()
                    .filter(|(i, j)| *i == 0 || jobs[i - 1].0 != j.0)
                    .map(|(_, j)| j.0),
            );
        }
        // Every down projection overwrites its complete row. Take ownership
        // before entering Rayon so a nested job on this worker cannot alias it.
        let reuse = REUSE_OUTPUTS.get();
        let large = reuse && top.len() >= 120;
        let mut buf = if large {
            take_prompt()
        } else if reuse {
            OUTPUTS.take()
        } else {
            Vec::new()
        };
        if buf.len() < count {
            buf = vec![[0.; 2048]; count];
        }
        let mut rest = &mut buf[..count];
        let mut groups = Vec::with_capacity(count);
        for group in jobs.chunk_by(|a, b| a.0 == b.0) {
            let (dst, tail) = rest.split_at_mut(group.len());
            rest = tail;
            groups.push((group, dst));
        }
        static ROUTES: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("QROX_TRACE_ROUTES").as_deref() == Ok("1"));
        // Local replay only. Route IDs can reveal information about the prompt.
        static TRACE_IDS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("QROX_TRACE_ROUTE_IDS").as_deref() == Ok("1")
        });
        if *TRACE_IDS {
            let size: usize = self.experts[0].iter().map(|m| m.1.len()).sum();
            let ids: Vec<_> = top.iter().flatten().map(|&(id, _)| id).collect();
            eprintln!("route_ids bytes={size} ids={ids:?}");
        }
        if *ROUTES {
            // Each projection has the same number of weights. Count matrices
            // by GGML type and number of activations sharing the Expert.
            let mut hist: [Vec<u16>; 4] = std::array::from_fn(|_| vec![0; top.len() + 1]);
            for (g, _) in &groups {
                for m in &self.experts[g[0].0] {
                    let i = match m.0 {
                        12 => 0,
                        13 => 1,
                        14 => 2,
                        23 => 3,
                        _ => unreachable!(),
                    };
                    hist[i][g.len()] += 1;
                }
            }
            for (kind, bins) in [12, 13, 14, 23].into_iter().zip(hist) {
                if bins.iter().any(|&n| n > 0) {
                    eprintln!(
                        "routes={} kind={kind} bins={:?}",
                        top.len(),
                        &bins[1..=top.len()]
                    );
                }
            }
        }
        // Compare pair-kernel invocations on identical router decisions.
        static TRACE: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("QROX_TRACE_FFN30").as_deref() == Ok("1"));
        if count >= 240 && *TRACE {
            let mut six = 0;
            let mut wide = 0;
            for (group, _) in &groups {
                six += group
                    .chunk_by(|a, b| a.1 / 48 == b.1 / 48)
                    .map(|g| g.len().div_ceil(2))
                    .sum::<usize>();
                wide += group.len().div_ceil(2);
            }
            eprintln!("expert_passes six={six} wide={wide}");
        }
        let profile = if let Some(begin) = timing {
            let setup = begin.elapsed();
            let singles = groups.iter().filter(|(g, _)| g.len() == 1).count();
            let mut unique = 0u64;
            let mut separate = 0u64;
            let mut pair_bytes = [[0u64; 2]; 3];
            let mut q5_pair_extra = 0;
            let mut first_use = [0; 6];
            for (g, _) in &groups {
                let mut bytes = 0;
                for (i, m) in self.experts[g[0].0].iter().enumerate() {
                    let size = m.1.len() as u64;
                    bytes += size;
                    if m.0 == 13 {
                        q5_pair_extra += size * ((g.len() - 1) / 2) as u64;
                    }
                    if inputs.len() == 2 {
                        let kind = if m.0 == 14 { usize::from(i == 2) } else { 2 };
                        pair_bytes[kind][g.len() - 1] += size;
                    }
                }
                // Both job sorters order slots within each expert.
                first_use[g[0].1 / 8] += bytes;
                unique += bytes;
                separate += bytes * g.len() as u64;
            }
            LIVE_TRAFFIC.with_borrow(|traffic| {
                if let Some(t) = traffic {
                    t.record(first_use);
                }
            });
            Some((groups.len(), singles, unique, separate, pair_bytes, q5_pair_extra, setup, Instant::now()))
        } else {
            None
        };
        let tune = if live && inputs.len() == 2 && (8..=16).contains(&groups.len()) {
            pair_tune::TUNER.with_borrow(Clone::clone).and_then(|tuner| {
                let [gate, up, down] = &self.experts[groups[0].0[0].0];
                (matches!(gate.0, 13 | 14) && up.0 == gate.0 && down.0 == 14)
                    .then_some((tuner, gate.0, 16 - groups.len()))
            })
        } else {
            None
        };
        let dispatch = |split| dispatch_groups(
            groups, &self.experts, inputs, self.wide_q45,
            self.chunk_groups && count > 48, self.spread_groups, split,
        );
        if let Some((tuner, gate, shared)) = tune {
            tuner.run(gate, shared, dispatch);
        } else {
            dispatch((live && LIVE_SPLIT.get()) || (J == 48 && inputs.len() == 6 &&
                FULL_SPLIT.with_borrow(|flag| flag.as_ref().is_some_and(|f|
                    f.load(std::sync::atomic::Ordering::Relaxed)))));
        }
        let profile = profile.map(|stats| (stats, Instant::now()));
        let mut out = vec![[0.; 2048]; top.len()];
        out.par_iter_mut().enumerate().for_each(|(i, row)| {
            if TILE_SUM.get() {
                return tile_sum(
                    row,
                    std::array::from_fn(|j| &buf[index[i * 8 + j]]),
                    &top[i],
                );
            }
            for (j, &(_, p)) in top[i].iter().enumerate() {
                for (v, t) in row.iter_mut().zip(&buf[index[i * 8 + j]]) {
                    *v += t * p;
                }
            }
        });
        if large {
            return_prompt(buf);
        } else if reuse {
            OUTPUTS.set(buf);
        }
        if let Some(((distinct, singles, unique, separate, pair_bytes, q5_pair_extra, setup, start), end)) = profile {
            let elapsed = end.duration_since(start);
            let reduce = end.elapsed();
            let mut stats = LIVE_EXPERT_PROFILE.get().unwrap();
            stats.calls += 1;
            stats.routes += count;
            stats.groups += distinct;
            stats.singletons += singles;
            for (dst, src) in stats.pair_bytes.iter_mut().zip(pair_bytes) {
                dst[0] += src[0];
                dst[1] += src[1];
            }
            let width = &mut stats.widths[inputs.len() - 2];
            width.calls += 1;
            width.unique += unique;
            width.separate += separate;
            width.q5_pair_extra += q5_pair_extra;
            width.setup += setup;
            width.dispatch += elapsed;
            width.reduce += reduce;
            stats.dispatch += elapsed;
            LIVE_EXPERT_PROFILE.set(Some(stats));
        }
        out
    }

    #[cfg(feature = "runtime")]
    fn merge_shared(out: &mut [[f32; 2048]], shared: Vec<Vec<[f32; 6]>>) {
        use rayon::prelude::*;
        let add = |(rows, values): (&mut [[f32; 2048]], Vec<[f32; 6]>)| {
            for (i, dst) in rows.iter_mut().enumerate() {
                for (v, row) in dst.iter_mut().zip(&values) {
                    *v += row[i];
                }
            }
        };
        if out.len() >= 120 && PROMPT_PAR.get() {
            out.par_chunks_exact_mut(6)
                .zip(shared.into_par_iter())
                .for_each(add);
        } else {
            out.chunks_exact_mut(6).zip(shared).for_each(add);
        }
    }

    // Keep the final partial prompt tile together. Never pad the router
    // or materialize dummy expert activations for missing positions.
    #[cfg(feature = "runtime")]
    pub fn grouped_tail(&self, x: &[&[f32; 2048]]) -> Vec<[f32; 2048]> {
        use rayon::prelude::*;
        assert!(!x.is_empty() && x.len() <= 480);
        let (chunks, tail) = x.as_chunks::<6>();
        let columns = SHARED_COLUMNS.get();
        let overlap = (columns || SHARED_TAIL.get()) && !tail.is_empty();
        let (mut out, (shared, extra)) = rayon::join(
            || {
                let mut top = Vec::with_capacity(x.len());
                if x.len() >= 120 && PROMPT_PAR.get() {
                    // Keep six-wide arithmetic and the original token order.
                    top.resize(chunks.len() * 6, [(0, 0.); 8]);
                    top.par_chunks_exact_mut(6)
                        .zip(chunks.par_iter())
                        .for_each(|(dst, group)| {
                            dst.copy_from_slice(&self.choose(*group));
                        });
                } else {
                    for group in chunks {
                        top.extend(self.choose(*group));
                    }
                }
                top.extend(tail.iter().map(|a| self.router.one(a)));
                let inputs: Vec<[Input; 8]> = x
                    .par_iter()
                    .map(|a| std::array::from_fn(|i| quant(&a.as_chunks::<256>().0[i])))
                    .collect();
                if x.len() > 240 {
                    self.run_jobs::<3840>(&top, &inputs, x.len() * 8)
                } else {
                    self.run_jobs::<1920>(&top, &inputs, x.len() * 8)
                }
            },
            || {
                let full = || {
                    chunks
                        .par_iter()
                        .map(|group| self.shared.project6(*group))
                        .collect::<Vec<_>>()
                };
                if overlap {
                    rayon::join(full, || {
                        if columns {
                            if let Some(rows) = self.shared.tail(tail) {
                                return rows;
                            }
                        }
                        tail.par_iter()
                            .map(|a| {
                                let mut row = [0.; 2048];
                                self.shared.add(a, &mut row);
                                row
                            })
                            .collect::<Vec<_>>()
                    })
                } else {
                    (full(), Vec::new())
                }
            },
        );
        Self::merge_shared(&mut out, shared);
        let rest = &mut out[chunks.len() * 6..];
        if overlap {
            for (row, values) in rest.iter_mut().zip(extra) {
                for (v, value) in row.iter_mut().zip(values) {
                    *v += value;
                }
            }
        } else {
            for (row, a) in rest.iter_mut().zip(tail) {
                self.shared.add(a, row);
            }
        }
        out
    }

    #[cfg(feature = "runtime")]
    pub fn grouped_many<const N: usize, const J: usize>(
        &self,
        x: [&[f32; 2048]; N],
    ) -> Vec<[f32; 2048]> {
        use rayon::prelude::*;
        assert!(N % 6 == 0 && N <= 480 && J == N * 8);
        let (mut out, shared) = rayon::join(
            || {
                let top = self.choose(x);
                let inputs: Vec<[Input; 8]> = x
                    .par_iter()
                    .map(|a| std::array::from_fn(|i| quant(&a.as_chunks::<256>().0[i])))
                    .collect();
                self.expert_jobs::<J>(&top, &inputs)
            },
            || {
                x.par_chunks_exact(6)
                    .map(|chunk| self.shared.project6(chunk.try_into().unwrap()))
                    .collect::<Vec<_>>()
            },
        );
        Self::merge_shared(&mut out, shared);
        out
    }

    #[cfg(feature = "runtime")]
    // Never fetch expert weights for padding. Return rows in live lane order.
    pub fn grouped_live(&self, x: [&[f32; 2048]; 6], live: &[usize]) -> Vec<[f32; 2048]> {
        let short = LIVE_ROUTER.get();
        let tiled = LIVE_ROUTER_TILE.get();
        let route = || {
            let start = LIVE_EXPERT_PROFILE.get().map(|_| std::time::Instant::now());
            let selected = match live {
                #[cfg(target_arch = "x86_64")]
                [a, b] if short && tiled && self.paired_router => match &self.router {
                    Router::Full(w) => route_pair::<4>(w, [x[*a], x[*b]]).to_vec(),
                    Router::Compact(_) => self.router.live(x, &[*a, *b], tiled),
                },
                [a, b] if short => self.router.live(x, &[*a, *b], tiled),
                [a, b, c] if short => self.router.live(x, &[*a, *b, *c], tiled),
                [a, b, c, d] if short => self.router.live(x, &[*a, *b, *c, *d], tiled),
                [a, b, c, d, e] if short => self.router.live(x, &[*a, *b, *c, *d, *e], tiled),
                _ => {
                    let top = self.choose(x);
                    live.iter().map(|&i| top[i]).collect()
                }
            };
            (selected, start.map(|t| t.elapsed()))
        };
        let routed = |selected: Vec<[(usize, f32); 8]>| {
            let inputs: Vec<_> = live
                .iter()
                .map(|&i| std::array::from_fn(|j| quant(&x[i].as_chunks::<256>().0[j])))
                .collect();
            self.run_jobs::<48>(&selected, &inputs, live.len() * 8)
        };
        if LIVE_COLUMNS.get() && (2..=5).contains(&live.len()) {
            // Both branches can run nested Rayon jobs. Time their completions
            // against one clock, without adding overlapping worker durations.
            let order = LIVE_JOIN.get();
            // Keep the down projection interleaved until the routed sum is ready.
            // This avoids a second 16/24 KiB allocation and a full transpose.
            enum SharedOutput {
                Rows(Vec<[f32; 2048]>),
                Pair(Vec<[f32; 2]>),
                Triple(Vec<[f32; 3]>),
            }
            let direct = LIVE_DIRECT_ADD.get();
            let fuse = LIVE_SHARED_ROWS.get();
            let start = LIVE_EXPERT_PROFILE.get().map(|_| std::time::Instant::now());
            // Let all workers finish the router before scheduling shared
            // weights. Include that serial prefix in the wall clock.
            let early = matches!(order, LiveJoin::RouterFirst).then(route);
            let routed_job = || {
                let (selected, router_time) = early.unwrap_or_else(route);
                (routed(selected), start.map(|t| t.elapsed()), router_time)
            };
            let shared_job = || {
                let mut rows = [x[0]; 6];
                for (row, &i) in rows.iter_mut().zip(live) {
                    *row = x[i];
                }
                let begin = start.map(|t| t.elapsed());
                let out = match live.len() {
                    2 if direct => SharedOutput::Pair(self.shared.live_columns([rows[0], rows[1]], fuse)),
                    3 if direct => SharedOutput::Triple(self.shared.live_columns([rows[0], rows[1], rows[2]], fuse)),
                    n => SharedOutput::Rows(self.shared.tail_rows(&rows[..n], fuse).unwrap()),
                };
                (out, begin, start.map(|t| t.elapsed()))
            };
            let ((mut out, routed_end, router_time), (shared, begin, shared_end)) = match order {
                LiveJoin::Routed | LiveJoin::RouterFirst => rayon::join(routed_job, shared_job),
                LiveJoin::Shared => {
                    let (s, r) = rayon::join(shared_job, routed_job);
                    (r, s)
                }
                LiveJoin::Serial => (routed_job(), shared_job()),
            };
            if let Some(start) = start {
                let elapsed = start.elapsed();
                let mut stats = LIVE_EXPERT_PROFILE.get().unwrap();
                let r = routed_end.unwrap();
                let s = shared_end.unwrap();
                stats.shared_calls += 1;
                stats.shared += s - begin.unwrap();
                stats.router_time += router_time.unwrap();
                stats.join_wall += elapsed;
                stats.shared_tail += s.saturating_sub(r);
                stats.routed_tail += r.saturating_sub(s);
                stats.shared_last += usize::from(s > r);
                LIVE_EXPERT_PROFILE.set(Some(stats));
            }
            match (shared, out.as_mut_slice()) {
                (SharedOutput::Pair(values), [a, b]) => {
                    for (i, &[x, y]) in values.iter().enumerate() {
                        a[i] += x;
                        b[i] += y;
                    }
                }
                (SharedOutput::Triple(values), [a, b, c]) => {
                    for (i, &[x, y, z]) in values.iter().enumerate() {
                        a[i] += x;
                        b[i] += y;
                        c[i] += z;
                    }
                }
                (SharedOutput::Rows(values), dst) => {
                    for (row, src) in dst.iter_mut().zip(&values) {
                        for (v, y) in row.iter_mut().zip(src) {
                            *v += y;
                        }
                    }
                }
                _ => unreachable!(),
            }
            return out;
        }
        let (mut out, shared) = rayon::join(|| routed(route().0), || self.shared.project6(x));
        for (dst, &i) in out.iter_mut().zip(live) {
            for (v, row) in dst.iter_mut().zip(&shared) {
                *v += row[i];
            }
        }
        out
    }
    #[cfg(feature = "runtime")]
    pub fn grouped(&self, x: [&[f32; 2048]; 6]) -> Vec<[f32; 2048]> {
        let (mut out, shared) = rayon::join(
            || {
                let top = self.choose(x);
                let inputs = x.map(|a| std::array::from_fn(|i| quant(&a.as_chunks::<256>().0[i])));
                self.expert_jobs::<48>(&top, &inputs)
            },
            || self.shared.project6(x),
        );
        for (i, dst) in out.iter_mut().enumerate() {
            for (v, row) in dst.iter_mut().zip(&shared) {
                *v += row[i];
            }
        }
        out
    }
    #[cfg(feature = "runtime")]
    pub fn step6(&self, x: [&[f32; 2048]; 6]) -> Vec<[f32; 2048]> {
        use rayon::prelude::*;
        let mut out = vec![[0.; 2048]; 6];
        let (_, shared) = rayon::join(
            || {
                out.par_iter_mut().zip(x.par_iter()).for_each(|(dst, x)| {
                    let input = x.as_chunks::<256>().0;
                    let q = std::array::from_fn(|i| quant(&input[i]));
                    self.routed(x, &q, dst);
                })
            },
            || self.shared.project6(x),
        );
        for (i, dst) in out.iter_mut().enumerate() {
            for (v, row) in dst.iter_mut().zip(&shared) {
                *v += row[i];
            }
        }
        out
    }
    #[cfg(feature = "runtime")]
    pub fn step_independent(&self, x: &[f32; 2048]) -> [f32; 2048] {
        let input = x.as_chunks::<256>().0;
        let q = std::array::from_fn(|i| quant(&input[i]));
        let mut out = [0.; 2048];
        self.routed(x, &q, &mut out);
        self.shared.add(x, &mut out);
        out
    }
    pub fn step(&self, x: &[f32; 2048]) -> [f32; 2048] {
        let input = x.as_chunks::<256>().0;
        let q = std::array::from_fn(|i| quant(&input[i]));
        let mut out = [0.; 2048];
        #[cfg(feature = "runtime")]
        if crate::parallel::active() {
            let mut shared = [0.; 2048];
            rayon::join(
                || self.routed(x, &q, &mut out),
                || self.shared.add(x, &mut shared),
            );
            for (v, t) in out.iter_mut().zip(shared) {
                *v += t;
            }
            return out;
        }
        let mut y = [[0.; 2048]; 1];
        for (id, p) in self.router.one(x) {
            run(&q, std::slice::from_ref(&self.experts[id]), &mut y);
            for (v, t) in out.iter_mut().zip(&y[0]) {
                *v += t * p
            }
        }
        self.shared.add(x, &mut out);
        out
    }
}
pub fn profile(
    r: &mut (impl Read + Seek),
    idx: &Index,
    layer: u32,
    full: bool,
) -> io::Result<([usize; 8], [f32; 2048])> {
    if layer >= 40 {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let start = Instant::now();
    let shared = if full {
        Some(super::shared::Shared::load(idx, r, layer)?)
    } else {
        None
    };
    let router = load_router(r, idx, layer)?;
    let x = std::array::from_fn(|i| ((i * 7919 % 4093) as f32 - 2046.) / 1182.);
    let ids = route(&router, &x);
    let mut weights = Vec::new();
    for (id, _) in ids {
        weights.push(load_expert(r, idx, layer, id)?);
    }
    let load = start.elapsed();
    let mut times: [Vec<_>; 5] = std::array::from_fn(|_| Vec::new());
    let mut buffers = std::array::from_fn(|_| vec![[0.; 2048]; 2]);
    let mut reference = execute(&weights, &ids, &x, &[], &mut buffers);
    if let Some(s) = &shared {
        s.add(&x, &mut reference);
    }
    assert!(reference.iter().all(|v| v.is_finite()));
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        let (shared_tx, shared_rx) = std::sync::mpsc::sync_channel(1);
        let mut tmp = Some(Box::new([0.; 2048]));
        let shared = shared.as_ref();
        for batch in weights[2..].as_chunks::<2>().0 {
            let (send, rx) = std::sync::mpsc::sync_channel::<Job>(1);
            let (tx, recv) = std::sync::mpsc::sync_channel(1);
            workers.push(Worker { send, recv });
            let shared_tx = shared_tx.clone();
            scope.spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        Job::Routed(q, mut buf) => {
                            run(&q, batch, &mut buf);
                            if tx.send(buf).is_err() {
                                break;
                            }
                        }
                        Job::Shared(mut buf) => {
                            let input = *buf;
                            buf.fill(0.);
                            shared.unwrap().add(&input, &mut buf);
                            if shared_tx.send(buf).is_err() {
                                break;
                            }
                        }
                    }
                }
            });
        }
        drop(shared_tx);
        for i in 0..23 {
            let start = Instant::now();
            let top = route(black_box(&router), black_box(&x));
            let routed = start.elapsed();
            assert_eq!(top, ids);
            if i >= 2 {
                times[0].push(routed);
            }
            for j in [i % 2, 1 - i % 2] {
                let w = black_box(&weights);
                let start = Instant::now();
                let mut y = execute(
                    w,
                    &top,
                    &x,
                    if j == 0 { &[] } else { &workers },
                    &mut buffers,
                );
                if let Some(s) = &shared {
                    s.add(&x, &mut y);
                }
                let elapsed = start.elapsed();
                assert_eq!(y, reference);
                if i >= 2 {
                    times[j + 1].push(elapsed);
                }
            }
            // The shared branch depends only on the input, so worker zero can
            // start it during routing. Its routed pair queues behind that job.
            if let Some(s) = shared {
                for j in [i % 2, 1 - i % 2] {
                    let start = Instant::now();
                    if j == 1 {
                        let mut input = tmp.take().unwrap();
                        input.copy_from_slice(&x);
                        workers[0].send.send(Job::Shared(input)).unwrap();
                    }
                    let ids_now = route(black_box(&router), black_box(&x));
                    assert_eq!(ids_now, ids);
                    let mut y = execute(&weights, &ids_now, &x, &workers, &mut buffers);
                    if j == 1 {
                        let output = shared_rx.recv().unwrap();
                        for (a, b) in y.iter_mut().zip(output.iter()) {
                            *a += b;
                        }
                        tmp = Some(output);
                    } else {
                        s.add(&x, &mut y);
                    }
                    let elapsed = start.elapsed();
                    assert_eq!(y, reference);
                    if i >= 2 {
                        times[3 + j].push(elapsed);
                    }
                }
            }
        }
    });
    let [route, experts, parallel, serial, overlap] = times.map(|mut t| {
        t.sort_unstable();
        t.get(10).copied().unwrap_or_default().as_secs_f64() * 1e6
    });
    let totals = if full {
        format!(" total_us={serial:.2} overlap_us={overlap:.2}")
    } else {
        String::new()
    };
    let bytes = std::mem::size_of_val(router.as_slice())
        + weights.iter().flatten().map(|m| m.1.len()).sum::<usize>()
        + if full {
            3 * 2048 * 512 / 32 * 34 + 2048 * 4
        } else {
            0
        };
    let kinds = weights[0].each_ref().map(|m| m.0);
    let selected = ids.map(|v| v.0);
    let l2 = reference.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("layer={layer} shared={full} kinds={kinds:?} ids={selected:?} bytes={bytes} load_ms={:.2} \
        route_us={route:.2} experts_us={experts:.2} four_threads_us={parallel:.2} l2={l2:.6}{totals}",
        load.as_secs_f64()*1e3);
    Ok((ids.map(|v| v.0), reference))
}
#[test]
fn packed_router_keeps_total_order() {
    let check = |scores: [f32; 256]| {
        let mut ids: [usize; 256] = std::array::from_fn(|i| i);
        ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        assert_eq!(top_indices(&scores), ids[..8]);
    };
    check([0.; 256]);
    check(std::array::from_fn(|i| if i >= 248 { 0. } else { -0. }));
    let mut special = [f32::NEG_INFINITY; 256];
    special[248..].copy_from_slice(&[
        f32::NAN, -f32::NAN, f32::INFINITY, -0., 0., 1., -1., f32::from_bits(0x7fc00001),
    ]);
    check(special);
    let mut seed = 123u32;
    for _ in 0..128 {
        check(std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f32::from_bits(seed)
        }));
    }
}

#[test]
#[ignore = "synthetic router selection benchmark"]
fn profile_router_selection() {
    fn original(scores: &[f32; 256]) -> [usize; 8] {
        let mut logits: [(usize, f32); 256] = std::array::from_fn(|i| (i, scores[i]));
        let cmp = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        logits.select_nth_unstable_by(8, cmp);
        logits[..8].sort_unstable_by(cmp);
        std::array::from_fn(|i| logits[i].0)
    }
    let mut seed = 123u32;
    let rows: Vec<[f32; 256]> = (0..2048).map(|_| std::array::from_fn(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32 as f32 * 1e-9
    })).collect();
    for row in &rows {
        assert_eq!(original(row), top_indices(row));
    }
    let paths = [original, top_indices];
    let mut times = [[0; 11]; 2];
    for trial in 0..11 {
        for i in [trial % 2, 1 - trial % 2] {
            let start = Instant::now();
            for row in &rows {
                black_box(paths[i](black_box(row)));
            }
            times[i][trial] = start.elapsed().as_nanos() / rows.len() as u128;
        }
    }
    println!("router_selection_ns={:?}", times.map(|mut t| {
        t.sort_unstable();
        t[5]
    }));
}

#[test]
fn tie_and_scale() {
    let top = select([1000.; 256]);
    assert_eq!(top, std::array::from_fn(|i| (i, 0.125)));
    assert_eq!(quant(&[0.; 256]).sums, [0; 16]);
    let mut x = [0.; 256];
    x[0] = -2.;
    x[1] = 2.;
    x[2] = 1.;
    let q = quant(&x);
    assert_eq!(&q.q[..3], &[-127, 127, 64]);
    assert_eq!(q.sums[0], 64);
}

#[test]
fn normalized_top_eight() {
    let top = select(std::array::from_fn(|i| i as f32));
    assert_eq!(top.map(|v| v.0), [255, 254, 253, 252, 251, 250, 249, 248]);
    assert!((top.iter().map(|v| v.1).sum::<f32>() - 1.).abs() < 1e-6);
    assert!((top[0].1 / top[1].1 - std::f32::consts::E).abs() < 1e-6);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn grouped_projections_match_individual_experts() {
    use super::gguf::ExpertData;
    fn check<const K: usize>() {
        const ROWS: usize = 256;
        let mut seed = 0u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let inputs: Vec<[Input; K]> = (0..36)
            .map(|_| {
                std::array::from_fn(|_| Input::new(0.03125, std::array::from_fn(|_| byte() as i8)))
            })
            .collect();
        for (kind, size) in [(12, 144), (13, 176), (14, 210), (23, 136)] {
            let mut data = vec![0; ROWS * K * size];
            for b in data.chunks_exact_mut(size) {
                b.fill_with(&mut byte);
                let start = if kind == 14 { 208 } else { 0 };
                b[start..start + 2].copy_from_slice(&[byte(), 48]);
                if matches!(kind, 12 | 13) {
                    b[2..4].copy_from_slice(&[byte(), 44]);
                }
            }
            let m = Matrix(kind, ExpertData::Owned(data));
            let mut expected = vec![[0.; ROWS]; 36];
            for (dst, q) in expected.iter_mut().zip(&inputs) {
                m.apply(q, dst);
            }
            for n in (1..=17).chain([25, 30, 32, 36]) {
                let mut actual = vec![[0.; ROWS]; n];
                m.project_group(&inputs[..n], &mut actual, true);
                assert!(
                    actual
                        .as_flattened()
                        .iter()
                        .zip(expected[..n].as_flattened())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "kind={kind} K={K} sequences={n}"
                );
                if kind == 14 {
                    let fused = Q6_FUSED.replace(true);
                    let centered = Q6_CENTERED.replace(6);
                    actual.fill([f32::NAN; ROWS]);
                    m.project_group(&inputs[..n], &mut actual, false);
                    Q6_CENTERED.set(centered);
                    Q6_FUSED.set(fused);
                    assert!(
                        actual
                            .as_flattened()
                            .iter()
                            .zip(expected[..n].as_flattened())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "fused K={K} sequences={n}"
                    );
                }
                for (enabled, columns_enabled) in [(false, false), (true, false), (true, true)] {
                    if columns_enabled && !matches!(kind, 12 | 13) {
                        continue;
                    }
                    actual.fill([f32::NAN; ROWS]);
                    let centered = Q6_CENTERED.replace(if enabled { 6 } else { 2 });
                    let planes = IQ4_PLANES.replace(enabled);
                    let lanes = LANES16.replace(enabled);
                    let min = PANEL_MIN.replace(9);
                    let fold = Q45_FOLD.replace(enabled);
                    let columns = Q45_COLUMNS.replace(columns_enabled);
                    let q45 = Q45_LANES16.replace(enabled);
                    let iq16 = IQ4_LANES16.replace(enabled);
                    let panels = ROW_CACHE.replace(matches!(n, 7 | 13 | 17 | 36));
                    let iq8 = IQ4_8.replace(enabled);
                    let eight = EXPERT8.replace(enabled);
                    let old = SHARE_Q45.replace(true);
                    let iq = SHARE_IQ4.replace(true);
                    m.project_group(&inputs[..n], &mut actual, false);
                    Q6_CENTERED.set(centered);
                    IQ4_PLANES.set(planes);
                    LANES16.set(lanes);
                    PANEL_MIN.set(min);
                    Q45_FOLD.set(fold);
                    Q45_COLUMNS.set(columns);
                    Q45_LANES16.set(q45);
                    IQ4_LANES16.set(iq16);
                    ROW_CACHE.set(panels);
                    EXPERT8.set(eight);
                    IQ4_8.set(iq8);
                    SHARE_Q45.set(old);
                    SHARE_IQ4.set(iq);
                    assert!(
                        actual
                            .as_flattened()
                            .iter()
                            .zip(expected[..n].as_flattened())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "kind={kind} K={K} sequences={n} expert8={enabled}"
                    );
                }
            }
        }
    }
    check::<2>();
    check::<8>();
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn router_rows_preserve_top_eight_and_probabilities() {
    let w: Vec<_> = (0..256 * 2048)
        .map(|i| ((i * 73 % 137) as f32 - 68.) / 131.)
        .collect();
    let x: [[f32; 2048]; 6] =
        std::array::from_fn(|i| std::array::from_fn(|k| ((k * (i + 2) % 73) as f32 - 36.) / 101.));
    assert!(!Router::Full(w.clone()).compact(true));
    check_compact(
        w.iter()
            .map(|v| expand((v.to_bits() >> 16) as u16))
            .collect(),
    );
    let expected = x.each_ref().map(|v| route(&w, v));
    for compact in [false, true] {
        let weights = if compact {
            w.iter()
                .map(|v| expand((v.to_bits() >> 16) as u16))
                .collect()
        } else {
            w.clone()
        };
        let expected = x.each_ref().map(|v| route(&weights, v));
        let mut router = Router::Full(weights);
        assert_eq!(router.compact(compact), compact);
        for i in 0..6 {
            for j in i + 1..6 {
                assert_eq!(
                    router.live(x.each_ref(), &[i, j], false),
                    [expected[i], expected[j]]
                );
                assert_eq!(
                    router.live(x.each_ref(), &[j, i], true),
                    [expected[j], expected[i]]
                );
                #[cfg(target_arch = "x86_64")]
                if let Router::Full(w) = &router {
                    let inputs = [&x[j], &x[i]];
                    let pair = [expected[j], expected[i]];
                    assert_eq!(route_pair::<4>(w, inputs), pair);
                    assert_eq!(route_pair::<8>(w, inputs), pair);
                }
                for k in j + 1..6 {
                    assert_eq!(
                        router.live(x.each_ref(), &[i, j, k], false),
                        [expected[i], expected[j], expected[k]]
                    );
                    for l in k + 1..6 {
                        let four = [i, j, k, l];
                        assert_eq!(router.live(x.each_ref(), &four, false), four.map(|p| expected[p]));
                        for m in l + 1..6 {
                            let five = [i, j, k, l, m];
                            assert_eq!(router.live(x.each_ref(), &five, false), five.map(|p| expected[p]));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(route_tile::<1, 6>(&w, x.each_ref()), expected);
    assert_eq!(route_tile::<4, 1>(&w, [&x[1]])[0], expected[1]);
    assert_eq!(
        route_tile::<1, 6>(&w, [&[0.; 2048]; 6]),
        [route(&w, &[0.; 2048]); 6]
    );
    assert_eq!(route_rows(&w, x.each_ref()), expected);
    assert_eq!(route_rows(&w, [&x[1]])[0], expected[1]);
    assert_eq!(route_rows(&w, [&[0.; 2048]])[0], route(&w, &[0.; 2048]));
}

#[cfg(all(test, feature = "runtime"))]
fn fixture(kind: u32, size: usize, down: (u32, usize), mut seed: u32) -> ([Input; 8], [Matrix; 3]) {
    use super::gguf::ExpertData;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let q = std::array::from_fn(|_| Input::new(0.002, std::array::from_fn(|_| byte() as i8)));
    let mut matrix = |kind, size| {
        let mut data = vec![0; 4096 * size];
        for b in data.chunks_exact_mut(size) {
            b.fill_with(&mut byte);
            let start = if kind == 14 { 208 } else { 0 };
            b[start..start + 2].copy_from_slice(&[byte(), 20]);
            if matches!(kind, 12 | 13) {
                b[2..4].copy_from_slice(&[byte(), 20]);
            }
        }
        Matrix(kind, ExpertData::Owned(data))
    };
    (
        q,
        [
            matrix(kind, size),
            matrix(kind, size),
            matrix(down.0, down.1),
        ],
    )
}
#[cfg(all(test, feature = "runtime"))]
#[test]
fn inline_pair_matches_group() {
    for (kind, size) in [(14, 210), (13, 176), (12, 144)] {
        let (q, weights) = fixture(kind, size, (14, 210), 17);
        let mut inputs = [q; 3];
        inputs[1].rotate_left(1);
        inputs[2].rotate_left(3);
        for wide in [false, true] {
            for slot in [8, 16] {
                let jobs = [(0, 0), (0, slot)];
                let mut expected = [[0.; 2048]; 2];
                let mut actual = [[0.; 2048]; 2];
                let prev = INLINE_PAIR.replace(false);
                group_run(&weights, &jobs, &inputs, &mut expected, wide, false);
                INLINE_PAIR.set(true);
                group_run(&weights, &jobs, &inputs, &mut actual, wide, false);
                INLINE_PAIR.set(prev);
                assert!(expected.as_flattened().iter().zip(actual.as_flattened())
                    .all(|(a, b)| a.to_bits() == b.to_bits()), "kind={kind} slot={slot} wide={wide}");
            }
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic warm two-position Expert timing"]
fn profile_inline_pair() {
    use std::hint::black_box;
    let prev = Q6_CENTERED.replace(if q6::HAS_CENTERED { 6 } else { 0 });
    for (kind, size) in [(14, 210), (13, 176)] {
        let (q, weights) = fixture(kind, size, (14, 210), 17);
        let mut inputs = [q; 3];
        inputs[1].rotate_left(1);
        inputs[2].rotate_left(3);
        let mut out = [[0.; 2048]; 2];
        let mut samples = [vec![], vec![], vec![]];
        let mut expected = None;
        for round in 0..10 {
            for mode in [0, 1, 2, 2, 1, 0] {
                INLINE_PAIR.set(mode == 2);
                REUSE_GROUPS.set(mode == 1);
                BORROW_INPUTS.set(mode == 1);
                let start = std::time::Instant::now();
                for n in 0..32 {
                    let jobs = [(0, 0), (0, 8 + 8 * (n % 2))];
                    group_run(&weights, &jobs, &inputs, &mut out, true, false);
                    black_box(&out);
                }
                let us = start.elapsed().as_secs_f64() * 1e6 / 32.;
                if round > 0 { samples[mode].push(us); }
                let bits = out.as_flattened().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(&bits, expected.get_or_insert_with(|| bits.clone()));
            }
        }
        let median = samples.map(|mut times| {
            times.sort_by(f64::total_cmp);
            (times[8] + times[9]) / 2.
        });
        eprintln!("pair kind={kind} median_us [group,reuse,inline]={median:.2?}");
    }
    INLINE_PAIR.set(false);
    REUSE_GROUPS.set(false);
    BORROW_INPUTS.set(false);
    Q6_CENTERED.set(prev);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn grouped_projections_match_individual_experts_full_q6() {
    let (q, weights) = fixture(14, 210, (14, 210), 17);
    let inputs: Vec<_> = (0..7)
        .map(|i| {
            let mut row = q;
            row.rotate_left(i);
            row
        })
        .collect();
    let jobs: Vec<_> = (0..7).map(|i| (0, 8 * i)).collect();
    let mut expected = vec![[0.; 2048]; 7];
    for (row, x) in expected.iter_mut().zip(&inputs) {
        run(x, std::slice::from_ref(&weights), std::slice::from_mut(row));
    }
    let mut split = vec![[f32::NAN; 2048]; 7];
    dispatch_groups(
        vec![(&jobs, &mut split)],
        std::slice::from_ref(&weights),
        &inputs,
        false,
        true,
        true,
        false,
    );
    assert!(split
        .as_flattened()
        .iter()
        .zip(expected.as_flattened())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    for n in 4..=7 {
        let mut actual = vec![[f32::NAN; 2048]; n];
        group_run(&weights, &jobs[..n], &inputs, &mut actual, false, false);
        assert!(
            actual
                .as_flattened()
                .iter()
                .zip(expected[..n].as_flattened())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
            "full Q6 expert inputs={n}"
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn direct_group_matches_staged_down() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let (q, weights) = fixture(14, 210, (14, 210), 17);
    let mut inputs = [q; 6];
    for (i, input) in inputs.iter_mut().enumerate() {
        input.rotate_left(i);
    }
    for n in 2..=6 {
        let mut expected = vec![[0.; 2048]; n];
        let mut actual = vec![[f32::NAN; 2048]; n];
        pool.broadcast(|_| LIVE_DIRECT_GROUP.set(false));
        pool.install(|| quarter_group(&weights, &inputs[..n], &mut expected, false));
        pool.broadcast(|_| LIVE_DIRECT_GROUP.set(true));
        pool.install(|| quarter_group(&weights, &inputs[..n], &mut actual, false));
        assert_eq!(pool.broadcast(|_| DIRECT_ROWS.take()).iter().sum::<usize>(), n);
        assert!(actual.as_flattened().iter().zip(expected.as_flattened())
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()), "width {n}");
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn tuned_q6_triple_matches_split_experts() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.broadcast(|_| TUNED_TRIPLE.set(true));
    for (kind, size) in [(13, 176), (14, 210)] {
        let (q, weights) = fixture(kind, size, (14, 210), 17);
        let mut inputs = [q; 3];
        inputs[1].rotate_left(1);
        inputs[2].rotate_left(2);
        let mut expected = [[0.; 2048]; 3];
        for (row, x) in expected.iter_mut().zip(&inputs) {
            run(x, std::slice::from_ref(&weights), std::slice::from_mut(row));
        }
        let mut actual = [[f32::NAN; 2048]; 3];
        pool.install(|| quarter_group(&weights, &inputs, &mut actual, false));
        assert!(actual.as_flattened().iter().zip(expected.as_flattened())
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        assert!(pool.broadcast(|_| TRIPLE_CALLS.take()).iter().sum::<usize>() > 0);
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn tuned_q6_pair_matches_whole_and_split_experts() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    for (early, pf16) in [(false, false), (true, false), (false, true), (true, true)] {
        pool.broadcast(|_| {
            TUNED_PAIR.set(true);
            EARLY_PAIR.set(early);
            PF16_PAIR.set(pf16);
        });
        pool.install(|| {
            for (kind, size) in [(13, 176), (14, 210)] {
                let (mut q, weights) = fixture(kind, size, (14, 210), 17);
                let first = q;
                q.rotate_left(1);
                let inputs = [first, q];
                let mut expected = [[0.; 2048]; 2];
                group_run(&weights, &[(0, 0), (0, 8)], &inputs, &mut expected, false, false);
                for local in [true, false] {
                    let mut actual = [[f32::NAN; 2048]; 2];
                    if local {
                        local_pair(&weights, &inputs, &mut actual, false, [true; 2]);
                    } else {
                        quarter_pair(&weights, &inputs, &mut actual, false, [true; 2], false);
                    }
                    assert!(actual.as_flattened().iter().zip(expected.as_flattened())
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                }
            }
        });
        assert!(pool.broadcast(|_| TUNED_CALLS.take()).iter().sum::<usize>() > 0);
        let hits = pool.broadcast(|_| EARLY_CALLS.take()).iter().sum::<usize>();
        assert_eq!(hits > 0, early);
        let down = pool.broadcast(|_| PF16_CALLS.take()).iter().sum::<usize>();
        assert_eq!(down > 0, pf16);
        assert_eq!(pool.broadcast(|_| ALIGN_CALLS.take()).iter().sum::<usize>(), 0);
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn tail_split_preserves_pair_rows() {
    // Three identical pair jobs on two workers force whole, half and
    // quarter projections in one dispatch, independent of stealing order.
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        let (mut q, weights) = fixture(14, 210, (14, 210), 17);
        let first = q;
        q.rotate_left(1);
        let inputs = [first, q];
        let jobs = [(0, 0), (0, 8)];
        let mut expected = [[0.; 2048]; 2];
        group_run(&weights, &jobs, &inputs, &mut expected, false, false);
        LIVE_LOCAL_PAIR.set(true);
        LIVE_SPLIT_TAIL.set(true);
        LIVE_GROUP_SPLIT.set(4);
        LIVE_STACK_PAIR.set(true);
        let mut actual = vec![[f32::NAN; 2048]; 6];
        let groups = actual.chunks_exact_mut(2).map(|dst| (&jobs[..], dst)).collect();
        dispatch_groups(groups, std::slice::from_ref(&weights), &inputs, false, false, false, true);
        for pair in actual.chunks_exact(2) {
            assert!(pair.as_flattened().iter().zip(expected.as_flattened())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
        LIVE_SPLIT_TAIL.set(false);
        for limit in [1, 2] {
            LIVE_QUEUE_LOCAL.set(limit);
            for width in [1, 2] {
                actual.fill([f32::NAN; 2048]);
                let groups = actual.chunks_exact_mut(width).map(|dst| (&jobs[..width], dst)).collect();
                dispatch_groups(groups, std::slice::from_ref(&weights), &inputs, false, false, false, true);
                for chunk in actual.chunks_exact(width) {
                    assert!(chunk.as_flattened().iter().zip(expected.as_flattened())
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                }
            }
        }
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn flat_two_matches_quarters_and_rejects_reordered_slots() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        let (q, q6) = fixture(14, 210, (14, 210), 17);
        let (r, q5) = fixture(13, 176, (14, 210), 23);
        let inputs = [q, r];
        let weights = [q6, q5];
        LIVE_GROUP_SPLIT.set(4);
        LIVE_STACK_PAIR.set(true);
        LIVE_EXPERT_PROFILE.set(Some(Default::default()));
        for id in 0..2 {
            for slots in [[2, 11], [11, 2], [2, 3]] {
                let jobs = [(id, slots[0]), (id, slots[1]), (1 - id, 9), (id, 1)];
                let run = |flat, busy| {
                    LIVE_BUSY_SPLIT.set(busy);
                    LIVE_FLAT_TWO.set(flat);
                    let mut out = vec![[f32::NAN; 2048]; 4];
                    let (pair, singles) = out.split_at_mut(2);
                    let (a, b) = singles.split_at_mut(1);
                    dispatch_groups(
                        vec![(&jobs[..2], pair), (&jobs[2..3], a), (&jobs[3..], b)],
                        &weights,
                        &inputs,
                        false,
                        false,
                        false,
                        true,
                    );
                    out
                };
                let expected = run(false, false);
                let actual = run(true, false);
                let busy = run(true, true);
                assert!(actual.as_flattened().iter().zip(busy.as_flattened())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(actual
                    .as_flattened()
                    .iter()
                    .zip(expected.as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                assert_eq!(LIVE_EXPERT_PROFILE.get().unwrap().flat_calls, 2 * (id + 1));
            }
        }
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn queue_local_only_counts_consecutive_jobs_with_pending_work() {
    // A single worker cannot lose its pending sibling to a thief.
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let (q, weights) = fixture(14, 210, (14, 210), 17);
        let inputs = [q; 3];
        LIVE_GROUP_SPLIT.set(4);
        LIVE_STACK_PAIR.set(true);
        LIVE_QUEUE_LOCAL.set(2);
        LIVE_EXPERT_PROFILE.set(Some(Default::default()));
        let dispatch = |jobs: &[(usize, usize)]| {
            let mut out = vec![[0.; 2048]; jobs.len()];
            dispatch_groups(vec![(jobs, &mut out)], std::slice::from_ref(&weights),
                &inputs, false, false, false, true);
        };
        dispatch(&[(0, 0)]);
        assert_eq!(LIVE_EXPERT_PROFILE.get().unwrap().local_groups, [0, 0]);
        rayon::join(|| {
            dispatch(&[(0, 0)]);
            dispatch(&[(0, 0), (0, 8)]);
            dispatch(&[(0, 0), (0, 16)]);
        }, || {});
        assert_eq!(LIVE_EXPERT_PROFILE.take().unwrap().local_groups, [1, 1]);
    });
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn split_experts_match_full_rows() {
    let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    // Mixed Q5/Q6 and all-Q6 layers, contiguous and sparse routing.
    for (kind, size) in [(13, 176), (14, 210)] {
        let (q, weights) = fixture(kind, size, (14, 210), 17);
        let inputs: Vec<_> = (0..6).map(|i| {
            let mut x = q;
            x.rotate_left(i);
            x
        }).collect();
        for slots in [&[0, 9][..], &[2, 19], &[1, 18, 34], &[1, 9, 20, 25, 32], &[0, 8, 16, 24, 32, 40]] {
            let jobs: Vec<_> = slots.iter().map(|&i| (0, i)).collect();
            let mut expected = vec![[0.; 2048]; jobs.len()];
            group_run(&weights, &jobs, &inputs, &mut expected, false, false);
            for (parts, stack, two, stage) in [
                (2, false, [false; 2], false), (4, false, [false; 2], false),
                (4, true, [false; 2], false), (4, true, [false; 2], true),
                (4, true, [true, false], false), (4, true, [false, true], false),
                (4, true, [true; 2], false),
            ] {
                let old_stage = LIVE_STAGE_DOWN.replace(stage);
                let old_two = LIVE_Q6_TWO.replace(two);
                let old_stack = LIVE_STACK_PAIR.replace(stack);
                let prior = LIVE_GROUP_SPLIT.replace(parts);
                let mut actual = vec![[f32::NAN; 2048]; jobs.len()];
                dispatch_groups(
                    vec![(&jobs, &mut actual)],
                    std::slice::from_ref(&weights),
                    &inputs, false, false, false, true,
                );
                LIVE_GROUP_SPLIT.set(prior);
                LIVE_STACK_PAIR.set(old_stack);
                LIVE_Q6_TWO.set(old_two);
                LIVE_STAGE_DOWN.set(old_stage);
                assert!(actual.as_flattened().iter().zip(expected.as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
    }
    for (kind, size) in [(23, 136), (12, 144), (13, 176), (14, 210)] {
        let (q, weights) = fixture(kind, size, (14, 210), 0);
        let mut expected = [[0.; 2048]];
        run(&q, std::slice::from_ref(&weights), &mut expected);
        let mut actual = [0.; 2048];
        split_expert(&q, &weights, &mut actual);
        assert_eq!(actual, expected[0], "kind={kind}");
        let mut busy = [0.; 2048];
        // A single worker cannot lose its queued sibling to a thief.
        single.install(|| {
            rayon::join(
                || {
                    assert_eq!(rayon_core::current_thread_has_pending_tasks(), Some(true));
                    split_rows_mode::<4, true>(&q, &weights, &mut busy);
                },
                || (),
            );
        });
        assert_eq!(busy.map(f32::to_bits), expected[0].map(f32::to_bits));
        actual.fill(f32::NAN);
        split_rows::<2>(&q, &weights, &mut actual);
        assert_eq!(actual.map(f32::to_bits), expected[0].map(f32::to_bits), "kind={kind}");
        actual.fill(f32::NAN);
        split_rows::<8>(&q, &weights, &mut actual);
        assert_eq!(actual.map(f32::to_bits), expected[0].map(f32::to_bits), "kind={kind}");
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn down_sum_matches_router_order() {
    let types = [(23, 136), (12, 144), (13, 176), (14, 210)];
    let experts: Vec<_> = (0..8)
        .map(|j| {
            let (kind, size) = types[j % 4];
            fixture(kind, size, types[1 + j % 3], j as u32).1
        })
        .collect();
    let q = std::array::from_fn(|i| quant(&quant_fixture(19 + i as u32)));
    let top = [3, 6, 1, 4, 2, 7, 0, 5].map(|id| (id, (id + 1) as f32 / 36.));
    let mut expected = [0.25; 2048];
    for (id, p) in top {
        let mut tmp = [[0.; 2048]];
        run(&q, std::slice::from_ref(&experts[id]), &mut tmp);
        for (v, t) in expected.iter_mut().zip(tmp[0]) {
            *v += p * t;
        }
    }
    let mut out = [0.25; 2048];
    down_sum(&q, &experts, &top, &mut out);
    assert!(out
        .iter()
        .zip(expected)
        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires UD-Q4_K_M first shard or QROX_SYNTHETIC_DOWN"]
fn profile_down_sum() {
    let routes = include_bytes!("../../../profiles/m1-qwen4/single.routes");
    let mut file = std::env::var_os("QROX_FIRST_SHARD")
        .map(|p| std::io::BufReader::new(std::fs::File::open(p).unwrap()));
    let idx = file.as_mut().map(|f| Index::scan(f).unwrap());
    let threads = std::env::var("QROX_DOWN_THREADS")
        .unwrap_or_else(|_| "4".into())
        .parse::<usize>()
        .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.broadcast(|_| FIXED_K.set([true; 2]));
    for id in [0, 3, 7, 12] {
        let mut layer = if std::env::var_os("QROX_SYNTHETIC_DOWN").is_some() {
            let (kind, size, down) = match id {
                0 => (12, 144, (13, 176)),
                3 => (13, 176, (14, 210)),
                7 => (23, 136, (13, 176)),
                _ => (14, 210, (14, 210)),
            };
            synthetic_with_down(kind, size, down)
        } else {
            Layer::load(file.as_mut().unwrap(), idx.as_ref().unwrap(), id).unwrap()
        };
        let mut times: [Vec<u128>; 4] = Default::default();
        for round in 0..104 {
            let start = (round * (routes.len() / 8) / 104) * 8;
            let top = std::array::from_fn(|j| (routes[start + j] as usize, (8 - j) as f32 / 36.));
            let q = std::array::from_fn(|i| quant(&quant_fixture((8 * round + i + 1) as u32)));
            let mut results = [[0.; 2048]; 4];
            for step in 0..4 {
                let mode = (round + step) % 4;
                layer.split_experts = mode == 1;
                let now = Instant::now();
                pool.install(|| {
                    REUSE_OUTPUTS.set(mode == 3);
                    if mode == 2 {
                        down_sum(&q, &layer.experts, &top, &mut results[mode])
                    } else {
                        layer.combine_experts(&q, &top, &mut results[mode])
                    }
                });
                if round >= 8 {
                    times[mode].push(now.elapsed().as_nanos());
                }
            }
            for y in &results[1..] {
                assert!(y
                    .iter()
                    .zip(&results[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let [whole, split, sum, reuse] = times.map(|mut v| {
            v.sort_unstable();
            (v[47] + v[48]) as f64 / 2000.
        });
        eprintln!("down_sum threads={threads} layer={id} whole_us={whole:.1} split_us={split:.1} sum_us={sum:.1} reuse_us={reuse:.1}");
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic eight-expert benchmark; set RAYON_NUM_THREADS"]
fn profile_expert_split() {
    use rayon::prelude::*;
    for (kind, size) in [(12, 144), (14, 210)] {
        let (q, _) = fixture(kind, size, (kind, size), 42);
        let weights: Vec<_> = (0..8)
            .map(|i| fixture(kind, size, (kind, size), i).1)
            .collect();
        let mut baseline = vec![[0.; 2048]; 8];
        let mut actual = baseline.clone();
        let compute = |split: bool, out: &mut [[f32; 2048]]| {
            out.par_iter_mut().zip(&weights).for_each(|(dst, m)| {
                if split {
                    split_expert(&q, m, dst)
                } else {
                    run(&q, std::slice::from_ref(m), std::slice::from_mut(dst));
                }
            });
        };
        compute(false, &mut baseline);
        compute(true, &mut actual);
        assert!(baseline == actual);
        let mut times = [vec![], vec![]];
        for i in 0..84 {
            let split = matches!(i % 4, 1 | 2);
            let start = Instant::now();
            compute(split, black_box(&mut actual));
            times[split as usize].push(start.elapsed().as_secs_f64() * 1e6);
            assert!(baseline == actual);
        }
        let [whole, split] = times.map(|mut v| {
            v.sort_unstable_by(f64::total_cmp);
            (v[20] + v[21]) / 2.
        });
        println!(
            "threads={} ggml_type={kind} whole_us={whole:.1} split_us={split:.1} speedup={:.3}",
            rayon::current_num_threads(),
            whole / split
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "40 synthetic layer routers in release mode"]
fn profile_router_tiles() {
    use rayon::prelude::*;
    let weights: Vec<_> = (0..40 * 256 * 2048)
        .map(|i| {
            f32::from_bits(
                (((i as u32).wrapping_mul(2654435761) as i32 as f32) * 1e-10).to_bits()
                    & 0xffff0000,
            )
        })
        .collect();
    let small: Vec<_> = weights.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let inputs: [[f32; 2048]; 6] = std::array::from_fn(crate::gdn::sample);
    let x = inputs.each_ref();
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            for n in [1, 6] {
                let modes = if n == 6 && cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
                    10
                } else if n == 6 && cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
                    8
                } else {
                    4
                };
                let mut samples = vec![Vec::new(); modes];
                for round in 0..12 {
                    for shift in 0..modes {
                        let j = (round + shift) % modes;
                        let start = Instant::now();
                        for (w, c) in weights
                            .chunks_exact(256 * 2048)
                            .zip(small.chunks_exact(256 * 2048))
                        {
                            if n == 1 {
                                black_box(match j {
                                    0 => route(w, x[0]),
                                    1 => route_rows(w, [x[0]])[0],
                                    3 => tile::<4, 1, _>(c, [x[0]], expand)[0],
                                    _ => route_tile::<4, 1>(w, [x[0]])[0],
                                });
                            } else {
                                black_box(match j {
                                    0 => {
                                        let mut out = [[(0, 0.); 8]; 6];
                                        out.par_iter_mut()
                                            .zip(x.par_iter())
                                            .for_each(|(y, v)| *y = route(w, v));
                                        out
                                    }
                                    1 => route_rows(w, x),
                                    3 => tile::<1, 6, _>(c, x, expand),
                                    #[cfg(target_arch = "x86_64")]
                                    4 => compact_rows::<1,false>(c, x),
                                    #[cfg(target_arch = "x86_64")]
                                    5 => compact_rows::<2,false>(c, x),
                                    #[cfg(target_arch = "x86_64")]
                                    6 => compact_rows::<4,false>(c, x),
                                    #[cfg(target_arch = "x86_64")]
                                    7 => compact_rows::<4,true>(c,x),
                                    #[cfg(target_arch = "x86_64")]
                                    8 => paired_router::<4>(c,x),
                                    #[cfg(target_arch = "x86_64")]
                                    9 => paired_router::<8>(c,x),
                                    _ => route_tile::<1, 6>(w, x),
                                });
                            }
                        }
                        if round >= 3 {
                            samples[j].push(start.elapsed().as_micros());
                        }
                    }
                }
                let us = samples.into_iter().map(|mut v| {
                    v.sort_unstable();
                    v[4]
                }).collect::<Vec<_>>();
                println!("router_threads={workers} inputs={n} us_default_rows_tile_bf16_optional_avx2x1x2x4_old4_zmm4_zmm8={us:?}");
            }
        });
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn fixed_experts_match_dynamic_rows() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for (kind, size) in [(12, 144), (13, 176)] {
        let (q, weights) = fixture(kind, size, (kind, size), 19);
        let mut expected = [[0.; 2048]];
        run(&q, std::slice::from_ref(&weights), &mut expected);
        for flags in [[true, false], [false, true], [true, true], [false, false]] {
            pool.broadcast(|_| FIXED_K.set(flags));
            pool.broadcast(|_| {
                let mut output = [[0.; 2048]];
                run(&q, std::slice::from_ref(&weights), &mut output);
                assert_eq!(output[0].map(f32::to_bits), expected[0].map(f32::to_bits));
            });
        }
    }
}

#[cfg(test)]
fn quant_fixture(mut seed: u32) -> [f32; 256] {
    std::array::from_fn(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) * 2f32.powi(-22)
    })
}

#[test]
fn simd_quant_matches_reference() {
    use crate::shared::{quant as q8, SIMD_QUANT};
    for i in 0..2048 {
        let mut x = quant_fixture(i);
        match i {
            0 => x.fill(0.),
            1 => x.fill(f32::NAN),
            2 => x[0] = f32::INFINITY,
            3 => x.fill(f32::from_bits(1)),
            4 => {
                x.fill(127.);
                x[..6].copy_from_slice(&[
                    0.5,
                    -0.5,
                    0.5f32.next_down(),
                    -0.5f32.next_down(),
                    1.5,
                    -1.5,
                ]);
            }
            261 => x[13] = f32::NAN,
            5..=260 => {
                let j = i as usize - 5;
                x[j] = -1024.;
                x[255 - j] = 1024.;
            }
            _ => {}
        }
        let run = |simd| {
            let old = SIMD_QUANT.replace(simd);
            let k = quant(&x);
            let blocks = x.as_chunks::<32>().0.iter().map(q8).collect::<Vec<_>>();
            SIMD_QUANT.set(old);
            (k, blocks)
        };
        let (a, u) = run(false);
        let (b, v) = run(true);
        assert_eq!(a.d.to_bits(), b.d.to_bits());
        assert_eq!(a.q, b.q);
        assert_eq!(a.sums, b.sums);
        for (l, r) in u.iter().zip(v) {
            assert_eq!(l.scale, r.scale);
            assert_eq!(l.values, r.values);
        }
    }
}

#[test]
#[ignore = "synthetic activation quantization throughput"]
fn profile_simd_quant() {
    use crate::shared::{quant as q8, SIMD_QUANT};
    let inputs: Vec<_> = (0..256).map(quant_fixture).collect();
    for k in [false, true] {
        let mut samples = [Vec::new(), Vec::new(), Vec::new()];
        for r in 0..22 {
            for j in 0..3 {
                let i = (r + j) % 3;
                let old = SIMD_QUANT.replace(i != 0);
                let now = Instant::now();
                for _ in 0..16 {
                    for x in &inputs {
                        if k {
                            black_box(if i == 1 {
                                quant_impl::<false>(black_box(x))
                            } else {
                                quant_impl::<true>(black_box(x))
                            });
                        } else {
                            for b in x.as_chunks::<32>().0 {
                                black_box(q8(black_box(b)));
                            }
                        }
                    }
                }
                let ns = now.elapsed().as_nanos();
                SIMD_QUANT.set(old);
                if r > 0 {
                    samples[i].push(ns);
                }
            }
        }
        let [a, b, c] = samples.map(|mut s| {
            s.sort_unstable();
            s[10] as f64 / 4096.
        });
        println!(
            "quant_k={k} scalar_ns={a:.2} simd_ns={b:.2} pack_ns={c:.2} pack_ratio={:.3}",
            b / c
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn tiled_sum_keeps_router_order() {
    let rows: Vec<_> = (0..8).map(|i| super::gdn::sample(i * 7)).collect();
    let indices = [7, 2, 3, 1, 6, 5, 0, 4];
    let top = indices.map(|i| (i, 1. / (3 + i) as f32));
    let mut expected = [0f32; 2048];
    for (id, p) in top {
        for (v, x) in expected.iter_mut().zip(&rows[id]) {
            *v += x * p;
        }
    }
    let mut got = [0.; 2048];
    tile_sum(&mut got, indices.map(|i| &rows[i]), &top);
    assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits));
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic IQ4_XS expert, release timing"]
fn profile_shared_iq4() {
    use super::gguf::ExpertData;
    let mut seed = 257u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut w = vec![0; 512 * 8 * 136];
    for block in w.chunks_exact_mut(136) {
        block.fill_with(&mut byte);
        block[1] = 0x21;
    }
    let m = Matrix(23, ExpertData::Owned(w));
    let x: [[Input; 8]; 6] = std::array::from_fn(|_| {
        std::array::from_fn(|_| Input::new(0.012, std::array::from_fn(|_| byte() as i8)))
    });
    let mut reference = [[0.; 512]; 6];
    for (q, y) in x.iter().zip(&mut reference) {
        m.apply(q, y);
    }
    for n in 1..=6 {
        let mut times = [vec![], vec![], vec![]];
        let mut y = [[0.; 512]; 6];
        for t in 0..108 {
            for mode in [t % 3, (t + 1) % 3, (t + 2) % 3] {
                IQ4_PLANES.set(mode == 2);
                SHARE_IQ4.set(mode != 0);
                y[..n].fill([f32::NAN; 512]);
                let now = Instant::now();
                black_box(&m).project_group(black_box(&x[..n]), &mut y[..n], false);
                let elapsed = now.elapsed();
                assert!(reference[..n]
                    .as_flattened()
                    .iter()
                    .zip(y[..n].as_flattened())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                if t >= 8 {
                    times[mode].push(elapsed.as_nanos());
                }
            }
        }
        let [pair, shared, planes] = times.map(|mut v| {
            v.sort_unstable();
            (v[49] + v[50]) / 2
        });
        eprintln!(
            "iq4 n={n} pair_ns={pair} shared_ns={shared} planes_ns={planes} pair_over_shared={:.3} shared_over_planes={:.3}",
            pair as f64 / shared as f64, shared as f64 / planes as f64
        );
    }
    IQ4_PLANES.set(false);
    // Approximate the observed 30-position IQ4_XS group histogram after
    // splitting groups larger than six. Stream through 128 distinct matrices.
    let counts = [51, 23, 18, 13, 6, 17];
    let matrices: Vec<_> = (0..128)
        .map(|_| {
            let mut w = vec![0; 512 * 8 * 136];
            for block in w.chunks_exact_mut(136) {
                block.fill_with(&mut byte);
                block[1] = 0x21;
            }
            Matrix(23, ExpertData::Owned(w))
        })
        .collect();
    // Second mix approximates the observed forward6.ids IQ4_XS groups.
    for counts in [counts, [81, 31, 9, 4, 2, 1]] {
        let mut results = std::array::from_fn::<_, 3, _>(|_| vec![[[0.; 512]; 6]; 128]);
        let mut times = [vec![], vec![], vec![]];
        let widths: Vec<_> = counts
            .iter()
            .enumerate()
            .flat_map(|(i, &count)| std::iter::repeat_n(i + 1, count))
            .collect();
        assert_eq!(widths.len(), matrices.len());
        for t in 0..22 {
            for mode in [t % 3, (t + 1) % 3, (t + 2) % 3] {
                IQ4_PLANES.set(mode == 2);
                SHARE_IQ4.set(mode != 0);
                let start = Instant::now();
                for (i, (m, y)) in matrices.iter().zip(&mut results[mode]).enumerate() {
                    let n = widths[(i * 37) % 128];
                    m.project_group(&x[..n], &mut y[..n], false);
                }
                if t >= 2 {
                    times[mode].push(start.elapsed().as_micros());
                }
            }
            for other in &results[1..] {
                assert!(results[0]
                    .as_flattened()
                    .as_flattened()
                    .iter()
                    .zip(other.as_flattened().as_flattened())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        let [pair, shared, planes] = times.map(|mut v| {
            v.sort_unstable();
            (v[9] + v[10]) / 2
        });
        eprintln!(
            "iq4 stream pair_us={pair} shared_us={shared} planes_us={planes} counts={counts:?} pair_over_shared={:.3} shared_over_planes={:.3}",
            pair as f64 / shared as f64, shared as f64 / planes as f64
        );
    }
    IQ4_PLANES.set(false);
    SHARE_IQ4.set(false);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic full-width expert scheduling benchmark"]
fn profile_expert_chunks() {
    // Multiplicities from one 30-position prefill tile. Synthetic weights,
    // activation values and slot assignments, with exactly 240 routes.
    profile_groups(
        [13, 15, 13, 5, 4, 6, 2, 4, 1, 0, 0, 1, 0, 0, 1],
        "expert_chunks",
    );
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn queued_splits_keep_rows_in_slot_order() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let inputs: Vec<_> = (0..18)
        .map(|i| std::array::from_fn(|j| quant(&quant_fixture((i * 8 + j) as u32))))
        .collect();
    let experts = [
        fixture(12, 144, (14, 210), 3).1,
        fixture(14, 210, (14, 210), 17).1,
    ];
    let jobs: Vec<_> = (0..18)
        .map(|i| (0, i * 8))
        .chain((0..7).map(|i| (1, i * 8 + 1)))
        .collect();
    let run = |queue, lpt| {
        pool.broadcast(|_| {
            SHARE_Q45.set(true);
            EXPERT8.set(true);
            LANES16.set(true);
            Q45_LANES16.set(true);
            BALANCE_EXPERTS.set(queue);
            EXPERT_QUEUE.set(queue);
            EXPERT_LPT.set(lpt);
        });
        let mut out = vec![[f32::NAN; 2048]; jobs.len()];
        pool.install(|| {
            let (first, second) = out.split_at_mut(18);
            dispatch_groups(
                vec![(&jobs[..18], first), (&jobs[18..], second)],
                &experts,
                &inputs,
                false,
                false,
                true,
                false,
            );
        });
        out.as_flattened()
            .iter()
            .map(|v| {
                assert!(v.is_finite());
                v.to_bits()
            })
            .collect::<Vec<_>>()
    };
    let expected = run(false, 0);
    for lpt in 0..=2 {
        assert!(expected == run(true, lpt));
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn six_queue_preserves_mixed_expert_slots() {
    for threads in [2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let inputs: Vec<_> = (0..6)
            .map(|i| std::array::from_fn(|j| quant(&quant_fixture((i * 8 + j) as u32))))
            .collect();
        let experts =
            [(14, 210), (23, 136), (12, 144)].map(|(k, size)| fixture(k, size, (14, 210), 17).1);
        let jobs = [(0, 40), (1, 32), (1, 0), (1, 16), (2, 8), (2, 24)];
        let run = |queue, split, balance, finish, pipe| {
            pool.broadcast(|_| SIX_PIPE.set(pipe));
            pool.broadcast(|_| {
                SIX_QUEUE.set(queue);
                SIX_BALANCE.set(balance);
                SIX_FINISH.set(finish);
                SIX_SPLIT.set(split);
                SHARE_Q45.set(true);
                SHARE_IQ4.set(true);
            });
            let mut out = vec![[f32::NAN; 2048]; 6];
            pool.install(|| {
                let (first, tail) = out.split_at_mut(1);
                let (second, third) = tail.split_at_mut(3);
                dispatch_groups(
                    vec![
                        (&jobs[..1], first),
                        (&jobs[1..4], second),
                        (&jobs[4..], third),
                    ],
                    &experts,
                    &inputs,
                    false,
                    false,
                    true,
                    false,
                );
            });
            out
        };
        let expected = run(false, false, false, 0, SixPipe::Off);
        for pipe in [SixPipe::Local, SixPipe::Halves, SixPipe::Tail] {
            let actual = run(false, false, false, 0, pipe);
            assert!(expected
                .as_flattened()
                .iter()
                .zip(actual.as_flattened())
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
        }
        for (queue, split, balance, finish) in [
            (true, false, false, 0),
            (false, true, false, 0),
            (true, true, false, 0),
            (false, false, true, 0),
            (false, true, true, 0),
            (false, false, false, 1),
            (false, false, true, 2),
        ] {
            let actual = run(queue, split, balance, finish, SixPipe::Off);
            assert!(expected
                .as_flattened()
                .iter()
                .zip(actual.as_flattened())
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn hot_rows_preserve_panel_tails_and_slot_order() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let inputs: Vec<_> = (0..33)
        .map(|i| std::array::from_fn(|j| quant(&quant_fixture((i * 8 + j + 1) as u32))))
        .collect();
    let jobs: Vec<_> = (0..33).map(|i| (0, (32 - i) * 8 + 3)).collect();
    for (kind, size) in [(12, 144), (13, 176), (14, 210), (23, 136)] {
        let experts = [fixture(kind, size, (kind, size), 17).1];
        let run = |threshold| {
            pool.broadcast(|_| {
                HOT_ROWS.set(threshold);
                SHARE_Q45.set(true);
                SHARE_IQ4.set(true);
                EXPERT_QUEUE.set(true);
                LANES16.set(true);
                Q45_LANES16.set(true);
                IQ4_LANES16.set(true);
            });
            let mut out = vec![[f32::NAN; 2048]; 33];
            pool.install(|| {
                dispatch_groups(
                    vec![(&jobs, &mut out)],
                    &experts,
                    &inputs,
                    false,
                    false,
                    false,
                    false,
                )
            });
            out
        };
        let expected = run(34);
        let actual = run(33);
        assert!(
            expected
                .as_flattened()
                .iter()
                .zip(actual.as_flattened())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
            "kind={kind}"
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn group_halves_match_full_rows() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let inputs: Vec<_> = (0..6)
        .map(|i| std::array::from_fn(|j| quant(&quant_fixture((i * 8 + j) as u32))))
        .collect();
    let jobs: Vec<_> = (0..6).map(|i| (0, i * 8)).collect();
    for (kind, size) in [(12, 144), (13, 176), (14, 210), (23, 136)] {
        let (_, weights) = fixture(kind, size, (kind, size), 17);
        for n in [2, 6, 3, 5, 4] {
            let mut expected = vec![[0.; 2048]; n];
            pool.broadcast(|_| {
                GROUP_HALVES.set(false);
                REUSE_GROUPS.set(false);
                SHARE_Q45.set(true);
                SHARE_IQ4.set(true);
            });
            pool.install(|| group_run(&weights, &jobs[..n], &inputs, &mut expected, false, false));
            let mut quarters = vec![[f32::NAN; 2048]; n];
            pool.install(|| quarter_group(&weights, &inputs[..n], &mut quarters, false));
            assert!(
                expected
                    .as_flattened()
                    .iter()
                    .zip(quarters.as_flattened())
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                "kind={kind} n={n} quarters"
            );
            for (halves, reuse) in [(true, false), (false, true), (true, true)] {
                let mut actual = vec![[f32::NAN; 2048]; n];
                pool.broadcast(|_| {
                    GROUP_HALVES.set(halves);
                    REUSE_GROUPS.set(reuse);
                });
                pool.install(|| {
                    group_run(&weights, &jobs[..n], &inputs, &mut actual, false, false)
                });
                assert!(
                    expected
                        .as_flattened()
                        .iter()
                        .zip(actual.as_flattened())
                        .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                    "kind={kind} n={n} halves={halves} reuse={reuse}"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic grouped expert scratch benchmark"]
fn profile_expert_scratch() {
    profile_groups([17, 12, 1, 1], "scratch6");
    profile_groups([4, 5, 3, 2, 1, 2], "scratch17");
    profile_groups(HEAVY_BINS, "scratch30");
}
#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic 30- and 120-position expert scheduling benchmark"]
fn profile_expert_balance() {
    profile_groups(HEAVY_BINS, "balance30");
    profile_groups(
        [13, 15, 13, 5, 4, 6, 2, 4, 1, 0, 0, 1, 0, 0, 1],
        "balance15",
    );
    // Median peak fan-out from 78 complete 120-position route histograms.
    for name in ["balance82", "balance82_wide"] {
        profile_groups(
            [
                31, 16, 13, 6, 5, 4, 3, 1, 4, 4, 2, 0, 1, 2, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0,
                0, 2, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
            ],
            name,
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic 30-position expert width benchmark"]
fn profile_expert8() {
    profile_groups(HEAVY_BINS, "expert8");
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic row sharing under limited expert parallelism"]
fn profile_group_quarters() {
    for name in ["quarters", "quarters_vs_halves"] {
        profile_groups([0, 0, 0, 0, 0, 1], name);
        profile_groups([0, 1, 0, 0, 0, 1], name);
        profile_groups([1, 1, 0, 1, 0, 1], name);
        profile_groups([4, 5, 3, 2, 1, 2], name);
    }
}
#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic expert scheduling benchmark"]
fn profile_group_halves() {
    profile_groups([0, 0, 0, 0, 0, 1], "halves1");
    profile_groups([1, 0, 0, 0, 0, 1], "halves2");
    // Multiplicities from six.routes record 32 (zero-based).
    profile_groups([4, 5, 3, 2, 1, 2], "halves17");
    profile_groups([0, 0, 0, 0, 0, 1], "halves1_join");
    profile_groups([4, 5, 3, 2, 1, 2], "halves17_join");
}
#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "synthetic expert scheduling benchmark"]
fn profile_expert_spread() {
    profile_groups(HEAVY_BINS, "expert_spread");
    profile_groups([17, 12, 1, 1], "expert_spread6");
}

#[cfg(all(test, feature = "runtime"))]
const HEAVY_BINS: [usize; 30] = [
    17, 5, 5, 3, 4, 4, 2, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1,
];

#[cfg(all(test, feature = "runtime"))]
fn profile_groups<const B: usize>(bins: [usize; B], name: &str) {
    let lengths: Vec<_> = bins
        .into_iter()
        .enumerate()
        .flat_map(|(i, n)| std::iter::repeat_n(i + 1, n))
        .collect();
    let quarters = name.starts_with("quarters");
    let positions = if name.starts_with("balance82") {
        120
    } else if quarters
        || name.starts_with("halves")
        || matches!(name, "expert_spread6" | "scratch6" | "scratch17")
    {
        6
    } else {
        30
    };
    let jobs: Vec<_> = lengths
        .iter()
        .enumerate()
        .flat_map(|(id, &n)| (0..n).map(move |i| (id, 8 * ((i + id) % positions))))
        .collect();
    if !quarters && !matches!(name, "halves1" | "halves1_join" | "halves2") {
        assert_eq!(jobs.len(), 8 * positions);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .start_handler(|_| SHARE_Q45.set(true))
        .build()
        .unwrap();
    for (kind, size) in [(12, 144), (14, 210)] {
        let (inputs, experts): (Vec<_>, Vec<_>) = (0..lengths.len())
            .map(|i| fixture(kind, size, (14, 210), i as u32 + 7))
            .unzip();
        let mut inputs = inputs;
        inputs.truncate(positions);
        while inputs.len() < positions {
            let i = inputs.len();
            inputs.push(std::array::from_fn(|j| {
                quant(&quant_fixture((i * 8 + j) as u32))
            }));
        }
        let mut times = [vec![], vec![]];
        let mut expected = None;
        for turn in 0..22 {
            let enabled = matches!(turn % 4, 1 | 2);
            if name.starts_with("halves") {
                pool.broadcast(|_| {
                    JOIN_PROJECTIONS.set(name.ends_with("_join"));
                    GROUP_HALVES.set(enabled);
                });
            }
            if quarters {
                pool.broadcast(|_| {
                    GROUP_HALVES.set(!enabled && name.ends_with("_halves"));
                    GROUP_QUARTERS.set(if enabled { 4 } else { 0 });
                });
            }
            if name.starts_with("scratch") {
                pool.broadcast(|_| REUSE_GROUPS.set(enabled));
            }
            if name.starts_with("balance") {
                pool.broadcast(|_| {
                    BALANCE_EXPERTS.set(enabled);
                    EXPERT8.set(name.ends_with("_wide"));
                });
            }
            let chunk = enabled && name == "expert_chunks";
            if name == "expert8" {
                pool.broadcast(|_| EXPERT8.set(enabled));
            }
            let mut out = vec![[0.; 2048]; jobs.len()];
            let now = Instant::now();
            pool.install(|| {
                let mut groups = Vec::with_capacity(jobs.len());
                let mut rest = out.as_mut_slice();
                for g in jobs.chunk_by(|a, b| a.0 == b.0) {
                    let (rows, tail) = rest.split_at_mut(g.len());
                    groups.push((g, rows));
                    rest = tail;
                }
                dispatch_groups(
                    groups,
                    &experts,
                    &inputs,
                    false,
                    chunk,
                    enabled && name.starts_with("expert_spread"),
                    false,
                );
            });
            let us = now.elapsed().as_micros();
            if turn >= 2 {
                times[enabled as usize].push(us);
            }
            let bits: Vec<_> = out
                .as_flattened()
                .iter()
                .map(|x| {
                    assert!(x.is_finite());
                    x.to_bits()
                })
                .collect();
            if let Some(ref reference) = expected {
                assert!(reference == &bits);
            } else {
                expected = Some(bits);
            }
        }
        for (i, t) in times.iter_mut().enumerate() {
            t.sort_unstable();
            println!(
                "{} kind={kind} enabled={i} groups={} median_us={} range={}..{}",
                name,
                lengths.len(),
                (t[4] + t[5]) / 2,
                t[0],
                t[9]
            );
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD"]
fn real_router_precision() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    for l in 0..40 {
        check_compact(load_router(&mut r, &idx, l).unwrap());
    }
}
#[cfg(all(test, feature = "runtime"))]
fn check_compact(w: Vec<f32>) {
    let mut r = Router::Full(w.clone());
    assert!(r.compact(true));
    let inputs: [[f32; 2048]; 6] = std::array::from_fn(crate::gdn::sample);
    let expected = inputs.each_ref().map(|v| route(&w, v));
    assert_eq!(r.one(&inputs[0]), expected[0]);
    let Router::Compact(c) = &r else { panic!() };
    assert_eq!(tile::<1, 6, _>(c, inputs.each_ref(), expand), expected);
    assert_eq!(compact_six(c, inputs.each_ref()), expected);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        if std::is_x86_feature_detected!("avx512f") {
            for (j, block) in c
                .as_chunks::<2048>()
                .0
                .as_chunks::<8>()
                .0
                .iter()
                .enumerate()
            {
                let eight = unsafe { paired_logits(block, inputs.each_ref()) };
                for (half, four) in block.as_chunks::<4>().0.iter().enumerate() {
                    let scores = unsafe { paired_logits(four, inputs.each_ref()) };
                    for (r, row) in scores.iter().enumerate() {
                        for (i, score) in row.iter().enumerate() {
                            let index = 4 * half + r;
                            let reference = crate::qsa::dot(
                                &w.as_chunks::<2048>().0[j * 8 + index],
                                &inputs[i],
                            );
                            assert_eq!(score.to_bits(), reference.to_bits());
                            assert_eq!(eight[index][i].to_bits(), reference.to_bits());
                        }
                    }
                }
            }
            assert_eq!(paired_router::<4>(c, inputs.each_ref()), expected);
            assert_eq!(paired_router::<8>(c, inputs.each_ref()), expected);
        }
        // Check all 1,536 logits, including rows outside the top eight.
        let rows = c.as_chunks::<2048>().0;
        for (j, block) in rows.as_chunks::<4>().0.iter().enumerate() {
            let scores = unsafe { compact_dot6::<4, false>(block, inputs.each_ref()) };
            for (r, row) in scores.iter().enumerate() {
                for (i, score) in row.iter().enumerate() {
                    let reference =
                        crate::qsa::dot(&w.as_chunks::<2048>().0[j * 4 + r], &inputs[i]);
                    assert_eq!(score.to_bits(), reference.to_bits());
                }
            }
        }
        assert_eq!(compact_rows::<4, true>(c, inputs.each_ref()), expected);
        assert_eq!(compact_rows::<4, false>(c, inputs.each_ref()), expected);
        assert_eq!(compact_rows::<2, false>(c, inputs.each_ref()), expected);
        assert_eq!(compact_rows::<1, false>(c, inputs.each_ref()), expected);
    }
    assert!(!r.compact(false));
    let Router::Full(full) = r else { panic!() };
    assert!(full.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires UD-Q4_K_M first shard"]
fn profile_expert_reads() {
    use rayon::prelude::*;
    use std::time::Instant;
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.broadcast(|_| {
        SHARE_Q45.set(true);
        SHARE_IQ4.set(true);
    });
    for id in [0, 3, 7, 12] {
        let mut layer = Layer::load(&mut r, &idx, id).unwrap();
        layer.wide_q45 = true;
        for (batch, data) in [
            (
                1,
                include_bytes!("../../../profiles/m1-qwen4/single.routes").as_slice(),
            ),
            (
                6,
                include_bytes!("../../../profiles/m1-qwen4/six.routes").as_slice(),
            ),
        ] {
            let width = batch * 8;
            let mut stats: [Vec<u128>; 4] = Default::default();
            for round in 0..52 {
                let start = round * (data.len() / width) / 52 * width;
                let route = &data[start..start + width];
                let top: Vec<[(usize, f32); 8]> = route
                    .chunks_exact(8)
                    .map(|ids| std::array::from_fn(|j| (ids[j] as usize, (8 - j) as f32 / 36.)))
                    .collect();
                let inputs: Vec<[Input; 8]> = (0..batch)
                    .map(|i| {
                        std::array::from_fn(|j| {
                            quant(&quant_fixture((48 * round + 8 * i + j + 1) as u32))
                        })
                    })
                    .collect();
                let mut ids = route.to_vec();
                ids.sort_unstable();
                ids.dedup();
                let matrices: Vec<_> = ids
                    .iter()
                    .flat_map(|&i| &layer.experts[i as usize])
                    .collect();
                let run = || {
                    pool.install(|| {
                        if batch == 1 {
                            layer.expert_jobs::<8>(&top, &inputs)
                        } else {
                            layer.expert_jobs::<48>(&top, &inputs)
                        }
                    })
                };
                // Separate scan for reference, not a decomposition of kernel time.
                let scan = || {
                    pool.install(|| {
                        matrices
                            .par_iter()
                            .map(|m| m.1.chunks(64).map(|line| line[0] as u64).sum::<u64>())
                            .sum::<u64>()
                    })
                };
                let mut times = [0; 4];
                times[0] = matrices.iter().map(|m| m.1.len() as u128).sum();
                let mut expected = None;
                for step in 0..3 {
                    let mode = (round + step) % 3;
                    let t = Instant::now();
                    if mode == 0 {
                        std::hint::black_box(scan());
                        times[1] = t.elapsed().as_micros();
                    } else {
                        let out = run();
                        times[2 + usize::from(expected.is_some())] = t.elapsed().as_micros();
                        let bits: Vec<_> = out
                            .as_flattened()
                            .iter()
                            .map(|x| {
                                assert!(x.is_finite());
                                x.to_bits()
                            })
                            .collect();
                        if let Some(reference) = &expected {
                            assert_eq!(reference, &bits);
                        } else {
                            expected = Some(bits);
                        }
                    }
                }
                if round >= 4 {
                    for (v, t) in stats.iter_mut().zip(times) {
                        v.push(t);
                    }
                }
            }
            let [bytes, scan, first, repeat] = stats.map(|mut v| {
                v.sort_unstable();
                v[v.len() / 2]
            });
            eprintln!("reads layer={id} batch={batch} bytes={bytes} scan_us={scan} first_us={first} repeat_us={repeat}");
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires UD-Q4_K_M first shard and recorded six routes"]
fn profile_six_queue() {
    use std::time::Instant;
    let pipe = std::env::var("QROX_PROFILE_PIPE").as_deref() == Ok("1");
    let borrow = pipe && std::env::var("QROX_PROFILE_BORROW").as_deref() == Ok("1");
    let synthetic = pipe && std::env::var("QROX_PROFILE_SYNTHETIC").as_deref() == Ok("1");
    eprintln!("six pipe={pipe} synthetic={synthetic}");
    let mut real = (!synthetic).then(|| {
        let mut r = std::io::BufReader::new(
            std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
        );
        let idx = Index::scan(&mut r).unwrap();
        (r, idx)
    });
    let finishing = std::env::var("QROX_PROFILE_FINISH").as_deref() == Ok("1");
    let balance = std::env::var("QROX_PROFILE_SIX_BALANCE").as_deref() == Ok("1");
    let split = std::env::var("QROX_PROFILE_SIX_SPLIT").as_deref() == Ok("1");
    let quarters = std::env::var("QROX_PROFILE_QUARTERS")
        .ok()
        .map(|v| v.parse::<usize>().unwrap());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(quarters.unwrap_or(4))
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let data = include_bytes!("../../../profiles/m1-qwen4/six.routes");
    for id in [0, 3, 7, 12] {
        let mut layer = if let Some((r, idx)) = real.as_mut() {
            Layer::load(r, idx, id as u32).unwrap()
        } else {
            match id {
                0 => synthetic_ffn(23, 136),
                3 => synthetic_ffn(12, 144),
                7 => synthetic_ffn(13, 176),
                _ => synthetic_ffn(14, 210),
            }
        };
        layer.wide_q45 = true;
        let mut times: [Vec<u128>; 4] = Default::default();
        for round in 0..104 {
            let start = (round * (data.len() / 48) / 104) * 48;
            let top: Vec<[(usize, f32); 8]> = data[start..start + 48]
                .chunks_exact(8)
                .map(|ids| std::array::from_fn(|j| (ids[j] as usize, (8 - j) as f32 / 36.)))
                .collect();
            let inputs: Vec<[Input; 8]> = (0..6)
                .map(|i| {
                    std::array::from_fn(|j| {
                        quant(&quant_fixture((48 * round + 8 * i + j + 1) as u32))
                    })
                })
                .collect();
            let mut expected = None;
            for step in 0..4 {
                let mode = (round + step) % 4;
                layer.spread_groups =
                    !pipe && mode == 1 && (balance || (!split && quarters.is_none()));
                pool.broadcast(|_| {
                    SHARE_Q45.set(true);
                    SHARE_IQ4.set(true);

                    if borrow {
                        BORROW_INPUTS.set(mode % 2 == 1);
                        SIX_BALANCE.set(mode < 2);
                        SIX_PIPE.set(if mode < 2 {
                            SixPipe::Off
                        } else {
                            SixPipe::Local
                        });
                    } else if pipe {
                        SIX_BALANCE.set(mode == 0);
                        SIX_PIPE.set(
                            [SixPipe::Off, SixPipe::Local, SixPipe::Halves, SixPipe::Tail][mode],
                        );
                    } else if finishing {
                        SIX_BALANCE.set(mode != 0);
                        SIX_FINISH.set([0, 0, 2, 1][mode]);
                    } else if balance {
                        SIX_BALANCE.set(mode == 3);
                        SIX_QUEUE.set(mode == 2);
                    } else if split {
                        SIX_SPLIT.set(mode % 2 != 0);
                        GROUP_QUARTERS.set(if mode >= 2 { 2 } else { 0 });
                    } else if quarters.is_some() {
                        GROUP_QUARTERS.set([0, 0, 4, 2][mode]);
                        GROUP_HALVES.set(mode == 1);
                    } else {
                        GROUP_HALVES.set(mode == 3);
                        SIX_QUEUE.set(mode & 2 != 0);
                    }
                });
                let now = Instant::now();
                let out = pool.install(|| layer.expert_jobs::<48>(&top, &inputs));
                if round >= 8 {
                    times[mode].push(now.elapsed().as_micros());
                }
                let bits: Vec<_> = out
                    .as_flattened()
                    .iter()
                    .map(|v| {
                        assert!(v.is_finite());
                        v.to_bits()
                    })
                    .collect();
                if let Some(ref prev) = expected {
                    assert!(prev == &bits, "layer {id} mode {mode}");
                } else {
                    expected = Some(bits);
                }
            }
        }
        let ratios = [1, 2, 3].map(|m| {
            let mut r: Vec<_> = times[m]
                .iter()
                .zip(&times[if borrow && m == 3 { 2 } else { 0 }])
                .map(|(&x, &y)| x as f64 / y as f64)
                .collect();
            r.sort_by(f64::total_cmp);
            ((r[47] + r[48]) / 2., r.iter().filter(|&&x| x < 1.).count())
        });
        let medians = times.map(|mut t| {
            t.sort_unstable();
            (t[47] + t[48]) / 2
        });
        let modes = if borrow {
            "balance_borrow_local_localborrow"
        } else if pipe {
            "balance_local_halves_tail"
        } else if finishing {
            "base_balance_half_full"
        } else if balance {
            "base_spread_queue_balance"
        } else if split {
            "base_split_quarters_both"
        } else if quarters.is_some() {
            "base_halves_four_two"
        } else {
            "base_spread_queue_halves"
        };
        println!(
            "six layer={id} types={:?} {modes}_us={medians:?} ratios={ratios:?}",
            layer.experts[0].each_ref().map(|m| m.0)
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires UD-Q4_K_M first shard and recorded ledger routes"]
fn profile_ledger_queue() {
    measure_ledger(false);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "IQ4_XS pass width on recorded 240-position routes"]
fn profile_ledger_iq8() {
    measure_ledger(true);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "Full FFN and prompt tails with synthetic Q6_K weights"]
fn profile_prefill480_full() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.broadcast(|_| {
        EXPERT8.set(true);
        EXPERT_QUEUE.set(true);
        LANES16.set(q6::HAS_LANES16);
        PANEL_MIN.set(12);
    });
    let mut layer = synthetic_ffn(14, 210);
    layer.parallel_router = true;
    for experiment in ["width", "parallel", "reuse"] {
        for n in [480, 476] {
            let cache = PromptBuffer::default();
            let mut us = [vec![], vec![]];
            for round in 0..10 {
                let rows: Vec<_> = (0..n)
                    .map(|i| crate::gdn::sample(i + round * 480))
                    .collect();
                let x: Vec<_> = rows.iter().collect();
                let mut gold = None;
                for k in 0..2 {
                    let mode = (k + round) % 2;
                    pool.broadcast(|_| {
                        PROMPT_PAR.set(experiment == "parallel" && mode == 1);
                        REUSE_OUTPUTS.set(experiment == "reuse" && mode == 1);
                        PROMPT_BUFFER.set(Some(cache.clone()));
                    });
                    let now = std::time::Instant::now();
                    let result = pool.install(|| {
                        x.chunks(if experiment != "width" {
                            480
                        } else {
                            [240, 480][mode]
                        })
                        .map(|a| match a.len() {
                            480 => layer.grouped_many::<480, 3840>(a.try_into().unwrap()),
                            240 => layer.grouped_many::<240, 1920>(a.try_into().unwrap()),
                            _ => layer.grouped_tail(a),
                        })
                        .collect::<Vec<_>>()
                    });
                    if round >= 2 {
                        us[mode].push(now.elapsed().as_micros());
                    }
                    let bits: Vec<_> = result
                        .iter()
                        .flatten()
                        .flatten()
                        .map(|v| {
                            assert!(v.is_finite());
                            v.to_bits()
                        })
                        .collect();
                    assert_eq!(bits.len(), n * 2048);
                    if let Some(ref prev) = gold {
                        assert!(prev == &bits, "n={n} round={round}");
                    } else {
                        gold = Some(bits);
                    }
                }
            }
            let [a, b] = us.map(|mut t| {
                t.sort_unstable();
                (t[3] + t[4]) / 2
            });
            let retained = cache.lock().unwrap().len();
            assert_eq!(retained, if experiment == "reuse" { n * 8 } else { 0 });
            println!(
                "prefill480_full experiment={experiment} n={n} base_us={a} candidate_us={b} retained_rows={retained} speedup={:.3}",
                a as f64 / b as f64
            );
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "480 positions from recorded ledger routes"]
fn profile_prefill480() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let data = include_bytes!("../../../profiles/m1-qwen4/ledger.routes");
    pool.broadcast(|_| {
        SHARE_Q45.set(true);
        SHARE_IQ4.set(true);
        EXPERT8.set(true);
        EXPERT_QUEUE.set(true);
        IQ4_8.set(true);
        IQ4_PACK.set(q6::HAS_LANES16);
        IQ4_LANES16.set(q6::HAS_LANES16);
        Q45_LANES16.set(q6::HAS_LANES16);
        LANES16.set(q6::HAS_LANES16);
        PANEL_MIN.set(12);
    });
    for (id, kind, size) in [(0, 23, 136), (3, 12, 144), (7, 13, 176), (12, 14, 210)] {
        let layer = synthetic_ffn(kind, size);
        let mut us = [vec![], vec![]];
        let mut groups = [0; 2];
        for round in 0..10 {
            let start = id * 4096 + (round % 2) * 256;
            let top: Vec<[(usize, f32); 8]> = data[start..start + 3840]
                .chunks_exact(8)
                .map(|ids| std::array::from_fn(|j| (ids[j] as usize, (8 - j) as f32 / 36.)))
                .collect();
            let inputs: Vec<[Input; 8]> = (0..480)
                .map(|i| {
                    std::array::from_fn(|j| {
                        quant(&quant_fixture((3840 * round + 8 * i + j + 1) as u32))
                    })
                })
                .collect();
            let mut expected = None;
            for step in 0..2 {
                let mode = (round + step) % 2;
                let n = [240, 480][mode];
                if round >= 2 {
                    for batch in top.chunks(n) {
                        let mut seen = [false; 256];
                        for &(e, _) in batch.as_flattened() {
                            seen[e] = true;
                        }
                        groups[mode] += seen.into_iter().filter(|v| *v).count();
                    }
                }
                let now = std::time::Instant::now();
                let results = pool.install(|| {
                    if mode == 0 {
                        vec![
                            layer.expert_jobs::<1920>(&top[..240], &inputs[..240]),
                            layer.expert_jobs::<1920>(&top[240..], &inputs[240..]),
                        ]
                    } else {
                        vec![layer.expert_jobs::<3840>(&top, &inputs)]
                    }
                });
                if round >= 2 {
                    us[mode].push(now.elapsed().as_micros());
                }
                let bits: Vec<_> = results
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|v| {
                        assert!(v.is_finite());
                        v.to_bits()
                    })
                    .collect();
                assert_eq!(bits.len(), 480 * 2048);
                if let Some(ref prev) = expected {
                    assert!(prev == &bits, "layer {id} round {round}");
                } else {
                    expected = Some(bits);
                }
            }
        }
        let [a, b] = us.map(|mut t| {
            t.sort_unstable();
            (t[3] + t[4]) / 2
        });
        println!("prefill480 id={id} kind={kind} groups={groups:?} split_us={a} joint_us={b} speedup={:.3}",a as f64/b as f64);
    }
}

#[cfg(all(test, feature = "runtime"))]
fn measure_ledger(iq8: bool) {
    use std::time::Instant;
    let real = std::env::var_os("QROX_FIRST_SHARD").map(|path| {
        let mut r = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let idx = Index::scan(&mut r).unwrap();
        (r, idx)
    });
    let lpt = !iq8 && std::env::var("QROX_PROFILE_LPT").as_deref() == Ok("1");
    let hot = !iq8 && std::env::var_os("QROX_PROFILE_HOT").is_some();
    let pack = iq8 && std::env::var("QROX_PROFILE_PACK").as_deref() == Ok("1");
    let dual = iq8 && std::env::var("QROX_PROFILE_DUAL32").as_deref() == Ok("1");
    let q6dual = iq8 && std::env::var("QROX_PROFILE_Q6_DUAL32").as_deref() == Ok("1");
    let tails = dual || q6dual || iq8 && std::env::var("QROX_PROFILE_TAIL16").as_deref() == Ok("1");
    let lanes = tails || iq8 && std::env::var("QROX_PROFILE_IQ16").as_deref() == Ok("1");
    assert!(!lanes || q6::HAS_LANES16);
    assert!(iq8 || lpt || real.is_some());
    let mut real = real;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(
            if (hot || lpt) && std::env::var_os("QROX_PROFILE_EIGHT").is_some() {
                8
            } else {
                4
            },
        )
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let data = include_bytes!("../../../profiles/m1-qwen4/ledger.routes");
    for id in [0, 3, 7, 12] {
        if iq8 && !tails && id == 12 {
            continue;
        }
        let mut layer = if let Some((r, idx)) = real.as_mut() {
            Layer::load(r, idx, id as u32).unwrap()
        } else {
            let (kind, size) = if tails || lpt {
                match id {
                    3 => (12, 144),
                    7 => (13, 176),
                    12 => (14, 210),
                    _ => (23, 136),
                }
            } else {
                (23, 136)
            };
            if (dual && id == 12) || (lpt && id == 0) {
                synthetic_with_down(12, 144, (12, 144))
            } else {
                synthetic_ffn(kind, size)
            }
        };
        if iq8 && !tails {
            assert_eq!(layer.experts[0][0].0, 23);
        }
        layer.spread_groups = true;
        let mut times: [Vec<u128>; 4] = Default::default();
        for round in 0..12 {
            let start = id * 4096 + (round % 2) * 1920;
            let top: Vec<[(usize, f32); 8]> = data[start..start + 1920]
                .chunks_exact(8)
                .map(|ids| std::array::from_fn(|j| (ids[j] as usize, (8 - j) as f32 / 36.)))
                .collect();
            let inputs: Vec<[Input; 8]> = (0..240)
                .map(|i| {
                    std::array::from_fn(|j| {
                        quant(&quant_fixture((1920 * round + 8 * i + j + 1) as u32))
                    })
                })
                .collect();
            let mut expected = None;
            for step in 0..4 {
                let mode = (round + step) % 4;
                pool.broadcast(|_| {
                    SHARE_Q45.set(true);
                    SHARE_IQ4.set(true);
                    EXPERT8.set(true);
                    BALANCE_EXPERTS.set(if lpt {
                        false
                    } else if hot {
                        mode == 1
                    } else {
                        !lanes && !pack && mode & 1 != 0
                    });
                    HOT_ROWS.set(if hot { [0, 0, 96, 32][mode] } else { 0 });
                    IQ4_PACK.set(lanes || (pack && mode & 1 != 0));
                    IQ4_LANES16.set(tails || lanes && mode & 1 != 0);
                    if tails {
                        Q45_LANES32.set(dual && mode & 1 != 0);
                        Q6_LANES32.set(q6dual && mode & 1 != 0);
                        PANEL_MIN.set(if dual || q6dual {
                            [16, 16, 12, 12][mode]
                        } else {
                            [16, 14, 12, 10][mode]
                        });
                        Q45_FOLD.set(true);
                    }
                    Q45_LANES16.set(lanes);
                    LANES16.set(lanes);
                    EXPERT_QUEUE.set(if lpt {
                        mode == 1
                    } else {
                        hot || iq8 || mode & 2 != 0
                    });
                    EXPERT_LPT.set(if lpt { [0, 0, 1, 2][mode] } else { 0 });
                    IQ4_8.set(tails || iq8 && mode & 2 != 0);
                    IQ4_PLANES.set(iq8 && qrox::iq4::HAS_PLANES);
                    IQ4_FOLD.set(iq8 && qrox::iq4::HAS_PLANES);
                });
                let now = Instant::now();
                let out = pool.install(|| layer.expert_jobs::<1920>(&top, &inputs));
                if round >= 4 {
                    times[mode].push(now.elapsed().as_micros());
                }
                let bits: Vec<_> = out
                    .as_flattened()
                    .iter()
                    .map(|v| {
                        assert!(v.is_finite());
                        v.to_bits()
                    })
                    .collect();
                if let Some(ref prev) = expected {
                    assert!(prev == &bits, "layer {id} mode {mode}");
                } else {
                    expected = Some(bits);
                }
            }
        }
        let medians = times.map(|mut t| {
            t.sort_unstable();
            (t[3] + t[4]) / 2
        });
        let modes = if lpt {
            "spread_queue_lpt_local"
        } else if dual || q6dual {
            "p16_p32_tail16_tail32"
        } else if hot {
            "queue_balance_hot96_hot32"
        } else if tails {
            "min16_14_12_10"
        } else if lanes {
            "six_sixPlus16_eight_eightPlus16"
        } else if pack {
            "six_sixPacked_eight_eightPacked"
        } else if iq8 {
            "six_sixBalanced_eight_eightBalanced"
        } else {
            "spread_balance_queue_both"
        };
        println!(
            "ledger layer={id} types={:?} {modes}_us={medians:?}",
            layer.experts[0].each_ref().map(|m| m.0)
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
fn profile_prefill_width(layer: &mut Layer, source: &str) {
    use std::time::Instant;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    layer.spread_groups = true;
    layer.compact_router(true);
    pool.broadcast(|_| {
        SHARE_Q45.set(true);
        SHARE_IQ4.set(true);
    });
    let panels = std::env::var_os("QROX_PROFILE_PANELS").is_some();
    let mut times: [Vec<u128>; 6] = Default::default();
    let mut visits = [0usize; 6];
    let mut passes = [0usize; 6];
    for round in 0..24 {
        let base = crate::gdn::sample(300 + round);
        let rows: Vec<_> = (0..240)
            .map(|i| {
                let mut x = crate::gdn::sample(round * 240 + i);
                for (a, b) in x.iter_mut().zip(base) {
                    *a = 0.6 * *a + 0.8 * b;
                }
                x
            })
            .collect();
        let x: [_; 240] = std::array::from_fn(|i| &rows[i]);
        let top = pool.install(|| layer.choose(x));
        let mut expected = None;
        for shift in 0..6 {
            let mode = (round + shift) % 6;
            let width = if panels {
                [30, 30, 120, 120, 240, 240][mode]
            } else {
                [6, 30, 120, 240, 240, 240][mode]
            };
            pool.broadcast(|_| {
                ROW_CACHE.set(panels && mode % 2 == 1);
                LANES16.set(!panels && mode >= 4);
                Q45_LANES16.set(!panels && mode == 5);
            });
            let start = Instant::now();
            let out = pool.install(|| match width {
                6 => x
                    .chunks_exact(6)
                    .flat_map(|a| layer.grouped(a.try_into().unwrap()))
                    .collect::<Vec<_>>(),
                30 => x
                    .chunks_exact(30)
                    .flat_map(|a| layer.grouped_many::<30, 240>(a.try_into().unwrap()))
                    .collect(),
                120 => x
                    .chunks_exact(120)
                    .flat_map(|a| layer.grouped_many::<120, 960>(a.try_into().unwrap()))
                    .collect(),
                _ => layer.grouped_many::<240, 1920>(x),
            });
            let us = start.elapsed().as_micros();
            assert_eq!(out.len(), 240);
            let bits: Vec<_> = out
                .iter()
                .flatten()
                .map(|v| {
                    assert!(v.is_finite());
                    v.to_bits()
                })
                .collect();
            if let Some(ref reference) = expected {
                assert!(&bits == reference, "{source} round={round} width={width}");
            } else {
                expected = Some(bits);
            }
            if round >= 6 {
                times[mode].push(us);
                for group in top.chunks_exact(width) {
                    let mut counts = [0usize; 256];
                    for &(id, _) in group.iter().flatten() {
                        counts[id] += 1;
                    }
                    visits[mode] += counts.iter().filter(|&&n| n > 0).count();
                    // Model the six-wide path independent of hardware counters.
                    passes[mode] += counts.iter().map(|n| n.div_ceil(6)).sum::<usize>();
                }
            }
        }
    }
    let us = times.map(|mut t| {
        t.sort_unstable();
        t[9]
    });
    if panels {
        println!(
            "panel_width source={source} kinds={:?} us_30_120_240_pairs={us:?}",
            layer.experts[0].each_ref().map(|m| m.0)
        );
        return;
    }
    println!(
        "prefill_width source={source} kinds={:?} mean_groups={:?} modeled_passes6={:?} lanes16_supported={} us_6_30_120_240_q6_q645={us:?}",
        layer.experts[0].each_ref().map(|m| m.0),
        visits.map(|n| n as f32 / 18.),
        passes.map(|n| n as f32 / 18.),
        q6::HAS_LANES16
    );
}

#[cfg(all(test, feature = "runtime"))]
fn profile_full_layer(mut layer: Layer, source: &str) {
    if std::env::var_os("QROX_PROFILE_WIDTH").is_some() {
        return profile_prefill_width(&mut layer, source);
    }
    use std::time::Instant;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    // Correlate positions to allow some reuse, but rotate inputs between
    // rounds. Each configuration sees identical data for a given round.
    let samples: Vec<_> = (0..8)
        .map(|i| {
            let base = crate::gdn::sample(300 + i);
            let mut rows: Vec<_> = (0..30).map(|j| crate::gdn::sample(30 * i + j)).collect();
            for row in &mut rows {
                for (a, b) in row.iter_mut().zip(base) {
                    *a = 0.6 * *a + 0.8 * b;
                }
            }
            rows
        })
        .collect();
    let kinds = layer.experts[0].each_ref().map(|m| m.0);
    let pair_test = std::env::var_os("QROX_PROFILE_ROUTER_PAIR").is_some();
    for n in [1, 6, 30] {
        if pair_test && n == 1 {
            continue;
        }
        let mut times = vec![Vec::new(); if pair_test { 2 } else { 12 }];
        let mut distinct = 0;
        for round in 0..24 {
            let rows = &samples[round % 8];
            let mut expected = None;
            for shift in 0..times.len() {
                let index = (round + shift) % times.len();
                layer.paired_router = pair_test && index == 1;
                let mode = if pair_test { 3 } else { index };
                layer.parallel_router = matches!(mode, 1 | 4);
                assert_eq!(
                    layer.compact_router(matches!(mode, 2 | 3 | 5..=11)),
                    matches!(mode, 2 | 3 | 5..=11)
                );
                layer.spread_groups = mode >= 3;
                pool.broadcast(|_| {
                    JOIN_PROJECTIONS.set(mode == 8);
                    REUSE_OUTPUTS.set(mode == 5);
                    REUSE_GROUPS.set(mode == 11);
                    Q6_PACKED.set(matches!(mode, 9 | 10));
                    Q6_CENTERED.set(match mode {
                        6 | 9 if q6::HAS_CENTERED => 6,
                        7 | 10 if q6::HAS_CENTERED => 2,
                        _ => 0,
                    });
                    IQ4_PLANES.set(mode == 6 && qrox::iq4::HAS_PLANES);
                    SHARE_Q45.set(mode >= 3);
                    SHARE_IQ4.set(mode >= 3)
                });
                let x: [_; 30] = std::array::from_fn(|i| &rows[i]);
                let start = Instant::now();
                let out = pool.install(|| match n {
                    1 => vec![layer.step(x[0])],
                    6 => layer.grouped(x[..6].try_into().unwrap()),
                    30 => layer.grouped_many::<30, 240>(x),
                    _ => unreachable!(),
                });
                let elapsed = start.elapsed().as_micros();
                if round >= 8 {
                    times[index].push(elapsed);
                }
                let bits: Vec<_> = out
                    .as_flattened()
                    .iter()
                    .map(|v| {
                        assert!(v.is_finite());
                        v.to_bits()
                    })
                    .collect();
                assert_eq!(bits.len(), n * 2048);
                if let Some(ref reference) = expected {
                    assert!(
                        &bits == reference,
                        "{source} n={n} mode={mode} round={round}"
                    );
                } else {
                    expected = Some(bits);
                }
            }
            if round >= 8 {
                let mut used = [false; 256];
                for v in &rows[..n] {
                    for (id, _) in pool.install(|| layer.router.one(v)) {
                        used[id] = true;
                    }
                }
                distinct += used.iter().filter(|v| **v).count();
            }
        }
        let us: Vec<_> = times
            .into_iter()
            .map(|mut t| {
                t.sort_unstable();
                (t[7] + t[8]) / 2
            })
            .collect();
        if pair_test {
            println!("ffn_router_pair source={source} kinds={kinds:?} n={n} mean_experts={:.1} us_compact_paired={us:?}",distinct as f32/16.);
            continue;
        }
        println!("ffn_full source={source} kinds={kinds:?} n={n} mean_experts={:.1} us_default_rows_compact_combined_rowscombined_reuse_planesAndCentered_small_join_packed_packedSmall_scratch={us:?}",distinct as f32/16.);
    }
}

#[cfg(all(test, feature = "runtime"))]
fn profile_routes<const B: usize, const J: usize>(layer: &Layer, kind: u32, data: &[u8]) {
    use std::time::Instant;
    let (routes, tail) = data.as_chunks::<J>();
    assert!(tail.is_empty());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let inputs: Vec<[Input; 8]> = (0..B)
        .map(|i| std::array::from_fn(|j| quant(&quant_fixture((8 * i + j + 1) as u32))))
        .collect();
    let pack = std::env::var_os("QROX_PROFILE_PACK").is_some();
    let iqfold = std::env::var_os("QROX_PROFILE_IQFOLD").is_some();
    let two = std::env::var_os("QROX_PROFILE_TWO").is_some();
    let pair45 = std::env::var_os("QROX_PROFILE_PAIR45").is_some();
    let single45 = std::env::var_os("QROX_PROFILE_SINGLE45").is_some();
    let seeds = two && std::env::var_os("QROX_PROFILE_SEEDS").is_some();
    let planes = std::env::var_os("QROX_PROFILE_Q45_PLANES").is_some();
    let shared_planes = planes && B == 6 && std::env::var_os("QROX_PROFILE_Q45_SHARED").is_some();
    let grouped6 = std::env::var_os("QROX_PROFILE_Q6_SCALES").is_some();
    let stream6 = std::env::var_os("QROX_PROFILE_Q6_STREAM").is_some();
    let aligned6 = stream6 || grouped6 || std::env::var_os("QROX_PROFILE_Q6_ALIGNED").is_some();
    let modes = if stream6 && matches!(B, 2 | 8) {
        4
    } else if stream6 && B == 1 {
        6
    } else if aligned6 {
        if B == 1 {
            2
        } else {
            3
        }
    } else if planes {
        3
    } else if seeds {
        7
    } else if two || pair45 || single45 {
        3
    } else if iqfold && B > 1 {
        3
    } else if iqfold || pack {
        2
    } else if kind == 14 && q6::HAS_CENTERED {
        8
    } else if matches!(kind, 12 | 13) && q6::HAS_LANES16 {
        4
    } else if kind == 23 && qrox::iq4::HAS_PLANES {
        3
    } else {
        2
    };
    const N: usize = 96;
    let mut times = [[0u64; N]; 8];
    let mut distinct = [0; N];
    // Balance cache order across evenly spaced samples of the real routing trace.
    // Rotate the starting mode across full passes so each mode goes first
    // once on every route, including those with little expert overlap.
    let passes = if aligned6 || planes { modes } else { 1 };
    for (pass, i) in (0..passes).flat_map(|p| (0..N + 6).map(move |i| (p, i))) {
        let route = routes[(i % N) * routes.len() / N];
        if i >= 6 {
            let mut seen = [false; 256];
            for id in route {
                seen[id as usize] = true;
            }
            distinct[i - 6] = seen.iter().filter(|&&v| v).count();
        }
        let top: [[(usize, f32); 8]; B] = std::array::from_fn(|r| {
            std::array::from_fn(|j| (route[r * 8 + j] as usize, (8 - j) as f32 / 36.0))
        });
        let mut expected = None;
        for step in 0..modes {
            let mode = (i + step + pass) % modes;
            pool.broadcast(|_| {
                if aligned6 || planes || pair45 || single45 {
                    crate::shared::SIMD_QUANT.set(true);
                    SHARE_Q45.set(true);
                    Q45_FOLD.set(true);
                    FIXED_K.set([true; 2]);
                    SHARE_IQ4.set(true);
                    IQ4_PLANES.set(true);
                    IQ4_FOLD.set(true);
                    Q6_CENTERED.set(6);
                    Q6_FUSED.set(true);
                    Q6_FOLD.set(true);
                    Q6_TWO.set(PAIRED_WIDTHS);
                    if aligned6 {
                        if stream6 && B == 2 {
                            // Isolate singleton projections within a two-position
                            // verification. Shared Experts keep the same kernel.
                            Q6_BLOCKS4.set(true);
                            Q6_ROW_GATE.set(mode & 2 != 0);
                            Q6_SHUFFLE_DOWN.set(mode & 1 != 0);
                            return;
                        }
                        Q6_BLOCKS4.set(B == 1 || mode > 0);
                        Q6_ALIGNED.set(!stream6 && !grouped6 && mode == modes - 1);
                        // Single sequence: default, gate/up, down, both, sparse down, shuffle down.
                        Q6_SHUFFLE_DOWN
                            .set(stream6 && ((B == 1 && mode == 5) || (B == 8 && mode == 3)));
                        Q6_SPARSE_DOWN.set(stream6 && B == 1 && mode == 4);
                        Q6_STREAM.set(if stream6 && B == 1 {
                            [mode < 4 && mode & 1 != 0, mode & 2 != 0]
                        } else {
                            [stream6 && mode == 2; 2]
                        });
                        Q6_SCALES.set(grouped6 && mode == modes - 1);
                    } else if shared_planes {
                        Q45_SHARED_PLANES.set(mode != 0);
                        Q45_PLANES.set(mode == 2);
                    } else if planes {
                        Q45_PLANES.set(mode == 1);
                        Q45_BLOCKS4.set(usize::from(mode == 2));
                    } else if single45 {
                        Q45_BLOCKS4.set([0, 1, 3][mode]);
                    } else {
                        Q45_TWO.set([0, 1 << 2, PAIRED_WIDTHS][mode]);
                    }
                    return;
                }
                if two {
                    crate::shared::SIMD_QUANT.set(true);
                    Q6_FUSED.set(true);
                    Q6_FOLD.set(true);
                    Q6_CENTERED.set(6);
                    if seeds {
                        Q6_TWO.set(PAIRED_WIDTHS);
                        Q6_SEEDS
                            .set([[0, 0], [0, 2], [0, 4], [2, 2], [4, 4], [0, 1], [1, 1]][mode]);
                    } else {
                        Q6_TWO.set([0, 1 << 2, PAIRED_WIDTHS][mode]);
                    }
                    return;
                }
                if iqfold {
                    crate::shared::SIMD_QUANT.set(true);
                    SHARE_Q45.set(true);
                    SHARE_IQ4.set(true);
                    IQ4_PLANES.set(true);
                    Q45_FOLD.set(true);
                    IQ4_FOLD.set(mode != 0);
                    IQ4_BLOCKS4.set(mode == modes - 1);
                    return;
                }
                if pack {
                    crate::shared::SIMD_QUANT.set(true);
                    LEGACY_PACK.set(mode == 0);
                    SHARE_Q45.set(true);
                    SHARE_IQ4.set(true);
                    Q6_BLOCKS4.set(B == 1 && q6::HAS_CENTERED);
                    Q6_FUSED.set(q6::HAS_CENTERED);
                    Q6_FOLD.set(q6::HAS_CENTERED);
                    Q6_CENTERED.set(if q6::HAS_CENTERED { 6 } else { 0 });
                    Q6_PACKED.set(q6::HAS_CENTERED);
                    return;
                }
                Q45_FOLD.set(mode >= 2 && matches!(kind, 12 | 13));
                Q45_COLUMNS.set(mode == 3 && matches!(kind, 12 | 13));
                SHARE_Q45.set(mode != 0);
                SHARE_IQ4.set(mode != 0);
                IQ4_PLANES.set(mode == 2);
                Q6_BLOCKS4.set(kind == 14 && mode == 7);
                Q6_FUSED.set(kind == 14 && mode >= 5);
                Q6_FOLD.set(kind == 14 && matches!(mode, 2 | 4 | 6 | 7));
                Q6_CENTERED.set(if kind == 14 && mode != 0 && q6::HAS_CENTERED {
                    if mode >= 3 {
                        6
                    } else {
                        2
                    }
                } else {
                    0
                });
                Q6_PACKED.set(kind == 14 && mode != 0);
            });
            let start = Instant::now();
            let out = pool.install(|| layer.expert_jobs::<J>(&top, &inputs));
            let ns = start.elapsed().as_nanos() as u64;
            if i >= 6 {
                times[mode][i - 6] += ns;
            }
            let bits = out
                .as_flattened()
                .iter()
                .map(|v| {
                    assert!(v.is_finite());
                    v.to_bits()
                })
                .collect::<Vec<_>>();
            if let Some(ref reference) = expected {
                assert!(reference == &bits, "kind={kind} mode={mode} sample={i}");
            } else {
                expected = Some(bits);
            }
        }
    }
    if passes > 1 {
        for row in &mut times[..modes] {
            for ns in row {
                *ns /= passes as u64;
            }
        }
    }
    for mode in 0..modes {
        if (iqfold && mode == modes - 1)
            || (mode == 3 && matches!(kind, 12 | 13))
            || (mode == 2 && matches!(kind, 12..=14))
            || (kind == 14 && matches!(mode, 4 | 6 | 7))
        {
            let mut ratios: [f64; N] =
                std::array::from_fn(|i| times[mode][i] as f64 / times[mode - 1][i] as f64);
            ratios.sort_by(f64::total_cmp);
            println!(
                "fold batch={B} kind={kind} mode={mode} paired_ratio={:.4} wins={}",
                (ratios[N / 2 - 1] + ratios[N / 2]) / 2.,
                ratios.iter().filter(|&&r| r < 1.).count()
            );
        }
        let mut ns = times[mode];
        let mut ratios: [f64; N] = std::array::from_fn(|i| ns[i] as f64 / times[0][i] as f64);
        if mode != 0 {
            for (lo, hi) in [(1, 15), (16, 19), (20, 48)] {
                let mut subset: Vec<_> = ratios
                    .iter()
                    .copied()
                    .zip(distinct)
                    .filter_map(|(r, n)| (lo..=hi).contains(&n).then_some(r))
                    .collect();
                subset.sort_by(f64::total_cmp);
                let n = subset.len();
                if n > 0 {
                    let ratio = (subset[(n - 1) / 2] + subset[n / 2]) * 0.5;
                    println!("route_overlap batch={B} kind={kind} mode={mode} distinct={lo}-{hi} samples={n} paired_ratio={ratio:.4}");
                }
            }
        }
        ns.sort_unstable();
        ratios.sort_by(f64::total_cmp);
        println!("routes batch={B} kind={kind} mode={mode} samples={N} median_us={:.1} total_ms={:.1} paired_ratio={:.4} wins={}",(ns[N/2-1]+ns[N/2]) as f64/2000.,ns.iter().sum::<u64>() as f64/1e6,(ratios[N/2-1]+ratios[N/2])/2.,ratios.iter().filter(|&&r|r<1.).count());
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "one full FFN with synthetic weights and inputs"]
fn profile_full_ffn() {
    for (kind, size) in [(23, 136), (12, 144), (13, 176), (14, 210)] {
        if std::env::var_os("QROX_PROFILE_Q6_STREAM").is_some()
            || std::env::var_os("QROX_PROFILE_Q6_ALIGNED").is_some()
            || std::env::var_os("QROX_PROFILE_Q6_SCALES").is_some()
        {
            if kind == 14 {
                assert!(q6::HAS_CENTERED);
                let layer = synthetic_ffn(kind, size);
                profile_routes::<1, 8>(
                    &layer,
                    kind,
                    include_bytes!("../../../profiles/m1-qwen4/single.routes"),
                );
                profile_routes::<6, 48>(
                    &layer,
                    kind,
                    include_bytes!("../../../profiles/m1-qwen4/six.routes"),
                );

                if std::env::var_os("QROX_PROFILE_Q6_STREAM").is_some() {
                    // First two positions of each five-token speculation,
                    // keeping the same layer and preserving Expert overlap.
                    let (five, tail) =
                        include_bytes!("../../../profiles/m1-qwen4/mtp5.routes").as_chunks::<40>();
                    assert!(tail.is_empty());
                    let pairs: Vec<_> = five.iter().flat_map(|row| row[..16].iter().copied()).collect();
                    println!("mtp5 first pair modes=blocks4,shuffle_down,row_gate,both");
                    profile_routes::<2, 16>(&layer, kind, &pairs);
                    // Synthetic 8-way batches. Vary overlap by appending two
                    // routes from the same record or from a different record.
                    let (six, tail) =
                        include_bytes!("../../../profiles/m1-qwen4/six.routes").as_chunks::<48>();
                    assert!(tail.is_empty());
                    for offset in [0, 17] {
                        let mut eight = Vec::with_capacity(six.len() * 64);
                        for (i, record) in six.iter().enumerate() {
                            eight.extend_from_slice(record);
                            eight.extend_from_slice(&six[(i + offset) % six.len()][..16]);
                        }
                        println!("synthetic batch=8 extra_route_offset={offset}");
                        profile_routes::<8, 64>(&layer, kind, &eight);
                    }
                }
            }
            continue;
        }
        if std::env::var_os("QROX_PROFILE_Q45_PLANES").is_some() {
            if kind != 14 {
                let layer = if kind == 12 {
                    synthetic_with_down(kind, size, (13, 176))
                } else {
                    synthetic_ffn(kind, size)
                };
                profile_routes::<1, 8>(
                    &layer,
                    kind,
                    include_bytes!("../../../profiles/m1-qwen4/single.routes"),
                );
                profile_routes::<6, 48>(
                    &layer,
                    kind,
                    include_bytes!("../../../profiles/m1-qwen4/six.routes"),
                );
            }
            continue;
        }
        if std::env::var_os("QROX_PROFILE_ROUTER_PAIR").is_some() {
            let layer = if kind == 12 {
                synthetic_with_down(kind, size, (13, 176))
            } else {
                synthetic_ffn(kind, size)
            };
            profile_full_layer(layer, "synthetic");
            continue;
        }
        let iqfold = std::env::var_os("QROX_PROFILE_IQFOLD").is_some();
        let two = std::env::var_os("QROX_PROFILE_TWO").is_some();
        let single45 = std::env::var_os("QROX_PROFILE_SINGLE45").is_some();
        let mixed45 = single45 || std::env::var_os("QROX_PROFILE_PAIR45").is_some();
        if mixed45 && !matches!(kind, 12 | 13) {
            continue;
        }
        if two && kind != 14 {
            continue;
        }
        if iqfold && kind != 23 {
            continue;
        }
        let layer = if kind == 12 && mixed45 {
            synthetic_with_down(kind, size, (13, 176))
        } else {
            synthetic_ffn(kind, size)
        };
        let pack = std::env::var_os("QROX_PROFILE_PACK").is_some();
        if std::env::var_os("QROX_PROFILE_WIDTH").is_none()
            && (pack || kind != 14 || q6::HAS_CENTERED)
        {
            if !two && (pack || iqfold || single45 || kind == 14) {
                profile_routes::<1, 8>(
                    &layer,
                    kind,
                    include_bytes!("../../../profiles/m1-qwen4/single.routes"),
                );
            }
            profile_routes::<6, 48>(
                &layer,
                kind,
                include_bytes!("../../../profiles/m1-qwen4/six.routes"),
            );
        }
        if std::env::var_os("QROX_ROUTES_ONLY").is_none() {
            profile_full_layer(layer, "synthetic");
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "real layer weights, requires QROX_FIRST_SHARD"]
fn profile_real_ffn() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    let layer = Layer::load(&mut r, &idx, 0).unwrap();
    profile_full_layer(layer, "gguf0");
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD, compares all four- and five-lane tails"]
fn profile_live_experts() {
    let synthetic = std::env::var("QROX_PROFILE_SYNTHETIC").as_deref() == Ok("1");
    let mut real = (!synthetic).then(|| {
        let mut r = std::io::BufReader::new(
            std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
        );
        let idx = Index::scan(&mut r).unwrap();
        (r, idx)
    });
    let prefix = std::env::var("QROX_PROFILE_DRAFT_PREFIX").as_deref() == Ok("1");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let layers: &[u32] = if prefix { &[0, 7] } else { &[0] };
    for &id in layers {
        let layer = if let Some((r, idx)) = real.as_mut() {
            Layer::load(r, idx, id).unwrap()
        } else if id == 0 {
            synthetic_ffn(23, 136)
        } else {
            synthetic_ffn(14, 210)
        };
        for n in (if prefix { 2 } else { 4 })..=5 {
            let mut times: [Vec<u128>; 3] = Default::default();
            for round in 0..if prefix { 36 } else { 6 } {
                for mask in
                    (0u32..64).filter(|v| v.count_ones() == n && (!prefix || *v == (1 << n) - 1))
                {
                    let live: Vec<_> = (0..6).filter(|&i| mask & (1 << i) != 0).collect();
                    let rows: [_; 6] = std::array::from_fn(|i| {
                        crate::gdn::sample(6 * (round * 64 + mask as usize) + i)
                    });
                    let mut outputs = [Vec::new(), Vec::new(), Vec::new()];
                    for step in 0..3 {
                        let mode = (round + step) % 3;
                        let now = std::time::Instant::now();
                        outputs[mode] = pool.install(|| {
                            LIVE_COLUMNS.set(mode == 2);
                            if mode == 0 {
                                layer.grouped(rows.each_ref())
                            } else {
                                layer.grouped_live(rows.each_ref(), &live)
                            }
                        });
                        if !prefix || round >= 4 {
                            times[mode].push(now.elapsed().as_micros());
                        }
                    }
                    for output in &outputs[1..] {
                        assert_eq!(output.len(), live.len());
                        for (&i, row) in live.iter().zip(output) {
                            assert!(
                                outputs[0][i]
                                    .iter()
                                    .zip(row)
                                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                                "mask={mask} lane={i}"
                            );
                        }
                    }
                }
            }
            println!(
                "layer={id} live={n} full/live/columns median_us={:?}",
                times.map(|mut t| {
                    t.sort_unstable();
                    t[t.len() / 2]
                })
            );
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires QROX_FIRST_SHARD, compares partial prefill tiles"]
fn profile_prompt_tail() {
    fn old_width(n: usize) -> usize {
        match n {
            120.. => 120,
            30.. => 30,
            6.. => 6,
            _ => 1,
        }
    }
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    let mut layer = Layer::load(&mut r, &idx, 0).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    if std::env::var_os("QROX_PROFILE_WIDTH").is_some() {
        layer.spread_groups = true;
        layer.compact_router(true);
        pool.broadcast(|_| {
            SHARE_Q45.set(true);
            SHARE_IQ4.set(true);
        });
    }
    for n in [7, 41, 54, 119, 236] {
        let mut times = [Vec::new(), Vec::new()];
        let mut visits = [0; 2];
        for round in 0..14 {
            let rows: Vec<_> = (0..n)
                .map(|i| crate::gdn::sample(round * 240 + i))
                .collect();
            let x: Vec<_> = rows.iter().collect();
            let mut expected = None;
            for mode in [round % 2, 1 - round % 2] {
                let start = std::time::Instant::now();
                let out = pool.install(|| {
                    if mode == 1 {
                        return layer.grouped_tail(&x);
                    }
                    let mut out = Vec::with_capacity(n);
                    let mut rest = x.as_slice();
                    while !rest.is_empty() {
                        let len = old_width(rest.len());
                        let (batch, next) = rest.split_at(len);
                        match len {
                            120 => out
                                .extend(layer.grouped_many::<120, 960>(batch.try_into().unwrap())),
                            30 => {
                                out.extend(layer.grouped_many::<30, 240>(batch.try_into().unwrap()))
                            }
                            6 => out.extend(layer.grouped(batch.try_into().unwrap())),
                            _ => out.push(layer.step(batch[0])),
                        }
                        rest = next;
                    }
                    out
                });
                let us = start.elapsed().as_secs_f64() * 1e6;
                if round >= 2 {
                    times[mode].push(us);
                }
                assert_eq!(out.len(), n);
                let bits: Vec<_> = out
                    .iter()
                    .flatten()
                    .map(|x| {
                        assert!(x.is_finite());
                        x.to_bits()
                    })
                    .collect();
                if let Some(ref previous) = expected {
                    assert!(previous == &bits);
                } else {
                    expected = Some(bits);
                }
            }
            let routes: Vec<_> = x.iter().map(|a| layer.router.one(a)).collect();
            let distinct = |rows: &[[(usize, f32); 8]]| {
                let mut seen = [false; 256];
                for &(id, _) in rows.iter().flatten() {
                    seen[id] = true;
                }
                seen.into_iter().filter(|v| *v).count()
            };
            visits[1] += distinct(&routes);
            let mut rest = routes.as_slice();
            while !rest.is_empty() {
                let len = old_width(rest.len());
                visits[0] += distinct(&rest[..len]);
                rest = &rest[len..];
            }
        }
        let [old, new] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[5] + v[6]) / 2.
        });
        eprintln!("tail={n} old_us={old:.1} new_us={new:.1} visits={visits:?}");
    }
}

#[cfg(all(test, feature = "runtime"))]
fn synthetic_ffn(kind: u32, size: usize) -> Layer {
    synthetic_with_down(kind, size, if kind == 23 { (13, 176) } else { (14, 210) })
}

#[cfg(all(test, feature = "runtime"))]
fn synthetic_with_down(kind: u32, size: usize, down: (u32, usize)) -> Layer {
    let router = (0..256)
        .flat_map(|i| {
            crate::gdn::sample(500 + i).map(|v| expand(((v * 0.01).to_bits() >> 16) as u16))
        })
        .collect();
    test_layer(
        router,
        (0..256)
            .map(|i| fixture(kind, size, down, i + 7).1)
            .collect(),
    )
}

#[cfg(all(test, feature = "runtime"))]
#[test]
fn partial_shared_rows_keep_lane_order() {
    // All router logits tie, so only the first eight experts need storage.
    let layer = test_layer(
        vec![0.; 256 * 2048],
        (0..8)
            .map(|i| fixture(12, 144, (14, 210), i + 7).1)
            .collect(),
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let rows: [_; 11] = std::array::from_fn(crate::gdn::sample);
    let x = rows.each_ref();
    for n in [1, 5, 6, 8, 9, 10, 11] {
        let [a, b, c] = [0, 1, 2].map(|mode| {
            pool.broadcast(|_| {
                SHARED_TAIL.set(mode == 1);
                SHARED_COLUMNS.set(mode == 2);
            });
            pool.install(|| layer.grouped_tail(&x[..n]))
        });
        assert_eq!(a.len(), n);
        assert_eq!(b.len(), n);
        assert!(b
            .as_flattened()
            .iter()
            .map(|x| x.to_bits())
            .eq(c.as_flattened().iter().map(|x| x.to_bits())));
        for (x, y) in a.as_flattened().iter().zip(b.as_flattened()) {
            assert!(x.is_finite());
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
    let six = x[..6].try_into().unwrap();
    let full = pool.install(|| layer.grouped(six));
    for live in [&[1, 5][..], &[0, 2, 4], &[0, 1, 3, 5], &[0, 1, 2, 4, 5]] {
        let columns = pool.install(|| {
            LIVE_COLUMNS.set(true);
            layer.grouped_live(six, live)
        });
        let early = pool.install(|| {
            LIVE_COLUMNS.set(true);
            LIVE_JOIN.set(LiveJoin::RouterFirst);
            let out = layer.grouped_live(six, live);
            LIVE_JOIN.set(LiveJoin::Routed);
            out
        });
        assert!(early.as_flattened().iter().map(|x| x.to_bits())
            .eq(columns.as_flattened().iter().map(|x| x.to_bits())));
        let direct = pool.install(|| {
            LIVE_COLUMNS.set(true);
            LIVE_DIRECT_ADD.set(true);
            let out = layer.grouped_live(six, live);
            LIVE_DIRECT_ADD.set(false);
            out
        });
        assert!(direct.as_flattened().iter().map(|x| x.to_bits())
            .eq(columns.as_flattened().iter().map(|x| x.to_bits())));
        assert_eq!(columns.len(), live.len());
        for (row, &lane) in columns.iter().zip(live) {
            for (a, b) in row.iter().zip(&full[lane]) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
fn test_layer(router: Vec<f32>, experts: Vec<[Matrix; 3]>) -> Layer {
    Layer {
        parallel_router: false,
        tiled_router: false,
        paired_router: false,
        split_experts: false,
        wide_q45: false,
        chunk_groups: false,
        spread_groups: false,
        #[cfg(unix)]
        prefetch: false,
        router: Router::Full(router),
        shared: super::shared::synthetic_shared(),
        experts,
    }
}

#[cfg(all(
    feature = "runtime",
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore]
fn profile_shared_panels_ffn() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let rows = std::env::var_os("QROX_PROFILE_SHARED_ROWS").is_some();
    pool.broadcast(|_| {
        crate::shared::SHARED_ROWS.set(rows);
        crate::parallel::PACK_MIN_ROWS.set(0);
        crate::parallel::vnni::ZMM.set(true);
        crate::shared::SIMD_QUANT.set(true);
        Q6_BLOCKS4.set(true);
        Q6_FUSED.set(true);
        Q6_FOLD.set(true);
    });
    pool.install(|| {
        let mut layer = synthetic_ffn(14, 210);
        layer.shared.configure_panels(true, false);
        for n in [1, 6] {
            let mut times = [vec![], vec![]];
            for t in 0..36 {
                let xs: [_; 6] = std::array::from_fn(|i| crate::gdn::sample(6 * t + i));
                let mut reference = None;
                for mode in [t % 2, 1 - t % 2] {
                    layer.shared.configure_panels(mode == 1, false);
                    let start = std::time::Instant::now();
                    let y = if n == 1 {
                        vec![layer.step(&xs[0])]
                    } else {
                        layer.grouped(xs.each_ref())
                    };
                    let dt = start.elapsed().as_nanos();
                    let bits: Vec<_> = y
                        .as_flattened()
                        .iter()
                        .map(|x| {
                            assert!(x.is_finite());
                            x.to_bits()
                        })
                        .collect();
                    if let Some(other) = reference.take() {
                        assert!(bits == other);
                    } else {
                        reference = Some(bits);
                    }
                    if t >= 4 {
                        times[mode].push(dt);
                    }
                }
            }
            let [raw, packed] = times.map(|mut v| {
                v.sort_unstable();
                (v[15] + v[16]) / 2
            });
            eprintln!("shared_panel_ffn n={n} rows={rows} raw_ns={raw} panel_ns={packed}");
        }
    });
}

#[test]
fn silu_error_before_and_after_quantization() {
    use crate::silu::{apply, SIMD};
    let old = SIMD.replace(false);
    let mut max_rel = 0f32;
    let mut changed = 0;
    let mut scales = 0;
    for i in 0..4096 {
        let mut a = quant_fixture(i).map(|v| v * [80., 12., 4., 1.][i as usize % 4] / 512.);
        let u = quant_fixture(i + 7777).map(|v| v / 128.);
        let mut b = a;
        SIMD.set(false);
        apply(&mut a, &u);
        SIMD.set(true);
        apply(&mut b, &u);
        for (&x, y) in a.iter().zip(b) {
            assert!(y.is_finite());
            max_rel = max_rel.max((x - y).abs() / x.abs().max(f32::MIN_POSITIVE));
        }
        let (a, b) = (quant(&a), quant(&b));
        scales += usize::from(a.d != b.d);
        for (x, y) in a.q.into_iter().zip(b.q) {
            assert!(x.abs_diff(y) <= 1);
            changed += usize::from(x != y);
        }
    }
    eprintln!(
        "silu simd={} max_rel={max_rel:e} changed={changed}/1048576 scales={scales}/4096",
        crate::silu::AVAILABLE
    );
    assert!(max_rel < 6e-7);
    assert!(changed < 128);
    let mut a = [0.25; 19];
    a[..7].copy_from_slice(&[
        -0.,
        f32::NAN,
        81.,
        -81.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.,
    ]);
    let mut b = a;
    SIMD.set(false);
    apply(&mut a, &[1.; 19]);
    SIMD.set(true);
    apply(&mut b, &[1.; 19]);
    for (x, y) in a.into_iter().zip(b) {
        assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
    }
    SIMD.set(old);
}

#[test]
#[ignore]
fn profile_silu_quant() {
    use crate::silu::{apply, SIMD};
    let old = SIMD.get();
    let prev = crate::shared::SIMD_QUANT.replace(true);
    let rows: Vec<_> = (0..128)
        .map(|i| {
            (
                quant_fixture(i).map(|x| x / 64.),
                quant_fixture(i + 7777).map(|x| x / 128.),
            )
        })
        .collect();
    for with_quant in [false, true] {
        for simd in [false, true, true, false, false, true, true, false] {
            SIMD.set(simd);
            let start = Instant::now();
            for _ in 0..256 {
                for &(mut a, u) in black_box(&rows) {
                    apply(&mut a, &u);
                    if with_quant {
                        black_box(quant(&a));
                    } else {
                        black_box(&a);
                    }
                }
            }
            eprintln!(
                "silu simd={simd} quant={with_quant} ns256={:.2}",
                start.elapsed().as_nanos() as f64 / 32768.
            );
        }
    }
    SIMD.set(old);
    crate::shared::SIMD_QUANT.set(prev);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore]
fn profile_silu_layers() {
    let mut r = std::io::BufReader::new(
        std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
    );
    let idx = Index::scan(&mut r).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let data = include_bytes!("../../../profiles/m1-qwen4/six.routes");
    for id in [0, 3, 7, 12] {
        let mut layer = Layer::load(&mut r, &idx, id).unwrap();
        layer.wide_q45 = true;
        for n in [1, 6] {
            let mut ratios = Vec::new();
            let (mut changed, mut peak, mut diff, mut norm) = (0usize, 0f32, 0f64, 0f64);
            for round in 0..104 {
                let start = round * (data.len() / 48) / 104 * 48;
                let top: Vec<[(usize, f32); 8]> = data[start..start + 8 * n]
                    .chunks_exact(8)
                    .map(|ids| std::array::from_fn(|j| (ids[j] as usize, (8 - j) as f32 / 36.)))
                    .collect();
                let inputs: Vec<[Input; 8]> = (0..n)
                    .map(|i| {
                        std::array::from_fn(|j| {
                            quant(
                                &quant_fixture((48 * round + 8 * i + j + 1) as u32)
                                    .map(|v| v / 256.),
                            )
                        })
                    })
                    .collect();
                let mut times = [0.; 2];
                let mut outputs = [vec![], vec![]];
                for step in 0..4 {
                    let mode = usize::from(matches!((round + step) % 4, 1 | 2));
                    pool.broadcast(|_| {
                        SHARE_Q45.set(true);
                        SHARE_IQ4.set(true);
                        crate::shared::SIMD_QUANT.set(true);
                        crate::silu::SIMD.set(mode == 1);
                    });
                    let now = Instant::now();
                    let out = pool.install(|| {
                        if n == 1 {
                            let mut out = vec![[0.; 2048]];
                            layer.combine_experts(&inputs[0], &top[0], &mut out[0]);
                            out
                        } else {
                            layer.expert_jobs::<48>(&top, &inputs)
                        }
                    });
                    times[mode] += now.elapsed().as_secs_f64();
                    outputs[mode] = out;
                }
                if round < 8 {
                    continue;
                }
                ratios.push(times[1] / times[0]);
                for (&a, &b) in outputs[0]
                    .as_flattened()
                    .iter()
                    .zip(outputs[1].as_flattened())
                {
                    assert!(a.is_finite() && b.is_finite());
                    changed += usize::from(a.to_bits() != b.to_bits());
                    peak = peak.max((a - b).abs());
                    diff += f64::from(a - b).powi(2);
                    norm += f64::from(a).powi(2);
                }
            }
            ratios.sort_by(f64::total_cmp);
            eprintln!("layer={id} n={n} ratio={:.4} wins={} changed={changed}/{} max_abs={peak:e} rel_l2={:e}",(ratios[47]+ratios[48])/2.,ratios.iter().filter(|&&x|x<1.).count(),96*n*2048,(diff/norm).sqrt());
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "requires UD-Q4_K_M first shard"]
fn profile_shared_tail() {
    let columns = std::env::var("QROX_PROFILE_COLUMNS").as_deref() == Ok("1");
    let synthetic = columns && std::env::var("QROX_PROFILE_SYNTHETIC").as_deref() == Ok("1");
    let mut real = (!synthetic).then(|| {
        let mut r = std::io::BufReader::new(
            std::fs::File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap(),
        );
        let idx = Index::scan(&mut r).unwrap();
        (r, idx)
    });
    for (id, threads) in [(0, 4), (7, 4), (0, 8), (7, 8)] {
        if synthetic && threads > 4 {
            continue;
        }
        eprintln!("layer={id} threads={threads} columns={columns} synthetic={synthetic}");
        let mut layer = if let Some((r, idx)) = real.as_mut() {
            Layer::load(r, idx, id).unwrap()
        } else if id == 0 {
            synthetic_ffn(23, 136)
        } else {
            synthetic_ffn(14, 210)
        };
        layer.wide_q45 = true;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(8 << 20)
            .build()
            .unwrap();
        pool.broadcast(|_| {
            SHARE_Q45.set(true);
            SHARE_IQ4.set(true);
            crate::shared::SIMD_QUANT.set(true);
        });
        for n in [1, 2, 3, 4, 5, 6, 11, 17, 29] {
            if synthetic && !(2..=5).contains(&n) {
                continue;
            }
            let mut samples = [vec![], vec![], vec![]];
            for round in 0..36 {
                let rows: Vec<_> = (0..n).map(|i| crate::gdn::sample(32 * round + i)).collect();
                let x: Vec<_> = rows.iter().collect();
                let mut expected = None;
                let mut times = [0.; 2];
                for step in 0..4 {
                    let mode = usize::from(matches!((round + step) % 4, 1 | 2));
                    pool.broadcast(|_| {
                        SHARED_TAIL.set(columns || mode == 1);
                        SHARED_COLUMNS.set(columns && mode == 1);
                    });
                    let start = Instant::now();
                    let out = pool.install(|| layer.grouped_tail(&x));
                    times[mode] += start.elapsed().as_secs_f64() * 5e5;
                    let bits: Vec<_> = out
                        .as_flattened()
                        .iter()
                        .map(|v| {
                            assert!(v.is_finite());
                            v.to_bits()
                        })
                        .collect();
                    assert!(expected.get_or_insert_with(|| bits.clone()) == &bits);
                }
                if round >= 4 {
                    samples[0].push(times[0]);
                    samples[1].push(times[1]);
                    samples[2].push(times[1] / times[0]);
                }
            }
            let wins = samples[2].iter().filter(|&&x| x < 1.).count();
            let [old, new, ratio] = samples.map(|mut x| {
                x.sort_by(f64::total_cmp);
                (x[15] + x[16]) / 2.
            });
            eprintln!("n={n} old_us={old:.1} new_us={new:.1} ratio={ratio:.4} wins={wins}/32");
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "compare two 6-wide verifications against one 12-wide FFN"]
fn profile_verify_ffn72() {
    let compare_router = std::env::var_os("QROX_PROFILE_ROUTER_GROUPS").is_some();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    pool.broadcast(|_| {
        SHARE_Q45.set(true);
        SHARE_IQ4.set(true);
    });
    for (kind, size) in [(23, 136), (14, 210)] {
        let mut layer = synthetic_ffn(kind, size);
        layer.spread_groups = true;
        assert!(layer.compact_router(true));
        if compare_router && kind == 23 {
            measure_router_groups::<12>(&pool, &layer);
            measure_router_groups::<36>(&pool, &layer);
            measure_router_groups::<72>(&pool, &layer);
            measure_router_groups::<480>(&pool, &layer);
        }
        for correlated in [false, true] {
            let mut us = [vec![], vec![]];
            let mut ratios = vec![];
            for round in 0..16 {
                let base = crate::gdn::sample(3000 + round);
                let rows: Vec<_> = (0..72)
                    .map(|i| {
                        let mut row = crate::gdn::sample(72 * round + i);
                        if correlated {
                            for (a, b) in row.iter_mut().zip(base) {
                                *a = 0.6 * *a + 0.8 * b;
                            }
                        }
                        row
                    })
                    .collect();
                let x: [_; 72] = std::array::from_fn(|i| &rows[i]);
                let mut gold = None;
                let mut elapsed = [0u128; 2];
                for j in 0..2 {
                    let mode = (round + j) % 2;
                    if compare_router {
                        pool.broadcast(|_| ROUTER_GROUPS.set(mode == 1));
                    }
                    let start = std::time::Instant::now();
                    let result = pool.install(|| {
                        if !compare_router && mode == 0 {
                            x.chunks_exact(36)
                                .flat_map(|a| layer.grouped_many::<36, 288>(a.try_into().unwrap()))
                                .collect::<Vec<_>>()
                        } else {
                            layer.grouped_many::<72, 576>(x)
                        }
                    });
                    elapsed[mode] = start.elapsed().as_micros();
                    assert_eq!(result.len(), 72);
                    let bits: Vec<_> = result
                        .iter()
                        .flatten()
                        .map(|a| {
                            assert!(a.is_finite());
                            a.to_bits()
                        })
                        .collect();
                    if let Some(expected) = &gold {
                        assert!(expected == &bits);
                    } else {
                        gold = Some(bits);
                    }
                }
                if round >= 3 {
                    for i in 0..2 {
                        us[i].push(elapsed[i]);
                    }
                    ratios.push(elapsed[0] as f64 / elapsed[1] as f64);
                }
            }
            ratios.sort_unstable_by(f64::total_cmp);
            for t in &mut us {
                t.sort_unstable();
            }
            let label = if compare_router { "router72" } else { "ffn72" };
            let first = if compare_router { "serial" } else { "split" };
            println!(
                "{label} kind={kind} correlated={correlated} {first}_us={} joint_us={} ratio={:.4}",
                us[0][6], us[1][6], ratios[6]
            );
        }
    }
}

#[cfg(all(test, feature = "runtime"))]
fn measure_router_groups<const N: usize>(pool: &rayon::ThreadPool, layer: &Layer) {
    let rows: Vec<_> = (0..N).map(crate::gdn::sample).collect();
    let x: [_; N] = std::array::from_fn(|i| &rows[i]);
    let mut samples = [vec![], vec![]];
    let mut ratios = vec![];
    for round in 0..36 {
        let mut baseline = None;
        let mut elapsed = [0; 2];
        for j in 0..2 {
            let mode = (round + j) % 2;
            pool.broadcast(|_| ROUTER_GROUPS.set(mode == 1));
            let start = std::time::Instant::now();
            let top = pool.install(|| layer.choose(x));
            elapsed[mode] = start.elapsed().as_nanos();
            let bits = top.map(|row| {
                row.map(|(id, v)| {
                    assert!(v.is_finite());
                    (id, v.to_bits())
                })
            });
            if let Some(ref previous) = baseline {
                assert!(&bits == previous);
            } else {
                baseline = Some(bits);
            }
        }
        if round >= 5 {
            for i in 0..2 {
                samples[i].push(elapsed[i]);
            }
            ratios.push(elapsed[0] as f64 / elapsed[1] as f64);
        }
    }
    for s in &mut samples {
        s.sort_unstable();
    }
    ratios.sort_unstable_by(f64::total_cmp);
    println!(
        "router_tiles n={N} serial_ns={} joint_ns={} ratio={:.4}",
        samples[0][15], samples[1][15], ratios[15]
    );
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "IQ4_XS paired panels on recorded and synthetic routes"]
fn profile_iq4_dual() {
    assert!(q6::HAS_LANES16);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let mut layer = synthetic_ffn(23, 136);
    assert!(layer.compact_router(true));
    layer.spread_groups = true;
    pool.broadcast(|_| {
        SHARE_IQ4.set(true);
        IQ4_LANES16.set(true);
        IQ4_8.set(true);
        SHARE_Q45.set(true);
        EXPERT8.set(true);
        Q45_FOLD.set(true);
        Q45_LANES16.set(true);
        PANEL_MIN.set(12);
    });
    for recorded in [true, false] {
        measure_iq4_dual::<72, 576>(&layer, &pool, recorded);
        measure_iq4_dual::<240, 1920>(&layer, &pool, recorded);
    }
}

#[cfg(all(test, feature = "runtime"))]
fn measure_iq4_dual<const N: usize, const J: usize>(
    layer: &Layer,
    pool: &rayon::ThreadPool,
    recorded: bool,
) {
    let data = include_bytes!("../../../profiles/m1-qwen4/ledger.routes");
    let mut pairs = 0;
    let mut samples = [vec![], vec![]];
    let mut ratios = vec![];
    for round in 0..24 {
        let shared = crate::gdn::sample(3201 + round);
        let rows: Vec<_> = (0..N)
            .map(|i| {
                let mut a = crate::gdn::sample(i + round * N);
                for (v, s) in a.iter_mut().zip(shared) {
                    *v = 0.6 * *v + 0.8 * s;
                }
                a
            })
            .collect();
        let x: [_; N] = std::array::from_fn(|i| &rows[i]);
        let start = 4096 * ((round * 7) % 39) + J * (round % (512 / N));
        let top: [[(usize, f32); 8]; N] = if recorded {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| (data[start + i * 8 + j] as usize, (8 - j) as f32 / 36.))
            })
        } else {
            pool.install(|| layer.choose(x))
        };
        let inputs: Vec<[Input; 8]> = rows
            .iter()
            .map(|a| std::array::from_fn(|i| quant(&a.as_chunks::<256>().0[i])))
            .collect();
        if round >= 3 {
            let mut counts = [0usize; 256];
            for &(id, _) in top.as_flattened() {
                counts[id] += 1;
            }
            pairs += counts.iter().map(|n| n / 32).sum::<usize>();
        }
        let mut reference = None;
        let mut elapsed = [0; 2];
        for j in 0..2 {
            let mode = (round + j) % 2;
            pool.broadcast(|_| IQ4_LANES32.set(mode == 1));
            let start = std::time::Instant::now();
            let out = pool.install(|| {
                if recorded {
                    layer.expert_jobs::<J>(&top, &inputs)
                } else {
                    layer.grouped_many::<N, J>(x)
                }
            });
            elapsed[mode] = start.elapsed().as_micros();
            assert_eq!(out.len(), N);
            let bits: Vec<_> = out
                .as_flattened()
                .iter()
                .map(|v| {
                    assert!(v.is_finite());
                    v.to_bits()
                })
                .collect();
            if let Some(ref old) = reference {
                assert!(&bits == old);
            } else {
                reference = Some(bits);
            }
        }
        if round >= 3 {
            for i in 0..2 {
                samples[i].push(elapsed[i]);
            }
            ratios.push(elapsed[0] as f64 / elapsed[1] as f64);
        }
    }
    ratios.sort_unstable_by(f64::total_cmp);
    for s in &mut samples {
        s.sort_unstable();
    }
    println!(
        "iq4dual n={N} recorded={recorded} pairs={pairs} p16_us={} p32_us={} ratio={:.4} wins={}",
        samples[0][10],
        samples[1][10],
        ratios[10],
        ratios.iter().filter(|&&r| r > 1.).count()
    );
}
#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore]
fn profile_live_router_tiles() {
    use std::hint::black_box;
    use std::time::Instant;
    let weights: Vec<_> = (0..40 * 256 * 2048)
        .map(|i| (i as u32).wrapping_mul(2654435761) as i32 as f32 * 1e-10)
        .collect();
    let inputs: [[f32; 2048]; 6] = std::array::from_fn(crate::gdn::sample);
    type Path<const N: usize> = fn(&[f32], [&[f32; 2048]; N]) -> [[(usize, f32); 8]; N];
    fn measure<const N: usize>(weights: &[f32], x: [&[f32; 2048]; N]) {
        let paths = [route_rows::<N>, route_tile::<1, N>, route_tile::<2, N>, route_tile::<4, N>];
        compare(weights, x, paths, "rows_tile1_tile2_tile4");
    }
    fn compare<const N: usize>(
        weights: &[f32],
        x: [&[f32; 2048]; N],
        paths: [Path<N>; 4],
        label: &str,
    ) {
        let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for w in weights.chunks_exact(256 * 2048) {
            let expected = route_rows(w, x);
            for path in &paths[1..] {
                assert_eq!(path(w, x), expected);
            }
        }
        for trial in 0..12 {
            for step in 0..4 {
                let i = (trial + step) % 4;
                let start = Instant::now();
                for w in weights.chunks_exact(256 * 2048) {
                    black_box(paths[i](w, black_box(x)));
                }
                times[i].push(start.elapsed().as_micros());
            }
        }
        let medians = times.map(|mut t| {
            t.sort_unstable();
            (t[5] + t[6]) / 2
        });
        println!("live_router n={N} {label}_us={medians:?}");
    }
    rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f") {
            let x = [&inputs[0], &inputs[3]];
            let paths = [route_rows::<2>, route_tile::<2, 2>, route_pair::<4>, route_pair::<8>];
            compare(&weights, x, paths, "rows_tile2_pair4_pair8");
        }
        measure(&weights, [&inputs[0], &inputs[3]]);
        measure(&weights, [&inputs[0], &inputs[3], &inputs[5]]);
        measure(&weights, [&inputs[0], &inputs[1], &inputs[3], &inputs[5]]);
        measure(&weights, [&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[5]]);
    });
}
#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "stream mixed Q5/Q6 experts for two positions in release mode"]
fn profile_flat_two() {
    profile_two_schedules(false, false, false);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "compare two and four tasks on singleton experts in release mode"]
fn profile_half_single() {
    profile_two_schedules(true, false, false);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "benchmark gate/up task coalescing with a shared down queue"]
fn profile_busy_flat_two() {
    profile_two_schedules(false, true, false);
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "compare an indexed activation block queue with nested joins"]
fn profile_half_queue() {
    profile_two_schedules(false, false, true);
}

#[cfg(all(test, feature = "runtime"))]
fn profile_two_schedules(half: bool, busy: bool, queue: bool) {
    let (q, _) = fixture(14, 210, (14, 210), 42);
    let mut r = q;
    r.rotate_left(1);
    let inputs = [q, r];
    let weights: Vec<_> = (0..128)
        .map(|i| {
            let (kind, size) = if i % 5 < 2 { (13, 176) } else { (14, 210) };
            fixture(kind, size, (14, 210), i).1
        })
        .collect();
    let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
    pool.broadcast(|_| {
        LIVE_GROUP_SPLIT.set(4);
        LIVE_STACK_PAIR.set(!half);
    });
    for shared in [0, 4, 8] {
        let mut jobs = Vec::new();
        for i in 0..8 {
            jobs.push((i, i));
            if i < shared {
                jobs.push((i, 8 + i));
            }
        }
        for i in shared..8 {
            jobs.push((i + 8, i + 8));
        }
        let mut times = [vec![], vec![]];
        let mut out = [vec![[0.; 2048]; 16], vec![[0.; 2048]; 16]];
        for round in 0..36 {
            let base = (round % 8) * 16;
            for mode in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                pool.install(|| {
                    LIVE_HALF_QUEUE.set(queue && mode == 1);
                    LIVE_FLAT_TWO.set(queue || busy || (!half && mode == 1));
                    LIVE_BUSY_SPLIT.set(busy && mode == 1);
                    LIVE_HALF_SINGLE.set(half && mode == 1);
                    let (pairs, singles) = out[mode].split_at_mut(2 * shared);
                    let (both, one) = jobs.split_at(2 * shared);
                    let groups = both
                        .chunks_exact(2)
                        .zip(pairs.chunks_exact_mut(2))
                        .chain(one.chunks_exact(1).zip(singles.chunks_exact_mut(1)))
                        .collect();
                    dispatch_groups(
                        groups,
                        &weights[base..base + 16],
                        &inputs,
                        false,
                        false,
                        false,
                        true,
                    );
                });
                if round >= 4 {
                    times[mode].push(start.elapsed().as_secs_f64() * 1e6);
                }
            }
            assert!(out[0]
                .as_flattened()
                .iter()
                .zip(out[1].as_flattened())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
        let [nested, variant] = times.map(|mut v| {
            v.sort_unstable_by(f64::total_cmp);
            (v[15] + v[16]) / 2.
        });
        let label = if queue { "queue" } else if busy { "busy_flat" } else if half { "half" } else { "flat" };
        let base = if queue || busy { "flat" } else { "nested" };
        println!(
            "threads={} shared={shared} {base}_us={nested:.1} {label}_us={variant:.1} speedup={:.3}",
            pool.current_num_threads(),
            nested / variant
        );
    }
}

#[cfg(all(test, feature = "runtime"))]
#[test]
#[ignore = "stream five layers per schedule and check every routed output"]
fn profile_pair_layers() {
    let (q, _) = fixture(14, 210, (14, 210), 42);
    let mut r = q;
    r.rotate_left(1);
    let inputs = [q, r];
    // A layer has one gate/up format across all its routed experts.
    // Five layers preserve the model's 24:16 ratio and keep even the
    // fully shared trial larger than a single EPYC CCD's L3.
    let weights: Vec<_> = (0..80)
        .map(|i| {
            let (kind, size) = if i / 16 % 2 == 0 { (14, 210) } else { (13, 176) };
            fixture(kind, size, (14, 210), i).1
        })
        .collect();
    let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
    let ablate = std::env::var_os("QROX_PAIR_ABLATE").is_some();
    let scaling = std::env::var_os("QROX_PAIR_SCALING").is_some();
    assert!(!(ablate && scaling));
    let label = if scaling {
        "unsplit_singles_heap_stack"
    } else if ablate {
        "heap_direct_stackcopy_stack"
    } else {
        "split_stack_flat_local"
    };
    if scaling {
        pool.broadcast(|_| Q6_BLOCKS4.set(true));
    }
    for shared in [0, 2, 4, 8] {
        let mut jobs = Vec::new();
        for i in 0..shared {
            jobs.extend([(i, i), (i, i + 8)]);
        }
        for i in shared..8 {
            jobs.extend([(i, i), (i + 8, i + 8)]);
        }
        let mut times = [const { Vec::new() }; 4];
        let mut out = vec![vec![[0.; 2048]; 80]; 4];
        for round in 0..20 {
            for offset in 0..4 {
                let mode = (round + offset) % 4;
                out[mode].as_flattened_mut().fill(f32::NAN);
                if ablate {
                    // Set worker-local policies before timing, including thieves.
                    pool.broadcast(|_| {
                        Q6_BLOCKS4.set(true);
                        LIVE_DIRECT_GROUP.set(mode == 1);
                        LIVE_STAGE_DOWN.set(mode == 2);
                    });
                }
                let start = Instant::now();
                pool.install(|| {
                    LIVE_GROUP_SPLIT.set(if scaling && mode < 2 { 0 } else { 4 });
                    LIVE_STACK_PAIR.set(match (scaling, ablate) {
                        (true, _) => mode == 3,
                        (_, true) => mode >= 2,
                        _ => mode != 0,
                    });
                    LIVE_FLAT_TWO.set(!scaling && !ablate && mode == 2);
                    LIVE_QUEUE_LOCAL.set(if !scaling && !ablate && mode == 3 { 2 } else { 0 });
                    for (experts, dst) in weights.chunks_exact(16).zip(out[mode].chunks_exact_mut(16)) {
                        let (pairs, singles) = dst.split_at_mut(2 * shared);
                        let (both, one) = jobs.split_at(2 * shared);
                        let groups = both.chunks_exact(2).zip(pairs.chunks_exact_mut(2))
                            .chain(one.chunks_exact(1).zip(singles.chunks_exact_mut(1)))
                            .collect();
                        dispatch_groups(groups, experts, &inputs, false, false, false, !scaling || mode != 0);
                    }
                });
                if round >= 4 {
                    times[mode].push(start.elapsed().as_secs_f64() * 1e6 / 5.);
                }
            }
            for mode in 1..4 {
                assert!(out[0].as_flattened().iter().zip(out[mode].as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                    "shared={shared} mode={mode} round={round}");
            }
        }
        let us = times.map(|mut samples| {
            samples.sort_unstable_by(f64::total_cmp);
            (samples[7] + samples[8]) / 2.
        });
        println!("pair_layers threads={} shared={shared} {label}_us={us:.1?}",
                 pool.current_num_threads());
    }
}
