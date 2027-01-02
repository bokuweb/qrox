//! Raw GGUF Q6_K expert rows multiplied by ggml-compatible Q8_K activations.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Input {
    pub d: f32,
    pub q: [i8; 256],
    pub sums: [i16; 16],
}
const _: () = assert!(core::mem::size_of::<Input>() == 292);
impl Input {
    pub fn new(d: f32, q: [i8; 256]) -> Self {
        Self {
            d,
            q,
            sums: core::array::from_fn(|i| q[i * 16..i * 16 + 16].iter().map(|&v| v as i16).sum()),
        }
    }
}

#[inline]
fn reference(w: &[u8; 210], x: &Input) -> i32 {
    let mut acc = 0;
    for i in 0..256 {
        let lo = w[i / 128 * 64 + i % 64] >> (i / 64 % 2 * 4);
        let hi = w[128 + i / 128 * 32 + i % 32] >> (i / 32 % 4 * 2);
        let v = ((lo & 15) | ((hi & 3) << 4)) as i32 - 32;
        acc += v * x.q[i] as i32 * w[192 + i / 16] as i8 as i32;
    }
    acc
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn unpack_half<const GFNI: bool>(
    w: &[u8; 210],
    h: usize,
) -> (core::arch::x86_64::__m512i, core::arch::x86_64::__m512i) {
    use core::arch::x86_64::*;
    assert!(h < 2);
    unsafe {
        let lo = _mm512_loadu_si512(w.as_ptr().add(h * 64).cast());
        let hi = _mm512_broadcast_i64x4(_mm256_loadu_si256(w.as_ptr().add(128 + h * 32).cast()));
        #[cfg(target_feature = "gfni")]
        if GFNI {
            // GFNI takes the mask for output bit i from byte 7-i.
            // The two 32-byte lanes select bits 0:1 and 2:3, then 4:5
            // and 6:7, placing just those bits in positions 4 and 5.
            let select = _mm512_set_epi64(
                0x04080000, 0x04080000, 0x04080000, 0x04080000, 0x01020000, 0x01020000, 0x01020000,
                0x01020000,
            );
            let a = _mm512_gf2p8affine_epi64_epi8::<0>(hi, select);
            let b = _mm512_gf2p8affine_epi64_epi8::<0>(hi, _mm512_slli_epi64::<4>(select));
            let mask = _mm512_set1_epi8(15);
            return (
                _mm512_or_si512(a, _mm512_and_si512(lo, mask)),
                _mm512_or_si512(b, _mm512_and_si512(_mm512_srli_epi32::<4>(lo), mask)),
            );
        }
        let upper = _mm512_sllv_epi32(
            hi,
            _mm512_set_epi32(2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4),
        );
        let a = _mm512_or_si512(
            _mm512_and_si512(lo, _mm512_set1_epi8(15)),
            _mm512_and_si512(upper, _mm512_set1_epi8(48)),
        );
        let b = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi32::<4>(lo), _mm512_set1_epi8(15)),
            _mm512_and_si512(
                _mm512_srlv_epi32(
                    hi,
                    _mm512_set_epi32(2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0),
                ),
                _mm512_set1_epi8(48),
            ),
        );
        (a, b)
    }
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
pub(crate) fn dots<const N: usize>(w: &[u8; 210], x: [&Input; N]) -> [i32; N] {
    dots_impl::<N, 0, false>(w, x, None)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn dot_partials<const N: usize, const C: usize>(
    w: &[u8; 210],
    x: [&Input; N],
    q: [&[i8; 256]; N],
    corrections: Option<[&[core::arch::x86_64::__m512i; C]; N]>,
) -> (
    [core::arch::x86_64::__m512i; N],
    core::arch::x86_64::__m256i,
) {
    dot_layout::<N, C, false, false, false>(w, x, q, corrections)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn dot_layout<const N: usize, const C: usize, const SHUFFLE: bool, const GFNI: bool, const EARLY: bool>(
    w: &[u8; 210],
    x: [&Input; N],
    q: [&[i8; 256]; N],
    corrections: Option<[&[core::arch::x86_64::__m512i; C]; N]>,
) -> (
    [core::arch::x86_64::__m512i; N],
    core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::*;
    // Each 128-weight half stores two 32-byte low planes and one high plane.
    unsafe {
        let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(192).cast()));
        let mut sum = [_mm512_setzero_si512(); N];
        if EARLY && C == 0 && corrections.is_some() {
            // Start the zero-point term independently of both unpack chains.
            // VPMADDWD sums adjacent signed products without saturation.
            let neg = _mm256_mullo_epi16(scales, _mm256_set1_epi16(-32));
            for i in 0..N {
                let sums = _mm256_loadu_si256(x[i].sums.as_ptr().cast());
                sum[i] = _mm512_zextsi256_si512(_mm256_madd_epi16(neg, sums));
            }
        }
        for h in 0..2 {
            let (a, b) = unpack_half::<GFNI>(w, h);
            let indices = _mm512_set_epi16(
                7, 7, 7, 7, 3, 3, 3, 3, 6, 6, 6, 6, 2, 2, 2, 2, 5, 5, 5, 5, 1, 1, 1, 1, 4, 4, 4, 4,
                0, 0, 0, 0,
            );
            let sc = if SHUFFLE {
                // PACKSSDW keeps each 128-bit lane local. Repeat the signed
                // byte for both bytes of a word, then sign extend in place.
                let table = _mm512_broadcast_i32x4(_mm_loadu_si128(w.as_ptr().add(192).cast()));
                let mask: [u8; 64] =
                    core::array::from_fn(|j| (8 * h + j / 16 + 4 * ((j / 8) % 2)) as u8);
                _mm512_srai_epi16::<8>(_mm512_shuffle_epi8(table, core::mem::transmute(mask)))
            } else {
                _mm512_permutexvar_epi16(
                    _mm512_add_epi16(indices, _mm512_set1_epi16((h * 8) as i16)),
                    _mm512_castsi256_si512(scales),
                )
            };
            for i in 0..N {
                let y = q[i].as_ptr().add(h * 128);
                let (ca, cb) = match corrections {
                    Some(c) if C == 4 => (c[i][2 * h], c[i][2 * h + 1]),
                    _ => (_mm512_setzero_si512(), _mm512_setzero_si512()),
                };
                let da = _mm512_dpbusd_epi32(ca, a, _mm512_loadu_si512(y.cast()));
                let db = _mm512_dpbusd_epi32(cb, b, _mm512_loadu_si512(y.add(64).cast()));
                // Both raw (4*63*128) and centered (4*32*128) dots fit i16.
                // PACKSSDW interleaves the two planes in each 128-bit lane.
                let mut pair = _mm512_packs_epi32(da, db);
                if C == 2 {
                    // Matches PACKSSDW's lane order. The raw dot, offset and
                    // centered dot fit i16 even for a block of -128 inputs.
                    pair = _mm512_sub_epi16(pair, corrections.unwrap()[i][h]);
                }
                // For one input, overlap the upper half with bias + lower
                // half. Both products and the total fit i32 (even the raw
                // 256 * 63 * 128 * 128 bound is below 2^31).
                sum[i] = if EARLY && N == 1 && h == 1 {
                    _mm512_add_epi32(sum[i], _mm512_madd_epi16(pair, sc))
                } else {
                    _mm512_dpwssd_epi32(sum[i], pair, sc)
                };
            }
        }
        if !EARLY && C == 0 && corrections.is_some() {
            // Signed scale * -32 fits i16, including -128. Apply the bias
            // once per 16 input values, leaving the upper eight lanes intact.
            let neg = _mm512_zextsi256_si512(_mm256_mullo_epi16(scales, _mm256_set1_epi16(-32)));
            for i in 0..N {
                let sums = _mm256_loadu_si256(x[i].sums.as_ptr().cast());
                sum[i] = _mm512_dpwssd_epi32(sum[i], neg, _mm512_zextsi256_si512(sums));
            }
        }
        (sum, scales)
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn dots_impl<const N: usize, const C: usize, const FOLD: bool>(
    w: &[u8; 210],
    x: [&Input; N],
    corrections: Option<[&[core::arch::x86_64::__m512i; C]; N]>,
) -> [i32; N] {
    use core::arch::x86_64::*;
    let (sum, scales) = dot_partials(w, x, x.map(|v| &v.q), corrections);
    unsafe {
        if FOLD && corrections.is_some() && N > 1 {
            return crate::q45::fold_columns(sum);
        }
        core::array::from_fn(|i| {
            let sum = sum[i];
            if corrections.is_some() {
                return _mm512_reduce_add_epi32(sum);
            }
            let bias = _mm256_madd_epi16(scales, _mm256_loadu_si256(x[i].sums.as_ptr().cast()));
            let reduced = _mm256_add_epi32(
                _mm512_castsi512_si256(sum),
                _mm512_extracti64x4_epi64::<1>(sum),
            );
            let result = _mm256_sub_epi32(reduced, _mm256_slli_epi32::<5>(bias));
            core::mem::transmute::<_, [i32; 8]>(result).iter().sum()
        })
    }
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn dot(w: &[u8; 210], x: &Input) -> i32 {
    dots(w, [x])[0]
}
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline]
fn dot(w: &[u8; 210], x: &Input) -> i32 {
    use core::arch::aarch64::*;
    // Loads stay within the 128 low bytes, 64 high bytes and 256 inputs.
    unsafe {
        let mut sum = vdupq_n_s32(0);
        for h in 0..2 {
            for k in 0..2 {
                let p = w.as_ptr().add(h * 64 + k * 16);
                let a = vld1q_u8(p);
                let b = vld1q_u8(p.add(32));
                let hi = vld1q_u8(w.as_ptr().add(128 + h * 32 + k * 16));
                macro_rules! group {
                    ($i:literal,$lo:expr,$high:expr) => {{
                        let j=h*8+$i*2+k;
                        let q=vorrq_u8(vandq_u8($lo,vdupq_n_u8(15)),vandq_u8($high,vdupq_n_u8(48)));
                        let v=vsubq_u8(q,vdupq_n_u8(32));
                        let y=vld1q_s8(x.q.as_ptr().add(j*16));
                        let mut d=vdupq_n_s32(0);
                        core::arch::asm!("sdot {d:v}.4s, {v:v}.16b, {y:v}.16b",d=inout(vreg)d,v=in(vreg)v,y=in(vreg)y,options(pure,nomem,nostack));
                        sum=vmlaq_n_s32(sum,d,w[192+j] as i8 as i32);
                    }};
                }
                group!(0, a, vshlq_n_u8::<4>(hi));
                group!(1, b, vshlq_n_u8::<2>(hi));
                group!(2, vshrq_n_u8::<4>(a), hi);
                group!(3, vshrq_n_u8::<4>(b), vshrq_n_u8::<2>(hi));
            }
        }
        vaddvq_s32(sum)
    }
}
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    )
)))]
use reference as dot;

pub fn matvec<const CHECK: bool>(w: &[u8], x: &[Input], y: &mut [f32]) -> bool {
    let Some(stride) = x.len().checked_mul(210) else {
        return false;
    };
    if stride == 0 || stride.checked_mul(y.len()) != Some(w.len()) {
        return false;
    }
    for (row, dst) in w.chunks_exact(stride).zip(y) {
        let mut acc = 0.;
        for (block, a) in row.as_chunks::<210>().0.iter().zip(x) {
            let d = crate::q8::half([block[208], block[209]]) * a.d;
            acc += d * if CHECK {
                reference(block, a)
            } else {
                dot(block, a)
            } as f32;
        }
        *dst = acc;
    }
    true
}
#[test]
fn packed_planes_and_signed_extremes() {
    let mut seed = 1u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for _ in 0..128 {
        let w = core::array::from_fn(|_| byte());
        let x = Input::new(1., core::array::from_fn(|_| byte() as i8));
        assert_eq!(dot(&w, &x), reference(&w, &x));
    }
    assert!(!matvec::<false>(&[], &[], &mut []));
}

/// Two sequences sharing one Expert. Decode the same weight block for both.
pub fn matvec_pair<const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]; 2],
    y: &mut [[f32; R]; 2],
) -> bool {
    matvec_group(w, x, y)
}
// Keep contiguous rows as one mutable reference in the common kernel.
macro_rules! group_rows {
    ($w:ident, $x:ident, $y:ident) => {{
        if N == 0 || K == 0 || K.checked_mul(210).and_then(|v| v.checked_mul(R)) != Some($w.len()) {
            return false;
        }
        for (j, row) in $w.chunks_exact(K * 210).enumerate() {
            let mut acc = [0.; N];
            for (k, b) in row.as_chunks::<210>().0.iter().enumerate() {
                let d = crate::q45::half([b[208], b[209]]);
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512bw",
                    target_feature = "avx2"
                ))]
                let products = dots::<N>(b, core::array::from_fn(|i| &$x[i][k]));
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512bw",
                    target_feature = "avx2"
                )))]
                let products = core::array::from_fn::<_, N, _>(|i| dot(b, &$x[i][k]));
                for i in 0..N {
                    acc[i] += d * $x[i][k].d * products[i] as f32;
                }
            }
            for i in 0..N {
                $y[i][j] = acc[i];
            }
        }
        true
    }};
}

/// Share one decoded block across a small, fixed number of inputs.
pub fn matvec_group<const K: usize, const R: usize, const N: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: &mut [[f32; R]; N],
) -> bool {
    group_rows!(w, x, y)
}

/// Project into independent output rows, including disjoint tiles of larger rows.
/// Each weight block is shared by the same inputs as in matvec_group.
pub fn matvec_group_rows<const K: usize, const R: usize, const N: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32; R]; N],
) -> bool {
    group_rows!(w, x, y)
}

#[test]
fn pair_uses_both_inputs_and_signed_scales() {
    let mut seed = 7u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut w: [u8; 210 * 2 * 5] = core::array::from_fn(|_| byte());
    for b in w.chunks_exact_mut(210) {
        b[209] = 0x28;
    }
    let x: [[Input; 2]; 2] = core::array::from_fn(|_| {
        core::array::from_fn(|_| Input::new(0.004, core::array::from_fn(|_| byte() as i8)))
    });
    let mut out = [[0.; 5]; 2];
    assert!(matvec_pair(&w, &x, &mut out));
    let mut a = [1.; 7];
    let mut b = [2.; 9];
    let mut project = |weights: &[u8]| {
        matvec_group_rows::<2, 5, 2>(
            weights,
            &x,
            [
                (&mut a[1..6]).try_into().unwrap(),
                (&mut b[2..7]).try_into().unwrap(),
            ],
        )
    };
    assert!(!project(&w[1..]));
    assert!(project(&w));
    assert_eq!(&a[1..6], &out[0]);
    assert_eq!(&b[2..7], &out[1]);
    assert_eq!(
        [a[0], a[6], b[0], b[1], b[7], b[8]],
        [1., 1., 2., 2., 2., 2.]
    );
    for i in 0..2 {
        let mut expected = [0.; 5];
        assert!(matvec::<true>(&w, &x[i], &mut expected));
        assert_eq!(out[i].map(f32::to_bits), expected.map(f32::to_bits));
    }
}

pub const HAS_CENTERED: bool = cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
));

/// Seed each VNNI dot with -32 times the sum of its four activations.
/// Reuse these seeds across rows in place of a scale-dependent correction.
pub fn matvec_centered<const K: usize, const N: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    centered_impl::<K, N, 4, false>(w, x, y)
}

/// Pack the zero-point offsets into signed words before visiting any rows.
pub fn matvec_packed<const K: usize, const N: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    matvec_packed_reduce::<K, N, false>(w, x, y)
}

/// Fuse the zero-point correction with VNNI using the existing input sums.
pub fn matvec_fused<const K: usize, const N: usize, const FOLD: bool>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    centered_impl::<K, N, 0, FOLD>(w, x, y)
}

/// Optionally reduce the centered accumulators in groups of four.
pub fn matvec_packed_reduce<const K: usize, const N: usize, const FOLD: bool>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    centered_impl::<K, N, 2, FOLD>(w, x, y)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn correction_seeds<const K: usize, const C: usize>(
    seq: &[Input; K],
) -> [[core::arch::x86_64::__m512i; C]; K] {
    use core::arch::x86_64::*;

    seq.each_ref().map(|v| {
        // C=2 joins adjacent 64-byte chunks, C=4 seeds each
        // VPDPBUSD separately. Both consume exactly 256 bytes.
        core::array::from_fn::<_, C, _>(|j| unsafe {
            let zero = _mm512_setzero_si512();
            let offset = |i: usize| {
                _mm512_dpbusd_epi32(
                    zero,
                    _mm512_set1_epi8(32),
                    _mm512_loadu_si512(v.q.as_chunks::<64>().0[i].as_ptr().cast()),
                )
            };
            if C == 2 {
                _mm512_packs_epi32(offset(2 * j), offset(2 * j + 1))
            } else {
                _mm512_sub_epi32(zero, offset(j))
            }
        })
    })
}

/// A single activation has no other columns to reduce with. Combine
/// four consecutive GGUF blocks instead, keeping the K addition order.
pub fn matvec_blocks4<const K: usize>(w: &[u8], x: &[Input; K], y: &mut [f32]) -> bool {
    matvec_blocks4_layout::<K, false>(w, x, y)
}

/// Experimental streaming projection for single-column Qwen experts.
/// K=2 uses packed corrections. K=8 prefetches four rows ahead.
pub fn matvec_stream<const K: usize>(w: &[u8], x: &[Input; K], y: &mut [f32]) -> bool {
    match K {
        2 => matvec_blocks4_impl::<K, false, false, 0, 2, 64>(w, x, y),
        8 => matvec_blocks4_impl::<K, false, false, 4, 4, 64>(w, x, y),
        _ => false,
    }
}

/// Single activation. Prepack 16-bit zero-point corrections
/// into two vectors, then expand scales with lane-local shuffles.
pub fn matvec_gfni_packed<const K: usize>(w: &[u8], x: &[Input; K], y: &mut [f32]) -> bool {
    stream_layout::<K, false, false, 0, 2, 64, true, true, false>(w, x, y)
}

/// Convert all four half scales in one F16C instruction, retaining block order.
pub fn matvec_gfni_group<const K: usize>(w: &[u8], x: &[Input; K], y: &mut [f32]) -> bool {
    stream_layout::<K, false, true, 0, 2, 64, true, true, false>(w, x, y)
}

/// Same arithmetic as matvec_gfni_packed. Prefetch four output tiles
/// ahead, keeping all reads within the current weight slice.
pub fn matvec_gfni_packed_pf4<const K: usize>(w: &[u8], x: &[Input; K], y: &mut [f32]) -> bool {
    stream_layout::<K, false, false, 4, 2, 64, true, true, false>(w, x, y)
}

/// Single gate/up projection with the seed shuffle and four-tile lookahead.
pub fn matvec_gfni_seed_gate(w: &[u8], x: &[Input; 8], y: &mut [f32]) -> bool {
    stream_layout::<8, false, false, 4, 4, 64, true, true, false>(w, x, y)
}

/// Used only when the caller confirms GFNI and AVX-512 support.
pub fn matvec_gfni_down(w: &[u8], x: &[Input; 2], y: &mut [f32]) -> bool {
    stream_layout::<2, false, false, 4, 4, 64, false, true, false>(w, x, y)
}

/// Expand signed scales in each 128-bit lane for single-column down.
pub fn matvec_shuffle_down(w: &[u8], x: &[Input; 2], y: &mut [f32]) -> bool {
    stream_layout::<2, false, false, 0, 4, 64, true, false, false>(w, x, y)
}

/// Request one line in four, four two-row groups ahead for down.
#[inline]
pub fn matvec_sparse_down(w: &[u8], x: &[Input; 2], y: &mut [f32]) -> bool {
    matvec_blocks4_impl::<2, false, false, 4, 4, 256>(w, x, y)
}

/// Optionally gather just the activation bytes once per projection so each
/// 512-bit VNNI operand occupies one cache line despite Input's 292-byte stride.
pub fn matvec_blocks4_layout<const K: usize, const ALIGNED: bool>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    matvec_blocks4_impl::<K, ALIGNED, false, 0, 4, 64>(w, x, y)
}

/// Keep the four folded integer dots together through both scale products.
pub fn matvec_blocks4_scales<const K: usize>(w: &[u8], x: &[Input; K], y: &mut [f32]) -> bool {
    matvec_blocks4_impl::<K, false, true, 0, 4, 64>(w, x, y)
}

fn matvec_blocks4_impl<
    const K: usize,
    const ALIGNED: bool,
    const GROUP: bool,
    const PF: usize,
    const C: usize,
    const STRIDE: usize,
>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    stream_layout::<K, ALIGNED, GROUP, PF, C, STRIDE, false, false, false>(w, x, y)
}
// Multiply adjacent bytes first. Each signed pair is bounded by
// 2 * 63 * 128 = 16128, so VPMADDUBSW never saturates. Scale each
// plane independently, then subtract the Q6 zero point once per block.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn word_dot<const GFNI: bool>(w: &[u8; 210], x: &Input) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    unsafe {
        let sc = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(192).cast()));
        let sums = _mm256_loadu_si256(x.sums.as_ptr().cast());
        let bias = _mm256_madd_epi16(_mm256_slli_epi16::<5>(sc), sums);
        let mut lo = _mm512_setzero_si512();
        let mut hi = _mm512_setzero_si512();
        for h in 0..2 {
            let (a, b) = unpack_half::<GFNI>(w, h);
            let q = x.q.as_ptr().add(h * 128);
            let scales = |plane: usize| {
                let idx: [i16; 32] = core::array::from_fn(|i| (h * 8 + plane * 4 + i / 8) as i16);
                _mm512_permutexvar_epi16(core::mem::transmute(idx), _mm512_zextsi256_si512(sc))
            };
            let da = _mm512_maddubs_epi16(a, _mm512_loadu_si512(q.cast()));
            let db = _mm512_maddubs_epi16(b, _mm512_loadu_si512(q.add(64).cast()));
            lo = _mm512_dpwssd_epi32(lo, da, scales(0));
            hi = _mm512_dpwssd_epi32(hi, db, scales(1));
        }
        _mm512_sub_epi32(_mm512_add_epi32(lo, hi), _mm512_zextsi256_si512(bias))
    }
}

#[cfg(test)]
fn word_stream<const K: usize, const GFNI: bool, const PF: usize>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    stream_kernel::<K, false, false, PF, 0, 64, false, GFNI, false, true>(w, x, y)
}

fn stream_layout<
    const K: usize,
    const ALIGNED: bool,
    const GROUP: bool,
    const PF: usize,
    const C: usize,
    const STRIDE: usize,
    const SHUFFLE: bool,
    const GFNI: bool,
    const EARLY: bool,
>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    stream_kernel::<K, ALIGNED, GROUP, PF, C, STRIDE, SHUFFLE, GFNI, EARLY, false>(w, x, y)
}

fn stream_kernel<
    const K: usize,
    const ALIGNED: bool,
    const GROUP: bool,
    const PF: usize,
    const C: usize,
    const STRIDE: usize,
    const SHUFFLE: bool,
    const GFNI: bool,
    const EARLY: bool,
    const WORDS: bool,
>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    if !matches!(K, 2 | 8) || y.len().checked_mul(K * 210) != Some(w.len()) {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    {
        let seeds = correction_seeds::<K, C>(x);
        #[repr(align(64))]
        struct Aligned<const L: usize>([[i8; 256]; L]);
        let aligned = ALIGNED.then(|| Aligned(core::array::from_fn::<_, K, _>(|i| x[i].q)));
        // K=2 covers two rows per group, K=8 uses two groups per row.
        let count = if K == 2 { 2 } else { 1 };
        let n = y.len() / count * count;
        let (rows, tail) = y.split_at_mut(n);
        let Some((body, rest)) = w.split_at_checked(n * K * 210) else {
            return false;
        };
        let bytes = count * K * 210;
        for (index, (tile, dst)) in body
            .chunks_exact(bytes)
            .zip(rows.chunks_exact_mut(count))
            .enumerate()
        {
            if PF != 0 {
                use core::arch::x86_64::*;
                let next = (index + PF) * bytes;
                if let Some(ahead) = body.get(next..next + bytes) {
                    for line in ahead.chunks(STRIDE) {
                        unsafe {
                            _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
                        }
                    }
                }
            }
            let mut acc = [0f32; 2];
            for (g, group) in tile.as_chunks::<840>().0.iter().enumerate() {
                let blocks = group.as_chunks::<210>().0;
                let parts = core::array::from_fn::<_, 4, _>(|i| {
                    let k = (4 * g + i) % K;
                    if WORDS {
                        return word_dot::<GFNI>(&blocks[i], &x[k]);
                    }
                    let q = aligned.as_ref().map_or(&x[k].q, |a| &a.0[k]);
                    dot_layout::<1, C, SHUFFLE, GFNI, EARLY>(&blocks[i], [&x[k]], [q], Some([&seeds[k]])).0
                        [0]
                });
                let v = crate::q45::fold_columns(parts);
                #[cfg(target_feature = "f16c")]
                if GROUP {
                    use core::arch::x86_64::*;
                    let scales: [u16; 4] = core::array::from_fn(|i| {
                        u16::from_le_bytes([blocks[i][208], blocks[i][209]])
                    });
                    let dx: [f32; 4] = core::array::from_fn(|i| x[(4 * g + i) % K].d);
                    // Four full FP16, FP32 and i32 lanes. Keep both multiplies
                    // separate and accumulate each row in original block order.
                    let terms: [f32; 4] = unsafe {
                        let d = _mm_cvtph_ps(_mm_loadl_epi64(scales.as_ptr().cast()));
                        let dot = _mm_cvtepi32_ps(_mm_loadu_si128(v.as_ptr().cast()));
                        core::mem::transmute(_mm_mul_ps(
                            _mm_mul_ps(d, _mm_loadu_ps(dx.as_ptr())),
                            dot,
                        ))
                    };
                    for i in 0..4 {
                        acc[i / K] += terms[i];
                    }
                    continue;
                }
                for i in 0..4 {
                    let b = &blocks[i];
                    let d = crate::q45::half([b[208], b[209]]);
                    acc[i / K] += d * x[(4 * g + i) % K].d * v[i] as f32;
                }
            }
            dst.copy_from_slice(&acc[..count]);
        }
        matvec::<false>(rest, x, tail)
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    )))]
    {
        matvec::<false>(w, x, y)
    }
}

#[test]
fn blocks4_matches_single() {
    fn check<const K: usize>() {
        let mut seed = 1781u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let x = core::array::from_fn::<_, K, _>(|i| {
            Input::new(
                (i + 1) as f32 * 0.001,
                core::array::from_fn(|_| byte() as i8),
            )
        });
        let mut w = core::array::from_fn::<_, { 11 * 8 * 210 }, _>(|_| byte());
        let w = &mut w[..11 * K * 210];
        for b in w.chunks_exact_mut(210) {
            b[209] &= 0x3f;
        }
        for n in 0..=11 {
            let mut expected = [0.; 11];
            let mut actual = [0.; 11];
            let data = &w[..n * K * 210];
            assert!(matvec::<true>(data, &x, &mut expected[..n]));
            assert!(word_stream::<K, true, 0>(data, &x, &mut actual[..n]));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            actual.fill(0.);
            assert!(word_stream::<K, false, 0>(data, &x, &mut actual[..n]));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            actual.fill(0.);
            assert!(matvec_blocks4(data, &x, &mut actual[..n]));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            actual.fill(0.);
            assert!(matvec_stream(data, &x, &mut actual[..n]));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            actual.fill(0.);
            assert!(stream_layout::<K, false, false, 0, 4, 64, false, true, false>(
                data,
                &x,
                &mut actual[..n]
            ));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            actual.fill(0.);
            if K == 2 {
                assert!(matvec_shuffle_down(
                    data,
                    x.as_slice().try_into().unwrap(),
                    &mut actual[..n]
                ));
                assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
                actual.fill(0.);
            }
            assert!(matvec_blocks4_scales(data, &x, &mut actual[..n]));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            actual.fill(0.);
            for f in [
                matvec_gfni_packed_pf4::<K>,
                stream_layout::<K, false, false, 0, 0, 64, false, false, true>,
                stream_layout::<K, false, false, 0, 0, 64, false, true, true>,
                stream_layout::<K, true, false, 0, 2, 64, true, true, false>,
                matvec_gfni_group::<K>,
                stream_layout::<K, true, true, 0, 2, 64, true, true, false>,
                stream_layout::<K, false, false, 0, 4, 64, true, true, false>,
                stream_layout::<K, false, false, 4, 4, 64, true, true, false>,
            ] {
                assert!(f(data, &x, &mut actual[..n]));
                assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
                actual.fill(0.);
            }
            assert!(matvec_gfni_packed(data, &x, &mut actual[..n]));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            actual.fill(0.);
            assert!(matvec_blocks4_layout::<K, true>(data, &x, &mut actual[..n]));
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
        }
        assert!(!matvec_blocks4(&w[1..], &x, &mut [0.; 11]));
    }
    check::<2>();
    check::<8>();
}

fn centered_impl<const K: usize, const N: usize, const C: usize, const FOLD: bool>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    if !(1..=6).contains(&N)
        || !matches!(K, 2 | 8)
        || y.iter().any(|r| r.len() != y[0].len())
        || y[0].len().checked_mul(K * 210) != Some(w.len())
    {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    {
        let seeds = x.each_ref().map(correction_seeds::<K, C>);
        for (j, row) in w.chunks_exact(K * 210).enumerate() {
            let mut acc = [0f32; N];
            for (k, b) in row.as_chunks::<210>().0.iter().enumerate() {
                let d = crate::q45::half([b[208], b[209]]);
                let v = dots_impl::<N, C, FOLD>(
                    b,
                    core::array::from_fn(|i| &x[i][k]),
                    Some(core::array::from_fn(|i| &seeds[i][k])),
                );
                for i in 0..N {
                    acc[i] += d * x[i][k].d * v[i] as f32;
                }
            }
            for i in 0..N {
                y[i][j] = acc[i];
            }
        }
        true
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    )))]
    {
        x.iter().zip(y).all(|(a, b)| matvec::<false>(w, a, b))
    }
}

#[test]
fn centered_extremes_match_scalar() {
    let x = [-128, 127].map(|v| [Input::new(0.25, [v; 256]); 2]);
    let mut w = [0u8; 840];
    for (i, b) in w.chunks_exact_mut(210).enumerate() {
        b[..192].fill(if i < 2 { 0 } else { 255 });
        b[192..208].fill(if i % 2 == 0 { 128 } else { 127 });
        b[208..].copy_from_slice(&0x3800u16.to_le_bytes());
    }
    let mut out = [[f32::NAN; 2]; 2];
    assert!(matvec_centered(
        &w,
        &x,
        out.each_mut().map(|r| r.as_mut_slice())
    ));
    let mut packed = [[f32::NAN; 2]; 2];
    assert!(matvec_packed(
        &w,
        &x,
        packed.each_mut().map(|r| r.as_mut_slice())
    ));
    assert_eq!(
        packed.map(|r| r.map(f32::to_bits)),
        out.map(|r| r.map(f32::to_bits))
    );
    let mut folded = [[f32::NAN; 2]; 2];
    assert!(matvec_packed_reduce::<2, 2, true>(
        &w,
        &x,
        folded.each_mut().map(|r| r.as_mut_slice())
    ));
    assert_eq!(
        folded.map(|r| r.map(f32::to_bits)),
        out.map(|r| r.map(f32::to_bits))
    );
    for fold in [false, true] {
        let mut fused = [[f32::NAN; 2]; 2];
        let dst = fused.each_mut().map(|r| r.as_mut_slice());
        assert!(if fold {
            matvec_fused::<2, 2, true>(&w, &x, dst)
        } else {
            matvec_fused::<2, 2, false>(&w, &x, dst)
        });
        assert_eq!(
            fused.map(|r| r.map(f32::to_bits)),
            out.map(|r| r.map(f32::to_bits))
        );
    }
    assert!(!matvec_packed(
        &w[..839],
        &x,
        packed.each_mut().map(|r| r.as_mut_slice())
    ));
    for (row, input) in out.iter().zip(&x) {
        let mut expected = [0.; 2];
        assert!(matvec::<true>(&w, input, &mut expected));
        assert_eq!(row.map(f32::to_bits), expected.map(f32::to_bits));
    }
    assert!(!matvec_centered(
        &w[..839],
        &x,
        out.each_mut().map(|r| r.as_mut_slice())
    ));
}

#[test]
#[ignore = "compare Q6_K projections with and without precomputed offsets"]
fn profile_centered() {
    extern crate std;
    use std::{hint::black_box, time::Instant, vec, vec::Vec};
    fn bench<const K: usize, const R: usize, const N: usize>() {
        let mut seed = 31u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut w = vec![0; K * R * 210];
        for b in w.chunks_exact_mut(210) {
            b.fill_with(&mut byte);
            b[209] = 0x28;
        }
        let x: [[Input; K]; N] = core::array::from_fn(|_| {
            core::array::from_fn(|_| Input::new(0.012, core::array::from_fn(|_| byte() as i8)))
        });
        let mut reference = [[0.; R]; N];
        for (r, a) in reference.iter_mut().zip(&x) {
            assert!(matvec::<true>(&w, a, r));
        }
        let mut out = [[0.; R]; N];
        let mut times: [Vec<u128>; 4] = Default::default();
        for round in 0..66 {
            for shift in 0..4 {
                let mode = (round + shift) % 4;
                out.fill([f32::NAN; R]);
                let start = Instant::now();
                let w = black_box(&w);
                let x = black_box(&x);
                match mode {
                    0 => {
                        for (r, a) in out.iter_mut().zip(x) {
                            assert!(matvec::<false>(w, a, r));
                        }
                    }
                    1 => assert!(matvec_group(w, x, &mut out)),
                    3 => assert!(matvec_packed(
                        w,
                        x,
                        out.each_mut().map(|r| r.as_mut_slice())
                    )),
                    _ => assert!(matvec_centered(
                        w,
                        x,
                        out.each_mut().map(|r| r.as_mut_slice())
                    )),
                }
                let ns = start.elapsed().as_nanos();
                if round >= 6 {
                    times[mode].push(ns);
                }
                assert!(out
                    .as_flattened()
                    .iter()
                    .zip(reference.as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let med = times.map(|mut v| {
            v.sort_unstable();
            (v[29] + v[30]) / 2
        });
        std::println!(
            "q6_centered k={K} n={N} native={HAS_CENTERED} ns_individual_group_centered_packed={med:?}"
        );
    }
    bench::<8, 512, 1>();
    bench::<8, 512, 2>();
    bench::<8, 512, 6>();
    bench::<2, 2048, 1>();
    bench::<2, 2048, 2>();
    bench::<2, 2048, 6>();
}

/// Transpose four consecutive signed bytes from each of 16 positions
/// into a VNNI operand. Each accumulator lane then represents one token.
pub const HAS_LANES16: bool = cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
));

pub fn matvec_lanes16<const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    matvec_panels::<K, R, 1>(w, x, y)
}

/// Two full VNNI panels share each Q6_K unpack and scale broadcast.
pub fn matvec_lanes32<const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    matvec_panels::<K, R, 2>(w, x, y)
}

fn matvec_panels<const K: usize, const R: usize, const P: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    if !(match P {
        1 => (1..=16).contains(&x.len()),
        2 => x.len() == 32,
        _ => false,
    }) || x.len() != y.len()
        || !HAS_LANES16
        || !matches!(K, 2 | 8)
        || R.checked_mul(K * 210) != Some(w.len())
    {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    {
        use core::arch::x86_64::*;
        struct Panel {
            q: [__m512i; 64],
            bias: [__m512i; 16],
            d: __m512,
        }
        // Every load below spans a full local array or a checked Q6_K block.
        unsafe {
            // Unused lanes mirror the first input and are never stored.
            let panels: [[Panel; K]; P] = core::array::from_fn(|lane| {
                let x = &x[lane * 16..];
                let x: [&[Input; K]; 16] = core::array::from_fn(|i| x.get(i).unwrap_or(&x[0]));
                core::array::from_fn(|k| Panel {
                    q: core::array::from_fn(|j| {
                        let bytes: [[i8; 4]; 16] =
                            core::array::from_fn(|i| x[i][k].q.as_chunks::<4>().0[j]);
                        _mm512_loadu_si512(bytes.as_ptr().cast())
                    }),
                    bias: core::array::from_fn(|j| {
                        let sums: [i32; 16] =
                            core::array::from_fn(|i| -32 * i32::from(x[i][k].sums[j]));
                        _mm512_loadu_si512(sums.as_ptr().cast())
                    }),
                    d: _mm512_loadu_ps(x.map(|a| a[k].d).as_ptr()),
                })
            });
            for (r, row) in w.chunks_exact(K * 210).enumerate() {
                let mut acc = [_mm512_setzero_ps(); P];
                for (k, b) in row.as_chunks::<210>().0.iter().enumerate() {
                    let mut sum = [_mm512_setzero_si512(); P];
                    for h in 0..2 {
                        let (a, c) = unpack_half::<false>(b, h);
                        for (plane, weights) in [a, c].into_iter().enumerate() {
                            let words: [i32; 16] = core::mem::transmute(weights);
                            for j in 0..4 {
                                let idx = h * 8 + plane * 4 + j;
                                let mut dot: [_; P] =
                                    core::array::from_fn(|l| panels[l][k].bias[idx]);
                                for t in 0..4 {
                                    let word = _mm512_set1_epi32(words[4 * j + t]);
                                    for l in 0..P {
                                        dot[l] = _mm512_dpbusd_epi32(
                                            dot[l],
                                            word,
                                            panels[l][k].q[idx * 4 + t],
                                        );
                                    }
                                }
                                let scale = _mm512_set1_epi32(b[192 + idx] as i8 as i32);
                                for l in 0..P {
                                    sum[l] =
                                        _mm512_add_epi32(sum[l], _mm512_mullo_epi32(dot[l], scale));
                                }
                            }
                        }
                    }
                    let d = _mm512_set1_ps(crate::q45::half([b[208], b[209]]));
                    for l in 0..P {
                        let prod = _mm512_mul_ps(
                            _mm512_mul_ps(d, panels[l][k].d),
                            _mm512_cvtepi32_ps(sum[l]),
                        );
                        acc[l] = _mm512_add_ps(acc[l], prod);
                    }
                }
                for (dst, vec) in y.chunks_mut(16).zip(acc) {
                    let values: [f32; 16] = core::mem::transmute(vec);
                    for (dst, v) in dst.iter_mut().zip(values) {
                        dst[r] = v;
                    }
                }
            }
        }
    }
    let _ = (x, y);
    true
}

#[test]
fn dual_panels_match_individual_rows() {
    extern crate std;
    use std::vec;
    fn check<const K: usize>() {
        const R: usize = 5;
        let mut seed = 612u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut w = vec![0; 210 * K * R];
        for b in w.chunks_exact_mut(210) {
            b.fill_with(&mut byte);
            b[209] = 48;
        }
        let x: [[Input; K]; 32] = core::array::from_fn(|i| {
            core::array::from_fn(|k| {
                Input::new(
                    (i + k + 1) as f32 * 0.003,
                    match i {
                        0 => [-128; 256],
                        31 => [127; 256],
                        _ => core::array::from_fn(|_| byte() as i8),
                    },
                )
            })
        });
        let mut out = [[f32::NAN; R]; 32];
        assert!(!matvec_lanes32::<K, R>(&w[1..], &x, &mut out));
        assert!(!matvec_lanes32::<K, R>(&w, &x[..31], &mut out[..31]));
        assert_eq!(matvec_lanes32::<K, R>(&w, &x, &mut out), HAS_LANES16);
        if !HAS_LANES16 {
            return;
        }
        let mut halves = [[f32::NAN; R]; 32];
        for (src, dst) in x.chunks_exact(16).zip(halves.chunks_exact_mut(16)) {
            assert!(matvec_lanes16::<K, R>(&w, src, dst));
        }
        for i in 0..32 {
            let mut row = [0.; R];
            assert!(matvec::<true>(&w, &x[i], &mut row));
            assert_eq!(out[i].map(f32::to_bits), row.map(f32::to_bits));
            assert_eq!(out[i].map(f32::to_bits), halves[i].map(f32::to_bits));
        }
    }
    check::<2>();
    check::<8>();
}

#[test]
#[ignore = "Q6_K sixteen-token VNNI vs 6+6+4"]
fn profile_lanes16() {
    extern crate std;
    use std::{vec, vec::Vec};
    if !HAS_LANES16 {
        return;
    }
    fn bench<const K: usize, const R: usize>() {
        let mut seed = 873u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut w = vec![0; 210 * K * R];
        for (i, b) in w.chunks_exact_mut(210).enumerate() {
            b.fill_with(&mut byte);
            if i < 4 {
                b[..192].fill(if i < 2 { 0 } else { 255 });
                b[192..208].fill(if i % 2 == 0 { 128 } else { 127 });
            }
            b[209] = 48;
        }
        let x: [[Input; K]; 16] = core::array::from_fn(|i| {
            core::array::from_fn(|_| {
                Input::new(
                    (i + 1) as f32 * 0.003,
                    match i {
                        0 => [-128; 256],
                        1 => [127; 256],
                        _ => core::array::from_fn(|_| byte() as i8),
                    },
                )
            })
        });
        let mut expected = vec![[0.; R]; 16];
        for (a, dst) in x.iter().zip(&mut expected) {
            assert!(matvec::<true>(&w, a, dst));
        }
        let mut out = vec![[0.; R]; 16];
        assert!(!matvec_lanes16(
            &w[1..],
            &x,
            out.first_chunk_mut::<16>().unwrap()
        ));
        let mut times: [Vec<u128>; 2] = Default::default();
        for round in 0..36 {
            for mode in [round % 2, 1 - round % 2] {
                out.fill([f32::NAN; R]);
                let start = std::time::Instant::now();
                if mode == 1 {
                    assert!(matvec_lanes16(&w, &x, out.first_chunk_mut::<16>().unwrap()));
                } else {
                    for i in [0, 6] {
                        assert!(matvec_group(
                            &w,
                            x[i..].first_chunk::<6>().unwrap(),
                            out[i..].first_chunk_mut::<6>().unwrap()
                        ));
                    }
                    assert!(matvec_group(
                        &w,
                        x[12..].first_chunk::<4>().unwrap(),
                        out[12..].first_chunk_mut::<4>().unwrap()
                    ));
                }
                let ns = start.elapsed().as_nanos();
                if round >= 4 {
                    times[mode].push(ns);
                }
                assert!(out
                    .as_flattened()
                    .iter()
                    .zip(expected.as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let med = times.map(|mut v| {
            v.sort_unstable();
            (v[15] + v[16]) / 2
        });
        std::println!("q6_lanes16 k={K} r={R} ns_group_lanes={med:?}");
    }
    bench::<8, 512>();
    bench::<2, 2048>();
}

// Fold two consecutive blocks at once. Keep the floating point additions in
// GGUF order, including for down projections with just two blocks per row.
pub fn matvec_two_blocks<const K: usize, const N: usize, const M: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    matvec_two_seeded::<K, N, M, 0, false>(w, x, y)
}

/// Shared-expert pair. Gate/up uses GFNI where compiled in, down
/// hoists the zero-point correction and shuffles the scale bytes.
pub fn matvec_tuned_pair<const K: usize>(
    w: &[u8],
    x: &[[Input; K]; 2],
    y: [&mut [f32]; 2],
) -> bool {
    matvec_pair_scales::<K, false>(w, x, y)
}

pub fn matvec_pair_scales<const K: usize, const PACK: bool>(
    w: &[u8],
    x: &[[Input; K]; 2],
    y: [&mut [f32]; 2],
) -> bool {
    match K {
        8 => two_layout::<K, 2, 4, 0, false, false, true, PACK>(w, x.each_ref(), y),
        2 => two_layout::<K, 2, 4, 4, false, true, false, PACK>(w, x.each_ref(), y),
        _ => false,
    }
}

/// Two shared down projections. Keep the tuned correction and scale order,
/// prefetching 16 rows (6720 bytes) ahead within this expert slice.
pub fn matvec_pair_down_pf16<const K: usize>(
    w: &[u8], x: &[[Input; K]; 2], y: [&mut [f32]; 2],
) -> bool {
    K == 2 && two_stream::<K, 2, 4, 4, false, true, false, false, 16, 64, false, false>(
        w, x.each_ref(), y,
    )
}

/// Pair gate/up only. Prefetch the next selected row, never a guessed expert.
pub fn matvec_pair_prefetch<const K: usize>(
    w: &[u8],
    x: &[[Input; K]; 2],
    y: [&mut [f32]; 2],
) -> bool {
    K == 8 && two_stream::<K, 2, 4, 0, false, false, true, false, 1, 64, false, false>(w, x.each_ref(), y)
}

/// Three positions sharing one expert. Pack the activation correction once
/// per block and shuffle the signed scales within each 128-bit lane.
pub fn matvec_tuned_triple<const K: usize>(
    w: &[u8],
    x: &[[Input; K]; 3],
    y: [&mut [f32]; 3],
) -> bool {
    two_layout::<K, 3, 6, 2, false, true, true, false>(w, x.each_ref(), y)
}

// C=0 uses the 16-value input sums. C=2 and C=4 hoist the zero
// point into signed 16-bit and 32-bit partial dots respectively.
pub fn matvec_two_seeded<
    const K: usize,
    const N: usize,
    const M: usize,
    const C: usize,
    const RELOAD: bool,
>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    matvec_two_refs::<K, N, M, C, RELOAD, false>(w, x.each_ref(), y)
}

#[inline(always)]
pub(crate) fn matvec_two_refs<
    const K: usize,
    const N: usize,
    const M: usize,
    const C: usize,
    const RELOAD: bool,
    const SHUFFLE: bool,
>(
    w: &[u8],
    x: [&[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    two_layout::<K, N, M, C, RELOAD, SHUFFLE, false, false>(w, x, y)
}

#[inline(always)]
fn two_layout<
    const K: usize,
    const N: usize,
    const M: usize,
    const C: usize,
    const RELOAD: bool,
    const SHUFFLE: bool,
    const GFNI: bool,
    const SCALE_PAIR: bool,
>(
    w: &[u8],
    x: [&[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    two_stream::<K, N, M, C, RELOAD, SHUFFLE, GFNI, SCALE_PAIR, 0, 64, false, false>(w, x, y)
}

#[inline(always)]
fn two_stream<
    const K: usize,
    const N: usize,
    const M: usize,
    const C: usize,
    const RELOAD: bool,
    const SHUFFLE: bool,
    const GFNI: bool,
    const SCALE_PAIR: bool,
    const AHEAD: usize,
    const STEP: usize,
    const ALIGNED: bool,
    const EARLY: bool,
>(
    w: &[u8],
    x: [&[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    if !matches!(C, 0 | 2 | 4) {
        return false;
    }
    if !matches!(N, 2..=6)
        || M != 2 * N
        || !matches!(K, 2 | 8)
        || y.iter().any(|r| r.len() != y[0].len())
        || y[0].len().checked_mul(K * 210) != Some(w.len())
    {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    {
        #[cfg(target_feature = "f16c")]
        let factors = if SCALE_PAIR {
            assert!(N == 2 && M == 4);
            core::array::from_fn::<_, 4, _>(|j| {
                let k = (2 * j) % K;
                [x[0][k].d, x[1][k].d, x[0][k + 1].d, x[1][k + 1].d]
            })
        } else {
            [[0.; 4]; 4]
        };
        let seeds = x.map(correction_seeds::<K, C>);
        // Q8_K has a 292-byte stride. Strip metadata once so all four
        // 64-byte loads per block stay inside their respective cache lines.
        #[repr(align(64))]
        struct Planes<const L: usize, const B: usize>([[[i8; 256]; L]; B]);
        let aligned = ALIGNED.then(|| {
            Planes(core::array::from_fn::<_, N, _>(|i| {
                core::array::from_fn::<_, K, _>(|k| x[i][k].q)
            }))
        });
        let mut outputs = y.map(|column| column.iter_mut());
        for (index, row) in w.chunks_exact(K * 210).enumerate() {
            if AHEAD != 0 {
                let start = (index + AHEAD) * K * 210;
                if let Some(next) = w.get(start..start + K * 210) {
                    for line in next.chunks(STEP) {
                        // Only touch lines within the selected expert slice.
                        unsafe {
                            use core::arch::x86_64::*;
                            _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
                        }
                    }
                }
            }
            // Benchmark reloading inputs from their original layout instead of
            // letting LLVM hoist vectors into stack slots across rows.
            let x = if RELOAD { core::hint::black_box(x) } else { x };
            let mut acc = [0f32; N];
            for (j, pair) in row.as_chunks::<420>().0.iter().enumerate() {
                let blocks = pair.as_chunks::<210>().0;
                let parts = core::array::from_fn::<_, 2, _>(|b| {
                    let k = 2 * j + b;
                    dot_layout::<N, C, SHUFFLE, GFNI, EARLY>(
                        &blocks[b],
                        core::array::from_fn(|i| &x[i][k]),
                        core::array::from_fn(|i| match &aligned {
                            Some(q) => &q.0[i][k],
                            None => &x[i][k].q,
                        }),
                        Some(core::array::from_fn(|i| &seeds[i][k])),
                    )
                    .0
                });
                let v = crate::q45::fold_columns(core::array::from_fn::<_, M, _>(|i| {
                    parts[i / N][i % N]
                }));
                #[cfg(target_feature = "f16c")]
                if SCALE_PAIR {
                    // Four lanes: block 0 tokens A/B, then block 1 tokens A/B.
                    // Round both products separately, then add in GGUF order.
                    use core::arch::x86_64::*;
                    unsafe {
                        let half = |b: usize| i16::from_le_bytes([blocks[b][208], blocks[b][209]]);
                        let ds = _mm_setr_epi16(half(0), half(1), 0, 0, 0, 0, 0, 0);
                        let scales = _mm_cvtph_ps(_mm_unpacklo_epi16(ds, ds));
                        let dots = _mm_cvtepi32_ps(_mm_loadu_si128(v.as_ptr().cast()));
                        let weights = _mm_mul_ps(scales, _mm_loadu_ps(factors[j].as_ptr()));
                        let terms = _mm_mul_ps(weights, dots);
                        let prev = _mm_castsi128_ps(_mm_loadl_epi64(acc.as_ptr().cast()));
                        let sum = _mm_add_ps(_mm_add_ps(prev, terms), _mm_movehl_ps(terms, terms));
                        _mm_storel_epi64(acc.as_mut_ptr().cast(), _mm_castps_si128(sum));
                    }
                    continue;
                }
                for b in 0..2 {
                    let d = crate::q45::half([blocks[b][208], blocks[b][209]]);
                    for i in 0..N {
                        acc[i] += d * x[i][2 * j + b].d * v[b * N + i] as f32;
                    }
                }
            }
            for i in 0..N {
                let Some(out) = outputs[i].next() else {
                    return false;
                };
                *out = acc[i];
            }
        }
        true
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    )))]
    {
        x.into_iter().zip(y).all(|(a, b)| matvec::<false>(w, a, b))
    }
}

/// Shared gate/up with independent signed zero-point products.
pub fn matvec_early_gate_pair<const K: usize>(
    w: &[u8], x: &[[Input; K]; 2], y: [&mut [f32]; 2],
) -> bool {
    K == 8 && two_stream::<K, 2, 4, 0, false, false, true, false, 0, 64, false, true>(
        w, x.each_ref(), y,
    )
}

pub fn matvec_aligned_gate_pair<const K: usize>(
    w: &[u8], x: &[[Input; K]; 2], y: [&mut [f32]; 2],
) -> bool {
    K == 8 && aligned_columns::<K, 2, 4>(w, x, y)
}

fn aligned_columns<const K: usize, const N: usize, const M: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    if K == 8 {
        two_stream::<K, N, M, 0, false, false, true, false, 0, 64, true, false>(w, x.each_ref(), y)
    } else {
        two_stream::<K, N, M, 4, false, true, false, false, 0, 64, true, false>(w, x.each_ref(), y)
    }
}

#[test]
fn two_blocks_preserve_scales_and_row_order() {
    fn check<const K: usize, const N: usize, const M: usize>() {
        let w = &mut [0u8; 3 * 8 * 210][..3 * K * 210];
        for (j, b) in w.chunks_exact_mut(210).enumerate() {
            for (i, v) in b[..208].iter_mut().enumerate() {
                *v = (i * 139 + j * 47) as u8;
            }
            b[208..].copy_from_slice(&(0x3137 + j as u16 * 29).to_le_bytes());
        }
        let x: [[Input; K]; N] = core::array::from_fn(|n| {
            core::array::from_fn(|k| {
                Input::new(
                    (k + n + 1) as f32 * 0.013,
                    core::array::from_fn(|i| (i * 71 + k * 113 + n * 27) as i8),
                )
            })
        });
        let mut out = [[f32::NAN; 3]; N];
        assert!(matvec_two_blocks::<K, N, M>(
            &w,
            &x,
            out.each_mut().map(|a| a.as_mut_slice())
        ));
        for i in 0..N {
            let mut expected = [0.; 3];
            assert!(matvec::<false>(&w, &x[i], &mut expected));
            assert_eq!(out[i].map(f32::to_bits), expected.map(f32::to_bits));
        }
        for kernel in [
            aligned_columns::<K, N, M>,
            matvec_two_seeded::<K, N, M, 0, true>,
            matvec_two_seeded::<K, N, M, 2, false>,
            matvec_two_seeded::<K, N, M, 4, false>,
            |w: &[u8], x: &[[Input; K]; N], y: [&mut [f32]; N]| {
                two_layout::<K, N, M, 0, false, false, true, false>(w, x.each_ref(), y)
            },
            |w: &[u8], x: &[[Input; K]; N], y: [&mut [f32]; N]| {
                two_layout::<K, N, M, 4, false, true, true, false>(w, x.each_ref(), y)
            },
        ] {
            for value in [None, Some(-128), Some(127)] {
                let inputs = value.map_or(x, |v| x.map(|r| r.map(|a| Input::new(a.d, [v; 256]))));
                let mut actual = [[f32::NAN; 3]; N];
                assert!(kernel(
                    w,
                    &inputs,
                    actual.each_mut().map(|a| a.as_mut_slice())
                ));
                for i in 0..N {
                    for (j, row) in w.chunks_exact(K * 210).enumerate() {
                        let mut expected = 0.;
                        for (k, block) in row.as_chunks::<210>().0.iter().enumerate() {
                            let d = crate::q45::half([block[208], block[209]]);
                            expected += d * inputs[i][k].d * reference(block, &inputs[i][k]) as f32;
                        }
                        assert_eq!(actual[i][j].to_bits(), expected.to_bits());
                    }
                }
            }
        }
        assert!(!matvec_two_blocks::<K, N, M>(
            &w[1..],
            &x,
            out.each_mut().map(|a| a.as_mut_slice())
        ));
    }
    check::<2, 2, 4>();
    check::<8, 2, 4>();
    check::<2, 3, 6>();
    check::<8, 3, 6>();
    check::<2, 5, 10>();
    check::<8, 5, 10>();
    check::<2, 6, 12>();
    check::<8, 6, 12>();
}

#[test]
#[ignore = "paired single-token Q6_K projections"]
fn profile_q6_aligned() {
    extern crate std;
    use core::hint::black_box;
    use std::time::Instant;
    fn run<const K: usize>() {
        const N: usize = 210;
        let mut state = 123u32;
        let mut byte = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let x: [Input; K] =
            core::array::from_fn(|_| Input::new(0.004, core::array::from_fn(|_| byte() as i8)));
        let grouped = std::env::var_os("QROX_PROFILE_Q6_SCALES").is_some();
        let rows = 4096 / K;
        let mut data = std::vec![0;N*K*rows*32];
        data.fill_with(&mut byte);
        for b in data.chunks_exact_mut(N) {
            b[209] = 0x28;
        }
        if grouped {
            // Validate the whole streaming set outside the timed region, not
            // only the last output left in the reused destination buffer.
            let mut baseline = std::vec![0.;rows];
            let mut candidate = baseline.clone();
            for w in data.chunks_exact(N * K * rows) {
                assert!(matvec_blocks4::<K>(w, &x, &mut baseline));
                assert!(matvec_blocks4_scales::<K>(w, &x, &mut candidate));
                assert!(candidate
                    .iter()
                    .zip(&baseline)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        for count in [1, 32] {
            let mut out = std::vec![0.;rows];
            let mut reference = out.clone();
            let mut times = [[0u128; 21]; 2];
            let mut ratios = [0.; 21];
            for t in 0..25 {
                for offset in 0..2 {
                    let mode = (offset + t) % 2;
                    let start = Instant::now();
                    for i in 0..32 {
                        let w = black_box(data.chunks_exact(N * K * rows).nth(i % count).unwrap());
                        if mode == 0 {
                            assert!(matvec_blocks4::<K>(w, black_box(&x), &mut reference));
                            black_box(&reference);
                        } else if grouped {
                            assert!(matvec_blocks4_scales::<K>(w, black_box(&x), &mut out));
                            black_box(&out);
                        } else {
                            assert!(matvec_blocks4_layout::<K, true>(w, black_box(&x), &mut out));
                            black_box(&out);
                        }
                    }
                    if t >= 4 {
                        times[mode][t - 4] = start.elapsed().as_nanos() / 32;
                    }
                }
                assert!(out
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                if t >= 4 {
                    ratios[t - 4] = times[0][t - 4] as f64 / times[1][t - 4] as f64;
                }
            }
            ratios.sort_unstable_by(f64::total_cmp);
            let med = times.map(|mut v| {
                v.sort_unstable();
                v[10]
            });
            std::println!(
                "q6_aligned grouped={grouped} N={N} K={K} matrices={count} ns={med:?} speedup={:.4}",
                ratios[10]
            );
        }
    }
    run::<8>();
    run::<2>();
}

#[test]
#[ignore = "Qwen Q6_K shared expert, two activations"]
fn profile_q6_pair_stream() {
    profile_q6_shared_stream::<2, 4>();
}

#[test]
#[ignore = "Qwen Q6_K shared expert, three activations"]
fn profile_q6_triple_stream() {
    profile_q6_shared_stream::<3, 6>();
}

#[cfg(test)]
fn profile_q6_shared_stream<const N: usize, const M: usize>() {
    extern crate std;
    use std::{hint::black_box, time::Instant, vec};
    std::println!(
        "gfni={}",
        cfg!(all(target_arch = "x86_64", target_feature = "gfni"))
    );
    fn run<const K: usize, const R: usize, const N: usize, const M: usize>() {
        let rows = R;
        let size = rows * K * 210;
        let mut data = vec![0u8; size * 128];
        let mut state = 17u32;
        data.fill_with(|| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        });
        for block in data.chunks_exact_mut(210) {
            block[209] = 0x28;
        }
        let x: [[Input; K]; N] = core::array::from_fn(|n| {
            core::array::from_fn(|i| {
                Input::new(
                    0.004,
                    core::array::from_fn(|j| (j * (83 + 2 * n) + i * 7 + n * 19) as i8),
                )
            })
        });
        fn fold<
            const K: usize,
            const R: usize,
            const N: usize,
            const M: usize,
            const C: usize,
            const S: bool,
            const G: bool,
        >(
            w: &[u8],
            x: &[[Input; K]; N],
            y: &mut [[f32; R]; N],
        ) -> bool {
            two_layout::<K, N, M, C, false, S, G, false>(
                w,
                x.each_ref(),
                y.each_mut().map(|r| r.as_mut_slice()),
            )
        }
        fn packed<const K: usize, const R: usize, const N: usize, const M: usize>(
            w: &[u8],
            x: &[[Input; K]; N],
            y: &mut [[f32; R]; N],
        ) -> bool {
            let out = y.each_mut().map(|r| r.as_mut_slice());
            if K == 8 {
                two_layout::<K, N, M, 0, false, false, true, true>(w, x.each_ref(), out)
            } else {
                two_layout::<K, N, M, 4, false, true, false, true>(w, x.each_ref(), out)
            }
        }
        fn ahead<const K: usize, const R: usize, const N: usize, const M: usize,
                 const DIST: usize, const STEP: usize>(
            w: &[u8], x: &[[Input; K]; N], y: &mut [[f32; R]; N],
        ) -> bool {
            let out = y.each_mut().map(|r| r.as_mut_slice());
            if K == 8 {
                two_stream::<K, N, M, 0, false, false, true, false, DIST, STEP, false, false>(w, x.each_ref(), out)
            } else {
                two_stream::<K, N, M, 4, false, true, false, false, DIST, STEP, false, false>(w, x.each_ref(), out)
            }
        }
        let modes: [fn(&[u8], &[[Input; K]; N], &mut [[f32; R]; N]) -> bool; 20] = [
            matvec_group::<K, R, N>,
            fold::<K, R, N, M, 0, false, false>,
            fold::<K, R, N, M, 0, false, true>,
            fold::<K, R, N, M, 2, true, false>,
            fold::<K, R, N, M, 2, true, true>,
            fold::<K, R, N, M, 4, true, false>,
            fold::<K, R, N, M, 4, true, true>,
            fold::<K, R, N, M, 4, false, false>,
            fold::<K, R, N, M, 4, false, true>,
            packed::<K, R, N, M>,
            ahead::<K, R, N, M, 1, 64>,
            ahead::<K, R, N, M, 2, 64>,
            ahead::<K, R, N, M, 4, 64>,
            ahead::<K, R, N, M, 8, 64>,
            ahead::<K, R, N, M, 4, 256>,
            ahead::<K, R, N, M, 8, 256>,
            |w, x, y| aligned_columns::<K, N, M>(w, x, y.each_mut().map(|r| r.as_mut_slice())),
            |w, x, y| two_stream::<K, N, M, 0, false, false, true, false, 0, 64, false, true>(
                w, x.each_ref(), y.each_mut().map(|r| r.as_mut_slice()),
            ),
            // Two i16 corrections per activation block instead of recomputing
            // sums (gate/up) or loading four i32 vectors (down).
            |w, x, y| two_layout::<K, N, M, 2, false, true, true, true>(
                w, x.each_ref(), y.each_mut().map(|r| r.as_mut_slice()),
            ),
            ahead::<K, R, N, M, 16, 64>,
        ];
        let modes = &modes[..if N == 2 { 20 } else { 9 }];
        let mut y = [[0.; R]; N];
        let mut reference = y;
        for w in data.chunks_exact(size) {
            for i in 0..N {
                assert!(matvec::<false>(w, &x[i], &mut reference[i]));
            }
            for f in modes {
                y.fill([f32::NAN; R]);
                assert!(f(w, &x, &mut y));
                assert!(y
                    .iter()
                    .flatten()
                    .zip(reference.iter().flatten())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        for count in [1, 128] {
            if N == 2 && std::env::var_os("QROX_PAIR_ABBA").is_some() {
                // Reverse order within each sample
                // so transient runner load affects both sides of the comparison.
                let early = std::env::var_os("QROX_PAIR_EARLY").is_some();
                let (base, candidate, label) = if std::env::var_os("QROX_PAIR_PACKED_G2").is_some() {
                    (9, 18, "packed_g2")
                } else if early {
                    (if K == 8 { 2 } else { 5 }, 17, "early")
                } else {
                    (if K == 8 { 2 } else { 5 }, 16, "aligned")
                };
                let mut compare = |candidate: usize, label: &str| {
                    let mut ratios = [0u128; 31];
                    for r in 0..34 {
                        let mut elapsed = [0u128; 2];
                        for j in [0, 1, 1, 0] {
                            let side = j ^ (r & 1);
                            let f = modes[[base, candidate][side]];
                            let start = Instant::now();
                            for i in 0..128 {
                                let offset = (i % count) * size;
                                assert!(f(black_box(&data[offset..offset + size]), black_box(&x), &mut y));
                                black_box(&y);
                            }
                            elapsed[side] += start.elapsed().as_nanos();
                        }
                        if r >= 3 {
                            ratios[r - 3] = elapsed[0] * 10000 / elapsed[1];
                        }
                    }
                    ratios.sort_unstable();
                    std::println!("q6_pair_abba K={K} count={count} base_over_{label}_bp={}/{}/{} wins={}/31",
                        ratios[7], ratios[15], ratios[23], ratios.iter().filter(|&&x| x > 10000).count());
                };
                compare(candidate, label);
                if K == 2 && std::env::var_os("QROX_PAIR_DOWN_PREFETCH").is_some() {
                    assert_eq!(base, 5);
                    for (index, name) in [(12, "pf4"), (13, "pf8"), (19, "pf16"), (15, "sparse8")] {
                        compare(index, name);
                    }
                }
                continue;
            }
            let mut times = [[0u128; 15]; 20];
            for r in 0..18 {
                for j in 0..modes.len() {
                    let m = (r + j) % modes.len();
                    let start = Instant::now();
                    for i in 0..128 {
                        let offset = (i % count) * size;
                        assert!(modes[m](
                            black_box(&data[offset..offset + size]),
                            black_box(&x),
                            &mut y
                        ));
                        black_box(&y);
                    }
                    if r >= 3 {
                        times[m][r - 3] = start.elapsed().as_nanos() / 128;
                    }
                }
            }
            let med = times.map(|mut a| {
                a.sort_unstable();
                a[7]
            });
            std::println!(
                "q6_{label}_stream K={K} count={count} group,c0,g0,c2s,g2s,c4s,g4s,c4,g4{extra} ns={ns:?}",
                extra = if N == 2 { ",packed_scale,pf1,pf2,pf4,pf8,sparse4,sparse8,aligned,early,packed_g2,pf16" } else { "" },
                ns = &med[..modes.len()],
                label = if N == 2 { "pair" } else { "triple" }
            );
        }
    }
    run::<2, 2048, N, M>();
    run::<8, 512, N, M>();
}

#[test]
#[ignore = "Qwen Q6_K panel lookahead, one activation"]
fn profile_q6_stream() {
    extern crate std;
    use std::{hint::black_box, time::Instant, vec};
    std::println!(
        "gfni={}",
        cfg!(all(target_arch = "x86_64", target_feature = "gfni"))
    );
    fn run<const K: usize>() {
        let rows = 4096 / K;
        let size = rows * K * 210;
        let mut data = vec![0u8; size * 128];
        let mut state = 17u32;
        data.fill_with(|| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        });
        for block in data.chunks_exact_mut(210) {
            block[209] = 0x28;
        }
        let x: [Input; K] = core::array::from_fn(|i| {
            Input::new(0.004, core::array::from_fn(|j| (j * 83 + i * 7) as i8))
        });
        let modes: [fn(&[u8], &[Input; K], &mut [f32]) -> bool; 32] = [
            matvec_blocks4_impl::<K, false, false, 0, 4, 64>,
            matvec_blocks4_impl::<K, false, false, 1, 4, 64>,
            matvec_blocks4_impl::<K, false, false, 2, 4, 64>,
            matvec_blocks4_impl::<K, false, false, 4, 4, 64>,
            matvec_blocks4_impl::<K, false, false, 0, 2, 64>,
            matvec_blocks4_impl::<K, false, false, 0, 0, 64>,
            matvec_blocks4_impl::<K, false, false, 4, 4, 128>,
            matvec_blocks4_impl::<K, false, false, 4, 4, 256>,
            matvec_blocks4_impl::<K, false, false, 2, 4, 128>,
            matvec_blocks4_impl::<K, false, false, 4, 2, 256>,
            matvec_blocks4_impl::<K, false, false, 2, 4, 256>,
            matvec_blocks4_impl::<K, false, false, 6, 4, 256>,
            matvec_blocks4_impl::<K, false, false, 4, 4, 512>,
            stream_layout::<K, false, false, 0, 4, 64, true, false, false>,
            |w, x, y| unsafe {
                crate::expert::qrox_rust_expert(
                    w.as_ptr(),
                    x.as_ptr(),
                    y.as_mut_ptr(),
                    y.len(),
                    K,
                    210,
                )
            },
            |w, x, y| unsafe {
                crate::expert::qrox_q6_panel(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), y.len(), K)
            },
            stream_layout::<K, false, false, 0, 4, 64, false, true, false>,
            stream_layout::<K, false, false, 4, 4, 64, false, true, false>,
            stream_layout::<K, false, false, 0, 2, 64, false, true, false>,
            matvec_gfni_packed::<K>,
            matvec_gfni_packed_pf4::<K>,
            stream_layout::<K, false, false, 0, 0, 64, false, false, true>,
            stream_layout::<K, false, false, 0, 0, 64, false, true, false>,
            stream_layout::<K, false, false, 0, 0, 64, false, true, true>,
            stream_layout::<K, true, false, 0, 2, 64, true, true, false>,
            matvec_gfni_group::<K>,
            stream_layout::<K, true, true, 0, 2, 64, true, true, false>,
            stream_layout::<K, false, false, 0, 4, 64, true, true, false>,
            stream_layout::<K, false, false, 4, 4, 64, true, true, false>,
            word_stream::<K, false, 0>,
            word_stream::<K, true, 0>,
            word_stream::<K, true, 4>,
        ];
        let mut y = vec![0.; rows];
        let mut reference = y.clone();
        for w in data.chunks_exact(size) {
            assert!(matvec::<false>(w, &x, &mut reference));
            for f in modes {
                assert!(f(w, &x, &mut y));
                assert!(y
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        for count in [1, 128] {
            let mut times = [[0u128; 15]; 32];
            for r in 0..18 {
                for j in 0..modes.len() {
                    let m = (r + j) % modes.len();
                    let start = Instant::now();
                    for i in 0..128 {
                        let offset = (i % count) * size;
                        assert!(modes[m](
                            black_box(&data[offset..offset + size]),
                            black_box(&x),
                            &mut y
                        ));
                        black_box(&y);
                    }
                    if r >= 3 {
                        times[m][r - 3] = start.elapsed().as_nanos() / 128;
                    }
                }
            }
            let med = times.map(|mut a| {
                a.sort_unstable();
                a[7]
            });
            std::println!(
                "q6_stream K={K} count={count} lookahead=0,1,2,4,packed_bias,late_bias,4x128,4x256,2x128,4x256_packed,2x256,6x256,4x512,shuffle,server,panel,gfni0,gfni4,gfni_packed,gfni_packed_shuffle,gfni_packed_shuffle_pf4,split,gfni_late,gfni_split,gfni_align,gfni_group,gfni_align_group,gfni_seed_shuffle,gfni_seed_shuffle_pf4,words,words_gfni,words_gfni_pf4 ns={med:?}"
            );
        }
    }
    run::<2>();
    run::<8>();
}

/// Decode one Q6_K block, for embedding rows rather than matrix products.
pub fn decode(w: &[u8; 210]) -> [f32; 256] {
    let d = crate::q8::half([w[208], w[209]]);
    core::array::from_fn(|i| {
        let (half, group, j) = (i / 128, i % 128 / 32, i % 32);
        let lo = w[half * 64 + group % 2 * 32 + j] >> (4 * (group / 2)) & 15;
        let hi = w[128 + half * 32 + j] >> (2 * group) & 3;
        let scale = w[192 + i / 16] as i8;
        d * scale as f32 * (i32::from(lo | hi << 4) - 32) as f32
    })
}

#[test]
fn embedding_planes_and_signed_scales() {
    let mut w = [0; 210];
    w[0] = 0x21;
    w[32] = 0x43;
    w[64] = 0x65;
    w[128] = 0b11_10_01_00;
    w[192..208].fill(1);
    w[192 + 8] = -2i8 as u8;
    w[208..].copy_from_slice(&0x3800u16.to_le_bytes());
    let y = decode(&w);
    // Low nibbles 1, 3, 2, 4 pair with high bits 0, 1, 2, 3.
    assert_eq!([y[0], y[32], y[64], y[96]], [-15.5, -6.5, 1., 10.]);
    assert_eq!([y[1], y[128], y[144]], [-16., 27., -16.]);
}

#[test]
#[ignore = "Q6_K two-position down projection into separate quarter rows"]
fn profile_q6_down_tiles() {
    extern crate std;
    use std::{hint::black_box, time::Instant, vec};
    const SIZE: usize = 512 * 2 * 210;
    let mut data = vec![0u8; SIZE * 128];
    let mut state = 17u32;
    data.fill_with(|| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 24) as u8
    });
    for block in data.chunks_exact_mut(210) {
        block[209] = 0x28;
    }
    measure::<2>(&data);
    measure::<3>(&data);
    measure::<4>(&data);
    measure::<5>(&data);
    measure::<6>(&data);

    fn measure<const N: usize>(data: &[u8]) {
        let x = core::array::from_fn(|n| {
            core::array::from_fn(|i| {
                Input::new(
                    0.004,
                    core::array::from_fn(|j| (j * (83 + 2 * n) + i * 7 + n * 19) as i8),
                )
            })
        });
        #[inline(never)]
        fn project<const DIRECT: bool, const N: usize>(
            w: &[u8],
            x: &[[Input; 2]; N],
            rows: [&mut [f32; 512]; N],
        ) {
            if DIRECT {
                assert!(matvec_group_rows(w, x, rows));
            } else {
                let mut tmp = [[0.; 512]; N];
                assert!(matvec_group(w, x, &mut tmp));
                for (dst, src) in rows.into_iter().zip(&tmp) {
                    dst.copy_from_slice(src);
                }
            }
        }
        let mut out = [[0.; 512]; N];
        for w in data.chunks_exact(SIZE) {
            project::<false, N>(w, &x, out.each_mut());
            let expected = out;
            out.fill([f32::NAN; 512]);
            project::<true, N>(w, &x, out.each_mut());
            assert_eq!(
                expected.map(|r| r.map(f32::to_bits)),
                out.map(|r| r.map(f32::to_bits))
            );
        }
        let mut times = [[0u128; 16]; 2];
        for i in 0..16 {
            for direct in [i % 2 == 1, i % 2 == 0] {
                let start = Instant::now();
                for w in data.chunks_exact(SIZE) {
                    if direct {
                        project::<true, N>(w, &x, out.each_mut());
                    } else {
                        project::<false, N>(w, &x, out.each_mut());
                    }
                    black_box(&out);
                }
                times[direct as usize][i] = start.elapsed().as_nanos() / 128;
            }
        }
        for (direct, mut ns) in times.into_iter().enumerate() {
            ns.sort_unstable();
            std::println!(
                "width={N} direct={direct} median_ns={} q1={} q3={}",
                (ns[7] + ns[8]) / 2,
                ns[4],
                ns[12]
            );
        }
    }
}
