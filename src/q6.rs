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
fn dots<const N: usize>(w: &[u8; 210], x: [&Input; N]) -> [i32; N] {
    use core::arch::x86_64::*;
    // Each 128-weight half stores two 32-byte low planes and one high plane.
    unsafe {
        let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(192).cast()));
        let mut sum = [_mm512_setzero_si512(); N];
        for h in 0..2 {
            let lo = _mm512_loadu_si512(w.as_ptr().add(h * 64).cast());
            let hi =
                _mm512_broadcast_i64x4(_mm256_loadu_si256(w.as_ptr().add(128 + h * 32).cast()));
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
            let indices = _mm512_set_epi16(
                7, 7, 7, 7, 3, 3, 3, 3, 6, 6, 6, 6, 2, 2, 2, 2, 5, 5, 5, 5, 1, 1, 1, 1, 4, 4, 4, 4,
                0, 0, 0, 0,
            );
            let sc = _mm512_permutexvar_epi16(
                _mm512_add_epi16(indices, _mm512_set1_epi16((h * 8) as i16)),
                _mm512_castsi256_si512(scales),
            );
            for i in 0..N {
                let y = x[i].q.as_ptr().add(h * 128);
                let da =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), a, _mm512_loadu_si512(y.cast()));
                let db = _mm512_dpbusd_epi32(
                    _mm512_setzero_si512(),
                    b,
                    _mm512_loadu_si512(y.add(64).cast()),
                );
                // Four products fit in i16 (4*63*128). PACKSSDW interleaves
                // the low/high groups within each 128-bit lane.
                sum[i] = _mm512_dpwssd_epi32(sum[i], _mm512_packs_epi32(da, db), sc);
            }
        }
        core::array::from_fn(|i| {
            let sum = sum[i];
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
            let d = crate::q45::half([block[208], block[209]]) * a.d;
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
/// Share one decoded block across a small, fixed number of inputs.
pub fn matvec_group<const K: usize, const R: usize, const N: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: &mut [[f32; R]; N],
) -> bool {
    if N == 0 || K == 0 || K.checked_mul(210).and_then(|v| v.checked_mul(R)) != Some(w.len()) {
        return false;
    }
    for (j, row) in w.chunks_exact(K * 210).enumerate() {
        let mut acc = [0.; N];
        for (k, b) in row.as_chunks::<210>().0.iter().enumerate() {
            let d = crate::q45::half([b[208], b[209]]);
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512bw",
                target_feature = "avx2"
            ))]
            let products = dots::<N>(b, core::array::from_fn(|i| &x[i][k]));
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512bw",
                target_feature = "avx2"
            )))]
            let products = core::array::from_fn::<_, N, _>(|i| dot(b, &x[i][k]));
            for i in 0..N {
                acc[i] += d * x[i][k].d * products[i] as f32;
            }
        }
        for i in 0..N {
            y[i][j] = acc[i];
        }
    }
    true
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
    for i in 0..2 {
        let mut expected = [0.; 5];
        assert!(matvec::<true>(&w, &x[i], &mut expected));
        assert_eq!(out[i].map(f32::to_bits), expected.map(f32::to_bits));
    }
}
