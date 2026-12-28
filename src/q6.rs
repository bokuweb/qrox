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
    target_feature = "avx512vl",
    target_feature = "avx2"
))]
#[inline]
fn dot(w: &[u8; 210], x: &Input) -> i32 {
    use core::arch::x86_64::*;
    // Each 128-weight half stores two 32-byte low planes and one high plane.
    unsafe {
        let mut sum = _mm256_setzero_si256();
        for h in 0..2 {
            let p = w.as_ptr().add(h * 64);
            let a = _mm256_loadu_si256(p.cast());
            let b = _mm256_loadu_si256(p.add(32).cast());
            let hi = _mm256_loadu_si256(w.as_ptr().add(128 + h * 32).cast());
            macro_rules! group {
                ($i:literal,$lo:expr,$high:expr) => {{
                    let j = h * 4 + $i;
                    let q = _mm256_or_si256(
                        _mm256_and_si256($lo, _mm256_set1_epi8(15)),
                        _mm256_and_si256($high, _mm256_set1_epi8(48)),
                    );
                    let y = _mm256_loadu_si256(x.q.as_ptr().add(j * 32).cast());
                    let d = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q, y);
                    let s = _mm256_set_m128i(
                        _mm_set1_epi32(w[193 + j * 2] as i8 as i32),
                        _mm_set1_epi32(w[192 + j * 2] as i8 as i32),
                    );
                    sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(d, s));
                }};
            }
            group!(0, a, _mm256_slli_epi16::<4>(hi));
            group!(1, b, _mm256_slli_epi16::<2>(hi));
            group!(2, _mm256_srli_epi16::<4>(a), hi);
            group!(3, _mm256_srli_epi16::<4>(b), _mm256_srli_epi16::<2>(hi));
        }
        let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(192).cast()));
        let bias = _mm256_madd_epi16(scales, _mm256_loadu_si256(x.sums.as_ptr().cast()));
        let result = _mm256_sub_epi32(sum, _mm256_slli_epi32::<5>(bias));
        core::mem::transmute::<_, [i32; 8]>(result).iter().sum()
    }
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
        target_feature = "avx512vl",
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
