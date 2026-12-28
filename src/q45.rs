//! Q4_K / Q5_K raw GGUF rows. Each pair of 32-value groups shares a low plane.
use crate::{q6::Input, q8::half};

#[inline(always)]
fn factors(w: &[u8]) -> ([i32; 8], [i32; 8]) {
    let mut scales = [0; 8];
    let mut mins = [0; 8];
    for j in 0..4 {
        let a = w[4 + j] as i32;
        let b = w[8 + j] as i32;
        let c = w[12 + j] as i32;
        scales[j] = a & 63;
        mins[j] = b & 63;
        scales[j + 4] = (c & 15) | ((a >> 6) << 4);
        mins[j + 4] = (c >> 4) | ((b >> 6) << 4);
    }
    (scales, mins)
}

#[inline]
#[allow(dead_code)]
fn scalar<const N: usize>(w: &[u8; N], x: &Input, s: &[i32; 8]) -> i32 {
    let mut sum = 0;
    for i in 0..256 {
        let mut q = (w[N - 128 + i / 64 * 32 + i % 32] >> (i / 32 % 2 * 4)) & 15;
        if N == 176 {
            q |= ((w[16 + i % 32] >> (i / 32)) & 1) << 4;
        }
        sum += q as i32 * x.q[i] as i32 * s[i / 32];
    }
    sum
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn dot<const N: usize>(w: &[u8; N], x: &Input, s: &[i32; 8]) -> i32 {
    use core::arch::aarch64::*;
    // Each load covers one 16-byte half of a 32-value group.
    unsafe {
        let mut acc = vdupq_n_s32(0);
        for j in 0..8 {
            let mut d = vdupq_n_s32(0);
            for k in [0, 16] {
                let p = vld1q_u8(w.as_ptr().add(N - 128 + j / 2 * 32 + k));
                let mut v = if j % 2 == 0 {
                    vandq_u8(p, vdupq_n_u8(15))
                } else {
                    vshrq_n_u8::<4>(p)
                };
                if N == 176 {
                    let bits = vld1q_u8(w.as_ptr().add(16 + k));
                    v = vorrq_u8(
                        v,
                        vandq_u8(vtstq_u8(bits, vdupq_n_u8(1 << j)), vdupq_n_u8(16)),
                    );
                }
                let y = vld1q_s8(x.q.as_ptr().add(j * 32 + k));
                core::arch::asm!("sdot {d:v}.4s, {v:v}.16b, {y:v}.16b",d=inout(vreg)d,v=in(vreg)v,y=in(vreg)y,options(pure,nomem,nostack));
            }
            acc = vmlaq_n_s32(acc, d, s[j]);
        }
        vaddvq_s32(acc)
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn dot<const N: usize>(w: &[u8; N], x: &Input, s: &[i32; 8]) -> i32 {
    use core::arch::x86_64::*;
    // Duplicate a low plane into two halves, then select its low and high nibbles.
    unsafe {
        let mut acc = _mm512_setzero_si512();
        let shift = _mm512_set_epi32(4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0);
        for j in 0..4 {
            let p =
                _mm512_broadcast_i64x4(_mm256_loadu_si256(w.as_ptr().add(N - 128 + j * 32).cast()));
            let mut q = _mm512_and_si512(_mm512_srlv_epi32(p, shift), _mm512_set1_epi8(15));
            if N == 176 {
                let hi = _mm512_broadcast_i64x4(_mm256_loadu_si256(w.as_ptr().add(16).cast()));
                let bits = _mm512_mask_blend_epi8(
                    0xffffffff00000000,
                    _mm512_set1_epi8(1 << (2 * j)),
                    _mm512_set1_epi8(2 << (2 * j)),
                );
                q = _mm512_mask_add_epi8(
                    q,
                    _mm512_test_epi8_mask(hi, bits),
                    q,
                    _mm512_set1_epi8(16),
                );
            }
            let y = _mm512_loadu_si512(x.q.as_ptr().add(64 * j).cast());
            let d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, y);
            let scale = _mm512_mask_blend_epi32(
                0xff00,
                _mm512_set1_epi32(s[2 * j]),
                _mm512_set1_epi32(s[2 * j + 1]),
            );
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(d, scale));
        }
        _mm512_reduce_add_epi32(acc)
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
use scalar as dot;

pub fn matvec<const N: usize>(w: &[u8], x: &[Input], y: &mut [f32]) -> bool {
    if !matches!(N, 144 | 176)
        || x.is_empty()
        || x.len().checked_mul(N).and_then(|n| n.checked_mul(y.len())) != Some(w.len())
    {
        return false;
    }
    for (row, out) in w.chunks_exact(x.len() * N).zip(y) {
        let mut acc = 0.;
        for (b, a) in row.as_chunks::<N>().0.iter().zip(x) {
            let (s, m) = factors(b);
            let mut bias = 0;
            for j in 0..8 {
                bias += m[j] * (a.sums[j * 2] as i32 + a.sums[j * 2 + 1] as i32);
            }
            let d = half([b[0], b[1]]) * a.d;
            let dm = half([b[2], b[3]]) * a.d;
            acc += d * dot(b, a, &s) as f32 - dm * bias as f32;
        }
        *out = acc;
    }
    true
}
#[test]
fn planes() {
    fn check<const N: usize>() {
        let mut seed = 1u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for _ in 0..128 {
            let w: [u8; N] = core::array::from_fn(|_| byte());
            let x = Input::new(1., core::array::from_fn(|_| byte() as i8));
            let (s, _) = factors(&w);
            assert_eq!(dot(&w, &x, &s), scalar(&w, &x, &s));
        }
    }
    check::<144>();
    check::<176>();
}
