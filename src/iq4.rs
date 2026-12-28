//! IQ4_XS packed GGUF blocks. Each group stores two planes of 16 table indices.
use crate::q6::Input;
const LUT: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
#[inline(always)]
fn scale(b: &[u8; 136], g: usize) -> i32 {
    let high = u16::from_le_bytes([b[2], b[3]]);
    let lo = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
    (lo as i32 | ((high >> (g * 2)) as i32 & 3) << 4) - 32
}
#[inline]
#[allow(dead_code)]
fn scalar(b: &[u8; 136], x: &Input) -> i32 {
    let mut sum = 0;
    for g in 0..8 {
        let mut v = 0;
        for j in 0..16 {
            let a = b[8 + 16 * g + j];
            v += LUT[(a & 15) as usize] as i32 * x.q[32 * g + j] as i32
                + LUT[(a >> 4) as usize] as i32 * x.q[32 * g + j + 16] as i32;
        }
        sum += scale(b, g) * v;
    }
    sum
}
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn dot(b: &[u8; 136], x: &Input) -> i32 {
    use core::arch::aarch64::*;
    unsafe {
        let lut = vld1q_s8(LUT.as_ptr());
        let mut sum = vdupq_n_s32(0);
        macro_rules! group {
            ($g:expr) => {{
                let a = vld1q_u8(b.as_ptr().add(8 + 16 * $g));
                let p = x.q.as_ptr().add(32 * $g);
                let lo = vqtbl1q_s8(lut, vandq_u8(a, vdupq_n_u8(15)));
                let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(a));
                let v = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(p));
                let v = vdotq_s32(v, hi, vld1q_s8(p.add(16)));
                sum = vmlaq_n_s32(sum, v, scale(b, $g));
            }};
        }
        group!(0);
        group!(1);
        group!(2);
        group!(3);
        group!(4);
        group!(5);
        group!(6);
        group!(7);
        vaddvq_s32(sum)
    }
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
#[inline(always)]
fn dot(b: &[u8; 136], x: &Input) -> i32 {
    use core::arch::x86_64::*;
    unsafe {
        // VNNI multiplies unsigned bytes by signed bytes. Remove the LUT offset
        // in i32 lanes, before applying the signed per-group scales.
        let bias = _mm512_set1_epi8(-128);
        let lut = _mm512_xor_si512(
            _mm512_broadcast_i32x4(_mm_loadu_si128(LUT.as_ptr().cast())),
            bias,
        );
        let mut sum = _mm512_setzero_si512();
        for i in [0, 4] {
            let packed = _mm512_loadu_si512(b.as_ptr().add(8 + i * 16).cast());
            let decode = |v| _mm512_shuffle_epi8(lut, _mm512_and_si512(v, _mm512_set1_epi8(15)));
            let lo = decode(packed);
            let hi = decode(_mm512_srli_epi16::<4>(packed));
            for j in [0, 2] {
                let idx = _mm512_add_epi64(
                    _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11),
                    _mm512_set1_epi64((2 * j) as i64),
                );
                let w = _mm512_permutex2var_epi64(lo, idx, hi);
                let a = _mm512_loadu_si512(x.q.as_ptr().add(32 * (i + j)).cast());
                let prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, a);
                let correction = _mm512_dpbusd_epi32(_mm512_setzero_si512(), bias, a);
                let s = _mm512_mask_blend_epi32(
                    0xff00,
                    _mm512_set1_epi32(scale(b, i + j)),
                    _mm512_set1_epi32(scale(b, i + j + 1)),
                );
                sum = _mm512_add_epi32(
                    sum,
                    _mm512_mullo_epi32(_mm512_sub_epi32(prod, correction), s),
                );
            }
        }
        _mm512_reduce_add_epi32(sum)
    }
}
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw"
    )
)))]
use scalar as dot;
#[test]
fn signed_extremes() {
    let mut seed = 1u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for i in 0..512 {
        let mut b = core::array::from_fn(|_| byte());
        if i < 256 {
            b[2..8].fill(i as u8);
        }
        let x = Input::new(
            1.,
            core::array::from_fn(|_| match i % 4 {
                0 => -128,
                1 => 127,
                _ => byte() as i8,
            }),
        );
        assert_eq!(dot(&b, &x), scalar(&b, &x));
    }
    assert!(!matvec(&[0; 135], &[Input::new(0., [0; 256])], &mut [0.]));
}

pub fn matvec(w: &[u8], x: &[Input], y: &mut [f32]) -> bool {
    if x.is_empty()
        || x.len()
            .checked_mul(136)
            .and_then(|n| n.checked_mul(y.len()))
            != Some(w.len())
    {
        return false;
    }
    for (row, out) in w.chunks_exact(x.len() * 136).zip(y) {
        let mut acc = 0.;
        for (b, a) in row.as_chunks::<136>().0.iter().zip(x) {
            acc += crate::q45::half([b[0], b[1]]) * a.d * dot(b, a) as f32;
        }
        *out = acc;
    }
    true
}

/// Decode one IQ4_NL block for the n-gram embedding table.
pub fn decode_nl(w: &[u8; 18]) -> [f32; 32] {
    let d = crate::q8::half([w[0], w[1]]);
    core::array::from_fn(|i| {
        let idx = (w[2 + i % 16] >> (4 * (i / 16))) & 15;
        d * LUT[idx as usize] as f32
    })
}

#[test]
fn nonlinear_embedding_planes() {
    let mut w = [0xf0; 18];
    w[..2].copy_from_slice(&0x3800u16.to_le_bytes());
    let x = decode_nl(&w);
    assert_eq!(x[..16], [-63.5; 16]);
    assert_eq!(x[16..], [56.5; 16]);
}

/// Two sequences sharing one Expert. Decode the same weight block for both.
pub fn matvec_pair<const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]; 2],
    y: &mut [[f32; R]; 2],
) -> bool {
    if K == 0 || K.checked_mul(136).and_then(|v| v.checked_mul(R)) != Some(w.len()) {
        return false;
    }
    for (j, row) in w.chunks_exact(K * 136).enumerate() {
        let mut acc = [0.; 2];
        for (k, b) in row.as_chunks::<136>().0.iter().enumerate() {
            let d = crate::q45::half([b[0], b[1]]);
            for i in 0..2 {
                let a = &x[i][k];
                acc[i] += d * a.d * dot(b, a) as f32;
            }
        }
        y[0][j] = acc[0];
        y[1][j] = acc[1];
    }
    true
}
