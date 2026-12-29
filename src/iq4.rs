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
    neon_shared(b, [x])[0]
}
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn neon_shared<const C: usize>(b: &[u8; 136], x: [&Input; C]) -> [i32; C] {
    use core::arch::aarch64::*;
    unsafe {
        let lut = vld1q_s8(LUT.as_ptr());
        let mut sum = [vdupq_n_s32(0); C];
        macro_rules! group {
            ($g:expr) => {{
                let a = vld1q_u8(b.as_ptr().add(8 + 16 * $g));

                let lo = vqtbl1q_s8(lut, vandq_u8(a, vdupq_n_u8(15)));
                let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(a));
                for c in 0..C {
                    let p = x[c].q.as_ptr().add(32 * $g);
                    let v = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(p));
                    let v = vdotq_s32(v, hi, vld1q_s8(p.add(16)));
                    sum[c] = vmlaq_n_s32(sum[c], v, scale(b, $g));
                }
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
        sum.map(|v| vaddvq_s32(v))
    }
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
#[inline(always)]
fn dot(b: &[u8; 136], x: &Input) -> i32 {
    vnni::<true>(b, x)
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
#[inline(always)]
fn vnni<const VECTOR: bool>(b: &[u8; 136], x: &Input) -> i32 {
    vnni_shared::<VECTOR, 1>(b, [x])[0]
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
#[inline(always)]
fn vnni_scales(b: &[u8; 136]) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    unsafe {
        // Extract all eight signed six-bit scales from the two bit planes.
        let low = _mm256_set1_epi32(i32::from_le_bytes(b[4..8].try_into().unwrap()));
        let high = _mm256_set1_epi32(u16::from_le_bytes([b[2], b[3]]) as i32);
        let lo = _mm256_srlv_epi32(low, _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
        let hi = _mm256_srlv_epi32(high, _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14));
        let scales = _mm256_sub_epi32(
            _mm256_or_si256(
                _mm256_and_si256(lo, _mm256_set1_epi32(15)),
                _mm256_and_si256(_mm256_slli_epi32::<4>(hi), _mm256_set1_epi32(48)),
            ),
            _mm256_set1_epi32(32),
        );
        scales
    }
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
#[inline(always)]
fn vnni_shared<const VECTOR: bool, const N: usize>(b: &[u8; 136], xs: [&Input; N]) -> [i32; N] {
    use core::arch::x86_64::*;
    unsafe {
        // VNNI multiplies unsigned bytes by signed bytes. Correct the LUT offset
        // with Q8_K sums once per block or per lane in the reference path.
        let bias = _mm512_set1_epi8(-128);
        let lut = _mm512_xor_si512(
            _mm512_broadcast_i32x4(_mm_loadu_si128(LUT.as_ptr().cast())),
            bias,
        );
        let scales = vnni_scales(b);
        let mut sums = [_mm512_setzero_si512(); N];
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
                let scale_vec = if VECTOR {
                    let indices = _mm512_mask_blend_epi32(
                        0xff00,
                        _mm512_set1_epi32((i + j) as i32),
                        _mm512_set1_epi32((i + j + 1) as i32),
                    );
                    _mm512_permutexvar_epi32(indices, _mm512_castsi256_si512(scales))
                } else {
                    _mm512_mask_blend_epi32(
                        0xff00,
                        _mm512_set1_epi32(scale(b, i + j)),
                        _mm512_set1_epi32(scale(b, i + j + 1)),
                    )
                };
                for n in 0..N {
                    let a = _mm512_loadu_si512(xs[n].q.as_ptr().add(32 * (i + j)).cast());
                    let mut prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, a);
                    if !VECTOR {
                        let correction = _mm512_dpbusd_epi32(_mm512_setzero_si512(), bias, a);
                        prod = _mm512_sub_epi32(prod, correction);
                    }
                    sums[n] = _mm512_add_epi32(sums[n], _mm512_mullo_epi32(prod, scale_vec));
                }
            }
        }
        core::array::from_fn(|n| {
            let sum = sums[n];
            let x = xs[n];
            if VECTOR {
                // Two precomputed signed 16-byte sums per group remove the LUT bias.
                let totals = _mm256_madd_epi16(
                    _mm256_loadu_si256(x.sums.as_ptr().cast()),
                    _mm256_set1_epi16(1),
                );
                let fix = _mm256_slli_epi32::<7>(_mm256_mullo_epi32(totals, scales));
                let v = _mm256_add_epi32(
                    _mm512_castsi512_si256(sum),
                    _mm512_extracti64x4_epi64::<1>(sum),
                );
                core::mem::transmute::<_, [i32; 8]>(_mm256_sub_epi32(v, fix))
                    .iter()
                    .sum()
            } else {
                _mm512_reduce_add_epi32(sum)
            }
        })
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
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512bw"
        ))]
        assert_eq!(vnni::<false>(&b, &x), scalar(&b, &x));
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

/// Decode each IQ4_XS block once for all columns on AVX-512 VNNI and Arm DotProd.
pub fn matvec_shared<const K: usize, const R: usize, const N: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: &mut [[f32; R]; N],
) -> bool {
    if !(2..=8).contains(&N)
        || K == 0
        || K.checked_mul(136).and_then(|v| v.checked_mul(R)) != Some(w.len())
    {
        return false;
    }
    for (j, row) in w.chunks_exact(K * 136).enumerate() {
        let mut acc = [0.; N];
        for (k, b) in row.as_chunks::<136>().0.iter().enumerate() {
            let d = crate::q45::half([b[0], b[1]]);
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512bw"
            ))]
            let dots = vnni_shared::<true, N>(b, core::array::from_fn(|i| &x[i][k]));
            #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
            let dots = neon_shared::<N>(b, core::array::from_fn(|i| &x[i][k]));
            #[cfg(not(any(
                all(target_arch = "aarch64", target_feature = "dotprod"),
                all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512bw"
                )
            )))]
            let dots: [i32; N] = core::array::from_fn(|i| dot(b, &x[i][k]));
            for i in 0..N {
                acc[i] += d * x[i][k].d * dots[i] as f32;
            }
        }
        for i in 0..N {
            y[i][j] = acc[i];
        }
    }
    true
}

/// Two sequences sharing one Expert.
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

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
#[test]
#[ignore]
fn profile_iq4() {
    extern crate std;
    use std::{hint::black_box, time::Instant, vec::Vec};
    let mut seed = 13u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    fn run<const V: bool>(w: &[[u8; 136]], x: &[Input], out: &mut [f32]) {
        for (dst, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
            let mut y = 0.;
            for (b, a) in row.iter().zip(x) {
                y += crate::q45::half([b[0], b[1]]) * a.d * vnni::<V>(b, a) as f32;
            }
            *dst = y;
        }
    }
    for (k, rows) in [(8, 512), (2, 2048), (8, 512 * 128)] {
        let w = (0..k * rows)
            .map(|_| {
                let mut b = core::array::from_fn(|_| byte());
                b[1] = 0x20;
                b
            })
            .collect::<Vec<_>>();
        let x = (0..k)
            .map(|_| Input::new(0.02, core::array::from_fn(|_| byte() as i8)))
            .collect::<Vec<_>>();
        let mut reference = std::vec![0.;rows];
        run::<false>(&w, &x, &mut reference);
        let mut out = std::vec![0.;rows];
        let mut samples = [Vec::new(), Vec::new()];
        for round in 0..22 {
            for m in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                if m == 0 {
                    run::<false>(black_box(&w), &x, &mut out)
                } else {
                    run::<true>(black_box(&w), &x, &mut out)
                }
                let ns = start.elapsed().as_nanos();
                if round > 0 {
                    samples[m].push(ns)
                }
                assert!(out
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        let med = samples.map(|mut s| {
            s.sort_unstable();
            s[10]
        });
        std::println!(
            "iq4 k={k} rows={rows} baseline_ns={} vector_ns={}",
            med[0],
            med[1]
        );
    }
}

pub const HAS_PLANES: bool = cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
));

/// Arrange Q8_K activations in IQ4_XS nibble order once per projection.
/// The weights stay in GGUF order. Each 128-value half uses two VNNI dots
/// with the same four scales and one precomputed unsigned-LUT correction.
pub fn matvec_planes<const K: usize, const N: usize>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    matvec_planes_reduce::<K, N, false>(w, x, y)
}

pub fn matvec_planes_reduce<const K: usize, const N: usize, const FOLD: bool>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    matvec_layout::<K, N, FOLD, false>(w, x, y)
}

/// Pack activations and their float factors in block-major order for shared rows.
pub fn matvec_layout<const K: usize, const N: usize, const FOLD: bool, const PACK: bool>(
    w: &[u8],
    x: &[[Input; K]; N],
    y: [&mut [f32]; N],
) -> bool {
    if !(1..=8).contains(&N)
        || !matches!(K, 2 | 8)
        || y.iter().any(|row| row.len() != y[0].len())
        || y[0].len().checked_mul(K * 136) != Some(w.len())
    {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw"
    ))]
    unsafe {
        use core::arch::x86_64::*;
        let zero = _mm512_setzero_si512();
        let bias = _mm512_set1_epi8(-128);
        let lut = _mm512_xor_si512(
            _mm512_broadcast_i32x4(_mm_loadu_si128(LUT.as_ptr().cast())),
            bias,
        );
        let pack = |a: &Input, off: usize| {
            let p = a.q.as_ptr().add(off);
            let l = _mm512_loadu_si512(p.cast());
            let r = _mm512_loadu_si512(p.add(64).cast());
            let lo = _mm512_shuffle_i32x4::<0x88>(l, r);
            let hi = _mm512_shuffle_i32x4::<0xdd>(l, r);
            let fix = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, bias, lo), bias, hi);
            (lo, hi, _mm512_sub_epi32(zero, fix))
        };
        let original = (!PACK).then(|| {
            x.each_ref()
                .map(|row| row.each_ref().map(|a| [0, 128].map(|off| pack(a, off))))
        });
        let packed = PACK.then(|| {
            core::array::from_fn::<_, K, _>(|k| {
                [0, 128].map(|off| x.each_ref().map(|row| pack(&row[k], off)))
            })
        });
        let factors = core::array::from_fn::<_, K, _>(|k| x.each_ref().map(|row| row[k].d));
        let partials = |k: usize, b: &[u8; 136]| {
            let scales = vnni_scales(b);
            let mut sums = [zero; N];
            for half in 0..2 {
                let p = _mm512_loadu_si512(b.as_ptr().add(8 + half * 64).cast());
                let decode =
                    |v| _mm512_shuffle_epi8(lut, _mm512_and_si512(v, _mm512_set1_epi8(15)));
                let lo = decode(p);
                let hi = decode(_mm512_srli_epi16::<4>(p));
                let indices = _mm512_add_epi32(
                    _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
                    _mm512_set1_epi32((4 * half) as i32),
                );
                let s = _mm512_permutexvar_epi32(indices, _mm512_castsi256_si512(scales));
                for i in 0..N {
                    let (a, c, fix) = if PACK {
                        packed.as_ref().unwrap()[k][half][i]
                    } else {
                        original.as_ref().unwrap()[i][k][half]
                    };
                    let v = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(fix, lo, a), hi, c);
                    sums[i] = _mm512_add_epi32(sums[i], _mm512_mullo_epi32(v, s));
                }
            }
            sums
        };
        for (j, row) in w.chunks_exact(K * 136).enumerate() {
            let mut acc = [0f32; N];
            // Singleton experts have no other columns to fold. Reduce four
            // independent blocks together, keeping the float additions in order.
            #[cfg(target_feature = "avx2")]
            if FOLD && N == 1 && K == 8 {
                let blocks = row.as_chunks::<136>().0;
                for base in [0usize, 4] {
                    let parts = core::array::from_fn::<_, 4, _>(|i| {
                        partials(base + i, &blocks[base + i])[0]
                    });
                    let dots = crate::q45::fold_columns(parts);
                    for i in 0..4 {
                        let k = base + i;
                        let b = &blocks[k];
                        let d = crate::q45::half([b[0], b[1]]);
                        acc[0] += d * x[0][k].d * dots[i] as f32;
                    }
                }
                y[0][j] = acc[0];
                continue;
            }
            for (k, b) in row.as_chunks::<136>().0.iter().enumerate() {
                let sums = partials(k, b);
                let reduce = || sums.map(|v| _mm512_reduce_add_epi32(v));
                #[cfg(target_feature = "avx2")]
                let v = if FOLD {
                    crate::q45::fold_columns(sums)
                } else {
                    reduce()
                };
                #[cfg(not(target_feature = "avx2"))]
                let v = reduce();
                let d = crate::q45::half([b[0], b[1]]);
                for i in 0..N {
                    let factor = if PACK { factors[k][i] } else { x[i][k].d };
                    acc[i] += d * factor * v[i] as f32;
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
        target_feature = "avx512bw"
    )))]
    {
        x.iter().zip(y).all(|(a, b)| matvec(w, a, b))
    }
}

#[test]
fn folded_planes_preserve_scores() {
    fn check<const N: usize, const K: usize>() {
        let mut w = [0u8; 136 * 8 * 7];
        for (i, b) in w.chunks_exact_mut(136).enumerate() {
            for (j, t) in b.iter_mut().enumerate() {
                *t = (i * 37 + j * 13 + j * i) as u8;
            }
            b[1] = 0x34 + (i % 8) as u8;
        }
        let w = &w[..136 * K * 7];
        let x: [[Input; K]; N] = core::array::from_fn(|i| {
            core::array::from_fn(|k| {
                Input::new(
                    (k + 1 + i * 9) as f32 / 13.,
                    core::array::from_fn(|j| match k % 4 {
                        0 => -128,
                        1 => 127,
                        _ => (j * 43 + i * 17 + k * 29) as i8,
                    }),
                )
            })
        });
        let mut got = [[0.; 7]; N];
        assert!(matvec_planes_reduce::<K, N, true>(
            w,
            &x,
            got.each_mut().map(|r| r.as_mut_slice())
        ));
        let mut packed = [[0.; 7]; N];
        assert!(matvec_layout::<K, N, true, true>(
            w,
            &x,
            packed.each_mut().map(|r| r.as_mut_slice())
        ));
        assert_eq!(
            got.map(|r| r.map(f32::to_bits)),
            packed.map(|r| r.map(f32::to_bits))
        );
        assert!(!matvec_planes_reduce::<K, N, true>(
            &w[1..],
            &x,
            got.each_mut().map(|r| r.as_mut_slice())
        ));
        for (i, row) in x.iter().enumerate() {
            let mut reference = [0.; 7];
            assert!(matvec(w, row, &mut reference));
            assert_eq!(reference.map(f32::to_bits), got[i].map(f32::to_bits));
        }
    }
    check::<1, 8>();
    check::<1, 2>();
    check::<2, 8>();
    check::<2, 2>();
    check::<3, 8>();
    check::<3, 2>();
    check::<4, 8>();
    check::<4, 2>();
    check::<5, 8>();
    check::<5, 2>();
    check::<6, 8>();
    check::<6, 2>();
    check::<7, 8>();
    check::<7, 2>();
    check::<8, 8>();
    check::<8, 2>();
}

/// Process up to 16 positions per row without horizontal reductions. Each input
/// panel is transposed once, then reused across all output rows.
pub fn matvec_lanes16<const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    matvec_panels::<K, R, 1, 1>(w, x, y)
}

/// Decode each IQ4_XS group once for two full panels.
pub fn matvec_lanes32<const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    matvec_panels::<K, R, 2, 32>(w, x, y)
}

fn matvec_panels<const K: usize, const R: usize, const P: usize, const TILE: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    if !(match P {
        1 => (1..=16).contains(&x.len()),
        2 => x.len() == 32,
        _ => false,
    }) || x.len() != y.len()
        || !crate::q6::HAS_LANES16
        || !matches!(K, 2 | 8)
        || R.checked_mul(K * 136) != Some(w.len())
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
            bias: [__m512i; 8],
            d: __m512,
        }
        // Loads span initialized arrays or 16 bytes of a checked IQ4_XS block.
        unsafe {
            let zero = _mm512_setzero_si512();
            let lut = _mm_loadu_si128(LUT.map(|v| (v as u8) ^ 128).as_ptr().cast());
            // Unused lanes mirror the first input and are never stored.
            let panels: [[Panel; P]; K] = core::array::from_fn(|k| {
                core::array::from_fn(|lane| {
                    let x: [&[Input; K]; 16] =
                        core::array::from_fn(|i| x.get(16 * lane + i).unwrap_or(&x[0]));
                    let q = core::array::from_fn(|j| {
                        let bytes: [[i8; 4]; 16] =
                            core::array::from_fn(|i| x[i][k].q.as_chunks::<4>().0[j]);
                        _mm512_loadu_si512(bytes.as_ptr().cast())
                    });
                    // Unsigned VNNI weights are shifted by 128.
                    let bias = core::array::from_fn(|g| {
                        let mut fix = zero;
                        for t in 0..8 {
                            fix = _mm512_dpbusd_epi32(fix, _mm512_set1_epi8(-128), q[g * 8 + t]);
                        }
                        _mm512_sub_epi32(zero, fix)
                    });
                    let d = _mm512_loadu_ps(x.map(|a| a[k].d).as_ptr());
                    Panel { q, bias, d }
                })
            });
            // Keep one block of both input panels hot across adjacent rows.
            // Each output still accumulates blocks in their original order.
            for (tile, rows) in w.chunks(TILE * K * 136).enumerate() {
                let mut sums = [[_mm512_setzero_ps(); P]; TILE];
                for (k, ps) in panels.iter().enumerate() {
                    for (row, acc) in rows.chunks_exact(K * 136).zip(&mut sums) {
                        let b = &row.as_chunks::<136>().0[k];
                        let mut sum = [zero; P];
                        for g in 0..8 {
                            let indices = _mm_loadu_si128(b.as_ptr().add(8 + 16 * g).cast());
                            let decode = |v| -> [i32; 4] {
                                core::mem::transmute(_mm_shuffle_epi8(
                                    lut,
                                    _mm_and_si128(v, _mm_set1_epi8(15)),
                                ))
                            };
                            let lo = decode(indices);
                            let hi = decode(_mm_srli_epi16::<4>(indices));
                            let mut a = ps.each_ref().map(|p| p.bias[g]);
                            let mut c = [zero; P];
                            for t in 0..4 {
                                let l = _mm512_set1_epi32(lo[t]);
                                let h = _mm512_set1_epi32(hi[t]);
                                for i in 0..P {
                                    a[i] = _mm512_dpbusd_epi32(a[i], l, ps[i].q[g * 8 + t]);
                                    c[i] = _mm512_dpbusd_epi32(c[i], h, ps[i].q[g * 8 + 4 + t]);
                                }
                            }
                            let scale = _mm512_set1_epi32(scale(b, g));
                            for i in 0..P {
                                sum[i] = _mm512_add_epi32(
                                    sum[i],
                                    _mm512_mullo_epi32(_mm512_add_epi32(a[i], c[i]), scale),
                                );
                            }
                        }
                        let d = _mm512_set1_ps(crate::q45::half([b[0], b[1]]));
                        for i in 0..P {
                            acc[i] = _mm512_add_ps(
                                acc[i],
                                _mm512_mul_ps(
                                    _mm512_mul_ps(d, ps[i].d),
                                    _mm512_cvtepi32_ps(sum[i]),
                                ),
                            );
                        }
                    }
                }
                for (i, acc) in sums.into_iter().take(rows.len() / (K * 136)).enumerate() {
                    let r = tile * TILE + i;
                    for (chunk, v) in y.chunks_mut(16).zip(acc) {
                        let values: [f32; 16] = core::mem::transmute(v);
                        for (dst, v) in chunk.iter_mut().zip(values) {
                            dst[r] = v;
                        }
                    }
                }
            }
        }
    }
    let _ = (x, y);
    true
}

#[test]
fn lanes16_matches_individual_rows() {
    fn check<const K: usize>() {
        let mut weights = [0u8; 136 * 8 * 7];
        let w = &mut weights[..136 * K * 7];
        for (i, b) in w.chunks_exact_mut(136).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (j * 23 + i * 109 + i * j) as u8;
            }
            b[1] = 0x34 + (i % 8) as u8;
        }
        let x: [[Input; K]; 32] = core::array::from_fn(|i| {
            core::array::from_fn(|k| {
                Input::new(
                    (k + i * 9 + 1) as f32 / 13.,
                    core::array::from_fn(|j| match i {
                        0 => -128,
                        1 => 127,
                        _ => (j * 43 + i * 17 + k * 29) as i8,
                    }),
                )
            })
        });
        let mut pair = [[f32::NAN; 7]; 32];
        assert!(!matvec_lanes32(w, &x[..31], &mut pair[..31]));
        assert!(!matvec_lanes32(w, &x, &mut pair[..31]));
        assert!(!matvec_lanes32(&w[1..], &x, &mut pair));
        assert!(pair.as_flattened().iter().all(|v| v.is_nan()));
        assert_eq!(matvec_lanes32(w, &x, &mut pair), crate::q6::HAS_LANES16);
        if crate::q6::HAS_LANES16 {
            for (a, b) in x.iter().zip(pair) {
                let mut expected = [0.; 7];
                assert!(matvec(w, a, &mut expected));
                assert_eq!(expected.map(f32::to_bits), b.map(f32::to_bits));
            }
        }
        let x = *x.first_chunk::<16>().unwrap();
        let mut out = [[f32::NAN; 7]; 16];
        assert!(!matvec_lanes16(&w[1..], &x, &mut out));
        assert!(!matvec_lanes16(w, &x[..0], &mut out[..0]));
        assert!(!matvec_lanes16(w, &x[..10], &mut out[..9]));
        assert!(!matvec_lanes16(w, &x[..9], &mut out[..10]));
        assert!(out.as_flattened().iter().all(|v| v.is_nan()));
        assert_eq!(matvec_lanes16(w, &x, &mut out), crate::q6::HAS_LANES16);
        if crate::q6::HAS_LANES16 {
            for (a, b) in x.iter().zip(out) {
                let mut expected = [0.; 7];
                assert!(matvec(w, a, &mut expected));
                assert_eq!(expected.map(f32::to_bits), b.map(f32::to_bits));
            }
        }
    }
    check::<2>();
    check::<8>();
}
