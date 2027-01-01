//! Q4_K / Q5_K raw GGUF rows. Each pair of 32-value groups shares a low plane.
use crate::q6::Input;

#[inline(always)]
fn factors(w: &[u8]) -> ([u8; 8], [u8; 8]) {
    // The upper two bits of each first-half byte belong to the second half.
    let a = u32::from_le_bytes([w[4], w[5], w[6], w[7]]);
    let b = u32::from_le_bytes([w[8], w[9], w[10], w[11]]);
    let c = u32::from_le_bytes([w[12], w[13], w[14], w[15]]);
    let pack = |lo: u32, hi: u32| {
        ((lo & 0x3f3f3f3f) as u64 | ((((lo >> 2) & 0x30303030) | (hi & 0x0f0f0f0f)) as u64) << 32)
            .to_le_bytes()
    };
    (pack(a, c), pack(b, c >> 4))
}

#[inline(always)]
fn correction(x: &Input, m: &[u8; 8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let p = x.sums.as_ptr();
        let sums = vpaddq_s16(vld1q_s16(p), vld1q_s16(p.add(8)));
        let mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(m.as_ptr())));
        let low = vmull_s16(vget_low_s16(sums), vget_low_s16(mins));
        vaddvq_s32(vmlal_high_s16(low, sums, mins))
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let mins = _mm_loadl_epi64(m.as_ptr().cast());
        let dup = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mins, mins));
        let v = _mm256_madd_epi16(_mm256_loadu_si256(x.sums.as_ptr().cast()), dup);
        core::mem::transmute::<_, [i32; 8]>(v).iter().sum()
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    (0..8)
        .map(|j| m[j] as i32 * (x.sums[2 * j] as i32 + x.sums[2 * j + 1] as i32))
        .sum()
}

#[inline(always)]
pub(crate) fn half(b: [u8; 2]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let v;
        core::arch::asm!("fcvt {v:s}, {h:h}",v=out(vreg) v,h=in(vreg) u16::from_le_bytes(b),options(pure,nomem,nostack));
        v
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_cvtph_ps(
            _mm_cvtsi32_si128(u16::from_le_bytes(b) as i32),
        ))
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "f16c")
    )))]
    crate::q8::half(b)
}

#[inline]
#[allow(dead_code)]
fn scalar<const N: usize>(w: &[u8; N], x: &Input, s: &[u8; 8]) -> i32 {
    let mut sum = 0;
    for i in 0..256 {
        let mut q = (w[N - 128 + i / 64 * 32 + i % 32] >> (i / 32 % 2 * 4)) & 15;
        if N == 176 {
            q |= ((w[16 + i % 32] >> (i / 32)) & 1) << 4;
        }
        sum += q as i32 * x.q[i] as i32 * s[i / 32] as i32;
    }
    sum
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn dot<const N: usize>(w: &[u8; N], x: &Input, s: &[u8; 8]) -> i32 {
    shared_dot(w, [x], s)[0]
}
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn shared_dot<const N: usize, const C: usize>(
    w: &[u8; N],
    x: [&Input; C],
    s: &[u8; 8],
) -> [i32; C] {
    use core::arch::aarch64::*;
    // Each load covers one 16-byte half of a 32-value group.
    unsafe {
        let mut acc = [vdupq_n_s32(0); C];
        macro_rules! group {
            ($idx:literal) => {{
                let j = $idx;
                let mut dots = [vdupq_n_s32(0); C];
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
                    for c in 0..C {
                        let y = vld1q_s8(x[c].q.as_ptr().add(j * 32 + k));
                        dots[c] = vdotq_s32(dots[c], vreinterpretq_s8_u8(v), y);
                    }
                }
                for c in 0..C {
                    acc[c] = vmlaq_n_s32(acc[c], dots[c], s[j] as i32);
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
        acc.map(|v| vaddvq_s32(v))
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn dot<const N: usize>(w: &[u8; N], x: &Input, s: &[u8; 8]) -> i32 {
    shared_dot::<N, 1, false>(w, [x], s)[0]
}

// Reduce four independent dot products together. Pair the 64-bit halves
// within each 128-bit lane, then interleave the remaining adjacent words.
// Every lane now contains four partial sums in activation order.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
pub(crate) fn fold_columns<const C: usize>(acc: [core::arch::x86_64::__m512i; C]) -> [i32; C] {
    use core::arch::x86_64::*;
    unsafe {
        let pairs =
            |a, b| _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
        let quarters = |a| {
            let half =
                _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64::<1>(a));
            _mm_add_epi32(
                _mm256_castsi256_si128(half),
                _mm256_extracti128_si256::<1>(half),
            )
        };
        let mut out = [0; C];
        let mut i = 0;
        while i + 4 <= C {
            let a = pairs(acc[i], acc[i + 1]);
            let b = pairs(acc[i + 2], acc[i + 3]);
            let lo = _mm512_shuffle_ps::<0x88>(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b));
            let hi = _mm512_shuffle_ps::<0xdd>(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b));
            let sums = quarters(_mm512_add_epi32(
                _mm512_castps_si512(lo),
                _mm512_castps_si512(hi),
            ));
            _mm_storeu_si128(out.as_mut_ptr().add(i).cast(), sums);
            i += 4;
        }
        if i + 2 <= C {
            let v = quarters(pairs(acc[i], acc[i + 1]));
            let sums = _mm_add_epi32(v, _mm_shuffle_epi32::<0xb1>(v));
            out[i] = _mm_cvtsi128_si32(sums);
            out[i + 1] = _mm_extract_epi32::<2>(sums);
            i += 2;
        }
        if i < C {
            out[i] = _mm512_reduce_add_epi32(acc[i]);
        }
        out
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn shared_dot<const N: usize, const C: usize, const FOLD: bool>(
    w: &[u8; N],
    x: [&Input; C],
    s: &[u8; 8],
) -> [i32; C] {
    let acc = partials(w, x, s);
    if FOLD {
        fold_columns(acc)
    } else {
        acc.map(|v| unsafe { core::arch::x86_64::_mm512_reduce_add_epi32(v) })
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn partials<const N: usize, const C: usize>(
    w: &[u8; N],
    x: [&Input; C],
    s: &[u8; 8],
) -> [core::arch::x86_64::__m512i; C] {
    use core::arch::x86_64::*;
    // Duplicate a low plane into two halves, then select its low and high nibbles.
    unsafe {
        let mut acc = [_mm512_setzero_si512(); C];
        let shift = _mm512_set_epi32(4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0);
        let scales = _mm_cvtepu8_epi16(_mm_loadl_epi64(s.as_ptr().cast()));
        // Each VNNI lane is bounded by 4 * 31 * 128, so packing into
        // i16 is exact. Each 128-bit lane holds four results per group.
        let indices = _mm512_set_epi16(
            3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2, 0,
            0, 0, 0,
        );
        for pair in 0..2 {
            let group = |j: usize| {
                let p = _mm512_broadcast_i64x4(_mm256_loadu_si256(
                    w.as_ptr().add(N - 128 + j * 32).cast(),
                ));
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
                q
            };
            let lo = group(pair * 2);
            let hi = group(pair * 2 + 1);
            let coeff = _mm512_permutexvar_epi16(
                _mm512_add_epi16(indices, _mm512_set1_epi16((pair * 4) as i16)),
                _mm512_castsi128_si512(scales),
            );
            for c in 0..C {
                let p = x[c].q.as_ptr().add(pair * 128);
                let a =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, _mm512_loadu_si512(p.cast()));
                let b = _mm512_dpbusd_epi32(
                    _mm512_setzero_si512(),
                    hi,
                    _mm512_loadu_si512(p.add(64).cast()),
                );
                acc[c] = _mm512_dpwssd_epi32(acc[c], _mm512_packs_epi32(a, b), coeff);
            }
        }
        acc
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
    matvec_header::<N, false>(w, x, y)
}

// The 16-byte GGUF header is [d, a, b, c] in 32-bit lanes. The low six
// bits of a and b are the first scales and minima. Their high bits and
// the two nibbles of c reconstruct the remaining four of each.
#[inline(always)]
fn simd_factors(w: &[u8]) -> ([u8; 8], [u8; 8]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use core::arch::x86_64::*;
        let header = w.first_chunk::<16>().unwrap();
        // SAFETY: one unaligned 16-byte load and AVX2 integer operations.
        unsafe {
            let h = _mm_loadu_si128(header.as_ptr().cast());
            let ab = _mm_shuffle_epi32::<0xa5>(h);
            let c = _mm_shuffle_epi32::<0xff>(h);
            let upper = _mm_srlv_epi32(ab, _mm_set_epi32(2, 0, 2, 0));
            let lower = _mm_srlv_epi32(c, _mm_set_epi32(4, 0, 0, 0));
            let packed = _mm_or_si128(
                _mm_and_si128(upper, _mm_set1_epi64x(0x303030303f3f3f3f)),
                _mm_and_si128(lower, _mm_set1_epi64x(0x0f0f0f0f00000000)),
            );
            let [scales, mins]: [[u8; 8]; 2] = core::mem::transmute(packed);
            (scales, mins)
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    factors(w)
}

fn matvec_header<const N: usize, const SIMD: bool>(w: &[u8], x: &[Input], y: &mut [f32]) -> bool {
    if !matches!(N, 144 | 176)
        || x.is_empty()
        || x.len().checked_mul(N).and_then(|n| n.checked_mul(y.len())) != Some(w.len())
    {
        return false;
    }
    for (row, out) in w.chunks_exact(x.len() * N).zip(y) {
        let mut acc = 0.;
        for (b, a) in row.as_chunks::<N>().0.iter().zip(x) {
            let (s, m) = if SIMD { simd_factors(b) } else { factors(b) };
            let bias = correction(a, &m);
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
            assert_eq!(simd_factors(&w), factors(&w));
            let (s, _) = factors(&w);
            assert_eq!(dot(&w, &x, &s), scalar(&w, &x, &s));
        }
    }
    check::<144>();
    check::<176>();
}

/// Decode one Q5_K block for token embedding lookup.
pub fn decode_q5(w: &[u8; 176]) -> [f32; 256] {
    let (scales, mins) = factors(w);
    let d = crate::q8::half([w[0], w[1]]);
    let m = crate::q8::half([w[2], w[3]]);
    core::array::from_fn(|i| {
        let g = i / 32;
        let j = i % 32;
        let lo = (w[48 + 32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
        let hi = (w[16 + j] >> g) & 1;
        d * scales[g] as f32 * (lo + 16 * hi) as f32 - m * mins[g] as f32
    })
}

#[test]
fn embedding_high_bits_and_scales() {
    let mut w = [0; 176];
    w[..4].copy_from_slice(&[0, 60, 0, 56]);
    w[4..8].fill(2);
    w[8..12].fill(4);
    w[12..16].fill(0x42);
    w[16] = 0b10000001;
    w[48..].fill(0x21);
    let y = decode_q5(&w);
    assert_eq!((y[0], y[1], y[32], y[224], y[225]), (32., 0., 2., 34., 2.));
}

/// Two sequences sharing one Expert. Decode the same weight block for both.
pub fn matvec_pair<const N: usize, const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]; 2],
    y: &mut [[f32; R]; 2],
) -> bool {
    matvec_group::<N, K, R, 2>(w, x, y)
}

/// Apply one Q4_K or Q5_K matrix to a small fixed group sharing an expert.
pub fn matvec_group<const N: usize, const K: usize, const R: usize, const C: usize>(
    w: &[u8],
    x: &[[Input; K]; C],
    y: &mut [[f32; R]; C],
) -> bool {
    if C == 0
        || !matches!(N, 144 | 176)
        || K == 0
        || K.checked_mul(N).and_then(|v| v.checked_mul(R)) != Some(w.len())
    {
        return false;
    }
    for (j, row) in w.chunks_exact(K * N).enumerate() {
        let mut acc = [0.; C];
        for (k, b) in row.as_chunks::<N>().0.iter().enumerate() {
            let (s, m) = factors(b);
            let d = half([b[0], b[1]]);
            let dm = half([b[2], b[3]]);
            for i in 0..C {
                let a = &x[i][k];
                acc[i] += d * a.d * dot(b, a, &s) as f32 - dm * a.d * correction(a, &m) as f32;
            }
        }
        for i in 0..C {
            y[i][j] = acc[i];
        }
    }
    true
}
/// Share the two decoded weight planes across a complete Expert group.
/// Sum adjacent Q8_K correction terms once per activation, outside the row loop.
pub fn matvec_shared<const N: usize, const K: usize, const R: usize, const C: usize>(
    w: &[u8],
    x: &[[Input; K]; C],
    y: &mut [[f32; R]; C],
) -> bool {
    matvec_reduced::<N, K, R, C, false>(w, x, y)
}

/// Compare grouped integer reductions on AVX-512 with the standard per-input sum.
pub fn matvec_reduced<
    const N: usize,
    const K: usize,
    const R: usize,
    const C: usize,
    const FOLD: bool,
>(
    w: &[u8],
    x: &[[Input; K]; C],
    y: &mut [[f32; R]; C],
) -> bool {
    matvec_bias::<N, K, R, C, FOLD, false>(w, x, y)
}

// Pair consecutive groups in each SIMD lane, with one lane per position.
// Each activation is reused across 512 or 2048 output rows.
fn transpose_sums<const C: usize>(sums: &[[i16; 8]; C]) -> [[i16; 16]; 4] {
    let mut packed = [[0; 16]; 4];
    for (c, row) in sums.iter().enumerate() {
        for j in 0..4 {
            packed[j][2 * c] = row[2 * j];
            packed[j][2 * c + 1] = row[2 * j + 1];
        }
    }
    packed
}

#[inline(always)]
fn column_bias(sums: &[[i16; 16]; 4], m: &[u8; 8]) -> [i32; 8] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let mut acc = _mm256_setzero_si256();
        let mins = _mm_cvtepu8_epi16(_mm_loadl_epi64(m.as_ptr().cast()));
        let lanes = _mm256_broadcastsi128_si256(mins);
        for j in 0..4 {
            let x = _mm256_loadu_si256(sums[j].as_ptr().cast());
            let y = match j {
                0 => _mm256_shuffle_epi32::<0x00>(lanes),
                1 => _mm256_shuffle_epi32::<0x55>(lanes),
                2 => _mm256_shuffle_epi32::<0xaa>(lanes),
                _ => _mm256_shuffle_epi32::<0xff>(lanes),
            };
            #[cfg(all(target_feature = "avx512vl", target_feature = "avx512vnni"))]
            {
                acc = _mm256_dpwssd_epi32(acc, x, y);
            }
            #[cfg(not(all(target_feature = "avx512vl", target_feature = "avx512vnni")))]
            {
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, y));
            }
        }
        core::mem::transmute::<_, [i32; 8]>(acc)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    core::array::from_fn(|c| {
        (0..8)
            .map(|j| sums[j / 2][2 * c + j % 2] as i32 * m[j] as i32)
            .sum()
    })
}

#[test]
fn column_bias_matches_signed_extremes() {
    fn check<const C: usize>() {
        let sums: [[i16; 8]; C] = core::array::from_fn(|c| {
            core::array::from_fn(|j| [-4096, 4064, -17, 0, 371, 1400, -3311, 3][(c + 3 * j) % 8])
        });
        let packed = transpose_sums(&sums);
        for m in [[63; 8], [0; 8], [1, 3, 9, 27, 0, 63, 17, 44]] {
            let out = column_bias(&packed, &m);
            for c in 0..C {
                assert_eq!(out[c], compact_bias(&sums[c], &m));
            }
            assert!(out[C..].iter().all(|&v| v == 0));
        }
    }
    check::<2>();
    check::<3>();
    check::<4>();
    check::<5>();
    check::<6>();
    check::<7>();
    check::<8>();
}

pub fn matvec_bias<
    const N: usize,
    const K: usize,
    const R: usize,
    const C: usize,
    const FOLD: bool,
    const COLUMNS: bool,
>(
    w: &[u8],
    x: &[[Input; K]; C],
    y: &mut [[f32; R]; C],
) -> bool {
    matvec_layout::<N, K, R, C, FOLD, COLUMNS, false>(w, x, y)
}

pub fn matvec_layout<
    const N: usize,
    const K: usize,
    const R: usize,
    const C: usize,
    const FOLD: bool,
    const COLUMNS: bool,
    const PLANES: bool,
>(
    w: &[u8],
    x: &[[Input; K]; C],
    y: &mut [[f32; R]; C],
) -> bool {
    if !matches!(C, 2..=8)
        || !matches!(K, 2 | 8)
        || !matches!(N, 144 | 176)
        || R.checked_mul(K * N) != Some(w.len())
    {
        return false;
    }
    // Store only quantized bytes, grouped by block so a weight block
    // consumes C contiguous, cache-line-aligned activation blocks.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    let mut planes = [const { core::mem::MaybeUninit::<[Plane; C]>::uninit() }; K];
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    if PLANES {
        for (k, block) in planes.iter_mut().enumerate() {
            block.write(core::array::from_fn(|c| Plane::new(&x[c][k])));
        }
    }
    let sums: [[[i16; 8]; C]; K] = core::array::from_fn(|k| {
        core::array::from_fn(|c| {
            core::array::from_fn(|j| x[c][k].sums[2 * j].wrapping_add(x[c][k].sums[2 * j + 1]))
        })
    });
    let packed = if COLUMNS {
        sums.map(|v| transpose_sums(&v))
    } else {
        [[[0; 16]; 4]; K]
    };
    for (j, row) in w.chunks_exact(K * N).enumerate() {
        let mut acc = [0.; C];
        for (k, b) in row.as_chunks::<N>().0.iter().enumerate() {
            let (s, m) = factors(b);
            let d = half([b[0], b[1]]);
            let dm = half([b[2], b[3]]);
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512bw",
                target_feature = "avx2"
            ))]
            let dots = if PLANES {
                // SAFETY: the PLANES branch above initializes all K blocks before the row loop.
                plane_dot::<N, C, FOLD>(b, unsafe { planes[k].assume_init_ref() }, &s)
            } else {
                shared_dot::<N, C, FOLD>(b, core::array::from_fn(|c| &x[c][k]), &s)
            };
            #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
            let dots = shared_dot::<N, C>(b, core::array::from_fn(|c| &x[c][k]), &s);
            #[cfg(not(any(
                all(target_arch = "aarch64", target_feature = "dotprod"),
                all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512bw",
                    target_feature = "avx2"
                )
            )))]
            let dots: [i32; C] = core::array::from_fn(|c| dot(b, &x[c][k], &s));
            let biases = if COLUMNS {
                column_bias(&packed[k], &m)
            } else {
                [0; 8]
            };
            for c in 0..C {
                let bias = if COLUMNS {
                    biases[c]
                } else {
                    compact_bias(&sums[k][c], &m)
                };
                let scale = x[c][k].d;
                acc[c] += d * scale * dots[c] as f32 - dm * scale * bias as f32;
            }
        }
        for c in 0..C {
            y[c][j] = acc[c];
        }
    }
    true
}
// Fold columns from two adjacent blocks together. Keep both GGUF scales
// and bias terms separate until the original ordered floating-point sum.
pub fn matvec_two_blocks<
    const N: usize,
    const K: usize,
    const R: usize,
    const C: usize,
    const M: usize,
>(
    w: &[u8],
    x: &[[Input; K]; C],
    y: &mut [[f32; R]; C],
) -> bool {
    if !matches!(C, 2 | 3 | 5 | 6)
        || M != 2 * C
        || !matches!(K, 2 | 8)
        || !matches!(N, 144 | 176)
        || R.checked_mul(K * N) != Some(w.len())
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
        let sums: [[[i16; 8]; C]; K] = core::array::from_fn(|k| {
            core::array::from_fn(|c| {
                core::array::from_fn(|j| x[c][k].sums[2 * j].wrapping_add(x[c][k].sums[2 * j + 1]))
            })
        });
        for (j, row) in w.chunks_exact(K * N).enumerate() {
            let mut acc = [0.; C];
            for (pair, blocks) in row.as_chunks::<N>().0.as_chunks::<2>().0.iter().enumerate() {
                let factors = blocks.each_ref().map(|b| factors(b));
                let lanes = core::array::from_fn::<_, 2, _>(|b| {
                    partials::<N, C>(
                        &blocks[b],
                        core::array::from_fn(|c| &x[c][2 * pair + b]),
                        &factors[b].0,
                    )
                });
                let dots = fold_columns::<M>(core::array::from_fn(|i| lanes[i / C][i % C]));
                for b in 0..2 {
                    let k = 2 * pair + b;
                    let block = &blocks[b];
                    let d = half([block[0], block[1]]);
                    let dm = half([block[2], block[3]]);
                    for c in 0..C {
                        let bias = compact_bias(&sums[k][c], &factors[b].1);
                        let scale = x[c][k].d;
                        acc[c] += d * scale * dots[b * C + c] as f32 - dm * scale * bias as f32;
                    }
                }
            }
            for c in 0..C {
                y[c][j] = acc[c];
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
    matvec_reduced::<N, K, R, C, true>(w, x, y)
}

#[test]
fn shared_planes_match_independent_rows() {
    fn check<const N: usize, const K: usize, const C: usize>() {
        extern crate std;
        let mut w: std::vec::Vec<_> = (0..11 * K * N).map(|i| (i * 173 + i / 7) as u8).collect();
        for (i, b) in w.chunks_exact_mut(N).enumerate() {
            b[..4].copy_from_slice(&[i as u8, 0x30, (i * 7) as u8, 0x38]);
        }
        let x: [[Input; K]; C] = core::array::from_fn(|c| {
            core::array::from_fn(|k| {
                Input::new(
                    (1 + k + c) as f32 / 53.,
                    core::array::from_fn(|i| match (c + k) % 5 {
                        0 => -128,
                        1 => 127,
                        _ => (i * 83 + k * 7 + c * 97) as i8,
                    }),
                )
            })
        });
        let mut out = [[0.; 11]; C];
        assert!(!matvec_layout::<N, K, 11, C, true, false, true>(
            &w[1..],
            &x,
            &mut out
        ));
        assert!(matvec_layout::<N, K, 11, C, true, false, true>(
            &w, &x, &mut out
        ));
        for c in 0..C {
            let mut expected = [0.; 11];
            assert!(matvec::<N>(&w, &x[c], &mut expected));
            assert_eq!(out[c].map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
    fn widths<const N: usize, const K: usize>() {
        check::<N, K, 2>();
        check::<N, K, 3>();
        check::<N, K, 4>();
        check::<N, K, 5>();
        check::<N, K, 6>();
        check::<N, K, 7>();
        check::<N, K, 8>();
    }
    widths::<144, 2>();
    widths::<144, 8>();
    widths::<176, 2>();
    widths::<176, 8>();
}

#[test]
fn paired_q45_preserves_order() {
    fn check<const N: usize, const K: usize, const C: usize, const M: usize>() {
        extern crate std;
        let mut w: std::vec::Vec<_> = (0..7 * K * N).map(|i| (i * 197 + i / 31) as u8).collect();
        for (i, b) in w.chunks_exact_mut(N).enumerate() {
            b[..4].copy_from_slice(&[i as u8, 0x30, (i * 7) as u8, 0x38]);
        }
        let x = core::array::from_fn(|c| {
            core::array::from_fn(|k| {
                Input::new(
                    (c + k + 1) as f32 / 53.,
                    core::array::from_fn(|i| (i * 83 + k * 7 + c * 97) as i8),
                )
            })
        });
        let mut y = [[0.; 7]; C];
        assert!(matvec_two_blocks::<N, K, 7, C, M>(&w, &x, &mut y));
        assert!(!matvec_two_blocks::<N, K, 7, C, M>(&w[1..], &x, &mut y));
        for c in 0..C {
            let mut expected = [0.; 7];
            assert!(matvec::<N>(&w, &x[c], &mut expected));
            assert_eq!(y[c].map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
    fn widths<const N: usize, const K: usize>() {
        check::<N, K, 2, 4>();
        check::<N, K, 3, 6>();
        check::<N, K, 5, 10>();
        check::<N, K, 6, 12>();
    }
    widths::<144, 2>();
    widths::<144, 8>();
    widths::<176, 2>();
    widths::<176, 8>();
}

// The same activation block is used by every row. Combine the Q8_K sums
// once per input, preserving the original integer correction for Q4/Q5.
/// Reduce four Q4_K/Q5_K blocks at once for an unshared Expert.
/// K=2 consumes two rows, K=8 consumes half a row per reduction.
pub fn matvec_blocks4<const N: usize, const K: usize>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    matvec_scale4::<N, K, false, false>(w, x, y)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn factors4<const N: usize>(blocks: &[[u8; N]; 4]) -> [([u8; 8], [u8; 8]); 4] {
    use core::arch::x86_64::*;
    // Each 128-bit lane is one GGUF header [d/dmin, a, b, c].
    // Duplicate a and b, then move their two high bits into the high
    // nibble of the second group. c supplies both missing low nibbles.
    let headers = blocks.each_ref().map(|b| *b.first_chunk::<16>().unwrap());
    // SAFETY: the load spans four contiguous 16-byte headers.
    let bytes: [[u8; 16]; 4] = unsafe {
        let h = _mm512_loadu_si512(headers.as_ptr().cast());
        let ab = _mm512_shuffle_epi32::<0xa5>(h);
        let hi = _mm512_mask_srli_epi32::<2>(ab, 0xaaaa, ab);
        let c = _mm512_maskz_shuffle_epi32::<0xff>(0xaaaa, h);
        let lo = _mm512_mask_srli_epi32::<4>(c, 0x8888, c);
        core::mem::transmute(_mm512_or_si512(
            _mm512_and_si512(hi, _mm512_set1_epi64(0x303030303f3f3f3f)),
            _mm512_and_si512(lo, _mm512_set1_epi8(15)),
        ))
    };
    bytes.map(|v| (*v.first_chunk().unwrap(), *v.last_chunk().unwrap()))
}

fn matvec_scale4<const N: usize, const K: usize, const VECTOR: bool, const HEADERS: bool>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    if !matches!(N, 144 | 176) || !matches!(K, 2 | 8) || y.len().checked_mul(N * K) != Some(w.len())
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
        let sums: [[i16; 8]; K] = core::array::from_fn(|k| {
            core::array::from_fn(|j| x[k].sums[2 * j].wrapping_add(x[k].sums[2 * j + 1]))
        });
        let full = if K == 2 { y.len() & !1 } else { y.len() };
        let (bulk, tail) = w.split_at(full * K * N);
        let mut acc = 0.;
        for (i, blocks) in bulk
            .as_chunks::<N>()
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            let first = i * 4;
            let f = if HEADERS {
                factors4(blocks)
            } else {
                blocks.each_ref().map(|b| factors(b))
            };
            let dots = fold_columns::<4>(core::array::from_fn(|j| {
                partials::<N, 1>(&blocks[j], [&x[(first + j) % K]], &f[j].0)[0]
            }));
            #[cfg(target_feature = "f16c")]
            if VECTOR {
                use core::arch::x86_64::*;
                // Four 128-bit lanes hold eight i16 sums each. Reduce in
                // integer space, then scale all four dot/bias pairs at once.
                // No horizontal float reductions: preserve GGUF block order.
                let mins = f.map(|(_, m)| m);
                let totals: [[i16; 8]; 4] = core::array::from_fn(|j| sums[(first + j) % K]);
                let scales = blocks.each_ref().map(|b| [b[0], b[1], b[2], b[3]]);
                let dx: [f32; 8] = core::array::from_fn(|j| x[(first + j / 2) % K].d);
                // SAFETY: loads span the exact fixed-size arrays above.
                let values: [f32; 8] = unsafe {
                    let m = _mm512_cvtepu8_epi16(_mm256_loadu_si256(mins.as_ptr().cast()));
                    let p = _mm512_madd_epi16(m, _mm512_loadu_si512(totals.as_ptr().cast()));
                    let h = _mm256_hadd_epi32(
                        _mm512_castsi512_si256(p),
                        _mm512_extracti64x4_epi64::<1>(p),
                    );
                    let acbd =
                        _mm_hadd_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
                    let bias = _mm_shuffle_epi32::<0xd8>(acbd);
                    let dot = _mm_loadu_si128(dots.as_ptr().cast());
                    let pairs = _mm256_set_m128i(
                        _mm_unpackhi_epi32(dot, bias),
                        _mm_unpacklo_epi32(dot, bias),
                    );
                    let d = _mm256_cvtph_ps(_mm_loadu_si128(scales.as_ptr().cast()));
                    let scale = _mm256_mul_ps(d, _mm256_loadu_ps(dx.as_ptr()));
                    core::mem::transmute(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(pairs)))
                };
                for j in 0..4 {
                    acc += values[2 * j] - values[2 * j + 1];
                    if (first + j + 1) % K == 0 {
                        y[(first + j) / K] = acc;
                        acc = 0.;
                    }
                }
                continue;
            }
            for j in 0..4 {
                let k = (first + j) % K;
                let b = &blocks[j];
                let bias = compact_bias(&sums[k], &f[j].1);
                let d = half([b[0], b[1]]) * x[k].d;
                let dm = half([b[2], b[3]]) * x[k].d;
                acc += d * dots[j] as f32 - dm * bias as f32;
                if k + 1 == K {
                    y[(first + j) / K] = acc;
                    acc = 0.;
                }
            }
        }
        tail.is_empty() || matvec_fixed::<N, K>(tail, x, &mut y[full..])
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    )))]
    matvec_fixed::<N, K>(w, x, y)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[repr(align(64))]
struct Plane([i8; 256]);

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
impl Plane {
    #[inline(always)]
    fn new(x: &Input) -> Self {
        let mut q = x.q;
        for group in q.as_chunks_mut::<128>().0 {
            let (lo, hi) = group.split_at_mut(64);
            lo[32..].swap_with_slice(&mut hi[..32]);
        }
        Self(q)
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[inline(always)]
fn plane_dot<const N: usize, const C: usize, const FOLD: bool>(
    b: &[u8; N],
    x: &[Plane; C],
    s: &[u8; 8],
) -> [i32; C] {
    use core::arch::x86_64::*;
    // Adjacent 32-byte groups now occupy opposite halves of each register:
    // low nibbles use groups 0 and 2, high nibbles use 1 and 3.
    assert!(matches!(N, 144 | 176));
    unsafe {
        let mut sum = [_mm512_setzero_si512(); C];
        let scales = _mm_cvtepu8_epi16(_mm_loadl_epi64(s.as_ptr().cast()));
        let idx = _mm512_set_epi16(
            3, 3, 3, 3, 2, 2, 2, 2, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0,
            0, 0, 0,
        );
        for pair in 0..2 {
            let packed = _mm512_loadu_si512(b.as_ptr().add(N - 128 + 64 * pair).cast());
            let mask = _mm512_set1_epi8(15);
            let mut lo = _mm512_and_si512(packed, mask);
            let mut hi = _mm512_and_si512(_mm512_srli_epi16::<4>(packed), mask);
            if N == 176 {
                let fifth = _mm512_broadcast_i64x4(_mm256_loadu_si256(b.as_ptr().add(16).cast()));
                let add = |v, bit| {
                    let bits = _mm512_mask_blend_epi8(
                        0xffffffff00000000,
                        _mm512_set1_epi8(1i8 << bit),
                        _mm512_set1_epi8(4i8 << bit),
                    );
                    _mm512_mask_add_epi8(
                        v,
                        _mm512_test_epi8_mask(fifth, bits),
                        v,
                        _mm512_set1_epi8(16),
                    )
                };
                lo = add(lo, pair * 4);
                hi = add(hi, pair * 4 + 1);
            }
            let coeff = _mm512_permutexvar_epi16(
                _mm512_add_epi16(idx, _mm512_set1_epi16((pair * 4) as i16)),
                _mm512_castsi128_si512(scales),
            );
            for col in 0..C {
                let p = x[col].0.as_ptr().add(pair * 128);
                let a =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, _mm512_loadu_si512(p.cast()));
                let c = _mm512_dpbusd_epi32(
                    _mm512_setzero_si512(),
                    hi,
                    _mm512_loadu_si512(p.add(64).cast()),
                );
                sum[col] = _mm512_dpwssd_epi32(sum[col], _mm512_packs_epi32(a, c), coeff);
            }
        }
        if FOLD {
            fold_columns(sum)
        } else {
            sum.map(|v| _mm512_reduce_add_epi32(v))
        }
    }
}

pub fn matvec_fixed<const N: usize, const K: usize>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    matvec_planes::<N, K, false>(w, x, y)
}

pub fn matvec_planes<const N: usize, const K: usize, const PLANES: bool>(
    w: &[u8],
    x: &[Input; K],
    y: &mut [f32],
) -> bool {
    if !matches!(N, 144 | 176)
        || K == 0
        || K.checked_mul(N).and_then(|v| v.checked_mul(y.len())) != Some(w.len())
    {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    let planes: Option<[Plane; K]> = PLANES.then(|| x.each_ref().map(Plane::new));
    let sums: [[i16; 8]; K] = core::array::from_fn(|k| {
        core::array::from_fn(|i| x[k].sums[2 * i].wrapping_add(x[k].sums[2 * i + 1]))
    });
    for (row, out) in w.chunks_exact(K * N).zip(y) {
        let mut acc = 0.;
        for (k, b) in row.as_chunks::<N>().0.iter().enumerate() {
            let a = &x[k];
            let (s, m) = factors(b);
            let product = || {
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512bw",
                    target_feature = "avx2"
                ))]
                if let Some(rows) = &planes {
                    return plane_dot::<N, 1, false>(b, core::array::from_ref(&rows[k]), &s)[0];
                }
                dot(b, a, &s)
            };
            let bias = compact_bias(&sums[k], &m);
            let d = half([b[0], b[1]]) * a.d;
            let dm = half([b[2], b[3]]) * a.d;
            acc += d * product() as f32 - dm * bias as f32;
        }
        *out = acc;
    }
    true
}

#[inline(always)]
fn compact_bias(sums: &[i16; 8], m: &[u8; 8]) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let mins = _mm_cvtepu8_epi16(_mm_loadl_epi64(m.as_ptr().cast()));
        let v = _mm_madd_epi16(_mm_loadu_si128(sums.as_ptr().cast()), mins);
        core::mem::transmute::<_, [i32; 4]>(v).iter().sum()
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let v = vld1q_s16(sums.as_ptr());
        let mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(m.as_ptr())));
        let lo = vmull_s16(vget_low_s16(v), vget_low_s16(mins));
        vaddvq_s32(vmlal_high_s16(lo, v, mins))
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    {
        (0..8).map(|j| sums[j] as i32 * m[j] as i32).sum()
    }
}

#[test]
fn fixed_bias_matches_raw_rows() {
    fn check<const N: usize, const K: usize>() {
        let mut seed = 17u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        extern crate std;
        let mut weights = std::vec![0; N * K * 97];
        weights.fill_with(&mut byte);
        for w in weights.chunks_exact_mut(N) {
            w[1] = 0x28;
            w[3] = 0x18;
        }
        let x: [Input; K] = core::array::from_fn(|k| {
            Input::new(
                0.004,
                core::array::from_fn(|_| match k {
                    0 => -128,
                    1 => 127,
                    _ => byte() as i8,
                }),
            )
        });
        let mut reference = [0.; 97];
        let mut out = [0.; 97];
        assert!(matvec::<N>(&weights, &x, &mut reference));
        assert!(matvec_fixed::<N, K>(&weights, &x, &mut out));
        assert_eq!(out.map(f32::to_bits), reference.map(f32::to_bits));
        out.fill(f32::NAN);
        assert!(matvec_planes::<N, K, true>(&weights, &x, &mut out));
        assert_eq!(out.map(f32::to_bits), reference.map(f32::to_bits));
        assert!(!matvec_fixed::<N, K>(&weights[1..], &x, &mut out));
        out.fill(f32::NAN);
        assert!(matvec_blocks4::<N, K>(&weights, &x, &mut out));
        assert_eq!(out.map(f32::to_bits), reference.map(f32::to_bits));
        out.fill(f32::NAN);
        assert!(matvec_scale4::<N, K, true, false>(&weights, &x, &mut out));
        assert_eq!(out.map(f32::to_bits), reference.map(f32::to_bits));
        out.fill(f32::NAN);
        assert!(matvec_scale4::<N, K, false, true>(&weights, &x, &mut out));
        assert_eq!(out.map(f32::to_bits), reference.map(f32::to_bits));
        assert!(!matvec_blocks4::<N, K>(&weights[1..], &x, &mut out));
    }
    check::<144, 2>();
    check::<144, 8>();
    check::<176, 2>();
    check::<176, 8>();
}

/// Project up to sixteen inputs sharing one Expert with one VNNI lane per input.
pub fn matvec_lanes16<const N: usize, const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    matvec_panels::<N, K, R, 1>(w, x, y)
}

/// Decode each Q4_K/Q5_K weight block once for two full VNNI panels.
pub fn matvec_lanes32<const N: usize, const K: usize, const R: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    matvec_panels::<N, K, R, 2>(w, x, y)
}

fn matvec_panels<const N: usize, const K: usize, const R: usize, const P: usize>(
    w: &[u8],
    x: &[[Input; K]],
    y: &mut [[f32; R]],
) -> bool {
    let valid = match P {
        1 => (1..=16).contains(&x.len()),
        2 => x.len() == 32,
        _ => false,
    };
    if !valid
        || x.len() != y.len()
        || !crate::q6::HAS_LANES16
        || !matches!(K, 2 | 8)
        || !matches!(N, 144 | 176)
        || R.checked_mul(K * N) != Some(w.len())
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
        // Every load below spans a full local array or a checked Q4_K/Q5_K block.
        unsafe {
            // Unused lanes mirror the first input and are never stored.
            let panels: [[Panel; K]; P] = core::array::from_fn(|lane| {
                let x = &x[16 * lane..];
                let x: [&[Input; K]; 16] = core::array::from_fn(|i| x.get(i).unwrap_or(&x[0]));
                core::array::from_fn(|k| Panel {
                    q: core::array::from_fn(|j| {
                        let bytes: [[i8; 4]; 16] =
                            core::array::from_fn(|i| x[i][k].q.as_chunks::<4>().0[j]);
                        _mm512_loadu_si512(bytes.as_ptr().cast())
                    }),
                    bias: core::array::from_fn(|j| {
                        let sums: [i32; 16] = core::array::from_fn(|i| {
                            i32::from(x[i][k].sums[2 * j]) + i32::from(x[i][k].sums[2 * j + 1])
                        });
                        _mm512_loadu_si512(sums.as_ptr().cast())
                    }),
                    d: _mm512_loadu_ps(x.map(|a| a[k].d).as_ptr()),
                })
            });
            for (r, row) in w.chunks_exact(K * N).enumerate() {
                let mut acc = [_mm512_setzero_ps(); P];
                for (k, b) in row.as_chunks::<N>().0.iter().enumerate() {
                    let mut sum = [_mm512_setzero_si512(); P];

                    let mut bias = [_mm512_setzero_si512(); P];
                    let (s, m) = factors(b);
                    let hi = if N == 176 {
                        _mm256_loadu_si256(b.as_ptr().add(16).cast())
                    } else {
                        _mm256_setzero_si256()
                    };
                    for j in 0..8 {
                        let plane =
                            _mm256_loadu_si256(b.as_ptr().add(N - 128 + 32 * (j / 2)).cast());
                        let lo = if j % 2 == 0 {
                            plane
                        } else {
                            _mm256_srli_epi32::<4>(plane)
                        };
                        let mut weights = _mm256_and_si256(lo, _mm256_set1_epi8(15));
                        if N == 176 {
                            let bits = _mm256_srlv_epi32(hi, _mm256_set1_epi32(j as i32));
                            weights = _mm256_or_si256(
                                weights,
                                _mm256_slli_epi32::<4>(_mm256_and_si256(bits, _mm256_set1_epi8(1))),
                            );
                        }
                        let words: [i32; 8] = core::mem::transmute(weights);
                        // Independent chains for the two halves of each 32-value group.
                        let mut dot = [[_mm512_setzero_si512(); 2]; P];
                        for t in 0..8 {
                            let w4 = _mm512_set1_epi32(words[t]);
                            for lane in 0..P {
                                dot[lane][t % 2] = _mm512_dpbusd_epi32(
                                    dot[lane][t % 2],
                                    w4,
                                    panels[lane][k].q[8 * j + t],
                                );
                            }
                        }
                        let scale = _mm512_set1_epi32(s[j] as i32);
                        let min = _mm512_set1_epi32(m[j] as i32);
                        for lane in 0..P {
                            let total = _mm512_add_epi32(dot[lane][0], dot[lane][1]);
                            sum[lane] =
                                _mm512_add_epi32(sum[lane], _mm512_mullo_epi32(total, scale));
                            bias[lane] = _mm512_add_epi32(
                                bias[lane],
                                _mm512_mullo_epi32(panels[lane][k].bias[j], min),
                            );
                        }
                    }
                    for lane in 0..P {
                        let p = &panels[lane][k];
                        let scaled = |d, v| {
                            _mm512_mul_ps(
                                _mm512_mul_ps(_mm512_set1_ps(d), p.d),
                                _mm512_cvtepi32_ps(v),
                            )
                        };
                        let prod = _mm512_sub_ps(
                            scaled(half([b[0], b[1]]), sum[lane]),
                            scaled(half([b[2], b[3]]), bias[lane]),
                        );
                        acc[lane] = _mm512_add_ps(acc[lane], prod);
                    }
                }
                for (dst, acc) in y.chunks_mut(16).zip(acc) {
                    let values: [f32; 16] = core::mem::transmute(acc);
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
    fn check<const N: usize, const K: usize>() {
        const R: usize = 5;
        let mut seed = 612u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut w = vec![0; N * K * R];
        for b in w.chunks_exact_mut(N) {
            b.fill_with(&mut byte);
            b[1] = 48;
            b[3] = 46;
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
        assert!(!matvec_lanes32::<N, K, R>(&w[1..], &x, &mut out));
        assert!(!matvec_lanes32::<N, K, R>(&w, &x[..31], &mut out[..31]));
        assert_eq!(
            matvec_lanes32::<N, K, R>(&w, &x, &mut out),
            crate::q6::HAS_LANES16
        );
        if !crate::q6::HAS_LANES16 {
            return;
        }
        let mut halves = [[f32::NAN; R]; 32];
        for (src, dst) in x.chunks_exact(16).zip(halves.chunks_exact_mut(16)) {
            assert!(matvec_lanes16::<N, K, R>(&w, src, dst));
        }
        for i in 0..32 {
            let mut row = [0.; R];
            assert!(matvec::<N>(&w, &x[i], &mut row));
            assert_eq!(out[i].map(f32::to_bits), row.map(f32::to_bits));
            assert_eq!(out[i].map(f32::to_bits), halves[i].map(f32::to_bits));
        }
    }
    check::<144, 2>();
    check::<144, 8>();
    check::<176, 2>();
    check::<176, 8>();
}

#[test]
#[ignore = "Q4_K/Q5_K sixteen-token VNNI vs 6+6+4"]
fn profile_lanes16() {
    extern crate std;
    use std::{vec, vec::Vec};
    if !crate::q6::HAS_LANES16 {
        return;
    }
    fn bench<const N: usize, const K: usize, const R: usize>() {
        let mut seed = 873u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut w = vec![0; N * K * R];
        for (i, b) in w.chunks_exact_mut(N).enumerate() {
            b.fill_with(&mut byte);
            if i < 4 {
                b[4..16].fill(255);
                b[16..].fill(if i < 2 { 0 } else { 255 });
            }
            b[1] = 48;
            b[3] = 46;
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
            assert!(matvec::<N>(&w, a, dst));
        }
        let mut out = vec![[0.; R]; 16];
        assert!(!matvec_lanes16::<N, K, R>(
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
                    assert!(matvec_lanes16::<N, K, R>(
                        &w,
                        &x,
                        out.first_chunk_mut::<16>().unwrap()
                    ));
                } else {
                    for i in [0, 6] {
                        assert!(matvec_shared::<N, K, R, _>(
                            &w,
                            x[i..].first_chunk::<6>().unwrap(),
                            out[i..].first_chunk_mut::<6>().unwrap()
                        ));
                    }
                    assert!(matvec_shared::<N, K, R, _>(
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
        std::println!("q45_lanes16 n={N} k={K} r={R} ns_group_lanes={med:?}");
    }
    bench::<144, 8, 512>();
    bench::<176, 8, 512>();
    bench::<144, 2, 2048>();
    bench::<176, 2, 2048>();
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw",
    target_feature = "avx2"
))]
#[test]
fn fold_columns_preserves_independent_wrapping_sums() {
    use core::arch::x86_64::*;
    fn check<const C: usize>() {
        let rows: [[i32; 16]; C] = core::array::from_fn(|c| {
            core::array::from_fn(|i| match i {
                0 => i32::MAX,
                1 if c % 2 == 0 => i32::MIN,
                _ => ((c * 16 + i) as i32).wrapping_mul(0x6b43a9ef),
            })
        });
        let expected = rows.map(|row| row.into_iter().fold(0i32, i32::wrapping_add));
        let vectors = rows.map(|row| unsafe { _mm512_loadu_si512(row.as_ptr().cast()) });
        assert_eq!(fold_columns(vectors), expected);
    }
    check::<2>();
    check::<3>();
    check::<4>();
    check::<5>();
    check::<6>();
    check::<7>();
    check::<8>();
}

#[test]
#[ignore = "paired single-token Q4_K and Q5_K projections"]
fn profile_q45_planes() {
    extern crate std;
    use core::hint::black_box;
    use std::time::Instant;
    fn run<const N: usize, const K: usize>() {
        let mut state = 123u32;
        let mut byte = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let x: [Input; K] =
            core::array::from_fn(|_| Input::new(0.004, core::array::from_fn(|_| byte() as i8)));
        let rows = 4096 / K;
        let mut data = std::vec![0;N*K*rows*32];
        data.fill_with(&mut byte);
        for b in data.chunks_exact_mut(N) {
            b[1] = 0x28;
            b[3] = 0x18;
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
                            assert!(matvec_fixed::<N, K>(w, black_box(&x), &mut reference));
                            black_box(&reference);
                        } else {
                            assert!(matvec_planes::<N, K, true>(w, black_box(&x), &mut out));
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
                "q45_planes N={N} K={K} matrices={count} ns={med:?} speedup={:.4}",
                ratios[10]
            );
        }
    }
    run::<144, 8>();
    run::<144, 2>();
    run::<176, 8>();
    run::<176, 2>();
}

/// Share Q5_K unpacking between two routes to the same expert.
///
/// # Safety
/// w holds rows * blocks * 176 readable bytes, x and x2 each hold blocks
/// aligned Inputs, and both outputs have rows writable floats, disjoint
/// from each other and the inputs.
#[no_mangle]
pub unsafe extern "C" fn qrox_q5_pair(
    w: *const u8,
    x: *const Input,
    x2: *const Input,
    y: *mut f32,
    y2: *mut f32,
    rows: usize,
    blocks: usize,
) -> bool {
    if !matches!(blocks, 2 | 8) || !(1..=2048).contains(&rows) {
        return false;
    }
    let weights = core::slice::from_raw_parts(w, rows * blocks * 176);
    for (r, row) in weights.chunks_exact(blocks * 176).enumerate() {
        let mut acc = [0.; 2];
        for (k, b) in row.as_chunks::<176>().0.iter().enumerate() {
            let inputs = [&*x.add(k), &*x2.add(k)];
            let (s, m) = factors(b);
            let d = half([b[0], b[1]]);
            let dm = half([b[2], b[3]]);
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512bw",
                target_feature = "avx2"
            ))]
            let dots = shared_dot::<176, 2, false>(b, inputs, &s);
            #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
            let dots = shared_dot::<176, 2>(b, inputs, &s);
            #[cfg(not(any(
                all(target_arch = "aarch64", target_feature = "dotprod"),
                all(
                    target_arch = "x86_64",
                    target_feature = "avx512vnni",
                    target_feature = "avx512bw",
                    target_feature = "avx2"
                )
            )))]
            let dots = inputs.map(|a| dot(b, a, &s));
            for i in 0..2 {
                let a = inputs[i];
                acc[i] += d * a.d * dots[i] as f32 - dm * a.d * correction(a, &m) as f32;
            }
        }
        y.add(r).write(acc[0]);
        y2.add(r).write(acc[1]);
    }
    true
}

#[test]
fn q5_pair_span() {
    let mut weights = [0u8; 17 * 8 * 176];
    for (i, b) in weights.chunks_exact_mut(176).enumerate() {
        for (j, v) in b.iter_mut().enumerate() {
            *v = (i * 57 + j * 137 + i * j) as u8;
        }
        b[..4].copy_from_slice(&[i as u8, 0x24, (7 * i) as u8, 0x30]);
    }
    let x: [[Input; 8]; 2] = core::array::from_fn(|c| {
        core::array::from_fn(|k| {
            Input::new(
                (1 + c + k) as f32 / 53.,
                core::array::from_fn(|i| (i * 83 + k * 7 + c * 97) as i8),
            )
        })
    });
    for blocks in [2, 8, 3] {
        let mut y = [[123.; 19]; 2];
        let ok = unsafe {
            qrox_q5_pair(
                weights.as_ptr(),
                x[0].as_ptr(),
                x[1].as_ptr(),
                y[0].as_mut_ptr().add(1),
                y[1].as_mut_ptr().add(1),
                17,
                blocks,
            )
        };
        assert_eq!(ok, blocks != 3);
        for c in 0..2 {
            let mut expected = [123.; 19];
            if ok {
                assert!(matvec::<176>(
                    &weights[..17 * blocks * 176],
                    &x[c][..blocks],
                    &mut expected[1..18]
                ));
            }
            assert_eq!(expected.map(f32::to_bits), y[c].map(f32::to_bits));
        }
    }
}

#[test]
#[ignore = "single-token Q5_K correction and scale reduction"]
fn profile_q5_scale() {
    extern crate std;
    use core::hint::black_box;
    use std::time::Instant;
    fn run<const K: usize>() {
        let mut state = 444u32;
        let mut byte = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let x: [Input; K] = core::array::from_fn(|i| {
            Input::new(
                (i as f32 - 2.5) * 0.003,
                core::array::from_fn(|_| byte() as i8),
            )
        });
        let rows = 4096 / K;
        let size = 176 * K * rows;
        let mut data = std::vec![0; size*128];
        data.fill_with(&mut byte);
        for b in data.chunks_exact_mut(176) {
            b[1] = 0x28;
            b[3] = 0x18;
        }
        let mut out = std::vec![0.; rows];
        let mut reference = out.clone();
        let apply = |mode: usize, w: &[u8], y: &mut [f32]| match mode {
            0 => matvec::<176>(w, &x, y),
            1 => matvec_fixed::<176, K>(w, &x, y),
            2 => matvec_blocks4::<176, K>(w, &x, y),
            3 => matvec_scale4::<176, K, true, false>(w, &x, y),
            4 => matvec_scale4::<176, K, false, true>(w, &x, y),
            5 => matvec_scale4::<176, K, true, true>(w, &x, y),
            _ => matvec_header::<176, true>(w, &x, y),
        };
        for w in data.chunks_exact(size) {
            assert!(apply(0, w, &mut reference));
            for mode in 1..7 {
                out.fill(f32::NAN);
                assert!(apply(mode, w, &mut out));
                assert!(out
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        for count in [1, 128] {
            let mut times = [[0u128; 14]; 7];
            for t in 0..21 {
                for j in 0..7 {
                    let mode = (t + j) % 7;
                    let start = Instant::now();
                    for i in 0..128 {
                        let offset = (i % count) * size;
                        assert!(apply(
                            mode,
                            black_box(&data[offset..offset + size]),
                            &mut out
                        ));
                        black_box(&out);
                    }
                    if t >= 7 {
                        times[mode][t - 7] = start.elapsed().as_nanos() / 128;
                    }
                }
            }
            let med = times.map(|mut v| {
                v.sort_unstable();
                (v[6] + v[7]) / 2
            });
            std::println!("q5_scale K={K} matrices={count} raw_fixed_blocks4_vector_headers_both_simd_ns={med:?}");
        }
    }
    run::<8>();
    run::<2>();
}
