//! Direct GGUF MXFP4 x Q8_0. Low nibbles precede high nibbles.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
mod arm_job;
mod packed;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi"
))]
mod raw4;
mod route;
use crate::q8::{half, Activation, Block};
pub use packed::qrox_nano_pack;
const LUT: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline(always)]
fn use_raw4() -> bool {
    raw4_cpu(true)
}

// Small route groups amortize Q8 preparation over the worker's row range.
// Keep ARM at its measured decode limit and unsupported kernels disabled.
#[no_mangle]
pub extern "C" fn qrox_nano_job_limit() -> i32 {
    if use_raw4() {
        16
    } else if cfg!(all(target_arch = "aarch64", target_feature = "dotprod")) {
        8
    } else {
        0
    }
}

// Only family 1Ah up projections benefited in the 16 vs 8+8 profile.
#[no_mangle]
pub extern "C" fn qrox_nano_up16() -> bool {
    raw4_cpu(false)
}

// K=128 full octets regressed on streamed family 1Ah projections.
#[no_mangle]
pub extern "C" fn qrox_nano_join(blocks: usize, columns: usize) -> bool {
    match (blocks, columns) {
        (24, 5..=16) | (128, 5..=7) => use_raw4(),
        (128, 8..=16) => use_raw4() && !raw4_cpu(false),
        _ => false,
    }
}

#[inline(always)]
pub(crate) fn raw4_cpu(_allow_19h: bool) -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    {
        return crate::q8::nano_raw4_cpu(_allow_19h);
    }
    #[allow(unreachable_code)]
    false
}

/// Report the path compiled into the server object, independently of the launcher.
#[no_mangle]
pub extern "C" fn qrox_nano_isa() -> *const core::ffi::c_char {
    let name = if use_raw4() {
        c"avx512vnni+vbmi-raw4"
    } else if cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi"
    )) {
        c"avx512vnni+vbmi-256"
    } else if cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "avx512vl",
        target_feature = "avx512vnni"
    )) {
        c"avx512vnni-256"
    } else if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
        c"avx2"
    } else if cfg!(all(target_arch = "aarch64", target_feature = "dotprod")) {
        c"neon-dotprod"
    } else {
        c"scalar"
    };
    name.as_ptr()
}

#[test]
fn permute_indices_preserve_both_nibbles() {
    for word in 0..=u16::MAX {
        let idx = [
            word as u8,
            (word >> 4) as u8,
            (word >> 8) as u8,
            (word >> 12) as u8,
        ];
        let table = [LUT, LUT];
        for (i, v) in idx.into_iter().enumerate() {
            assert_eq!(
                table.as_flattened()[(v & 31) as usize],
                LUT[((word >> (4 * i)) & 15) as usize]
            );
        }
    }
}

#[inline(always)]
fn scalar(w: &[u8], a: &[i8; 32]) -> i32 {
    let mut sum = 0;
    for i in 0..16 {
        sum += a[i] as i32 * LUT[(w[i] & 15) as usize] as i32
            + a[16 + i] as i32 * LUT[(w[i] >> 4) as usize] as i32;
    }
    sum
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn partial(w: &[u8], a: &[i8; 32]) -> core::arch::aarch64::int32x4_t {
    use core::arch::aarch64::*;
    // SAFETY: caller passes exactly 16 packed bytes and 32 activation bytes.
    unsafe {
        let q = vld1q_u8(w.as_ptr());
        let table = vld1q_s8(LUT.as_ptr());
        let lo = vqtbl1q_s8(table, vandq_u8(q, vdupq_n_u8(15)));
        let hi = vqtbl1q_s8(table, vshrq_n_u8::<4>(q));
        let mut acc = vdupq_n_s32(0);
        core::arch::asm!(
            "sdot {acc:v}.4s, {lo:v}.16b, {x:v}.16b",
            "sdot {acc:v}.4s, {hi:v}.16b, {y:v}.16b",
            acc = inout(vreg) acc,
            lo = in(vreg) lo, hi = in(vreg) hi,
            x = in(vreg) vld1q_s8(a.as_ptr()),
            y = in(vreg) vld1q_s8(a.as_ptr().add(16)),
            options(pure,nomem,nostack)
        );
        acc
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn single(w: &[u8], a: &[i8; 32]) -> i32 {
    use core::arch::aarch64::*;
    unsafe {
        let acc = partial(w, a);
        vaddvq_s32(acc)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn partial(w: &[u8], a: &[i8; 32]) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // SAFETY: unaligned 16-byte weight and 32-byte activation loads.
    unsafe {
        let q = _mm_loadu_si128(w.as_ptr().cast());
        let idx = _mm256_set_m128i(_mm_srli_epi16::<4>(q), q);
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(LUT.as_ptr().cast()));
        // VPERMB reads only the low five bits. Both 16-byte halves of
        // the table are identical, so bit 4 and the shift carry are ignored.
        #[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vl"))]
        let vals = _mm256_permutexvar_epi8(idx, lut);
        #[cfg(not(all(target_feature = "avx512vbmi", target_feature = "avx512vl")))]
        let vals = _mm256_shuffle_epi8(lut, _mm256_and_si256(idx, _mm256_set1_epi8(15)));
        let x = _mm256_loadu_si256(a.as_ptr().cast());
        // Keep -128 representable by taking the unsigned magnitude of x.
        let magnitude = _mm256_abs_epi8(x);
        let signed = _mm256_sign_epi8(vals, x);
        #[cfg(all(target_feature = "avx512vnni", target_feature = "avx512vl"))]
        let v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), magnitude, signed);
        #[cfg(not(all(target_feature = "avx512vnni", target_feature = "avx512vl")))]
        let v = _mm256_madd_epi16(
            _mm256_maddubs_epi16(magnitude, signed),
            _mm256_set1_epi16(1),
        );
        v
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn single(w: &[u8], a: &[i8; 32]) -> i32 {
    use core::arch::x86_64::*;
    unsafe {
        let v = partial(w, a);
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let t = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(_mm_hadd_epi32(t, t))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
type Partial = core::arch::aarch64::int32x4_t;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
type Partial = core::arch::x86_64::__m256i;

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(target_arch = "x86_64", target_feature = "avx2")
))]
#[inline(always)]
fn reduce4([a0, a1, a2, a3]: [Partial; 4]) -> [i32; 4] {
    // SAFETY: the respective SIMD features are enabled at compile time.
    #[cfg(target_arch = "aarch64")]
    let dots: [i32; 4] = unsafe {
        use core::arch::aarch64::*;
        core::mem::transmute(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)))
    };
    #[cfg(target_arch = "x86_64")]
    let dots: [i32; 4] = unsafe {
        use core::arch::x86_64::*;
        let halves = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
        core::mem::transmute(_mm_add_epi32(
            _mm256_castsi256_si128(halves),
            _mm256_extracti128_si256::<1>(halves),
        ))
    };

    dots
}
// VNNI multiplies unsigned bytes by signed bytes. Bias the weights into
// [0,24] and subtract 12 * sum(x) once per group of four input bytes.
// The same correction works for all four rows, even when x contains -128.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi"
))]
#[inline(always)]
fn quad_dots(blocks: [&[u8; 17]; 4], a: &[i8; 32]) -> [i32; 4] {
    use core::arch::x86_64::*;
    // SAFETY: each 128-bit lane holds exactly one packed block, minus
    // the scale byte. Both halves of a have 16 readable bytes.
    unsafe {
        let [a0, a1, a2, a3] = blocks.map(|b| _mm_loadu_si128(b.as_ptr().add(1).cast()));
        let q = _mm512_inserti32x4::<3>(
            _mm512_inserti32x4::<2>(_mm512_inserti32x4::<1>(_mm512_castsi128_si512(a0), a1), a2),
            a3,
        );
        let lo = _mm512_broadcast_i32x4(_mm_loadu_si128(a.as_ptr().cast()));
        let hi = _mm512_broadcast_i32x4(_mm_loadu_si128(a.as_ptr().add(16).cast()));
        let bias = _mm512_set1_epi8(12);
        // Four identical tables let VPERMB ignore the adjacent nibble.
        let lut = _mm512_add_epi8(
            bias,
            _mm512_broadcast_i32x4(_mm_loadu_si128(LUT.as_ptr().cast())),
        );
        let zero = _mm512_setzero_si512();
        let corr = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, bias, lo), bias, hi);
        let low = _mm512_permutexvar_epi8(q, lut);
        let high = _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(q), lut);
        let d = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, low, lo), high, hi);
        let v = _mm512_sub_epi32(d, corr);
        let h = _mm256_hadd_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
        let sums = _mm_hadd_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
        core::mem::transmute(_mm_shuffle_epi32::<0xd8>(sums))
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi"
))]
#[inline(always)]
fn biased_dots(blocks: [&[u8; 17]; 4], a: &[i8; 32]) -> [i32; 4] {
    use core::arch::x86_64::*;
    // SAFETY: four() passes four complete 17-byte blocks.
    unsafe {
        let x = _mm256_loadu_si256(a.as_ptr().cast());
        let bias = _mm256_set1_epi8(12);
        let lut = _mm256_add_epi8(
            bias,
            _mm256_broadcastsi128_si256(_mm_loadu_si128(LUT.as_ptr().cast())),
        );
        let zero = _mm256_setzero_si256();
        let correction = _mm256_sub_epi32(zero, _mm256_dpbusd_epi32(zero, bias, x));
        reduce4(blocks.map(|b| {
            let q = _mm256_broadcastsi128_si256(_mm_loadu_si128(b.as_ptr().add(1).cast()));
            // Low nibbles in the first half, high in the second. VPERMB
            // ignores bits 5..7 and bit 4 selects an identical LUT copy.
            let idx =
                _mm256_srlv_epi16(q, _mm256_set_m128i(_mm_set1_epi16(4), _mm_setzero_si128()));
            let values = _mm256_permutexvar_epi8(idx, lut);
            _mm256_dpbusd_epi32(correction, values, x)
        }))
    }
}

// Match ggml's ARM dotprod reduction: round the odd product, fuse the
// even one into it, then add the pair to the running sum.
#[derive(Clone, Copy, Default)]
struct Pending {
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    even: (f32, f32),
}
impl Pending {
    #[inline(always)]
    fn add(&mut self, sum: &mut f32, _k: usize, d: f32, q: i32) {
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        {
            if _k % 2 == 0 {
                self.even = (d, q as f32);
                return;
            }
            let pair: f32;
            unsafe {
                core::arch::asm!("fmadd {t:s}, {d:s}, {q:s}, {odd:s}",
                    t=out(vreg)pair,d=in(vreg)self.even.0,q=in(vreg)self.even.1,
                    odd=in(vreg)(d*q as f32),options(pure,nomem,nostack));
            }
            *sum += pair;
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
        {
            *sum += d * q as f32;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Pending4 {
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    even: ([f32; 4], [f32; 4]),
}
impl Pending4 {
    #[inline(always)]
    fn add(&mut self, sum: &mut [f32], _k: usize, d: [f32; 4], q: [i32; 4]) {
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        {
            use core::arch::aarch64::*;
            let q = q.map(|x| x as f32);
            if _k % 2 == 0 {
                self.even = (d, q);
                return;
            }
            let sum = &mut sum[..4];
            // Each lane is an independent row or input column.
            unsafe {
                let odd = vmulq_f32(vld1q_f32(d.as_ptr()), vld1q_f32(q.as_ptr()));
                let pair = vfmaq_f32(
                    odd,
                    vld1q_f32(self.even.0.as_ptr()),
                    vld1q_f32(self.even.1.as_ptr()),
                );
                vst1q_f32(sum.as_mut_ptr(), vaddq_f32(vld1q_f32(sum.as_ptr()), pair));
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
        for i in 0..4 {
            sum[i] += d[i] * q[i] as f32;
        }
    }
}

// Combine four independent rows before converting to f32. Every lane
// still accumulates the blocks of one row in the original order.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(target_arch = "x86_64", target_feature = "avx2")
))]
#[inline(always)]
fn four<const K: usize, const MODE: u8>(tile: &[u8], x: &[Block], scales: &[f32; K]) -> [f32; 4] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi"
    ))]
    if MODE == 3 && K % 4 == 0 && x.len() == K && tile.len() == 4 * K * 17 {
        // SAFETY: the complete four-row tile and all activation groups were checked above.
        return unsafe { raw4::project(tile, x, scales) };
    }
    let mut sums = [0f32; 4];
    let mut pending = Pending4::default();
    let mut step = |k: usize, a: &Block| {
        let blocks: [&[u8; 17]; 4] = core::array::from_fn(|r| {
            let start = (r * K + k) * 17;
            tile[start..start + 17].try_into().unwrap()
        });
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vnni",
            target_feature = "avx512vbmi"
        ))]
        let dots = if MODE == 2 {
            quad_dots(blocks, &a.values)
        } else if MODE == 1 {
            biased_dots(blocks, &a.values)
        } else {
            reduce4(blocks.map(|b| partial(&b[1..], &a.values)))
        };
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vnni",
            target_feature = "avx512vbmi"
        )))]
        let dots = reduce4(blocks.map(|b| partial(&b[1..], &a.values)));
        pending.add(
            &mut sums,
            k,
            blocks.map(|b| SCALES[b[0] as usize] * scales[k]),
            dots,
        );
    };
    // Keep both halves of the ARM reduction in the same loop iteration.
    // This makes the parity constant and avoids spilling the even block.
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    if MODE == 1 && K % 2 == 0 && x.len() == K && tile.len() == 4 * K * 17 {
        for k in (0..K).step_by(2) {
            step(k, &x[k]);
            step(k + 1, &x[k + 1]);
        }
        return sums;
    }
    for (k, a) in x.iter().take(K).enumerate() {
        step(k, a);
    }
    sums
}

const SCALES: [f32; 256] = {
    let mut table = [0.; 256];
    let mut e = 0;
    while e < 256 {
        table[e] = f32::from_bits(if e < 2 {
            0x00200000 << e
        } else {
            ((e as u32) - 1) << 23
        });
        e += 1;
    }
    table
};

#[inline(always)]
fn integer_dot<const FAST: bool>(b: &[u8], a: &Block) -> i32 {
    if FAST {
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "dotprod"),
            all(target_arch = "x86_64", target_feature = "avx2")
        ))]
        {
            single(&b[1..], &a.values)
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "dotprod"),
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        {
            scalar(&b[1..], &a.values)
        }
    } else {
        scalar(&b[1..], &a.values)
    }
}
#[inline]
fn row_dot<const FAST: bool>(row: &[u8], x: &[Block]) -> f32 {
    assert_eq!(row.len(), x.len() * 17);
    let mut sum = 0.;
    let mut pending = Pending::default();
    for (k, (b, a)) in row.chunks_exact(17).zip(x).enumerate() {
        let d = SCALES[b[0] as usize] * half(a.scale);
        let q = integer_dot::<FAST>(b, a);
        if k + 1 == x.len() && k % 2 == 0 {
            sum += d * q as f32;
        } else {
            pending.add(&mut sum, k, d, q);
        }
    }
    sum
}
#[inline]
pub fn reference(row: &[u8], x: &[Block]) -> f32 {
    row_dot::<false>(row, x)
}
#[inline]
pub fn dot(row: &[u8], x: &[Block]) -> f32 {
    row_dot::<true>(row, x)
}

/// Reuse activation scales for every row without converting or copying weights.
#[inline]
pub fn matvec(weights: &[u8], x: &[Block], out: &mut [f32]) {
    assert!(matches!(x.len(), 24 | 128));
    let stride = x.len() * 17;
    assert_eq!(weights.len(), out.len() * stride);
    apply(weights, x, out, stride);
}

#[inline(always)]
fn apply(weights: &[u8], x: &[Block], out: &mut [f32], stride: usize) {
    if use_raw4() {
        if stride == 24 * 17 {
            return tile::<24, 3>(weights, x, out);
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vnni",
            target_feature = "avx512vbmi"
        ))]
        if out.len() == 16 && weights.len() == 16 * 128 * 17 {
            if let Ok(a) = x.try_into() {
                return raw4::panel::<128, 2>(weights, a, out);
            }
        }
        return tile::<128, 3>(weights, x, out);
    }
    if stride == 24 * 17 {
        tile::<24, 1>(weights, x, out)
    } else {
        tile::<128, 1>(weights, x, out)
    }
}
#[inline(always)]
fn tile<const K: usize, const MODE: u8>(weights: &[u8], x: &[Block], out: &mut [f32]) {
    let stride = K * 17;
    let mut scales = [0.; K];
    for (s, a) in scales.iter_mut().zip(x) {
        *s = a.factor()
    }
    let mut tiles = weights.chunks_exact(4 * stride);
    let mut dst = out.chunks_exact_mut(4);
    for (tile, values) in tiles.by_ref().zip(dst.by_ref()) {
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "dotprod"),
            all(target_arch = "x86_64", target_feature = "avx2")
        ))]
        let sums = four::<K, MODE>(tile, x, &scales);
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "dotprod"),
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        let sums = {
            let mut sums = [0f32; 4];
            let mut pending = [Pending::default(); 4];
            for (k, a) in x.iter().take(K).enumerate() {
                for (r, sum) in sums.iter_mut().enumerate() {
                    let offset = r * stride + k * 17;
                    pending[r].add(
                        sum,
                        k,
                        SCALES[tile[offset] as usize] * scales[k],
                        integer_dot::<true>(&tile[offset..offset + 17], a),
                    );
                }
            }
            sums
        };
        values.copy_from_slice(&sums);
    }
    for (row, y) in tiles
        .remainder()
        .chunks_exact(stride)
        .zip(dst.into_remainder())
    {
        let mut sum = 0.;
        let mut pending = Pending::default();
        for ((b, a), s) in row
            .chunks_exact(68)
            .zip(x.chunks_exact(4))
            .zip(scales.chunks_exact(4))
        {
            for i in 0..4 {
                pending.add(
                    &mut sum,
                    i,
                    SCALES[b[17 * i] as usize] * s[i],
                    integer_dot::<true>(&b[17 * i..17 * i + 17], &a[i]),
                );
            }
        }
        *y = sum;
    }
}

#[test]
fn reduction_order_matches_cpu_backend() {
    let mut x = [Block {
        scale: 0x3c00u16.to_le_bytes(),
        values: [0; 32],
    }; 24];
    let mut row = [0u8; 24 * 17];
    // (-1 + 0) + (1 + 2^-24) differs from serial accumulation.
    for (k, q, exponent) in [(0, -1, 128), (2, 1, 128), (3, 1, 104)] {
        row[17 * k] = exponent;
        row[17 * k + 1] = 1;
        x[k].values[0] = q;
    }
    let expected = if cfg!(all(target_arch = "aarch64", target_feature = "dotprod")) {
        0.
    } else {
        f32::EPSILON / 2.
    };
    let mut y = [0.; 5];
    matvec(&row.repeat(5), &x, &mut y);
    assert_eq!(y, [expected; 5]);
    assert_eq!(dot(&row, &x), expected);
}
#[test]
fn split_nibbles_signed_extremes() {
    let mut b = [0x97; 17];
    b[0] = 128;
    let mut a = Block {
        scale: 0x3c00u16.to_le_bytes(),
        values: [-128; 32],
    };
    a.values[16..].fill(127);
    assert_eq!(dot(&b, &[a]), 16. * (-128. * 12. - 127.));
    for i in 0..256 {
        b[1..].fill(i as u8);
        assert_eq!(dot(&b, &[a]), reference(&b, &[a]));
    }
    b[0] = 0;
    b[1..].fill(0);
    b[1] = 1;
    a.values[0] = 1;
    assert_eq!(dot(&b, &[a]).to_bits(), 0x00200000);
}

/// # Safety
/// Same buffer requirements as qrox_rust_mxfp4, for n contiguous rows of
/// one routed expert. A false return leaves all output untouched.
#[no_mangle]
#[allow(unused_variables, unreachable_code)]
pub unsafe extern "C" fn qrox_nano_job(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    n: usize,
    blocks: usize,
) -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi"
    ))]
    return unsafe { raw4::job(w, x, y, n, blocks) };
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    return unsafe { arm_job::job(w, x, y, n, blocks) };
    false
}

/// # Safety
/// Same buffer requirements as qrox_rust_mxfp4, for n contiguous rows of
/// one routed expert per call. x and y each contain cols valid pointers.
/// Output ranges must be mutually exclusive and disjoint from all inputs. A false return leaves all output untouched.
#[no_mangle]
#[allow(unused_variables, unreachable_code)]
pub unsafe extern "C" fn qrox_nano_shared_job(
    w: *const u8,
    x: *const *const Block,
    y: *const *mut f32,
    n: usize,
    blocks: usize,
    cols: usize,
) -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi"
    ))]
    return unsafe { raw4::shared_job(w, x, y, n, blocks, cols) };
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    return unsafe { arm_job::shared_job(w, x, y, n, blocks, cols) };
    false
}

/// # Safety
/// The caller supplies a contiguous tile of n rows (17 bytes per block),
/// blocks Q8_0 inputs and n exclusive, aligned f32 outputs.
#[no_mangle]
pub unsafe extern "C" fn qrox_rust_mxfp4(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    n: usize,
    blocks: usize,
) {
    if !matches!(blocks, 24 | 128) || !(1..=16).contains(&n) {
        return;
    }
    let stride = blocks * 17;
    apply(
        core::slice::from_raw_parts(w, n * stride),
        core::slice::from_raw_parts(x, blocks),
        core::slice::from_raw_parts_mut(y, n),
        stride,
    );
}

#[test]
fn four_rows_all_packed_bytes() {
    let mut weights = [0u8; 4 * 24 * 17];
    let mut x = [Block {
        scale: 0x3c00u16.to_le_bytes(),
        values: [0; 32],
    }; 24];
    for k in 0..24 {
        x[k].values = core::array::from_fn(|i| (k * 32 + i) as i8);
    }
    for base in (0..256).step_by(4) {
        for (r, row) in weights.chunks_exact_mut(24 * 17).enumerate() {
            for (k, b) in row.chunks_exact_mut(17).enumerate() {
                b[0] = 128;
                for (j, w) in b[1..].iter_mut().enumerate() {
                    *w = (base + r + 17 * k + 71 * j) as u8;
                }
            }
        }
        let mut y = [0.; 4];
        tile::<24, 1>(&weights, &x, &mut y);
        let mut quad = [0.; 4];
        tile::<24, 2>(&weights, &x, &mut quad);
        assert_eq!(quad, y);
        for (row, value) in weights.chunks_exact(24 * 17).zip(y) {
            assert_eq!(value, reference(row, &x));
        }
    }
}

#[test]
fn tiles_and_tail() {
    for blocks in [24, 128] {
        let mut x = [Block {
            scale: 0x2d00u16.to_le_bytes(),
            values: core::array::from_fn(|i| (i * 79) as i8),
        }; 128];
        x[0].values.fill(i8::MIN);
        x[blocks - 1].values.fill(i8::MAX);
        let mut w = [0u8; 17 * 128 * 16];
        for (i, b) in w.chunks_exact_mut(17).enumerate() {
            b.fill((i * 71) as u8);
            b[0] = 115 + (i % 13) as u8;
        }
        for n in 1..=16 {
            let mut y = [-1.; 17];
            unsafe { qrox_rust_mxfp4(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), n, blocks) }
            for (r, v) in w.chunks_exact(17 * blocks).zip(&y[..n]) {
                assert_eq!(*v, reference(r, &x[..blocks]));
            }
            assert_eq!(y[n], -1.);
            let mut xs = [x; 8];
            for (i, col) in xs.iter_mut().enumerate() {
                for (k, b) in col.iter_mut().enumerate() {
                    b.values = core::array::from_fn(|j| (i * 53 + k * 17 + j * 79) as i8);
                    b.scale = (0x2200u16 + ((i * 193 + k * 11) % 2048) as u16).to_le_bytes();
                }
                col[0].values[0] = i8::MIN + i as i8;
                col[blocks - 1].values[17] = 85 - i as i8;
            }
            let inputs = xs.each_ref().map(|v| v.as_ptr());
            for columns in 2..=8 {
                let mut out = [-1.; 129];
                unsafe {
                    qrox_mxfp4_batch(
                        w.as_ptr(),
                        inputs.as_ptr(),
                        out.as_mut_ptr(),
                        n,
                        blocks,
                        columns,
                    )
                }
                let mut expected = [-1.; 129];
                for c in 0..columns {
                    unsafe {
                        qrox_rust_mxfp4(
                            w.as_ptr(),
                            inputs[c],
                            expected.as_mut_ptr().add(c * 16),
                            n,
                            blocks,
                        )
                    }
                }
                assert_eq!(out.map(f32::to_bits), expected.map(f32::to_bits));
                for c in 0..columns {
                    for (r, row) in w.chunks_exact(blocks * 17).take(n).enumerate() {
                        assert_eq!(
                            out[16 * c + r].to_bits(),
                            reference(row, &xs[c][..blocks]).to_bits()
                        );
                    }
                }
            }
        }
    }
}

/// Process multiple tokens routed to the same expert. The weight block
/// and its exponent are independent of the selected input column.
#[inline(always)]
unsafe fn batch<const N: usize, const K: usize>(
    w: *const u8,
    inputs: *const *const Block,
    dst: *mut f32,
    n: usize,
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi"
    ))]
    if n % 4 == 0 && use_raw4() {
        return raw4::batch::<N, K>(w, inputs, dst, n);
    }
    batch_generic::<N, K>(w, inputs, dst, n)
}
#[inline(always)]
unsafe fn batch_generic<const N: usize, const K: usize>(
    w: *const u8,
    inputs: *const *const Block,
    dst: *mut f32,
    n: usize,
) {
    batch_rows::<N, K, false>(w, inputs, core::array::from_fn(|c| dst.add(16 * c)), n)
}

// The C tile writes into a temporary with stride 16. Whole-range jobs
// instead pass disjoint output pointers for the selected token columns.
#[inline(always)]
unsafe fn batch_rows<const N: usize, const K: usize, const PAIR: bool>(
    w: *const u8,
    inputs: *const *const Block,
    dst: [*mut f32; N],
    n: usize,
) {
    let xs: [&[Block; K]; N] = core::array::from_fn(|i| &*(*inputs.add(i)).cast::<[Block; K]>());
    let mut dx = [[0f32; N]; K];
    for (k, d) in dx.iter_mut().enumerate() {
        for c in 0..N {
            d[c] = xs[c][k].factor();
        }
    }
    let first = 0;
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(target_arch = "x86_64", target_feature = "avx2")
    ))]
    let mut first = first;
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(target_arch = "x86_64", target_feature = "avx2")
    ))]
    if N == 2 {
        // Two inputs share both decoded rows. Keep the last odd row
        // on the general path so no load crosses the tile boundary.
        while first + 1 < n {
            let mut sums = [0f32; 4];
            let mut pending = Pending4::default();
            let mut step = |k: usize| {
                let b0 = &*w.add((first * K + k) * 17).cast::<[u8; 17]>();
                let b1 = &*w.add(((first + 1) * K + k) * 17).cast::<[u8; 17]>();
                let dots = reduce4([
                    partial(&b0[1..], &xs[0][k].values),
                    partial(&b0[1..], &xs[1][k].values),
                    partial(&b1[1..], &xs[0][k].values),
                    partial(&b1[1..], &xs[1][k].values),
                ]);
                let weights = [SCALES[b0[0] as usize], SCALES[b1[0] as usize]];
                pending.add(
                    &mut sums,
                    k,
                    core::array::from_fn(|i| weights[i / 2] * dx[k][i % 2]),
                    dots,
                );
            };
            if PAIR && K % 2 == 0 {
                for k in (0..K).step_by(2) {
                    step(k);
                    step(k + 1);
                }
            } else {
                for k in 0..K {
                    step(k);
                }
            }
            for i in 0..4 {
                dst[i % 2].add(first + i / 2).write(sums[i]);
            }
            first += 2;
        }
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(target_arch = "x86_64", target_feature = "avx2")
    ))]
    if N >= 3 {
        // Two independent sets of four SIMD reductions share one decoded block
        // for N>4. Wrap input indices for unused lanes in partial groups.
        for r in 0..n {
            let mut sums = [0f32; 8];
            let mut pending = [Pending4::default(); 2];
            let mut step = |k: usize| {
                let b = &*w.add((r * K + k) * 17).cast::<[u8; 17]>();
                for group in 0..N.div_ceil(4) {
                    let dots = reduce4(core::array::from_fn(|lane| {
                        partial(&b[1..], &xs[(group * 4 + lane) % N][k].values)
                    }));
                    pending[group].add(
                        &mut sums[group * 4..],
                        k,
                        core::array::from_fn(|i| {
                            SCALES[b[0] as usize] * dx[k][(group * 4 + i) % N]
                        }),
                        dots,
                    );
                }
            };
            if PAIR && K % 2 == 0 {
                for k in (0..K).step_by(2) {
                    step(k);
                    step(k + 1);
                }
            } else {
                for k in 0..K {
                    step(k);
                }
            }
            for c in 0..N {
                dst[c].add(r).write(sums[c]);
            }
        }
        return;
    }
    for r in first..n {
        let mut sums = [0f32; N];
        let mut pending = [Pending::default(); N];
        for k in 0..K {
            let b = &*w.add((r * K + k) * 17).cast::<[u8; 17]>();
            for c in 0..N {
                pending[c].add(
                    &mut sums[c],
                    k,
                    SCALES[b[0] as usize] * dx[k][c],
                    integer_dot::<true>(b, &xs[c][k]),
                );
            }
        }
        for c in 0..N {
            dst[c].add(r).write(sums[c]);
        }
    }
}

/// # Safety
/// w holds n rows of blocks*17 bytes. inputs has columns valid pointers
/// to blocks Q8_0 blocks each. dst is exclusive and holds columns*16 f32.
#[no_mangle]
pub unsafe extern "C" fn qrox_mxfp4_batch(
    w: *const u8,
    inputs: *const *const Block,
    dst: *mut f32,
    n: usize,
    blocks: usize,
    columns: usize,
) {
    if !(1..=16).contains(&n) {
        return;
    }
    match (columns, blocks) {
        (2, 24) => batch::<2, 24>(w, inputs, dst, n),
        (2, 128) => batch::<2, 128>(w, inputs, dst, n),
        (3, 24) => batch::<3, 24>(w, inputs, dst, n),
        (3, 128) => batch::<3, 128>(w, inputs, dst, n),
        (4, 24) => batch::<4, 24>(w, inputs, dst, n),
        (4, 128) => batch::<4, 128>(w, inputs, dst, n),
        (5, 24) => batch::<5, 24>(w, inputs, dst, n),
        (5, 128) => batch::<5, 128>(w, inputs, dst, n),
        (6, 24) => batch::<6, 24>(w, inputs, dst, n),
        (6, 128) => batch::<6, 128>(w, inputs, dst, n),
        (7, 24) => batch::<7, 24>(w, inputs, dst, n),
        (7, 128) => batch::<7, 128>(w, inputs, dst, n),
        (8, 24) => batch::<8, 24>(w, inputs, dst, n),
        (8, 128) => batch::<8, 128>(w, inputs, dst, n),
        _ => {}
    }
}

// A single Nano token selects ten experts. Both projections have a
// multiple of 16 tiles, so five full waves fit 32 workers without a tail.
#[cfg(test)]
fn single_waves(counts: &[i64], tiles: u32, workers: u32, tasks: &mut [u32]) -> u32 {
    if matches!(workers, 4 | 8 | 16 | 32) && matches!(tiles, 48 | 256) {
        let mut active = 0;
        for (&count, task) in counts.iter().zip(tasks.iter_mut()) {
            if !(0..=1).contains(&count) {
                return expert_tasks(counts, tiles, workers, tasks);
            }
            *task = count as u32 * (workers / 2);
            active += count;
        }
        if active == 10 {
            return workers * 5;
        }
    }
    expert_tasks(counts, tiles, workers, tasks)
}

#[test]
fn single_waves_cover_both_projections() {
    let mut counts = [0; 256];
    for i in 0..10 {
        counts[i * 27] = 1;
    }
    for workers in [4, 8, 16, 32] {
        for tiles in [48, 256] {
            let mut jobs = [0; 256];
            assert_eq!(single_waves(&counts, tiles, workers, &mut jobs), 5 * workers);
            assert_eq!(jobs.iter().sum::<u32>(), 5 * workers);
            for (&count, &parts) in counts.iter().zip(&jobs) {
                assert_eq!(parts == 0, count == 0);
                if parts != 0 {
                    assert_eq!(tiles % parts, 0);
                }
            }
        }
    }
    counts[255] = 2;
    let mut jobs = [0; 256];
    let mut original = jobs;
    assert_eq!(single_waves(&counts, 48, 32, &mut jobs),
               expert_tasks(&counts, 48, 32, &mut original));
    assert_eq!(jobs, original);
}

#[test]
fn single_wave_ideal_makespan() {
    // Scheduling model only: identical workers, one time unit per 16 rows,
    // no launch, memory or synchronization costs.
    fn finish(parts: &[u32], tiles: u32) -> u32 {
        let mut workers = [0; 32];
        for &n in parts {
            for i in 0..n {
                let worker = workers.iter_mut().min().unwrap();
                *worker += (i + 1) * tiles / n - i * tiles / n;
            }
        }
        *workers.iter().max().unwrap()
    }

    let counts = [1; 10];
    for (tiles, baseline, equal) in [(256, 87, 80), (48, 16, 15)] {
        let mut jobs = [0; 10];
        assert_eq!(expert_tasks(&counts, tiles, 32, &mut jobs), 260);
        assert_eq!(finish(&jobs, tiles), baseline);
        assert_eq!(single_waves(&counts, tiles, 32, &mut jobs), 160);
        assert_eq!(finish(&jobs, tiles), equal);
        assert_eq!(equal * 32, tiles * 10);
    }
}

// Decode experiment: a shared weight read costs five units, each column one.
// At most 80 routes, so the same 20-bit reciprocal as expert_tasks is exact.
#[cfg(test)]
fn weighted_decode(counts: &[i64], tiles: u32, workers: u32, tasks: &mut [u32]) -> u32 {
    let cost = |n: i64| if n == 0 { 0 } else { n as u32 + 5 };
    let total: u32 = counts.iter().map(|&n| cost(n)).sum();
    assert!(total <= 480 && workers <= 256);
    let slope = (workers << 23) / total.max(1);
    let mut jobs = 0;
    for (&n, out) in counts.iter().zip(tasks) {
        *out = ((cost(n) * slope + ((1 << 20) - 1)) >> 20).min(tiles);
        jobs += *out;
    }
    jobs
}

#[test]
fn weighted_decode_matches_exact_division() {
    for active in 10..=80 {
        let mut counts = [0i64; 256];
        for i in 0..80 {
            counts[(i % active) * 3] += 1;
        }
        for workers in [1, 4, 16, 32, 256] {
            for tiles in [48, 256] {
                let mut parts = [0; 256];
                let jobs = weighted_decode(&counts, tiles, workers, &mut parts);
                assert_eq!(jobs, parts.iter().sum::<u32>());
                for (n, p) in counts.into_iter().zip(parts) {
                    let expected = if n == 0 {
                        0
                    } else {
                        ((n as u32 + 5) * workers * 8).div_ceil(80 + 5 * active as u32)
                    };
                    assert_eq!(p, expected.min(tiles));
                }
            }
        }
    }
}

// Retain fine-grained work at the end of the shared queue. Round up
// separately for each expert so no non-empty route can disappear.
fn taper(tasks: &mut [u32], total: u32) -> u32 {
    let mut done = 0;
    let mut jobs = 0;
    for parts in tasks {
        let divisor = if done * 2 < total {
            4
        } else if done * 4 < total * 3 {
            2
        } else {
            1
        };
        done += *parts;
        *parts = parts.div_ceil(divisor);
        jobs += *parts;
    }
    jobs
}

/// # Safety
/// Pass the worker-local array and result from qrox_nano_tasks unchanged.
/// Each task count is bounded by 256 tiles across at most 512 experts.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_taper(tasks: *mut u32, experts: usize, total: u32) -> u32 {
    if !(1..=512).contains(&experts) {
        return 0;
    }
    taper(
        unsafe { core::slice::from_raw_parts_mut(tasks, experts) },
        total,
    )
}

#[test]
fn tapered_decode_covers_every_tile() {
    let mut counts = [0i64; 128];
    for i in 0..80 {
        counts[(i * 31) % 37 * 3] += 1;
    }
    for workers in [1, 4, 32, 256] {
        for rows in [768, 4096] {
            let mut jobs = [0u32; 128];
            let initial = expert_tasks(&counts, rows / 16, workers, &mut jobs);
            let old = jobs;
            let total = unsafe { qrox_nano_taper(jobs.as_mut_ptr(), jobs.len(), initial) };
            assert_eq!(total, jobs.iter().sum::<u32>());
            assert!(total < initial || workers == 1 || workers == 4);
            for (i, &n) in jobs.iter().enumerate() {
                assert_eq!(n == 0, counts[i] == 0);
                assert!(n <= old[i]);
                let mut end = 0;
                for part in 0..n {
                    assert_eq!(end, part * (rows / 16) / n);
                    let next = (part + 1) * (rows / 16) / n;
                    assert!(next > end);
                    end = next;
                }
                assert_eq!(end, if n == 0 { 0 } else { rows / 16 });
            }
        }
    }
}

/// Partition one routed projection into contiguous groups of 16 output rows.
/// A popular expert gets proportionally more tasks. Each task processes all
/// tokens routed to its rows, so weights never migrate between workers.
fn expert_tasks(counts: &[i64], tiles: u32, workers: u32, tasks: &mut [u32]) -> u32 {
    let total = counts.iter().map(|&v| v as u64).sum::<u64>().max(1);
    if total <= 1023 {
        // With <= 10 routes per token, decode fits a 20-bit fraction.
        // As below, total^2 < 2^20 and (8 * 256 + 1) * 2^20 fits u32.
        let slope = (workers << 23) / total as u32;
        let mut end = 0;
        for (&count, task) in counts.iter().zip(tasks) {
            let parts = (count as u32 * slope + ((1 << 20) - 1)) >> 20;
            *task = parts.min(tiles);
            end += *task;
        }
        return end;
    }
    if total <= 65535 {
        // Floor the slope once, then round each product up. Truncation
        // loses < total / 2^32, less than the smallest nonzero fraction
        // 1 / total. Exact integer quotients also round back to themselves.
        // The largest intermediate is (8 * 256 + 1) * 2^32 - 1.
        let slope = ((workers as u64) << 35) / total;
        let mut end = 0;
        for (&count, task) in counts.iter().zip(tasks) {
            let parts = ((count as u64 * slope + u32::MAX as u64) >> 32) as u32;
            *task = parts.min(tiles);
            end += *task;
        }
        return end;
    }
    divide_tasks(counts, tiles, workers, tasks, total)
}

fn divide_tasks(counts: &[i64], tiles: u32, workers: u32, tasks: &mut [u32], total: u64) -> u32 {
    let mut end = 0;
    for (&count, task) in counts.iter().zip(tasks) {
        let parts = if count == 0 {
            0
        } else {
            (count as u64 * 8 * workers as u64)
                .div_ceil(total)
                .min(tiles as u64) as u32
        };
        *task = parts;
        end += parts;
    }
    end
}

// A single-route expert gets fewer, longer row ranges. Visit these first
// while preserving the order of the ranges within each expert.
fn decode_order(counts: &[i64], order: &mut [u16]) -> usize {
    let mut starts = [0usize; 9];
    for &n in counts {
        let Some(slot) = starts.get_mut(n as usize) else {
            return 0;
        };
        *slot += 1;
    }
    let mut len = 0;
    for start in &mut starts[1..] {
        let size = *start;
        *start = len;
        len += size;
    }
    for (a, &n) in counts.iter().enumerate() {
        if n != 0 {
            let Some(pos) = starts.get_mut(n as usize) else {
                return 0;
            };
            let Some(dest) = order.get_mut(*pos) else {
                return 0;
            };
            *dest = a as u16;
            *pos += 1;
        }
    }
    len
}

/// # Safety
/// counts and order are disjoint arrays of experts entries. The caller
/// uses the original queue if any route count exceeds the decode width.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_order(
    counts: *const i64,
    order: *mut u16,
    experts: usize,
) -> usize {
    if !(1..=512).contains(&experts) {
        return 0;
    }
    let counts = unsafe { core::slice::from_raw_parts(counts, experts) };
    decode_order(counts, unsafe {
        core::slice::from_raw_parts_mut(order, experts)
    })
}

#[test]
fn decode_order_fallback() {
    for invalid in [-1, 9, i64::MAX] {
        let counts = [1, invalid, 4];
        let mut order = [u16::MAX; 3];
        assert_eq!(
            unsafe { qrox_nano_order(counts.as_ptr(), order.as_mut_ptr(), 3) },
            0
        );
        assert_eq!(order, [u16::MAX; 3]);
    }
}

#[test]
fn decode_order_preserves_active_experts() {
    extern crate std;
    for shift in 0..9 {
        let counts = core::array::from_fn::<_, 512, _>(|i| ((i * 7 + shift) % 9) as i64);
        let mut order = [u16::MAX; 512];
        let len = decode_order(&counts, &mut order);
        let mut want = (0..512u16)
            .filter(|&i| counts[i as usize] > 0)
            .collect::<std::vec::Vec<_>>();
        want.sort_by_key(|&i| counts[i as usize]);
        assert_eq!(&order[..len], want.as_slice());
        assert!(order[len..].iter().all(|&x| x == u16::MAX));
    }
}

#[test]
fn nano_task_rounding() {
    for total in (1..=2048).chain([32767, 65534, 65535, 65536, 65537, i32::MAX as i64]) {
        for workers in [1, 4, 7, 32, 63, 128, 255, 256] {
            for c in [0, 1, total / 3, total / 2, total - 1, total] {
                let counts = [c, total - c, 0];
                let mut got = [99; 3];
                let mut expected = [0; 3];
                let n = expert_tasks(&counts, 256, workers, &mut got);
                assert_eq!(
                    n,
                    divide_tasks(&counts, 256, workers, &mut expected, total as u64)
                );
                assert_eq!(got, expected);
            }
        }
    }
}

#[test]
#[ignore = "Nano scheduling only, nanoseconds per worker and projection"]
fn nano_profile_tasks() {
    extern crate std;
    use std::{hint::black_box, time::Instant};
    for width in [1, 8, 128] {
        let mut inputs = [[0i64; 512]; 64];
        let mut seed = 17u32;
        for row in &mut inputs {
            for _ in 0..width * 10 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                row[(seed >> 23) as usize] += 1;
            }
        }
        let mut samples = [[0u128; 15]; 2];
        let mut out = [0; 512];
        for repeat in 0..16 {
            for path in [repeat % 2, 1 - repeat % 2] {
                let start = Instant::now();
                for _ in 0..64 {
                    for counts in &inputs {
                        let counts = black_box(counts);
                        let workers = black_box(32);
                        let tiles = black_box(48);
                        black_box(if path == 0 {
                            let total = counts.iter().map(|&v| v as u64).sum::<u64>().max(1);
                            divide_tasks(counts, tiles, workers, &mut out, total)
                        } else {
                            expert_tasks(counts, tiles, workers, &mut out)
                        });
                        black_box(&out);
                    }
                }
                if repeat > 0 {
                    samples[path][repeat - 1] = start.elapsed().as_nanos() / 4096;
                }
            }
        }
        for s in &mut samples {
            s.sort_unstable();
        }
        std::println!(
            "width={width} divide_ns={} fixed_ns={}",
            samples[0][7],
            samples[1][7]
        );
    }
}

/// # Safety
/// counts and tasks are disjoint arrays of experts entries. Counts are
/// nonnegative routed token counts (at most i32::MAX). tasks is worker-local.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_tasks(
    counts: *const i64,
    tasks: *mut u32,
    experts: usize,
    rows: u32,
    workers: u32,
) -> u32 {
    if !(1..=512).contains(&experts) || !matches!(rows, 768 | 4096) || !(1..=256).contains(&workers)
    {
        return 0;
    }
    expert_tasks(
        core::slice::from_raw_parts(counts, experts),
        rows / 16,
        workers,
        core::slice::from_raw_parts_mut(tasks, experts),
    )
}

#[test]
fn nano_task_coverage() {
    for workers in [1, 2, 4, 32, 256] {
        for tiles in [48, 256] {
            for active in [0, 1, 8, 127, 512] {
                let counts: [i64; 512] = core::array::from_fn(|i| {
                    if i >= active {
                        0
                    } else if i == 0 {
                        4096
                    } else {
                        1 + (i % 13) as i64
                    }
                });
                let mut tasks = [u32::MAX; 512];
                let n = expert_tasks(&counts, tiles, workers, &mut tasks);
                assert_eq!(n, tasks.iter().sum::<u32>());
                assert!(n <= 8 * workers + active as u32);
                let mut reduced = tasks;
                let jobs = taper(&mut reduced, n);
                assert_eq!(jobs, reduced.iter().sum::<u32>());
                for (&before, &after) in tasks.iter().zip(&reduced) {
                    assert_eq!(before == 0, after == 0);
                    assert!(after <= before);
                }
                for (&count, &parts) in counts.iter().zip(&tasks) {
                    assert_eq!(parts == 0, count == 0);
                    let mut cursor = 0;
                    for p in 0..parts {
                        assert_eq!(p * tiles / parts, cursor);
                        let next = (p + 1) * tiles / parts;
                        assert!(next > cursor);
                        cursor = next;
                    }
                    assert_eq!(cursor, if count == 0 { 0 } else { tiles });
                }
            }
        }
    }
}

/// Count exact zeros at scalar, half-block and whole-block granularity.
///
/// # Safety
/// x points to 128 initialized Q8_0 blocks. counts points to three
/// initialized, exclusive u64 counters disjoint from x.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_zeros(x: *const Block, counts: *mut u64) {
    let mut totals = [0u64; 3];
    for block in core::slice::from_raw_parts(x, 128) {
        let a = &block.values;
        totals[0] += a.iter().filter(|&&v| v == 0).count() as u64;
        totals[1] += (a[..16] == [0; 16]) as u64 + (a[16..] == [0; 16]) as u64;
        totals[2] += (*a == [0; 32]) as u64;
    }
    for (i, v) in totals.iter().enumerate() {
        *counts.add(i) += v;
    }
}

#[test]
fn zero_counts_respect_block_boundaries() {
    let mut x = [Block {
        scale: [0, 60],
        values: [0; 32],
    }; 128];
    x[0].values[15] = 1;
    x[0].values[16] = -1;
    x[127].values[31] = -128;
    let mut counts = [0; 3];
    for n in 1..=2 {
        unsafe { qrox_nano_zeros(x.as_ptr(), counts.as_mut_ptr()) };
        assert_eq!(counts, [4093 * n, 253 * n, 126 * n]);
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi"
))]
#[test]
#[ignore = "synthetic Nano expert timing"]
fn profile_experts() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    #[inline(never)]
    fn run<const K: usize, const MODE: u8>(w: &[u8], x: &[Block], out: &mut [f32]) {
        for (weights, y) in w.chunks_exact(16 * K * 17).zip(out.chunks_exact_mut(16)) {
            tile::<K, MODE>(weights, x, y);
        }
    }
    fn compare<const K: usize>(rows: usize, experts: usize) {
        let n = rows * experts;
        let mut w = vec![0u8; n * K * 17];
        for (i, b) in w.chunks_exact_mut(17).enumerate() {
            b[0] = 115 + (i % 16) as u8;
            for (j, v) in b[1..].iter_mut().enumerate() {
                *v = (i * 71 + j * 149) as u8;
            }
        }
        let x = core::array::from_fn::<_, K, _>(|k| Block {
            scale: 0x2600u16.to_le_bytes(),
            values: core::array::from_fn(|i| (i * 31 + k * 83) as i8),
        });
        let mut data = vec![0u8; w.len()];
        let start = Instant::now();
        for (src, dst) in w.chunks_exact(K * 272).zip(data.chunks_exact_mut(K * 272)) {
            assert!(packed::pack16(src, dst));
        }
        let pack_ms = start.elapsed().as_secs_f64() * 1000.;
        if experts == 32 {
            let mut times = [Vec::new(), Vec::new()];
            for r in 0..8 {
                for mode in [r % 2, 1 - r % 2] {
                    let start = Instant::now();
                    for (src, dst) in w.chunks_exact(K * 272).zip(data.chunks_exact_mut(K * 272)) {
                        assert!(if mode == 0 {
                            packed::scalar_pack(src, dst)
                        } else {
                            packed::pack16(src, dst)
                        });
                    }
                    black_box(&data);
                    times[mode].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
            let [old, new] = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                (v[3] + v[4]) / 2.
            });
            println!(
                "pack16 K={K} MiB={} scalar_ms={old:.3} simd_ms={new:.3} ratio={:.3}",
                w.len() >> 20,
                old / new
            );
        }
        let mut outputs = core::array::from_fn::<_, 10, _>(|_| vec![f32::NAN; n]);
        let mut times = core::array::from_fn::<_, 10, _>(|_| Vec::new());
        for r in 0..30 {
            for i in (0..10).map(|j| (r + j) % 10) {
                let start = Instant::now();
                match i {
                    0 => run::<K, 0>(&w, &x, &mut outputs[i]),
                    1 => run::<K, 1>(&w, &x, &mut outputs[i]),
                    2 => run::<K, 2>(&w, &x, &mut outputs[i]),
                    4 => run::<K, 3>(&w, &x, &mut outputs[i]),
                    6..=9 => {
                        for (src, dst) in w
                            .chunks_exact(16 * K * 17)
                            .zip(outputs[i].chunks_exact_mut(16))
                        {
                            match i {
                                6 => raw4::panel::<K, 0>(src, &x, dst),
                                7 => raw4::panel::<K, 1>(src, &x, dst),
                                8 => raw4::panel::<K, 2>(src, &x, dst),
                                _ => raw4::panel::<K, 3>(src, &x, dst),
                            }
                        }
                    }
                    5 => {
                        for (src, dst) in w.chunks(16 * K * 17).zip(outputs[i].chunks_mut(16)) {
                            unsafe {
                                black_box(qrox_rust_mxfp4)(
                                    src.as_ptr(),
                                    x.as_ptr(),
                                    dst.as_mut_ptr(),
                                    dst.len(),
                                    K,
                                );
                            }
                        }
                    }
                    _ => {
                        // Same ABI as the CPU repack backend, 32 workers
                        // sharing rows (round worker boundaries to 16).
                        let chunk = (rows / 32).next_multiple_of(16);
                        for (src, dst) in data
                            .chunks(chunk * K * 17)
                            .zip(outputs[i].chunks_mut(chunk))
                        {
                            assert!(unsafe {
                                black_box(packed::qrox_nano_packed_mv)(
                                    src.as_ptr(),
                                    x.as_ptr(),
                                    dst.as_mut_ptr(),
                                    dst.len(),
                                    K,
                                )
                            });
                        }
                    }
                }
                black_box(&outputs[i]);
                if r >= 6 {
                    times[i].push(start.elapsed().as_nanos());
                }
            }
        }
        assert!(outputs[0]
            .iter()
            .zip(&outputs[1])
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        assert_eq!(outputs[1], outputs[2]);
        assert!(outputs[1]
            .iter()
            .zip(&outputs[3])
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(outputs[0]
            .iter()
            .zip(&outputs[4])
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(outputs[0]
            .iter()
            .zip(&outputs[5])
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        for v in &outputs[6..] {
            assert!(outputs[0]
                .iter()
                .zip(v)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        let [old, bias, quad, packed, raw4, ffi, base, neg, linear, rows_pf] =
            times.map(|mut t| {
                t.sort_unstable();
                (t[11] + t[12]) as f64 / (2 * n) as f64
            });
        println!("prefetch K={K} experts={experts} ns/row base={base:.2} neg={neg:.2} linear={linear:.2} rows={rows_pf:.2}");
        println!(
            "MXFP4 K={K} experts={experts} ns/row old={old:.1} bias={bias:.1} quad={quad:.1} packed={packed:.1} pack_ms={pack_ms:.2} speedup_vs_bias={:.3} raw4={raw4:.1} raw_speedup={:.3} ffi={ffi:.1} active_raw4={}",
            bias / packed, bias / raw4, use_raw4()
        );
    }
    for experts in [1, 32] {
        compare::<24>(4096, experts);
        compare::<128>(768, experts);
    }
}
#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi"
))]
#[test]
#[ignore = "synthetic routed Nano projection, wall time including worker synchronization"]
fn profile_routed() {
    extern crate std;
    use std::{hint::black_box, println, sync::Barrier, thread, time::Instant, vec, vec::Vec};
    let threads = thread::available_parallelism().unwrap().get().min(4);
    // Replay one partition per worker, or serialize multiple logical
    // partitions per worker to measure the cost of small calls on CI.
    let parts = if std::env::var_os("QROX_PROFILE_SPLIT32").is_some() {
        32
    } else {
        threads
    };
    let paired = std::env::var_os("QROX_PROFILE_PAIR").is_some();
    let order = move |round: usize| {
        let (start, len) = if paired { (6, 4) } else { (0, 8) };
        (0..len).map(move |i| start + (round + i) % len)
    };
    for (k, rows) in [(24usize, 4096usize), (128, 768)] {
        let bytes = rows * k * 17;
        let mut raw = vec![0u8; 68 * bytes];
        for (i, g) in raw.chunks_exact_mut(17).enumerate() {
            for (j, q) in g.iter_mut().enumerate() {
                *q = if j != 0 {
                    (i * 71 + j * 113) as u8
                } else {
                    115 + ((i + j) % 16) as u8
                };
            }
        }
        let mut weights = vec![0u8; raw.len()];
        for (src, dst) in raw
            .chunks_exact(272 * k)
            .zip(weights.chunks_exact_mut(272 * k))
        {
            assert!(packed::pack16(src, dst));
        }
        let x: Vec<_> = (0..8 * k)
            .map(|i| Block {
                scale: 0x3000u16.to_le_bytes(),
                values: core::array::from_fn(|j| (i * 17 + j * 41) as i8),
            })
            .collect();
        for (label, singles, pairs, shared) in [
            ("single", 10, 0, 0),
            ("pairs", 0, 40, 0),
            ("mixed", 56, 12, 0),
            ("shared", 0, 0, 10),
        ] {
            if (paired && pairs == 0) || (!paired && label == "pairs") {
                continue;
            }
            // Time all input rows on one worker separately, including every
            // DOWN expert even when several tokens select the same weights.
            let inputs = if pairs + shared == 0 { 1 } else { 8 } * if k == 128 { 10 } else { 1 };
            let mut scratch = vec![0u8; 42 * k * inputs];
            for (i, row) in scratch.chunks_exact_mut(42 * k).enumerate() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        x.as_ptr().add(i % 8 * k),
                        row.as_mut_ptr().cast::<Block>(),
                        k,
                    );
                }
            }
            let start = Instant::now();
            for _ in 0..500 {
                for row in scratch.chunks_exact_mut(42 * k) {
                    unsafe {
                        assert!(packed::qrox_nano_prepare(
                            black_box(row.as_mut_ptr().cast()),
                            k
                        ));
                    }
                }
                black_box(&scratch);
            }
            let prep_us = start.elapsed().as_secs_f64() * 1e6 / 500.;
            let sync = Barrier::new(threads + 1);
            let mut runs = core::array::from_fn::<_, 10, _>(|_| Vec::new());
            let mut counts = [0i64; 256];
            counts[..singles].fill(1);
            counts[singles..singles + pairs].fill(2);
            counts[singles + pairs..singles + pairs + shared].fill(8);
            thread::scope(|scope| {
                for tid in 0..threads {
                    let (sync, x, w, raw) = (&sync, &x, &weights, &raw);
                    scope.spawn(move || {
                        let mut out = vec![0f32; 8 * rows];
                        let xs = core::array::from_fn::<_, 8, _>(|i| x[k * i..].as_ptr());
                        // Isolate projection time. Quantization and preparation are excluded.
                        let mut storage = vec![0u8; 8 * k * 42];
                        let base = storage.as_mut_ptr();
                        let prepared = core::array::from_fn::<_, 8, _>(|i| unsafe {
                            let p = base.add(i * k * 42).cast::<Block>();
                            core::ptr::copy_nonoverlapping(xs[i], p, k);
                            assert!(packed::qrox_nano_prepare(p, k));
                            p.cast_const()
                        });
                        let mut packed_out = vec![0f32; 8 * rows];
                        let base = packed_out.as_mut_ptr();
                        let ys = core::array::from_fn::<_, 8, _>(|i| unsafe { base.add(rows * i) });
                        for round in 0..40 {
                            for mode in order(round) {
                                sync.wait();
                                for worker in (tid..parts).step_by(threads) {
                                    let mut spans = [route::Span::default(); 80];
                                    let jobs = if matches!(mode, 4 | 7 | 9) {
                                        unsafe {
                                            route::qrox_nano_route(
                                                black_box(counts.as_ptr()),
                                                counts.len(),
                                                rows,
                                                worker,
                                                parts,
                                                spans.as_mut_ptr(),
                                            ) as usize
                                        }
                                    } else {
                                        singles + pairs + shared
                                    };
                                    for job in 0..jobs {
                                        let (i, first, n) = if matches!(mode, 4 | 7 | 9) {
                                            let s = spans[job];
                                            (
                                                s.expert as usize,
                                                s.start as usize,
                                                (s.end - s.start) as usize,
                                            )
                                        } else {
                                            let id = if rows == 768 && parts == 32 {
                                                (worker + job + 1) % parts
                                            } else {
                                                worker
                                            };
                                            let edge = |j: usize| {
                                                ((j * rows / parts).div_ceil(16) * 16).min(rows)
                                            };
                                            let first = edge(id);
                                            (job, first, edge(id + 1) - first)
                                        };
                                        let p = w[bytes * i + first * k * 17..].as_ptr();
                                        let cols = if i < singles {
                                            1
                                        } else if i < singles + pairs {
                                            2
                                        } else {
                                            8
                                        };
                                        if mode == 2 {
                                            // Raw qrox uses 16-row output tiles, including for 8 columns.
                                            let offset = bytes * i + first * k * 17;
                                            for (tile, dst) in raw[offset..offset + n * k * 17]
                                                .chunks_exact(272 * k)
                                                .zip(out.chunks_exact_mut(cols * 16))
                                            {
                                                if cols == 1 {
                                                    matvec(tile, &x[..k], dst);
                                                } else {
                                                    unsafe {
                                                        qrox_mxfp4_batch(
                                                            tile.as_ptr(),
                                                            xs.as_ptr(),
                                                            dst.as_mut_ptr(),
                                                            16,
                                                            k,
                                                            cols,
                                                        );
                                                    }
                                                }
                                            }
                                            black_box(&out);
                                            continue;
                                        }
                                        let step = if mode == 0 {
                                            1
                                        } else if mode == 5 {
                                            cols
                                        } else {
                                            cols.min(4)
                                        };
                                        for c in (0..cols).step_by(step) {
                                            unsafe {
                                                if mode >= 8 && step == 2 {
                                                    assert!(packed::dispatch::<true, true>(
                                                        p,
                                                        prepared[c..].as_ptr(),
                                                        ys[c..].as_ptr(),
                                                        n,
                                                        k,
                                                        step,
                                                    ));
                                                } else if mode == 3 || mode == 5 {
                                                    assert!(packed::qrox_nano_prepared(
                                                        p,
                                                        prepared[c..].as_ptr(),
                                                        ys[c..].as_ptr(),
                                                        n,
                                                        k,
                                                        step,
                                                    ));
                                                } else if mode >= 6 && step == 1 {
                                                    assert!(packed::qrox_nano_stream_span(
                                                        p,
                                                        xs[c],
                                                        ys[c],
                                                        n,
                                                        k,
                                                        if pairs + shared == 0 { 1 } else { 8 }
                                                    ));
                                                } else if step == 1 {
                                                    packed::qrox_nano_packed_mv(
                                                        p, xs[c], ys[c], n, k,
                                                    );
                                                } else {
                                                    packed::qrox_nano_packed_batch(
                                                        p,
                                                        xs[c..].as_ptr(),
                                                        ys[c..].as_ptr(),
                                                        n,
                                                        k,
                                                        step,
                                                    );
                                                }
                                            }
                                            black_box(&packed_out);
                                        }
                                    }
                                }
                                sync.wait();
                            }
                        }
                    });
                }
                for round in 0..40 {
                    for mode in order(round) {
                        let start = Instant::now();
                        sync.wait();
                        sync.wait();
                        if round >= 8 {
                            runs[mode].push(start.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                }
            });
            if paired {
                for (name, base, next) in [("split", 6, 8), ("ranges", 7, 9)] {
                    let median = |v: &mut Vec<f64>| {
                        v.sort_by(f64::total_cmp);
                        (v[15] + v[16]) / 2.
                    };
                    let old = median(&mut runs[base]);
                    let new = median(&mut runs[next]);
                    println!("routed_pair K={k} workers={threads} parts={parts} {label} {name} raw_ms={old:.3} prepared_hint_ms={new:.3} prep_serial_us={prep_us:.2} ratio={:.3}",old/new);
                }
                continue;
            }
            let [mv, batch, raw, ready, ranges, wide, stream, combined, _, _] =
                runs.map(|mut v| {
                    if v.is_empty() {
                        return 0.;
                    }
                    v.sort_by(f64::total_cmp);
                    (v[15] + v[16]) / 2.
                });
            println!("routed K={k} workers={threads} parts={parts} {label} mv={mv:.3}ms batch={batch:.3}ms raw={raw:.3}ms ready={ready:.3}ms ranges={ranges:.3}ms wide={wide:.3}ms stream={stream:.3}ms combined={combined:.3}ms ranges/combined={:.3} batch/stream={:.3} ready/wide={:.3} batch/ranges={:.3} prep_serial={prep_us:.2}us batch/ready={:.3} raw/ready={:.3}",ranges/combined,batch/stream,ready/wide,batch/ranges,batch/ready,raw/ready);
        }
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi"
))]
#[test]
#[ignore = "synthetic shared expert timing"]
fn profile_raw_batch() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec};
    #[inline(never)]
    unsafe fn run<const N: usize, const K: usize, const NEW: bool>(
        w: *const u8,
        x: *const *const Block,
        y: *mut f32,
    ) {
        if NEW {
            raw4::batch::<N, K>(w, x, y, 16)
        } else {
            batch_generic::<N, K>(w, x, y, 16)
        }
    }
    fn compare<const N: usize, const K: usize>(experts: usize) {
        let rows = 98304 / K * experts;
        let mut weights = vec![0u8; rows * K * 17];
        for (i, b) in weights.chunks_exact_mut(17).enumerate() {
            b[0] = 115 + (i % 16) as u8;
            for (j, v) in b[1..].iter_mut().enumerate() {
                *v = (i * 71 + j * 149) as u8;
            }
        }
        let xs: [[Block; K]; N] = core::array::from_fn(|c| {
            core::array::from_fn(|k| Block {
                scale: (0x2400u16 + ((c * 113 + k * 31) % 1024) as u16).to_le_bytes(),
                values: core::array::from_fn(|i| (i * 31 + k * 83 + c * 59) as i8),
            })
        });
        let ptrs = xs.each_ref().map(|x| x.as_ptr());
        let modes = if N > 4 { 4 } else { 3 };
        let mut out = core::array::from_fn::<_, 4, _>(|_| vec![0f32; rows * N]);
        let mut samples = [[0.; 9]; 4];
        let reps = 32 / experts;
        for round in 0..11 {
            for j in 0..modes {
                let mode = (round + j) % modes;
                let start = Instant::now();
                for _ in 0..reps {
                    for (w, y) in weights
                        .chunks_exact(16 * K * 17)
                        .zip(out[mode].chunks_exact_mut(16 * N))
                    {
                        unsafe {
                            if mode == 0 {
                                run::<N, K, false>(w.as_ptr(), ptrs.as_ptr(), y.as_mut_ptr())
                            } else if mode == 1 {
                                run::<N, K, true>(w.as_ptr(), ptrs.as_ptr(), y.as_mut_ptr())
                            } else {
                                let batch = black_box(
                                    qrox_mxfp4_batch
                                        as unsafe extern "C" fn(_, _, _, usize, usize, usize),
                                );
                                if mode == 2 {
                                    batch(w.as_ptr(), ptrs.as_ptr(), y.as_mut_ptr(), 16, K, N);
                                } else {
                                    batch(w.as_ptr(), ptrs.as_ptr(), y.as_mut_ptr(), 16, K, 4);
                                    let tail = y.as_mut_ptr().add(64);
                                    if N == 5 {
                                        black_box(
                                            qrox_rust_mxfp4
                                                as unsafe extern "C" fn(_, _, _, usize, usize),
                                        )(
                                            w.as_ptr(), ptrs[4], tail, 16, K
                                        );
                                    } else {
                                        batch(w.as_ptr(), ptrs.as_ptr().add(4), tail, 16, K, N - 4);
                                    }
                                }
                            }
                        }
                    }
                    black_box(&out[mode]);
                }
                if round >= 2 {
                    samples[mode][round - 2] =
                        start.elapsed().as_secs_f64() * 1e9 / (rows * reps * N) as f64;
                }
            }
            if round == 0 {
                for candidate in &out[1..modes] {
                    for (a, b) in out[0].iter().zip(candidate) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
        let [old, new, ffi, split] = samples.map(|mut t| {
            t.sort_unstable_by(f64::total_cmp);
            t[4]
        });
        if N > 4 {
            println!("raw_join N={N} K={K} experts={experts} split={split:.2} joined={ffi:.2} ratio={:.3}",split/ffi);
        }
        println!("raw_batch N={N} K={K} experts={experts} ns/output old={old:.2} raw4={new:.2} speedup={:.3} ffi={ffi:.2} ffi_speedup={:.3} active_raw4={}",old/new,old/ffi,use_raw4());
    }
    fn shapes<const N: usize>() {
        for experts in [1, 32] {
            compare::<N, 24>(experts);
            compare::<N, 128>(experts);
        }
    }
    shapes::<2>();
    shapes::<3>();
    shapes::<4>();
    shapes::<5>();
    shapes::<6>();
    shapes::<7>();
    shapes::<8>();
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "dotprod"))]
#[test]
#[ignore = "synthetic ARM MXFP4 projection"]
fn profile_arm_pairs() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec};
    fn compare<const K: usize>(rows: usize) {
        let mut w = vec![0u8; rows * K * 17];
        for (i, b) in w.chunks_exact_mut(17).enumerate() {
            b[0] = 115 + (i % 16) as u8;
            for (j, v) in b[1..].iter_mut().enumerate() {
                *v = (i * 71 + j * 149) as u8;
            }
        }
        let x = core::array::from_fn::<_, K, _>(|k| Block {
            scale: (0x2600u16 + k as u16).to_le_bytes(),
            values: core::array::from_fn(|i| (i * 31 + k * 83) as i8),
        });
        let mut y = [vec![0.; rows], vec![0.; rows]];
        let mut ns = [[0u128; 15]; 2];
        for r in 0..16 {
            for m in [r % 2, 1 - r % 2] {
                let start = Instant::now();
                for _ in 0..8 {
                    if m == 0 {
                        tile::<K, 0>(black_box(&w), black_box(&x), black_box(&mut y[m]));
                    } else {
                        tile::<K, 1>(black_box(&w), black_box(&x), black_box(&mut y[m]));
                    }
                }
                if r > 0 {
                    ns[m][r - 1] = start.elapsed().as_nanos();
                }
            }
            assert!(y[0]
                .iter()
                .zip(&y[1])
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
        let [old, new] = ns.map(|mut times| {
            times.sort_unstable();
            times[7] as f64 / (8 * rows) as f64
        });
        println!(
            "ARM K={K} ns/row original={old:.1} paired={new:.1} ratio={:.3}",
            old / new
        );
    }
    compare::<24>(4096);
    compare::<128>(768);
}
