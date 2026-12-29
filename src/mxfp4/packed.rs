//! 16 rows per tile, with each output row assigned to one VNNI lane.

/// Keep every GGUF byte, moving the scales of each group to its end.
pub fn pack16(src: &[u8], dst: &mut [u8]) -> bool {
    if src.len() != dst.len() || !matches!(src.len(), 6528 | 34816) {
        return false;
    }
    let stride = src.len() / 16;
    for (r, row) in src.chunks_exact(stride).take(16).enumerate() {
        for (b, group) in row.chunks_exact(17).zip(dst.chunks_exact_mut(272)) {
            group[256 + r] = b[0];
            for j in 0..4 {
                let index = 64 * j + 4 * r;
                group[index..index + 4].copy_from_slice(&b[1 + 4 * j..5 + 4 * j]);
            }
        }
    }
    true
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
))]
#[inline(always)]
pub(super) fn dot16(w: &[u8], x: &[super::Block], out: &mut [f32]) {
    use super::{Activation, LUT};
    use core::arch::x86_64::*;
    if out.len() != 16 || w.len() / 272 != x.len() {
        return;
    }
    // SAFETY: each group has four complete 64-byte vectors plus 16 scales.
    // The two activation halves each hold four unaligned i32 words.
    unsafe {
        let zero = _mm512_setzero_si512();
        let bias = _mm512_set1_epi8(12);
        let lut = _mm512_add_epi8(
            bias,
            _mm512_broadcast_i32x4(_mm_loadu_si128(LUT.as_ptr().cast())),
        );
        let mut sum = _mm512_setzero_ps();
        for (group, a) in w.chunks_exact(272).zip(x) {
            let mut lo = zero;
            let mut hi = zero;
            let xp = a.values.as_ptr();
            for j in 0..4 {
                let q = _mm512_loadu_si512(group.as_ptr().add(j * 64).cast());
                let l = _mm512_permutexvar_epi8(q, lut);
                let h = _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(q), lut);
                let u = _mm512_set1_epi32(xp.add(j * 4).cast::<i32>().read_unaligned());
                let v = _mm512_set1_epi32(xp.add(j * 4 + 16).cast::<i32>().read_unaligned());
                lo = _mm512_dpbusd_epi32(lo, l, u);
                hi = _mm512_dpbusd_epi32(hi, h, v);
            }
            let ax = _mm256_loadu_si256(xp.cast());
            let c = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(12), ax);
            let corr = _mm512_reduce_add_epi32(_mm512_zextsi256_si512(c));
            let dots = _mm512_sub_epi32(_mm512_add_epi32(lo, hi), _mm512_set1_epi32(corr));
            let e = _mm512_cvtepu8_epi32(_mm_loadu_si128(group.as_ptr().add(256).cast()));
            let normal = _mm512_slli_epi32::<23>(_mm512_sub_epi32(e, _mm512_set1_epi32(1)));
            let tiny = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
            let bits = _mm512_mask_mov_epi32(
                normal,
                _mm512_cmplt_epi32_mask(e, _mm512_set1_epi32(2)),
                tiny,
            );
            let scale = _mm512_mul_ps(_mm512_castsi512_ps(bits), _mm512_set1_ps(a.factor()));
            sum = _mm512_add_ps(sum, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(dots)));
        }
        _mm512_storeu_ps(out.as_mut_ptr(), sum);
    }
}

#[test]
fn byte_layout() {
    for k in [24, 128] {
        let mut src = [0u8; 34816];
        let mut dst = [0u8; 34816];
        let n = k * 272;
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i * 71 + i / 29) as u8;
        }
        assert!(pack16(&src[..n], &mut dst[..n]));
        for i in 0..n {
            let row = i / (17 * k);
            let block = i / 17 % k;
            let j = i % 17;
            let off = if j == 0 {
                256 + row
            } else {
                64 * ((j - 1) / 4) + 4 * row + (j - 1) % 4
            };
            assert_eq!(src[i], dst[272 * block + off]);
        }
        assert!(!pack16(&src[..n - 1], &mut dst[..n - 1]));
    }
}

#[no_mangle]
pub extern "C" fn qrox_nano_pack_available() -> bool {
    cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    ))
}

/// # Safety
/// src and dst must be disjoint, valid buffers of size bytes, dst writable.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_pack(
    src: *const u8,
    dst: *mut u8,
    size: usize,
    k: usize,
) -> bool {
    if !matches!(k, 24 | 128) || size == 0 || size % (272 * k) != 0 {
        return false;
    }
    let input = core::slice::from_raw_parts(src, size);
    let output = core::slice::from_raw_parts_mut(dst, size);
    input
        .chunks_exact(272 * k)
        .zip(output.chunks_exact_mut(272 * k))
        .all(|(s, d)| pack16(s, d))
}

// Portable reference for server integration tests on non-VNNI hosts.
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
)))]
fn dot16(w: &[u8], x: &[super::Block], out: &mut [f32]) {
    use super::{Activation, LUT, SCALES};
    out.fill(0.);
    for (group, a) in w.chunks_exact(272).zip(x) {
        for (r, y) in out.iter_mut().take(16).enumerate() {
            let mut sum = 0i32;
            for j in 0..16 {
                let b = group[64 * (j / 4) + 4 * r + j % 4];
                sum += LUT[usize::from(b & 15)] as i32 * a.values[j] as i32
                    + LUT[usize::from(b >> 4)] as i32 * a.values[j + 16] as i32;
            }
            *y += SCALES[group[256 + r] as usize] * a.factor() * sum as f32;
        }
    }
}

/// # Safety
/// w points to n packed rows of k blocks. x has k Q8_0 blocks and y
/// has exclusive space for n f32 values. All pointers must be aligned.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_packed_mv(
    w: *const u8,
    x: *const super::Block,
    y: *mut f32,
    n: usize,
    k: usize,
) -> bool {
    if !matches!((k, n), (24, 1..=4096) | (128, 1..=768)) || n % 16 != 0 {
        return false;
    }
    let x = core::slice::from_raw_parts(x, k);
    let weights = core::slice::from_raw_parts(w, n * k * 17);
    let out = core::slice::from_raw_parts_mut(y, n);
    for (src, dst) in weights.chunks_exact(k * 272).zip(out.chunks_exact_mut(16)) {
        dot16(src, x, dst);
    }
    true
}

#[test]
fn packed_ffi_matches_raw_rows() {
    use super::Block;
    for k in [24, 128] {
        let mut w = [0u8; 32 * 128 * 17];
        let mut buf = [0u8; 32 * 128 * 17];
        let x = core::array::from_fn::<_, 128, _>(|b| Block {
            scale: 0x2600u16.to_le_bytes(),
            values: core::array::from_fn(|j| (b * 37 + j * 83) as i8),
        });
        let n = 32 * 17 * k;
        for (i, b) in w[..n].chunks_exact_mut(17).enumerate() {
            b[0] = match i / (k * 2) {
                0 => 0,
                1 => 1,
                _ => 105 + (i % 32) as u8,
            };
            for (j, v) in b[1..].iter_mut().enumerate() {
                *v = (i * 37 + j * 13) as u8;
            }
        }
        let mut result = [f32::NAN; 32];
        unsafe {
            assert!(!qrox_nano_pack(w.as_ptr(), buf.as_mut_ptr(), n - 1, k));
            assert!(qrox_nano_pack(w.as_ptr(), buf.as_mut_ptr(), n, k));
            assert!(!qrox_nano_packed_mv(
                buf.as_ptr(),
                x.as_ptr(),
                result.as_mut_ptr(),
                31,
                k
            ));
            assert!(qrox_nano_packed_mv(
                buf.as_ptr(),
                x.as_ptr(),
                result.as_mut_ptr(),
                32,
                k
            ));
        }
        for (row, y) in w[..n].chunks_exact(17 * k).zip(result) {
            assert_eq!(y.to_bits(), super::reference(row, &x[..k]).to_bits());
        }
    }
}
