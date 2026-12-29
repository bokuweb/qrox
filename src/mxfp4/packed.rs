//! 16 rows per tile, with each output row assigned to one VNNI lane.

/// Keep every GGUF byte, moving the scales of each group to its end.
pub fn pack16(src: &[u8], dst: &mut [u8]) -> bool {
    if src.len() != dst.len() || !matches!(src.len(), 6528 | 34816) {
        return false;
    }
    let stride = src.len() / 16;
    for (r, row) in src.chunks_exact(stride).enumerate() {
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
