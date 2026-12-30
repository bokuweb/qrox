//! 16 rows per tile, with each output row assigned to one VNNI lane.

/// Keep every GGUF byte, moving the scales of each group to its end.
pub fn pack16(src: &[u8], dst: &mut [u8]) -> bool {
    if src.len() != dst.len() || !matches!(src.len(), 6528 | 34816) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // Both accepted lengths contain 16 complete rows of 17-byte blocks.
        unsafe {
            transpose(src.as_ptr(), dst.as_mut_ptr(), src.len() / 272);
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    scalar_pack(src, dst)
}

// Load each row's 16 quants together, then transpose four rows of dwords
// into contiguous stores. Each iteration writes one complete 272-byte group.
#[cfg(target_arch = "x86_64")]
unsafe fn transpose(src: *const u8, dst: *mut u8, blocks: usize) {
    use core::arch::x86_64::*;
    let stride = blocks * 17;
    for i in 0..blocks {
        let group = dst.add(272 * i);
        for r in (0..16).step_by(4) {
            let p = src.add(stride * r + 17 * i);
            for j in 0..4 {
                *group.add(256 + r + j) = *p.add(stride * j);
            }
            let a = _mm_loadu_si128(p.add(1).cast());
            let b = _mm_loadu_si128(p.add(1 + stride).cast());
            let c = _mm_loadu_si128(p.add(1 + 2 * stride).cast());
            let d = _mm_loadu_si128(p.add(1 + 3 * stride).cast());
            let ab = _mm_unpacklo_epi32(a, b);
            let cd = _mm_unpacklo_epi32(c, d);
            let ef = _mm_unpackhi_epi32(a, b);
            let gh = _mm_unpackhi_epi32(c, d);
            let y = group.add(4 * r);
            _mm_storeu_si128(y.cast(), _mm_unpacklo_epi64(ab, cd));
            _mm_storeu_si128(y.add(64).cast(), _mm_unpackhi_epi64(ab, cd));
            _mm_storeu_si128(y.add(128).cast(), _mm_unpacklo_epi64(ef, gh));
            _mm_storeu_si128(y.add(192).cast(), _mm_unpackhi_epi64(ef, gh));
        }
    }
}

#[cfg(any(test, not(target_arch = "x86_64")))]
pub(super) fn scalar_pack(src: &[u8], dst: &mut [u8]) -> bool {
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
    if out.len() != 16 || w.len() / 272 != x.len() {
        return;
    }
    unsafe {
        dot_many::<1, false, false, 0>(w, [x.as_ptr()], [out.as_mut_ptr()], 0);
    }
}

#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    )
))]
#[inline]
fn prefetch_limit(w: *const u8, bytes: usize) -> usize {
    // Exclusive bound for issuing four cache-line hints within this worker's span.
    (w as usize) + bytes.saturating_sub(8192 + 255)
}

#[test]
fn prefetch_span() {
    let w = [0u8; 8448];
    let start = w.as_ptr() as usize;
    for bytes in [0, 24 * 272, 8447] {
        assert_eq!(prefetch_limit(w.as_ptr(), bytes), start);
    }
    assert_eq!(prefetch_limit(w.as_ptr(), w.len()), start + 1);
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
))]
#[inline(never)]
unsafe fn local_up(w: *const u8, x: *const super::Block, y: *mut f32, n: usize) {
    const K: usize = 24;
    // Private 1008-byte row: 24 Q8 blocks followed by 24 unaligned Meta entries.
    // Reuse the input correction and scale across every 16-row tile.
    let mut row = core::mem::MaybeUninit::<[u8; K * 42]>::uninit();
    let a = row.as_mut_ptr().cast::<super::Block>();
    core::ptr::copy_nonoverlapping(x, a, K);
    qrox_nano_prepare(a, K);
    let limit = prefetch_limit(w, n * K * 17);
    for i in 0..n / 16 {
        let tile = core::slice::from_raw_parts(w.add(i * 272 * K), 272 * K);
        dot_many::<1, true, false, 8192>(tile, [a], [y.add(i * 16)], limit);
    }
}

/// Single-column projection for contiguous expert ranges, with bounded prefetch.
///
/// # Safety
/// Same buffer lengths, alignment and exclusivity as qrox_nano_packed_mv.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_stream_span(
    w: *const u8,
    x: *const super::Block,
    y: *mut f32,
    n: usize,
    k: usize,
    width: usize,
) -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    ))]
    if option_env!("QROX_PLANE4") == Some("1") && super::use_raw4() {
        return qrox_nano_packed_mv(w, x, y, n, k);
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    ))]
    {
        if !matches!((k, n), (24, 1..=4096) | (128, 1..=768)) || n % 16 != 0 {
            return false;
        }
        if width == 1 && k == 24 && n >= 1024 {
            local_up(w, x, y, n);
            return true;
        }
        let size = n * k * 17;
        let limit = prefetch_limit(w, size);
        for i in 0..n / 16 {
            let tile = core::slice::from_raw_parts(w.add(i * 272 * k), 272 * k);
            dot_many::<1, false, false, 8192>(tile, [x], [y.add(i * 16)], limit);
        }
        true
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    )))]
    {
        let _ = width;
        qrox_nano_packed_mv(w, x, y, n, k)
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
))]
#[inline(always)]
unsafe fn dot_many<const N: usize, const READY: bool, const LOCAL: bool, const DISTANCE: usize>(
    w: &[u8],
    x: [*const super::Block; N],
    out: [*mut f32; N],
    limit: usize,
) {
    unsafe { dot_many_scales::<N, READY, LOCAL, DISTANCE, 0, false>(w, x, out, limit) }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
))]
#[inline(always)]
unsafe fn dot_many_scales<
    const N: usize,
    const READY: bool,
    const LOCAL: bool,
    const DISTANCE: usize,
    const MODE: usize,
    const MERGE: bool,
>(
    w: &[u8],
    x: [*const super::Block; N],
    out: [*mut f32; N],
    limit: usize,
) {
    use super::{Activation, LUT};
    use core::arch::x86_64::*;
    // SAFETY: each group has four complete 64-byte vectors plus 16 scales.
    // The two activation halves each hold four unaligned i32 words.
    unsafe {
        let zero = _mm512_setzero_si512();
        let bias = _mm512_set1_epi8(12);
        let lut = _mm512_add_epi8(
            bias,
            _mm512_broadcast_i32x4(_mm_loadu_si128(LUT.as_ptr().cast())),
        );
        let mut sum = [_mm512_setzero_ps(); N];
        for (k, group) in w.chunks_exact(272).enumerate() {
            // Only issue hints inside this worker's span. The isolated
            // lookup benchmark provides its own mapped padding.
            if DISTANCE != 0 && (group.as_ptr() as usize) < limit {
                let ahead = group.as_ptr().wrapping_add(DISTANCE);
                for line in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(line * 64).cast());
                }
            }
            let mut lo = [zero; N];
            let mut hi = [zero; N];
            let mut lo2 = [zero; N];
            let mut hi2 = [zero; N];
            for j in 0..4 {
                let q = _mm512_loadu_si512(group.as_ptr().add(j * 64).cast());
                let decode = |v| {
                    if LOCAL {
                        _mm512_shuffle_epi8(lut, _mm512_and_si512(v, _mm512_set1_epi8(15)))
                    } else {
                        _mm512_permutexvar_epi8(v, lut)
                    }
                };
                let l = decode(q);
                let h = decode(_mm512_srli_epi16::<4>(q));
                for c in 0..N {
                    let xp = (*x[c].add(k)).values.as_ptr();
                    let u = _mm512_set1_epi32(xp.add(j * 4).cast::<i32>().read_unaligned());
                    let v = _mm512_set1_epi32(xp.add(j * 4 + 16).cast::<i32>().read_unaligned());
                    // Test a second independent pair for the latter 16 products.
                    if matches!(MODE, 4 | 5) && j >= 2 {
                        lo2[c] = _mm512_dpbusd_epi32(lo2[c], l, u);
                        hi2[c] = _mm512_dpbusd_epi32(hi2[c], h, v);
                        continue;
                    }
                    lo[c] = _mm512_dpbusd_epi32(lo[c], l, u);
                    // A full block is bounded by 32 * 24 * 128. With enough
                    // independent columns one integer chain per column can
                    // hide VNNI latency and save N vector registers.
                    if MERGE {
                        lo[c] = _mm512_dpbusd_epi32(lo[c], h, v);
                    } else {
                        hi[c] = _mm512_dpbusd_epi32(hi[c], h, v);
                    }
                }
            }
            let e = _mm512_cvtepu8_epi32(_mm_loadu_si128(group.as_ptr().add(256).cast()));
            let normal = _mm512_slli_epi32::<23>(_mm512_sub_epi32(e, _mm512_set1_epi32(1)));
            let bits = if matches!(MODE, 3 | 5) {
                // e=0,1 need 2^21 and 2^22. For e>=2, (e+1) <= 4*(e-1).
                let lower = _mm512_slli_epi32::<21>(_mm512_add_epi32(e, _mm512_set1_epi32(1)));
                _mm512_max_epi32(normal, lower)
            } else if MODE == 1 {
                // For e=0,1 normal is negative or zero. All larger e have
                // normal >= 0x00800000, above every entry even after wrapping.
                let table =
                    _mm512_setr_epi32(0x200000, 0x400000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                _mm512_max_epi32(normal, _mm512_permutexvar_epi32(e, table))
            } else {
                let mask = _mm512_cmplt_epi32_mask(e, _mm512_set1_epi32(2));
                if MODE == 2 && mask == 0 {
                    normal
                } else {
                    let tiny = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
                    _mm512_mask_mov_epi32(normal, mask, tiny)
                }
            };
            for col in 0..N {
                let Meta { corr, scale } = if READY {
                    x[col]
                        .add(w.len() / 272)
                        .cast::<Meta>()
                        .add(k)
                        .read_unaligned()
                } else {
                    let a = &*x[col].add(k);
                    let corr = correction(a);
                    Meta {
                        corr,
                        scale: a.factor(),
                    }
                };
                let mut total = _mm512_add_epi32(lo[col], hi[col]);
                if matches!(MODE, 4 | 5) {
                    total = _mm512_add_epi32(total, _mm512_add_epi32(lo2[col], hi2[col]));
                }
                let corr = if MODE == 6 && !READY {
                    // Sum the eight signed VNNI partials without a round trip via GPRs.
                    let a = &*x[col].add(k);
                    let ax = _mm256_loadu_si256(a.values.as_ptr().cast());
                    let c = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(12), ax);
                    let halves =
                        _mm_add_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256::<1>(c));
                    let pairs = _mm_add_epi32(halves, _mm_shuffle_epi32::<0x4e>(halves));
                    _mm512_broadcast_i32x4(_mm_add_epi32(pairs, _mm_shuffle_epi32::<0xb1>(pairs)))
                } else {
                    _mm512_set1_epi32(corr)
                };
                let dots = _mm512_sub_epi32(total, corr);
                let scale = _mm512_mul_ps(_mm512_castsi512_ps(bits), _mm512_set1_ps(scale));
                sum[col] = _mm512_add_ps(sum[col], _mm512_mul_ps(scale, _mm512_cvtepi32_ps(dots)));
            }
        }
        for c in 0..N {
            _mm512_storeu_ps(out[c], sum[c]);
        }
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
        let mut expected = [0u8; 34816];
        assert!(scalar_pack(&src[..n], &mut expected[..n]));
        assert_eq!(&dst[..n], &expected[..n]);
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
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    ))]
    if option_env!("QROX_PLANE4") == Some("1") && super::use_raw4() {
        if k == 24 {
            super::raw4::pack_plane4::<24>(input, output);
        } else {
            super::raw4::pack_plane4::<128>(input, output);
        }
        return true;
    }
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
    let mut pending = [super::Pending::default(); 16];
    for (k, (group, a)) in w.chunks_exact(272).zip(x).enumerate() {
        for (r, y) in out.iter_mut().take(16).enumerate() {
            let mut sum = 0i32;
            for j in 0..16 {
                let b = group[64 * (j / 4) + 4 * r + j % 4];
                sum += LUT[usize::from(b & 15)] as i32 * a.values[j] as i32
                    + LUT[usize::from(b >> 4)] as i32 * a.values[j + 16] as i32;
            }
            pending[r].add(y, k, SCALES[group[256 + r] as usize] * a.factor(), sum);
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
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    ))]
    if option_env!("QROX_PLANE4") == Some("1") && super::use_raw4() {
        return super::raw4::shared_layout::<6>(w, &x, &y, n, k, 1);
    }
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
        {
            let mut streamed = [f32::NAN; 34];
            for rows in [16, 32] {
                unsafe {
                    assert!(qrox_nano_stream_span(
                        buf.as_ptr(),
                        x.as_ptr(),
                        streamed[1..].as_mut_ptr(),
                        rows,
                        k,
                        1,
                    ));
                }
                assert!(streamed[0].is_nan() && streamed[rows + 1].is_nan());
                for (a, b) in result[..rows].iter().zip(&streamed[1..]) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        for (row, y) in w[..n].chunks_exact(17 * k).zip(result) {
            assert_eq!(y.to_bits(), super::reference(row, &x[..k]).to_bits());
        }
    }
}

/// # Safety
/// Same storage requirements as qrox_nano_packed_mv for every entry
/// in the two cols-element pointer tables. Outputs must be disjoint.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_packed_batch(
    w: *const u8,
    xs: *const *const super::Block,
    ys: *const *mut f32,
    n: usize,
    k: usize,
    cols: usize,
) -> bool {
    dispatch::<false, false>(w, xs, ys, n, k, cols)
}

#[repr(C)]
struct Meta {
    corr: i32,
    scale: f32,
}

#[inline(always)]
fn correction(a: &super::Block) -> i32 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl"
    ))]
    {
        use core::arch::x86_64::*;
        // SAFETY: the unaligned load covers exactly 32 signed Q8 values.
        unsafe {
            let ax = _mm256_loadu_si256(a.values.as_ptr().cast());
            let c = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(12), ax);
            let corr = _mm512_reduce_add_epi32(_mm512_zextsi256_si512(c));
            corr
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl"
    )))]
    {
        let corr = a.values.iter().map(|&v| i32::from(v)).sum::<i32>() * 12;
        corr
    }
}

/// # Safety
/// x starts a 42*k byte row with k initialized Q8_0 blocks and an
/// exclusive 8*k byte scratch tail. Finish before sharing with workers.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_prepare(x: *mut super::Block, k: usize) -> bool {
    use super::Activation;
    if !matches!(k, 24 | 128) {
        return false;
    }
    let tail = x.add(k).cast::<Meta>();
    for i in 0..k {
        let a = &*x.add(i);
        let corr = correction(a);
        tail.add(i).write_unaligned(Meta {
            corr,
            scale: a.factor(),
        });
    }
    true
}

/// # Safety
/// As for qrox_nano_packed_batch with 1..=8 columns. Every input row
/// must include the unchanged tail initialized by qrox_nano_prepare.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_prepared(
    w: *const u8,
    xs: *const *const super::Block,
    ys: *const *mut f32,
    n: usize,
    k: usize,
    cols: usize,
) -> bool {
    dispatch::<true, false>(w, xs, ys, n, k, cols)
}

#[inline(always)]
pub(super) unsafe fn dispatch<const READY: bool, const ALT: bool>(
    w: *const u8,
    xs: *const *const super::Block,
    ys: *const *mut f32,
    n: usize,
    k: usize,
    cols: usize,
) -> bool {
    if !matches!((k, n), (24, 1..=4096) | (128, 1..=768))
        || n % 16 != 0
        || !(if READY { 1..=8 } else { 2..=4 }).contains(&cols)
    {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    ))]
    if option_env!("QROX_PLANE4") == Some("1") && super::use_raw4() {
        return super::raw4::shared_layout::<6>(w, xs, ys, n, k, cols);
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    ))]
    {
        unsafe fn batch<const N: usize, const READY: bool, const ALT: bool>(
            w: *const u8,
            xs: *const *const super::Block,
            ys: *const *mut f32,
            n: usize,
            k: usize,
        ) {
            let x = xs.cast::<[*const super::Block; N]>().read();
            let y = ys.cast::<[*mut f32; N]>().read();
            let limit = prefetch_limit(w, n * k * 17);
            // dispatch validated k and a whole number of 16-row tiles.
            // Keep the standalone ggml object independent of panic_fmt
            // when LLVM outlines this helper and loses the k range.
            let bytes = 272 * k;
            for i in 0..n / 16 {
                let tile = core::slice::from_raw_parts(w.add(i * bytes), bytes);
                let out = y.map(|p| p.add(16 * i));
                if N == 2 && (!READY || ALT) {
                    dot_many::<N, READY, false, 8192>(tile, x, out, limit);
                } else {
                    dot_many_scales::<N, READY, false, 0, 0, ALT>(tile, x, out, 0);
                }
            }
        }
        match cols {
            1 => batch::<1, READY, ALT>(w, xs, ys, n, k),
            2 => batch::<2, READY, ALT>(w, xs, ys, n, k),
            3 => batch::<3, READY, ALT>(w, xs, ys, n, k),
            5 if READY => batch::<5, READY, ALT>(w, xs, ys, n, k),
            6 if READY => batch::<6, READY, ALT>(w, xs, ys, n, k),
            7 if READY => batch::<7, READY, ALT>(w, xs, ys, n, k),
            8 if READY => batch::<8, READY, ALT>(w, xs, ys, n, k),
            _ => batch::<4, READY, ALT>(w, xs, ys, n, k),
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx512vbmi",
        target_feature = "avx512bw"
    )))]
    for c in 0..cols {
        qrox_nano_packed_mv(w, *xs.add(c), *ys.add(c), n, k);
    }
    true
}

#[test]
fn batch_columns() {
    use super::Block;
    for k in [24, 128] {
        let mut w = [0u8; 272 * 128 * 3];
        let mut raw = [0u8; 272 * 128 * 3];
        for (i, b) in raw.chunks_exact_mut(17).enumerate() {
            b[0] = match i % 16 {
                0 => 0,
                1 => 1,
                _ => 110 + (i % 24) as u8,
            };
            for (j, q) in b[1..].iter_mut().enumerate() {
                *q = (i * 71 + j * 113) as u8;
            }
        }
        unsafe {
            assert!(qrox_nano_pack(raw.as_ptr(), w.as_mut_ptr(), 272 * k * 3, k));
        }
        let x = core::array::from_fn::<_, 1024, _>(|i| Block {
            scale: (0x3000 + i as u16).to_le_bytes(),
            values: core::array::from_fn(|j| (i * 17 + j * 41 + i / 128) as i8),
        });
        let xs = core::array::from_fn::<_, 8, _>(|i| x[128 * i..].as_ptr());
        let mut rows = [[0xabu8; 42 * 128 + 1]; 8];
        let mut inputs = xs;
        for (i, row) in rows.iter_mut().enumerate() {
            unsafe {
                let p = row.as_mut_ptr().cast::<super::Block>();
                core::ptr::copy_nonoverlapping(xs[i], p, k);
                assert!(!qrox_nano_prepare(p, k - 1));
                assert!(qrox_nano_prepare(p, k));
                inputs[i] = p;
            }
        }
        for cols in 0..=9 {
            let mut got = [[999.; 50]; 8];
            let mut want = got;
            let ys = got.each_mut().map(|v| v[1..].as_mut_ptr());
            let valid = (2..=4).contains(&cols);
            unsafe {
                assert_eq!(
                    qrox_nano_packed_batch(w.as_ptr(), xs.as_ptr(), ys.as_ptr(), 48, k, cols),
                    valid
                );
                if !valid {
                    assert_eq!(got, want);
                }
                if (1..=8).contains(&cols) {
                    for c in 0..cols {
                        assert!(qrox_nano_packed_mv(
                            w.as_ptr(),
                            xs[c],
                            want[c][1..].as_mut_ptr(),
                            48,
                            k
                        ));
                    }
                }
            }
            if valid {
                assert_eq!(got, want);
            }
            got = [[999.; 50]; 8];
            let ys = got.each_mut().map(|v| v[1..].as_mut_ptr());
            unsafe {
                assert_eq!(
                    qrox_nano_prepared(w.as_ptr(), inputs.as_ptr(), ys.as_ptr(), 48, k, cols),
                    (1..=8).contains(&cols)
                );
            }
            assert_eq!(
                got.map(|a| a.map(f32::to_bits)),
                want.map(|a| a.map(f32::to_bits))
            );
            if (2..=8).contains(&cols) {
                let mut merged = [[999.; 50]; 8];
                let ys = merged.each_mut().map(|v| v[1..].as_mut_ptr());
                assert!(unsafe {
                    dispatch::<true, true>(w.as_ptr(), inputs.as_ptr(), ys.as_ptr(), 48, k, cols)
                });
                assert_eq!(
                    merged.map(|a| a.map(f32::to_bits)),
                    want.map(|a| a.map(f32::to_bits))
                );
            }
        }
        assert!(rows.iter().all(|r| r[42 * k] == 0xab));
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
))]
#[ignore = "compare lane-local and full-width nibble lookup"]
#[test]
fn profile_lookup() {
    extern crate std;
    use super::Block;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    #[inline(never)]
    fn run<const LOCAL: bool, const DISTANCE: usize>(w: &[u8], x: &[Block], out: &mut [f32]) {
        for (tile, y) in w.chunks_exact(272 * x.len()).zip(out.chunks_exact_mut(16)) {
            unsafe {
                dot_many::<1, false, LOCAL, DISTANCE>(
                    tile,
                    [x.as_ptr()],
                    [y.as_mut_ptr()],
                    usize::MAX,
                );
            }
        }
    }
    for k in [24, 128] {
        let x: Vec<_> = (0..k)
            .map(|i| Block {
                scale: 0x3000u16.to_le_bytes(),
                values: core::array::from_fn(|j| (i * 17 + j * 41) as i8),
            })
            .collect();
        for experts in [1, 32] {
            let n = experts * 98304 / k;
            let size = n * k * 17;
            let mut a = vec![0u8; size + 63 + 8192];
            let off = a.as_ptr().align_offset(64);
            let a = &mut a[off..off + size];
            for (i, g) in a.chunks_exact_mut(272).enumerate() {
                for (j, v) in g.iter_mut().enumerate() {
                    *v = if j < 256 {
                        (71 * i + 113 * j) as u8
                    } else {
                        115 + ((i + j) % 16) as u8
                    };
                }
            }
            let mut out = core::array::from_fn::<_, 6, _>(|_| vec![f32::NAN; n]);
            let mut times = core::array::from_fn::<_, 6, _>(|_| Vec::new());
            for r in 0..36 {
                for mode in (0..6).map(|i| (r + i) % 6) {
                    let start = Instant::now();
                    match mode {
                        0 => run::<false, 0>(black_box(a), &x, &mut out[mode]),
                        1 => run::<true, 0>(black_box(a), &x, &mut out[mode]),
                        2 => run::<false, 1024>(black_box(a), &x, &mut out[mode]),
                        3 => run::<false, 2048>(black_box(a), &x, &mut out[mode]),
                        4 => run::<false, 4096>(black_box(a), &x, &mut out[mode]),
                        _ => run::<false, 8192>(black_box(a), &x, &mut out[mode]),
                    }
                    black_box(&out[mode]);
                    if r >= 6 {
                        times[mode].push(start.elapsed().as_nanos());
                    }
                }
            }
            for candidate in &out[1..] {
                assert!(out[0]
                    .iter()
                    .zip(candidate)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
            let [old, new, p1, p2, p4, p8] = times.map(|mut t| {
                t.sort_unstable();
                (t[14] + t[15]) as f64 / (2 * n) as f64
            });
            println!(
                "lookup K={k} experts={experts} ns/row old={old:.2} shuffle={new:.2} p1={p1:.2} p2={p2:.2} p4={p4:.2} p8={p8:.2} ratios={:.3}/{:.3}/{:.3}/{:.3}",
                old / p1, old/p2, old/p4, old/p8
            );
        }
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
))]
#[ignore = "compare exact exponent expansion"]
#[test]
fn profile_scales() {
    extern crate std;
    use super::Block;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    #[inline(never)]
    fn run<const MODE: usize>(w: &[u8], x: &[Block], out: &mut [f32]) {
        for (tile, y) in w.chunks_exact(272 * x.len()).zip(out.chunks_exact_mut(16)) {
            unsafe {
                dot_many_scales::<1, false, false, 8192, MODE, false>(
                    tile,
                    [x.as_ptr()],
                    [y.as_mut_ptr()],
                    prefetch_limit(w.as_ptr(), w.len()),
                );
            }
        }
    }
    // One nonzero dot per lane, so even the smallest scales are observable.
    let x = [Block {
        scale: 0x3800u16.to_le_bytes(),
        values: [1; 32],
    }];
    let mut w = [0u8; 272];
    w[..4 * 16].chunks_exact_mut(4).for_each(|q| q[0] = 2);
    for base in (0..256).step_by(16) {
        for (j, e) in w[256..].iter_mut().enumerate() {
            *e = (base + j) as u8;
        }
        let mut y = [[0f32; 16]; 7];
        run::<0>(&w, &x, &mut y[0]);
        run::<1>(&w, &x, &mut y[1]);
        run::<2>(&w, &x, &mut y[2]);
        run::<3>(&w, &x, &mut y[3]);
        run::<4>(&w, &x, &mut y[4]);
        run::<5>(&w, &x, &mut y[5]);
        run::<6>(&w, &x, &mut y[6]);
        for v in y {
            assert_eq!(
                v.map(f32::to_bits),
                core::array::from_fn(|j| super::SCALES[base + j].to_bits())
            );
        }
    }
    for k in [24, 128] {
        let x: Vec<_> = (0..k)
            .map(|i| Block {
                scale: 0x3000u16.to_le_bytes(),
                values: core::array::from_fn(|j| (i * 17 + j * 41) as i8),
            })
            .collect();
        for experts in [1, 32] {
            let n = experts * 98304 / k;
            let size = n * k * 17;
            let mut a = vec![0u8; size + 63 + 8192];
            let off = a.as_ptr().align_offset(64);
            let a = &mut a[off..off + size];
            for (i, g) in a.chunks_exact_mut(272).enumerate() {
                for (j, v) in g.iter_mut().enumerate() {
                    *v = if j < 256 {
                        (71 * i + 113 * j) as u8
                    } else {
                        119 + ((i + j) % 4) as u8
                    };
                }
            }
            let mut out = core::array::from_fn::<_, 7, _>(|_| vec![f32::NAN; n]);
            let mut times = core::array::from_fn::<_, 7, _>(|_| Vec::new());
            for r in 0..42 {
                for mode in (0..7).map(|i| (r + i) % 7) {
                    let start = Instant::now();
                    match mode {
                        0 => run::<0>(black_box(a), &x, &mut out[mode]),
                        1 => run::<1>(black_box(a), &x, &mut out[mode]),
                        2 => run::<2>(black_box(a), &x, &mut out[mode]),
                        3 => run::<3>(black_box(a), &x, &mut out[mode]),
                        4 => run::<4>(black_box(a), &x, &mut out[mode]),
                        5 => run::<5>(black_box(a), &x, &mut out[mode]),
                        _ => run::<6>(black_box(a), &x, &mut out[mode]),
                    }
                    black_box(&out[mode]);
                    if r >= 7 {
                        times[mode].push(start.elapsed().as_nanos());
                    }
                }
            }
            for candidate in &out[1..] {
                assert!(out[0]
                    .iter()
                    .zip(candidate)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
            let [old, lut, guard, linear, four, both, vector] = times.map(|mut t| {
                t.sort_unstable();
                t[17] as f64 / n as f64
            });
            println!(
                "scale K={k} experts={experts} ns/row old={old:.2} lut={lut:.2} guard={guard:.2} linear={linear:.2} four={four:.2} both={both:.2} vector={vector:.2} ratios={:.3}/{:.3}/{:.3}/{:.3}/{:.3}/{:.3}",
                old/lut, old/guard, old/linear, old/four, old/both, old/vector
            );
        }
    }
}

#[test]
fn stream_up_spans() {
    extern crate std;
    use std::vec;
    const K: usize = 24;
    let x = core::array::from_fn::<_, K, _>(|i| super::Block {
        scale: (0x2100 + (71 * i) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 47 + j * 19) as i8),
    });
    // Offset the packed data to exercise unaligned weights and the last
    // prefetchable group for both partial and full expert ranges.
    let mut storage = vec![0u8; 4096 * K * 17 + 1];
    let weights = &mut storage[1..];
    let mut raw = vec![0u8; weights.len()];
    for (i, b) in raw.chunks_exact_mut(17).enumerate() {
        b[0] = 101 + (i % 37) as u8;
        for (j, v) in b[1..].iter_mut().enumerate() {
            *v = (i * 31 + j * 113) as u8;
        }
    }
    unsafe {
        assert!(qrox_nano_pack(
            raw.as_ptr(),
            weights.as_mut_ptr(),
            weights.len(),
            K
        ));
    }
    let expected: std::vec::Vec<_> = raw
        .chunks_exact(17 * K)
        .map(|row| super::reference(row, &x))
        .collect();
    for width in [1, 8] {
        for n in [16, 1008, 1024, 1040, 1280, 4096] {
            let mut y = vec![f32::NAN; n + 2];
            unsafe {
                assert!(qrox_nano_stream_span(
                    weights.as_ptr(),
                    x.as_ptr(),
                    y.as_mut_ptr().add(1),
                    n,
                    K,
                    width
                ));
            }
            assert!(y[0].is_nan() && y[n + 1].is_nan());
            for (a, b) in expected[..n].iter().zip(&y[1..]) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
))]
#[ignore = "packed projection tail widths"]
#[test]
fn profile_tails() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec};
    for (k, n) in [(24, 128), (24, 1024), (128, 32), (128, 192)] {
        let mut weights = vec![0u8; n * k * 17];
        for (i, t) in weights.chunks_exact_mut(272).enumerate() {
            for (j, b) in t.iter_mut().enumerate() {
                *b = if j < 256 {
                    (i * 83 + j * 31) as u8
                } else {
                    120 + ((i + j) % 12) as u8
                };
            }
        }
        let mut rows = [[0u8; 42 * 128]; 8];
        let xs = rows.each_mut().map(|row| {
            for (i, b) in row[..34 * k].chunks_exact_mut(34).enumerate() {
                b[..2].copy_from_slice(&0x3800u16.to_le_bytes());
                for (j, v) in b[2..].iter_mut().enumerate() {
                    *v = (i * 43 + j * 17) as u8;
                }
            }
            let x = row.as_mut_ptr().cast();
            assert!(unsafe { qrox_nano_prepare(x, k) });
            x.cast_const()
        });
        for cols in 2..=8 {
            let mut out = [[0f32; 1024]; 8];
            let ys = out.each_mut().map(|r| r.as_mut_ptr());
            let mut times = [[0u128; 24]; 3];
            for round in 0..30 {
                for mode in [round % 3, (round + 1) % 3, (round + 2) % 3] {
                    let start = Instant::now();
                    for _ in 0..16 {
                        let mut c = 0;
                        while c < cols {
                            let count = if mode == 0 { 4.min(cols - c) } else { cols };
                            let w = black_box(weights.as_ptr());
                            unsafe {
                                let ok = match count {
                                    1 => qrox_nano_packed_mv(w, xs[c], ys[c], n, k),
                                    2 if mode == 0 => qrox_nano_packed_batch(
                                        w,
                                        xs[c..].as_ptr(),
                                        ys[c..].as_ptr(),
                                        n,
                                        k,
                                        count,
                                    ),
                                    _ if mode == 2 => dispatch::<true, true>(
                                        w,
                                        xs[c..].as_ptr(),
                                        ys[c..].as_ptr(),
                                        n,
                                        k,
                                        count,
                                    ),
                                    _ => qrox_nano_prepared(
                                        w,
                                        xs[c..].as_ptr(),
                                        ys[c..].as_ptr(),
                                        n,
                                        k,
                                        count,
                                    ),
                                };
                                assert!(ok);
                            }
                            c += count;
                        }
                        black_box(&ys);
                    }
                    if round >= 6 {
                        times[mode][round - 6] = start.elapsed().as_nanos();
                    }
                }
            }
            let [split, wide, merged] = times.map(|mut t| {
                t.sort_unstable();
                t[12] as f64 / 16.
            });
            if cols == 2 {
                println!("pair k={k} rows={n} raw_ns={split:.0} prepared_ns={wide:.0} prepared_prefetch_ns={merged:.0}");
                continue;
            }
            println!(
                "tail k={k} rows={n} cols={cols} split_ns={split:.0} wide_ns={wide:.0} merged_ns={merged:.0} gain={:.3}",
                split / wide
            );
        }
    }
}

// Distribute the remainder over the last groups. A greedy eight-wide
// loop leaves one or two columns that need a second, mostly empty pass.
#[no_mangle]
pub extern "C" fn qrox_nano_balanced(left: usize, width: usize) -> usize {
    if left == 0 || !matches!(width, 6 | 8) {
        return 0;
    }
    left.div_ceil(left.div_ceil(width).max(1))
}

#[test]
fn balanced_passes() {
    for width in [6, 8] {
        for total in 9usize..=1024 {
            let mut left = total;
            let mut passes = 0;
            while left > 0 {
                let count = qrox_nano_balanced(left, width);
                assert!((3..=width).contains(&count));
                left -= count;
                passes += 1;
            }
            assert_eq!(passes, total.div_ceil(width));
        }
    }
}

#[test]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vl",
    target_feature = "avx512vnni",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw"
))]
#[ignore = "prepared long-prompt and speculative expert widths"]
fn profile_tails_long() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    for (k, n) in [(24, 128), (128, 32), (24, 1024), (128, 192)] {
        let weights: Vec<u8> = (0..n * k * 17)
            .map(|i| {
                if i % 272 >= 256 {
                    116 + (i % 16) as u8
                } else {
                    (i * 83 + i / 7) as u8
                }
            })
            .collect();
        let mut data = vec![0u8; 42 * k * 64];
        let xs: Vec<_> = data
            .chunks_exact_mut(42 * k)
            .enumerate()
            .map(|(c, row)| {
                for (i, b) in row[..34 * k].chunks_exact_mut(34).enumerate() {
                    b[..2].copy_from_slice(&0x3800u16.to_le_bytes());
                    for (j, v) in b[2..].iter_mut().enumerate() {
                        *v = (i * 43 + j * 17 + c * 31) as u8;
                    }
                }
                let p = row.as_mut_ptr().cast();
                assert!(unsafe { qrox_nano_prepare(p, k) });
                p.cast_const()
            })
            .collect();
        let mut out = vec![0f32; 64 * n];
        let ys: Vec<_> = out.chunks_exact_mut(n).map(|r| r.as_mut_ptr()).collect();
        for cols in [9, 10, 11, 12, 15, 16, 17, 24, 32, 64] {
            let mut times = [[0u128; 15]; 3];
            let mut reference = vec![0f32; n * cols];
            for round in 0..18 {
                for i in 0..3 {
                    let mode = (round + i) % 3;
                    out.fill(f32::NAN);
                    let start = Instant::now();
                    for _ in 0..4 {
                        let mut c = 0;
                        while c < cols {
                            let left = cols - c;
                            let count = match mode {
                                0 if k == 24 && left >= 8 => 4,
                                0 => left.min(8),
                                1 => qrox_nano_balanced(left, 6),
                                _ => qrox_nano_balanced(left, 8),
                            };
                            let w = black_box(weights.as_ptr());
                            unsafe {
                                let ok = match count {
                                    1 => qrox_nano_packed_mv(w, xs[c], ys[c], n, k),
                                    2 => qrox_nano_packed_batch(
                                        w,
                                        xs[c..].as_ptr(),
                                        ys[c..].as_ptr(),
                                        n,
                                        k,
                                        count,
                                    ),
                                    _ => qrox_nano_prepared(
                                        w,
                                        xs[c..].as_ptr(),
                                        ys[c..].as_ptr(),
                                        n,
                                        k,
                                        count,
                                    ),
                                };
                                assert!(ok);
                            }
                            c += count;
                        }
                        black_box(&ys);
                    }
                    if round >= 3 {
                        times[mode][round - 3] = start.elapsed().as_nanos();
                    }
                    if round == 0 && i == 0 {
                        reference.copy_from_slice(&out[..n * cols]);
                    }
                    assert!(reference
                        .iter()
                        .zip(&out)
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                }
            }
            let [old, six, eight] = times.map(|mut t| {
                t.sort_unstable();
                t[7] as f64 / 4.
            });
            println!(
                "long k={k} rows={n} cols={cols} old={old:.0} six={:.3} eight={:.3}",
                old / six,
                old / eight
            );
        }
    }
}
