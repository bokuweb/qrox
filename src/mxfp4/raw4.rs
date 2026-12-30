//! Four adjacent MXFP4 blocks from each of four original GGUF rows.
use super::Block;
use core::arch::x86_64::*;

#[inline(always)]
pub(super) unsafe fn project<const K: usize>(
    tile: &[u8],
    x: &[Block],
    scales: &[f32; K],
) -> [f32; 4] {
    unsafe {
        project_many::<K, 1, 0, 0, false>(tile, [x], core::array::from_ref(scales), &[], &[])[0]
    }
}

#[derive(Clone, Copy)]
struct Group {
    lo: __m512i,
    hi: __m512i,
    corr: __m512i,
    factors: __m512,
}

// Caller provides four consecutive blocks and their scales starting at k.
#[inline(always)]
unsafe fn group<const MODE: u8>(x: &[Block], scales: &[f32], k: usize) -> Group {
    unsafe {
        let zero = _mm512_setzero_si512();
        let bias = _mm512_set1_epi8(12);
        let load = |off: usize| {
            if MODE == 4 {
                // Four Q8 blocks occupy 136 bytes. For either half, load
                // two 64-byte windows 68 bytes apart, skipping scales.
                let p = x.as_ptr().add(k).cast::<u8>().add(2 + off);
                let idx = core::mem::transmute::<[u8; 64], __m512i>(core::array::from_fn(|i| {
                    (i / 32 * 64 + i % 32 / 16 * 34 + i % 16) as u8
                }));
                // The final window must end at byte 136. Shift each
                // pair back 14 bytes for the upper half only.
                let shift = if off == 0 { 0 } else { 14 };
                let idx = _mm512_add_epi8(idx, _mm512_set1_epi8(shift as i8));
                return _mm512_permutex2var_epi8(
                    _mm512_loadu_si512(p.sub(shift).cast()),
                    idx,
                    _mm512_loadu_si512(p.add(68 - shift).cast()),
                );
            }
            let part =
                |i: usize| _mm_loadu_si128(x.get_unchecked(k + i).values.as_ptr().add(off).cast());
            _mm512_inserti32x4::<3>(
                _mm512_inserti32x4::<2>(
                    _mm512_inserti32x4::<1>(_mm512_castsi128_si512(part(0)), part(1)),
                    part(2),
                ),
                part(3),
            )
        };
        let lo = load(0);
        let hi = load(16);
        let corr = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, bias, lo), bias, hi);
        // All four rows use the same Q8 input. Prepare either the signed
        // accumulator seed or the total correction for each 32-value block.
        let corr = match MODE {
            6 => _mm512_sub_epi32(zero, corr),
            7 => {
                let p = _mm512_add_epi32(corr, _mm512_shuffle_epi32::<0xb1>(corr));
                _mm512_add_epi32(p, _mm512_shuffle_epi32::<0x4e>(p))
            }
            _ => corr,
        };
        let factors = _mm512_permutexvar_ps(
            _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
            _mm512_castps128_ps512(_mm_loadu_ps(scales.as_ptr().add(k))),
        );

        Group {
            lo,
            hi,
            corr,
            factors,
        }
    }
}

#[inline(always)]
fn prepare<const K: usize, const G: usize, const MODE: u8>(x: &[Block; K]) -> [Group; G] {
    use super::Activation;
    const {
        assert!(G * 4 == K && MODE >= 5 && MODE <= 7);
    }
    let scales: [f32; K] = core::array::from_fn(|k| x[k].factor());
    core::array::from_fn(|g| unsafe { group::<MODE>(x, &scales, g * 4) })
}

#[inline(always)]
fn prepared_panel<
    const K: usize,
    const G: usize,
    const MODE: u8,
    const PF: u8,
    const EXPANDED: bool,
>(
    weights: &[u8],
    groups: &[Group; G],
    out: &mut [f32],
) {
    const {
        assert!(G * 4 == K && MODE >= 5 && MODE <= 7);
    }
    let bytes = 4 * K * 17;
    for (r, (tile, y)) in weights
        .chunks_exact(bytes)
        .zip(out.chunks_exact_mut(4))
        .enumerate()
    {
        let next = r + if PF == 3 || (PF == 5 && K == 24) {
            2
        } else {
            1
        };
        let ahead = weights.get(next * bytes..(next + 1) * bytes).unwrap_or(&[]);
        let v = unsafe {
            project_many::<K, 1, MODE, PF, EXPANDED>(tile, [&[]], &[[0.; K]], ahead, groups)
        };
        y.copy_from_slice(&v[0]);
    }
}

// Keep per-column Q8 permutations and corrections live across a worker's
// row range. The routed destinations need not be adjacent.
#[inline(never)]
unsafe fn shared<const K: usize, const G: usize, const N: usize, const MODE: u8>(
    w: *const u8,
    inputs: *const *const Block,
    outputs: *const *mut f32,
    n: usize,
) {
    use super::Activation;
    const {
        assert!(G * 4 == K && MODE >= 5 && MODE <= 7);
    }
    unsafe {
        // Construct in place. Returning a whole column from array::from_fn
        // can copy the 8 KiB K=128 column twice before its first use.
        let mut storage = core::mem::MaybeUninit::<[[Group; G]; N]>::uninit();
        let ptr = storage.as_mut_ptr().cast::<Group>();
        for c in 0..N {
            let x = &*(*inputs.add(c)).cast::<[Block; K]>();
            for (g, block) in x.as_chunks::<4>().0.iter().enumerate() {
                let scales: [f32; 4] = core::array::from_fn(|i| block[i].factor());
                ptr.add(c * G + g).write(group::<MODE>(block, &scales, 0));
            }
        }
        // Exactly K/4 groups were written for each of the N columns.
        let groups = storage.assume_init_ref();
        let weights = core::slice::from_raw_parts(w, n * K * 17);
        let bytes = 4 * K * 17;
        for (r, tile) in weights.chunks_exact(bytes).enumerate() {
            let ahead = weights.get((r + 1) * bytes..(r + 2) * bytes).unwrap_or(&[]);
            let v = project_many::<K, N, MODE, 2, false>(
                tile,
                [&[]; N],
                &[[0.; K]; N],
                ahead,
                groups.as_flattened(),
            );
            for (c, y) in v.iter().enumerate() {
                core::ptr::copy_nonoverlapping(y.as_ptr(), (*outputs.add(c)).add(r * 4), 4);
            }
        }
    }
}

pub(super) unsafe fn shared_job(
    w: *const u8,
    inputs: *const *const Block,
    outputs: *const *mut f32,
    n: usize,
    k: usize,
    cols: usize,
) -> bool {
    if !super::use_raw4()
        || n == 0
        || n % 16 != 0
        || !matches!((k, n), (24, 1..=4096) | (128, 1..=768))
    {
        return false;
    }
    macro_rules! run {
        ($k:literal,$g:literal,$n:literal) => {{
            if super::raw4_cpu(false) {
                shared::<$k, $g, $n, 7>(w, inputs, outputs, n)
            } else {
                shared::<$k, $g, $n, 6>(w, inputs, outputs, n)
            }
        }};
    }
    unsafe {
        match (k, cols) {
            (24, 2) => run!(24, 6, 2),
            (24, 3) => run!(24, 6, 3),
            (24, 4) => run!(24, 6, 4),
            (24, 5) => run!(24, 6, 5),
            (24, 6) => run!(24, 6, 6),
            (24, 7) => run!(24, 6, 7),
            (24, 8) => run!(24, 6, 8),
            (24, 16) => run!(24, 6, 16),
            (128, 2) => run!(128, 32, 2),
            (128, 3) => run!(128, 32, 3),
            (128, 4) => run!(128, 32, 4),
            (128, 5) => run!(128, 32, 5),
            (128, 6) => run!(128, 32, 6),
            (128, 7) => run!(128, 32, 7),
            (128, 8) => run!(128, 32, 8),
            _ => return false,
        }
    }
    true
}

unsafe fn shared_shuffle<const K: usize, const G: usize, const N: usize, const MODE: u8>(
    w: *const u8,
    inputs: *const *const Block,
    outputs: *const *mut f32,
    n: usize,
) {
    use super::Activation;
    const {
        assert!(G * 4 == K && MODE >= 5 && MODE <= 7);
    }
    unsafe {
        // Construct in place. Returning a whole column from array::from_fn
        // can copy the 8 KiB K=128 column twice before its first use.
        let mut storage = core::mem::MaybeUninit::<[[Group; G]; N]>::uninit();
        let ptr = storage.as_mut_ptr().cast::<Group>();
        for c in 0..N {
            let x = &*(*inputs.add(c)).cast::<[Block; K]>();
            for (g, block) in x.as_chunks::<4>().0.iter().enumerate() {
                let scales: [f32; 4] = core::array::from_fn(|i| block[i].factor());
                ptr.add(c * G + g).write(group::<MODE>(block, &scales, 0));
            }
        }
        // Exactly K/4 groups were written for each of the N columns.
        let groups = storage.assume_init_ref();
        let weights = core::slice::from_raw_parts(w, n * K * 17);
        let bytes = 4 * K * 17;
        for (r, tile) in weights.chunks_exact(bytes).enumerate() {
            let ahead = weights.get((r + 1) * bytes..(r + 2) * bytes).unwrap_or(&[]);
            let v = project_many::<K, N, MODE, 12, false>(
                tile,
                [&[]; N],
                &[[0.; K]; N],
                ahead,
                groups.as_flattened(),
            );
            for (c, y) in v.iter().enumerate() {
                core::ptr::copy_nonoverlapping(y.as_ptr(), (*outputs.add(c)).add(r * 4), 4);
            }
        }
    }
}

pub(super) unsafe fn shared_shuffle_job(
    w: *const u8,
    inputs: *const *const Block,
    outputs: *const *mut f32,
    n: usize,
    k: usize,
    cols: usize,
) -> bool {
    if !super::use_raw4()
        || n == 0
        || n % 16 != 0
        || !matches!((k, n), (24, 1..=4096) | (128, 1..=768))
    {
        return false;
    }
    macro_rules! run {
        ($k:literal,$g:literal,$n:literal) => {{
            if super::raw4_cpu(false) {
                shared_shuffle::<$k, $g, $n, 7>(w, inputs, outputs, n)
            } else {
                shared_shuffle::<$k, $g, $n, 6>(w, inputs, outputs, n)
            }
        }};
    }
    unsafe {
        match (k, cols) {
            (24, 2) => run!(24, 6, 2),
            (24, 3) => run!(24, 6, 3),
            (24, 4) => run!(24, 6, 4),
            (24, 5) => run!(24, 6, 5),
            (24, 6) => run!(24, 6, 6),
            (24, 7) => run!(24, 6, 7),
            (24, 8) => run!(24, 6, 8),
            (24, 16) => run!(24, 6, 16),
            (128, 2) => run!(128, 32, 2),
            (128, 3) => run!(128, 32, 3),
            (128, 4) => run!(128, 32, 4),
            (128, 5) => run!(128, 32, 5),
            (128, 6) => run!(128, 32, 6),
            (128, 7) => run!(128, 32, 7),
            (128, 8) => run!(128, 32, 8),
            _ => return false,
        }
    }
    true
}

/// Caller owns n contiguous output rows, with the same valid weight and input
/// buffers as qrox_rust_mxfp4, extended to a whole worker range.
#[inline(always)]
pub(super) unsafe fn job(w: *const u8, x: *const Block, y: *mut f32, n: usize, k: usize) -> bool {
    // On family 19h follow each long down row by 24 blocks (408 B).
    // Keep the next-panel policy for up and for family 1Ah. job_mode
    // rejects unsupported CPUs before dereferencing any argument.
    unsafe {
        if super::raw4_cpu(false) {
            // Small single-route ranges on 1Ah benefit from dword
            // exponents. Long down projections regressed with that layout.
            if (k == 24 && n <= 1024) || (k == 128 && n <= 32) {
                job_mode::<7, 2, true>(w, x, y, n, k)
            } else {
                job_mode::<7, 2, false>(w, x, y, n, k)
            }
        } else if k == 128 {
            job_mode::<6, 4, true>(w, x, y, n, k)
        } else {
            job_mode::<6, 2, true>(w, x, y, n, k)
        }
    }
}

pub(super) unsafe fn shuffle1(w: *const u8, x: *const Block, y: *mut f32, n: usize, k: usize) -> bool {
    // On family 19h follow each long down row by 24 blocks (408 B).
    // Keep the next-panel policy for up and for family 1Ah. job_mode
    // rejects unsupported CPUs before dereferencing any argument.
    unsafe {
        if super::raw4_cpu(false) {
            // Small single-route ranges on 1Ah benefit from dword
            // exponents. Long down projections regressed with that layout.
            if (k == 24 && n <= 1024) || (k == 128 && n <= 32) {
                job_mode::<7, 12, true>(w, x, y, n, k)
            } else {
                job_mode::<7, 12, false>(w, x, y, n, k)
            }
        } else if k == 128 {
            job_mode::<6, 14, true>(w, x, y, n, k)
        } else {
            job_mode::<6, 12, true>(w, x, y, n, k)
        }
    }
}

pub(super) unsafe fn shuffle2(w: *const u8, x: *const Block, y: *mut f32, n: usize, k: usize) -> bool {
    // On family 19h follow each long down row by 24 blocks (408 B).
    // Keep the next-panel policy for up and for family 1Ah. job_mode
    // rejects unsupported CPUs before dereferencing any argument.
    unsafe {
        if super::raw4_cpu(false) {
            // Small single-route ranges on 1Ah benefit from dword
            // exponents. Long down projections regressed with that layout.
            if (k == 24 && n <= 1024) || (k == 128 && n <= 32) {
                job_mode::<7, 22, true>(w, x, y, n, k)
            } else {
                job_mode::<7, 22, false>(w, x, y, n, k)
            }
        } else if k == 128 {
            job_mode::<6, 24, true>(w, x, y, n, k)
        } else {
            job_mode::<6, 22, true>(w, x, y, n, k)
        }
    }
}

pub(super) unsafe fn shuffle3(w: *const u8, x: *const Block, y: *mut f32, n: usize, k: usize) -> bool {
    // On family 19h follow each long down row by 24 blocks (408 B).
    // Keep the next-panel policy for up and for family 1Ah. job_mode
    // rejects unsupported CPUs before dereferencing any argument.
    unsafe {
        if super::raw4_cpu(false) {
            // Small single-route ranges on 1Ah benefit from dword
            // exponents. Long down projections regressed with that layout.
            if (k == 24 && n <= 1024) || (k == 128 && n <= 32) {
                job_mode::<7, 32, true>(w, x, y, n, k)
            } else {
                job_mode::<7, 32, false>(w, x, y, n, k)
            }
        } else if k == 128 {
            job_mode::<6, 34, true>(w, x, y, n, k)
        } else {
            job_mode::<6, 32, true>(w, x, y, n, k)
        }
    }
}

#[cfg(test)]
#[inline(always)]
unsafe fn job_prefetch<const PF: u8>(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    n: usize,
    k: usize,
) -> bool {
    if super::raw4_cpu(false) {
        unsafe { job_mode::<7, PF, false>(w, x, y, n, k) }
    } else {
        unsafe { job_mode::<6, PF, false>(w, x, y, n, k) }
    }
}

#[inline(never)]
unsafe fn job_mode<const MODE: u8, const PF: u8, const EXPANDED: bool>(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    n: usize,
    k: usize,
) -> bool {
    if !super::use_raw4()
        || n == 0
        || n % 16 != 0
        || !matches!((k, n), (24, 1..=4096) | (128, 1..=768))
    {
        return false;
    }
    unsafe {
        let weights = core::slice::from_raw_parts(w, n * k * 17);
        let out = core::slice::from_raw_parts_mut(y, n);
        if k == 24 {
            prepared_panel::<24, 6, MODE, PF, EXPANDED>(
                weights,
                &prepare::<24, 6, MODE>(&*x.cast()),
                out,
            );
        } else {
            prepared_panel::<128, 32, MODE, PF, EXPANDED>(
                weights,
                &prepare::<128, 32, MODE>(&*x.cast()),
                out,
            );
        }
    }
    true
}

#[inline(always)]
unsafe fn project_many<
    const K: usize,
    const N: usize,
    const MODE: u8,
    const PF: u8,
    const EXPANDED: bool,
>(
    tile: &[u8],
    xs: [&[Block]; N],
    scales: &[[f32; K]; N],
    ahead: &[u8],
    prepared: &[Group],
) -> [[f32; 4]; N] {
    debug_assert!(
        K % 4 == 0
            && (if MODE >= 5 {
                prepared.len() == N * (K / 4)
            } else {
                xs.iter().all(|x| x.len() == K)
            })
            && tile.len() == 4 * K * 17
    );
    // SAFETY: each iteration reads 64+4 bytes of each 68-byte weight group
    // and both 16-byte halves of four Q8 blocks. No padding is required.
    unsafe {
        let zero = _mm512_setzero_si512();
        let bias = _mm512_set1_epi8(12);
        let lut = _mm512_add_epi8(
            bias,
            _mm512_broadcast_i32x4(_mm_loadu_si128(super::LUT.as_ptr().cast())),
        );
        // Skip the four interleaved exponents in each row.
        let idx: __m512i = core::mem::transmute(core::array::from_fn::<u8, 64, _>(|i| {
            (i + 1 + i / 16) as u8
        }));
        // Each lane takes exponents from the same block in two rows.
        let exp: __m512i = core::mem::transmute(core::array::from_fn::<u8, 64, _>(|i| {
            let row = if EXPANDED { i / 4 } else { i };
            ((i / 16) * 17 + 64 * (row % 2)) as u8
        }));
        let mut sums = [_mm_setzero_ps(); N];
        for k in (0..K).step_by(4) {
            // PF=0 is the original policy. Other policies skip hints (1)
            // or request one (2) or two (3) whole panels ahead, within this job.
            let hint = PF >= 2 || (PF == 0 && (MODE == 2 || MODE == 3 || (MODE >= 4 && K == 128)));
            if PF % 10 == 4 || PF == 5 {
                // Follow all four input streams, wrapping to the same row
                // of the next panel only while it belongs to this job.
                let cursor = k + if PF % 10 == 4 { 24 } else { 48 };
                let src = if cursor < K { tile } else { ahead };
                if src.len() == 4 * K * 17 {
                    for row in 0..4 {
                        let offset = (row * K + cursor % K) * 17;
                        _mm_prefetch::<_MM_HINT_T0>(src.as_ptr().add(offset).cast());
                    }
                }
            } else if hint && ahead.len() == 4 * K * 17 {
                for i in 0..4 {
                    let offset = if MODE != 3 {
                        (k + i) * 17 * 4
                    } else {
                        (i * K + k) * 17
                    };
                    _mm_prefetch::<_MM_HINT_T0>(ahead.as_ptr().add(offset).cast());
                }
            }
            let row = |r: usize| {
                let p = tile.as_ptr().add((r * K + k) * 17);
                let a = _mm512_loadu_si512(p.cast());
                let b = _mm512_castsi128_si512(_mm_loadu_si32(p.add(64).cast()));
                let q = _mm512_permutex2var_epi8(a, idx, b);
                let mask = _mm512_set1_epi8(15);
                let high = _mm512_srli_epi32::<4>(q);
                let l = if PF / 10 == 1 || PF / 10 == 2 {
                    _mm512_shuffle_epi8(lut, _mm512_and_si512(q, mask))
                } else { _mm512_permutexvar_epi8(q, lut) };
                let h = if PF / 10 == 1 {
                    _mm512_shuffle_epi8(lut, _mm512_and_si512(high, mask))
                } else if PF / 10 == 0 {
                    _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(q), lut)
                } else { _mm512_permutexvar_epi8(high, lut) };
                (a, (l, h))
            };
            let (a, u) = row(0);
            let (b, v) = row(1);
            let (c, w) = row(2);
            let (d, z) = row(3);
            let ab = _mm512_permutex2var_epi8(a, exp, b);
            let cd = _mm512_permutex2var_epi8(c, exp, d);
            let e = if EXPANDED {
                // The exponent is already replicated across each dword.
                _mm512_srli_epi32::<24>(_mm512_unpacklo_epi64(ab, cd))
            } else {
                let packed = _mm512_unpacklo_epi16(ab, cd);
                _mm512_and_si512(
                    _mm512_srlv_epi32(packed, _mm512_set4_epi32(24, 16, 8, 0)),
                    _mm512_set1_epi32(255),
                )
            };
            let normal = _mm512_slli_epi32::<23>(_mm512_sub_epi32(e, _mm512_set1_epi32(1)));
            let small = _mm512_slli_epi32::<21>(_mm512_add_epi32(e, _mm512_set1_epi32(1)));
            let scale = _mm512_castsi512_ps(_mm512_max_epi32(normal, small));

            // Share decoded weights and exponents across all routed columns.
            for col in 0..N {
                let x = xs[col];
                let mut sum = sums[col];
                let Group {
                    lo,
                    hi,
                    corr,
                    factors,
                } = if MODE >= 5 {
                    *prepared.get_unchecked(col * (K / 4) + k / 4)
                } else {
                    group::<MODE>(x, &scales[col], k)
                };
                let [u, v, w, z] = [u, v, w, z].map(|(l, h)| {
                    if MODE == 1 {
                        let init = _mm512_sub_epi32(zero, corr);
                        return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(init, l, lo), h, hi);
                    }
                    let seed = if MODE == 6 { corr } else { zero };
                    let dot = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(seed, l, lo), h, hi);
                    if MODE >= 6 {
                        return dot;
                    }
                    _mm512_sub_epi32(dot, corr)
                });
                // Each 128-bit lane now holds the four row totals for one block.
                let pair = |a, b| {
                    _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b))
                };
                let p = pair(u, v);
                let q = pair(w, z);
                let dots =
                    _mm512_add_epi32(_mm512_unpacklo_epi64(p, q), _mm512_unpackhi_epi64(p, q));
                let dots = if MODE == 7 {
                    _mm512_sub_epi32(dots, corr)
                } else {
                    dots
                };
                let terms = _mm512_mul_ps(_mm512_mul_ps(scale, factors), _mm512_cvtepi32_ps(dots));
                sum = _mm_add_ps(sum, _mm512_castps512_ps128(terms));
                sum = _mm_add_ps(sum, _mm512_extractf32x4_ps::<1>(terms));
                sum = _mm_add_ps(sum, _mm512_extractf32x4_ps::<2>(terms));
                sum = _mm_add_ps(sum, _mm512_extractf32x4_ps::<3>(terms));

                sums[col] = sum;
            }
        }
        sums.map(|s| core::mem::transmute::<__m128, [f32; 4]>(s))
    }
}

// Caller supplies n whole rows in groups of four and N output columns of stride 16.
#[inline(always)]
pub(super) unsafe fn batch<const N: usize, const K: usize>(
    w: *const u8,
    inputs: *const *const Block,
    dst: *mut f32,
    n: usize,
) {
    use super::Activation;
    debug_assert!(n <= 16 && n % 4 == 0);
    unsafe {
        let xs: [&[Block]; N] =
            core::array::from_fn(|i| core::slice::from_raw_parts(*inputs.add(i), K));
        let scales: [[f32; K]; N] =
            core::array::from_fn(|c| core::array::from_fn(|k| xs[c].get_unchecked(k).factor()));
        for r in (0..n).step_by(4) {
            let tile = core::slice::from_raw_parts(w.add(r * K * 17), 4 * K * 17);
            let ys = project_many::<K, N, 0, 0, false>(tile, xs, &scales, &[], &[]);
            for (c, y) in ys.iter().enumerate() {
                core::ptr::copy_nonoverlapping(y.as_ptr(), dst.add(c * 16 + r), 4);
            }
        }
    }
}

#[test]
fn raw4_matches_scalar() {
    extern crate std;
    use std::vec;
    fn check<const K: usize, const G: usize>() {
        let x = core::array::from_fn::<_, K, _>(|k| Block {
            scale: (1u16 + (k * 13 % 32) as u16).to_le_bytes(),
            values: core::array::from_fn(|i| (i * 197 + k * 89) as i8),
        });
        let mut bytes = vec![0u8; 1 + 4 * K * 17];
        let w = &mut bytes[1..];
        for base in 0..256 {
            for (j, block) in w.chunks_exact_mut(17).enumerate() {
                block[0] = (base + j % K * 11 + j / K * 17) as u8;
                for (i, b) in block[1..].iter_mut().enumerate() {
                    *b = (base * 43 + j * 73 + i * 157 + j / K) as u8;
                }
            }
            let mut y = [0.; 4];
            super::tile::<K, 3>(w, &x, &mut y);
            let mut got = [0.; 4];
            prepared_panel::<K, G, 5, 0, false>(w, &prepare::<K, G, 5>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 6, 0, false>(w, &prepare::<K, G, 6>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 7, 0, false>(w, &prepare::<K, G, 7>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 6, 0, true>(w, &prepare::<K, G, 6>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 7, 0, true>(w, &prepare::<K, G, 7>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            for (r, row) in w.chunks_exact(17 * K).enumerate() {
                let expected = super::reference(row, &x);
                assert!(expected.is_finite());
                assert_eq!(
                    y[r].to_bits(),
                    expected.to_bits(),
                    "K={K} base={base} row={r}"
                );
            }
        }
    }
    check::<24, 6>();
    check::<128, 32>();
}

#[test]
fn shared_jobs_match_separate_columns_across_panels() {
    extern crate std;
    use std::vec;
    if !super::use_raw4() {
        return;
    }
    fn check<const K: usize>() {
        const ROWS: usize = 48;
        let mut w = vec![0u8; ROWS * K * 17 + 1];
        let mut seed = 19u32;
        for block in w[1..].chunks_exact_mut(17) {
            block.fill_with(|| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            });
            block[0] = 108 + block[0] % 30;
        }
        let x: [[Block; K]; 16] = core::array::from_fn(|c| {
            core::array::from_fn(|k| Block {
                scale: (0x2800u16 + (c * 83 + k * 29) as u16).to_le_bytes(),
                values: core::array::from_fn(|i| (i * 31 + k * 53 + c * 107) as i8),
            })
        });
        let inputs = x.each_ref().map(|a| a.as_ptr());
        let mut expected = [[-1f32; ROWS + 2]; 16];
        for (input, out) in inputs.iter().zip(&mut expected) {
            assert!(unsafe { job(w[1..].as_ptr(), *input, out[1..].as_mut_ptr(), ROWS, K) });
        }
        for n in (2..=8).chain((K == 24).then_some(16)) {
            let mut got = [[-1f32; ROWS + 2]; 16];
            let dst = got.each_mut().map(|a| a[1..].as_mut_ptr());
            assert!(unsafe {
                shared_shuffle_job(w[1..].as_ptr(), inputs.as_ptr(), dst.as_ptr(), ROWS, K, n)
            });
            for c in 0..16 {
                let reference = if c < n { expected[c] } else { [-1.; ROWS + 2] };
                assert_eq!(got[c].map(f32::to_bits), reference.map(f32::to_bits));
            }
        }
    }
    check::<24>();
    check::<128>();
}

#[test]
fn shared_matches_generic_with_partial_tiles() {
    fn check<const N: usize, const K: usize>() {
        extern crate std;
        use std::vec;
        let xs: [[Block; K]; N] = core::array::from_fn(|c| {
            core::array::from_fn(|k| Block {
                scale: (0x2800u16 + (c * 79 + k * 11) as u16).to_le_bytes(),
                values: core::array::from_fn(|i| (i * 53 + c * 17 + k * 79) as i8),
            })
        });
        let ptrs = xs.each_ref().map(|x| x.as_ptr());
        for n in [4, 8, 12, 16] {
            let mut w = vec![0u8; 1 + n * K * 17];
            for (i, b) in w[1..].chunks_exact_mut(17).enumerate() {
                b.fill((i * 113) as u8);
                b[0] = 110 + (i % 20) as u8;
            }
            let mut expected = [-1f32; 129];
            let mut got = expected;
            unsafe {
                super::batch_generic::<N, K>(
                    w[1..].as_ptr(),
                    ptrs.as_ptr(),
                    expected.as_mut_ptr(),
                    n,
                );
                batch::<N, K>(w[1..].as_ptr(), ptrs.as_ptr(), got.as_mut_ptr(), n);
            }
            assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits));
            if n == 16 && super::use_raw4() {
                // Independent output rows can follow the expert routing in any order.
                let mut rows = [[-1.; 18]; N];
                let dst = rows.each_mut().map(|r| r[1..].as_mut_ptr());
                assert!(unsafe {
                    shared_job(w[1..].as_ptr(), ptrs.as_ptr(), dst.as_ptr(), n, K, N)
                });
                for (row, reference) in rows.iter().zip(expected.chunks_exact(16)) {
                    assert_eq!((row[0], row[17]), (-1., -1.));
                    assert!(row[1..17]
                        .iter()
                        .zip(reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }
    fn shapes<const N: usize>() {
        check::<N, 24>();
        check::<N, 128>();
    }
    shapes::<2>();
    shapes::<3>();
    shapes::<4>();
    shapes::<5>();
    shapes::<6>();
    shapes::<7>();
    shapes::<8>();
}

#[inline(never)]
pub(super) fn panel<const K: usize, const MODE: u8>(
    weights: &[u8],
    x: &[Block; K],
    out: &mut [f32],
) {
    use super::Activation;
    let scales: [f32; K] = core::array::from_fn(|k| x[k].factor());
    let bytes = 4 * K * 17;
    for (r, (tile, y)) in weights
        .chunks_exact(bytes)
        .zip(out.chunks_exact_mut(4))
        .enumerate()
    {
        let ahead = weights.get((r + 1) * bytes..(r + 2) * bytes).unwrap_or(&[]);
        let v = unsafe {
            project_many::<K, 1, MODE, 0, false>(
                tile,
                [x],
                core::array::from_ref(&scales),
                ahead,
                &[],
            )
        };
        y.copy_from_slice(&v[0]);
    }
}

#[test]
#[ignore = "synthetic direct Expert queue with mixed column counts"]
fn profile_queue() {
    extern crate std;
    use std::{
        hint::black_box,
        println,
        sync::{
            atomic::{AtomicU32, Ordering::Relaxed},
            Barrier,
        },
        thread,
        time::Instant,
        vec,
    };
    #[inline(never)]
    fn project_tile<const K: usize, const G: usize>(
        mode: usize,
        w: &[u8],
        x: &[[Block; K]; 3],
        y: &mut [f32; 48],
        n: usize,
    ) {
        let ptrs = x.each_ref().map(|v| v.as_ptr());
        unsafe {
            match (mode, n) {
                (0, 1) => super::tile::<K, 1>(w, &x[0], &mut y[..16]),
                (0, 2) => {
                    super::batch_generic::<2, K>(w.as_ptr(), ptrs.as_ptr(), y.as_mut_ptr(), 16)
                }
                (0, 3) => {
                    super::batch_generic::<3, K>(w.as_ptr(), ptrs.as_ptr(), y.as_mut_ptr(), 16)
                }
                (1, 1) => super::tile::<K, 3>(w, &x[0], &mut y[..16]),
                (3, 1) => panel::<K, 1>(w, &x[0], &mut y[..16]),
                (6..=7, 1) => {
                    prepared_panel::<K, G, 5, 0, false>(w, &prepare::<K, G, 5>(&x[0]), &mut y[..16])
                }
                (5, 1) => panel::<K, 4>(w, &x[0], &mut y[..16]),
                (4, 1) => panel::<K, 3>(w, &x[0], &mut y[..16]),
                (_, 1) => super::qrox_rust_mxfp4(w.as_ptr(), ptrs[0], y.as_mut_ptr(), 16, K),
                _ => super::qrox_mxfp4_batch(w.as_ptr(), ptrs.as_ptr(), y.as_mut_ptr(), 16, K, n),
            }
        }
    }
    // Read one full job in ascending order. Consume all bytes without
    // decoding weights, using four independent accumulators.
    #[inline(never)]
    fn scan(bytes: &[u8]) {
        assert_eq!(bytes.len() % 64, 0);
        unsafe {
            let mut acc = [_mm512_setzero_si512(); 4];
            for chunk in bytes.chunks_exact(256) {
                for (i, a) in acc.iter_mut().enumerate() {
                    *a =
                        _mm512_xor_si512(*a, _mm512_loadu_si512(chunk.as_ptr().add(i * 64).cast()));
                }
            }
            for (i, chunk) in bytes
                .chunks_exact(256)
                .remainder()
                .chunks_exact(64)
                .enumerate()
            {
                acc[i] = _mm512_xor_si512(acc[i], _mm512_loadu_si512(chunk.as_ptr().cast()));
            }
            black_box(acc);
        }
    }
    fn bench<const K: usize, const G: usize>(width: usize, partitions: u32) {
        let mixed = width == 0 || width == 69;
        let threads = thread::available_parallelism().unwrap().get().min(4);
        let mut counts = [0i64; 256];
        if width == 69 {
            counts[..59].fill(1); counts[59..68].fill(2); counts[68]=3;
        } else if mixed {
            counts[..32].fill(1);
            counts[32..42].fill(2);
            counts[42..46].fill(3);
            counts[46..49].copy_from_slice(&[4, 5, 7]);
        } else {
            counts[..10].fill(1);
            if width > 1 {
                counts[..80 / width].fill(width as i64);
            }
        }
        let mut tasks = [0u32; 256];
        let tiles = 98304 / K / 16;
        // Use the same row spans as a larger server even when only four
        // cores are available. This does not simulate its memory bandwidth.
        let total = super::expert_tasks(&counts, tiles as u32, partitions, &mut tasks);
        let experts = if width == 69 { 69 } else if mixed {
            49
        } else if width > 1 {
            80 / width
        } else {
            10
        };
        // Cycle through distinct projections to exceed the warm single-expert case.
        let copies = if width == 1 { 13 } else { 3 };
        let mut w = vec![0u8; copies * experts * 98304 * 17];
        for (i, b) in w.chunks_exact_mut(17).enumerate() {
            for (j,v) in b.iter_mut().enumerate() { *v = (i * 37 + j * 59 + i * j) as u8; }
            b[0] = 115 + (i % 16) as u8;
        }
        let x: [[Block; K]; 3] = core::array::from_fn(|c| {
            core::array::from_fn(|k| Block {
                scale: (0x2600u16 + (c * 37 + k * 5) as u16).to_le_bytes(),
                values: core::array::from_fn(|i| (i * 17 + k * 43 + c * 71) as i8),
            })
        });
        for n in 1..=3 {
            let mut expected = [-1.; 48];
            project_tile::<K, G>(0, &w[..K * 272], &x, &mut expected, n);
            for mode in 1..=7 {
                let mut got = [-1.; 48];
                project_tile::<K, G>(mode, &w[..K * 272], &x, &mut got, n);
                assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits));
            }
        }
        if super::use_raw4() {
            let ptrs = x.each_ref().map(|a| a.as_ptr());
            for cols in 2..=3 {
                let mut rows = core::array::from_fn::<_, 3, _>(|_| vec![f32::NAN; tiles * 16 + 2]);
                let out = rows.each_mut().map(|y| y[1..].as_mut_ptr());
                for (n, k, c) in [(0, K, cols), (17, K, cols), (16, 32, cols), (16, K, 9)] {
                    assert!(!unsafe {
                        shared_job(w.as_ptr(), ptrs.as_ptr(), out.as_ptr(), n, k, c)
                    });
                }
                assert!(rows.iter().flatten().all(|v| v.is_nan()));
                let out = rows.each_mut().map(|y| y[1..].as_mut_ptr());
                assert!(unsafe {
                    shared_job(w.as_ptr(), ptrs.as_ptr(), out.as_ptr(), tiles * 16, K, cols)
                });
                assert!(rows
                    .iter()
                    .all(|y| y[0].is_nan() && y[tiles * 16 + 1].is_nan()));
                assert!(rows[cols..].iter().flatten().all(|v| v.is_nan()));
                for t in 0..tiles {
                    let mut expected = [0.; 48];
                    project_tile::<K, G>(
                        0,
                        &w[t * K * 272..(t + 1) * K * 272],
                        &x,
                        &mut expected,
                        cols,
                    );
                    for c in 0..cols {
                        for r in 0..16 {
                            assert_eq!(
                                rows[c][1 + t * 16 + r].to_bits(),
                                expected[16 * c + r].to_bits()
                            );
                        }
                    }
                }
            }
            for kernel in [
                job,
                shuffle1, shuffle2, shuffle3, job_prefetch::<1>,
                job_prefetch::<2>,
                job_prefetch::<3>,
                job_prefetch::<4>,
                job_prefetch::<5>,
            ] {
                let mut rows = vec![f32::NAN; tiles * 16 + 2];
                assert!(unsafe {
                    kernel(
                        w.as_ptr(),
                        x[0].as_ptr(),
                        rows[1..].as_mut_ptr(),
                        tiles * 16,
                        K,
                    )
                });
                assert!(rows[0].is_nan() && rows[tiles * 16 + 1].is_nan());
                for t in 0..tiles {
                    let mut expected = [0.; 48];
                    project_tile::<K, G>(
                        0,
                        &w[t * K * 272..(t + 1) * K * 272],
                        &x,
                        &mut expected,
                        1,
                    );
                    for r in 0..16 {
                        assert_eq!(rows[1 + t * 16 + r].to_bits(), expected[r].to_bits());
                    }
                }
            }
        }
        let sync = Barrier::new(threads + 1);
        let next = AtomicU32::new(0);
        const MODES: usize = 6;
        let mut times = [[0.; 33]; MODES];
        thread::scope(|scope| {
            for tid in 0..threads {
                let (sync, next, w, x) = (&sync, &next, &w, &x);
                scope.spawn(move || {
                    let mut y = [0.; 48];
                    let mut rows = [0.; 4096];
                    let mut multi = [[0f32; 4096]; 7];
                    let ptrs: [_; 7] = core::array::from_fn(|i| x[i % 3].as_ptr());
                    for r in 0..36 {
                        for j in 0..MODES {
                            let mode = [11, 12, 13, 14, 15, 18][(r + j) % MODES];
                            sync.wait();
                            let mut job = tid as u32;
                            let mut start = 0;
                            for (a, &parts) in tasks.iter().take(experts).enumerate() {
                                while job < start + parts {
                                    let part = (job - start) as usize;
                                    // Rotate on each invocation, not just between rounds.
                                    let offset = ((r * MODES + j) % copies * experts + a) * tiles;
                                    if mode == 15 {
                                        let lo = part * tiles / parts as usize;
                                        let hi = (part + 1) * tiles / parts as usize;
                                        scan(&w[(offset + lo) * K * 272..(offset + hi) * K * 272]);
                                        job = next.fetch_add(1, Relaxed);
                                        continue;
                                    }
                                    if (mode == 18 || (11..=14).contains(&mode)) && counts[a] > 1 {
                                        let t = part * tiles / parts as usize;
                                        let n = ((part + 1) * tiles / parts as usize - t) * 16;
                                        let pos = (offset + t) * K * 272;
                                        let out = multi.each_mut().map(|y| y.as_mut_ptr());
                                        if unsafe {
                                            (if mode == 13 || mode == 14 { shared_shuffle_job } else { shared_job })(
                                                w[pos..].as_ptr(),
                                                ptrs.as_ptr(),
                                                out.as_ptr(),
                                                n,
                                                K,
                                                counts[a] as usize,
                                            )
                                        } {
                                            black_box(&multi);
                                            job = next.fetch_add(1, Relaxed);
                                            continue;
                                        }
                                    }
                                    if mode >= 8 && counts[a] == 1 {
                                        let t = part * tiles / parts as usize;
                                        let n = ((part + 1) * tiles / parts as usize - t) * 16;
                                        let pos = (offset + t) * K * 272;
                                        if unsafe {
                                            let kernel = match mode {
                                                9 => job_mode::<6, 0, false>,
                                                10 => job_mode::<7, 0, false>,
                                                11 | 18 => self::job,
                                                12 => shuffle1,
                                                13 => self::job,
                                                14 => shuffle1,
                                                16 => job_prefetch::<4>,
                                                17 => job_prefetch::<5>,
                                                _ => job_mode::<5, 0, false>,
                                            };
                                            kernel(
                                                w[pos..].as_ptr(),
                                                x[0].as_ptr(),
                                                rows.as_mut_ptr(),
                                                n,
                                                K,
                                            )
                                        } {
                                            black_box(&rows[..n]);
                                            job = next.fetch_add(1, Relaxed);
                                            continue;
                                        }
                                    }
                                    let groups = (mode == 7 && counts[a] == 1)
                                        .then(|| prepare::<K, G, 5>(&x[0]));
                                    for t in part * tiles / parts as usize
                                        ..(part + 1) * tiles / parts as usize
                                    {
                                        let pos = (offset + t) * K * 272;
                                        if let Some(ref g) = groups {
                                            prepared_panel::<K, G, 5, 0, false>(
                                                &w[pos..pos + K * 272],
                                                g,
                                                &mut y[..16],
                                            );
                                        } else {
                                            project_tile::<K, G>(
                                                mode,
                                                &w[pos..pos + K * 272],
                                                x,
                                                &mut y,
                                                counts[a] as usize,
                                            );
                                        }
                                        black_box(&y);
                                    }
                                    job = next.fetch_add(1, Relaxed);
                                }
                                start += parts;
                                if job >= total {
                                    break;
                                }
                            }
                            sync.wait();
                        }
                    }
                });
            }
            for r in 0..36 {
                for j in 0..MODES {
                    next.store(threads as u32, Relaxed);
                    let start = Instant::now();
                    sync.wait();
                    sync.wait();
                    if r >= 3 {
                        times[(r + j) % MODES][r - 3] = start.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
        });
        let [base, m6, m7, correction, scan, repeat] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[16]
        });
        println!("queue32 experts={experts} K={K} partitions={partitions} threads={threads} base={base:.4} shuffle={m6:.4} shared={m7:.4} both={correction:.4} scan={scan:.4} repeat={repeat:.4}");
    }
    for width in [0, 69, 1, 0] {
        bench::<24, 6>(width, 32);
        bench::<128, 32>(width, 32);
    }
}

#[test]
#[ignore]
fn profile_shared_widths() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec};
    if !super::use_raw4() {
        return;
    }
    fn bench<const K: usize>() {
        let rows = 98304 / K;
        let experts = 32;
        let mut weights = vec![0u8; rows * K * 17 * experts + 1];
        for (i, b) in weights[1..].chunks_exact_mut(17).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 59 + j * 83) as u8;
            }
            b[0] = 110 + (i % 23) as u8;
        }
        let x: [[Block; K]; 16] = core::array::from_fn(|c| {
            core::array::from_fn(|k| Block {
                values: core::array::from_fn(|i| (i * 17 + k * 43 + c * 71) as i8),
                scale: (0x2600u16 + (c * 37 + k * 5) as u16).to_le_bytes(),
            })
        });
        let inputs = x.each_ref().map(|a| a.as_ptr());
        for cols in (4..=8).chain((K == 24).then_some(16)) {
            for span in [16, 128, rows] {
                let mut outputs =
                    core::array::from_fn::<_, 2, _>(|_| vec![-9999f32; cols * (rows + 2)]);
                let mut times = [[0.; 9]; 2];
                for round in 0..11 {
                    for order in 0..2 {
                        let mode = (round + order) % 2;
                        let out = &mut outputs[mode];
                        let start = Instant::now();
                        for expert in weights[1..].chunks_exact(rows * K * 17) {
                            for r in (0..rows).step_by(span) {
                                let ptrs = core::array::from_fn::<_, 16, _>(|c| {
                                    out.as_mut_ptr().wrapping_add(c * (rows + 2) + 1 + r)
                                });
                                unsafe {
                                    if mode == 1 {
                                        assert!(super::qrox_nano_shared_job(
                                            expert[r * K * 17..].as_ptr(),
                                            inputs.as_ptr(),
                                            ptrs.as_ptr(),
                                            span,
                                            K,
                                            cols
                                        ));
                                    } else if cols == 16 {
                                        for c in [0, 8] {
                                            assert!(super::qrox_nano_shared_job(
                                                expert[r * K * 17..].as_ptr(),
                                                inputs.as_ptr().add(c),
                                                ptrs.as_ptr().add(c),
                                                span,
                                                K,
                                                8
                                            ));
                                        }
                                    } else {
                                        let mut buf = [0f32; 128];
                                        for t in (0..span).step_by(16) {
                                            let w = expert[(r + t) * K * 17..].as_ptr();
                                            if cols == 8 && !super::qrox_nano_join(K, cols) {
                                                for c in [0, 4] {
                                                    super::qrox_mxfp4_batch(
                                                        w,
                                                        inputs.as_ptr().add(c),
                                                        buf.as_mut_ptr().add(16 * c),
                                                        16,
                                                        K,
                                                        4,
                                                    );
                                                }
                                            } else {
                                                super::qrox_mxfp4_batch(
                                                    w,
                                                    inputs.as_ptr(),
                                                    buf.as_mut_ptr(),
                                                    16,
                                                    K,
                                                    cols,
                                                );
                                            }
                                            for c in 0..cols {
                                                core::ptr::copy_nonoverlapping(
                                                    buf.as_ptr().add(16 * c),
                                                    ptrs[c].add(t),
                                                    16,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            black_box(&out);
                        }
                        if round >= 2 {
                            times[mode][round - 2] = start.elapsed().as_secs_f64() * 1000.;
                        }
                    }
                    if round == 0 {
                        assert!(outputs[0]
                            .iter()
                            .zip(&outputs[1])
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                }
                let [base, new] = times.map(|mut a| {
                    a.sort_unstable_by(f64::total_cmp);
                    a[4]
                });
                println!("wide_job K={K} cols={cols} span={span} base={base:.3} shared={new:.3} gain={:.3}",base/new);
            }
        }
    }
    bench::<24>();
    bench::<128>();
}

#[test]
#[ignore = "single-worker time and simulated 32-worker completion"]
fn profile_queue32() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    if !super::use_raw4() {
        return;
    }
    fn bench<const K: usize>(single: bool) {
        let rows = 98304 / K;
        let mut cols = vec![];
        let bins = if single {
            [10, 0, 0, 0, 0, 0, 0, 0]
        } else {
            [32, 10, 4, 1, 1, 0, 1, 0]
        };
        for (j, n) in bins.into_iter().enumerate() {
            cols.extend(core::iter::repeat_n(j + 1, n));
        }
        let mut weights = vec![0u8; rows * K * 17 * cols.len() + 1];
        for (i, b) in weights[1..].chunks_exact_mut(17).enumerate() {
            b[0] = 110 + (i % 23) as u8;
            for (j, v) in b[1..].iter_mut().enumerate() {
                *v = (i * 37 + j * 59 + i * j) as u8;
            }
        }
        let x: [[Block; K]; 8] = core::array::from_fn(|c| {
            core::array::from_fn(|k| Block {
                values: core::array::from_fn(|i| (i * 17 + k * 43 + c * 71) as i8),
                scale: (0x2600u16 + (c * 37 + k * 5) as u16).to_le_bytes(),
            })
        });
        let inputs = x.each_ref().map(|v| v.as_ptr());
        let mut y = vec![0f32; rows * cols.iter().sum::<usize>()];
        let mut reference = Vec::new();
        let mut times = [[[0u64; 3]; 21]; 6];
        let mut widths = [[[0u64; 8]; 21]; 6];
        let mut seed = 123456789u32;
        for rep in 0..24 {
            for i in 1..cols.len() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                cols.swap(i, seed as usize % (i + 1));
            }
            for order in 0..6 {
                let mode = (rep + order) % 6;
                let factor = 8;
                let counts: Vec<_> = cols.iter().map(|&v| v as i64).collect();
                let mut parts = vec![0; cols.len()];
                let jobs = super::expert_tasks(&counts, (rows / 16) as u32, 4 * factor, &mut parts);
                let mut workers = [0u64; 32];
                let mut offset = 0;
                y.fill(f32::NAN);
                for ((w, &n), p) in weights[1..]
                    .chunks_exact(rows * K * 17)
                    .zip(&cols)
                    .zip(parts)
                {
                    let p = p as usize;
                    for i in 0..p {
                        let r = 16 * (i * (rows / 16) / p);
                        let len = 16 * ((i + 1) * (rows / 16) / p) - r;
                        let out = core::array::from_fn::<_, 8, _>(|c| {
                            y.as_mut_ptr().wrapping_add(offset + c * rows + r)
                        });
                        let ptr = w[r * K * 17..].as_ptr();
                        let start = Instant::now();
                        unsafe {
                            if n == 1 {
                                assert!(match mode {
                                    0 => job(ptr, inputs[0], out[0], len, K),
                                    1 => job_mode::<6, 2, true>(ptr, inputs[0], out[0], len, K),
                                    2 => job_mode::<6, 1, true>(ptr, inputs[0], out[0], len, K),
                                    3 => job_mode::<6, 5, true>(ptr, inputs[0], out[0], len, K),
                                    4 => job_mode::<6, 2, false>(ptr, inputs[0], out[0], len, K),
                                    _ => job_mode::<7, 2, true>(ptr, inputs[0], out[0], len, K),
                                });
                            } else {
                                assert!(shared_job(ptr, inputs.as_ptr(), out.as_ptr(), len, K, n));
                            }
                        }
                        let elapsed = start.elapsed().as_nanos() as u64;
                        if rep >= 3 {
                            widths[mode][rep - 3][n - 1] += elapsed;
                        }
                        let worker = workers.iter_mut().min().unwrap();
                        *worker += elapsed;
                    }
                    offset += n * rows;
                }
                black_box(&y);
                if order == 0 {
                    reference.clone_from(&y);
                } else {
                    assert!(y
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits() && a.is_finite()));
                }
                if rep >= 3 {
                    times[mode][rep - 3] = [
                        workers.iter().sum(),
                        *workers.iter().max().unwrap(),
                        jobs as u64,
                    ];
                }
            }
        }
        for (mode, samples) in times.into_iter().enumerate() {
            for c in 0..8 {
                let mut t = widths[mode].map(|v| v[c]);
                t.sort_unstable();
                if t[10] > 0 {
                    println!(
                        "layout k={K} single={single} mode={mode} n={} ns={}",
                        c + 1,
                        t[10]
                    );
                }
            }
            let mut work = samples.map(|s| s[0]);
            work.sort_unstable();
            let mut end = samples.map(|s| s[1]);
            end.sort_unstable();
            println!(
                "queue32 mode={mode} K={K} single={single} factor={} tasks={} work_ns={} estimated_ns={}",
                8,
                samples[0][2],
                work[10],
                end[10]
            );
        }
    }
    for single in [true, false] {
        bench::<128>(single);
    }
}
