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
        project_many::<K, 1, 0, 0, false, 0, 0>(tile, [x], core::array::from_ref(scales), &[], &[])
            [0]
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
            6 | 8 => _mm512_sub_epi32(zero, corr),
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
        assert!(G * 4 == K && MODE >= 5 && MODE <= 8);
    }
    let scales: [f32; K] = core::array::from_fn(|k| x[k].factor());
    core::array::from_fn(|g| unsafe { group::<MODE>(x, &scales, g * 4) })
}

#[cfg(test)]
#[inline(always)]
fn compact<const K: usize, const G: usize, const MODE: u8>(x: &[Block; K]) -> [Group; G] {
    use super::Activation;
    const {
        assert!(G * 4 == K);
    }
    core::array::from_fn(|g| unsafe {
        // G * 4 == K guarantees four complete blocks for each index.
        let block = x.as_chunks::<4>().0.get_unchecked(g);
        let scales: [f32; 4] = core::array::from_fn(|i| block[i].factor());
        group::<MODE>(block, &scales, 0)
    })
}

#[cfg(test)]
#[inline(never)]
fn single_panel<
    const K: usize,
    const G: usize,
    const M: u8,
    const PF: u8,
    const E: bool,
    const C: bool,
>(
    w: &[u8],
    x: &[Block; K],
    y: &mut [f32],
) {
    let groups = if C {
        compact::<K, G, M>(x)
    } else {
        prepare::<K, G, M>(x)
    };
    prepared_panel::<K, G, M, PF, E, 0>(w, &groups, y);
}

#[inline(always)]
fn prepared_panel<
    const K: usize,
    const G: usize,
    const MODE: u8,
    const PF: u8,
    const EXPANDED: bool,
    const LOOKUP: u8,
>(
    weights: &[u8],
    groups: &[Group; G],
    out: &mut [f32],
) {
    const {
        assert!(G * 4 == K && MODE >= 5 && MODE <= 8);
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
            project_many::<K, 1, MODE, PF, EXPANDED, LOOKUP, 0>(
                tile,
                [&[]],
                &[[0.; K]],
                ahead,
                groups,
            )
        };
        y.copy_from_slice(&v[0]);
    }
}

// Keep per-column Q8 permutations and corrections live across a worker's
// row range. The routed destinations need not be adjacent.
#[inline(never)]
unsafe fn shared<
    const K: usize,
    const G: usize,
    const N: usize,
    const MODE: u8,
    const LAYOUT: u8,
    const EXPANDED: bool,
    const LOOKUP: u8,
    const SIMD: bool,
>(
    w: *const u8,
    inputs: *const *const Block,
    outputs: *const *mut f32,
    n: usize,
) {
    use super::Activation;
    const {
        assert!(G * 4 == K && MODE >= 5 && MODE <= 8);
    }
    unsafe {
        // Construct in place. Returning a whole column from array::from_fn
        // can copy the 8 KiB K=128 column twice before its first use.
        let mut storage = core::mem::MaybeUninit::<[[Group; G]; N]>::uninit();
        let ptr = storage.as_mut_ptr().cast::<Group>();
        for c in 0..N {
            let x = &*(*inputs.add(c)).cast::<[Block; K]>();
            for (g, block) in x.as_chunks::<4>().0.iter().enumerate() {
                let scales: [f32; 4] = if SIMD {
                    // Pack four strided half scales into the low 64 bits for F16C.
                    let h = block.each_ref().map(|b| i16::from_le_bytes(b.scale));
                    let v = _mm_setr_epi16(h[0], h[1], h[2], h[3], 0, 0, 0, 0);
                    core::mem::transmute::<__m128, [f32; 4]>(_mm_cvtph_ps(v))
                } else {
                    core::array::from_fn(|i| block[i].factor())
                };
                // In the striped layout the inner column loop reads adjacent
                // 256-byte groups instead of stepping by 8 KiB on down.
                ptr.add(if LAYOUT == 1 { g * N + c } else { c * G + g })
                    .write(group::<MODE>(block, &scales, 0));
            }
        }
        // Exactly K/4 groups were written for each of the N columns.
        let groups = storage.assume_init_ref();
        let weights = core::slice::from_raw_parts(w, n * K * 17);
        let bytes = 4 * K * 17;
        for (r, tile) in weights.chunks_exact(bytes).enumerate() {
            let ahead = weights.get((r + 1) * bytes..(r + 2) * bytes).unwrap_or(&[]);
            let v = project_many::<K, N, MODE, 2, EXPANDED, LOOKUP, LAYOUT>(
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

// Shared jobs on AMD families 19h and 1Ah preserve block order.
const ORDERED: u8 = 2;
const PAIRS: u8 = 3;
const SELECTED: u8 = 4;

pub(super) unsafe fn shared_job(
    w: *const u8,
    inputs: *const *const Block,
    outputs: *const *mut f32,
    n: usize,
    k: usize,
    cols: usize,
) -> bool {
    dispatch_lookup::<true, SELECTED, false, true, 0, false, true>(w, inputs, outputs, n, k, cols)
}

#[cfg(test)]
unsafe fn shared_dispatch<
    const AUTO: bool,
    const LAYOUT: u8,
    const EXPANDED: bool,
    const TUNE: bool,
>(
    w: *const u8,
    inputs: *const *const Block,
    outputs: *const *mut f32,
    n: usize,
    k: usize,
    cols: usize,
) -> bool {
    dispatch_lookup::<AUTO, LAYOUT, EXPANDED, TUNE, 0, false, false>(w, inputs, outputs, n, k, cols)
}

unsafe fn dispatch_lookup<
    const AUTO: bool,
    const LAYOUT: u8,
    const EXPANDED: bool,
    const TUNE: bool,
    const LOOKUP: u8,
    const SIMD: bool,
    const PICK: bool,
>(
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
            // Zen 5 benefits from packed reductions except for two short
            // up jobs. Retain the original correction on family 19h.
            let zen5 = super::raw4_cpu(false);
            // Family 1Ah: short down tails at widths 3 and 6 regress.
            // For up, those widths benefit only on the smallest row span.
            let paired = match ($k, $n) {
                (24, 2 | 7) | (128, 7) => n >= 128,
                (24, 3 | 6) => n == 16,
                (128, 2) => true,
                _ => false,
            };
            // On Zen 5 only these up spans benefit from lane-local nibble
            // tables in the eight-slot queue. Keep the reduction, exponent
            // layout and arithmetic identical to the selected paths below.
            if PICK && zen5 && $k == 24 {
                if $n == 5 && n == 256 {
                    shared::<24, 6, 5, 8, SELECTED, false, 1, SIMD>(w, inputs, outputs, n);
                    return true;
                }
                if $n == 6 && matches!(n, 192 | 208) {
                    shared::<24, 6, 6, 8, SELECTED, true, 2, SIMD>(w, inputs, outputs, n);
                    return true;
                }
            }
            // On family 19h the two-column gain was unstable on replay.
            if TUNE && !zen5 && $k == 24 && n == 16 && $n == 4 {
                shared::<24, 6, 4, 6, PAIRS, true, LOOKUP, SIMD>(w, inputs, outputs, n)
            } else if TUNE && zen5 && $k == 24 && $n == 7 && n == 16 {
                // Keep mode 7 for this short up job, including its narrow sums.
                shared::<24, 6, 7, 7, SELECTED, true, LOOKUP, SIMD>(w, inputs, outputs, n)
            } else if TUNE
                && zen5
                && (($k == 24 && matches!($n, 3 | 6) && n >= 128)
                    || ($k == 128 && $n == 3 && n == 16))
            {
                shared::<$k, $g, $n, 8, SELECTED, true, LOOKUP, SIMD>(w, inputs, outputs, n)
            } else if LAYOUT == SELECTED && zen5 && paired {
                shared::<$k, $g, $n, 8, PAIRS, EXPANDED, LOOKUP, SIMD>(w, inputs, outputs, n)
            } else if LAYOUT == SELECTED && !zen5 && !($k == 24 && $n == 2 && n == 16) {
                shared::<$k, $g, $n, 6, PAIRS, EXPANDED, LOOKUP, SIMD>(w, inputs, outputs, n)
            } else if AUTO && zen5 && !($k == 24 && n == 16 && matches!($n, 2 | 7)) {
                shared::<$k, $g, $n, 8, LAYOUT, EXPANDED, LOOKUP, SIMD>(w, inputs, outputs, n)
            } else if zen5 {
                shared::<$k, $g, $n, 7, LAYOUT, EXPANDED, LOOKUP, SIMD>(w, inputs, outputs, n)
            } else {
                shared::<$k, $g, $n, 6, LAYOUT, EXPANDED, LOOKUP, SIMD>(w, inputs, outputs, n)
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
    // Family 19h down streams the next four rows with PREFETCHT2.
    // Keep T0 for up and for family 1Ah. job_mode rejects unsupported
    // CPUs before dereferencing any argument.
    unsafe {
        if super::raw4_cpu(false) {
            // Small single-route ranges on 1Ah benefit from dword
            // exponents. Long down projections regressed with that layout.
            if (k == 24 && n <= 1024) || (k == 128 && n <= 32) {
                job_mode::<7, 2, true, 0>(w, x, y, n, k)
            } else {
                job_mode::<7, 2, false, 0>(w, x, y, n, k)
            }
        } else if k == 128 {
            job_mode::<6, 8, true, 0>(w, x, y, n, k)
        } else {
            job_mode::<6, 2, true, 0>(w, x, y, n, k)
        }
    }
}

#[cfg(test)]
unsafe fn trial_job<const PF: u8, const LOOKUP: u8>(
    w: *const u8,
    x: *const Block,
    y: *mut f32,
    n: usize,
    k: usize,
) -> bool {
    unsafe {
        if super::raw4_cpu(false) {
            if (k == 24 && n <= 1024) || (k == 128 && n <= 32) {
                job_mode::<7, PF, true, LOOKUP>(w, x, y, n, k)
            } else {
                job_mode::<7, PF, false, LOOKUP>(w, x, y, n, k)
            }
        } else if k == 128 && PF == 2 {
            job_mode::<6, 4, true, LOOKUP>(w, x, y, n, k)
        } else {
            job_mode::<6, PF, true, LOOKUP>(w, x, y, n, k)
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
        unsafe { job_mode::<7, PF, false, 0>(w, x, y, n, k) }
    } else {
        unsafe { job_mode::<6, PF, false, 0>(w, x, y, n, k) }
    }
}

#[inline(never)]
unsafe fn job_mode<const MODE: u8, const PF: u8, const EXPANDED: bool, const LOOKUP: u8>(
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
            prepared_panel::<24, 6, MODE, PF, EXPANDED, LOOKUP>(
                weights,
                &prepare::<24, 6, MODE>(&*x.cast()),
                out,
            );
        } else {
            prepared_panel::<128, 32, MODE, PF, EXPANDED, LOOKUP>(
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
    const LOOKUP: u8,
    const LAYOUT: u8,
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
        const { assert!(LAYOUT < ORDERED || N <= 16) };
        // Four-column sums alone regressed on 7-column Zen 5 up jobs.
        let transpose =
            LAYOUT >= ORDERED && N >= 4 && !(LAYOUT == SELECTED && MODE >= 7 && K == 24 && N == 7);
        let pair = LAYOUT == PAIRS && N % 4 >= 2;
        let mut tail = _mm256_setzero_ps();
        let mut wide = [_mm512_setzero_ps(); 4];
        for k in (0..K).step_by(4) {
            // PF=0 is the original policy. Other policies skip hints (1)
            // or request one (2) or two (3) whole panels ahead, within this job.
            let hint = PF >= 2 || (PF == 0 && (MODE == 2 || MODE == 3 || (MODE >= 4 && K == 128)));
            if PF == 4 || PF == 5 {
                // Follow all four input streams, wrapping to the same row
                // of the next panel only while it belongs to this job.
                let cursor = k + if PF == 4 { 24 } else { 48 };
                let src = if cursor < K { tile } else { ahead };
                if src.len() == 4 * K * 17 {
                    for row in 0..4 {
                        let offset = (row * K + cursor % K) * 17;
                        _mm_prefetch::<_MM_HINT_T0>(src.as_ptr().add(offset).cast());
                    }
                }
            } else if hint && ahead.len() == 4 * K * 17 {
                for i in 0..4 {
                    let offset = if PF == 6 {
                        (k + k / 16 + i) * 64
                    } else if MODE != 3 {
                        (k + i) * 17 * 4
                    } else {
                        (i * K + k) * 17
                    };
                    let ptr = ahead.as_ptr().add(offset).cast();
                    match PF {
                        7 => _mm_prefetch::<_MM_HINT_T1>(ptr),
                        8 => _mm_prefetch::<_MM_HINT_T2>(ptr),
                        9 => _mm_prefetch::<_MM_HINT_NTA>(ptr),
                        _ => _mm_prefetch::<_MM_HINT_T0>(ptr),
                    }
                }
            }
            // Four 68-byte groups span 272 bytes. Issue a fifth hint
            // every fourth iteration to cover the accumulated 64-byte gap.
            if PF == 6 && (k % 16 == 12 || k + 4 == K) && ahead.len() == 4 * K * 17 {
                _mm_prefetch::<_MM_HINT_T0>(ahead.as_ptr().add((k + k / 16 + 4) * 64).cast());
            }
            let row = |r: usize| {
                let p = tile.as_ptr().add((r * K + k) * 17);
                let a = _mm512_loadu_si512(p.cast());
                let b = _mm512_castsi128_si512(_mm_loadu_si32(p.add(64).cast()));
                let q = _mm512_permutex2var_epi8(a, idx, b);
                // For one up-projection input each 128-bit lane has the
                // whole LUT. Mask both indices, including PSHUFB's zero bit.
                let (l, h) = if (K == 24 && N == 1 && MODE >= 6) || LOOKUP == 1 {
                    let mask = _mm512_set1_epi8(15);
                    let high = _mm512_srli_epi32::<4>(q);
                    (
                        _mm512_shuffle_epi8(lut, _mm512_and_si512(q, mask)),
                        _mm512_shuffle_epi8(lut, _mm512_and_si512(high, mask)),
                    )
                } else if LOOKUP == 2 {
                    // VPERMB ignores high index bits with the replicated LUT.
                    // Only VPSHUFB needs a mask to prevent bit 7 zeroing a byte.
                    (
                        _mm512_shuffle_epi8(lut, _mm512_and_si512(q, _mm512_set1_epi8(15))),
                        _mm512_permutexvar_epi8(_mm512_srli_epi32::<4>(q), lut),
                    )
                } else {
                    (
                        _mm512_permutexvar_epi8(q, lut),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(q), lut),
                    )
                };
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
            let terms_for = |col: usize| {
                let x = xs[col];
                let Group {
                    lo,
                    hi,
                    corr,
                    factors,
                } = if MODE >= 5 {
                    *prepared.get_unchecked(if LAYOUT == 1 {
                        (k / 4) * N + col
                    } else {
                        col * (K / 4) + k / 4
                    })
                } else {
                    group::<MODE>(x, &scales[col], k)
                };
                let [u, v, w, z] = [u, v, w, z].map(|(l, h)| {
                    if MODE == 1 {
                        let init = _mm512_sub_epi32(zero, corr);
                        return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(init, l, lo), h, hi);
                    }
                    let seed = if MODE == 6 || MODE == 8 { corr } else { zero };
                    let dot = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(seed, l, lo), h, hi);
                    if MODE >= 6 {
                        return dot;
                    }
                    _mm512_sub_epi32(dot, corr)
                });
                // Each 128-bit lane now holds the four row totals for one block.
                let dots = if MODE == 8 {
                    // Seed the dot with the input correction before narrowing.
                    // 8 and 16 signed terms fit i16 (12 * 128 * 16 = 24576).
                    // The final sum of 32 terms stays in i32.
                    let pair =
                        |a, b| _mm512_madd_epi16(_mm512_packs_epi32(a, b), _mm512_set1_epi16(1));
                    pair(pair(u, v), pair(w, z))
                } else {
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
                    dots
                };
                _mm512_mul_ps(_mm512_mul_ps(scale, factors), _mm512_cvtepi32_ps(dots))
            };
            // Each lane is a four-row vector. Transpose four columns of
            // those vectors so one ZMM addition advances all four sums in
            // the original block order. Keep incomplete groups narrow.
            let grouped = if transpose { N / 4 } else { 0 };
            for g in 0..grouped {
                let [a, b, c, d] = core::array::from_fn(|j| terms_for(4 * g + j));
                let ab02 = _mm512_shuffle_f32x4::<0x88>(a, b);
                let ab13 = _mm512_shuffle_f32x4::<0xdd>(a, b);
                let cd02 = _mm512_shuffle_f32x4::<0x88>(c, d);
                let cd13 = _mm512_shuffle_f32x4::<0xdd>(c, d);
                let mut acc = wide[g];
                acc = _mm512_add_ps(acc, _mm512_shuffle_f32x4::<0x88>(ab02, cd02));
                acc = _mm512_add_ps(acc, _mm512_shuffle_f32x4::<0x88>(ab13, cd13));
                acc = _mm512_add_ps(acc, _mm512_shuffle_f32x4::<0xdd>(ab02, cd02));
                wide[g] = _mm512_add_ps(acc, _mm512_shuffle_f32x4::<0xdd>(ab13, cd13));
            }
            if pair {
                // Gather two columns for blocks 0/2 and 1/3 respectively.
                // The low and high halves then advance a pair of row sums.
                let a = terms_for(4 * grouped);
                let b = terms_for(4 * grouped + 1);
                let even = _mm512_permutex2var_ps(
                    a,
                    _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27),
                    b,
                );
                let odd = _mm512_permutex2var_ps(
                    a,
                    _mm512_setr_epi32(4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31),
                    b,
                );
                tail = _mm256_add_ps(tail, _mm512_castps512_ps256(even));
                tail = _mm256_add_ps(tail, _mm512_castps512_ps256(odd));
                tail = _mm256_add_ps(tail, _mm512_extractf32x8_ps::<1>(even));
                tail = _mm256_add_ps(tail, _mm512_extractf32x8_ps::<1>(odd));
            }
            for col in 4 * grouped + 2 * (pair as usize)..N {
                let terms = terms_for(col);
                let mut sum = sums[col];
                sum = _mm_add_ps(sum, _mm512_castps512_ps128(terms));
                sum = _mm_add_ps(sum, _mm512_extractf32x4_ps::<1>(terms));
                sum = _mm_add_ps(sum, _mm512_extractf32x4_ps::<2>(terms));
                sum = _mm_add_ps(sum, _mm512_extractf32x4_ps::<3>(terms));

                sums[col] = sum;
            }
        }
        if transpose {
            for (dst, acc) in sums.chunks_exact_mut(4).zip(wide) {
                _mm512_storeu_ps(dst.as_mut_ptr().cast(), acc);
            }
        }
        if pair {
            _mm256_storeu_ps(sums.as_mut_ptr().add(N / 4 * 4).cast(), tail);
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
            let ys = project_many::<K, N, 0, 0, false, 0, 0>(tile, xs, &scales, &[], &[]);
            for (c, y) in ys.iter().enumerate() {
                core::ptr::copy_nonoverlapping(y.as_ptr(), dst.add(c * 16 + r), 4);
            }
        }
    }
}

#[test]
fn single_route_correction_extremes() {
    extern crate std;
    fn check<const K: usize, const G: usize>() {
        let mut w = std::vec![0;4*K*17];
        for (i, b) in w.chunks_exact_mut(17).enumerate() {
            b[0] = 127;
            b[1..].fill([0x77, 0xff, 0xf7, 0x7f][i / K]);
        }
        for v in [-128i8, 127] {
            let x = [Block {
                scale: 0x3c00u16.to_le_bytes(),
                values: [v; 32],
            }; K];
            let expected = core::array::from_fn::<_, 4, _>(|r| {
                super::reference(&w[r * K * 17..(r + 1) * K * 17], &x).to_bits()
            });
            let mut y = [0.; 4];
            prepared_panel::<K, G, 6, 2, true, 0>(&w, &prepare::<K, G, 6>(&x), &mut y);
            assert_eq!(y.map(f32::to_bits), expected);
            prepared_panel::<K, G, 8, 2, false, 0>(&w, &prepare::<K, G, 8>(&x), &mut y);
            assert_eq!(y.map(f32::to_bits), expected);
            prepared_panel::<K, G, 7, 2, false, 0>(&w, &prepare::<K, G, 7>(&x), &mut y);
            assert_eq!(y.map(f32::to_bits), expected);
        }
    }
    check::<24, 6>();
    check::<128, 32>();
}

#[test]
fn compact_matches_full_preparation() {
    fn check<const K: usize, const G: usize, const M: u8>() {
        let x = core::array::from_fn(|k| Block {
            values: core::array::from_fn(|i| (k * 31 + i * 17) as i8),
            scale: [0u16, 0x8000, 1, 0x83ff, 0x0400, 0x7bff, 0xbc00][k % 7].to_le_bytes(),
        });
        let full = prepare::<K, G, M>(&x);
        for small in [compact::<K, G, M>(&x), packed_scales::<K, G, M>(&x)] {
            for (a, b) in full.iter().zip(&small) {
                // Compare the four SIMD fields individually, including signed zero.
                let bits = |v: __m512i| unsafe { core::mem::transmute::<_, [u64; 8]>(v) };
                assert_eq!(bits(a.lo), bits(b.lo));
                assert_eq!(bits(a.hi), bits(b.hi));
                assert_eq!(bits(a.corr), bits(b.corr));
                let scales = |v: __m512| unsafe { core::mem::transmute::<_, [u32; 16]>(v) };
                assert_eq!(scales(a.factors), scales(b.factors));
            }
        }
    }
    check::<24, 6, 6>();
    check::<24, 6, 7>();
    check::<128, 32, 6>();
    check::<128, 32, 7>();
}

#[test]
fn single_route_small_scales() {
    extern crate std;
    fn check<const K: usize, const G: usize>() {
        let mut w = std::vec![0x11; 4 * K * 17];
        for (i, b) in w.chunks_exact_mut(17).enumerate() {
            b[0] = (i / K) as u8;
        }
        // Amplify each tiny scale before accumulation. Mixing these
        // blocks with regular exponents would hide errors in the sum.
        let x = [Block {
            scale: 0x6000u16.to_le_bytes(),
            values: [1; 32],
        }; K];
        let expected = core::array::from_fn::<_, 4, _>(|r| {
            super::reference(&w[r * K * 17..(r + 1) * K * 17], &x).to_bits()
        });
        let mut y = [0.; 4];
        let p = prepare::<K, G, 7>(&x);
        prepared_panel::<K, G, 7, 2, true, 0>(&w, &p, &mut y);
        assert_eq!(y.map(f32::to_bits), expected);
        prepared_panel::<K, G, 7, 2, false, 0>(&w, &p, &mut y);
        assert_eq!(y.map(f32::to_bits), expected);
    }
    check::<24, 6>();
    check::<128, 32>();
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
            prepared_panel::<K, G, 5, 0, false, 0>(w, &prepare::<K, G, 5>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 6, 0, false, 0>(w, &prepare::<K, G, 6>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 7, 0, false, 0>(w, &prepare::<K, G, 7>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 6, 0, true, 0>(w, &prepare::<K, G, 6>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 7, 0, true, 0>(w, &prepare::<K, G, 7>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 7, 0, false, 1>(w, &prepare::<K, G, 7>(&x), &mut got);
            assert_eq!(got.map(f32::to_bits), y.map(f32::to_bits));
            prepared_panel::<K, G, 7, 0, false, 2>(w, &prepare::<K, G, 7>(&x), &mut got);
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
    fn check<const K: usize, const LEN: usize>() {
        let rows = LEN - 2;
        let mut w = vec![0u8; rows * K * 17 + 1];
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
        let mut expected = [[-1f32; LEN]; 16];
        for (input, out) in inputs.iter().zip(&mut expected) {
            assert!(unsafe { job(w[1..].as_ptr(), *input, out[1..].as_mut_ptr(), rows, K) });
        }
        for n in (2..=8).chain((K == 24).then_some(16)) {
            let mut got = [[-1f32; LEN]; 16];
            let dst = got.each_mut().map(|a| a[1..].as_mut_ptr());
            assert!(unsafe {
                shared_job(w[1..].as_ptr(), inputs.as_ptr(), dst.as_ptr(), rows, K, n)
            });
            for c in 0..16 {
                let reference = if c < n { expected[c] } else { [-1.; LEN] };
                assert_eq!(got[c].map(f32::to_bits), reference.map(f32::to_bits));
            }
        }
    }
    check::<24, { 16 + 2 }>();
    check::<24, { 48 + 2 }>();
    check::<24, { 128 + 2 }>();
    // Both 6-way spans and the 5-way span used by a 32-worker split.
    check::<24, { 192 + 2 }>();
    check::<24, { 208 + 2 }>();
    check::<24, { 256 + 2 }>();
    check::<128, { 16 + 2 }>();
    check::<128, { 48 + 2 }>();
    check::<128, { 128 + 2 }>();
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
            project_many::<K, 1, MODE, 0, false, 0, 0>(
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
                (6..=7, 1) => prepared_panel::<K, G, 5, 0, false, 0>(
                    w,
                    &prepare::<K, G, 5>(&x[0]),
                    &mut y[..16],
                ),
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
    // Replay per-job times without assuming a four-core host has server
    // bandwidth. Only compare idle fractions under the same fixed costs.
    fn replay(costs: &[u32], workers: usize, order: &[usize]) -> f64 {
        let mut lanes = [0u64; 32];
        let lanes = &mut lanes[..workers];
        for &i in order {
            *lanes.iter_mut().min().unwrap() += u64::from(costs[i]);
        }
        let peak = *lanes.iter().max().unwrap();
        100. * (1. - lanes.iter().sum::<u64>() as f64 / (workers as u64 * peak) as f64)
    }
    fn imbalance(
        costs: &[AtomicU32],
        stride: usize,
        workers: usize,
        k: usize,
        experts: usize,
        counts: &[i64],
    ) {
        let mut ids = [0u16; 256];
        assert_eq!(super::decode_order(counts, &mut ids), experts);
        for (variant, name) in ["base", "taper", "weighted_taper"].iter().enumerate() {
            let read = |r: usize| {
                costs
                    .chunks_exact(stride)
                    .nth(3 * r + variant)
                    .unwrap()
                    .iter()
                    .map(|t| t.load(Relaxed))
                    .collect::<std::vec::Vec<_>>()
            };
            let jobs = read(0).iter().take_while(|&&v| v > 0).count();
            assert!(jobs >= workers);
            let plain = (0..jobs).collect::<std::vec::Vec<_>>();
            let mut heavy = plain.clone();
            let training = (0..12).map(read).collect::<std::vec::Vec<_>>();
            heavy.sort_by_cached_key(|&i| {
                let mut ns = core::array::from_fn::<_, 12, _>(|r| training[r][i]);
                ns.sort_unstable();
                core::cmp::Reverse(ns[6])
            });
            let tiles = (98304 / k / 16) as u32;
            let mut tasks = [0u32; 256];
            let split = if variant == 2 {
                super::weighted_decode
            } else {
                super::expert_tasks
            };
            let n = split(counts, tiles, workers as u32, &mut tasks);
            if variant != 0 {
                super::taper(&mut tasks, n);
            }
            let mut pos = 0;
            let ranges = tasks.map(|parts| {
                let start = pos;
                pos += parts as usize;
                start..pos
            });
            assert_eq!(pos, jobs);
            let by_count = ids[..experts]
                .iter()
                .flat_map(|&a| ranges[a as usize].clone())
                .collect::<std::vec::Vec<_>>();
            let mut by_rows = plain.clone();
            let mut estimate = std::vec::Vec::new();
            for (a, &parts) in tasks.iter().enumerate() {
                for p in 0..parts {
                    let span = (p + 1) * tiles / parts - p * tiles / parts;
                    estimate.push(span * (5 + counts[a] as u32));
                }
            }
            by_rows.sort_by_key(|&i| core::cmp::Reverse(estimate[i]));
            let mut idle = [[0.; 23]; 5];
            for r in 12..35 {
                let ns = read(r);
                assert!(ns[..jobs].iter().all(|&t| t > 0) && ns[jobs..].iter().all(|&t| t == 0));
                let mut oracle = plain.clone();
                oracle.sort_by_key(|&i| core::cmp::Reverse(ns[i]));
                for (idx, order) in [&plain, &heavy, &oracle, &by_count, &by_rows]
                    .into_iter()
                    .enumerate()
                {
                    idle[idx][r - 12] = replay(&ns, workers, order);
                }
            }
            let [fifo, trained, oracle, count, rows] = idle.map(|mut p| {
                p.sort_by(f64::total_cmp);
                p[11]
            });
            println!("idle K={k} experts={experts} lanes={workers} policy={name} jobs={jobs} fifo={fifo:.2} trained={trained:.2} oracle={oracle:.2} count={count:.2} rows={rows:.2}");
        }
    }
    fn bench<const K: usize, const G: usize>(width: usize, partitions: u32) {
        let trace = std::env::var_os("QROX_PROFILE_IDLE").is_some();
        let prime = std::env::var_os("QROX_PROFILE_PRIME").is_some();
        let scheduling =
            trace || prime || width >= 8 || std::env::var_os("QROX_PROFILE_TAPER").is_some();
        // The overlap benchmark is only valid with full-span kernels. Legacy
        // per-tile variants support at most three distinct inputs.
        let overlap = width >= 8;
        let mixed = width == 0;
        let threads = thread::available_parallelism().unwrap().get().min(4);
        let mut counts = [0i64; 256];
        if overlap {
            assert!(scheduling && super::use_raw4());
            // Interleave wide and narrow jobs; do not put all wide jobs last.
            let bins = if width == 66 {
                [54, 10, 2, 0, 0, 0, 0, 0]
            } else {
                [17, 11, 2, 4, 1, 1, 0, 1]
            };
            let active = bins.iter().sum::<usize>();
            for (i, c) in bins
                .into_iter()
                .enumerate()
                .flat_map(|(i, n)| core::iter::repeat_n(i as i64 + 1, n))
                .enumerate()
            {
                counts[(i * 17) % active] = c;
            }
            assert_eq!(counts.iter().sum::<i64>(), 80);
        } else if mixed {
            counts[..59].fill(1);
            counts[59..68].fill(2);
            counts[68] = 3;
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
        let experts = if overlap {
            counts.iter().filter(|&&n| n > 0).count()
        } else if mixed {
            69
        } else if width > 1 {
            80 / width
        } else {
            10
        };
        // Cycle through distinct projections to exceed the warm single-expert case.
        let copies = if width == 1 { 13 } else { 3 };
        let mut w = vec![0u8; copies * experts * 98304 * 17];
        for (i, b) in w.chunks_exact_mut(17).enumerate() {
            b.fill((i * 71) as u8);
            b[0] = 115 + (i % 16) as u8;
        }
        let inputs: [[Block; K]; 8] = core::array::from_fn(|c| {
            core::array::from_fn(|k| Block {
                scale: (0x2600u16 + (c * 37 + k * 5) as u16).to_le_bytes(),
                values: core::array::from_fn(|i| (i * 17 + k * 43 + c * 71) as i8),
            })
        });
        let x: [[Block; K]; 3] = core::array::from_fn(|i| inputs[i]);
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
                trial_job::<2, 0>,
                trial_job::<7, 0>,
                trial_job::<8, 0>,
                trial_job::<9, 0>,
                trial_job::<6, 0>,
                trial_job::<2, 1>,
                trial_job::<2, 2>,
                job_prefetch::<1>,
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
        // Modes 18 and 25 use identical single jobs. Mode 25 keeps the
        // previous shared reduction as a paired baseline. For modes
        // 18..=25, consecutive rounds advance MODES - 1 copies because
        // the starting mode rotates. Visit every backing buffer.
        const MODES: usize = 26;
        assert_ne!((MODES - 1) % copies, 0); // copies is prime (3 or 13)
        let modes = if trace {
            3
        } else if prime {
            6
        } else if scheduling {
            if overlap {
                9
            } else if width == 1 {
                6
            } else {
                5
            }
        } else {
            MODES
        };
        let samples = if scheduling { 35 } else { 15 };
        let stride = partitions as usize * 8 + experts;
        let costs = (0..if trace { stride * modes * samples } else { 0 })
            .map(|_| AtomicU32::new(0))
            .collect::<std::vec::Vec<_>>();
        let mut times = [[0.; 35]; MODES];
        thread::scope(|scope| {
            for tid in 0..threads {
                let costs = &costs;
                let (sync, next, w, x, inputs) = (&sync, &next, &w, &x, &inputs);
                scope.spawn(move || {
                    let mut y = [0.; 48];
                    let mut rows = [0.; 4096];
                    let mut multi = [[0f32; 4096]; 8];
                    let ptrs = inputs.each_ref().map(|v| v.as_ptr());
                    for r in 0..samples + 3 {
                        for j in 0..modes {
                            let index = (r + j) % modes;
                            let variant = if trace { [0, 3, 7][index] } else { index };
                            let mode = if !prime && overlap && variant == 5 {
                                15
                            } else if scheduling {
                                18
                            } else {
                                variant
                            };
                            sync.wait();
                            let mut local = [0u32; 256];
                            let (tasks, total) = if prime {
                                (&tasks, total)
                            } else if scheduling && !overlap && variant == 5 {
                                let n = super::single_waves(
                                    black_box(&counts),
                                    tiles as u32,
                                    partitions,
                                    &mut local,
                                );
                                (&local, n)
                            } else if (overlap || trace) && variant >= 6 {
                                let workers = if variant == 8 {
                                    (partitions / 2).max(1)
                                } else {
                                    partitions
                                };
                                let n = super::weighted_decode(
                                    black_box(&counts),
                                    tiles as u32,
                                    workers,
                                    &mut local,
                                );
                                let n = if variant == 7 {
                                    super::taper(&mut local, n)
                                } else {
                                    n
                                };
                                (&local, n)
                            } else if scheduling {
                                let div = match variant {
                                    1 => 2,
                                    2 => 4,
                                    _ => 1,
                                };
                                let n = super::expert_tasks(
                                    black_box(&counts),
                                    tiles as u32,
                                    (partitions / div).max(1),
                                    &mut local,
                                );
                                let n = if variant == 3 {
                                    super::taper(&mut local, n)
                                } else {
                                    n
                                };
                                (&local, n)
                            } else {
                                (&tasks, total)
                            };
                            let mut job = tid as u32;
                            let mut start = 0;
                            for (a, &parts) in tasks.iter().take(experts).enumerate() {
                                while job < start + parts {
                                    let stamp = (trace && r >= 3).then(Instant::now);
                                    let advance = || {
                                        if let Some(t) = stamp {
                                            let ns =
                                                t.elapsed().as_nanos().clamp(1, u32::MAX as u128)
                                                    as u32;
                                            assert!((job as usize) < stride);
                                            costs
                                                [((r - 3) * modes + index) * stride + job as usize]
                                                .store(ns, Relaxed);
                                        }
                                        next.fetch_add(1, Relaxed)
                                    };
                                    let part = (job - start) as usize;
                                    // Rotate on each invocation, not just between rounds.
                                    let offset = ((r * modes + j) % copies * experts + a) * tiles;
                                    if prime {
                                        // Prepare the cold first four rows while the kernel
                                        // sets up Q8 inputs. Later panels already have hints.
                                        let first =
                                            (offset + part * tiles / parts as usize) * K * 272;
                                        let tile = &w[first..first + K * 272];
                                        let hint = |byte: usize| unsafe {
                                            _mm_prefetch::<_MM_HINT_T0>(
                                                (&tile[byte] as *const u8).cast(),
                                            );
                                        };
                                        match variant {
                                            1 => (0..32).for_each(|i| hint(i * 64)),
                                            2..=4 => {
                                                let lines = if K == 24 {
                                                    2 * (variant - 1)
                                                } else {
                                                    1 << variant
                                                };
                                                for line in 0..lines {
                                                    for row in 0..4 {
                                                        hint(row * K * 17 + line * 64);
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                    if mode == 15 {
                                        let lo = part * tiles / parts as usize;
                                        let hi = (part + 1) * tiles / parts as usize;
                                        scan(&w[(offset + lo) * K * 272..(offset + hi) * K * 272]);
                                        job = advance();
                                        continue;
                                    }
                                    if mode >= 18 && counts[a] > 1 {
                                        let t = part * tiles / parts as usize;
                                        let n = ((part + 1) * tiles / parts as usize - t) * 16;
                                        let pos = (offset + t) * K * 272;
                                        let out = multi.each_mut().map(|y| y.as_mut_ptr());
                                        if unsafe {
                                            let kernel = if mode == 25 {
                                                shared_dispatch::<false, 0, false, false>
                                            } else {
                                                shared_job
                                            };
                                            kernel(
                                                w[pos..].as_ptr(),
                                                ptrs.as_ptr(),
                                                out.as_ptr(),
                                                n,
                                                K,
                                                counts[a] as usize,
                                            )
                                        } {
                                            black_box(&multi);
                                            job = advance();
                                            continue;
                                        }
                                    }
                                    if mode >= 8 && counts[a] == 1 {
                                        let t = part * tiles / parts as usize;
                                        let n = ((part + 1) * tiles / parts as usize - t) * 16;
                                        let pos = (offset + t) * K * 272;
                                        if unsafe {
                                            let kernel = match mode {
                                                9 => job_mode::<6, 0, false, 0>,
                                                10 => job_mode::<7, 0, false, 0>,
                                                11 | 18 | 25 => self::job,
                                                22 => trial_job::<7, 0>,
                                                23 => trial_job::<8, 0>,
                                                24 => trial_job::<2, 0>,
                                                19 => trial_job::<6, 0>,
                                                20 => trial_job::<2, 1>,
                                                21 => trial_job::<2, 2>,
                                                12 => job_prefetch::<1>,
                                                13 => job_prefetch::<2>,
                                                14 => job_prefetch::<3>,
                                                16 => job_prefetch::<4>,
                                                17 => job_prefetch::<5>,
                                                _ => job_mode::<5, 0, false, 0>,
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
                                            job = advance();
                                            continue;
                                        }
                                    }
                                    assert!(!overlap, "missing full-span kernel");
                                    let groups = (mode == 7 && counts[a] == 1)
                                        .then(|| prepare::<K, G, 5>(&x[0]));
                                    for t in part * tiles / parts as usize
                                        ..(part + 1) * tiles / parts as usize
                                    {
                                        let pos = (offset + t) * K * 272;
                                        if let Some(ref g) = groups {
                                            prepared_panel::<K, G, 5, 0, false, 0>(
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
                                    job = advance();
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
            for r in 0..samples + 3 {
                for j in 0..modes {
                    next.store(threads as u32, Relaxed);
                    let start = Instant::now();
                    sync.wait();
                    sync.wait();
                    if r >= 3 {
                        times[(r + j) % modes][r - 3] = start.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
        });
        if trace {
            imbalance(&costs, stride, partitions as usize, K, experts, &counts);
            return;
        }
        if scheduling {
            let mut reduced = tasks;
            let jobs = super::taper(&mut reduced, total);
            let med = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                t[17]
            });
            if prime {
                println!("prime K={K} experts={experts} workers={threads} partitions={partitions} jobs={total} base={:.4} linear={:.4} short={:.4} medium={:.4} long={:.4} control={:.4}",med[0],med[1],med[2],med[3],med[4],med[5]);
                return;
            }
            if overlap {
                let mb = (experts * tiles * K * 272) as f64 / 1e6;
                println!("overlap{experts} K={K} workers={threads} partitions={partitions} jobs={total} scan_ms={:.4} scan_gbs={:.2} projection_ms={:.4} projection_gbs={:.2} control_ms={:.4} div2_ms={:.4} div4_ms={:.4} taper_ms={:.4} weighted_ms={:.4} weighted_taper_ms={:.4} weighted_half_ms={:.4}",
                    med[5], mb / med[5], med[0], mb / med[0], med[4], med[1], med[2], med[3], med[6], med[7], med[8]);
                return;
            }
            if width == 1 {
                println!("waves K={K} threads={threads} partitions={partitions} base={:.4} waves={:.4} control={:.4}", med[0],med[5],med[4]);
            }
            println!("taper K={K} experts={experts} threads={threads} partitions={partitions} jobs={total}/{jobs} base={:.4} div2={:.4} div4={:.4} taper={:.4} control={:.4}",med[0],med[1],med[2],med[3],med[4]);
            return;
        }
        let [old, direct, ffi, neg, rows, perm, prep, job, whole, seed, reduced, selected, nohint, ahead1, ahead2, scan_ms, row24, row48, shared_ms, line_ms, shuffle_ms, mixed_ms, t1, t2, previous, control_ms] =
            times.map(|mut t| {
                t[..samples].sort_by(f64::total_cmp);
                t[7]
            });
        let mb = (experts * tiles * K * 272) as f64 / 1e6;
        if width != 1 {
            println!("queue_reduce K={K} width={width} workers={threads} partitions={partitions} old={control_ms:.4} auto={shared_ms:.4} gain={:.3}",control_ms/shared_ms);
        }
        println!("cache K={K} experts={experts} partitions={partitions} current={shared_ms:.4} t1={t1:.4} t2={t2:.4} previous={previous:.4} control={control_ms:.4}");
        println!("lookup K={K} experts={experts} partitions={partitions} current={shared_ms:.4} shuffle={shuffle_ms:.4} mixed={mixed_ms:.4} control={control_ms:.4}");
        println!("lines K={K} experts={experts} partitions={partitions} current={shared_ms:.4} contiguous={line_ms:.4} gain={:.3}",shared_ms/line_ms);
        println!("stream K={K} experts={experts} partitions={partitions} bytes_mb={mb:.3} scan={scan_ms:.3} scan_gbs={:.2} selected={selected:.3} selected_gbs={:.2} nohint={nohint:.3} ahead1={ahead1:.3} ahead2={ahead2:.3} row24={row24:.3} row48={row48:.3} shared={shared_ms:.3} gain={:.3}", mb/scan_ms,mb/selected,selected/shared_ms);
        println!("direct_queue K={K} experts={experts} workers={threads} partitions={partitions} old_ms={old:.3} direct_ms={direct:.3} ffi_ms={ffi:.3} neg_ms={neg:.3} rows_ms={rows:.3} perm_ms={perm:.3} prep_ms={prep:.3} job_ms={job:.3} whole_ms={whole:.3} seed_ms={seed:.3} reduced_ms={reduced:.3} selected_ms={selected:.3} old/ffi={:.3} direct/ffi={:.3} active={}",old/ffi,direct/ffi,super::use_raw4());
    }
    for partitions in [
        thread::available_parallelism().unwrap().get().min(4) as u32,
        32,
    ] {
        if std::env::var_os("QROX_PROFILE_PRIME").is_some()
            || std::env::var_os("QROX_PROFILE_IDLE").is_some()
        {
            for width in [1, 8, 66] {
                bench::<24, 6>(width, partitions);
                bench::<128, 32>(width, partitions);
            }
            continue;
        }
        if std::env::var_os("QROX_PROFILE_OVERLAP").is_some() {
            bench::<24, 6>(8, partitions);
            bench::<128, 32>(8, partitions);
            bench::<24, 6>(66, partitions);
            bench::<128, 32>(66, partitions);
            continue;
        }
        for mixed in [1, 0, 2, 3] {
            if mixed > 1 && partitions != 32 {
                continue;
            }
            bench::<24, 6>(mixed, partitions);
            bench::<128, 32>(mixed, partitions);
        }
    }
}

#[test]
#[ignore]
fn profile_shared_widths() {
    compare_shared(false, 0);
}

#[test]
#[ignore = "AMD shared expert integer reduction"]
fn profile_shared_reduction() {
    compare_shared(true, 0);
}

#[test]
#[ignore = "AMD shared expert column layout"]
fn profile_shared_stripes() {
    compare_shared(true, 1);
}

#[test]
#[ignore = "AMD four-column ordered accumulation"]
fn profile_shared_transpose() {
    if super::use_raw4() {
        compare_shared(false, ORDERED);
    }
}

#[cfg(test)]
#[test]
#[ignore]
fn profile_pairs() {
    if super::use_raw4() {
        compare_shared(false, PAIRS);
    }
}

#[test]
#[ignore = "AMD shared MXFP4 exponent extraction"]
fn profile_shared_exponents() {
    compare_shared(false, SELECTED);
}

#[test]
#[ignore = "production MXFP4 exponent dispatch on AMD"]
fn profile_selected_exponents() {
    compare_shared(true, SELECTED);
}

#[test]
#[ignore = "AMD shared MXFP4 nibble lookup"]
fn profile_shared_lookup() {
    compare_shared(false, LOOKUPS);
    compare_shared(true, LOOKUPS);
    compare_shared(true, PICKED);
    compare_shared(true, SCALES);
}

#[cfg(test)]
const LOOKUPS: u8 = 5;
#[cfg(test)]
const PICKED: u8 = 6;
#[cfg(test)]
const SCALES: u8 = 7;

#[cfg(test)]
type SharedKernel =
    unsafe fn(*const u8, *const *const Block, *const *mut f32, usize, usize, usize) -> bool;

#[cfg(test)]
fn replay_kernel(layout: u8, narrow: bool, mode: usize) -> SharedKernel {
    match (layout, mode) {
        (SCALES, 0) | (PICKED, 1) => shared_job,
        (SCALES, _) => dispatch_lookup::<true, SELECTED, false, true, 0, true, true>,
        (_, 0) => shared_dispatch::<true, SELECTED, false, true>,
        (LOOKUPS, _) if narrow => dispatch_lookup::<true, SELECTED, false, true, 2, false, false>,
        (LOOKUPS, _) => dispatch_lookup::<true, SELECTED, false, true, 1, false, false>,
        _ => unreachable!(),
    }
}

#[cfg(test)]
fn compare_shared(narrow: bool, layout: u8) {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec};
    if !super::use_raw4() {
        return;
    }
    fn bench<const K: usize>(narrow: bool, layout: u8) {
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
        let first = if layout == LOOKUPS || narrow || layout == PAIRS || layout == SELECTED {
            2
        } else {
            4
        };
        for cols in (first..=8).chain((K == 24).then_some(16)) {
            if layout == PAIRS && cols % 4 < 2 {
                continue;
            }
            // Replay the exact row boundaries for 8 tokens x 10 routes
            // on 32 workers. Fixed spans miss both sizes of an uneven split.
            let mut tasks = [0; 2];
            super::expert_tasks(
                &[cols as i64, 80 - cols as i64],
                (rows / 16) as u32,
                32,
                &mut tasks,
            );
            let queue = matches!(layout, LOOKUPS | PICKED | SCALES) && cols <= 8;
            let cases: &[usize] = if queue { &[0] } else { &[16, 128, rows] };
            if matches!(layout, LOOKUPS | PICKED | SCALES) && !queue {
                continue;
            }
            for &span in cases {
                let parts = if queue {
                    tasks[0] as usize
                } else {
                    rows / span
                };
                let ranges: std::vec::Vec<_> = (0..parts)
                    .map(|part| {
                        let start = 16 * (part * (rows / 16) / parts);
                        let end = 16 * ((part + 1) * (rows / 16) / parts);
                        (start, end - start)
                    })
                    .collect();
                assert_eq!(ranges.last().map(|(start, len)| start + len), Some(rows));
                let mut outputs =
                    core::array::from_fn::<_, 2, _>(|_| vec![-9999f32; cols * (rows + 2)]);
                let mut times = [[0.; 9]; 2];
                for round in 0..11 {
                    for order in 0..2 {
                        let mode = (round + order) % 2;
                        let out = &mut outputs[mode];
                        let start = Instant::now();
                        for expert in weights[1..].chunks_exact(rows * K * 17) {
                            for &(r, span) in &ranges {
                                let ptrs = core::array::from_fn::<_, 16, _>(|c| {
                                    out.as_mut_ptr().wrapping_add(c * (rows + 2) + 1 + r)
                                });
                                unsafe {
                                    if layout != 0 {
                                        let kernel = if matches!(layout, LOOKUPS | PICKED | SCALES)
                                        {
                                            replay_kernel(layout, narrow, mode)
                                        } else if layout == SELECTED {
                                            if mode == 0 {
                                                shared_dispatch::<true, SELECTED, false, false>
                                            } else if narrow {
                                                shared_job
                                            } else {
                                                shared_dispatch::<true, SELECTED, true, false>
                                            }
                                        } else if layout == PAIRS {
                                            if mode == 0 {
                                                shared_dispatch::<true, ORDERED, false, false>
                                            } else {
                                                shared_dispatch::<true, PAIRS, false, false>
                                            }
                                        } else if mode == 0 {
                                            shared_dispatch::<true, 0, false, false>
                                        } else if layout == ORDERED {
                                            shared_dispatch::<true, ORDERED, false, false>
                                        } else {
                                            shared_dispatch::<true, 1, false, false>
                                        };
                                        assert!(kernel(
                                            expert[r * K * 17..].as_ptr(),
                                            inputs.as_ptr(),
                                            ptrs.as_ptr(),
                                            span,
                                            K,
                                            cols
                                        ));
                                    } else if narrow && mode == 0 {
                                        assert!(shared_dispatch::<false, 0, false, false>(
                                            expert[r * K * 17..].as_ptr(),
                                            inputs.as_ptr(),
                                            ptrs.as_ptr(),
                                            span,
                                            K,
                                            cols
                                        ));
                                    } else if mode == 1 {
                                        assert!(shared_dispatch::<true, 0, false, false>(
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
                let name = if layout == SCALES {
                    "scales"
                } else if layout == PICKED {
                    "picked"
                } else if layout == LOOKUPS {
                    if narrow {
                        "mixed"
                    } else {
                        "shuffle"
                    }
                } else if layout == SELECTED {
                    if narrow {
                        "tuned"
                    } else {
                        "exponents"
                    }
                } else if layout == PAIRS {
                    "pairs"
                } else if layout == 2 {
                    "transpose"
                } else if layout == 1 {
                    "stripe"
                } else if narrow {
                    "shared_i16"
                } else {
                    "wide_job"
                };
                let size = if queue {
                    std::format!("parts={parts}")
                } else {
                    std::format!("span={span}")
                };
                println!(
                    "{name} K={K} cols={cols} {size} base={base:.3} shared={new:.3} gain={:.3}",
                    base / new
                );
            }
        }
    }
    bench::<24>(narrow, layout);
    bench::<128>(narrow, layout);
}

#[test]
#[ignore = "single-route Q8 input conversion on AMD"]
fn profile_compact() {
    compare_single(false);
}

#[test]
#[ignore = "AMD single-column integer reduction"]
fn profile_single_reduction() {
    compare_single(true);
}

#[cfg(test)]
fn compare_single(narrow: bool) {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec};
    fn bench<const K: usize, const G: usize>(narrow: bool) {
        let rows = 98304 / K;
        let mut weights = vec![0u8; 32 * rows * K * 17 + 1];
        for (i, b) in weights[1..].chunks_exact_mut(17).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 59 + j * 83) as u8;
            }
            b[0] = 110 + (i % 23) as u8;
        }
        let x: [Block; K] = core::array::from_fn(|k| Block {
            values: core::array::from_fn(|i| (i * 17 + k * 43) as i8),
            scale: (0x2600u16 + (k * 5) as u16).to_le_bytes(),
        });
        // With 32 workers the default queue splits a one-column expert
        // into 26 parts for one token and 4 parts for eight tokens.
        // Include both integer row sizes when 256 tiles split unevenly.
        let spans: &[usize] = if K == 24 {
            &[16, 32, 128, 144, 160, 1024, rows]
        } else {
            &[16, 32, 128, 192, rows]
        };
        for &span in spans {
            // Use only complete jobs. No unchecked or unverified tail.
            let used = (32 * rows / span) * span;
            let zen5 = super::raw4_cpu(false);
            let pair: [fn(&[u8], &[Block; K], &mut [f32]); 2] =
                if zen5 && ((K == 24 && span <= 1024) || (K == 128 && span <= 32)) {
                    [
                        single_panel::<K, G, 7, 2, true, false>,
                        if narrow {
                            single_panel::<K, G, 8, 2, true, false>
                        } else {
                            single_panel::<K, G, 7, 2, true, true>
                        },
                    ]
                } else if zen5 {
                    [
                        single_panel::<K, G, 7, 2, false, false>,
                        if narrow {
                            single_panel::<K, G, 8, 2, false, false>
                        } else {
                            single_panel::<K, G, 7, 2, false, true>
                        },
                    ]
                } else if K == 128 {
                    [
                        single_panel::<K, G, 6, 8, true, false>,
                        if narrow {
                            single_panel::<K, G, 8, 8, true, false>
                        } else {
                            single_panel::<K, G, 6, 8, true, true>
                        },
                    ]
                } else {
                    [
                        single_panel::<K, G, 6, 2, true, false>,
                        if narrow {
                            single_panel::<K, G, 8, 2, true, false>
                        } else {
                            single_panel::<K, G, 6, 2, true, true>
                        },
                    ]
                };
            let mut out = [vec![f32::NAN; used], vec![f32::NAN; used]];
            let mut times = [[0u128; 15]; 2];
            for round in 0..18 {
                for order in 0..2 {
                    let c = (round + order) % 2;
                    let start = Instant::now();
                    for (w, y) in weights[1..]
                        .chunks_exact(span * K * 17)
                        .zip(out[c].chunks_exact_mut(span))
                    {
                        pair[c](w, black_box(&x), y);
                    }
                    if round >= 3 {
                        times[c][round - 3] = start.elapsed().as_nanos();
                    }
                }
                assert!(out[0]
                    .iter()
                    .zip(&out[1])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
            let [base, trial] = times.map(|mut t| {
                t.sort_unstable();
                t[7] as f64 / 1e6
            });
            let name = if narrow { "narrow" } else { "compact" };
            println!(
                "{name} K={K} rows={span} base={base:.4} trial={trial:.4} gain={:.3}",
                base / trial
            );
        }
    }
    assert!(super::use_raw4());
    bench::<24, 6>(narrow);
    bench::<128, 32>(narrow);
}

#[cfg(test)]
#[inline(always)]
fn packed_scales<const K: usize, const G: usize, const M: u8>(x: &[Block; K]) -> [Group; G] {
    const {
        assert!(K % 8 == 0 && K == G * 4);
    }
    let mut scales = [0.0f32; K];
    for (blocks, dst) in x
        .as_chunks::<8>()
        .0
        .iter()
        .zip(scales.as_chunks_mut::<8>().0)
    {
        let h = blocks.each_ref().map(|b| i16::from_le_bytes(b.scale));
        unsafe {
            let v = _mm_setr_epi16(h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
            _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_cvtph_ps(v));
        }
    }
    core::array::from_fn(|g| unsafe { group::<M>(x, &scales, g * 4) })
}

#[test]
#[ignore = "AMD compare activation preparation with ideal local reuse"]
fn profile_activation() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec};
    #[inline(never)]
    fn panel<
        const K: usize,
        const G: usize,
        const M: u8,
        const PF: u8,
        const E: bool,
        const C: u8,
    >(
        w: &[u8],
        x: &[Block; K],
        cache: &[Group; G],
        y: &mut [f32],
    ) {
        let tmp;
        let groups = if C == 2 {
            cache
        } else {
            tmp = if C == 1 {
                packed_scales::<K, G, M>(x)
            } else {
                prepare::<K, G, M>(x)
            };
            &tmp
        };
        prepared_panel::<K, G, M, PF, E, 0>(w, groups, y);
    }
    fn bench<const K: usize, const G: usize, const M: u8, const PF: u8, const E: bool>(
        spans: &[usize],
    ) {
        let x = core::array::from_fn(|k| Block {
            values: core::array::from_fn(|i| (i * 17 + k * 43) as i8),
            scale: (0x2600u16 + (k * 5) as u16).to_le_bytes(),
        });
        let cache = prepare::<K, G, M>(&x);
        let mut w = vec![0u8; 32 * 98304 * 17 + 1];
        for (i, b) in w[1..].chunks_exact_mut(17).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 59 + j * 83) as u8;
            }
            b[0] = 110 + (i % 23) as u8;
        }
        let kernels: [fn(&[u8], &[Block; K], &[Group; G], &mut [f32]); 3] = [
            panel::<K, G, M, PF, E, 0>,
            panel::<K, G, M, PF, E, 1>,
            panel::<K, G, M, PF, E, 2>,
        ];
        for &n in spans {
            let used = 32 * 98304 / K / n * n;
            let mut out = [(); 3].map(|_| vec![f32::NAN; used]);
            let mut times = [[0u128; 15]; 3];
            for round in 0..18 {
                for j in 0..3 {
                    let c = (round + j) % 3;
                    let start = Instant::now();
                    for (weights, y) in w[1..]
                        .chunks_exact(n * K * 17)
                        .zip(out[c].chunks_exact_mut(n))
                    {
                        kernels[c](weights, black_box(&x), black_box(&cache), y);
                    }
                    if round >= 3 {
                        times[c][round - 3] = start.elapsed().as_nanos();
                    }
                }
                for test in &out[1..] {
                    assert!(out[0]
                        .iter()
                        .zip(test)
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                }
            }
            let [base, packed, reuse] = times.map(|mut t| {
                t.sort_unstable();
                t[7] as f64 / 1e6
            });
            println!(
                "activation K={K} rows={n} base_ms={base:.4} packed_gain={:.3} reuse_gain={:.3}",
                base / packed,
                base / reuse
            );
        }
    }
    assert!(super::use_raw4());
    if super::raw4_cpu(false) {
        bench::<24, 6, 7, 2, true>(&[144, 160, 1024]);
        bench::<128, 32, 7, 2, true>(&[16, 32]);
        bench::<128, 32, 7, 2, false>(&[192]);
    } else {
        bench::<24, 6, 6, 2, true>(&[144, 160, 1024]);
        bench::<128, 32, 6, 8, true>(&[16, 32, 192]);
    }
}
