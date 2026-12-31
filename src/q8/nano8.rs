//! Paired Q8 columns in block-major order. Reuse each conversion across
//! every output row owned by this worker.
use super::*;
use core::arch::x86_64::*;

// A four-worker projection streams hundreds of rows per worker. On EPYC,
// a single sequential stream beat concurrent strided reads on these shapes.
pub(super) fn stream(model: Cpu, blocks: usize, stride: usize, rows: usize) -> bool {
    // With 32 workers only short inputs benefited in the streaming test.
    if rows == 96 && stride == 3072 {
        return model != Cpu::Other && matches!(blocks, 24 | 48);
    }
    if rows * 4 != stride || model == Cpu::Other {
        return false;
    }
    match blocks {
        96 => matches!(
            stride,
            768 | 1536 | 3072 | 4096 | 4608 | 9216 | 12288 | 262144
        ),
        24 | 48 | 128 => stride == 3072,
        384 => stride == 3072 && model == Cpu::Amd1a,
        _ => false,
    }
}

#[test]
fn stream_matches_reference() {
    extern crate std;
    for (k, rows, workers) in [
        (24, 768, 4),
        (48, 768, 4),
        (96, 192, 4),
        (128, 768, 4),
        (384, 768, 4),
        (24, 96, 32),
        (48, 96, 32),
    ] {
        let data: std::vec::Vec<_> = (0..(rows + 1) * k)
            .map(|i| Block {
                scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
                values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
            })
            .collect();
        let (x, w) = data.split_at(k);
        let mut reference = std::vec![0.; rows];
        let mut actual = std::vec![f32::NAN; rows + 2];
        assert!(matvec(w, x, &mut reference));
        unsafe {
            qrox_nano_wide(
                w.as_ptr(),
                x.as_ptr(),
                actual.as_mut_ptr().add(1),
                rows,
                1,
                rows * workers,
                k,
            );
        }
        assert!(actual[0].is_nan() && actual[rows + 1].is_nan());
        assert!(actual[1..=rows]
            .iter()
            .zip(reference)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
    }
}

#[test]
fn stream_boundaries() {
    for model in [Cpu::Amd19, Cpu::Amd1a] {
        for n in [768, 1536, 3072, 4096, 4608, 9216, 12288, 262144] {
            assert!(stream(model, 96, n, n / 4));
            assert!(!stream(model, 96, n, n / 32));
            assert!(!stream(Cpu::Other, 96, n, n / 4));
        }
        for k in [24, 48, 128, 384] {
            assert_eq!(stream(model, k, 3072, 768), k != 384 || model == Cpu::Amd1a);
            assert_eq!(stream(model, k, 3072, 96), matches!(k, 24 | 48));
            assert!(!stream(Cpu::Other, k, 3072, 96));
            assert!(!stream(model, k, 4096, 1024));
        }
    }
}

// For larger projections reuse the VNNI bias and F16C conversion for
// all rows. Avoid the scratch copy on short worker slices.
#[inline(never)]
pub(super) fn one(w: &[Block], x: &[Block; 96], out: &mut [f32]) {
    one_for(cpu(), w, x, out);
}

fn one_for(model: Cpu, w: &[Block], x: &[Block; 96], out: &mut [f32]) {
    // 262144 vocabulary rows split across 32 workers. This YMM tile
    // regressed on family 1Ah, so restrict it to the measured 19h slice.
    if model == Cpu::Amd19 && out.len() == 8192 {
        matvec_rows::<8>(w, x, out);
    } else if model == Cpu::Amd1a && (24..=288).contains(&out.len()) && out.len() % 8 == 0 {
        single_zmm::<4, 96>(w, x, out);
    } else {
        single_ymm(w, x, out);
    }
}

// Each of the 32 workers owns 96 output rows in these projections.
// Checked conversions keep the activation length checked in the no_std object.
pub(super) fn one_extra(model: Cpu, w: &[Block], x: &[Block], out: &mut [f32]) -> bool {
    if out.len() != 96 || w.len() != 96 * x.len() {
        return false;
    }
    fn project<const K: usize>(w: &[Block], x: &[Block], out: &mut [f32]) -> bool {
        let Ok(input) = x.try_into() else {
            return false;
        };
        single_zmm::<4, K>(w, input, out);
        true
    }
    match (model, x.len()) {
        (Cpu::Amd19, 24 | 48 | 128 | 384) => matvec_rows::<8>(w, x, out),
        (Cpu::Amd1a, 24) => project::<24>(w, x, out),
        (Cpu::Amd1a, 48) => project::<48>(w, x, out),
        (Cpu::Amd1a, 128) => project::<128>(w, x, out),
        (Cpu::Amd1a, 384) => project::<384>(w, x, out),
        _ => false,
    }
}

#[test]
fn single_extra_dispatch() {
    extern crate std;
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    for k in [24, 48, 128, 384] {
        let w: std::vec::Vec<_> = (0..96 * k).map(block).collect();
        let x: std::vec::Vec<_> = (0..k).map(|i| block(137 * i)).collect();
        let mut reference = [0.; 96];
        assert!(matvec(&w, &x, &mut reference));
        for model in [Cpu::Amd19, Cpu::Amd1a] {
            let mut dst = [f32::NAN; 98];
            assert!(!one_extra(model, &w, &x, &mut dst[1..96]));
            assert!(one_extra(model, &w, &x, &mut dst[1..97]));
            assert!(dst[1..97]
                .iter()
                .zip(reference)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            assert!(dst[0].is_nan() && dst[97].is_nan());
        }
    }
}

fn prepare(x: &[Block; 96]) -> [Single; 96] {
    x.each_ref().map(|b| {
        let mut correction = [0i32; 8];
        // Both operands are complete 32-byte arrays, possibly unaligned.
        unsafe {
            let v = _mm256_loadu_si256(b.values.as_ptr().cast());
            _mm256_storeu_si256(correction.as_mut_ptr().cast(), b.bias(v));
        }
        Single {
            values: b.values,
            correction,
            scale: b.factor(),
        }
    })
}

fn single_ymm(w: &[Block], x: &[Block; 96], out: &mut [f32]) {
    // Large single-column head slices regressed on EPYC 9V45. Only
    // specialize the measured range of dense worker sizes.
    if !(24..=288).contains(&out.len()) {
        matvec(w, x, out);
    } else if out.len() < 288 {
        matvec_rows::<8>(w, x, out);
    } else {
        let packed = prepare(x);
        single_rows::<8>(w, &packed, out);
    }
}

#[test]
fn single_head_dispatch() {
    extern crate std;
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 13 + j * 41 + i * j) as i8),
    };
    let w: std::vec::Vec<_> = (0..8192 * 96).map(block).collect();
    let x = core::array::from_fn(|i| block(i * 11));
    let mut expected = std::vec![0.; 8192];
    assert!(matvec(&w, &x, &mut expected));
    let mut out = std::vec![f32::NAN; 8194];
    one_for(Cpu::Amd19, &w, &x, &mut out[1..8193]);
    assert!(out[0].is_nan() && out[8193].is_nan());
    assert!(out[1..8193]
        .iter()
        .zip(expected)
        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
}

#[test]
fn single_dispatch_boundaries() {
    extern crate std;
    let block = |i: usize| Block {
        scale: (i as u16 % 0x3800).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 79 + j * 53) as i8),
    };
    let w: std::vec::Vec<_> = (0..289 * 96).map(block).collect();
    let x: [Block; 96] = core::array::from_fn(|i| block(i * 137));
    for n in [1, 7, 8, 9, 23, 24, 25, 96, 287, 288, 289] {
        let mut out = [f32::NAN; 291];
        unsafe {
            qrox_nano_wide(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr().add(1),
                n,
                1,
                291,
                96,
            );
        }
        let mut expected = [0.; 289];
        assert!(matvec(&w[..n * 96], &x, &mut expected[..n]));
        if n % 8 == 0 {
            let mut paired = [f32::NAN; 289];
            single_zmm::<4, 96>(&w[..n * 96], &x, &mut paired[..n]);
            assert!(paired[..n]
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        assert!(out[0].is_nan() && out[n + 1..].iter().all(|v| v.is_nan()));
        assert!(out[1..=n]
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[repr(C, align(32))]
struct Inputs<const C: usize = 8> {
    values: [[i8; 32]; C],
    scales: [f32; C],
}

// CPUID serializes the CPU, so cache the tuning decision. The module
// cfg independently enforces all required ISA features.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Cpu {
    Other = 1,
    Amd19,
    Amd1a,
}

pub(super) fn cpu() -> Cpu {
    use core::sync::atomic::{AtomicU8, Ordering};
    static CPU: AtomicU8 = AtomicU8::new(0);
    match CPU.load(Ordering::Relaxed) {
        0 => {
            let model = match super::nano_amd_family() {
                Some(0x19) => Cpu::Amd19,
                Some(0x1a) => Cpu::Amd1a,
                _ => Cpu::Other,
            };
            CPU.store(model as u8, Ordering::Relaxed);
            model
        }
        v if v == Cpu::Amd19 as u8 => Cpu::Amd19,
        v if v == Cpu::Amd1a as u8 => Cpu::Amd1a,
        _ => Cpu::Other,
    }
}

impl Cpu {
    // Worker sizes from Nano's 3072-wide projections at 32 and 4 threads.
    fn three_rows(self, columns: usize, rows: usize) -> bool {
        self == Self::Amd1a && columns == 8 && matches!(rows, 24 | 48 | 96 | 144 | 288 | 384)
    }

    fn four_rows(self, columns: usize, rows: usize) -> bool {
        if self == Self::Amd1a {
            return match columns {
                5 | 6 => matches!(rows, 24 | 48 | 96 | 128 | 144 | 288 | 384),
                8 => rows == 128,
                _ => false,
            };
        }
        self == Self::Amd19
            && match columns {
                8 if matches!(rows, 192 | 768 | 1024 | 1152 | 2304 | 3072 | 65536) => true,
                6 | 8 => matches!(rows, 48 | 96 | 128 | 144 | 288 | 384 | 8192),
                7 => matches!(rows, 96 | 128 | 144 | 288 | 384 | 8192),
                _ => false,
            }
    }

    pub(super) fn use_pairs(self, columns: usize, rows: usize) -> bool {
        match (self, columns) {
            _ if self.three_rows(columns, rows) || self.four_rows(columns, rows) => true,
            (_, 8) => rows >= 96,
            (Self::Amd19, 2..=4) => rows >= 8192,
            (Self::Amd19, 6) => rows >= 96 && (rows >= 8192 || (rows <= 288 && rows % 2 == 0)),
            (Self::Amd1a, 2 | 3) => rows >= 96,
            (Self::Amd1a, 4..=7) => rows >= 24,
            (Self::Other, 4..=7) => rows >= 96,
            _ => false,
        }
    }
}

#[test]
fn tuning_boundaries() {
    use Cpu::*;
    for c in 2..=7 {
        assert!(!Amd19.use_pairs(c, 24));
        assert_eq!(Amd19.use_pairs(c, 96), c >= 6);
        assert_eq!(Amd19.use_pairs(c, 8192), matches!(c, 2..=4 | 6 | 7));
        assert_eq!(Amd1a.use_pairs(c, 24), c >= 4);
        assert!(Amd1a.use_pairs(c, 96));
        assert_eq!(Other.use_pairs(c, 96), c >= 4);
    }
    for n in [24, 47, 48, 49, 95, 96, 97, 128, 144, 288, 384, 8192] {
        assert_eq!(Amd19.use_pairs(8, n), n == 48 || n >= 96);
        assert_eq!(
            Amd19.four_rows(8, n),
            matches!(n, 48 | 96 | 128 | 144 | 288 | 384 | 8192)
        );
        assert_eq!(Amd19.four_rows(6, n), Amd19.four_rows(8, n));
        assert_eq!(Amd19.four_rows(7, n), n != 48 && Amd19.four_rows(8, n));
        assert!(!Amd19.four_rows(4, n));
        for c in 2..=8 {
            assert!(!Other.four_rows(c, n));
            assert_eq!(
                Amd1a.four_rows(c, n),
                (matches!(c, 5 | 6) && matches!(n, 24 | 48 | 96 | 128 | 144 | 288 | 384))
                    || (c == 8 && n == 128)
            );
            assert_eq!(
                Amd1a.three_rows(c, n),
                c == 8 && matches!(n, 24 | 48 | 96 | 144 | 288 | 384)
            );
        }
    }
    for n in [192, 768, 1024, 1152, 2304, 3072, 65536] {
        assert!(Amd19.four_rows(8, n));
        assert!(!Amd19.four_rows(8, n + 1));
        assert!(!Amd19.four_rows(6, n));
    }
    assert!(!Amd19.use_pairs(6, 97));
    assert!(!Amd19.use_pairs(6, 290));
}

// Safety: C contiguous inputs of 96 blocks and C disjoint output columns
// with room for w.len()/96 rows each. Scratch is private (at most 51 KiB).
pub(super) unsafe fn project<const C: usize>(
    model: Cpu,
    w: &[Block],
    x: *const Block,
    y: *mut f32,
    stride: usize,
) {
    let n = w.len() / 96;
    let inputs = &*x.cast::<[[Block; 96]; C]>();
    // Share input corrections and permute pairs of scales only on the
    // measured 8-column slices, including 8192-row family 19h head workers.
    const SHARED_SCALES: usize = 4 | 2;
    if model.three_rows(C, n) {
        paired_impl::<3, C, 96, SHARED_SCALES>(w, inputs, y, stride);
    } else if C == 8 && n <= 8192 && model.four_rows(C, n) {
        paired_impl::<4, C, 96, SHARED_SCALES>(w, inputs, y, stride);
    } else if model.four_rows(C, n) {
        paired::<4, C, 96>(w, inputs, y, stride);
    } else if n % 2 == 0 && (n <= 288 || (C != 8 && model == Cpu::Other)) {
        paired::<2, C, 96>(w, inputs, y, stride);
    } else {
        paired::<1, C, 96>(w, inputs, y, stride);
    }
}

// Same layout as project with eight columns and K blocks per row.
// The largest input panel (K=384) uses 108 KiB of private scratch.
pub(super) unsafe fn extra<const K: usize>(
    w: &[Block],
    x: *const Block,
    y: *mut f32,
    stride: usize,
) {
    extra_for::<K>(cpu(), w, x, y, stride);
}

#[inline]
unsafe fn extra_for<const K: usize>(
    model: Cpu,
    w: &[Block],
    x: *const Block,
    y: *mut f32,
    stride: usize,
) {
    let inputs = &*x.cast::<[[Block; K]; 8]>();
    if (model == Cpu::Amd19 && w.len() == 768 * K)
        || w.len() == 96 * K
            && (model == Cpu::Amd19 || (model == Cpu::Amd1a && matches!(K, 24 | 48 | 384)))
    {
        paired::<4, 8, K>(w, inputs, y, stride);
    } else {
        paired::<2, 8, K>(w, inputs, y, stride);
    }
}

#[test]
fn extra_dispatch_boundaries() {
    extern crate std;
    use std::{vec, vec::Vec};
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    for k in [24, 48, 128, 384] {
        let x: Vec<_> = (0..8 * k).map(|i| block(i + 373)).collect();
        for n in [95, 96, 97, 767, 768, 769] {
            let w: Vec<_> = (0..n * k).map(block).collect();
            let stride = n + 3;
            for columns in [1, 8] {
                let mut expected = vec![f32::NAN; columns * stride];
                let mut actual = expected.clone();
                unsafe {
                    if columns == 8 {
                        wide_split_eight(&w, &x, expected.as_mut_ptr().add(1), n, stride, k);
                    } else {
                        assert!(matvec(&w, &x[..k], &mut expected[1..=n]));
                    }
                    qrox_nano_wide(
                        w.as_ptr(),
                        x.as_ptr(),
                        actual.as_mut_ptr().add(1),
                        n,
                        columns,
                        stride,
                        k,
                    );
                }
                if columns == 8 && matches!(n, 96 | 768) {
                    for model in [Cpu::Amd19, Cpu::Amd1a] {
                        let mut amd = vec![f32::NAN; columns * stride];
                        unsafe {
                            let dst = amd.as_mut_ptr().add(1);
                            match k {
                                24 => extra_for::<24>(model, &w, x.as_ptr(), dst, stride),
                                48 => extra_for::<48>(model, &w, x.as_ptr(), dst, stride),
                                128 => extra_for::<128>(model, &w, x.as_ptr(), dst, stride),
                                384 => extra_for::<384>(model, &w, x.as_ptr(), dst, stride),
                                _ => unreachable!(),
                            }
                        }
                        for (i, (a, b)) in expected.iter().zip(amd).enumerate() {
                            assert_eq!(a.to_bits(), b.to_bits(), "AMD k={k} i={i}");
                        }
                    }
                }
                for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "k={k} n={n} columns={columns} i={i}"
                    );
                }
            }
        }
    }
}

// Pair two columns in one ZMM register. Each half retains exactly the
// eight integer partial sums and FMA order of the 256-bit path.
#[inline(always)]
unsafe fn paired<const R: usize, const C: usize, const K: usize>(
    w: &[Block],
    x: &[[Block; K]; C],
    y: *mut f32,
    stride: usize,
) {
    paired_impl::<R, C, K, 0>(w, x, y, stride)
}

#[inline(never)]
unsafe fn paired_impl<const R: usize, const C: usize, const K: usize, const MODE: usize>(
    w: &[Block],
    x: &[[Block; K]; C],
    y: *mut f32,
    stride: usize,
) {
    const {
        assert!(C >= 2 && C <= 8);
    }
    debug_assert_eq!(w.len() % (R * K), 0);
    // Moving the unsigned offset to the weights lets all rows share
    // the same eight input correction lanes. Enable this with bit 2.
    let storage;
    let corrections = if MODE & 4 != 0 {
        storage = core::array::from_fn::<_, K, _>(|k| {
            core::array::from_fn::<_, C, _>(|c| {
                let b = &x[c][k];
                b.bias(_mm256_loadu_si256(b.values.as_ptr().cast()))
            })
        });
        Some(&storage)
    } else {
        None
    };
    let inputs: [Inputs<C>; K] = core::array::from_fn(|k| Inputs {
        values: core::array::from_fn(|c| {
            if MODE & 4 != 0 {
                x[c][k].values
            } else {
                x[c][k].values.map(|v| v ^ i8::MIN)
            }
        }),
        scales: core::array::from_fn(|c| x[c][k].factor()),
    });
    // Keep every pair on a cache-line boundary, including odd blocks.
    #[repr(align(64))]
    struct Aligned([[i8; 32]; 8]);
    let aligned = if MODE & 8 != 0 {
        Some(core::array::from_fn::<_, K, _>(|k| {
            let mut v = Aligned([[0; 32]; 8]);
            v.0[..C].copy_from_slice(&inputs[k].values);
            v
        }))
    } else {
        None
    };
    for (i, tile) in w.chunks_exact(R * K).enumerate() {
        let mut sums = [[_mm512_setzero_ps(); 4]; R];
        for (k, a) in inputs.iter().enumerate() {
            let weights: [_; R] = core::array::from_fn(|r| {
                let b = tile.get_unchecked(r * K + k);
                let v = _mm256_loadu_si256(b.values.as_ptr().cast());
                let wide = _mm512_broadcast_i64x4(v);
                let offset = _mm512_set1_epi8(i8::MIN);
                let (values, bias) = if MODE & 4 != 0 {
                    (_mm512_xor_si512(wide, offset), _mm512_setzero_si512())
                } else if MODE & 1 != 0 {
                    let zero = _mm512_setzero_si512();
                    (
                        wide,
                        _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, offset, wide)),
                    )
                } else {
                    (wide, _mm512_broadcast_i64x4(b.bias(v)))
                };
                (values, bias, _mm512_set1_ps(b.factor()))
            });
            for c in 0..C.div_ceil(2) {
                // For a lone last column duplicate its 32 bytes into both
                // halves. Never read the scales as activation data.
                let p = match &aligned {
                    Some(buf) => buf[k].0.as_ptr(),
                    None => a.values.as_ptr(),
                }
                .add(2 * c);
                let xv = if 2 * c + 1 < C {
                    _mm512_loadu_si512(p.cast())
                } else {
                    _mm512_broadcast_i64x4(_mm256_loadu_si256(p.cast()))
                };
                let scale = if MODE & 2 != 0 && 2 * c + 1 < C {
                    let lanes = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
                    let pair = _mm_loadl_epi64(a.scales.as_ptr().add(2 * c).cast());
                    _mm512_permutexvar_ps(lanes, _mm512_castps128_ps512(_mm_castsi128_ps(pair)))
                } else {
                    _mm512_mask_blend_ps(
                        0xff00,
                        _mm512_set1_ps(a.scales[c * 2]),
                        _mm512_set1_ps(a.scales[(c * 2 + 1).min(C - 1)]),
                    )
                };
                let corr = corrections.map(|buf| {
                    let pair = buf[k].as_ptr().add(2 * c);
                    if 2 * c + 1 < C {
                        _mm512_loadu_si512(pair.cast())
                    } else {
                        _mm512_broadcast_i64x4(*pair)
                    }
                });
                for r in 0..R {
                    let (v, bias, d) = weights[r];
                    let dot = _mm512_cvtepi32_ps(if let Some(b) = corr {
                        _mm512_dpbusd_epi32(b, v, xv)
                    } else {
                        _mm512_dpbusd_epi32(bias, xv, v)
                    });
                    sums[r][c] = _mm512_fmadd_ps(dot, _mm512_mul_ps(d, scale), sums[r][c]);
                }
            }
        }
        for (r, row) in sums.into_iter().enumerate() {
            for (c, pair) in row.into_iter().take(C.div_ceil(2)).enumerate() {
                let parts = [
                    _mm512_castps512_ps256(pair),
                    _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(pair))),
                ];
                for (j, v) in parts.into_iter().take(C - 2 * c).enumerate() {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    y.add((2 * c + j) * stride + i * R + r)
                        .write(_mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b))));
                }
            }
        }
    }
}

#[test]
#[ignore = "synthetic Nano variable-width projections"]
fn profile_extra() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    fn compare<const K: usize, const SINGLE: bool>() {
        let block = |i: usize| Block {
            scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
            values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
        };
        let x: [[Block; K]; 8] =
            core::array::from_fn(|c| core::array::from_fn(|k| block(91 * c + k)));
        let n = 96;
        let w: Vec<_> = (0..n * K).map(block).collect();
        let mut outputs =
            core::array::from_fn::<_, 4, _>(|_| vec![f32::NAN; n * if SINGLE { 1 } else { 8 }]);
        let mut times: [Vec<f64>; 4] = core::array::from_fn(|_| Vec::new());
        let variants = if SINGLE { 3 } else { 4 };
        let reps = 196608 / (n * K);
        for round in 0..18 {
            for step in 0..variants {
                let j = (round + step) % variants;
                let out = outputs[j].as_mut_ptr();
                let start = Instant::now();
                for _ in 0..reps {
                    if SINGLE {
                        let y = &mut outputs[j];
                        match j {
                            0 => {
                                matvec(&w, &x[0], y);
                            }
                            1 => {
                                matvec_rows::<8>(&w, &x[0], y);
                            }
                            _ => single_zmm::<4, K>(&w, &x[0], y),
                        }
                    } else {
                        unsafe {
                            match j {
                                0 => wide_split_eight(&w, x.as_flattened(), out, n, n, K),
                                1 => paired::<1, 8, K>(&w, &x, out, n),
                                2 => paired::<2, 8, K>(&w, &x, out, n),
                                _ => paired::<4, 8, K>(&w, &x, out, n),
                            }
                        }
                    }
                    black_box(&outputs[j]);
                }
                if round >= 3 {
                    times[j].push(start.elapsed().as_nanos() as f64 / (reps * n) as f64);
                }
            }
            for result in &outputs[1..variants] {
                assert!(result
                    .iter()
                    .zip(&outputs[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[7]
        };
        let [old, one, two, four] = &mut times;
        let (old, one, two) = (median(old), median(one), median(two));
        if SINGLE {
            println!("single-extra k={} ns/row base={old:.1} ymm={one:.1} zmm={two:.1} speedup1={:.3} speedup2={:.3}",K*32,old/one,old/two);
        } else {
            let four = median(four);
            println!("extra k={} ns/row split={old:.1} pair1={one:.1} pair2={two:.1} pair4={four:.1} speedup1={:.3} speedup2={:.3}",K*32,old/one,old/two);
        }
    }
    compare::<24, false>();
    compare::<24, true>();
    compare::<48, false>();
    compare::<48, true>();
    compare::<128, false>();
    compare::<128, true>();
    compare::<384, false>();
    compare::<384, true>();
}

#[test]
#[ignore = "synthetic Nano dense profile"]
fn profile_offsets() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    let x = core::array::from_fn(|c| core::array::from_fn(|k| block(91 * c + k)));
    for n in [24, 48, 96, 128, 144, 288, 384, 8192] {
        if !cpu().use_pairs(8, n) {
            continue;
        }
        let rows = if cpu().three_rows(8, n) {
            3
        } else if cpu().four_rows(8, n) {
            4
        } else if n <= 288 {
            2
        } else {
            1
        };
        let w: Vec<_> = (0..n * 96).map(block).collect();
        let mut outputs = core::array::from_fn::<_, 6, _>(|_| vec![f32::NAN; n * 8]);
        let mut times = core::array::from_fn::<_, 6, _>(|_| Vec::new());
        let reps = (4096 / n).max(1);
        for round in 0..24 {
            for step in 0..6 {
                let j = (round + step) % 6;
                let out = outputs[j].as_mut_ptr();
                let start = Instant::now();
                for _ in 0..reps {
                    unsafe {
                        macro_rules! call {
                            ($m:literal) => {
                                match rows {
                                    1 => paired_impl::<1, 8, 96, $m>(&w, &x, out, n),
                                    2 => paired_impl::<2, 8, 96, $m>(&w, &x, out, n),
                                    3 => paired_impl::<3, 8, 96, $m>(&w, &x, out, n),
                                    _ => paired_impl::<4, 8, 96, $m>(&w, &x, out, n),
                                }
                            };
                        }
                        match j {
                            0 => call!(0),
                            1 => call!(1),
                            2 => call!(2),
                            3 => call!(3),
                            4 => call!(4),
                            _ => call!(6),
                        }
                    }
                    black_box(&outputs[j]);
                }
                if round >= 6 {
                    times[j].push(start.elapsed().as_nanos() as f64 / (reps * n) as f64);
                }
            }
            for result in &outputs[1..] {
                assert!(result
                    .iter()
                    .zip(&outputs[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let [old, one, two, three, four, combined] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[8] + v[9]) * 0.5
        });
        println!("offsets n={n} r={rows} ns/row base={old:.1} wide={one:.1} perm={two:.1} both={three:.1} shared={four:.1} combined={combined:.1}");
    }
}

#[test]
#[ignore = "synthetic Nano dense profile"]
fn profile_eight() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    let x = core::array::from_fn(|c| core::array::from_fn(|k| block(91 * c + k)));
    for n in [24, 48, 96, 128, 144, 288, 384, 8192] {
        let w: Vec<_> = (0..n * 96).map(block).collect();
        let mut outputs = core::array::from_fn::<_, 5, _>(|_| vec![f32::NAN; n * 8]);
        let mut times = core::array::from_fn::<_, 5, _>(|_| Vec::new());
        let reps = (4096 / n).max(1);
        for round in 0..20 {
            for step in 0..5 {
                let j = (round + step) % 5;
                let out = outputs[j].as_mut_ptr();
                let start = Instant::now();
                for _ in 0..reps {
                    unsafe {
                        match j {
                            0 => nano_split(&w, x.as_flattened(), out, black_box(8), n),
                            1 => paired::<1, 8, 96>(&w, &x, out, n),
                            2 => paired::<2, 8, 96>(&w, &x, out, n),
                            3 => {
                                let m = n / 3 * 3;
                                paired::<3, 8, 96>(&w[..m * 96], &x, out, n);
                                if m < n {
                                    paired::<1, 8, 96>(&w[m * 96..], &x, out.add(m), n);
                                }
                            }
                            _ => paired::<4, 8, 96>(&w, &x, out, n),
                        }
                    }
                    black_box(&outputs[j]);
                }
                if round >= 5 {
                    times[j].push(start.elapsed().as_nanos() as f64 / (reps * n) as f64);
                }
            }
            for result in &outputs[1..] {
                assert!(result
                    .iter()
                    .zip(&outputs[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let [old, one, two, three, four] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[7]
        });
        println!("rows={n} ns/row split={old:.1} pair1={one:.1} pair2={two:.1} pair3={three:.1} pair4={four:.1}");
    }
}

#[test]
fn shared_offset_signed_extremes() {
    extern crate std;
    const N: usize = 48;
    let block = |i: usize| Block {
        scale: [0x3800u16, 0xb400, 0x0001, 0x8000, 0][i % 5].to_le_bytes(),
        values: core::array::from_fn(|j| [-128, 127, -1, 0, 1, 63, -64][(i + j / 4) % 7]),
    };
    let w: std::vec::Vec<_> = (0..N * 96).map(block).collect();
    let x: [[Block; 96]; 8] = core::array::from_fn(|c| core::array::from_fn(|k| block(c * 19 + k)));
    let mut expected = [f32::NAN; 8 * N];
    let mut actual = [[f32::NAN; 8 * N]; 4];
    // Every call owns N*8 elements. 48 is divisible by both row tiles.
    unsafe {
        nano_split(&w, x.as_flattened(), expected.as_mut_ptr(), 8, N);
        paired_impl::<3, 8, 96, 4>(&w, &x, actual[0].as_mut_ptr(), N);
        paired_impl::<4, 8, 96, 4>(&w, &x, actual[1].as_mut_ptr(), N);
        paired_impl::<3, 8, 96, 6>(&w, &x, actual[2].as_mut_ptr(), N);
        paired_impl::<4, 8, 96, 6>(&w, &x, actual[3].as_mut_ptr(), N);
    }
    for a in actual {
        assert!(a
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
    }
}

#[test]
fn amd_tiles_match_split_at_worker_boundaries() {
    check_rows::<5>();
    check_rows::<6>();
    check_rows::<7>();
    check_rows::<8>();
}

#[cfg(test)]
fn check_rows<const C: usize>() {
    extern crate std;
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 79 + j * 53 + i * j) as i8),
    };
    let w: std::vec::Vec<_> = (0..8192 * 96).map(block).collect();
    let x: [[Block; 96]; C] = core::array::from_fn(|c| core::array::from_fn(|i| block(i + c * 73)));
    for model in [Cpu::Amd19, Cpu::Amd1a] {
        for n in [24, 48, 96, 128, 144, 288, 384, 8192] {
            let stride = n + 3;
            let mut reference = std::vec![f32::NAN; stride * C];
            let mut actual = reference.clone();
            let weights = &w[..n * 96];
            unsafe {
                nano_split(
                    weights,
                    x.as_flattened(),
                    reference.as_mut_ptr().add(1),
                    C,
                    stride,
                );
                if !model.four_rows(C, n) && !model.three_rows(C, n) {
                    continue;
                }
                assert!(model.use_pairs(C, n));
                project::<C>(
                    model,
                    weights,
                    x.as_ptr().cast(),
                    actual.as_mut_ptr().add(1),
                    stride,
                );
            }
            for (a, b) in actual
                .chunks_exact(stride)
                .zip(reference.chunks_exact(stride))
            {
                assert!(a[0].is_nan() && a[n + 1..].iter().all(|v| v.is_nan()));
                assert!(a[1..=n]
                    .iter()
                    .zip(&b[1..=n])
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
            }
        }
    }
}

#[test]
fn dispatch_boundaries() {
    extern crate std;
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 79 + j * 53) as i8),
    };
    let w: std::vec::Vec<_> = (0..290 * 96).map(block).collect();
    let x: [Block; 768] = core::array::from_fn(|i| block(i + 5));
    for columns in 2..=8 {
        for n in [23, 24, 25, 48, 95, 96, 97, 288, 289, 290] {
            let mut out = [f32::NAN; 8 * 292];
            unsafe {
                qrox_nano_wide(
                    w.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr().add(1),
                    n,
                    columns,
                    292,
                    96,
                );
            }
            assert!(out[columns * 292..].iter().all(|v| v.is_nan()));
            for (col, input) in out[..columns * 292]
                .chunks_exact(292)
                .zip(x.chunks_exact(96))
            {
                let mut expected = [0.; 290];
                assert!(matvec(&w[..n * 96], input, &mut expected[..n]));
                assert!(col[0].is_nan() && col[n + 1..].iter().all(|v| v.is_nan()));
                assert!(col[1..=n]
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
}

// Two independent output rows per ZMM. Keep the original GGUF layout
// and reduce each half in the same order as the YMM single-column path.
#[inline(never)]
fn single_zmm<const P: usize, const K: usize>(
    w: &[Block],
    x: &[impl Activation; K],
    y: &mut [f32],
) {
    // one_for selects full tiles. The zipped chunks below also bound
    // both slices independently in the standalone release object.
    debug_assert_eq!(w.len(), y.len() * K);
    debug_assert_eq!(y.len() % (2 * P), 0);
    for (tile, out) in w.chunks_exact((2 * K) * P).zip(y.chunks_exact_mut(2 * P)) {
        // Each full tile contains P pairs of complete K-block rows.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); P];
            for (k, b) in x.iter().enumerate() {
                let v = _mm256_loadu_si256(b.bytes().as_ptr().cast());
                let input = _mm512_broadcast_i64x4(v);
                let bias = _mm512_broadcast_i64x4(b.bias(v));
                let dx = _mm512_set1_ps(b.factor());
                for (r, sum) in acc.iter_mut().enumerate() {
                    let lo = tile.get_unchecked(r * (2 * K) + k);
                    let hi = tile.get_unchecked(r * (2 * K) + k + K);
                    let pair = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(lo.values.as_ptr().cast())),
                        _mm256_loadu_si256(hi.values.as_ptr().cast()),
                    );
                    let weights = _mm512_xor_si512(pair, _mm512_set1_epi32(0x80808080u32 as i32));
                    let scales = _mm512_mask_blend_ps(
                        0xff00,
                        _mm512_set1_ps(lo.factor()),
                        _mm512_set1_ps(hi.factor()),
                    );
                    let dot = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, weights, input));
                    *sum = _mm512_fmadd_ps(dot, _mm512_mul_ps(dx, scales), *sum);
                }
            }
            for (pair, dst) in acc.into_iter().zip(out.chunks_exact_mut(2)) {
                let halves = [
                    _mm512_castps512_ps256(pair),
                    _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(pair))),
                ];
                for (v, result) in halves.into_iter().zip(dst) {
                    let a = _mm_add_ps(_mm256_extractf128_ps::<1>(v), _mm256_castps256_ps128(v));
                    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                    *result = _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
                }
            }
        }
    }
}

#[test]
#[ignore = "synthetic Nano single-column profile"]
fn profile_single() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    let x: [Block; 96] = core::array::from_fn(block);
    for n in [24, 96, 288, 384, 8192] {
        let w: Vec<_> = (0..n * 96).map(block).collect();
        let mut outputs = core::array::from_fn::<_, 8, _>(|_| vec![f32::NAN; n]);
        let mut times: [Vec<f64>; 8] = core::array::from_fn(|_| Vec::new());
        let reps = (8192 / n).max(1);
        for round in 0..25 {
            for step in 0..8 {
                let j = (round + step) % 8;
                let start = Instant::now();
                for _ in 0..reps {
                    let y = &mut outputs[j];
                    match j {
                        0 => matvec(&w, &x, y),
                        1 => matvec_rows::<8>(&w, &x, y),
                        2 => single_rows::<4>(&w, &x.each_ref().map(Single::pack), y),
                        3 => single_rows::<8>(&w, &x.each_ref().map(Single::pack), y),
                        _ => {
                            match j {
                                4 => single_ymm(&w, &x, y),
                                5 => single_zmm::<2, 96>(&w, &x, y),
                                6 => single_zmm::<4, 96>(&w, &x, y),
                                _ => single_zmm::<4, 96>(&w, &prepare(&x), y),
                            }
                            true
                        }
                    };
                    black_box(y);
                }
                if round >= 5 {
                    times[j].push(start.elapsed().as_nanos() as f64 / (reps * n) as f64);
                }
            }
            for result in &outputs[1..] {
                assert!(result
                    .iter()
                    .zip(&outputs[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let [old, wide, p4, p8, ymm, z4, z8, prepared] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[9] + v[10]) / 2.
        });
        println!("single rows={n} ns/row old={old:.1} wide={wide:.1} pack4={p4:.1} pack8={p8:.1} ymm={ymm:.1} z4={z4:.1} z8={z8:.1} prepared={prepared:.1}");
    }
}

#[test]
#[ignore = "compare two-column VNNI groups against the previous Nano dispatch"]
fn profile_pairs() {
    for_columns::<2>();
    for_columns::<3>();
    for_columns::<4>();
    for_columns::<5>();
    for_columns::<6>();
    for_columns::<7>();
}
#[cfg(test)]
fn for_columns<const C: usize>() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    let x: [[Block; 96]; C] = core::array::from_fn(|c| core::array::from_fn(|k| block(91 * c + k)));
    for n in [24, 48, 96, 128, 144, 288, 384, 8192] {
        let w: Vec<_> = (0..n * 96).map(block).collect();
        let mut outputs = core::array::from_fn::<_, 4, _>(|_| vec![f32::NAN; n * C]);
        let mut times = core::array::from_fn::<_, 4, _>(|_| Vec::new());
        let reps = (4096 / n).max(1);
        for round in 0..20 {
            for step in 0..4 {
                let j = (round + step) % 4;
                let out = outputs[j].as_mut_ptr();
                let start = Instant::now();
                for _ in 0..reps {
                    unsafe {
                        match j {
                            0 => nano_split(&w, x.as_flattened(), out, black_box(C), n),
                            1 => paired::<1, C, 96>(&w, &x, out, n),
                            2 => paired::<2, C, 96>(&w, &x, out, n),
                            _ => paired::<4, C, 96>(&w, &x, out, n),
                        }
                    }
                    black_box(&outputs[j]);
                }
                if round >= 4 {
                    times[j].push(start.elapsed().as_nanos() as f64 / (reps * n) as f64);
                }
            }
            for result in &outputs[1..] {
                assert!(result
                    .iter()
                    .zip(&outputs[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let [old, one, two, four] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[7] + v[8]) / 2.0
        });
        println!(
            "pair C={C} n={n} ns={old:.1}/{one:.1}/{two:.1}/{four:.1} best_vs_four={:.3}",
            old.min(one).min(two) / four
        );
    }
}

#[test]
#[ignore = "stream eight distinct output-head slices on one worker"]
fn profile_streaming() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    const N: usize = 8192;
    const SLICES: usize = 8;
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    let x: [[Block; 96]; 8] = core::array::from_fn(|c| core::array::from_fn(|k| block(91 * c + k)));
    let w: Vec<_> = (0..N * 96 * SLICES).map(block).collect();
    fn run<const C: usize, const OFFSETS: bool>(w: &[Block], x: &[[Block; 96]; C], cols: usize) {
        assert!(cols == C || cols == 1);
        let mut results = core::array::from_fn::<_, 4, _>(|_| vec![f32::NAN; N * SLICES * cols]);
        let mut times: [Vec<f64>; 4] = core::array::from_fn(|_| Vec::new());
        for round in 0..15 {
            for step in 0..4 {
                let j = (round + step) % 4;
                let start = Instant::now();
                for (tile, y) in w
                    .chunks_exact(N * 96)
                    .zip(results[j].chunks_exact_mut(N * cols))
                {
                    let dst = y.as_mut_ptr();
                    if OFFSETS {
                        assert_eq!(cols, C);
                        unsafe {
                            match j {
                                0 => paired::<1, C, 96>(tile, x, dst, N),
                                1 => paired_impl::<1, C, 96, 6>(tile, x, dst, N),
                                2 => paired::<4, C, 96>(tile, x, dst, N),
                                _ => project::<C>(cpu(), tile, x.as_ptr().cast(), dst, N),
                            }
                        }
                    } else if cols == 1 {
                        match j {
                            0 => {
                                matvec(tile, &x[0], y);
                            }
                            1 => {
                                matvec_rows::<8>(tile, &x[0], y);
                            }
                            2 => single_zmm::<2, 96>(tile, &x[0], y),
                            _ => single_zmm::<4, 96>(tile, &x[0], y),
                        }
                    } else {
                        // Each output slice holds exactly C columns at stride N.
                        match j {
                            0 => unsafe {
                                nano_split(tile, x.as_flattened(), dst, black_box(C), N)
                            },
                            1 => unsafe { paired::<1, C, 96>(tile, x, dst, N) },
                            2 => unsafe { paired::<2, C, 96>(tile, x, dst, N) },
                            _ => unsafe { paired::<4, C, 96>(tile, x, dst, N) },
                        }
                    }
                    black_box(y);
                }
                if round >= 3 {
                    times[j].push(start.elapsed().as_nanos() as f64 / (N * SLICES) as f64);
                }
            }
            for result in &results[1..] {
                assert!(result
                    .iter()
                    .zip(&results[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let medians = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[5] + v[6]) / 2.
        });
        let names = if OFFSETS {
            "r1/combined1/r4/selected"
        } else if cols == 1 {
            "old/ymm8/z4/z8"
        } else {
            "split/r1/r2/r4"
        };
        println!("streaming 204 MiB cols={cols} ns/row {names} {medians:.1?}");
    }
    run::<8, false>(&w, &x, 1);
    run::<2, false>(&w, x[..2].try_into().unwrap(), 2);
    run::<4, false>(&w, x[..4].try_into().unwrap(), 4);
    run::<6, false>(&w, x[..6].try_into().unwrap(), 6);
    run::<7, false>(&w, x[..7].try_into().unwrap(), 7);
    run::<8, false>(&w, &x, 8);
    run::<8, true>(&w, &x, 8);
}

#[test]
#[ignore = "synthetic 1/32 share of Nano single-token Q8 projections"]
fn profile_worker() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    // (input blocks, rows per worker, tensor count). Exclude embedding
    // lookups and small matrices outside the ggml Nano dispatcher.
    let shapes = [
        (96, 48, 32),
        (96, 288, 32),
        (48, 96, 32),
        (96, 96, 32),
        (96, 144, 32),
        (384, 96, 4),
        (96, 384, 4),
        (128, 96, 36),
        (96, 128, 36),
        (96, 24, 28),
        (24, 96, 28),
        (96, 8192, 1),
    ];
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    let weights: Vec<_> = (0..shapes.iter().map(|(k, n, c)| k * n * c).sum())
        .map(block)
        .collect();
    let input: [Block; 384] = core::array::from_fn(|i| block(i * 137));
    let rows: usize = shapes.iter().map(|(_, n, c)| n * c).sum();
    let mut outputs = core::array::from_fn::<_, 3, _>(|_| vec![f32::NAN; rows]);
    let mut times: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::new());
    for round in 0..15 {
        for step in 0..3 {
            let j = (round + step) % 3;
            let start = Instant::now();
            let (mut wi, mut yi) = (0, 0);
            for (k, n, count) in shapes {
                for _ in 0..count {
                    let w = &weights[wi..wi + k * n];
                    let y = &mut outputs[j][yi..yi + n];
                    let x = &input[..k];
                    match j {
                        0 => {
                            assert!(matvec(w, x, y));
                        }
                        1 if k == 96 => one(w, x.try_into().unwrap(), y),
                        1 => {
                            assert!(matvec(w, x, y));
                        }
                        _ => unsafe {
                            qrox_nano_wide(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), n, 1, n * 32, k)
                        },
                    }
                    wi += k * n;
                    yi += n;
                }
            }
            black_box(&outputs[j]);
            if round >= 3 {
                times[j].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        for out in &outputs[1..] {
            assert!(out
                .iter()
                .zip(&outputs[0])
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
    }
    let ms = times.map(|mut v| {
        v.sort_by(f64::total_cmp);
        (v[5] + v[6]) / 2.
    });
    println!(
        "worker {} bytes {rows} rows ms matvec/k3072/all {ms:.3?}",
        weights.len() * 34
    );
}
#[test]
#[ignore = "compare single-column dispatch on streaming 32-way weight slices"]
fn profile_single_slices() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    // Keep the working set above L3 even for narrow projections.
    let weights: Vec<_> = (0..(128 << 20) / 34).map(block).collect();
    for (k, n) in [
        (24, 96),
        (48, 96),
        (96, 24),
        (96, 48),
        (96, 96),
        (96, 128),
        (96, 144),
        (96, 288),
        (96, 384),
        (96, 8192),
        (128, 96),
        (384, 96),
    ] {
        let x: Vec<_> = (0..k).map(|i| block(137 * i)).collect();
        let tiles = weights.len() / (k * n);
        let mut ys = [vec![f32::NAN; n * tiles], vec![f32::NAN; n * tiles]];
        let mut times = [[0.; 9]; 2];
        for r in 0..11 {
            for m in [r % 2, 1 - r % 2] {
                let start = Instant::now();
                for (w, y) in weights.chunks_exact(k * n).zip(ys[m].chunks_exact_mut(n)) {
                    if m == 0 {
                        if k == 96 {
                            one(w, x.as_slice().try_into().unwrap(), y);
                        } else if !one_extra(cpu(), w, &x, y) {
                            assert!(matvec(w, &x, y));
                        }
                    } else {
                        assert!(matvec_rows::<1>(w, &x, y));
                    }
                }
                let elapsed = start.elapsed().as_secs_f64() * 1e3;
                black_box(&ys[m]);
                if r >= 2 {
                    times[m][r - 2] = elapsed;
                }
            }
            if r == 0 {
                assert!(ys[0]
                    .iter()
                    .zip(&ys[1])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let [old, r1] = times.map(|mut t| {
            t.sort_unstable_by(f64::total_cmp);
            t[4]
        });
        println!(
            "slice k={k} n={n} tiles={tiles} old_ms={old:.3} r1_ms={r1:.3} gain={:.3}",
            old / r1
        );
    }
}

pub(super) mod dot16;
pub(super) mod head16;

pub(super) unsafe fn qwen_batch<const C: usize, const K: usize>(
    w: &[Block],
    x: &[[Block; K]; C],
    y: *mut f32,
    stride: usize,
) {
    // Reuse each input correction across both rows. A worker can own
    // an odd number of rows even when the matrix height is even.
    let rows = w.len() / K;
    let even = rows & !1;
    // even <= floor(w.len() / K), so both slices are in bounds.
    let (body, tail) = w.split_at_unchecked(even * K);
    paired_impl::<2, C, K, 4>(body, x, y, stride);
    if rows != even {
        paired_impl::<1, C, K, 0>(tail, x, y.add(even), stride);
    }
}

#[test]
#[ignore = "synthetic Qwen Q8, one worker"]
fn profile_qwen_eight() {
    extern crate std;
    use std::{hint::black_box, time::Instant, vec, vec::Vec};
    fn bench<const K: usize>(rows: usize) {
        let mut seed = 101u32;
        let mut block = || Block {
            scale: (0x2100 + (seed as u16 % 1024)).to_le_bytes(),
            values: core::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as i8
            }),
        };
        let w: Vec<_> = (0..rows * K).map(|_| block()).collect();
        let x: [[Block; K]; 8] = core::array::from_fn(|_| core::array::from_fn(|_| block()));
        let stride = rows + 7;
        let mut y = vec![77.; stride * 8];
        let mut tmp = vec![[0.; 8]; rows];
        let mut golden = y.clone();
        let mut times = [[0u128; 9]; 17];
        for rep in 0..9 {
            for index in 0..times.len() {
                let i = (index + rep) % times.len();
                y.fill(77.);
                let t = Instant::now();
                macro_rules! run {
                    ($r:literal,$m:literal) => {{
                        let n = rows / $r * $r;
                        paired_impl::<$r, 8, K, $m>(&w[..n * K], &x, y.as_mut_ptr(), stride);
                        if n < rows {
                            paired_impl::<1, 8, K, 0>(
                                &w[n * K..],
                                &x,
                                y.as_mut_ptr().add(n),
                                stride,
                            );
                        }
                    }};
                }
                unsafe {
                    match i {
                        0 => {
                            for c in 0..8 {
                                assert!(super::matvec(&w, &x[c], &mut y[c * stride..][..rows]));
                            }
                        }
                        1 => {
                            assert!(super::matvec_columns::<8>(&w, x.as_flattened(), &mut tmp));
                            for (r, row) in tmp.iter().enumerate() {
                                for c in 0..8 {
                                    y[c * stride + r] = row[c];
                                }
                            }
                        }
                        2 => run!(1, 0),
                        3 => run!(2, 0),
                        4 => run!(3, 0),
                        5 => run!(1, 1),
                        6 => run!(2, 1),
                        7 => run!(2, 4),
                        8 => run!(3, 4),
                        9 => run!(4, 4),
                        10 => run!(2, 6),
                        11 => run!(3, 6),
                        12 => run!(4, 6),
                        13 => run!(2, 12),
                        14 => run!(3, 12),
                        15 => run!(2, 14),
                        _ => run!(3, 14),
                    }
                }
                black_box(&y);
                times[i][rep] = t.elapsed().as_nanos();
                if i == 0 && rep == 0 {
                    golden.copy_from_slice(&y);
                }
                for (j, (a, b)) in y.iter().zip(&golden).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "mode={i} row={j}");
                }
            }
        }
        std::println!(
            "qwen_eight k={} rows={rows} median_ns independent columns r1 r2 r3 r1b r2b r2x r3x r4x r2p r3p r4p r2a r3a r2ap r3ap {:?}",
            K * 32,
            times.map(|mut t| {
                t.sort_unstable();
                t[4]
            })
        );
    }
    bench::<64>(385);
    bench::<64>(2048);
    bench::<64>(7760);
    bench::<128>(64);
    bench::<128>(512);
}
