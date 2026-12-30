//! One dword per output row. Finish each 32-value dot in integers before
//! scaling. This is exact for the integer dot, but changes FP summation order.
use super::*;

#[repr(C, align(32))]
pub(super) struct Tile {
    quants: [[u8; 64]; 8],
    scales: [u16; 16],
}
const _: () = assert!(core::mem::size_of::<Tile>() == 34 * 16);

pub(in crate::q8) unsafe fn pack(src: *const Block, dst: *mut u8, rows: usize, blocks: usize) {
    for p in 0..rows / 16 {
        for k in 0..blocks {
            let t = dst.cast::<Tile>().add(p * blocks + k);
            for r in 0..16 {
                let b = &*src.add((16 * p + r) * blocks + k);
                (*t).scales[r] = u16::from_le_bytes(b.scale);
                for g in 0..8 {
                    let a = b.values.as_ptr().add(g * 4).cast::<u32>().read_unaligned();
                    core::ptr::addr_of_mut!((*t).quants[g])
                        .cast::<u32>()
                        .add(r)
                        .write(a ^ 0x80808080);
                }
            }
        }
    }
}

pub(in crate::q8) trait Input {
    fn words(&self) -> *const i32;
    fn scale(&self) -> f32;
    unsafe fn correction(&self, bias: *const i32, i: usize) -> i32;
}
impl Input for Block {
    fn words(&self) -> *const i32 {
        self.values.as_ptr().cast()
    }
    fn scale(&self) -> f32 {
        self.factor()
    }
    unsafe fn correction(&self, bias: *const i32, i: usize) -> i32 {
        *bias.add(i)
    }
}
impl Input for DotInput {
    fn words(&self) -> *const i32 {
        self.values.as_ptr().cast()
    }
    fn scale(&self) -> f32 {
        self.scale
    }
    unsafe fn correction(&self, _: *const i32, _: usize) -> i32 {
        self.bias
    }
}

#[inline(always)]
unsafe fn tile<const C: usize, T: Input>(
    w: *const Tile,
    x: *const T,
    bias: *const i32,
    y: *mut f32,
    stride: usize,
    blocks: usize,
) {
    let mut sums = [_mm512_setzero_ps(); C];
    for k in 0..blocks {
        let t = &*w.add(k);
        let mut dot = [_mm512_setzero_si512(); C];
        for c in 0..C {
            dot[c] = _mm512_set1_epi32((*x.add(c * blocks + k)).correction(bias, c * blocks + k));
        }
        for g in 0..8 {
            let v = _mm512_loadu_si512(t.quants[g].as_ptr().cast());
            for c in 0..C {
                let b = &*x.add(c * blocks + k);
                let q = b.words().add(g).read_unaligned();
                dot[c] = _mm512_dpbusd_epi32(dot[c], v, _mm512_set1_epi32(q));
            }
        }
        let scales = _mm512_cvtph_ps(_mm256_load_si256(t.scales.as_ptr().cast()));
        for c in 0..C {
            let d = _mm512_mul_ps(scales, _mm512_set1_ps((*x.add(c * blocks + k)).scale()));
            sums[c] = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(dot[c]), sums[c]);
        }
    }
    for c in 0..C {
        _mm512_storeu_ps(y.add(c * stride), sums[c]);
    }
}

pub(in crate::q8) unsafe fn project<T: Input>(
    w: *const u8,
    x: *const T,
    bias: *const i32,
    y: *mut f32,
    rows: usize,
    stride: usize,
    blocks: usize,
    cols: usize,
) {
    for p in 0..rows / 16 {
        let t = w.cast::<Tile>().add(p * blocks);
        let mut c = 0;
        macro_rules! run {
            ($n:literal) => {
                while cols - c >= $n {
                    tile::<$n, T>(
                        t,
                        x.add(c * blocks),
                        bias.wrapping_add(c * blocks),
                        y.add(16 * p + c * stride),
                        stride,
                        blocks,
                    );
                    c += $n;
                }
            };
        }
        run!(8);
        // A partially occupied batch still reads each weight only once.
        run!(7);
        run!(6);
        run!(5);
        run!(4);
        run!(3);
        run!(2);
        run!(1);
    }
}

#[test]
fn matches_integer_reference_with_tails() {
    extern crate std;
    use std::vec;
    use std::vec::Vec;
    const ROWS: usize = 32;
    const STRIDE: usize = 35;
    const COLS: usize = 15;
    #[repr(C, align(32))]
    #[derive(Clone)]
    struct Storage([u8; 544]);
    let block = |i: usize| Block {
        scale: [0x2001u16, 0xa020, 0x2804, 0x9400][i % 4].to_le_bytes(),
        values: core::array::from_fn(|j| match i % 11 {
            0 => -128,
            1 => 127,
            _ => (i * 71 + j * 19 + i * j) as i8,
        }),
    };
    for k in [24, 48, 96, 128, 384] {
        let w: Vec<_> = (0..ROWS * k).map(block).collect();
        let x: Vec<_> = (0..COLS * k).map(|i| block(i * 73 + 4)).collect();
        let mut storage = vec![Storage([0; 544]); ROWS / 16 * k];
        let packed = storage.as_mut_ptr().cast();
        let mut bias = vec![0; COLS * k];
        let mut ready = vec![DotInput::default(); COLS * k];
        let mut y = vec![-1.; COLS * STRIDE];
        unsafe {
            assert!(qrox_dot16_pack(w.as_ptr(), packed, ROWS, k));
            qrox_dot16_prepare(x.as_ptr(), ready.as_mut_ptr(), x.len());
            qrox_dot16_bias(x.as_ptr(), bias.as_mut_ptr(), x.len());
        }
        for cols in 1..=COLS {
            y.fill(-1.);
            unsafe {
                assert!(qrox_dot16(
                    packed,
                    x.as_ptr(),
                    bias.as_ptr(),
                    y.as_mut_ptr(),
                    ROWS,
                    STRIDE,
                    k,
                    cols
                ));
            }
            let mut actual = vec![-1.; COLS * STRIDE];
            unsafe {
                assert!(qrox_dot16_ready(
                    packed,
                    ready.as_ptr(),
                    actual.as_mut_ptr(),
                    ROWS,
                    STRIDE,
                    k,
                    cols
                ));
            }
            assert!(actual
                .iter()
                .zip(&y)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(y[cols * STRIDE..].iter().all(|&v| v == -1.));
            for c in 0..cols {
                for r in 0..ROWS {
                    let mut acc = 0f32;
                    for i in 0..k {
                        let a = &w[r * k + i];
                        let b = &x[c * k + i];
                        let dot: i32 = a
                            .values
                            .iter()
                            .zip(b.values)
                            .map(|(&u, v)| u as i32 * v as i32)
                            .sum();
                        acc = (dot as f32).mul_add(a.factor() * b.factor(), acc);
                    }
                    assert_eq!(y[c * STRIDE + r].to_bits(), acc.to_bits());
                }
                assert_eq!(&y[c * STRIDE + ROWS..(c + 1) * STRIDE], &[-1.; 3]);
            }
        }
    }
}

#[inline(never)]
pub(in crate::q8) unsafe fn head(w: *const u8, x: *const DotInput, y: *mut f32, rows: usize) {
    // One prepared column, 3072 inputs. Split only the exact integer sum.
    // All four chains share a single bias; keep FP reduction in block order.
    let w = core::slice::from_raw_parts(w.cast::<Tile>(), rows / 16 * 96);
    let x = core::slice::from_raw_parts(x, 96);
    let y = core::slice::from_raw_parts_mut(y, rows);
    for (panel, out) in w.chunks_exact(x.len()).zip(y.chunks_exact_mut(16)) {
        let mut sum = _mm512_setzero_ps();
        for (t, b) in panel.iter().zip(x) {
            let mut dot = [_mm512_setzero_si512(); 4];
            dot[0] = _mm512_set1_epi32(b.bias);
            for g in 0..8 {
                let v = _mm512_loadu_si512(t.quants[g].as_ptr().cast());
                let q = b.words().add(g).read_unaligned();
                dot[g % 4] = _mm512_dpbusd_epi32(dot[g % 4], v, _mm512_set1_epi32(q));
            }
            {
                dot[0] = _mm512_add_epi32(dot[0], dot[2]);
                dot[1] = _mm512_add_epi32(dot[1], dot[3]);
            }
            let d = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_load_si256(t.scales.as_ptr().cast())),
                _mm512_set1_ps(b.scale),
            );
            sum = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(_mm512_add_epi32(dot[0], dot[1])), sum);
        }
        _mm512_storeu_ps(out.as_mut_ptr(), sum);
    }
}

#[test]
#[ignore = "single-column VNNI dependency chain experiment"]
fn profile_chains() {
    extern crate std;
    use std::{hint::black_box, time::Instant, vec, vec::Vec};
    std::println!(
        "amd19={} amd1a={}",
        cpu() == Cpu::Amd19,
        cpu() == Cpu::Amd1a
    );
    for (rows, k, banks) in [
        (96, 96, 1),
        (288, 96, 1),
        (96, 384, 1),
        (8192, 96, 1),
        (8192, 128, 1),
        (8192, 96, 8),
        (4096, 96, 16),
    ] {
        let span = rows / 16 * k;
        let w: Vec<_> = (0..span * banks)
            .map(|i| Tile {
                quants: core::array::from_fn(|g| {
                    core::array::from_fn(|j| (i * 37 + j * 71 + g * 23) as u8)
                }),
                scales: core::array::from_fn(|j| (0x2400 + (i + j) % 1024) as u16),
            })
            .collect();
        let x: Vec<_> = (0..k)
            .map(|i| {
                let values = core::array::from_fn(|j| (i * 41 + j * 67) as i8);
                DotInput {
                    values,
                    scale: 0.005 + i as f32 * 0.00001,
                    bias: -128 * values.iter().map(|&v| v as i32).sum::<i32>(),
                }
            })
            .collect();
        let mut base = vec![0.; rows];
        let mut out = vec![0.; rows];
        let run = |mode: usize, w: &[Tile], y: &mut [f32]| unsafe {
            let ptr = w.as_ptr().cast();
            if mode == 0 {
                project(
                    ptr,
                    x.as_ptr(),
                    core::ptr::null(),
                    y.as_mut_ptr(),
                    rows,
                    262144,
                    k,
                    1,
                )
            } else {
                assert!(qrox_dot16_ready(
                    ptr,
                    x.as_ptr(),
                    y.as_mut_ptr(),
                    rows,
                    262144,
                    k,
                    1
                ));
            }
        };
        run(0, &w[..span], &mut base);
        let repeat = (32768 / (rows / 16 * k)).max(1);
        let mut samples = [[0u128; 30]; 2];
        for round in 0..34 {
            for j in 0..2 {
                let m = (j + round) % 2;

                let start_at = ((round * 2 + j) % banks) * span;
                let weights = &w[start_at..start_at + span];
                let start = Instant::now();
                for _ in 0..repeat {
                    run(m, weights, black_box(&mut out));
                }
                let ns = start.elapsed().as_nanos();
                if round >= 4 {
                    samples[m][round - 4] = ns / repeat as u128;
                }
                assert!(base
                    .iter()
                    .zip(&out)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        let times = samples.map(|mut t| {
            t.sort_unstable();
            t[15]
        });
        std::println!("chains rows={rows} blocks={k} banks={banks} ns={times:?}");
    }
}
