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
        // A ninth verification column can avoid a second pass. Keep
        // streaming output panels on the original path (EPYC 9V74).
        if bias.is_null()
            && rows <= 96
            && matches!(blocks, 24 | 96 | 384)
            && matches!(cols, 9 | 17 | 25)
        {
            tile::<9, T>(t, x, bias, y.add(16 * p), stride, blocks);
            c = 9;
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
    const COLS: usize = 32;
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

#[cfg(test)]
#[inline(always)]
unsafe fn tile8<const TRANSPOSE: bool, const K: usize>(
    w: *const Tile,
    x: *const DotInput,
    bias: *const i32,
    y: *mut f32,
    stride: usize,
    blocks: usize,
) {
    const C: usize = 8;
    let blocks = if K == 0 { blocks } else { K };
    let idx = |c: usize, k: usize| if TRANSPOSE { k * 8 + c } else { c * blocks + k };
    let mut sums = [_mm512_setzero_ps(); C];
    for k in 0..blocks {
        let t = &*w.add(k);
        let mut dot = [_mm512_setzero_si512(); C];
        for c in 0..C {
            dot[c] = _mm512_set1_epi32((*x.add(idx(c, k))).correction(bias, c * blocks + k));
        }
        for g in 0..8 {
            let v = _mm512_loadu_si512(t.quants[g].as_ptr().cast());
            for c in 0..C {
                let b = &*x.add(idx(c, k));
                let q = b.words().add(g).read_unaligned();
                dot[c] = _mm512_dpbusd_epi32(dot[c], v, _mm512_set1_epi32(q));
            }
        }
        let scales = _mm512_cvtph_ps(_mm256_load_si256(t.scales.as_ptr().cast()));
        for c in 0..C {
            let d = _mm512_mul_ps(scales, _mm512_set1_ps((*x.add(idx(c, k))).scale()));
            sums[c] = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(dot[c]), sums[c]);
        }
    }
    for c in 0..C {
        _mm512_storeu_ps(y.add(c * stride), sums[c]);
    }
}

#[test]
#[ignore = "synthetic Q8 verification panel timing"]
fn profile_dot_input8() {
    extern crate std;
    use std::{println, time::Instant, vec, vec::Vec};
    #[repr(C, align(32))]
    #[derive(Clone)]
    struct Storage([u8; 544]);
    for (k, rows) in [
        (96, 96),
        (96, 8192),
        (384, 96),
        (24, 96),
        (128, 128),
        (48, 96),
        (96, 384),
    ] {
        let blocks: Vec<_> = (0..k * rows)
            .map(|i| Block {
                scale: (0x2000u16 + (i % 1024) as u16).to_le_bytes(),
                values: core::array::from_fn(|j| (i * 41 + j * 73 + i * j) as i8),
            })
            .collect();
        let mut packed = vec![Storage([0; 544]); rows / 16 * k];
        let mut x = vec![DotInput::default(); 32 * k];
        unsafe {
            assert!(qrox_dot16_pack(
                blocks.as_ptr(),
                packed.as_mut_ptr().cast(),
                rows,
                k
            ));
            qrox_dot16_prepare(blocks.as_ptr(), x.as_mut_ptr(), x.len());
        }

        let mut z = x.clone();
        for c in 0..8 {
            for i in 0..k {
                z[i * 8 + c] = x[c * k + i];
            }
        }
        let cols = 8;
        for prep in [false, true] {
            let mut results = [vec![], vec![], vec![]];
            let mut y = vec![0.; rows * cols];
            let mut expected = Vec::new();
            for r in 0..18 {
                for j in 0..3 {
                    let mode = (r + j) % 3;
                    y.fill(f32::NAN);
                    let reps = (8192 * 24 / (rows * k)).max(1);
                    let start = Instant::now();
                    for _ in 0..reps {
                        unsafe {
                            if prep {
                                if mode == 1 {
                                    for c in 0..8 {
                                        prepare8(
                                            blocks.as_ptr().add(c * k),
                                            z.as_mut_ptr().add(c),
                                            k,
                                        );
                                    }
                                } else {
                                    qrox_dot16_prepare(blocks.as_ptr(), x.as_mut_ptr(), 8 * k);
                                }
                            }
                            let w = packed.as_ptr().cast::<Tile>();
                            let dst = core::hint::black_box(y.as_mut_ptr());
                            let bias = core::ptr::null();
                            if mode == 0 {
                                project(w.cast(), x.as_ptr(), bias, dst, rows, rows, k, cols);
                            } else {
                                macro_rules! run {
                                    ($tr:literal,$k:literal,$v:ident) => {{
                                        for p in 0..rows / 16 {
                                            tile8::<$tr, $k>(
                                                w.add(p * k),
                                                $v.as_ptr(),
                                                bias,
                                                dst.add(p * 16),
                                                rows,
                                                k,
                                            );
                                        }
                                    }};
                                }
                                if mode == 1 {
                                    run!(true, 0, z);
                                } else {
                                    match k {
                                        24 => run!(false, 24, x),
                                        48 => run!(false, 48, x),
                                        96 => run!(false, 96, x),
                                        128 => run!(false, 128, x),
                                        384 => run!(false, 384, x),
                                        _ => unreachable!(),
                                    }
                                }
                            }
                        }
                    }
                    let ns = start.elapsed().as_nanos() as f64 / reps as f64;
                    if r >= 3 {
                        results[mode].push(ns);
                    }
                    if expected.is_empty() {
                        expected.extend(y.iter().map(|v| v.to_bits()));
                    }
                    assert!(y.iter().all(|v| v.is_finite()));
                    assert!(y.iter().map(|v| v.to_bits()).eq(expected.iter().copied()));
                }
            }
            let [a, b, d] = results.map(|mut t| {
                t.sort_unstable_by(f64::total_cmp);
                t[7]
            });
            println!(
                "input8 k={k} rows={rows} prep={prep} ns={a:.0}/{b:.0}/{d:.0} transposed={:.3} const={:.3}",
                a / b,a/d
            );
        }
    }
}

#[cfg(test)]
#[inline(never)]
unsafe fn prepare8(src: *const Block, dst: *mut DotInput, n: usize) {
    for i in 0..n {
        let b = &*src.add(i);
        let sum = b.values.iter().map(|&v| v as i32).sum::<i32>();
        dst.add(i * 8).write(DotInput {
            values: b.values,
            scale: b.factor(),
            bias: -128 * sum,
        });
    }
}
