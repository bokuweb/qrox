//! A VNNI load covers two rows or four half-rows, according to the
//! layout chosen when the model is loaded.
//! Keep the original eight partial sums per row and the reduction order.
use super::*;

const K: usize = 96;
const ROWS: usize = 16;
const LEN: usize = K * ROWS;

#[repr(C, align(32))]
#[derive(Clone)]
pub(in crate::q8) struct Panel<const B: usize = K> {
    bytes: [[[u8; 64]; 8]; B],
    scales: [[u16; ROWS]; B],
}
const _: () = assert!(core::mem::size_of::<Panel>() == LEN * 34);

pub(in crate::q8) fn pack<const B: usize>(w: &[Block], panels: &mut [Panel<B>], lanes: bool) {
    for (src, dst) in w.chunks_exact(B * ROWS).zip(panels) {
        for (r, row) in src.chunks_exact(B).enumerate() {
            for (k, b) in row.iter().enumerate() {
                let values = b.values.map(|v| v as u8 ^ 128);
                if lanes {
                    // Vector i holds rows i, i+4, i+8, i+12. The second
                    // group of four vectors holds the upper halves.
                    for h in 0..2 {
                        let row = &mut dst.bytes[k][4 * h + r % 4];
                        row.as_chunks_mut::<16>().0[r / 4] = values.as_chunks::<16>().0[h];
                    }
                } else {
                    dst.bytes[k][r / 2].as_chunks_mut::<32>().0[r % 2] = values;
                }
                dst.scales[k][r] = u16::from_le_bytes(b.scale);
            }
        }
    }
}

pub(in crate::q8) fn project<const B: usize>(
    panels: &[Panel<B>],
    x: &[Block; B],
    out: &mut [f32],
    lanes: bool,
) {
    project_batch(panels, [x], [out], lanes);
}

pub(in crate::q8) fn project_batch<const C: usize, const B: usize>(
    panels: &[Panel<B>],
    x: [&[Block; B]; C],
    out: [&mut [f32]; C],
    lanes: bool,
) {
    if lanes {
        return half_rows(panels, x, out);
    }
    row_pairs(panels, x, out);
}

// Each 128-bit lane uses the same immediate shuffle to pick its own
// row scale. Reuse the four shuffles across both halves of each row.
fn half_rows<const C: usize, const B: usize>(
    panels: &[Panel<B>],
    x: [&[Block; B]; C],
    out: [&mut [f32]; C],
) {
    let mut chunks = out.map(|y| y.chunks_exact_mut(ROWS));
    for p in panels {
        unsafe {
            let mut sums = [[_mm512_setzero_ps(); 8]; C];
            for k in 0..B {
                let factors = _mm512_cvtph_ps(_mm256_load_si256(p.scales[k].as_ptr().cast()));
                let scales = x.map(|col| _mm512_mul_ps(_mm512_set1_ps(col[k].factor()), factors));
                for h in 0..2 {
                    let inputs = x.map(|col| {
                        let ptr = col[k].values.as_ptr().add(16 * h);
                        let v = _mm512_broadcast_i32x4(_mm_loadu_si128(ptr.cast()));
                        let bias = _mm512_sub_epi32(
                            _mm512_setzero_si512(),
                            _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(-128), v),
                        );
                        (v, bias)
                    });
                    for i in 0..4 {
                        let index = 4 * h + i;
                        let w = _mm512_loadu_si512(p.bytes[k].as_ptr().add(index).cast());
                        for c in 0..C {
                            let (v, bias) = inputs[c];
                            let scale = match i {
                                0 => _mm512_permute_ps::<0x00>(scales[c]),
                                1 => _mm512_permute_ps::<0x55>(scales[c]),
                                2 => _mm512_permute_ps::<0xaa>(scales[c]),
                                _ => _mm512_permute_ps::<0xff>(scales[c]),
                            };
                            let dot = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, w, v));
                            sums[c][index] = _mm512_fmadd_ps(dot, scale, sums[c][index]);
                        }
                    }
                }
            }
            for (acc, y) in sums.into_iter().zip(chunks.iter_mut()) {
                let Some(dst) = y.next() else { return };
                let half = |i: usize| _mm512_add_ps(acc[i], acc[i + 4]);
                let pair = |a, b| {
                    _mm512_add_ps(
                        _mm512_shuffle_ps::<0x44>(a, b),
                        _mm512_shuffle_ps::<0xee>(a, b),
                    )
                };
                let lo = pair(half(0), half(1));
                let hi = pair(half(2), half(3));
                let sums = _mm512_add_ps(
                    _mm512_shuffle_ps::<0x88>(lo, hi),
                    _mm512_shuffle_ps::<0xdd>(lo, hi),
                );
                _mm512_storeu_ps(dst.as_mut_ptr(), sums);
            }
        }
    }
}

fn row_pairs<const C: usize, const B: usize>(
    panels: &[Panel<B>],
    x: [&[Block; B]; C],
    out: [&mut [f32]; C],
) {
    let mut chunks = out.map(|y| y.chunks_exact_mut(ROWS));
    for p in panels {
        unsafe {
            let mut sums = [[_mm512_setzero_ps(); 8]; C];
            for k in 0..B {
                let factors = _mm512_cvtph_ps(_mm256_load_si256(p.scales[k].as_ptr().cast()));
                let inputs = x.map(|col| {
                    let b = &col[k];
                    let v = _mm256_loadu_si256(b.values.as_ptr().cast());
                    (
                        _mm512_broadcast_i64x4(v),
                        _mm512_broadcast_i64x4(b.bias(v)),
                        _mm512_mul_ps(_mm512_set1_ps(b.factor()), factors),
                    )
                });
                for i in 0..8 {
                    let weights = _mm512_loadu_si512(p.bytes[k].as_ptr().add(i).cast());
                    let indices = _mm512_mask_set1_epi32(
                        _mm512_set1_epi32(2 * i as i32),
                        0xff00,
                        2 * i as i32 + 1,
                    );
                    for c in 0..C {
                        let (input, bias, scales) = inputs[c];
                        let scale = _mm512_permutexvar_ps(indices, scales);
                        let dot = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, weights, input));
                        sums[c][i] = _mm512_fmadd_ps(dot, scale, sums[c][i]);
                    }
                }
            }
            for (acc, y) in sums.into_iter().zip(chunks.iter_mut()) {
                let Some(dst) = y.next() else { return };
                // Combine the two 128-bit halves of each row, then lanes
                // (0,2) and (1,3), then adjacent lanes as in the scalar tail.
                let halves = |a, b| {
                    _mm512_add_ps(
                        _mm512_shuffle_f32x4::<0x88>(a, b),
                        _mm512_shuffle_f32x4::<0xdd>(a, b),
                    )
                };
                let pairs = |a, b| {
                    _mm512_add_ps(
                        _mm512_shuffle_ps::<0x44>(a, b),
                        _mm512_shuffle_ps::<0xee>(a, b),
                    )
                };
                let lo = pairs(halves(acc[0], acc[1]), halves(acc[2], acc[3]));
                let hi = pairs(halves(acc[4], acc[5]), halves(acc[6], acc[7]));
                let sums = _mm512_add_ps(
                    _mm512_shuffle_ps::<0x88>(lo, hi),
                    _mm512_shuffle_ps::<0xdd>(lo, hi),
                );
                let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                _mm512_storeu_ps(dst.as_mut_ptr(), _mm512_permutexvar_ps(order, sums));
            }
        }
    }
}

#[test]
#[ignore = "stream 8 x 8192 vocabulary rows"]
fn profile_head16() {
    extern crate std;
    use std::{hint::black_box, println, time::Instant, vec, vec::Vec};
    const N: usize = 8192;
    const TOTAL: usize = N * 8;
    let block = |i: usize| Block {
        scale: (0x2000u16 + (i % 4096) as u16).to_le_bytes(),
        values: core::array::from_fn(|j| (i * 37 + j * 13 + i * j) as i8),
    };
    let w: Vec<_> = (0..TOTAL * K).map(block).collect();
    let x = core::array::from_fn(|i| block(i * 137));
    let mut panels = vec![
        Panel {
            bytes: [[[0; 64]; 8]; K],
            scales: [[0; ROWS]; K]
        };
        TOTAL / ROWS
    ];
    let start = Instant::now();
    assert!(unsafe {
        qrox_head16_pack_layout(w.as_ptr(), panels.as_mut_ptr().cast(), TOTAL, K, false)
    });
    println!("head16 pack_ms={:.3}", start.elapsed().as_secs_f64() * 1e3);
    let mut times = [[0.; 9]; 3];
    let mut ys = [vec![0.; TOTAL], vec![1.; TOTAL], vec![2.; TOTAL]];
    for r in 0..12 {
        for m in [r % 3, (r + 1) % 3, (r + 2) % 3] {
            let start = Instant::now();
            for (i, y) in ys[m].chunks_exact_mut(N).enumerate() {
                let tile = &w[i * N * K..(i + 1) * N * K];
                match m {
                    0 => one(tile, &x, y),
                    1 => {
                        assert!(matvec_rows::<1>(tile, &x, y));
                    }
                    _ => project(&panels[i * N / ROWS..(i + 1) * N / ROWS], &x, y, false),
                }
            }
            let ms = start.elapsed().as_secs_f64() * 1e3;
            black_box(&ys[m]);
            if r >= 3 {
                times[m][r - 3] = ms;
            }
        }
        for y in &ys[1..] {
            assert!(ys[0]
                .iter()
                .zip(y)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
    }
    let [base, r1, packed] = times.map(|mut v| {
        v.sort_unstable_by(f64::total_cmp);
        v[4]
    });
    println!(
        "head16 base_ms={base:.3} r1_ms={r1:.3} packed_ms={packed:.3} gain={:.3}",
        base / packed
    );
}

#[test]
fn head16_unaligned_cache_line() {
    extern crate std;
    use std::vec::Vec;
    #[repr(C, align(64))]
    struct Storage([u8; 32], [u8; 2 * LEN * 34], [u8; 32]);
    let mut storage = Storage([13; 32], [0; 2 * LEN * 34], [17; 32]);
    let dst = storage.1.as_mut_ptr();
    let block = |i: usize| Block {
        values: core::array::from_fn(|j| (i * 17 + j * 53) as i8),
        scale: [0x8001_u16, 0xa334, 0x2401, 0x100][i % 4].to_le_bytes(),
    };
    let w: Vec<_> = (0..2 * LEN).map(block).collect();
    let x: [Block; K] = core::array::from_fn(block);
    for lanes in [false, true] {
        let mut y = [42.; 34];
        let mut expected = [0.; 32];
        one(&w, &x, &mut expected);
        unsafe {
            assert!(qrox_head16_available());
            assert!(!qrox_head16_pack_layout(w.as_ptr(), dst, 16, 95, lanes));
            assert!(!qrox_head16_pack_layout(
                w.as_ptr(),
                dst.add(1),
                16,
                K,
                lanes
            ));
            assert!(!qrox_head16_pack_layout(w.as_ptr(), dst, 31, K, lanes));
            assert!(qrox_head16_pack_layout(w.as_ptr(), dst, 32, K, lanes));
            assert!(!qrox_head16_mv_layout(
                dst,
                x.as_ptr(),
                y.as_mut_ptr(),
                17,
                K,
                lanes
            ));
            assert!(qrox_head16_mv_layout(
                dst,
                x.as_ptr(),
                y.as_mut_ptr().add(1),
                32,
                K,
                lanes
            ));
        }
        assert_eq!((y[0], y[33]), (42., 42.));
        assert!(y[1..33]
            .iter()
            .map(|v| v.to_bits())
            .eq(expected.map(f32::to_bits)));
        let inputs = [x, core::array::from_fn(|i| block(i * 31 + 57))];
        let mut pair = [42.; 66];
        assert!(unsafe {
            qrox_head16_pair_layout(
                dst,
                inputs.as_ptr().cast(),
                pair.as_mut_ptr(),
                32,
                33,
                K,
                lanes,
            )
        });
        for (col, result) in inputs.iter().zip(pair.chunks_exact(33)) {
            one(&w, col, &mut expected);
            assert_eq!(result[32], 42.);
            assert!(result[..32]
                .iter()
                .map(|v| v.to_bits())
                .eq(expected.map(f32::to_bits)));
        }
        assert_eq!(storage.0, [13; 32]);
        assert_eq!(storage.2, [17; 32]);
    }
}
