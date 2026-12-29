//! Compile separately against the pinned CPU library. See profiles/nano.md.
use qrox::{mxfp4::matvec, q8::Block};
use std::{hint::black_box, time::Instant};
#[link(name = "ggml-cpu")]
unsafe extern "C" {
    fn ggml_cpu_init();
    fn ggml_vec_dot_mxfp4_q8_0(
        n: i32,
        s: *mut f32,
        bs: usize,
        x: *const u8,
        bx: usize,
        y: *const Block,
        by: usize,
        nrc: i32,
    );
}
fn main() {
    unsafe { ggml_cpu_init() };
    for (part, width, rows) in [("up", 768, 4096), ("down", 4096, 768)] {
        let raw = std::fs::read(format!("build/nano.{part}")).unwrap();
        let stride = width / 32 * 17;
        assert_eq!(raw.len(), rows * stride);
        let x: Vec<_> = (0..width / 32)
            .map(|i| Block {
                scale: (0x2000u16 + i as u16).to_le_bytes(),
                values: std::array::from_fn(|j| ((i * 31 + j * 177) % 256) as i8),
            })
            .collect();
        for tile in [rows, 16] {
            let mut outputs = [vec![0f32; rows], vec![0f32; rows]];
            let mut times = [vec![], vec![]];
            let mut ratios = vec![];
            for round in 0..33 {
                for k in [round % 2, 1 - round % 2] {
                    let start = Instant::now();
                    if k == 0 {
                        for (row, v) in raw.chunks_exact(stride).zip(&mut outputs[k]) {
                            // SAFETY: one row of width/32 blocks on each side, one writable output.
                            unsafe {
                                ggml_vec_dot_mxfp4_q8_0(
                                    width as i32,
                                    v,
                                    0,
                                    row.as_ptr(),
                                    0,
                                    x.as_ptr(),
                                    0,
                                    1,
                                )
                            }
                        }
                    } else {
                        if tile == rows {
                            matvec(&raw, &x, &mut outputs[k]);
                        } else {
                            for (w, dst) in raw
                                .chunks_exact(tile * stride)
                                .zip(outputs[k].chunks_exact_mut(tile))
                            {
                                // SAFETY: complete contiguous tiles, valid Q8 blocks and disjoint output.
                                unsafe {
                                    qrox::mxfp4::qrox_rust_mxfp4(
                                        w.as_ptr(),
                                        x.as_ptr(),
                                        dst.as_mut_ptr(),
                                        tile,
                                        width / 32,
                                    )
                                }
                            }
                        }
                    }
                    black_box(&outputs[k]);
                    if round >= 2 {
                        times[k].push(start.elapsed().as_nanos())
                    }
                }
                if round >= 2 {
                    ratios
                        .push(*times[0].last().unwrap() as f64 / *times[1].last().unwrap() as f64);
                }
            }
            for t in &mut times {
                t.sort_unstable()
            }
            ratios.sort_by(f64::total_cmp);
            let mut max_err = 0f32;
            for (&a, &b) in outputs[0].iter().zip(&outputs[1]) {
                let err = (a - b).abs();
                assert!(err <= 1e-4 * (1. + a.abs()), "{a} vs {b}");
                max_err = max_err.max(err);
            }
            println!(
            "{part} rows={rows} tile={tile} ggml_ns={} rust_ns={} paired_speedup={:.3} max_abs_err={max_err}",
            times[0][15], times[1][15], ratios[15]
        );
        }
    }
}
