//! Compare per-token Rust tiling with a shared-weight tile.
use qrox::{
    mxfp4::{qrox_mxfp4_batch, qrox_rust_mxfp4},
    q8::Block,
};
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

    for (part, k) in [("up", 24), ("down", 128)] {
        let raw = std::fs::read(format!("build/nano.{part}")).unwrap();
        assert_eq!(raw.len(), 1671168);
        let x: Vec<_> = (0..8 * k)
            .map(|i| Block {
                scale: (0x2000u16 + (i % 147) as u16).to_le_bytes(),
                values: std::array::from_fn(|j| (i * 31 + j * 177) as i8),
            })
            .collect();
        let inputs: [_; 8] = std::array::from_fn(|i| x[i * k..].as_ptr());
        for cols in [2, 3, 4, 8] {
            let mut y = [
                vec![0f32; raw.len() / (k * 17) * cols],
                vec![0f32; raw.len() / (k * 17) * cols],
                vec![0f32; raw.len() / (k * 17) * cols],
            ];
            let mut times = [vec![], vec![], vec![]];
            let mut ggml_ratios = vec![];
            let mut ratios = vec![];
            // Rotate all three paths to balance cache and scheduling effects.
            for r in 0..36 {
                for j in [r % 3, (r + 1) % 3, (r + 2) % 3] {
                    let t = Instant::now();
                    for (w, dst) in raw
                        .chunks_exact(16 * k * 17)
                        .zip(y[j].chunks_exact_mut(16 * cols))
                    {
                        // SAFETY: complete 16-row tiles and cols disjoint output segments.
                        unsafe {
                            if j == 2 {
                                for c in 0..cols {
                                    for (row, v) in
                                        w.chunks_exact(k * 17).zip(&mut dst[c * 16..(c + 1) * 16])
                                    {
                                        ggml_vec_dot_mxfp4_q8_0(
                                            (k * 32) as i32,
                                            v,
                                            0,
                                            row.as_ptr(),
                                            0,
                                            inputs[c],
                                            0,
                                            1,
                                        );
                                    }
                                }
                            } else if j == 0 && cols == 8 {
                                for c in [0, 4] {
                                    qrox_mxfp4_batch(
                                        w.as_ptr(),
                                        inputs.as_ptr().add(c),
                                        dst.as_mut_ptr().add(16 * c),
                                        16,
                                        k,
                                        4,
                                    );
                                }
                            } else if j == 0 {
                                for c in 0..cols {
                                    qrox_rust_mxfp4(
                                        w.as_ptr(),
                                        inputs[c],
                                        dst.as_mut_ptr().add(16 * c),
                                        16,
                                        k,
                                    );
                                }
                            } else {
                                qrox_mxfp4_batch(
                                    w.as_ptr(),
                                    inputs.as_ptr(),
                                    dst.as_mut_ptr(),
                                    16,
                                    k,
                                    cols,
                                );
                            }
                        }
                    }
                    black_box(&y[j]);
                    if r >= 3 {
                        times[j].push(t.elapsed().as_nanos());
                    }
                }
                if r >= 3 {
                    ggml_ratios.push(times[2][r - 3] as f64 / times[1][r - 3] as f64);
                    ratios.push(times[0][r - 3] as f64 / times[1][r - 3] as f64);
                }
            }
            assert!(y[0]
                .iter()
                .zip(&y[1])
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            let mut max_err = 0f32;
            for (&a, &b) in y[2].iter().zip(&y[1]) {
                let err = (a - b).abs();
                assert!(err <= 1e-4 * (1. + a.abs()), "{a} vs {b}");
                max_err = max_err.max(err);
            }
            ggml_ratios.sort_by(f64::total_cmp);
            ratios.sort_by(f64::total_cmp);
            for v in &mut times {
                v.sort_unstable();
            }
            let baseline = if cols == 8 { "two_quads" } else { "single" };
            println!(
                "{part} cols={cols} {baseline}_ns={} shared_ns={} ratio={:.3} ggml_ns={} ggml_speedup={:.3} max_abs_err={max_err}",
                times[0][16], times[1][16], ratios[16], times[2][16],ggml_ratios[16]
            );
        }
    }
}
