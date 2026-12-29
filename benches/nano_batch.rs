//! Compare per-token Rust tiling with a shared-weight tile.
use qrox::{
    mxfp4::{qrox_mxfp4_batch, qrox_rust_mxfp4},
    q8::Block,
};
use std::{hint::black_box, time::Instant};
fn main() {
    for (part, k) in [("up", 24), ("down", 128)] {
        let raw = std::fs::read(format!("build/nano.{part}")).unwrap();
        assert_eq!(raw.len(), 1671168);
        let x: Vec<_> = (0..4 * k)
            .map(|i| Block {
                scale: (0x2000u16 + (i % 147) as u16).to_le_bytes(),
                values: std::array::from_fn(|j| (i * 31 + j * 177) as i8),
            })
            .collect();
        let inputs: [_; 4] = std::array::from_fn(|i| x[i * k..].as_ptr());
        for cols in 2..=4 {
            let mut y = [
                vec![0f32; raw.len() / (k * 17) * cols],
                vec![0f32; raw.len() / (k * 17) * cols],
            ];
            let mut times = [vec![], vec![]];
            let mut ratios = vec![];
            for r in 0..33 {
                for j in [r % 2, 1 - r % 2] {
                    let t = Instant::now();
                    for (w, dst) in raw
                        .chunks_exact(16 * k * 17)
                        .zip(y[j].chunks_exact_mut(16 * cols))
                    {
                        // SAFETY: complete 16-row tiles and cols disjoint output segments.
                        unsafe {
                            if j == 0 {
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
                    if r >= 2 {
                        times[j].push(t.elapsed().as_nanos());
                    }
                }
                if r >= 2 {
                    ratios.push(times[0][r - 2] as f64 / times[1][r - 2] as f64);
                }
            }
            assert!(y[0]
                .iter()
                .zip(&y[1])
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            ratios.sort_by(f64::total_cmp);
            for v in &mut times {
                v.sort_unstable();
            }
            println!(
                "{part} cols={cols} single_ns={} shared_ns={} ratio={:.3}",
                times[0][15], times[1][15], ratios[15]
            );
        }
    }
}
