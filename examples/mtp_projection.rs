//! Synthetic single-thread MTP projection. No model or generation timing.
use qrox::q8::{matvec_columns, mtp_projection, Block};
use std::{hint::black_box, time::Instant};

fn main() {
    let mut state = 123u32;
    let mut block = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        Block {
            scale: (0x1800 + (state >> 20) as u16).to_le_bytes(),
            values: std::array::from_fn(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as i8
            }),
        }
    };
    let w: Vec<_> = (0..2048 * 128).map(|_| block()).collect();
    let mut x: Vec<_> = (0..512).map(|_| block()).collect();
    for i in 1..4 {
        x.copy_within(..64, i * 128);
    }
    let mut y = vec![[0.; 4]; 2048];
    assert!(matvec_columns(&w, &x, &mut y));
    let reference = y.clone();
    let mut timings = [Vec::new(), Vec::new()];
    for round in 0..17 {
        for mode in [0, 1, 1, 0, 1, 0, 0, 1] {
            let start = Instant::now();
            let ok = if mode == 0 {
                matvec_columns(&w, &x, black_box(&mut y))
            } else {
                mtp_projection(&w, &x, black_box(&mut y))
            };
            let ns = start.elapsed().as_nanos();
            assert!(ok);
            assert!(reference
                .iter()
                .zip(&y)
                .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)));
            if round > 0 {
                timings[mode].push(ns);
            }
        }
    }
    let [a, b] = timings.map(|mut v| {
        v.sort_unstable();
        (v[31] + v[32]) as f64 / 2000.
    });
    println!("synthetic_mtp_projection rows=2048 threads=1 samples=64 baseline_us={a:.2} shared_us={b:.2} ratio={:.3} bit_exact=true",a/b);
}
