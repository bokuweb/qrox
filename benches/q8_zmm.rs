//! Synthetic Q8_0 projections with six independent activations.
#[allow(dead_code)]
#[path = "../src/q8.rs"]
mod q8;
use q8::{packed, Block};
use std::{hint::black_box, time::Instant};

fn main() {
    let mut seed = 11_u32;
    let mut block = || {
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        Block {
            scale: (0x2000u16 + next() as u16).to_le_bytes(),
            values: std::array::from_fn(|_| next() as i8),
        }
    };
    for (width, rows) in [
        (256, 8192),
        (8192, 260),
        (2048, 12288),
        (4096, 2048),
        (2048, 248320),
    ] {
        let n = width / 32;
        let w = (0..n * rows).map(|_| block()).collect::<Vec<_>>();
        let x = (0..n * 6).map(|_| block()).collect::<Vec<_>>();
        let mut expected = vec![[0.; 6]; rows];
        assert!(q8::matvec6(&w, &x, &mut expected));
        let mut y = vec![[0.; 6]; rows];
        let mut times = [(); 3].map(|_| Vec::new());
        for round in 0..10 {
            for step in 0..3 {
                let m = (step + round) % 3;
                y.fill([f32::NAN; 6]);
                let start = Instant::now();
                let w = black_box(&w);
                let x = black_box(&x);
                if m == 0 {
                    assert!(q8::matvec6(w, x, &mut y));
                } else {
                    let p = packed::pack(x).collect::<Vec<_>>();
                    assert!(if m == 1 {
                        packed::apply(w, &p, &mut y)
                    } else {
                        packed::apply512(w, &p, &mut y)
                    });
                }
                let ns = start.elapsed().as_nanos();
                if round > 0 {
                    times[m].push(ns)
                }
                assert!(y
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)));
            }
        }
        let med = times.map(|mut t| {
            t.sort_unstable();
            t[4]
        });
        println!(
            "width={width} rows={rows} raw_ns={} ymm_ns={} zmm_ns={} raw/zmm={:.3} ymm/zmm={:.3}",
            med[0],
            med[1],
            med[2],
            med[0] as f64 / med[2] as f64,
            med[1] as f64 / med[2] as f64
        );
    }
}
