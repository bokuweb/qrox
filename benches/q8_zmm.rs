//! Synthetic Q8_0 projections with one or six independent activations.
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
        let mut single = vec![0.; rows];
        let mut reference = vec![0.; rows];
        assert!(q8::matvec(&w, &x[..n], &mut reference));
        let kernels = [
            q8::matvec_rows::<2>,
            q8::matvec_rows::<4>,
            q8::matvec_rows::<8>,
            q8::matvec_rows::<12>,
            q8::matvec_rows::<16>,
        ];
        let packed_kernels = [
            q8::single_rows::<2>,
            q8::single_rows::<4>,
            q8::single_rows::<8>,
            q8::single_rows::<12>,
            q8::single_rows::<16>,
        ];
        let mut samples = [(); 10].map(|_| Vec::new());
        for round in 0..11 {
            for step in 0..10 {
                let m = (step + round) % 10;
                single.fill(f32::NAN);
                let start = Instant::now();
                if m < 5 {
                    assert!(kernels[m](black_box(&w), black_box(&x[..n]), &mut single));
                } else {
                    let input: Vec<_> = black_box(&x[..n]).iter().map(q8::Single::pack).collect();
                    assert!(packed_kernels[m - 5](black_box(&w), &input, &mut single));
                }
                let ns = start.elapsed().as_nanos();
                if round > 0 {
                    samples[m].push(ns);
                }
                assert!(single
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        let med = samples.map(|mut t| {
            t.sort_unstable();
            (t[4] + t[5]) / 2
        });
        println!(
            "single width={width} rows={rows} ns_2_4_8_12_16={:?} packed_ns={:?}",
            &med[..5],
            &med[5..]
        );
        let mut expected = vec![[0.; 6]; rows];
        assert!(q8::matvec6(&w, &x, &mut expected));
        let mut y = vec![[0.; 6]; rows];
        let mut times = [(); 9].map(|_| Vec::new());
        for round in 0..11 {
            for step in 0..9 {
                let m = (step + round) % 9;
                y.fill([f32::NAN; 6]);
                let start = Instant::now();
                let w = black_box(&w);
                let x = black_box(&x);
                if m == 0 {
                    assert!(q8::matvec6(w, x, &mut y));
                } else if m == 8 {
                    assert!(packed::apply_expanded(
                        w,
                        &packed::expand(x).collect::<Vec<_>>(),
                        &mut y
                    ));
                } else {
                    let p = packed::pack(x).collect::<Vec<_>>();
                    assert!(match m {
                        1 => packed::apply(w, &p, &mut y),
                        2 => packed::apply512(w, &p, &mut y),
                        3 => packed::apply_rows::<2>(w, &p, &mut y),
                        4 => packed::apply_rows::<3>(w, &p, &mut y),
                        5 => packed::apply512_rows::<2>(w, &p, &mut y),
                        6 => packed::apply512_rows::<3>(w, &p, &mut y),
                        _ => packed::apply512_rows::<4>(w, &p, &mut y),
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
            (t[4] + t[5]) / 2
        });
        println!(
            "width={width} rows={rows} raw_ns={} ymm_ns={} zmm_ns={} two_ns={} three_ns={} zmm234_ns={:?} expanded_ns={}",
            med[0], med[1], med[2], med[3], med[4], &med[5..8], med[8]
        );
    }
}
