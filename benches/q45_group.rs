//! Standalone single-core warm matrix comparison, built with rustc -O -C target-cpu=native.
#![allow(dead_code)]
#[path = "../src/q45.rs"]
mod q45;
#[path = "../src/q6.rs"]
mod q6;
#[path = "../src/q8.rs"]
mod q8;
use q6::Input;
use std::{hint::black_box, time::Instant};
fn bench<const B: usize, const K: usize, const R: usize, const C: usize>() {
    let shared = C >= 2 && (C == 2 || C >= 5 || std::env::var_os("QROX_BENCH_WIDE").is_none());
    let kernel = if shared {
        "shared"
    } else if C == 1 {
        "fixed"
    } else {
        "wide"
    };
    let mut seed = 7u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut w = vec![0; B * K * R];
    w.fill_with(&mut byte);
    for b in w.chunks_exact_mut(B) {
        b[1] = 0x22;
        b[3] = 0x23;
    }
    let x: [[Input; K]; C] = std::array::from_fn(|_| {
        std::array::from_fn(|_| Input::new(0.002, std::array::from_fn(|_| byte() as i8)))
    });
    let mut expected = [[0.; R]; C];
    for i in 0..C {
        assert!(q45::matvec::<B>(&w, &x[i], &mut expected[i]));
    }
    let mut samples = [const { Vec::new() }; 2];
    for rep in 0..36 {
        for j in 0..2 {
            let id = (rep + j) % 2;
            let mut out = [[0.; R]; C];
            let start = Instant::now();
            if id == 0 {
                for (q, dst) in x.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<2>().0) {
                    assert!(q45::matvec_pair::<B, K, R>(
                        black_box(&w),
                        black_box(q),
                        dst
                    ));
                }
                if C % 2 == 1 {
                    assert!(q45::matvec::<B>(
                        black_box(&w),
                        black_box(&x[C - 1]),
                        &mut out[C - 1]
                    ));
                }
            } else if shared {
                assert!(q45::matvec_shared::<B, K, R, C>(
                    black_box(&w),
                    black_box(&x),
                    &mut out
                ));
            } else if C == 1 {
                assert!(q45::matvec_fixed::<B, K>(
                    black_box(&w),
                    black_box(&x[0]),
                    &mut out[0]
                ));
            } else {
                assert!(q45::matvec_group::<B, K, R, C>(
                    black_box(&w),
                    black_box(&x),
                    &mut out
                ));
            }
            black_box(&out);
            let t = start.elapsed().as_nanos();
            for i in 0..C {
                assert_eq!(out[i].map(f32::to_bits), expected[i].map(f32::to_bits));
            }
            if rep >= 4 {
                samples[id].push(t);
            }
        }
    }
    let times = samples.map(|mut v| {
        v.sort_unstable();
        (v[15] + v[16]) / 2
    });
    println!(
        "q45 bytes={B} rows={R} inputs={C} baseline_ns={} candidate_ns={} speedup={:.3} kernel={kernel}",
        times[0],
        times[1],
        times[0] as f64 / times[1] as f64
    );
}
fn main() {
    for_width::<144>();
    for_width::<176>();
}
fn for_width<const B: usize>() {
    bench::<B, 8, 512, 2>();
    bench::<B, 2, 2048, 2>();
    bench::<B, 8, 512, 5>();
    bench::<B, 2, 2048, 5>();
    bench::<B, 8, 512, 6>();
    bench::<B, 2, 2048, 6>();
    bench::<B, 8, 512, 1>();
    bench::<B, 2, 2048, 1>();
    bench::<B, 8, 512, 3>();
    bench::<B, 8, 512, 4>();
    bench::<B, 2, 2048, 3>();
    bench::<B, 2, 2048, 4>();
}
