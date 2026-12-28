// Run with bash benches/q6_group.sh. One CPU, warm expert rows.
#[path = "../src/q45.rs"]
mod q45;
#[path = "../src/q6.rs"]
mod q6;
#[path = "../src/q8.rs"]
mod q8;
use std::{hint::black_box, time::Instant};
fn run<const K: usize, const R: usize>(file: Option<&str>) {
    let mut seed = 17u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut w = vec![0; 210 * K * R];
    if let Some(path) = file {
        let data = std::fs::read(path).unwrap();
        w.copy_from_slice(&data[..210 * K * R]);
    } else {
        w.fill_with(&mut byte);
        for b in w.chunks_exact_mut(210) {
            b[209] = 0x20;
        }
    }
    let x: [[q6::Input; K]; 2] = std::array::from_fn(|_| {
        std::array::from_fn(|_| q6::Input::new(0.002, std::array::from_fn(|_| byte() as i8)))
    });
    let before = x.map(|r| r.map(|a| old::Input::new(a.d, a.q)));
    let mut reference = [[0.; R]; 2];
    for i in 0..2 {
        assert!(q6::matvec::<true>(&w, &x[i], &mut reference[i]));
    }
    let mut times = [const { Vec::new() }; 4];
    for rep in 0..36 {
        for j in 0..4 {
            let id = if rep % 2 == 0 { j } else { 3 - j };
            let mut out = [[0.; R]; 2];
            let start = Instant::now();
            let ok = match id {
                0 => old::matvec::<false>(black_box(&w), black_box(&before[0]), &mut out[0]),
                1 => q6::matvec::<false>(black_box(&w), black_box(&x[0]), &mut out[0]),
                2 => old::matvec_pair(black_box(&w), black_box(&before), &mut out),
                _ => q6::matvec_pair(black_box(&w), black_box(&x), &mut out),
            };
            black_box(&out);
            let ns = start.elapsed().as_nanos();
            assert!(ok);
            for i in 0..=id / 2 {
                assert_eq!(out[i].map(f32::to_bits), reference[i].map(f32::to_bits));
            }
            if rep >= 4 {
                times[id].push(ns);
            }
        }
    }
    let ns = times.map(|mut v| {
        v.sort_unstable();
        (v[15] + v[16]) / 2
    });
    println!(
        "q6 rows={R} cols={} file={file:?} ns={ns:?} single={:.3} pair={:.3}",
        K * 256,
        ns[0] as f64 / ns[1] as f64,
        ns[2] as f64 / ns[3] as f64
    );
    let triple = [
        x[0],
        x[1],
        std::array::from_fn(|_| q6::Input::new(0.002, std::array::from_fn(|_| byte() as i8))),
    ];
    let mut expected = [[0.; R]; 3];
    for i in 0..3 {
        assert!(q6::matvec::<true>(&w, &triple[i], &mut expected[i]));
    }
    let mut t = [const { Vec::new() }; 2];
    for rep in 0..36 {
        for j in 0..2 {
            let id = (rep + j) % 2;
            let mut out = [[0.; R]; 3];
            let start = Instant::now();
            if id == 0 {
                assert!(q6::matvec_pair(
                    black_box(&w),
                    black_box(&x),
                    out.first_chunk_mut().unwrap()
                ));
                assert!(q6::matvec::<false>(
                    black_box(&w),
                    black_box(&triple[2]),
                    &mut out[2]
                ));
            } else {
                assert!(q6::matvec_group(
                    black_box(&w),
                    black_box(&triple),
                    &mut out
                ));
            }
            black_box(&out);
            let elapsed = start.elapsed().as_nanos();
            for i in 0..3 {
                assert_eq!(out[i].map(f32::to_bits), expected[i].map(f32::to_bits));
            }
            if rep >= 4 {
                t[id].push(elapsed);
            }
        }
    }
    let t = t.map(|mut v| {
        v.sort_unstable();
        (v[15] + v[16]) / 2
    });
    println!(
        "q6 rows={R} pair+single={} triple={} speedup={:.3}",
        t[0],
        t[1],
        t[0] as f64 / t[1] as f64
    );
}
fn main() {
    run::<8, 512>(None);
    run::<2, 2048>(None);
    if let Some(path) = std::env::args().nth(1) {
        run::<2, 2048>(Some(&path));
    }
}
