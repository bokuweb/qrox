//! Compile directly with rustc and link to the pinned baseline ggml-cpu.
#[path = "../src/q8.rs"]
mod q8;
use q8::Block;
use std::{hint::black_box, time::Instant};

extern "C" {
    fn ggml_cpu_init();
    fn ggml_vec_dot_q8_0_q8_0(
        n: i32,
        out: *mut f32,
        bs: usize,
        w: *const Block,
        bx: usize,
        x: *const Block,
        by: usize,
        nrc: i32,
    );
}

fn main() {
    // x86 ggml can use a runtime FP16 conversion table.
    unsafe { ggml_cpu_init() };
    for (width, rows) in [
        (2048, 12288),
        (8192, 260),
        (4096, 2048),
        (256, 8192),
        (512, 2048),
    ] {
        let mut rng = 113u32;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng >> 16
        };
        let nb = width / 32;
        let mut make = || Block {
            scale: (0x1400u16 + (next() % 2048) as u16).to_le_bytes(),
            values: std::array::from_fn(|_| ((next() % 255) as i16 - 127) as i8),
        };
        let w: Vec<_> = (0..nb * rows).map(|_| make()).collect();
        let x: Vec<_> = (0..nb).map(|_| make()).collect();
        let mut a = vec![0f32; rows];
        let mut b = a.clone();
        let mut times = [vec![], vec![]];
        for run in 0..14 {
            for i in [run % 2, 1 - run % 2] {
                let start = Instant::now();
                if i == 0 {
                    for (dst, row) in a.iter_mut().zip(w.chunks_exact(nb)) {
                        unsafe {
                            ggml_vec_dot_q8_0_q8_0(
                                width as i32,
                                dst,
                                0,
                                row.as_ptr(),
                                0,
                                x.as_ptr(),
                                0,
                                1,
                            );
                        }
                    }
                    black_box(&a);
                } else {
                    assert!(q8::matvec(black_box(&w), black_box(&x), &mut b));
                    black_box(&b);
                }
                if run >= 2 {
                    times[i].push(start.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
        let mut peak = 0f32;
        for (&lhs, &rhs) in a.iter().zip(&b) {
            let error = (lhs - rhs).abs();
            assert!(error <= 0.0002 + 0.00001 * lhs.abs(), "{lhs} vs {rhs}");
            peak = peak.max(error);
        }
        let [base, rust] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            (t[5] + t[6]) / 2.
        });
        println!(
            "{width}x{rows} ggml_us={base:.2} rust_us={rust:.2} speedup={:.3} max_abs={peak:.8}",
            base / rust
        );
        let xs: Vec<_> = (0..6 * nb).map(|_| make()).collect();
        let mut columns = vec![0.; 6 * rows];
        let mut batched = vec![[0.; 6]; rows];
        let mut times = [vec![], vec![]];
        for run in 0..17 {
            for i in [run % 2, 1 - run % 2] {
                let start = Instant::now();
                if i == 0 {
                    for (col, dst) in xs.chunks_exact(nb).zip(columns.chunks_exact_mut(rows)) {
                        assert!(q8::matvec(black_box(&w), black_box(col), dst));
                    }
                    black_box(&columns);
                } else {
                    assert!(q8::matvec6(black_box(&w), black_box(&xs), &mut batched));
                    black_box(&batched);
                }
                if run >= 2 {
                    times[i].push(start.elapsed().as_secs_f64() * 1e6)
                }
            }
        }
        for (r, values) in batched.iter().enumerate() {
            for j in 0..6 {
                assert_eq!(values[j], columns[j * rows + r]);
            }
        }
        let [single, six] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[7]
        });
        println!(
            "batch6 {width}x{rows} separate_us={single:.2} shared_us={six:.2} speedup={:.3}",
            single / six
        );
    }
}
