//! Compile directly with rustc and link to the pinned baseline ggml-cpu.
#[path = "../src/q6.rs"]
mod q6;
#[path = "../src/q8.rs"]
mod q8;
use q6::Input;
use std::{hint::black_box, time::Instant};

extern "C" {
    fn ggml_cpu_init();
    fn ggml_vec_dot_q6_K_q8_K(
        n: i32,
        out: *mut f32,
        bs: usize,
        w: *const u8,
        bx: usize,
        x: *const Input,
        by: usize,
        nrc: i32,
    );
}

fn main() {
    // x86 ggml can use a runtime FP16 conversion table.
    unsafe { ggml_cpu_init() };
    for (width, rows) in [(512, 2048), (2048, 512), (512, 16384), (2048, 4096)] {
        let mut rng = 113u32;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng >> 16
        };
        let nb = width / 256;
        let mut w: Vec<u8> = (0..nb * rows * 210).map(|_| next() as u8).collect();
        for b in w.chunks_exact_mut(210) {
            b[208..].copy_from_slice(&(0x0800 + (next() % 1024) as u16).to_le_bytes());
        }
        let x: Vec<_> = (0..nb)
            .map(|_| Input::new(0.002, std::array::from_fn(|_| next() as i8)))
            .collect();
        let mut a = vec![0f32; rows];
        let mut b = a.clone();
        let mut times = [vec![], vec![]];
        for run in 0..14 {
            for i in [run % 2, 1 - run % 2] {
                let start = Instant::now();
                if i == 0 {
                    for (dst, row) in a.iter_mut().zip(w.chunks_exact(nb * 210)) {
                        unsafe {
                            ggml_vec_dot_q6_K_q8_K(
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
                    assert!(q6::matvec::<false>(black_box(&w), black_box(&x), &mut b));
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
    }
}
