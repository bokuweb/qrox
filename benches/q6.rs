//! Compile directly with rustc and link to the pinned baseline ggml-cpu.
#[path = "../src/iq4.rs"]
mod iq4;
#[path = "../src/q45.rs"]
mod q45;
#[path = "../src/q6.rs"]
mod q6;
#[path = "../src/q8.rs"]
mod q8;
use q6::Input;
use std::{hint::black_box, time::Instant};

extern "C" {
    fn ggml_cpu_init();
    fn ggml_vec_dot_iq4_xs_q8_K(
        n: i32,
        out: *mut f32,
        bs: usize,
        w: *const u8,
        bx: usize,
        x: *const Input,
        by: usize,
        nrc: i32,
    );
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
    fn ggml_vec_dot_q4_K_q8_K(
        n: i32,
        out: *mut f32,
        bs: usize,
        w: *const u8,
        bx: usize,
        x: *const Input,
        by: usize,
        nrc: i32,
    );
    fn ggml_vec_dot_q5_K_q8_K(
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
    compare::<136>("iq4_xs", ggml_vec_dot_iq4_xs_q8_K, iq4::matvec);
    compare::<144>("q4_K", ggml_vec_dot_q4_K_q8_K, q45::matvec::<144>);
    compare::<176>("q5_K", ggml_vec_dot_q5_K_q8_K, q45::matvec::<176>);
    compare::<210>("q6_K", ggml_vec_dot_q6_K_q8_K, q6::matvec::<false>);
}
type Dot = unsafe extern "C" fn(i32, *mut f32, usize, *const u8, usize, *const Input, usize, i32);
fn compare<const N: usize>(kind: &str, ggml: Dot, rust: fn(&[u8], &[Input], &mut [f32]) -> bool) {
    for (width, rows) in [(512, 2048), (2048, 512), (512, 16384), (2048, 4096)] {
        let mut rng = 113u32;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng >> 16
        };
        let nb = width / 256;
        let mut w: Vec<u8> = (0..nb * rows * N).map(|_| next() as u8).collect();
        for b in w.chunks_exact_mut(N) {
            if matches!(N, 144 | 176) {
                b[2..4].copy_from_slice(&0x1000u16.to_le_bytes());
            }
            let offset = if N == 210 { 208 } else { 0 };
            b[offset..offset + 2].copy_from_slice(&(0x0800 + (next() % 1024) as u16).to_le_bytes());
        }
        let x: Vec<_> = (0..nb)
            .map(|_| {
                Input::new(
                    0.002,
                    std::array::from_fn(|_| {
                        // ggml quantize_row_q8_K_ref uses -127..=127. Its x86
                        // IQ4_XS sign flip cannot negate -128. Keep full i8 edge
                        // cases in iq4::signed_extremes against the scalar oracle.
                        let v = next() as i8;
                        if N == 136 {
                            v.max(-127)
                        } else {
                            v
                        }
                    }),
                )
            })
            .collect();
        let mut a = vec![0f32; rows];
        let mut b = a.clone();
        let mut times = [vec![], vec![]];
        for run in 0..14 {
            for i in [run % 2, 1 - run % 2] {
                let start = Instant::now();
                if i == 0 {
                    for (dst, row) in a.iter_mut().zip(w.chunks_exact(nb * N)) {
                        unsafe {
                            ggml(width as i32, dst, 0, row.as_ptr(), 0, x.as_ptr(), 0, 1);
                        }
                    }
                    black_box(&a);
                } else {
                    assert!(rust(black_box(&w), black_box(&x), &mut b));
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
            "{kind} {width}x{rows} ggml_us={base:.2} rust_us={rust:.2} speedup={:.3} max_abs={peak:.8}",
            base / rust
        );
    }
}
