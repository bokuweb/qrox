// Standalone, single-threaded driver. The ggml CPU team joins before each
// environment change. Use with patched ggml and synthetic inputs.
use std::{ffi::c_void, time::Instant};
type P = *mut c_void;
#[repr(C)]
struct Init {
    size: usize,
    buffer: P,
    no_alloc: bool,
}
#[link(name = "ggml-base")]
extern "C" {
    fn ggml_init(p: Init) -> P;
    fn ggml_reset(ctx: P);
    fn ggml_free(ctx: P);

    fn ggml_new_tensor_2d(ctx: P, ty: i32, x: i64, y: i64) -> P;
    fn ggml_mul_mat(ctx: P, w: P, input: P) -> P;
    fn ggml_get_data(t: P) -> P;
    fn ggml_new_graph(ctx: P) -> P;
    fn ggml_build_forward_expand(g: P, t: P);
}
#[link(name = "ggml-cpu")]
extern "C" {
    fn ggml_cpu_init();
    fn qrox_nano_q8_enabled() -> bool;
    fn ggml_graph_compute_with_ctx(ctx: P, g: P, n: i32) -> i32;
}
unsafe fn ctx(mb: usize) -> P {
    let p = ggml_init(Init {
        size: mb << 20,
        buffer: std::ptr::null_mut(),
        no_alloc: false,
    });
    assert!(!p.is_null());
    p
}
fn main() {
    let threads: i32 = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "4".into())
        .parse()
        .unwrap();
    assert!((1..=128).contains(&threads));
    for key in ["QROX_NANO_WIDE", "QROX_NANO_SINGLE"] {
        std::env::set_var(key, "1");
    }
    assert!(std::env::var_os("QROX_RUST_Q8").is_none());
    unsafe {
        ggml_cpu_init();
        if !qrox_nano_q8_enabled() {
            println!("skip: Rust Nano Q8 SIMD unavailable, ggml uses its standard path");
            return;
        }
    }
    for (k, n, count) in [
        (3072usize, 1536usize, 32),
        (3072, 9216, 32),
        (1536, 3072, 32),
        (3072, 3072, 32),
        (3072, 4608, 32),
        (12288, 3072, 4),
        (3072, 12288, 4),
        (4096, 3072, 36),
        (3072, 4096, 36),
        (3072, 768, 28),
        (768, 3072, 28),
        (3072, 262144, 1),
    ] {
        let bytes = k / 32 * 34 * n;
        let copies = count.min((192usize << 20) / bytes).max(1);
        unsafe {
            let c = ctx((copies * bytes >> 20) + 64);
            let scratch = ctx(32);
            let mut weights = Vec::new();
            for j in 0..copies {
                let w = ggml_new_tensor_2d(c, 8, k as i64, n as i64);
                let data = std::slice::from_raw_parts_mut(ggml_get_data(w).cast::<u8>(), bytes);
                for (i, b) in data.chunks_exact_mut(34).enumerate() {
                    b[..2].copy_from_slice(&(0x2000u16 + ((i + j) % 4096) as u16).to_le_bytes());
                    for (h, v) in b[2..].iter_mut().enumerate() {
                        *v = (((i * 71 + j * 43 + h * 23 + i * h) % 255) as i16 - 127) as u8;
                    }
                }
                weights.push(w);
            }
            for cols in [1usize, 8] {
                let g = ggml_new_graph(c);
                let mut outputs = Vec::new();
                for (j, &w) in weights.iter().enumerate() {
                    let input = ggml_new_tensor_2d(c, 0, k as i64, cols as i64);
                    for i in 0..k * cols {
                        ggml_get_data(input)
                            .cast::<f32>()
                            .add(i)
                            .write((((i * 37 + j * 59) % 997) as f32 - 498.) / 500.);
                    }
                    let out = ggml_mul_mat(c, w, input);
                    ggml_build_forward_expand(g, out);
                    outputs.push(ggml_get_data(out).cast::<f32>());
                }
                let mut times = [[0.; 9]; 2];
                let mut reference = Vec::new();
                let mut diff = 0f32;
                for r in 0..11 {
                    for j in 0..2 {
                        let m = (r + j) % 2;
                        for key in ["QROX_NANO_HEAD", "QROX_NANO_DENSE"] {
                            std::env::set_var(key, if m == 0 { "0" } else { "1" });
                        }
                        ggml_reset(scratch);
                        let now = Instant::now();
                        assert_eq!(ggml_graph_compute_with_ctx(scratch, g, threads), 0);
                        let ms = now.elapsed().as_secs_f64() * 1000. / copies as f64;
                        if r >= 2 {
                            times[m][r - 2] = ms;
                        }
                        if r == 0 {
                            for (i, &ptr) in outputs.iter().enumerate() {
                                let y = std::slice::from_raw_parts(ptr, n * cols);
                                assert!(y.iter().all(|x| x.is_finite()));
                                if m == 0 {
                                    reference.extend_from_slice(y);
                                } else {
                                    for (a, b) in y.iter().zip(&reference[i * n * cols..]) {
                                        let d = (a - b).abs();
                                        diff = diff.max(d);
                                        assert!(
                                            d < 0.005 + 0.0001 * b.abs(),
                                            "{k} {n} {cols}: {a} {b}"
                                        );
                                    }
                                }
                                std::ptr::write_bytes(ptr, 255, n * cols);
                            }
                        }
                    }
                }
                let [base, rust] = times.map(|mut t| {
                    t.sort_unstable_by(f64::total_cmp);
                    t[4]
                });
                println!("graph k={k} n={n} cols={cols} count={count} copies={copies} threads={threads} ggml_ms={base:.4} rust_ms={rust:.4} gain={:.3} abs={diff:.6}",base/rust);
            }
            ggml_free(scratch);
            ggml_free(c);
        }
    }
}
