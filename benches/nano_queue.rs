// Standalone, single-threaded driver. The ggml CPU team joins before each
// environment change. Use only with the pinned Nano GGUF and patched ggml.
use std::{
    ffi::c_void,
    io::{Read, Seek, SeekFrom},
    time::Instant,
};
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
    fn ggml_new_tensor_3d(ctx: P, ty: i32, x: i64, y: i64, z: i64) -> P;
    fn ggml_new_tensor_2d(ctx: P, ty: i32, x: i64, y: i64) -> P;
    fn ggml_mul_mat_id(ctx: P, w: P, input: P, ids: P) -> P;
    fn ggml_get_data(t: P) -> P;
    fn ggml_new_graph(ctx: P) -> P;
    fn ggml_build_forward_expand(g: P, t: P);
}
#[link(name = "ggml-cpu")]
extern "C" {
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
    let mut f = std::fs::File::open(std::env::args_os().nth(1).unwrap()).unwrap();
    assert_eq!(f.metadata().unwrap().len(), 53382640032);
    std::env::set_var("QROX_NANO_MXFP4", "1");
    unsafe {
        let scratch = ctx(64);
        for (x, y, offset) in [(768, 4096, 2997109568u64), (4096, 768, 2116769600)] {
            let c = ctx(1024);
            let w = ggml_new_tensor_3d(c, 39, x, y, 512);
            f.seek(SeekFrom::Start(offset)).unwrap();
            f.read_exact(std::slice::from_raw_parts_mut(
                ggml_get_data(w).cast::<u8>(),
                1671168 * 512,
            ))
            .unwrap();
            for n in [1, 8, 76] {
                let cols = if x == 768 { 1 } else { 10 };
                let input = ggml_new_tensor_3d(c, 0, x, cols, n);
                for i in 0..(x * cols * n) as usize {
                    ggml_get_data(input)
                        .cast::<f32>()
                        .add(i)
                        .write(((i * 37 % 997) as f32 - 498.) / 500.);
                }
                let ids = ggml_new_tensor_2d(c, 26, 10, n);
                for i in 0..(10 * n) as usize {
                    let id = if i % 10 == 0 { 0 } else { 1 + (i * 97) % 511 };
                    ggml_get_data(ids).cast::<i32>().add(i).write(id as i32);
                }
                let out = ggml_mul_mat_id(c, w, input, ids);
                let g = ggml_new_graph(c);
                ggml_build_forward_expand(g, out);
                let ptr = ggml_get_data(out).cast::<f32>();
                let len = (y * 10 * n) as usize;
                let mut reference = Vec::new();
                let mut times = [vec![], vec![]];
                for round in 0..8 {
                    for j in 0..2 {
                        let mode = j ^ (round % 2);
                        std::env::set_var("QROX_NANO_QUEUE", mode.to_string());
                        ggml_reset(scratch);
                        std::slice::from_raw_parts_mut(ptr, len).fill(f32::NAN);
                        let start = Instant::now();
                        assert_eq!(ggml_graph_compute_with_ctx(scratch, g, 4), 0);
                        let ms = start.elapsed().as_secs_f64() * 1e3;
                        if round > 0 {
                            times[mode].push(ms);
                        }
                        let data = std::slice::from_raw_parts(ptr, len);
                        if reference.is_empty() {
                            assert!(
                                data.iter().all(|v| v.is_finite()) && data.iter().any(|v| *v != 0.)
                            );
                            reference.extend_from_slice(data);
                        }
                        assert!(data
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                }
                let [a, b] = times.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[3]
                });
                println!(
                    "rows={y} tokens={n} old_ms={a:.3} queue_ms={b:.3} speedup={:.3}",
                    a / b
                );
            }
            ggml_free(c);
        }
        ggml_free(scratch);
    }
}
