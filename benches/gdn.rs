//! Compare each token's readout and full recurrent state against the pinned CPU graph.
#![allow(dead_code)]
#[path = "../src/bin/qrox/gdn.rs"]
mod gdn;
#[path = "../src/bin/qrox/gguf.rs"]
mod gguf;
#[path = "../src/bin/qrox/shared.rs"]
mod shared;
use std::{
    ffi::c_void,
    fs::File,
    io::{self, BufReader},
    ptr::null_mut,
    time::Instant,
};
type P = *mut c_void;
#[repr(C)]
struct Params {
    size: usize,
    buffer: P,
    no_alloc: bool,
}
extern "C" {
    fn ggml_cpu_init();
    fn ggml_init(p: Params) -> P;
    fn ggml_free(ctx: P);
    fn ggml_new_tensor_4d(ctx: P, kind: i32, w: i64, h: i64, d: i64, b: i64) -> P;
    fn ggml_get_data_f32(t: P) -> *mut f32;
    fn ggml_nelements(t: P) -> i64;
    fn ggml_new_graph(ctx: P) -> P;
    fn ggml_gated_delta_net_ext(
        ctx: P,
        q: P,
        k: P,
        v: P,
        g: P,
        b: P,
        s: P,
        pk: P,
        pv: P,
        pgb: P,
        n: P,
        keep: bool,
    ) -> P;
    fn ggml_build_forward_expand(graph: P, t: P);
    fn ggml_graph_compute_with_ctx(ctx: P, graph: P, threads: i32) -> i32;
}
unsafe fn set(t: P, x: &[f32]) {
    assert_eq!(ggml_nelements(t) as usize, x.len());
    ggml_get_data_f32(t).copy_from_nonoverlapping(x.as_ptr(), x.len());
}
fn synthetic(t: usize) -> gdn::Input {
    let mut qkv: Vec<_> = (0..4).flat_map(|i| gdn::sample(4 * t + i)).collect();
    for row in qkv[..4096].chunks_exact_mut(128) {
        let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        for v in row {
            *v /= n
        }
    }
    gdn::Input {
        qkv,
        g: std::array::from_fn(|i| -0.002 * i as f32),
        beta: std::array::from_fn(|i| (i + 1) as f32 / 32.),
        z: vec![],
    }
}
fn error(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(a, b)| {
            let e = (a - b).abs();
            assert!(e.is_finite());
            e
        })
        .fold(0., f32::max)
}
fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let weights = if let Some(path) = args.next() {
        let mut r = BufReader::new(File::open(path)?);
        let idx = gguf::Index::scan(&mut r)?;
        Some(gdn::Layer::load(
            &idx,
            &mut r,
            args.next().unwrap().parse().unwrap(),
        )?)
    } else {
        None
    };
    let mut hist = gdn::History::default();
    let mut state = gdn::State::default();
    let mut errs = [0f32; 2];
    let mut times: [Vec<_>; 2] = Default::default();
    // All tensors are contiguous F32, owned by ctx and live through the final comparison.
    unsafe {
        ggml_cpu_init();
        let nil = null_mut();
        let ctx = ggml_init(Params {
            size: 32 << 20,
            buffer: nil,
            no_alloc: false,
        });
        assert!(!ctx.is_null());
        let new = |w, h, d| ggml_new_tensor_4d(ctx, 0, w, h, d, 1);
        let (q, k, v, g, b, s) = (
            new(128, 16, 1),
            new(128, 16, 1),
            new(128, 32, 1),
            new(1, 32, 1),
            new(1, 32, 1),
            new(128, 128, 32),
        );
        set(s, &state.0);
        let result = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nil, nil, nil, nil, false);
        let graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, result);
        let size = 4096 + state.0.len();
        assert_eq!(ggml_nelements(result) as usize, size);
        for t in 0..130 {
            let x = match &weights {
                Some(w) => w.prepare(&mut hist, &gdn::sample(t)),
                None => synthetic(t),
            };
            set(q, &x.qkv[..2048]);
            set(k, &x.qkv[2048..4096]);
            set(v, &x.qkv[4096..]);
            set(g, &x.g);
            set(b, &x.beta);
            let mut y = [0.; 4096];
            for i in [t % 2, 1 - t % 2] {
                let start = Instant::now();
                if i == 0 {
                    assert_eq!(ggml_graph_compute_with_ctx(ctx, graph, 1), 0)
                } else {
                    y = state.step::<true>(&x)
                }
                if t >= 2 {
                    times[i].push(start.elapsed())
                }
            }
            let data = std::slice::from_raw_parts(ggml_get_data_f32(result), size);
            let (readout, next) = data.split_at(4096);
            errs[0] = errs[0].max(error(&y, readout));
            errs[1] = errs[1].max(error(&state.0, next));
            set(s, next);
        }
        ggml_free(ctx);
    }
    let [ggml, rust] = times.map(|mut a| {
        a.sort();
        (a[63] + a[64]).as_secs_f64() * 5e5
    });
    println!("gdn real_weights={} tokens=130 ggml_us={ggml:.2} rust_us={rust:.2} ratio={:.3} output_max_abs={:.9} state_max_abs={:.9}",weights.is_some(),ggml/rust,errs[0],errs[1]);
    assert!(errs.iter().all(|v| *v < 1e-5));
    Ok(())
}
