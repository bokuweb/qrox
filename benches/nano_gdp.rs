//! CPU-only Nano GDP differential benchmark against the pinned ggml ABI.
use std::{ffi::c_void, ptr::null_mut, slice, time::Instant};
type P = *mut c_void;
#[repr(C)]
struct Init {
    size: usize,
    buffer: P,
    no_alloc: bool,
}
#[repr(C)]
struct TensorPrefix {
    ty: i32,
    buffer: P,
    ne: [i64; 4],
    nb: [usize; 4],
    op: i32,
    params: [i32; 16],
}
#[link(name = "ggml-base")]
extern "C" {
    fn ggml_init(p: Init) -> P;
    fn ggml_free(ctx: P);
    fn ggml_new_tensor_4d(ctx: P, ty: i32, x: i64, y: i64, z: i64, w: i64) -> P;
    fn ggml_get_data(t: P) -> P;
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
    fn ggml_new_graph(ctx: P) -> P;
    fn ggml_build_forward_expand(graph: P, t: P);
}
#[link(name = "ggml-cpu")]
extern "C" {
    fn ggml_cpu_init();
    fn ggml_graph_compute_with_ctx(ctx: P, graph: P, n: i32) -> i32;
}
const D: usize = 128;
const H: usize = 8;
unsafe fn run(lengths: &[usize], replay: bool, imported: bool) {
    compare(lengths, replay, imported, false);
}
unsafe fn compare(lengths: &[usize], replay: bool, imported: bool, previous: bool) {
    let threads: i32 = std::env::var("GDP_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse()
        .expect("GDP_THREADS must be a positive integer");
    assert!(threads > 0);
    let slots = lengths.len();
    let t = 3 * lengths.iter().max().unwrap();
    let n = H * t * slots;
    let ctx = ggml_init(Init {
        size: 64 << 20,
        buffer: null_mut(),
        no_alloc: false,
    });
    assert!(!ctx.is_null());
    let tensor = |d: usize, z: usize, fill: fn(usize, f32) -> f32| {
        let p = ggml_new_tensor_4d(ctx, 0, d as _, H as _, z as _, slots as _);
        for (i, x) in slice::from_raw_parts_mut(ggml_get_data(p).cast::<f32>(), d * H * z * slots)
            .iter_mut()
            .enumerate()
        {
            *x = fill(i, ((i * 73 + 17) % 251) as f32 / 1024. - 0.12);
        }
        p
    };
    let q = tensor(D, t, |i, x| if i / (D * H) % 3 == 2 { x } else { 0. });
    let k = tensor(D, t, |_, x| x);
    let v = tensor(D, t, |i, x| if i % D < 64 { x } else { 0. });
    let g = tensor(1, t, |i, _| if i / H % 3 == 0 { -0.12 } else { 0. });
    let b = tensor(1, t, |i, _| 0.2 + (i / H % 3) as f32 * 0.1);
    let s = tensor(D * D, 1, |i, x| if i % (D * D) < D * 64 { x } else { 0. });
    // Reshape state as [D,D,H,slots] using a separate contiguous tensor.
    let state = ggml_new_tensor_4d(ctx, 0, 128, 128, H as _, slots as _);
    let size = D * D * H * slots;
    std::ptr::copy_nonoverlapping(
        ggml_get_data(s).cast::<f32>(),
        ggml_get_data(state).cast(),
        size,
    );
    if imported {
        *ggml_get_data(state).cast::<f32>().add(D * 64) = 0.125;
    }
    let (pk, pv, gb, rep) = if replay {
        let rep = ggml_new_tensor_4d(ctx, 26, slots as _, 1, 1, 1);
        for i in 0..slots {
            *ggml_get_data(rep).cast::<i32>().add(i) = 3 * (i % 3) as i32;
        }
        (
            tensor(D, 6, |_, x| x),
            tensor(D, 6, |i, x| if i % D < 64 { x } else { 0. }),
            tensor(1, 12, |i, _| {
                if i / H % 12 >= 6 {
                    0.25
                } else if i / H % 3 == 0 {
                    -0.13
                } else {
                    0.
                }
            }),
            rep,
        )
    } else {
        (null_mut(), null_mut(), null_mut(), null_mut())
    };
    let out = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, pk, pv, gb, rep, replay && t > 3);
    let graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    let mut times = [vec![], vec![]];
    let mut outputs = [Vec::new(), Vec::new()];
    let rolling = !replay && t == 3;
    for round in 0..13 {
        for mode in [round % 2, 1 - round % 2] {
            let params = &mut (*out.cast::<TensorPrefix>()).params;
            assert_eq!(params[0], 1);
            params[3] = if mode == 1 {
                0x47445034
            } else if previous {
                0x47445033
            } else {
                0
            };
            for (i, &len) in lengths.iter().enumerate() {
                params[4 + i] = if (mode == 1 || previous) && replay {
                    (3 * len) as i32
                } else {
                    0
                };
            }
            // Poison both output and state before each execution.
            std::ptr::write_bytes(ggml_get_data(out).cast::<u32>(), 0xff, D * n + size);
            let start = Instant::now();
            assert_eq!(ggml_graph_compute_with_ctx(ctx, graph, threads), 0);
            if round > 0 {
                times[mode].push(start.elapsed().as_nanos());
            }
            let result = slice::from_raw_parts(ggml_get_data(out).cast::<u32>(), D * n + size);
            outputs[mode].clear();
            outputs[mode].extend_from_slice(result);
        }
        // Compare within the same round even when the optimized graph ran first.
        let [reference, result] = &outputs;
        assert!(result[D * n..] == reference[D * n..], "state mismatch");
        for (i, &len) in lengths.iter().enumerate() {
            let begin = i * t * H * D;
            let end = begin + 3 * len * H * D;
            assert!(
                result[begin..end] == reference[begin..end],
                "real output mismatch at slot {i}"
            );
            assert!(result[end..begin + t * H * D].iter().all(|&x| x == 0));
        }
        if rolling {
            // Feed the verified state back into both paths. Vary keys and values
            // between steps so later updates cannot reuse the first dot product.
            std::ptr::copy_nonoverlapping(
                reference.as_ptr().add(D * n),
                ggml_get_data(state).cast(),
                size,
            );
            for input in [k, v] {
                slice::from_raw_parts_mut(ggml_get_data(input).cast::<f32>(), D * n).rotate_left(D);
            }
        }
    }
    let [a, b] = times.map(|mut x| {
        x.sort();
        x[x.len() / 2] as f64 / 1000.
    });
    println!(
        "threads={threads} {lengths:?} replay={replay} imported={imported} rolling={rolling} previous={previous} base={a:.1}us gdp={b:.1}us {:.2}x",
        a / b
    );
    ggml_free(ctx);
}
fn main() {
    unsafe {
        ggml_cpu_init();
        run(&[1], false, false);
        run(&[1; 2], false, false);
        run(&[1; 8], false, false);
        run(&[1; 8], false, true);
        run(&[1; 4], false, false);
        run(&[1; 8], true, false);
        for lens in [&[2][..], &[8; 8], &[32], &[128]] {
            compare(lens, false, false, false);
            compare(lens, false, false, true);
        }
        run(&[8; 2], false, true);
        run(&[8, 1, 1, 1, 1, 1, 1, 1], true, false);
        run(&[1, 3, 2, 3, 2, 2, 1, 1], true, false);
        run(&[15, 15, 1, 1, 1, 1, 1, 1], true, false);
        run(&[1, 2, 4, 3], true, true);
        for lens in [
            &[8, 1, 1, 1, 1, 1, 1, 1][..],
            &[1, 3, 2, 3, 2, 2, 1, 1],
            &[15; 8],
            &[32, 1],
            &[33, 1],
        ] {
            compare(lens, true, false, true);
        }
        run(&[32, 1], true, false);
        run(&[33, 1], true, false);
    }
}
