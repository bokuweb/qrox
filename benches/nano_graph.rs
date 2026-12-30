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
    fn ggml_set_name(t: P, name: *const i8) -> P;
    fn ggml_backend_buft_alloc_buffer(ty: P, bytes: usize) -> P;
    fn ggml_backend_buffer_get_base(buf: P) -> P;
    fn ggml_backend_tensor_alloc(buf: P, t: P, addr: P) -> i32;
    fn ggml_backend_tensor_set(t: P, data: P, off: usize, size: usize);
    fn ggml_backend_buffer_free(buf: P);
    fn ggml_reset(ctx: P);
    fn ggml_free(ctx: P);

    fn ggml_new_tensor_2d(ctx: P, ty: i32, x: i64, y: i64) -> P;
    fn ggml_new_tensor_3d(ctx: P, ty: i32, x: i64, y: i64, z: i64) -> P;
    fn ggml_mul_mat_id(ctx: P, w: P, input: P, ids: P) -> P;
    fn ggml_mul_mat(ctx: P, w: P, input: P) -> P;
    fn ggml_get_data(t: P) -> P;
    fn ggml_new_graph(ctx: P) -> P;
    fn ggml_build_forward_expand(g: P, t: P);
}
#[link(name = "ggml-cpu")]
extern "C" {
    fn qrox_test_repack_type() -> P;
    fn qrox_head16_available() -> bool;
    fn qrox_nano_pack_available() -> bool;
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
const WIDTHS: [usize; 5] = [1, 2, 4, 8, 16];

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
    std::env::set_var("QROX_NANO_HEAD16", "1");
    std::env::set_var("QROX_NANO_BODY16", "1");
    std::env::set_var("QROX_NANO_RETURN16", "1");
    let pack = std::env::var("QROX_NANO_PACK16").as_deref() == Ok("1");
    if pack && !unsafe { qrox_nano_pack_available() } {
        println!("skip: MXFP4 PACK16 requires AVX-512 VBMI and VNNI");
        return;
    }
    if std::env::var_os("QROX_EXPERT_REPACK").is_some() {
        assert!(!pack && std::env::var_os("QROX_EXPERT_ONLY").is_some());
        std::env::set_var("QROX_NANO_GGML_EXPERT", "1");
    }
    let large = std::env::var("QROX_GRAPH_TAILS").as_deref() == Ok("large");
    let small_only = std::env::var_os("QROX_GRAPH_SMALL_ONLY").is_some();
    let expert = unsafe {
        ggml_cpu_init();
        if large || small_only {
            [[0.; 3]; WIDTHS.len()]
        } else {
            expert_graph(threads, pack)
        }
    };
    unsafe {
        if std::env::var_os("QROX_EXPERT_ONLY").is_some() {
            return;
        }
        if !qrox_nano_q8_enabled() {
            println!("skip: Rust Nano Q8 SIMD unavailable, ggml uses its standard path");
            return;
        }
    }
    let dot16 = std::env::var("QROX_NANO_DOT16").as_deref() == Ok("1");
    let short8 = std::env::var_os("QROX_GRAPH_SHORT8").is_some();
    let mut projections = [(0usize, 0.0, 0.0); 8];
    let mut body = [[0.0; 3]; 3];
    let mut q8 = [[0.0; 4]; WIDTHS.len()];
    for (k, n, count) in [
        // Short context: indexer K runs even below top-k, Q does not.
        (3072usize, 24usize, 32),
        (3072, 72, 32),
        (3072, 128, 8),
        (3072, 256, 16),
        (3072, 1536, 32),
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
        let small = n < 768;
        if (small_only && !small) || (large && n != 262144) {
            continue;
        }
        let bytes = k / 32 * 34 * n;
        let copies = count.min((192usize << 20) / bytes).max(1);
        unsafe {
            let tails = n == 262144 && std::env::var_os("QROX_GRAPH_TAILS").is_some();
            let tail_widths: &[usize] = if large {
                &[65, 68, 72, 80, 88, 96, 127, 142, 256]
            } else {
                &[
                    1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                    26, 27, 28, 29, 30, 31, 32, 33, 38, 39, 40, 44, 47, 48, 56, 64,
                ]
            };
            // Both graphs retain their output tensors for every width.
            let extra_mib = if tails {
                let outputs =
                    2 * copies * n * std::mem::size_of::<f32>() * tail_widths.iter().sum::<usize>();
                64 + outputs.div_ceil(1 << 20)
            } else {
                128
            };
            let c = ctx((copies * bytes).div_ceil(1 << 20) + extra_mib);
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
            let mut packed = Vec::new();
            let mut meta = std::ptr::null_mut();
            if !small && qrox_head16_available() {
                let name = match n {
                    768 => c"blk.4.ffn_latent_down.weight",
                    1536 => c"blk.0.attn_gate.weight",
                    3072 => match k {
                        768 => c"blk.4.ffn_latent_up.weight",
                        1536 => c"blk.0.attn_output.weight",
                        4096 => c"blk.4.ffn_down_shexp.weight",
                        12288 => c"blk.0.ffn_down.weight",
                        3072 => c"blk.0.attn_q.weight",
                        _ => unreachable!(),
                    },
                    4096 => c"blk.4.ffn_up_shexp.weight",
                    4608 => c"blk.0.attn_v.weight",
                    9216 => c"blk.0.attn_k.weight",
                    12288 => c"blk.0.ffn_up.weight",
                    262144 => c"output.weight",
                    _ => unreachable!(),
                };
                meta = ggml_init(Init {
                    size: 1 << 20,
                    buffer: std::ptr::null_mut(),
                    no_alloc: true,
                });
                let start = Instant::now();
                for &w in &weights {
                    let t = ggml_new_tensor_2d(meta, 8, k as i64, n as i64);
                    ggml_set_name(t, name.as_ptr());
                    let buf = ggml_backend_buft_alloc_buffer(qrox_test_repack_type(), bytes);
                    assert!(!buf.is_null());
                    assert_eq!(
                        ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)),
                        0
                    );
                    ggml_backend_tensor_set(t, ggml_get_data(w), 0, bytes);
                    packed.push((buf, t));
                }
                println!(
                    "graph panel16 k={k} n={n} copies={copies} load_ms={:.3}",
                    start.elapsed().as_secs_f64() * 1e3
                );
            }
            let widths: &[usize] = if !packed.is_empty() && tails {
                // The paired pass already times linear input for all wider cases.
                if std::env::var("QROX_GRAPH_TAILS").as_deref() == Ok("short") {
                    &tail_widths[..tail_widths.partition_point(|&n| n <= 16)]
                } else {
                    tail_widths
                }
            } else if !packed.is_empty() && n == 262144 {
                &[1, 2, 3, 4, 5, 6, 7, 8, 16]
            } else if short8 && small {
                &[1, 2, 3, 4, 5, 6, 7, 8, 16]
            } else if !packed.is_empty() && short8 {
                &[1, 2, 3, 4, 5, 6, 7, 8, 16, 32]
            } else if !packed.is_empty() {
                &[1, 2, 4, 8, 16, 32]
            } else {
                &WIDTHS
            };
            for &cols in widths {
                let pg = (!packed.is_empty()).then(|| ggml_new_graph(c));
                let mut packed_outputs = Vec::new();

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
                    if let Some(graph) = pg {
                        let t = packed[j].1;
                        let y = ggml_mul_mat(c, t, input);
                        ggml_build_forward_expand(graph, y);
                        packed_outputs.push(ggml_get_data(y).cast::<f32>());
                    }
                    let out = ggml_mul_mat(c, w, input);
                    ggml_build_forward_expand(g, out);
                    outputs.push(ggml_get_data(out).cast::<f32>());
                }
                let split = pg.is_some()
                    && cols < threads as usize
                    && std::env::var("QROX_NANO_SPLIT_Q8").as_deref() == Ok("1");
                let mut times = [[0.; 9]; 4];
                let compare = tails
                    && pg.is_some()
                    && dot16
                    && !split
                    && cols >= 17
                    && std::env::var_os("QROX_GRAPH_COMPARE").is_some();
                let modes = if split || compare {
                    4
                } else if pg.is_some() {
                    3
                } else {
                    2
                };
                let mut bits = Vec::new();
                let mut reference = Vec::new();
                let mut diff = 0f32;
                for r in 0..11 {
                    for j in 0..modes {
                        let m = (r + j) % modes;
                        if split {
                            if m == 3 {
                                std::env::set_var("QROX_GRAPH_SPLIT", "1");
                            } else {
                                std::env::remove_var("QROX_GRAPH_SPLIT");
                            }
                        }
                        if compare {
                            if m == 3 {
                                std::env::set_var("QROX_GRAPH_LINEAR", "1");
                            } else {
                                std::env::remove_var("QROX_GRAPH_LINEAR");
                            }
                        }
                        let graph = if m >= 2 { pg.unwrap() } else { g };
                        for key in ["QROX_NANO_HEAD", "QROX_NANO_DENSE"] {
                            std::env::set_var(key, if m == 0 { "0" } else { "1" });
                        }
                        ggml_reset(scratch);
                        let now = Instant::now();
                        assert_eq!(ggml_graph_compute_with_ctx(scratch, graph, threads), 0);
                        let ms = now.elapsed().as_secs_f64() * 1000. / copies as f64;
                        if r >= 2 {
                            times[m][r - 2] = ms;
                        }
                        if r == 0 {
                            for (i, &ptr) in outputs.iter().enumerate() {
                                let ptr = if m >= 2 { packed_outputs[i] } else { ptr };
                                let y = std::slice::from_raw_parts(ptr, n * cols);
                                if (pg.is_some() && m == 1 && cols <= 8) || (compare && m == 2) {
                                    bits.extend(y.iter().map(|v| v.to_bits()));
                                }
                                // Above eight columns the default path uses ggml's
                                // own reduction order; compare that with tolerance.
                                if (m >= 2 && cols <= 8 && !dot16) || (compare && m == 3) {
                                    assert!(
                                        y.iter()
                                            .map(|v| v.to_bits())
                                            .eq(bits[i * n * cols..(i + 1) * n * cols]
                                                .iter()
                                                .copied()),
                                        "panel16 bits n={n} cols={cols} copy={i}"
                                    );
                                }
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
                let [base, rust, panel, sharded] = times.map(|mut t| {
                    t.sort_unstable_by(f64::total_cmp);
                    t[4]
                });
                if compare {
                    std::env::remove_var("QROX_GRAPH_LINEAR");
                    println!("paired_output cols={cols} linear_ms={sharded:.4} panel_ms={panel:.4} gain={:.3}",sharded/panel);
                }
                if split {
                    println!("split k={k} n={n} cols={cols} panel_ms={panel:.4} split_ms={sharded:.4} gain={:.3}",panel/sharded);
                }
                // Both paths use ordinary ggml on these small matrices.
                // Charge the same median to avoid attributing noise to DOT16.
                if small && short8 && cols <= 8 {
                    let (shapes, stock, packed) = &mut projections[cols - 1];
                    *shapes += 1;
                    *stock += count as f64 * base;
                    *packed += count as f64 * base;
                }
                if pg.is_some() {
                    if short8 && cols <= 8 {
                        let (shapes, stock, packed) = &mut projections[cols - 1];
                        *shapes += 1;
                        *stock += count as f64 * base;
                        *packed += count as f64 * panel;
                    }
                    if k == 3072 && n != 262144 && matches!(cols, 1 | 8 | 32) {
                        let slot = match cols {
                            1 => 0,
                            8 => 1,
                            32 => 2,
                            _ => unreachable!(),
                        };
                        for (sum, t) in body[slot].iter_mut().zip([base, rust, panel]) {
                            *sum += count as f64 * t;
                        }
                    }
                    println!("graph panel16 k={k} n={n} cols={cols} ggml_ms={base:.4} rust_ms={rust:.4} packed_ms={panel:.4} gain={:.3} abs={diff:.6}",base/panel);
                }
                let Some(slot) = WIDTHS.iter().position(|&w| w == cols) else {
                    continue;
                };
                // With HEAD and DENSE enabled, SINGLE and WIDE remain opt-in.
                let selected = if !small && (2..=8).contains(&cols) && k == 3072 && n != 12288 {
                    rust
                } else {
                    base
                };
                let packed = if pg.is_some() { panel } else { selected };
                let totals = &mut q8[slot];
                for (sum, t) in
                    totals
                        .iter_mut()
                        .zip([base, selected, if small { base } else { rust }, packed])
                {
                    *sum += count as f64 * t;
                }
                println!("graph k={k} n={n} cols={cols} count={count} copies={copies} threads={threads} ggml_ms={base:.4} rust_ms={rust:.4} gain={:.3} abs={diff:.6}",base/rust);
            }
            if !packed.is_empty() {
                for (buf, _) in packed {
                    ggml_backend_buffer_free(buf);
                }
                ggml_free(meta);
            }
            ggml_free(scratch);
            ggml_free(c);
        }
    }
    if large {
        return;
    }
    if short8 {
        for (i, (shapes, stock, packed)) in projections.into_iter().enumerate() {
            let cols = i + 1;
            assert_eq!(
                shapes,
                if small_only { 4 } else { 16 },
                "incomplete DOT16 coverage at {cols} columns"
            );
            println!("weighted_short8 cols={cols} shapes={shapes} ggml_ms={stock:.4} packed_ms={packed:.4}");
        }
    }
    for (cols, [stock, rust, panel]) in [1, 8, 32].into_iter().zip(body) {
        if panel > 0.0 {
            println!("weighted_body16 cols={cols} ggml_ms={stock:.4} rust_ms={rust:.4} packed_ms={panel:.4}");
        }
    }
    if small_only {
        return;
    }
    let has_packed = unsafe { qrox_head16_available() };
    let mut single = [0.; 3];
    for ((cols, [stock, selected, forced, packed]), [ggml, queue, expert_panel]) in
        WIDTHS.into_iter().zip(q8).zip(expert)
    {
        println!("weighted_q8 cols={cols} ggml_ms={stock:.4} head_dense_ms={selected:.4} forced_ms={forced:.4} packed_ms={packed:.4}");
        let sums = [stock + ggml, selected + queue, packed + expert_panel];
        if cols == 1 {
            single = sums;
        }
        for ((path, ms), one) in ["ggml", "selected", "packed"]
            .into_iter()
            .zip(sums)
            .zip(single)
        {
            if path == "packed" && !has_packed {
                continue;
            }
            // One sampled token plus an accepted prefix. Equality is a tie.
            let ratio = ms / one;
            println!("verification path={path} cols={cols} projection_ms={ms:.4} relative={ratio:.3} min_accept={} ideal_vs_stock={:.3}",if cols == 1 { 0 } else { ratio.floor() as usize },cols as f64 * single[0] / ms);
        }
    }
}

// Approximate the overlap of a short mixed-prompt run. Assign each
// expert to consecutive distinct columns, wrapping after column seven.
fn mixed_routes(histogram: [usize; 8]) -> [usize; 80] {
    let mut ids = [usize::MAX; 80];
    let mut pos = 0;
    let mut id = 0;
    for (j, count) in histogram.into_iter().enumerate() {
        for _ in 0..count {
            for _ in 0..=j {
                ids[(pos % 8) * 10 + pos / 8] = id;
                pos += 1;
            }
            id += 1;
        }
    }
    assert_eq!(pos, 80);
    for row in ids.chunks_exact(10) {
        assert!(row.iter().enumerate().all(|(i, v)| !row[..i].contains(v)));
    }
    ids
}

// One route per selected expert per token. The eight-token trace has 59
// singleton, nine double and one triple hits. Exercise both input strides.
unsafe fn expert_graph(threads: i32, pack: bool) -> [[f64; 3]; WIDTHS.len()] {
    let mut sums = [[0.; 3]; WIDTHS.len()];
    let jobs = std::env::var_os("QROX_EXPERT_JOBS").is_some();
    let order = std::env::var_os("QROX_EXPERT_ORDER").is_some();
    let ranges = order || std::env::var_os("QROX_EXPERT_QUANT").is_some();
    let control = ranges && std::env::var("QROX_EXPERT_QUANT").as_deref() == Ok("control");
    let repack = std::env::var_os("QROX_EXPERT_REPACK").is_some();
    if repack {
        assert!(!jobs && !ranges && !pack);
    }
    if ranges {
        assert!(!jobs && !pack && std::env::var_os("QROX_EXPERT_ONLY").is_some());
    }
    if jobs {
        assert!(!pack && std::env::var_os("QROX_EXPERT_ONLY").is_some());
        assert!(std::env::var_os("QROX_NANO_JOB").is_none());
        assert!(std::env::var_os("QROX_NANO_JOB16").is_none());
    }
    for (k, n, lanes) in [(768usize, 4096usize, 1usize), (4096, 768, 10)] {
        let c = ctx(288);
        let scratch = ctx(16);
        let w = ggml_new_tensor_3d(c, 39, k as _, n as _, 138);
        let data =
            std::slice::from_raw_parts_mut(ggml_get_data(w).cast::<u8>(), 138 * n * k / 32 * 17);
        for (i, b) in data.chunks_exact_mut(17).enumerate() {
            b[0] = 119 + (i % 6) as u8;
            for (j, v) in b[1..].iter_mut().enumerate() {
                *v = (i * 37 + j * 59 + i * j) as u8;
            }
        }
        let packed = if pack || repack {
            let meta = ggml_init(Init {
                size: 1 << 20,
                buffer: std::ptr::null_mut(),
                no_alloc: true,
            });
            let t = ggml_new_tensor_3d(meta, 39, k as _, n as _, 138);
            let buf = ggml_backend_buft_alloc_buffer(qrox_test_repack_type(), data.len());
            assert!(!buf.is_null());
            assert_eq!(
                ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)),
                0
            );
            ggml_backend_tensor_set(t, data.as_mut_ptr().cast(), 0, data.len());
            Some((meta, buf, t))
        } else {
            None
        };
        // Repeat the eight-column route pattern on a disjoint expert bank.
        // Keep the old all-shared 16-column case as a separate best case.
        let mixed_ids = mixed_routes([32, 10, 4, 1, 1, 0, 1, 0]);
        // Nearest observed layer to the mean histogram of 420 layers.
        // Scatter the multiplicities to avoid sorting jobs by reuse.
        let overlap = mixed_routes([17, 11, 2, 4, 1, 1, 0, 1]).map(|i| i * 17 % 37);
        assert_eq!(
            overlap
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            37
        );
        let widths: Vec<_> = if jobs {
            [8, 9, 12, 15, 16].repeat(2)
        } else {
            WIDTHS
                .into_iter()
                .chain([16, 8])
                .chain((repack || order).then_some(8))
                .collect()
        };
        for (slot, cols) in widths.into_iter().enumerate() {
            let mixed = if jobs {
                slot >= 5
            } else {
                slot == WIDTHS.len() + 1
            };
            let traced = (repack || order) && slot == WIDTHS.len() + 2;
            let shared = !jobs && slot == WIDTHS.len();
            let g = ggml_new_graph(c);
            let x = ggml_new_tensor_3d(c, 0, k as _, lanes as _, cols as _);
            for i in 0..cols * k * lanes {
                ggml_get_data(x)
                    .cast::<f32>()
                    .add(i)
                    .write(((i * 53 % 997) as f32 - 498.) / 500.);
            }
            let ids = ggml_new_tensor_2d(c, 26, 10, cols as _);
            for i in 0..cols * 10 {
                let id = match cols {
                    _ if traced => overlap[i],
                    _ if mixed => (i / 80) * 49 + mixed_ids[i % 80],
                    16 if shared => i % 10,
                    _ => (i / 80) * 69 + if i % 80 == 79 { 0 } else { i % 80 % 69 },
                };
                ggml_get_data(ids).cast::<i32>().add(i).write(id as _);
            }
            let out = ggml_mul_mat_id(c, w, x, ids);
            ggml_build_forward_expand(g, out);
            let y = ggml_get_data(out).cast::<f32>();
            let len = n * cols * 10;
            let pg = packed.map(|(_, _, t)| {
                let graph = ggml_new_graph(c);
                let dst = ggml_mul_mat_id(c, t, x, ids);
                ggml_build_forward_expand(graph, dst);
                (graph, ggml_get_data(dst).cast::<f32>())
            });
            let modes = if packed.is_some() || jobs || ranges {
                4
            } else {
                3
            };
            let mut baseline = Vec::new();
            let mut times = [[0.; 20]; 4];
            let mut reference = Vec::new();
            let mut diff = 0f32;
            let samples = if ranges || repack { 20 } else { 9 };
            for r in 0..samples + 3 {
                // After warmup, alternate the two queue modes without
                // interleaving the slower stock and unqueued paths.
                let paired = (ranges || repack) && r >= 3;
                for j in 0..if paired { 2 } else { modes } {
                    let mode = if paired {
                        2 + (r + j) % 2
                    } else {
                        (r + j) % modes
                    };
                    let (g, y) = if mode == 3 && !jobs && !ranges {
                        pg.unwrap()
                    } else {
                        (g, y)
                    };
                    std::env::set_var("QROX_NANO_MXFP4", if mode == 0 { "0" } else { "1" });
                    std::env::set_var("QROX_NANO_QUEUE", if mode >= 2 { "1" } else { "0" });
                    if order {
                        std::env::set_var("QROX_NANO_ORDER", if mode == 3 { "1" } else { "0" });
                    } else if ranges {
                        std::env::set_var(
                            "QROX_NANO_QUANT_RANGE",
                            if mode == 3 && !control { "1" } else { "0" },
                        );
                    }
                    if jobs {
                        if mode == 3 {
                            std::env::set_var("QROX_NANO_JOB16", "0");
                        } else {
                            std::env::remove_var("QROX_NANO_JOB16");
                        }
                    }
                    ggml_reset(scratch);
                    std::ptr::write_bytes(y, 255, len);
                    let now = Instant::now();
                    assert_eq!(ggml_graph_compute_with_ctx(scratch, g, threads), 0);
                    if r >= 3 {
                        times[mode][r - 3] = now.elapsed().as_secs_f64() * 1000.;
                    }
                    let values = std::slice::from_raw_parts(y, len);
                    if r == 0 && mode == 0 {
                        reference.extend_from_slice(values);
                    }
                    if (jobs || ranges) && mode >= 2 {
                        if baseline.is_empty() {
                            baseline.extend_from_slice(values);
                        }
                        assert!(
                            values
                                .iter()
                                .zip(&baseline)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "job mismatch k={k} cols={cols}"
                        );
                    }
                    for (&a, &b) in values.iter().zip(&reference) {
                        let d = (a - b).abs();
                        assert!(d < 0.005 + 0.0001 * b.abs(), "{k} {cols} {mode}: {a} {b}");
                        diff = diff.max(d);
                    }
                }
            }
            let [stock, tiles, queue, panel] = times.map(|mut t| {
                t[..samples].sort_unstable_by(f64::total_cmp);
                (t[(samples - 1) / 2] + t[samples / 2]) * 0.5
            });
            if repack {
                let label = if traced {
                    "repack_overlap37"
                } else {
                    "repack_compare"
                };
                println!("{label} k={k} cols={cols} mixed={mixed} shared={shared} queue_ms={queue:.4} repack_ms={panel:.4} gain={:.3} abs={diff:.6}",panel/queue);
                continue;
            }
            if order {
                println!("order_compare k={k} cols={cols} mixed={mixed} traced={traced} queue_ms={queue:.4} ordered_ms={panel:.4} gain={:.3} abs={diff:.6}",queue/panel);
                continue;
            }
            if ranges {
                let label = if control {
                    "quant_control"
                } else {
                    "quant_compare"
                };
                println!("{label} k={k} cols={cols} mixed={mixed} shared={shared} queue_ms={queue:.4} range_ms={panel:.4} gain={:.3} abs={diff:.6}",queue/panel);
                continue;
            }
            if jobs {
                std::env::remove_var("QROX_NANO_JOB16");
                println!("job_compare k={k} cols={cols} mixed={mixed} ggml={stock:.4} legacy={panel:.4} auto={queue:.4} gain={:.3} abs={diff:.6}",panel/queue);
                continue;
            }
            if slot < WIDTHS.len() {
                sums[slot][0] += stock * 28.;
                sums[slot][1] += queue * 28.;
                sums[slot][2] += (if pack { panel } else { queue }) * 28.;
            }
            let label = if mixed {
                "expert_mixed"
            } else if cols == 16 && !shared {
                "expert_spread"
            } else {
                "expert"
            };
            println!("{label} k={k} n={n} cols={cols} threads={threads} ggml_ms={stock:.4} tiles_ms={tiles:.4} queue_ms={queue:.4} pack16_ms={panel:.4} gain={:.3} abs={diff:.6}",stock/queue);
        }
        if let Some((meta, buf, _)) = packed {
            ggml_backend_buffer_free(buf);
            ggml_free(meta);
        }
        ggml_free(scratch);
        ggml_free(c);
    }
    sums
}
