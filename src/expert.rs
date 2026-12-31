//! GGUF expert projections. Scratch contains contiguous Q8_K input blocks.
use crate::q6::{self, Input};

/// # Safety
/// The caller provides `rows` complete contiguous rows of packed weights,
/// `blocks` initialized, aligned Q8_K activations and `rows` exclusive f32 outputs.
/// The GGUF type is identified by its bytes per 256 elements.
#[no_mangle]
pub unsafe extern "C" fn qrox_rust_expert(
    w: *const u8,
    x: *const Input,
    y: *mut f32,
    rows: usize,
    blocks: usize,
    bytes: usize,
) -> bool {
    if !cfg!(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512bw",
            target_feature = "avx2"
        )
    )) || !matches!(blocks, 2 | 8)
        || !(1..=2048).contains(&rows)
        || !matches!(bytes, 136 | 144 | 176 | 210)
    {
        return false;
    }
    let w = core::slice::from_raw_parts(w, rows * blocks * bytes);
    let x = core::slice::from_raw_parts(x, blocks);
    let y = core::slice::from_raw_parts_mut(y, rows);
    match bytes {
        136 => crate::iq4::matvec(w, x, y),
        144 => crate::q45::matvec::<144>(w, x, y),
        176 => crate::q45::matvec::<176>(w, x, y),
        _ => q6::matvec::<false>(w, x, y),
    }
}

/// Direct Q6_K path for the server's contiguous row slices.
///
/// # Safety
/// Same contract as qrox_rust_expert, with exactly 210 bytes per block.
#[no_mangle]
pub unsafe extern "C" fn qrox_q6_panel(
    w: *const u8,
    x: *const Input,
    y: *mut f32,
    rows: usize,
    blocks: usize,
) -> bool {
    if !q6::HAS_CENTERED || !matches!(blocks, 2 | 8) || !(1..=2048).contains(&rows) {
        return false;
    }
    unsafe {
        let w = core::slice::from_raw_parts(w, rows * blocks * 210);
        let y = core::slice::from_raw_parts_mut(y, rows);
        if blocks == 2 {
            q6::matvec_shuffle_down(w, &*x.cast::<[Input; 2]>(), y)
        } else {
            q6::matvec::<false>(w, &*x.cast::<[Input; 8]>(), y)
        }
    }
}

/// Partition in units of 16 output elements. A pair costs twice as many
/// units, so split it on a 32-element boundary shared by both outputs.
///
/// # Safety
/// ids has 8*tokens entries. out and partners are disjoint writable arrays
/// of length 64. Partner 64 denotes an unpaired span.
#[no_mangle]
pub unsafe extern "C" fn qrox_pair_plan(
    rows: u32,
    tokens: u32,
    worker: u32,
    workers: u32,
    ids: *const i32,
    out: *mut crate::Span,
    partners: *mut u32,
) -> u32 {
    plan::<2>(rows, tokens, worker, workers, ids, out, partners)
}

/// # Safety
/// Same buffers as qrox_pair_plan. Each additional slot occupies one byte
/// starting at the low byte. Slots after the leader are always nonzero.
/// A lone leader keeps the original sentinel 64.
#[no_mangle]
pub unsafe extern "C" fn qrox_group_plan(
    rows: u32,
    tokens: u32,
    worker: u32,
    workers: u32,
    ids: *const i32,
    out: *mut crate::Span,
    partners: *mut u32,
) -> u32 {
    plan::<4>(rows, tokens, worker, workers, ids, out, partners)
}

unsafe fn plan<const LIMIT: u32>(
    rows: u32,
    tokens: u32,
    worker: u32,
    workers: u32,
    ids: *const i32,
    out: *mut crate::Span,
    partners: *mut u32,
) -> u32 {
    if !matches!(rows, 512 | 1024 | 2048)
        || !(2..=8).contains(&tokens)
        || workers == 0
        || workers > 256
        || worker >= workers
    {
        return 0;
    }
    let len = tokens * 8;
    let mut pending = [64u8; 256];
    let mut partner = [64u32; 64];
    for slot in 0..len {
        let id = *ids.add(slot as usize);
        if !(0..256).contains(&id) {
            continue;
        }
        let leader = &mut pending[id as usize];
        if *leader == 64 {
            *leader = slot as u8;
        } else {
            let group = &mut partner[*leader as usize & 63];
            if *group == 64 {
                *group = slot;
            } else if *group < 256 {
                *group |= slot << 8;
            } else {
                *group |= slot << 16;
            }
            if LIMIT == 2 || *group >= 65536 {
                *leader = 64;
            }
            partner[slot as usize & 63] = u32::MAX;
        }
    }
    let units = rows / 16 * len;
    let begin = units * worker / workers;
    let limit = units * (worker + 1) / workers;
    let mut base = 0;
    let mut count = 0;
    for slot in 0..len {
        let other = partner[slot as usize & 63];
        if other == u32::MAX {
            continue;
        }
        let width = match other {
            64 => 1,
            0..=255 => 2,
            256..=65535 => 3,
            _ => 4,
        };
        let next = base + rows / 16 * width;
        let start = begin.saturating_sub(base) / width * 16;
        let end = (limit.min(next) - base) / width * 16;
        if start < end {
            out.add(count).write(crate::Span { slot, start, end });
            partners.add(count).write(other);
            count += 1;
        }
        base = next;
        if base >= limit {
            break;
        }
    }
    count as u32
}

/// # Safety
/// Same as qrox_q6_panel for two independent input vectors and disjoint outputs.
#[no_mangle]
pub unsafe extern "C" fn qrox_q6_pair_fold(
    w: *const u8,
    x: *const Input,
    x2: *const Input,
    y: *mut f32,
    y2: *mut f32,
    rows: usize,
    blocks: usize,
) -> bool {
    if !q6::HAS_CENTERED || !matches!(blocks, 2 | 8) || !(1..=2048).contains(&rows) {
        return false;
    }
    let weights = core::slice::from_raw_parts(w, rows * blocks * 210);
    let dst = [
        core::slice::from_raw_parts_mut(y, rows),
        core::slice::from_raw_parts_mut(y2, rows),
    ];
    // The router may select non-adjacent slots. Borrow each vector in place.
    if blocks == 2 {
        q6::matvec_two_refs::<2, 2, 4, 4, false, true>(weights, [&*x.cast(), &*x2.cast()], dst)
    } else {
        q6::matvec_two_refs::<8, 2, 4, 4, false, true>(weights, [&*x.cast(), &*x2.cast()], dst)
    }
}

/// # Safety
/// Each of the n input pointers covers blocks Q8_K values. Each output
/// covers rows floats and is exclusive. Weights cover rows*blocks*210 bytes.
#[no_mangle]
pub unsafe extern "C" fn qrox_q6_group(
    w: *const u8,
    x: *const *const Input,
    y: *const *mut f32,
    rows: usize,
    blocks: usize,
    n: usize,
) -> bool {
    if !q6::HAS_CENTERED || !(1..=2048).contains(&rows) {
        return false;
    }
    unsafe fn run<const K: usize, const N: usize, const M: usize>(
        w: *const u8,
        x: *const *const Input,
        y: *const *mut f32,
        rows: usize,
    ) -> bool {
        let inputs = core::array::from_fn(|i| &*(*x.add(i)).cast::<[Input; K]>());
        let outputs = core::array::from_fn(|i| core::slice::from_raw_parts_mut(*y.add(i), rows));
        q6::matvec_two_refs::<K, N, M, 4, false, true>(
            core::slice::from_raw_parts(w, rows * K * 210),
            inputs,
            outputs,
        )
    }
    match (blocks, n) {
        (2, 3) => run::<2, 3, 6>(w, x, y, rows),
        (2, 4) => run::<2, 4, 8>(w, x, y, rows),
        _ => false,
    }
}

#[test]
fn folded_pair_matches_old() {
    if !q6::HAS_CENTERED {
        return;
    }
    let mut w: [u8; 210 * 8 * 5] = core::array::from_fn(|i| (i * 73 + i / 17) as u8);
    for b in w.chunks_exact_mut(210) {
        b[209] = 0x28;
    }
    for blocks in [2, 8] {
        for extreme in [None, Some(-128), Some(127)] {
            let inputs: [Input; 19] = core::array::from_fn(|k| {
                Input::new(
                    (k + 1) as f32 * 0.017,
                    core::array::from_fn(|i| extreme.unwrap_or((i * 71 + k * 113) as i8)),
                )
            });
            let run = |kernel: unsafe extern "C" fn(
                *const u8,
                *const Input,
                *const Input,
                *mut f32,
                *mut f32,
                usize,
                usize,
            ) -> bool| {
                let mut out = [f32::NAN; 10];
                unsafe {
                    assert!(kernel(
                        w.as_ptr(),
                        &inputs[11],
                        &inputs[0],
                        out.as_mut_ptr(),
                        out.as_mut_ptr().add(5),
                        5,
                        blocks
                    ));
                }
                out.map(f32::to_bits)
            };
            assert_eq!(run(qrox_q6_pair), run(qrox_q6_pair_fold));
            if blocks == 2 {
                let xs = [11, 0, 16, 6].map(|i| &inputs[i] as *const Input);
                for n in [3, 4] {
                    let mut out = [[f32::NAN; 5]; 4];
                    let ys = out.each_mut().map(|v| v.as_mut_ptr());
                    unsafe {
                        assert!(qrox_q6_group(
                            w.as_ptr(),
                            xs.as_ptr(),
                            ys.as_ptr(),
                            5,
                            blocks,
                            n
                        ));
                        for i in 0..n {
                            let mut reference = [0f32; 5];
                            assert!(qrox_q6_panel(
                                w.as_ptr(),
                                xs[i],
                                reference.as_mut_ptr(),
                                5,
                                blocks
                            ));
                            assert_eq!(out[i].map(f32::to_bits), reference.map(f32::to_bits));
                        }
                    }
                    if n == 3 {
                        assert!(out[3].iter().all(|f| f.is_nan()));
                    }
                }
            }
        }
    }
}

/// # Safety
/// Same as qrox_q6_panel for two independent input vectors and disjoint outputs.
#[no_mangle]
pub unsafe extern "C" fn qrox_q6_pair(
    w: *const u8,
    x: *const Input,
    x2: *const Input,
    y: *mut f32,
    y2: *mut f32,
    rows: usize,
    blocks: usize,
) -> bool {
    if !matches!(blocks, 2 | 8) || !(1..=2048).contains(&rows) {
        return false;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    {
        let weights = core::slice::from_raw_parts(w, rows * blocks * 210);
        for (r, row) in weights.chunks_exact(blocks * 210).enumerate() {
            let mut a = 0.;
            let mut b = 0.;
            for (k, block) in row.as_chunks::<210>().0.iter().enumerate() {
                let u = &*x.add(k);
                let v = &*x2.add(k);
                let d = crate::q8::half([block[208], block[209]]);
                let [p, q] = q6::dots(block, [u, v]);
                a += d * u.d * p as f32;
                b += d * v.d * q as f32;
            }
            y.add(r).write(a);
            y2.add(r).write(b);
        }
        true
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    )))]
    {
        let _ = (w, x, x2, y, y2);
        false
    }
}

#[test]
fn pairs_cover_every_line_once() {
    for tokens in 2..=8 {
        let ids: [i32; 64] =
            core::array::from_fn(|i| if i % 7 == 0 { -1 } else { (i % 11) as i32 });
        for workers in [1, 3, 4, 31, 32, 127, 256] {
            let mut hits = [[0u8; 32]; 64];
            for worker in 0..workers {
                let mut spans = [crate::Span::default(); 64];
                let mut partners = [64; 64];
                let n = unsafe {
                    qrox_pair_plan(
                        512,
                        tokens,
                        worker,
                        workers,
                        ids.as_ptr(),
                        spans.as_mut_ptr(),
                        partners.as_mut_ptr(),
                    )
                };
                for (span, other) in spans.iter().zip(partners).take(n as usize) {
                    if other != 64 {
                        assert!(other > span.slot && ids[other as usize] >= 0);
                        assert_eq!(ids[other as usize], ids[span.slot as usize]);
                    }
                    for slot in [span.slot, other] {
                        if slot == 64 {
                            continue;
                        }
                        assert!(slot < tokens * 8);
                        for r in span.start / 16..span.end / 16 {
                            hits[slot as usize][r as usize] += 1;
                        }
                    }
                }
            }
            assert!(hits[..tokens as usize * 8]
                .iter()
                .flatten()
                .all(|&n| n == 1));
        }
    }
}

#[test]
fn group_plan_covers_masked_and_repeated_slots() {
    for tokens in 2..=8 {
        let ids: [i32; 64] =
            core::array::from_fn(|i| if i % 13 == 0 { -1 } else { (i % 8) as i32 });
        for workers in [1, 3, 4, 31, 32, 127, 256] {
            let mut hits = [[0u8; 32]; 64];
            for worker in 0..workers {
                let mut spans = [crate::Span::default(); 64];
                let mut groups = [64; 64];
                let n = unsafe {
                    qrox_group_plan(
                        512,
                        tokens,
                        worker,
                        workers,
                        ids.as_ptr(),
                        spans.as_mut_ptr(),
                        groups.as_mut_ptr(),
                    )
                };
                for (span, mut rest) in spans.iter().zip(groups).take(n as usize) {
                    let mut slot = span.slot;
                    let mut width = 1;
                    loop {
                        assert!(slot < tokens * 8 && width <= 4);
                        assert_eq!(ids[slot as usize], ids[span.slot as usize]);
                        for r in span.start / 16..span.end / 16 {
                            hits[slot as usize][r as usize] += 1;
                        }
                        if rest == 64 || rest == 0 {
                            break;
                        }
                        assert!(rest & 255 > slot && ids[slot as usize] >= 0);
                        slot = rest & 255;
                        rest >>= 8;
                        width += 1;
                    }
                }
            }
            assert!(hits[..tokens as usize * 8]
                .iter()
                .flatten()
                .all(|&n| n == 1));
        }
    }
}
