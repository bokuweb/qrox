//! Reuse activation scales across all rows assigned to this worker.
use super::{apply, batch_rows, Block};

fn valid(n: usize, k: usize) -> bool {
    n % 16 == 0 && matches!((k, n), (24, 1..=4096) | (128, 1..=768))
}

pub(super) unsafe fn job(w: *const u8, x: *const Block, y: *mut f32, n: usize, k: usize) -> bool {
    // Single-column K=128 regressed on streamed weights. Keep the caller’s
    // tile path for that case. A fifth column still needs its own tail.
    if k != 24 || !valid(n, k) {
        return false;
    }
    single_rows(w, x, y, n, k);
    true
}

unsafe fn single_rows(w: *const u8, x: *const Block, y: *mut f32, n: usize, k: usize) {
    // SAFETY: the caller owns n contiguous rows and one input vector.
    apply(
        core::slice::from_raw_parts(w, n * k * 17),
        core::slice::from_raw_parts(x, k),
        core::slice::from_raw_parts_mut(y, n),
        k * 17,
    );
}

pub(super) unsafe fn shared_job(
    w: *const u8,
    x: *const *const Block,
    y: *const *mut f32,
    n: usize,
    k: usize,
    cols: usize,
) -> bool {
    if !valid(n, k) || !(2..=8).contains(&cols) {
        return false;
    }
    // Wider groups measured slower on Apple Silicon. Handle the
    // remaining columns with the same kernels as a short group.
    for first in (0..cols).step_by(4) {
        let x = x.add(first);
        let y = y.add(first);
        macro_rules! run {
            ($n:literal) => {{
                let dst = *y.cast::<[*mut f32; $n]>();
                if k == 24 {
                    batch_rows::<$n, 24, true>(w, x, dst, n)
                } else {
                    batch_rows::<$n, 128, true>(w, x, dst, n)
                }
            }};
        }
        match cols - first {
            1 => {
                single_rows(w, *x, *y, n, k);
            }
            2 => run!(2),
            3 => run!(3),
            // first < cols. Avoid a panic dependency in the standalone object.
            _ => run!(4),
        }
    }
    true
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::{
        qrox_mxfp4_batch, qrox_nano_job, qrox_nano_shared_job, qrox_rust_mxfp4, Block,
    };
    use std::{hint::black_box, println, vec, vec::Vec};

    fn fixture(k: usize, n: usize) -> (Vec<u8>, Vec<Vec<Block>>) {
        let mut w = vec![0u8; n * k * 17];
        for (i, b) in w.chunks_exact_mut(17).enumerate() {
            b[0] = 115 + (i % 16) as u8;
            for (j, v) in b[1..].iter_mut().enumerate() {
                *v = (i * 71 + j * 149) as u8;
            }
        }
        let xs = (0..8)
            .map(|c| {
                (0..k)
                    .map(|i| Block {
                        scale: (0x2400u16 + ((c * 113 + i * 31) % 1024) as u16).to_le_bytes(),
                        values: core::array::from_fn(|j| (j * 31 + i * 83 + c * 59) as i8),
                    })
                    .collect()
            })
            .collect();
        (w, xs)
    }

    #[inline(never)]
    unsafe fn run(
        w: *const u8,
        x: *const *const Block,
        y: *const *mut f32,
        n: usize,
        k: usize,
        c: usize,
        wide: bool,
    ) {
        if wide && !(c == 1 && k == 128) {
            assert!(if c == 1 {
                qrox_nano_job(w, *x, *y, n, k)
            } else {
                qrox_nano_shared_job(w, x, y, n, k, c)
            });
            return;
        }
        let mut tmp = [0f32; 128];
        for r in (0..n).step_by(16) {
            let src = w.add(r * k * 17);
            // The old default ARM path handles at most four columns per group.
            for start in (0..c).step_by(4) {
                let c = (c - start).min(4);
                let x = x.add(start);
                let y = y.add(start);
                if c == 1 {
                    qrox_rust_mxfp4(src, *x, tmp.as_mut_ptr(), 16, k)
                } else {
                    qrox_mxfp4_batch(src, x, tmp.as_mut_ptr(), 16, k, c)
                }
                for i in 0..c {
                    core::ptr::copy_nonoverlapping(
                        tmp.as_ptr().add(i * 16),
                        (*y.add(i)).add(r),
                        16,
                    );
                }
            }
        }
    }

    #[test]
    fn direct_rows_match_tiles() {
        for k in [24, 128] {
            let (w, xs) = fixture(k, 98304 / k);
            let x = xs.iter().map(|v| v.as_ptr()).collect::<Vec<_>>();
            for n in [16, 48, 98304 / k] {
                for c in 1..=8 {
                    let mut a = vec![vec![-1f32; n + 2]; 8];
                    let mut b = a.clone();
                    for (dst, wide) in [(&mut a, false), (&mut b, true)] {
                        let y = dst
                            .iter_mut()
                            .rev()
                            .map(|v| v[1..].as_mut_ptr())
                            .collect::<Vec<_>>();
                        unsafe { run(w.as_ptr(), x.as_ptr(), y.as_ptr(), n, k, c, wide) }
                    }
                    assert!(a
                        .iter()
                        .flatten()
                        .zip(b.iter().flatten())
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }

    #[test]
    fn refuse_invalid_jobs_before_writing() {
        let mut out = [1f32; 16];
        let y = out.as_mut_ptr();
        let null = core::ptr::null();
        unsafe {
            assert!(!qrox_nano_job(null, core::ptr::null(), y, 16, 128));
            for (n, k) in [(0, 24), (15, 24), (16, 0), (784, 128), (4112, 24)] {
                assert!(!qrox_nano_job(null, core::ptr::null(), y, n, k));
                assert!(!qrox_nano_shared_job(null, core::ptr::null(), &y, n, k, 2));
            }
            for c in [0, 1, 9, 16] {
                assert!(!qrox_nano_shared_job(
                    null,
                    core::ptr::null(),
                    &y,
                    16,
                    24,
                    c
                ));
            }
        }
        assert_eq!(out, [1.; 16]);
    }

    #[test]
    #[ignore = "ARM shared expert timing"]
    fn profile_direct_rows() {
        // Exclude time descheduled on a shared development host.
        #[cfg(target_os = "macos")]
        fn now() -> u64 {
            extern "C" {
                fn clock_gettime_nsec_np(clock: u32) -> u64;
            }
            unsafe { clock_gettime_nsec_np(16) } // CLOCK_THREAD_CPUTIME_ID
        }
        #[cfg(not(target_os = "macos"))]
        fn now() -> u64 {
            static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            START
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_nanos() as u64
        }
        for k in [24, 128] {
            let (w, xs) = fixture(k, 98304 / k);
            let x = xs.iter().map(|v| v.as_ptr()).collect::<Vec<_>>();
            let mut dst = vec![vec![0f32; 98304 / k]; 8];
            let y = dst.iter_mut().map(|v| v.as_mut_ptr()).collect::<Vec<_>>();
            for n in [32, 98304 / k] {
                for c in [1, 2, 3, 4, 5, 6, 7, 8] {
                    let mut ns = [[0; 13]; 2];
                    let reps = (98304 / k / n).max(1);
                    for r in 0..14 {
                        for m in [r % 2, 1 - r % 2] {
                            let t = now();
                            for _ in 0..reps {
                                unsafe {
                                    run(
                                        black_box(w.as_ptr()),
                                        x.as_ptr(),
                                        y.as_ptr(),
                                        n,
                                        k,
                                        c,
                                        m == 1,
                                    )
                                }
                            }
                            let dt = now() - t;
                            if r > 0 {
                                ns[m][r - 1] = dt;
                            }
                        }
                    }
                    let [a, b] = ns.map(|mut s| {
                        s.sort_unstable();
                        s[6] as f64 / (n * reps) as f64
                    });
                    println!(
                        "k={k} n={n} c={c} tile={a:.1} direct={b:.1} speedup={:.3}",
                        a / b
                    );
                }
            }
            // Stream distinct weights and replay the row boundaries for 32
            // workers sequentially. This measures CPU cost, not parallel wall time.
            let rows = 98304 / k;
            let (weights, _) = fixture(k, rows * 69);
            for hist in [
                [10, 0, 0, 0, 0, 0, 0, 0],
                [32, 10, 4, 1, 1, 0, 1, 0],
                [59, 9, 1, 0, 0, 0, 0, 0],
            ] {
                let counts: Vec<i64> = hist
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &n)| core::iter::repeat_n((i + 1) as i64, n))
                    .collect();
                let mut tasks = vec![0; counts.len()];
                super::super::expert_tasks(&counts, (rows / 16) as u32, 32, &mut tasks);
                let mut ns = [[0; 7]; 2];
                for round in 0..8 {
                    for mode in [round % 2, 1 - round % 2] {
                        let t = now();
                        for (expert, (&c, &parts)) in counts.iter().zip(&tasks).enumerate() {
                            let parts = parts as usize;
                            for j in 0..parts {
                                let begin = 16 * (j * (rows / 16) / parts);
                                let end = 16 * ((j + 1) * (rows / 16) / parts);
                                let w = &weights[(expert * rows + begin) * k * 17..];
                                unsafe {
                                    run(
                                        black_box(w.as_ptr()),
                                        x.as_ptr(),
                                        y.as_ptr(),
                                        end - begin,
                                        k,
                                        c as usize,
                                        mode == 1,
                                    )
                                }
                            }
                        }
                        let elapsed = now() - t;
                        if round > 0 {
                            ns[mode][round - 1] = elapsed;
                        }
                    }
                }
                let [a, b] = ns.map(|mut v| {
                    v.sort_unstable();
                    v[3] as f64 / 1e6
                });
                println!(
                    "stream k={k} experts={} tile_ms={a:.3} direct_ms={b:.3} speedup={:.3}",
                    counts.len(),
                    a / b
                );
            }
        }
    }
}
