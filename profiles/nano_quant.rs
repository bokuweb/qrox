//! Standalone microbenchmark linked to the local ggml CPU library.
//! See profiles/nano.md for invocation. No GGUF model is needed.
use std::{sync::Barrier, thread, time::Instant};
extern "C" {
    fn quantize_row_q8_0(x: *const f32, d: *mut u8, k: i64);
}
fn main() {
    const N: usize = 4;
    for tokens in [8, 512] {
        for (k, cols) in [(768, 1), (4096, 10)] {
            let rows = cols * tokens;
            let input: Vec<f32> = (0..rows * k)
                .map(|i| ((i * 17 % 137) as f32 - 68.) / 71.)
                .collect();
            let stride = k / 32 * 34;
            let mut dst = vec![0u8; rows * stride];
            // The allocation outlives the worker scope. Both schedules assign each
            // row to exactly one worker. Only the coordinator touches the output
            // between iterations, before it releases the workers at the first barrier.
            let base = dst.as_mut_ptr().expose_provenance();
            let mut expected = dst.clone();
            for row in 0..rows {
                unsafe {
                    quantize_row_q8_0(
                        input.as_ptr().add(k * row),
                        expected.as_mut_ptr().add(stride * row),
                        k as i64,
                    );
                }
            }
            let sync = Barrier::new(N + 1);
            let mut t = [vec![], vec![]];
            thread::scope(|scope| {
                for id in 0..N {
                    let (s, x) = (&sync, &input);
                    scope.spawn(move || {
                        let quant = |row: usize| unsafe {
                            quantize_row_q8_0(
                                x.as_ptr().add(k * row),
                                std::ptr::with_exposed_provenance_mut::<u8>(base).add(stride * row),
                                k as i64,
                            )
                        };
                        for r in 0..34 {
                            for mode in [r % 2, 1 - r % 2] {
                                s.wait();
                                if mode == 0 {
                                    for i in 0..tokens {
                                        for j in (id..cols).step_by(N) {
                                            quant(i * cols + j)
                                        }
                                    }
                                } else {
                                    for row in rows * id / N..rows * (id + 1) / N {
                                        quant(row)
                                    }
                                }
                                s.wait();
                            }
                        }
                    });
                }
                for r in 0..34 {
                    for mode in [r % 2, 1 - r % 2] {
                        if r == 0 {
                            unsafe {
                                std::ptr::write_bytes(
                                    std::ptr::with_exposed_provenance_mut::<u8>(base),
                                    0,
                                    rows * stride,
                                )
                            }
                        }
                        let start = Instant::now();
                        sync.wait();
                        sync.wait();
                        if r == 0 {
                            assert_eq!(
                                unsafe {
                                    std::slice::from_raw_parts(
                                        std::ptr::with_exposed_provenance::<u8>(base),
                                        rows * stride,
                                    )
                                },
                                expected.as_slice()
                            )
                        }
                        if r >= 5 {
                            t[mode].push(start.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                }
            });
            let [a, b] = t.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[14]
            });
            println!(
                "tokens={tokens} k={k} old={a:.2} new={b:.2} us ratio={:.2}",
                a / b
            );
        }
    }
}
