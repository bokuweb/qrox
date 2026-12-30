#![no_std]

pub mod expert;
mod grammar;
pub mod iq4;
pub mod mxfp4;
pub mod nano_copy;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
mod nano_gdp;
pub mod q45;
pub mod q6;
pub mod q8;
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Span {
    slot: u32,
    start: u32,
    end: u32,
}

/// Divide 8 routed experts per token into contiguous 16-float cache lines.
/// Each worker owns its activation scratch and needs no intra-op barrier.
///
/// # Safety
/// Caller provides space for 64 spans, exclusively owned by this worker.
#[no_mangle]
pub unsafe extern "C" fn qrox_plan(
    rows: u32,
    tokens: u32,
    worker: u32,
    workers: u32,
    out: *mut Span,
) -> u32 {
    if !matches!(rows, 512 | 1024 | 2048)
        || !(1..=8).contains(&tokens)
        || workers == 0
        || workers > 256
        || worker >= workers
    {
        return 0;
    }
    let blocks = rows / 16;
    let total = blocks * 8 * tokens;
    let mut pos = total * worker / workers;
    let limit = total * (worker + 1) / workers;
    let mut n = 0;
    while pos < limit {
        let slot = pos / blocks;
        let base = slot * blocks;
        let next = limit.min(base + blocks);
        out.add(n).write(Span {
            slot,
            start: (pos - base) * 16,
            end: (next - base) * 16,
        });
        n += 1;
        pos = next;
    }
    n as u32
}

#[test]
fn every_row_once() {
    for rows in [512, 1024, 2048] {
        for tokens in 1..=8 {
            for workers in 1..=64 {
                let mut pos = 0;
                for worker in 0..workers {
                    let mut spans = [Span::default(); 64];
                    let n = unsafe { qrox_plan(rows, tokens, worker, workers, spans.as_mut_ptr()) };
                    let before = pos;
                    for s in &spans[..n as usize] {
                        assert_eq!(s.slot * rows + s.start, pos);
                        assert!(s.start < s.end && s.end <= rows);
                        assert_eq!(s.end % 16, 0);
                        pos += s.end - s.start;
                    }
                    assert!(((pos - before) * workers).abs_diff(rows * 8 * tokens) < 16 * workers);
                }
                assert_eq!(pos, rows * 8 * tokens);
            }
        }
    }
}
