//! Partition the concatenated tiles of equal-width experts. At most two
//! expert boundaries per width cut a worker's contiguous interval.
#[repr(C)]
#[derive(Default, Copy, Clone)]
pub(super) struct Span {
    pub expert: u32,
    pub start: u16,
    pub end: u16,
}

/// # Safety
/// counts has len initialized i64 entries. out has exclusive room for 80
/// spans. A negative result requests the original per-expert partition.
#[no_mangle]
pub(super) unsafe extern "C" fn qrox_nano_route(
    counts: *const i64,
    len: usize,
    rows: usize,
    tid: usize,
    threads: usize,
    out: *mut Span,
) -> i32 {
    if len > 4096 || !matches!(rows, 768 | 4096) || threads == 0 || threads > 4096 || tid >= threads
    {
        return -1;
    }
    let counts = core::slice::from_raw_parts(counts, len);
    let tiles = rows / 16;
    let mut sizes = [0usize; 9];
    let mut active = 0;
    for &c in counts {
        if c == 0 {
            continue;
        }
        if !(1..=8).contains(&c) || active >= 80 {
            return -1;
        }
        sizes[c as usize] += tiles;
        active += 1;
    }
    let mut left = [0; 9];
    let mut right = [0; 9];
    for i in 1..=8 {
        left[i] = sizes[i] * tid / threads;
        right[i] = sizes[i] * (tid + 1) / threads;
    }
    let mut n = 0;
    for (expert, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let i = c as usize;
        if i >= left.len() {
            return -1;
        }
        let start = left[i].min(tiles);
        let end = right[i].min(tiles);
        left[i] -= start;
        right[i] -= end;
        if start < end {
            out.add(n).write(Span {
                expert: expert as u32,
                start: (start * 16) as u16,
                end: (end * 16) as u16,
            });
            n += 1;
        }
    }
    n as i32
}

#[test]
fn coverage() {
    let mut spans = [Span::default(); 80];
    for rows in [768, 4096] {
        for threads in [1, 2, 3, 4, 7, 16, 32, 48, 64, 96] {
            for counts in [
                core::array::from_fn::<_, 256, _>(|i| if i % 25 == 1 && i < 250 { 1 } else { 0 }),
                core::array::from_fn(|i| {
                    if i % 3 == 0 && i < 240 {
                        1 + (i % 8) as i64
                    } else {
                        0
                    }
                }),
                [0; 256],
            ] {
                let mut next = [0; 256];
                for tid in 0..threads {
                    let n = unsafe {
                        qrox_nano_route(
                            counts.as_ptr(),
                            counts.len(),
                            rows,
                            tid,
                            threads,
                            spans.as_mut_ptr(),
                        )
                    };
                    assert!((0..=80).contains(&n));
                    let mut assigned = [0usize; 9];
                    for s in &spans[..n as usize] {
                        let id = s.expert as usize;
                        assert!(counts[id] > 0 && s.end > s.start && s.end % 16 == 0);
                        assert_eq!(s.start, next[id]);
                        next[id] = s.end;
                        assigned[counts[id] as usize] += (s.end - s.start) as usize / 16;
                    }
                    for width in 1..=8 {
                        let total =
                            counts.iter().filter(|&&x| x == width as i64).count() * rows / 16;
                        assert!(
                            (total / threads..=total.div_ceil(threads)).contains(&assigned[width])
                        );
                    }
                }
                assert_eq!(next, counts.map(|n| if n == 0 { 0 } else { rows as u16 }));
            }
        }
    }
    for bad in [&[1i64; 81][..], &[-1], &[9]] {
        assert_eq!(
            unsafe { qrox_nano_route(bad.as_ptr(), bad.len(), 768, 0, 32, spans.as_mut_ptr()) },
            -1
        );
    }
}
