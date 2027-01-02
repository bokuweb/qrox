//! Split complete Q8 rows only inside the decoder's private worker pool.
use qrox::q8::{self, Block};
use rayon::prelude::*;
pub fn active() -> bool {
    rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}
fn split<T: Send, U: Sync>(
    w: &[Block],
    x: &[U],
    out: &mut [T],
    width: usize,
    kernel: fn(&[Block], &[U], &mut [T]) -> bool,
) -> bool {
    if w.len() < 32768 || !active() {
        return kernel(w, x, out);
    }
    if width.checked_mul(out.len()) != Some(w.len()) {
        return false;
    }
    // Bound task size for large projections. Smaller matrices keep their
    // existing grain to avoid adding work to every small decoder operation.
    let tasks = if w.len() >= 262144 { Q8_TASKS.get() } else { 2 };
    let chunk = out
        .len()
        .div_ceil(rayon::current_num_threads() * tasks)
        .next_multiple_of(8);
    if w.len() >= 262144 && tasks > 1 && Q8_GUIDED.get() {
        let stripe = out.len().div_ceil(rayon::current_num_threads()).next_multiple_of(8);
        return out.par_chunks_mut(stripe).enumerate().all(|(i, dst)| {
            let start = i * stripe * width;
            guided(&w[start..start + dst.len() * width], x, dst, width, chunk, kernel)
        });
    }
    out.par_chunks_mut(chunk).enumerate().all(|(i, dst)| {
        let start = i * chunk * width;
        kernel(&w[start..start + dst.len() * width], x, dst)
    })
}

// Offer a smaller range to idle workers only once the previous one has been
// stolen. Keeping the left half contiguous preserves the weight read stream.
fn guided<T: Send, U: Sync>(
    w: &[Block],
    x: &[U],
    out: &mut [T],
    width: usize,
    grain: usize,
    kernel: fn(&[Block], &[U], &mut [T]) -> bool,
) -> bool {
    if out.len() <= grain || rayon_core::current_thread_has_pending_tasks() == Some(true) {
        return kernel(w, x, out);
    }
    let mid = (out.len() / 16).max(1) * 8;
    let (l, r) = out.split_at_mut(mid);
    let (wl, wr) = w.split_at(mid * width);
    let (a, b) = rayon::join(
        || guided(wl, x, l, width, grain, kernel),
        || guided(wr, x, r, width, grain, kernel),
    );
    a && b
}

#[test]
fn guided_projection_preserves_tail_rows_and_inactive_columns() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let rows = 4099;
    let width = 64;
    let w: Vec<_> = (0..rows * width)
        .map(|i| Block {
            scale: 0x3400u16.to_le_bytes(),
            values: core::array::from_fn(|j| (i * 19 + j * 5) as i8),
        })
        .collect();
    for live in [2, 3] {
        let x = &w[1..1 + live * width];
        let mut expected = vec![[42.; 6]; rows];
        let kernel = if live == 2 {
            q8::matvec_prefix::<2, 6>
        } else {
            q8::matvec_prefix::<3, 6>
        };
        assert!(kernel(&w, x, &mut expected));
        pool.install(|| {
            Q8_GUIDED.set(true);
            for tasks in [2, 8, 16] {
                Q8_TASKS.set(tasks);
                let mut actual = vec![[42.; 6]; rows];
                assert!(split(&w, x, &mut actual, width, kernel));
                assert_eq!(actual, expected);
                assert!(!split(&w[1..], x, &mut actual, width, kernel));
            }
        });
    }
}

// Indexed by the number of positions minus two.
pub fn tail_policy(value: &str, vnni: bool) -> Option<[usize; 4]> {
    match value {
        "0" => Some([0; 4]),
        "ymm" if vnni => Some([5, 0, 0, 0]),
        "zmm" if vnni => Some([4, 0, 0, 0]),
        "auto" if vnni => Some([0, 2, 0, 0]),
        "2" if vnni => Some([2; 4]),
        "3" if vnni => Some([3; 4]),
        _ => None,
    }
}
#[test]
fn short_projection_policy() {
    assert_eq!(tail_policy("auto", true), Some([0, 2, 0, 0]));
    assert_eq!(tail_policy("0", false), Some([0; 4]));
    for mode in ["auto", "2", "3", "zmm", "ymm"] {
        assert_eq!(tail_policy(mode, false), None);
    }
    assert_eq!(tail_policy("4", true), None);
}
pub fn mtp_projection(w: &[Block], x: &[Block], out: &mut [[f32; 4]]) -> bool {
    split(w, x, out, 128, q8::mtp_projection)
}

pub fn matvec_tail<const N: usize>(w: &[Block], x: &[Block], out: &mut [[f32; N]]) -> bool {
    assert!((2..=5).contains(&N));
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    if w.len() >= 32768 {
        let rows = TAIL_ROWS.get()[N - 2];
        if rows != 0 {
            return packed_columns(w, x, out, rows);
        }
    }
    if N == 2 && x.len() == 512 && matches!(out.len(), 256 | 260) && MIX_PAIR_SCALES.get() {
        let Some(pair) = q8::PrefixPair::<256>::prepare(x) else { return false };
        return split(w, &[pair], out, 256, q8::PrefixPair::project);
    }
    split(w, x, out, x.len() / N, q8::matvec_columns)
}
pub fn matvec(w: &[Block], x: &[Block], out: &mut [f32]) -> bool {
    if w.len() >= 262144 && (PACK_SINGLE.get() || SINGLE_PAIRS.get()) {
        let packed = x.iter().map(q8::Single::pack).collect::<Vec<_>>();
        let kernel = prepared_kernel();
        return split(w, &packed, out, x.len(), kernel);
    }
    split(w, x, out, x.len(), single_kernel())
}
fn prepared_kernel() -> fn(&[Block], &[q8::Single], &mut [f32]) -> bool {
    if SINGLE_PAIRS.get() && GROUP_SCALES.get() {
        q8::single_pairs_scales
    } else if SINGLE_PAIRS.get() {
        q8::single_pairs
    } else {
        packed_kernel(SINGLE_ROWS.get())
    }
}
fn packed_kernel(rows: usize) -> fn(&[Block], &[q8::Single], &mut [f32]) -> bool {
    match rows {
        2 => q8::single_rows::<2>,
        8 => q8::single_rows::<8>,
        12 => q8::single_rows::<12>,
        16 => q8::single_rows::<16>,
        _ => q8::single_rows::<4>,
    }
}
pub(super) fn single_kernel() -> fn(&[Block], &[Block], &mut [f32]) -> bool {
    match SINGLE_ROWS.get() {
        2 => q8::matvec_rows::<2>,
        8 => q8::matvec_rows::<8>,
        12 => q8::matvec_rows::<12>,
        16 => q8::matvec_rows::<16>,
        _ => q8::matvec,
    }
}
thread_local! {
    pub static GDN_ALIGN6: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static VERIFY_ROWS: std::cell::Cell<usize> = const {std::cell::Cell::new(64)};
    pub static GDN_PAIR_ROWS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub static PREFIX_UNROLL: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PREFIX_FIXED_SCALES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PREFIX_SCALES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static MIX_PAIR_SCALES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PACK_LONG_CALLS: std::cell::Cell<[usize; 2]> = const {std::cell::Cell::new([0; 2])};
    pub static PACK_LONG: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PACK_PREFIX: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static GDN_PREFIX: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static TAIL_ROWS: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
    #[cfg(test)]
    static HEAD_ROWS: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
    pub static Q8_GUIDED: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static Q8_TASKS: std::cell::Cell<usize> = const {std::cell::Cell::new(2)};
    pub static GROUP_SCALES: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static SINGLE_PAIRS: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PROFILE_REJECT: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    static REJECT_ORDER: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub static COMPACT_REJECT: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static PACK_SINGLE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub static SINGLE_ROWS: std::cell::Cell<usize> = const {std::cell::Cell::new(4)};
    pub static GDN_ZMM4: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    #[cfg(test)]
    pub static BIAS6: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub static EXPAND_Q8: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub static PACK_MIN_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
pub mod vnni {
    use super::*;
    use std::time::Instant;
    thread_local! {
        pub static SHAPES: std::cell::Cell<Option<[usize;3]>> = const { std::cell::Cell::new(None) };
        pub static ZMM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub fn head16(w: &[q8::Head16], x: &[Block]) -> std::io::Result<u64> {
        score_panels(w, x, q8::Head16::score)
    }

    pub fn head_lanes(w: &[q8::Lanes<64>], x: &[Block]) -> std::io::Result<u64> {
        score_panels(w, x, q8::Lanes::score)
    }

    fn score_panels<T: Sync>(
        w: &[T],
        x: &[Block],
        score: impl Fn(&T, &[q8::Single; 64], &mut [f32; 16]) + Sync,
    ) -> std::io::Result<u64> {
        if x.len() != 64 {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let input = std::array::from_fn(|i| q8::Single::pack(&x[i]));
        let [id] = reduce_scores::<1, 256>(w.len() * 16, |start, rows| {
            let dst = rows.as_flattened_mut().as_chunks_mut::<16>().0;
            for (panel, y) in w[start / 16..].iter().zip(dst) {
                score(panel, &input, y);
            }
            true
        })?;
        Ok(id)
    }

    pub fn lanes_two(w: &[q8::Lanes<64>], x: &[Block]) -> std::io::Result<[u64; 2]> {
        if x.len() != 128 {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let input =
            std::array::from_fn(|c| std::array::from_fn(|i| q8::Single::pack(&x[c * 64 + i])));
        reduce_scores::<2, 256>(w.len() * 16, |start, rows| {
            for (panel, y) in w[start / 16..].iter().zip(rows.as_chunks_mut::<16>().0) {
                panel.score2(&input, y);
            }
            true
        })
    }

    pub fn panel_two(w: &[q8::Head16], x: &[Block]) -> std::io::Result<[u64; 2]> {
        if x.len() != 128 {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let input =
            std::array::from_fn(|i| std::array::from_fn(|c| q8::Single::pack(&x[c * 64 + i])));
        reduce_scores::<2, 256>(w.len() * 16, |start, rows| {
            for (panel, y) in w[start / 16..].iter().zip(rows.as_chunks_mut::<16>().0) {
                panel.score2(&input, y);
            }
            true
        })
    }

    // Each 34 KiB panel is read for all groups before advancing to the
    // next 16 vocabulary rows. Columns keep their original order.
    // Each decoder runs inside its own pool. Sample actual requests, never
    // replay the vocabulary projection just to choose its tile size.
    #[derive(Clone, Copy, Default)]
    struct HeadTiming {
        calls: usize,
        times: [[u64; 4]; 2],
        wide: bool,
    }
    impl HeadTiming {
        fn next(&self) -> bool {
            if self.calls >= 10 {
                self.wide
            } else {
                matches!(self.calls, 1 | 3 | 4 | 7 | 8)
            }
        }

        fn record(&mut self, ns: u64) {
            let mode = self.next() as usize;
            if (2..10).contains(&self.calls) {
                self.times[mode][(self.calls - 2) / 2] = ns;
            }
            self.calls += 1;
            if self.calls == 10 {
                let [old, wide] = self.times.map(|mut t| {
                    t.sort_unstable();
                    t[1] as u128 + t[2] as u128
                });
                self.wide = wide * 100 < old * 98;
            }
        }
    }
    thread_local! {
        static HEAD_TIMES: [std::cell::Cell<HeadTiming>; 12] = Default::default();
    }

    pub fn panel_head<const N: usize>(w: &[q8::Head16], x: &[Block]) -> std::io::Result<[u64; N]> {
        if !matches!(N, 6 | 12 | 18 | 24 | 30 | 36 | 72) {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        HEAD_TIMES.with(|slots| {
            let slot = &slots[(N - 1) / 6];
            let mut trial = slot.get();
            let start = (trial.calls < 10).then(Instant::now);
            let ids = if trial.next() {
                panel_chunk::<N, 64, 2, 6>(w, x)?
            } else {
                panel_chunk::<N, 16, 4, 3>(w, x)?
            };
            if let Some(t) = start {
                trial.record(t.elapsed().as_nanos() as u64);
                slot.set(trial);
            }
            Ok(ids)
        })
    }
    fn panel_chunk<const N: usize, const K: usize, const P: usize, const C: usize>(
        w: &[q8::Head16],
        x: &[Block],
    ) -> std::io::Result<[u64; N]> {
        if !matches!(N, 6 | 12 | 18 | 24 | 30 | 36 | 72) || x.len() != 64 * N {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let groups: Vec<[[q8::Single; 6]; 64]> = x
            .chunks_exact(6 * 64)
            .map(|chunk| {
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| q8::Single::pack(&chunk[j * 64 + i]))
                })
            })
            .collect();
        reduce_scores::<N, 64>(w.len() * 16, |start, rows| {
            for (p, dst) in w[start / 16..].iter().zip(rows.chunks_exact_mut(16)) {
                let mut scores = [[0.; 6]; 16];
                for (g, cols) in groups.iter().enumerate() {
                    p.score6_tile::<P, K, C>(cols, &mut scores);
                    for (y, v) in dst.iter_mut().zip(&scores) {
                        y[6 * g..6 * g + 6].copy_from_slice(v);
                    }
                }
            }
            true
        })
    }

    // Probe existing panels in vocabulary order. A compact probe includes
    // the neighbors of draft IDs to avoid copying or unpacking any weights.
    pub fn panel_probe<const N: usize>(
        w: &[q8::Head16],
        x: &[Block],
        draft: &[u64],
        compact: bool,
    ) -> std::io::Result<usize> {
        if !matches!(N, 6 | 12 | 18 | 24 | 30 | 36 | 72)
            || w.len() <= 192
            || x.len() != N * 64
            || draft.len() != N - 1
        {
            return Ok(N);
        }
        let limit = if N == 6 { 2 } else { (N - 6).min(36) };
        let mut panels: Vec<_> = (0..if compact { 8 } else { 192 }).collect();
        if compact {
            for &id in draft {
                if id / 16 >= w.len() as u64 {
                    return Ok(N);
                }
                panels.push(id as usize / 16);
            }
            panels.sort_unstable();
            panels.dedup();
        }
        for base in (0..limit).step_by(6) {
            let candidates = &draft[base..limit.min(base + 6)];
            if !compact && candidates.iter().all(|&id| id >= 3072) {
                continue;
            }
            let input = std::array::from_fn(|k| {
                std::array::from_fn(|c| q8::Single::pack(&x[(base + c) * 64 + k]))
            });
            let hints = reduce_scores::<6, 64>(panels.len() * 16, |start, rows| {
                for (&p, y) in panels[start / 16..]
                    .iter()
                    .zip(rows.as_chunks_mut::<16>().0)
                {
                    w[p].score6::<2>(&input, y);
                }
                true
            })?;
            for (i, (&id, hint)) in candidates.iter().zip(hints).enumerate() {
                let actual = panels[hint as usize / 16] * 16 + hint as usize % 16;
                if (compact || id < 3072) && id != actual as u64 {
                    return Ok(probe_end(base + i));
                }
            }
        }
        Ok(N)
    }

    #[test]
    fn probe_panel_boundaries() {
        let zero = Block {
            scale: [0, 0x3c],
            values: [0; 32],
        };
        let blocks = vec![zero; 16 * 64];
        let panels = (0..194)
            .map(|_| q8::Head16::pack(&blocks))
            .collect::<Vec<_>>();
        let x = vec![zero; 72 * 64];
        for compact in [true, false] {
            for (miss, stop) in [
                (0, 2),
                (1, 2),
                (2, 6),
                (5, 6),
                (6, 12),
                (13, 18),
                (35, 36),
                (36, 72),
            ] {
                let mut draft = [0; 71];
                draft[miss] = 1;
                assert_eq!(
                    panel_probe::<72>(&panels, &x, &draft, compact).unwrap(),
                    stop
                );
            }
            for miss in 0..=5 {
                let mut draft = [0; 5];
                if miss < 5 {
                    draft[miss] = 1;
                }
                assert_eq!(
                    panel_probe::<6>(&panels, &x[..384], &draft, compact).unwrap(),
                    if miss < 2 { 2 } else { 6 }
                );
            }
            let mut draft = [0; 11];
            draft[1] = 3080;
            assert_eq!(
                panel_probe::<12>(&panels, &x[..12 * 64], &draft, compact).unwrap(),
                if compact { 2 } else { 12 }
            );
            draft[1] = u64::MAX;
            assert_eq!(
                panel_probe::<12>(&panels, &x[..12 * 64], &draft, compact).unwrap(),
                12
            );
        }
    }

    #[cfg(test)]
    pub(super) fn profile_probe_panels(
        w: &[Block],
        x: &[Block],
        gold: &[u64; 36],
        base: usize,
        compact: bool,
    ) {
        let panels = w
            .par_chunks_exact(16 * 64)
            .map(q8::Head16::pack)
            .collect::<Vec<_>>();
        if std::env::var_os("QROX_PROFILE_PROBE6").is_some() {
            super::measure_probe_six(
                "panels",
                base,
                gold,
                |draft| panel_probe::<6>(&panels, &x[..384], draft, compact).unwrap(),
                || panel_two(&panels, &x[..128]).unwrap(),
                || panel_head::<6>(&panels, &x[..384]).unwrap(),
            );
            return;
        }
        for _ in 0..10 {
            assert_eq!(panel_head::<36>(&panels, x).unwrap(), *gold);
            assert_eq!(
                panel_head::<18>(&panels, &x[..18 * 64]).unwrap(),
                gold[..18]
            );
        }
        for miss in [0, 13, 35] {
            let mut draft = gold[..35].to_vec();
            if miss < 35 {
                if compact {
                    draft[34] = gold[miss];
                }
                draft[miss] = base as u64 + (gold[miss] + 1 - base as u64) % 3072;
            }
            let mut times = [vec![], vec![]];
            for rep in 0..8 {
                for i in 0..2 {
                    let m = (i + rep) % 2;
                    let start = std::time::Instant::now();
                    let stop = if m == 0 {
                        36
                    } else {
                        panel_probe::<36>(&panels, x, &draft, compact).unwrap()
                    };
                    let ids = match stop {
                        2 => panel_two(&panels, &x[..128]).unwrap().to_vec(),
                        6 => panel_head::<6>(&panels, &x[..6 * 64]).unwrap().to_vec(),
                        18 => panel_head::<18>(&panels, &x[..18 * 64]).unwrap().to_vec(),
                        36 => panel_head::<36>(&panels, x).unwrap().to_vec(),
                        _ => panic!("unexpected stop {stop}"),
                    };
                    if rep > 0 {
                        times[m].push(start.elapsed().as_micros());
                    }
                    assert_eq!(ids, gold[..stop]);
                    assert_eq!(
                        stop,
                        if m == 0 {
                            36
                        } else if miss < 2 {
                            2
                        } else {
                            (miss / 6 + 1) * 6
                        }
                    );
                }
            }
            let [a, b] = times.map(|mut t| {
                t.sort();
                t[3]
            });
            println!("panel_probe36 compact={compact} miss={miss} full_us={a} probe_us={b} speedup={:.3}",a as f64/b as f64);
        }
    }

    pub(crate) fn panel_draft<const N: usize>(
        score: fn(&q8::Head16, &[[q8::Single; N]; 64], &mut [[f32; N]; 16]),
        w: &[q8::Head16],
        x: &[Block],
        pages: Option<&[usize]>,
    ) -> std::io::Result<super::DraftScores> {
        const { assert!(N == 5 || N == 6) }
        if x.len() != 6 * 64 {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let cols: [[q8::Single; N]; 64] = std::array::from_fn(|i| {
            std::array::from_fn(|j| q8::Single::pack(&x[(6 - N + j) * 64 + i]))
        });
        super::shortlist_rows::<N>(w.len() * 16, pages, |id, rows| {
            // Both full scans and vocabulary pages start on panel boundaries.
            if id % 16 != 0 || rows.len() % 16 != 0 {
                return false;
            }
            for (panel, dst) in w[id / 16..].iter().zip(rows.chunks_exact_mut(16)) {
                score(panel, &cols, dst.try_into().unwrap());
            }
            true
        })
    }

    #[test]
    fn panel_head_timing() {
        for (wide, expected) in [(90, true), (99, false), (130, false)] {
            let mut trial = HeadTiming::default();
            for i in 0..10 {
                let ns = if i < 2 || i == 4 {
                    5000
                } else if trial.next() {
                    wide
                } else {
                    100
                };
                trial.record(ns);
            }
            assert_eq!(trial.times, [[100; 4], [wide, 5000, wide, wide]]);
            assert_eq!(trial.next(), expected);
        }
    }

    #[test]
    #[ignore]
    fn profile_dflash_panel_head() {
        let mut seed = 93u32;
        let mut make = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut block = || Block {
            scale: [make(), 0x26],
            values: std::array::from_fn(|_| make() as i8),
        };
        let panels = (0..248320 / 16)
            .map(|_| {
                let rows = (0..16 * 64).map(|_| block()).collect::<Vec<_>>();
                q8::Head16::pack(&rows)
            })
            .collect::<Vec<_>>();
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        for round in 0..7 {
            let x = (0..384).map(|_| block()).collect::<Vec<_>>();
            let mut expected = None;
            for n in [6, 5, 5, 6] {
                let start = std::time::Instant::now();
                let result = pool.install(|| match n {
                    5 => panel_draft(q8::Head16::score5, &panels, &x, None),
                    _ => panel_draft(q8::Head16::score6_tile::<4, 16, 3>, &panels, &x, None),
                });
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let bits = result
                    .unwrap()
                    .map(|row| row.map(|(s, id)| (s.to_bits(), id)));
                assert_eq!(*expected.get_or_insert(bits), bits);
                eprintln!(
                    "head5_ms={ms:.3} round={round} n={n} threads={}",
                    pool.current_num_threads()
                );
            }
        }
    }

    #[test]
    fn panel_head_matches_raw() {
        let mut seed = 93u32;
        let mut make = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut blocks = (0..80 * 64)
            .map(|_| Block {
                scale: [make(), 0x26],
                values: std::array::from_fn(|_| make() as i8),
            })
            .collect::<Vec<_>>();
        for ties in [false, true] {
            if ties {
                for b in &mut blocks {
                    b.values.fill(0);
                }
            }
            let panels = blocks
                .chunks_exact(16 * 64)
                .map(q8::Head16::pack)
                .collect::<Vec<_>>();
            let x = &blocks[33..][..72 * 64];
            let input =
                std::array::from_fn(|k| std::array::from_fn(|c| q8::Single::pack(&x[c * 64 + k])));
            assert!(panel_two(&panels, &x[..127]).is_err());
            assert!(panel_two(&[], &x[..128]).is_err());
            assert_eq!(
                panel_two(&panels, &x[..128]).unwrap(),
                greedy::<2>(&blocks, &x[..128]).unwrap()
            );
            let pair =
                std::array::from_fn(|i| std::array::from_fn(|c| q8::Single::pack(&x[c * 64 + i])));
            for panel in &panels {
                let mut baseline = [[0.; 6]; 16];
                let mut trial = [[0.; 6]; 16];
                panel.score6_chunked::<2, 16>(&input, &mut baseline);
                let mut two = [[0.; 2]; 16];
                panel.score2(&pair, &mut two);
                assert_eq!(
                    two.map(|r| r.map(f32::to_bits)),
                    baseline.map(|r| [r[0].to_bits(), r[1].to_bits()])
                );
                panel.score6_tile::<4, 16, 3>(&input, &mut trial);
                assert_eq!(
                    baseline.map(|r| r.map(f32::to_bits)),
                    trial.map(|r| r.map(f32::to_bits))
                );
                panel.score6_tile::<4, 64, 3>(&input, &mut trial);
                assert_eq!(
                    baseline.map(|r| r.map(f32::to_bits)),
                    trial.map(|r| r.map(f32::to_bits))
                );
            }
            for pages in [None, Some(&[0, 2][..]), Some(&[2][..])] {
                assert_eq!(
                    panel_draft(q8::Head16::score5, &panels, &x[..384], pages).unwrap(),
                    super::draft_top16(&blocks, &x[..384], pages).unwrap()
                );
                assert_eq!(
                    panel_draft(
                        q8::Head16::score6_tile::<4, 16, 3>,
                        &panels,
                        &x[..384],
                        pages
                    )
                    .unwrap(),
                    super::draft_top16(&blocks, &x[..384], pages).unwrap()
                );
            }
            assert!(panel_draft(
                q8::Head16::score6_tile::<4, 16, 3>,
                &panels,
                &x[..384],
                Some(&[3])
            )
            .is_err());
            let expected = x
                .chunks_exact(6 * 64)
                .flat_map(|input| greedy::<6>(&blocks, input).unwrap())
                .collect::<Vec<_>>();
            if ties {
                assert_eq!(expected, [0; 72]);
            }
            macro_rules! check {
                ($n:literal) => {
                    assert_eq!(
                        panel_chunk::<$n, 64, 4, 3>(&panels, &x[..$n * 64]).unwrap(),
                        expected[..$n]
                    );
                    assert_eq!(
                        panel_head::<$n>(&panels, &x[..$n * 64]).unwrap(),
                        expected[..$n]
                    );
                };
            }
            check!(6);
            check!(12);
            check!(18);
            check!(24);
            check!(30);
            check!(36);
            check!(72);
            assert!(panel_head::<6>(&panels, &x[..383]).is_err());
            assert!(panel_head::<6>(&[], &x[..384]).is_err());
            assert!(panel_head::<5>(&panels, &x[..320]).is_err());
        }
    }

    #[test]
    #[ignore = "synthetic 248320-row output layer"]
    fn profile_panel_head() {
        fn measure<const N: usize>(w: &[Block], panels: &[q8::Head16]) {
            let mut samples = [[0u128; 10]; 5];
            for rep in 0..12 {
                let x = &w[rep * 27 + 11..][..N * 64];
                let mut ids = [[0u64; N]; 5];
                for j in 0..5 {
                    let mode = (rep + j) % 5;
                    let start = Instant::now();
                    ids[mode] = if mode == 4 {
                        panel_chunk::<N, 64, 4, 3>(panels, x).unwrap()
                    } else if mode == 3 {
                        panel_chunk::<N, 16, 4, 3>(panels, x).unwrap()
                    } else if mode == 2 {
                        panel_chunk::<N, 16, 2, 6>(panels, x).unwrap()
                    } else if mode == 1 {
                        panel_chunk::<N, 64, 2, 6>(panels, x).unwrap()
                    } else if N == 6 {
                        greedy::<N>(w, x).unwrap()
                    } else {
                        verify_grouped::<N>(w, x, N >= 24).unwrap()
                    };
                    if rep >= 2 {
                        samples[mode][rep - 2] = start.elapsed().as_micros();
                    }
                }
                assert!(ids.iter().all(|i| i == &ids[0]));
            }
            let med = samples.map(|mut s| {
                s.sort_unstable();
                (s[4] + s[5]) / 2
            });
            let mut adaptive = [0; 10];
            for rep in 0..20 {
                let x = &w[(rep % 12) * 27 + 11..][..N * 64];
                let start = Instant::now();
                let ids = panel_head::<N>(panels, x).unwrap();
                let us = start.elapsed().as_micros();
                assert_eq!(ids, panel_chunk::<N, 16, 4, 3>(panels, x).unwrap());
                if rep >= 10 {
                    adaptive[rep - 10] = us;
                }
            }
            adaptive.sort_unstable();
            let chosen = HEAD_TIMES.with(|slots| slots[(N - 1) / 6].get().next());
            println!(
                "panel_head tuned N={N} k64={chosen} us={}",
                (adaptive[4] + adaptive[5]) / 2
            );
            println!(
                "panel_head N={N} raw/4x6k64/4x6k16/8x3k16/8x3k64 us={med:?} ratio={:.3} samples={samples:?}",
                med[0] as f64 / med[3] as f64
            );
        }
        let mut seed = 93u32;
        let mut make = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let w = (0..248320 * 64)
            .map(|_| Block {
                scale: [make(), 0x26],
                values: std::array::from_fn(|_| make() as i8),
            })
            .collect::<Vec<_>>();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(std::thread::available_parallelism().unwrap().get().min(32))
            .build()
            .unwrap();
        pool.install(|| {
            let zmm = prefer_zmm(&w);
            ZMM.set(zmm);
            let picks = tune_large(&w, zmm, true);
            LARGE.set(picks);
            PACK_MIN_ROWS.set(0);
            let start = Instant::now();
            let panels = w
                .par_chunks_exact(16 * 64)
                .map(q8::Head16::pack)
                .collect::<Vec<_>>();
            println!(
                "panel_head threads={} zmm={zmm} pack_ms={} bytes={}",
                rayon::current_num_threads(),
                start.elapsed().as_millis(),
                std::mem::size_of_val(panels.as_slice())
            );
            let mut times = [[0u128; 12]; 4];
            for rep in 0..16 {
                let x = &w[rep * 27 + 11..][..384];
                let mut ids = [[0; 2]; 4];
                for j in 0..4 {
                    let mode = (rep + j) % 4;
                    let start = Instant::now();
                    ids[mode] = match mode {
                        0 => panel_chunk::<6, 16, 4, 3>(&panels, x).unwrap()[..2]
                            .try_into()
                            .unwrap(),
                        1 => panel_chunk::<6, 64, 2, 6>(&panels, x).unwrap()[..2]
                            .try_into()
                            .unwrap(),
                        2 => greedy::<2>(&w, &x[..128]).unwrap(),
                        _ => panel_two(&panels, &x[..128]).unwrap(),
                    };
                    if rep >= 4 {
                        times[mode][rep - 4] = start.elapsed().as_micros();
                    }
                }
                assert!(ids.iter().all(|pair| pair == &ids[0]));
            }
            let med = times.map(|mut v| {
                v.sort_unstable();
                (v[5] + v[6]) / 2
            });
            println!("panel_head trimmed 8x3k16/4x6k64/raw2/panel2 us={med:?}");
            measure::<6>(&w, &panels);
            measure::<12>(&w, &panels);
            measure::<24>(&w, &panels);
            measure::<36>(&w, &panels);
        });
    }

    #[test]
    #[ignore = "synthetic full vocabulary with the decoder's tiled reduction"]
    fn profile_head16() {
        let mut seed = 318u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let w = (0..248320 * 64)
            .map(|_| Block {
                scale: [byte(), 0x21],
                values: std::array::from_fn(|_| byte() as i8),
            })
            .collect::<Vec<_>>();
        let (rows, _) = probe_rows(&w, false);
        let threads = std::thread::available_parallelism().unwrap().get().min(32);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.broadcast(|_| SINGLE_ROWS.set(rows));
        if std::env::var("QROX_PROFILE_HEAD_LANES").as_deref() == Ok("1") {
            let start = Instant::now();
            let panels: Vec<_> = w.chunks_exact(16 * 64).map(q8::Head16::pack).collect();
            let panel_ms = start.elapsed().as_millis();
            let start = Instant::now();
            let lanes: Vec<_> = panels.iter().map(q8::Lanes::transpose).collect();
            let transpose_ms = start.elapsed().as_millis();
            for width in [1, 2] {
                let mut times = [[0u128; 15]; 3];
                for rep in 0..18 {
                    let x = &w[rep * 64..][..64 * width];
                    let mut ids = [[0; 2]; 3];
                    for j in 0..3 {
                        let mode = (rep + j) % 3;
                        let start = Instant::now();
                        ids[mode] = pool.install(|| match (width, mode) {
                            (1, 0) => [greedy::<1>(&w, x).unwrap()[0], 0],
                            (1, 1) => [head16(&panels, x).unwrap(), 0],
                            (1, _) => [head_lanes(&lanes, x).unwrap(), 0],
                            (_, 0) => trimmed_greedy::<2>(&w, x).unwrap(),
                            (_, 1) => panel_two(&panels, x).unwrap(),
                            _ => lanes_two(&lanes, x).unwrap(),
                        });
                        if rep >= 3 {
                            times[mode][rep - 3] = start.elapsed().as_micros();
                        }
                    }
                    assert_eq!(ids, [ids[0]; 3]);
                }
                let med = times.map(|mut t| {
                    t.sort_unstable();
                    t[7]
                });
                println!("head_lanes width={width} threads={threads} rows={rows} panel_ms={panel_ms} transpose_ms={transpose_ms} raw_panel_lanes_us={med:?}");
            }
            return;
        }
        pool.install(|| run_profiles(&w, threads, rows));
    }
    #[cfg(test)]
    fn profile_grouped<const N: usize>(w: &[Block]) {
        let mut joint = [[0u128; 10]; 2];
        for rep in 0..12 {
            let x = &w[rep * N * 64..][..N * 64];
            let mut outputs = [[0; N]; 2];
            for j in 0..2 {
                let i = (rep + j) % 2;
                let now = Instant::now();
                outputs[i] = verify_grouped::<N>(w, x, i == 1).unwrap();
                if rep >= 2 {
                    joint[i][rep - 2] = now.elapsed().as_micros();
                }
            }
            assert_eq!(outputs[0], outputs[1]);
            for (group, expected) in x.chunks_exact(6 * 64).zip(outputs[1].chunks_exact(6)) {
                assert_eq!(greedy::<6>(w, group).unwrap(), expected);
            }
        }
        let med = joint.map(|mut v| {
            v.sort_unstable();
            (v[4] + v[5]) / 2
        });
        println!("joint{N}_default_stream6_us={med:?}");
    }
    #[cfg(test)]
    fn run_profiles(w: &[Block], threads: usize, rows: usize) {
        let zmm = prefer_zmm(w);
        ZMM.set(zmm);
        let quick = tune_large(w, zmm, false);
        assert!(quick[0].is_some() && quick[1].is_none() && quick[2].is_some());
        assert_eq!(LARGE.get(), [None; 3]);
        assert_eq!(PACK_MIN_ROWS.get(), usize::MAX);
        let picks = tune_large(w, zmm, true);
        assert!(!picks.contains(&None));
        PACK_MIN_ROWS.set(0);
        for (slot, (width, rows)) in LARGE_SHAPES.into_iter().enumerate() {
            let mut times = [[0u128; 12]; 2];
            let mut y = vec![[0.; 6]; rows.min(12288)];
            let mut reference = y.clone();
            for rep in 0..14 {
                let x = &w[rep * width * 6..][..width * 6];
                let mut ids = [[0; 6]; 2];
                for j in 0..2 {
                    let i = (rep + j) % 2;
                    LARGE.set(if i == 0 { [None; 3] } else { picks });
                    let now = Instant::now();
                    if slot != 1 {
                        assert!(matvec6(&w[..width * rows], x, &mut y));
                    } else {
                        ids[i] = greedy::<6>(w, x).unwrap();
                    }
                    let elapsed = now.elapsed().as_nanos();
                    if rep > 1 {
                        times[i][rep - 2] = elapsed;
                    }
                    if slot != 1 && j == 0 {
                        reference.copy_from_slice(&y)
                    }
                }
                assert_eq!(ids[0], ids[1]);
                assert_eq!(y, reference);
            }
            let t = times.map(|mut a| {
                a.sort_unstable();
                (a[5] + a[6]) / 2
            });
            println!(
                "large6_eval threads={threads} rows={rows} ns={t:?} speedup={:.3}",
                t[0] as f64 / t[1] as f64
            );
        }
        LARGE.set([None; 3]);
        profile_grouped::<12>(w);
        profile_grouped::<18>(w);
        profile_grouped::<24>(w);
        profile_grouped::<30>(w);
        profile_grouped::<36>(w);
        LARGE.set([None; 3]);
        let start = Instant::now();
        let stripes = w
            .par_chunks_exact(16 * 64)
            .map(q8::Head16::pack)
            .collect::<Vec<_>>();
        let pack_ms = start.elapsed().as_secs_f64() * 1e3;
        let mut samples = [[0u128; 12]; 2];
        for rep in 0..14 {
            let x = &w[rep * 64..(rep + 1) * 64];
            let mut ids = [0; 2];
            for j in 0..2 {
                let i = (j + rep) % 2;
                let start = Instant::now();
                ids[i] = if i == 0 {
                    greedy::<1>(w, x).unwrap()[0]
                } else {
                    head16(&stripes, x).unwrap()
                };
                if rep >= 2 {
                    samples[i][rep - 2] = start.elapsed().as_nanos();
                }
            }
            assert_eq!(ids[0], ids[1]);
        }
        let t = samples.map(|mut a| {
            a.sort_unstable();
            (a[5] + a[6]) / 2
        });
        println!("head16_tiled threads={threads} rows={rows} pack_ms={pack_ms:.2} ns={t:?} speedup={:.3}",t[0] as f64/t[1] as f64);
    }

    type SixKernel = fn(&[Block], &[q8::packed::Six], &mut [[f32; 6]]) -> bool;
    // GDN input, vocabulary (with argmax), GDN output. Width in Q8 blocks.
    pub(super) const LARGE_SHAPES: [(usize, usize); 3] = [(64, 12288), (64, 248320), (128, 2048)];
    thread_local! {
        pub static LARGE: std::cell::Cell<[Option<usize>;3]> = const {std::cell::Cell::new([None;3])};
    }
    pub(super) const LARGE_KERNELS: [SixKernel; 3] = [
        q8::packed::apply,
        q8::packed::apply512,
        q8::packed::apply512_rows::<2>,
    ];

    fn measure_large(w: &[Block], zmm: bool, head: bool) -> [Option<usize>; 3] {
        let start = Instant::now();
        let base = usize::from(zmm);
        let mut choices = [None; 3];
        assert_eq!(w.len(), 64 * 248320);
        for (slot, (width, rows)) in LARGE_SHAPES.into_iter().enumerate() {
            if slot == 1 && !head {
                continue;
            }
            let x = &w[..width * 6];
            let weights = &w[..width * rows];
            let count = if slot == 1 { 4 } else { 6 };
            let mut times = vec![[0u128; 5]; count];
            let mut y = vec![[0.; 6]; rows.min(12288)];
            let mut reference = y.clone();
            let mut ids = [0; 6];
            let mut got = [0; 6];
            for rep in 0..6 {
                for j in 0..count {
                    let mode = (rep + j) % count;
                    LARGE.set([Some(mode); 3]);
                    let now = Instant::now();
                    if slot != 1 {
                        assert!(matvec6(weights, x, &mut y));
                    } else {
                        match greedy::<6>(weights, x) {
                            Ok(v) => got = v,
                            Err(_) => return [None; 3],
                        }
                    }
                    let elapsed = now.elapsed().as_nanos();
                    if rep > 0 {
                        times[mode][rep - 1] = elapsed;
                    }
                    if slot != 1 {
                        if rep == 0 && j == 0 {
                            reference.copy_from_slice(&y)
                        } else if !y
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits))
                        {
                            return [None; 3];
                        }
                    } else {
                        if rep == 0 && j == 0 {
                            ids = got
                        } else if got != ids {
                            return [None; 3];
                        }
                    }
                }
            }
            let med = times
                .into_iter()
                .map(|mut s| {
                    s.sort_unstable();
                    s[2]
                })
                .collect::<Vec<_>>();
            let best = (0..count).min_by_key(|&i| med[i]).unwrap();
            let pick = if med[best] * 100 < med[base] * 97 {
                best
            } else {
                base
            };
            choices[slot] = Some(pick);
            println!(
                "large6 rows={rows} ns_ymm_zmm_zmm2_expanded_optional_zmm4_stream6={med:?} base={base} choice={pick}"
            );
        }
        println!(
            "large6_head={head} large6_probe_ms={:.2}",
            start.elapsed().as_secs_f64() * 1e3
        );
        choices
    }

    pub fn tune_large(w: &[Block], zmm: bool, head: bool) -> [Option<usize>; 3] {
        let old = LARGE.get();
        let min = PACK_MIN_ROWS.replace(0);
        let expanded = EXPAND_Q8.replace(false);
        let forced = GDN_ZMM4.replace(false);
        let choices = measure_large(w, zmm, head);
        GDN_ZMM4.set(forced);
        LARGE.set(old);
        PACK_MIN_ROWS.set(min);
        EXPAND_Q8.set(expanded);
        if choices[0].is_none() {
            eprintln!("large6 calibration failed, using default kernels");
        }
        choices
    }
    const SIX: [SixKernel; 5] = [
        q8::packed::apply,
        q8::packed::apply512,
        q8::packed::apply_rows::<2>,
        q8::packed::apply512_rows::<4>,
        q8::packed::apply512_pairs,
    ];

    pub fn select(width: usize) -> Option<SixKernel> {
        let slot = match width {
            8 => 0,
            128 => 1,
            256 => 2,
            _ => return None,
        };
        SHAPES.get().map(|choices| SIX[choices[slot]])
    }

    // Reinterpret a bounded sample as rows of each input width.
    pub fn probe_shapes(weights: &[Block], zmm: bool) -> [usize; 3] {
        let start = Instant::now();
        let base = usize::from(zmm);
        let choices = [8, 128, 256].map(|width| {
            let w = &weights[..65536];
            let x = q8::packed::pack(&w[..width * 6]).collect::<Vec<_>>();
            let mut y = vec![[0.; 6]; w.len() / width];
            let mut reference = y.clone();
            assert!(SIX[0](w, &x, &mut reference));
            let mut times = [[0u128; 5]; SIX.len()];
            let count = if width == 8 { SIX.len() } else { 4 };
            for round in 0..6 {
                for offset in 0..count {
                    let j = (round + offset) % count;
                    let now = Instant::now();
                    assert!(SIX[j](std::hint::black_box(w), &x, &mut y));
                    if round > 0 {
                        times[j][round - 1] = now.elapsed().as_nanos();
                    }
                    if !y
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits))
                    {
                        eprintln!("Q8 shape mismatch width={}, using YMM", width * 32);
                        return 0;
                    }
                }
            }
            let med = times.map(|mut v| {
                v.sort_unstable();
                v[2]
            });
            println!(
                "q8_width={} ns_ymm_zmm_ymm2_zmm4_pairs={:?}",
                width * 32,
                &med[..count]
            );
            let best = (0..count).min_by_key(|&j| med[j]).unwrap();
            if med[best] * 100 < med[base] * 97 {
                best
            } else {
                base
            }
        });
        println!(
            "q8_shapes_ms={:.3} choices={choices:?}",
            start.elapsed().as_secs_f64() * 1000.
        );
        choices
    }

    #[test]
    fn shape_dispatch() {
        SHAPES.set(Some([4, 3, 0]));
        for (width, idx) in [(8, 4), (128, 3), (256, 0)] {
            assert!(std::ptr::fn_addr_eq(select(width).unwrap(), SIX[idx]));
        }
        assert!(select(64).is_none());
        SHAPES.set(None);
        assert!(select(8).is_none());
    }

    #[test]
    fn calibrate_and_split() {
        let w = (0..64 * 1024)
            .map(|i| Block {
                scale: (0x2800 + (i % 1024) as u16).to_le_bytes(),
                values: std::array::from_fn(|j| ((i * 31 + j * 37) % 256) as i8),
            })
            .collect::<Vec<_>>();
        let zmm = prefer_zmm(&w);
        let shapes = probe_shapes(&w, zmm);
        let (rows, pack) = probe_rows(&w, true);
        assert!(matches!(rows, 4 | 8 | 12 | 16));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.broadcast(|_| {
            PACK_MIN_ROWS.set(0);
            SHAPES.set(Some(shapes));
            ZMM.set(zmm);
            SINGLE_ROWS.set(rows);
            PACK_SINGLE.set(pack);
        });
        let mut want = vec![[0.; 6]; 1024];
        assert!(q8::matvec6(&w, &w[..384], &mut want));
        pool.install(|| {
            for width in [8, 128, 256] {
                let x = &w[..6 * width];
                let mut reference = vec![[0.; 6]; w.len() / width];
                let mut got = reference.clone();
                assert!(q8::matvec6(&w, x, &mut reference));
                assert!(matvec6(&w, x, &mut got));
                assert_eq!(reference, got);
            }
            let mut got = vec![[0.; 6]; 1024];
            assert!(matvec6(&w, &w[..384], &mut got));
            assert_eq!(got, want);
            let stripes: Vec<_> = w[..64 * 528]
                .chunks_exact(16 * 64)
                .map(q8::Head16::pack)
                .collect();
            let [id] = greedy::<1>(&w[..64 * 528], &w[..64]).unwrap();
            let lanes: Vec<_> = stripes.iter().map(q8::Lanes::transpose).collect();
            assert_eq!(lanes_two(&lanes, &w[..128]).unwrap(), panel_two(&stripes, &w[..128]).unwrap());
            assert!(lanes_two(&lanes, &w[..127]).is_err());
            assert_eq!(head_lanes(&lanes, &w[..64]).unwrap(), id);
            assert!(head_lanes(&lanes, &w[..63]).is_err());
            assert_eq!(head16(&stripes, &w[..64]).unwrap(), id);
            assert!(head16(&stripes, &w[..63]).is_err());
            let large = w.repeat(4);
            let mut expected = vec![0.; 4096];
            let mut actual = expected.clone();
            assert!(q8::matvec(&large, &w[..64], &mut expected));
            PACK_SINGLE.set(true);
            assert!(matvec(&large, &w[..64], &mut actual));
            assert!(actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            PACK_SINGLE.set(pack);
            let mut y = vec![0.; 1024];
            assert!(matvec(&w, &w[..64], &mut y));
            assert!(y
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b[0].to_bits()));
        });
    }

    // Match the vocabulary reduction's 256-row tiles, including row tails.
    pub fn probe_rows(weights: &[Block], compare_pack: bool) -> (usize, bool) {
        let start = Instant::now();
        let w = &weights[..64 * 1024];
        let x = &w[..64];
        let kernels = [
            q8::matvec_rows::<4>,
            q8::matvec_rows::<8>,
            q8::matvec_rows::<12>,
            q8::matvec_rows::<16>,
        ];
        let rows = [4, 8, 12, 16];
        let count = if compare_pack { 8 } else { 4 };
        let mut y = [[0.; 1024]; 8];
        let mut times = [[0u128; 8]; 8];
        for i in 0..=8 {
            for step in 0..count {
                let j = (i + step) % count;
                let now = Instant::now();
                let tiles = std::hint::black_box(w)
                    .chunks_exact(64 * 256)
                    .zip(y[j].chunks_exact_mut(256));
                if j < 4 {
                    for (tile, out) in tiles {
                        assert!(kernels[j](tile, x, out));
                    }
                } else {
                    let packed = x.iter().map(q8::Single::pack).collect::<Vec<_>>();
                    let kernel = packed_kernel(rows[j - 4]);
                    for (tile, out) in tiles {
                        assert!(kernel(tile, &packed, out));
                    }
                }
                if i > 0 {
                    times[j][i - 1] = now.elapsed().as_nanos();
                }
                if !y[j]
                    .iter()
                    .zip(&y[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                {
                    eprintln!("Q8 row mismatch, using four rows");
                    return (4, false);
                }
            }
        }
        let med = times.map(|mut t| {
            t.sort_unstable();
            (t[3] + t[4]) / 2
        });
        let best = (0..4).min_by_key(|&j| med[j]).unwrap();
        let idx = if med[best] * 100 < med[0] * 97 {
            best
        } else {
            0
        };
        // Keep the direct kernel's tile size for the vocabulary and small matrices.
        let pack = compare_pack && med[idx + 4] * 100 < med[best] * 97;
        println!(
            "single_probe_ms={:.3} ns_4_8_12_16={:?} packed_ns={:?} rows={} pack={pack}",
            start.elapsed().as_secs_f64() * 1000.,
            &med[..4],
            &med[4..count],
            rows[idx]
        );
        (rows[idx], pack)
    }

    // Use one worker and the same 2048-wide Q8 data for both paths.
    // Packing is common. Timings and equality checks are outside decode.
    pub fn prefer_zmm(weights: &[Block]) -> bool {
        let start = Instant::now();
        let w = &weights[..64 * 1024];
        let x = q8::packed::pack(&w[..64 * 6]).collect::<Vec<_>>();
        let mut y = [vec![[0.; 6]; 1024], vec![[0.; 6]; 1024]];
        let mut times = [[0u128; 5]; 2];
        let kernels: [SixKernel; 2] = [q8::packed::apply, q8::packed::apply512];
        for i in 0..6 {
            for step in 0..kernels.len() {
                let j = (i + step) % kernels.len();
                let now = Instant::now();
                let f = kernels[j];
                assert!(f(std::hint::black_box(w), &x, &mut y[j]));
                if i > 0 {
                    times[j][i - 1] = now.elapsed().as_nanos();
                }
            }
            if !y[0]
                .iter()
                .zip(&y[1])
                .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits))
            {
                eprintln!("ZMM result mismatch, using YMM");
                return false;
            }
        }
        let [ymm, zmm] = times.map(|mut v| {
            v.sort_unstable();
            v[2]
        });
        println!(
            "q8_probe_ms={:.3} ymm_ns={ymm} zmm_ns={zmm}",
            start.elapsed().as_secs_f64() * 1000.
        );
        zmm * 100 < ymm * 97
    }
}
pub fn project_prefix(w: &[Block], x: &[Block], out: &mut [[f32; 6]], live: usize) {
    let width = w.len() / out.len();
    let inputs = &x[..width * live];
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )
    ))]
    if w.len() >= 32768 && match live {
        2 | 3 => PACK_PREFIX.get(),
        4 | 5 => PACK_LONG.get(),
        _ => false,
    } {
        fn packed_prefix<const N: usize>(w: &[Block], x: &[Block], out: &mut [[f32; 6]]) {
            if N >= 4 {
                let mut counts = PACK_LONG_CALLS.get();
                counts[N - 4] += 1;
                PACK_LONG_CALLS.set(counts);
            }
            let packed: Vec<_> = q8::packed::pack_columns::<N>(x).collect();
            assert!(split(w, &packed, out, packed.len(), q8::packed::apply_prefix::<N>));
        }
        // The pair and triple kernels below assume a narrower input stride.
        match live {
            4 => return packed_prefix::<4>(w, inputs, out),
            5 => return packed_prefix::<5>(w, inputs, out),
            _ => {}
        }
        #[cfg(target_arch = "x86_64")]
        if PREFIX_UNROLL.get() {
            if live == 2 {
                if let Some(pair) = q8::prepare_pair(inputs) {
                    assert!(split(w, std::slice::from_ref(&pair), out, width, q8::unrolled_prefix));
                    return;
                }
            }
            let kernel = if live == 2 { q8::matvec_prefix::<2, 6> } else { q8::matvec_prefix::<3, 6> };
            assert!(split(w, inputs, out, width, kernel));
            return;
        }
        if live == 2 && PREFIX_FIXED_SCALES.get() && matches!(width, 64 | 128) {
            fn run<const B: usize>(w: &[Block], x: &[Block], out: &mut [[f32; 6]]) {
                let pair = q8::PrefixPair::<B>::prepare(x).unwrap();
                assert!(split(w, &[pair], out, B, q8::PrefixPair::project));
            }
            return if width == 64 { run::<64>(w, inputs, out) } else { run::<128>(w, inputs, out) };
        }
        if PREFIX_SCALES.get() {
            let kernel = if live == 2 { q8::scaled_prefix::<2> } else { q8::scaled_prefix::<3> };
            assert!(split(w, inputs, out, width, kernel));
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if live == 2 {
            // Keep a single weight stream and precompute signed-dot corrections.
            let packed: Vec<_> = q8::packed::dual(inputs).collect();
            assert!(split(w, &packed, out, width, q8::packed::dual_prefix_rows::<1, true>));
            return;
        }
        return if live == 2 {
            packed_prefix::<2>(w, inputs, out)
        } else {
            packed_prefix::<3>(w, inputs, out)
        };
    }
    let kernel = match live {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        2 if GDN_PAIR_ROWS.get() != 0 => match GDN_PAIR_ROWS.get() {
            1 => q8::pair_prefix_sign,
            2 => q8::pair_prefix_rows::<2>,
            4 => q8::pair_prefix_rows::<4>,
            12 => q8::pair_prefix_sign_rows::<2>,
            14 => q8::pair_prefix_sign_rows::<4>,
            11 => {
                if let Some(packed) = q8::packed::signed_pair(inputs) {
                    let packed: Vec<_> = packed.collect();
                    assert!(split(w, &packed, out, width, q8::packed::signed_prefix));
                    return;
                }
                q8::matvec_prefix::<2, 6>
            }
            32 => q8::pair_prefix_prefetch,
            52 => q8::pair_prefix_wide,
            64 => q8::pair_prefix_fixed,
            65 => {
                if let Some(pair) = q8::prepare_pair_scales::<true>(inputs) {
                    assert!(split(w, std::slice::from_ref(&pair), out, width, q8::pair_scale_prefix));
                    return;
                }
                q8::matvec_prefix::<2, 6>
            }
66 => {
                if let Some(pair) = q8::prepare_pair_scales::<true>(inputs) {
                    assert!(split(w, std::slice::from_ref(&pair), out, width, q8::pair_scale_zmm));
                    return;
                }
                q8::matvec_prefix::<2, 6>
            }
            // BA and any unprepared matrices retain the ordinary projection.
            564 => q8::matvec_prefix::<2, 6>,
            91 if width.is_multiple_of(2) => {
                let pairs: Vec<_> = q8::packed::adjacent(inputs).collect();
                assert!(split(w, &pairs, out, width, q8::packed::adjacent_prefix));
                return;
            }
            91 => q8::matvec_prefix::<2, 6>,
            layout @ (71 | 72 | 74 | 81 | 82 | 84) => {
                let packed: Vec<_> = q8::packed::compact_pair(inputs).collect();
                let kernel = match layout {
                    71 => q8::packed::compact_prefix::<1>,
                    72 => q8::packed::compact_prefix::<2>,
                    74 => q8::packed::compact_prefix::<4>,
                    81 => q8::packed::compact_rows::<1, true>,
                    82 => q8::packed::compact_rows::<2, true>,
                    _ => q8::packed::compact_rows::<4, true>,
                };
                assert!(split(w, &packed, out, width, kernel));
                return;
            }
            layout @ (8 | 256 | 512..=514 | 521 | 522 | 524 | 534 | 544) => {
                // Share the signed-dot corrections and expanded scales across
                // workers, writing directly into the two live tile columns.
                let packed: Vec<_> = q8::packed::dual(inputs).collect();
                let kernel = match layout {
                    521 => q8::packed::cross_prefix::<1>,
                    522 => q8::packed::cross_prefix::<2>,
                    524 => q8::packed::cross_prefix::<4>,
                    534 => q8::packed::grouped_cross_prefix,
                    544 => q8::packed::fixed_cross_prefix,
                    256 => q8::packed::dual_prefix_rows::<4, true>,
                    512 => q8::packed::dual_prefix_rows::<4, false>,
                    513 => q8::packed::dual_prefix_rows::<1, false>,
                    514 => q8::packed::dual_prefix_rows::<2, false>,
                    _ => q8::packed::dual_prefix,
                };
                assert!(split(w, &packed, out, width, kernel));
                return;
            }
            _ => unreachable!(),
        },
        2 => q8::matvec_prefix::<2, 6>,
        3 => q8::matvec_prefix::<3, 6>,
        4 => q8::matvec_prefix::<4, 6>,
        5 => q8::matvec_prefix::<5, 6>,
        _ => unreachable!(),
    };
    assert!(split(w, inputs, out, width, kernel));
}

pub fn matvec6(w: &[Block], x: &[Block], out: &mut [[f32; 6]]) -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    if matches!((x.len(), out.len()), (384, 12288) | (768, 2048)) {
        use q8::packed::*;
        let choice = vnni::LARGE.get()[if x.len() == 384 { 0 } else { 2 }];
        if GDN_ZMM4.get() || choice == Some(4) {
            let p: Vec<_> = pack(x).collect();
            return split(w, &p, out, p.len(), apply512_rows::<4>);
        }
        if choice == Some(5) {
            let p: Vec<_> = corrected(x).collect();
            return split(w, &p, out, p.len(), apply_stream::<6>);
        }
        #[cfg(test)]
        match BIAS6.get() {
            1 | 6 | 7 => {
                let p: Vec<_> = pack(x).collect();
                let kernel = match BIAS6.get() {
                    1 => apply512_rows::<2>,
                    6 => apply,
                    _ => apply512,
                };
                return split(w, &p, out, p.len(), kernel);
            }
            2..=4 | 10 | 11 => {
                let p: Vec<_> = corrected(x).collect();
                let kernel = match BIAS6.get() {
                    2 => apply_corrected::<2>,
                    3 => apply_corrected::<3>,
                    10 => apply_stream::<4>,
                    11 => apply_stream::<6>,
                    _ => apply_corrected::<4>,
                };
                return split(w, &p, out, p.len(), kernel);
            }
            _ => {}
        }
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )
    ))]
    if out.len() >= PACK_MIN_ROWS.get() && x.len().is_multiple_of(6) && !x.is_empty() {
        let (expand, _chosen) = large_choice(x.len() / 6, out.len());
        if EXPAND_Q8.get() || expand {
            let p: Vec<_> = q8::packed::expand(x).collect();
            return split(w, &p, out, p.len(), q8::packed::apply_expanded);
        }
        let p: Vec<_> = q8::packed::pack(x).collect();
        let kernel = _chosen.unwrap_or_else(|| six_kernel(p.len()));
        return split(w, &p, out, p.len(), kernel);
    }
    split(w, x, out, x.len() / 6, q8::matvec6)
}

type Shortlist = [(f32, usize); 16];
type DraftScores = [Shortlist; 5];

#[inline]
fn insert_candidate(best: &mut Shortlist, score: f32, id: usize) {
    // Tiles and the final merge both visit vocabulary ranges in ID order.
    if score > best[15].0 {
        let j = best.partition_point(|&(v, _)| v >= score);
        best[j..].rotate_right(1);
        best[j] = (score, id);
    }
}

pub(super) const DRAFT_PAGE: usize = 32;

fn shortlist<const N: usize>(
    w: &[Block],
    width: usize,
    pages: Option<&[usize]>,
    sparse: Option<(usize, &[usize])>,
    project: impl Fn(&[Block], &mut [[f32; N]]) -> bool + Sync,
) -> std::io::Result<DraftScores> {
    // Rank compact indices in vocabulary order so ties keep the lowest token.
    if let Some((prefix, ids)) = sparse {
        let mut best = shortlist_rows(prefix + ids.len(), None, |id, rows| {
            let n = prefix.saturating_sub(id).min(rows.len());
            let (dense, tail) = rows.split_at_mut(n);
            if n > 0 && !project(&w[id * width..(id + n) * width], dense) {
                return false;
            }
            if tail.is_empty() {
                return true;
            }
            let start = id + n - prefix;
            let mut offset = 0;
            for run in ids[start..start + tail.len()].chunk_by(|a, b| *a + 1 == *b) {
                let end = offset + run.len();
                if !project(
                    &w[run[0] * width..(run[0] + run.len()) * width],
                    &mut tail[offset..end],
                ) {
                    return false;
                }
                offset = end;
            }
            true
        })?;
        for (_, id) in best.iter_mut().flatten() {
            if *id >= prefix {
                *id = ids[*id - prefix];
            }
        }
        return Ok(best);
    }
    shortlist_rows(w.len() / width, pages, |id, rows| {
        project(&w[id * width..(id + rows.len()) * width], rows)
    })
}

fn shortlist_rows<const N: usize>(
    count: usize,
    pages: Option<&[usize]>,
    project: impl Fn(usize, &mut [[f32; N]]) -> bool + Sync,
) -> std::io::Result<DraftScores> {
    if count == 0 {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    if let Some(p) = pages {
        if p.is_empty()
            || p.windows(2).any(|a| a[0] >= a[1])
            || p[p.len() - 1] >= count.div_ceil(DRAFT_PAGE)
        {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
    }
    const TILE: usize = 256;
    const EMPTY: DraftScores = [[(f32::NEG_INFINITY, 0); 16]; 5];
    let workers = if active() {
        rayon::current_num_threads()
    } else {
        1
    };
    let span = if pages.is_some() { DRAFT_PAGE } else { TILE };
    let tiles = pages.map_or(count.div_ceil(span), |p| p.len());
    let chunk = if workers == 1 {
        tiles
    } else {
        tiles.div_ceil(2 * workers)
    };
    let score = |i: usize| {
        let mut best = EMPTY;
        let mut buf = [[0.; N]; TILE];
        for index in i * chunk..tiles.min((i + 1) * chunk) {
            let mut id = pages.map_or(index, |p| p[index]) * span;
            let end = count.min(id + span);
            let rows = &mut buf[..end - id];
            if !project(id, rows) {
                return Err(std::io::ErrorKind::InvalidInput.into());
            }
            for row in rows {
                for (dst, &value) in best.iter_mut().zip(&row[N.saturating_sub(5)..]) {
                    insert_candidate(dst, value, id);
                }
                id += 1;
            }
        }
        Ok(best)
    };
    if workers == 1 {
        return score(0);
    }
    let parts: Vec<std::io::Result<_>> = (0..tiles.div_ceil(chunk))
        .into_par_iter()
        .map(score)
        .collect();
    let mut best = EMPTY;
    for part in parts {
        for (dst, src) in best.iter_mut().zip(part?) {
            for (v, id) in src {
                insert_candidate(dst, v, id);
            }
        }
    }
    Ok(best)
}

// Two predictions, without the anchor. Only the first two lists are populated.
pub(super) fn draft_two(
    w: &[Block],
    x: &[Block],
    pages: Option<&[usize]>,
) -> std::io::Result<DraftScores> {
    draft_two_select(w, x, pages, None)
}

fn draft_two_select(
    w: &[Block],
    x: &[Block],
    pages: Option<&[usize]>,
    sparse: Option<(usize, &[usize])>,
) -> std::io::Result<DraftScores> {
    let width = x.len() / 2;
    if width == 0 || x.len() != 2 * width || !w.len().is_multiple_of(width) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    if width == 64 {
        let packed: Vec<_> = q8::packed::dual(x).collect();
        return shortlist(w, width, pages, sparse, |tile, y| {
            q8::packed::apply_dual::<2>(tile, &packed, y)
        });
    }
    shortlist(w, width, pages, sparse, |tile, y: &mut [[f32; 2]]| {
        q8::matvec_columns(tile, x, y)
    })
}

// The first DFlash position is the known anchor. Only the next five
// positions contribute to ranking. Keep the tuned six-wide kernels when
// weights are served by the packed path.
pub(super) fn draft_top16(
    w: &[Block],
    x: &[Block],
    pages: Option<&[usize]>,
) -> std::io::Result<DraftScores> {
    draft_select(w, x, pages, None)
}

pub(super) fn draft_sparse<const SHORT: bool>(
    w: &[Block],
    x: &[Block],
    prefix: usize,
    history: &[u64],
) -> std::io::Result<DraftScores> {
    let width = x.len() / 6;
    if width == 0 || x.len() != 6 * width || !(32..=w.len() / width).contains(&prefix) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let mut ids: Vec<_> = history
        .iter()
        .filter_map(|&id| usize::try_from(id).ok())
        .filter(|&id| (prefix..w.len() / width).contains(&id))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let sparse = Some((prefix, ids.as_slice()));
    if SHORT {
        draft_two_select(w, &x[width..3 * width], None, sparse)
    } else {
        draft_select(w, x, None, sparse)
    }
}

fn draft_select(
    w: &[Block],
    x: &[Block],
    pages: Option<&[usize]>,
    sparse: Option<(usize, &[usize])>,
) -> std::io::Result<DraftScores> {
    let width = x.len() / 6;
    if width == 0 || x.len() != 6 * width || w.is_empty() || !w.len().is_multiple_of(width) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )
    ))]
    if w.len() / width >= PACK_MIN_ROWS.get() {
        let (expand, chosen) = large_choice(width, w.len() / width);
        if EXPAND_Q8.get() || expand {
            let p: Vec<_> = q8::packed::expand(x).collect();
            return shortlist(w, width, pages, sparse, |tile, y| {
                q8::packed::apply_expanded(tile, &p, y)
            });
        }
        let p: Vec<_> = q8::packed::pack(x).collect();
        let kernel = chosen.unwrap_or_else(|| six_kernel(width));
        return shortlist(w, width, pages, sparse, |tile, y| kernel(tile, &p, y));
    }
    shortlist(w, width, pages, sparse, |tile, y| {
        q8::matvec5(tile, &x[width..], y)
    })
}

/// Return only the winning vocabulary row per sequence. Each worker keeps
/// a bounded tile of logits and reduces it before moving to the next tile.
fn winners<const N: usize, const TILE: usize>(
    weights: &[Block],
    width: usize,
    project: impl Fn(&[Block], &mut [[f32; N]]) -> bool + Sync,
) -> std::io::Result<[u64; N]> {
    use std::io::ErrorKind;

    if width == 0 || weights.is_empty() || !weights.len().is_multiple_of(width) {
        return Err(ErrorKind::InvalidInput.into());
    }
    reduce_scores::<N, TILE>(weights.len() / width, |start, rows| {
        project(&weights[start * width..(start + rows.len()) * width], rows)
    })
}

type Winners<const N: usize> = [(f32, u64); N];

#[inline]
fn select_rows<const N: usize>(
    mut best: Winners<N>,
    start: usize,
    rows: &[[f32; N]],
) -> std::io::Result<Winners<N>> {
    // A finite score that cannot improve its column needs no token ID.
    // Ordered comparisons send NaN and both infinities to the checked path.
    let mut pos = 0;
    if matches!(N, 1 | 2 | 6) {
        while pos + 16 <= rows.len() {
            let group = &rows[pos..pos + 16];
            let mut skip = true;
            for row in group {
                for i in 0..N {
                    skip &= (row[i] <= best[i].0) & (row[i] >= f32::MIN);
                }
            }
            if !skip {
                best = check_rows(best, start + pos, group)?;
            }
            pos += 16;
        }
    }
    check_rows(best, start + pos, &rows[pos..])
}

#[inline]
fn check_rows<const N: usize>(
    mut best: Winners<N>,
    start: usize,
    rows: &[[f32; N]],
) -> std::io::Result<Winners<N>> {
    for (offset, row) in rows.iter().enumerate() {
        for i in 0..N {
            if !row[i].is_finite() {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            if row[i] > best[i].0 {
                best[i] = (row[i], (start + offset) as u64);
            }
        }
    }
    Ok(best)
}

#[test]
fn score_groups_match_scalar() {
    fn run<const N: usize>() {
        let mut data: Vec<[f32; N]> = (0..515)
            .map(|j| std::array::from_fn(|i| -(((j * 97 + i * 13) % 71) as f32)))
            .collect();
        let empty = [(f32::NEG_INFINITY, u64::MAX); N];
        data[0][0] = -0.;
        data[16][0] = 0.;
        for len in 0..=data.len() {
            assert_eq!(
                select_rows(empty, 9, &data[..len]).unwrap(),
                check_rows(empty, 9, &data[..len]).unwrap()
            );
        }
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for pos in [0, 15, 16, 127, 255, 256, 514] {
                let old = std::mem::replace(&mut data[pos][N - 1], v);
                assert_eq!(
                    select_rows(empty, 9, &data).unwrap_err().kind(),
                    std::io::ErrorKind::InvalidData
                );
                data[pos][N - 1] = old;
            }
        }
    }
    run::<1>();
    run::<2>();
    run::<6>();
}

#[cfg(test)]
pub(crate) fn read_profile_blocks(path: std::ffi::OsString) -> Vec<Block> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len() % (34 * 64), 0);
    bytes
        .chunks_exact(34)
        .map(|b| Block {
            scale: [b[0], b[1]],
            values: std::array::from_fn(|i| b[i + 2] as i8),
        })
        .collect::<Vec<_>>()
}

#[test]
#[ignore = "synthetic vocabulary reduction and Q8 projection"]
fn profile_score_groups() {
    fn run<const N: usize>() {
        let mut seed = 4321u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as i8
        };
        let data: Vec<[f32; N]> = (0..248320)
            .map(|_| std::array::from_fn(|_| rand() as f32 + rand() as f32 / 256.))
            .collect();
        let w = if let Some(path) = std::env::var_os("QROX_Q8_OUTPUT") {
            let blocks = read_profile_blocks(path);
            assert_eq!(blocks.len(), data.len() * 64);
            blocks
        } else {
            (0..248320 * 64)
                .map(|_| Block {
                    scale: [0, 60],
                    values: [rand(); 32],
                })
                .collect()
        };
        let x = &w[..64 * N];
        let kernel = single_kernel();
        for full in [false, true] {
            let mut samples = [vec![], vec![]];
            let mut expected = None;
            for k in 0..34 {
                let grouped = matches!(k % 4, 1 | 2);
                let now = std::time::Instant::now();
                let id = reduce_with::<N, 256>(
                    data.len(),
                    |start, y| {
                        if !full {
                            y.copy_from_slice(&data[start..start + y.len()]);
                            return true;
                        }
                        let tile = &w[start * 64..(start + y.len()) * 64];
                        if N == 1 {
                            kernel(tile, x, y.as_flattened_mut())
                        } else if N == 2 {
                            q8::matvec_columns(tile, x, y)
                        } else {
                            q8::matvec6(tile, x, y.as_flattened_mut().as_chunks_mut::<6>().0)
                        }
                    },
                    grouped,
                )
                .unwrap();
                let ns = now.elapsed().as_nanos();
                assert_eq!(*expected.get_or_insert(id), id);
                if k >= 2 {
                    samples[grouped as usize].push(ns);
                }
            }
            println!(
                "score_groups N={N} projection={full} median_ns={:?}",
                samples.map(|mut a| {
                    a.sort();
                    (a[7] + a[8]) / 2
                })
            );
        }
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            run::<1>();
            run::<2>();
            run::<6>();
        });
}

fn reduce_scores<const N: usize, const TILE: usize>(
    count: usize,
    project: impl Fn(usize, &mut [[f32; N]]) -> bool + Sync,
) -> std::io::Result<[u64; N]> {
    reduce_with::<N, TILE>(count, project, matches!(N, 1 | 6))
}
fn reduce_with<const N: usize, const TILE: usize>(
    count: usize,
    project: impl Fn(usize, &mut [[f32; N]]) -> bool + Sync,
    grouped: bool,
) -> std::io::Result<[u64; N]> {
    use std::io::ErrorKind;
    let score = |best: Winners<N>, j: usize| -> std::io::Result<_> {
        let mut buffer = [[0.; N]; TILE];
        let rows = &mut buffer[..(count - j * TILE).min(TILE)];
        if !project(j * TILE, rows) {
            return Err(ErrorKind::InvalidInput.into());
        }
        if grouped {
            select_rows(best, j * TILE, rows)
        } else {
            check_rows(best, j * TILE, rows)
        }
    };
    reduce_tiles::<N, TILE>(count, grouped, score)
}
fn reduce_tiles<const N: usize, const TILE: usize>(
    count: usize,
    grouped: bool,
    score: impl Fn(Winners<N>, usize) -> std::io::Result<Winners<N>> + Sync + Send,
) -> std::io::Result<[u64; N]> {
    use std::io::ErrorKind;
    if count == 0 {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut tiles = 0..count.div_ceil(TILE);
    let empty = [(f32::NEG_INFINITY, u64::MAX); N];
    // The earlier token wins a tie, independent of the reduction order.
    let merge = |mut a: [(f32, u64); N], b: [(f32, u64); N]| -> std::io::Result<_> {
        for i in 0..N {
            if b[i].0 > a[i].0 || (b[i].0 == a[i].0 && b[i].1 < a[i].1) {
                a[i] = b[i]
            }
        }
        Ok(a)
    };
    let best = if !grouped {
        if active() {
            tiles
                .into_par_iter()
                .map(|j| score(empty, j))
                .try_reduce(|| empty, merge)?
        } else {
            tiles.try_fold(empty, |a, j| merge(a, score(empty, j)?))?
        }
    } else if active() {
        tiles
            .into_par_iter()
            .try_fold(|| empty, score)
            .try_reduce(|| empty, merge)?
    } else {
        tiles.try_fold(empty, score)?
    };
    Ok(best.map(|(_, id)| id))
}
// Reduce each six-column projection while it is still contiguous. The
// stream kernel consumes six rows per step, so keep full tiles aligned.
fn verify_direct<const N: usize, const ROWS: usize, T: Sync>(
    w: &[Block],
    width: usize,
    x: &[T],
    stride: usize,
    kernel: fn(&[Block], &[T], &mut [[f32; 6]]) -> bool,
) -> std::io::Result<[u64; N]> {
    use std::io::ErrorKind;
    if width == 0
        || stride == 0
        || !w.len().is_multiple_of(width)
        || !N.is_multiple_of(6)
        || stride.checked_mul(N / 6) != Some(x.len())
    {
        return Err(ErrorKind::InvalidInput.into());
    }
    let count = w.len() / width;
    reduce_tiles::<N, ROWS>(count, true, |mut best, j| {
        let start = j * ROWS;
        let len = (count - start).min(ROWS);
        let tile = &w[start * width..(start + len) * width];
        let mut scratch = [[0.; 6]; ROWS];
        let tmp = &mut scratch[..len];
        for (dst, group) in best
            .as_chunks_mut::<6>()
            .0
            .iter_mut()
            .zip(x.chunks_exact(stride))
        {
            if !kernel(tile, group, tmp) {
                return Err(ErrorKind::InvalidInput.into());
            }
            *dst = select_rows(*dst, start, tmp)?;
        }
        Ok(best)
    })
}

#[test]
fn direct_verification_tails() {
    let mut w = vec![
        Block {
            scale: [0, 60],
            values: [0; 32]
        };
        515
    ];
    let mut x = vec![w[0]; 36];
    for (j, b) in x.iter_mut().enumerate() {
        b.values[j % 32] = if j < 32 { 1 } else { -1 };
        w[13 * j].values[j % 32] = b.values[j % 32];
    }
    for len in [1, 47, 48, 49, 95, 96, 97, 515] {
        let reference = verify_tiles::<36, _>(&w[..len], 1, &x, 6, q8::matvec6).unwrap();
        assert_eq!(
            verify_direct::<36, 48, _>(&w[..len], 1, &x, 6, q8::matvec6).unwrap(),
            reference
        );
        assert_eq!(
            verify_direct::<36, 96, _>(&w[..len], 1, &x, 6, q8::matvec6).unwrap(),
            reference
        );
    }
    w[514].scale = 0x7e00u16.to_le_bytes();
    assert_eq!(
        verify_direct::<36, 96, _>(&w, 1, &x, 6, q8::matvec6)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidData
    );
}

#[cfg(test)]
fn measure_probe_six(
    layout: &str,
    base: usize,
    gold: &[u64],
    probe: impl Fn(&[u64]) -> usize,
    two: impl Fn() -> [u64; 2],
    six: impl Fn() -> [u64; 6],
) {
    assert_eq!(six(), gold[..6]);
    assert_eq!(two(), gold[..2]);
    for miss in [0, 1, 5] {
        let mut draft = gold[..5].to_vec();
        if miss < 5 {
            draft[4] = gold[miss];
            draft[miss] = base as u64 + (gold[miss] + 1 - base as u64) % 3072;
        }
        let mut times = [vec![], vec![]];
        for round in 0..10 {
            for step in 0..2 {
                let mode = (round + step) % 2;
                let start = std::time::Instant::now();
                let prefix = if mode == 1 && probe(&draft) == 2 {
                    Some(two())
                } else {
                    None
                };
                let mut ids = [0; 6];
                let n = if let Some(pair) = prefix.filter(|p| p[..] != draft[..2]) {
                    ids[..2].copy_from_slice(&pair);
                    2
                } else {
                    ids = six();
                    6
                };
                if round >= 1 {
                    times[mode].push(start.elapsed().as_micros());
                }
                assert_eq!(n, if mode == 1 && miss < 2 { 2 } else { 6 });
                assert_eq!(ids[..n], gold[..n]);
            }
        }
        let [a, b] = times.map(|mut v| {
            v.sort_unstable();
            v[4]
        });
        println!(
            "probe6 layout={layout} miss={miss} full_us={a} probe_us={b} speedup={:.3}",
            a as f64 / b as f64
        );
    }
}

#[test]
#[ignore = "synthetic 248320-row verification"]
fn profile_direct_verification() {
    fn measure<const N: usize, T: Sync>(
        w: &[Block],
        x: &[T],
        stride: usize,
        kernel: fn(&[Block], &[T], &mut [[f32; 6]]) -> bool,
        label: &str,
    ) {
        let mut samples = [vec![], vec![], vec![]];
        let mut expected = None;
        for round in 0..9 {
            for k in 0..3 {
                let mode = (round + k) % 3;
                let t = std::time::Instant::now();
                let ids = match mode {
                    0 => verify_tiles::<N, _>(w, 64, x, stride, kernel),
                    1 => verify_direct::<N, 48, _>(w, 64, x, stride, kernel),
                    _ => verify_direct::<N, 96, _>(w, 64, x, stride, kernel),
                }
                .unwrap();
                let us = t.elapsed().as_micros();
                assert_eq!(*expected.get_or_insert(ids), ids);
                if round > 0 {
                    samples[mode].push(us);
                }
            }
        }
        println!(
            "verify_direct {label} N={N} old/48/96 us={:?}",
            samples.map(|mut a| {
                a.sort();
                (a[3] + a[4]) / 2
            })
        );
    }
    fn run<const N: usize>(w: &[Block], x: &[Block]) {
        measure::<N, _>(w, &x[..N * 64], 384, q8::matvec6, "raw");
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        {
            let p: Vec<_> = x[..N * 64]
                .chunks_exact(384)
                .flat_map(q8::packed::corrected)
                .collect();
            measure::<N, _>(w, &p, 64, q8::packed::apply_stream::<6>, "stream");
        }
    }
    let mut seed = 812u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as i8
    };
    let mut block = || Block {
        scale: [rand() as u8, 0x24],
        values: std::array::from_fn(|_| rand()),
    };
    fn compare_passes(w: &[Block], x: &[Block]) {
        PACK_MIN_ROWS.set(0);
        let stream = std::env::var_os("QROX_PROFILE_STREAM").is_some();
        for rows in [64, 48, 96] {
            VERIFY_ROWS.set(rows);
            let mut times = [vec![], vec![]];
            for rep in 0..8 {
                let mut results = [[0; 72]; 2];
                for i in 0..2 {
                    let m = (rep + i) % 2;
                    let t = std::time::Instant::now();
                    if m == 0 {
                        for (dst, src) in
                            results[0].chunks_exact_mut(36).zip(x.chunks_exact(36 * 64))
                        {
                            dst.copy_from_slice(&verify_grouped::<36>(w, src, stream).unwrap());
                        }
                    } else {
                        results[1] = verify_grouped::<72>(w, x, stream).unwrap();
                    }
                    if rep > 0 {
                        times[m].push(t.elapsed().as_micros());
                    }
                }
                assert_eq!(results[0], results[1]);
            }
            let [a, b] = times.map(|mut v| {
                v.sort();
                v[3]
            });
            println!(
                "verify72 rows={rows} stream={stream} split_us={a} joint_us={b} speedup={:.3}",
                a as f64 / b as f64
            );
        }
    }
    let wide = std::env::var_os("QROX_PROFILE_VERIFY72").is_some();
    let x: Vec<_> = (0..if wide { 72 * 64 } else { 36 * 64 })
        .map(|_| block())
        .collect();
    let mut w: Vec<_> = (0..248320 * 64).map(|_| block()).collect();
    let profile_probe = std::env::var_os("QROX_PROFILE_PROBE").is_some();
    let compact = std::env::var_os("QROX_PROFILE_COMPACT").is_some();
    let base = if compact { 100000 } else { 0 };
    if profile_probe {
        // Force winners into a known range, including the no-mismatch case.
        for b in &mut w[base * 64..][..3072 * 64] {
            b.scale[1] = 0x34;
        }
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            if profile_probe {
                PACK_MIN_ROWS.set(0);
                let stream=std::env::var_os("QROX_PROFILE_STREAM").is_some();
                let x=&x[..36*64];
                let gold=verify_grouped::<36>(&w,x,stream).unwrap();
                assert!(gold.iter().all(|&id|(base as u64..base as u64+3072).contains(&id)));
                #[cfg(all(target_arch="x86_64",target_feature="avx512vnni",target_feature="avx512vl",target_feature="f16c",target_feature="fma"))]
                if !stream {vnni::profile_probe_panels(&w,x,&gold,base,compact);}
                if std::env::var_os("QROX_PROFILE_PROBE6").is_some() {
                    measure_probe_six("raw",base,&gold,
                        |draft|probe_width::<6>(&w,&x[..384],false,draft,compact).unwrap(),
                        ||greedy::<2>(&w,&x[..128]).unwrap(),
                        ||greedy::<6>(&w,&x[..384]).unwrap());
                    return;
                }
                for miss in [0,13,35] {
                    let mut draft=gold[..35].to_vec();
                    if miss<35 {
                        if compact {draft[34]=gold[miss];}
                        draft[miss]=base as u64+(gold[miss]+1-base as u64)%3072;
                    }
                    let mut times=[vec![],vec![]];
                    for rep in 0..8 {
                        for i in 0..2 {
                            let m=(i+rep)%2;
                            let start=std::time::Instant::now();
                            let stop=if m==0 {36} else {probe_width::<36>(&w,x,stream,&draft,compact).unwrap()};
                            let ids=match stop {
                                2=>greedy::<2>(&w,&x[..128]).unwrap().to_vec(),
                                6=>verify_grouped::<6>(&w,&x[..6*64],stream).unwrap().to_vec(),
                                18=>verify_grouped::<18>(&w,&x[..18*64],stream).unwrap().to_vec(),
                                36=>verify_grouped::<36>(&w,x,stream).unwrap().to_vec(),
                                _=>panic!("unexpected stop {stop}"),
                            };
                            if rep>0 {times[m].push(start.elapsed().as_micros());}
                            assert_eq!(ids,gold[..stop]);
                            assert_eq!(stop,if m==0 {36}else if miss<2 {2}else{(miss/6+1)*6});
                        }
                    }
                    let [a,b]=times.map(|mut t|{t.sort();t[3]});
                    println!("probe36 compact={compact} stream={stream} miss={miss} full_us={a} probe_us={b} speedup={:.3}",a as f64/b as f64);
                }
                return;
            }
            if wide {
                compare_passes(&w, &x);
                return;
            }
            run::<12>(&w, &x);
            run::<36>(&w, &x);
        });
}
// Keep a vocabulary tile in private cache for all groups of six.
// Preserve the existing kernel and its per-column accumulation order.
fn verify_tiles<const N: usize, T: Sync>(
    w: &[Block],
    width: usize,
    x: &[T],
    stride: usize,
    kernel: fn(&[Block], &[T], &mut [[f32; 6]]) -> bool,
) -> std::io::Result<[u64; N]> {
    match VERIFY_ROWS.get() {
        48 => return verify_direct::<N, 48, _>(w, width, x, stride, kernel),
        96 => return verify_direct::<N, 96, _>(w, width, x, stride, kernel),
        _ => {}
    }
    const ROWS: usize = 64;
    winners::<N, ROWS>(w, width, |tile, y| {
        let mut scratch = [[0.; 6]; ROWS];
        let tmp = &mut scratch[..y.len()];
        for (g, group) in x.chunks_exact(stride).enumerate() {
            if !kernel(tile, group, tmp) {
                return false;
            }
            for (dst, src) in y.iter_mut().zip(tmp.iter()) {
                dst[g * 6..g * 6 + 6].copy_from_slice(src);
            }
        }
        true
    })
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )
))]
fn large_choice(
    width: usize,
    rows: usize,
) -> (
    bool,
    Option<fn(&[Block], &[q8::packed::Six], &mut [[f32; 6]]) -> bool>,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(slot) = vnni::LARGE_SHAPES
        .iter()
        .position(|&shape| shape == (width, rows))
    {
        if let Some(mode) = vnni::LARGE.get()[slot] {
            return (
                mode == vnni::LARGE_KERNELS.len(),
                vnni::LARGE_KERNELS.get(mode).copied(),
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    let _ = (width, rows);
    (false, None)
}
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )
))]
pub(super) fn six_kernel(
    _width: usize,
) -> fn(&[Block], &[q8::packed::Six], &mut [[f32; 6]]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if let Some(kernel) = vnni::select(_width) {
        return kernel;
    }
    head_kernel()
}
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )
))]
fn head_kernel() -> fn(&[Block], &[q8::packed::Six], &mut [[f32; 6]]) -> bool {
    let kernel = q8::packed::apply;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    let kernel = if vnni::ZMM.get() {
        q8::packed::apply512
    } else {
        kernel
    };
    kernel
}

#[cfg(test)]
pub fn verify36(w: &[Block], x: &[Block], stream: bool) -> std::io::Result<[u64; 36]> {
    verify_grouped::<36>(w, x, stream)
}

#[test]
fn probe_six_boundaries() {
    let zero = Block {
        scale: [0, 60],
        values: [0; 32],
    };
    let w = vec![zero; 3104 * 64];
    let x = vec![zero; 6 * 64];
    for compact in [false, true] {
        for miss in 0..=5 {
            let mut draft = [0; 5];
            if miss < 5 {
                draft[miss] = 1;
            }
            assert_eq!(
                probe_width::<6>(&w, &x, false, &draft, compact).unwrap(),
                if miss < 2 { 2 } else { 6 }
            );
        }
        assert_eq!(
            probe_width::<6>(&w, &x, false, &[0; 4], compact).unwrap(),
            6
        );
        assert_eq!(
            probe_width::<6>(&w, &x, false, &[u64::MAX; 5], compact).unwrap(),
            6
        );
    }
}

fn probe_end(miss: usize) -> usize {
    if miss < 2 {
        2
    } else {
        (miss / 6 + 1) * 6
    }
}

// A candidate that loses inside the low vocabulary often fails globally.
// Only a full-vocabulary result may authorize discarding later columns.
pub fn probe_width<const N: usize>(
    w: &[Block],
    x: &[Block],
    stream: bool,
    draft: &[u64],
    compact: bool,
) -> std::io::Result<usize> {
    const ROWS: usize = 3072;
    if !matches!(N, 6 | 12 | 18 | 24 | 30 | 36 | 72)
        || w.len() <= ROWS * 64
        || x.len() != N * 64
        || draft.len() != N - 1
    {
        return Ok(N);
    }
    let limit = if N == 6 { 2 } else { (N - 6).min(36) };
    if compact {
        // Preserve vocabulary tie order. Grouped kernels can read partial tiles.
        const COMMON: usize = 128;
        let mut ids: Vec<_> = draft
            .iter()
            .copied()
            .filter(|&id| id >= COMMON as u64)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let mut rows = Vec::with_capacity((COMMON + ids.len()) * 64);
        rows.extend_from_slice(&w[..COMMON * 64]);
        for &id in &ids {
            if id >= (w.len() / 64) as u64 {
                return Ok(N);
            }
            rows.extend_from_slice(&w[id as usize * 64..][..64]);
        }
        let hints = verify_grouped::<N>(&rows, x, stream)?;
        let mismatch = draft[..limit].iter().zip(hints).position(|(&id, hint)| {
            let actual = if hint < COMMON as u64 {
                hint
            } else {
                ids[hint as usize - COMMON]
            };
            id != actual
        });
        return Ok(mismatch.map_or(N, probe_end));
    }
    if !draft[..limit].iter().any(|&id| id < ROWS as u64) {
        return Ok(N);
    }
    let hints = verify_grouped::<N>(&w[..ROWS * 64], x, stream)?;
    let mismatch = draft[..limit]
        .iter()
        .zip(hints)
        .position(|(&id, hint)| id < ROWS as u64 && id != hint);
    Ok(mismatch.map_or(N, probe_end))
}

pub fn verify_grouped<const N: usize>(
    w: &[Block],
    x: &[Block],
    stream: bool,
) -> std::io::Result<[u64; N]> {
    if !matches!(N, 6 | 12 | 18 | 24 | 30 | 36 | 72) || x.is_empty() || !x.len().is_multiple_of(N) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let width = x.len() / N;
    if stream {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        {
            let p: Vec<_> = x
                .chunks_exact(6 * width)
                .flat_map(q8::packed::corrected)
                .collect();
            return verify_tiles(w, width, &p, width, q8::packed::apply_stream::<6>);
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )))]
        return Err(std::io::ErrorKind::Unsupported.into());
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )
    ))]
    if w.len() / width >= PACK_MIN_ROWS.get() {
        let (expand, chosen) = large_choice(width, w.len() / width);
        if EXPAND_Q8.get() || expand {
            let p: Vec<_> = x
                .chunks_exact(6 * width)
                .flat_map(q8::packed::expand)
                .collect();
            return verify_tiles(w, width, &p, width, q8::packed::apply_expanded);
        }
        let p: Vec<_> = x
            .chunks_exact(6 * width)
            .flat_map(q8::packed::pack)
            .collect();
        let kernel = chosen.unwrap_or_else(head_kernel);
        return verify_tiles(w, width, &p, width, kernel);
    }
    verify_tiles(w, width, x, width * 6, q8::matvec6)
}

// Select once per vocabulary scan. Both ordinary decoding and speculative
// verification use the same six-position projection until the first mismatch.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )
))]
fn packed_head<const N: usize>(
    x: &[Block],
    count: usize,
) -> impl Fn(&[Block], &mut [[f32; N]]) -> bool + Sync + use<N> {
    assert_eq!(N, 6);
    let (expand, chosen) = large_choice(x.len() / 6, count);
    let expanded = EXPAND_Q8.get() || expand;
    let packed = (!expanded).then(|| q8::packed::pack(x).collect::<Vec<_>>());
    let wide = expanded.then(|| q8::packed::expand(x).collect::<Vec<_>>());
    let kernel = chosen.unwrap_or_else(head_kernel);
    move |tile, rows| {
        let out = rows.as_flattened_mut().as_chunks_mut::<6>().0;
        match &packed {
            Some(p) => kernel(tile, p, out),
            None => q8::packed::apply_expanded(tile, wide.as_ref().unwrap(), out),
        }
    }
}

pub fn reject_pair(w: &[Block], x: &[Block], draft: u64) -> std::io::Result<([u64; 2], usize)> {
    reject_prefix::<2>(w, x, &[draft])
}

pub fn reject_pair_with_candidates(
    w: &[Block],
    x: &[Block],
    draft: u64,
    candidates: &[usize],
) -> std::io::Result<([u64; 2], usize)> {
    if candidates.is_empty() {
        return reject_pair(w, x, draft);
    }
    reject_prefix_with_candidates(w, x, &[draft], candidates)
}

// Once a draft loses at column i, only columns 0..=i can be committed.
// A stale read of live merely does extra work. Each retained column is
// evaluated over every tile using the same accumulation as trimmed_greedy.
pub fn reject_prefix<const N: usize>(
    w: &[Block],
    x: &[Block],
    draft: &[u64],
) -> std::io::Result<([u64; N], usize)> {
    reject_prefix_with_candidates(w, x, draft, &[])
}

pub fn reject_prefix_with_candidates<const N: usize>(
    w: &[Block],
    x: &[Block],
    draft: &[u64],
    candidates: &[usize],
) -> std::io::Result<([u64; N], usize)> {
    use std::io::ErrorKind;
    if !(2..=6).contains(&N) || draft.len() != N - 1 || x.is_empty() || !x.len().is_multiple_of(N) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let width = x.len() / N;
    if !w.len().is_multiple_of(width) {
        return Err(ErrorKind::InvalidInput.into());
    }
    if PROFILE_REJECT.get() {
        return compare_reject(w, x, draft, candidates);
    }
    scan_reject(w, x, draft, candidates)
}

// Replay the actual proposals on the same worker pool. No oracle hints are
// given to either scan. Keep timings separate from ordinary generation.
fn compare_reject<const N: usize>(
    w: &[Block],
    x: &[Block],
    draft: &[u64],
    candidates: &[usize],
) -> std::io::Result<([u64; N], usize)> {
    let turn = REJECT_ORDER.get() % 6;
    REJECT_ORDER.set(turn + 1);
    let order = [[0,1,2], [2,1,0], [1,2,0], [0,2,1], [2,0,1], [1,0,2]][turn];
    let mut results = [([0; N], 0); 3];
    let mut us = [0; 3];
    let original = COMPACT_REJECT.get();
    for mode in order {
        let start = std::time::Instant::now();
        results[mode] = if mode == 0 {
            let ids = if N == 6 { greedy::<N>(w, x)? } else { trimmed_greedy::<N>(w, x)? };
            (ids, 0)
        } else {
            COMPACT_REJECT.set(mode == 2);
            let result = scan_reject(w, x, draft, candidates);
            COMPACT_REJECT.set(original);
            result?
        };
        us[mode] = start.elapsed().as_micros();
    }
    let keep = draft.iter().zip(results[0].0).position(|(&a,b)| a != b)
        .map_or(N, |i| i + 1);
    let possible = (N - keep) * (w.len() / (x.len() / N));
    for (ids, skipped) in &results[1..] {
        if ids[..keep] != results[0].0[..keep] || ids[keep..].iter().any(|&id| id != 0)
            || *skipped > possible
        {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
    }
    eprintln!(
        "reject_profile width={N} keep={keep} hints={} possible={possible} skipped={} compact_skipped={} full_us={} reject_us={} compact_us={} order={turn}",
        candidates.len(), results[1].1, results[2].1, us[0], us[1], us[2],
    );
    Ok(results[1 + usize::from(original)])
}

fn scan_reject<const N: usize>(
    w: &[Block],
    x: &[Block],
    draft: &[u64],
    candidates: &[usize],
) -> std::io::Result<([u64; N], usize)> {
    let width = x.len() / N;
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )
    ))]
    if N == 6 && w.len() / width >= PACK_MIN_ROWS.get() {
        return reject_tiles(w, x, draft, candidates, true, packed_head(x, w.len() / width));
    }
    reject_tiles(w, x, draft, candidates, true, |tile, rows| q8::matvec_columns(tile, x, rows))
}

fn reject_tiles<const N: usize>(
    w: &[Block],
    x: &[Block],
    draft: &[u64],
    candidates: &[usize],
    cross_check: bool,
    full: impl Fn(&[Block], &mut [[f32; N]]) -> bool + Sync,
) -> std::io::Result<([u64; N], usize)> {
    use std::io::ErrorKind;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let width = x.len() / N;
    let count = w.len() / width;
    let mut thresholds = [0.; N];
    let mut cross = [[0.; N]; N];
    for (i, &id) in draft.iter().enumerate() {
        if id >= count as u64 {
            return Err(ErrorKind::InvalidInput.into());
        }
        let start = id as usize * width;
        let row = &mut cross[i];
        if !full(&w[start..start + width], std::slice::from_mut(row)) {
            return Err(ErrorKind::InvalidInput.into());
        }
        thresholds[i] = row[i];
    }
    // The threshold rows already contain target scores for every column.
    // A later guess can disprove an earlier one (and vice versa). Never
    // prune the losing column itself: its correction still needs a full scan.
    let mut initial = N;
    let narrow = |live: usize, id: u64, scores: &[f32; N]| {
        for i in 0..live - 1 {
            if scores[i] > thresholds[i] || (scores[i] == thresholds[i] && id < draft[i]) {
                return i + 1;
            }
        }
        live
    };
    if cross_check && N > 2 {
        for (&id, scores) in draft.iter().zip(&cross) {
            initial = narrow(initial, id, scores);
        }
    }
    for &id in candidates {
        if initial == 1 {
            break;
        }
        if id >= count || draft.contains(&(id as u64)) {
            continue;
        }
        let mut row = [[0.; N]];
        if !full(&w[id * width..][..width], &mut row) {
            return Err(ErrorKind::InvalidInput.into());
        }
        initial = narrow(initial, id as u64, &row[0]);
    }
    // Once the first guess loses, only its correction can be committed.
    // Pack before entering Rayon so all workers see the same input.
    let packed = COMPACT_REJECT.get().then(|| {
        x[..width].iter().map(q8::Single::pack).collect::<Vec<_>>()
    });
    let prefixes = if packed.is_some() && width == 64 && N > 2 && initial > 1 {
        q8::RejectInputs::prepare(&x[..64 * initial.min(N - 1)])
    } else {
        None
    };
    let live = AtomicUsize::new(initial);
    let skipped = AtomicUsize::new(0);
    const TILE: usize = 256;
    let mut ids = reduce_tiles::<N, TILE>(count, false, |best, j| {
        let first = j * TILE;
        let len = TILE.min(count - first);
        let tile = &w[first * width..(first + len) * width];
        let cols = live.load(Relaxed);
        if let (1, Some(input)) = (cols, &packed) {
            let mut scores = [[0.; 1]; TILE];
            let scores = &mut scores[..len];
            if !q8::single_rows::<4>(tile, input, scores.as_flattened_mut()) {
                return Err(ErrorKind::InvalidInput.into());
            }
            skipped.fetch_add(len * (N - 1), Relaxed);
            let mut next = best;
            next[0] = check_rows([best[0]], first, scores)?[0];
            return Ok(next);
        }
        // Only the surviving columns need scores, finite checks and a reduction.
        let next = if let Some(inputs) = prefixes.as_ref().filter(|_| cols < N) {
            macro_rules! compact {
                ($k:literal) => {{
                    let mut scratch = [[0.; $k]; TILE];
                    let scores = &mut scratch[..len];
                    if !inputs.project(tile, scores) {
                        return Err(ErrorKind::InvalidInput.into());
                    }
                    let mut next = best;
                    next[..$k].copy_from_slice(&check_rows(
                        best[..$k].try_into().unwrap(), first, scores,
                    )?);
                    next
                }};
            }
            match cols {
                2 => compact!(2),
                3 => compact!(3),
                4 => compact!(4),
                5 => compact!(5),
                _ => unreachable!(),
            }
        } else {
            let mut rows = [[0.; N]; TILE];
            let rows = &mut rows[..len];
            let ok = match cols {
                c if c == N => full(tile, rows),
                1 => q8::matvec_prefix::<1, N>(tile, &x[..width], rows),
                2 => q8::matvec_prefix::<2, N>(tile, &x[..2 * width], rows),
                3 => q8::matvec_prefix::<3, N>(tile, &x[..3 * width], rows),
                4 => q8::matvec_prefix::<4, N>(tile, &x[..4 * width], rows),
                5 => q8::matvec_prefix::<5, N>(tile, &x[..5 * width], rows),
                _ => unreachable!(),
            };
            if !ok {
                return Err(ErrorKind::InvalidInput.into());
            }
            check_rows(best, first, rows)?
        };
        if cols < N {
            skipped.fetch_add(len * (N - cols), Relaxed);
        }
        for i in 0..cols - 1 {
            let (score, id) = next[i];
            if score > thresholds[i] || (score == thresholds[i] && id < draft[i]) {
                live.fetch_min(i + 1, Relaxed);
                break;
            }
        }
        Ok(next)
    })?;
    let kept = live.into_inner();
    if kept < N {
        if ids[kept - 1] == draft[kept - 1] {
            return Err(ErrorKind::InvalidData.into());
        }
        ids[kept..].fill(0);
    }
    Ok((ids, skipped.into_inner()))
}

#[test]
fn profile_reject_preserves_selected_path_and_restores_mode() {
    let block = |v| Block { scale: 0x3c00u16.to_le_bytes(), values: [v; 32] };
    let mut w = vec![block(0); 259 * 64];
    w[3 * 64..4 * 64].fill(block(3));
    let x = [block(1); 4 * 64];
    let old = COMPACT_REJECT.get();
    let profile = PROFILE_REJECT.replace(true);
    let order = REJECT_ORDER.replace(0);
    for compact in [true, false] {
        COMPACT_REJECT.set(compact);
        for draft in [[3, 3, 3], [1, 3, 3], [3, 1, 3], [3, 3, 1]] {
            let reference = scan_reject::<4>(&w, &x, &draft, &[]).unwrap();
            let actual = reject_prefix::<4>(&w, &x, &draft).unwrap();
            assert_eq!(reference, actual);
            assert_eq!(COMPACT_REJECT.get(), compact);
        }
        assert!(reject_prefix::<4>(&w, &x, &[999; 3]).is_err());
        assert_eq!(COMPACT_REJECT.get(), compact);
    }
    REJECT_ORDER.set(order);
    PROFILE_REJECT.set(profile);
    COMPACT_REJECT.set(old);
}

#[test]
fn reject_prefix_matches_all_first_mismatch_positions() {
    fn check<const N: usize>() {
        let block = |v| Block { scale: 0x3c00u16.to_le_bytes(), values: [v; 32] };
        let mut w = vec![block(1); 1031 * 3];
        for id in [2, 1019] {
            w[id * 3..id * 3 + 3].fill(block(3));
        }
        w[7 * 3..8 * 3].fill(block(-128));
        let x: Vec<_> = (0..N * 3).map(|i| block(if i / 3 % 2 == 0 { 1 } else { -1 })).collect();
        let reference = if N == 6 {
            greedy::<N>(&w, &x).unwrap()
        } else {
            trimmed_greedy::<N>(&w, &x).unwrap()
        };
        for pos in 0..N {
            let mut draft = reference[..N - 1].to_vec();
            if pos < N - 1 {
                draft[pos] = if pos % 2 == 0 { 1019 } else { 0 };
            }
            let (result, skipped) = reject_prefix::<N>(&w, &x, &draft).unwrap();
            let hints = [usize::MAX, reference[pos] as usize, draft[0] as usize];
            let (probed, saved) = reject_prefix_with_candidates::<N>(&w, &x, &draft, &hints).unwrap();
            assert_eq!(probed, result);
            assert_eq!(saved, 1031 * (N - pos - 1));
            assert_eq!(result[..=pos], reference[..=pos]);
            assert!(result[pos + 1..].iter().all(|&id| id == 0));
            if !active() {
                let early = pos < N - 1 && draft.contains(&reference[pos]);
                let rows = if early { 1031 } else { 1031 - 256 };
                assert_eq!(skipped, rows * (N - pos - 1));
            }
        }
        assert!(reject_prefix::<N>(&w, &x, &[]).is_err());
        assert!(reject_prefix::<N>(&w, &x, &vec![1031; N - 1]).is_err());
    }
    for compact in [false, true] {
        let old = COMPACT_REJECT.replace(compact);
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
        check::<6>();
        COMPACT_REJECT.set(old);
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )
    ))]
    {
        let old = PACK_MIN_ROWS.replace(0);
        let expand = EXPAND_Q8.replace(false);
        let mut state = 123u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let mut block = || Block {
            scale: (0x1800u16 + (next() % 8192) as u16).to_le_bytes(),
            values: std::array::from_fn(|_| (next() >> 24) as i8),
        };
        let w: Vec<_> = (0..257 * 64).map(|_| block()).collect();
        let x: Vec<_> = (0..6 * 64).map(|_| block()).collect();
        let mut reference = [[0.; 6]; 257];
        assert!(q8::matvec_columns(&w, &x, &mut reference));
        for expanded in [false, true] {
            EXPAND_Q8.set(expanded);
            check::<6>();
            let project = packed_head::<6>(&x, 257);
            let mut actual = [[0.; 6]; 257];
            assert!(project(&w[..64], &mut actual[..1]));
            assert!(project(&w[64..], &mut actual[1..]));
            assert_eq!(actual, reference);
        }
        EXPAND_Q8.set(expand);
        PACK_MIN_ROWS.set(old);
    }
}

#[test]
fn reject_scales_match_every_live_width() {
    let mut seed = 19u32;
    let mut block = || Block {
        scale: (0x2000 + (seed as u16 & 0x1fff)).to_le_bytes(),
        values: std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as i8
        }),
    };
    let w: Vec<_> = (0..259 * 64).map(|_| block()).collect();
    let x: Vec<_> = (0..6 * 64).map(|_| block()).collect();
    let cache = q8::RejectInputs::prepare(&x[..320]).unwrap();
    fn check<const K: usize>(cache: &q8::RejectInputs, w: &[Block], x: &[Block]) {
        let mut compact = [[0.; K]; 259];
        let mut full = [[0.; 6]; 259];
        assert!(q8::matvec_prefix::<K, 6>(w, &x[..64 * K], &mut full));
        assert!(cache.project(w, &mut compact));
        for (a, b) in compact.iter().zip(full) {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits)[..K]);
        }
    }
    check::<2>(&cache, &w, &x);
    check::<3>(&cache, &w, &x);
    check::<4>(&cache, &w, &x);
    check::<5>(&cache, &w, &x);

    // Exercise the live-width dispatch with a partial final tile. Force each
    // mismatch before the first tile by including the true winner as a hint.
    let gold = greedy::<6>(&w, &x).unwrap();
    let old = COMPACT_REJECT.replace(true);
    for pos in 0..5 {
        let mut draft = gold[..5].to_vec();
        draft[pos] = (gold[pos] + 1) % 259;
        let (ids, skipped) = reject_prefix_with_candidates::<6>(
            &w, &x, &draft, &[gold[pos] as usize],
        ).unwrap();
        assert_eq!(ids[..=pos], gold[..=pos]);
        assert_eq!(ids[pos + 1..], [0; 6][pos + 1..]);
        assert_eq!(skipped, (5 - pos) * 259);
    }
    COMPACT_REJECT.set(old);
}

#[test]
#[ignore = "requires QROX_Q8_OUTPUT and QROX_Q8_INPUTS"]
fn profile_live_reject() {
    let w = read_profile_blocks(std::env::var_os("QROX_Q8_OUTPUT").unwrap());
    let x = read_profile_blocks(std::env::var_os("QROX_Q8_INPUTS").unwrap());
    assert_eq!(w.len(), 248320 * 64);
    let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
    pool.install(|| {
        let x = &x[..6 * 64];
        let gold = greedy::<6>(&w, x).unwrap();
        let old = COMPACT_REJECT.get();
        for live in 1..=6 {
            let mut draft = gold[..5].to_vec();
            if live < 6 {
                draft[live - 1] = (gold[live - 1] + 1) % 248320;
            }
            let mut times: [Vec<_>; 3] = Default::default();
            for cycle in 0..8 {
                for mode in if cycle % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] } {
                    COMPACT_REJECT.set(mode == 2);
                    let start = std::time::Instant::now();
                    let (ids, skip) = if mode == 0 {
                        (greedy::<6>(&w, x).unwrap(), 0)
                    } else {
                        reject_prefix_with_candidates::<6>(&w, x, &draft,
                            &[gold[live - 1] as usize]).unwrap()
                    };
                    let elapsed = start.elapsed().as_micros();
                    assert_eq!(ids[..live], gold[..live]);
                    if mode != 0 {
                        assert_eq!(skip, (6 - live) * 248320);
                        assert_eq!(ids[live..], [0; 6][live..]);
                    }
                    if cycle >= 2 {
                        times[mode].push(elapsed);
                    }
                }
            }
            eprintln!("live={live} full/strided/compact us={:?}", times.map(|mut t| {
                t.sort_unstable();
                (t[2] + t[3]) / 2
            }));
        }
        COMPACT_REJECT.set(old);
    });
}

#[test]
fn compact_reject_matches_strided_logits_bitwise() {
    let mut seed = 271u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut block = || Block {
        scale: (0x2000 | (next() as u16 & 0x1fff)).to_le_bytes(),
        values: std::array::from_fn(|_| (next() >> 24) as i8),
    };
    for width in [5, 64] {
        let x: Vec<_> = (0..width).map(|_| block()).collect();
        let w: Vec<_> = (0..259 * width).map(|_| block()).collect();
        let packed: Vec<_> = x.iter().map(q8::Single::pack).collect();
        let mut strided = [[0.; 6]; 259];
        let mut compact = [0.; 259];
        assert!(q8::matvec_prefix::<1, 6>(&w, &x, &mut strided));
        assert!(q8::single_rows::<4>(&w, &packed, &mut compact));
        assert_eq!(compact.map(f32::to_bits), strided.map(|row| row[0].to_bits()));
    }
}

#[test]
fn compact_reject_preserves_correction_and_ties() {
    let mut seed = 137u32;
    let mut block = || Block {
        scale: 0x3801u16.to_le_bytes(),
        values: std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as i8
        }),
    };
    for width in [5, 64] {
        let x: Vec<_> = (0..2 * width).map(|_| block()).collect();
        let mut w: Vec<_> = (0..515 * width).map(|_| block()).collect();
        w[514 * width..].copy_from_slice(&x[..width]);
        let full = trimmed_greedy::<2>(&w, &x).unwrap();
        assert_eq!(full[0], 514);
        COMPACT_REJECT.set(true);
        assert_eq!(reject_pair(&w, &x, 514).unwrap(), (full, 0));
        assert_eq!(reject_pair_with_candidates(&w, &x, 0, &[514]).unwrap(), ([514, 0], 515));
        w[width..2 * width].copy_from_slice(&x[..width]);
        assert_eq!(reject_pair_with_candidates(&w, &x, 514, &[1]).unwrap(), ([1, 0], 515));
        assert_eq!(reject_pair(&w, &x, 514).unwrap().0, [1, 0]);
        COMPACT_REJECT.set(false);
    }
}

#[test]
fn reject_pair_preserves_accepted_and_corrected_ids() {
    let block = |v| Block { scale: 0x3c00u16.to_le_bytes(), values: [v; 32] };
    let mut w = vec![block(1); 1027];
    w[1] = block(2);
    w[1025] = block(3);
    w[1026] = block(-128);
    let x = [block(1), block(-1)];
    let reference = trimmed_greedy::<2>(&w, &x).unwrap();
    assert_eq!(reference, [1025, 1026]);
    assert_eq!(reject_pair(&w, &x, 1025).unwrap(), (reference, 0));
    let (ids, skipped) = reject_pair(&w, &x, 0).unwrap();
    assert_eq!(ids, [reference[0], 0]);
    if !active() {
        assert_eq!(skipped, 1027 - 256);
    }
    // A witness need not be the correction. The winning row is in the last tile.
    assert_eq!(reject_pair_with_candidates(&w, &x, 0, &[1]).unwrap(), ([1025, 0], 1027));
    assert_eq!(reject_pair_with_candidates(&w, &x, 1025, &[usize::MAX, 1, 1025]).unwrap(), (reference, 0));
    w[1] = block(3);
    assert_eq!(reject_pair_with_candidates(&w, &x, 1025, &[1]).unwrap(), ([1, 0], 1027));
    assert_eq!(reject_pair_with_candidates(&w, &x, 1, &[1025]).unwrap(), ([1, 1026], 0));
    assert_eq!(reject_pair(&w, &x, 1).unwrap(), ([1, 1026], 0));
    assert_eq!(reject_pair(&w, &x, 1025).unwrap().0, [1, 0]);
    assert!(reject_pair(&w, &x, 1027).is_err());
}

pub const UNROLLED_HEAD: u16 = 1;

// A trimmed DFlash proposal still needs the first rejected token's score.
// Reuse activation corrections and scales across the entire vocabulary.
// The original row-major weights remain available for draft rescoring.
pub fn packed_pair_head(w: &[Block], x: &[Block], bits: u16) -> std::io::Result<[u64; 2]> {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    if bits == UNROLLED_HEAD {
        let pair = q8::prepare_pair(x).ok_or(std::io::ErrorKind::InvalidInput)?;
        return winners::<2, 256>(w, x.len() / 2, |tile, y| {
            q8::unrolled_prefix(tile, std::slice::from_ref(&pair), y)
        });
    } else if !x.is_empty() && x.len().is_multiple_of(2) && matches!(bits, 256 | 512) {
        let packed: Vec<_> = q8::packed::dual(x).collect();
        let kernel = if bits == 256 {
            q8::packed::apply_dual_ymm::<2>
        } else {
            q8::packed::apply_dual::<2>
        };
        return winners::<2, 256>(w, x.len() / 2, |tile, y| kernel(tile, &packed, y));
    }
    let _ = (w, x, bits);
    Err(std::io::ErrorKind::InvalidInput.into())
}

pub fn trimmed_greedy<const N: usize>(w: &[Block], x: &[Block]) -> std::io::Result<[u64; N]> {
    if !(2..=5).contains(&N) || x.is_empty() || !x.len().is_multiple_of(N) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let width = x.len() / N;
    #[cfg(all(
        test,
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    if let rows @ (2 | 3) = HEAD_ROWS.get()[N - 2] {
        // Pack once per verification, outside the parallel vocabulary scan.
        let packed: Vec<_> = q8::packed::pack_columns::<N>(x).collect();
        let kernel = match rows {
            2 => q8::packed::apply_columns::<2, N>,
            _ => q8::packed::apply_columns::<3, N>,
        };
        return winners::<N, 256>(w, width, |tile, y| kernel(tile, &packed, y));
    }
    winners::<N, 256>(w, width, |tile, y| q8::matvec_columns(tile, x, y))
}

pub fn greedy<const N: usize>(w: &[Block], x: &[Block]) -> std::io::Result<[u64; N]> {
    if !matches!(N, 1 | 2 | 6) || x.is_empty() || !x.len().is_multiple_of(N) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let width = x.len() / N;
    if N == 2 {
        return winners::<N, 256>(w, width, |tile, y| q8::matvec_columns(tile, x, y));
    }
    if N == 1 {
        if w.len() >= 262144 && (PACK_SINGLE.get() || SINGLE_PAIRS.get()) {
            // Pack once per token and share the input across vocabulary tiles.
            let packed: Vec<_> = x.iter().map(q8::Single::pack).collect();
            let kernel = prepared_kernel();
            return winners::<N, 256>(w, width, |tile, y| {
                kernel(tile, &packed, y.as_flattened_mut())
            });
        }
        let kernel = single_kernel();
        return winners::<N, 256>(w, width, |tile, y: &mut [[f32; N]]| {
            kernel(tile, x, y.as_flattened_mut())
        });
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        )
    ))]
    if w.len() / width >= PACK_MIN_ROWS.get() {
        return winners::<N, 256>(w, width, packed_head(x, w.len() / width));
    }
    winners::<N, 256>(w, width, |tile, y: &mut [[f32; N]]| {
        q8::matvec6(tile, x, y.as_flattened_mut().as_chunks_mut::<6>().0)
    })
}

#[test]
fn prepared_single_head_matches_all_tiles() {
    let mut seed = 17u32;
    let mut block = || Block {
        scale: [0, 60],
        values: std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as i8
        }),
    };
    let x: Vec<_> = (0..64).map(|_| block()).collect();
    let mut w: Vec<_> = (0..4099 * 64).map(|_| block()).collect();
    w[4098 * 64..].copy_from_slice(&x);
    let baseline = greedy::<1>(&w, &x).unwrap();
    assert_eq!(baseline, [4098]);
    let mut raw = vec![0.; 4099];
    assert!(single_kernel()(&w, &x, &mut raw));
    let packed: Vec<_> = x.iter().map(q8::Single::pack).collect();
    for mode in 1..=3 {
        PACK_SINGLE.set(mode == 1);
        SINGLE_PAIRS.set(mode >= 2);
        GROUP_SCALES.set(mode == 3);
        let mut scores = vec![0.; raw.len()];
        assert!(prepared_kernel()(&w, &packed, &mut scores));
        assert!(raw.iter().zip(scores).all(|(a,b)| a.to_bits() == b.to_bits()));
        assert_eq!(greedy::<1>(&w, &x).unwrap(), baseline);
    }
    SINGLE_PAIRS.set(false);
    GROUP_SCALES.set(false);
}

#[test]
#[ignore = "synthetic Q8 vocabulary, four threads"]
fn profile_prepared_single_head() {
    let mut seed = 17u32;
    let w: Vec<_> = (0..248320 * 64).map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        Block { scale: [0, 60], values: [(seed >> 24) as i8; 32] }
    }).collect();
    rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
        let mut times = [vec![], vec![], vec![], vec![]];
        for round in 0..18 {
            let mut expected = None;
            let x = &w[round * 64..(round + 1) * 64];
            for j in 0..4 {
                let mode = if round % 2 == 0 { j } else { 3 - j };
                PACK_SINGLE.set(mode == 1);
                SINGLE_PAIRS.set(mode >= 2);
                GROUP_SCALES.set(mode == 3);
                let start = std::time::Instant::now();
                let id = greedy::<1>(&w, x).unwrap();
                let ns = start.elapsed().as_nanos();
                assert_eq!(*expected.get_or_insert(id), id);
                if round >= 2 {
                    times[mode].push(ns);
                }
            }
        }
        println!("head_ns raw,prepared,pairs,scales={:?}", times.map(|mut a| {
            a.sort_unstable();
            (a[7] + a[8]) / 2
        }));
    });
}

#[test]
fn ragged_chunks_match_serial() {
    let rows = 515;
    let w = (0..rows * 64)
        .map(|i| Block {
            scale: [0, 60],
            values: [(i % 101) as i8; 32],
        })
        .collect::<Vec<_>>();
    let x = &w[..384];
    let mut single = vec![0.; rows];
    let mut six = vec![[0.; 6]; rows];
    assert!(q8::matvec(&w, &x[..64], &mut single));
    assert!(q8::matvec6(&w, x, &mut six));
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            let mut a = vec![0.; rows];
            let mut b = vec![[0.; 6]; rows];
            assert!(matvec(&w, &x[..64], &mut a));
            PACK_MIN_ROWS.set(0);
            assert!(matvec6(&w, x, &mut b));
            assert_eq!(single, a);
            assert_eq!(six, b);
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            {
                vnni::ZMM.set(true);
                b.fill([f32::NAN; 6]);
                assert!(matvec6(&w, x, &mut b));
                assert_eq!(six, b);
            }
            EXPAND_Q8.set(true);
            b.fill([f32::NAN; 6]);
            assert!(matvec6(&w, x, &mut b));
            assert_eq!(six, b);
            assert!(!matvec6(&w[1..], x, &mut b));
        });
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "dotprod"),
    all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    )
))]
#[test]
#[ignore = "synthetic Q8 six-column throughput, run in release mode"]
fn profile_pack_q8() {
    use std::{hint::black_box, time::Instant};
    for (n, m) in [
        (64, 12288),
        (256, 260),
        (128, 2048),
        (8, 8192),
        (16, 2048),
        (64, 515),
    ] {
        let w = (0..n * m)
            .map(|i| q8::Block {
                scale: (0x1800 + (i % 4096) as u16).to_le_bytes(),
                values: std::array::from_fn(|j| (i * 31 + j * 13) as i8),
            })
            .collect::<Vec<_>>();
        let x = &w[..6 * n];
        let mut a = vec![[0.; 6]; m];
        let mut b = a.clone();
        let mut c = a.clone();
        let mut ts = [vec![], vec![], vec![]];
        for i in 0..23 {
            for j in [i % 3, (i + 1) % 3, (i + 2) % 3] {
                let now = Instant::now();
                if j == 0 {
                    assert!(q8::matvec6(black_box(&w), x, &mut a))
                } else if j == 2 {
                    assert!(q8::packed::apply_expanded(
                        black_box(&w),
                        &q8::packed::expand(x).collect::<Vec<_>>(),
                        &mut c
                    ))
                } else {
                    assert!(q8::packed::apply(
                        black_box(&w),
                        &q8::packed::pack(x).collect::<Vec<_>>(),
                        &mut b
                    ))
                }
                if i >= 2 {
                    ts[j].push(now.elapsed().as_nanos());
                }
            }
            assert_eq!(a, b);
            assert_eq!(a, c);
        }
        for t in &mut ts {
            t.sort()
        }
        println!(
            "{}x{} direct_ns={} packed_ns={} expanded_ns={} speedup={:.3}",
            n * 32,
            m,
            ts[0][10],
            ts[1][10],
            ts[2][10],
            ts[0][10] as f64 / ts[2][10] as f64
        )
    }
}
#[test]
fn tiled_greedy_ties_tails_and_invalid_values() {
    let zero = Block {
        scale: 0x3c00u16.to_le_bytes(),
        values: [0; 32],
    };
    let mut x = [zero; 6];
    let mut w = vec![zero; 515];
    let ids = [256, 514, 4, 255, 512, 257];
    for (i, &id) in ids.iter().enumerate() {
        x[i].values[i] = 1;
        w[id].values[i] = 31;
    }
    w[513].values[0] = 31;
    let all: Vec<_> = (0..36).map(|i| x[(i + i / 6) % 6]).collect();
    let expected = std::array::from_fn(|i| ids[(i + i / 6) % 6] as u64);
    let wide: Vec<_> = all.iter().chain(all.iter().rev()).copied().collect();
    let wanted: [u64; 72] = std::array::from_fn(|i| expected[if i < 36 { i } else { 71 - i }]);
    assert!(verify_grouped::<72>(&w, &wide[..71], false).is_err());
    assert!(verify36(&w, &all[..35], false).is_err());
    let check = || {
        assert_eq!(verify36(&w, &all, false).unwrap(), expected);
        assert_eq!(verify_grouped::<72>(&w, &wide, false).unwrap(), wanted);
        assert_eq!(
            verify_grouped::<12>(&w, &all[..12], false).unwrap(),
            expected[..12]
        );
        assert_eq!(
            verify_grouped::<18>(&w, &all[..18], false).unwrap(),
            expected[..18]
        );
        assert_eq!(
            verify_grouped::<24>(&w, &all[..24], false).unwrap(),
            expected[..24]
        );
        assert_eq!(
            verify_grouped::<30>(&w, &all[..30], false).unwrap(),
            expected[..30]
        );

        assert_eq!(greedy::<2>(&w, &x[..2]).unwrap(), [256, 514]);
        assert!(greedy::<2>(&w, &x[..3]).is_err());
        assert_eq!(greedy::<1>(&w, &x[..1]).unwrap(), [256]);
        assert_eq!(greedy::<6>(&w, &x).unwrap(), ids.map(|i| i as u64));
    };
    check();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        for rows in [64, 48, 96] {
            VERIFY_ROWS.set(rows);
            PACK_MIN_ROWS.set(usize::MAX);
            check();
            PACK_MIN_ROWS.set(515);
            check();
            EXPAND_Q8.set(true);
            check();
            EXPAND_Q8.set(false);
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            {
                vnni::ZMM.set(true);
                check();
                macro_rules! stream {
                    ($n:literal) => {
                        assert_eq!(
                            verify_grouped::<$n>(&w, &all[..$n], true).unwrap(),
                            expected[..$n]
                        );
                    };
                }
                stream!(12);
                stream!(18);
                stream!(24);
                stream!(30);
                stream!(36);
                assert_eq!(verify_grouped::<72>(&w, &wide, true).unwrap(), wanted);
            }
        }
        VERIFY_ROWS.set(64);
        assert_eq!(greedy::<6>(&w[..4], &x).unwrap(), [0; 6]);
        assert!(greedy::<6>(&w, &x[..5]).is_err());
        assert!(greedy::<1>(&w, &x[..2]).is_err());
        assert!(greedy::<1>(&[], &x[..1]).is_err());
    });
    w[500].scale = 0x7e00u16.to_le_bytes();
    pool.install(|| {
        assert_eq!(
            greedy::<6>(&w, &x).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        assert_eq!(
            greedy::<1>(&w, &x[..1]).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
    });
}

#[test]
fn trimmed_head_matches_six() {
    compare_trimmed_head(515, 1);
}
#[test]
#[ignore = "synthetic Q8 output layer for two to five live DFlash positions"]
fn profile_trimmed_head() {
    compare_trimmed_head(248320, 18);
}
#[cfg(test)]
fn compare_trimmed_head(rows: usize, rounds: usize) {
    let mut seed = 1234567u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut block = || Block {
        scale: (0x2400 + (next() % 2048) as u16).to_le_bytes(),
        values: std::array::from_fn(|_| next() as i8),
    };
    let w: Vec<_> = (0..rows * 64).map(|_| block()).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    // Six raw, six packed, then widths 2..5 for each of raw, two and three rows.
    const MODES: usize = 14;
    let mut samples: [Vec<u128>; MODES] = Default::default();
    for round in 0..rounds {
        let x: Vec<_> = (0..384).map(|_| block()).collect();
        let mut results = [[0; 6]; MODES];
        pool.install(|| {
            let prior = PACK_MIN_ROWS.get();
            let prior_rows = HEAD_ROWS.get();
            for offset in 0..MODES {
                let mode = (round + offset) % MODES;
                PACK_MIN_ROWS.set(if mode == 1 { 0 } else { usize::MAX });
                HEAD_ROWS.set(
                    [match mode {
                        0..=5 => 0,
                        6..=9 => 2,
                        _ => 3,
                    }; 4],
                );
                let start = std::time::Instant::now();
                match mode {
                    0 | 1 => results[mode] = greedy::<6>(&w, &x).unwrap(),
                    2 | 6 | 10 => results[mode][..2]
                        .copy_from_slice(&trimmed_greedy::<2>(&w, &x[..128]).unwrap()),
                    3 | 7 | 11 => results[mode][..3]
                        .copy_from_slice(&trimmed_greedy::<3>(&w, &x[..192]).unwrap()),
                    4 | 8 | 12 => results[mode][..4]
                        .copy_from_slice(&trimmed_greedy::<4>(&w, &x[..256]).unwrap()),
                    _ => results[mode][..5]
                        .copy_from_slice(&trimmed_greedy::<5>(&w, &x[..320]).unwrap()),
                }
                if round >= 4 {
                    samples[mode].push(start.elapsed().as_micros());
                }
            }
            HEAD_ROWS.set(prior_rows);
            PACK_MIN_ROWS.set(prior);
        });
        assert_eq!(results[0], results[1]);
        for (mode, result) in results.iter().enumerate().skip(2) {
            let n = 2 + (mode - 2) % 4;
            assert_eq!(results[0][..n], result[..n], "mode={mode}");
        }
    }
    if rounds > 4 {
        let medians = samples.map(|mut v| {
            v.sort_unstable();
            (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2
        });
        println!("head_rows={rows} six_packed_raw2to5_rows2_rows3_us={medians:?}");
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
fn packed_columns<const N: usize>(
    w: &[Block],
    x: &[Block],
    out: &mut [[f32; N]],
    rows: usize,
) -> bool {
    if x.is_empty() || !x.len().is_multiple_of(N) {
        return false;
    }
    if matches!(rows, 4 | 5) && N != 2 {
        return split(w, x, out, x.len() / N, q8::matvec_columns);
    }
    if N == 2 && matches!(rows, 4 | 5) {
        let p: Vec<_> = q8::packed::dual(x).collect();
        let kernel = if rows == 5 {
            q8::packed::apply_dual_ymm::<N>
        } else {
            q8::packed::apply_dual::<N>
        };
        return split(w, &p, out, p.len(), kernel);
    }
    let p: Vec<_> = q8::packed::pack_columns::<N>(x).collect();
    let kernel = match rows {
        2 => q8::packed::apply_columns::<2, N>,
        3 => q8::packed::apply_columns::<3, N>,
        _ => return false,
    };
    split(w, &p, out, p.len(), kernel)
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[test]
#[ignore = "paired Q8 projections with packing included"]
fn profile_q8_widths() {
    fn run<const N: usize>(w: &[Block], width: usize, x: &[Block]) {
        let mut samples: [Vec<u128>; 3] = Default::default();
        let mut results: [Vec<[f32; N]>; 3] =
            std::array::from_fn(|_| vec![[0.; N]; w.len() / width]);
        for round in 0..24 {
            let input = &x[round..round + N * width];
            for i in 0..3 {
                let m = (round + i) % 3;
                let now = std::time::Instant::now();
                let out = &mut results[m];
                assert!(if m == 0 {
                    split(w, input, out, width, q8::matvec_columns)
                } else {
                    packed_columns(w, input, out, m + 1)
                });
                if round >= 3 {
                    samples[m].push(now.elapsed().as_nanos());
                }
            }
            for y in &results[1..] {
                assert!(results[0]
                    .as_flattened()
                    .iter()
                    .zip(y.as_flattened())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
        let [raw, two, three] = samples.map(|mut s| {
            s.sort_unstable();
            s[s.len() / 2] / 1000
        });
        eprintln!(
            "q8_width n={N} k={} rows={} raw_us={raw} pair_us={two} triple_us={three}",
            width * 32,
            w.len() / width
        );
    }
    let mut seed = 19u32;
    let mut make = |n: usize| {
        (0..n)
            .map(|i| Block {
                scale: (0x1800 + (i % 1024) as u16).to_le_bytes(),
                values: std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as i8
                }),
            })
            .collect::<Vec<_>>()
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            for (width, rows) in [(64, 9216), (128, 2048), (64, 513)] {
                let w = make(width * rows);
                let x = make(width * 6 + 24);
                run::<2>(&w, width, &x);
                run::<3>(&w, width, &x);
                run::<4>(&w, width, &x);
                run::<5>(&w, width, &x);
                run::<6>(&w, width, &x);
            }
        });
}


#[test]
#[ignore = "synthetic 248320-row Q8 head, four workers"]
fn profile_cross_reject() {
    const ROWS: usize = 248320;
    let block = |v| Block { scale: 0x3c00u16.to_le_bytes(), values: [v; 32] };
    let mut w = vec![block(0); ROWS * 64];
    let last = ROWS - 1;
    w[last * 64..].fill(block(2));
    let x = [block(1); 3 * 64];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        let gold = trimmed_greedy::<3>(&w, &x).unwrap();
        assert_eq!(gold, [last as u64; 3]);
        for first in [last as u64, 0] {
            let draft = [first, last as u64];
            let mut samples: [Vec<_>; 2] = Default::default();
            for k in 0..28 {
                let mode = usize::from(matches!(k % 4, 1 | 2));
                let start = std::time::Instant::now();
                let (ids, skipped) = reject_tiles::<3>(&w, &x, &draft, &[], mode == 1,
                    |tile, rows| q8::matvec_columns(tile, &x, rows)).unwrap();
                let elapsed = start.elapsed().as_micros();
                if first == 0 {
                    assert_eq!(ids, [gold[0], 0, 0]);
                    if mode == 1 {
                        assert_eq!(skipped, ROWS * 2);
                    }
                } else {
                    assert_eq!(ids, gold);
                    assert_eq!(skipped, 0);
                }
                if k >= 4 {
                    samples[mode].push(elapsed);
                }
            }
            let [before, after] = samples.map(|mut v| {
                v.sort_unstable();
                (v[5] + v[6]) / 2
            });
            println!("cross_reject mismatch={} baseline_us={before} cross_us={after}", first == 0);
        }
    });
}
