//! Greedy vocabulary search that reads a four- to six-bit head first and rescores
//! every row that could still win. `Bound::Proven` equals a scan of all Q8_0
//! rows. `Bound::Likely` assumes that omitted bits act like independent noise.
use qrox::q8::{
    self,
    coarse::{norm, Input, Panel},
    Block,
};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const B: usize = 64;
/// Calls served by the full scan after the bound failed to narrow the search.
const PAUSE: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bound {
    /// Cauchy-Schwarz. Never drops the winner, but needs a clear winner.
    Proven,
    /// Five bits with the same conservative bound.
    Five,
    /// Same bound with a smaller quantization error.
    Six,
    /// Eight standard deviations of independent errors. Not a guarantee.
    Likely,
    /// Tighter heuristic for proposals only. Never select target tokens with it.
    Draft,
}
impl Bound {
    fn factor(self) -> f32 {
        match self {
            Self::Proven | Self::Five | Self::Six => 1.,
            Self::Draft => 2. / ((32 * B) as f32).sqrt(),
            Self::Likely => 8. / ((32 * B) as f32).sqrt(),
        }
    }
}

pub struct Head {
    panels: Vec<Panel<B>>,
    five: Vec<Panel<B, 320>>,
    six: Vec<Panel<B, 384>>,
    pub bound: Bound,
    pause: usize,
    skip: AtomicUsize,
    passes: [AtomicUsize; 3],
    calls: AtomicUsize,
    rescored: AtomicUsize,
    fallbacks: AtomicUsize,
}

struct Found<const N: usize> {
    floor: [f32; N],
    seed: [usize; N],
    rows: [Vec<(f32, usize)>; N],
    finite: bool,
}

impl Head {
    pub fn pack(w: &[Block], bound: Bound) -> Option<Self> {
        if w.is_empty() || !w.len().is_multiple_of(16 * B) {
            return None;
        }
        Some(Self {
            panels: if matches!(bound, Bound::Five | Bound::Six) {
                Vec::new()
            } else {
                w.par_chunks_exact(16 * B)
                    .map(Panel::pack)
                    .collect::<Option<_>>()?
            },
            five: if bound == Bound::Five {
                w.par_chunks_exact(16 * B)
                    .map(Panel::pack)
                    .collect::<Option<_>>()?
            } else {
                Vec::new()
            },
            six: if bound == Bound::Six {
                w.par_chunks_exact(16 * B)
                    .map(Panel::pack)
                    .collect::<Option<_>>()?
            } else {
                Vec::new()
            },
            bound,
            pause: PAUSE,
            skip: 0.into(),
            passes: Default::default(),
            calls: 0.into(),
            rescored: 0.into(),
            fallbacks: 0.into(),
        })
    }
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.panels[..])
            + std::mem::size_of_val(&self.five[..])
            + std::mem::size_of_val(&self.six[..])
    }
    /// Columns searched, rows rescored from Q8_0, and full scans since last read.
    pub fn take_stats(&self) -> [usize; 3] {
        [&self.calls, &self.rescored, &self.fallbacks].map(|v| v.swap(0, Relaxed))
    }

    /// Requests, packed scans attempted, and Q8 scans (including paused requests).
    pub fn take_passes(&self) -> [usize; 3] {
        self.passes.each_ref().map(|v| v.swap(0, Relaxed))
    }

    pub fn greedy<const N: usize>(&self, w: &[Block], x: &[Block]) -> std::io::Result<[u64; N]> {
        if x.len() != N * B
            || w.len() != (self.panels.len() + self.five.len() + self.six.len()) * 16 * B
        {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        self.calls.fetch_add(N, Relaxed);
        // One decoder drives this head, so a relaxed counter is sufficient.
        let skip = self.skip.load(Relaxed);
        self.passes[0].fetch_add(1, Relaxed);
        if skip == 0 {
            self.passes[1].fetch_add(1, Relaxed);
        }
        if skip > 0 {
            self.skip.store(skip - 1, Relaxed);
        } else if let Some(ids) = self.search(w, x) {
            return Ok(ids);
        } else {
            self.skip.store(self.pause, Relaxed);
        }
        // Too many possible winners or a non-finite value. The full scan
        // keeps its own validation and error handling.
        self.passes[2].fetch_add(1, Relaxed);
        self.fallbacks.fetch_add(N, Relaxed);
        crate::parallel::greedy(w, x)
    }

    fn search<const N: usize>(&self, w: &[Block], x: &[Block]) -> Option<[u64; N]> {
        if !self.five.is_empty() {
            self.search_panels(w, x, &self.five)
        } else if self.six.is_empty() {
            self.search_panels(w, x, &self.panels)
        } else {
            self.search_panels(w, x, &self.six)
        }
    }

    fn search_panels<const N: usize, const BYTES: usize>(
        &self,
        w: &[Block],
        x: &[Block],
        panels: &[Panel<B, BYTES>],
    ) -> Option<[u64; N]> {
        let input: [[Input; N]; B] =
            std::array::from_fn(|b| std::array::from_fn(|c| Input::new(&x[c * B + b])));
        let norms: [f32; N] = std::array::from_fn(|c| norm(&x[c * B..][..B]) * self.bound.factor());
        let grain = panels
            .len()
            .div_ceil(rayon::current_num_threads() * 4)
            .max(1);
        let parts: Vec<Found<N>> = panels
            .par_chunks(grain)
            .enumerate()
            .map(|(i, panels)| scan(panels, i * grain * 16, &input, &norms))
            .collect();
        if parts.iter().any(|p| !p.finite) {
            return None;
        }
        let mut jobs = Vec::new();
        for c in 0..N {
            let leader = parts
                .iter()
                .max_by(|a, b| a.floor[c].total_cmp(&b.floor[c]))?;
            let mut floor = leader.floor[c];
            // One exact score can remove the uncertainty on the lower side.
            // Keep equal upper bounds for the usual lowest-ID tie break.
            if matches!(self.bound, Bound::Proven | Bound::Five | Bound::Six)
                && norms[c] > 0.
                && parts
                    .iter()
                    .flat_map(|p| &p.rows[c])
                    .filter(|(ceiling, _)| *ceiling >= floor)
                    .nth(16)
                    .is_some()
            {
                let id = leader.seed[c];
                let mut score = [f32::NAN];
                q8::matvec(&w[id * B..][..B], &x[c * B..][..B], &mut score);
                self.rescored.fetch_add(1, Relaxed);
                if !score[0].is_finite() {
                    return None;
                }
                floor = floor.max(score[0]);
            }
            jobs.extend(
                parts
                    .iter()
                    .flat_map(|p| &p.rows[c])
                    .filter(|(ceiling, _)| *ceiling >= floor)
                    .map(|&(_, id)| (c, id)),
            );
        }
        // Scattered rows cost more than streamed rows. Cap the extra reads.
        if jobs.len() > (panels.len() * N).max(16) {
            return None;
        }
        self.rescored.fetch_add(jobs.len(), Relaxed);
        let scores: Vec<f32> = jobs
            .par_iter()
            .with_min_len(64)
            .map(|&(c, id)| {
                let mut y = [f32::NAN];
                q8::matvec(&w[id * B..][..B], &x[c * B..][..B], &mut y);
                y[0]
            })
            .collect();
        let mut best = [(f32::NEG_INFINITY, 0); N];
        // Jobs are in ascending row order, so ties keep the smallest ID.
        for (&(c, id), &score) in jobs.iter().zip(&scores) {
            if !score.is_finite() {
                return None;
            }
            if score > best[c].0 {
                best[c] = (score, id as u64);
            }
        }
        Some(best.map(|(_, id)| id))
    }
}

fn scan<const N: usize, const BYTES: usize>(
    panels: &[Panel<B, BYTES>],
    start: usize,
    input: &[[Input; N]; B],
    norms: &[f32; N],
) -> Found<N> {
    let mut found = Found {
        floor: [f32::NEG_INFINITY; N],
        seed: [0; N],
        rows: std::array::from_fn(|_| Vec::new()),
        finite: norms.iter().all(|n| n.is_finite()),
    };
    let mut y = [[0.; 16]; N];
    for (i, panel) in panels.iter().enumerate() {
        panel.score(input, &mut y);
        for c in 0..N {
            // The packed radius has room for these final f32 roundings.
            let reach = panel.radius.map(|r| r * norms[c]);
            let low: [f32; 16] = std::array::from_fn(|r| y[c][r] - reach[r]);
            let high: [f32; 16] = std::array::from_fn(|r| y[c][r] + reach[r]);
            found.finite &= low.iter().chain(&high).all(|v| v.is_finite());
            let floor = low.iter().fold(found.floor[c], |m, &v| m.max(v));
            if floor > found.floor[c] {
                found.seed[c] = start + i * 16 + low.iter().position(|&v| v == floor).unwrap();
                found.floor[c] = floor;
            }
            if high.iter().any(|&v| v >= floor) {
                found.rows[c].extend(
                    high.iter()
                        .enumerate()
                        .filter(|(_, &v)| v >= floor)
                        .map(|(r, &v)| (v, start + i * 16 + r)),
                );
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires QROX_Q8_OUTPUT and QROX_Q8_INPUTS, run in release mode"]
    fn profile_exact_head_replay() {
        use crate::parallel::read_profile_blocks as read;
        use std::time::Instant;
        let w = read(std::env::var_os("QROX_Q8_OUTPUT").unwrap());
        let inputs = read(std::env::var_os("QROX_Q8_INPUTS").unwrap());
        assert_eq!(w.len(), 248320 * B);
        assert!(!inputs.is_empty() && inputs.len().is_multiple_of(B));
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        pool.install(|| {
            eprintln!("threads={}", rayon::current_num_threads());
            let now = Instant::now();
            let expected: Vec<_> = inputs
                .chunks_exact(B)
                .map(|x| crate::parallel::greedy::<1>(&w, x).unwrap())
                .collect();
            eprintln!(
                "full columns={} us={}",
                expected.len(),
                now.elapsed().as_micros()
            );
            for bound in [Bound::Proven, Bound::Five, Bound::Six] {
                let mut head = Head::pack(&w, bound).unwrap();
                head.pause = 0;
                let now = Instant::now();
                for (x, id) in inputs.chunks_exact(B).zip(&expected) {
                    assert_eq!(head.greedy::<1>(&w, x).unwrap(), *id);
                }
                eprintln!(
                    "{bound:?} us={} stats={:?}",
                    now.elapsed().as_micros(),
                    head.take_stats()
                );
            }
        });
    }

    #[test]
    fn exact_seed_prunes_overlapping_intervals_and_keeps_lowest_tie() {
        let block = |values| Block {
            scale: 0x3c00u16.to_le_bytes(),
            values,
        };
        let x = vec![block([1; 32]); B];
        // Scores per element: winners 108 in [96,108], others
        // 96.5 in [90.5,96.5]. Only the exact score resolves the overlap.
        let mut w = vec![block(std::array::from_fn(|j| if j < 16 { 88 } else { 105 })); 512 * B];
        for id in [7, 501] {
            w[id * B..][..B].fill(block([108; 32]));
        }
        let head = Head::pack(&w, Bound::Proven).unwrap();
        assert_eq!(head.greedy::<1>(&w, &x).unwrap(), [7]);
        assert_eq!(head.take_stats(), [1, 3, 0]);
    }

    struct Random(u32);
    impl Random {
        fn next(&mut self) -> i32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.0 >> 24) as i8 as i32
        }
        fn block(&mut self) -> Block {
            Block {
                scale: (0x1400 + (self.next() & 127) as u16 * 8).to_le_bytes(),
                values: std::array::from_fn(|_| self.next() as i8),
            }
        }
        /// An activation leaning towards `row`. Larger `noise` hides it more.
        fn near(&mut self, row: &[Block], noise: i32) -> Vec<Block> {
            row.iter()
                .map(|b| Block {
                    scale: 0x2000u16.to_le_bytes(),
                    values: b
                        .values
                        .map(|v| ((v as i32 + noise * self.next()) / (noise + 1)) as i8),
                })
                .collect()
        }
    }

    #[test]
    fn matches_full_scan() {
        let mut rng = Random(11);
        let rows = 512;
        let mut w: Vec<_> = (0..rows * B).map(|_| rng.block()).collect();
        // Exact duplicates check the lowest-ID rule. Row 401 differs from
        // row 300 only in bits the coarse head does not store.
        w.copy_within(90 * B..91 * B, 451 * B);
        w.copy_within(300 * B..301 * B, 401 * B);
        w[401 * B].values[0] = 1;
        w[300 * B].values[0] = 0;
        let mut head = Head::pack(&w, Bound::Proven).unwrap();
        head.pause = 0;
        for (threads, bound) in [
            (1, Bound::Proven),
            (3, Bound::Proven),
            (3, Bound::Likely),
            (3, Bound::Five),
            (3, Bound::Six),
        ] {
            if matches!(bound, Bound::Five | Bound::Six) {
                head = Head::pack(&w, bound).unwrap();
                head.pause = 0;
            }
            head.bound = bound;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for round in 0..8 {
                    let ids = [90, 451, 300, 401, round * 61, rows - 1 - round];
                    let mut x = Vec::new();
                    for id in ids {
                        let row = w[id * B..][..B].to_vec();
                        x.extend(rng.near(&row, [0, 1, 4, 30][round % 4]));
                    }
                    let six = crate::parallel::greedy::<6>(&w, &x).unwrap();
                    assert_eq!(head.greedy::<6>(&w, &x).unwrap(), six);
                    for (x, id) in x.chunks_exact(B).zip(six) {
                        assert_eq!(head.greedy::<1>(&w, x).unwrap(), [id]);
                    }
                }
            });
            let [calls, rescored, fallbacks] = head.take_stats();
            assert_eq!(calls, 8 * 12);
            assert!(rescored >= calls - fallbacks && fallbacks < calls / 2);
            assert_eq!(head.take_stats(), [0; 3]);
        }
    }

    #[test]
    fn falls_back_without_changing_the_result() {
        let mut rng = Random(5);
        let w: Vec<_> = (0..512 * B).map(|_| rng.block()).collect();
        let head = Head::pack(&w, Bound::Proven).unwrap();
        // A zero activation ties every row.
        let mut x = vec![
            Block {
                scale: [0; 2],
                values: [0; 32]
            };
            B
        ];
        assert_eq!(head.greedy::<1>(&w, &x).unwrap(), [0]);
        assert_eq!(head.take_stats(), [1, 0, 1]);
        // The search stays off for PAUSE calls, then runs again.
        let clear = &w[77 * B..][..B];
        for _ in 0..PAUSE {
            assert_eq!(head.greedy::<1>(&w, clear).unwrap(), [77]);
        }
        assert_eq!(head.take_stats(), [PAUSE, 0, PAUSE]);
        assert_eq!(head.take_passes(), [PAUSE + 1, 1, PAUSE + 1]);
        assert_eq!(head.take_passes(), [0; 3]);
        assert_eq!(head.greedy::<1>(&w, clear).unwrap(), [77]);
        assert_eq!(head.take_stats(), [1, 1, 0]);
        x[3].values = [1; 32];
        x[3].scale = 0x7c00u16.to_le_bytes();
        assert!(head.greedy::<1>(&w, &x).is_err());
        assert!(head.greedy::<1>(&w, &x[1..]).is_err());
        assert!(Head::pack(&w[1..], Bound::Proven).is_none());
    }

    #[test]
    #[ignore = "synthetic full-size head, run in release mode"]
    fn profile_coarse_head() {
        use std::time::Instant;
        let threads = std::thread::available_parallelism().unwrap().get().min(4);
        let mut rng = Random(1);
        let rows = 248320;
        let w: Vec<_> = (0..rows * B).map(|_| rng.block()).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let now = Instant::now();
            let mut head = Head::pack(&w, Bound::Proven).unwrap();
            head.pause = 0;
            println!("threads={threads} pack_ms={:.1} full_bytes={} coarse_bytes={}",
                now.elapsed().as_secs_f64() * 1e3, std::mem::size_of_val(&w[..]), head.bytes());
            for (bound, noise) in [Bound::Proven, Bound::Likely]
                .into_iter()
                .flat_map(|b| [1, 4, 8, 16, 32].map(|n| (b, n)))
            {
                head.bound = bound;
                let mut t = [vec![], vec![]];
                for i in 0..12 {
                    let id = (i * 20011 + 5) % rows;
                    let row = w[id * B..][..B].to_vec();
                    let x = rng.near(&row, noise);
                    let mut ids = [[0]; 2];
                    for k in [i % 2, 1 - i % 2] {
                        let now = Instant::now();
                        ids[k] = if k == 0 {
                            crate::parallel::greedy::<1>(&w, &x).unwrap()
                        } else {
                            head.greedy::<1>(&w, &x).unwrap()
                        };
                        t[k].push(now.elapsed().as_micros());
                    }
                    assert_eq!(ids[0], ids[1]);
                }
                t.iter_mut().for_each(|t| t.sort_unstable());
                let [calls, rescored, fallbacks] = head.take_stats();
                println!("bound={bound:?} noise={noise} full_us={} coarse_us={} calls={calls} rescored={rescored} fallbacks={fallbacks}", t[0][6], t[1][6]);
            }
        });
    }
}

mod draft2;
pub(crate) enum Proposal {
    Four(Head),
    Two(draft2::Shortlist),
}
impl Proposal {
    pub fn pack(w: &[Block], two: bool) -> Option<Self> {
        if two {
            draft2::Shortlist::pack(w).map(Self::Two)
        } else {
            Head::pack(w, Bound::Draft).map(Self::Four)
        }
    }
    pub fn bytes(&self) -> usize {
        match self {
            Self::Four(h) => h.bytes(),
            Self::Two(h) => h.bytes(),
        }
    }
    pub fn take_stats(&self) -> [usize; 3] {
        match self {
            Self::Four(h) => h.take_stats(),
            Self::Two(h) => h.take_stats(),
        }
    }
    pub fn propose(&self, w: &[Block], x: &[Block]) -> std::io::Result<u64> {
        match self {
            Self::Four(h) => Ok(h.greedy::<1>(w, x)?[0]),
            Self::Two(h) => h.propose(w, x),
        }
    }
}
