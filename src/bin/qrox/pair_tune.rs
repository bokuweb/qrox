//! Choose between whole experts and four-way row splits on real verifier calls.
use std::sync::{Arc, Mutex};

thread_local! {
    pub(crate) static TUNER: std::cell::RefCell<Option<Arc<Tuner>>> = const { std::cell::RefCell::new(None) };
}

#[derive(Default)]
pub(crate) struct Tuner(Mutex<[[Bin; 9]; 2]>);

const SAMPLES: usize = 8;

#[derive(Default)]
struct Bin {
    calls: usize,
    times: [[u64; SAMPLES]; 2],
    split: bool,
}

impl Bin {
    fn next(&self) -> (bool, bool) {
        if self.calls >= SAMPLES * 2 {
            (self.split, false)
        } else {
            // Reverse every pair to balance warm-up and drift.
            (matches!(self.calls % 4, 1 | 2), true)
        }
    }

    fn record(&mut self, split: bool, ns: u64) {
        if self.calls >= SAMPLES * 2 {
            return;
        }
        self.times[split as usize][self.calls / 2] = ns;
        self.calls += 1;
        if self.calls == SAMPLES * 2 {
            for times in &mut self.times {
                times.sort_unstable();
            }
            let [whole, rows] = self.medians();
            // Retain the original schedule for near ties.
            self.split = rows * 100. < whole * 97.;
        }
    }

    fn medians(&self) -> [f64; 2] {
        self.times
            .map(|t| (t[SAMPLES / 2 - 1] as f64 + t[SAMPLES / 2] as f64) / 2.)
    }
}

impl Tuner {
    // A single generation owns the pool. Never hold a lock or a TLS borrow
    // across a Rayon join, which can execute unrelated work on this worker.
    pub(crate) fn run(&self, gate: u32, shared: usize, dispatch: impl FnOnce(bool)) {
        let kind = (gate - 13) as usize;
        let (split, sample) = {
            let mut bins = self.0.lock().unwrap();
            let bin = &mut bins[kind][shared];
            let trial = bin.next();
            if !trial.1 {
                bin.calls += 1;
            }
            trial
        };
        if !sample {
            return dispatch(split);
        }
        let start = std::time::Instant::now();
        dispatch(split);
        let ns = start.elapsed().as_nanos() as u64;
        self.0.lock().unwrap()[kind][shared].record(split, ns);
    }

    pub(crate) fn report(&self) {
        for (i, bins) in self.0.lock().unwrap().iter().enumerate() {
            for (shared, bin) in bins.iter().enumerate().filter(|(_, b)| b.calls > 0) {
                let gate = 13 + i;
                let calls = bin.calls;
                if calls < SAMPLES * 2 {
                    println!(
                        "mtp_pair_tune gate={gate} shared={shared} calls={calls} choice=sampling"
                    );
                } else {
                    let [whole, rows] = bin.medians();
                    let choice = if bin.split { "split" } else { "whole" };
                    println!("mtp_pair_tune gate={gate} shared={shared} calls={calls} whole_ns={whole:.0} split_ns={rows:.0} choice={choice}");
                }
            }
        }
    }
}

#[test]
fn choice_ignores_outliers_and_near_ties() {
    for (rows, expected) in [(50, true), (98, false), (130, false)] {
        let mut bin = Bin::default();
        for i in 0..16 {
            let (split, sample) = bin.next();
            assert!(sample);
            assert_eq!(split, [false, true, true, false][i % 4]);
            bin.record(
                split,
                if i == 1 {
                    9999
                } else if split {
                    rows
                } else {
                    100
                },
            );
        }
        assert_eq!(bin.next(), (expected, false));
        assert_eq!(bin.medians(), [100., rows as f64]);
    }
}

#[test]
fn live_pair_selection_preserves_router_order() {
    use super::*;
    let tuner = Arc::new(Tuner::default());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let (q, _) = fixture(14, 210, (14, 210), 50);
    let mut r = q;
    r.rotate_left(1);
    let inputs = [q, r];
    let top =
        [0, 4].map(|offset| std::array::from_fn(|j| (offset + (7 - j), 0.01 * (j + 1) as f32)));
    for (kind, size) in [(13, 176), (14, 210)] {
        let layer = test_layer(
            vec![],
            (0..12)
                .map(|i| fixture(kind, size, (14, 210), i).1)
                .collect(),
        );
        let run = || pool.install(|| layer.run_jobs::<48>(&top, &inputs, 16));
        pool.broadcast(|_| TUNER.with_borrow_mut(|slot| *slot = None));
        let reference = run();
        pool.broadcast(|_| {
            TUNER.with_borrow_mut(|slot| *slot = Some(tuner.clone()));
            LIVE_GROUP_SPLIT.set(4);
            LIVE_STACK_PAIR.set(true);
        });
        for _ in 0..18 {
            let out = run();
            assert!(reference
                .as_flattened()
                .iter()
                .zip(out.as_flattened())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
        assert_eq!(tuner.0.lock().unwrap()[(kind - 13) as usize][4].calls, 18);
    }
    tuner.report();
}
