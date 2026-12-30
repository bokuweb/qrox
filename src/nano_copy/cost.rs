//! Fixed and online variants of the expected progress per verification idea in
//! Atomic Engine's draft_policy.hpp. Learn per proposal length, not per
//! match length: structured drafts need not have any matching suffix.
#[derive(Default, Clone, Copy)]
#[repr(C)]
pub struct CostWindow {
    hits: [u32; 4],
    misses: [u32; 4],
    prefix: [u32; 4],
    skipped: [u32; 4],
    bucket: u32,
}

impl CostWindow {
    /// Extra cost per candidate as a percentage of a single decode step.
    /// Probe at least one token so a low estimate can recover after a miss.
    pub fn choose(&mut self, available: usize, extra: u32) -> usize {
        self.select(available, extra, false, true)
    }

    pub fn online(&mut self, available: usize, extra: u32) -> usize {
        self.select(available, extra, true, true)
    }

    fn select(&mut self, available: usize, extra: u32, online: bool, trusted: bool) -> usize {
        let n = available.min(31);
        let b = match n {
            0 => return 0,
            1..=3 => 0,
            4..=7 => 1,
            8..=15 => 2,
            _ => 3,
        };
        self.bucket = b as u32;
        // Preserve the configured window on exact copies. A cold prior
        // would split even a single perfectly predictable record.
        // Short n-grams alone are weak evidence. Price the first attempt
        // with the prior and unlock full depth on a successful probe.
        if self.misses[b] == 0 && (!online || (extra < 100 && (trusted || self.hits[b] > 0))) {
            return n;
        }
        // Start with three successes and one failure. The prior is independent
        // of all previous requests and is reset along with the server slot.
        let hit = self.hits[b] as f64 + 3.;
        let q = hit / (hit + self.misses[b] as f64 + 1.);
        let (mut best, mut score) = (1, 0.);
        let prefix = (self.prefix[b] as usize).min(n);
        let (mut reach, mut expected) = (1., 1.);
        for k in 1..=n {
            if !online || k > prefix {
                reach *= q;
            }
            expected += reach;
            let rate = expected / (100. + k as f64 * extra as f64);
            if rate > score {
                best = k;
                score = rate;
            }
        }
        // Compare against an ordinary target step. Occasionally probe again
        // even when recent history makes every draft look unprofitable.
        if online && score <= 0.01 {
            if self.skipped[b] < 7 {
                self.skipped[b] += 1;
                return 0;
            }
            self.skipped[b] = 0;
            return 1;
        }
        self.skipped[b] = 0;
        // A recurring field boundary makes consecutive successes correlated.
        // Keep the last verified prefix until a shorter rejection disproves it.
        if online {
            best
        } else {
            best.max(prefix)
        }
    }

    pub fn observe(&mut self, offered: usize, accepted: usize) {
        if offered == 0 {
            return;
        }
        let b = (self.bucket & 3) as usize;
        if self.hits[b].saturating_add(self.misses[b]) >= 64 {
            self.hits[b] /= 2;
            self.misses[b] = self.misses[b].div_ceil(2);
        }
        // After the first rejection the rest of the draft is unobserved.
        self.hits[b] += accepted.min(offered).min(31) as u32;
        if accepted < offered {
            self.prefix[b] = accepted.min(31) as u32;
            self.misses[b] += 1;
        }
    }
}

#[no_mangle]
pub extern "C" fn qrox_cost_choose(window: &mut CostWindow, n: usize, extra: u32) -> usize {
    window.choose(n, extra)
}
#[no_mangle]
pub extern "C" fn qrox_cost_observe(window: &mut CostWindow, offered: usize, accepted: usize) {
    window.observe(offered, accepted);
}

#[test]
fn costs_and_feedback_control_depth_without_crossing_buckets() {
    let mut a = CostWindow::default();
    assert_eq!(a.choose(0, 25), 0);
    assert_eq!(a.choose(80, 0), 31);
    assert_eq!(a.choose(31, 25), 31);
    a.observe(31, 3);
    let initial = a.choose(31, 25);
    assert!((2..31).contains(&initial));
    let mut bad = a;
    for _ in 0..100 {
        let n = a.choose(31, 25);
        a.observe(n, n);
        let n = bad.choose(31, 25);
        bad.observe(n, 0);
    }
    assert!(a.choose(31, 25) > initial);
    assert_eq!(bad.choose(31, 25), 1);
    assert_eq!(bad.choose(7, 25), a.choose(7, 25));
    assert_eq!(a.choose(1, 25), 1);
    a.observe(0, 0);
    assert_eq!(a.misses[0], 0);
    a.observe(1, 3);
    assert_eq!(a.hits[0], 1);
    assert_eq!(a.misses[0], 0);
    a.choose(12, 25);
    a.observe(9, 2);
    assert_eq!((a.hits[2], a.misses[2]), (2, 1));
}

/// One estimator per active slot count. Only feed whole decode batches.
/// Estimate the extra time per candidate relative to a plain decode batch,
/// amortizing shared work across the slots that produced that batch.
#[repr(C)]
#[derive(Default)]
pub struct BatchCost {
    base: f64,
    marginal: f64,
    plain_samples: u32,
    draft_samples: u32,
}

impl BatchCost {
    pub fn record(&mut self, slots: u32, tokens: u32, us: u64) -> u32 {
        if slots > 0 && tokens >= slots && us > 0 {
            let elapsed = us as f64;
            if tokens == slots {
                self.base = smooth(self.base, elapsed, self.plain_samples, 0.);
                self.plain_samples = self.plain_samples.saturating_add(1);
            } else if self.plain_samples >= 3 {
                let delta = (elapsed - self.base).max(0.) * slots as f64 / (tokens - slots) as f64;
                self.marginal = smooth(
                    self.marginal,
                    delta.min(self.base * 3.),
                    self.draft_samples,
                    self.base * 0.1,
                );
                self.draft_samples = self.draft_samples.saturating_add(1);
            }
        }
        if self.draft_samples == 0 || self.base <= 0. {
            return 25;
        }
        // On short requests there may be only one or two verified drafts.
        // Blend them into the prior rather than ignoring the entire trace.
        let weight = self.draft_samples.min(3) as f64 / 3.;
        let pct = 25. + weight * (100. * self.marginal / self.base - 25.);
        (pct + 0.5).clamp(1., 300.) as u32
    }
}

fn smooth(prev: f64, sample: f64, count: u32, floor: f64) -> f64 {
    if count == 0 {
        return sample;
    }
    // Limit a single scheduler stall to a fraction of the estimate.
    let bounded = if count >= 3 {
        sample.min((prev * 3.).max(floor))
    } else {
        sample
    };
    prev + (bounded - prev) / (count.min(7) + 1) as f64
}

#[no_mangle]
pub extern "C" fn qrox_cost_record(state: &mut BatchCost, slots: u32, tokens: u32, us: u64) -> u32 {
    state.record(slots, tokens, us)
}

#[no_mangle]
pub extern "C" fn qrox_cost_online(
    window: &mut CostWindow,
    n: usize,
    pct: u32,
    trusted: bool,
) -> usize {
    window.select(n, pct, true, trusted)
}

#[test]
fn normalizes_parallel_cost_and_recovers_after_skips() {
    let mut batch = BatchCost::default();
    assert_eq!(batch.record(0, 0, 0), 25);
    assert_eq!(batch.record(4, 8, 500), 25);
    for _ in 0..3 {
        batch.record(4, 4, 1000);
    }
    assert_eq!(batch.record(4, 12, 1800), 30);
    assert_eq!(batch.record(4, 12, 1800), 35);
    assert_eq!(batch.record(4, 12, 1800), 40);
    assert_eq!(batch.record(4, 3, 50000), 40);
    assert!(batch.record(4, 8, 100000) <= 61);
    let mut w = CostWindow::default();
    assert_eq!(w.online(8, 40), 8);
    w.observe(8, 0);
    for _ in 0..7 {
        assert_eq!(w.online(8, 125), 0);
    }
    assert_eq!(w.online(8, 125), 1);
    w.observe(1, 1);
    assert!(w.online(8, 10) > 1);
    assert_eq!(w.online(31, 10), 31);
}

#[test]
fn noisy_zero_cost_can_recover() {
    let mut state = BatchCost::default();
    for _ in 0..4 {
        state.record(1, 1, 100_000);
    }
    for _ in 0..4 {
        state.record(1, 2, 90_000);
    }
    assert_eq!(state.record(1, 2, 90_000), 1);
    for _ in 0..20 {
        state.record(1, 2, 175_000);
    }
    assert!(state.record(1, 2, 175_000) > 50);
}

#[test]
fn weak_matches_probe_before_using_the_full_window() {
    let mut w = CostWindow::default();
    let k = qrox_cost_online(&mut w, 15, 25, false);
    assert!((1..15).contains(&k));
    assert_eq!(qrox_cost_online(&mut w, 15, 25, true), 15);
    w.observe(k, k);
    assert_eq!(qrox_cost_online(&mut w, 15, 25, false), 15);
    assert!(qrox_cost_online(&mut w, 31, 25, false) < 31);
}
