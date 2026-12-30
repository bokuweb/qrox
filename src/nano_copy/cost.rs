//! Fixed-cost variant of the expected progress per verification idea in
//! Atomic Engine's draft_policy.hpp. Learn per proposal length, not per
//! match length: structured drafts need not have any matching suffix.
#[derive(Default, Clone, Copy)]
#[repr(C)]
pub struct CostWindow {
    hits: [u32; 4],
    misses: [u32; 4],
    prefix: [u32; 4],
    bucket: u32,
}

impl CostWindow {
    /// Extra cost per candidate as a percentage of a single decode step.
    /// Probe at least one token so a low estimate can recover after a miss.
    pub fn choose(&mut self, available: usize, extra: u32) -> usize {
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
        if self.misses[b] == 0 {
            return n;
        }
        // Start with three successes and one failure. The prior is independent
        // of all previous requests and is reset along with the server slot.
        let hit = self.hits[b] as f64 + 3.;
        let q = hit / (hit + self.misses[b] as f64 + 1.);
        let (mut best, mut score) = (1, 0.);
        let (mut reach, mut expected) = (1., 1.);
        for k in 1..=n {
            reach *= q;
            expected += reach;
            let rate = expected / (100. + k as f64 * extra as f64);
            if rate > score {
                best = k;
                score = rate;
            }
        }
        // A recurring field boundary makes consecutive successes correlated.
        // Keep the last verified prefix until a shorter rejection disproves it.
        best.max(self.prefix[b] as usize).min(n)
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
