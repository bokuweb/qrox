//! Limit speculative losses against a measured single-token decode time.
#[derive(Default)]
pub(super) struct Budget {
    balance: i128,
    failures: usize,
    pub(super) pauses: usize,
}

impl Budget {
    // Times use the same units. Credit at most one token so that an easy
    // section cannot hide a sustained slowdown after a topic change.
    pub(super) fn observe(
        &mut self,
        single: u64,
        elapsed: u64,
        kept: usize,
        depth: usize,
        cap: usize,
    ) -> (usize, usize) {
        assert!(single > 0 && kept > 0 && kept <= depth + 1 && depth <= cap);
        let unit = i128::from(single);
        let gain = unit * kept as i128 - i128::from(elapsed);
        self.balance = (self.balance + gain).min(unit);
        if self.balance <= -unit {
            self.balance = 0;
            self.pauses += 1;
            self.failures = (self.failures + 1).min(2);
            return (1, 48 * self.failures);
        }
        if self.balance > 0 {
            self.failures = 0;
        }
        let next = if gain >= 0 && kept > depth {
            (depth + 1).min(cap)
        } else {
            (kept - 1).max(1).min(depth.saturating_sub(1).max(1))
        };
        (next, 0)
    }
}

#[test]
fn only_committed_tokens_earn_credit() {
    let mut b = Budget::default();
    assert_eq!(b.observe(100, 150, 2, 1, 5), (2, 0));
    assert_eq!(b.observe(100, 260, 1, 2, 5), (1, 48));
    assert_eq!(b.observe(100, 210, 2, 1, 5), (1, 0));
    assert_eq!(b.observe(100, 190, 1, 1, 5), (1, 96));
    assert_eq!(b.observe(100, 105, 2, 1, 1), (1, 0));
    assert_eq!(b.observe(100, 105, 2, 1, 1), (1, 0));
    assert_eq!(b.observe(100, 300, 1, 1, 1), (1, 48));
}

// Probe one token after a miss. Grow only when the target verifies
// every proposed token, and shorten partial hits to their useful prefix.
pub(super) fn next_mtp_depth(depth: usize, limit: usize, committed: usize) -> usize {
    if committed > depth {
        (depth + 1).min(limit)
    } else {
        committed.saturating_sub(1).max(1)
    }
}

#[test]
fn adaptive_mtp_depth_tracks_verified_prefix() {
    assert_eq!(next_mtp_depth(1, 3, 2), 2);
    assert_eq!(next_mtp_depth(2, 3, 3), 3);
    assert_eq!(next_mtp_depth(3, 3, 4), 3);
    assert_eq!(next_mtp_depth(3, 3, 2), 1);
    assert_eq!(next_mtp_depth(3, 3, 1), 1);
    assert_eq!(next_mtp_depth(1, 1, 2), 1);
}

// Measured in committed positions. A skipped proposal has no target
// result, so retry it sooner than an observed zero-match verification.
#[derive(Default)]
pub(super) struct LearnedPause(usize);

impl LearnedPause {
    pub(super) fn observe(&mut self, committed: Option<usize>) -> usize {
        let floor = match committed {
            Some(3..) => 0,
            Some(1) => 48,
            Some(_) => 12,
            None => 32,
        };
        self.0 = if floor == 0 {
            0
        } else {
            (2 * self.0).clamp(floor, 96)
        };
        self.0
    }
}

// Recent target-confirmed matches pay for isolated misses. A cold
// drafter still backs off on its first miss, even at depth one.
pub(super) fn mtp_rest(credit: &mut u8, pause: &mut LearnedPause, advance: usize) -> usize {
    if advance > 1 {
        *credit = (*credit + 1).min(3);
        *pause = LearnedPause::default();
        0
    } else if *credit > 0 {
        *credit -= 1;
        0
    } else {
        pause.observe(Some(1))
    }
}

#[test]
fn mtp_pauses_only_after_exhausting_recent_hits() {
    let mut credit = 0;
    let mut pause = LearnedPause::default();
    let rest =
        [1, 1, 2, 1, 2, 3, 2, 2, 1, 1, 1, 1, 1].map(|n| mtp_rest(&mut credit, &mut pause, n));
    assert_eq!(rest, [48, 96, 0, 0, 0, 0, 0, 0, 0, 0, 0, 48, 96]);
}

#[test]
fn learned_pauses_grow_until_a_useful_verification() {
    let mut pause = LearnedPause::default();
    assert_eq!(pause.observe(None), 32);
    assert_eq!(pause.observe(None), 64);
    assert_eq!(pause.observe(Some(2)), 96);
    assert_eq!(pause.observe(None), 96);
    assert_eq!(pause.observe(Some(3)), 0);
    assert_eq!(pause.observe(Some(1)), 48);
    assert_eq!(pause.observe(Some(6)), 0);
    assert_eq!(pause.observe(Some(2)), 12);
}
