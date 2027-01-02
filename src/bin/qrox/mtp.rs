//! Qwen4 35B multi-token prediction layer (blk.40), used as a draft.
//!
//! Position p reads token p and the trunk's final residual at p - 1. It then
//! predicts token p + 1, and its own residual feeds the next draft step. Only
//! the target verifier commits tokens.
use super::*;
use crate::parallel::DRAFT_PAGE;
use crate::shared::Shared;
use qrox::q8;
use rayon::prelude::*;
const H: usize = 2048;
pub(super) const V: usize = 248320;
const LAYER: u32 = 40;
/// The layer has no calibrated margins. Pass every margin threshold instead.
pub(super) const UNSCORED: [f32; 5] = [1e6; 5];

// Verifying an already scored token costs one extra target column. Starting
// another draft also requires an MTP forward pass and a vocabulary search.
#[derive(Clone, Copy)]
pub(super) struct Confidence {
    first: f32,
    keep: f32,
    deep: f32,
    extend: f32,
    probe_at: usize,
    probe_floor: f32,
    probe_keep: f32,
    pub second_pct: u8,
    pub compact_tail: bool,
}

// Probe a second token after consecutive first-token hits. Two failed
// second tokens require a longer streak before we pay for another probe.
// Only a verified pair unlocks deeper chains. Skipped positions reset it.
#[derive(Default)]
pub(super) struct ChainGate {
    next: usize,
    streak: u8,
    misses: u8,
    pair: bool,
    confident: bool,
    overconfident: bool,
}

impl ChainGate {
    pub fn limit(&self, pos: usize, max: usize) -> usize {
        if self.next != pos || self.streak < 2 + self.misses.min(2) {
            max.min(1)
        } else if self.pair {
            max
        } else {
            max.min(2)
        }
    }

    // An exceptionally confident verified singleton can skip the pair
    // probe, but only if the next draft also has high prefix mass.
    pub fn plan(&self, pos: usize, max: usize, mut policy: Confidence) -> (usize, Confidence) {
        if self.next == pos && self.confident && self.misses == 0 && policy.tail_enabled()
            && policy.second_pct == 0 && !policy.compact_tail
        {
            policy.extend = policy.extend.max(0.99);
            (max, policy)
        } else {
            (self.limit(pos, max), policy)
        }
    }

    // Cross the history limit only on a near-certain current prefix.
    pub fn probe(&self, pos: usize, max: usize, mut policy: Confidence) -> (usize, Confidence) {
        let limit = self.limit(pos, max);
        // A rejected high-mass first token invalidates the entire chain.
        // Tighten the first-token floor and reserve longer probes for
        // near-certain prefixes until two hits or a position gap.
        if self.next == pos && self.overconfident {
            policy = policy.raise_first(0.80);
            policy.probe_floor = policy.probe_floor.max(0.99);
        }
        if limit < max && self.misses == 0 && policy.tail_enabled()
            && policy.second_pct == 0 && !policy.compact_tail
        {
            policy.probe_at = limit;
            (max, policy)
        } else {
            (limit, policy)
        }
    }

    pub fn observe(&mut self, pos: usize, depth: usize, matched: usize, score: Option<f32>) {
        self.verified(pos, depth, matched);
        if self.streak >= 2 {
            self.overconfident = false;
        } else if depth > 0 && matched == 0 && score.is_some_and(|p| (0.90..=1.).contains(&p)) {
            self.overconfident = true;
        }
        self.confident = depth == 1 && matched == 1 && !self.pair
            && score.is_some_and(|p| (0.9999..=1.).contains(&p));
    }

    fn verified(&mut self, pos: usize, depth: usize, matched: usize) {
        if self.next != pos || depth == 0 {
            *self = Self::default();
        }
        if depth == 0 {
            return;
        }
        self.next = pos + matched + 1;
        if matched == 0 {
            self.streak = 0;
            self.pair = false;
        } else {
            self.streak = self.streak.saturating_add(1);
            if depth >= 2 {
                self.pair = matched >= 2;
                if self.pair {
                    self.misses = 0;
                } else {
                    self.misses = (self.misses + 1).min(2);
                    self.streak = 0;
                }
            }
        }
    }
}

#[test]
fn overconfident_probe_recovers_after_two_hits_or_a_gap() {
    let mut policy = Confidence::new(40, 55, 75, 75).unwrap();
    policy.set_probe_floor(90);
    let mut gate = ChainGate::default();
    gate.observe(0, 3, 0, Some(0.89));
    assert_eq!(gate.probe(1, 5, policy).1.thresholds(0, 0.92), (false, true));
    gate.observe(1, 3, 0, Some(0.90));
    let guarded = gate.probe(2, 5, policy).1;
    assert_eq!(guarded.thresholds(0, 0.79), (true, false));
    assert_eq!(guarded.thresholds(0, 0.81), (false, false));
    assert_eq!(guarded.thresholds(0, 0.92), (false, false));
    assert_eq!(guarded.thresholds(0, 1.), (false, true));
    assert!(!gate.probe(3, 5, policy).1.thresholds(0, 0.50).0);
    gate.observe(2, 1, 1, Some(0.98));
    assert!(gate.probe(4, 5, policy).1.thresholds(0, 0.50).0);
    gate.observe(4, 1, 1, Some(0.99));
    assert!(!gate.probe(6, 5, policy).1.thresholds(0, 0.50).0);
    gate.observe(6, 1, 0, Some(1.));
    gate.observe(8, 1, 1, Some(0.97));
    assert!(!gate.probe(10, 5, policy).1.thresholds(0, 0.50).0);
}

#[test]
fn probe_keep_only_prunes_the_extra_position() {
    let mut policy = Confidence::new(40, 55, 75, 75).unwrap();
    policy.set_probe_floor(90);
    policy.set_probe_keep(90);
    let mut gate = ChainGate::default();
    let cold = gate.probe(0, 5, policy).1;
    assert_eq!(cold.conditional(0, 1., 0.91), (false, true));
    assert_eq!(cold.conditional(1, 0.91, 0.80), (true, false));
    assert_eq!(cold.conditional(1, 0.91, 0.83), (false, true));
    assert_eq!(policy.conditional(1, 0.91, 0.80), (false, true));
    gate.observe(0, 1, 1, None);
    gate.observe(2, 1, 1, None);
    let pair = gate.probe(4, 5, policy).1;
    assert_eq!(pair.conditional(1, 0.91, 0.80), (false, false));
    assert_eq!(pair.conditional(2, 0.91, 0.80), (true, false));
}

#[test]
fn probe_floor_only_changes_the_history_boundary() {
    let mut policy = Confidence::new(40, 55, 75, 75).unwrap();
    policy.set_probe_floor(90);
    let mut gate = ChainGate::default();
    let (_, cold) = gate.probe(0, 5, policy);
    assert_eq!(cold.thresholds(0, 0.899), (false, false));
    assert_eq!(cold.thresholds(0, 0.90), (false, true));
    assert_eq!(cold.thresholds(1, 0.80), (false, true));
    policy.set_probe_floor(50);
    assert_eq!(gate.probe(0, 5, policy).1.thresholds(0, 0.74), (false, false));
    gate.verified(0, 2, 1);
    assert_eq!(gate.probe(2, 5, policy).0, 1);
}

#[test]
fn chain_probe_only_raises_the_threshold_at_the_history_limit() {
    let policy = Confidence::new(40, 55, 75, 75).unwrap();
    let mut gate = ChainGate::default();
    let (depth, cold) = gate.probe(0, 5, policy);
    assert_eq!(depth, 5);
    assert_eq!(cold.thresholds(0, 0.9998), (false, false));
    assert_eq!(cold.thresholds(0, 0.99995), (false, true));
    assert_eq!(cold.thresholds(1, 0.80), (false, true));
    assert_eq!(gate.probe(0, 1, policy).0, 1);
    let strict = Confidence::new(40, 55, 100, 75).unwrap();
    assert!(!gate.probe(0, 5, strict).1.thresholds(0, 0.99995).1);
    gate.verified(0, 1, 1);
    gate.verified(2, 1, 1);
    let (_, pair) = gate.probe(4, 5, policy);
    assert!(pair.thresholds(0, 0.80).1);
    assert!(!pair.thresholds(1, 0.80).1);
    assert!(pair.thresholds(1, 0.99995).1);
    gate.verified(4, 2, 1);
    assert_eq!(gate.probe(6, 5, policy).0, 1);
}

#[test]
fn chain_shortcut_needs_a_verified_hit_and_a_second_confident_prefix() {
    let policy = Confidence::new(0, 55, 75, 75).unwrap();
    let mut gate = ChainGate::default();
    for p in [None, Some(0.999), Some(f32::NAN)] {
        gate.observe(0, 1, 1, p);
        assert_eq!(gate.plan(2, 5, policy).0, 1);
    }
    gate.observe(0, 1, 1, Some(1.));
    assert_eq!(gate.plan(3, 5, policy).0, 1);
    assert_eq!(gate.plan(2, 1, policy).0, 1);
    let (limit, next) = gate.plan(2, 5, policy);
    assert_eq!(limit, 5);
    assert_eq!(next.conditional(0, 1., 0.98), (false, false));
    assert_eq!(next.conditional(0, 1., 0.995), (false, true));
    gate.observe(2, 4, 1, Some(1.));
    gate.observe(4, 1, 1, Some(1.));
    assert_eq!(gate.plan(6, 5, policy).0, 1);
    gate.observe(9, 1, 0, Some(1.));
    assert_eq!(gate.plan(10, 5, policy).0, 1);
}

#[test]
fn chain_gate_requires_verified_pairs_and_resets_on_gaps() {
    let mut gate = ChainGate::default();
    assert_eq!(gate.limit(7, 5), 1);
    gate.verified(7, 1, 1);
    assert_eq!(gate.limit(9, 5), 1);
    gate.verified(9, 1, 1);
    assert_eq!(gate.limit(11, 5), 2);
    gate.verified(11, 2, 1);
    for pos in [13, 15, 17] {
        assert_eq!(gate.limit(pos, 5), 1);
        gate.verified(pos, 1, 1);
    }
    assert_eq!(gate.limit(19, 5), 2);
    gate.verified(19, 2, 2);
    assert_eq!(gate.limit(22, 5), 5);
    assert_eq!(gate.limit(22, 1), 1);
    assert_eq!(gate.limit(23, 5), 1);
    gate.verified(22, 5, 0);
    assert_eq!(gate.limit(23, 5), 1);
    gate.verified(27, 1, 1);
    assert_eq!(gate.limit(29, 5), 1);
}

// A run contains only completely verified neural proposals. A skipped
// position (scalar, COPY or bypass) breaks continuity automatically.
#[derive(Default)]
pub(super) struct DraftRun {
    next: usize,
    hits: usize,
}

impl DraftRun {
    // Reserve wider passes for four contiguous hits. Bypasses break the run.
    pub fn cap(&self, pos: usize, limit: usize) -> usize {
        if self.next == pos && self.hits >= 4 {
            limit
        } else {
            limit.min(2)
        }
    }

    // Before a verified streak, only cross the two-token boundary when
    // the cumulative score of both guesses clears the probe threshold.
    pub fn plan(&self, pos: usize, limit: usize, mut policy: Confidence, probe: bool) -> (usize, Confidence) {
        let cap = self.cap(pos, limit);
        if probe && cap < limit {
            policy.probe_at = cap;
            (limit, policy)
        } else {
            (cap, policy)
        }
    }

    pub fn verified(&mut self, pos: usize, depth: usize, matched: usize) {
        self.hits = if matched != depth {
            0
        } else if self.next == pos {
            self.hits + matched
        } else {
            matched
        };
        self.next = pos + matched + 1;
    }

    pub fn choose(&self, pos: usize, mut base: Confidence) -> Confidence {
        if self.next == pos && self.hits >= 5 {
            base.extend = base.extend.min(0.85_f32.max(base.keep));
        }
        base
    }
}

#[test]
fn draft_run_cap_respects_tail_gaps_and_rejected_chains() {
    let mut run = DraftRun::default();
    assert_eq!(run.cap(0, 5), 2);
    run.verified(0, 2, 2);
    assert_eq!(run.cap(3, 5), 2);
    run.verified(3, 2, 2);
    assert_eq!(run.cap(6, 5), 5);
    assert_eq!(run.cap(6, 1), 1);
    assert_eq!(run.cap(7, 5), 2);
    run.verified(6, 5, 4);
    assert_eq!(run.cap(11, 5), 2);
    assert_eq!(run.cap(11, 0), 0);
}

#[test]
fn draft_run_probe_only_changes_the_cold_pair_boundary() {
    let mut base = Confidence::new(70, 45, 70, 0).unwrap();
    base.set_probe_floor(98);
    let mut run = DraftRun::default();
    assert_eq!(run.plan(0, 5, base, false).0, 2);
    let (depth, cold) = run.plan(0, 5, base, true);
    assert_eq!(depth, 5);
    assert_eq!(cold.thresholds(0, 0.8), (false, true));
    assert_eq!(cold.thresholds(1, 0.97), (false, false));
    assert_eq!(cold.thresholds(1, 0.98), (false, true));
    assert_eq!(cold.thresholds(1, 0.40), (true, false));
    assert_eq!(run.plan(0, 1, base, true).0, 1);
    run.verified(0, 5, 5);
    assert_eq!(run.plan(6, 5, base, true).1.thresholds(1, 0.8), (false, true));
    run.verified(6, 3, 1);
    assert_eq!(run.plan(8, 5, base, true).1.thresholds(1, 0.8), (false, false));
}

#[test]
fn draft_run_requires_contiguous_verified_guesses() {
    let base = Confidence::new(0, 80, 95, 0).unwrap();
    let mut run = DraftRun::default();
    run.verified(3, 3, 3);
    assert!(!run.choose(7, base).thresholds(0, 0.9).1);
    run.verified(7, 2, 2);
    assert!(run.choose(10, base).thresholds(0, 0.9).1);
    assert!(run.choose(10, base).thresholds(1, 0.79).0);
    assert!(!run.choose(11, base).thresholds(0, 0.9).1);
    let strict = Confidence::new(0, 92, 95, 0).unwrap();
    assert_eq!(run.choose(10, strict).extend, strict.keep);
    run.verified(10, 5, 4);
    assert_eq!(run.choose(15, base).extend, base.extend);
    run.verified(15, 4, 4);
    run.verified(21, 1, 1);
    assert_eq!(run.choose(23, base).extend, base.extend);
}

// Count actual first-token misses even when verification was scalar.
// After a cold streak, probe once per interval. A hit restores full rate.
#[derive(Default)]
pub(super) struct ColdDraft {
    misses: u8,
    pub pauses: usize,
}

impl ColdDraft {
    pub fn observe(&mut self, hit: bool) -> usize {
        self.misses = if hit { 0 } else { (self.misses + 1).min(6) };
        if self.misses < 3 {
            return 0;
        }
        self.pauses += 1;
        1 << self.misses
    }
}

#[test]
fn cold_draft_probes_and_recovers_on_a_hit() {
    let mut cold = ColdDraft::default();
    assert_eq!(
        [false, false, false, false, false, false, false, true, false]
            .map(|hit| cold.observe(hit)),
        [0, 0, 8, 16, 32, 64, 64, 0, 0]
    );
    assert_eq!(cold.pauses, 5);
}

// Learn the single-guess acceptance rate separately on each side of
// 70%. Extended drafts do not predict how well a pair will amortize.
#[derive(Default)]
pub(super) struct PairBands {
    weak_history: bool,
    recent: [u8; 2],
    seen: [u8; 2],
}

impl PairBands {
    pub fn new(weak_history: bool) -> Self {
        Self { weak_history, ..Default::default() }
    }

    pub fn record(&mut self, base: Confidence, score: f32, hit: bool) {
        if !(base.first..base.extend).contains(&score) {
            return;
        }
        // Keep sampling weak proposals even after switching them to
        // scalar decode. Strong hits should not mask a failing band.
        let i = if self.weak_history {
            if score >= base.keep {
                return;
            }
            0
        } else {
            usize::from(score >= 0.70)
        };
        self.recent[i] = (self.recent[i] << 1) | u8::from(hit);
        self.seen[i] = (self.seen[i] + 1).min(8);
    }

    pub fn floor(&self, base: Confidence) -> f32 {
        // Start with the upper band enabled. Reopen a band after
        // successful scalar predictions, without a wall-clock timer.
        let hits = self.recent.map(u8::count_ones);
        if self.weak_history {
            return if self.seen[0] >= 5 && hits[0] * 5 <= u32::from(self.seen[0]) {
                base.keep
            } else {
                base.first
            };
        }
        if self.seen[1] >= 3 && hits[1] * 2 < u32::from(self.seen[1]) {
            base.extend
        } else if self.seen[0] >= 3 && hits[0] * 3 >= u32::from(self.seen[0]) * 2 {
            base.first
        } else {
            base.extend.min(0.70)
        }
    }
}

#[test]
fn weak_history_only_bypasses_after_repeated_misses() {
    let base = Confidence::new(10, 80, 95, 0).unwrap();
    let mut bands = PairBands::new(true);
    for _ in 0..4 {
        bands.record(base, 0.8, false);
        bands.record(base, 0.09, false);
        bands.record(base, 0.79, false);
    }
    assert_eq!(bands.floor(base), base.first);
    bands.record(base, 0.10, true);
    assert_eq!(bands.floor(base), base.keep);
    bands.record(base, 0.90, true);
    assert_eq!(bands.floor(base), base.keep);
    bands.record(base, 0.70, true);
    assert_eq!(bands.floor(base), base.first);
    for _ in 0..7 {
        bands.record(base, 0.45, false);
    }
    assert_eq!(bands.floor(base), base.keep);
}

#[test]
fn pair_bands_reopen_using_scalar_hits() {
    let base = Confidence::new(10, 80, 95, 0).unwrap();
    let mut bands = PairBands::default();
    assert_eq!(bands.floor(base), 0.70);
    for _ in 0..3 {
        bands.record(base, 0.70, false);
        bands.record(base, 0.95, true);
        bands.record(base, 0.05, true);
    }
    assert_eq!(bands.floor(base), 0.95);
    for _ in 0..3 {
        bands.record(base, 0.90, true);
    }
    assert_eq!(bands.floor(base), 0.70);
    for _ in 0..3 {
        bands.record(base, 0.50, true);
    }
    assert_eq!(bands.floor(base), 0.10);
    for _ in 0..8 {
        bands.record(base, 0.50, false);
    }
    assert_eq!(bands.floor(base), 0.70);
    let strict = Confidence::new(90, 80, 95, 0).unwrap();
    assert_eq!(strict.raise_first(bands.floor(strict)).first, 0.90);
    let short = Confidence::new(0, 40, 60, 0).unwrap();
    assert_eq!(bands.floor(short), 0.60);
}

// Per sequence. Count scalar fallbacks too, so a weak patch cannot
// permanently suppress speculation after the input becomes predictable.
#[derive(Default)]
pub(super) struct FirstWindow {
    // Track only guesses the base policy would verify without extending.
    single_range: Option<std::ops::Range<f32>>,
    low_only: bool,
    single_calls: usize,
    single_elapsed: Duration,
    hits: u8,
    seen: u8,
    scalar: Duration,
    skipped: usize,
    missed: usize,
}

impl FirstWindow {
    pub fn new(base: Confidence, single: bool) -> Self {
        Self {
            single_range: single.then_some(base.first..base.extend),
            ..Self::default()
        }
    }

    // Only compare guesses that would really have cost one extra column.
    // A stronger user floor always wins, including an empty range.
    pub fn low(base: Confidence) -> Self {
        Self {
            single_range: Some(base.first..base.extend.min(0.5)),
            low_only: true,
            ..Self::default()
        }
    }

    pub fn observe(&mut self, hit: bool) {
        self.hits = (self.hits << 1) | u8::from(hit);
        self.seen = self.seen.saturating_add(1);
    }

    pub fn scalar_result(&mut self, hit: bool, elapsed: Duration) {
        self.observe(hit);
        self.scalar += elapsed;
        self.skipped += 1;
        self.missed += usize::from(hit);
    }

    // In weak-only mode, easy high-confidence hits must not mask a run
    // of misses on uncertain first tokens. Include bypassed guesses too.
    pub fn tracks(&self, score: f32, weak_only: bool) -> bool {
        self.single_range.as_ref().map_or(!weak_only || score < 0.5, |range| range.contains(&score))
    }

    // A deeper draft pruned back to one guess also lands in depth 1.
    // It cannot be bypassed by the single-window rule, so exclude its cost.
    pub fn record_single(&mut self, score: f32, depth: usize, elapsed: Duration) {
        if depth == 1 && self.single_range.as_ref().is_some_and(|range| range.contains(&score)) {
            self.single_calls += 1;
            self.single_elapsed += elapsed;
        }
    }

    pub fn single_cost(&self) -> (usize, Duration) {
        (self.single_calls, self.single_elapsed)
    }

    // A skipped correct guess would have committed a second token. Compare
    // both paths per committed token, including draft and rollback work.
    pub fn choose(&self, base: Confidence, pair: &super::MtpCost, weak_only: bool) -> Confidence {
        let (calls, total) = if self.single_range.is_some() {
            self.single_cost()
        } else {
            (pair.calls, pair.draft + pair.target + pair.logits + pair.recovery)
        };
        // A bypass that lost a correct guess pays for an extra scalar
        // step. Check that cost immediately, even during the first trials.
        let lost_hit = self.single_range.is_some() && self.missed > 0;
        if (self.skipped >= 3 || lost_hit) && calls >= if self.low_only { 2 } else { 3 } {
            if self.scalar.as_secs_f64() * (self.skipped + self.missed) as f64 * calls as f64
                >= total.as_secs_f64() * self.skipped as f64 * self.skipped as f64
            {
                return base;
            }
        }
        if let Some(range) = &self.single_range {
            let mut policy = base;
            let (samples, factor) = if self.low_only { (2, 4) } else { (4, 2) };
            if self.seen >= samples && self.hits.count_ones() * factor <= u32::from(self.seen.min(8)) {
                policy.first = policy.first.max(range.end);
            }
            return policy;
        }
        if weak_only {
            let mut policy = base;
            if self.seen >= 4 && self.hits.count_ones() * 4 <= u32::from(self.seen.min(8)) {
                policy.first = policy.first.max(0.5);
            }
            return policy;
        }
        self.adjust(base)
    }

    // Count the first guess even on scalar bypass. The target supplies
    // its correct label, so the window can reopen without a probe batch.
    pub fn flex(&self, mut policy: Confidence, pair: &super::MtpCost) -> Confidence {
        let samples = u32::from(self.seen.min(8));
        if samples >= 4 {
            let hits = self.hits.count_ones();
            if hits * 4 >= samples * 3 {
                policy.extend = 0.80;
                policy.keep = 0.50;
                policy.deep = 0.50;
            } else if hits * 5 < samples * 2 {
                // A paired forward pass can be cheaper per committed token
                // even when few guesses hit. Include the actual rollback cost.
                if self.skipped >= 3 && pair.calls >= 3 && pair.committed > 0 {
                    let total = pair.draft + pair.target + pair.logits + pair.recovery;
                    if self.scalar.as_nanos() * pair.committed as u128
                        >= total.as_nanos() * self.skipped as u128
                    {
                        return policy;
                    }
                }
                policy.first = policy.first.max(0.50);
            }
        }
        policy
    }

    pub fn adjust(&self, mut policy: Confidence) -> Confidence {
        if self.seen >= 8 && self.hits.count_ones() <= 4 {
            policy.first = policy.first.max(0.75);
        }
        policy
    }
}

#[test]
fn flex_counts_committed_tokens_and_recovery_before_bypassing() {
    let base = Confidence::new(0, 80, 95, 0).unwrap();
    let mut window = FirstWindow::default();
    window.observe(true);
    for _ in 0..3 {
        window.scalar_result(false, Duration::from_millis(10));
    }
    let mut pair = super::MtpCost {
        calls: 3,
        committed: 4,
        target: Duration::from_millis(38),
        ..Default::default()
    };
    assert_eq!(window.flex(base, &pair).first, 0.);
    pair.recovery = Duration::from_millis(3);
    assert_eq!(window.flex(base, &pair).first, 0.50);
}

#[test]
fn flex_uses_only_verified_first_guesses_and_reopens_after_bypasses() {
    let base = Confidence::new(0, 80, 95, 0).unwrap();
    let mut window = FirstWindow::default();
    for _ in 0..3 {
        window.observe(false);
    }
    assert_eq!(window.flex(base, &Default::default()).first, 0.);
    window.observe(true);
    assert_eq!(window.flex(base, &Default::default()).first, 0.50);
    window.scalar_result(true, Duration::ZERO);
    assert_eq!(window.flex(base, &Default::default()).first, 0.);
    for _ in 0..4 {
        window.observe(true);
    }
    let hot = window.flex(base, &Default::default());
    assert_eq!(hot.thresholds(0, 0.80), (false, true));
    assert_eq!(hot.thresholds(2, 0.50), (false, false));
    for _ in 0..3 {
        window.observe(false);
    }
    assert_eq!(window.flex(base, &Default::default()).keep, 0.80);
    for _ in 0..8 {
        window.observe(false);
    }
    assert_eq!(window.flex(base, &Default::default()).first, 0.50);
}

#[test]
fn low_window_excludes_strong_and_extendable_tokens_and_prices_lost_hits() {
    let base = Confidence::new(10, 30, 40, 0).unwrap();
    let mut w = FirstWindow::low(base);
    let pair = super::MtpCost::default();
    for score in [0.09, 0.4, 0.8] {
        assert!(!w.tracks(score, false));
        w.record_single(score, 1, Duration::from_millis(50));
    }
    for score in [0.1, 0.39] {
        assert!(w.tracks(score, false));
        assert_eq!(w.choose(base, &pair, false).first, base.first);
        w.observe(false);
        w.record_single(score, 1, Duration::from_millis(10));
    }
    assert_eq!(w.single_cost(), (2, Duration::from_millis(20)));
    let policy = w.choose(base, &pair, false);
    assert_eq!(policy.first, 0.4);
    assert_eq!(policy.thresholds(0, 0.4), (false, true));
    assert_eq!(policy.thresholds(1, 0.32), base.thresholds(1, 0.32));
    w.scalar_result(false, Duration::from_millis(8));
    assert_eq!(w.choose(base, &pair, false).first, 0.4);
    w.scalar_result(true, Duration::from_millis(8));
    // One hit in four still passes the count test, but losing it costs more.
    assert_eq!(w.choose(base, &pair, false).first, base.first);
    let high = Confidence::new(60, 80, 95, 0).unwrap();
    assert!(!FirstWindow::low(high).tracks(0.65, false));
    let standard = Confidence::new(0, 80, 95, 0).unwrap();
    assert!(!FirstWindow::low(standard).tracks(0.5, false));
}

#[test]
fn low_window_replays_first_token_outcomes_until_the_cursor_would_change() {
    // Only first guesses below 0.5, in order, from Q6 traces. Fixed costs
    // isolate the controller from paging and are not measured latencies.
    let replay = |outcomes: &str, scalar_ms| {
        let base = Confidence::new(0, 80, 95, 0).unwrap();
        let pair = super::MtpCost::default();
        let mut w = FirstWindow::low(base);
        let mut avoided = 0;
        for (pos, hit) in outcomes.bytes().enumerate() {
            let hit = hit == b'1';
            let policy = w.choose(base, &pair, false);
            assert!(!policy.thresholds(0, 0.5).0);
            if policy.thresholds(0, 0.25).0 {
                w.scalar_result(hit, Duration::from_millis(scalar_ms));
                if hit {
                    return (avoided, Some(pos + 1));
                }
                avoided += 1;
            } else {
                w.observe(hit);
                w.record_single(0.25, 1, Duration::from_millis(10));
            }
        }
        (avoided, None)
    };
    assert_eq!(replay("0000000000000", 8), (11, None)); // library
    assert_eq!(replay("00000001000000000000", 8), (5, Some(8))); // bakery
    assert_eq!(replay("1100001010001100100001", 8), (2, Some(13))); // story
    assert_eq!(replay("0000000000000", 11), (3, None));
}

#[test]
fn single_window_excludes_guesses_already_rejected_by_the_first_threshold() {
    let base = Confidence::new(40, 55, 95, 0).unwrap();
    let mut window = FirstWindow::new(base, true);
    assert!(!window.tracks(0.39, false));
    assert!(window.tracks(0.40, false));
    assert!(!window.tracks(0.95, false));
    for score in [0.39, 0.40, 0.95] {
        window.record_single(score, 1, Duration::from_millis(5));
    }
    assert_eq!(window.single_cost(), (1, Duration::from_millis(5)));
}

#[test]
fn single_window_rechecks_cost_after_the_first_missed_hit() {
    let base = Confidence::new(0, 55, 95, 0).unwrap();
    let mut window = FirstWindow::new(base, true);
    let pair = super::MtpCost::default();
    for _ in 0..4 {
        window.observe(false);
        window.record_single(0.4, 1, Duration::from_millis(10));
    }
    assert_eq!(window.choose(base, &pair, false).first, 0.95);
    window.scalar_result(true, Duration::from_millis(6));
    assert_eq!(window.choose(base, &pair, false).first, 0.);
    // Keep sampling if the measured verification cost subsequently rises.
    window.record_single(0.4, 1, Duration::from_millis(25));
    assert_eq!(window.choose(base, &pair, false).first, 0.95);
}

#[test]
fn single_window_prices_only_eligible_one_guess_verifications() {
    let base = Confidence::new(0, 55, 95, 0).unwrap();
    let mut window = FirstWindow::new(base, true);
    let all_pairs = super::MtpCost {
        calls: 12,
        target: Duration::from_millis(1200),
        ..Default::default()
    };
    for _ in 0..3 {
        window.observe(false);
        window.scalar_result(false, Duration::from_millis(10));
        window.record_single(0.95, 1, Duration::from_millis(90));
        window.record_single(0.4, 2, Duration::from_millis(90));
        window.record_single(0.4, 1, Duration::from_millis(9));
    }
    assert_eq!(window.single_cost(), (3, Duration::from_millis(27)));
    assert_eq!(window.choose(base, &all_pairs, false).first, 0.);
    window.record_single(0.6, 1, Duration::from_millis(15));
    assert_eq!(window.choose(base, &all_pairs, false).first, 0.95);
}

#[test]
fn single_window_ignores_extendable_guesses_and_reopens_after_scalar_hits() {
    let base = Confidence::new(0, 55, 95, 0).unwrap();
    let mut window = FirstWindow::new(base, true);
    let pair = super::MtpCost::default();
    assert!(window.tracks(0.94, false));
    assert!(!window.tracks(0.95, false));
    for hit in [true, false, true, false] {
        assert_eq!(window.choose(base, &pair, false).first, 0.);
        window.observe(hit);
    }
    let policy = window.choose(base, &pair, false);
    assert_eq!(policy.thresholds(0, 0.94), (true, false));
    assert_eq!(policy.thresholds(0, 0.95), (false, true));
    assert_eq!(policy.thresholds(1, 0.6), base.thresholds(1, 0.6));
    window.scalar_result(true, Duration::from_millis(5));
    assert_eq!(window.choose(base, &pair, false).first, 0.);
}

#[test]
fn weak_window_excludes_easy_hits_and_recovers_on_bypassed_hits() {
    let base = Confidence::new(0, 55, 95, 0).unwrap();
    let mut w = FirstWindow::default();
    let pair = super::MtpCost::default();
    for _ in 0..4 {
        assert_eq!(w.choose(base, &pair, true).first, 0.);
        for score in [0.49, 0.5, 0.95] {
            if w.tracks(score, true) {
                w.observe(score >= 0.5);
            }
        }
    }
    let policy = w.choose(base, &pair, true);
    assert!(policy.thresholds(0, 0.49).0);
    assert!(!policy.thresholds(0, 0.5).0);
    assert_eq!(policy.thresholds(1, 0.49), base.thresholds(1, 0.49));
    assert_eq!(w.choose(Confidence::new(80, 55, 95, 0).unwrap(), &pair, true).first, 0.8);
    for _ in 0..2 {
        w.scalar_result(true, Duration::from_millis(8));
    }
    assert_eq!(w.choose(base, &pair, true).first, 0.);
}

#[test]
fn first_window_recovers_and_respects_manual_floor() {
    let base = Confidence::new(0, 55, 95, 0).unwrap();
    let mut history = FirstWindow::default();
    for _ in 0..8 {
        assert_eq!(history.adjust(base).first, 0.);
        history.observe(false);
    }
    for _ in 0..5 {
        let policy = history.adjust(base);
        assert!(policy.thresholds(0, 0.74).0);
        assert!(!policy.thresholds(0, 0.75).0);
        assert_eq!(policy.thresholds(1, 0.60), base.thresholds(1, 0.60));
        assert_eq!(history.adjust(Confidence::new(90, 55, 95, 0).unwrap()).first, 0.90);
        history.observe(true);
    }
    assert_eq!(history.adjust(base).first, 0.);
}

#[test]
fn first_window_charges_skipped_hits_and_includes_recovery() {
    let base = Confidence::new(0, 55, 95, 0).unwrap();
    let mut w = FirstWindow::default();
    for _ in 0..8 {
        w.observe(false);
    }
    let mut pair = super::MtpCost {
        calls: 3,
        target: Duration::from_millis(27),
        draft: Duration::from_millis(3),
        ..Default::default()
    };
    for hit in [false, false, true] {
        w.scalar_result(hit, Duration::from_millis(8));
    }
    assert_eq!(w.choose(base, &pair, false).first, 0.);
    pair.recovery = Duration::from_millis(6);
    assert_eq!(w.choose(base, &pair, false).first, 0.75);
    w.scalar_result(false, Duration::from_millis(20));
    assert_eq!(w.choose(base, &pair, false).first, 0.);
}

#[test]
fn compact_tail_only_relaxes_shortlist_continuations() {
    let mut base = Confidence::new(0, 80, 95, 0).unwrap().raise_first(0.5);
    assert_eq!(base.for_rows(false).thresholds(0, 0.6), (false, false));
    base.compact_tail = true;
    assert_eq!(base.for_rows(true).thresholds(0, 0.6), (false, false));
    let relaxed = base.for_rows(false);
    assert!(relaxed.thresholds(0, 0.45).0);
    assert_eq!(relaxed.thresholds(0, 0.6), (false, true));
    assert_eq!(relaxed.thresholds(1, 0.35), (false, false));
    assert!(relaxed.thresholds(2, 0.29).0);
    assert_eq!(base.for_rows(true).thresholds(1, 0.35), (true, false));
}

impl Confidence {
    pub fn calibrated(mut self, history: &super::calibration::Calibration) -> Self {
        [self.first, self.extend, self.keep, self.deep] =
            history.adjust([self.first, self.extend, self.keep, self.deep]);
        self
    }

    // Only the draft changes. Every retained position still needs verification.
    fn for_rows(mut self, sparse: bool) -> Self {
        if self.compact_tail && !sparse {
            self.extend = 0.40;
            self.keep = 0.30;
            self.deep = 0.30;
        }
        self
    }

    // Never suppress an opportunity to draft a longer chain based on pair costs.
    pub fn price_single(self, floor: f32) -> Self {
        self.raise_first(floor.min(self.extend))
    }

    pub fn raise_first(mut self, floor: f32) -> Self {
        self.first = self.first.max(floor);
        self
    }

    pub fn new(first: u8, keep: u8, extend: u8, deep: u8) -> io::Result<Self> {
        if deep > 100
            || (deep != 0 && (deep < keep || extend == 0))
            || keep > extend
            || extend > 100
            || first > 100
        {
            return Err(invalid());
        }
        let [first, keep, extend] = [first, keep, extend].map(|x| f32::from(x) / 100.);
        Ok(Self {
            first,
            keep,
            deep: keep.max(f32::from(deep) / 100.),
            extend,
            probe_at: 0,
            probe_floor: 0.9999,
            probe_keep: 0.,
            second_pct: 0,
            compact_tail: false,
        })
    }

    pub fn set_probe_floor(&mut self, pct: u8) {
        assert!((1..=100).contains(&pct));
        self.probe_floor = f32::from(pct) / 100.;
    }

    pub fn set_probe_keep(&mut self, pct: u8) {
        assert!((1..=100).contains(&pct));
        self.probe_keep = f32::from(pct) / 100.;
    }

    pub fn tail_enabled(self) -> bool {
        self.extend > 0.
    }

    // A predictable continuation can follow an uncertain first token.
    // Only relax the second step. A third still needs the full prefix mass.
    fn conditional(self, scored: usize, before: f32, prefix: f32) -> (bool, bool) {
        // Only the first draft beyond the history limit is speculative
        // here. Compare its conditional mass without dividing by before.
        if self.probe_at != 0 && scored == self.probe_at && prefix < before * self.probe_keep {
            return (true, false);
        }
        let (weak, extend) = self.thresholds(scored, prefix);
        if self.second_pct == 0 {
            return (weak, extend);
        }
        let floor = f32::from(self.second_pct) / 100.;
        match scored {
            0 => (weak, extend || prefix >= floor),
            1 if before >= floor && prefix >= 0.95 * before => (false, extend),
            _ => (weak, extend),
        }
    }

    fn thresholds(self, scored: usize, prefix: f32) -> (bool, bool) {
        let floor = match scored {
            0 => self.first,
            1 => self.keep,
            _ => self.deep,
        };
        // Cumulative probability cannot recover on the next proposal.
        let next = if scored == 0 {
            self.extend
        } else {
            self.extend.max(self.deep)
        };
        let next = if self.probe_at == scored + 1 { next.max(self.probe_floor) } else { next };
        (prefix < floor, prefix >= next)
    }
}

#[test]
fn pair_price_preserves_manual_floor_and_long_chains() {
    let base = Confidence::new(50, 80, 95, 0).unwrap();
    assert_eq!(base.price_single(0.1).thresholds(0, 0.49), (true, false));
    assert_eq!(base.price_single(0.7).thresholds(0, 0.6), (true, false));
    assert_eq!(base.price_single(1.).thresholds(0, 0.95), (false, true));
    assert_eq!(base.price_single(1.).thresholds(1, 0.8), (false, false));
}

#[test]
fn conditional_second_preserves_first_and_deep_gates() {
    let mut policy = Confidence::new(40, 80, 95, 0).unwrap();
    assert_eq!(policy.conditional(0, 1., 0.70), (false, false));
    assert_eq!(policy.conditional(1, 0.70, 0.69), (true, false));
    policy.second_pct = 70;
    assert_eq!(policy.conditional(0, 1., 0.39), (true, false));
    assert_eq!(policy.conditional(0, 1., 0.69), (false, false));
    assert_eq!(policy.conditional(0, 1., 0.70), (false, true));
    assert_eq!(policy.conditional(1, 0.70, 0.66), (true, false));
    assert_eq!(policy.conditional(1, 0.70, 0.69), (false, false));
    assert_eq!(policy.conditional(1, 0.98, 0.81), (false, false));
    assert_eq!(policy.conditional(1, 0.98, 0.96), (false, true));
    assert_eq!(policy.conditional(2, 0.80, 0.79), (true, false));
}

#[test]
fn scored_tail_can_stop_without_being_discarded() {
    let policy = Confidence::new(40, 80, 95, 0).unwrap();
    assert_eq!(policy.thresholds(0, 0.40), (false, false));
    assert_eq!(policy.thresholds(1, 0.79), (true, false));
    assert_eq!(policy.thresholds(1, 0.80), (false, false));
    assert_eq!(policy.thresholds(1, 0.95), (false, true));
    assert!(Confidence::new(0, 95, 80, 0).is_err());
    let original = Confidence::new(40, 80, 80, 0).unwrap();
    for i in 0..=100 {
        let p = i as f32 / 100.;
        assert_eq!(original.thresholds(1, p), (i < 80, i >= 80));
    }
}

#[test]
fn deep_floor_limits_proposals_after_two_guesses() {
    let policy = Confidence::new(0, 60, 80, 90).unwrap();
    assert_eq!(policy.thresholds(0, 0.85), (false, true));
    assert_eq!(policy.thresholds(1, 0.85), (false, false));
    assert_eq!(policy.thresholds(2, 0.85), (true, false));
    assert_eq!(policy.thresholds(2, 0.90), (false, true));
    assert!(Confidence::new(0, 60, 80, 59).is_err());
    assert!(Confidence::new(0, 0, 0, 90).is_err());
}

pub(super) struct Weights {
    pub(super) share_token: bool,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    project: Matrix,
    attn_mix: Mix,
    attn: qsa::Layer,
    ffn_mix: Mix,
    router: Vec<f32>,
    experts: Vec<[Matrix; 3]>,
    shared: Shared,
    head: Mix,
    vocab: dflash::DraftVocab,
    sparse_history: bool,
    min_gap: f32,
    first_gap: f32,
    tail_gap: f32,
}

fn gap_setting(key: &str) -> io::Result<f32> {
    Ok(match std::env::var(key) {
        Ok(v) => v
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite() && *x >= 0.)
            .ok_or_else(invalid)?,
        Err(std::env::VarError::NotPresent) => 0.,
        _ => return Err(invalid()),
    })
}

fn inverse_rms(x: &[f32]) -> f32 {
    let mean = x.iter().map(|v| (*v * *v) as f64).sum::<f64>() / x.len() as f64;
    (mean as f32 + 1e-6).sqrt().recip()
}

fn norm(x: &mut [f32], w: &[f32]) {
    assert_eq!(x.len(), w.len());
    let inv = inverse_rms(x);
    for (v, w) in x.iter_mut().zip(w) {
        *v *= inv * w;
    }
}

// Keep normalization contiguous on x86. Interleaving 32-element scale
// and quantize loops regressed on EPYC 9V45.
#[cfg(any(test, target_arch = "x86_64"))]
fn contiguous_input(
    token: &[f32; H],
    previous: &Residual,
    enorm: &[f32],
    hnorm: &[f32],
) -> Vec<q8::Block> {
    let mut e = *token;
    norm(&mut e, enorm);
    let mut h = previous.as_flattened().to_vec();
    norm(&mut h, hnorm);
    let mut q = Vec::with_capacity(8 * H / 32);
    q.extend(e.as_chunks::<32>().0.iter().map(crate::shared::quant));
    for (i, stream) in h.chunks_exact(H).enumerate() {
        if i != 0 {
            q.extend_from_within(..H / 32);
        }
        q.extend(stream.as_chunks::<32>().0.iter().map(crate::shared::quant));
    }
    q
}

#[cfg(target_arch = "x86_64")]
use self::contiguous_input as shared_input;
#[cfg(not(target_arch = "x86_64"))]
use self::blocked_input as shared_input;

#[cfg(any(test, not(target_arch = "x86_64")))]
// Preserve the four [token, stream] columns expected by the projection.
// Normalize all four residual streams with one RMS, even when quantizing
// them a block at a time. Only the quantized token needs to be repeated.
fn blocked_input(
    token: &[f32; H],
    previous: &Residual,
    enorm: &[f32],
    hnorm: &[f32],
) -> Vec<q8::Block> {
    fn append(out: &mut Vec<q8::Block>, x: &[f32], w: &[f32], inv: f32) {
        for (v, scale) in x.chunks_exact(32).zip(w.chunks_exact(32)) {
            let block = std::array::from_fn(|i| v[i] * (inv * scale[i]));
            out.push(crate::shared::quant(&block));
        }
    }
    assert_eq!((enorm.len(), hnorm.len()), (H, 4 * H));
    let mut q = Vec::with_capacity(8 * H / 32);
    append(&mut q, token, enorm, inverse_rms(token));
    let inv = inverse_rms(previous.as_flattened());
    for (i, stream) in previous.iter().enumerate() {
        if i != 0 {
            q.extend_from_within(..H / 32);
        }
        append(&mut q, stream, &hnorm[i * H..(i + 1) * H], inv);
    }
    q
}

impl Weights {
    pub fn shared_packed(&self) -> bool { self.shared.packed() }
    pub(super) fn full_vocab(&self) -> bool {
        self.vocab == dflash::DraftVocab::Fixed(V)
    }

    /// Accepts the main Q6 shard or the separate Q8_0 MTP file. Both keep this
    /// layer, including its experts, in Q8_0.
    pub fn load(path: std::ffi::OsString) -> io::Result<Self> {
        let start = Instant::now();
        let mut r = BufReader::new(File::open(path)?);
        let mut idx = Index::scan(&mut r)?;
        // SAFETY: the file must remain immutable for the lifetime of this command.
        idx.expert_map = Some(std::sync::Arc::new(unsafe {
            memmap2::Mmap::map(r.get_ref())?
        }));
        idx.map_q8 = true;
        let w = Self::read(&idx, &mut r)
            .map_err(|e| io::Error::new(e.kind(), format!("QROX_MTP needs blk.40 in Q8_0: {e}")))?;
        println!("mtp_load_ms={:.2}", start.elapsed().as_secs_f64() * 1e3);
        Ok(w)
    }

    fn read(idx: &Index, r: &mut BufReader<File>) -> io::Result<Self> {
        let name = |s: &str| format!("blk.{LAYER}.{s}.weight");
        let mut floats = |s: &str, n| -> io::Result<Vec<f32>> {
            let (_, raw) = idx.load(r, &name(s), None, [n, 1, 1, 1])?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect())
        };
        let enorm = floats("nextn.enorm", 2048)?;
        let hnorm = floats("nextn.hnorm", 8192)?;
        let mut matrix = |s: &str, expert, width, rows| -> io::Result<Matrix> {
            let m = idx.q8_part(r, &name(s), expert)?;
            if (m.width, m.rows) != (width, rows) {
                return Err(invalid());
            }
            Ok(m)
        };
        let project = matrix("nextn.eh_proj", None, 2 * H, H)?;
        let experts = (0..256)
            .map(|id| {
                Ok([
                    matrix("ffn_gate_exps", Some(id), H, 512)?,
                    matrix("ffn_up_exps", Some(id), H, 512)?,
                    matrix("ffn_down_exps", Some(id), 512, H)?,
                ])
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            share_token: false,
            enorm,
            hnorm,
            project,
            experts,
            attn_mix: Mix::load(r, idx, LAYER, "attn")?,
            attn: <qsa::Layer as Attention>::load(idx, r, LAYER)?,
            ffn_mix: Mix::load(r, idx, LAYER, "ffn")?,
            router: crate::moe::load_router(r, idx, LAYER)?,
            shared: Shared::load(idx, r, LAYER)?,
            head: Mix::load_output(idx, r, &format!("blk.{LAYER}.nextn.hc_head"))?,
            min_gap: gap_setting("QROX_MTP_MIN_GAP")?,
            tail_gap: gap_setting("QROX_MTP_TAIL_GAP")?,
            first_gap: gap_setting("QROX_MTP_FIRST_GAP")?,
            sparse_history: match std::env::var("QROX_MTP_SPARSE_HISTORY").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => return Err(invalid()),
            },
            vocab: dflash::DraftVocab::load("QROX_MTP_VOCAB")?,
        })
    }

    // The token is shared by all four streams. The residual is normalized as
    // one vector across them, then each stream has its own projection input.
    fn inputs(&self, tokens: &[[f32; H]], previous: &[Residual]) -> Vec<Residual> {
        fn columns<const N: usize>(m: &Matrix, x: &[f32], out: &mut [[f32; H]]) {
            let y = multiply::<N>(m, x);
            for (i, row) in out.iter_mut().enumerate() {
                for (dst, v) in row.iter_mut().zip(&y) {
                    *dst = v[i];
                }
            }
        }
        assert_eq!(tokens.len(), previous.len());
        let mut out = vec![[[0.; H]; 4]; tokens.len()];
        if self.share_token && tokens.len() == 1 {
            let q = shared_input(&tokens[0], &previous[0], &self.enorm, &self.hnorm);
            let mut y = vec![[0.; 4]; H];
            assert!(crate::parallel::mtp_projection(&self.project.blocks, &q, &mut y));
            for (i, row) in out[0].iter_mut().enumerate() {
                for (dst, v) in row.iter_mut().zip(&y) {
                    *dst = v[i];
                }
            }
            return out;
        }
        let mut x = Vec::with_capacity(tokens.len() * 8 * H);
        for (token, h) in tokens.iter().zip(previous) {
            let mut e = *token;
            norm(&mut e, &self.enorm);
            let mut h = h.as_flattened().to_vec();
            norm(&mut h, &self.hnorm);
            for stream in h.chunks_exact(H) {
                x.extend_from_slice(&e);
                x.extend_from_slice(stream);
            }
        }
        for (x, rows) in x
            .chunks(6 * 2 * H)
            .zip(out.as_flattened_mut().chunks_mut(6))
        {
            match rows.len() {
                2 => columns::<2>(&self.project, x, rows),
                4 => columns::<4>(&self.project, x, rows),
                6 => columns::<6>(&self.project, x, rows),
                _ => unreachable!(),
            }
        }
        out
    }

    // Later positions only read this layer's keys and values. Committed
    // positions therefore need neither its experts nor its vocabulary scores.
    fn remember<const N: usize>(&self, cache: &mut qsa::Cache, x: &[Residual]) {
        // Cache refresh only consumes committed rows. Mix supports the
        // same partial widths as the KV projection, without padding to six.
        let rows: &[Residual; N] = x.try_into().unwrap();
        let inputs = self.attn_mix.mix(rows).map(|branch| branch.input);
        self.attn.cache_only(std::slice::from_mut(cache), &inputs);
    }

    fn step(&self, cache: &mut qsa::Cache, x: &mut Residual, parts: &mut [[f32; H]]) {
        let [a] = self.attn_mix.mix(std::array::from_ref(x));
        a.combine(x, &self.attn.step(cache, &a.input));
        let [f] = self.ffn_mix.mix(std::array::from_ref(x));
        f.combine(x, &self.feed_forward(&f.input, parts));
    }

    fn feed_forward(&self, x: &[f32; H], scratch: &mut [[f32; H]]) -> [f32; H] {
        let kernel = crate::parallel::single_kernel();
        let q: [q8::Block; 64] =
            std::array::from_fn(|i| crate::shared::quant(&x.as_chunks::<32>().0[i]));
        let top = crate::moe::route(&self.router, x);
        let expert = |id: usize| self.experts[id].each_ref().map(|m| &m.blocks[..]);
        let project = |[gate, up, down]: [&[q8::Block]; 3], y: &mut [f32],
                       kernel: fn(&[q8::Block], &[q8::Block], &mut [f32]) -> bool| {
            let mut h = [q[0]; 16];
            h.par_chunks_mut(4).enumerate().for_each(|(i, dst)| {
                let rows = i * 128 * 64..(i + 1) * 128 * 64;
                let (mut a, mut b) = ([0.; 128], [0.; 128]);
                assert!(kernel(&gate[rows.clone()], &q, &mut a));
                assert!(kernel(&up[rows], &q, &mut b));
                for (g, u) in a.iter_mut().zip(b) {
                    *g = *g / (1. + (-*g).exp()) * u;
                }
                for (d, v) in dst.iter_mut().zip(a.as_chunks::<32>().0) {
                    *d = crate::shared::quant(v);
                }
            });
            y.par_chunks_mut(512).enumerate().for_each(|(i, dst)| {
                let rows = i * 512 * 16..(i + 1) * 512 * 16;
                assert!(kernel(&down[rows], &h, dst));
            });
        };
        let mut out = [0.; H];
        let mut add = |part: &[f32], p: f32| {
            for (dst, v) in out.iter_mut().zip(part) {
                *dst += v * p;
            }
        };
        if scratch.is_empty() || self.shared.packed() {
            let parts: Vec<_> = top.par_iter().map(|&(id, _)| {
                let mut y = vec![0.; H];
                project(expert(id), &mut y, kernel);
                y
            }).collect();
            for (part, (_, p)) in parts.iter().zip(top) {
                add(part, p);
            }
            self.shared.add(x, &mut out);
        } else {
            // The shared expert uses the same Q8 input and shape. Keep its
            // original kernel and accumulate it last, after the eight routes.
            let (shared, p) = self.shared.draft_expert(x);
            let shared_kernel = if crate::shared::SHARED_ROWS.get() && crate::parallel::active() {
                kernel
            } else {
                q8::matvec
            };
            scratch.par_iter_mut().enumerate().for_each(|(i, dst)| {
                if i == top.len() {
                    project(shared, dst, shared_kernel);
                } else {
                    project(expert(top[i].0), dst, kernel);
                }
            });
            for (part, (_, weight)) in scratch.iter().zip(top) {
                add(part, weight);
            }
            add(&scratch[top.len()], p);
        }
        out
    }

    fn next(
        &self,
        model: &Model,
        x: &Residual,
        pages: Option<&[Page]>,
        extra: Option<&[usize]>,
        rank_gap: bool,
        prefix: Option<&mut f32>,
        replay: bool,
        candidates: Option<&mut Vec<usize>>,
        bias: Option<(&mut LiveBias, usize)>,
    ) -> io::Result<(u64, Option<f32>)> {
        let [mut b] = self.head.mix(std::array::from_ref(x));
        if let Some((bias, pos)) = bias {
            bias.apply(pos, &mut b.input);
        }
        let q: Vec<_> = b
            .input
            .as_chunks::<32>()
            .0
            .iter()
            .map(crate::shared::quant)
            .collect();
        if let (None, Some(crate::coarse::Proposal::Two(shortlist))) =
            (pages, model.mtp_coarse.as_ref())
        {
            let (id, gap, probability) = if prefix.is_some() && !replay {
                shortlist.live_mass(&model.out.blocks, &q, candidates, extra)?
            } else if prefix.is_some() {
                shortlist.scan::<true, true, false>(&model.out.blocks, &q, candidates, extra)?
            } else if rank_gap {
                shortlist.scan::<true, false, false>(&model.out.blocks, &q, candidates, extra)?
            } else {
                shortlist.scan::<false, false, false>(&model.out.blocks, &q, candidates, extra)?
            };
            let scored = rank_gap || prefix.is_some();
            if let Some(p) = prefix {
                *p *= probability;
            }
            return Ok((id, scored.then_some(gap)));
        }
        if prefix.is_some() {
            return Err(invalid());
        }
        if let (None, Some(head)) = (pages, model.mtp_coarse.as_ref()) {
            return head.propose(&model.out.blocks, &q).map(|id| (id, None));
        }
        match pages {
            Some(pages) if !model.out.blocks.is_empty() => {
                if rank_gap {
                    let (id, gap) = scan_pages::<true>(&model.out.blocks, &q, pages)?;
                    Ok((id, Some(gap)))
                } else {
                    best_page(&model.out.blocks, &q, pages).map(|id| (id, None))
                }
            }
            _ => Ok((model.tiled_greedy::<1>(&q)?[0], None)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Page {
    first: usize,
    mask: u32,
}

fn draft_rows(prefix: usize, history: &[u64], sparse: bool) -> Option<Vec<Page>> {
    const {
        assert!(DRAFT_PAGE == u32::BITS as usize);
    }
    if prefix == V {
        return None;
    }
    if !sparse {
        return dflash::draft_pages(prefix, history).map(|pages| {
            pages
                .into_iter()
                .map(|p| Page {
                    first: p * DRAFT_PAGE,
                    mask: u32::MAX,
                })
                .collect()
        });
    }
    // Retain the same rounded prefix. Outside it only draft tokens seen in
    // committed history. Verification still uses the full target vocabulary.
    let mut masks = vec![0u32; V.div_ceil(DRAFT_PAGE)];
    masks[..prefix.div_ceil(DRAFT_PAGE)].fill(u32::MAX);
    for &id in history {
        if id < V as u64 {
            masks[id as usize / DRAFT_PAGE] |= 1 << (id as usize % DRAFT_PAGE);
        }
    }
    Some(
        masks
            .into_iter()
            .enumerate()
            .filter_map(|(p, mask)| {
                (mask != 0).then_some(Page {
                    first: p * DRAFT_PAGE,
                    mask,
                })
            })
            .collect(),
    )
}

// Ties keep the smallest ID, as in the full scan.
fn best_page(w: &[q8::Block], x: &[q8::Block], pages: &[Page]) -> io::Result<u64> {
    Ok(scan_pages::<false>(w, x, pages)?.0)
}

// Keep the runner-up during the existing scan. A tie across two pages
// has zero margin even though the smaller token ID wins deterministically.
fn scan_pages<const GAP: bool>(
    w: &[q8::Block],
    x: &[q8::Block],
    pages: &[Page],
) -> io::Result<(u64, f32)> {
    let kernel = crate::parallel::single_kernel();
    let rows = w.len() / x.len();
    let (score, id, second) = pages
        .par_iter()
        .with_min_len(8)
        .map(|&Page { first, mut mask }| {
            let mut y = [0.; DRAFT_PAGE];
            let mut best = (f32::NEG_INFINITY, usize::MAX, f32::NEG_INFINITY);
            while mask != 0 {
                let offset = mask.trailing_zeros() as usize;
                let begin = first + offset;
                if begin >= rows {
                    break;
                }
                let run = (mask >> offset).trailing_ones() as usize;
                let end = (begin + run).min(rows);
                let scores = &mut y[..end - begin];
                assert!(kernel(&w[begin * x.len()..end * x.len()], x, scores));
                for (i, &s) in scores.iter().enumerate() {
                    if s > best.0 {
                        best = (s, begin + i, if GAP { best.0 } else { f32::NEG_INFINITY });
                    } else if GAP && s > best.2 {
                        best.2 = s;
                    }
                }
                mask &= u32::MAX.checked_shl((offset + run) as u32).unwrap_or(0);
            }
            best
        })
        .reduce(
            || (f32::NEG_INFINITY, usize::MAX, f32::NEG_INFINITY),
            |a, b| {
                let (mut winner, other) = if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
                    (b, a)
                } else {
                    (a, b)
                };
                if GAP {
                    winner.2 = winner.2.max(other.0);
                }
                winner
            },
        );
    if !score.is_finite() {
        return Err(invalid());
    }
    Ok((id as u64, score - second))
}

// Two consecutive second guesses discarded before verification usually
// indicate that searching deeper is wasting a vocabulary scan. Probe again
// after two eligible first guesses. Never suppress a history copy.
#[derive(Default)]
struct TailPause {
    misses: u8,
    remaining: u8,
    skips: usize,
}

impl TailPause {
    fn observe(&mut self, used: usize, pruned: bool, skipped: bool) {
        if skipped {
            self.remaining -= 1;
            self.skips += 1;
        } else if used >= 2 {
            if used == 2 && pruned {
                self.misses += 1;
                if self.misses == 2 {
                    self.remaining = 2;
                    self.misses = 0;
                }
            } else {
                self.misses = 0;
            }
        }
    }
}

#[test]
fn mtp_tail_pause_retries_and_preserves_successful_prefixes() {
    let mut p = TailPause::default();
    p.observe(2, true, false);
    p.observe(3, true, false);
    p.observe(2, true, false);
    assert_eq!(p.remaining, 0);
    p.observe(2, true, false);
    p.observe(1, false, false);
    assert_eq!(p.remaining, 2);
    p.observe(1, false, true);
    p.observe(1, false, true);
    assert_eq!((p.remaining, p.skips), (0, 2));
    p.observe(2, false, false);
    assert_eq!(p.misses, 0);
}

// Offline, after normal generation. Score the same shortlist with the MTP
// and trunk mixers applied to the same draft residual. No trunk step here.
fn compare_mixers(
    model: &Model,
    w: &Weights,
    x: &Residual,
    ids: &[usize],
    truth: u64,
) -> io::Result<[bool; 9]> {
    let ids = &ids[..ids.len().min(16)];
    if ids.is_empty() {
        return Err(invalid());
    }
    let score = |input: &[f32; H]| -> io::Result<Vec<f32>> {
        let q: Vec<_> = input
            .as_chunks::<32>()
            .0
            .iter()
            .map(crate::shared::quant)
            .collect();
        ids.iter()
            .map(|&id| {
                let start = id * (H / 32);
                let mut out = [0.];
                if !q8::matvec(&model.out.blocks[start..start + H / 32], &q, &mut out)
                    || !out[0].is_finite()
                {
                    return Err(invalid());
                }
                Ok(out[0])
            })
            .collect()
    };
    let a = score(&w.head.mix(std::array::from_ref(x))[0].input)?;
    let b = score(&model.head.mix(std::array::from_ref(x))[0].input)?;
    let best = mixer_choices(&a, &b);
    if best[0] != 0 {
        return Err(invalid());
    }
    Ok(best.map(|i| ids[i] as u64 == truth))
}

fn mixer_choices(a: &[f32], b: &[f32]) -> [usize; 9] {
    assert!(!a.is_empty() && a.len() == b.len());
    [0., -0.5, -0.25, -0.125, -0.0625, 0.0625, 0.125, 0.25, 0.5].map(|s| {
        let value = |i: usize| a[i] + s * (b[i] - a[i]);
        (1..a.len()).fold(0, |i, j| if value(j) > value(i) { j } else { i })
    })
}

#[test]
fn mixer_rerank_preserves_ties_and_can_change_both_ways() {
    let ids = mixer_choices(&[2., 1., 1.], &[2., 5., -3.]);
    assert_eq!(ids, [0, 2, 0, 0, 0, 0, 0, 0, 1]);
    assert_eq!(mixer_choices(&[1.], &[0.]), [0; 9]);
}

#[derive(Default)]
pub(super) struct Shadow {
    mix_hits: Option<[[bool; 9]; 5]>,
    // Offline only. Follow the correct path to measure ranks beneath siblings.
    branch: Option<[u64; 5]>,
    probe: Option<Box<Residual>>,
    scores: [f32; 5],
    ranks: [Vec<usize>; 5],
}

// The target row at the first verification position always belongs to
// the committed sequence, including when the first guess is rejected.
struct LiveBias {
    offset: Vec<f32>,
    raw: Vec<f32>,
    pending: Option<usize>,
    updates: usize,
}

impl LiveBias {
    fn apply(&mut self, pos: usize, x: &mut [f32]) {
        self.pending = Some(pos);
        self.raw.copy_from_slice(x);
        for (v, offset) in x.iter_mut().zip(&self.offset) {
            *v += offset;
        }
    }

    fn commit(&mut self, pos: usize, target: impl FnOnce() -> [f32; H]) {
        if self.pending.take() != Some(pos) {
            return;
        }
        update_bias(&mut self.offset, 0.125, &target(), &self.raw);
        self.updates += 1;
    }
}

fn update_bias(offset: &mut [f32], rate: f32, target: &[f32], draft: &[f32]) {
    for ((b, y), x) in offset.iter_mut().zip(target).zip(draft) {
        *b += rate * ((y - x) - *b);
    }
}

#[test]
fn live_bias_uses_raw_prediction_once_at_its_own_position() {
    let mut state = State::new(qsa::Cache::default(), false);
    state.enable_bias();
    let b = state.bias.as_mut().unwrap();
    let mut row = [1.; H];
    b.apply(3, &mut row);
    b.commit(3, || [9.; H]);
    b.commit(3, || panic!("duplicate"));
    b.apply(5, &mut row);
    assert_eq!(row[0], 2.);
    b.commit(5, || [2.; H]);
    assert_eq!(b.offset[H - 1], 1.);
    b.apply(7, &mut row);
    b.commit(8, || panic!("wrong position"));
    assert_eq!(b.updates, 2);
}

// Replay each cap-one policy independently. A hit skips the bonus position:
// its draft hidden state would never have been computed in a live run.
struct DraftBias {
    rate: f32,
    scale: f32,
    bias: Vec<f32>,
    next: usize,
    rounds: usize,
    hits: usize,
    gained: usize,
    lost: usize,
}

impl DraftBias {
    fn new(rate: f32, scale: f32) -> Self {
        Self {
            rate, scale, bias: vec![0.; H], next: 0, rounds: 0,
            hits: 0, gained: 0, lost: 0,
        }
    }

    fn observe(&mut self, pos: usize, hit: bool, base: bool, target: &[f32], draft: &[f32]) {
        assert_eq!(pos, self.next);
        self.next += 1 + usize::from(hit);
        self.rounds += 1;
        self.hits += usize::from(hit);
        self.gained += usize::from(hit && !base);
        self.lost += usize::from(!hit && base);
        update_bias(&mut self.bias, self.rate, target, draft);
    }
}

#[test]
fn draft_bias_updates_only_from_verified_inputs() {
    let mut b = DraftBias::new(0.25, 0.5);
    b.observe(0, true, false, &[5.; H], &[1.; H]);
    assert_eq!((b.next, b.gained, b.bias[0]), (2, 1, 1.));
    b.observe(2, false, true, &[3.; H], &[6.; H]);
    assert_eq!((b.next, b.lost, b.bias[H - 1]), (3, 1, 0.));
    assert_eq!((b.rounds, b.hits), (2, 1));
}

pub(super) struct State {
    expert_parts: Vec<[f32; H]>,
    cache: qsa::Cache,
    // inputs[i] is the trunk residual read by position first + i. Every
    // earlier position already has its keys and values in the cache.
    inputs: Vec<Residual>,
    deferred_ends: Vec<usize>,
    first: usize,
    context: Duration,
    draft: Duration,
    head: Duration,
    draft_start: Option<usize>,
    expanded_steps: usize,
    head_rows: usize,
    calls: usize,
    saved_steps: usize,
    bypassed: usize,
    pruned: usize,
    pause: Option<TailPause>,
    bias: Option<LiveBias>,
    accepted: [usize; 5],
}

impl State {
    pub fn new(cache: qsa::Cache, tail_pause: bool) -> Self {
        Self {
            cache,
            expert_parts: Vec::new(),
            // Nothing precedes the first token.
            inputs: vec![[[0.; H]; 4]],
            deferred_ends: Vec::new(),
            first: 0,
            context: Duration::ZERO,
            draft: Duration::ZERO,
            head: Duration::ZERO,
            draft_start: None,
            expanded_steps: 0,
            head_rows: 0,
            calls: 0,
            saved_steps: 0,
            bypassed: 0,
            pruned: 0,
            pause: tail_pause.then(TailPause::default),
            bias: None,
            accepted: [0; 5],
        }
    }

    pub fn enable_joint_ffn(&mut self) {
        self.expert_parts.resize(9, [0.; H]);
    }

    pub fn enable_bias(&mut self) {
        self.bias = Some(LiveBias {
            offset: vec![0.; H], raw: vec![0.; H], pending: None, updates: 0,
        });
    }

    pub fn commit_bias(&mut self, pos: usize, model: &Model, row: &Residual) {
        if let Some(b) = &mut self.bias {
            b.commit(pos, || model.head.mix(std::array::from_ref(row))[0].input);
        }
    }

    /// Store the trunk residuals of a pass that starts at pos. This also drops
    /// the rejected tail of the previous verification.
    pub fn record(&mut self, pos: usize, rows: impl Iterator<Item = Residual>) {
        let keep = pos + 1 - self.first;
        assert!(keep <= self.inputs.len());
        self.inputs.truncate(keep);
        self.inputs.extend(rows);
    }

    pub fn pending(&self) -> usize {
        self.inputs.len()
    }

    // Near the end a lookup streak may never need another neural draft.
    // Bound deferred residuals to 256 positions plus any final panel padding.
    // propose() advances the committed prefix before the next neural draft.
    pub fn should_flush(&self, lookup_first: bool, remaining: usize) -> bool {
        let pending = self.pending() - (self.deferred_ends.last().copied().unwrap_or(self.first) - self.first);
        pending >= 64 && (!lookup_first || pending.saturating_add(remaining) > 256)
    }

    pub fn deferring(&self) -> bool {
        !self.deferred_ends.is_empty()
    }

    pub fn defer_context(&mut self, end: usize) {
        assert!(end >= self.deferred_ends.last().copied().unwrap_or(self.first));
        assert!(end <= self.first + self.pending());
        self.deferred_ends.push(end);
    }

    /// Fill the cache for the committed tokens before end.
    pub fn advance(
        &mut self,
        w: &Weights,
        idx: &Index,
        r: &mut BufReader<File>,
        tokens: &[u64],
        end: usize,
    ) -> io::Result<()> {
        let start = Instant::now();
        // Replay identical widths, including partial prompt chunks. Never
        // include a rejected suffix from the current verification.
        let mut first = self.first;
        let end = end.max(first);
        for boundary in self.deferred_ends.drain(..).chain(std::iter::once(end)) {
            assert!(boundary <= end);
            let rows = &self.inputs[first - self.first..boundary - self.first];
            for (tokens, previous) in tokens[first..boundary].chunks(6).zip(rows.chunks(6)) {
                let embeddings = tokens
                    .iter()
                    .map(|&id| idx.token(r, id))
                    .collect::<io::Result<Vec<_>>>()?;
                let x = w.inputs(&embeddings, previous);
                match x.len() {
                    1 => w.remember::<1>(&mut self.cache, &x),
                    2 => w.remember::<2>(&mut self.cache, &x),
                    3 => w.remember::<3>(&mut self.cache, &x),
                    4 => w.remember::<4>(&mut self.cache, &x),
                    5 => w.remember::<5>(&mut self.cache, &x),
                    _ => w.remember::<6>(&mut self.cache, &x),
                }
            }
            first = boundary;
        }
        // Move any surviving residuals once, even on late fallback.
        self.inputs.drain(..end - self.first);
        self.first = end;
        self.context += start.elapsed();
        Ok(())
    }

    /// Draft depth tokens after the known token at pos. Unused slots repeat
    /// the last guess and must not be committed.
    pub fn propose(
        &mut self,
        w: &Weights,
        model: &Model,
        r: &mut BufReader<File>,
        tokens: &[u64],
        pos: usize,
        depth: usize,
        confidence: Confidence,
        mut shadow: Option<&mut Shadow>,
        mut first_score: Option<&mut Option<(u64, f32)>>,
        mut candidates: Option<&mut Vec<usize>>,
        wide_copy: bool,
        mut copy_tail: impl FnMut(&[u64]) -> bool,
    ) -> io::Result<Option<([u64; 5], usize)>> {
        self.advance(w, &model.idx, r, tokens, pos)?;
        let start = Instant::now();
        let history = &tokens[..=pos];
        let pages = draft_rows(w.vocab.prefix(history), history, w.sparse_history);
        let first_pos = *self.draft_start.get_or_insert(pos);
        let mut confidence = confidence;
        let (extra, rows) = match model.mtp_coarse.as_ref() {
            Some(crate::coarse::Proposal::Two(head)) if pages.is_none() => {
                if head.should_expand(&tokens[..=pos], first_pos) {
                    (None, V)
                } else {
                    let extra = head.history_tiles(&tokens[..=pos]);
                    let (rows, expanded) = head.row_plan(&extra);
                    if head.auto_japanese {
                        confidence = confidence.for_rows(expanded);
                    }
                    (Some(extra), rows)
                }
            }
            _ => (Some(Vec::new()), V),
        };
        let mut head = Duration::ZERO;
        let mut prefix = 1.;
        let mut first = true;
        let mut bypass = false;
        let mut prune = false;
        let mut seed = [0; 5];
        let mut scored = 0;
        let pause =
            confidence.tail_enabled() && self.pause.as_ref().is_some_and(|p| p.remaining > 0);
        let mut skipped = false;
        let mut bias = self.bias.take();
        let (mut ids, used) = self.chain(
            w,
            tokens[pos],
            depth,
            |id| model.idx.token(r, id),
            |x, can_extend| {
                let now = Instant::now();
                let rank_gap = (first && w.first_gap > 0.)
                    || (!first && w.tail_gap > 0.)
                    || (can_extend && w.min_gap > 0.);
                let before = prefix;
                let (id, gap) = w.next(
                    model,
                    x,
                    pages.as_deref(),
                    extra.as_deref(),
                    rank_gap,
                    (shadow.is_some() || confidence.tail_enabled() || (first && confidence.first > 0.))
                        .then_some(&mut prefix),
                    shadow.is_some(),
                    match shadow.as_deref_mut() {
                        Some(trace) => Some(&mut trace.ranks[scored]),
                        None if !first => None,
                        None => candidates.take(),
                    },
                    bias.as_mut().filter(|_| first).map(|b| (b, pos)),
                )?;
                head += now.elapsed();
                // Only expose a score when the shortlist actually computed mass.
                // Keep the guessed ID local for comparison after a scalar bypass.
                if first && (confidence.tail_enabled() || confidence.first > 0.) {
                    if let Some(slot) = first_score.take() {
                        *slot = Some((id, prefix));
                    }
                }
                if let Some(trace) = shadow.as_deref_mut() {
                    if scored == 0 {
                        if let Some(slot) = trace.probe.as_mut() {
                            **slot = *x;
                        }
                    }
                    if let Some(hits) = &mut trace.mix_hits {
                        let truth = trace.branch.as_ref().ok_or_else(invalid)?[scored];
                        hits[scored] = compare_mixers(model, w, x, &trace.ranks[scored], truth)?;
                    }
                    trace.scores[scored] = prefix;
                    scored += 1;
                    first = false;
                    return Ok((trace.branch.as_ref().map_or(id, |path| path[scored - 1]), can_extend));
                }
                let (weak, extend_prefix) = confidence.conditional(scored, before, prefix);
                bypass = first && (gap.is_some_and(|g| g < w.first_gap) || weak);
                // The first-token threshold is independent of tail pruning.
                // Later weak guesses become the verifier's correction slot.
                prune = !first && (weak || gap.is_some_and(|g| g < w.tail_gap));
                first = false;
                seed[scored] = id;
                scored += 1;
                let more = !bypass && !prune && extend_prefix && gap.is_none_or(|g| g >= w.min_gap);
                // The neural budget can end before the verification window.
                // Only retained neural guesses can anchor a copied continuation.
                let neural = more && can_extend;
                let copied = (neural || (wide_copy && !bypass && !prune))
                    && copy_tail(&seed[..scored]);
                let extend = neural && !copied;
                skipped = extend && scored == 1 && pause;
                Ok((id, extend && !skipped))
            },
        )?;
        self.bias = bias;
        if let Some(p) = &mut self.pause {
            p.observe(used, prune, skipped);
        }
        self.draft += start.elapsed();
        self.head += head;
        if extra.is_none() {
            self.expanded_steps += used;
        }
        self.saved_steps += depth - used;
        self.head_rows += used
            * pages
                .as_ref()
                .filter(|_| !model.out.blocks.is_empty())
                .map_or(rows, |p| {
                    p.iter().map(|page| page.mask.count_ones() as usize).sum()
                });
        self.calls += 1;
        // The first cache row is committed context even on a bypass.
        // The scalar trunk will record its residual at this same position.
        if bypass {
            self.bypassed += 1;
            Ok(None)
        } else {
            // The weak row was scored and paid for, but the verifier can
            // produce its correction as the bonus after the trusted prefix.
            let keep = used - usize::from(prune);
            if prune {
                self.pruned += 1;
                let pad = ids[keep - 1];
                ids[keep..].fill(pad);
            }
            Ok(Some((ids, keep)))
        }
    }

    fn chain(
        &mut self,
        w: &Weights,
        mut token: u64,
        depth: usize,
        mut embed: impl FnMut(u64) -> io::Result<[f32; H]>,
        mut score: impl FnMut(&Residual, bool) -> io::Result<(u64, bool)>,
    ) -> io::Result<([u64; 5], usize)> {
        assert!((1..=5).contains(&depth));
        let mut previous = self.inputs[0];
        let mut index = None;
        let mut ids = [0; 5];
        let mut used = 0;
        for (i, id) in ids[..depth].iter_mut().enumerate() {
            let mut x = w.inputs(&[embed(token)?], std::slice::from_ref(&previous))[0];
            w.step(&mut self.cache, &mut x, &mut self.expert_parts);
            let (next, more) = score(&x, i + 1 < depth)?;
            token = next;
            *id = token;
            used += 1;
            if !more || used == depth {
                break;
            }
            // Only a second step writes speculative KV. A single step uses
            // a committed token and the trunk residual, even on bypass.
            if i == 0 {
                index = Some(self.cache.checkpoint());
            }
            previous = x;
        }
        ids[used..].fill(token);
        // Later rows were built from guesses. Rebuild them from the trunk.
        self.inputs.clear();
        self.first += 1;
        if let Some(index) = index {
            self.cache.rewind(self.first, index);
        }
        Ok((ids, used))
    }

    // Replay from each committed position in a separate cache. Future tokens
    // do not enter the shortlist. In branch diagnostics only, the next step
    // is conditioned on the reference child after scoring all current choices.
    pub fn replay(
        &mut self,
        w: &Weights,
        model: &Model,
        r: &mut BufReader<File>,
        tokens: &[u64],
        prompt: usize,
        residuals: &[Residual],
    ) -> io::Result<()> {
        if prompt == 0 || residuals.len() < tokens.len().saturating_sub(1) {
            return Err(invalid());
        }
        for pos in 0..prompt {
            self.record(pos, std::iter::once(residuals[pos]));
            if self.pending() >= 64 || pos + 1 == prompt {
                self.advance(w, &model.idx, r, &tokens[..prompt], pos + 1)?;
            }
        }
        let confidence = Confidence::new(0, 0, 0, 0)?;
        let mut trace = Shadow::default();
        let mut delta = [0.; H];
        let probe = std::env::var("QROX_MTP_SHADOW_DELTA").as_deref() == Ok("1");
        let recycle = std::env::var("QROX_MTP_SHADOW_RECYCLE").as_deref() == Ok("1");
        let mut recent = std::collections::VecDeque::new();
        let mut biases = Vec::new();
        if std::env::var("QROX_MTP_SHADOW_BIAS").as_deref() == Ok("1") {
            biases.push(DraftBias::new(0., 0.));
            for rate in [0.125, 0.5, 1.] {
                for scale in [0.125, 0.5, 1.] {
                    biases.push(DraftBias::new(rate, scale));
                }
            }
        }
        let branch = std::env::var("QROX_MTP_SHADOW_BRANCH").as_deref() == Ok("1");
        if std::env::var("QROX_MTP_SHADOW_MIX").as_deref() == Ok("1") {
            if !branch {
                return Err(invalid());
            }
            trace.mix_hits = Some([[false; 9]; 5]);
        }
        if probe || recycle || !biases.is_empty() {
            if branch {
                return Err(invalid());
            }
            trace.probe = Some(Box::new([[0.; H]; 4]));
        }
        for pos in prompt..tokens.len().saturating_sub(1) {
            let depth = 5.min(tokens.len() - pos - 1);
            trace.scores.fill(0.);
            if branch {
                let mut path = [0; 5];
                path[..depth].copy_from_slice(&tokens[pos + 1..=pos + depth]);
                trace.branch = Some(path);
            }
            let (ids, used) = self.propose(
                w, model, r, &tokens[..=pos], pos, depth, confidence,
                Some(&mut trace), None, None, false, |_| false,
            )?.ok_or_else(invalid)?;
            if used != depth {
                return Err(invalid());
            }
            if branch {
                let mut path = [0; 5];
                for i in 0..depth {
                    if trace.ranks[i].is_empty() || ids[i] != tokens[pos + 1 + i] {
                        return Err(invalid());
                    }
                    path[i] = trace.ranks[i].iter().position(|&v| v as u64 == ids[i])
                        .map_or(0, |j| j + 1);
                }
                if let Some(hits) = trace.mix_hits {
                    let lengths: [usize; 9] = std::array::from_fn(|i| {
                        hits[..depth].iter().take_while(|h| h[i]).count()
                    });
                    if lengths[0] != path[..depth].iter().take_while(|&&r| r == 1).count() {
                        return Err(invalid());
                    }
                    println!("mtp_mix={} depth={depth} hits={lengths:?}", pos - prompt);
                }
                println!("mtp_branch={} depth={depth} ranks={path:?}", pos - prompt);
                self.record(pos, std::iter::once(residuals[pos]));
                continue;
            }
            // Use only logits from committed parents. Recompute them offline
            // because the streaming verifier normally retains just the winner.
            if let Some(x) = trace.probe.as_deref().filter(|_| recycle) {
                let Some(crate::coarse::Proposal::Two(head)) = model.mtp_coarse.as_ref() else {
                    return Err(invalid());
                };
                let [parent] = model.head.mix(std::array::from_ref(&residuals[pos - 1]));
                let logits = multiply::<1>(&model.out, &parent.input);
                if logits.len() != V || logits.iter().any(|v| !v[0].is_finite()) {
                    return Err(invalid());
                }
                let mut order: Vec<_> = (0..V).collect();
                let compare = |&a: &usize, &b: &usize| {
                    logits[b][0].total_cmp(&logits[a][0]).then(a.cmp(&b))
                };
                order.select_nth_unstable_by(128, compare);
                order.truncate(128);
                order.sort_unstable_by(compare);
                if order[0] as u64 != tokens[pos] {
                    return Err(invalid());
                }
                if recent.len() == 8 {
                    recent.pop_front();
                }
                recent.push_back(order);
                let [draft] = w.head.mix(std::array::from_ref(x));
                let q: Vec<_> = draft.input.as_chunks::<32>().0.iter().map(crate::shared::quant).collect();
                let expanded = head.should_expand(&tokens[..=pos], prompt);
                let mut tiles = head.history_tiles(&tokens[..=pos]);
                let mut rows = Vec::new();
                let mut hits = Vec::new();
                for window in [0, 1, 4, 8, usize::MAX] {
                    let extra = if expanded || window == usize::MAX {
                        rows.push(V);
                        None
                    } else {
                        let first = head.prefix_tiles();
                        tiles.extend(recent.iter().rev().take(window).flatten()
                            .map(|id| id / 16).filter(|&tile| tile >= first));
                        tiles.sort_unstable();
                        tiles.dedup();
                        rows.push(head.rows(&tiles));
                        Some(tiles.as_slice())
                    };
                    let (id, _, _) = head.scan::<true, true, false>(
                        &model.out.blocks, &q, None, extra,
                    )?;
                    if window == 0 && id != ids[0] {
                        return Err(invalid());
                    }
                    hits.push(usize::from(id == tokens[pos + 1]));
                }
                println!("mtp_recycle={} hits={hits:?} rows={rows:?}", pos - prompt);
            }
            // Test the previous committed head error as a correction to the
            // current draft. Never use the current target vector for prediction.
            if let Some(x) = trace.probe.as_deref().filter(|_| !biases.is_empty()) {
                let Some(crate::coarse::Proposal::Two(head)) = model.mtp_coarse.as_ref() else {
                    return Err(invalid());
                };
                let [draft] = w.head.mix(std::array::from_ref(x));
                let [target] = model.head.mix(std::array::from_ref(&residuals[pos]));
                let history = &tokens[..=pos];
                let extra = (!head.should_expand(history, prompt)).then(|| head.history_tiles(history));
                let truth = tokens[pos + 1];
                let index = pos - prompt;
                for b in biases.iter_mut().filter(|b| b.next == index) {
                    let input: [f32; H] = std::array::from_fn(|i| draft.input[i] + b.scale * b.bias[i]);
                    let q: Vec<_> = input.as_chunks::<32>().0.iter().map(crate::shared::quant).collect();
                    let (id, _, _) = head.scan::<true, true, false>(
                        &model.out.blocks, &q, None, extra.as_deref(),
                    )?;
                    if b.scale == 0. && id != ids[0] {
                        return Err(invalid());
                    }
                    b.observe(index, id == truth, ids[0] == truth, &target.input, &draft.input);
                }
            }
            if let Some(x) = trace.probe.as_deref().filter(|_| probe) {
                let Some(crate::coarse::Proposal::Two(head)) = model.mtp_coarse.as_ref() else {
                    return Err(invalid());
                };
                let [draft] = w.head.mix(std::array::from_ref(x));
                let history = &tokens[..=pos];
                let extra = (!head.should_expand(history, prompt)).then(|| head.history_tiles(history));
                let truth = tokens[pos + 1] as usize;
                let covered = extra.as_ref().is_none_or(|tiles| {
                    head.covers(truth, tiles)
                });
                let mut ranks = Vec::new();
                let mut candidates = Vec::new();
                for scale in [0., -0.25, 0.125, 0.25, 0.5, 1.] {
                    let input: [f32; H] = std::array::from_fn(|i| draft.input[i] + scale * delta[i]);
                    let q: Vec<_> = input.as_chunks::<32>().0.iter().map(crate::shared::quant).collect();
                    candidates.clear();
                    let (id, _, _) = head.scan::<true, true, false>(
                        &model.out.blocks, &q, Some(&mut candidates), extra.as_deref(),
                    )?;
                    if scale == 0. && (id != ids[0] || candidates != trace.ranks[0]) {
                        return Err(invalid());
                    }
                    ranks.push(candidates.iter().position(|&v| v == truth).map_or(0, |i| i + 1));
                }
                println!("mtp_delta={} covered={covered} ranks={ranks:?}", pos - prompt);
                let [target] = model.head.mix(std::array::from_ref(&residuals[pos]));
                delta = std::array::from_fn(|i| target.input[i] - draft.input[i]);
            }
            let hits = ids[..depth].iter().zip(&tokens[pos + 1..])
                .take_while(|(a, b)| a == b).count();
            // Only the first mismatch has a valid parent on the committed path.
            let rank = if hits < depth {
                trace.ranks[hits].iter()
                    .position(|&id| id as u64 == tokens[pos + hits + 1])
                    .map_or(0, |i| i + 1)
            } else {
                1
            };
            println!("mtp_shadow={} depth={depth} hits={hits} rank={rank} prefix={:?}", pos - prompt, trace.scores);
            self.record(pos, std::iter::once(residuals[pos]));
        }
        for b in biases {
            println!("mtp_bias={} scale={} rounds={} hits={} gained={} lost={}",
                b.rate, b.scale, b.rounds, b.hits, b.gained, b.lost);
        }
        Ok(())
    }

    pub fn observe(&mut self, matched: usize) {
        for n in self.accepted.iter_mut().take(matched) {
            *n += 1;
        }
    }

    pub fn report(&self) {
        if let Some(b) = &self.bias {
            println!("mtp_bias_updates={}", b.updates);
        }
        if let Some(end) = self.deferred_ends.last() {
            println!("mtp_unneeded_context={end}");
        }
        if let Some(p) = &self.pause {
            println!("mtp_tail_skips={}", p.skips);
        }
        println!("mtp_expanded_steps={}", self.expanded_steps);
        println!("mtp_tail_pruned={}", self.pruned);
        println!("mtp_first_bypassed={}", self.bypassed);
        println!("mtp_gap_saved_steps={}", self.saved_steps);
        println!(
            "mtp_head_rows={} mtp_head_ms={:.2} mtp_non_head_ms={:.2}",
            self.head_rows,
            self.head.as_secs_f64() * 1e3,
            self.draft.saturating_sub(self.head).as_secs_f64() * 1e3
        );
        println!(
            "mtp_calls={} mtp_accepted={:?} mtp_context_ms={:.2} mtp_draft_ms={:.2}",
            self.calls,
            self.accepted,
            self.context.as_secs_f64() * 1e3,
            self.draft.as_secs_f64() * 1e3
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Blocks;
    use std::sync::Arc;

    struct Random(u64);
    impl Random {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1 << 23) as f32) - 1.
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
        fn matrix(&mut self, width: usize, rows: usize, scale: f32) -> Matrix {
            let blocks = (0..width * rows / 32)
                .map(|_| crate::shared::quant(&std::array::from_fn(|_| self.next() * scale)))
                .collect();
            Matrix {
                blocks: Blocks::Owned(blocks),
                width,
                rows,
            }
        }
        fn residual(&mut self) -> Residual {
            std::array::from_fn(|_| std::array::from_fn(|_| self.next()))
        }
        fn mix(&mut self, rows: usize) -> Mix {
            let norm = self.vec(8192, 1.);
            Mix::new(
                norm,
                self.matrix(8192, rows, 0.02),
                self.matrix(256, 8192, 0.1),
            )
        }
    }

    // Sixteen distinct experts, each mapped by sixteen IDs.
    fn weights() -> Weights {
        const SIZE: usize = 512 * H / 32 * 34;
        let mut g = Random(7);
        let mut map = memmap2::MmapMut::map_anon(48 * SIZE).unwrap();
        for part in map.chunks_exact_mut(SIZE) {
            let m = g.matrix(H, 512, 0.03);
            for (dst, b) in part.as_chunks_mut::<34>().0.iter_mut().zip(&m.blocks[..]) {
                dst[..2].copy_from_slice(&b.scale);
                for (d, v) in dst[2..].iter_mut().zip(b.values) {
                    *d = v as u8;
                }
            }
        }
        let map = Arc::new(map.make_read_only().unwrap());
        let experts = (0..256)
            .map(|id| {
                std::array::from_fn(|part| {
                    let start = (id % 16 * 3 + part) * SIZE;
                    let (width, rows) = if part == 2 { (512, H) } else { (H, 512) };
                    Matrix {
                        blocks: Blocks::Mapped(map.clone(), start..start + SIZE),
                        width,
                        rows,
                    }
                })
            })
            .collect();
        Weights {
            share_token: false,
            enorm: g.vec(H, 1.),
            hnorm: g.vec(4 * H, 1.),
            project: g.matrix(2 * H, H, 0.03),
            attn_mix: g.mix(260),
            attn: crate::qsa::synthetic_qsa(),
            ffn_mix: g.mix(260),
            router: g.vec(256 * H, 0.05),
            experts,
            shared: crate::shared::synthetic_shared(),
            head: g.mix(256),
            vocab: dflash::DraftVocab::Fixed(V),
            sparse_history: false,
            min_gap: 0.,
            first_gap: 0.,
            tail_gap: 0.,
        }
    }

    fn product(m: &Matrix, x: &[f32]) -> Vec<f32> {
        m.blocks
            .chunks_exact(m.width / 32)
            .map(|row| {
                row.iter()
                    .zip(x.as_chunks::<32>().0)
                    .map(|(b, x)| {
                        let dot = b.values.iter().zip(x).map(|(w, x)| f32::from(*w) * x);
                        q8::half(b.scale) * dot.sum::<f32>()
                    })
                    .sum()
            })
            .collect()
    }

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        let square = |x: f32| (x as f64).powi(2);
        let error: f64 = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| square(a - b))
            .sum();
        let norm: f64 = expected.iter().map(|&v| square(v)).sum();
        let relative = (error / norm).sqrt();
        assert!(norm > 0. && relative < 0.03, "relative error {relative}");
    }

    #[test]
    fn shared_input_matches_materialized_columns() {
        let mut g = Random(19);
        let token = std::array::from_fn(|_| g.next());
        let previous = g.residual();
        let enorm: Vec<_> = (0..H).map(|_| g.next()).collect();
        let hnorm: Vec<_> = (0..4 * H).map(|_| g.next()).collect();
        let reference = || {
            let mut e = token;
            norm(&mut e, &enorm);
            let mut h = previous.as_flattened().to_vec();
            norm(&mut h, &hnorm);
            let mut x = Vec::with_capacity(8 * H);
            for stream in h.chunks_exact(H) {
                x.extend_from_slice(&e);
                x.extend_from_slice(stream);
            }
            let mut q = Vec::with_capacity(512);
            for stream in x.chunks_exact(2 * H) {
                if q.is_empty() {
                    q.extend(stream[..H].as_chunks::<32>().0.iter().map(crate::shared::quant));
                } else {
                    q.extend_from_within(..64);
                }
                q.extend(stream[H..].as_chunks::<32>().0.iter().map(crate::shared::quant));
            }
            q
        };
        let blocked = || blocked_input(&token, &previous, &enorm, &hnorm);
        let contiguous = || contiguous_input(&token, &previous, &enorm, &hnorm);
        assert!(reference() == blocked());
        assert!(reference() == contiguous());
        if let Ok(count) = std::env::var("QROX_MTP_PREP_ITERS") {
            let count = count.parse::<usize>().unwrap();
            assert!(count > 0);
            for mode in ["original", "blocked", "contiguous", "contiguous", "blocked", "original"] {
                let t = Instant::now();
                for _ in 0..count {
                    std::hint::black_box(match mode {
                        "original" => reference(),
                        "blocked" => blocked(),
                        _ => contiguous(),
                    });
                }
                let ns = t.elapsed().as_nanos() / count as u128;
                eprintln!("mtp_input={mode} ns_per_row={ns}");
            }
        }
    }

    #[test]
    #[ignore = "synthetic MTP FFN profile, run alone in release mode"]
    fn profile_draft_experts() {
        let w = weights();
        let mut g = Random(11);
        let tokens: Vec<[f32; H]> = (0..32).map(|_| std::array::from_fn(|_| g.next())).collect();
        let mut parts = vec![[f32::NAN; H]; 9];
        for x in &tokens {
            let a = w.feed_forward(x, &mut []);
            let b = w.feed_forward(x, &mut parts);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        for joint in [false, true, true, false, true, false, false, true] {
            let scratch = if joint { &mut parts[..] } else { &mut [] };
            let start = std::time::Instant::now();
            for _ in 0..8 {
                for x in &tokens {
                    std::hint::black_box(w.feed_forward(x, scratch));
                }
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / (8 * tokens.len()) as f64;
            eprintln!("joint={joint} ffn_us={us:.2}");
        }
    }

    // Unquantized activations, following the MTP graph of llama.cpp.
    #[test]
    fn inputs_and_experts_match_the_float_graph() {
        let mut w = weights();
        let mut g = Random(11);
        let tokens: Vec<[f32; H]> = (0..3).map(|_| std::array::from_fn(|_| g.next())).collect();
        let previous: Vec<Residual> = (0..3).map(|_| g.residual()).collect();
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6).sqrt();
        let x = w.inputs(&tokens, &previous);
        let single = w.inputs(&tokens[..1], &previous[..1]);
        w.share_token = true;
        assert_eq!(w.inputs(&tokens[..1], &previous[..1]), single);
        assert_eq!(w.inputs(&tokens, &previous), x);
        for i in 0..3 {
            let (e, h) = (rms(&tokens[i]), rms(previous[i].as_flattened()));
            for s in 0..4 {
                let input: Vec<f32> = (0..H)
                    .map(|j| tokens[i][j] / e * w.enorm[j])
                    .chain((0..H).map(|j| previous[i][s][j] / h * w.hnorm[s * H + j]))
                    .collect();
                close(&x[i][s], &product(&w.project, &input));
            }
        }

        let x = &tokens[0];
        let logits: Vec<f32> = w
            .router
            .chunks_exact(H)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect();
        let mut order: Vec<usize> = (0..256).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let total: f32 = order[..8].iter().map(|&i| logits[i].exp()).sum();
        let mut expected = [0.; H];
        w.shared.add(x, &mut expected);
        for &id in &order[..8] {
            let [gate, up, down] = &w.experts[id];
            let hidden: Vec<f32> = product(gate, x)
                .iter()
                .zip(product(up, x))
                .map(|(g, u)| g / (1. + (-g).exp()) * u)
                .collect();
            for (dst, v) in expected.iter_mut().zip(product(down, &hidden)) {
                *dst += v * logits[id].exp() / total;
            }
        }
        close(&w.feed_forward(x, &mut []), &expected);
        let mut parts = vec![[f32::NAN; H]; 9];
        for token in &tokens {
            let serial = w.feed_forward(token, &mut []);
            assert_eq!(serial.map(f32::to_bits), w.feed_forward(token, &mut parts).map(f32::to_bits));
        }
    }

    #[test]
    fn deferred_plan_keeps_prompt_boundaries_and_flushes_only_committed_rows() {
        let mut state = State::new(Default::default(), false);
        for pos in (0..96).step_by(6) {
            state.record(pos, (pos..pos + 6).map(|i| [[i as f32; H]; 4]));
            state.defer_context(pos + 6);
        }
        state.record(96, std::iter::once([[96.; H]; 4]));
        state.defer_context(97);
        assert!(!state.should_flush(false, 64));
        for pos in (97..163).step_by(6) {
            state.record(pos, (pos..pos + 6).map(|i| [[i as f32; H]; 4]));
        }
        assert!(state.should_flush(false, 0));
        state.defer_context(157);
        state.record(158, std::iter::once([[999.; H]; 4]));
        assert_eq!(&state.deferred_ends[15..], &[96, 97, 157]);
        assert_eq!(state.pending(), 160);
        assert_eq!(state.inputs[159][0][0], 999.);
        assert!(!state.should_flush(false, 0));
    }

    // A rejected draft must leave the same state as never having drafted.
    #[test]
    fn deferred_lookup_drops_rejected_residuals() {
        let mut state = State::new(Default::default(), false);
        for pos in (0..72).step_by(6) {
            state.record(pos, (pos..pos + 6).map(|i| [[i as f32; H]; 4]));
        }
        assert!(state.should_flush(false, 0));
        assert!(state.should_flush(true, 184));
        assert!(!state.should_flush(true, 183));
        // Only two positions of the last six matched. The next pass starts
        // with the correction and must replace all four rejected residuals.
        state.record(68, std::iter::once([[999.; H]; 4]));
        assert_eq!(state.pending(), 70);
        for (i, row) in state.inputs[1..69].iter().enumerate() {
            assert_eq!(row[0][0], i as f32);
        }
        assert_eq!(state.inputs[69][0][0], 999.);
    }

    #[test]
    fn rejected_guesses_leave_no_trace() {
        let w = weights();
        let mut g = Random(5);
        let trunk: Vec<Residual> = (0..14).map(|_| g.residual()).collect();
        let embed = |id: u64| Ok(std::array::from_fn(|j| Random(id * 9973 + j as u64).next()));
        let score = |x: &Residual, _: bool| Ok((u64::from(x[0][0].to_bits()), true));
        let remember = |s: &mut State, end: usize| {
            for p in s.first..end {
                let x = w.inputs(&[embed(p as u64).unwrap()], &s.inputs[..1]);
                w.remember::<1>(&mut s.cache, &x);
                s.inputs.remove(0);
                s.first += 1;
            }
        };
        for (pos, keep) in [(3, 1), (4, 3), (6, 6)] {
            let mut drafted = State::new(Default::default(), false);
            drafted.record(0, trunk[..pos].iter().copied());
            remember(&mut drafted, pos);
            let (first, used) = drafted.chain(&w, pos as u64, 3, embed, score).unwrap();
            assert_eq!(used, 3);
            let mut early = State::new(Default::default(), false);
            early.record(0, trunk[..pos].iter().copied());
            remember(&mut early, pos);
            let (short, used) = early
                .chain(&w, pos as u64, 3, embed, |x, more| {
                    Ok((score(x, more)?.0, false))
                })
                .unwrap();
            assert_eq!((short, used), ([first[0]; 5], 1));
            let mut single = State::new(Default::default(), false);
            single.record(0, trunk[..pos].iter().copied());
            remember(&mut single, pos);
            assert_eq!(single.chain(&w, pos as u64, 1, embed, score).unwrap(), (short, 1));
            for s in [&mut early, &mut single] {
                assert_eq!(s.cache.checkpoint(), drafted.cache.checkpoint());
                s.record(pos, trunk[pos..pos + keep].iter().copied());
                remember(s, pos + keep);
            }
            assert_eq!([first[3], first[4]], [first[2]; 2]);
            // Six verified rows, of which only the first ones are committed.
            drafted.record(pos, trunk[pos..pos + 6].iter().copied());
            let next = pos + keep;
            drafted.record(next, std::iter::empty());
            remember(&mut drafted, next);

            let mut plain = State::new(Default::default(), false);
            plain.record(0, trunk[..next].iter().copied());
            remember(&mut plain, next);
            assert_eq!((drafted.first, drafted.pending()), (next, 1));
            let expected = plain.chain(&w, next as u64, 2, embed, score).unwrap();
            for s in [&mut drafted, &mut early, &mut single] {
                assert_eq!(s.chain(&w, next as u64, 2, embed, score).unwrap(), expected);
            }
        }
    }

    #[test]
    fn grouped_positions_match_single_positions() {
        let w = weights();
        let mut g = Random(3);
        let tokens: Vec<[f32; H]> = (0..6).map(|_| std::array::from_fn(|_| g.next())).collect();
        let previous: Vec<Residual> = (0..6).map(|_| g.residual()).collect();
        fn check<const N: usize>(w: &Weights, tokens: &[[f32; H]], previous: &[Residual]) {
            let mut caches = [qsa::Cache::default(), qsa::Cache::default()];
            let x = w.inputs(&tokens[..N], &previous[..N]);
            let padded: [&Residual; 6] = std::array::from_fn(|i| &x[i.min(N - 1)]);
            let full = w.attn_mix.mix(&padded);
            let rows: &[Residual; N] = x.as_slice().try_into().unwrap();
            for (old, new) in full.iter().zip(w.attn_mix.mix(rows)) {
                assert!(old.input.map(f32::to_bits) == new.input.map(f32::to_bits));
            }
            w.remember::<N>(&mut caches[0], &x);
            for i in 0..N {
                let one = w.inputs(&tokens[i..=i], &previous[i..=i]);
                assert!(one[0] == x[i]);
                w.remember::<1>(&mut caches[1], &one);
            }
            // The next row reads every key and value.
            let [a, b] = caches.each_mut().map(|c| {
                let mut row = previous[0];
                w.step(c, &mut row, &mut []);
                row
            });
            assert!(a == b);
        }
        check::<2>(&w, &tokens, &previous);
        check::<3>(&w, &tokens, &previous);
        check::<4>(&w, &tokens, &previous);
        check::<5>(&w, &tokens, &previous);
        check::<6>(&w, &tokens, &previous);
    }

    #[test]
    #[ignore = "time MTP context mixing on synthetic weights"]
    fn profile_context_mix() {
        use std::hint::black_box;
        fn measure<const N: usize>(mix: &Mix, x: &[Residual; 6]) {
            let rows: &[Residual; N] = x[..N].try_into().unwrap();
            let padded: [&Residual; 6] = std::array::from_fn(|i| &x[i.min(N - 1)]);
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..32 {
                for i in [round % 2, 1 - round % 2] {
                    let start = Instant::now();
                    for _ in 0..8 {
                        let inputs: [[f32; H]; N] = if i == 0 {
                            let full = mix.mix(black_box(&padded));
                            std::array::from_fn(|j| full[j].input)
                        } else {
                            mix.mix(black_box(rows)).map(|b| b.input)
                        };
                        black_box(inputs);
                    }
                    if round > 0 {
                        samples[i].push(start.elapsed().as_nanos() / 8);
                    }
                }
            }
            let [old, new] = samples.map(|mut v| {
                v.sort_unstable();
                v[v.len() / 2]
            });
            println!("context_mix={N} padded_ns={old} active_ns={new}");
        }
        let mut g = Random(3);
        let mix = g.mix(260);
        let x = std::array::from_fn(|_| g.residual());
        measure::<2>(&mix, &x);
        measure::<3>(&mix, &x);
        measure::<4>(&mix, &x);
        measure::<5>(&mix, &x);
    }

    #[test]
    fn page_scan_keeps_the_first_of_equal_scores() {
        let rows = 3 * DRAFT_PAGE + 5;
        let m = Matrix {
            width: 32,
            rows,
            blocks: (0..rows)
                .map(|i| crate::shared::quant(&[if i % DRAFT_PAGE == 3 { 1. } else { -1. }; 32]))
                .collect(),
        };
        let x = [crate::shared::quant(&[1.; 32])];
        let pages = draft_rows(32, &[32, 96], false).unwrap();
        assert_eq!(best_page(&m.blocks, &x, &pages).unwrap(), 3);
        let id = (3 * DRAFT_PAGE + 3) as u64;
        assert_eq!(best_page(&m.blocks, &x, &pages[2..]).unwrap(), id);
        assert_eq!(scan_pages::<true>(&m.blocks, &x, &pages).unwrap(), (3, 0.));
        let (winner, gap) = scan_pages::<true>(&m.blocks, &x, &pages[2..]).unwrap();
        assert_eq!(winner, id);
        assert!(gap.is_finite() && gap > 0.);
        assert!(best_page(&m.blocks, &x, &[]).is_err());
    }

    #[test]
    fn sparse_scan_matches_explicit_subset() {
        let mut rng = Random(51);
        let weights = rng.matrix(2048, 128, 0.2);
        let history = [65, 65, 66, 95, 96, 99, 127, V as u64, u64::MAX];
        let pages = draft_rows(33, &history, true).unwrap();
        assert_eq!(pages.len(), 4);
        assert_eq!(pages[2].mask, (1 << 31) | 6);
        assert!(draft_rows(V, &history, true).is_none());
        for _ in 0..12 {
            let x = rng.matrix(2048, 1, 0.2);
            let mut scores = [0.; 128];
            assert!(q8::matvec(&weights.blocks, &x.blocks, &mut scores));
            let mut id = 0;
            for i in 1..128 {
                if (i < 64 || history.contains(&(i as u64))) && scores[i] > scores[id] {
                    id = i;
                }
            }
            let runner = (0..128)
                .filter(|&i| i != id && (i < 64 || history.contains(&(i as u64))))
                .map(|i| scores[i])
                .fold(f32::NEG_INFINITY, f32::max);
            let (winner, gap) = scan_pages::<true>(&weights.blocks, &x.blocks, &pages).unwrap();
            assert_eq!(winner, id as u64);
            assert!((gap - (scores[id] - runner)).abs() < 1e-4);
            assert_eq!(
                best_page(&weights.blocks, &x.blocks, &pages).unwrap(),
                id as u64
            );
        }
    }

    #[test]
    #[ignore = "synthetic MTP history scans, release only"]
    fn profile_mtp_sparse_history() {
        let mut rng = Random(123);
        let weights = rng.matrix(H, V, 0.05);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            for len in [956, 4127] {
                let history: Vec<_> = (0..len).map(|i| (i * 7541usize % V) as u64).collect();
                let mut us: [Vec<u128>; 3] = Default::default();
                let mut rows = [0; 3];
                for round in 0..17 {
                    let x = rng.matrix(H, 1, 0.2);
                    let mut ids = [0; 3];
                    for mode in [round % 3, (round + 1) % 3, (round + 2) % 3] {
                        let start = Instant::now();
                        let pages = draft_rows(8192, &history, mode != 0).unwrap();
                        let id = if mode == 2 {
                            let result =
                                scan_pages::<true>(&weights.blocks, &x.blocks, &pages).unwrap();
                            std::hint::black_box(result).0
                        } else {
                            best_page(&weights.blocks, &x.blocks, &pages).unwrap()
                        };
                        ids[mode] = id;
                        let elapsed = start.elapsed().as_micros();
                        assert!(id < 8192 || mode == 0 || history.contains(&id));
                        rows[mode] = pages.iter().map(|p| p.mask.count_ones()).sum::<u32>();
                        if round >= 4 {
                            us[mode].push(elapsed);
                        }
                    }
                    assert_eq!(ids[1], ids[2]);
                }
                let medians = us.map(|mut v| {
                    v.sort_unstable();
                    v[v.len() / 2]
                });
                println!("mtp_history={len} page_sparse_rows={rows:?} median_us={medians:?}");
            }
        });
    }
}
