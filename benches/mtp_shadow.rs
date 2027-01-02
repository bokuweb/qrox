//! Read QROX_MTP_SHADOW=1 diagnostics for exactly one generation from stdin.
//! Token IDs are read only for the optional QROX_SHADOW_COPY_PROMPT analysis.
mod mtp_copy_bound;
#[path = "../src/bin/qrox/rejection.rs"]
mod rejection;
#[path = "../src/bin/qrox/calibration.rs"]
mod calibration;
use std::io::{self, BufRead};

#[derive(Debug, Clone)]
struct Row {
    hits: usize,
    rank: usize,
    prefix: Vec<f32>,
}

fn parse(line: &str, index: usize) -> Row {
    let (meta, scores) = line.split_once(" prefix=[").unwrap();
    let mut fields = meta.split_whitespace();
    let mut field = |name| {
        fields
            .next()
            .unwrap()
            .strip_prefix(name)
            .unwrap()
            .parse::<usize>()
            .unwrap()
    };
    assert_eq!(field("mtp_shadow="), index);
    let depth = field("depth=");
    let hits = field("hits=");
    let rank = field("rank=");
    assert!(fields.next().is_none());
    assert!(rank <= 128 && (rank == 1) == (hits == depth));
    let mut prefix: Vec<f32> = scores
        .strip_suffix(']')
        .unwrap()
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(hits <= depth && (1..=5).contains(&depth) && prefix.len() == 5);
    prefix.truncate(depth);
    assert!(prefix.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(prefix.windows(2).all(|v| v[0] >= v[1]));
    Row { hits, rank, prefix }
}

// Every verification commits a correction or bonus in addition to its hits.
// Finishing a shorter prefix may expose a better draft at the next position.
fn oracle(rows: &[Row], cap: usize) -> usize {
    branch_oracle(rows, cap, 1)
}

// A sibling leaf at the first mismatch can add one correct token. It
// cannot reuse descendants of the rejected parent. Charge no extra time
// for the sibling, so this is only a lower bound on verifier rounds.
fn branch_oracle(rows: &[Row], cap: usize, width: usize) -> usize {
    let mut cost = vec![0; rows.len() + 1];
    for (i, row) in rows.iter().enumerate().rev() {
        let sibling = usize::from((2..=width).contains(&row.rank));
        let hits = (row.hits + sibling).min(cap).min(rows.len() - i - 1);
        cost[i] = 1 + cost[i + 1..=i + 1 + hits].iter().min().unwrap();
    }
    cost[0]
}

// Offline sensitivity only. With hindsight pick a fully accepted prefix,
// charging its measured width. No draft or rollback cost. The ideal case
// supplies every candidate, independent of MTP. Neither is a timed decode.
fn weighted(rows: &[Row], ms: &[f64; 6], cap: usize, ideal: bool) -> f64 {
    weighted_tree(rows, ms, cap, ideal, 1)
}

// Hindsight only. A fork at the first mismatch needs the whole ranked
// sibling set, including the losing top choice. Charge a linear panel of
// that width as a proxy. Never continue down the rejected branch.
fn weighted_tree(rows: &[Row], ms: &[f64; 6], cap: usize, ideal: bool, width: usize) -> f64 {
    let mut cost = vec![0.; rows.len() + 1];
    for (i, row) in rows.iter().enumerate().rev() {
        let limit = if ideal { cap } else { row.hits.min(cap) };
        cost[i] = (0..=limit.min(rows.len() - 1 - i))
            .map(|n| ms[n] + cost[i + n + 1])
            .fold(f64::INFINITY, f64::min);
        let columns = row.hits + row.rank;
        let next = i + row.hits + 2;
        if !ideal && (2..=width).contains(&row.rank) && columns <= cap && next <= rows.len() {
            cost[i] = cost[i].min(ms[columns] + cost[next]);
        }
    }
    cost[0]
}

#[derive(Default, Debug, PartialEq)]
struct Stats {
    passes: usize,
    columns: usize,
    scored: usize,
    accepted: [usize; 5],
    widths: [usize; 6],
    rejected: usize,
}

impl Stats {
    // Every scored token costs a draft, including pruned tails. A sibling
    // uses an existing shortlist but adds a column even when not selected.
    fn cost(&self, widths: &[f64; 6], draft: f64, recovery: f64) -> f64 {
        let verify: f64 = self
            .widths
            .iter()
            .zip(widths)
            .map(|(&n, ms)| n as f64 * ms)
            .sum();
        verify + draft * self.scored as f64 + recovery * self.rejected as f64
    }
}

fn simulate(rows: &[Row], cap: usize, extend: f32, keep: f32) -> Stats {
    simulate_leaf(rows, cap, extend, keep, 0.)
}

// Add only the second ranked child of the root, without descendants.
// No lookahead: the decision uses only the root's shortlist probability.
fn simulate_leaf(rows: &[Row], cap: usize, extend: f32, keep: f32, threshold: f32) -> Stats {
    simulate_policy(rows, cap, extend, keep, threshold, 0.)
}

fn simulate_policy(
    rows: &[Row],
    cap: usize,
    extend: f32,
    keep: f32,
    threshold: f32,
    first: f32,
) -> Stats {
    replay_policy(rows, cap, extend, keep, threshold, first, 0)
}

fn replay_policy(
    rows: &[Row],
    cap: usize,
    extend: f32,
    keep: f32,
    threshold: f32,
    first: f32,
    reject_pct: u8,
) -> Stats {
    replay_feedback(rows, cap, extend, keep, threshold, first, reject_pct, false).0
}

// Count opportunities only at positions the policy actually visits. A short
// verification can visit overlapping prefixes. These are not unique tokens.
fn replay_feedback(
    rows: &[Row],
    cap: usize,
    extend: f32,
    keep: f32,
    threshold: f32,
    first: f32,
    reject_pct: u8,
    calibrate: bool,
) -> (Stats, usize, usize) {
    let mut history = calibration::Calibration::default();
    let (mut missed, mut wasted) = (0, 0);
    let mut rejection = rejection::Rejection::default();
    let mut stats = Stats::default();
    let mut pos = 0;
    while pos < rows.len() {
        let row = &rows[pos];
        let gates = [first, extend, keep];
        let [first, extend, keep] = if calibrate { history.adjust(gates) } else { gates };
        let first = first.max(rejection.take_floor(reject_pct));
        let mut live = 0;
        for &mass in row.prefix.iter().take(cap.min(rows.len() - pos - 1)) {
            stats.scored += 1;
            let minimum = if live == 0 { first } else { keep };
            if mass < minimum {
                break;
            }
            live += 1;
            if mass < extend {
                break;
            }
        }
        stats.passes += 1;
        let fork = live > 0 && live < 5 && row.prefix[0] < threshold;
        let extra = live + usize::from(fork);
        stats.columns += 1 + extra;
        stats.widths[extra] += 1;
        stats.rejected += usize::from(row.hits < live);
        let rescue = fork && row.hits == 0 && row.rank == 2;
        let hits = live.min(row.hits) + usize::from(rescue);
        let available = cap.min(rows.len() - pos - 1);
        if calibrate && available > 0 {
            history.observe(row.prefix[0], row.hits > 0);
        }
        missed += row.hits.min(available).saturating_sub(live);
        wasted += live.saturating_sub(row.hits);
        rejection.verified(live, hits);
        for slot in &mut stats.accepted[..hits] {
            *slot += 1;
        }
        pos += 1 + hits;
    }
    (stats, missed, wasted)
}

// Keep the prefix with the largest expected savings over scalar decoding.
// Already scored drafts are sunk. Later cumulative masses cannot increase.
fn surplus(prefix: &[f32], ms: &[f64; 6], draft: f64, recovery: f64) -> (usize, usize) {
    let mut best = 0.;
    let mut live = 0;
    let mut scored = 0;
    let mut sum = 0.;
    for &mass in prefix {
        scored += 1;
        let p = f64::from(mass);
        sum += p;
        let gain = |end: usize| {
            let extra = (end - scored) as f64;
            ms[0] * (sum + extra * p) - (ms[end] - ms[0]) - recovery * (1. - p) - draft * extra
        };
        if gain(scored) > best {
            best = gain(scored);
            live = scored;
        }
        if !(scored + 1..=prefix.len()).any(|end| gain(end) > best) {
            break;
        }
    }
    (live, scored)
}

fn replay_surplus(rows: &[Row], ms: &[f64; 6], draft: f64, recovery: f64, budget: f64) -> Stats {
    let mut s = Stats::default();
    let mut pos = 0;
    let mut balance = budget * ms[0];
    while pos < rows.len() {
        if balance <= 0. {
            s.passes += rows.len() - pos;
            s.columns += rows.len() - pos;
            s.widths[0] += rows.len() - pos;
            break;
        }
        let row = &rows[pos];
        let cap = row.prefix.len().min(rows.len() - pos - 1);
        let (live, scored) = surplus(&row.prefix[..cap], ms, draft, recovery);
        let hits = live.min(row.hits);
        let rejected = usize::from(hits < live);
        s.scored += scored;
        s.passes += 1;
        s.columns += live + 1;
        s.widths[live] += 1;
        s.rejected += rejected;
        for n in &mut s.accepted[..hits] {
            *n += 1;
        }
        balance += ms[0] * (1 + hits) as f64
            - ms[live]
            - draft * scored as f64
            - recovery * rejected as f64;
        pos += hits + 1;
    }
    s
}

#[test]
fn surplus_accounts_for_pruning_and_nonuniform_widths() {
    let ms = [10., 19., 20., 39., 48., 57.];
    assert_eq!(surplus(&[0.8, 0.8], &ms, 1., 0.), (2, 2));
    assert_eq!(surplus(&[0.8, 0.8], &ms, 7., 0.), (0, 1));
    assert_eq!(surplus(&[1., 0.01], &ms, 1., 0.), (1, 2));
    assert_eq!(surplus(&[], &ms, 1., 0.), (0, 0));
    let rows = (0..5)
        .map(|_| Row {
            hits: 0,
            rank: 2,
            prefix: vec![1.; 5],
        })
        .collect::<Vec<_>>();
    let s = replay_surplus(&rows, &ms, 1., 2., 1.);
    assert_eq!(s.widths, [4, 0, 1, 0, 0, 0]);
    assert_eq!(s.cost(&ms, 1., 2.), 64.);
}

// Tune only on the calibration trace. Replay the chosen thresholds unchanged
// on held-out prompts. The final bonus and discarded draft steps still count.
fn tune_tail(
    rows: &[Row],
    first: u8,
    widths: &[f64; 6],
    draft: f64,
    recovery: f64,
) -> (f64, u8, u8) {
    let mut best = (f64::INFINITY, 95, 80);
    for extend in (50..=100u8).step_by(5) {
        for keep in (30..=extend.min(95)).step_by(5) {
            let stats = simulate_policy(
                rows,
                5,
                f32::from(extend) / 100.,
                f32::from(keep) / 100.,
                0.,
                f32::from(first) / 100.,
            );
            let cost = stats.cost(widths, draft, recovery);
            // Break cost ties in favor of higher thresholds.
            if cost <= best.0 {
                best = (cost, extend, keep);
            }
        }
    }
    best
}

#[derive(Debug)]
struct Probe {
    covered: bool,
    ranks: [usize; 6],
}

fn parse_probe(line: &str, index: usize) -> Probe {
    let (meta, ranks) = line.split_once(" ranks=[").unwrap();
    let covered = meta
        .strip_prefix(&format!("mtp_delta={index} covered="))
        .unwrap()
        .parse::<bool>()
        .unwrap();
    let ranks: [usize; 6] = ranks
        .strip_suffix(']')
        .unwrap()
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(ranks.iter().all(|&r| r <= 128 && (covered || r == 0)));
    assert!(index != 0 || ranks.iter().all(|&r| r == ranks[0]));
    Probe { covered, ranks }
}

// A one-token draft that hits advances two positions. The skipped draft
// is unavailable, so only use the previous residual after a rejection.
fn correction_rounds(probes: &[Probe], scale: usize) -> usize {
    let (mut pos, mut rounds, mut rejected) = (0, 0, false);
    while pos < probes.len() {
        let hit = probes[pos].ranks[if rejected { scale } else { 0 }] == 1;
        rejected = !hit;
        pos += 1 + usize::from(hit);
        rounds += 1;
    }
    rounds
}

fn report_probes(rows: &[Row], probes: &[Probe]) {
    assert_eq!(rows.len(), probes.len());
    for (row, p) in rows.iter().zip(probes) {
        assert_eq!(p.ranks[0], if row.hits > 0 { 1 } else { row.rank });
    }
    let absent = probes.iter().filter(|p| !p.covered).count();
    let dropped = probes
        .iter()
        .filter(|p| p.covered && p.ranks[0] == 0)
        .count();
    let lower = probes.iter().filter(|p| p.ranks[0] > 1).count();
    println!(
        "positions={} outside_scan={absent} outside_shortlist={dropped} lower_rank={lower}",
        rows.len()
    );
    for (i, scale) in [0., -0.25, 0.125, 0.25, 0.5, 1.].iter().enumerate() {
        let hits = probes.iter().filter(|p| p.ranks[i] == 1).count();
        let gained = probes
            .iter()
            .filter(|p| p.ranks[i] == 1 && p.ranks[0] != 1)
            .count();
        let lost = probes
            .iter()
            .filter(|p| p.ranks[i] != 1 && p.ranks[0] == 1)
            .count();
        let rounds = correction_rounds(probes, i);
        println!("delta_scale={scale} hits={hits} gained={gained} lost={lost} cap1_reset_rounds={rounds}");
    }
}

struct Recycle {
    hits: [usize; 5],
    rows: [usize; 5],
}

fn parse_recycle(line: &str, index: usize) -> Recycle {
    let (hits, rows) = line
        .strip_prefix(&format!("mtp_recycle={index} hits=["))
        .unwrap()
        .strip_suffix(']')
        .unwrap()
        .split_once("] rows=[")
        .unwrap();
    let array = |s: &str| -> [usize; 5] {
        s.split(", ")
            .map(|n| n.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    };
    let hits = array(hits);
    let rows = array(rows);
    assert!(hits.iter().all(|&h| h <= 1));
    assert!(rows.is_sorted() && rows[0] > 0 && rows[4] == 248320);
    Recycle { hits, rows }
}

// One proposal plus a bonus on a hit. Each parent, including the bonus,
// has already been verified before the next draft starts.
fn recycle_cost(trace: &[Recycle], mode: usize) -> (usize, usize) {
    let mut pos = 0;
    let mut passes = 0;
    let mut rows = 0;
    while pos < trace.len() {
        rows += trace[pos].rows[mode];
        passes += 1;
        pos += 1 + trace[pos].hits[mode];
    }
    (passes, rows)
}

// Count every possible start independently, including overlapping windows.
// The fourth prediction is paid even when both extra rows are discarded.
fn weak_third(rows: &[Row], child_floor: f32) -> (usize, [usize; 3]) {
    let mut probes = 0;
    let mut extra_hits = [0; 3];
    for row in rows {
        let [_, pair, third, fourth, ..] = row.prefix.as_slice() else {
            continue;
        };
        if *pair < 0.95 || !(0.20..0.75).contains(third) {
            continue;
        }
        probes += 1;
        if *fourth >= child_floor * third {
            extra_hits[row.hits.saturating_sub(2).min(2)] += 1;
        }
    }
    (probes, extra_hits)
}

// When the first proposal is weak, verify only the runner-up.
// Descendants of the displaced token cannot be reused.
fn swap_weak(rows: &[Row], floor: f32) -> Vec<Row> {
    let mut changed = rows.to_vec();
    for row in &mut changed {
        if row.prefix[0] < floor {
            row.prefix.truncate(1);
            row.hits = usize::from(row.hits == 0 && row.rank == 2);
            row.rank = if row.hits == 1 { 1 } else { 0 };
        }
    }
    changed
}

#[test]
fn swapped_first_discards_old_descendants() {
    let row = |hits, rank| Row { hits, rank, prefix: vec![0.15, 0.1] };
    let swapped = swap_weak(&[row(1, 2), row(0, 2), row(0, 0)], 0.2);
    assert_eq!(swapped.iter().map(|r| r.hits).collect::<Vec<_>>(), [0, 1, 0]);
    assert!(swapped.iter().all(|r| r.prefix.len() == 1));
}

fn main() {
    let mut copy = std::env::var_os("QROX_SHADOW_COPY_PROMPT").map(mtp_copy_bound::Trace::new);
    let mut recycled = vec![];
    let mut probes = vec![];
    let mut rows = vec![];
    for line in io::stdin().lock().lines().map(Result::unwrap) {
        if let Some(trace) = &mut copy {
            trace.read(&line);
        }
        if line.starts_with("mtp_recycle=") {
            recycled.push(parse_recycle(&line, recycled.len()));
        } else if line.starts_with("mtp_delta=") {
            probes.push(parse_probe(&line, probes.len()));
        } else if line.starts_with("mtp_shadow=") {
            rows.push(parse(&line, rows.len()));
        }
    }
    assert!(!rows.is_empty());
    if !recycled.is_empty() || std::env::var("QROX_MTP_SHADOW_RECYCLE").as_deref() == Ok("1") {
        assert_eq!(recycled.len(), rows.len());
        for (r, s) in recycled.iter().zip(&rows) {
            assert_eq!(r.hits[0] == 1, s.hits > 0);
        }
        for (mode, name) in ["base", "last1", "last4", "last8", "full"]
            .iter()
            .enumerate()
        {
            let hits: usize = recycled.iter().map(|r| r.hits[mode]).sum();
            let (passes, scanned) = recycle_cost(&recycled, mode);
            println!(
                "recycle={name} hits={hits}/{} passes={passes} scanned={scanned}",
                rows.len()
            );
        }
    }
    if !probes.is_empty() || std::env::var("QROX_MTP_SHADOW_DELTA").as_deref() == Ok("1") {
        report_probes(&rows, &probes);
    }
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.prefix.len(), 5.min(rows.len() - i));
    }
    if let Some(trace) = copy {
        trace.report(&rows);
    }
    for pct in [0, 10, 20, 30, 40] {
        let floor = pct as f32 / 100.;
        let swapped = swap_weak(&rows, floor);
        for (policy, input, first) in [
            ("swap", swapped.as_slice(), 0.),
            ("skip", rows.as_slice(), floor),
        ] {
            let stats = simulate_policy(input, 5, 0.8, 0.7, 0., first);
            println!("weak_first={pct} policy={policy} passes={} drafts={} rejected={} widths={:?}",
                stats.passes, stats.scored, stats.rejected, stats.widths);
        }
    }
    for pct in [0, 85, 95, 99] {
        let (probes, [zero, one, two]) = weak_third(&rows, pct as f32 / 100.);
        println!(
            "weak_third_all_starts child_pct={pct} probes={probes} extra_hits=[{zero},{one},{two}]"
        );
    }
    for width in [2, 4, 8, 128] {
        let recovered = rows
            .iter()
            .filter(|r| r.hits == 0 && (2..=width).contains(&r.rank))
            .count();
        println!(
            "width={width} recovered_first={recovered} leaf_min_passes={}",
            branch_oracle(&rows, 5, width)
        );
    }
    let tune = std::env::var("QROX_SHADOW_TUNE").as_deref() == Ok("1");
    let replay = std::env::var("QROX_SHADOW_REPLAY").ok();
    if tune || replay.is_some() {
        assert!(
            std::env::var_os("QROX_SHADOW_WIDTH_MS").is_some()
                && std::env::var_os("QROX_SHADOW_COST_MS").is_some(),
            "calibration and replay require width and draft/recovery costs"
        );
    }
    if let Some(arg) = std::env::var_os("QROX_SHADOW_WIDTH_MS") {
        let ms: [f64; 6] = arg
            .to_str()
            .unwrap()
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .expect("expected six timings for widths 1..6");
        assert!(ms.iter().all(|v| v.is_finite() && *v > 0.));
        if let Ok(costs) = std::env::var("QROX_SHADOW_COST_MS") {
            let (draft, recovery) = costs.split_once(',').expect("draft,recovery");
            let [draft, recovery] = [draft, recovery].map(|s| s.parse::<f64>().unwrap());
            assert!([draft, recovery].iter().all(|x| x.is_finite() && *x >= 0.));
            for budget in [0., 0.5, 1., f64::INFINITY] {
                let stats = replay_surplus(&rows, &ms, draft, recovery, budget);
                let cost = stats.cost(&ms, draft, recovery);
                println!("surplus_budget={budget} simulated_ms={cost:.2} {stats:?}");
            }
            if tune {
                let (cost, extend, keep, first) = (0..=100)
                    .step_by(5)
                    .map(|first| {
                        let (cost, extend, keep) = tune_tail(&rows, first, &ms, draft, recovery);
                        (cost, extend, keep, first)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap();
                println!("calibration_cap=5 first={first} extend={extend} keep={keep} simulated_ms={cost:.2}");
            }
            if let Some(pair) = replay {
                let [first, extend, keep]: [u8; 3] = pair
                    .split(',')
                    .map(|s| s.parse().unwrap())
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("first,extend,keep");
                assert!(first <= 100);
                assert!(keep <= extend && (1..=100).contains(&extend));
                let reject_pct =
                    std::env::var("QROX_MTP_REJECT_PCT").map_or(0, |s| s.parse::<u8>().unwrap());
                assert!(reject_pct <= 100);
                for calibrate in [false, true] {
                    let (stats, missed, wasted) = replay_feedback(
                        &rows, 5, f32::from(extend) / 100., f32::from(keep) / 100.,
                        0., f32::from(first) / 100., reject_pct, calibrate,
                    );
                    let cost = stats.cost(&ms, draft, recovery);
                    let label = if calibrate { "feedback_cap" } else { "tail_cap" };
                    println!("{label}=5 first={first} extend={extend} keep={keep} simulated_ms={cost:.2} reject_pct={reject_pct} {stats:?} missed={missed} wasted={wasted}");
                }
            }
            for (cap, fork) in [(0, 0), (1, 0), (2, 0), (2, 75), (3, 0), (4, 0), (5, 0)] {
                let stats = simulate_leaf(&rows, cap, 0.95, 0.80, fork as f32 / 100.);
                let cost = stats.cost(&ms, draft, recovery);
                println!("online_cap={cap} fork_pct={fork} simulated_ms={cost:.2} widths={:?} scored={} rejected={}", stats.widths, stats.scored, stats.rejected);
            }
        }
        for width in 1..=5 {
            let proxy = weighted_tree(&rows, &ms, 5, false, width);
            println!("hindsight_siblings={width} panel_proxy_ms={proxy:.2}");
        }
        for cap in 1..=5 {
            let mtp = weighted(&rows, &ms, cap, false);
            let ideal = weighted(&rows, &ms, cap, true);
            println!("simulated_cap={cap} hindsight_ms={mtp:.2} perfect_draft_ms={ideal:.2}");
        }
    }
    for pct in [0, 50, 75, 90, 100] {
        let stats = simulate_leaf(&rows, 2, 0.95, 0.80, pct as f32 / 100.);
        println!("root_fork_below={pct} {stats:?}");
    }
    for cap in 1..=5 {
        let hits = rows.iter().filter(|r| r.hits >= cap).count();
        println!(
            "depth={cap} hits={hits} eligible={} min_passes={}",
            rows.len().saturating_sub(cap - 1),
            oracle(&rows, cap)
        );
        for (extend, keep) in [(95, 80), (80, 60), (60, 40), (0, 0)] {
            let stats = simulate(&rows, cap, extend as f32 / 100., keep as f32 / 100.);
            println!("cap={cap} extend={extend} keep={keep} {stats:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_filter_charges_failed_probes_and_caps_at_four() {
        let row = |hits, prefix| Row {
            hits,
            rank: 0,
            prefix,
        };
        let rows = [
            row(0, vec![1., 0.95, 0.20, 0.19]),
            row(2, vec![1., 0.97, 0.50, 0.40]),
            row(3, vec![1., 0.97, 0.50, 0.49]),
            row(5, vec![1., 0.97, 0.50, 0.49, 0.47]),
            row(4, vec![1., 0.97, 0.75, 0.74]),
            row(3, vec![1., 0.97, 0.50]),
        ];
        assert_eq!(weak_third(&rows, 0.), (4, [2, 1, 1]));
        assert_eq!(weak_third(&rows, 0.95), (4, [1, 1, 1]));
    }

    #[test]
    fn recycle_counts_only_visited_parents() {
        let trace: Vec<_> = [1, 0, 1, 0, 0]
            .into_iter()
            .map(|h| Recycle {
                hits: [h; 5],
                rows: [10; 5],
            })
            .collect();
        assert_eq!(recycle_cost(&trace, 1), (3, 30));
        assert_eq!(recycle_cost(&trace[..3], 4), (2, 20));
    }

    #[test]
    fn skip_correction_after_bonus() {
        let probes = [false, true, true, true, true].map(|hit| Probe {
            covered: true,
            ranks: [0, usize::from(hit), 0, 0, 0, 0],
        });
        assert_eq!(correction_rounds(&probes, 0), 5);
        assert_eq!(correction_rounds(&probes, 1), 4);
    }

    #[test]
    fn first_match_can_precede_a_later_miss() {
        let row = parse(
            "mtp_shadow=0 depth=2 hits=1 rank=3 prefix=[1, 0, 0, 0, 0]",
            0,
        );
        let probe = parse_probe("mtp_delta=0 covered=true ranks=[1, 1, 1, 1, 1, 1]", 0);
        report_probes(&[row], &[probe]);
    }

    #[test]
    #[should_panic]
    fn reject_impossible_hit() {
        parse_probe("mtp_delta=1 covered=false ranks=[0, 0, 0, 1, 0, 0]", 1);
    }

    fn rows(hits: &[usize]) -> Vec<Row> {
        hits.iter()
            .enumerate()
            .map(|(i, &matched)| Row {
                hits: matched,
                rank: 0,
                prefix: vec![1.; 5.min(hits.len() - i)],
            })
            .collect()
    }

    #[test]
    fn feedback_charges_scalar_bypass_and_learns_only_after_verification() {
        // First proposal misses at .72, raising the .70 floor to .76.
        // The second would hit at .74 but is bypassed. Its label lowers
        // the next floor to .7383, so the third .74 is verified.
        let mut trace = rows(&[0, 1, 1, 0]);
        for (r, mass) in trace.iter_mut().zip([0.72, 0.74, 0.74]) {
            r.prefix.fill(mass);
        }
        let (stats, missed, wasted) = replay_feedback(&trace, 5, 0.8, 0.7, 0., 0.7, 0, true);
        assert_eq!(stats.widths, [1, 2, 0, 0, 0, 0]);
        assert_eq!((stats.scored, stats.rejected, missed, wasted), (3, 1, 1, 1));
        assert_eq!(stats.cost(&[10., 15., 20., 25., 30., 35.], 2., 1.), 47.);
    }

    #[test]
    fn sibling_panel_pays_for_losers_and_stops_after_the_bonus() {
        let ms = [10., 14., 17., 19., 21., 23.];
        let mut trace = rows(&[1, 0, 0, 0]);
        trace[0].rank = 2;
        assert_eq!(weighted_tree(&trace, &ms, 5, false, 1), 34.);
        assert_eq!(weighted_tree(&trace, &ms, 2, false, 2), 34.);
        assert_eq!(weighted_tree(&trace, &ms, 5, false, 2), 29.);
        trace[0].rank = 3;
        assert_eq!(weighted_tree(&trace, &ms, 5, false, 2), 34.);
        assert_eq!(weighted_tree(&trace, &ms, 5, false, 3), 31.);
        trace[0].rank = 0;
        assert_eq!(weighted_tree(&trace, &ms, 5, false, 5), 34.);
    }

    #[test]
    fn reject_then_bypass_then_retry() {
        let mut trace = rows(&[0, 0, 1, 0]);
        for r in &mut trace {
            r.prefix = vec![0.4];
        }
        let stats = replay_policy(&trace, 5, 0.95, 0.55, 0., 0., 50);
        assert_eq!((stats.scored, stats.columns, stats.rejected), (3, 5, 1));
        assert_eq!(stats.accepted[0], 1);
    }

    #[test]
    fn bypass_charges_draft_and_scalar_even_on_a_would_be_hit() {
        let mut trace = rows(&[1, 0]);
        trace[0].prefix = vec![0.49];
        let stats = simulate_policy(&trace, 5, 0.95, 0.55, 0., 0.50);
        assert_eq!((stats.scored, stats.columns, stats.rejected), (1, 2, 0));
        assert_eq!(stats.cost(&[10., 14., 19., 23., 26., 29.], 2., 1.), 22.);
    }

    #[test]
    fn calibration_charges_pruned_draft_without_charging_an_extra_column() {
        let mut trace = rows(&[2, 0, 0]);
        trace[0].prefix = vec![0.97, 0.57, 0.1];
        let (cost, extend, keep) = tune_tail(&trace, 0, &[10., 14., 19., 23., 26., 29.], 2., 1.);
        assert_eq!((cost, extend, keep), (23., 95, 55));
        let (cost, _, _) = tune_tail(&trace, 0, &[10., 14., 30., 40., 50., 60.], 2., 1.);
        assert_eq!(cost, 26.);
    }

    #[test]
    fn weighted_accepts_shorter_steps_and_charges_final_token() {
        let trace = rows(&[0, 2, 1, 0, 0]);
        let costs = [10., 12., 24., 55., 60., 65.];
        assert_eq!(weighted(&trace, &costs, 0, false), 50.);
        assert_eq!(weighted(&trace, &costs, 5, false), 42.);
        assert_eq!(weighted(&trace, &costs, 5, true), 34.);
        assert_eq!(
            weighted(&trace, &[1.; 6], 5, false),
            oracle(&trace, 5) as f64
        );
    }

    #[test]
    fn replay_charges_pruned_drafts_and_rejected_rounds() {
        let mut trace = rows(&[0, 1, 0]);
        trace[0].prefix = vec![0.97, 0.25, 0.1];
        let stats = simulate(&trace, 2, 0.95, 0.80);
        assert_eq!(stats.scored, 3);
        assert_eq!(stats.rejected, 1);
        assert_eq!(stats.cost(&[10., 14., 19., 23., 26., 29.], 2., 1.), 35.);
        assert_eq!(simulate(&trace, 0, 0., 0.).cost(&[10.; 6], 2., 1.), 30.);
    }

    #[test]
    fn shorter_prefix_can_win() {
        let trace = rows(&[1, 3, 0, 0, 0]);
        assert_eq!(oracle(&trace, 5), 2);
        assert_eq!(simulate(&trace, 5, 0., 0.).passes, 4);
        assert_eq!(oracle(&trace, 0), 5);
    }

    #[test]
    fn pruned_score_and_final_bonus() {
        let mut trace = rows(&[2, 1, 1]);
        trace[0].prefix = vec![0.96, 0.79, 0.7];
        assert_eq!(
            simulate(&trace, 5, 0.95, 0.8),
            Stats {
                passes: 2,
                columns: 3,
                scored: 2,
                accepted: [1, 0, 0, 0, 0],
                widths: [1, 1, 0, 0, 0, 0],
                rejected: 0,
            }
        );
        assert_eq!(simulate(&trace, 5, 0., 0.).passes, 1);
    }

    #[test]
    fn fork_uses_only_the_score_and_pays_even_on_a_miss() {
        let mut trace = rows(&[0, 0, 0]);
        trace[0].rank = 2;
        trace[0].prefix.fill(0.4);
        let saved = simulate_leaf(&trace, 2, 0.95, 0.8, 0.5);
        assert_eq!((saved.passes, saved.columns, saved.accepted[0]), (2, 4, 1));
        trace[0].rank = 3;
        let missed = simulate_leaf(&trace, 2, 0.95, 0.8, 0.5);
        assert_eq!(
            (missed.passes, missed.columns, missed.accepted[0]),
            (3, 6, 0)
        );
        assert_eq!(simulate_leaf(&trace, 2, 0.95, 0.8, 0.4).columns, 5);
    }

    #[test]
    fn sibling_cannot_reuse_rejected_descendants() {
        let mut trace = rows(&[0, 0, 0, 0]);
        trace[0].rank = 2;
        assert_eq!(branch_oracle(&trace, 5, 2), 3);
        assert_eq!(branch_oracle(&trace, 5, 1), 4);
        trace[0].rank = 0;
        assert_eq!(branch_oracle(&trace, 5, 128), 4);
    }

    #[test]
    #[should_panic]
    fn rejects_increasing_mass() {
        parse(
            "mtp_shadow=0 depth=2 hits=1 rank=2 prefix=[0.1, 0.2, 0, 0, 0]",
            0,
        );
    }
}
