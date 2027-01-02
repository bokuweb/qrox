//! Offline accounting for a profiled Qwen4 MTP decode with a 2-bit draft head.
//! Charge each fixed target matrix once per verification, even on rejection.
//! These are logical weights, not measured DRAM reads or latency.
use crate::gguf::Index;
use std::{env, fs, io::BufReader};

fn row<'a>(log: &'a str, key: &str) -> &'a str {
    let mut lines = log.lines().filter(|l| l.starts_with(key));
    let line = lines.next().unwrap_or_else(|| panic!("missing {key}"));
    assert!(lines.next().is_none(), "multiple {key} runs");
    line
}

fn number(line: &str, name: &str) -> u64 {
    line.split_whitespace()
        .filter_map(|field| field.split_once('='))
        .find(|(k, _)| *k == name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .1
        .parse()
        .unwrap()
}

#[derive(Debug, PartialEq)]
struct Reads {
    fixed: u64,
    experts: u64,
    rejected: u64,
    // If the very first proposal is wrong, a scalar decode would have
    // committed the same token. This is the best possible saving from
    // suppressing just those verifications, with no change to future starts.
    first_miss_bytes: u64,
    first_misses: u64,
    draft_head: u64,
    serial: u64,
    // Each cut replaces complete rounds below the threshold with serial steps.
    // Keep the draft head charge and the next round's starting position unchanged.
    cut_delta: [i64; 4],
}

fn measure(log: &str, groups: [u64; 6]) -> Reads {
    let fixed = groups[..5].iter().sum::<u64>();
    let expert = groups[5] / 256 * 8;
    let serial = fixed + expert;
    let summary = row(log, "mtp_expert_traffic_calls=");
    let calls = number(summary, "mtp_expert_traffic_calls");
    let experts = number(summary, "unique_bytes");
    let rejected = number(summary, "discarded_bytes");
    let committed = row(log, "mtp_committed=");
    assert_eq!(number(committed, "mtp_replayed"), 0);
    let kept = number(committed, "mtp_committed");
    let mut totals = [0; 4];
    let (mut first_misses, mut first_miss_bytes) = (0, 0);
    let mut cut_delta = [0; 4];
    for line in log.lines().filter(|l| l.starts_with("mtp_routes=")) {
        let n = number(line, "kept");
        let width = number(line, "mtp_routes");
        let bytes = number(line, "unique_bytes");
        let discarded = number(line, "discarded_bytes");
        assert!((1..=width).contains(&n) && width <= 6);
        assert_eq!(number(line, "row_bytes"), expert);
        assert!((expert..=n * expert).contains(&(bytes - discarded)));
        assert!(discarded <= (width - n) * expert);
        if n == 1 && width > 1 {
            assert_eq!(bytes, expert + discarded);
            first_misses += 1;
            first_miss_bytes += discarded;
        }
        for (delta, pct) in cut_delta.iter_mut().zip([50, 70, 80, 90]) {
            if number(line, "first_pct") < pct {
                *delta += (n * serial) as i64 - (fixed + bytes) as i64;
            }
        }
        for (sum, v) in totals.iter_mut().zip([1, n, bytes, discarded]) {
            *sum += v;
        }
    }
    assert_eq!(totals, [calls, kept, experts, rejected]);
    let pack = row(log, "mtp_coarse_pack_ms=");
    assert_eq!(number(pack, "mtp_coarse_bits"), 2);
    assert_eq!(
        number(row(log, "mtp_expanded_steps="), "mtp_expanded_steps"),
        0
    );
    let stats = row(log, "mtp_coarse_columns=");
    assert_eq!(number(stats, "full_scans"), 0);
    let v = super::mtp::V as u64;
    let packed = number(pack, "mtp_coarse_bytes");
    assert_eq!((packed % v, groups[0] % v), (0, 0));
    let draft_head = number(row(log, "mtp_head_rows="), "mtp_head_rows") * (packed / v)
        + number(stats, "rescored_rows") * (groups[0] / v);
    Reads {
        fixed: calls * fixed,
        experts,
        rejected,
        first_miss_bytes,
        first_misses,
        draft_head,
        serial: kept * serial,
        cut_delta,
    }
}

// Verification totals alone exclude scalar bypasses and the final singleton.
// Decode starts after the first token and must cover every remaining position.
fn scalar_steps(log: &str) -> u64 {
    let timing = row(log, "threads=");
    assert_eq!(number(timing, "batch"), 1);
    let decode = number(timing, "predicted").checked_sub(1).unwrap();
    let kept = number(row(log, "mtp_committed="), "mtp_committed");
    let skipped = number(row(log, "mtp_first_bypassed="), "mtp_first_bypassed");
    let calls = number(row(log, "mtp_calls="), "mtp_calls");
    let verified = number(
        row(log, "mtp_expert_traffic_calls="),
        "mtp_expert_traffic_calls",
    );
    assert_eq!(calls, verified + skipped);
    let scalar = decode.checked_sub(kept).unwrap();
    assert!(
        scalar == skipped || scalar == skipped + 1,
        "unexplained scalar positions"
    );
    scalar
}

// Estimate logical matrix traffic, not physical bandwidth. The draft trunk
// and KV cache are outside this accounting. Never charge prefill to decode.
fn decode_rates(predicted: u64, target: u64, draft_head: u64, goal: f64) -> (f64, f64) {
    assert!(predicted > 1 && goal.is_finite() && goal > 0.);
    let gb = (target as f64 + draft_head as f64) / 1e9;
    let per_token = gb / (predicted - 1) as f64;
    (per_token, per_token * goal)
}

// Hold the verification boundaries fixed. Removing every discarded expert
// and even the draft head cannot remove the fixed matrices or the first
// expert row of each call. These are byte ratios, never speed predictions.
fn traffic_ratios(
    baseline: u64,
    target: u64,
    head: u64,
    rejected: u64,
    calls: u64,
    serial: u64,
) -> [f64; 3] {
    let floor = calls.checked_mul(serial).unwrap();
    let useful = target.checked_sub(rejected).unwrap();
    assert!(floor > 0 && floor <= useful && useful <= baseline);
    [target.checked_add(head).unwrap(), useful, floor].map(|bytes| baseline as f64 / bytes as f64)
}

#[test]
fn traffic_floor_counts_terminal_singleton_and_keeps_one_expert_row() {
    // Two verifications plus one terminal scalar for six decoded tokens.
    assert_eq!(traffic_ratios(600, 460, 40, 60, 3, 100), [1.2, 1.5, 2.0]);
}

#[test]
fn logical_rate_excludes_prefill_and_includes_draft_head() {
    assert_eq!(
        decode_rates(5, 7_000_000_000, 1_000_000_000, 150.),
        (2., 300.)
    );
}

#[test]
fn scalar_steps_charge_bypasses_and_terminal_token() {
    for tail in [0, 1] {
        let log = format!(
            "threads=4 batch=1 predicted={}
mtp_committed=7
mtp_first_bypassed=2
mtp_calls=6
mtp_expert_traffic_calls=4",
            10 + tail
        );
        assert_eq!(scalar_steps(&log), 2 + tail);
    }
}

#[test]
#[should_panic(expected = "unexplained scalar positions")]
fn missing_verification_is_not_a_terminal_token() {
    scalar_steps(
        "threads=4 batch=1 predicted=10
mtp_committed=7
mtp_first_bypassed=0
mtp_calls=4
mtp_expert_traffic_calls=4",
    );
}

fn target_groups() -> [u64; 6] {
    let mut groups = [0u64; 6];
    for path in env::split_paths(&env::var_os("QROX_TARGET_SHARDS").unwrap()) {
        let idx = Index::scan(&mut BufReader::new(fs::File::open(path).unwrap())).unwrap();
        for (sum, bytes) in groups.iter_mut().zip(idx.target_matrices()) {
            *sum += bytes;
        }
    }
    assert!(groups.iter().all(|&n| n > 0));
    groups
}

#[test]
#[ignore = "requires QROX_TARGET_SHARDS and QROX_MTP_READ_LOGS"]
fn profile_mtp_reads() {
    let groups = target_groups();
    for path in env::split_paths(&env::var_os("QROX_MTP_READ_LOGS").unwrap()) {
        let log = fs::read_to_string(&path).unwrap();
        if env::var_os("QROX_MTP_READ_ROUNDS").is_none() {
            let r = measure(&log, groups);
            eprintln!("{} {r:?}", path.display());
            continue;
        }
        // The coarse vocabulary is packed once and shared across rounds.
        let pack = row(&log, "mtp_coarse_pack_ms=");
        let serial = groups[..5].iter().sum::<u64>() + groups[5] / 256 * 8;
        let mut reference = None;
        for (i, run) in log.split("\nmtp_draft=").skip(1).enumerate() {
            let ids = row(run, "seq=0 ids=");
            assert_eq!(*reference.get_or_insert(ids), ids);
            let scalar = scalar_steps(run);
            let input = run.replace(pack, "");
            let r = measure(&format!("{pack}\n{input}"), groups);
            let target = r.fixed + r.experts + scalar * serial;
            let baseline = r.serial + scalar * serial;
            if let Ok(value) = env::var("QROX_MTP_GOAL_TPS") {
                let goal: f64 = value.parse().expect("invalid QROX_MTP_GOAL_TPS");
                let predicted = number(row(run, "threads="), "predicted");
                let calls = number(
                    row(run, "mtp_expert_traffic_calls="),
                    "mtp_expert_traffic_calls",
                ) + scalar;
                let [actual, no_waste, shared] =
                    traffic_ratios(baseline, target, r.draft_head, r.rejected, calls, serial);
                eprintln!(
                    "{} round={} target_calls={calls} serial_byte_ratio={actual:.4} no_reject_or_head_ratio={no_waste:.4} perfect_sharing_ratio={shared:.4}",
                    path.display(),
                    i + 1
                );
                let (gb, rate) = decode_rates(predicted, target, r.draft_head, goal);
                eprintln!(
                    "{} round={} logical_gb_per_token={gb:.4} goal_tps={goal} logical_goal_gb_s={rate:.2}",
                    path.display(),
                    i + 1
                );
            }
            eprintln!(
                "{} round={} scalar={scalar} target={target} baseline={baseline} {r:?}",
                path.display(),
                i + 1
            );
        }
        assert!(reference.is_some(), "missing MTP rounds");
    }
}

#[test]
fn read_budget_keeps_rejected_experts_and_charges_rescoring() {
    let v = super::mtp::V as u64;
    let log = format!(
        "mtp_routes=2 first_pct=49 kept=1 row_bytes=8 unique_bytes=14 discarded_bytes=6
mtp_routes=3 first_pct=70 kept=2 row_bytes=8 unique_bytes=13 discarded_bytes=3
mtp_expert_traffic_calls=2 unique_bytes=27 discarded_bytes=9
mtp_committed=3 mtp_replayed=0
mtp_coarse_pack_ms=0 mtp_coarse_bits=2 mtp_coarse_bytes={v}
mtp_expanded_steps=0
mtp_head_rows=100
mtp_coarse_columns=2 rescored_rows=4 full_scans=0"
    );
    let fixed = 2 * v + 4;
    let r = measure(&log, [2 * v, 1, 1, 1, 1, 256]);
    assert_eq!(
        r,
        Reads {
            fixed: 2 * fixed,
            experts: 27,
            rejected: 9,
            first_misses: 1,
            first_miss_bytes: 6,
            draft_head: 108,
            serial: 3 * (fixed + 8),
            cut_delta: [-6, -6, fixed as i64 - 3, fixed as i64 - 3]
        }
    );
}

#[test]
#[should_panic(expected = "multiple mtp_committed=")]
fn read_budget_rejects_mixed_runs() {
    row("mtp_committed=3\nmtp_committed=4", "mtp_committed=");
}

// Decode positions, excluding the token returned by prefill. Compare whole
// observed verifications only: a rejected suffix still costs its full union.
// This oracle may cross policy histories and is never used to generate tokens.
#[derive(Clone, Copy, Debug)]
struct Edge {
    width: usize,
    kept: usize,
    bytes: u64,
    discarded: u64,
}

fn observed_edges(run: &str, fixed: u64, serial: u64) -> Vec<Edge> {
    let mut edges = Vec::new();
    let mut pending = None;
    let mut skipped = 0;
    for line in run.lines() {
        if line.starts_with("mtp_routes=") {
            assert!(pending.is_none(), "missing score after verification");
            let width = number(line, "mtp_routes") as usize;
            assert!((2..=6).contains(&width));
            pending = Some(Edge {
                width,
                kept: number(line, "kept") as usize,
                bytes: fixed + number(line, "unique_bytes"),
                discarded: number(line, "discarded_bytes"),
            });
        } else if line.starts_with("mtp_first_score=") {
            let edge = match number(line, "bypass") {
                0 => pending.take().expect("missing verification"),
                1 => {
                    assert!(pending.is_none());
                    skipped += 1;
                    Edge {
                        width: 1,
                        kept: 1,
                        bytes: serial,
                        discarded: 0,
                    }
                }
                _ => panic!("invalid bypass"),
            };
            assert_eq!(edge.kept as u64, number(line, "committed"));
            edges.push(edge);
        }
    }
    assert!(pending.is_none());
    assert_eq!(
        skipped,
        number(row(run, "mtp_first_bypassed="), "mtp_first_bypassed")
    );
    assert_eq!(
        edges.len() as u64,
        number(row(run, "mtp_calls="), "mtp_calls")
    );
    if scalar_steps(run) > skipped {
        edges.push(Edge {
            width: 1,
            kept: 1,
            bytes: serial,
            discarded: 0,
        });
    }
    edges
}

// Scalar at any position is legal. Never infer acceptance of a wider draft
// or assume the target only accessed experts for the committed prefix.
fn min_path(
    options: &[Vec<Edge>],
    serial: u64,
    free_rejections: bool,
    max_width: usize,
) -> (u64, usize) {
    let mut costs = vec![(0, 0); options.len() + 1];
    for i in (0..options.len()).rev() {
        let (tail, n) = costs[i + 1];
        costs[i] = (serial + tail, n + 1);
        for e in &options[i] {
            if e.width > max_width {
                continue;
            }
            assert!((1..=e.width).contains(&e.kept));
            let (tail, n) = costs[i + e.kept];
            let cost = if free_rejections {
                e.bytes - e.discarded
            } else {
                e.bytes
            };
            costs[i] = costs[i].min((cost + tail, n + 1));
        }
    }
    costs[0]
}

#[test]
fn observed_path_charges_suffix_and_respects_starts() {
    let pair = Edge {
        width: 3,
        kept: 2,
        bytes: 140,
        discarded: 25,
    };
    let triple = Edge {
        width: 3,
        kept: 3,
        bytes: 165,
        discarded: 0,
    };
    let options = [vec![pair], vec![triple], vec![pair], vec![]];
    assert_eq!(min_path(&options, 100, false, 2), (400, 4));
    assert_eq!(min_path(&options, 100, false, 3), (265, 2));
    assert_eq!(min_path(&options, 100, true, 3), (230, 2));
}

#[test]
fn observed_bypass_and_terminal_are_separate_steps() {
    let edges = observed_edges(
        "threads=1 batch=1 predicted=5
mtp_committed=2
mtp_first_bypassed=1
mtp_calls=2
mtp_expert_traffic_calls=1
mtp_routes=3 kept=2 unique_bytes=75 discarded_bytes=10
mtp_first_score=0.7 bypass=0 committed=2
mtp_first_score=0.1 bypass=1 committed=1",
        60,
        100,
    );
    assert_eq!(
        edges.iter().map(|e| (e.kept, e.bytes)).collect::<Vec<_>>(),
        [(2, 135), (1, 100), (1, 100)]
    );
}

#[test]
#[should_panic(expected = "missing verification")]
fn reject_unpaired_score() {
    observed_edges("mtp_first_score=0.9 bypass=0 committed=2", 60, 100);
}

#[test]
#[ignore]
fn profile_observed_paths() {
    let groups = target_groups();
    let fixed = groups[..5].iter().sum::<u64>();
    let serial = fixed + groups[5] / 256 * 8;
    let reference = fs::read_to_string(env::var_os("QROX_MTP_REFERENCE").unwrap()).unwrap();
    let ids: Vec<u64> = reference
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(ids.len() > 1);
    let mut options = vec![Vec::new(); ids.len() - 1];
    let mut prompt = None;
    let mut best = u64::MAX;
    let mut runs = 0;
    for path in env::split_paths(&env::var_os("QROX_MTP_READ_LOGS").unwrap()) {
        let log = fs::read_to_string(&path).unwrap();
        let pack = row(&log, "mtp_coarse_pack_ms=");
        let mut rounds = 0;
        for run in log.split("\nmtp_draft=").skip(1) {
            let timing = row(run, "threads=");
            let len = number(timing, "prompt");
            assert_eq!(*prompt.get_or_insert(len), len);
            assert_eq!(number(timing, "predicted") as usize, ids.len());
            assert_eq!(row(run, "seq=0 ids="), format!("seq=0 ids={ids:?}"));
            let r = measure(&format!("{pack}\n{}", run.replace(pack, "")), groups);
            let edges = observed_edges(run, fixed, serial);
            let mut pos = 0;
            let mut bytes = 0;
            for e in edges {
                options[pos].push(e);
                pos += e.kept;
                bytes += e.bytes;
            }
            assert_eq!(pos, options.len());
            assert_eq!(bytes, r.fixed + r.experts + scalar_steps(run) * serial);
            if bytes < best {
                best = bytes;
                eprintln!(
                    "best={} round={} bytes={bytes} discarded={} draft_head={}",
                    path.display(),
                    rounds + 1,
                    r.rejected,
                    r.draft_head
                );
            }
            rounds += 1;
        }
        assert!(rounds > 0);
        runs += rounds;
    }
    assert!(runs > 0);
    for width in 1..=6 {
        let (bytes, passes) = min_path(&options, serial, false, width);
        eprintln!("width={width} bytes={bytes} passes={passes}");
    }
    let mixed = min_path(&options, serial, false, 6);
    let ideal = min_path(&options, serial, true, 6);
    assert!(ideal.0 <= mixed.0 && mixed.0 <= best);
    eprintln!("runs={runs} decode={} serial={} best={best} mixed={} passes={} free_rejections={} ideal_passes={}",options.len(),options.len() as u64*serial,mixed.0,mixed.1,ideal.0,ideal.1);
}
