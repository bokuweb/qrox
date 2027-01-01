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

#[test]
#[ignore = "requires QROX_TARGET_SHARDS and QROX_MTP_READ_LOGS"]
fn profile_mtp_reads() {
    let mut groups = [0u64; 6];
    for path in env::split_paths(&env::var_os("QROX_TARGET_SHARDS").unwrap()) {
        let idx = Index::scan(&mut BufReader::new(fs::File::open(path).unwrap())).unwrap();
        for (sum, bytes) in groups.iter_mut().zip(idx.target_matrices()) {
            *sum += bytes;
        }
    }
    assert!(groups.iter().all(|&n| n > 0));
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
