//! Offline accounting for a single profiled Qwen4 MTP decode with a 2-bit draft head.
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
        draft_head,
        serial: kept * serial,
        cut_delta,
    }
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
        let r = measure(&fs::read_to_string(&path).unwrap(), groups);
        eprintln!("{} {r:?}", path.display());
    }
}

#[test]
fn read_budget_keeps_rejected_experts_and_charges_rescoring() {
    let v = super::mtp::V as u64;
    let log = format!(
        "mtp_routes=2 first_pct=49 kept=1 row_bytes=8 unique_bytes=14 discarded_bytes=6
mtp_routes=2 first_pct=70 kept=2 row_bytes=8 unique_bytes=10 discarded_bytes=0
mtp_expert_traffic_calls=2 unique_bytes=24 discarded_bytes=6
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
            experts: 24,
            rejected: 6,
            draft_head: 108,
            serial: 3 * (fixed + 8),
            cut_delta: [-6, -6, fixed as i64, fixed as i64]
        }
    );
}

#[test]
#[should_panic(expected = "multiple mtp_committed=")]
fn read_budget_rejects_mixed_runs() {
    row("mtp_committed=3\nmtp_committed=4", "mtp_committed=");
}
