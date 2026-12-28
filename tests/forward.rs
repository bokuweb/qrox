//! Public synthetic prompts with greedy next IDs from llama.cpp 525dba5.
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn forward6_matches_greedy_ids() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").expect("set QROX_FIRST_SHARD"))
        .args(["--forward6", "profiles/m1-qwen4/forward6.ids"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    print!("{log}");
    let next: Vec<_> = log
        .lines()
        .filter_map(|line| line.strip_prefix("seq="))
        .map(|line| {
            let mut parts = line.split_whitespace();
            let seq = parts.next().unwrap().parse::<usize>().unwrap();
            let id = parts
                .next()
                .unwrap()
                .strip_prefix("next=")
                .unwrap()
                .parse::<u32>()
                .unwrap();
            (seq, id)
        })
        .collect();
    assert_eq!(
        next,
        [(0, 18), (1, 380), (2, 17), (3, 12333), (4, 17), (5, 20)]
    );
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn generation_preserves_rust_sequences_across_workers() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").expect("set QROX_FIRST_SHARD"))
        .args(["--generate6", "profiles/m1-qwen4/forward6.ids"])
        .env("QROX_PREDICT", "8")
        .env("QROX_THREADS", "1,4")
        .env("QROX_PACK_Q8", "0,1")
        .env("QROX_TILED_HEAD", "0,1")
        .env("QROX_PRUNE_LAST", "0,1")
        .env("QROX_PREFETCH_EXPERTS", "0,1")
        .env("QROX_RANDOM_MAP", "0,1")
        .env("QROX_WIDE_Q45", "0,1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let results: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    let expected = [
        "seq=0 ids=[18, 19, 20, 21, 22, 23, 24, 15]",
        "seq=1 ids=[380, 443, 496, 387, 1167, 423, 326, 345]",
        "seq=2 ids=[17, 16, 9616, 95840, 7313, 198, 96517, 4960]",
        "seq=3 ids=[12333, 198, 8442, 8932, 498, 16, 14, 18]",
        "seq=4 ids=[17, 18, 19, 20, 21, 22, 23, 24]",
        "seq=5 ids=[20, 2, 198, 48, 25, 17, 10, 18]",
    ];
    assert_eq!(results, expected.repeat(2));
    #[cfg(unix)]
    for phase in ["first", "decode"] {
        let prefix = format!("usage={phase} ");
        let reports: Vec<_> = log.lines().filter(|s| s.starts_with(&prefix)).collect();
        assert_eq!(reports.len(), 2);
        for row in reports {
            for field in ["minor=", "major=", "cpu_ms=", "cores=", "process_peak_mib="] {
                let v = row
                    .split_whitespace()
                    .find_map(|s| s.strip_prefix(field))
                    .unwrap()
                    .parse::<f64>()
                    .unwrap();
                assert!(v.is_finite() && v >= 0., "{row}");
            }
        }
    }
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn prefill_preserves_generation_after_two_tiles_and_a_tail() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate", "profiles/m1-qwen4/prefill65.ids"])
        .env("QROX_PREDICT", "8")
        .env("QROX_THREADS", "4,4,4")
        .env("QROX_GROUPED", "0,1,1")
        .env("QROX_FFN30", "0,0,1")
        .env("QROX_GDN_FUSED", "1")
        .env("QROX_GDN_TEMPORAL", "0,0,1")
        .env("QROX_GDN_STRIPE", "0,0,1")
        .env("QROX_PRUNE_LAST", "0,1,1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let results: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(results, ["seq=0 ids=[10, 19, 10, 20, 10, 21, 10, 22]"; 3]);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn lookup_matches_ordinary_generation_after_a_miss() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate", "profiles/m1-qwen4/lookup-cycle.ids"])
        .env("QROX_PREDICT", "48")
        .env("QROX_THREADS", "4,4,4")
        .env("QROX_LOOKUP", "0,1,1")
        .env("QROX_LOOKUP_REUSE", "0,0,1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let results: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(results.len(), 3);
    assert_eq!(results[0], results[2]);
    assert_eq!(results[0], results[1]);
    let mut reports = log.lines().filter(|s| s.starts_with("lookup "));
    let stats = reports.next().unwrap();
    let reuse = reports.next().unwrap();
    assert!(reuse.contains("replayed=0 "));
    assert!(reuse.contains("recovered=5 "));
    for key in ["accepted=", "replayed="] {
        let value = stats
            .split_whitespace()
            .find_map(|s| s.strip_prefix(key))
            .unwrap();
        assert!(value.parse::<usize>().unwrap() > 0, "{stats}");
    }
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn common_prefix_matches_private_state_after_branching() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate6", "profiles/m1-qwen4/prefix6.ids"])
        .env("QROX_PREDICT", "8")
        .env("QROX_THREADS", "4,4")
        .env("QROX_PREFIX", "0,1")
        .env("QROX_PRUNE_LAST", "0,1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    assert_eq!(log.matches("prefix_tokens=53 ").count(), 1);
    let rows: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(rows.len(), 12);
    assert_eq!(&rows[..6], &rows[6..]);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn nested_prefixes_match_private_state_after_branching() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate6", "profiles/m1-qwen4/groups6.ids"])
        .env("QROX_PREDICT", "8")
        .env("QROX_THREADS", "4,4")
        .env("QROX_PREFIX_GROUPS", "0,1")
        .env("QROX_PREFIX", "1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    assert_eq!(
        log.matches("group_saved_tokens=144 joint_tail=12").count(),
        1
    );
    let rows: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(rows.len(), 12);
    assert_eq!(&rows[..6], &rows[6..]);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn unequal_prompts_match_six_independent_decodes() {
    for (file, total, extra, prefix) in [("ragged6", 102, 30, 0), ("ragged-prefix6", 63, 21, 6)] {
        let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
            .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
            .arg("--generate6")
            .arg(format!("profiles/m1-qwen4/{file}.ids"))
            .env("QROX_PREDICT", "8")
            .env("QROX_THREADS", "4,4,4")
            .env("QROX_SERIAL_SIX", "1,0,0")
            .env("QROX_POOL_TAILS", "0,0,1")
            .env("QROX_FFN30", "0,1,1")
            .env("QROX_PREFIX", "0,0,1")
            .env("QROX_PREFIX_GROUPS", "0,0,1")
            .env("QROX_PLE_PARALLEL", "1,0,1")
            .env("QROX_PRUNE_LAST", "0,0,1")
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let log = String::from_utf8(run.stdout).unwrap();
        assert_eq!(log.matches(&format!("prompt_tokens={total} ")).count(), 3);
        assert_eq!(log.matches(&format!("extra_tokens={extra} ")).count(), 2);
        assert_eq!(log.matches("pooled_positions=").count(), 1);
        if prefix > 0 {
            assert_eq!(log.matches(&format!("prefix_tokens={prefix} ")).count(), 1);
        }
        let rows: Vec<_> = log
            .lines()
            .filter_map(|s| s.strip_prefix("seq="))
            .map(|s| s.split_once(" ids=").unwrap().1)
            .collect();
        assert_eq!(rows.len(), 18);
        assert_eq!(&rows[..6], &rows[6..12]);
        assert_eq!(&rows[..6], &rows[12..]);
    }
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn lookup_six_recovers_individual_rows() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate6", "profiles/m1-qwen4/lookup6-miss.ids"])
        .env("QROX_PREDICT", "40")
        .env("QROX_THREADS", "4,4,4")
        .env("QROX_LOOKUP", "0,1,1")
        .env("QROX_LOOKUP_REUSE", "1,1,0")
        .env("QROX_VERIFY36", "0,1,0")
        .env("QROX_QSA_ROWS", "0,1,1")
        .env("QROX_GDN_PIPELINE6", "0,1,1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let results: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(results.len(), 18);
    assert_eq!(results[..6], results[6..12]);
    assert_eq!(results[..6], results[12..]);
    let stats: Vec<_> = log.lines().filter(|s| s.starts_with("lookup ")).collect();
    assert_eq!(stats.len(), 2);
    assert!(stats[0].contains("recovered=5 ") && stats[0].contains("replayed=0 "));
    assert!(stats[1].contains("replayed=5 "));
    assert!(stats.iter().all(|s| s.ends_with(" drained=1")));
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn template_six_preserves_greedy_output_across_expert_groups() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate6", "profiles/m1-qwen4/parcel6.ids"])
        .env("QROX_PREDICT", "36")
        .env("QROX_THREADS", "4,4,4")
        .env("QROX_LOOKUP", "0")
        .env("QROX_TEMPLATE", "0")
        .env("QROX_TEMPLATE_ONLY", "0,1,1")
        .env("QROX_FFN36", "0,0,1")
        .env("QROX_TRACE_FFN30", "1")
        .output()
        .unwrap();
    let trace = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{trace}");
    assert!(
        trace.contains("expert_passes "),
        "missing grouped expert trace"
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let rows: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(rows.len(), 18);
    assert_eq!(rows[..6], rows[6..12]);
    assert_eq!(rows[..6], rows[12..]);
    assert_eq!(log.matches("accepted=90 drafted=90 ").count(), 2);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn lookup_six_short_tail_matches_ordinary_generation() {
    for count in [6, 7, 8, 9] {
        let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
            .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
            .args(["--generate6", "profiles/m1-qwen4/lookup6.ids"])
            .env("QROX_PREDICT", count.to_string())
            .env("QROX_THREADS", "4,4,4")
            .env("QROX_LOOKUP", "0,1,1")
            .env("QROX_LOOKUP_TAIL", "0,1,1")
            .env("QROX_LOOKUP_SHORT", if count < 8 { "0,1,1" } else { "0" })
            .env("QROX_VERIFY36", "0,0,1")
            .env("QROX_FFN36", "0,0,1")
            .env("QROX_LOOKUP_DIRECT", "0,0,1")
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let log = String::from_utf8(run.stdout).unwrap();
        let rows: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
        assert_eq!(rows.len(), 18);
        assert_eq!(rows[..6], rows[6..12]);
        assert_eq!(rows[..6], rows[12..]);
        let stats: Vec<_> = log.lines().filter(|s| s.starts_with("lookup ")).collect();
        assert_eq!(stats.len(), 2);
        let expected = format!("accepted={} ", (count - 4) * 6);
        let positions = format!("verified_positions={} ", (count - 4) * 6);
        assert!(
            stats
                .iter()
                .all(|s| s.contains(&expected) && s.contains(&positions)),
            "{stats:?}"
        );
    }
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn lookup_six_catchup_rejoins_after_newline() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate6", "profiles/m1-qwen4/lookup6-catchup.ids"])
        .env("QROX_PREDICT", "19")
        .env("QROX_THREADS", "4,4,4")
        .env("QROX_LOOKUP", "0,1,1")
        .env("QROX_LOOKUP_REUSE", "1")
        .env("QROX_LOOKUP_RESYNC", "1")
        .env("QROX_LOOKUP_TAIL", "1")
        .env("QROX_LOOKUP_CATCHUP", "0,0,1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let rows: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(rows.len(), 18);
    assert_eq!(rows[..6], rows[6..12]);
    assert_eq!(rows[..6], rows[12..]);
    let stats: Vec<_> = log.lines().filter(|s| s.starts_with("lookup ")).collect();
    assert_eq!(stats.len(), 2);
    assert!(stats[0].contains("caught=0 "));
    assert!(!stats[1].contains("caught=0 "), "{}", stats[1]);
    assert!(stats[1].contains("attempts=18 "), "{}", stats[1]);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn lookup_six_groups_five_newline_misses() {
    check_grouped_tail("profiles/m1-qwen4/lookup6-drain.ids", "0,0,1", "0", 25);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn lookup_six_groups_four_newline_misses() {
    check_grouped_tail("profiles/m1-qwen4/lookup6-four.ids", "1", "0,0,1", 20);
}

#[cfg(feature = "runtime")]
fn check_grouped_tail(path: &str, skew: &str, four: &str, drained: usize) {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate6", path])
        .env_remove("QROX_DFLASH")
        .env("QROX_PREDICT", "13")
        .env("QROX_THREADS", "4,4,4")
        .env("QROX_LOOKUP", "0,1,1")
        .env("QROX_LOOKUP_REUSE", "1")
        .env("QROX_LOOKUP_TAIL", "1")
        .env("QROX_LOOKUP_SKEW", skew)
        .env("QROX_LOOKUP_GROUP4", four)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let rows: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(rows.len(), 18);
    assert_eq!(rows[..6], rows[6..12]);
    assert_eq!(rows[..6], rows[12..]);
    let stats: Vec<_> = log.lines().filter(|s| s.starts_with("lookup ")).collect();
    assert_eq!(stats.len(), 2);
    assert!(
        stats[0].ends_with(&format!("drained={drained}")),
        "{}",
        stats[0]
    );
    assert!(stats[1].contains("grouped_tail=5 "), "{}", stats[1]);
    assert!(stats[1].ends_with("drained=0"), "{}", stats[1]);
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards, set QROX_FIRST_SHARD"]
fn lookup_six_rate_guard_preserves_greedy_output() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate6", "profiles/m1-qwen4/lookup6.ids"])
        .env_remove("QROX_DFLASH")
        .env("QROX_PREDICT", "48")
        .env("QROX_THREADS", "4,4")
        .env("QROX_LOOKUP", "0,1")
        .env("QROX_DRAFT_RATE", "1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let rows: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(rows.len(), 12);
    assert_eq!(rows[..6], rows[6..]);
    assert_eq!(log.matches("draft_rate_pauses=").count(), 1);
    // The number of pauses depends on the host. At least one window
    // must be measured before any slowdown can trigger a pause.
    let stats = log.lines().find(|s| s.starts_with("lookup ")).unwrap();
    let attempts: usize = stats
        .split_whitespace()
        .find_map(|s| s.strip_prefix("attempts="))
        .unwrap()
        .parse()
        .unwrap();
    assert!(attempts >= 18, "{stats}");
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires both Qwen4 UD-Q4_K_M shards and QROX_DFLASH"]
fn early_draft_pause_preserves_greedy_output() {
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_qrox"))
        .arg(std::env::var_os("QROX_FIRST_SHARD").unwrap())
        .args(["--generate", "profiles/m1-qwen4/story.ids"])
        .env("QROX_PREDICT", "32")
        .env("QROX_THREADS", "4,4,4")
        .env("QROX_DFLASH_ENABLE", "0,1,1")
        .env("QROX_DRAFT_RATE", "1")
        .env("QROX_DRAFT_EARLY", "0,0,1")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let log = String::from_utf8(run.stdout).unwrap();
    let rows: Vec<_> = log.lines().filter(|s| s.starts_with("seq=")).collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0], rows[1]);
    assert_eq!(rows[0], rows[2]);
    // Wall time is host dependent, so check that the trial was measured.
    assert_eq!(log.matches("draft_early_pauses=").count(), 1);
    assert_eq!(log.matches("draft_first_tokens=").count(), 1);
}
