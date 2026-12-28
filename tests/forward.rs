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
