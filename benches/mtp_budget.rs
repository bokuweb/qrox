//! Replay one complete QROX_MTP_SHADOW or QROX_MTP_SHADOW_BRANCH trace per file.
#[allow(dead_code)]
#[path = "mtp_branch.rs"]
mod branch;
#[path = "../src/bin/qrox/budget.rs"]
mod budget;
use std::io::BufRead;

fn load(file: String) -> Vec<usize> {
    let lines: Vec<_> = std::io::BufReader::new(std::fs::File::open(file).unwrap())
        .lines()
        .map(Result::unwrap)
        .collect();
    if lines.iter().any(|s| s.starts_with("mtp_branch=")) {
        return branch::parse(lines.into_iter())
            .iter()
            .map(|row| row.iter().take_while(|&&x| x == 1).count())
            .collect();
    }
    let rows: Vec<_> = lines
        .iter()
        .filter(|s| s.starts_with("mtp_shadow="))
        .collect();
    assert!(!rows.is_empty());
    rows.iter()
        .enumerate()
        .map(|(i, s)| {
            let depth = 5.min(rows.len() - i);
            let head = format!("mtp_shadow={i} depth={depth} hits=");
            let n: usize = s
                .strip_prefix(&head)
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
                .parse()
                .unwrap();
            assert!(n <= depth);
            n
        })
        .collect()
}

fn main() {
    let rows: Vec<_> = std::env::args().skip(1).map(load).collect();
    assert!(!rows.is_empty());
    let times: [u64; 6] = std::env::var("QROX_WIDTH_US")
        .unwrap()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(times.iter().all(|&n| n > 0));
    let draft: u64 = std::env::var("QROX_DRAFT_US").unwrap().parse().unwrap();
    let restore: u64 = std::env::var("QROX_RESTORE_US").unwrap().parse().unwrap();
    for mode in 0..=7 {
        let (mut calls, mut candidates, mut accepted, mut us, mut pauses) = (0, 0, 0, 0, 0);
        for trace in &rows {
            let mut credit = 0;
            let mut retry = budget::LearnedPause::default();
            let mut guard = budget::Budget::default();
            let (mut pos, mut depth, mut resume) = (0, 1, 0);
            while pos < trace.len() {
                let d = if pos < resume {
                    0
                } else if mode >= 6 {
                    depth
                } else {
                    mode
                }
                .min(trace.len() - pos - 1);
                let hit = trace[pos].min(d);
                let elapsed = times[d] + draft * d as u64 + if hit < d { restore } else { 0 };
                calls += 1;
                candidates += d;
                accepted += hit;
                us += elapsed;
                pos += hit + 1;
                if mode == 7 && d > 0 {
                    depth = budget::next_mtp_depth(d, 5, hit + 1);
                    let pause = budget::mtp_rest(&mut credit, &mut retry, hit + 1);
                    pauses += usize::from(pause > 0);
                    resume = pos + pause;
                } else if mode == 6 && d > 0 {
                    let (next, pause) = guard.observe(times[0], elapsed, hit + 1, d, 5);
                    depth = next;
                    resume = pos + pause;
                }
            }
            pauses += guard.pauses;
        }
        println!("mode={mode} calls={calls} proposed={candidates} accepted={accepted} pauses={pauses} us={us}");
    }
}
