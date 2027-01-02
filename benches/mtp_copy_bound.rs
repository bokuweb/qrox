//! Optimistic verifier counts for a neural prefix followed by one contiguous
//! copy. Kept separate from inference: the best source uses future labels.
use super::{oracle, Row};

pub(super) struct Trace {
    prompt: Vec<u64>,
    output: Option<Vec<u64>>,
    lengths: Option<(usize, usize)>,
}

impl Trace {
    pub fn new(path: std::ffi::OsString) -> Self {
        let text = std::fs::read_to_string(path).unwrap();
        let prompt: Vec<u64> = text
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert!(!prompt.is_empty() && text.trim().lines().count() == 1);
        Self {
            prompt,
            output: None,
            lengths: None,
        }
    }

    pub fn read(&mut self, line: &str) {
        if let Some(ids) = line.strip_prefix("seq=0 ids=[") {
            assert!(self.output.is_none());
            self.output = Some(
                ids.strip_suffix(']')
                    .unwrap()
                    .split(", ")
                    .map(|v| v.parse().unwrap())
                    .collect(),
            );
        } else if line.starts_with("threads=") {
            assert!(self.lengths.is_none());
            let field = |key| {
                line.split_whitespace()
                    .find_map(|v| v.strip_prefix(key))
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
            };
            assert_eq!(field("batch="), 1);
            self.lengths = Some((field("prompt="), field("predicted=")));
        }
    }

    pub fn report(self, rows: &[Row]) {
        let output = self.output.unwrap();
        assert_eq!(self.lengths, Some((self.prompt.len(), output.len())));
        assert_eq!(output.len(), rows.len() + 1);
        let prompt = self.prompt.len();
        let mut tokens = self.prompt;
        tokens.extend(output);
        let baseline = oracle(rows, 5);
        for anchor in [3, 1, 0] {
            for rank in [1, 2] {
                let mut possible = 0;
                let mut dp = vec![0; rows.len() + 1];
                for (i, row) in rows.iter().enumerate().rev() {
                    let pos = prompt + i + 1;
                    let cap = (rows.len() - i - 1).min(5);
                    let neural = row.hits.min(cap);
                    // Even the second choice is free here. A real tree must
                    // also verify its sibling, reducing the remaining budget.
                    let seed = (neural + usize::from(rank == 2 && row.rank == 2)).min(cap);
                    let hits = longest(&tokens[..pos], &tokens[pos..pos + cap], seed, anchor);
                    possible += usize::from(hits > seed);
                    dp[i] = 1 + dp[i + 1..=i + 1 + hits].iter().min().unwrap();
                }
                println!("copy_bound anchor={anchor} rank={rank} positions={} extended={possible} mtp_passes={baseline} min_passes={}", rows.len(), dp[0]);
            }
        }
    }
}

// A source must already contain the entire seed and continuation. Search
// the complete committed history, even when runtime would use a shorter window.
fn longest(history: &[u64], target: &[u64], seed: usize, anchor: usize) -> usize {
    if seed >= target.len() || history.len() <= anchor + seed {
        return seed;
    }
    let key = &history[history.len() - anchor..];
    let mut best = seed;
    for start in anchor..history.len() - seed {
        if start + best >= history.len() {
            break;
        }
        if history[start + best] != target[best] || history[start - anchor..start] != *key {
            continue;
        }
        let n = history[start..]
            .iter()
            .zip(target)
            .take_while(|(a, b)| a == b)
            .count();
        best = best.max(n);
        if best == target.len() {
            break;
        }
    }
    best
}

#[test]
fn copy_bound_respects_anchor_seed_and_committed_frontier() {
    let history = [7, 1, 2, 3, 7, 1, 4, 7];
    assert_eq!(longest(&history, &[1, 2, 3, 7, 1], 1, 1), 5);
    assert_eq!(longest(&history, &[1, 2, 3], 1, 2), 1);
    assert_eq!(longest(&history, &[9, 4, 7], 1, 0), 1);
    assert_eq!(longest(&[7, 1, 7], &[1, 7, 1], 0, 1), 2);
    assert_eq!(longest(&[], &[1], 0, 1), 0);
    assert_eq!(longest(&history, &[], 0, 0), 0);
}

#[test]
fn exhaustive_short_binary_histories() {
    for bits in 0..1024 {
        let tokens: Vec<u64> = (0..10).map(|i| (bits >> i) & 1u64).collect();
        let (history, target) = tokens.split_at(5);
        for anchor in [0, 1, 3] {
            let key = &history[5 - anchor..];
            for seed in 0..=5 {
                let expected = (seed + 1..=5)
                    .filter(|&n| {
                        history
                            .windows(anchor + n)
                            .any(|w| w.starts_with(key) && w[anchor..] == target[..n])
                    })
                    .max()
                    .unwrap_or(seed);
                assert_eq!(longest(history, target, seed, anchor), expected);
            }
        }
    }
}
