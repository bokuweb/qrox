//! Offline bounds for rank-ordered MTP trees. Input is a single
//! QROX_MTP_SHADOW=1 QROX_MTP_SHADOW_BRANCH=1 run. No token IDs required.
use std::io::{self, BufRead};

type Path = [usize; 5];

fn parse(lines: impl Iterator<Item = String>) -> Vec<Path> {
    let mut rows = Vec::new();
    for line in lines.filter_map(|s| s.strip_prefix("mtp_branch=").map(str::to_owned)) {
        let (meta, path) = line.split_once(" ranks=[").unwrap();
        let (index, depth) = meta.split_once(" depth=").unwrap();
        assert_eq!(index.parse::<usize>().unwrap(), rows.len());
        let path: Path = path
            .strip_suffix(']')
            .unwrap()
            .split(", ")
            .map(|x| x.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let depth: usize = depth.parse().unwrap();
        assert!((1..=5).contains(&depth) && path.iter().all(|&r| r <= 128));
        assert!(path[depth..].iter().all(|&r| r == 0));
        rows.push((path, depth));
    }
    let n = rows.len();
    assert!(n > 0);
    rows.into_iter()
        .enumerate()
        .map(|(i, (p, d))| {
            assert_eq!(d, 5.min(n - i));
            p
        })
        .collect()
}

// Pick the best shape at every position with hindsight. The correct child
// of rank r costs r verification slots, including all better-ranked siblings.
// Never descend past an unavailable child. Reserve one slot for the bonus.
fn best(rows: &[Path], cap: usize, costs: &[f64; 6]) -> f64 {
    let mut dp = vec![0.; rows.len() + 1];
    for i in (0..rows.len()).rev() {
        dp[i] = costs[0] + dp[i + 1];
        let mut nodes = 0;
        for (j, &rank) in rows[i].iter().take(rows.len() - i - 1).enumerate() {
            nodes += rank;
            if rank == 0 || rank > cap || nodes > 5 {
                break;
            }
            dp[i] = dp[i].min(costs[nodes] + dp[i + j + 2]);
        }
    }
    dp[0]
}

// Fixed shape usable without future knowledge. Expand the top two
// children and their respective first children, versus a four-step chain.
fn fixed(rows: &[Path], fork: bool, costs: &[f64; 6]) -> (usize, f64) {
    let mut i = 0;
    let mut calls = 0;
    let mut cost = 0.;
    while i < rows.len() {
        let left = rows.len() - i - 1;
        let (depth, width) = if fork {
            (left.min(2), 2)
        } else {
            (left.min(4), 1)
        };
        let hits = rows[i][..depth]
            .iter()
            .enumerate()
            .take_while(|&(j, &r)| r == 1 || (j == 0 && width == 2 && r == 2))
            .count();
        calls += 1;
        cost += costs[depth * width];
        i += hits + 1;
    }
    (calls, cost)
}
// A separate oracle chooses only the correct child among the top k,
// with no extra verification slots. It measures the value of reranking.
fn rerank(rows: &[Path], cap: usize) -> Vec<Path> {
    rows.iter()
        .map(|path| path.map(|rank| usize::from((1..=cap).contains(&rank))))
        .collect()
}

fn main() {
    let rows = parse(io::stdin().lock().lines().map(Result::unwrap));
    let ms: [f64; 6] = std::env::var("QROX_SHADOW_WIDTH_MS")
        .unwrap()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(ms.iter().all(|x| x.is_finite() && *x > 0.));
    for cap in [1, 2, 5] {
        println!(
            "positions={} cap={cap} min_calls={} proxy_ms={:.3}",
            rows.len(),
            best(&rows, cap, &[1.; 6]),
            best(&rows, cap, &ms)
        );
    }
    for cap in [2, 5, 128] {
        let chosen = rerank(&rows, cap);
        println!(
            "rerank={cap} rounds={} cost_ms={:.3}",
            best(&chosen, 1, &[1.; 6]),
            best(&chosen, 1, &ms)
        );
    }
    for fork in [false, true] {
        let (calls, cost) = fixed(&rows, fork, &ms);
        println!("fork={fork} calls={calls} proxy_ms={cost:.3}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sibling_can_continue_but_must_pay_for_both_children() {
        let mut paths = [[0; 5]; 3];
        paths[0] = [2, 1, 0, 0, 0];
        let ms = [10., 12., 14., 16., 18., 20.];
        assert_eq!(best(&paths, 1, &ms), 30.);
        assert_eq!(best(&paths, 2, &ms), 16.);
        assert_eq!(best(&rerank(&paths, 2), 1, &ms), 14.);
        assert_eq!(rerank(&paths, 2)[1], [0; 5]);
        assert_eq!(fixed(&paths, true, &ms), (1, 18.));
        assert_eq!(fixed(&paths, false, &ms), (3, 36.));
    }

    #[test]
    fn missing_rank_or_excess_width_stops_descent() {
        let mut paths = [[0; 5]; 5];
        paths[0] = [2, 0, 1, 1, 1];
        assert_eq!(best(&paths, 5, &[1.; 6]), 4.);
        paths[0] = [2, 2, 2, 1, 1];
        assert_eq!(best(&paths, 5, &[1.; 6]), 3.);
        assert_eq!(fixed(&[[1; 5]], true, &[1., 2., 3., 4., 5., 6.]), (1, 1.));
    }

    #[test]
    #[should_panic]
    fn rejects_truncated_paths() {
        parse(std::iter::once(
            "mtp_branch=0 depth=2 ranks=[1, 2, 0, 0, 0]".into(),
        ));
    }
}
