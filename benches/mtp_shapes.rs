//! Compile with rustc --edition=2021 -O benches/mtp_shapes.rs.
//! Give one independent shadow trace per argument. No prompt or output IDs needed.
#[allow(dead_code)]
#[path = "mtp_branch.rs"]
mod branch;
use branch::Path;
use std::io::BufRead;

// Each node is the sequence of sibling ranks from the root. Enumerate in
// lexicographic order, requiring the parent and all earlier siblings.
fn shapes(n: usize) -> Vec<Vec<Vec<usize>>> {
    let mut trees = vec![vec![]];
    for _ in 0..n {
        let mut next = Vec::new();
        for tree in trees {
            let mut path: Vec<usize> = tree.last().cloned().unwrap_or_default();
            path.push(1);
            loop {
                let mut extended = tree.clone();
                extended.push(path.clone());
                next.push(extended);
                path.pop();
                if let Some(last) = path.last_mut() {
                    *last += 1;
                } else {
                    break;
                }
            }
        }
        trees = next;
    }
    trees
}

fn replay(rows: &[Path], tree: &[Vec<usize>], ms: &[f64; 6]) -> (usize, f64) {
    let (mut pos, mut calls, mut cost) = (0, 0, 0.);
    while pos < rows.len() {
        let remaining = rows.len() - pos - 1;
        let mut accepted = 0;
        let mut width = 0;
        for node in tree {
            if node.len() <= remaining {
                width += 1;
                if rows[pos].starts_with(node) {
                    accepted = accepted.max(node.len());
                }
            }
        }
        cost += ms[width];
        calls += 1;
        pos += 1 + accepted;
    }
    (calls, cost)
}

fn main() {
    let traces: Vec<_> = std::env::args()
        .skip(1)
        .map(|file| {
            let input = std::io::BufReader::new(std::fs::File::open(file).unwrap());
            branch::parse(input.lines().map(Result::unwrap))
        })
        .collect();
    assert!(traces.len() >= 2);
    let ms: [f64; 6] = std::env::var("QROX_SHADOW_WIDTH_MS")
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(ms.iter().all(|v| v.is_finite() && *v > 0.));
    let mut ranks = [0; 5];
    for row in traces.iter().flatten() {
        ranks[row[0].min(4)] += 1;
    }
    println!("absent,1,2,3,4+={ranks:?}");
    let target = std::env::var("QROX_TARGET_TPS")
        .ok()
        .map(|s| s.parse::<f64>().unwrap());
    for n in 0..=5 {
        let trees = shapes(n);
        let results: Vec<Vec<_>> = trees
            .iter()
            .map(|tree| traces.iter().map(|rows| replay(rows, tree, &ms)).collect())
            .collect();
        let mut chain = (0, 0.);
        let mut selected = (0, 0.);
        let mut wins = 0;
        let mut choices = Vec::new();
        for holdout in 0..traces.len() {
            // Minimize training calls. Tie-break in enumeration order (chain first).
            let choice = (0..trees.len())
                .min_by_key(|&k| {
                    results[k]
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != holdout)
                        .map(|(_, r)| r.0)
                        .sum::<usize>()
                })
                .unwrap();
            choices.push(choice);
            let a = results[0][holdout];
            let b = results[choice][holdout];
            chain.0 += a.0;
            chain.1 += a.1;
            selected.0 += b.0;
            selected.1 += b.1;
            wins += usize::from(b.0 < a.0);
        }
        println!(
            "nodes={n} chain={} ms={:.2} held_out={} ms={:.2} wins={wins} shapes={choices:?}",
            chain.0, chain.1, selected.0, selected.1
        );
        choices.sort_unstable();
        choices.dedup();
        for k in choices {
            println!("shape={k} paths={:?}", trees[k]);
        }
        if let Some(tps) = target {
            assert!(tps.is_finite() && tps > 0.);
            let advance = ranks.iter().sum::<usize>() as f64 / selected.0 as f64;
            println!(
                "positions_per_call={advance:.3} total_budget_ms_per_call={:.3}",
                1000. * advance / tps
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_ordered_trees() {
        for (n, count) in [1, 1, 2, 5, 14, 42].into_iter().enumerate() {
            let trees = shapes(n);
            assert_eq!(trees.len(), count);
            assert_eq!(
                trees.iter().collect::<std::collections::HashSet<_>>().len(),
                count
            );
            for tree in trees {
                for node in &tree {
                    if node.len() > 1 {
                        assert!(tree.contains(&node[..node.len() - 1].to_vec()));
                    }
                    let mut prev = node.clone();
                    *prev.last_mut().unwrap() -= 1;
                    if *prev.last().unwrap() > 0 {
                        assert!(tree.contains(&prev));
                    }
                }
            }
        }
    }
    #[test]
    fn continuation_requires_matching_parent_and_room_for_bonus() {
        let tree = vec![vec![1], vec![2], vec![2, 1]];
        let mut rows = [[0; 5]; 3];
        rows[0] = [2, 1, 0, 0, 0];
        let ms = [1., 2., 3., 4., 5., 6.];
        assert_eq!(replay(&rows, &tree, &ms), (1, 4.));
        assert_eq!(replay(&rows[..2], &tree, &ms), (1, 3.));
        rows[0][0] = 0;
        assert_eq!(replay(&rows, &tree, &ms), (3, 8.));
    }
}
