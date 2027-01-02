//! Replay one generation per file. Never emit input-dependent Expert IDs.
//! Only score adjacent multi-position verifier calls, excluding prefill.
use std::{env, fs};

#[derive(Default)]
struct Tile {
    pos: usize,
    rows: Vec<(usize, Vec<u8>)>,
}

fn tiles(log: &str) -> Vec<Tile> {
    let mut out = Vec::new();
    let mut decode = false;
    let mut layers = Vec::new();
    for line in log.lines() {
        if line.starts_with("route_tile ") {
            let field = |key| {
                line.split_whitespace()
                    .find_map(|v| v.strip_prefix(key))
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
            };
            let pos = field("pos=");
            if pos == 0 && !out.is_empty() {
                break;
            }
            decode = pos >= field("prompt=");
            if decode {
                out.push(Tile {
                    pos,
                    ..Default::default()
                });
            }
        } else if decode && line.starts_with("route_ids ") {
            let (size, ids) = line
                .strip_prefix("route_ids bytes=")
                .unwrap()
                .split_once(" ids=[")
                .unwrap();
            let ids: Vec<u8> = ids
                .strip_suffix(']')
                .unwrap()
                .split(", ")
                .map(|v| v.parse().unwrap())
                .collect();
            assert!(matches!(ids.len(), 16 | 24 | 32 | 40 | 48));
            for row in ids.chunks_exact(8) {
                assert!(row.iter().enumerate().all(|(j, id)| !row[..j].contains(id)));
            }
            out.last_mut()
                .unwrap()
                .rows
                .push((size.parse().unwrap(), ids));
        }
    }
    // A scalar tail has no per-layer byte sizes in the trace.
    if out.last().is_some_and(|t| t.rows.is_empty()) {
        out.pop();
    }
    assert!(out.len() >= 2);
    for t in &out {
        assert_eq!(t.rows.len(), 40);
        let sizes: Vec<_> = t.rows.iter().map(|r| r.0).collect();
        assert!(t.rows.iter().all(|r| r.1.len() == t.rows[0].1.len()));
        if layers.is_empty() {
            layers = sizes;
        } else {
            assert_eq!(layers, sizes);
        }
    }
    out
}

#[derive(Default, Debug)]
struct Score {
    requested: usize,
    first: usize,
    any: usize,
}

#[derive(Default)]
struct Profile {
    transitions: usize,
    rejected: usize,
    total: usize,
    scores: [Score; 8],
}

impl Profile {
    fn observe(&mut self, a: &Tile, b: &Tile) {
        let kept = b.pos - a.pos;
        assert!((1..=a.rows[0].1.len() / 8).contains(&kept));
        self.transitions += 1;
        self.rejected += usize::from(kept * 8 < a.rows[0].1.len());
        for ((size, prev), (_, now)) in a.rows.iter().zip(&b.rows) {
            let last = &prev[8 * (kept - 1)..8 * kept];
            let wrong = prev[8 * kept..].get(..8).unwrap_or_default();
            self.total += size
                * now
                    .iter()
                    .enumerate()
                    .filter(|(j, id)| !now[..*j].contains(id))
                    .count();
            // Predict only from the previous verification and its known
            // acceptance length. No logits or routes from the new call.
            for (k, score) in self.scores.iter_mut().enumerate() {
                let other = if wrong.is_empty() {
                    &prev[8 * (kept - 2)..8 * (kept - 1)]
                } else {
                    wrong
                };
                let guesses = match k {
                    0 | 4 => last,
                    1..=3 => wrong,
                    5 => &last[..1],
                    6 => &last[..2],
                    7 => &last[..4],
                    _ => unreachable!(),
                };
                for id in guesses {
                    if (k == 2 && !last.contains(id))
                        || (k == 3 && last.contains(id))
                        || (k >= 4 && !other.contains(id))
                    {
                        continue;
                    }
                    score.requested += size;
                    score.first += size * usize::from(now[..8].contains(id));
                    score.any += size * usize::from(now.contains(id));
                }
            }
        }
    }
}

fn main() {
    let mut p = Profile::default();
    for path in env::args().skip(1) {
        for pair in tiles(&fs::read_to_string(path).unwrap()).windows(2) {
            p.observe(&pair[0], &pair[1]);
        }
    }
    assert!(p.total > 0);
    println!(
        "transitions={} after_rejection={} grouped_bytes={}",
        p.transitions, p.rejected, p.total
    );
    for (name, s) in [
        "last",
        "rejected",
        "common",
        "rejected_only",
        "adjacent",
        "adjacent1",
        "adjacent2",
        "adjacent4",
    ]
    .iter()
    .zip(p.scores)
    {
        println!(
            "{name} requested={} first={} any={} hit_pct={:.2} covered_pct={:.2} extra_pct={:.2}",
            s.requested,
            s.first,
            s.any,
            100. * s.any as f64 / s.requested.max(1) as f64,
            100. * s.any as f64 / p.total as f64,
            100. * (s.requested - s.any) as f64 / p.total as f64
        );
    }
}

#[test]
fn corrected_anchor_and_later_hit_are_distinct() {
    let tile = |pos, ids| Tile {
        pos,
        rows: vec![(10, ids)],
    };
    let a = tile(2, vec![0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14]);
    let b = tile(
        3,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 15, 16, 17, 18, 19, 20],
    );
    let mut p = Profile::default();
    p.observe(&a, &b);
    assert_eq!(p.total, 150);
    let [last, wrong, common, only, ..] = &p.scores;
    assert_eq!(
        (last.any, wrong.first, wrong.any, common.any, only.any),
        (80, 10, 20, 10, 10)
    );
    p.observe(&a, &tile(4, b.rows[0].1.clone()));
    assert_eq!(p.rejected, 1);
    assert_eq!(p.scores[1].requested, 80);
    assert_eq!(p.scores[4].requested, 20);
    assert_eq!(p.scores[5].requested, 10);
}

#[test]
fn ignore_prompt_scalar_tail_and_repeat_run() {
    let layer = "route_ids bytes=10 ids=[0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14]\n";
    let mut log = format!("route_tile pos=0 prompt=9 end=9\n{layer}");
    for pos in [9, 11] {
        log.push_str(&format!(
            "route_tile pos={pos} prompt=9 end=15\n{}",
            layer.repeat(40)
        ));
    }
    log.push_str("route_tile pos=13 prompt=9 end=14\nscalar_route ids=[0, 1, 2, 3, 4, 5, 6, 7]\n");
    let t = tiles(&log.repeat(2));
    assert_eq!(t.len(), 2);
    assert_eq!((t[0].pos, t[1].pos), (9, 11));
}
