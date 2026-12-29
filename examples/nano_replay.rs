//! Replay greedy COPY on two lines of decimal token IDs (prompt, completion).
//! Never expose future output to the drafter. No model or server needed.
use qrox::nano_copy::continuation;

#[derive(Default, Debug)]
struct Stats {
    calls: usize,
    proposed: usize,
    accepted: usize,
    width: [usize; 17],
}

fn replay(tokens: &[i32], prompt: usize, min: usize, depth: usize) -> Stats {
    let mut stats = Stats::default();
    // The first generated token comes from prefill. Reserve one target
    // sample at the end of each graph, including the final decode step.
    let mut pos = prompt;
    while pos + 1 < tokens.len() {
        let history = &tokens[..pos];
        let draft = if min == 0 {
            qrox::nano_copy::consensus(history, tokens[pos], depth)
        } else {
            &history[continuation(history, tokens[pos], min)..]
        };
        let n = depth.min(draft.len()).min(tokens.len() - pos - 2);
        let accepted = draft[..n]
            .iter()
            .zip(&tokens[pos + 1..])
            .take_while(|(a, b)| a == b)
            .count();
        stats.calls += 1;
        stats.proposed += n;
        stats.accepted += accepted;
        stats.width[n] += 1;
        pos += 1 + accepted;
    }
    stats
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::io::read_to_string(std::io::stdin())?;
    let mut lines = input.lines();
    let mut tokens = Vec::new();
    let mut prompt = 0;
    for i in 0..2 {
        let line = lines
            .next()
            .ok_or("expected prompt and completion token IDs")?;
        for word in line.split_whitespace() {
            tokens.push(word.parse::<i32>()?);
        }
        if i == 0 {
            prompt = tokens.len();
        }
    }
    if lines.next().is_some() || prompt == 0 || tokens.len() <= prompt + 1 {
        return Err(
            "expected two lines, a nonempty prompt and at least two generated tokens".into(),
        );
    }
    let steps = tokens.len() - prompt - 1;
    for min in [3, 2, 1, 0] {
        for depth in [7, 3, 1, 15] {
            let s = replay(&tokens, prompt, min, depth);
            let ceiling = steps as f64 / s.calls as f64;
            let mode = if min == 0 {
                "consensus".to_string()
            } else {
                format!("min={min}")
            };
            let positions = s.calls + s.proposed;
            println!(
                "{mode} depth={depth} accepted={}/{} calls={}/{steps} positions={positions} constant_cost_ratio={ceiling:.3} width_counts={:?}",
                s.accepted, s.proposed, s.calls, &s.width[..=depth]
            );
        }
    }
    Ok(())
}

#[test]
fn reserve_bonus_and_charge_rejected_positions() {
    let s = replay(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 0, 0], 11, 3, 7);
    assert_eq!((s.accepted, s.proposed, s.calls), (2, 3, 2));
    assert_eq!((s.width[0], s.width[3]), (1, 1));
}

#[test]
fn unique_prefix_has_no_future_leakage() {
    let s = replay(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7], 2, 3, 7);
    assert_eq!(s.width[3], 1);
    assert_eq!((s.accepted, s.proposed, s.calls), (3, 3, 8));
}

#[test]
fn consensus_needs_two_past_examples_and_charges_the_bonus() {
    let seq = [1, 2, 3, 4, 5, 6, 7, 8];
    let tokens = seq.repeat(3);
    let few = replay(&tokens[..16], 8, 0, 7);
    assert_eq!((few.proposed, few.accepted, few.calls), (0, 0, 7));
    let many = replay(&tokens, 16, 0, 7);
    assert_eq!((many.proposed, many.accepted, many.calls), (5, 5, 2));
}
