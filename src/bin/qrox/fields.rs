//! Speculative continuations learned from a worked record at the end of the prompt.
use super::source_hits;
use std::collections::HashMap;

pub(super) type Pieces = HashMap<u64, Vec<u64>>;

// A byte-level BPE word after whitespace may be one or two pieces after a
// quote. This proposes a spelling only. The model verifies every token.
pub(super) fn pieces(vocab: &[String], prompts: &[Vec<u64>]) -> Pieces {
    let reverse: HashMap<_, _> = vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i as u64))
        .collect();
    let mut out = Pieces::new();
    for &id in prompts.iter().flatten() {
        let Some(word) = vocab[id as usize]
            .strip_prefix('Ġ')
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if let Some(&single) = reverse.get(word) {
            out.insert(id, vec![single]);
            continue;
        }
        for (split, _) in word.char_indices().rev().take_while(|&(i, _)| i > 0) {
            let (a, b) = word.split_at(split);
            if let (Some(&first), Some(&last)) = (reverse.get(a), reverse.get(b)) {
                out.insert(id, vec![first, last]);
                break;
            }
        }
    }
    out
}

pub(super) fn plan(prompt: &[u64], map: &Pieces) -> Option<Vec<u64>> {
    if map.is_empty() {
        return None;
    }
    let mut result = None;
    for a in prompt.len().saturating_sub(96)..=prompt.len().checked_sub(10)? {
        let source = &prompt[a.saturating_sub(8192)..a];
        let example = &prompt[a..];
        for i in source_hits(None, source, a, &example[..4]) {
            let delim = source[i - 1];
            let Some(width @ 7..=32) = source[i..].iter().take(33).position(|&x| x == delim) else {
                continue;
            };
            let first = &source[i..i + width];
            let Some(word) = map.get(&first[4]) else {
                continue;
            };
            // Learn the syntax surrounding a key, a word and a trailing field.
            for b in 5..=20.min(example.len().saturating_sub(word.len() + 4)) {
                if !example[b..].starts_with(word) {
                    continue;
                }
                let after = b + word.len();
                for c in after + 1..=example.len() - 3 {
                    let len = first[5..]
                        .iter()
                        .rev()
                        .zip(example[..c].iter().rev())
                        .take_while(|(x, y)| x == y)
                        .count();
                    if len < 2 || c - len <= after || example.len() - c > 16 {
                        continue;
                    }
                    let mut draft = Vec::new();
                    for row in source[i + width + 1..].chunks_exact(width + 1) {
                        if row[width] != delim {
                            break;
                        }
                        let Some(value) = map.get(&row[4]) else { break };
                        if !draft.is_empty() {
                            draft.extend_from_slice(&example[c..]);
                        }
                        draft.extend_from_slice(&row[..4]);
                        draft.extend_from_slice(&example[4..b]);
                        draft.extend_from_slice(value);
                        draft.extend_from_slice(&example[after..c - len]);
                        draft.extend_from_slice(&row[width - len..width]);
                    }
                    if draft.len() >= 6 {
                        if result.as_ref().is_some_and(|prev| prev != &draft) {
                            return None;
                        }
                        result = Some(draft);
                    }
                }
            }
        }
    }
    result
}

pub(super) fn next(plan: &[u64], generated: &[u64]) -> Option<[u64; 5]> {
    plan.strip_prefix(generated)?.get(..5)?.try_into().ok()
}

#[test]
fn word_variants_and_fallback() {
    let vocab = [
        "Ġink", "ink", "Ġglue", "gl", "ue", "Ġ", "Ġother", "Ġ文字", "文", "字",
    ]
    .map(String::from);
    let map = pieces(&vocab, &[vec![0, 2, 5, 6, 7]]);
    assert_eq!(
        map,
        Pieces::from([(0, vec![1]), (2, vec![3, 4]), (7, vec![8, 9])])
    );
    let mut prompt = vec![
        99, 10, 11, 12, 13, 0, 14, 15, 99, 16, 17, 18, 19, 2, 20, 21, 99, 10, 11, 12, 13, 30, 1,
        31, 14, 15, 32, 33, 34,
    ];
    let guess = plan(&prompt, &map).unwrap();
    assert_eq!(guess, [16, 17, 18, 19, 30, 3, 4, 31, 20, 21]);
    assert_eq!(next(&guess, &[16, 17]), Some([18, 19, 30, 3, 4]));
    assert_eq!(next(&guess, &[16, 99]), None);
    assert_eq!(next(&guess, &guess[..6]), None);
    assert_eq!(next(&guess, &prompt), None);
    prompt[16] = 98;
    for n in 0..=prompt.len() {
        assert!(plan(&prompt[..n], &map).is_none());
    }
}
