//! Speculative continuations learned from a worked record at the end of the prompt.
use super::source_hits;
use std::collections::HashMap;

pub(super) type Pieces = HashMap<u64, Vec<u64>>;

// A byte-level BPE word after whitespace may be one or two pieces after a
// quote. This proposes a spelling only. The model verifies every token.
pub(super) fn pieces(vocab: &[&str], prompts: &[Vec<u64>]) -> Pieces {
    // Filter by byte pairs before hashing. Include both sides of every
    // possible split, then do exact comparisons in the reverse map.
    let mut wanted = [0u64; 1024];
    let key = |s: &str| match s.as_bytes() {
        [a, b, ..] => u16::from_le_bytes([*a, *b]) as usize,
        [a] => *a as usize,
        [] => 0,
    };
    for &id in prompts.iter().flatten() {
        if let Some(word) = vocab[id as usize].strip_prefix('Ġ') {
            for (i, _) in word.char_indices() {
                for part in [&word[i..], &word[..i]] {
                    let k = key(part);
                    wanted[k / 64] |= 1 << (k % 64);
                }
            }
        }
    }
    let reverse: HashMap<_, _> = vocab
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| {
            let k = key(s);
            (wanted[k / 64] & (1 << (k % 64)) != 0).then_some((s, i as u64))
        })
        .collect();
    resolve(vocab, prompts, &reverse)
}

#[cfg(test)]
pub(super) fn owned_pieces(vocab: &[String], prompts: &[Vec<u64>]) -> Pieces {
    let reverse = vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i as u64))
        .collect();
    resolve(vocab, prompts, &reverse)
}

fn resolve(
    vocab: &[impl AsRef<str>],
    prompts: &[Vec<u64>],
    reverse: &HashMap<&str, u64>,
) -> Pieces {
    let mut out = Pieces::new();
    for &id in prompts.iter().flatten() {
        let Some(word) = vocab[id as usize]
            .as_ref()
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
    from_example(prompt, prompt.len(), map)
}

// Wait for a committed second key, including when a verification crossed
// the boundary. Only the original prompt may supply the source table.
pub(super) fn online(
    row: &[u64],
    prompt: usize,
    scanned: &mut usize,
    map: &Pieces,
) -> Option<Vec<u64>> {
    let generated = &row[prompt..];
    let input = &row[prompt.saturating_sub(8192)..prompt];
    while *scanned < generated.len().min(128) {
        *scanned += 1;
        let Some(at) = scanned.checked_sub(4) else {
            continue;
        };
        if at == 0 || !input.windows(4).any(|w| w == &generated[at..*scanned]) {
            continue;
        }
        let Some(rest) = from_example(&row[..prompt + at], prompt, map) else {
            continue;
        };
        if rest.len() >= generated.len() - at + 5 && rest.starts_with(&generated[at..]) {
            let mut result = generated[..at].to_vec();
            result.extend(rest);
            return Some(result);
        }
    }
    None
}

fn from_example(prompt: &[u64], source_end: usize, map: &Pieces) -> Option<Vec<u64>> {
    if map.is_empty() {
        return None;
    }
    let mut result = None;
    for a in prompt.len().saturating_sub(96)..=prompt.len().checked_sub(10)? {
        let end = a.min(source_end);
        let source = &prompt[end.saturating_sub(8192)..end];
        let example = &prompt[a..];
        for i in source_hits(None, source, end, &example[..4]) {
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
    let tail = plan
        .strip_prefix(generated)
        .or_else(|| anchored_tail(plan, generated))?;
    tail.first_chunk().copied()
}

// Require the same unique match as the five-token proposal.
pub(super) fn anchored_tail<'a>(plan: &'a [u64], generated: &[u64]) -> Option<&'a [u64]> {
    let n = generated.len();
    let key = generated.last_chunk::<8>()?;
    let start = n.saturating_sub(40);
    let window = plan.get(start..plan.len().min(n.saturating_add(32)))?;
    let end = anchor(window, key);
    if end == 0 {
        return None;
    }
    plan.get(start + end..)
}

// Only search the original prompt, never another lane or speculative tokens.
pub(super) fn prompt_extension(
    input: &[u64],
    generated: &[u64],
    first: [u64; 5],
) -> Option<[u64; 11]> {
    let next = prompt_tail(input, generated)?.first_chunk::<11>()?;
    next.starts_with(&first).then_some(*next)
}

pub(super) fn prompt_tail<'a>(input: &'a [u64], generated: &[u64]) -> Option<&'a [u64]> {
    let key = generated.last_chunk::<12>()?;
    let end = anchor(input, key);
    if end == 0 {
        return None;
    }
    input.get(end..)
}

#[cfg(any(test, not(qrox_blood)))]
fn rust_anchor(window: &[u64], key: &[u64]) -> usize {
    let mut hits = window
        .windows(key.len())
        .enumerate()
        .filter(|(_, w)| *w == key);
    match (hits.next(), hits.next()) {
        (Some((i, _)), None) => i + key.len(),
        _ => 0,
    }
}

#[cfg(not(qrox_blood))]
use rust_anchor as anchor;

#[cfg(qrox_blood)]
fn anchor(window: &[u64], key: &[u64]) -> usize {
    unsafe extern "C" {
        fn qrox_anchor(a: *const u64, na: usize, b: *const u64, nb: usize) -> u64;
        fn blood_last_trap_code() -> i32;
    }
    // SAFETY: both slices are borrowed read-only for the duration of the call.
    unsafe {
        let end = qrox_anchor(window.as_ptr(), window.len(), key.as_ptr(), key.len());
        assert_eq!(blood_last_trap_code(), 0, "Blood anchor trap");
        end as usize
    }
}

#[test]
fn unique_anchor_only() {
    let plan: Vec<_> = (0..96).collect();
    for offset in 0..=64 {
        let key = plan[offset..].first_chunk::<8>().unwrap();
        for end in 0..=72 {
            assert_eq!(anchor(&plan[..end], key), rust_anchor(&plan[..end], key));
        }
        let mut generated = vec![99; 32];
        generated.extend(key);
        assert_eq!(
            next(&plan, &generated).unwrap(),
            plan[offset + 8..offset + 13]
        );
    }
    assert!(next(&plan, &[99, 1, 2, 3, 4, 5, 6, 7]).is_none());
    assert!(next(&plan, &plan[33..41]).is_none());
    assert!(next(&[1; 32], &[99, 1, 1, 1, 1, 1, 1, 1, 1]).is_none());
    assert!(next(&plan, &[2; 256]).is_none());
}

#[test]
fn sparse_matches_full_reverse_with_collisions_and_duplicates() {
    let vocab = [
        "",
        "Ġabxy",
        "a",
        "bxy",
        "ab",
        "xy",
        "abzz",
        "ab",
        "Ġ字a",
        "字",
        "Ġa",
        "Ġ",
        "Ġmissing",
    ];
    let rows = [vec![1, 1, 8], vec![10, 11, 12]];
    let map = pieces(&vocab, &rows);
    assert_eq!(map, owned_pieces(&vocab.map(String::from), &rows));
    assert_eq!(map[&1], [7, 5]);
    assert_eq!(map[&8], [9, 2]);
}

#[test]
fn word_variants_and_fallback() {
    let vocab = [
        "Ġink", "ink", "Ġglue", "gl", "ue", "Ġ", "Ġother", "Ġ文字", "文", "字",
    ];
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
    let n = 18;
    let end = prompt.len();
    prompt.extend_from_slice(&guess[..5]);
    let mut scanned = 0;
    assert!(online(&prompt[..end + 3], n, &mut scanned, &map).is_none());
    let found = online(&prompt, n, &mut scanned, &map).unwrap();
    assert_eq!(&found[..end - n], &prompt[n..end]);
    assert_eq!(&found[end - n..], &guess);
    // A real key with the wrong following delimiter, a different key,
    // or a generated table must never establish a persistent plan.
    for index in [end, end + 4] {
        let mut wrong = prompt.clone();
        wrong[index] += 1;
        assert!(online(&wrong, n, &mut 0, &map).is_none());
    }
    assert!(online(&prompt, 1, &mut 0, &map).is_none());
    let mut late = vec![77; 128];
    late.extend_from_slice(&prompt[n..]);
    assert!(online(&[&prompt[..n], &late].concat(), n, &mut 0, &map).is_none());
    prompt.truncate(end);
    prompt[16] = 98;
    for n in 0..=prompt.len() {
        assert!(plan(&prompt[..n], &map).is_none());
    }
}

pub(super) fn candidate(
    plan: &[u64],
    generated: &[u64],
    waiting: bool,
    reuse: bool,
    span: bool,
) -> Option<[u64; 5]> {
    if !waiting {
        if let Some(ids) = next(plan, generated) {
            return Some(ids);
        }
    }
    if reuse {
        resume(plan, generated).or_else(|| {
            if !span {
                return None;
            }
            // A variable-length field can invalidate the prefix permanently.
            // Accept a short anchor only within five positions of the expected end.
            let key = generated.last_chunk::<4>()?;
            let start = generated.len().saturating_sub(9);
            let window = plan.get(start..plan.len().min(generated.len() + 5))?;
            let end = anchor(window, key);
            if end == 0 {
                return None;
            }
            plan.get(start + end..)?.first_chunk().copied()
        })
    } else {
        None
    }
}

// Standard recovery requires a confirmed prefix and at most one edit.
fn resume(plan: &[u64], generated: &[u64]) -> Option<[u64; 5]> {
    let common = plan
        .iter()
        .zip(generated)
        .take_while(|(a, b)| a == b)
        .count();
    let rest = &generated[common..];
    let offset = if rest.is_empty() {
        0
    } else {
        if !(4..=12).contains(&rest.len()) {
            return None;
        }
        let end = realign(&plan[common..], rest);
        if end == 0 {
            return None;
        }
        end
    };
    plan.get(common + offset..)?.first_chunk().copied()
}

#[cfg(any(test, not(qrox_blood)))]
fn rust_realign(plan: &[u64], emitted: &[u64]) -> usize {
    if emitted.len() < 4 {
        return 0;
    }
    let mut ends = (0..=2).filter_map(|shift| {
        let end = emitted.len() - 1 + shift;
        (plan.get(shift..end) == Some(&emitted[1..])
            && (shift != 2 || plan.get(1) == emitted.first()))
        .then_some(end)
    });
    match (ends.next(), ends.next()) {
        (Some(end), None) => end,
        _ => 0,
    }
}

#[cfg(not(qrox_blood))]
use rust_realign as realign;
#[cfg(qrox_blood)]
fn realign(plan: &[u64], emitted: &[u64]) -> usize {
    unsafe extern "C" {
        fn qrox_realign(p: *const u64, np: usize, e: *const u64, ne: usize) -> u64;
        fn blood_last_trap_code() -> i32;
    }
    // SAFETY: the exported function only reads these slices during this call.
    unsafe {
        let end = qrox_realign(plan.as_ptr(), plan.len(), emitted.as_ptr(), emitted.len());
        assert_eq!(blood_last_trap_code(), 0, "Blood realign trap");
        end as usize
    }
}

#[test]
fn single_edit_alignment() {
    let p: Vec<u64> = (1..=24).collect();
    assert_eq!(resume(&p, &[1, 2, 0, 3, 4]), None);
    assert_eq!(resume(&p, &[1, 2, 0, 3, 4, 5]), Some([6, 7, 8, 9, 10]));
    assert_eq!(resume(&p, &[1, 2, 0, 4, 5, 6]), Some([7, 8, 9, 10, 11]));
    assert_eq!(resume(&p, &[1, 2, 4, 5, 6, 7]), Some([8, 9, 10, 11, 12]));
    assert_eq!(resume(&p, &[1, 2, 0, 5, 6, 7]), None);
    assert_eq!(resume(&[1; 20], &[9, 1, 1, 1]), None);
    for bits in 0u64..1024 {
        let ids: [u64; 10] = std::array::from_fn(|i| (bits >> i) & 1u64);
        for n in 0..=10 {
            let (p, e) = ids.split_at(n);
            assert_eq!(realign(p, e), rust_realign(p, e));
        }
    }
}

#[test]
fn span_plan_requires_unique_nearby_anchor() {
    let plan: Vec<u64> = (0..32).collect();
    let row = [90, 91, 92, 3, 4, 5, 6];
    assert_eq!(
        candidate(&plan, &row, true, true, true),
        Some([7, 8, 9, 10, 11])
    );
    assert_eq!(candidate(&plan, &row, true, true, false), None);
    assert_eq!(candidate(&plan, &row, true, false, true), None);
    assert_eq!(candidate(&plan, &row[..6], true, true, true), None);
    assert_eq!(
        candidate(&plan, &[90, 91, 92, 9, 10, 11, 12], true, true, true),
        None
    );
    let mut repeated = plan.clone();
    repeated[7..11].copy_from_slice(&row[3..]);
    assert_eq!(candidate(&repeated, &row, true, true, true), None);
}
