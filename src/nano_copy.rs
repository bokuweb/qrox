//! Draft only from the current slot's already observed tokens.
pub mod cost;
mod fields;
mod tool;
const MAX_MATCH: usize = 32;

// Let slice::contains skip whole blocks without branching on each token.
// Visit hits newest first to preserve suffix tie breaking and anchor order.
fn occurrences(h: &[i32], token: i32) -> impl Iterator<Item = usize> + '_ {
    const BLOCK: usize = 32;
    // An explicit range keeps the standalone server object independent
    // of the Rust panic runtime used by the generic Chunks iterator.
    (0..h.len().div_ceil(BLOCK))
        .rev()
        .map(move |base| {
            let start = base * BLOCK;
            (
                base,
                h.get(start..h.len().min(start + BLOCK)).unwrap_or_default(),
            )
        })
        .filter(move |(_, chunk)| chunk.contains(&token))
        .flat_map(move |(base, chunk)| {
            chunk
                .iter()
                .enumerate()
                .rev()
                .filter_map(move |(i, &v)| (v == token).then_some(base * BLOCK + i))
        })
}

/// Resume a literal draft only at a unique eight-token anchor. Count matches
/// at the very end too: they make an earlier continuation ambiguous.
pub fn candidate_resume(hint: &[i32], generated: &[i32], last: i32) -> usize {
    const PREV: usize = 7;
    if hint.len() <= PREV + 1
        || hint.len() > 16384
        || generated.len() < PREV
        || generated.len() > 16384
        || last < 0
    {
        return hint.len();
    }
    let suffix = &generated[generated.len() - PREV..];
    let mut found = None;
    for end in occurrences(hint, last) {
        if end < PREV {
            break;
        }
        if hint.get(end - PREV..end) == Some(suffix) {
            if found.is_some() {
                return hint.len();
            }
            found = Some(end + 1);
        }
    }
    found.unwrap_or(hint.len())
}

/// # Safety
/// Both pointers refer to readable token arrays of the stated lengths.
#[no_mangle]
pub unsafe extern "C" fn qrox_candidate_resume(
    hint: *const i32,
    n: usize,
    generated: *const i32,
    pos: usize,
    last: i32,
) -> usize {
    if hint.is_null() || generated.is_null() || n > 16384 || pos > 16384 {
        return n;
    }
    unsafe {
        candidate_resume(
            core::slice::from_raw_parts(hint, n),
            core::slice::from_raw_parts(generated, pos),
            last,
        )
    }
}

#[test]
fn candidate_resume_requires_one_complete_anchor() {
    let hint = [50, 51, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    for prefix in [0, 1, 2, 5] {
        let mut generated = [99; 12];
        generated[prefix..prefix + 7].copy_from_slice(&hint[2..9]);
        assert_eq!(candidate_resume(&hint, &generated[..prefix + 7], 8), 10);
        assert_eq!(
            candidate_resume(&hint, &generated[..prefix + 7], 9),
            hint.len()
        );
    }
    assert_eq!(candidate_resume(&hint, &hint[3..9], 8), hint.len());
    let repeated = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(candidate_resume(&repeated, &hint[2..9], 8), repeated.len());
    assert_eq!(candidate_resume(&[3; 64], &[3; 7], 3), 64);
    assert_eq!(candidate_resume(&[3; 16385], &[3; 7], 3), 16385);
}

/// Return the index following the longest prior suffix match, or history.len().
/// On ties prefer the most recent continuation. The newest sampled token is
/// not yet in history. Never propose a continuation from outside history.
pub fn continuation(history: &[i32], last: i32, minimum: usize) -> usize {
    let mut start = history.len();
    if !(1..=MAX_MATCH).contains(&minimum) || history.len() <= minimum {
        return start;
    }
    let mut best = minimum - 1;
    for end in occurrences(&history[..history.len() - 1], last) {
        if end < best {
            break;
        }

        let matched = 1 + history
            .iter()
            .take(end)
            .rev()
            .zip(history.iter().rev())
            .take(MAX_MATCH - 1)
            .take_while(|(a, b)| a == b)
            .count();
        if matched > best {
            start = end + 1;
            best = matched;
            if best == MAX_MATCH {
                break;
            }
        }
    }
    start
}

/// Copy the shared continuation of two prior contexts. In the second
/// pass, allow a different final token after the same two-token key.
/// Both values must have been observed with a continuation in this slot.
pub fn consensus(h: &[i32], last: i32, depth: usize) -> &[i32] {
    if h.len() < 5 || depth == 0 {
        return &[];
    }
    let mut best: &[i32] = &[];
    for wildcard in [false, true] {
        let mut recent: Option<(i32, &[i32])> = None;
        // Ignore the last history token as it has no known continuation.
        for (i, window) in h.windows(2).enumerate().rev().skip(1) {
            if wildcard {
                if i == 0 || h.get(i - 1) != h.get(h.len() - 2) || window[0] != h[h.len() - 1] {
                    continue;
                }
            } else if window[1] != last || window[0] != h[h.len() - 1] {
                continue;
            }
            let Some(b) = h.get(i + 2..) else {
                continue;
            };
            let Some((value, a)) = recent else {
                recent = Some((window[1], b));
                continue;
            };
            if wildcard && window[1] == value {
                continue;
            }
            let n = a
                .iter()
                .zip(b)
                .take(depth)
                .take_while(|(x, y)| x == y)
                .count();
            if n > best.len() {
                best = a.get(..n).unwrap_or_default();
            }
            break;
        }
    }
    best
}

/// # Safety
/// For nonzero lengths tokens must reference n initialized tokens, and
/// out must reference capacity writable tokens disjoint from the input.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_consensus(
    tokens: *const i32,
    n: usize,
    last: i32,
    out: *mut i32,
    capacity: usize,
) -> usize {
    if n == 0 || capacity == 0 {
        return 0;
    }
    let draft = consensus(core::slice::from_raw_parts(tokens, n), last, capacity);
    core::ptr::copy_nonoverlapping(draft.as_ptr(), out, draft.len());
    draft.len()
}

/// # Safety
/// For n > 0, tokens points to n initialized, immutable llama_token values.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_continuation(
    tokens: *const i32,
    n: usize,
    last: i32,
    minimum: usize,
) -> usize {
    if n == 0 {
        return 0;
    }
    continuation(core::slice::from_raw_parts(tokens, n), last, minimum)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn consensus_stops_at_first_difference() {
        let h = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 7, 1];
        assert_eq!(consensus(&h, 2, 7), &[3, 4]);
        assert_eq!(consensus(&h, 2, 1), &[3]);
        assert!(consensus(&h[..7], 2, 7).is_empty());
        assert!(consensus(&h, 2, 0).is_empty());
    }
    #[test]
    fn consensus_across_variable_values() {
        let h = [1, 2, 9, 4, 5, 6, 1, 2, 8, 4, 5, 7, 1, 2];
        let mut out = [-1; 4];
        let n = unsafe { qrox_nano_consensus(h.as_ptr(), h.len(), 10, out.as_mut_ptr().add(1), 2) };
        assert_eq!((n, out), (2, [-1, 4, 5, -1]));
        let mut repeated = h;
        repeated[8] = 9;
        assert!(consensus(&repeated, 10, 7).is_empty());
    }
    #[test]
    fn longest_beats_recent_and_ties_favor_recent() {
        let h = [1, 2, 3, 4, 5, 6, 9, 2, 3, 4, 8, 1, 2, 3];
        assert_eq!(continuation(&h, 4, 3), 4);
        assert_eq!(continuation(&h[1..], 4, 3), 9);
        assert_eq!(continuation(&h, 4, 5), h.len());
    }
    #[test]
    fn repeated_keys_preserve_long_context() {
        let mut h = [0; 110];
        let key = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        h[0] = 42;
        for row in h.chunks_exact_mut(11) {
            row[1..10].copy_from_slice(&key);
        }
        h[99] = 42;
        // Eight nearer matches share only nine tokens with this suffix.
        assert_eq!(continuation(&h[..108], 9, 3), 10);
        // The cap deterministically chooses the nearest of equal matches.
        assert_eq!(continuation(&[3; 128], 3, 3), 127);
    }
    #[test]
    fn exhaustive_short_histories() {
        for len in 0..=10 {
            for bits in 0..1usize << len {
                let values: [i32; 10] = core::array::from_fn(|i| ((bits >> i) & 1) as i32);
                let h = &values[..len];
                for last in [0, 1] {
                    for min in 1..=4 {
                        let expected = (min..len)
                            .rev()
                            .find_map(|width| {
                                (width..len).rev().find(|&pos| {
                                    h[pos - 1] == last
                                        && h[..pos - 1].ends_with(&h[len + 1 - width..])
                                })
                            })
                            .unwrap_or(len);
                        assert_eq!(continuation(h, last, min), expected);
                    }
                }
            }
        }
        assert_eq!(continuation(&[7; 256], 7, 3), 255);
    }
}
/// Wait for the target to emit a delimiter after a variable-length field.
/// Match two distinct previous values for that key and delimiter, or three
/// exact two-token contexts. Never look past the current slot's history.
pub fn anchored(h: &[i32], last: i32, depth: usize) -> &[i32] {
    if depth == 0 || h.len() < 5 {
        return &[];
    }
    let mut best: &[i32] = &[];
    let exact = [h[h.len() - 1], last];
    for gap in 0..=4 {
        let Some(split) = h.len().checked_sub(gap + 2) else {
            break;
        };
        let key = if gap == 0 {
            &exact[..]
        } else {
            h.get(split..split + 2).unwrap_or_default()
        };
        let mut first: Option<&[i32]> = None;
        let mut common: &[i32] = &[];
        let mut matches = 0;
        let &[first_token, second_token] = key else {
            continue;
        };
        for i in occurrences(&h[..h.len() - 2], first_token) {
            if h.get(i + 1) != Some(&second_token) {
                continue;
            }
            let Some(tail) = h.get(i + 2..) else { continue };
            let (value, following) = if gap == 0 {
                (&[][..], tail)
            } else {
                let Some(j) = tail
                    .iter()
                    .enumerate()
                    .skip(1)
                    .take(4)
                    .find_map(|(j, &v)| (v == last).then_some(j))
                else {
                    continue;
                };
                if i + 2 + j >= split {
                    continue;
                }
                let value = tail.get(..j).unwrap_or_default();
                if first == Some(value) {
                    continue;
                }
                // Two records can differ in the value but still share a
                // fixed field (e.g. a unit). If that field has changed,
                // their common suffix is weak evidence for this record.
                // Only compare equal widths so offsets remain aligned.
                if let Some(prev) = first {
                    let current = h.get(split + 2..).unwrap_or_default();
                    if prev.len() == j
                        && current.len() == j
                        && prev
                            .iter()
                            .zip(value)
                            .zip(current)
                            .any(|((x, y), z)| x == y && x != z)
                        && common.first().is_some_and(|&next| {
                            // A changed field alone is not enough. Require
                            // an older counterexample to the predicted suffix.
                            occurrences(
                                h.get(i.saturating_sub(256)..i).unwrap_or_default(),
                                first_token,
                            )
                            .any(|offset| {
                                let k = i.saturating_sub(256) + offset;
                                h.get(k + 1) == Some(&second_token)
                                    && h.get(k + 2 + j) == Some(&last)
                                    && k + 3 + j < i
                                    && h.get(k + 3 + j) != Some(&next)
                            })
                        })
                    {
                        break;
                    }
                }
                (value, tail.get(j + 1..).unwrap_or_default())
            };
            matches += 1;
            if matches == 1 {
                first = Some(value);
                common = following.get(..depth).unwrap_or(following);
            } else {
                let n = common
                    .iter()
                    .zip(following)
                    .take_while(|(x, y)| x == y)
                    .count();
                if n <= best.len() {
                    break;
                }
                common = common.get(..n).unwrap_or_default();
                if gap != 0 || matches == 3 {
                    best = common;
                    if best.len() == depth {
                        return best;
                    }
                    break;
                }
            }
        }
    }
    best
}

/// # Safety
/// Same input and output buffer requirements as qrox_nano_consensus.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_anchored(
    tokens: *const i32,
    n: usize,
    last: i32,
    out: *mut i32,
    capacity: usize,
) -> usize {
    if n == 0 || capacity == 0 {
        return 0;
    }
    let draft = anchored(core::slice::from_raw_parts(tokens, n), last, capacity);
    core::ptr::copy_nonoverlapping(draft.as_ptr(), out, draft.len());
    draft.len()
}

#[test]
fn anchor_waits_for_delimiter() {
    let h = [
        1, 2, 10, 3, 4, 5, 6, 1, 2, 11, 12, 3, 4, 5, 7, 1, 2, 13, 14, 15,
    ];
    assert!(anchored(&h[..19], 15, 7).is_empty());
    assert_eq!(anchored(&h, 3, 7), &[4, 5]);
    let mut out = [-1; 3];
    let n = unsafe { qrox_nano_anchored(h.as_ptr(), h.len(), 3, out.as_mut_ptr().add(1), 1) };
    assert_eq!((n, out), (1, [-1, 4, -1]));
    assert!(anchored(&[1, 2, 9, 3, 4, 1, 2, 9, 3, 4, 1, 2, 11], 3, 7).is_empty());
    assert!(anchored(&h, 3, 0).is_empty());
}

#[test]
fn anchored_variable_field_respects_stable_positions() {
    let mut h = [
        1, 2, 9, 70, 29, 3, 8, 5, 6, 1, 2, 10, 70, 30, 3, 4, 5, 6, 1, 2, 11, 70, 31, 3, 4, 5, 7, 1,
        2, 12, 70, 32,
    ];
    assert_eq!(anchored(&h, 3, 8), &[4, 5]);
    h[30] = 71;
    assert_eq!(anchored(&h[9..], 3, 8), &[4, 5]);
    assert!(anchored(&h, 3, 8).is_empty());
    // A shorter value does not establish an aligned contradiction.
    assert_eq!(anchored(&h[..31], 3, 8), &[4, 5]);
}

#[test]
fn exact_anchor_requires_three_contexts() {
    let h = [1, 2, 3, 4, 6, 1, 2, 3, 4, 7, 1, 2, 3, 4, 8, 1];
    assert_eq!(anchored(&h, 2, 7), &[3, 4]);
    assert!(anchored(&h[5..], 2, 7).is_empty());
}

/// Prefer agreement across examples. When that fails, allow a single
/// long exact match to continue copying values from this slot.
pub fn unaligned_hybrid(h: &[i32], last: i32, depth: usize, prompt: usize) -> &[i32] {
    let base = anchored(h, last, depth);
    if !base.is_empty() {
        return base;
    }
    let start = continuation(h, last, 8);
    // Leave the final prompt token (often a partial field or delimiter)
    // to the target and never splice the first generated token onto it.
    let end = if start <= prompt && prompt <= h.len() {
        prompt.saturating_sub(1)
    } else {
        h.len()
    };
    let tail = h.get(start..end).unwrap_or_default();
    tail.get(..depth).unwrap_or(tail)
}

/// Two earlier records at the same stride must agree with at least five
/// of the last six history tokens. Copy only up to the next varying field.
/// An empty prefix is evidence against drafting at this position.
fn periodic(h: &[i32], last: i32, depth: usize, prompt: usize) -> Option<&[i32]> {
    let n = h.len();
    for stride in 6..=128.min(n.saturating_sub(6) / 2) {
        let a = n - stride;
        let b = a - stride;
        if h.get(a) == h.get(b) && h.get(a) != Some(&last) {
            continue;
        }
        let matches = (1..=6)
            .filter(|&j| h.get(n - j) == h.get(a - j) && h.get(a - j) == h.get(b - j))
            .count();
        if matches < 5 {
            continue;
        }
        let tail = |i: usize| {
            let end = if i < prompt && prompt <= n {
                prompt.saturating_sub(1).min(i + stride)
            } else {
                i + stride
            };
            h.get(i + 1..end).unwrap_or_default()
        };
        let recent = tail(a);
        let len = recent
            .iter()
            .zip(tail(b))
            .take(depth)
            .take_while(|(x, y)| x == y)
            .count();
        if len == stride - 1 && h.get(a) == h.get(b) {
            continue;
        }
        return recent.get(..len);
    }
    None
}

pub fn hybrid(h: &[i32], last: i32, depth: usize, prompt: usize) -> &[i32] {
    periodic(h, last, depth, prompt).unwrap_or_else(|| unaligned_hybrid(h, last, depth, prompt))
}

/// # Safety
/// Same input and output buffer requirements as qrox_nano_consensus.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_hybrid(
    tokens: *const i32,
    n: usize,
    last: i32,
    out: *mut i32,
    capacity: usize,
    prompt: usize,
) -> usize {
    if n == 0 || capacity == 0 {
        return 0;
    }
    let draft = hybrid(
        core::slice::from_raw_parts(tokens, n),
        last,
        capacity,
        prompt,
    );
    core::ptr::copy_nonoverlapping(draft.as_ptr(), out, draft.len());
    draft.len()
}

#[test]
fn hybrid_requires_long_match_and_bounds_ffi_output() {
    let h = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7];
    assert!(hybrid(&h[..18], 7, 7, 12).is_empty());
    assert!(hybrid(&h, 8, 0, 12).is_empty());
    assert_eq!(hybrid(&h, 8, 7, 0), &[9, 10, 11, 0, 1, 2, 3]);
    assert_eq!(hybrid(&h, 8, 7, 12), &[9, 10, 11]);
    assert!(hybrid(&h, 8, 7, 8).is_empty());
    let mut out = [-1; 3];
    unsafe {
        assert_eq!(
            qrox_nano_hybrid(h.as_ptr(), h.len(), 8, out.as_mut_ptr(), 2, 12),
            2
        );
        assert_eq!(
            qrox_nano_hybrid(core::ptr::null(), 0, 8, core::ptr::null_mut(), 2, 0),
            0
        );
    }
    assert_eq!(out, [9, 10, -1]);
}

#[test]
fn periodic_stops_before_varying_field_and_prompt_boundary() {
    let h = [
        1, 2, 3, 4, 5, 6, 10, 7, 8, 31, 1, 2, 3, 4, 5, 6, 11, 7, 8, 32, 1, 2, 3, 4, 5, 6,
    ];
    assert_eq!(periodic(&h, 12, 7, 0), Some(&[7, 8][..]));
    assert_eq!(periodic(&h, 12, 1, 0), Some(&[7][..]));
    assert_eq!(periodic(&h, 12, 7, 19), Some(&[7][..]));
    assert_eq!(periodic(&h, 12, 7, 18), Some(&[][..]));
    let mut h = h.to_vec();
    h.extend([12, 7, 8]);
    assert_eq!(periodic(&h, 33, 7, 0), Some(&[1, 2, 3, 4, 5, 6][..]));
}

#[test]
fn periodic_requires_two_aligned_contexts() {
    let mut h = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].repeat(2);
    assert_eq!(periodic(&h, 1, 7, 0), None);
    h.extend([1, 2, 3, 4, 5, 6]);
    assert_eq!(periodic(&h, 99, 7, 0), None);
    h[20] = 42;
    h[21] = 43;
    assert_eq!(periodic(&h, 7, 7, 0), None);
}

/// IDs in decimal order for 0..9, 00..99 and 000..999. -1 means absent.
pub const DECIMALS: usize = 1110;

fn advance<const STRIDED: bool>(ids: &[i32; DECIMALS], x: i32, y: i32, z: i32) -> Option<i32> {
    if x < 0 || y < 0 || z < 0 {
        return None;
    }
    let i = ids.iter().position(|&t| t == x)?;
    let range = match i {
        0..10 => 0..10,
        10..110 => 10..110,
        _ => 110..DECIMALS,
    };
    // Keep the common +1 path to one vocabulary lookup.
    if i + 3 < range.end && ids[i + 1] == y && ids[i + 2] == z {
        return (ids[i + 3] >= 0).then(|| ids[i + 3]);
    }
    if !STRIDED || x == y || y == z || x == z {
        return None;
    }
    // Decimal pieces are grouped by printed width. Never carry into
    // another group or infer a token across a missing vocabulary entry.
    let j = range.start + ids.get(range.clone())?.iter().position(|&t| t == y)?;
    let k = (2 * j).checked_sub(i)?;
    let next = (2 * k).checked_sub(j)?;
    let token = *ids.get(next)?;
    (range.contains(&k) && *ids.get(k)? == z && range.contains(&next) && token >= 0)
        .then_some(token)
}

// Only unpadded positive decimal tokens. A dependent field must track
// the same integer scale in two past records and divide the new value.
fn scaled_field(ids: &[i32; DECIMALS], keys: [i32; 3], x: i32, y: i32) -> Option<i32> {
    let value = |token: i32| {
        if token < 0 {
            return None;
        }
        match ids.iter().position(|&id| id == token)? {
            i @ 1..=9 => Some(i),
            i @ 20..=109 => Some(i - 10),
            i @ 210..=1109 => Some(i - 110),
            _ => None,
        }
    };
    let [a, b, c] = keys.map(value);
    let (a, b, c, x, y) = (a?, b?, c?, value(x)?, value(y)?);
    if a <= x || a % x != 0 || b * x != a * y || c % (a / x) != 0 {
        return None;
    }
    let z = c / (a / x);
    let offset = if z < 10 {
        0
    } else if z < 100 {
        10
    } else {
        110
    };
    ids.get(offset + z).copied().filter(|&id| id >= 0)
}

// In two equally spaced examples, a varying identifier may be repeated
// later in each example. Reuse the current identifier only if both older
// examples agree on its positions and all intervening tokens.
fn repeated_field(
    h: &[i32],
    last: i32,
    ids: &[i32; DECIMALS],
    out: &mut [i32],
    minimum: usize,
) -> usize {
    let n = h.len();
    if out.len() <= minimum {
        return 0;
    }
    let read = |i: usize| h.get(i).copied().unwrap_or(last);
    for s in 8..=128.min(n.saturating_sub(5) / 2) {
        let same = |i: usize| read(i) == read(i - s) && read(i) == read(i - 2 * s);
        let Some(gap) = (0..=s.min(n - 2 * s) - 3).find(|&j| !same(n - j)) else {
            continue;
        };
        let i = n - gap;
        let (a, b, c) = (read(i - 2 * s), read(i - s), read(i));
        if a == b || a == c || b == c || !(i - 3..i).all(same) {
            continue;
        }
        let mut len = 0;
        let mut reused = false;
        let out_wide = out.len() > 16;
        for (j, slot) in out.iter_mut().take(s - gap - 1).enumerate() {
            let x = read(n + 1 + j - 2 * s);
            let y = read(n + 1 + j - s);
            *slot = if x == y {
                x
            } else if x == a && y == b {
                reused = true;
                c
            } else if reused && out_wide {
                let Some(next) = scaled_field(ids, [a, b, c], x, y) else {
                    break;
                };
                next
            } else {
                break;
            };
            len += 1;
        }
        if reused && len > minimum {
            return len;
        }
    }
    0
}

// The two-token label may start on the final prompt token. Require
// both sampled values and their continuations to come from this output.
// Leave one position for the target in an eight-position panel.
fn field_tail(h: &[i32], last: i32, prompt: usize, depth: usize) -> Option<&[i32]> {
    let generated = h.get(prompt.saturating_sub(1)..)?;
    if generated.len() < 16 || depth < 4 {
        return None;
    }
    let (prefix, key) = generated.split_at_checked(generated.len() - 2)?;
    let &[a, b] = key else { return None };
    let mut end = prefix.len();
    let mut previous = || {
        let text = prefix.get(end.saturating_sub(128)..end)?;
        let i = occurrences(text, a).find(|&i| text.get(i + 1) == Some(&b))?;
        end -= text.len() - i;
        text.get(i + 2..)?.split_first()
    };
    let (&one, recent) = previous()?;
    let (&two, older) = previous()?;
    if one == two || one == last || two == last {
        return None;
    }
    let len = recent
        .iter()
        .zip(older)
        .take(8)
        .take_while(|(x, y)| x == y)
        .count();
    if !(4..=7).contains(&len) {
        return None;
    }
    // A changed value width can move the delimiter. Suppress guesses
    // after seeing a different boundary on this label.
    for _ in 0..3 {
        let Some((_, earlier)) = previous() else {
            break;
        };
        if earlier.first() != recent.first() {
            return None;
        }
    }
    recent.get(..len.min(depth))
}

#[test]
fn field_tail_requires_stable_boundaries_and_a_single_slot() {
    let h = [
        101, 102, 200, 300, 301, 302, 303, 304, 401, 402, 101, 102, 201, 300, 301, 302, 303, 304,
        403, 404, 405, 101, 102,
    ];
    assert_eq!(field_tail(&h, 202, 1, 30), Some(&h[3..8]));
    assert_eq!(field_tail(&h, 202, 1, 4), Some(&h[3..7]));
    assert_eq!(field_tail(&h, 202, 1, 3), None);
    assert_eq!(field_tail(&h, 201, 1, 30), None);
    assert_eq!(field_tail(&h, 202, 3, 30), None);
    let mut varied = [0; 30];
    varied[..7].copy_from_slice(&[101, 102, 199, 999, 300, 301, 302]);
    varied[7..].copy_from_slice(&h);
    assert_eq!(field_tail(&varied, 202, 1, 30), None);
    for (recover, single) in [(true, true), (true, false), (false, true)] {
        let mut buf = [-1; 31];
        let n = sequence_for_slots(&h, 202, 1, &[-1; DECIMALS], &mut buf[..30], recover, single);
        assert_eq!(n, if recover && single { 5 } else { 0 });
        if n > 0 {
            assert_eq!(&buf[..n], &h[3..8]);
        }
        assert_eq!(buf[30], -1);
    }
}

// Three distinct one-token items followed by the same separator.
// Stay inside the generated portion, never across a prompt boundary.
fn short_list(h: &[i32], last: i32, prompt: usize, depth: usize) -> &[i32] {
    let generated = h.get(prompt..).unwrap_or_default();
    for width in 2..=5 {
        let Some(start) = generated.len().checked_sub(3 * width) else {
            break;
        };
        let mut records = generated
            .get(start..)
            .unwrap_or_default()
            .chunks_exact(width);
        let (Some((&a, x)), Some((&b, y)), Some((&c, z))) = (
            records.next().and_then(|r| r.split_first()),
            records.next().and_then(|r| r.split_first()),
            records.next().and_then(|r| r.split_first()),
        ) else {
            continue;
        };
        if a != b
            && b != c
            && a != c
            && ![a, b, c].contains(&last)
            && x == y
            && y == z
            && !z.iter().any(|t| [a, b, c, last].contains(t))
        {
            return z.get(..depth).unwrap_or(z);
        }
    }
    &[]
}

#[test]
fn list_separator_stays_inside_generated_records() {
    let h = [99, 1, 8, 9, 2, 8, 9, 3, 8, 9];
    assert_eq!(short_list(&h, 4, 1, 30), &[8, 9]);
    assert_eq!(short_list(&h, 4, 1, 1), &[8]);
    assert!(short_list(&h, 4, 1, 0).is_empty());
    assert!(short_list(&h, 4, 2, 30).is_empty());
    assert!(short_list(&h, 3, 1, 30).is_empty());
    assert!(short_list(&h, 8, 1, 30).is_empty());
    assert!(short_list(&[1, 8, 2, 9, 3, 8], 4, 0, 30).is_empty());
    let mut out = [-1; 2];
    assert_eq!(
        sequence(&[99, 1, 8, 2, 8, 3, 8], 4, 1, &[-1; DECIMALS], &mut out),
        1
    );
    assert_eq!(out, [8, -1]);
}

/// Try a tool call prefix or periodic counter, then a repeated field or a hybrid draft.
/// All predictions still require verification.
pub fn sequence(
    h: &[i32],
    last: i32,
    prompt: usize,
    ids: &[i32; DECIMALS],
    out: &mut [i32],
) -> usize {
    sequence_with_recovery(h, last, prompt, ids, out, true)
}

// Only speculate early if the preceding copied run also started with
// a short deletion. Skip the 16 tokens already checked by the caller.
fn follows_deletion(source: &[i32], generated: &[i32], stop: usize) -> bool {
    let end = generated.len().saturating_sub(1);
    for n in 16..=128.min(stop.saturating_sub(13)).min(end.saturating_sub(12)) {
        let i = stop - n;
        let j = end - n;
        if source.get(i - 1) != generated.get(j - 1) {
            let prefix = generated.get(j - 12..j);
            return (1..=8.min(i - 12)).any(|gap| source.get(i - gap - 12..i - gap) == prefix);
        }
    }
    false
}

// A new passage can repeat the opening of the raw prompt after BOS.
// Bridge to the normal eight-token suffix match with only three guesses.
// Never use the final prompt token or a fragment of another completion.
fn prompt_restart(h: &[i32], last: i32, prompt: usize) -> Option<&[i32]> {
    let source = h.get(..prompt)?.strip_prefix(&[1])?;
    if source.get(3) != Some(&last) || source.len() < 8 {
        return None;
    }
    let generated = h.get(prompt..)?;
    if generated.len() < 11 || !generated.ends_with(source.get(..3)?) {
        return None;
    }
    // Common headings and repeated delimiters are poor restart signals.
    // A prior occurrence in this output also rules out repeated retries.
    let key = source.get(..4)?;
    if source.get(..7)?.iter().any(|&t| t < 1024)
        || key.get(..3) == key.get(1..)
        || generated.windows(4).any(|w| w == key)
    {
        return None;
    }
    source.get(4..7)
}

#[test]
fn restart_only_after_an_observed_opening_and_inside_prompt() {
    let mut h = [
        1, 1040, 1041, 1042, 1043, 1044, 1045, 1046, 1047, 100, 101, 102, 103, 104, 105, 106, 107,
        1040, 1041, 1042,
    ];
    let ids = [-1; DECIMALS];
    let mut out = [-1; 7];
    assert_eq!(sequence(&h, 1043, 9, &ids, &mut out), 3);
    assert_eq!(out, [1044, 1045, 1046, -1, -1, -1, -1]);
    assert_eq!(prompt_restart(&h, 1044, 9), None);
    assert_eq!(prompt_restart(&h, 1043, 8), None);
    assert_eq!(prompt_restart(&h, 1043, 21), None);
    h[0] = 7;
    assert_eq!(prompt_restart(&h, 1043, 9), None);
    h[0] = 1;
    h[6] = 9;
    assert_eq!(prompt_restart(&h, 1043, 9), None);
    h[6] = 1045;
    h[9..13].copy_from_slice(&[1040, 1041, 1042, 1043]);
    assert_eq!(prompt_restart(&h, 1043, 9), None);
    h[9] = 100;
    h[18] = 99;
    assert_eq!(prompt_restart(&h, 1043, 9), None);
}

// Require 12 copied tokens before a short edit and three matches after.
// Abstain on ambiguous source positions and frequent triples.
fn after_edit(h: &[i32], last: i32, prompt: usize, limit: usize) -> Option<&[i32]> {
    let generated = h.get(prompt..)?;
    if generated.len() < 14 {
        return None;
    }
    let (before, prev) = generated.split_at_checked(generated.len() - 2)?;
    let source = h.get(..prompt.checked_sub(1)?)?;
    // A deletion can resume after just two matches when a longer
    // prefix ends immediately before the pair. Search both in one pass.
    let anchor = generated
        .len()
        .checked_sub(17)
        .and_then(|i| generated.get(i..i + 16));
    let mut deletion = None;
    let mut pairs = 0;
    let mut found = None;
    let mut hits = 0;
    for end in occurrences(source, last) {
        if let Some(prefix) = anchor {
            if end >= 18 && source.get(end - 1) == prev.last() {
                pairs += 1;
                if pairs <= 8
                    && (1..=8.min(end - 17)).any(|gap| {
                        let stop = end - 1 - gap;
                        source.get(stop - 16..stop) == Some(prefix)
                            && follows_deletion(source, generated, stop)
                    })
                    && deletion.replace(end + 1).is_some()
                {
                    pairs = 9;
                }
            }
        }
        if end < 14 || source.get(end - 2..end) != Some(prev) {
            continue;
        }
        hits += 1;
        if hits > 8 {
            return None;
        }
        let matched = (0..=8.min(before.len() - 12)).any(|skip| {
            let stop = before.len() - skip;
            let anchor = before.get(stop - 12..stop);
            (0..=8.min(end - 14)).any(|gap| {
                let i = end - 2 - gap;
                (gap + skip > 0) && source.get(i - 12..i) == anchor
            })
        });
        if matched && found.replace(end + 1).is_some() {
            return None;
        }
    }
    let (start, cap) = match found {
        Some(start) => (start, 5),
        None if pairs <= 8 => (deletion?, 6),
        None => return None,
    };
    let tail = source.get(start..)?;
    let limit = limit.min(cap);
    tail.get(..limit.min(tail.len()))
}

fn json_probe(single: bool) -> usize {
    if single {
        6
    } else {
        5
    }
}

// A short preamble can precede a copy of a raw JSON object or array.
// Require a matching value prefix before drafting any of the value.
// Keep the prompt seam and all special tokens out of the draft.
#[cfg(test)]
fn json_opening(h: &[i32], last: i32, prompt: usize, limit: usize) -> Option<&[i32]> {
    opening_draft(h, last, prompt, limit, true, false)
}
fn opening_draft(
    h: &[i32],
    last: i32,
    prompt: usize,
    limit: usize,
    single: bool,
    extend: bool,
) -> Option<&[i32]> {
    const OPEN: i32 = 3745;
    const STRING: i32 = 1951;
    let generated = h.get(prompt..)?;
    if !(2..=39).contains(&generated.len()) || last < 1024 || limit == 0 {
        return None;
    }
    let source = h.get(..prompt.checked_sub(1)?)?.strip_prefix(&[1])?;
    let source = source.strip_prefix(&[1091]).unwrap_or(source);
    if source.first() != Some(&OPEN) {
        return None;
    }
    let start = generated.iter().position(|&v| v == OPEN)?;
    let prefix = generated.get(start..)?;
    if start == 0 || start > 8 || prefix.len() > 31 || generated.iter().any(|&v| v < 1024) {
        return None;
    }
    if source.get(..prefix.len()) != Some(prefix) || source.get(prefix.len()) != Some(&last) {
        return None;
    }
    let matched = prefix.len() + 1;
    // Only predict the separator after the complete key. The target
    // supplies the first value token, which must match before copying.
    match prefix.iter().position(|&v| v == STRING) {
        None if single && last != STRING && matched <= 31 => {
            return source.get(matched..matched + 1).filter(|s| *s == [STRING]);
        }
        Some(2..) => {}
        _ => return None,
    }
    // Once an entire 16-token draft is supported by a verbatim JSON
    // prefix, use the remaining lanes of the third eight-column pass.
    let cap = limit.min(if extend && matched >= 10 {
        23
    } else {
        json_probe(single)
    });
    let tail = source.get(matched..)?;
    let n = tail.iter().take(cap).take_while(|&&v| v >= 1024).count();
    tail.get(..n).filter(|s| !s.is_empty())
}

#[test]
fn json_key_only_predicts_separator_before_target_checks_value() {
    let h = [
        1, 1091, 3745, 3001, 1951, 3002, 1980, 3003, 1125, 2000, 3745,
    ];
    let p = 9;
    let ids = [-1; DECIMALS];
    let mut out = [-1; 3];
    assert_eq!(sequence(&h, 3001, p, &ids, &mut out), 1);
    assert_eq!(out, [1951, -1, -1]);
    assert_eq!(
        sequence_for_slots(&h, 3001, p, &ids, &mut out, true, false),
        0
    );
    assert_eq!(sequence(&h, 3001, p, &ids, &mut []), 0);
    assert_eq!(
        sequence_with_recovery(&h, 3001, p, &ids, &mut out, false),
        0
    );
    assert_eq!(json_opening(&h, 3004, p, 1), None);
    let mut changed = h;
    changed[4] = 1557;
    assert_eq!(json_opening(&changed, 3001, p, 1), None);
    changed[4] = 9;
    assert_eq!(json_opening(&changed, 3001, p, 1), None);
    assert_eq!(
        json_opening(&[1, 3745, 3001, 1951, 2000, 3745], 3001, 4, 1),
        None
    );
    assert_eq!(
        json_opening(
            &[1, 3745, 3001, 1951, 3002, 1980, 1125, 2000, 3745, 3001, 1951],
            4000,
            7,
            1
        ),
        None
    );
}

#[test]
fn json_opening_after_preamble_checks_value_and_limits() {
    let h = [
        1, 1091, 3745, 3001, 1951, 3002, 1980, 3003, 1557, 3004, 2690, 3005, 1557, 3006, 1125,
        2000, 1091, 3745, 3001, 1951, 3002, 1980, 3003, 1557,
    ];
    let p = 15;
    let mut out = [-1; 6];
    let ids = [-1; DECIMALS];
    assert_eq!(
        sequence_for_slots(&h[..20], 3002, p, &ids, &mut out, true, false),
        5
    );
    assert_eq!(sequence(&h[..20], 3002, p, &ids, &mut out), 6);
    assert_eq!(out, [1980, 3003, 1557, 3004, 2690, 3005]);
    assert_eq!(json_opening(&h[..20], 3002, p, 2), Some(&h[6..8]));
    assert_eq!(json_opening(&h, 3004, p, 30), Some(&h[10..14]));
    assert_eq!(json_opening(&h[..20], 3002, p, 0), None);
    assert_eq!(json_opening(&h[..20], 4000, p, 30), None);
    assert_eq!(json_opening(&h[..19], 1951, p, 30), None);
    assert_eq!(json_opening(&h, 3004, h.len() + 1, 30), None);
    let mut changed = h;
    changed[10] = 9;
    assert_eq!(json_opening(&changed, 3004, p, 30), None);
    changed[15] = 34;
    assert_eq!(json_opening(&changed[..20], 3002, p, 30), None);
}

#[test]
fn verbatim_json_fills_single_slot_panel_only() {
    extern crate std;
    let mut h = std::vec![1, 3745, 3001, 1951];
    h.extend(4000..4040);
    let p = h.len();
    h.push(2000);
    h.extend_from_within(1..10);
    let ids = [-1; DECIMALS];
    let mut out = [-1; 30];
    for (single, recover, cap, expected) in [
        (true, true, 30, 23),
        (true, true, 18, 18),
        (true, false, 30, 16),
        (false, true, 30, 16),
    ] {
        out.fill(-1);
        let n = sequence_for_slots(&h, h[10], p, &ids, &mut out[..cap], recover, single);
        assert_eq!(n, expected);
        assert_eq!(out[..n], h[11..11 + n]);
        assert_eq!(out[n], -1);
    }
    h[28] = 9;
    assert_eq!(sequence(&h, h[10], p, &ids, &mut out), 17);
    h[p + 2] += 1;
    assert_eq!(opening_draft(&h, h[10], p, 30, true, true), None);
}

// Bootstrap a quotation only from a unique match entirely within the
// current prompt. Avoid control tokens, repeated keys, and crossing the
// boundary into the completion. A short probe can establish an 8-token match.
fn quotation(h: &[i32], last: i32, prompt: usize, limit: usize) -> Option<&[i32]> {
    let generated = h.get(prompt..)?;
    // Only probe at the start of a verbatim answer. This also bounds
    // unsuccessful prompt scans on long free-form completions.
    if !(3..=31).contains(&generated.len()) {
        return None;
    }
    let key = generated.last_chunk::<3>()?;
    if last < 1024
        || key.iter().any(|&t| t < 1024 || t == last)
        || key[0] == key[1]
        || key[1] == key[2]
        || key[0] == key[2]
    {
        return None;
    }
    let source = h.get(..prompt.checked_sub(1)?)?;
    let mut hits =
        occurrences(source, last).filter(|&end| end >= 3 && source.get(end - 3..end) == Some(key));
    let end = hits.next()?;
    if hits.next().is_some() {
        return None;
    }
    if source.get(end.checked_sub(generated.len())?..end) != Some(generated) {
        return None;
    }
    let confirmed = generated.len() >= 7;
    let cap = limit.min(if confirmed { 31 } else { 4 });
    let tail = source.get(end + 1..)?;
    let mut n = 0;
    for &token in tail.iter().take(cap) {
        if token < 1024 {
            break;
        }
        n += 1;
        // NemoChonk ".\n" often ends the copied passage. Avoid drafting
        // the next instruction, which could force a full batch replay.
        if token == 1452 {
            break;
        }
    }
    tail.get(..n).filter(|v| !v.is_empty())
}

// Replay a one-token edit only after four identical edits at equal
// source intervals. The target model still verifies the whole draft.
fn edited_span(
    h: &[i32],
    last: i32,
    prompt: usize,
    draft: &[i32],
    out: &mut [i32],
) -> Option<usize> {
    let generated = h.get(prompt..)?;
    if !(108..=4096).contains(&generated.len()) || last < 1024 || out.len() < 16 {
        return None;
    }
    let source = h.get(..prompt.checked_sub(1)?)?;
    let anchor = generated.last_chunk::<7>()?;
    let mut matches =
        occurrences(source, last).filter(|&i| i >= 7 && source.get(i - 7..i) == Some(anchor));
    let end = matches.next()?;
    if matches.next().is_some() || !source.get(end + 1..)?.starts_with(draft) {
        return None;
    }
    let mut g = generated.len();
    let mut s = end;
    let mut edit = None;
    let mut previous = 0;
    let mut stride = 0;
    let mut distance = 0;
    for round in 0..4 {
        let run = generated
            .get(..g)?
            .iter()
            .rev()
            .zip(source.get(..s)?.iter().rev())
            .take(193)
            .take_while(|(a, b)| a == b)
            .count();
        if run > 192 {
            return None;
        }
        g -= run;
        s -= run;
        let mut found = None;
        for (src, gen) in [(1, 1), (0, 1), (1, 0)] {
            let a = s.checked_sub(src)?;
            let b = g.checked_sub(gen)?;
            if source.get(a.checked_sub(12)?..a) == generated.get(b.checked_sub(12)?..b) {
                let token = if gen == 1 {
                    Some(*generated.get(b)?)
                } else {
                    None
                };
                if found.replace((src, token)).is_some() {
                    return None;
                }
            }
        }
        let kind = found?;
        if edit.replace(kind).is_some_and(|x| x != kind) {
            return None;
        }
        s -= kind.0;
        g -= usize::from(kind.1.is_some());
        match round {
            0 => distance = end + 1 - s,
            1 => {
                stride = previous - s;
                if !(32..=192).contains(&stride) || distance > stride {
                    return None;
                }
            }
            _ if previous - s != stride => return None,
            _ => {}
        }
        previous = s;
    }
    let (skip, token) = edit?;
    let gap = stride - distance;
    let n = out.len().min(23);
    if gap >= n && n <= draft.len() {
        return None;
    }
    let tail = source.get(end + 1..)?;
    let prefix = tail.get(..gap.min(n))?;
    let mid = token.filter(|_| gap < n);
    let rest = n - prefix.len() - usize::from(mid.is_some());
    let suffix = if rest > 0 {
        tail.get(gap + skip..gap + skip + rest)?
    } else {
        &[]
    };
    if prefix
        .iter()
        .chain(mid.iter())
        .chain(suffix)
        .any(|&t| t < 1024 || t == 1452)
    {
        return None;
    }
    for (d, &t) in out
        .iter_mut()
        .zip(prefix.iter().chain(mid.iter()).chain(suffix))
    {
        *d = t;
    }
    Some(n)
}

#[test]
fn periodic_edits_are_verified_from_history_only() {
    extern crate std;
    let prompt: std::vec::Vec<i32> = (10000..10500).collect();
    for (skip, inserted) in [(1, true), (0, true), (1, false)] {
        let mut h = prompt.clone();
        let mut start = 0;
        for at in [40, 80, 120, 160] {
            h.extend_from_slice(&prompt[start..at]);
            if inserted {
                h.push(40000);
            }
            start = at + skip;
        }
        h.extend_from_slice(&prompt[start..191]);
        let mut answer = prompt[192..200].to_vec();
        if inserted {
            answer.push(40000);
        }
        answer.extend_from_slice(&prompt[200 + skip..230]);
        for single in [false, true] {
            let mut out = [-1; 31];
            let n = sequence_for_slots(
                &h,
                prompt[191],
                prompt.len(),
                &[-1; DECIMALS],
                &mut out,
                true,
                single,
            );
            assert_eq!(n, if single { 23 } else { 16 });
            assert_eq!(&out[..n], &answer[..n]);
            assert_eq!(out[n], -1);
        }
        let mut buf = [-1; 23];
        let draft = &prompt[192..208];
        h[prompt.len() + 39] = 7777;
        assert_eq!(
            edited_span(&h, prompt[191], prompt.len(), draft, &mut buf),
            None
        );
        assert_eq!(buf, [-1; 23]);
        h[prompt.len() + 39] = prompt[39];
        h[210] = 1452;
        assert_eq!(
            edited_span(&h, prompt[191], prompt.len(), draft, &mut buf),
            None
        );
        assert_eq!(buf, [-1; 23]);
    }
}

// Spend the remaining lanes of a third pass only for a still-verbatim
// suffix. Ignore at most the first 96 tokens after two full confirmation
// windows. An edit beyond the preface disables extension for the rest.
fn long_quote(h: &[i32], last: i32, prompt: usize, limit: usize) -> Option<&[i32]> {
    quote_suffix(h, last, prompt, limit, 96)
}

fn quote_suffix(
    h: &[i32],
    last: i32,
    prompt: usize,
    limit: usize,
    preface: usize,
) -> Option<&[i32]> {
    let generated = h.get(prompt..)?;
    if !(96..=4096).contains(&generated.len()) || generated.len() >= prompt || last < 1024 {
        return None;
    }
    let generated = generated.get(generated.len().saturating_sub(192).min(preface)..)?;
    if generated.iter().any(|&t| t < 1024) {
        return None;
    }
    let source = h.get(..prompt.checked_sub(1)?)?;
    let key = generated.last_chunk::<31>()?;
    let mut matches =
        occurrences(source, last).filter(|&i| i >= 31 && source.get(i - 31..i) == Some(key));
    let end = matches.next()?;
    if matches.next().is_some()
        || source.get(end.checked_sub(generated.len())?..end) != Some(generated)
    {
        return None;
    }
    let tail = source.get(end + 1..)?;
    let n = tail
        .iter()
        .take(limit.min(23))
        .take_while(|&&t| t >= 1024 && t != 1452)
        .count();
    tail.get(..n).filter(|s| s.len() > 16)
}

/// Extend an existing verification group only if the caller can keep every
/// active sequence at exactly 24 positions, including the sampled token.
pub fn quote_panel(h: &[i32], last: i32, prompt: usize, draft: &mut [i32]) -> bool {
    if draft.len() != 23 {
        return false;
    }
    // A rejected panel can force other slots to replay too.
    let Some(tail) = quote_suffix(h, last, prompt, 23, 32) else {
        return false;
    };
    if tail.len() != 23 || tail.get(..16) != draft.get(..16) {
        return false;
    }
    draft.copy_from_slice(tail);
    true
}

/// # Safety
/// `h` contains n initialized IDs. `draft` is a disjoint writable slice
/// of 23 initialized IDs, with the original candidate in its first 16.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_quote_panel(
    h: *const i32,
    n: usize,
    last: i32,
    prompt: usize,
    draft: *mut i32,
) -> bool {
    if n == 0 {
        return false;
    }
    quote_panel(
        core::slice::from_raw_parts(h, n),
        last,
        prompt,
        core::slice::from_raw_parts_mut(draft, 23),
    )
}

#[test]
fn quote_panel_preserves_the_existing_draft() {
    extern crate std;
    let mut h: std::vec::Vec<i32> = (10000..10200).collect();
    h.extend_from_within(5..101);
    let mut out = [-1; 24];
    out[..16].copy_from_slice(&h[102..118]);
    out[15] += 1;
    let before = out;
    assert!(!quote_panel(&h, 10101, 200, &mut out[..23]));
    assert_eq!(out, before);
    out[15] -= 1;
    assert!(unsafe { qrox_nano_quote_panel(h.as_ptr(), h.len(), 10101, 200, out.as_mut_ptr()) });
    assert_eq!(out[..23], h[102..125]);
    assert_eq!(out[23], -1);
}

#[test]
fn quote_resumes_only_after_an_uninterrupted_suffix() {
    extern crate std;
    let mut h: std::vec::Vec<i32> = (10000..10400).collect();
    let prompt = h.len();
    h.push(1);
    h.extend_from_within(20..211);
    assert!(long_quote(&h, 10211, prompt, 23).is_none());
    h.push(10211);
    let mut out = [-1; 24];
    let n = sequence_with_recovery(&h, 10212, prompt, &[-1; DECIMALS], &mut out[..23], true);
    assert_eq!(n, 23);
    assert_eq!(out[..23], h[213..236]);
    assert_eq!(out[23], -1);
    assert!(quote_panel(&h, 10212, prompt, &mut out[..23]));
    h[prompt + 1] += 1;
    assert!(!quote_panel(&h, 10212, prompt, &mut out[..23]));
    h[prompt + 1] -= 1;
    h.copy_within(181..213, 300);
    assert!(long_quote(&h, 10212, prompt, 23).is_none());
}

#[test]
fn quote_preface_is_bounded_even_after_a_long_match() {
    extern crate std;
    let mut h: std::vec::Vec<i32> = (10000..10400).collect();
    let prompt = h.len();
    h.extend_from_within(0..300);
    let mut draft = [0; 23];
    draft[..16].copy_from_slice(&h[301..317]);
    for (offset, single, panel) in [
        (31, true, true),
        (32, true, false),
        (95, true, false),
        (96, false, false),
    ] {
        h[prompt + offset] += 1;
        assert_eq!(long_quote(&h, 10300, prompt, 23).is_some(), single);
        assert_eq!(quote_panel(&h, 10300, prompt, &mut draft), panel);
        h[prompt + offset] -= 1;
    }
}

#[test]
fn long_quote_is_single_slot_and_requires_verbatim_prefix() {
    extern crate std;
    let mut h: std::vec::Vec<i32> = (10000..10200).collect();
    let prompt = h.len();
    h.extend_from_within(5..101);
    let ids = [-1; DECIMALS];
    for (single, recover, cap, expected) in [
        (true, true, 30, 23),
        (true, true, 19, 19),
        (false, true, 30, 16),
        (true, false, 30, 16),
    ] {
        let mut out = [-1; 31];
        let n = sequence_for_slots(&h, 10101, prompt, &ids, &mut out[..cap], recover, single);
        assert_eq!(n, expected);
        assert_eq!(out[..n], h[102..102 + n]);
        assert_eq!(out[n], -1);
    }
    h[prompt] += 1;
    assert!(long_quote(&h, 10101, prompt, 30).is_none());
    h[prompt] -= 1;
    h[121] = 9;
    assert_eq!(long_quote(&h, 10101, prompt, 30), Some(&h[102..121]));
    h[118] = 1452;
    assert!(long_quote(&h, 10101, prompt, 30).is_none());
    h[118] = 10118;
    h.copy_within(70..102, 140);
    assert!(long_quote(&h, 10101, prompt, 30).is_none());
}

/// Replay can disable edit recovery for paired comparisons.
pub fn sequence_with_recovery(
    h: &[i32],
    last: i32,
    prompt: usize,
    ids: &[i32; DECIMALS],
    out: &mut [i32],
    recover: bool,
) -> usize {
    sequence_for_slots(h, last, prompt, ids, out, recover, true)
}

pub fn sequence_for_slots(
    h: &[i32],
    last: i32,
    prompt: usize,
    ids: &[i32; DECIMALS],
    out: &mut [i32],
    recover: bool,
    single: bool,
) -> usize {
    if let Some(n) = tool::draft(h, last, prompt, ids, out) {
        return n;
    }
    let predict = |ids: &[i32; DECIMALS], x, y, z| {
        if single {
            advance::<true>(ids, x, y, z)
        } else {
            advance::<false>(ids, x, y, z)
        }
    };
    let n = h.len();
    let read = |i: usize| h.get(i).copied().unwrap_or(-1);
    // A token split between prompt and completion can add one position.
    // Try the unmodified history first. For the split hypothesis require
    // two earlier records to agree on the piece covering the seam.
    for split in [false, true] {
        if split && (prompt == 0 || prompt > n || (prompt == n && out.len() <= 16)) {
            continue;
        }
        let end = n - usize::from(split);
        let wide = out.len() > 16;
        let max_stride = if wide { end / 2 } else { end / 3 };
        for s in 6..=128.min(max_stride) {
            if split
                && (prompt <= 2 * s
                    || end.saturating_sub(prompt) >= 3 * s
                    || read(prompt - 1 - s) != read(prompt - 1 - 2 * s))
            {
                continue;
            }
            let at = |i: usize| {
                if i == end && !(split && prompt == n) {
                    last
                } else if !split || i + 1 < prompt {
                    read(i)
                } else if i + 1 == prompt {
                    read(i - s)
                } else {
                    read(i + 1)
                }
            };
            let early = wide && end <= 3 * s + 1 && {
                // During record three, require two complete matching cycles
                // except for one counter observed at all three positions.
                let mut counter = false;
                let matches = (end + 1 - s..=end).all(|i| {
                    if at(i) == at(i - s) {
                        return !counter || at(i) == at(i - 2 * s);
                    }
                    if counter || i < 2 * s {
                        return false;
                    }
                    counter = predict(ids, at(i - 2 * s), at(i - s), at(i)).is_some();
                    counter
                });
                matches && counter
            };
            if !early {
                if end < 3 * s {
                    continue;
                }
                let stable = |i: usize| at(i) == at(i - s) && at(i) == at(i - 2 * s);
                let matches = (end - 5..=end).filter(|&i| stable(i)).count();
                // Two nearby counters can both change in the same window.
                // Require a confirmed step at each varying position.
                if matches < 5
                    && !(wide
                        && matches == 4
                        && (end - 5..=end).all(|i| {
                            stable(i) || predict(ids, at(i - 2 * s), at(i - s), at(i)).is_some()
                        }))
                {
                    continue;
                }
                // For a split separator the last sampled token is only its
                // second piece. Compare in the same coordinates as the cycle.
                if at(end) != at(end - s)
                    && predict(ids, at(end - 3 * s), at(end - 2 * s), at(end - s)) != Some(at(end))
                {
                    continue;
                }
            }
            let mut changed = false;
            let mut len = 0;
            // Keep small requests within one period. Wider requests can
            // cross into another record only after a complete match.
            let limit = if out.len() > 16 {
                out.len()
            } else {
                s.min(out.len())
            };
            for j in 0..limit {
                let i = end + 1 + j - s;
                if !early && !split && i + 1 == prompt && prompt <= n {
                    break;
                }
                // Beyond the first period, use only positions already
                // proposed in this call. The target verifies every token.
                let prev = |pos: usize| {
                    if pos <= end {
                        at(pos)
                    } else {
                        out.get(pos - end - 1).copied().unwrap_or(-1)
                    }
                };
                let (y, z) = (prev(i - s), prev(i));
                // The partial cycle above validated every available pair.
                let x = if early && y == z {
                    y
                } else {
                    prev(i.saturating_sub(2 * s))
                };
                let token = if x == y && y == z {
                    z
                } else if let Some(next) = predict(ids, x, y, z) {
                    // A broken series can cost an entire verification window.
                    // Check the preceding rows once per varying field.
                    if single
                        && j < s
                        && advance::<false>(ids, x, y, z).is_none()
                        && (3..=12.min(i / s)).any(|r| {
                            let p = i - r * s;
                            predict(ids, prev(p), prev(p + s), prev(p + 2 * s))
                                != Some(prev(p + 3 * s))
                        })
                    {
                        break;
                    }
                    changed = true;
                    next
                } else {
                    break;
                };
                let Some(slot) = out.get_mut(j) else { break };
                *slot = token;
                len += 1;
            }
            if changed {
                return len;
            }
        }
    }
    let draft = hybrid(h, last, out.len().min(16), prompt);
    let extended = repeated_field(h, last, ids, out, draft.len());
    if extended != 0 {
        return extended;
    }
    // Restore an eight-token match with five guesses after a triple
    // or six after a deletion pair. The target checks every guess.
    let draft = if recover && draft.is_empty() && out.len() >= 3 {
        prompt_restart(h, last, prompt)
            .or_else(|| after_edit(h, last, prompt, out.len()))
            .unwrap_or_default()
    } else {
        draft
    };
    let draft = if recover && (draft.is_empty() || (draft.len() == 16 && out.len() > 16)) {
        quotation(h, last, prompt, out.len())
            .filter(|q| q.len() > draft.len() && q.starts_with(draft))
            .unwrap_or(draft)
    } else {
        draft
    };
    let extend = single && draft.len() == 16 && out.len() > 16;
    let draft = if recover && extend {
        long_quote(h, last, prompt, out.len())
            .filter(|q| q.starts_with(draft))
            .unwrap_or(draft)
    } else {
        draft
    };
    let draft = if recover && (draft.len() < out.len().min(json_probe(single)) || extend) {
        opening_draft(h, last, prompt, out.len(), single, extend)
            .filter(|q| q.len() > draft.len() && q.starts_with(draft))
            .unwrap_or(draft)
    } else {
        draft
    };
    let draft = if draft.is_empty() {
        let list = short_list(h, last, prompt, out.len());
        if recover && list.is_empty() {
            tool::reasoning_number(h, last, prompt, ids, out.len())
                .or_else(|| {
                    // Field lengths can vary between records. Keep that fallback
                    // confined to a single slot, even on a number miss.
                    if single {
                        field_tail(h, last, prompt, out.len())
                    } else {
                        None
                    }
                })
                .unwrap_or_default()
        } else {
            list
        }
    } else {
        draft
    };
    if recover && draft.len() == 16 {
        // Keep parallel verification widths aligned even across an edit.
        let buf = if single {
            &mut *out
        } else {
            out.get_mut(..16).unwrap_or_default()
        };
        if let Some(n) = edited_span(h, last, prompt, draft, buf) {
            return n;
        }
    }
    for (dst, src) in out.iter_mut().zip(draft) {
        *dst = *src;
    }
    draft.len()
}

/// # Safety
/// As for qrox_nano_hybrid. ids must point to DECIMALS initialized IDs,
/// disjoint from the exclusive output buffer.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_sequence_for_slots(
    tokens: *const i32,
    n: usize,
    last: i32,
    out: *mut i32,
    capacity: usize,
    prompt: usize,
    ids: *const [i32; DECIMALS],
    single: bool,
) -> usize {
    if n == 0 || capacity == 0 {
        return 0;
    }
    sequence_for_slots(
        core::slice::from_raw_parts(tokens, n),
        last,
        prompt,
        &*ids,
        core::slice::from_raw_parts_mut(out, capacity),
        true,
        single,
    )
}

#[test]
fn fixed_width_stride_and_countdown() {
    let ids = core::array::from_fn(|i| (i * 17 + 200) as i32);
    for (a, b, c, d) in [(100, 97, 94, 91), (111, 116, 121, 126), (8, 6, 4, 2)] {
        assert_eq!(advance::<true>(&ids, ids[a], ids[b], ids[c]), Some(ids[d]));
    }
    for (a, b, c) in [
        (2, 1, 0),
        (4, 6, 8),
        (16, 13, 10),
        (107, 109, 111),
        (20, 20, 20),
        (11, 15, 18),
        (1103, 1106, 1109),
    ] {
        assert_eq!(advance::<true>(&ids, ids[a], ids[b], ids[c]), None);
    }
    let mut out = [-1; 18];
    let h = [1, 2, 3, ids[100], 5, 6, 1, 2, 3, ids[97], 5, 6, 1, 2, 3];
    assert_eq!(
        sequence_for_slots(&h, ids[94], 15, &ids, &mut out, true, true),
        18
    );
    assert_eq!([out[5], out[11], out[17]], [ids[91], ids[88], ids[85]]);
    assert_eq!(advance::<false>(&ids, ids[100], ids[97], ids[94]), None);
}

#[test]
fn strided_drafts_back_off_after_an_exception() {
    let ids = core::array::from_fn(|i| (i * 17 + 200) as i32);
    let mut h = [0; 54];
    for (i, row) in h.chunks_exact_mut(6).enumerate() {
        row.copy_from_slice(&[1, 2, 3, ids[50 + 3 * i], 5, 6]);
    }
    let mut out = [-1; 30];
    let draft = |h: &[i32], out: &mut [i32], single| {
        sequence_for_slots(&h[..53], h[53], 0, &ids, out, true, single)
    };
    assert_eq!(draft(&h, &mut out, true), 30);
    assert_eq!(out[3], ids[77]);
    assert!(draft(&h, &mut out, false) < 30);
    h[15] = 77777;
    assert!(draft(&h, &mut out, true) < 30);
}

#[test]
fn decimal_sequence_respects_width_missing_ids_and_buffer_end() {
    let mut ids = [-1; DECIMALS];
    ids[7..14].copy_from_slice(&[51, 32, 11, 22, 41, 63, 95]);
    assert_eq!(advance::<true>(&ids, 51, 32, 11), None);
    assert_eq!(advance::<true>(&ids, 22, 41, 63), Some(95));
    assert_eq!(advance::<true>(&ids, 41, 63, 95), None);
    assert_eq!(advance::<true>(&ids, 22, 63, 41), None);
    let h = [1, 2, 3, 22, 5, 6, 1, 2, 3, 41, 5, 6, 1, 2, 3, 63, 5, 6];
    let mut out = [-1; 6];
    let n = unsafe {
        qrox_nano_sequence_for_slots(h.as_ptr(), h.len(), 1, out.as_mut_ptr(), 4, 0, &ids, true)
    };
    assert_eq!(n, 4);
    assert_eq!(out, [2, 3, 95, 5, -1, -1]);
    ids[13] = -1;
    let n = sequence(&h, 1, 0, &ids, &mut out);
    assert_eq!(&out[..n], hybrid(&h, 1, out.len(), 0));
}

#[test]
fn decimal_sequence_recovers_split_at_prompt_end() {
    let mut ids = [-1; DECIMALS];
    ids[..4].copy_from_slice(&[60, 80, 11, 91]);
    let h = [
        1, 2, 3, 60, 5, 6, 7, 8, 1, 2, 3, 80, 5, 6, 7, 8, 1, 2, 3, 11, 5, 6, 7, 99, 100,
    ];
    let mut out = [-1; 7];
    assert_eq!(sequence(&h, 1, 24, &ids, &mut out), 7);
    assert_eq!(out, [2, 3, 91, 5, 6, 7, 8]);
    for n in 0..=h.len() {
        for prompt in 0..=h.len() + 1 {
            assert!(sequence(&h[..n], 1, prompt, &ids, &mut out) <= out.len());
        }
    }
}

#[test]
fn sequence_crosses_records_only_after_matching_a_whole_period() {
    let mut ids = [-1; DECIMALS];
    ids[..7].copy_from_slice(&[60, 80, 11, 91, 92, 93, 94]);
    let h = [1, 2, 3, 60, 5, 6, 1, 2, 3, 80, 5, 6, 1, 2, 3, 11, 5, 6];
    let mut out = [-1; 31];
    assert_eq!(sequence(&h, 1, 0, &ids, &mut out[..15]), 6);
    assert_eq!(sequence(&h, 1, 0, &ids, &mut out), 26);
    assert_eq!(&out[..14], &[2, 3, 91, 5, 6, 1, 2, 3, 92, 5, 6, 1, 2, 3]);
    assert_eq!(&out[20..26], &[94, 5, 6, 1, 2, 3]);
    let broken = [
        1, 60, 77, 4, 5, 6, 7, 8, 1, 80, 3, 4, 5, 6, 7, 8, 1, 11, 3, 4, 5, 6, 7, 8,
    ];
    assert_eq!(sequence(&broken, 1, 0, &ids, &mut out), 1);
    assert_eq!(out[0], 91);
}

#[test]
fn wide_sequence_requires_three_observed_counters_and_two_matching_cycles() {
    let mut ids = [-1; DECIMALS];
    ids[..5].copy_from_slice(&[60, 80, 11, 91, 92]);
    let mut h = [1, 2, 3, 60, 5, 6, 1, 2, 3, 80, 5, 6, 1, 2, 3];
    let mut out = [-1; 31];
    assert_eq!(sequence(&h, 11, 15, &ids, &mut out), 17);
    assert_eq!(&out[..12], &[5, 6, 1, 2, 3, 91, 5, 6, 1, 2, 3, 92]);
    assert!(sequence(&h, 91, 15, &ids, &mut out) <= 16);
    h[4] = 77;
    assert!(sequence(&h, 11, 15, &ids, &mut out) <= 16);
}

#[test]
fn wide_sequence_handles_array_opener_and_split_separator() {
    let mut ids = [-1; DECIMALS];
    ids[..5].copy_from_slice(&[60, 80, 11, 91, 92]);
    // The opening bracket changes the first prefix. The final separator
    // is split across the prompt and the first token of the completion.
    let h = [99, 2, 3, 60, 5, 6, 1, 2, 3, 80, 5, 6, 1, 2, 3, 11, 7];
    let mut out = [-1; 31];
    assert_eq!(sequence(&h, 8, h.len(), &ids, &mut out), 16);
    assert_eq!(&out[..12], &[6, 1, 2, 3, 91, 5, 6, 1, 2, 3, 92, 5]);
    for n in 0..=h.len() {
        for prompt in 0..=h.len() + 1 {
            assert!(sequence(&h[..n], 8, prompt, &ids, &mut out) <= out.len());
        }
    }
}

#[test]
fn repeats_current_field_only_at_confirmed_positions() {
    let history = [
        1, 2, 3, 4, 5, 101, 6, 7, 101, 8, 101, 9, 71, 1, 2, 3, 4, 5, 102, 6, 7, 102, 8, 102, 9, 72,
        1, 2, 3, 4, 5,
    ];
    let mut dst = [-1; 10];
    let ids = [-1; DECIMALS];
    let n = sequence(&history, 103, history.len(), &ids, &mut dst[1..9]);
    assert_eq!(&dst[1..1 + n], &[6, 7, 103, 8, 103, 9]);
    assert_eq!((dst[0], dst[9]), (-1, -1));
    // Another field varies independently. Stop before it, even when the
    // output has spare capacity. Do not replace an equally long draft.
    assert_eq!(repeated_field(&history, 103, &ids, &mut dst, 6), 0);
    assert_eq!(repeated_field(&history, 103, &ids, &mut dst[..2], 0), 0);
    let mut broken = history;
    broken[8] = 104;
    assert_eq!(repeated_field(&broken, 103, &ids, &mut dst, 0), 0);
    broken = history;
    broken[30] = 106;
    assert_eq!(repeated_field(&broken, 103, &ids, &mut dst, 0), 0);
}

#[test]
fn repeated_field_can_resume_after_a_partial_record() {
    let h = [
        1, 2, 3, 4, 5, 101, 6, 7, 8, 101, 9, 1, 2, 3, 4, 5, 102, 6, 7, 8, 102, 9, 1, 2, 3, 4, 5,
        103, 6, 7,
    ];
    let mut out = [-1; 4];
    let n = repeated_field(&h, 8, &[-1; DECIMALS], &mut out, 0);
    assert_eq!(&out[..n], &[103, 9, 1, 2]);
    for n in 0..h.len() {
        for capacity in 0..=out.len() {
            assert!(
                repeated_field(&h[..n], h[n], &[-1; DECIMALS], &mut out[..capacity], 0) <= capacity
            );
        }
    }
}

#[test]
fn scaled_fields_require_exact_unpadded_values() {
    let mut ids = [-1; DECIMALS];
    for i in [0, 1, 2, 4, 8, 11, 26, 42, 74, 238, 366, 622] {
        ids[i] = i as i32 + 2000;
    }
    let keys = [2008, 2026, 2042];
    assert_eq!(scaled_field(&ids, keys, 2001, 2002), Some(2004));
    assert_eq!(
        scaled_field(&ids, [2238, 2366, 2622], 2026, 2042),
        Some(2074)
    );
    assert_eq!(scaled_field(&ids, keys, 2001, 2004), None);
    assert_eq!(scaled_field(&ids, keys, 2011, 2002), None);
    assert_eq!(scaled_field(&ids, keys, 2000, 2002), None);
    assert_eq!(scaled_field(&ids, [2008, 2026, 2002], 2001, 2002), None);
    ids[4] = -1;
    assert_eq!(scaled_field(&ids, keys, 2001, 2002), None);
    assert_eq!(scaled_field(&ids, keys, -1, 2002), None);
}

#[test]
fn wide_drafts_extend_past_a_dependent_numeric_field() {
    let mut ids = [-1; DECIMALS];
    for (i, token) in [(1, 71), (2, 72), (4, 74), (8, 101), (26, 102), (42, 103)] {
        ids[i] = token;
    }
    let history = [
        1, 2, 3, 4, 5, 101, 6, 7, 101, 8, 9, 71, 10, 11, 1, 2, 3, 4, 5, 102, 6, 7, 102, 8, 9, 72,
        10, 11, 1, 2, 3, 4, 5,
    ];
    let mut out = [-1; 31];
    let n = sequence(&history, 103, history.len(), &ids, &mut out);
    assert_eq!(&out[..n], &[6, 7, 103, 8, 9, 74, 10, 11, 1, 2, 3, 4, 5]);
    let n = repeated_field(&history, 103, &ids, &mut out[..16], 0);
    assert_eq!(&out[..n], &[6, 7, 103, 8, 9]);
}

#[test]
fn wide_sequence_resumes_at_split_separator_with_two_counters() {
    let mut ids = [-1; DECIMALS];
    ids[..9].copy_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18]);
    let mut h = [0; 32];
    for i in 0..4 {
        h[i * 8..][..8].copy_from_slice(&[1, 2, 3, 10 + i as i32, 5, 6, 12 + i as i32, 8]);
    }
    let mut out = [-1; 31];
    let expected = [1, 2, 3, 14, 5, 6, 16, 8];
    // Two increments in the six-token suffix. Resume even when the
    // separator at the end of the fourth record spans two tokens.
    for (piece, last) in [(8, 8), (98, 99)] {
        h[31] = piece;
        let prompt = if piece == 8 { 0 } else { 32 };
        let history = if piece == 8 { &h[..31] } else { &h[..] };
        assert!(sequence(history, last, prompt, &ids, &mut out) >= 8);
        assert_eq!(&out[..8], &expected);
    }
    h[27] = 72;
    assert!(sequence(&h, 99, h.len(), &ids, &mut out) < 8);
}

#[test]
fn occurrence_order_across_blocks() {
    let h: [i32; 137] = core::array::from_fn(|i| if i % 32 < 2 || i % 32 == 31 { 1 } else { 2 });
    for n in 0..=h.len() {
        for t in 0..=2 {
            assert!(occurrences(&h[..n], t).eq((0..n).rev().filter(|&i| h[i] == t)));
        }
    }
}

#[test]
fn edit_recovery_bounds_and_ambiguity() {
    extern crate std;
    use std::vec::Vec;
    let source: Vec<_> = (10000..10032).collect();
    for (skip, insert) in [(0, 4), (5, 0), (8, 8)] {
        let mut h = source.clone();
        h.extend_from_slice(&source[..12]);
        h.extend(20000..20000 + insert);
        h.push(source[12 + skip]);
        assert_eq!(after_edit(&h, source[13 + skip], 32, 16), None);
        h.push(source[13 + skip]);
        let last = source[14 + skip];
        let mut out = [-1; 4];
        assert_eq!(
            sequence(&h, last, source.len(), &[-1; DECIMALS], &mut out[..3]),
            3
        );
        assert_eq!(&out[..3], &source[15 + skip..18 + skip]);
        assert_eq!(out[3], -1);
        assert_eq!(
            after_edit(&h, last, 32, 64),
            Some(&source[15 + skip..(20 + skip).min(31)])
        );
        assert_eq!(after_edit(&h, last, 33, 64), None);
        let mut twice = source.clone();
        twice.extend_from_slice(&h);
        assert_eq!(after_edit(&twice, last, 64, 64), None);
    }
}

#[test]
fn deletion_resumes_only_at_unique_pair_after_long_prefix() {
    extern crate std;
    let source: std::vec::Vec<_> = (10000..10080).collect();
    for gap in [1, 8, 9] {
        let mut h = source.clone();
        h.extend_from_slice(&source[..12]);
        h.extend_from_slice(&source[15..31]);
        h.push(source[31 + gap]);
        let last = source[32 + gap];
        let mut out = [-1; 9];
        let n = sequence(&h, last, 80, &[-1; DECIMALS], &mut out);
        if gap == 9 {
            assert_eq!(n, 0);
            continue;
        }
        assert_eq!(n, 6);
        assert_eq!(&out[..n], &source[33 + gap..39 + gap]);
        assert_eq!(out[n], -1);
        assert_eq!(after_edit(&h, last, 80, 3), Some(&out[..3]));
        let mut duplicate = source.clone();
        duplicate.extend_from_slice(&h);
        assert_eq!(after_edit(&duplicate, last, 160, 6), None);
    }
}

/// Split off short drafts only when a dense group can verify at least
/// four tokens per slot. The two resulting widths bound graph fragmentation.
/// Each input length already accounts for the slot's generation budget.
pub fn group_depth(lengths: &[usize]) -> usize {
    let minimum = lengths.iter().copied().min().unwrap_or(0);
    if lengths.len() < 4 || minimum >= 4 {
        return minimum;
    }
    let mut group = usize::MAX;
    let mut short = 0;
    for &n in lengths {
        if n >= 4 {
            group = group.min(n);
        } else {
            short += 1;
        }
    }
    if short <= lengths.len() / 4 {
        group
    } else {
        minimum
    }
}

/// Retain a dense group when available. Otherwise open one extra graph
/// only if it can verify at least 14 additional candidates across slots.
/// The threshold comes from mixed request replay, not a time estimate.
pub fn gain_depth(lengths: &[usize]) -> usize {
    let group = group_depth(lengths);
    let minimum = lengths.iter().copied().min().unwrap_or(0);
    if group != minimum || minimum >= 4 || lengths.len() < 2 {
        return group;
    }
    extra_depth(lengths, minimum, 4, 14)
}

/// For sustained queues, finishing a slot earlier lets another request start.
/// Allow a second width for six extra candidates, even in a sparse group.
pub fn refill_depth(lengths: &[usize]) -> usize {
    let minimum = lengths.iter().copied().min().unwrap_or(0);
    extra_depth(lengths, minimum, 2, 6)
}

/// Largest common upper bound keeping total recurrent work within twice
/// the useful positions. Include the mandatory target position per slot.
pub fn capped_depth(lengths: &[usize]) -> usize {
    bounded_depth(lengths, 2)
}

// Match the row-map limit so the widest draft cannot force a split
// solely because one slot has a much longer candidate.
const ROW_RATIO: usize = 4;

pub fn merged_depth(lengths: &[usize]) -> usize {
    bounded_depth(lengths, ROW_RATIO)
}

fn bounded_depth(lengths: &[usize], ratio: usize) -> usize {
    if lengths.len() > 8 || lengths.iter().any(|&n| n > 31) {
        return 0;
    }
    let mut cap = lengths.iter().copied().max().unwrap_or(0);
    while cap > 0
        && (cap + 1) * lengths.len()
            > ratio * lengths.iter().map(|&x| x.min(cap) + 1).sum::<usize>()
    {
        cap -= 1;
    }
    cap
}

/// Drop at most three speculative positions when this saves an eight-column
/// panel. Every slot retains its mandatory target. Tied drafts stay tied.
pub fn panel_depth(lengths: &[usize]) -> usize {
    if lengths.len() > 8 || lengths.iter().any(|&n| n > 31) {
        return 0;
    }
    let max = lengths.iter().copied().max().unwrap_or(0);
    let tail = (lengths.len() + lengths.iter().sum::<usize>()) % 8;
    if lengths.len() < 2 || !(1..=3).contains(&tail) {
        return max;
    }
    for cap in (max.saturating_sub(tail)..max).rev() {
        let removed = lengths.iter().map(|n| n.saturating_sub(cap)).sum::<usize>();
        if removed >= tail {
            return if removed <= 3 { cap } else { max };
        }
    }
    max
}

/// # Safety
/// lengths points to count readable draft lengths for 1..=8 slots.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_panel_depth(lengths: *const usize, count: usize) -> usize {
    if !(1..=8).contains(&count) {
        return 0;
    }
    panel_depth(core::slice::from_raw_parts(lengths, count))
}

#[test]
fn trim_only_when_a_panel_is_saved() {
    assert_eq!(panel_depth(&[8]), 8);
    assert_eq!(panel_depth(&[7, 0]), 6);
    assert_eq!(panel_depth(&[1, 0, 0, 0, 0, 0, 0, 0]), 0);
    assert_eq!(panel_depth(&[5, 4]), 3);
    assert_eq!(panel_depth(&[3, 3]), 3);
    assert_eq!(panel_depth(&[4, 4, 4, 4, 0]), 4);
    assert_eq!(panel_depth(&[32, 1]), 0);
    for slots in 2..=8 {
        for k in 1..slots {
            for hi in 0..=31 {
                for lo in 0..=hi {
                    let mut ns = [lo; 8];
                    ns[..k].fill(hi);
                    let ns = &ns[..slots];
                    let cap = panel_depth(ns);
                    let rows = |c| slots + ns.iter().map(|&n| n.min(c)).sum::<usize>();
                    assert!(cap <= hi && rows(hi) - rows(cap) <= 3);
                    if cap < hi {
                        assert_eq!(rows(hi).div_ceil(8), rows(cap).div_ceil(8) + 1);
                        assert_eq!(rows(hi).div_ceil(8), rows(cap + 1).div_ceil(8));
                    }
                }
            }
        }
    }
}

/// # Safety
/// lengths points to count readable draft lengths for 1..=8 slots.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_bounded_depth(
    lengths: *const usize,
    count: usize,
    ratio: usize,
) -> usize {
    if !(1..=8).contains(&count) {
        return 0;
    }
    let lengths = core::slice::from_raw_parts(lengths, count);
    match ratio {
        2 => capped_depth(lengths),
        ROW_RATIO => merged_depth(lengths),
        8 => bounded_depth(lengths, 8),
        _ => 0,
    }
}

#[test]
fn bounded_verification_fits_a_single_recurrent_graph() {
    assert_eq!(merged_depth(&[7, 0, 0, 0, 0, 0, 0, 0]), 6);
    assert_eq!(merged_depth(&[31, 0, 0, 0]), 31);
    assert_eq!(merged_depth(&[32]), 0);
    assert_eq!(merged_depth(&[1; 9]), 0);
    for count in 2..=8 {
        for long in 1..count {
            for n in 1..=31 {
                for short in 0..n {
                    let mut lengths = [short; 8];
                    lengths[..long].fill(n);
                    let lengths = &lengths[..count];
                    for ratio in [2, 4, 8] {
                        let cap =
                            unsafe { qrox_nano_bounded_depth(lengths.as_ptr(), count, ratio) };
                        let fits = |c| {
                            count * (c + 1)
                                <= ratio * lengths.iter().map(|&x| x.min(c) + 1).sum::<usize>()
                        };
                        assert!(fits(cap) && (cap == n || !fits(cap + 1)));
                        let rows: [u32; 8] = core::array::from_fn(|i| {
                            lengths.get(i).map_or(0, |&x| (1 + x.min(cap)) as u32)
                        });
                        let mut expand = [0; 256];
                        let mut compact = [0; 256];
                        let width = unsafe {
                            qrox_nano_rows_with_ratio(
                                rows.as_ptr(),
                                count,
                                32,
                                256,
                                expand.as_mut_ptr(),
                                compact.as_mut_ptr(),
                                ratio.max(ROW_RATIO),
                            )
                        };
                        assert_eq!(width, if short >= cap { 0 } else { cap + 1 });
                    }
                }
            }
        }
    }
}

#[test]
fn cap_includes_target_and_retains_shorter_drafts() {
    assert_eq!(capped_depth(&[14, 14, 0, 0, 0, 0, 0, 0]), 2);
    assert_eq!(capped_depth(&[31, 0]), 31);
    assert_eq!(capped_depth(&[31, 1, 0, 0]), 3);
    assert_eq!(capped_depth(&[0; 8]), 0);
    assert_eq!(capped_depth(&[32]), 0);
}

fn extra_depth(lengths: &[usize], minimum: usize, floor: usize, threshold: usize) -> usize {
    let mut counts = [0usize; 32];
    for &n in lengths {
        let Some(count) = counts.get_mut(n) else {
            return minimum;
        };
        *count += 1;
    }
    let (mut best, mut score, mut slots) = (minimum, threshold, 0usize);
    for (depth, &count) in counts
        .iter()
        .enumerate()
        .skip(floor.max(minimum.saturating_add(1)))
        .rev()
    {
        if count == 0 {
            continue;
        }
        slots += count;
        let gain = (depth - minimum).saturating_mul(slots);
        // On ties prefer the wider group with shorter drafts.
        if gain >= score {
            score = gain;
            best = depth;
        }
    }
    best
}

/// # Safety
/// For positive count, lengths must point to count initialized slot lengths.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_refill_depth(lengths: *const usize, count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    refill_depth(core::slice::from_raw_parts(lengths, count))
}

#[test]
fn refill_bounds_extra_work_and_respects_remaining_budgets() {
    assert_eq!(refill_depth(&[0, 5]), 0);
    assert_eq!(refill_depth(&[0, 6]), 6);
    assert_eq!(refill_depth(&[0, 3, 6]), 3);
    assert_eq!(refill_depth(&[4, 10]), 10);
    assert_eq!(refill_depth(&[4, 9]), 4);
    assert_eq!(refill_depth(&[0, 32]), 0);
    assert_eq!(refill_depth(&[31; 8]), 31);
    assert_eq!(unsafe { qrox_nano_refill_depth(core::ptr::null(), 0) }, 0);
}

/// # Safety
/// For positive count, lengths must point to count initialized slot lengths.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_gain_depth(lengths: *const usize, count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    gain_depth(core::slice::from_raw_parts(lengths, count))
}

#[test]
fn gain_preserves_dense_groups_and_bounds_extra_verification() {
    assert_eq!(gain_depth(&[]), 0);
    assert_eq!(gain_depth(&[1, 14]), 1);
    assert_eq!(gain_depth(&[1, 15]), 15);
    assert_eq!(gain_depth(&[0, 7, 7]), 7);
    assert_eq!(gain_depth(&[0, 7, 14]), 7);
    assert_eq!(gain_depth(&[0, 14, 7]), 7);
    assert_eq!(gain_depth(&[0, 4, 4, 30]), 4);
    assert_eq!(gain_depth(&[0, 0, 5, 30]), 30);
    assert_eq!(gain_depth(&[1, 32]), 1);
    assert_eq!(gain_depth(&[4, 31]), 4);
    assert_eq!(unsafe { qrox_nano_gain_depth(core::ptr::null(), 0) }, 0);
}

/// # Safety
/// For positive count, lengths must point to count initialized slot lengths.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_group_depth(lengths: *const usize, count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    group_depth(core::slice::from_raw_parts(lengths, count))
}

#[test]
fn group_depth_requires_three_quarters_and_respects_slot_caps() {
    assert_eq!(group_depth(&[]), 0);
    assert_eq!(group_depth(&[0, 7, 7]), 0);
    assert_eq!(group_depth(&[7, 0, 5, 6]), 5);
    assert_eq!(group_depth(&[1, 2, 7, 5]), 1);
    assert_eq!(group_depth(&[4, 4, 5, 3, 0, 6, 9, 8]), 4);
    assert_eq!(group_depth(&[7, 6, 5, 4]), 4);
}

#[test]
fn quotation_probes_then_extends_only_the_verified_prefix() {
    let p = 51;
    let mut history: [i32; 59] = core::array::from_fn(|i| 2000 + (i % p) as i32);
    let h = &history[..p + 3];
    let mut out = [-1; 31];
    let ids = [-1; DECIMALS];
    assert_eq!(sequence(h, 2003, p, &ids, &mut out), 4);
    assert_eq!(&out[..4], &h[4..8]);
    assert_eq!(quotation(h, 2003, p, 0), None);
    assert_eq!(quotation(h, 2003, p, 2), Some(&h[4..6]));
    assert_eq!(quotation(h, 2003, p + 1, 31), None);
    let h = &mut history;
    assert_eq!(sequence(h, 2008, p, &ids, &mut out), 31);
    assert_eq!(&out[..], &h[9..40]);
    h[33] = 1452;
    assert_eq!(sequence(h, 2008, p, &ids, &mut out), 25);
    h[20] = 9;
    assert_eq!(quotation(h, 2008, p, 31), Some(&h[9..20]));
    h[0] = 3100;
    assert_eq!(quotation(h, 2008, p, 31), None);
    h[0] = 2000;
    h.copy_within(5..9, 35);
    assert_eq!(quotation(h, 2008, p, 31), None);
    let at_end = [2000, 2001, 2002, 2003, 2100, 2000, 2001, 2002];
    assert_eq!(quotation(&at_end, 2003, 5, 31), None);
}

/// With bounded rollback, a short trailing slot can repeatedly cut the
/// leading prompts into tiny chunks without consuming the short slot.
/// Finish the equal-length prefix if it fits. For an oversized leader,
/// consume one microbatch at a time and let split_equal reserve its tail.
/// Otherwise a deferred middle slot can leave the shortest slot untouched
/// and limit every microbatch to a single token.
fn whole_prefix(remaining: &[usize], tail: usize, capacity: usize) -> usize {
    let Some(&first) = remaining.first() else {
        return 0;
    };
    let shortest = remaining.iter().copied().min().unwrap_or(0);
    if first == 0
        || shortest == 0
        || shortest >= tail
        || first - shortest < tail
        || capacity <= tail
    {
        return remaining.len();
    }
    remaining
        .iter()
        .take_while(|&&n| n == first)
        .count()
        .min((capacity / first).max(1))
}

/// # Safety
/// For positive count, remaining must point to count initialized lengths.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_whole_prefix(
    remaining: *const usize,
    count: usize,
    tail: usize,
    capacity: usize,
) -> usize {
    if count == 0 {
        return 0;
    }
    whole_prefix(
        core::slice::from_raw_parts(remaining, count),
        tail,
        capacity,
    )
}

#[test]
fn whole_prefix_avoids_repeated_short_splits_without_cutting_the_tail() {
    assert_eq!(whole_prefix(&[43, 71, 29, 5], 32, 512), 1);
    assert_eq!(whole_prefix(&[71, 71, 29, 5], 32, 512), 2);
    assert_eq!(whole_prefix(&[71, 71, 29, 5], 32, 128), 1);
    assert_eq!(whole_prefix(&[71, 71, 29, 5], 32, 64), 1);
    assert_eq!(whole_prefix(&[4096, 32, 1], 32, 512), 1);
    assert_eq!(whole_prefix(&[513, 32, 1], 32, 512), 1);
    assert_eq!(whole_prefix(&[513, 32, 1], 32, 32), 3);
    assert_eq!(whole_prefix(&[513, 32, 32], 32, 512), 3);
    assert_eq!(whole_prefix(&[36, 5], 32, 512), 2);
    assert_eq!(whole_prefix(&[37, 5], 32, 512), 1);
    assert_eq!(whole_prefix(&[70, 32], 32, 512), 2);
    assert_eq!(whole_prefix(&[9, 9, 1, 1], 32, 512), 4);
    assert_eq!(whole_prefix(&[5, 43, 29], 32, 512), 3);
    assert_eq!(whole_prefix(&[43, 5], 0, 512), 2);
    assert_eq!(whole_prefix(&[], 32, 512), 0);
}

/// Build row maps for a rectangular recurrent kernel on compact verification
/// batches. The dummy suffix repeats the last input of its own slot. Only
/// real positions are emitted or replayed. Zero selects normal splitting.
///
/// # Safety
/// lengths has count elements. expand and compact are separate writable
/// buffers of 256 i32s each, disjoint from lengths.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_rows(
    lengths: *const u32,
    count: usize,
    tail: usize,
    capacity: usize,
    expand: *mut i32,
    compact: *mut i32,
) -> usize {
    qrox_nano_rows_with_ratio(lengths, count, tail, capacity, expand, compact, ROW_RATIO)
}

/// Allow the full eight-slot rectangle only on explicit opt-in.
/// # Safety
/// The same buffer requirements as qrox_nano_rows apply.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_rows_with_ratio(
    lengths: *const u32,
    count: usize,
    tail: usize,
    capacity: usize,
    expand: *mut i32,
    compact: *mut i32,
    ratio: usize,
) -> usize {
    if !matches!(ratio, ROW_RATIO | 8) {
        return 0;
    }
    if !(2..=8).contains(&count) {
        return 0;
    }
    let lens = core::slice::from_raw_parts(lengths, count);
    let width = lens.iter().copied().max().unwrap() as usize;
    if width > tail.min(32) || width * count > capacity || lens.contains(&0) {
        return 0;
    }
    let total = lens.iter().map(|&n| n as usize).sum::<usize>();
    if total == width * count || width * count > ratio * total {
        return 0;
    }
    let mut base = 0;
    for (slot, &n) in lens.iter().enumerate() {
        let n = n as usize;
        for t in 0..width {
            let row = slot * width + t;
            *expand.add(row) = (base + t.min(n - 1)) as i32;
            if t < n {
                *compact.add(base + t) = row as i32;
            }
        }
        base += n;
    }
    width
}

#[test]
fn recurrent_rows_preserve_all_real_positions() {
    let mut expand = [-1; 256];
    let mut compact = [-1; 256];
    for lengths in [
        &[1, 1, 1, 1, 1, 1, 15, 15][..],
        &[8, 1, 1, 1, 1, 1],
        &[2, 5, 1, 3],
        &[32, 31],
    ] {
        let width = unsafe {
            qrox_nano_rows(
                lengths.as_ptr(),
                lengths.len(),
                32,
                256,
                expand.as_mut_ptr(),
                compact.as_mut_ptr(),
            )
        };
        assert_eq!(width, *lengths.iter().max().unwrap() as usize);
        let mut base = 0;
        for (slot, &n) in lengths.iter().enumerate() {
            for t in 0..width {
                assert_eq!(
                    expand[slot * width + t] as usize,
                    base + t.min(n as usize - 1)
                );
                if t < n as usize {
                    assert_eq!(compact[base + t] as usize, slot * width + t);
                }
            }
            base += n as usize;
        }
    }
    for lengths in [
        &[1, 1][..],
        &[1, 0],
        &[2, 33],
        &[32, 1, 1, 1, 1, 1, 1, 1],
        &[1],
        &[1; 9],
    ] {
        assert_eq!(
            unsafe {
                qrox_nano_rows(
                    lengths.as_ptr(),
                    lengths.len(),
                    32,
                    256,
                    expand.as_mut_ptr(),
                    compact.as_mut_ptr(),
                )
            },
            0
        );
    }
}
