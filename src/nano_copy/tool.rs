//! Token patterns from the embedded NemoChonk MXFP4 Jinja template.
//! Only draft calls after the target emits [TOOL_CALLS]. Never emit EOS.
use super::DECIMALS;
pub(super) const CALL: i32 = 9;
const ARGS: i32 = 32;
const SPACE: i32 = 1032;
const OPEN: i32 = 3745; // {"
const COLON: i32 = 1557; // ":
const CLOSE: i32 = 1125; // }

// [AVAILABLE_TOOLS][{"type": "function", "function": {"name": "
const HEADER: &[i32] = &[
    5, 1091, OPEN, 4999, COLON, 1418, 3980, 1588, 1418, 3980, COLON, 6333, 2061, COLON, 1418,
];
const PROPERTIES: &[i32] = &[1418, 58455, COLON, 6333];
const FIRST_PROPERTIES: &[i32] = &[6333, 58455, COLON, 6333];
const TYPE_LAST: &[i32] = &[26477, 1418, 4999, COLON, 1418, 6692, 62551, 11686];
const INTEGER: &[i32] = &[
    COLON, 6333, 4999, COLON, 1418, 37375, 23665, 2424, 1418, 21036, COLON, 10003,
];
const END: &[i32] = &[6230, 3500, 11686]; // "]}}}]

/// A tool prefix can be verified separately when other slots are still
/// reasoning. Never treat a normal suffix match as a complete tool prefix.
///
/// # Safety
/// For nonzero n, tokens must reference n initialized token IDs.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_tool_depth(
    last: i32,
    tokens: *const i32,
    n: usize,
    depth: usize,
    limit: usize,
) -> usize {
    let cap = n.min(limit);
    if depth != 0 || !(4..=31).contains(&n) {
        return depth.min(cap);
    }
    let draft = core::slice::from_raw_parts(tokens, n);
    // The special ARGS marker immediately follows the selected name.
    let tool = if last == CALL {
        draft[1..].windows(2).any(|w| w == [ARGS, OPEN])
    } else {
        draft.starts_with(&[ARGS, OPEN])
    };
    if tool {
        cap
    } else {
        0
    }
}

fn split<'a>(s: &'a [i32], delim: &[i32]) -> Option<(&'a [i32], &'a [i32])> {
    let pos = s.windows(delim.len()).position(|w| w == delim)?;
    Some((s.get(..pos)?, s.get(pos + delim.len()..)?))
}

// Reasoning may echo a number. For an immediate tool call only, allow a
// short instruction ending in a single number to propose compact JSON.
// The target still verifies every token, including the argument.
fn argument<'a>(
    instruction: &'a [i32],
    generated: &[i32],
    direct: bool,
    ids: &[i32; DECIMALS],
) -> Option<&'a [i32]> {
    let value = only_number(instruction, ids)?;
    let decimal = |&t: &i32| t >= 0 && ids.contains(&t);
    if direct {
        return (instruction.len() <= 32
            && instruction.len() > value.len()
            && instruction.ends_with(value))
        .then_some(value);
    }
    generated
        .split(|t| !decimal(t))
        .any(|run| run == value)
        .then_some(value)
}

fn only_number<'a>(instruction: &'a [i32], ids: &[i32; DECIMALS]) -> Option<&'a [i32]> {
    let decimal = |&t: &i32| t >= 0 && ids.contains(&t);
    let start = instruction.iter().position(decimal)?;
    let rest = instruction.get(start..)?;
    let n = rest.iter().take_while(|t| decimal(t)).count();
    let value = rest.get(..n)?;
    if n == 0 || n > 7 || rest.get(n..)?.iter().any(decimal) {
        return None;
    }
    Some(value)
}

// During early reasoning the model often repeats a labeled number from
// the user turn. Copy only the space and digits, never the punctuation.
pub(super) fn reasoning_number<'a>(
    h: &'a [i32],
    last: i32,
    prompt: usize,
    ids: &[i32; DECIMALS],
    limit: usize,
) -> Option<&'a [i32]> {
    let generated = h.get(prompt..)?;
    if last <= SPACE
        || generated.len() > 64
        || !generated.starts_with(&[34])
        || generated.iter().any(|&t| t == 35 || t == CALL)
    {
        return None;
    }
    let input = h.get(..prompt)?.strip_suffix(&[4])?;
    let recent = input.get(input.len().saturating_sub(96)..)?;
    let text = recent.get(recent.iter().rposition(|&t| t == 3)? + 1..)?;
    let mut matches = text.iter().enumerate().filter(|(_, t)| **t == last);
    let (i, _) = matches.next()?;
    let rest = text.get(i + 1..)?;
    if matches.next().is_some() || !rest.starts_with(&[SPACE]) {
        return None;
    }
    let context = input.get(input.len().saturating_sub(4096)..)?;
    let header = context.iter().rposition(|&t| t == 5)?;
    context.get(header..)?.strip_prefix(HEADER)?;
    let digits = only_number(text, ids)?;
    if !rest.get(1..)?.starts_with(digits) {
        return None;
    }
    rest.get(..limit.min(1 + digits.len()))
}

// Match two required integer properties in declaration order. The last
// instruction must end in that exact object. Never assign numbers by
// position in prose (e.g. "move 12 units of item 83421").
fn integer_pair<'a>(
    props: &'a [i32],
    key: &[i32],
    instruction: &'a [i32],
    ids: &[i32; DECIMALS],
    complete: impl Fn(&[i32]) -> bool,
) -> Option<(&'a [i32], &'a [i32], &'a [i32])> {
    if instruction.len() > 64 {
        return None;
    }
    let rest = props
        .strip_prefix(key)?
        .strip_prefix(&[COLON, 6333, 4999, COLON, 1418, 37375, 10274, 1418])?;
    let (second, required) = split(rest, INTEGER)?;
    if second.is_empty()
        || second.len() > 24
        || second == key
        || !complete(
            required
                .strip_prefix(key)?
                .strip_prefix(&[1588, 1418])?
                .strip_prefix(second)?,
        )
    {
        return None;
    }
    let decimal = |&t: &i32| t >= 0 && ids.contains(&t);
    let field = |s: &'a [i32], name: &[i32]| {
        let s = s.strip_prefix(name)?.strip_prefix(&[COLON])?;
        let s = s.strip_prefix(&[SPACE]).unwrap_or(s);
        let n = s.iter().take_while(|t| decimal(t)).count();
        if !(1..=7).contains(&n) {
            return None;
        }
        s.split_at_checked(n)
    };
    let start = instruction.iter().position(|&t| t == OPEN || t == 6333)?;
    if instruction.get(..start)?.iter().any(decimal) {
        return None;
    }
    let (a, rest) = field(instruction.get(start + 1..)?, key)?;
    let rest = rest
        .strip_prefix(&[2690])
        .or_else(|| rest.strip_prefix(&[1044, 1418]))?;
    let (b, end) = field(rest, second)?;
    (end == [CLOSE]).then_some((a, second, b))
}

pub(super) fn draft(
    h: &[i32],
    last: i32,
    prompt: usize,
    ids: &[i32; DECIMALS],
    out: &mut [i32],
) -> Option<usize> {
    // The final sampled token is pending, outside h. Only inspect a bounded
    // suffix until we know we are at a tool name in this completion.
    let generated = h.get(prompt..)?;
    let (prefix, before_call, resume) = if last == CALL {
        (&[][..], generated, None)
    } else {
        // Name and two keys (24 each), two numbers (7 each) and delimiters.
        let recent = generated.get(generated.len().saturating_sub(96)..)?;
        let prefix = recent.get(recent.iter().rposition(|&t| t == CALL)? + 1..)?;
        // A tool name may itself contain digits. Only tokens before
        // the marker can establish a reasoning echo.
        let before = generated.get(..generated.len() - prefix.len() - 1)?;
        if let Some((name, args)) = split(prefix, &[ARGS]) {
            (name, before, Some((args, Some(last))))
        } else if last == ARGS {
            (prefix, before, Some((&[][..], None)))
        } else {
            (prefix, before, None)
        }
    };
    let input = h.get(..prompt)?;
    let start = input.iter().rposition(|&t| t == 5)?;
    let (mut schema, tail) = split(input.get(start..)?.strip_prefix(HEADER)?, &[6])?;
    let mut selected = None;

    loop {
        let next = split(schema, &HEADER[3..]);
        let declaration = if let Some((part, _)) = next {
            part.strip_suffix(&[2424, 6333])?
        } else {
            schema
        };
        let (name, body) = split(declaration, &[1588])?;
        if name.is_empty() || name.len() > 24 {
            return None;
        }
        let remaining = if resume.is_some() {
            (name == prefix).then_some(&[][..])
        } else if last == CALL {
            Some(name)
        } else {
            name.strip_prefix(prefix)
                .and_then(|s| s.strip_prefix(&[last]))
        };
        if let Some(rest) = remaining {
            if selected.is_some() {
                return None;
            }
            selected = Some((rest, body, next.is_some()));
        }
        if let Some((_, rest)) = next {
            schema = rest;
        } else {
            break;
        }
    }
    let (name, body, nonfinal) = selected?;
    let (_, props) = split(body, PROPERTIES).or_else(|| split(body, FIRST_PROPERTIES))?;
    let (key, ty) = split(props, &[COLON, 6333])?;
    if key.is_empty() || key.len() > 24 || !ty.starts_with(&[4999, COLON, 1418]) {
        return None;
    }
    let complete = |s: &[i32]| {
        if nonfinal {
            s == &END[..END.len() - 1] || s == &TYPE_LAST[..TYPE_LAST.len() - 1]
        } else {
            s == END || s == TYPE_LAST
        }
    };
    let single_integer = props
        .strip_prefix(key)?
        .strip_prefix(INTEGER)
        .and_then(|s| s.strip_prefix(key))
        .is_some_and(complete);
    let direct = before_call.is_empty();
    let instruction = tail
        .iter()
        .rposition(|&t| t == 3)
        .and_then(|i| tail.get(i + 1..))
        .and_then(|s| s.strip_suffix(&[4]));
    let pair = if !single_integer {
        instruction.and_then(|s| integer_pair(props, key, s, ids, complete))
    } else {
        None
    };
    let value = if single_integer {
        instruction.and_then(|s| argument(s, before_call, direct, ids))
    } else {
        None
    };
    let space: &[i32] = if direct { &[] } else { &[SPACE] };
    let separator: &[i32] = if direct { &[2690] } else { &[1044, 1418] };
    // A draft can be clipped by the depth limit or batch alignment.
    // Reconstruct the argument stream on the stack and check the entire
    // verified prefix, including the pending token, before writing any IDs.
    let mut parts: [&[i32]; 11] = [&[]; 11];
    parts[..3].copy_from_slice(&[&[OPEN], key, &[COLON]]);
    if let Some((a, second, b)) = pair {
        parts[3..].copy_from_slice(&[space, a, separator, second, &[COLON], space, b, &[CLOSE]]);
    } else if let Some(v) = value {
        parts[3..6].copy_from_slice(&[space, v, &[CLOSE]]);
    }
    let mut args = parts.into_iter().flatten().copied();
    let mut written = 0;
    if let Some((prefix, pending)) = resume {
        if !prefix.iter().all(|&t| args.next() == Some(t)) {
            return None;
        }
        if let Some(t) = pending {
            let expected = args.next()?;
            if t != expected {
                // A corrected final decimal token can still precede the
                // closing brace. Never re-propose the rejected value.
                if value.is_none()
                    || t < 0
                    || !ids.contains(&t)
                    || !ids.contains(&expected)
                    || args.next() != Some(CLOSE)
                {
                    return None;
                }
                *out.first_mut()? = CLOSE;
                return Some(1);
            }
        }
        if out.is_empty() {
            return None;
        }
    } else {
        for (dst, t) in out.iter_mut().zip(name.iter().copied().chain([ARGS])) {
            *dst = t;
            written += 1;
        }
    }
    for (dst, t) in out.iter_mut().skip(written).zip(args) {
        *dst = t;
        written += 1;
    }
    if resume.is_some() && written == 0 {
        return None;
    }
    Some(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_echo_requires_unique_label_and_number_in_final_turn() {
        extern crate std;
        let mut ids = [-1; DECIMALS];
        ids[..2].copy_from_slice(&[8000, 8001]);
        let mut h = HEADER.to_vec();
        h.extend([
            6000, 6, 3, 7000, SPACE, 8001, 4, 3, 7000, SPACE, 8000, 8001, 1046, 4,
        ]);
        let prompt = h.len();
        h.extend([34, 6001]);
        let mut out = [-1; 8];
        for (recover, single, expected) in [
            (false, true, 0),
            (false, false, 0),
            (true, false, 3),
            (true, true, 3),
        ] {
            assert_eq!(
                super::super::sequence_for_slots(&h, 7000, prompt, &ids, &mut out, recover, single),
                expected
            );
        }
        assert_eq!(&out[..4], &[SPACE, 8000, 8001, -1]);
        let check =
            |tokens: &[i32]| reasoning_number(tokens, 7000, prompt, &ids, 1).map(|s| s.len());
        assert_eq!(check(&h), Some(1));
        for (i, t) in [
            (0, 7),
            (prompt - 3, SPACE),
            (prompt - 2, 7000),
            (prompt, 35),
            (prompt + 1, CALL),
            (prompt + 1, 35),
        ] {
            let mut bad = h.clone();
            if i == prompt - 3 {
                bad[prompt - 2] = 8000;
            }
            bad[i] = t;
            assert_eq!(check(&bad), None);
        }
        assert_eq!(reasoning_number(&h, 7000, prompt, &[-1; DECIMALS], 8), None);
    }

    #[test]
    fn two_required_integers_follow_the_last_explicit_object() {
        extern crate std;
        let mut ids = [-1; DECIMALS];
        ids[..3].copy_from_slice(&[7938, 28674, 1690]);
        let mut h = std::vec::Vec::new();
        for part in [
            HEADER,
            &[88477, 1588],
            PROPERTIES,
            &[
                3497, 2582, COLON, 6333, 4999, COLON, 1418, 37375, 10274, 1418, 30930,
            ],
            INTEGER,
            &[3497, 2582, 1588, 1418, 30930],
            END,
            &[6, 3, 10611, 10938, 1724],
        ] {
            h.extend_from_slice(part);
        }
        let compact = [
            OPEN, 3497, 2582, COLON, 7938, 28674, 2690, 30930, COLON, 1690, CLOSE,
        ];
        let spaced = [
            6333, 3497, 2582, COLON, SPACE, 7938, 28674, 1044, 1418, 30930, COLON, SPACE, 1690,
            CLOSE,
        ];
        let len = h.len();
        for object in [&compact[..], &spaced] {
            h.truncate(len);
            h.extend_from_slice(object);
            h.push(4);
            let prompt = h.len();
            for body in [&compact[..], &spaced] {
                let expected = [&[88477, ARGS, OPEN][..], &body[1..]].concat();
                for cap in 0..=31 {
                    let mut buf = [-1; 32];
                    let n = draft(&h, CALL, prompt, &ids, &mut buf[..cap]).unwrap();
                    assert_eq!(n, cap.min(expected.len()));
                    assert_eq!(buf[..n], expected[..n]);
                    assert!(buf[n..].iter().all(|&t| t == -1));
                }
                // Batch alignment may cut at any position. The next
                // target token is outside the history, even at [ARGS].
                let start = h.len();
                h.push(CALL);
                for (i, &pending) in expected.iter().enumerate() {
                    for cap in [1, 3, 7, 31] {
                        let mut buf = [-1; 32];
                        let n = cap.min(expected.len() - i - 1);
                        assert_eq!(
                            draft(&h, pending, prompt, &ids, &mut buf[..cap]),
                            (n > 0).then_some(n)
                        );
                        assert_eq!(buf[..n], expected[i + 1..i + 1 + n]);
                        assert!(buf[n..].iter().all(|&t| t == -1));
                    }
                    let mut buf = [-1; 31];
                    assert_eq!(draft(&h, 42, prompt, &ids, &mut buf), None);
                    assert_eq!(buf, [-1; 31]);
                    h.push(pending);
                }
                // Replay target verification including the bonus token.
                for cap in 1..=31 {
                    let mut pos = start;
                    let mut steps = 0;
                    while pos < h.len() {
                        let mut buf = [-1; 31];
                        let n = super::super::sequence(
                            &h[..pos],
                            h[pos],
                            prompt,
                            &ids,
                            &mut buf[..cap],
                        );
                        assert_eq!(&buf[..n], &h[pos + 1..pos + 1 + n]);
                        pos += n + 1;
                        steps += 1;
                    }
                    assert_eq!(steps, (expected.len() + 1).div_ceil(cap + 1));
                }
                // A changed first value invalidates even a matching suffix.
                h.truncate(start + expected.len() - 1);
                h[start + 1 + expected.iter().position(|&t| t == 7938).unwrap()] = 1690;
                assert_eq!(draft(&h, 1690, prompt, &ids, &mut [0; 31]), None);
                h.truncate(start);
                assert_eq!(draft(&h, 42, prompt, &ids, &mut [0; 31]), None);
                h.extend_from_slice(&[7938, 28674, 42, 1690]);
            }
        }
        for bad in [
            &[1690, 42, 7938, 28674][..],
            &[OPEN, 3497, 2582, COLON, 1690, CLOSE],
            &[
                OPEN, 3497, 2582, COLON, 1690, 2690, 3497, 2582, COLON, 1690, CLOSE,
            ],
            &[OPEN, 3497, 2582, COLON, 1690, 2690, 30930, COLON, 42, CLOSE],
            &[
                OPEN, 30930, COLON, 1690, 2690, 3497, 2582, COLON, 7938, 28674, CLOSE,
            ],
            &[
                OPEN, 3497, 2582, COLON, 1690, 2690, 30930, COLON, 1690, 2690, 42, CLOSE,
            ],
        ] {
            h.truncate(len);
            h.extend_from_slice(&compact);
            h.extend_from_slice(&[4, 3]);
            h.extend_from_slice(bad);
            h.push(4);
            let mut buf = [0; 31];
            assert_eq!(draft(&h, CALL, h.len(), &ids, &mut buf), Some(6));
            assert_eq!(buf[..6], [88477, ARGS, OPEN, 3497, 2582, COLON]);
        }
    }

    #[test]
    fn separate_only_tool_prefixes() {
        let draft = [8800, ARGS, OPEN, 7700, COLON];
        let aligned = |last, tokens: &[i32], depth, limit| unsafe {
            qrox_nano_tool_depth(last, tokens.as_ptr(), tokens.len(), depth, limit)
        };
        let slots = [(CALL, &draft[..]), (34, &[][..]), (34, &draft[..])];
        let depth = slots.iter().map(|(_, d)| d.len()).min().unwrap();
        assert_eq!(
            slots.map(|(last, d)| aligned(last, d, depth, 15)),
            [5, 0, 0]
        );
        assert_eq!(aligned(CALL, &draft, 0, 2), 2);
        assert_eq!(aligned(CALL, &draft, 3, 15), 3);
        assert_eq!(aligned(CALL, &draft[..3], 0, 15), 0);
        assert_eq!(aligned(CALL, &draft[1..], 0, 15), 0);
    }

    #[test]
    fn multiple_declarations_wait_for_a_unique_name_in_this_completion() {
        extern crate std;
        let mut ids = [-1; DECIMALS];
        ids[7] = 1055;
        let mut h = std::vec::Vec::new();
        for part in [
            HEADER,
            &[8800, 8801, 1588],
            PROPERTIES,
            &[7700],
            INTEGER,
            &[7700],
            &[6230, 3500, 2424, 6333],
            &HEADER[3..],
            &[8800, 8802, 1588],
            FIRST_PROPERTIES,
            &[7701],
            INTEGER,
            &[7701],
            TYPE_LAST,
            &[6, 3, 1055, 4],
        ] {
            h.extend_from_slice(part);
        }
        let prompt = h.len();
        let mut out = [-1; 31];
        let run = |h: &[i32], last, out: &mut [i32]| draft(h, last, prompt, &ids, out);
        assert_eq!(run(&h, CALL, &mut out), None);
        assert_eq!(run(&h, 8801, &mut out), None);
        h.push(CALL);
        assert_eq!(run(&h, 8800, &mut out), None);
        h.push(8800);
        assert_eq!(run(&h, 8850, &mut out), None);
        for (last, key) in [(8801, 7700), (8802, 7701)] {
            assert_eq!(run(&h, last, &mut out), Some(4));
            assert_eq!(&out[..4], &[ARGS, OPEN, key, COLON]);
            assert_eq!(
                unsafe { qrox_nano_tool_depth(last, out.as_ptr(), 4, 0, 3) },
                3
            );
        }
        // Add an instruction before the number. The model has selected
        // the tool but has emitted no reasoning before its marker.
        h.insert(prompt - 2, SPACE);
        for (last, key) in [(8801, 7700), (8802, 7701)] {
            let expected = [ARGS, OPEN, key, COLON, 1055, CLOSE];
            for cap in 0..=8 {
                out.fill(-1);
                let n = cap.min(expected.len());
                assert_eq!(draft(&h, last, prompt + 1, &ids, &mut out[..cap]), Some(n));
                assert_eq!(&out[..n], &expected[..n]);
                assert_eq!(out[n], -1);
            }
        }
        h.remove(prompt - 2);
        h.truncate(prompt);
        h.extend_from_slice(&[1055, 35, CALL, 8800]);
        for (last, key) in [(8801, 7700), (8802, 7701)] {
            let expected = [ARGS, OPEN, key, COLON, SPACE, 1055, CLOSE];
            for cap in 0..=8 {
                out.fill(-1);
                let n = cap.min(expected.len());
                assert_eq!(run(&h, last, &mut out[..cap]), Some(n));
                assert_eq!(&out[..n], &expected[..n]);
                assert_eq!(out[n], -1);
            }
        }
        // A digit in the name alone is not an echo in the reasoning.
        h[prompt] = SPACE;
        for token in &mut h {
            if *token == 8800 {
                *token = 1055;
            }
        }
        assert_eq!(run(&h, 8801, &mut out), Some(4));
        assert_eq!(&out[..4], &[ARGS, OPEN, 7700, COLON]);
        h.extend_from_slice(&[8801, ARGS]);
        assert_eq!(run(&h, 8801, &mut out), None);
    }

    #[test]
    fn sorted_schema_and_multiple_tools() {
        let ids = [-1; DECIMALS];
        let mut out = [0; 16];
        let mut h = [0; 128];
        let mut n = 0;
        for part in [
            HEADER,
            &[8800, 1588],
            FIRST_PROPERTIES,
            &[7700],
            INTEGER,
            &[7700],
            TYPE_LAST,
            &[6],
        ] {
            h[n..n + part.len()].copy_from_slice(part);
            n += part.len();
        }
        assert_eq!(draft(&h, CALL, n, &ids, &mut out), Some(5));
        assert_eq!(&out[..5], &[8800, ARGS, OPEN, 7700, COLON]);
        h[HEADER.len() + 2 + FIRST_PROPERTIES.len() + 1 + 5] = 9999;
        assert_eq!(draft(&h, CALL, n, &ids, &mut out), Some(5));
        n -= 1;
        for part in [&HEADER[3..], &[8801, 1588, 6]] {
            h[n..n + part.len()].copy_from_slice(part);
            n += part.len();
        }
        assert_eq!(draft(&h, CALL, n, &ids, &mut out), None);
    }

    #[test]
    fn compact_direct_call_or_echoed_reasoning_value() {
        let mut ids = [-1; DECIMALS];
        ids[7] = 1055;
        ids[8] = 1056;
        let mut h = [0; 96];
        let mut n = 0;
        for part in [
            HEADER,
            &[8800, 8801, 1588],
            PROPERTIES,
            &[7700],
            INTEGER,
            &[7700],
            END,
            &[6, 3, 1032, 1055, 4],
        ] {
            h[n..n + part.len()].copy_from_slice(part);
            n += part.len();
        }
        let mut out = [-1; 31];
        let expected = [8800, 8801, ARGS, OPEN, 7700, COLON, SPACE, 1055, CLOSE];
        let run = |h: &[i32], last, out: &mut [i32]| super::super::sequence(h, last, n, &ids, out);
        let compact = [8800, 8801, ARGS, OPEN, 7700, COLON, 1055, CLOSE];
        // The target chose 8 instead of 7. Propose only the closing brace.
        h[n..n + 7].copy_from_slice(&[CALL, 8800, 8801, ARGS, OPEN, 7700, COLON]);
        assert_eq!(run(&h[..n + 7], 1056, &mut out), 1);
        assert_eq!(out[0], CLOSE);
        assert_eq!(draft(&h[..n + 7], 1056, n, &ids, &mut []), None);
        assert_eq!(draft(&h[..n + 7], SPACE, n, &ids, &mut out), None);
        h[n + 5] = 7701;
        assert_eq!(draft(&h[..n + 7], 1056, n, &ids, &mut out), None);
        h[n + 5] = 7700;
        h[n + 7] = 1055;
        assert_eq!(draft(&h[..n + 8], 1056, n, &ids, &mut out), None);

        for cap in 0..=31 {
            let len = run(&h[..n], CALL, &mut out[..cap]);
            assert_eq!(len, cap.min(compact.len()));
            assert_eq!(&out[..len], &compact[..len]);
        }
        assert_eq!(run(&h[..n], 34, &mut out), 0);
        h[n..n + 4].copy_from_slice(&[34, SPACE, 1055, 35]);
        for cap in 0..=31 {
            let len = run(&h[..n + 4], CALL, &mut out[..cap]);
            assert_eq!(len, cap.min(expected.len()));
            assert_eq!(&out[..len], &expected[..len]);
        }
        h[n + 1] = 1056;
        assert_eq!(run(&h[..n + 4], CALL, &mut out), 6);
        h[n + 1] = SPACE;
        h[n - 3] = 1056;
        assert_eq!(run(&h[..n + 4], CALL, &mut out), 6);
        h[1] = 0;
        assert_eq!(draft(&h, CALL, n, &ids, &mut out), None);
    }

    #[test]
    fn reject_second_number_and_partial_matches() {
        let mut ids = [-1; DECIMALS];
        ids[0..2].copy_from_slice(&[2000, 2001]);
        assert_eq!(argument(&[42, 2000, 42, 2001], &[], true, &ids), None);
        assert_eq!(argument(&[42, 2000, 42], &[], true, &ids), None);
        assert_eq!(argument(&[2000], &[], true, &ids), None);
        assert_eq!(argument(&[2000, 42, 2001], &[2001], false, &ids), None);
        assert_eq!(argument(&[2000], &[2000, 2001], false, &ids), None);
        assert_eq!(
            argument(&[2000, 2001], &[34, 2000, 2001, 35], false, &ids),
            Some(&[2000, 2001][..])
        );
    }
}
