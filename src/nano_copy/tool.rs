//! Token patterns from the embedded NemoChonk MXFP4 Jinja template.
//! Only predict after the target emits [TOOL_CALLS]. Never emit EOS.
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
const STRING: &[i32] = &[
    COLON, 6333, 4999, COLON, 1418, 3711, 23665, 2424, 1418, 21036, COLON, 10003,
];
const STRING_COLON: i32 = 1951; // ":"
const STRING_END: i32 = 23665; // "}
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
    let decimal = |&t: &i32| t >= 0 && ids.contains(&t);
    let start = instruction.iter().position(decimal)?;
    let rest = instruction.get(start..)?;
    let n = rest.iter().take_while(|t| decimal(t)).count();
    let value = rest.get(..n)?;
    if n == 0 || n > 7 || rest.get(n..)?.iter().any(decimal) {
        return None;
    }
    if direct {
        return (instruction.len() <= 32 && start > 0 && rest.len() == n).then_some(value);
    }
    generated
        .split(|t| !decimal(t))
        .any(|run| run == value)
        .then_some(value)
}

// A short final quoted phrase in the current instruction can be copied
// verbatim into compact JSON. Keep special tokens out of the candidate.
fn quoted(instruction: &[i32]) -> Option<&[i32]> {
    if instruction.len() > 64 {
        return None;
    }
    let (label, value) = split(instruction.strip_suffix(&[1034])?, &[1418])?;
    (!label.is_empty()
        && (1..=24).contains(&value.len())
        && !label
            .iter()
            .chain(value)
            .any(|&t| t < 1024 || matches!(t, 1034 | 1418 | 1588 | STRING_COLON | STRING_END)))
    .then_some(value)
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
        // Name and key (24 each), delimiters, space and up to 7 digits.
        let recent = generated.get(generated.len().saturating_sub(60)..)?;
        let prefix = recent.get(recent.iter().rposition(|&t| t == CALL)? + 1..)?;
        if last == ARGS {
            return None;
        }
        // A tool name may itself contain digits. Only tokens before
        // the marker can establish a reasoning echo.
        let before = generated.get(..generated.len() - prefix.len() - 1)?;
        if let Some((name, args)) = split(prefix, &[ARGS]) {
            if last < 0 || !ids.contains(&last) {
                return None;
            }
            (name, before, Some(args))
        } else {
            (prefix, before, None)
        }
    };
    let input = h.get(..prompt)?;
    let start = input.iter().rposition(|&t| t == 5)?;
    let (mut schema, tail) = split(input.get(start..)?.strip_prefix(HEADER)?, &[6])?;
    let mut selected = None;
    let mut multiple = false;
    loop {
        let next = split(schema, &HEADER[3..]);
        let declaration = if let Some((part, _)) = next {
            multiple = true;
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
    if !multiple && last != CALL && resume.is_none() {
        return None;
    }
    let (name, body, nonfinal) = selected?;
    let (_, props) = split(body, PROPERTIES).or_else(|| split(body, FIRST_PROPERTIES))?;
    let (key, ty) = split(props, &[COLON, 6333])?;
    if key.is_empty() || key.len() > 24 || !ty.starts_with(&[4999, COLON, 1418]) {
        return None;
    }
    let single = |kind: &[i32]| {
        props
            .strip_prefix(key)
            .and_then(|s| s.strip_prefix(kind))
            .and_then(|s| s.strip_prefix(key))
            .is_some_and(|s| {
                if nonfinal {
                    s == &END[..END.len() - 1] || s == &TYPE_LAST[..TYPE_LAST.len() - 1]
                } else {
                    s == END || s == TYPE_LAST
                }
            })
    };
    let direct = before_call.is_empty();
    let instruction = || {
        let i = tail.iter().rposition(|&t| t == 3)?;
        tail.get(i + 1..)?.strip_suffix(&[4])
    };
    let string = direct && resume.is_none() && single(STRING);
    let value = if string {
        instruction().and_then(quoted)
    } else if single(INTEGER) {
        instruction().and_then(|s| argument(s, before_call, direct, ids))
    } else {
        None
    };
    if let Some(args) = resume {
        // When the target corrects the last digit, verify the delimiter
        // alongside that correction. Never copy the rejected number back.
        let digits = args
            .strip_prefix(&[OPEN])?
            .strip_prefix(key)?
            .strip_prefix(&[COLON])?;
        let digits = if direct {
            digits
        } else {
            digits.strip_prefix(&[SPACE])?
        };
        let (_, head) = value?.split_last()?;
        if digits != head {
            return None;
        }
        *out.first_mut()? = CLOSE;
        return Some(1);
    }
    let colon = if string { STRING_COLON } else { COLON };
    let end = value.map(|_| if string { STRING_END } else { CLOSE });
    let mut written = 0;
    for (dst, t) in out.iter_mut().zip(
        name.iter()
            .chain(&[ARGS, OPEN])
            .chain(key)
            .chain(&[colon])
            .chain((!direct && value.is_some()).then_some(&SPACE))
            .chain(value.unwrap_or_default())
            .chain(end.iter()),
    ) {
        *dst = *t;
        written += 1;
    }
    Some(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_string_uses_compact_tokens_and_only_the_last_instruction() {
        let mut h = [0; 128];
        let mut n = 0;
        for part in [
            HEADER,
            &[64925, 1588],
            PROPERTIES,
            &[5376],
            STRING,
            &[5376],
            END,
            &[
                6, 3, 70210, 1418, 65852, 1034, 4, 3, 70210, 1418, 24351, 142486, 1034, 4,
            ],
        ] {
            h[n..n + part.len()].copy_from_slice(part);
            n += part.len();
        }
        let ids = [-1; DECIMALS];
        let mut out = [0; 16];
        let expected = [64925, ARGS, OPEN, 5376, 1951, 24351, 142486, 23665];
        for cap in 1..=out.len() {
            let len = cap.min(expected.len());
            assert_eq!(draft(&h[..n], CALL, n, &ids, &mut out[..cap]), Some(len));
            assert_eq!(&out[..len], &expected[..len]);
        }
        h[n - 4] = CALL;
        assert_eq!(draft(&h[..n], CALL, n, &ids, &mut out), Some(5));
        assert_eq!(&out[..5], &expected[..5]);
        h[n] = 70210;
        assert_eq!(draft(&h[..=n], CALL, n, &ids, &mut out), Some(5));
        assert_eq!(out[4], COLON);
        assert_eq!(quoted(&[70210, 1418, 65852, 1034, 1418, 65852, 1034]), None);
        assert_eq!(quoted(&[70210, 1418, 1034]), None);
        assert_eq!(quoted(&[70210, 1418, 65852]), None);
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
