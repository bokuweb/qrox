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
    if depth != 0 || last != CALL || !(4..=31).contains(&n) {
        return depth.min(cap);
    }
    let draft = core::slice::from_raw_parts(tokens, n);
    if draft[1..].windows(2).any(|w| w == [ARGS, OPEN]) {
        cap
    } else {
        0
    }
}

fn split<'a>(s: &'a [i32], delim: &[i32]) -> Option<(&'a [i32], &'a [i32])> {
    let pos = s.windows(delim.len()).position(|w| w == delim)?;
    Some((s.get(..pos)?, s.get(pos + delim.len()..)?))
}

// A value is only worth proposing if the current instruction contains
// a single decimal run and the model has independently repeated that run.
fn echoed<'a>(
    instruction: &'a [i32],
    generated: &[i32],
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
    generated
        .split(|t| !decimal(t))
        .any(|run| run == value)
        .then_some(value)
}

pub(super) fn draft(
    h: &[i32],
    prompt: usize,
    ids: &[i32; DECIMALS],
    out: &mut [i32],
) -> Option<usize> {
    let input = h.get(..prompt)?;
    let start = input.iter().rposition(|&t| t == 5)?;
    let (schema, tail) = split(input.get(start..)?.strip_prefix(HEADER)?, &[6])?;
    let (name, body) = split(schema, &[1588])?;
    // Reject multiple declarations or unfamiliar template layouts.
    if name.is_empty()
        || name.len() > 24
        || schema.windows(HEADER.len() - 3).any(|w| w == &HEADER[3..])
    {
        return None;
    }
    let (_, props) = split(body, PROPERTIES).or_else(|| split(body, FIRST_PROPERTIES))?;
    let (key, ty) = split(props, &[COLON, 6333])?;
    if key.is_empty() || key.len() > 24 || !ty.starts_with(&[4999, COLON, 1418]) {
        return None;
    }
    let single_integer = props
        .strip_prefix(key)?
        .strip_prefix(INTEGER)
        .and_then(|s| s.strip_prefix(key))
        .is_some_and(|s| s == END || s == TYPE_LAST);
    let value = if single_integer {
        tail.iter()
            .rposition(|&t| t == 3)
            .and_then(|i| tail.get(i + 1..))
            .and_then(|s| s.strip_suffix(&[4]))
            .and_then(|s| echoed(s, h.get(prompt..)?, ids))
    } else {
        None
    };
    let end = if value.is_some() { &[CLOSE][..] } else { &[] };
    let mut written = 0;
    for (dst, t) in out.iter_mut().zip(
        name.iter()
            .chain(&[ARGS, OPEN])
            .chain(key)
            .chain(&[COLON])
            .chain(single_integer.then_some(&SPACE))
            .chain(value.unwrap_or_default())
            .chain(end),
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
        assert_eq!(draft(&h, n, &ids, &mut out), Some(6));
        assert_eq!(&out[..6], &[8800, ARGS, OPEN, 7700, COLON, SPACE]);
        h[HEADER.len() + 2 + FIRST_PROPERTIES.len() + 1 + 5] = 9999;
        assert_eq!(draft(&h, n, &ids, &mut out), Some(5));
        n -= 1;
        for part in [&HEADER[3..], &[8801, 1588, 6]] {
            h[n..n + part.len()].copy_from_slice(part);
            n += part.len();
        }
        assert_eq!(draft(&h, n, &ids, &mut out), None);
    }

    #[test]
    fn only_after_call_and_only_echoed_unambiguous_value() {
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
        assert_eq!(run(&h[..n], CALL, &mut out), 7);
        assert_eq!(run(&h[..n], 34, &mut out), 0);
        h[n..n + 4].copy_from_slice(&[34, SPACE, 1055, 35]);
        for cap in 0..=31 {
            let len = run(&h[..n + 4], CALL, &mut out[..cap]);
            assert_eq!(len, cap.min(expected.len()));
            assert_eq!(&out[..len], &expected[..len]);
        }
        h[n + 1] = 1056;
        assert_eq!(run(&h[..n + 4], CALL, &mut out), 7);
        h[n + 1] = SPACE;
        h[n - 3] = 1056;
        assert_eq!(run(&h[..n + 4], CALL, &mut out), 7);
        h[1] = 0;
        assert_eq!(draft(&h, n, &ids, &mut out), None);
    }

    #[test]
    fn reject_second_number_and_partial_matches() {
        let mut ids = [-1; DECIMALS];
        ids[0..2].copy_from_slice(&[2000, 2001]);
        assert_eq!(echoed(&[2000, 42, 2001], &[2001], &ids), None);
        assert_eq!(echoed(&[2000], &[2000, 2001], &ids), None);
        assert_eq!(
            echoed(&[2000, 2001], &[34, 2000, 2001, 35], &ids),
            Some(&[2000, 2001][..])
        );
    }
}
