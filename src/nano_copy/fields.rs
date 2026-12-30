//! Locate a unique labeled value in the current request. The result is only
//! a draft: the server must still sample every position with the target.
fn field(text: &[u8], key: &[u8]) -> Option<(usize, usize)> {
    if key.is_empty() || key.len() > 96 || key.iter().any(|b| b.is_ascii_control() || *b == b':') {
        return None;
    }
    let mut found = None;
    for (i, w) in text.windows(key.len()).enumerate() {
        if !w.eq_ignore_ascii_case(key)
            || (i != 0
                && text
                    .get(i - 1)
                    .is_some_and(|c| !c.is_ascii_whitespace() && !b";,".contains(c)))
        {
            continue;
        }
        let mut start = i + key.len();
        while text.get(start) == Some(&b' ') {
            start += 1;
        }
        let colon = if text.get(start) == Some(&b':') {
            1
        } else if text.get(start..start + 3) == Some("：".as_bytes()) {
            3
        } else {
            continue;
        };
        if found.is_some() {
            return None;
        }
        start += colon;
        while matches!(text.get(start), Some(b' ' | b'\t')) {
            start += 1;
        }
        let mut end = start;
        while let Some(&c) = text.get(end) {
            if c.is_ascii_control()
                || c == b';'
                || text.get(end..end + 3) == Some("。".as_bytes())
                || (c == b'.' && text.get(end + 1).map_or(true, u8::is_ascii_whitespace))
            {
                break;
            }
            if end - start >= 256 || c == b':' || text.get(end..end + 3) == Some("：".as_bytes()) {
                return None;
            }
            end += 1;
        }
        while end > start && text.get(end - 1) == Some(&b' ') {
            end -= 1;
        }
        if start == end {
            return None;
        }
        found = Some((start, end - start));
    }
    found
}

/// # Safety
/// Input pointers must cover their stated byte counts. Offset must be writable.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_field(
    text: *const u8,
    n: usize,
    key: *const u8,
    k: usize,
    offset: *mut usize,
) -> usize {
    if text.is_null() || key.is_null() || offset.is_null() || n > 65536 || k > 96 {
        return 0;
    }
    match field(
        core::slice::from_raw_parts(text, n),
        core::slice::from_raw_parts(key, k),
    ) {
        Some((pos, len)) => {
            *offset = pos;
            len
        }
        None => 0,
    }
}

#[test]
fn labeled_values() {
    let s = "City: Kyoto. Capacity: 12.5;\n予定日：明日。\r\n";
    for (key, want) in [("city", "Kyoto"), ("capacity", "12.5"), ("予定日", "明日")] {
        let (i, n) = field(s.as_bytes(), key.as_bytes()).unwrap();
        assert_eq!(&s[i..i + n], want);
    }
    for s in [
        "subcity: A",
        "City: A. CITY: B",
        "city:",
        "city: \nother: B",
        "city: A, other: B",
    ] {
        assert_eq!(field(s.as_bytes(), b"city"), None);
    }
}

// A negative marker in a private field plan separates literal token runs.
// A gap is sampled by the target up to the next compact JSON separator.
// Never put a marker (or the target's unknown value) in the output batch.
fn remaining<'a>(plan: &'a [i32], generated: &[i32], last: i32) -> &'a [i32] {
    let mut rest = plan;
    for &id in generated.iter().chain(core::iter::once(&last)) {
        if let [-1, anchor, tail @ ..] = rest {
            if *anchor < 0 {
                return &[];
            }
            if *anchor == id {
                rest = tail;
            }
        } else if let Some((&expected, tail)) = rest.split_first() {
            if expected != id {
                return &[];
            }
            rest = tail;
        } else {
            return &[];
        }
    }
    rest.split(|&id| id < 0).next().unwrap_or_default()
}

/// # Safety
/// Both inputs are readable for the indicated number of tokens. The output
/// holds cap writable tokens and does not alias either input.
#[no_mangle]
pub unsafe extern "C" fn qrox_nano_fields_continue(
    plan: *const i32,
    size: usize,
    history: *const i32,
    n: usize,
    last: i32,
    out: *mut i32,
    cap: usize,
) -> usize {
    if plan.is_null() || history.is_null() || out.is_null() || n > 16384 {
        return 0;
    }
    let draft = remaining(
        core::slice::from_raw_parts(plan, size),
        core::slice::from_raw_parts(history, n),
        last,
    );
    let count = draft.len().min(cap);
    core::ptr::copy_nonoverlapping(draft.as_ptr(), out, count);
    count
}

#[test]
fn mixed_fields_resume_after_each_value() {
    let plan = [10, 11, 12, -1, 19, 13, 14, -1, 19, 15, 16];
    let answer = [10, 11, 12, 23, 24, 19, 13, 14, 25, 19, 15, 16];
    let lengths = [2, 1, 0, 0, 0, 2, 1, 0, 0, 2, 1, 0];
    for (i, count) in lengths.into_iter().enumerate() {
        let r = remaining(&plan, &answer[..i], answer[i]);
        assert_eq!(r, &answer[i + 1..i + 1 + count]);
    }
    assert!(remaining(&plan, &[10], 99).is_empty());
    assert!(remaining(&plan, &answer, 19).is_empty());
    let mut dst = [-2; 3];
    let count = unsafe {
        qrox_nano_fields_continue(
            plan.as_ptr(),
            plan.len(),
            answer.as_ptr(),
            5,
            19,
            dst.as_mut_ptr().add(1),
            1,
        )
    };
    assert_eq!((count, dst), (1, [-2, 13, -2]));
}
