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
