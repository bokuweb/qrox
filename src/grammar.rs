// Include every UTF-8 lead that can start a code point in an inclusive range.
// The upstream decoder masks continuation bytes without checking canonical
// encoding. Keep ambiguous prefixes (including possible NUL) for it to decide.
#[no_mangle]
pub extern "C" fn qrox_grammar_range(starts: &mut [u8; 256], lo: u32, hi: u32) {
    for (byte, allow) in starts.iter_mut().enumerate() {
        let c = byte as u32;
        let (base, span) = match c {
            1..=127 => (c, 0),
            0xc2..=0xdf => ((c & 31) << 6, 63),
            0xe1..=0xef => ((c & 15) << 12, 4095),
            0xf1..=0xf7 => ((c & 7) << 18, 262143),
            _ => {
                *allow = 1;
                continue;
            }
        };
        *allow |= (base <= hi && lo <= base + span) as u8;
    }
}

#[test]
fn utf8_lead_ranges() {
    let mut mask = [0; 256];
    qrox_grammar_range(&mut mask, 48, 57);
    assert_eq!(mask[47..59], [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]);
    assert_eq!(mask[0xe6], 0);
    for c in [0xc0, 0xe0, 0xf0, 0xff] {
        assert_eq!(mask[c], 1);
    }
    for ch in ['é', '東', '京', '🦀'] {
        qrox_grammar_range(&mut mask, ch as u32, ch as u32);
        assert_eq!(mask[ch.encode_utf8(&mut [0; 4]).as_bytes()[0] as usize], 1);
    }
    assert_eq!(mask[48], 1);
    for lo in (1..=0x10ffff).step_by(4093) {
        let mut range = [0; 256];
        qrox_grammar_range(&mut range, lo, lo + 4092);
        for ch in (lo..=lo + 4092).filter_map(char::from_u32) {
            assert_eq!(range[ch.encode_utf8(&mut [0; 4]).as_bytes()[0] as usize], 1);
        }
    }
}

#[repr(C)]
pub struct Candidate {
    id: i32,
    logit: f32,
    p: f32,
}

/// # Safety
/// The caller supplies len writable llama_token_data records with initialized
/// IDs, and a disjoint rejection table of vocab bytes. Other fields can be
/// uninitialized. Never read a previous score or overwrite an accepted one.
#[no_mangle]
pub unsafe extern "C" fn qrox_grammar_mask(
    data: *mut Candidate,
    len: usize,
    reject: *const u8,
    vocab: usize,
) -> bool {
    for i in 0..len {
        let item = unsafe { data.add(i) };
        let id = unsafe { (*item).id } as usize;
        if id >= vocab {
            // Previous writes are idempotent if the caller falls back.
            return false;
        }
        if unsafe { *reject.add(id) } != 0 {
            unsafe { (*item).logit = f32::NEG_INFINITY };
        }
    }
    true
}

#[test]
fn grammar_mask_respects_permutations_and_existing_scores() {
    let mut v = [2, 0, 2, 1].map(|id| Candidate {
        id,
        logit: 2.5,
        p: 0.25,
    });
    v[1].logit = f32::NEG_INFINITY;
    let reject = [0, 0, 1];
    assert!(unsafe { qrox_grammar_mask(v.as_mut_ptr(), v.len(), reject.as_ptr(), 3) });
    assert!(v.iter().all(|x| x.p == 0.25));
    assert_eq!(
        v.map(|x| x.logit),
        [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 2.5]
    );
}

/// Compact canonical vocabulary positions for the full grammar validator.
/// Zero leads include EOG, empty pieces and NUL. Always defer them to llama.
///
/// # Safety
/// data has len records with initialized IDs. leads has len bytes, starts has
/// 256 bytes, out has len writable u32s and reject is null or len zeroed bytes.
/// All buffers are disjoint and len <= 524288.
#[no_mangle]
pub unsafe extern "C" fn qrox_grammar_leads(
    data: *mut Candidate,
    len: usize,
    leads: *const u8,
    starts: *const u8,
    reject: *mut u8,
    out: *mut u32,
) -> usize {
    let mut n = 0;
    for i in 0..len {
        unsafe {
            let item = data.add(i);
            if (*item).id as usize != i {
                // Earlier rejections are idempotent on the full fallback path.
                return len + 1;
            }
            let lead = *leads.add(i);
            if lead == 0 || *starts.add(lead as usize) != 0 {
                *out.add(n) = i as u32;
                n += 1;
            } else {
                (*item).logit = f32::NEG_INFINITY;
                if !reject.is_null() {
                    *reject.add(i) = 1;
                }
            }
        }
    }
    n
}

#[test]
fn leads_preserve_special_tokens_and_detect_reordering() {
    let mut data = [0, 1, 2, 3].map(|id| Candidate {
        id,
        logit: 1.,
        p: 0.2,
    });
    let mut starts = [0; 256];
    starts[230] = 1;
    let leads = [0, 65, 230, 32];
    let mut out = [99; 4];
    let mut reject = [0; 4];
    let scan = |data: &mut [Candidate; 4], reject, out| unsafe {
        qrox_grammar_leads(
            data.as_mut_ptr(),
            4,
            leads.as_ptr(),
            starts.as_ptr(),
            reject,
            out,
        )
    };
    assert_eq!(scan(&mut data, reject.as_mut_ptr(), out.as_mut_ptr()), 2);
    assert_eq!(out, [0, 2, 99, 99]);
    assert_eq!(reject, [0, 1, 0, 1]);
    assert_eq!(data[1].logit, f32::NEG_INFINITY);
    data.swap(2, 3);
    assert_eq!(scan(&mut data, core::ptr::null_mut(), out.as_mut_ptr()), 5);
    assert_eq!(data[3].logit, 1.);
}
