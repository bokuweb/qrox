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
