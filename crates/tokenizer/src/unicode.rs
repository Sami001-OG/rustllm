//! Unicode classification tables (matching llama.cpp) and GPT-2 byte-level
//! alphabet helpers.

use crate::unicode_tables::UNICODE_RANGES;

pub(crate) const FLAG_LETTER: u8 = 1;
pub(crate) const FLAG_NUMBER: u8 = 2;
pub(crate) const FLAG_SPACE: u8 = 4;
/// Internal marker added by the pre-tokenizer for in-range scalars whose
/// letter/number/space flags are all zero (punctuation, symbols, marks, ...).
pub(crate) const FLAG_VALID: u8 = 0x80;

/// Classification flags for one Unicode scalar value.
#[inline]
pub fn char_flags(c: char) -> u8 {
    let cp = c as u32;
    let idx = UNICODE_RANGES.partition_point(|&(start, _, _)| start <= cp);
    if idx == 0 {
        return 0;
    }
    let (start, end, flags) = UNICODE_RANGES[idx - 1];
    if cp >= start && cp < end {
        flags
    } else {
        0
    }
}

#[cfg(feature = "qwen4")]
#[inline]
pub fn is_mark(c: char) -> bool {
    let cp = c as u32;
    let idx = crate::unicode_tables::UNICODE_MARKS.partition_point(|&(start, _)| start <= cp);
    if idx == 0 {
        return false;
    }
    let (start, end) = crate::unicode_tables::UNICODE_MARKS[idx - 1];
    cp >= start && cp < end
}

#[cfg(test)]
#[inline]
pub fn is_letter(c: char) -> bool {
    char_flags(c) & FLAG_LETTER != 0
}

#[inline]
pub fn is_number(c: char) -> bool {
    char_flags(c) & FLAG_NUMBER != 0
}

#[inline]
pub fn is_space(c: char) -> bool {
    char_flags(c) & FLAG_SPACE != 0
}

/// Case folding used by the contraction rule `(?i:'s|'t|'re|'ve|'m|'ll|'d)`.
/// Full Unicode lowercasing only matters for ASCII letters in these suffixes
/// (plus U+017F LATIN SMALL LETTER LONG S, which folds to 's').
#[inline]
pub fn fold_contraction(c: char) -> char {
    if c == '\u{017F}' {
        's'
    } else if c.is_ascii_uppercase() {
        c.to_ascii_lowercase()
    } else {
        c
    }
}

#[inline]
const fn is_printable_byte(b: u8) -> bool {
    (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE)
}

/// GPT-2 byte-level encoder: maps each raw byte to the Unicode scalar value
/// whose UTF-8 encoding represents it in the vocabulary.
#[inline]
pub const fn byte_to_codepoint(byte: u8) -> u32 {
    if is_printable_byte(byte) {
        byte as u32
    } else {
        // Non-printable bytes are assigned U+0100, U+0101, ... in byte order.
        let mut n = 256u32;
        let mut b = 0u32;
        while b < byte as u32 {
            if !is_printable_byte(b as u8) {
                n += 1;
            }
            b += 1;
        }
        n
    }
}

const INVERSE_SIZE: usize = 512;
const fn build_inverse_map() -> [i16; INVERSE_SIZE] {
    let mut map = [-1i16; INVERSE_SIZE];
    let mut b = 0usize;
    while b < 256 {
        let cp = byte_to_codepoint(b as u8) as usize;
        if cp < INVERSE_SIZE {
            map[cp] = b as i16;
        }
        b += 1;
    }
    map
}
static CODEPOINT_TO_BYTE: [i16; INVERSE_SIZE] = build_inverse_map();

/// Inverse of [`byte_to_codepoint`]; returns the original byte if `c` belongs
/// to the GPT-2 byte-level alphabet.
#[inline]
pub fn codepoint_to_byte(c: char) -> Option<u8> {
    let cp = c as u32 as usize;
    if cp < INVERSE_SIZE {
        let v = CODEPOINT_TO_BYTE[cp];
        if v >= 0 {
            return Some(v as u8);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_alphabet_is_bijective() {
        let mut seen = [false; 256];
        for b in 0..=255u8 {
            let cp = byte_to_codepoint(b);
            let c = char::from_u32(cp).unwrap();
            assert_eq!(codepoint_to_byte(c), Some(b));
            assert!(!seen[b as usize]);
            seen[b as usize] = true;
        }
        // Known GPT-2 mappings: space -> Ġ (U+0120), newline -> Ċ (U+010A).
        assert_eq!(byte_to_codepoint(b' '), 0x0120);
        assert_eq!(byte_to_codepoint(b'\n'), 0x010A);
        assert_eq!(byte_to_codepoint(b'A'), b'A' as u32);
    }

    #[test]
    fn unicode_flags() {
        assert!(is_letter('A') && is_letter('é') && is_letter('日'));
        assert!(is_number('7') && !is_number('A'));
        assert!(is_space(' ') && is_space('\n') && is_space('\u{3000}'));
        assert_eq!(char_flags('!'), 0);
    }
}
