//! Hand-written pre-tokenizers that match llama.cpp's unicode split rules for
//! GPT-2, Qwen2, Llama-3, and SmolLM tokenizers.

use crate::unicode::{char_flags, fold_contraction, is_number, is_space, FLAG_LETTER, FLAG_NUMBER, FLAG_SPACE, FLAG_VALID};
#[cfg(feature = "qwen4")]
use crate::unicode::is_mark;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreType {
    Gpt2,
    Qwen2,
    Llama3,
    SmolLM,
    /// Qwen4/Qwen3.5 tiktoken-compatible splitter (opt-in feature `qwen4`).
    #[cfg(feature = "qwen4")]
    Qwen4,
}

impl PreType {
    /// Map GGUF `tokenizer.ggml.pre` to the matching splitter family.
    pub fn from_name(name: &str) -> Self {
        match name {
            #[cfg(feature = "qwen4")]
            "qwen4" | "qwen35" => Self::Qwen4,
            "qwen2" | "stablelm2" | "hunyuan" | "solar-open" | "grok-2" => Self::Qwen2,
            "llama3" | "llama-bpe" | "dbrx" | "smaug" => Self::Llama3,
            "smollm" => Self::SmolLM,
            // GPT-2 and models sharing its regex
            _ => Self::Gpt2,
        }
    }
}

#[inline]
fn flags_at(chars: &[char], pos: usize, end: usize) -> u8 {
    if pos < end {
        char_flags(chars[pos]) | FLAG_VALID
    } else {
        0
    }
}

#[inline]
fn add_range(out: &mut Vec<(usize, usize)>, prev: &mut usize, end: usize) {
    if end > *prev {
        out.push((*prev, end));
    }
    *prev = end;
}

fn split_gpt2_range(chars: &[char], ini: usize, end: usize, out: &mut Vec<(usize, usize)>) {
    let mut prev_end = ini;
    let mut pos = ini;
    while pos < end {
        let cpt = chars[pos];

        // 's|'t|'re|'ve|'m|'ll|'d (lowercase only, as in the GPT-2 regex)
        if cpt == '\'' && pos + 1 < end {
            let n = chars[pos + 1];
            if matches!(n, 's' | 't' | 'm' | 'd') {
                pos += 2;
                add_range(out, &mut prev_end, pos);
                continue;
            }
            if pos + 2 < end {
                let nn = chars[pos + 2];
                if (n == 'r' && nn == 'e') || (n == 'v' && nn == 'e') || (n == 'l' && nn == 'l') {
                    pos += 3;
                    add_range(out, &mut prev_end, pos);
                    continue;
                }
            }
        }

        let flags2 = if cpt == ' ' {
            flags_at(chars, pos + 1, end)
        } else {
            char_flags(cpt) | FLAG_VALID
        };

        // " ?\p{L}+"
        if flags2 & FLAG_LETTER != 0 {
            if cpt == ' ' {
                pos += 1;
            }
            while pos < end && char_flags(chars[pos]) & FLAG_LETTER != 0 {
                pos += 1;
            }
            add_range(out, &mut prev_end, pos);
            continue;
        }
        // " ?\p{N}+"
        if flags2 & FLAG_NUMBER != 0 {
            if cpt == ' ' {
                pos += 1;
            }
            while pos < end && char_flags(chars[pos]) & FLAG_NUMBER != 0 {
                pos += 1;
            }
            add_range(out, &mut prev_end, pos);
            continue;
        }
        // " ?[^\s\p{L}\p{N}]+"
        if flags2 & (FLAG_SPACE | FLAG_LETTER | FLAG_NUMBER | FLAG_VALID) == FLAG_VALID {
            if cpt == ' ' {
                pos += 1;
            }
            while pos < end {
                let f = flags_at(chars, pos, end);
                if f & (FLAG_SPACE | FLAG_LETTER | FLAG_NUMBER | FLAG_VALID) != FLAG_VALID {
                    break;
                }
                pos += 1;
            }
            add_range(out, &mut prev_end, pos);
            continue;
        }

        // "\\s+(?!\\S)" and "\\s+"
        let mut nws = 0usize;
        while pos + nws < end && is_space(chars[pos + nws]) {
            nws += 1;
        }
        if nws > 1 && pos + nws < end {
            pos += nws - 1;
            add_range(out, &mut prev_end, pos);
            continue;
        }
        if nws > 0 {
            pos += nws;
            add_range(out, &mut prev_end, pos);
            continue;
        }

        // No match: emit one scalar.
        pos += 1;
        add_range(out, &mut prev_end, pos);
    }
    add_range(out, &mut prev_end, end);
}

/// SmolLM/GPT-2-style pre-splitter first isolates each number as its own chunk
/// (`unicode_split_digit`), then the GPT-2 regex is applied to each chunk.
fn split_single_numbers(chars: &[char], ini: usize, end: usize, out: &mut Vec<(usize, usize)>) {
    let mut prev_end = ini;
    let mut pos = ini;
    while pos < end {
        if is_number(chars[pos]) {
            if pos > prev_end {
                out.push((prev_end, pos));
            }
            out.push((pos, pos + 1));
            prev_end = pos + 1;
        }
        pos += 1;
    }
    if end > prev_end {
        out.push((prev_end, end));
    }
}

fn split_qwen_or_llama(chars: &[char], ini: usize, end: usize, llama3: bool, out: &mut Vec<(usize, usize)>) {
    let mut prev_end = ini;
    let mut pos = ini;
    while pos < end {
        let cpt = chars[pos];
        let flags = char_flags(cpt);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' && pos + 1 < end {
            let n = fold_contraction(chars[pos + 1]);
            if matches!(n, 's' | 't' | 'm' | 'd') {
                pos += 2;
                add_range(out, &mut prev_end, pos);
                continue;
            }
            if pos + 2 < end {
                let nn = fold_contraction(chars[pos + 2]);
                if (n == 'r' && nn == 'e') || (n == 'v' && nn == 'e') || (n == 'l' && nn == 'l') {
                    pos += 3;
                    add_range(out, &mut prev_end, pos);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(cpt == '\r' || cpt == '\n' || (flags & FLAG_NUMBER) != 0)
            && ((flags & FLAG_LETTER) != 0 || (flags_at(chars, pos + 1, end) & FLAG_LETTER) != 0) {
                pos += 1;
                while pos < end && (char_flags(chars[pos]) & FLAG_LETTER) != 0 {
                    pos += 1;
                }
                add_range(out, &mut prev_end, pos);
                continue;
            }

        // \p{N}{1,3} (Llama-3) or \p{N} (Qwen2)
        if (flags & FLAG_NUMBER) != 0 {
            if llama3 {
                let mut count = 0usize;
                while pos < end && (char_flags(chars[pos]) & FLAG_NUMBER) != 0 {
                    pos += 1;
                    count += 1;
                    if count == 3 {
                        add_range(out, &mut prev_end, pos);
                        count = 0;
                    }
                }
                add_range(out, &mut prev_end, pos);
            } else {
                pos += 1;
                add_range(out, &mut prev_end, pos);
            }
            continue;
        }

        // " ?[^\s\p{L}\p{N}]+[\r\n]*"
        let flags2 = if cpt == ' ' {
            flags_at(chars, pos + 1, end)
        } else {
            flags | FLAG_VALID
        };
        if flags2 & (FLAG_SPACE | FLAG_LETTER | FLAG_NUMBER | FLAG_VALID) == FLAG_VALID {
            if cpt == ' ' {
                pos += 1;
            }
            loop {
                let f = flags_at(chars, pos, end);
                if f & (FLAG_SPACE | FLAG_LETTER | FLAG_NUMBER | FLAG_VALID) != FLAG_VALID {
                    break;
                }
                pos += 1;
            }
            while pos < end && (chars[pos] == '\r' || chars[pos] == '\n') {
                pos += 1;
            }
            add_range(out, &mut prev_end, pos);
            continue;
        }

        // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        let mut nws = 0usize;
        let mut last_end_r_or_n = 0usize;
        while pos + nws < end && is_space(chars[pos + nws]) {
            let c2 = chars[pos + nws];
            if c2 == '\r' || c2 == '\n' {
                last_end_r_or_n = pos + nws + 1;
            }
            nws += 1;
        }
        if last_end_r_or_n > 0 {
            pos = last_end_r_or_n;
            add_range(out, &mut prev_end, pos);
            continue;
        }
        if nws > 1 && pos + nws < end {
            pos += nws - 1;
            add_range(out, &mut prev_end, pos);
            continue;
        }
        if nws > 0 {
            pos += nws;
            add_range(out, &mut prev_end, pos);
            continue;
        }

        pos += 1;
        add_range(out, &mut prev_end, pos);
    }
    add_range(out, &mut prev_end, end);
}

#[cfg(feature = "qwen4")]
#[inline]
fn is_lm(c: char) -> bool {
    char_flags(c) & FLAG_LETTER != 0 || is_mark(c)
}

/// Qwen4/Qwen3.5 pre-tokenizer regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
#[cfg(feature = "qwen4")]
fn split_qwen4(chars: &[char], ini: usize, end: usize, out: &mut Vec<(usize, usize)>) {
    let mut prev_end = ini;
    let mut pos = ini;
    while pos < end {
        let cpt = chars[pos];
        let flags = char_flags(cpt);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' && pos + 1 < end {
            let n = fold_contraction(chars[pos + 1]);
            if matches!(n, 's' | 't' | 'm' | 'd') {
                pos += 2;
                add_range(out, &mut prev_end, pos);
                continue;
            }
            if pos + 2 < end {
                let nn = fold_contraction(chars[pos + 2]);
                if (n == 'r' && nn == 'e') || (n == 'v' && nn == 'e') || (n == 'l' && nn == 'l') {
                    pos += 3;
                    add_range(out, &mut prev_end, pos);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_lm(cpt) {
            while pos < end && is_lm(chars[pos]) {
                pos += 1;
            }
            add_range(out, &mut prev_end, pos);
            continue;
        }
        if !(cpt == '\r' || cpt == '\n' || (flags & FLAG_NUMBER) != 0)
            && pos + 1 < end
            && is_lm(chars[pos + 1])
        {
            pos += 1;
            while pos < end && is_lm(chars[pos]) {
                pos += 1;
            }
            add_range(out, &mut prev_end, pos);
            continue;
        }

        // \p{N}
        if (flags & FLAG_NUMBER) != 0 {
            pos += 1;
            add_range(out, &mut prev_end, pos);
            continue;
        }

        // " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        let next_is_other = |p: usize| -> bool {
            if p >= end {
                return false;
            }
            let c = chars[p];
            let f = char_flags(c);
            (f & (FLAG_SPACE | FLAG_LETTER | FLAG_NUMBER)) == 0 && !is_mark(c)
        };
        if cpt == ' ' && next_is_other(pos + 1) {
            pos += 1;
            while pos < end && next_is_other(pos) {
                pos += 1;
            }
            while pos < end && (chars[pos] == '\r' || chars[pos] == '\n') {
                pos += 1;
            }
            add_range(out, &mut prev_end, pos);
            continue;
        }
        if next_is_other(pos) {
            while pos < end && next_is_other(pos) {
                pos += 1;
            }
            while pos < end && (chars[pos] == '\r' || chars[pos] == '\n') {
                pos += 1;
            }
            add_range(out, &mut prev_end, pos);
            continue;
        }

        // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        let mut nws = 0usize;
        let mut last_end_r_or_n = 0usize;
        while pos + nws < end && is_space(chars[pos + nws]) {
            let c2 = chars[pos + nws];
            if c2 == '\r' || c2 == '\n' {
                last_end_r_or_n = pos + nws + 1;
            }
            nws += 1;
        }
        if last_end_r_or_n > 0 {
            pos = last_end_r_or_n;
            add_range(out, &mut prev_end, pos);
            continue;
        }
        if nws > 1 && pos + nws < end {
            pos += nws - 1;
            add_range(out, &mut prev_end, pos);
            continue;
        }
        if nws > 0 {
            pos += nws;
            add_range(out, &mut prev_end, pos);
            continue;
        }

        pos += 1;
        add_range(out, &mut prev_end, pos);
    }
    add_range(out, &mut prev_end, end);
}

/// Pre-tokenize `text` into slices. Resulting slices are contiguous pieces
/// covering the whole input; concatenating them yields `text`.
pub fn pretokenize<'a>(mode: PreType, text: &'a str, out: &mut Vec<&'a str>) {
    if text.is_empty() {
        return;
    }
    let chars: Vec<char> = text.chars().collect();
    let mut offsets = Vec::with_capacity(chars.len() + 1);
    let mut b = 0usize;
    offsets.push(0usize);
    for &c in &chars {
        b += c.len_utf8();
        offsets.push(b);
    }
    let n = chars.len();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    match mode {
        PreType::Gpt2 => split_gpt2_range(&chars, 0, n, &mut ranges),
        PreType::Qwen2 => split_qwen_or_llama(&chars, 0, n, false, &mut ranges),
        PreType::Llama3 => split_qwen_or_llama(&chars, 0, n, true, &mut ranges),
        PreType::SmolLM => {
            let mut first: Vec<(usize, usize)> = Vec::new();
            split_single_numbers(&chars, 0, n, &mut first);
            for (s, e) in first {
                split_gpt2_range(&chars, s, e, &mut ranges);
            }
        }
        #[cfg(feature = "qwen4")]
        PreType::Qwen4 => split_qwen4(&chars, 0, n, &mut ranges),
    }
    for (s, e) in ranges {
        if e > s {
            out.push(&text[offsets[s]..offsets[e]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(mode: PreType, text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        pretokenize(mode, text, &mut out);
        out
    }

    #[test]
    fn gpt2_basic() {
        assert_eq!(
            split(PreType::Gpt2, "Hello, world! It's 123  spaces"),
            vec!["Hello", ",", " world", "!", " It", "'s", " 123", " ", " spaces"]
        );
    }

    #[test]
    fn smollm_digits_are_isolated() {
        // num1 split first, then GPT-2; the space before a digit stays as a
        // separate trailing-space chunk rather than attaching to the next word.
        assert_eq!(
            split(PreType::SmolLM, "I have 123 apples"),
            vec!["I", " have", " ", "1", "2", "3", " apples"]
        );
    }

    #[test]
    fn qwen2_rules() {
        assert_eq!(
            split(PreType::Qwen2, "Hello, world! 12:45 can't"),
            vec!["Hello", ",", " world", "!", " ", "1", "2", ":", "4", "5", " can", "'t"]
        );
        assert_eq!(
            split(PreType::Qwen2, "a\r\n  b"),
            vec!["a", "\r\n", " ", " b"]
        );
    }

    #[test]
    fn llama3_chunks_digits_by_three() {
        assert_eq!(
            split(PreType::Llama3, "1234567 x"),
            vec!["123", "456", "7", " x"]
        );
        assert_eq!(split(PreType::Llama3, "don't"), vec!["don", "'t"]);
    }

    #[test]
    fn concatenation_always_equals_input() {
        for mode in [PreType::Gpt2, PreType::Qwen2, PreType::Llama3, PreType::SmolLM] {
            for s in [
                "Hello, world!",
                "  multiple   spaces\nand newline",
                "café naïve 🚀 日本語",
                "It's 12:45, isn't it?",
                "a\tb\r\nc",
            ] {
                let parts = split(mode, s);
                assert_eq!(parts.concat(), s, "mode {mode:?} text {s:?}");
            }
        }
    }
}
