#![cfg(feature = "qwen4")]
//! Qwen4 tokenizer tests against independent token IDs (Q05).
//! Run with a metadata-only shard 0 or any GGUF containing the Qwen4 tokenizer:
//!   QWEN4_TOKENIZER_GGUF=/path/qwen4-00001.gguf cargo test --locked \
//!     -p rustllm-tokenizer --release --features qwen4 --test qwen4_tokenizer

use rustllm_core::{AlignmentPolicy, GgufFile};
use rustllm_tokenizer::{PreType, Tokenizer};
use std::path::PathBuf;

fn tokenizer_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("QWEN4_TOKENIZER_GGUF") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
    if p.is_file() { Some(p) } else { None }
}

fn decode_hex(s: &str) -> String {
    let bytes: Vec<u8> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect();
    String::from_utf8(bytes).unwrap()
}

fn parse_ids(s: &str) -> Vec<u32> {
    if s.is_empty() {
        return Vec::new();
    }
    s.split(',').map(|x| x.parse::<u32>().unwrap()).collect()
}

#[test]
fn qwen4_tokenizer_matches_independent_reference_cases() {
    let Some(path) = tokenizer_path() else {
        eprintln!("skipping qwen4 tokenizer test: QWEN4_TOKENIZER_GGUF not available");
        return;
    };
    let gguf = GgufFile::open(&path, AlignmentPolicy::Gguf).expect("open tokenizer shard/GGUF");
    let tok = Tokenizer::from_gguf(&gguf).expect("build Qwen4 tokenizer");
    assert_eq!(tok.vocab_size(), 248320);
    assert_eq!(tok.pre_type(), PreType::Qwen4);
    assert_eq!(tok.model_name(), "gpt2");
    assert_eq!(tok.eos_token_ids(), &[248046]);
    assert_eq!(tok.pad_token_id(), Some(248044));
    assert!(!tok.add_bos());

    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/tokenizer_cases.tsv");
    let text = std::fs::read_to_string(&fixture).expect("read tokenizer cases fixture");
    let mut checked = 0usize;
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 4, "bad fixture line: {line}");
        let name = cols[0];
        let parse_special = cols[1] == "1";
        let input = decode_hex(cols[2]);
        let expected = parse_ids(cols[3]);
        let got = tok.encode_ex(&input, parse_special);
        assert_eq!(got, expected, "case `{name}` encode mismatch");
        assert_eq!(tok.decode(&got), input, "case `{name}` decode roundtrip");
        checked += 1;
    }
    assert_eq!(checked, 6, "expected six tokenizer reference cases");
}

#[test]
fn qwen4_tokenizer_manual_checks() {
    let Some(path) = tokenizer_path() else {
        return;
    };
    let gguf = GgufFile::open(&path, AlignmentPolicy::Gguf).expect("open tokenizer GGUF");
    let tok = Tokenizer::from_gguf(&gguf).expect("build Qwen4 tokenizer");
    // Independent README-tokenizer.md compatibility example prefix IDs:
    // <|im_start|>system\nReasoning effort is set to high.<|im_end|>
    let prefix = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>";
    let expected_prefix = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046,
    ];
    assert_eq!(tok.encode(prefix), expected_prefix);
    // With special parsing disabled the same text has no special-token IDs.
    let plain = tok.encode_ex("<|im_end|>", false);
    assert_ne!(plain, vec![248046]);
    assert_eq!(tok.decode(&plain), "<|im_end|>");
    // Qwen4 ignore_merges/pretokenizer smoke: whitespace and combining marks.
    for s in ["  spaces\tand\nlines\r\n", "e\u{0301} combining", "日本語 🚀 café"] {
        let ids = tok.encode_ex(s, false);
        assert!(!ids.is_empty(), "empty encode for {s:?}");
        assert_eq!(tok.decode(&ids), s, "roundtrip failed for {s:?}");
    }
}


#[test]
fn qwen4_tokenizer_matches_official_tiktoken_reference_cases() {
    let Some(path) = tokenizer_path() else {
        return;
    };
    let gguf = GgufFile::open(&path, AlignmentPolicy::Gguf).expect("open tokenizer GGUF");
    let tok = Tokenizer::from_gguf(&gguf).expect("build Qwen4 tokenizer");
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/tokenizer_official_cases.tsv");
    let text = std::fs::read_to_string(&fixture).expect("read official tokenizer cases");
    let decode_hex = |hex: &str| -> String {
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        String::from_utf8(bytes).unwrap()
    };
    let mut checked_raw = 0usize;
    let mut checked_segments = 0usize;
    let mut checked_chat = 0usize;
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.first() == Some(&"chat") {
            assert_eq!(cols.len(), 6, "bad official chat fixture line: {line}");
            let name = cols[1];
            let effort = cols[2];
            let system = if cols[3].is_empty() {
                None
            } else {
                Some(decode_hex(cols[3]))
            };
            let prompt = decode_hex(cols[4]);
            let expected = parse_ids(cols[5]);
            let got = tok
                .encode_qwen4_chat_prompt(&prompt, system.as_deref(), effort)
                .unwrap();
            assert_eq!(got, expected, "official chat case `{name}` mismatch");
            checked_chat += 1;
            continue;
        }
        assert_eq!(cols.len(), 5, "bad official fixture line: {line}");
        let kind = cols[0];
        let name = cols[1];
        let allow_special = cols[2] == "1";
        let input = decode_hex(cols[3]);
        let expected = parse_ids(cols[4]);
        let got = tok.encode_ex(&input, allow_special);
        assert_eq!(got, expected, "official case `{kind}:{name}` mismatch");
        if kind == "raw" {
            checked_raw += 1;
            if !allow_special {
                assert_eq!(tok.decode(&got), input, "raw case `{name}` decode roundtrip");
            }
        } else {
            assert_eq!(kind, "segment", "unknown case kind {kind}");
            checked_segments += 1;
        }
    }
    assert_eq!(checked_raw, 8, "expected eight official raw cases");
    assert_eq!(checked_segments, 36, "expected 36 official chat segments");
    assert_eq!(checked_chat, 4, "expected four official rendered chat cases");
}
