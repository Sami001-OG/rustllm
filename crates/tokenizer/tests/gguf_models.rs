//! Real-model tokenizer checks. Tests are skipped automatically when the
//! corresponding GGUF file is not present in `models/`.

use rustllm_core::{AlignmentPolicy, GgufFile};
use rustllm_tokenizer::{PreType, Tokenizer};
use std::path::PathBuf;

fn model_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(name)
}

fn load(name: &str) -> Option<Tokenizer> {
    let p = model_path(name);
    if !p.exists() {
        eprintln!("skipping tokenizer test: {} not found", p.display());
        return None;
    }
    let gguf = GgufFile::open(&p, AlignmentPolicy::Gguf).expect("open gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("build tokenizer");
    Some(tok)
}

#[test]
fn smollm_tokenization_matches_llama_cpp_oracle() {
    let Some(tok) = load("SmolLM2-135M-Instruct-Q4_K_M.gguf") else {
        return;
    };
    assert_eq!(tok.vocab_size(), 49152);
    assert_eq!(tok.pre_type(), PreType::SmolLM);
    assert_eq!(tok.eos_token_ids(), &[2]);
    assert_eq!(tok.bos_token_id(), Some(1));
    assert!(!tok.add_bos());

    let cases: &[(&str, &[u32])] = &[
        ("Hello, world!", &[19556, 28, 905, 17]),
        (
            "I have 123 apples and 4567 oranges.",
            &[57, 457, 216, 33, 34, 35, 13855, 284, 216, 36, 37, 38, 39, 27068, 30],
        ),
        (
            "It's 12:45, isn't it?",
            &[1589, 506, 216, 33, 34, 42, 36, 37, 28, 3247, 982, 357, 47],
        ),
        ("2+2=4", &[34, 27, 34, 45, 36]),
        (
            "<|im_start|>user\nHi<|im_end|>\n",
            &[1, 4093, 198, 26843, 2, 198],
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(&tok.encode_ex(text, true), expected, "tokenize {text:?}");
        assert_eq!(tok.decode(expected), *text, "decode {text:?}");
    }
    // Special parsing disabled treats the control tags as plain text.
    let plain = tok.encode_ex("<|im_end|>", false);
    assert_ne!(plain, vec![2]);
}

#[test]
fn qwen25_tokenization_matches_llama_cpp_oracle() {
    let Some(tok) = load("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf") else {
        return;
    };
    assert_eq!(tok.vocab_size(), 151936);
    assert_eq!(tok.pre_type(), PreType::Qwen2);
    assert_eq!(tok.eos_token_ids(), &[151645]);
    assert!(!tok.add_bos());

    let cases: &[(&str, &[u32])] = &[
        ("Hello, world!", &[9707, 11, 1879, 0]),
        (
            "I have 123 apples and 4567 oranges.",
            &[40, 614, 220, 16, 17, 18, 40676, 323, 220, 19, 20, 21, 22, 84038, 13],
        ),
        (
            "It's 12:45, isn't it?",
            &[2132, 594, 220, 16, 17, 25, 19, 20, 11, 4436, 944, 432, 30],
        ),
        ("2+2=4", &[17, 10, 17, 28, 19]),
        (
            "<|im_start|>user\nHi<|im_end|>\n",
            &[151644, 872, 198, 13048, 151645, 198],
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(&tok.encode_ex(text, true), expected, "tokenize {text:?}");
        assert_eq!(tok.decode(expected), *text, "decode {text:?}");
    }
}

#[test]
fn tokenizer_roundtrips_unicode_and_whitespace() {
    let texts = [
        "Hello, world!",
        "café naïve 🚀 日本語",
        "  multiple   spaces\nand\ttabs\n",
        "It's 12:45, isn't it? They'll say \"hi\".",
        "emoji 😀😀 and symbols ∑∫≈ ≠",
        "Tabs\tand\r\nCRLF mixed   ",
    ];
    for name in [
        "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
    ] {
        let Some(tok) = load(name) else {
            continue;
        };
        for text in texts {
            let ids = tok.encode_ex(text, false);
            assert!(!ids.is_empty(), "{name}: empty encoding for {text:?}");
            assert_eq!(tok.decode(&ids), text, "{name}: roundtrip failed for {text:?}");
        }
    }
}
