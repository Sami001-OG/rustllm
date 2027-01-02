//! DeepSeek Engram multiplier derivation parity against NumPy golden vectors.
//! Run: cargo test --locked -p rustllm-core --release --features deepseek --test deepseek_engram

use rustllm_core::deepseek::engram::engram_hash_multipliers;
use serde_json::Value;
use std::path::PathBuf;

fn vectors_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/deepseek/fixtures/engram_numpy_vectors.json")
}

#[test]
fn hash_multipliers_match_numpy_pcg64_vectors_byte_for_byte() {
    let text = std::fs::read_to_string(vectors_path()).expect("read engram numpy vectors");
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        doc["engram_py_sha256"].as_str().unwrap(),
        "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"
    );
    let cases = doc["cases"].as_array().unwrap();
    assert!(cases.len() >= 6, "expected several NumPy vector cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let layer_ids: Vec<usize> = case["layer_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let max_ngram_size = case["max_ngram_size"].as_u64().unwrap() as usize;
        let compressed_vocab_size = case["compressed_vocab_size"].as_u64().unwrap();
        let bound = case["bound"].as_u64().unwrap();
        // Recompute the bound formula from engram.py and check the fixture.
        let expect_bound = {
            let mut b = ((i64::MAX as u64) / compressed_vocab_size) / 2;
            if b == 0 {
                b = 1;
            }
            b
        };
        assert_eq!(bound, expect_bound, "case {name}: bound mismatch");
        let want: Vec<i64> = case["multipliers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let raw: Vec<i64> = case["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(want.len(), layer_ids.len() * max_ngram_size, "case {name}");
        for (v, m) in raw.iter().zip(want.iter()) {
            assert_eq!(v * 2 + 1, *m, "case {name}: values*2+1 mismatch");
        }
        let got = engram_hash_multipliers(&layer_ids, max_ngram_size, compressed_vocab_size)
            .unwrap_or_else(|e| panic!("case {name}: derivation failed: {e}"));
        assert_eq!(got, want, "case {name}: multipliers differ from NumPy");
    }
}

#[test]
fn tiny_config_derives_the_fixture_multipliers() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/deepseek/fixtures/tiny");
    let cfg_text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let cfg = rustllm_core::deepseek::DeepSeekConfig::from_json_str(&cfg_text).unwrap();
    let expected: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let want: Vec<i64> = expected["engram_multipliers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(cfg.engram_hash_multipliers().unwrap(), want);
}
