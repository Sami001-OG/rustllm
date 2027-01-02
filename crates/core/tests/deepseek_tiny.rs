//! DeepSeek tiny-random fixture parity: safetensors loader + per-token
//! forward vs the independent pure-Python reference in
//! `scripts/deepseek_tiny_fixture.py` (pinned inference semantics).
//! Run: cargo test --locked -p rustllm-core --release --features deepseek --test deepseek_tiny
#![cfg(feature = "deepseek")]

use rustllm_core::deepseek::{DeepSeekConfig, DeepSeekModel, SafetensorsCheckpoint};
use serde_json::Value;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/deepseek/fixtures/tiny")
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        dot += *x as f64 * y;
        na += (*x as f64) * (*x as f64);
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

#[test]
fn deepseek_tiny_fixture_matches_python_reference() {
    let dir = fixture_dir();
    let cfg_text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let expected: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let cfg = DeepSeekConfig::from_json_str(&cfg_text).unwrap();
    assert_eq!(cfg.num_layers, 3);
    assert_eq!(cfg.hidden_size, 32);
    let ckpt = SafetensorsCheckpoint::open_dir(&dir).unwrap();
    assert_eq!(ckpt.shard_count(), 1);

    // derived engram inputs: the fixture no longer stores them as tensors
    assert!(ckpt.tensor_info("engram_token_map.weight").is_err());
    assert!(ckpt.tensor_info("engram_multipliers.weight").is_err());
    let want_map: Vec<i64> = expected["engram_token_map"]
        .as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let want_mult: Vec<i64> = expected["engram_multipliers"]
        .as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    // Without a token map the loader now asks the caller to derive one.
    let cfg_no_map = DeepSeekConfig::from_json_str(&cfg_text).unwrap();
    let err = match DeepSeekModel::from_checkpoint(&ckpt, cfg_no_map) {
        Ok(_) => panic!("from_checkpoint must require a token map for engram layers"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("engram token map missing"), "unexpected error: {err}");
    let model = DeepSeekModel::from_checkpoint_with_token_map(&ckpt, cfg, Some(&want_map)).unwrap();

    // token map round-trips; multipliers are derived in Rust from config and
    // must match the NumPy-generated expectation byte-for-byte.
    assert_eq!(model.engram_token_map(), want_map.as_slice());
    assert_eq!(model.engram_multipliers(), want_mult.as_slice());

    let tokens: Vec<u32> = expected["tokens"].as_array().unwrap().iter()
        .map(|v| v.as_u64().unwrap() as u32).collect();
    let want_logits: Vec<Vec<f64>> = expected["logits"].as_array().unwrap().iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect())
        .collect();
    assert_eq!(tokens.len(), want_logits.len());

    let mut state = model.new_state(64).unwrap();
    let mut scratch = model.new_scratch();
    let vocab = model.config().vocab_size;
    let mut logits = vec![0.0f32; vocab];
    let mut max_abs_all = 0.0f32;
    for (i, &tok) in tokens.iter().enumerate() {
        model.forward_token(&mut state, tok, &mut logits, &mut scratch).unwrap();
        let want = &want_logits[i];
        let max_abs = logits.iter().zip(want.iter()).map(|(a, b)| (*a as f64 - b).abs() as f32).fold(0.0f32, f32::max);
        let cos = cosine(&logits, want);
        max_abs_all = max_abs_all.max(max_abs);
        assert!(max_abs < 2e-3, "token {i} logits max_abs {max_abs} (limit 2e-3)");
        assert!(cos > 0.9999, "token {i} logits cosine {cos}");
    }
    eprintln!("deepseek tiny: {} tokens, max_abs overall {max_abs_all:e}", tokens.len());

    // split prefill equivalence: reset and run in two chunks
    state.reset();
    assert_eq!(state.len, 0);
    let mut logits2 = vec![0.0f32; vocab];
    let mut scratch2 = model.new_scratch();
    for &tok in &tokens[..3] {
        model.forward_token(&mut state, tok, &mut logits2, &mut scratch2).unwrap();
    }
    for &tok in &tokens[3..] {
        model.forward_token(&mut state, tok, &mut logits2, &mut scratch2).unwrap();
    }
    for (a, b) in logits2.iter().zip(logits.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "split run diverged from single run");
    }

    // engram hash ids for the last token match the python reference
    let layouts = model.engram_layouts();
    let layout = &layouts[0];
    let mut ids = vec![0u64; layout.n_hash_cols()];
    rustllm_kernels::deepseek::engram_hash_ids(
        &state.engram_history[0],
        &model.engram_multipliers()[..model.config().engram_max_ngram_size],
        layout,
        model.engram_token_map()[model.config().engram_pad_token_id as usize],
        &mut ids,
    );
    let want_ids: Vec<u64> = expected["engram_hash_ids_by_layer"]["1"]
        .as_array().unwrap().last().unwrap()
        .as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(ids, want_ids, "engram hash ids for last token");
}

#[test]
fn deepseek_loader_rejects_bad_files() {
    let dir = std::env::temp_dir().join("rustllm_deepseek_bad_test");
    std::fs::create_dir_all(&dir).unwrap();
    // truncated header
    std::fs::write(dir.join("model.safetensors"), [8u8; 3]).unwrap();
    assert!(SafetensorsCheckpoint::open_dir(&dir).is_err());
    // header length beyond file
    let mut blob = Vec::new();
    blob.extend_from_slice(&9999u64.to_le_bytes());
    blob.extend_from_slice(b"{}");
    std::fs::write(dir.join("model.safetensors"), &blob).unwrap();
    assert!(SafetensorsCheckpoint::open_dir(&dir).is_err());
    // valid empty-ish header but missing required tensors -> model build error
    let header = br#"{"embed.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
    let mut blob = Vec::new();
    blob.extend_from_slice(&(header.len() as u64).to_le_bytes());
    blob.extend_from_slice(header);
    blob.extend_from_slice(&[0u8; 8]);
    std::fs::write(dir.join("model.safetensors"), &blob).unwrap();
    let ckpt = SafetensorsCheckpoint::open_dir(&dir).unwrap();
    let cfg_text = std::fs::read_to_string(fixture_dir().join("config.json")).unwrap();
    let cfg = DeepSeekConfig::from_json_str(&cfg_text).unwrap();
    assert!(DeepSeekModel::from_checkpoint(&ckpt, cfg).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
