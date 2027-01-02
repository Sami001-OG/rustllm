//! End-to-end structured-output test on the local 0.5B model.
//!
//! Skips (with a message) when the local Qwen2.5-0.5B-Instruct Q4_K_M GGUF is
//! not present, matching the other real-model integration tests in this repo.
//! Run: cargo test --locked -p rustllm-server --release --test grammar_generation -- --nocapture

use rustllm_core::{AlignmentPolicy, EngineConfig, KvCacheDtype, Model, RepackMode};
use rustllm_kernels::KernelBackend;
use rustllm_server::{
    create_real_workers, schema_from_value, ChatMessage, ChatRequest, FinishReason, GrammarSpec,
    ServerConfig,
};
use rustllm_tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

fn model_path() -> Option<PathBuf> {
    let path = std::env::var("RUSTLLM_TEST_MODEL").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
    });
    path.exists().then_some(path)
}

fn base_request(content: &str, max_tokens: usize) -> ChatRequest {
    ChatRequest {
        request_id: "grammar-e2e".to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: content.to_string(),
        }],
        max_tokens,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 42,
        stream: false,
        stop: Vec::new(),
        grammar: None,
    }
}

#[test]
fn local_model_generates_schema_conforming_json() {
    let Some(path) = model_path() else {
        eprintln!("skipping grammar end-to-end test: local 0.5B model not found");
        return;
    };
    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off)
        .expect("load local model");
    let tokenizer = Tokenizer::from_gguf(model.gguf()).expect("tokenizer");
    let cfg = EngineConfig {
        max_seq: 512,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 2,
        prefill_batch: 32,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    };
    let mut config = ServerConfig::new("qwen2.5-0.5b", 1, 512);
    config.max_tokens_limit = 64;
    let mut workers =
        create_real_workers(&model, &tokenizer, "qwen2.5-0.5b", &cfg, 1, 512, 64).unwrap();
    let worker = &mut workers[0];

    let schema = json!({
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["cat", "dog"]}
        },
        "required": ["kind"],
        "additionalProperties": false
    });
    let mut request = base_request(
        "Classify the animal: a friendly cat that purrs. Reply with JSON.",
        48,
    );
    request.grammar = Some(GrammarSpec::new(schema_from_value(&schema).unwrap()));

    let cancel = AtomicBool::new(false);
    let mut emitted = String::new();
    let outcome = worker
        .run_chat(&request, &cancel, &mut |delta| {
            emitted.push_str(&delta);
            true
        })
        .expect("grammar-constrained generation failed");
    eprintln!(
        "grammar e2e output (finish={:?}, completion_tokens={}): {:?}",
        outcome.finish_reason, outcome.completion_tokens, emitted
    );
    assert!(outcome.completion_tokens > 0);
    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Stop | FinishReason::Length
    ));

    let value: Value = serde_json::from_str(emitted.trim()).unwrap_or_else(|e| {
        panic!("emitted text is not valid JSON ({e}): {emitted:?}");
    });
    let obj = value
        .as_object()
        .unwrap_or_else(|| panic!("emitted JSON is not an object: {emitted:?}"));
    assert!(
        obj.contains_key("kind"),
        "required key `kind` missing: {emitted:?}"
    );
    let kind = obj["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("`kind` must be a string: {emitted:?}"));
    assert!(
        kind == "cat" || kind == "dog",
        "`kind` outside enum: {emitted:?}"
    );
    assert_eq!(obj.len(), 1, "additionalProperties false violated: {emitted:?}");

    // The same local model still generates plain text when unconstrained.
    let plain = base_request("Say hello.", 4);
    emitted.clear();
    let outcome = worker
        .run_chat(&plain, &cancel, &mut |delta| {
            emitted.push_str(&delta);
            true
        })
        .expect("plain generation failed");
    eprintln!(
        "plain e2e output (finish={:?}, completion_tokens={}): {:?}",
        outcome.finish_reason, outcome.completion_tokens, emitted
    );
    assert!(outcome.completion_tokens > 0);
    assert!(!emitted.trim().is_empty());
}
