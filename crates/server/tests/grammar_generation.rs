//! End-to-end structured-output test on the local 0.5B model.
//!
//! Skips (with a message) when the local Qwen2.5-0.5B-Instruct Q4_K_M GGUF is
//! not present, matching the other real-model integration tests in this repo.
//! Run: cargo test --locked -p rustllm-server --release --test grammar_generation -- --nocapture

use rustllm_core::{AlignmentPolicy, EngineConfig, KvCacheDtype, Model, RepackMode};
use rustllm_kernels::KernelBackend;
use rustllm_server::{
    bind_loopback, create_real_workers, schema_from_value, serve_workers, ChatMessage, ChatRequest,
    FinishReason, GrammarSpec, ServerConfig, StepResult,
};
use rustllm_tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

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
    worker.reset();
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

/// Verifies the begin()/step() split preserves the previously documented
/// real-model behavior (docs/API_SERVER.md stop-sequence smoke): greedy
/// `Say hello in one short sentence.` -> `"Hello! It's a pleasure to meet you!"`
/// finish=stop 10 tokens, and `stop:["pleasure"]` -> `"Hello! It's a "`
/// finish=stop 6 tokens. It also drives begin()/step() manually and checks
/// the outcome matches run_chat.
#[test]
fn local_model_stop_strings_and_stepping_match_documented_behavior() {
    let Some(path) = model_path() else {
        eprintln!("skipping stop/stepping test: local 0.5B model not found");
        return;
    };
    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off)
        .expect("load local model");
    let tokenizer = Tokenizer::from_gguf(model.gguf()).expect("tokenizer");
    let cfg = EngineConfig {
        max_seq: 512,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 1,
        prefill_batch: 32,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    };
    let workers = create_real_workers(&model, &tokenizer, "qwen2.5-0.5b", &cfg, 1, 512, 64).unwrap();
    let mut workers = workers;
    let worker = &mut workers[0];
    let cancel = AtomicBool::new(false);

    let mut baseline = base_request("Say hello in one short sentence.", 16);
    baseline.stop = Vec::new();
    worker.reset();
    let mut text = String::new();
    let outcome = worker
        .run_chat(&baseline, &cancel, &mut |d| {
            text.push_str(&d);
            true
        })
        .unwrap();
    eprintln!(
        "stop baseline: {:?} finish={:?} completion={}",
        text, outcome.finish_reason, outcome.completion_tokens
    );
    assert_eq!(text, "Hello! It's a pleasure to meet you!");
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.completion_tokens, 10);

    let mut stopped = base_request("Say hello in one short sentence.", 16);
    stopped.stop = vec!["pleasure".to_string()];
    worker.reset();
    text.clear();
    let outcome = worker
        .run_chat(&stopped, &cancel, &mut |d| {
            text.push_str(&d);
            true
        })
        .unwrap();
    eprintln!(
        "stop matched: {:?} finish={:?} completion={}",
        text, outcome.finish_reason, outcome.completion_tokens
    );
    assert_eq!(text, "Hello! It's a ");
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.completion_tokens, 6);

    // Manual begin()/step() stepping yields the same outcome and deltas.
    worker.reset();
    text.clear();
    let outcome = match worker.begin(&stopped, &cancel).unwrap() {
        Some(outcome) => outcome,
        None => loop {
            match worker
                .step(&cancel, &mut |d| {
                    text.push_str(&d);
                    true
                })
                .unwrap()
            {
                StepResult::Pending => {}
                StepResult::Finished(outcome) => break outcome,
            }
        },
    };
    assert_eq!(text, "Hello! It's a ");
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.completion_tokens, 6);
    worker.reset();
}

fn post_chat(addr: SocketAddr, body: &Value) -> (u16, Value) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    let payload = serde_json::to_vec(body).unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.write_all(&payload).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("response header terminator");
    let head = std::str::from_utf8(&raw[..header_end]).unwrap();
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let value: Value = serde_json::from_slice(&raw[header_end + 4..]).unwrap();
    (status, value)
}

/// Full HTTP path with the real 0.5B model and the continuous-batching
/// scheduler: two concurrent requests (plain text and grammar-constrained
/// JSON) are served by the two workers through begin()/step().
#[test]
fn continuous_batching_serves_real_model_requests_concurrently() {
    let Some(path) = model_path() else {
        eprintln!("skipping continuous-batching e2e test: local 0.5B model not found");
        return;
    };
    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off)
        .expect("load local model");
    let tokenizer = Tokenizer::from_gguf(model.gguf()).expect("tokenizer");
    let cfg = EngineConfig {
        max_seq: 512,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 1,
        prefill_batch: 32,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    };
    let workers =
        create_real_workers(&model, &tokenizer, "qwen2.5-0.5b", &cfg, 2, 512, 64).unwrap();
    let (addr, listener) = bind_loopback("127.0.0.1", 0).unwrap();
    let mut config = ServerConfig::new("qwen2.5-0.5b", 2, 512);
    config.max_tokens_limit = 64;
    config.continuous_batching = true;
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_thread = Arc::clone(&shutdown);
    thread::scope(|scope| {
        scope.spawn(move || {
            serve_workers(listener, config, workers, shutdown_thread).expect("serve");
        });
        let plain = thread::spawn(move || {
            let body = json!({
                "model": "qwen2.5-0.5b",
                "messages": [{"role": "user", "content": "Say hello."}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": false
            });
            post_chat(addr, &body)
        });
        let constrained = thread::spawn(move || {
            let body = json!({
                "model": "qwen2.5-0.5b",
                "messages": [{"role": "user", "content": "Classify the animal: a friendly cat that purrs. Reply with JSON."}],
                "max_tokens": 48,
                "temperature": 0.0,
                "stream": false,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "schema": {
                            "type": "object",
                            "properties": {"kind": {"type": "string", "enum": ["cat", "dog"]}},
                            "required": ["kind"],
                            "additionalProperties": false
                        }
                    }
                }
            });
            post_chat(addr, &body)
        });
        let (s1, b1) = plain.join().unwrap();
        let (s2, b2) = constrained.join().unwrap();
        assert_eq!(s1, 200, "plain request: {b1}");
        assert_eq!(s2, 200, "constrained request: {b2}");
        let text = b1["choices"][0]["message"]["content"].as_str().unwrap();
        eprintln!("batched plain output: {text:?}");
        assert!(!text.is_empty());
        let json_text = b2["choices"][0]["message"]["content"].as_str().unwrap();
        eprintln!("batched constrained output: {json_text:?}");
        let value: Value = serde_json::from_str(json_text.trim())
            .unwrap_or_else(|e| panic!("batched grammar output is not JSON ({e}): {json_text:?}"));
        assert!(
            matches!(value["kind"].as_str(), Some("cat") | Some("dog")),
            "unexpected kind: {value}"
        );
        shutdown.store(true, Ordering::SeqCst);
    });
}
