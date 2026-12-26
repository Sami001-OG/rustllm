//! Verifies the Phase 2 requirement that prefill/decode and sampling perform
//! zero heap allocations once the engine has been constructed and warmed up.
//!
//! The test is skipped automatically when no local model is available; set
//! `RUSTLLM_TEST_MODEL` to point at any supported GGUF (Qwen2.5-0.5B or
//! SmolLM2-135M) to run it.

use rustllm_core::{
    sample_token, sample_token_with_history, Architecture, Engine, EngineConfig, KvCacheDtype, Model,
    Rng, SampleParams, SamplingScratch,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn decode_and_sampling_are_zero_allocation() {
    let path = std::env::var("RUSTLLM_TEST_MODEL").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        )
        .to_string()
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping zero-allocation test: model not found at {path}");
        return;
    }

    let model = Model::load(&path, rustllm_core::AlignmentPolicy::Gguf).expect("load model");
    let prompt: &[u32] = match model.config().arch {
        Architecture::Llama | Architecture::Mixtral => &[504, 3575, 282, 4649, 314],
        Architecture::Olmoe => &[504, 3575, 282, 4649, 314],
        Architecture::Qwen2
        | Architecture::Qwen2Moe
        | Architecture::Qwen3
        | Architecture::Qwen3Moe => &[785, 6722, 315, 9625, 374],
    };
    let cfg = EngineConfig {
        max_seq: 128,
        kv_dtype: KvCacheDtype::F16,
        backend: rustllm_kernels::KernelBackend::Auto,
        threads: 2,
        prefill_batch: 16,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    };
    let mut engine = Engine::new(&model, cfg).expect("create engine");
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    let mut sampling = SamplingScratch::new(vocab);
    let mut rng = Rng::new(42);
    let params = SampleParams::default();
    let params_pen = SampleParams {
        temperature: 0.8,
        top_k: 0,
        top_p: 0.95,
        min_p: 0.05,
        repeat_penalty: 1.1,
        repeat_last_n: 64,
        presence_penalty: 0.1,
        frequency_penalty: 0.05,
        seed: 42,
    };
    let mut history = [0u32; 32];
    history[..prompt.len()].copy_from_slice(prompt);

    // Warmup: touch all code paths, wake worker threads, fault scratch pages
    // (including the penalty working copy and radix histogram).
    engine.prefill(prompt, &mut logits).unwrap();
    let mut tok = sample_token(&logits, &params, &mut sampling, &mut rng);
    for i in 0..4 {
        history[prompt.len() + i] = tok;
        engine.decode(tok, &mut logits).unwrap();
        tok = sample_token_with_history(
            &logits,
            &history[..prompt.len() + i + 1],
            &params_pen,
            &mut sampling,
            &mut rng,
        );
    }

    // Measured region: prefill + 8 decode steps + penalized/min-p sampling.
    let before = ALLOCS.load(Ordering::SeqCst);
    engine.reset();
    engine.prefill(prompt, &mut logits).unwrap();
    history[..prompt.len()].copy_from_slice(prompt);
    let mut tok = sample_token_with_history(
        &logits,
        &history[..prompt.len()],
        &params_pen,
        &mut sampling,
        &mut rng,
    );
    for i in 0..8 {
        history[prompt.len() + i] = tok;
        engine.decode(tok, &mut logits).unwrap();
        tok = sample_token_with_history(
            &logits,
            &history[..prompt.len() + i + 1],
            &params_pen,
            &mut sampling,
            &mut rng,
        );
    }
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "prefill/decode/sampling allocated {} time(s)",
        after - before
    );
    assert!(tok < vocab as u32);
}
