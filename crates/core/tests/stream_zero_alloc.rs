//! Steady-state RepackMode::Stream CPU prefill/decode/verify must perform zero
//! heap allocations (per-layer page discarding uses only precomputed ranges).

mod common;

use rustllm_core::{
    AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model, RepackMode,
};
use rustllm_kernels::KernelBackend;
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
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

fn main() {
    stream_prefill_decode_verify_are_zero_allocation();
    adaptive_dense_stream_is_zero_allocation();
    adaptive_moe_stream_is_zero_allocation();
    println!("stream prefill/decode/verify: zero allocations");
}

fn stream_prefill_decode_verify_are_zero_allocation() {
    if !cfg!(any(target_os = "linux", target_os = "android")) {
        eprintln!("skipping stream zero-allocation test: requires Linux/Android");
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "rustllm_stream_zero_{}.gguf",
        std::process::id()
    ));
    let bytes = common::qwen2moe_bytes(true);
    fs::write(&path, &bytes).unwrap();
    let model =
        Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream).unwrap();
    let cfg = EngineConfig {
        max_seq: 64,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 2,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 8 * common::EXPERT_BYTES,
    };
    let mut engine = Engine::new(&model, cfg).unwrap();
    assert_eq!(engine.moe_cache_bytes(), 0);
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    let mut verify = vec![0.0f32; 3 * vocab];
    let prompt = [1u32, 2, 3, 4];

    // Warm up code paths, scratch pages, and mapped weight pages.
    engine.prefill(&prompt, &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();
    engine.verify_tokens(&[6u32, 7, 8], &mut verify).unwrap();

    let before = ALLOCS.load(Ordering::SeqCst);
    engine.reset();
    engine.prefill(&prompt, &mut logits).unwrap();
    for tok in [5u32, 6, 7, 8] {
        engine.decode(tok, &mut logits).unwrap();
    }
    engine
        .verify_tokens(&[9u32, 10, 11], &mut verify)
        .unwrap();
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "Stream prefill/decode/verify allocated {} time(s)",
        after - before
    );

    drop(engine);
    drop(model);
    let _ = fs::remove_file(&path);
}

fn adaptive_dense_stream_is_zero_allocation() {
    if !cfg!(any(target_os = "linux", target_os = "android")) {
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "rustllm_stream_zero_dense_{}.gguf",
        std::process::id()
    ));
    let bytes = common::dense_model_bytes(0x1234, 64, 128, 2, 2, 32, false);
    fs::write(&path, &bytes).unwrap();
    let model =
        Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream).unwrap();
    let cfg = EngineConfig {
        max_seq: 64,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    };
    let mut engine = Engine::new(&model, cfg).unwrap();
    // Zero retention marks every dense layer cold, exercising fadvise on every
    // completed layer; warming up isolates one-time setup from measured calls.
    engine.configure_stream_file_cache_budget(0).unwrap();
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    let mut verify = vec![0.0f32; 2 * vocab];
    let prompt = [1u32, 2, 3, 4];
    engine.prefill(&prompt, &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();

    let before = ALLOCS.load(Ordering::SeqCst);
    engine.reset();
    engine.prefill(&prompt, &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();
    engine
        .verify_tokens(&[6u32, 7], &mut verify)
        .unwrap();
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "adaptive stream file-cache path allocated {} time(s)",
        after - before
    );

    drop(engine);
    drop(model);
    let _ = fs::remove_file(&path);
}

fn adaptive_moe_stream_is_zero_allocation() {
    if !cfg!(any(target_os = "linux", target_os = "android")) {
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "rustllm_stream_zero_moe_{}.gguf",
        std::process::id()
    ));
    let bytes = common::qwen2moe_bytes(true);
    fs::write(&path, &bytes).unwrap();
    let model =
        Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream).unwrap();
    let cfg = EngineConfig {
        max_seq: 64,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 8 * common::EXPERT_BYTES,
    };
    let mut engine = Engine::new(&model, cfg).unwrap();
    assert_eq!(engine.moe_cache_bytes(), 0);
    // Zero retention marks the MoE layer cold, exercising range-targeted
    // fadvise over routed-expert tensors on every completed prefill/decode.
    engine.configure_stream_file_cache_budget(0).unwrap();
    assert_eq!(engine.moe_cache_bytes(), 0);
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    let mut verify = vec![0.0f32; 2 * vocab];
    let prompt = [1u32, 2, 3, 4];
    engine.prefill(&prompt, &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();

    let before = ALLOCS.load(Ordering::SeqCst);
    engine.reset();
    engine.prefill(&prompt, &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();
    engine
        .verify_tokens(&[6u32, 7], &mut verify)
        .unwrap();
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "adaptive MoE stream file-cache path allocated {} time(s)",
        after - before
    );

    drop(engine);
    drop(model);
    let _ = fs::remove_file(&path);
}
