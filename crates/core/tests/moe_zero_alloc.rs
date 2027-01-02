//! Zero heap allocations during MoE prefill/decode/sampling after engine
//! construction, in both hot-expert-cached and pure mmap-streaming modes.
//! Uses a synthetic Qwen2-MoE GGUF fixture (no external model downloads).

mod common;

use rustllm_core::{
    sample_token, AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model, Rng, SampleParams,
    SamplingScratch,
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

fn run_mode(model: &Model, cache_bytes: usize, threads: usize) {
    let cfg = EngineConfig {
        max_seq: 64,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: cache_bytes,
    };
    let mut engine = Engine::new(model, cfg).unwrap();
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    let mut sampling = SamplingScratch::new(vocab);
    let mut rng = Rng::new(42);
    let params = SampleParams::default();
    let prompt = [1u32, 2, 3, 4];

    // Warmup: construct scratch pages, thread pool, cache slots and code paths.
    engine.prefill(&prompt, &mut logits).unwrap();
    let mut tok = sample_token(&logits, &params, &mut sampling, &mut rng);
    for _ in 0..4 {
        engine.decode(tok, &mut logits).unwrap();
        tok = sample_token(&logits, &params, &mut sampling, &mut rng);
    }

    // Measured region: prefill, 8 decode steps and greedy sampling.
    let before = ALLOCS.load(Ordering::SeqCst);
    engine.reset();
    engine.prefill(&prompt, &mut logits).unwrap();
    let mut tok = sample_token(&logits, &params, &mut sampling, &mut rng);
    for _ in 0..8 {
        engine.decode(tok, &mut logits).unwrap();
        tok = sample_token(&logits, &params, &mut sampling, &mut rng);
    }
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "MoE prefill/decode/sampling (cache_bytes={cache_bytes}, threads={threads}) allocated {} time(s)",
        after - before
    );
    assert!(tok < vocab as u32);
    if cache_bytes > 0 {
        let st = engine.moe_cache_stats().unwrap();
        assert!(st.hits > 0 && st.misses > 0, "{st:?}");
        assert!(st.prefetches > 0, "{st:?}");
    } else {
        let st = engine.moe_cache_stats().unwrap();
        assert_eq!(st.capacity, 0);
        assert_eq!(st.hits, 0);
        assert!(st.misses > 0);
        assert!(st.prefetches > 0);
    }
}

#[test]
fn moe_prefill_decode_and_sampling_are_zero_allocation() {
    for (tag, bytes, expert_bytes) in [
        ("tq2_0", common::qwen2moe_bytes(true), common::EXPERT_BYTES),
        (
            "q4_k",
            common::qwen2moe_q4k_bytes(true),
            common::Q4K_EXPERT_BYTES,
        ),
    ] {
        let path = std::env::temp_dir().join(format!(
            "rustllm_moe_zero_{}_{}.gguf",
            std::process::id(),
            tag
        ));
        fs::write(&path, &bytes).unwrap();
        let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
        for threads in [1usize, 2] {
            run_mode(&model, 2 * expert_bytes, threads);
            run_mode(&model, 0, threads);
        }
        drop(model);
        let _ = fs::remove_file(&path);
    }
}
