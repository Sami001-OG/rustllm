//! M03 zero-allocation check for the experimental expert-level Stream page
//! policy across prefill/decode/verify/reset after warmup.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features moe-page-policy --test moe_page_policy_zero_alloc

#![cfg(feature = "moe-page-policy")]

mod common;

use common::qwen2moe_bytes;
use rustllm_core::{AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model, RepackMode};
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
    if !cfg!(any(target_os = "linux", target_os = "android")) {
        println!("skipping MoE page policy zero-allocation test: requires Linux/Android");
        return;
    }
    let bytes = qwen2moe_bytes(true);
    let path = std::env::temp_dir().join(format!(
        "rustllm_moe_policy_zero_{}.gguf",
        std::process::id()
    ));
    fs::write(&path, &bytes).unwrap();
    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream).unwrap();
    let plan = model.moe_page_plan().unwrap();
    let budget = plan.meta(0, 0).unwrap().owned_bytes;
    let vocab = model.config().n_vocab;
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
    engine.configure_moe_expert_page_policy(true, budget).unwrap();
    let mut logits = vec![0.0f32; vocab];
    let mut verify = vec![0.0f32; 2 * vocab];

    // Warmup pages/code paths outside measurement.
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();
    engine.verify_tokens(&[6, 7], &mut verify).unwrap();

    let before = ALLOCS.load(Ordering::SeqCst);
    engine.reset();
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();
    engine.verify_tokens(&[6, 7], &mut verify).unwrap();
    engine.reset();
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "MoE expert page policy warm prefill/decode/verify/reset allocated {} time(s)",
        after - before
    );
    let stats = engine.moe_expert_page_policy_stats().unwrap();
    assert_eq!(stats.accesses, 0, "reset clears policy counters");
    assert!(stats.enabled);

    drop(engine);
    drop(model);
    let _ = fs::remove_file(&path);
    println!("MoE expert page policy prefill/decode/verify/reset: zero allocations after warmup");
}
