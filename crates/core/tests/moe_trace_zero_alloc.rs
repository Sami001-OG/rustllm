//! M02 zero-allocation check: warmed MoE prefill/decode/verify with the
//! preallocated expert-reuse trace enabled must perform zero heap allocations.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features moe-trace --test moe_trace_zero_alloc

#![cfg(feature = "moe-trace")]

mod common;

use common::{qwen2moe_bytes, EXPERT_BYTES};
use rustllm_core::{AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model};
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
    let bytes = qwen2moe_bytes(true);
    let path = std::env::temp_dir().join(format!(
        "rustllm_moe_trace_zero_{}.gguf",
        std::process::id()
    ));
    fs::write(&path, &bytes).unwrap();
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let vocab = model.config().n_vocab;
    let cfg = EngineConfig {
        max_seq: 64,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 2 * EXPERT_BYTES,
    };
    let mut engine = Engine::new(&model, cfg).unwrap();
    let mut logits = vec![0.0f32; vocab];
    let mut verify = vec![0.0f32; 2 * vocab];

    // Warmup outside measured region.
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();
    engine.verify_tokens(&[6, 7], &mut verify).unwrap();
    engine.clear_moe_trace();

    let before = ALLOCS.load(Ordering::SeqCst);
    engine.reset();
    engine.clear_moe_trace();
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();
    engine.verify_tokens(&[6, 7], &mut verify).unwrap();
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "MoE trace prefill/decode/verify allocated {} time(s)",
        after - before
    );
    let trace = engine.moe_trace().unwrap();
    assert!(trace.recorded_len() > 0);
    assert_eq!(trace.dropped_events(), 0);
    assert_eq!(trace.total_events(), trace.recorded_len() as u64);

    drop(engine);
    drop(model);
    let _ = fs::remove_file(&path);
    println!("MoE expert trace prefill/decode/verify: zero allocations after warmup");
}
