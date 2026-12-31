//! I01 allocation harness: complete tiny Qwen4 forward across prefill chunks,
//! incremental decode, resetting and greedy sampling must perform zero heap
//! allocations after model/state/scratch/workspace construction and warmup.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_model_alloc

#![cfg(feature = "qwen4")]

mod common;

use common::qwen4_model::{flatten_u32, load_json, FixtureModel};
use rustllm_core::{
    sample_token, Qwen4RuntimeState, Rng, SampleParams, SamplingScratch,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/model.json");
    let fx = load_json(&path);
    let owned = FixtureModel::from_value(&fx);
    let tokens = flatten_u32(&fx["inputs"]["tokens_full"]);
    let prefix_len = fx["inputs"]["prefix_length"].as_u64().unwrap() as usize;

    owned.with_model(|model, cfg| {
        let total = tokens.len();
        let vocab = cfg.n_vocab;
        let mut runtime = Qwen4RuntimeState::new(cfg, cfg.n_ctx_train, total).unwrap();
        let mut logits = vec![0.0f32; total * vocab];
        let mut sampling = SamplingScratch::new(vocab);
        let mut rng = Rng::new(42);
        let params = SampleParams::default();

        // Warmup all kernel paths and fault workspace pages outside measurement.
        runtime.reset();
        model
            .forward_chunk(&mut runtime, &tokens, &mut logits, None)
            .unwrap();
        let _ = sample_token(&logits[(total - 1) * vocab..], &params, &mut sampling, &mut rng);
        runtime.reset();

        let before = ALLOC_CALLS.load(Ordering::SeqCst);
        // Single-chunk full prompt + sampling.
        model
            .forward_chunk(&mut runtime, &tokens, &mut logits, None)
            .unwrap();
        let _ = sample_token(&logits[(total - 1) * vocab..], &params, &mut sampling, &mut rng);
        // Reset + split prefill + single-token incremental continuation.
        runtime.reset();
        let mut pos = 0usize;
        for &n in &[2usize, prefix_len - 2, 1, total - prefix_len - 1] {
            let end = pos + n;
            model
                .forward_chunk(
                    &mut runtime,
                    &tokens[pos..end],
                    &mut logits[pos * vocab..end * vocab],
                    None,
                )
                .unwrap();
            if end == total {
                let _ = sample_token(&logits[pos * vocab..end * vocab], &params, &mut sampling, &mut rng);
            }
            pos = end;
        }
        runtime.reset();
        runtime.sequence.validate_invariants().unwrap();
        let after = ALLOC_CALLS.load(Ordering::SeqCst);
        assert_eq!(
            after - before,
            0,
            "complete tiny Qwen4 forward/sample/reset allocated {} time(s)",
            after - before
        );
        assert_eq!(runtime.position(), 0);
    });
    println!("Qwen4 tiny complete model prefill/split/incremental/reset/sample: zero allocations after warmup");
}
