//! Mixed-quant Qwen4 binding zero-allocation harness: after binding, model
//! validation, runtime/scratch construction and warmup, full/split/incremental
//! forward + greedy sampling + reset must perform zero heap allocations.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_quant_model_alloc

#![cfg(feature = "qwen4")]

mod common;

use common::qwen4_quant::{write_quant_fixture, FIXTURE_PREFIX, FIXTURE_TOKENS};
use rustllm_core::{
    sample_token, AlignmentPolicy, Qwen4Config, Qwen4RuntimeState, Qwen4SplitWeights, Rng,
    SampleParams, SamplingScratch, SplitGguf,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

struct CountingAlloc;
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static COUNTER: AtomicU64 = AtomicU64::new(0);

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
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustllm_qwen4_quant_alloc_{}_{}",
        std::process::id(),
        n
    ));
    fs::create_dir_all(&dir).unwrap();
    let path_tag = "alloc";
    let (p0, p1) = write_quant_fixture(&dir, path_tag);
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    let bound = Qwen4SplitWeights::from_split(&cfg, &split).unwrap();

    let tokens = FIXTURE_TOKENS;
    let total = tokens.len();
    let vocab = cfg.n_vocab;

    bound
        .with_model(&cfg, |model| {
            assert_eq!(model.config().n_layers, 2);
            let mut runtime = Qwen4RuntimeState::new(&cfg, 16, total).unwrap();
            let mut logits = vec![0.0f32; total * vocab];
            let mut sampling = SamplingScratch::new(vocab);
            let mut rng = Rng::new(42);
            let params = SampleParams::default();

            // Warmup all quantized matvec paths, PLE row reads and workspaces.
            runtime.reset();
            model
                .forward_chunk(&mut runtime, tokens, &mut logits, None)
                .unwrap();
            let _ = sample_token(
                &logits[(total - 1) * vocab..],
                &params,
                &mut sampling,
                &mut rng,
            );
            runtime.reset();

            let before = ALLOC_CALLS.load(Ordering::SeqCst);
            // Full single-chunk forward + sampling.
            model
                .forward_chunk(&mut runtime, tokens, &mut logits, None)
                .unwrap();
            let _ = sample_token(
                &logits[(total - 1) * vocab..],
                &params,
                &mut sampling,
                &mut rng,
            );
            // Reset + split prefill [2,2] + incremental [1,1] + sampling.
            runtime.reset();
            let mut pos = 0usize;
            for &n in &[2usize, 2, 1, 1] {
                let end = pos + n;
                model
                    .forward_chunk(
                        &mut runtime,
                        &tokens[pos..end],
                        &mut logits[pos * vocab..end * vocab],
                        None,
                    )
                    .unwrap();
                pos = end;
            }
            let _ = sample_token(
                &logits[(total - 1) * vocab..],
                &params,
                &mut sampling,
                &mut rng,
            );
            // Prefix then reset/re-prefix, invariants.
            runtime.reset();
            model
                .forward_chunk(
                    &mut runtime,
                    &tokens[..FIXTURE_PREFIX],
                    &mut logits[..FIXTURE_PREFIX * vocab],
                    None,
                )
                .unwrap();
            runtime.reset();
            model
                .forward_chunk(
                    &mut runtime,
                    &tokens[..FIXTURE_PREFIX],
                    &mut logits[..FIXTURE_PREFIX * vocab],
                    None,
                )
                .unwrap();
            runtime.reset();
            runtime.sequence.validate_invariants().unwrap();
            let after = ALLOC_CALLS.load(Ordering::SeqCst);
            assert_eq!(
                after - before,
                0,
                "mixed-quant Qwen4 forward/sample/reset allocated {} time(s)",
                after - before
            );
            assert_eq!(runtime.position(), 0);
        })
        .unwrap();

    // Warmup 6 + measured full 6 + split 6 + prefix 4 + reset-prefix 4 = 26.
    let processed_tokens = (total * 3 + 2 * FIXTURE_PREFIX) as u64;
    for layer in 0..cfg.n_layers {
        assert_eq!(
            bound.total_expert_calls(layer),
            processed_tokens * cfg.expert_used_count as u64
        );
    }
    assert_eq!(
        bound.table().rows_read(),
        processed_tokens * ((cfg.ngram_size - 1) * cfg.heads_per_ngram) as u64
    );
    let _ = fs::remove_dir_all(&dir);
    println!(
        "Qwen4 mixed-quant split-GGUF binding forward/split/reset/sample: zero allocations after warmup"
    );
}
