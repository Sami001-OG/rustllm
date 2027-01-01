#![cfg(feature = "qwen4-qsa")]
//! Zero-allocation check for the production QSA block forward path
//! (prefill + incremental tokens + resets), after state/workspace construction.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features qwen4-qsa --test qsa_block_zero_alloc

use rustllm_kernels::qwen4_qsa::{
    qsa_block_forward, QsaBlockConfig, QsaBlockState, QsaBlockWeights, QsaBlockWorkspace,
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
fn qsa_block_prefill_decode_and_reset_do_not_allocate() {
    let cfg = QsaBlockConfig {
        hidden_size: 8,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        rotary_dim: 2,
        rope_theta: 1_000_000.0,
        rms_eps: 1e-6,
        indexer_heads: 2,
        indexer_kv_heads: 1,
        indexer_head_dim: 4,
        group_size: 4,
        token_budget: 4,
        max_seq: 8,
    };
    let h = cfg.hidden_size;
    let d = cfg.head_dim;
    let idxd = cfg.indexer_head_dim;
    let fill = |len: usize, seed: f32| -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.41 + seed).sin()) * 0.2)
            .collect()
    };
    let q_proj = fill(2 * cfg.num_heads * d * h, 0.1);
    let k_proj = fill(cfg.num_kv_heads * d * h, 0.2);
    let v_proj = fill(cfg.num_kv_heads * d * h, 0.3);
    let o_proj = fill(h * cfg.num_heads * d, 0.4);
    let q_norm = fill(d, 0.5);
    let k_norm = fill(d, 0.6);
    let indexer_qk_proj = fill((cfg.indexer_heads + 1) * idxd * h, 0.7);
    let q_rows = cfg.indexer_heads * idxd * h;
    let indexer_q_proj = indexer_qk_proj[..q_rows].to_vec();
    let indexer_k_proj = indexer_qk_proj[q_rows..].to_vec();
    let indexer_q_norm = fill(idxd, 0.8);
    let indexer_k_norm = fill(idxd, 0.9);
    let weights = QsaBlockWeights {
        q_proj: (&q_proj[..]).into(),
        k_proj: (&k_proj[..]).into(),
        v_proj: (&v_proj[..]).into(),
        o_proj: (&o_proj[..]).into(),
        q_norm: &q_norm,
        k_norm: &k_norm,
        indexer_q_proj: (&indexer_q_proj[..]).into(),
        indexer_k_proj: (&indexer_k_proj[..]).into(),
        indexer_q_norm: &indexer_q_norm,
        indexer_k_norm: &indexer_k_norm,
    };
    let prefix = fill(5 * h, 1.0);
    let token = fill(h, 1.1);
    let mut out_prefix = vec![0.0f32; 5 * h];
    let mut out_token = vec![0.0f32; h];
    let mut state = QsaBlockState::new(cfg);
    let mut ws = QsaBlockWorkspace::new(cfg, 5);

    // Warmup outside the measured region.
    let stages = qsa_block_forward(&mut state, &mut ws, &weights, &prefix, &mut out_prefix);
    assert_eq!(stages.selected_indices.len(), 5 * cfg.selection_width());
    let _ = stages;
    state.reset();

    let before = ALLOCS.load(Ordering::SeqCst);
    let stages = qsa_block_forward(&mut state, &mut ws, &weights, &prefix, &mut out_prefix);
    let _ = stages;
    state.reset();
    for _ in 0..4 {
        let stages = qsa_block_forward(&mut state, &mut ws, &weights, &token, &mut out_token);
        let _ = stages;
        state.reset();
    }
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "qsa_block_forward allocated {} time(s) in measured prefill/decode/reset region",
        after - before
    );
    assert!(out_token.iter().all(|x| x.is_finite()));
}
