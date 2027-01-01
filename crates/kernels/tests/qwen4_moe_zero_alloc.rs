#![cfg(feature = "qwen4-moe")]
//! Zero-allocation check for the Qwen4 MoE block with a pre-existing FP32
//! expert source, after workspace construction.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features qwen4-moe --test qwen4_moe_zero_alloc

use rustllm_kernels::qwen4_moe::{
    qwen4_moe_forward, DenseExpertWeights, Qwen4MoeConfig, Qwen4MoeWeights, Qwen4MoeWorkspace,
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
fn qwen4_moe_forward_does_not_allocate() {
    let cfg = Qwen4MoeConfig {
        hidden_size: 8,
        num_experts: 6,
        top_k: 2,
        moe_intermediate: 6,
        shared_intermediate: 5,
        norm_topk_prob: true,
    };
    let h = cfg.hidden_size;
    let e = cfg.num_experts;
    let inter = cfg.moe_intermediate;
    let sinter = cfg.shared_intermediate;
    let fill = |len: usize, seed: f32| -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.27 + seed).sin()) * 0.2)
            .collect()
    };
    let router = fill(e * h, 0.1);
    let shared_gate = fill(sinter * h, 0.2);
    let shared_up = fill(sinter * h, 0.3);
    let shared_down = fill(h * sinter, 0.4);
    let shared_gate_inp = fill(h, 0.5);
    let expert_gate = fill(e * inter * h, 0.6);
    let expert_up = fill(e * inter * h, 0.7);
    let expert_down = fill(e * h * inter, 0.8);
    let weights = Qwen4MoeWeights {
        router: (&router[..]).into(),
        shared_gate: (&shared_gate[..]).into(),
        shared_up: (&shared_up[..]).into(),
        shared_down: (&shared_down[..]).into(),
        shared_gate_inp: &shared_gate_inp,
    };
    let experts = DenseExpertWeights {
        gate: &expert_gate,
        up: &expert_up,
        down: &expert_down,
    };
    let tokens = 4usize;
    let hidden = fill(tokens * h, 0.9);
    let mut out = vec![0.0f32; tokens * h];
    let mut ws = Qwen4MoeWorkspace::new(cfg, tokens);

    // Warmup outside the measured region.
    let stages = qwen4_moe_forward(cfg, &weights, &experts, &mut ws, &hidden, &mut out);
    assert_eq!(stages.output.len(), tokens * h);
    let _ = stages;

    let before = ALLOCS.load(Ordering::SeqCst);
    for _ in 0..4 {
        let stages = qwen4_moe_forward(cfg, &weights, &experts, &mut ws, &hidden, &mut out);
        assert_eq!(stages.selected_experts.len(), tokens * cfg.top_k);
        let _ = stages;
    }
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "qwen4_moe_forward allocated {} time(s)",
        after - before
    );
    assert!(out.iter().all(|x| x.is_finite()));
}
