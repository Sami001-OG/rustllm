#![cfg(all(
    feature = "gdn",
    feature = "qwen4-qsa",
    feature = "qwen4-hc",
    feature = "qwen4-ple",
    feature = "qwen4-moe"
))]
//! Exact allocation-size prediction checks for the Qwen4 block kernels.
//! Each `allocation_bytes` method must equal the heap bytes actually requested
//! by the corresponding state/workspace constructor, and equal the reported
//! `state_bytes`/`scratch_bytes` payload size.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release \
//!     --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple,qwen4-moe \
//!     --test qwen4_allocations

use rustllm_kernels::gdn::{GdnBlockShape, GdnBlockState, GdnWorkspace};
use rustllm_kernels::qwen4_hc::{Qwen4HcConfig, Qwen4HcWorkspace};
use rustllm_kernels::qwen4_moe::{Qwen4MoeConfig, Qwen4MoeWorkspace};
use rustllm_kernels::qwen4_ple::{PleShape, PleState, PleWorkspace};
use rustllm_kernels::qwen4_qsa::{QsaBlockConfig, QsaBlockState, QsaBlockWorkspace};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

struct CountingAlloc;
static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        System.dealloc(ptr, layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE_BYTES.fetch_add(new_size as isize - layout.size() as isize, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[inline]
fn live() -> usize {
    LIVE_BYTES.load(Ordering::SeqCst) as usize
}

#[test]
fn qwen4_kernel_allocation_predictions_match_instrumented_allocations() {
    let gdn_shape = GdnBlockShape {
        hidden_size: 12,
        num_k_heads: 2,
        num_v_heads: 4,
        key_dim: 4,
        value_dim: 4,
        conv_kernel: 4,
    };
    let qsa_cfg = QsaBlockConfig {
        hidden_size: 8,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        rotary_dim: 4,
        rope_theta: 1_000_000.0,
        rms_eps: 1e-6,
        indexer_heads: 2,
        indexer_kv_heads: 1,
        indexer_head_dim: 4,
        group_size: 4,
        token_budget: 4,
        max_seq: 13,
    };
    let ple_shape = PleShape {
        hidden_size: 8,
        hc_count: 3,
        ple_embed_dim: 8,
        conv_kernel: 4,
        ngram_size: 3,
        heads_per_ngram: 4,
        eos_token_id: 1,
        rms_eps: 1e-6,
    };
    let hc_cfg = Qwen4HcConfig {
        hidden_size: 8,
        hc_count: 3,
        hc_lowrank: 5,
        rms_eps: 1e-6,
    };
    let moe_cfg = Qwen4MoeConfig {
        hidden_size: 8,
        num_experts: 5,
        top_k: 2,
        moe_intermediate: 6,
        shared_intermediate: 5,
        norm_topk_prob: true,
    };
    let tokens = 5usize;

    {
        let before = live();
        let state = GdnBlockState::new(gdn_shape);
        let after = live();
        assert_eq!(after - before, GdnBlockState::allocation_bytes(gdn_shape));
        assert_eq!(state.state_bytes(), GdnBlockState::allocation_bytes(gdn_shape));
    }
    {
        let before = live();
        let ws = GdnWorkspace::new(gdn_shape, tokens);
        let after = live();
        assert_eq!(after - before, GdnWorkspace::allocation_bytes(gdn_shape, tokens));
        assert_eq!(ws.scratch_bytes(), GdnWorkspace::allocation_bytes(gdn_shape, tokens));
    }
    {
        let before = live();
        let state = QsaBlockState::new(qsa_cfg);
        let after = live();
        assert_eq!(after - before, QsaBlockState::allocation_bytes(qsa_cfg));
        assert_eq!(state.state_bytes(), QsaBlockState::allocation_bytes(qsa_cfg));
    }
    {
        let before = live();
        let ws = QsaBlockWorkspace::new(qsa_cfg, tokens);
        let after = live();
        assert_eq!(after - before, QsaBlockWorkspace::allocation_bytes(qsa_cfg, tokens));
        assert_eq!(ws.scratch_bytes(), QsaBlockWorkspace::allocation_bytes(qsa_cfg, tokens));
    }
    {
        let before = live();
        let state = PleState::new_shape(ple_shape);
        let after = live();
        assert_eq!(after - before, PleState::allocation_bytes_shape(ple_shape));
        assert_eq!(state.state_bytes(), PleState::allocation_bytes_shape(ple_shape));
    }
    {
        let before = live();
        let ws = PleWorkspace::new_shape(ple_shape, tokens);
        let after = live();
        assert_eq!(after - before, PleWorkspace::allocation_bytes_shape(ple_shape, tokens));
        assert_eq!(ws.scratch_bytes(), PleWorkspace::allocation_bytes_shape(ple_shape, tokens));
    }
    {
        let before = live();
        let ws = Qwen4HcWorkspace::new(hc_cfg, tokens);
        let after = live();
        assert_eq!(after - before, Qwen4HcWorkspace::allocation_bytes(hc_cfg, tokens));
        assert_eq!(ws.scratch_bytes(), Qwen4HcWorkspace::allocation_bytes(hc_cfg, tokens));
    }
    {
        let before = live();
        let ws = Qwen4MoeWorkspace::new(moe_cfg, tokens);
        let after = live();
        assert_eq!(after - before, Qwen4MoeWorkspace::allocation_bytes(moe_cfg, tokens));
        assert_eq!(ws.scratch_bytes(), Qwen4MoeWorkspace::allocation_bytes(moe_cfg, tokens));
    }
}
