#![cfg(feature = "gdn")]
//! Zero-allocation check for the production Gated DeltaNet block forward path
//! (prefill + incremental decode + reset), after state/workspace construction.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features gdn --test gdn_block_zero_alloc

use rustllm_kernels::gdn::{
    gdn_block_forward, GdnBlockShape, GdnBlockState, GdnBlockWeights, GdnWorkspace,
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
fn gdn_block_prefill_decode_and_reset_do_not_allocate() {
    let shape = GdnBlockShape {
        hidden_size: 12,
        num_k_heads: 2,
        num_v_heads: 4,
        key_dim: 4,
        value_dim: 4,
        conv_kernel: 4,
    };
    let h = shape.hidden_size;
    let conv_dim = shape.conv_dim();
    let vtotal = shape.value_total();
    let vh = shape.num_v_heads;
    let kd = shape.key_dim;
    let vd = shape.value_dim;
    let fill = |len: usize, seed: f32| -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.2)
            .collect()
    };
    let in_proj_qkv = fill(conv_dim * h, 0.1);
    let in_proj_z = fill(vtotal * h, 0.2);
    let in_proj_b = fill(vh * h, 0.3);
    let in_proj_a = fill(vh * h, 0.4);
    let conv1d = fill(conv_dim * shape.conv_kernel, 0.5);
    let dt_bias = fill(vh, 0.6);
    let a_log = fill(vh, 0.7);
    let norm_weight = vec![1.0f32; vd];
    let out_proj = fill(h * vtotal, 0.8);
    let weights = GdnBlockWeights {
        in_proj_qkv: (&in_proj_qkv[..]).into(),
        in_proj_z: (&in_proj_z[..]).into(),
        in_proj_b: (&in_proj_b[..]).into(),
        in_proj_a: (&in_proj_a[..]).into(),
        conv1d: &conv1d,
        dt_bias: &dt_bias,
        a_log: &a_log,
        norm_weight: &norm_weight,
        out_proj: (&out_proj[..]).into(),
    };
    let prefix = fill(4 * h, 0.9);
    let token = fill(h, 1.0);
    let mut out_prefix = vec![0.0f32; 4 * h];
    let mut out_token = vec![0.0f32; h];
    let mut state = GdnBlockState::new(shape);
    let mut ws = GdnWorkspace::new(shape, 4);

    // Warmup outside the measured region.
    let stages = gdn_block_forward(&mut state, &mut ws, &weights, &prefix, &mut out_prefix);
    assert_eq!(stages.output.len(), 4 * h);
    let _ = stages;

    // Measured region: prefill, reset, 8 incremental decode steps.
    let before = ALLOCS.load(Ordering::SeqCst);
    let stages = gdn_block_forward(&mut state, &mut ws, &weights, &prefix, &mut out_prefix);
    let _ = stages;
    state.reset();
    for _ in 0..8 {
        let stages = gdn_block_forward(&mut state, &mut ws, &weights, &token, &mut out_token);
        assert_eq!(stages.query.len(), vh * kd);
        let _ = stages;
        state.reset();
    }
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "gdn_block_forward allocated {} time(s) in measured prefill/decode/reset region",
        after - before
    );
    assert!(out_token.iter().all(|x| x.is_finite()));
}
