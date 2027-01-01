#![cfg(feature = "qwen4-hc")]
//! Zero-allocation check for Qwen4 hyper-connection prepare, join and final
//! mixer after workspace construction.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features qwen4-hc --test qwen4_hc_zero_alloc

use rustllm_kernels::qwen4_hc::{
    qwen4_hc_final_mix, qwen4_hc_join, qwen4_hc_prepare, Qwen4HcConfig, Qwen4HcWeights,
    Qwen4HcWorkspace,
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
fn qwen4_hc_prepare_join_and_final_mixer_do_not_allocate() {
    let cfg = Qwen4HcConfig {
        hidden_size: 6,
        hc_count: 4,
        hc_lowrank: 5,
        rms_eps: 1e-6,
    };
    let hidden = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_dim = cfg.hc_dim();
    let lr = cfg.hc_lowrank;
    let fill = |len: usize, seed: f32| -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.31 + seed).sin()) * 0.2)
            .collect()
    };
    let hc_norm = fill(hc_dim, 0.1);
    let down = fill(lr * hc_dim, 0.2);
    let up = fill(hc_dim * lr, 0.3);
    let inject = fill(hc * hc_dim, 0.4);
    let combine = Qwen4HcWeights {
        hc_norm: &hc_norm,
        down: (&down[..]).into(),
        up: (&up[..]).into(),
        block_inject: Some((&inject[..]).into()),
    };
    let mixer = Qwen4HcWeights {
        hc_norm: &hc_norm,
        down: (&down[..]).into(),
        up: (&up[..]).into(),
        block_inject: None,
    };
    let tokens = 3usize;
    let hyper = fill(tokens * hc_dim, 0.5);
    let block = fill(tokens * hidden, 0.6);
    let mut mixed = vec![0.0f32; tokens * hidden];
    let mut inj = vec![0.0f32; tokens * hc];
    let mut normed = vec![0.0f32; tokens * hc_dim];
    let mut joined = vec![0.0f32; tokens * hc_dim];
    let mut final_out = vec![0.0f32; tokens * hidden];
    let mut ws = Qwen4HcWorkspace::new(cfg, tokens);

    // Warmup outside the measured region.
    qwen4_hc_prepare(cfg, &combine, &mut ws, &hyper, &mut mixed, Some(&mut inj), Some(&mut normed));
    qwen4_hc_join(cfg, &hyper, &block, &inj, &mut joined);
    qwen4_hc_final_mix(cfg, &mixer, &mut ws, &joined, &mut final_out);

    let before = ALLOCS.load(Ordering::SeqCst);
    qwen4_hc_prepare(cfg, &combine, &mut ws, &hyper, &mut mixed, Some(&mut inj), Some(&mut normed));
    qwen4_hc_join(cfg, &hyper, &block, &inj, &mut joined);
    qwen4_hc_final_mix(cfg, &mixer, &mut ws, &joined, &mut final_out);
    qwen4_hc_prepare(cfg, &combine, &mut ws, &hyper, &mut mixed, Some(&mut inj), None);
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "hyper-connection prepare/join/final mixer allocated {} time(s)",
        after - before
    );
    assert!(final_out.iter().all(|x| x.is_finite()));
}
