//! Q11 exact allocation-size prediction + zero-allocation runtime state test.
//! Uses a process-wide allocator counter in a harness-free test so libtest
//! allocations cannot interfere. Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_alloc

#![cfg(feature = "qwen4")]

mod common;

use common::qwen4::{tiny_config, TinyModel};
use rustllm_core::{Qwen4HybridState, Qwen4RuntimeState, Qwen4Scratch};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

struct CountingAlloc;
static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        System.dealloc(ptr, layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.fetch_add(new_size as isize - layout.size() as isize, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[inline]
fn live() -> usize {
    let v = LIVE_BYTES.load(Ordering::SeqCst);
    assert!(v >= 0, "allocator live byte counter underflow");
    v as usize
}

fn exact_allocation_predictions() {
    let cfg = tiny_config();

    // Per-layer hybrid state.
    let before = live();
    let state = Qwen4HybridState::new(&cfg, 16).unwrap();
    let after = live();
    let predicted_state = Qwen4HybridState::allocation_bytes(&cfg, 16).unwrap();
    assert_eq!(after - before, predicted_state, "hybrid state allocation bytes");
    assert_eq!(state.heap_bytes(), predicted_state);
    assert_eq!(
        state.payload_bytes_actual(),
        Qwen4HybridState::payload_bytes(&cfg, 16).unwrap()
    );
    drop(state);
    assert_eq!(live(), before);

    // Shared workspaces + residual stream buffers.
    let before = live();
    let scratch = Qwen4Scratch::new(&cfg, 16, 8).unwrap();
    let after = live();
    let predicted_scratch = Qwen4Scratch::allocation_bytes(&cfg, 16, 8).unwrap();
    assert_eq!(after - before, predicted_scratch, "Qwen4 scratch allocation bytes");
    assert_eq!(scratch.scratch_bytes(), predicted_scratch);
    assert_eq!(
        scratch.scratch_bytes(),
        Qwen4Scratch::workspace_bytes(&cfg, 16, 8).unwrap()
            + Qwen4Scratch::residual_stream_bytes(&cfg, 8).unwrap()
    );
    drop(scratch);
    assert_eq!(live(), before);

    // Combined runtime bundle (state + scratch, inline owner structs).
    let before = live();
    let runtime = Qwen4RuntimeState::new(&cfg, 16, 8).unwrap();
    let after = live();
    let predicted_runtime = Qwen4RuntimeState::allocation_bytes(&cfg, 16, 8).unwrap();
    assert_eq!(after - before, predicted_runtime, "runtime bundle allocation bytes");
    assert_eq!(runtime.heap_bytes(), predicted_runtime);
    assert_eq!(predicted_runtime, predicted_state + predicted_scratch);
    drop(runtime);
    assert_eq!(live(), before);
}

fn runtime_zero_alloc() {
    let model = TinyModel::new();
    let cfg = tiny_config();
    let h = cfg.n_embd;
    let hc_dim = cfg.hc_dim;
    let max_seq = 16usize;
    let batch = 8usize;
    let mut wa = vec![0.0f32; batch * h];
    let mut wb = vec![0.0f32; batch * h];
    let mut wh = vec![0.0f32; batch * hc_dim];
    let mut out = vec![0.0f32; max_seq * h];
    let mut runtime = Qwen4RuntimeState::new(&cfg, max_seq, batch).unwrap();
    // Warm up code paths and workspace pages before measuring.
    runtime.reset();
    model.run_chunk(&mut runtime, &[4, 5, 1, 7, 8, 3, 9], &mut wa, &mut wb, &mut wh, &mut out);
    runtime.reset();
    runtime.sequence.validate_invariants().unwrap();

    let before = ALLOC_CALLS.load(Ordering::SeqCst);
    runtime.reset();
    model.run_chunk(&mut runtime, &[4, 5, 1, 7, 8, 3, 9], &mut wa, &mut wb, &mut wh, &mut out);
    runtime.reset();
    for (a, b) in [(0usize, 3usize), (3, 4), (4, 6), (6, 7)] {
        model.run_chunk(
            &mut runtime,
            &[4u32, 5, 1, 7, 8, 3, 9][a..b],
            &mut wa,
            &mut wb,
            &mut wh,
            &mut out,
        );
    }
    runtime.reset();
    runtime.sequence.validate_invariants().unwrap();
    let after = ALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "Qwen4 hybrid runtime state/workspaces allocated {} time(s)",
        after - before
    );
    assert_eq!(runtime.position(), 0);
}

fn main() {
    exact_allocation_predictions();
    runtime_zero_alloc();
    println!("Qwen4 state/scratch allocation predictions exact; runtime prefill/reset zero-allocation");
}
