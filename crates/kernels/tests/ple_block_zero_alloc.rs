#![cfg(feature = "qwen4-ple")]
//! Zero-allocation check for the PLE block forward path (prefill + incremental
//! token + reset) with a pre-existing row source, after state/workspace setup.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features qwen4-ple --test ple_block_zero_alloc

use rustllm_kernels::qwen4_ple::{
    qwen4_ple_forward, PleBlockWeights, PleConfig, PleRowSource, PleState, PleWorkspace,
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

struct Table {
    rows: usize,
    head_dim: usize,
    data: Vec<f32>,
}

impl PleRowSource for Table {
    fn row_count(&self) -> usize {
        self.rows
    }
    fn head_dim(&self) -> usize {
        self.head_dim
    }
    fn read_row(&self, row: u64, dst: &mut [f32]) -> bool {
        if dst.len() != self.head_dim || row as usize >= self.rows {
            return false;
        }
        let off = row as usize * self.head_dim;
        dst.copy_from_slice(&self.data[off..off + self.head_dim]);
        true
    }
}

#[test]
fn ple_prefill_decode_and_reset_do_not_allocate() {
    let cfg = PleConfig {
        hidden_size: 6,
        hc_count: 2,
        ple_embed_dim: 8,
        conv_kernel: 4,
        ngram_size: 3,
        heads_per_ngram: 2,
        eos_token_id: 1,
        rms_eps: 1e-6,
        layer_multipliers: vec![101, 103, 107],
        head_offsets: vec![0, 5, 12, 22],
        head_vocab_sizes: vec![5, 7, 10, 13],
    };
    let h = cfg.hidden_size;
    let hc_dim = cfg.hc_dim();
    let ple_dim = cfg.ple_embed_dim;
    let hd = cfg.head_dim();
    let heads = cfg.ngram_heads();
    let table = Table {
        rows: 35,
        head_dim: hd,
        data: (0..35 * hd).map(|i| ((i as f32) * 0.17).sin() * 0.3).collect(),
    };
    let fill = |len: usize, seed: f32| -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.29 + seed).sin()) * 0.2)
            .collect()
    };
    let key_proj = fill(hc_dim * ple_dim, 0.1);
    let value_proj = fill(h * ple_dim, 0.2);
    let norm_key = fill(hc_dim, 0.3);
    let norm_query = fill(hc_dim, 0.4);
    let norm_conv = fill(hc_dim, 0.5);
    let conv1d = fill(hc_dim * cfg.conv_kernel, 0.6);
    let weights = PleBlockWeights {
        key_proj: (&key_proj[..]).into(),
        value_proj: (&value_proj[..]).into(),
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv1d: (&conv1d[..]).into(),
    };
    let tokens = vec![4u32, 5, 1, 7, 8];
    let hidden = fill(tokens.len() * hc_dim, 0.7);
    let cont_token = [10u32];
    let cont_hidden = fill(hc_dim, 0.8);
    let mut out = vec![0.0f32; tokens.len() * hc_dim];
    let mut out_cont = vec![0.0f32; hc_dim];
    let mut state = PleState::new(&cfg);
    let mut ws = PleWorkspace::new(&cfg, tokens.len());

    // Warmup outside the measured region.
    let stages = qwen4_ple_forward(
        &cfg, &weights, &mut ws, &mut state, &table, &hidden, &tokens, &mut out,
    );
    assert_eq!(stages.ngram_ids.len(), tokens.len() * heads);
    let _ = stages;
    state.reset();

    let before = ALLOCS.load(Ordering::SeqCst);
    let stages = qwen4_ple_forward(
        &cfg, &weights, &mut ws, &mut state, &table, &hidden, &tokens, &mut out,
    );
    let _ = stages;
    state.reset();
    for _ in 0..4 {
        let stages = qwen4_ple_forward(
            &cfg, &weights, &mut ws, &mut state, &table, &cont_hidden, &cont_token, &mut out_cont,
        );
        let _ = stages;
        state.reset();
    }
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "qwen4_ple_forward allocated {} time(s) in measured prefill/decode/reset region",
        after - before
    );
    assert!(out_cont.iter().all(|x| x.is_finite()));
}
