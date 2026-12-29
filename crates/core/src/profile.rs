//! Temporary diagnostic stage profiling for the CPU forward pass.
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

pub const PRE: usize = 0;
pub const DEC: usize = 1;
pub const STAGE_COUNT: usize = 17;

pub const S_EMBED: usize = 0;
pub const S_ATTN_NORM: usize = 1;
pub const S_QKV: usize = 2;
pub const S_QK_NORM: usize = 3;
pub const S_ROPE: usize = 4;
pub const S_KV_COPY: usize = 5;
pub const S_ATTN_KV: usize = 6;
pub const S_ATTN_CORE: usize = 7;
pub const S_ATTN_OUT: usize = 8;
pub const S_RESIDUAL: usize = 9;
pub const S_FFN_NORM: usize = 10;
pub const S_FFN_UP: usize = 11;
pub const S_SWIGLU: usize = 12;
pub const S_FFN_DOWN: usize = 13;
pub const S_OUT_NORM: usize = 14;
pub const S_HEAD: usize = 15;
pub const S_TOTAL: usize = 16;

static NANOS: [AtomicU64; 2 * STAGE_COUNT] = [const { AtomicU64::new(0) }; 2 * STAGE_COUNT];
static TOKENS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static CHUNKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[inline]
pub fn phase(prefill: bool) -> usize {
    if prefill { PRE } else { DEC }
}

#[inline]
pub fn add(stage: usize, prefill: bool, dt: Duration) {
    NANOS[phase(prefill) * STAGE_COUNT + stage]
        .fetch_add(dt.as_nanos() as u64, Ordering::Relaxed);
}

#[inline]
pub fn add_tokens(prefill: bool, tokens: usize) {
    let p = phase(prefill);
    TOKENS[p].fetch_add(tokens as u64, Ordering::Relaxed);
    CHUNKS[p].fetch_add(1, Ordering::Relaxed);
}

pub fn dump() {
    const NAMES: [&str; STAGE_COUNT] = [
        "embedding",
        "attn_norm",
        "qkv_proj",
        "qk_norm",
        "rope",
        "kv_copy",
        "attn_kv_dequant",
        "attn_core",
        "attn_out_proj",
        "residual_add",
        "ffn_norm",
        "ffn_gate_up",
        "swiglu",
        "ffn_down",
        "output_norm",
        "lm_head",
        "total_forward",
    ];
    for p in [PRE, DEC] {
        let tokens = TOKENS[p].load(Ordering::Relaxed);
        let chunks = CHUNKS[p].load(Ordering::Relaxed);
        let total_ns = NANOS[p * STAGE_COUNT + S_TOTAL].load(Ordering::Relaxed);
        if total_ns == 0 {
            continue;
        }
        let total_ms = total_ns as f64 / 1e6;
        let tok = tokens.max(1) as f64;
        eprintln!(
            "=== STAGE_PROFILE phase={} tokens={} chunks={} total_ms={:.3} ms_per_token={:.4}",
            if p == PRE { "prefill" } else { "decode" },
            tokens,
            chunks,
            total_ms,
            total_ms / tok
        );
        let mut accounted = 0.0f64;
        for (s, name) in NAMES.iter().enumerate().take(STAGE_COUNT - 1) {
            let ns = NANOS[p * STAGE_COUNT + s].load(Ordering::Relaxed) as f64;
            accounted += ns;
            eprintln!(
                "STAGE {:<16} ms={:>10.3} pct={:>6.2}% ms_per_token={:>8.4}",
                name,
                ns / 1e6,
                100.0 * ns / total_ns as f64,
                ns / 1e6 / tok
            );
        }
        let other = (total_ns as f64 - accounted).max(0.0);
        eprintln!(
            "STAGE {:<16} ms={:>10.3} pct={:>6.2}% ms_per_token={:>8.4}",
            "other",
            other / 1e6,
            100.0 * other / total_ns as f64,
            other / 1e6 / tok
        );
    }
}
