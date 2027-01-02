//! Fused single-token MoE decode parity (Q8_0-family TQ2_0 experts and
//! K-quant Q4_K experts), fused-path activation, cache-slice use, and
//! independent FP32 reference agreement. No external model downloads.

mod common;

use common::{qwen2moe_bytes, qwen2moe_q4k_bytes, reference_logits, Q4K_EXPERT_BYTES};
use rustllm_core::{
    AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model, MoeCacheStats,
};
use rustllm_kernels::KernelBackend;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rustllm_moe_fused_{}_{}_{}.gguf",
        std::process::id(),
        tag,
        n
    ))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    (dot / ((na * nb).sqrt()).max(1e-30)) as f32
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

struct Run {
    prefill: Vec<f32>,
    decode: Vec<f32>,
    steps: u64,
    stats: Option<MoeCacheStats>,
}

fn run(
    model: &Model,
    backend: KernelBackend,
    threads: usize,
    cache_bytes: usize,
    prefill: &[u32],
    decode: u32,
) -> Run {
    let cfg = EngineConfig {
        max_seq: 32,
        kv_dtype: KvCacheDtype::F16,
        backend,
        threads,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: cache_bytes,
    };
    let mut engine = Engine::new(model, cfg).unwrap();
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    engine.prefill(prefill, &mut logits).unwrap();
    let prefill_logits = logits.clone();
    engine.decode(decode, &mut logits).unwrap();
    let decode_logits = logits.clone();
    Run {
        prefill: prefill_logits,
        decode: decode_logits,
        steps: engine.moe_fused_decode_steps(),
        stats: engine.moe_cache_stats(),
    }
}

fn check_model(tag: &str, bytes: Vec<u8>, expert_bytes: usize) {
    let path = tmp_path(tag);
    fs::write(&path, &bytes).unwrap();
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let prompt = [1u32, 2, 3, 4];

    // Auto (fused, 2 threads) vs Scalar (fused, 1 thread): identical math.
    let auto = run(&model, KernelBackend::Auto, 2, 4 * expert_bytes, &prompt, 5);
    let scalar = run(&model, KernelBackend::Scalar, 1, 4 * expert_bytes, &prompt, 5);
    assert!(
        auto.steps > 0,
        "{tag}: fused MoE decode was not used on Auto"
    );
    assert!(
        scalar.steps > 0,
        "{tag}: fused MoE decode was not used on Scalar"
    );
    assert!(
        max_abs(&auto.prefill, &scalar.prefill) < 1e-4,
        "{tag} prefill parity {}",
        max_abs(&auto.prefill, &scalar.prefill)
    );
    assert!(
        max_abs(&auto.decode, &scalar.decode) < 1e-4,
        "{tag} decode parity {}",
        max_abs(&auto.decode, &scalar.decode)
    );
    assert!(cosine(&auto.decode, &scalar.decode) >= 0.9999);
    assert_eq!(argmax(&auto.decode), argmax(&scalar.decode));

    // Fast path uses cache slots when a hot cache is configured.
    let st = auto.stats.unwrap();
    assert!(st.hits > 0 && st.misses > 0, "{tag}: {st:?}");

    // Independent FP32-dequantized reference.
    let ref_p = reference_logits(model.gguf(), &prompt);
    let ref_d = reference_logits(model.gguf(), &[1, 2, 3, 4, 5]);
    assert!(
        cosine(&auto.prefill, &ref_p) >= 0.999,
        "{tag} prefill vs F32 reference cosine {}",
        cosine(&auto.prefill, &ref_p)
    );
    assert!(
        cosine(&auto.decode, &ref_d) >= 0.999,
        "{tag} decode vs F32 reference cosine {}",
        cosine(&auto.decode, &ref_d)
    );
    assert_eq!(argmax(&auto.decode), argmax(&ref_d));

    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn fused_decode_q8_0_family_tq2_0_matches_reference() {
    check_model("tq2_0", qwen2moe_bytes(false), common::EXPERT_BYTES);
}

#[test]
fn fused_decode_k_quant_q4_k_matches_reference() {
    check_model("q4_k", qwen2moe_q4k_bytes(false), Q4K_EXPERT_BYTES);
}

fn check_streaming_prefill(tag: &str, bytes: Vec<u8>) {
    let path = tmp_path(&format!("stream_{tag}"));
    fs::write(&path, &bytes).unwrap();
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
    // Cache capacity 0 (streaming): prefill uses the fused batched expert
    // path; compare against the scalar single-token path and F32 reference.
    let auto = run(&model, KernelBackend::Auto, 2, 0, &prompt, 9);
    let scalar = run(&model, KernelBackend::Scalar, 1, 0, &prompt, 9);
    assert!(
        auto.steps >= 2,
        "{tag}: expected fused prefill + decode passes, got {}",
        auto.steps
    );
    assert!(
        scalar.steps >= 2,
        "{tag}: scalar backend should also take the fused batched path, got {}",
        scalar.steps
    );
    assert!(
        max_abs(&auto.prefill, &scalar.prefill) < 1e-4,
        "{tag} streaming prefill parity {}",
        max_abs(&auto.prefill, &scalar.prefill)
    );
    assert!(max_abs(&auto.decode, &scalar.decode) < 1e-4);
    let ref_p = reference_logits(model.gguf(), &prompt);
    let ref_d = reference_logits(model.gguf(), &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert!(
        cosine(&auto.prefill, &ref_p) >= 0.999,
        "{tag} streaming prefill vs F32 reference cosine {}",
        cosine(&auto.prefill, &ref_p)
    );
    assert!(
        cosine(&auto.decode, &ref_d) >= 0.999,
        "{tag} streaming decode vs F32 reference cosine {}",
        cosine(&auto.decode, &ref_d)
    );
    assert_eq!(argmax(&auto.decode), argmax(&ref_d));
    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn fused_batch_prefill_streaming_matches_reference() {
    check_streaming_prefill("tq2_0", qwen2moe_bytes(false));
    check_streaming_prefill("q4_k", qwen2moe_q4k_bytes(false));
}

#[test]
fn fused_batch_prefill_warm_cache_matches_cold_prefill() {
    let path = tmp_path("warm_cache");
    fs::write(&path, qwen2moe_q4k_bytes(false)).unwrap();
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let prompt = [1u32, 2, 3, 4, 5, 6];
    let cfg = EngineConfig {
        max_seq: 32,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 2,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 4 * Q4K_EXPERT_BYTES,
    };
    let mut engine = Engine::new(&model, cfg).unwrap();
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    engine.prefill(&prompt, &mut logits).unwrap();
    let cold = logits.clone();
    let cold_steps = engine.moe_fused_decode_steps();
    let cold_stats = engine.moe_cache_stats().unwrap();
    assert!(cold_stats.hits == 0 && cold_stats.misses > 0, "{cold_stats:?}");

    // Same prompt again with a warm, all-hit cache: the fused batched path
    // runs and produces the same prefill logits.
    engine.reset();
    logits.fill(0.0);
    engine.prefill(&prompt, &mut logits).unwrap();
    let warm = logits.clone();
    let warm_stats = engine.moe_cache_stats().unwrap();
    assert!(
        engine.moe_fused_decode_steps() > cold_steps,
        "warm-cache prefill must use the fused batched path"
    );
    assert!(
        warm_stats.hits > cold_stats.hits && warm_stats.evictions == 0,
        "warm prefill should hit resident experts without evictions: {warm_stats:?}"
    );
    assert!(
        max_abs(&warm, &cold) < 1e-4,
        "warm-cache fused prefill vs cold prefill {}",
        max_abs(&warm, &cold)
    );
    assert_eq!(argmax(&warm), argmax(&cold));
    drop(engine);
    drop(model);
    let _ = fs::remove_file(&path);
}
