//! Verifies that the fast single-token decode attention path (direct F16/Q8_0
//! KV reads) matches the batched prefill attention path (dequantized F32 KV
//! scratch) numerically. Skipped when the Qwen2.5-0.5B test model is absent.

use rustllm_core::{
    AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model,
};
use rustllm_kernels::KernelBackend;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0u32;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best as usize] {
            best = i as u32;
        }
    }
    best
}

fn run_case(model: &Model, kv_dtype: KvCacheDtype) {
    let cfg = EngineConfig {
        max_seq: 128,
        kv_dtype,
        backend: KernelBackend::Auto,
        threads: 2,
        prefill_batch: 16,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    };
    let vocab = model.config().n_vocab;
    let prompt: [u32; 5] = [785, 6722, 315, 9625, 374];

    let mut eng_batch = Engine::new(model, cfg.clone()).unwrap();
    let mut eng_mixed = Engine::new(model, cfg).unwrap();
    let mut logits_batch = vec![0.0f32; vocab];
    let mut logits_mixed = vec![0.0f32; vocab];

    // Path A: full prompt in one batched prefill.
    eng_batch.prefill(&prompt, &mut logits_batch).unwrap();

    // Path B: first 4 tokens batched, 5th token through single-token decode
    // (which uses the direct KV-cache attention path).
    eng_mixed.prefill(&prompt[..4], &mut logits_mixed).unwrap();
    eng_mixed.decode(prompt[4], &mut logits_mixed).unwrap();

    let c = cosine(&logits_batch, &logits_mixed);
    let max_abs = logits_batch
        .iter()
        .zip(logits_mixed.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("{kv_dtype:?}: batch vs mixed cosine {c:.7} max_abs {max_abs:.4} top1 {} vs {}", argmax(&logits_batch), argmax(&logits_mixed));
    // Batched GEMM tiles, single-token GEMV and prefill attention accumulate
    // floating-point sums in different orders, which can move individual
    // logits slightly on this outlier-sensitive 0.5B model even though the
    // attention math is identical. Require the same argmax and high cosine.
    assert!(c > 0.999, "{kv_dtype:?}: batch vs mixed prefill/decode cosine {c} (max abs {max_abs})");
    assert!(max_abs < 1.0, "{kv_dtype:?}: logits differ by {max_abs}");
    assert_eq!(argmax(&logits_batch), argmax(&logits_mixed));

    // Continue one more generated token through the direct decode path on both
    // engines; they must stay in agreement.
    let next = argmax(&logits_batch);
    eng_batch.decode(next, &mut logits_batch).unwrap();
    eng_mixed.decode(next, &mut logits_mixed).unwrap();
    let c2 = cosine(&logits_batch, &logits_mixed);
    eprintln!("{kv_dtype:?}: second decode cosine {c2:.7} top1 {} vs {}", argmax(&logits_batch), argmax(&logits_mixed));
    assert!(c2 > 0.999, "{kv_dtype:?}: second decode cosine {c2}");
    assert_eq!(argmax(&logits_batch), argmax(&logits_mixed));
}

#[test]
fn decode_attention_matches_prefill_attention() {
    let path = std::env::var("RUSTLLM_TEST_MODEL").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        )
        .to_string()
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping decode/prefill attention parity test: model not found at {path}");
        return;
    }
    let model = Model::load(&path, AlignmentPolicy::Gguf).expect("load model");
    if model.config().arch != rustllm_core::Architecture::Qwen2 {
        eprintln!("skipping: parity prompt ids are for Qwen2; set RUSTLLM_TEST_MODEL to Qwen2.5-0.5B");
        return;
    }
    run_case(&model, KvCacheDtype::F16);
    run_case(&model, KvCacheDtype::Q8_0);
}
