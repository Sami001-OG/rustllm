//! Synthetic MoE GGUF parity, routing, hot-expert cache, mmap prefetch and
//! metadata tests (Qwen2-MoE shared-expert branch and Qwen3-MoE QK-norm +
//! top-k renormalization). No external model downloads.

mod common;

use common::{
    build_gguf, olmoe_bytes, qwen2moe_bytes, qwen3moe_bytes, reference_logits, EXPERT_BYTES,
    KV_DIM, Q_DIM,
};
use rustllm_core::{
    AlignmentPolicy, Architecture, Engine, EngineConfig, GgufFile, KvCacheDtype, Model,
    ModelConfig, MoeGating, TensorType,
};
use rustllm_kernels::KernelBackend;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rustllm_moe_{}_{}_{}.gguf",
        std::process::id(),
        tag,
        n
    ))
}

fn write_model(bytes: &[u8], tag: &str) -> PathBuf {
    let p = tmp_path(tag);
    fs::write(&p, bytes).unwrap();
    p
}

fn engine_cfg(backend: KernelBackend, cache_bytes: usize) -> EngineConfig {
    EngineConfig {
        max_seq: 32,
        kv_dtype: KvCacheDtype::F16,
        backend,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: cache_bytes,
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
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

fn run_engine(
    model: &Model,
    backend: KernelBackend,
    cache_bytes: usize,
    prefill: &[u32],
    decode: Option<u32>,
) -> (Vec<f32>, Option<Vec<f32>>, Option<rustllm_core::MoeCacheStats>, usize) {
    let mut engine = Engine::new(model, engine_cfg(backend, cache_bytes)).unwrap();
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    engine.prefill(prefill, &mut logits).unwrap();
    let prefill_logits = logits.clone();
    let decode_logits = if let Some(tok) = decode {
        engine.decode(tok, &mut logits).unwrap();
        Some(logits.clone())
    } else {
        None
    };
    let stats = engine.moe_cache_stats();
    let cache_bytes_used = engine.moe_cache_bytes();
    (prefill_logits, decode_logits, stats, cache_bytes_used)
}

#[test]
fn qwen2moe_shared_expert_parity_and_hot_cache() {
    let bytes = qwen2moe_bytes(false);
    let path = write_model(&bytes, "q2moe_parity");
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let cfg = model.config();
    assert_eq!(cfg.arch, Architecture::Qwen2Moe);
    assert_eq!(cfg.n_expert, 4);
    assert_eq!(cfg.n_expert_used, 2);
    assert_eq!(cfg.n_expert_shared, 1);
    assert_eq!(cfg.n_ff_exp, 256);
    assert_eq!(cfg.n_ff_shexp, 256);
    assert!(!cfg.moe_norm_topk, "Qwen2MoE top-k weights are not renormalized");
    assert_eq!(cfg.moe_gating, MoeGating::Softmax);
    assert_eq!(cfg.moe_weights_scale, 1.0);
    assert!(model.weights().unwrap().layers[0].ffn_is_moe());

    let prompt = [1u32, 2, 3, 4];
    let (auto_p, auto_d, stats, used) =
        run_engine(&model, KernelBackend::Auto, 8 * EXPERT_BYTES, &prompt, Some(5));
    let (scalar_p, scalar_d, _, _) =
        run_engine(&model, KernelBackend::Scalar, 8 * EXPERT_BYTES, &prompt, Some(5));

    // Identical-format backend parity: Auto (NEON) vs Scalar.
    assert!(max_abs(&auto_p, &scalar_p) < 1e-4, "prefill max_abs {}", max_abs(&auto_p, &scalar_p));
    assert!(cosine(&auto_p, &scalar_p) >= 0.9999);
    assert_eq!(argmax(&auto_p), argmax(&scalar_p));
    let ad = auto_d.as_ref().unwrap();
    let sd = scalar_d.as_ref().unwrap();
    assert!(max_abs(ad, sd) < 1e-4, "decode max_abs {}", max_abs(ad, sd));
    assert!(cosine(ad, sd) >= 0.9999);
    assert_eq!(argmax(ad), argmax(sd));

    // Independent FP32-dequantized reference for prefill and decode.
    let ref_p = reference_logits(model.gguf(), &prompt);
    let ref_d = reference_logits(model.gguf(), &[1, 2, 3, 4, 5]);
    assert!(
        cosine(&auto_p, &ref_p) >= 0.999,
        "qwen2moe prefill vs F32 reference cosine {}",
        cosine(&auto_p, &ref_p)
    );
    assert!(
        cosine(ad, &ref_d) >= 0.999,
        "qwen2moe decode vs F32 reference cosine {}",
        cosine(ad, &ref_d)
    );
    assert_eq!(argmax(ad), argmax(&ref_d));

    // Cache had 8 expert slots available; all selected experts stay resident.
    let st = stats.unwrap();
    assert_eq!(st.capacity, 4, "capacity is capped at 4 experts/layer");
    assert_eq!(used, 4 * EXPERT_BYTES);
    assert!(st.misses >= 2, "{st:?}");
    assert!(st.hits >= 1, "expected hot-cache hits on repeat decodes: {st:?}");
    assert!(st.prefetches >= 1, "{st:?}");

    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn qwen3moe_qk_norm_and_topk_renorm_parity() {
    let bytes = qwen3moe_bytes(false);
    let path = write_model(&bytes, "q3moe_parity");
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let cfg = model.config();
    assert_eq!(cfg.arch, Architecture::Qwen3Moe);
    assert_eq!(cfg.n_expert, 4);
    assert_eq!(cfg.n_expert_used, 2);
    assert_eq!(cfg.n_expert_shared, 0);
    assert!(cfg.moe_norm_topk, "Qwen3MoE renormalizes selected top-k weights");
    assert!(model.weights().unwrap().layers[0].q_norm.is_some());
    assert!(model.weights().unwrap().layers[0].k_norm.is_some());

    let prompt = [2u32, 7, 11, 3];
    let (auto_p, auto_d, _, _) =
        run_engine(&model, KernelBackend::Auto, 8 * EXPERT_BYTES, &prompt, Some(9));
    let (scalar_p, scalar_d, _, _) =
        run_engine(&model, KernelBackend::Scalar, 8 * EXPERT_BYTES, &prompt, Some(9));
    assert!(max_abs(&auto_p, &scalar_p) < 1e-4);
    assert!(cosine(&auto_p, &scalar_p) >= 0.9999);
    assert_eq!(argmax(&auto_p), argmax(&scalar_p));
    let ad = auto_d.as_ref().unwrap();
    let sd = scalar_d.as_ref().unwrap();
    assert!(max_abs(ad, sd) < 1e-4);
    assert!(cosine(ad, sd) >= 0.9999);
    assert_eq!(argmax(ad), argmax(sd));

    let ref_p = reference_logits(model.gguf(), &prompt);
    let ref_d = reference_logits(model.gguf(), &[2, 7, 11, 3, 9]);
    assert!(
        cosine(&auto_p, &ref_p) >= 0.999,
        "qwen3moe prefill vs F32 reference cosine {}",
        cosine(&auto_p, &ref_p)
    );
    assert!(
        cosine(ad, &ref_d) >= 0.999,
        "qwen3moe decode vs F32 reference cosine {}",
        cosine(ad, &ref_d)
    );
    assert_eq!(argmax(ad), argmax(&ref_d));

    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn deterministic_routing_exercises_cache_capacity_eviction_and_streaming() {
    // Zero router weights => equal logits => deterministic top-k selects experts
    // 0 and 1 (lowest ids) for every token before any cache interaction.
    let bytes = qwen2moe_bytes(true);
    let path = write_model(&bytes, "cache_modes");
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let prompt = [1u32, 2, 3, 4];

    // Grouped prefill accesses each unique expert once per chunk: the chunk
    // selects experts 0 and 1 for all four tokens, computing one batched matmul
    // per expert and filling both free cache slots eagerly.
    let mut eng = Engine::new(&model, engine_cfg(KernelBackend::Auto, 2 * EXPERT_BYTES)).unwrap();
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    eng.prefill(&prompt, &mut logits).unwrap();
    let st = eng.moe_cache_stats().unwrap();
    assert_eq!(st.capacity, 2);
    assert_eq!(st.misses, 2, "{st:?}");
    assert_eq!(st.hits, 0, "{st:?}");
    assert_eq!(st.evictions, 0, "{st:?}");
    assert_eq!(st.prefetches, 2, "{st:?}");
    assert_eq!(eng.moe_cache_bytes(), 2 * EXPERT_BYTES);
    // Decode selects both resident experts -> two hits, no new prefetch.
    eng.decode(5, &mut logits).unwrap();
    let st = eng.moe_cache_stats().unwrap();
    assert_eq!((st.misses, st.hits, st.prefetches), (2, 2, 2), "{st:?}");

    // Capacity 1: the chunk's two unique experts alternate; the second expert
    // is held by the second-touch admission filter (not copied on first miss).
    let mut eng = Engine::new(&model, engine_cfg(KernelBackend::Auto, EXPERT_BYTES)).unwrap();
    eng.prefill(&prompt, &mut logits).unwrap();
    let st = eng.moe_cache_stats().unwrap();
    assert_eq!(st.capacity, 1, "{st:?}");
    assert_eq!(st.misses, 2, "{st:?}");
    assert_eq!(st.hits, 0, "{st:?}");
    assert_eq!(st.evictions, 0, "{st:?}");
    assert_eq!(st.prefetches, 2, "{st:?}");
    eng.decode(5, &mut logits).unwrap();
    let st = eng.moe_cache_stats().unwrap();
    // Expert 0 hits; expert 1 misses (second touch -> admitted, evicts 0).
    assert_eq!((st.misses, st.hits, st.evictions, st.prefetches), (3, 1, 1, 3), "{st:?}");

    // Capacity 0: pure mmap streaming, misses/prefetches counted per unique
    // expert per chunk (2 prefill + 2 for the single-token decode chunk).
    let mut eng = Engine::new(&model, engine_cfg(KernelBackend::Auto, 0)).unwrap();
    eng.prefill(&prompt, &mut logits).unwrap();
    let st = eng.moe_cache_stats().unwrap();
    assert_eq!(st.capacity, 0, "{st:?}");
    assert_eq!((st.misses, st.hits, st.evictions), (2, 0, 0), "{st:?}");
    assert_eq!(st.prefetches, 2, "{st:?}");
    assert_eq!(eng.moe_cache_bytes(), 0);
    assert!(logits.iter().all(|v| v.is_finite()));
    eng.decode(5, &mut logits).unwrap();
    let st = eng.moe_cache_stats().unwrap();
    assert_eq!((st.misses, st.hits, st.prefetches), (4, 0, 4), "{st:?}");

    drop(eng);
    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn moe_config_metadata_arrays_and_defaults() {
    let dims = 16usize;
    let tensors = vec![(
        "token_embd.weight".to_string(),
        vec![dims as u64, 8u64],
        TensorType::F32,
        vec![0u8; dims * 8 * 4],
    )];
    let base_meta = |arch: &str| -> Vec<(String, u32, Vec<u8>)> {
        vec![
            ("general.architecture".into(), 8, {
                let mut b = Vec::new();
                common::put_str(&mut b, arch);
                b
            }),
            (format!("{arch}.block_count"), 4, 1u32.to_le_bytes().to_vec()),
            (
                format!("{arch}.embedding_length"),
                4,
                (dims as u32).to_le_bytes().to_vec(),
            ),
            (
                format!("{arch}.feed_forward_length"),
                4,
                32u32.to_le_bytes().to_vec(),
            ),
            (
                format!("{arch}.attention.head_count"),
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                format!("{arch}.attention.head_count_kv"),
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                format!("{arch}.expert_count"),
                4,
                8u32.to_le_bytes().to_vec(),
            ),
        ]
    };
    // Array-valued expert_used_count / expert_feed_forward_length accepted when
    // uniform; expert_weights_norm defaults to true for llama-style Mixtral.
    let mut meta = base_meta("llama");
    let mut arr = Vec::new();
    arr.extend_from_slice(&4u32.to_le_bytes()); // array element type Uint32
    arr.extend_from_slice(&2u64.to_le_bytes()); // length 2
    arr.extend_from_slice(&2u32.to_le_bytes());
    arr.extend_from_slice(&2u32.to_le_bytes());
    meta.push(("llama.expert_used_count".into(), 9, arr));
    meta.push(("llama.expert_feed_forward_length".into(), 5, 64i32.to_le_bytes().to_vec()));
    let bytes = build_gguf(&meta, &tensors);
    let path = tmp_path("meta_moe");
    fs::write(&path, &bytes).unwrap();
    let gguf = GgufFile::open(&path, AlignmentPolicy::Gguf).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, Architecture::Llama);
    assert_eq!(cfg.n_expert, 8);
    assert_eq!(cfg.n_expert_used, 2);
    assert_eq!(cfg.n_ff_exp, 64);
    assert!(cfg.moe_norm_topk);
    assert_eq!(cfg.moe_weights_scale, 1.0);
    assert_eq!(cfg.moe_gating, MoeGating::Softmax);

    // Explicit metadata overrides: norm off, scale 2.5, string gating func.
    let mut meta2 = base_meta("qwen2moe");
    meta2.push(("qwen2moe.expert_used_count".into(), 4, 2u32.to_le_bytes().to_vec()));
    meta2.push(("qwen2moe.expert_weights_norm".into(), 7, vec![1u8]));
    meta2.push(("qwen2moe.expert_weights_scale".into(), 6, 2.5f32.to_le_bytes().to_vec()));
    let mut gs = Vec::new();
    common::put_str(&mut gs, "sigmoid");
    meta2.push(("qwen2moe.expert_gating_func".into(), 8, gs));
    let bytes2 = build_gguf(&meta2, &tensors);
    let path2 = tmp_path("meta_moe2");
    fs::write(&path2, &bytes2).unwrap();
    let gguf2 = GgufFile::open(&path2, AlignmentPolicy::Gguf).unwrap();
    let cfg2 = ModelConfig::from_gguf(&gguf2).unwrap();
    assert!(cfg2.moe_norm_topk);
    assert_eq!(cfg2.moe_weights_scale, 2.5);
    assert_eq!(cfg2.moe_gating, MoeGating::Sigmoid);

    // Group-limited routing metadata is parsed and validated.
    let mut meta_g = base_meta("llama");
    meta_g.push(("llama.expert_used_count".into(), 4, 2u32.to_le_bytes().to_vec()));
    meta_g.push(("llama.expert_group_count".into(), 4, 2u32.to_le_bytes().to_vec()));
    meta_g.push(("llama.expert_group_used_count".into(), 4, 1u32.to_le_bytes().to_vec()));
    let bytes_g = build_gguf(&meta_g, &tensors);
    let path_g = tmp_path("meta_moe_group");
    fs::write(&path_g, &bytes_g).unwrap();
    let gguf_g = GgufFile::open(&path_g, AlignmentPolicy::Gguf).unwrap();
    let cfg_g = ModelConfig::from_gguf(&gguf_g).unwrap();
    assert_eq!(cfg_g.n_expert_groups, 2);
    assert_eq!(cfg_g.n_group_used, 1);
    let _ = fs::remove_file(&path_g);

    // Varying per-layer arrays are rejected explicitly.
    let mut meta3 = base_meta("llama");
    let mut arr_var = Vec::new();
    arr_var.extend_from_slice(&4u32.to_le_bytes());
    arr_var.extend_from_slice(&2u64.to_le_bytes());
    arr_var.extend_from_slice(&1u32.to_le_bytes());
    arr_var.extend_from_slice(&2u32.to_le_bytes());
    meta3.push(("llama.expert_used_count".into(), 9, arr_var));
    let bytes3 = build_gguf(&meta3, &tensors);
    let path3 = tmp_path("meta_moe3");
    fs::write(&path3, &bytes3).unwrap();
    let gguf3 = GgufFile::open(&path3, AlignmentPolicy::Gguf).unwrap();
    assert!(ModelConfig::from_gguf(&gguf3).is_err());

    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(&path2);
    let _ = fs::remove_file(&path3);
}

#[test]
fn olmoe_full_projection_qk_norm_parity() {
    let bytes = olmoe_bytes(false);
    let path = write_model(&bytes, "olmoe_parity");
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let cfg = model.config();
    assert_eq!(cfg.arch, Architecture::Olmoe);
    assert_eq!(cfg.n_expert, 4);
    assert_eq!(cfg.n_expert_used, 2);
    assert_eq!(cfg.n_expert_shared, 0);
    assert_eq!(cfg.n_ff_exp, 256, "OLMoE expert width falls back to feed_forward_length");
    assert!(!cfg.moe_norm_topk);
    let w = model.weights().unwrap();
    assert_eq!(w.layers[0].q_norm.unwrap().len(), Q_DIM);
    assert_eq!(w.layers[0].k_norm.unwrap().len(), KV_DIM);

    let prompt = [3u32, 6, 1, 9];
    let (auto_p, auto_d, _, _) =
        run_engine(&model, KernelBackend::Auto, 8 * EXPERT_BYTES, &prompt, Some(2));
    let (scalar_p, scalar_d, _, _) =
        run_engine(&model, KernelBackend::Scalar, 8 * EXPERT_BYTES, &prompt, Some(2));
    assert!(max_abs(&auto_p, &scalar_p) < 1e-4);
    assert!(cosine(&auto_p, &scalar_p) >= 0.9999);
    assert_eq!(argmax(&auto_p), argmax(&scalar_p));
    let ad = auto_d.as_ref().unwrap();
    let sd = scalar_d.as_ref().unwrap();
    assert!(max_abs(ad, sd) < 1e-4);
    assert!(cosine(ad, sd) >= 0.9999);
    assert_eq!(argmax(ad), argmax(sd));

    let ref_p = reference_logits(model.gguf(), &prompt);
    let ref_d = reference_logits(model.gguf(), &[3, 6, 1, 9, 2]);
    assert!(
        cosine(&auto_p, &ref_p) >= 0.999,
        "olmoe prefill vs F32 reference cosine {}",
        cosine(&auto_p, &ref_p)
    );
    assert!(
        cosine(ad, &ref_d) >= 0.999,
        "olmoe decode vs F32 reference cosine {}",
        cosine(ad, &ref_d)
    );
    assert_eq!(argmax(ad), argmax(&ref_d));

    drop(w);
    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn parallel_decode_experts_matches_sequential_threads() {
    for kv in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
        let bytes = qwen2moe_bytes(false);
        let path = write_model(&bytes, "parallel_decode");
        let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, rustllm_core::RepackMode::Off).unwrap();
        let mut cfg1 = engine_cfg(KernelBackend::Auto, 8 * EXPERT_BYTES);
        cfg1.threads = 1;
        cfg1.kv_dtype = kv;
        let mut cfg2 = cfg1.clone();
        cfg2.threads = 2;
        let mut e1 = Engine::new(&model, cfg1).unwrap();
        let mut e2 = Engine::new(&model, cfg2).unwrap();
        let vocab = model.config().n_vocab;
        let mut l1 = vec![0.0f32; vocab];
        let mut l2 = vec![0.0f32; vocab];
        e1.prefill(&[1, 2, 3, 4], &mut l1).unwrap();
        e2.prefill(&[1, 2, 3, 4], &mut l2).unwrap();
        assert!(max_abs(&l1, &l2) < 1e-4);
        for tok in [5u32, 6, 7] {
            e1.decode(tok, &mut l1).unwrap();
            e2.decode(tok, &mut l2).unwrap();
            assert!(max_abs(&l1, &l2) < 1e-4, "parallel decode mismatch kv={kv:?} tok={tok}");
            assert!(cosine(&l1, &l2) >= 0.9999);
        }
        let s1 = e1.moe_cache_stats().unwrap();
        let s2 = e2.moe_cache_stats().unwrap();
        assert_eq!(s1.capacity, s2.capacity);
        drop(e1);
        drop(e2);
        drop(model);
        let _ = fs::remove_file(&path);
    }
}
