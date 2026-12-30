//! Focused RepackMode::Stream tests: zero-copy/no-sidecar loading, per-layer
//! page-discard parity with RepackMode::Off across prefill/decode/verify,
//! sidecar avoidance, MoE cache disabling, and multi-layer data integrity.

mod common;

use common::{build_gguf, put_str, qwen2moe_bytes};
use rustllm_core::{
    default_pack_path, write_pack_file, AlignmentPolicy, CoreError, Engine, EngineConfig,
    KvCacheDtype, Model, RepackMode, TensorType,
};
use rustllm_kernels::KernelBackend;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rustllm_stream_{}_{}_{}.gguf",
        std::process::id(),
        tag,
        n
    ))
}

fn stream_platform_supported() -> bool {
    cfg!(any(target_os = "linux", target_os = "android"))
}

fn f32_tensor(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn norm_bytes(n: usize) -> Vec<u8> {
    f32_tensor(&vec![1.0f32; n])
}

/// Build a tiny 2-layer dense F32 Llama model with deterministic weights.
/// Matrix tensors are comfortably larger than one OS page so per-layer
/// interior pages are actually discardable.
fn dense_two_layer_bytes(seed: u64) -> Vec<u8> {
    let n_embd = 64usize;
    let n_ffn = 128usize;
    let n_head = 2usize;
    let n_head_kv = 1usize;
    let header_dim = n_embd / n_head; // 32
    let kv_dim = n_head_kv * header_dim; // 32
    let vocab = 32usize;
    let mut state = seed;
    let mut mat = |rows: usize, cols: usize| {
        common::make_f32(rows * cols, 0.35, &mut state)
    };
    let mut tensors: Vec<(String, Vec<u64>, TensorType, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_embd.weight".into(),
        vec![n_embd as u64, vocab as u64],
        TensorType::F32,
        mat(vocab, n_embd),
    ));
    for layer in 0..2usize {
        let p = |suffix: &str| format!("blk.{layer}.{suffix}");
        tensors.push((
            p("attn_norm.weight"),
            vec![n_embd as u64],
            TensorType::F32,
            norm_bytes(n_embd),
        ));
        tensors.push((
            p("attn_q.weight"),
            vec![n_embd as u64, n_embd as u64],
            TensorType::F32,
            mat(n_embd, n_embd),
        ));
        tensors.push((
            p("attn_k.weight"),
            vec![n_embd as u64, kv_dim as u64],
            TensorType::F32,
            mat(kv_dim, n_embd),
        ));
        tensors.push((
            p("attn_v.weight"),
            vec![n_embd as u64, kv_dim as u64],
            TensorType::F32,
            mat(kv_dim, n_embd),
        ));
        tensors.push((
            p("attn_output.weight"),
            vec![n_embd as u64, n_embd as u64],
            TensorType::F32,
            mat(n_embd, n_embd),
        ));
        tensors.push((
            p("ffn_norm.weight"),
            vec![n_embd as u64],
            TensorType::F32,
            norm_bytes(n_embd),
        ));
        tensors.push((
            p("ffn_gate.weight"),
            vec![n_embd as u64, n_ffn as u64],
            TensorType::F32,
            mat(n_ffn, n_embd),
        ));
        tensors.push((
            p("ffn_up.weight"),
            vec![n_embd as u64, n_ffn as u64],
            TensorType::F32,
            mat(n_ffn, n_embd),
        ));
        tensors.push((
            p("ffn_down.weight"),
            vec![n_ffn as u64, n_embd as u64],
            TensorType::F32,
            mat(n_embd, n_ffn),
        ));
    }
    tensors.push((
        "output_norm.weight".into(),
        vec![n_embd as u64],
        TensorType::F32,
        norm_bytes(n_embd),
    ));
    tensors.push((
        "output.weight".into(),
        vec![n_embd as u64, vocab as u64],
        TensorType::F32,
        mat(vocab, n_embd),
    ));
    let mut arch = Vec::new();
    put_str(&mut arch, "llama");
    let meta: Vec<(String, u32, Vec<u8>)> = vec![
        ("general.architecture".into(), 8, arch),
        ("llama.block_count".into(), 4, 2u32.to_le_bytes().to_vec()),
        (
            "llama.embedding_length".into(),
            4,
            (n_embd as u32).to_le_bytes().to_vec(),
        ),
        (
            "llama.feed_forward_length".into(),
            4,
            (n_ffn as u32).to_le_bytes().to_vec(),
        ),
        ("llama.attention.head_count".into(), 4, (n_head as u32).to_le_bytes().to_vec()),
        (
            "llama.attention.head_count_kv".into(),
            4,
            (n_head_kv as u32).to_le_bytes().to_vec(),
        ),
        (
            "llama.rope.dimension_count".into(),
            4,
            (header_dim as u32).to_le_bytes().to_vec(),
        ),
        (
            "llama.rope.freq_base".into(),
            6,
            10_000.0f32.to_le_bytes().to_vec(),
        ),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            6,
            1e-5f32.to_le_bytes().to_vec(),
        ),
        ("llama.context_length".into(), 4, 64u32.to_le_bytes().to_vec()),
        ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
    ];
    build_gguf(&meta, &tensors)
}

fn engine_cfg(cache_bytes: usize) -> EngineConfig {
    EngineConfig {
        max_seq: 64,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 2,
        prefill_batch: 4,
        rope_layout_override: None,
        moe_cache_bytes: cache_bytes,
    }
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

fn run_sequence(
    path: &Path,
    mode: RepackMode,
    stream_cache_budget: Option<u64>,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let model = Model::load_with_repack(path, AlignmentPolicy::Gguf, mode).unwrap();
    assert_eq!(model.repacked_bytes(), 0);
    assert!(!model.using_pack_sidecar());
    let mut engine = Engine::new(&model, engine_cfg(0)).unwrap();
    if let Some(budget) = stream_cache_budget {
        engine.configure_stream_file_cache_budget(budget).unwrap();
    }
    let vocab = model.config().n_vocab;
    let prompt = [1u32, 2, 3, 4, 5, 6];
    let mut logits = vec![0.0f32; vocab];
    let mut out = Vec::new();
    // Two reset/prefill/decode cycles force every layer's pages to refault
    // after MADV_DONTNEED and must remain numerically identical.
    for _ in 0..2 {
        engine.reset();
        engine.prefill(&prompt, &mut logits).unwrap();
        out.push(logits.clone());
        for tok in [7u32, 8, 9] {
            engine.decode(tok, &mut logits).unwrap();
            out.push(logits.clone());
        }
    }
    // Speculative verification path also releases completed layers.
    let mut verify = vec![0.0f32; 3 * vocab];
    engine
        .verify_tokens(&[10u32, 11, 12], &mut verify)
        .unwrap();
    let verify_last = verify[2 * vocab..3 * vocab].to_vec();
    (out, verify_last)
}

#[test]
fn stream_two_layer_parity_and_refault_integrity() {
    if !stream_platform_supported() {
        eprintln!("skipping stream test: requires Linux/Android MADV_DONTNEED");
        return;
    }
    let path = tmp_path("dense2");
    fs::write(&path, dense_two_layer_bytes(0x51a7_1234)).unwrap();

    let (off_logits, off_verify) = run_sequence(&path, RepackMode::Off, None);
    let (stream_logits, stream_verify) = run_sequence(&path, RepackMode::Stream, None);
    // Explicit budget forces one dense layer hot and the other cold, exercising
    // range-targeted posix_fadvise after MADV_DONTNEED without changing logits.
    let (cached_logits, cached_verify) =
        run_sequence(&path, RepackMode::Stream, Some(160 * 1024));
    for candidate in [&stream_logits, &cached_logits] {
        assert_eq!(off_logits.len(), candidate.len());
        for (i, (a, b)) in off_logits.iter().zip(candidate.iter()).enumerate() {
            assert!(
                max_abs(a, b) < 1e-5,
                "stream vs off logits mismatch at step {i}: {}",
                max_abs(a, b)
            );
            assert_eq!(argmax(a), argmax(b), "argmax mismatch at step {i}");
        }
    }
    assert!(max_abs(&off_verify, &stream_verify) < 1e-5);
    assert_eq!(argmax(&off_verify), argmax(&stream_verify));
    assert!(max_abs(&off_verify, &cached_verify) < 1e-5);
    assert_eq!(argmax(&off_verify), argmax(&cached_verify));

    let _ = fs::remove_file(&path);
}

#[test]
fn stream_rejected_on_unsupported_platform() {
    if stream_platform_supported() {
        return;
    }
    let path = tmp_path("unsupported");
    fs::write(&path, dense_two_layer_bytes(0x51a7_1234)).unwrap();
    let err = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream)
        .err()
        .expect("Stream must be rejected on unsupported platforms");
    assert!(
        matches!(&err, CoreError::Unsupported(msg) if msg.contains("RepackMode::Stream")),
        "unexpected error: {err}"
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn stream_cache_budget_requires_stream_model() {
    if !stream_platform_supported() {
        return;
    }
    let path = tmp_path("cache_requires_stream");
    fs::write(&path, dense_two_layer_bytes(0x51a7_1234)).unwrap();
    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    let mut engine = Engine::new(&model, engine_cfg(0)).unwrap();
    let err = engine
        .configure_stream_file_cache_budget(0)
        .expect_err("adaptive file cache requires Stream mode");
    assert!(
        matches!(&err, CoreError::Unsupported(msg) if msg.contains("RepackMode::Stream")),
        "unexpected error: {err}"
    );
    drop(engine);
    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn stream_moe_disables_hot_cache_and_never_opens_sidecar() {
    if !stream_platform_supported() {
        eprintln!("skipping stream test: requires Linux/Android MADV_DONTNEED");
        return;
    }
    let path = tmp_path("moe_sidecar");
    let bytes = qwen2moe_bytes(false);
    fs::write(&path, &bytes).unwrap();
    let pack = default_pack_path(&path);
    let stats = write_pack_file(&path, &pack).unwrap();
    assert!(stats.tensors > 0 && stats.packed_bytes > 0);
    assert!(pack.is_file());

    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream).unwrap();
    assert!(!model.using_pack_sidecar(), "Stream must ignore a valid sidecar");
    assert_eq!(model.repacked_bytes(), 0);

    let cfg = engine_cfg(8 * common::EXPERT_BYTES);
    let vocab = model.config().n_vocab;
    let prompt = [1u32, 2, 3, 4];

    // Compare against plain zero-copy Off (also with zero cache). Both a
    // zero-retention budget (every MoE layer cold -> fadvise on routed expert
    // tensors) and an unbounded retention budget (all layers hot) must match.
    let off_model =
        Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    let mut off_engine = Engine::new(&off_model, engine_cfg(0)).unwrap();
    let mut off_logits = vec![0.0f32; vocab];
    off_engine.prefill(&prompt, &mut off_logits).unwrap();
    off_engine.decode(5, &mut off_logits).unwrap();

    for budget in [0u64, u64::MAX] {
        let mut engine = Engine::new(&model, cfg.clone()).unwrap();
        assert_eq!(
            engine.moe_cache_bytes(),
            0,
            "Stream must not allocate heap copies in the MoE hot cache"
        );
        engine.configure_stream_file_cache_budget(budget).unwrap();
        assert_eq!(engine.moe_cache_bytes(), 0);
        let mut stream_logits = vec![0.0f32; vocab];
        engine.prefill(&prompt, &mut stream_logits).unwrap();
        engine.decode(5, &mut stream_logits).unwrap();
        assert!(max_abs(&stream_logits, &off_logits) < 1e-5);
        assert_eq!(argmax(&stream_logits), argmax(&off_logits));

        // Repeat after reset so discarded MoE pages refault identically.
        engine.reset();
        engine.prefill(&prompt, &mut stream_logits).unwrap();
        engine.decode(5, &mut stream_logits).unwrap();
        assert!(max_abs(&stream_logits, &off_logits) < 1e-5);
        assert_eq!(argmax(&stream_logits), argmax(&off_logits));

        let mut verify = vec![0.0f32; 2 * vocab];
        engine.verify_tokens(&[6u32, 7], &mut verify).unwrap();
        let mut off_verify = vec![0.0f32; 2 * vocab];
        off_engine.reset();
        off_engine.prefill(&prompt, &mut off_logits).unwrap();
        off_engine.decode(5, &mut off_logits).unwrap();
        off_engine.verify_tokens(&[6u32, 7], &mut off_verify).unwrap();
        assert!(max_abs(&verify, &off_verify) < 1e-5);
    }

    drop(off_engine);
    drop(model);
    drop(off_model);
    let _ = fs::remove_file(&pack);
    let _ = fs::remove_file(&path);
}
