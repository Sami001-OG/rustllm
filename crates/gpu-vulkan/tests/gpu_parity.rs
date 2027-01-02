#![cfg(all(feature = "vulkan", any(target_os = "linux", target_os = "android", target_os = "windows")))]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use rustllm_core::{
    AlignmentPolicy, CpuBackend, Engine, EngineConfig, GpuBackend, GpuDevice, GpuResident,
    KvCacheDtype, Model, RepackMode,
};
use rustllm_kernels::quant::{f32_to_f16, TensorType};
use rustllm_kernels::KernelBackend;
use std::fs;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn kv_begin(out: &mut Vec<u8>, key: &str, ty: u32) {
    put_str(out, key);
    out.extend_from_slice(&ty.to_le_bytes());
}

fn lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &x in vals {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn rand_vec(n: usize, amp: f32, state: &mut u64) -> Vec<u8> {
    let vals: Vec<f32> = (0..n)
        .map(|_| (lcg(state) as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp)
        .collect();
    f32_bytes(&vals)
}

fn q8_0_mat(rows: usize, cols: usize, scale: f32, state: &mut u64) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let nb = cols / 32;
    let mut out = Vec::with_capacity(rows * nb * 34);
    let d = f32_to_f16(scale).to_le_bytes();
    for _ in 0..rows * nb {
        out.extend_from_slice(&d);
        for _ in 0..32 {
            let q = ((lcg(state) % 255) as i32 - 127) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn q5_0_mat(rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let nb = cols / 32;
    let mut out = Vec::with_capacity(rows * nb * 22);
    let d = f32_to_f16(0.003).to_le_bytes();
    for _ in 0..rows * nb {
        out.extend_from_slice(&d);
        for _ in 0..4 {
            out.push(lcg(state) as u8);
        }
        for _ in 0..16 {
            out.push(lcg(state) as u8);
        }
    }
    out
}

fn q4_k_mat(rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nb = cols / 256;
    let mut out = Vec::with_capacity(rows * nb * 144);
    let d = f32_to_f16(0.002).to_le_bytes();
    let dmin = f32_to_f16(0.015).to_le_bytes();
    // Zero-mean scales/mins (sc == mn in 1..=4) exercise all 6-bit decode
    // branches without creating a huge rank-1 weight component.
    let sm = [1u8, 2, 3, 4, 1, 2, 3, 4];
    let mut scales = [0u8; 12];
    for i in 0..4 {
        scales[i] = sm[i];
        scales[i + 4] = sm[i];
        scales[i + 8] = (sm[i + 4] & 0x0f) | ((sm[i + 4] & 0x0f) << 4);
    }
    for _ in 0..rows * nb {
        out.extend_from_slice(&d);
        out.extend_from_slice(&dmin);
        out.extend_from_slice(&scales);
        for _ in 0..128 {
            out.push(lcg(state) as u8);
        }
    }
    out
}

fn q6_k_mat(rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nb = cols / 256;
    let mut out = Vec::with_capacity(rows * nb * 210);
    let d = f32_to_f16(0.0005).to_le_bytes();
    for _ in 0..rows * nb {
        for _ in 0..128 {
            out.push(lcg(state) as u8);
        }
        for _ in 0..64 {
            out.push(lcg(state) as u8);
        }
        for _ in 0..16 {
            let s = ((lcg(state) % 17) as i32 - 8) as i8;
            out.push(s as u8);
        }
        out.extend_from_slice(&d);
    }
    out
}

fn build_gguf(
    meta: &[(String, u32, Vec<u8>)],
    tensors: &[(String, Vec<u64>, TensorType, Vec<u8>)],
) -> Vec<u8> {
    let mut meta_bytes = Vec::new();
    for (k, ty, v) in meta {
        kv_begin(&mut meta_bytes, k, *ty);
        meta_bytes.extend_from_slice(v);
    }
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor = 0usize;
    for (_, _, _, data) in tensors {
        cursor = cursor.div_ceil(32) * 32;
        offsets.push(cursor);
        cursor += data.len();
    }
    let mut infos = Vec::new();
    for (i, (name, dims, ty, _)) in tensors.iter().enumerate() {
        put_str(&mut infos, name);
        infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            infos.extend_from_slice(&d.to_le_bytes());
        }
        infos.extend_from_slice(&ty.ggml_id().to_le_bytes());
        infos.extend_from_slice(&(offsets[i] as u64).to_le_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    out.extend_from_slice(&meta_bytes);
    out.extend_from_slice(&infos);
    let data_start = out.len().div_ceil(32) * 32;
    let data_len = offsets
        .last()
        .map(|&o| o + tensors.last().unwrap().3.len())
        .unwrap_or(0);
    out.resize(data_start + data_len, 0);
    for (i, (_, _, _, data)) in tensors.iter().enumerate() {
        let off = data_start + offsets[i];
        out[off..off + data.len()].copy_from_slice(data);
    }
    out
}

/// Deterministic 2-layer dense Llama-architecture GGUF with F32 transformer
/// blocks, F16 KV cache and a quantized (Q8_0) token embedding table, suitable
/// for hybrid GPU layer splitting (layer 0 pinned on GPU, layer 1 on CPU).
fn synthetic_model(seed: u64) -> Vec<u8> {
    let n_embd = 64usize;
    let n_ffn = 128usize;
    let n_head = 2usize;
    let n_head_kv = 2usize;
    let vocab = 32usize;
    let layers = 2usize;
    let hd = n_embd / n_head;
    let kv_dim = n_head_kv * hd;
    let mut state = seed;
    let norm = |n: usize| f32_bytes(&vec![1.0f32; n]);
    let mut tensors: Vec<(String, Vec<u64>, TensorType, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_embd.weight".into(),
        vec![n_embd as u64, vocab as u64],
        TensorType::Q8_0,
        q8_0_mat(vocab, n_embd, 0.02, &mut state),
    ));
    for l in 0..layers {
        let p = format!("blk.{l}");
        tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], TensorType::F32, norm(n_embd)));
        tensors.push((format!("{p}.attn_q.weight"), vec![n_embd as u64, n_embd as u64], TensorType::F32, rand_vec(n_embd * n_embd, 0.35, &mut state)));
        tensors.push((format!("{p}.attn_k.weight"), vec![n_embd as u64, kv_dim as u64], TensorType::F32, rand_vec(kv_dim * n_embd, 0.35, &mut state)));
        tensors.push((format!("{p}.attn_v.weight"), vec![n_embd as u64, kv_dim as u64], TensorType::F32, rand_vec(kv_dim * n_embd, 0.35, &mut state)));
        tensors.push((format!("{p}.attn_output.weight"), vec![n_embd as u64, n_embd as u64], TensorType::F32, rand_vec(n_embd * n_embd, 0.35, &mut state)));
        tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], TensorType::F32, norm(n_embd)));
        tensors.push((format!("{p}.ffn_gate.weight"), vec![n_embd as u64, n_ffn as u64], TensorType::F32, rand_vec(n_ffn * n_embd, 0.35, &mut state)));
        tensors.push((format!("{p}.ffn_up.weight"), vec![n_embd as u64, n_ffn as u64], TensorType::F32, rand_vec(n_ffn * n_embd, 0.35, &mut state)));
        tensors.push((format!("{p}.ffn_down.weight"), vec![n_ffn as u64, n_embd as u64], TensorType::F32, rand_vec(n_embd * n_ffn, 0.35, &mut state)));
    }
    tensors.push(("output_norm.weight".into(), vec![n_embd as u64], TensorType::F32, norm(n_embd)));
    tensors.push(("output.weight".into(), vec![n_embd as u64, vocab as u64], TensorType::F32, rand_vec(vocab * n_embd, 0.35, &mut state)));
    let mut arch = Vec::new();
    put_str(&mut arch, "llama");
    let meta: Vec<(String, u32, Vec<u8>)> = vec![
        ("general.architecture".into(), 8, arch),
        ("llama.block_count".into(), 4, (layers as u32).to_le_bytes().to_vec()),
        ("llama.embedding_length".into(), 4, (n_embd as u32).to_le_bytes().to_vec()),
        ("llama.feed_forward_length".into(), 4, (n_ffn as u32).to_le_bytes().to_vec()),
        ("llama.attention.head_count".into(), 4, (n_head as u32).to_le_bytes().to_vec()),
        ("llama.attention.head_count_kv".into(), 4, (n_head_kv as u32).to_le_bytes().to_vec()),
        ("llama.rope.dimension_count".into(), 4, (hd as u32).to_le_bytes().to_vec()),
        ("llama.rope.freq_base".into(), 6, 10_000.0f32.to_le_bytes().to_vec()),
        ("llama.attention.layer_norm_rms_epsilon".into(), 6, 1e-5f32.to_le_bytes().to_vec()),
        ("llama.context_length".into(), 4, 128u32.to_le_bytes().to_vec()),
        ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
    ];
    build_gguf(&meta, &tensors)
}

/// Qwen2.5-style fixture: NeoX RoPE, QKV biases, 7:1 GQA, Q5_0/Q8_0/Q4_K/Q6_K
/// weights, tied LM head (`output_norm` + `token_embd`), 4 layers so hybrid
/// splits exercise the GPU->CPU boundary and multi-step KV decode.
fn synthetic_qwen2_model(seed: u64) -> Vec<u8> {
    let n_embd = 224usize; // 7 heads x 32, multiple of 32 for Q5_0/Q8_0
    let n_head = 7usize;
    let n_head_kv = 1usize;
    let hd = 32usize;
    let q_dim = n_head * hd;
    let kv_dim = n_head_kv * hd;
    let n_ffn = 256usize; // multiple of 256 for K-quants
    let vocab = 64usize;
    let layers = 2usize;
    let mut state = seed;
    let norm = |n: usize, state: &mut u64| -> Vec<u8> {
        let vals: Vec<f32> = (0..n)
            .map(|_| 0.85 + (lcg(state) % 100) as f32 / 500.0)
            .collect();
        f32_bytes(&vals)
    };
    let mut tensors: Vec<(String, Vec<u64>, TensorType, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_embd.weight".into(),
        vec![n_embd as u64, vocab as u64],
        TensorType::Q8_0,
        q8_0_mat(vocab, n_embd, 0.01, &mut state),
    ));
    for l in 0..layers {
        let p = format!("blk.{l}");
        tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], TensorType::F32, norm(n_embd, &mut state)));
        tensors.push((format!("{p}.attn_q.weight"), vec![n_embd as u64, q_dim as u64], TensorType::Q5_0, q5_0_mat(q_dim, n_embd, &mut state)));
        tensors.push((format!("{p}.attn_q.bias"), vec![q_dim as u64], TensorType::F32, rand_vec(q_dim, 0.05, &mut state)));
        tensors.push((format!("{p}.attn_k.weight"), vec![n_embd as u64, kv_dim as u64], TensorType::Q5_0, q5_0_mat(kv_dim, n_embd, &mut state)));
        tensors.push((format!("{p}.attn_k.bias"), vec![kv_dim as u64], TensorType::F32, rand_vec(kv_dim, 0.05, &mut state)));
        tensors.push((format!("{p}.attn_v.weight"), vec![n_embd as u64, kv_dim as u64], TensorType::Q8_0, q8_0_mat(kv_dim, n_embd, 0.002, &mut state)));
        tensors.push((format!("{p}.attn_v.bias"), vec![kv_dim as u64], TensorType::F32, rand_vec(kv_dim, 0.05, &mut state)));
        tensors.push((format!("{p}.attn_output.weight"), vec![q_dim as u64, n_embd as u64], TensorType::Q5_0, q5_0_mat(n_embd, q_dim, &mut state)));
        tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], TensorType::F32, norm(n_embd, &mut state)));
        tensors.push((format!("{p}.ffn_gate.weight"), vec![n_embd as u64, n_ffn as u64], TensorType::Q5_0, q5_0_mat(n_ffn, n_embd, &mut state)));
        tensors.push((format!("{p}.ffn_up.weight"), vec![n_embd as u64, n_ffn as u64], TensorType::Q5_0, q5_0_mat(n_ffn, n_embd, &mut state)));
        if l % 2 == 0 {
            tensors.push((format!("{p}.ffn_down.weight"), vec![n_ffn as u64, n_embd as u64], TensorType::Q4_K, q4_k_mat(n_embd, n_ffn, &mut state)));
        } else {
            tensors.push((format!("{p}.ffn_down.weight"), vec![n_ffn as u64, n_embd as u64], TensorType::Q6_K, q6_k_mat(n_embd, n_ffn, &mut state)));
        }
    }
    tensors.push(("output_norm.weight".into(), vec![n_embd as u64], TensorType::F32, norm(n_embd, &mut state)));
    let mut arch = Vec::new();
    put_str(&mut arch, "qwen2");
    let meta: Vec<(String, u32, Vec<u8>)> = vec![
        ("general.architecture".into(), 8, arch),
        ("qwen2.block_count".into(), 4, (layers as u32).to_le_bytes().to_vec()),
        ("qwen2.embedding_length".into(), 4, (n_embd as u32).to_le_bytes().to_vec()),
        ("qwen2.feed_forward_length".into(), 4, (n_ffn as u32).to_le_bytes().to_vec()),
        ("qwen2.attention.head_count".into(), 4, (n_head as u32).to_le_bytes().to_vec()),
        ("qwen2.attention.head_count_kv".into(), 4, (n_head_kv as u32).to_le_bytes().to_vec()),
        ("qwen2.attention.key_length".into(), 4, (hd as u32).to_le_bytes().to_vec()),
        ("qwen2.rope.dimension_count".into(), 4, (hd as u32).to_le_bytes().to_vec()),
        ("qwen2.rope.freq_base".into(), 6, 10_000.0f32.to_le_bytes().to_vec()),
        ("qwen2.attention.layer_norm_rms_epsilon".into(), 6, 1e-5f32.to_le_bytes().to_vec()),
        ("qwen2.context_length".into(), 4, 128u32.to_le_bytes().to_vec()),
        ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
    ];
    build_gguf(&meta, &tensors)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-30)) as f32
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cfg() -> EngineConfig {
    EngineConfig {
        max_seq: 64,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Scalar,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    }
}

fn run_reference(model: &Model, prompt: &[u32], steps: usize) -> Vec<f32> {
    let vocab = model.config().n_vocab;
    let mut eng = Engine::new(model, cfg()).unwrap();
    let mut logits = vec![0.0f32; vocab];
    eng.prefill(prompt, &mut logits).unwrap();
    for _ in 0..steps {
        let next = rustllm_core::argmax_logits(&logits);
        eng.decode(next, &mut logits).unwrap();
    }
    logits
}

fn run_gpu<D: GpuDevice + GpuResident>(model: &Model, device: D, prompt: &[u32], steps: usize) -> Vec<f32> {
    let vocab = model.config().n_vocab;
    let cpu = CpuBackend::new(KernelBackend::Scalar, 1).unwrap();
    let backend = GpuBackend::new(device, cpu, Some(1)).unwrap();
    let mut eng = Engine::new_with_backend(model, cfg(), backend).unwrap();
    let mut logits = vec![0.0f32; vocab];
    eng.prefill(prompt, &mut logits).unwrap();
    for _ in 0..steps {
        let next = rustllm_core::argmax_logits(&logits);
        eng.decode(next, &mut logits).unwrap();
    }
    logits
}

#[test]
#[ignore = "requires real GPU hardware; run with --ignored on target silicon"]
fn gpu_parity() {
    let path = std::env::temp_dir().join(format!("rustllm_gpu_parity_{}.gguf", std::process::id()));
    fs::write(&path, synthetic_model(0x51a7_0001)).unwrap();
    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    let prompt = [1u32, 2, 3, 4];
    let want = run_reference(&model, &prompt, 2);
    let dev = match rustllm_gpu_vulkan::VulkanDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping gpu_parity (no GPU device/driver): {e}");
            drop(model);
            let _ = fs::remove_file(&path);
            return;
        }
    };
    let got = run_gpu(&model, dev, &prompt, 2);
    let c = cosine(&want, &got);
    let max_abs = max_abs(&want, &got);
    eprintln!("gpu_parity: cosine {c:.7} max_abs {max_abs:.6}");
    assert!(c >= 0.9999, "gpu_parity cosine {c} < 0.9999");
    assert!(max_abs < 1e-4, "gpu_parity max_abs {max_abs} >= 1e-4");
    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
#[ignore = "requires real GPU hardware; run with --ignored on target silicon"]
fn gpu_parity_qwen2_quant_hybrid() {
    let path = std::env::temp_dir().join(format!(
        "rustllm_gpu_parity_qwen2_{}.gguf",
        std::process::id()
    ));
    fs::write(&path, synthetic_qwen2_model(0x51a7_0002)).unwrap();

    // Skip-repack API: all layers + output skipped => zero CPU packed bytes;
    // a partial skip packs strictly fewer tensors than a full CPU pack.
    let full = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Auto).unwrap();
    let full_bytes = full.repacked_bytes();
    drop(full);
    let partial = Model::load_with_repack_skip(
        &path,
        AlignmentPolicy::Gguf,
        RepackMode::Auto,
        1,
        false,
    )
    .unwrap();
    assert!(
        partial.repacked_bytes() > 0 && partial.repacked_bytes() < full_bytes,
        "partial GPU skip should pack fewer bytes: {} vs {full_bytes}",
        partial.repacked_bytes()
    );
    drop(partial);
    let skipped = Model::load_with_repack_skip(
        &path,
        AlignmentPolicy::Gguf,
        RepackMode::Auto,
        2,
        true,
    )
    .unwrap();
    assert_eq!(skipped.repacked_bytes(), 0, "all-GPU load must skip all CPU repacking");
    drop(skipped);

    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    let prompt = [1u32, 2, 3, 4, 5, 6];
    let vocab = model.config().n_vocab;

    // CPU scalar reference trajectory (prefill + 4 decode steps).
    let mut ref_engine = Engine::new(&model, cfg()).unwrap();
    let mut ref_logits = vec![0.0f32; vocab];
    ref_engine.prefill(&prompt, &mut ref_logits).unwrap();
    let mut ref_stages = vec![ref_logits.clone()];
    let mut ref_tokens = Vec::new();
    for _ in 0..4 {
        let tok = rustllm_core::argmax_logits(&ref_logits);
        ref_tokens.push(tok);
        ref_engine.decode(tok, &mut ref_logits).unwrap();
        ref_stages.push(ref_logits.clone());
    }
    drop(ref_engine);

    // Test device availability once before per-split runs.
    if let Err(e) = rustllm_gpu_vulkan::VulkanDevice::new() {
        eprintln!("skipping gpu_parity_qwen2_quant_hybrid (no GPU device/driver): {e}");
        drop(model);
        let _ = fs::remove_file(&path);
        return;
    }

    for split in [1usize, 2usize] {
        let dev = rustllm_gpu_vulkan::VulkanDevice::new().unwrap();
        let cpu = CpuBackend::new(KernelBackend::Scalar, 1).unwrap();
        let backend = GpuBackend::new(dev, cpu, Some(split)).unwrap();
        let mut eng = Engine::new_with_backend(&model, cfg(), backend).unwrap();
        let mut logits = vec![0.0f32; vocab];
        eng.prefill(&prompt, &mut logits).unwrap();
        for step in 0..=4usize {
            let c = cosine(&logits, &ref_stages[step]);
            let m = max_abs(&logits, &ref_stages[step]);
            let rmax = ref_stages[step]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            let gmax = logits.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "gpu_parity_qwen2 split={split} step={step}: cosine {c:.7} max_abs {m:.6} ref_max {rmax:.3} got_max {gmax:.3}"
            );
            assert!(
                c >= 0.9999,
                "qwen2 split {split} step {step} cosine {c} < 0.9999"
            );
            assert!(
                m < 1e-3,
                "qwen2 split {split} step {step} max_abs {m} >= 1e-3"
            );
            if step < 4 {
                let tok = rustllm_core::argmax_logits(&logits);
                assert_eq!(
                    tok, ref_tokens[step],
                    "qwen2 split {split} step {step} greedy token mismatch"
                );
                eng.decode(tok, &mut logits).unwrap();
            }
        }
    }
    drop(model);
    let _ = fs::remove_file(&path);
}
