#![allow(
    clippy::needless_range_loop,
    clippy::field_reassign_with_default,
    clippy::vec_init_then_push,
    clippy::manual_clamp,
    clippy::len_without_is_empty,
    clippy::manual_checked_ops,
    clippy::manual_memcpy,
    clippy::large_enum_variant,
    clippy::chunks_exact_to_as_chunks,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::if_same_then_else,
    clippy::too_many_arguments,
    clippy::unnecessary_cast
)]
//! Shared synthetic GGUF builders and an independent FP32 reference forward
//! pass for MoE parity tests. No external model downloads are used.
#![allow(dead_code)]

use rustllm_core::{GgufFile, ModelConfig, TensorType};
use rustllm_kernels::{dequantize_raw, f32_to_f16};

pub const N_EMBD: usize = 256;
pub const N_HEAD: usize = 4;
pub const N_HEAD_KV: usize = 2;
pub const HEAD_DIM: usize = 64;
pub const Q_DIM: usize = N_HEAD * HEAD_DIM;
pub const KV_DIM: usize = N_HEAD_KV * HEAD_DIM;
pub const N_FF: usize = 256;
pub const N_FF_EXP: usize = 256;
pub const N_FF_SHEXP: usize = 256;
pub const N_EXPERT: usize = 4;
pub const N_EXPERT_USED: usize = 2;
pub const VOCAB: usize = 32;
pub const EXPERT_BYTES: usize = 3 * N_FF_EXP * 66; // 3 TQ2_0 matrices per expert
/// 3 Q4_K matrices per expert for the Q4_K synthetic fixture.
pub const Q4K_EXPERT_BYTES: usize = 3 * N_FF_EXP * (N_EMBD / 256) * 144;

pub fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

pub fn kv_begin(buf: &mut Vec<u8>, key: &str, ty: u32) {
    put_str(buf, key);
    buf.extend_from_slice(&ty.to_le_bytes());
}

pub fn kv_str(buf: &mut Vec<u8>, key: &str, v: &str) {
    kv_begin(buf, key, 8);
    put_str(buf, v);
}

pub fn kv_u32(buf: &mut Vec<u8>, key: &str, v: u32) {
    kv_begin(buf, key, 4);
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn kv_f32(buf: &mut Vec<u8>, key: &str, v: f32) {
    kv_begin(buf, key, 6);
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

pub fn lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

/// Build a GGUF v3 file with arbitrary tensors; each tensor's data is copied
/// in the given bytes (which must already match its quantized layout).
pub fn build_gguf(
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
        cursor = align_up(cursor, 32);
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
    let data_start = align_up(out.len(), 32);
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

fn meta_common(arch: &str, shared: bool, qk_norm: bool) -> Vec<(String, u32, Vec<u8>)> {
    let mut m = vec![
        ("general.architecture".into(), 8, {
            let mut b = Vec::new();
            put_str(&mut b, arch);
            b
        }),
        (format!("{arch}.block_count"), 4, 1u32.to_le_bytes().to_vec()),
        (
            format!("{arch}.embedding_length"),
            4,
            (N_EMBD as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.feed_forward_length"),
            4,
            (N_FF as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.attention.head_count"),
            4,
            (N_HEAD as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.attention.head_count_kv"),
            4,
            (N_HEAD_KV as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.attention.key_length"),
            4,
            (HEAD_DIM as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.rope.dimension_count"),
            4,
            (HEAD_DIM as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.rope.freq_base"),
            6,
            10_000.0f32.to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            6,
            1e-5f32.to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.context_length"),
            4,
            64u32.to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.expert_count"),
            4,
            (N_EXPERT as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.expert_used_count"),
            4,
            (N_EXPERT_USED as u32).to_le_bytes().to_vec(),
        ),
        ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
    ];
    if arch != "olmoe" {
        // OLMoE stores expert width directly in feed_forward_length.
        m.push((
            format!("{arch}.expert_feed_forward_length"),
            4,
            (N_FF_EXP as u32).to_le_bytes().to_vec(),
        ));
    }
    if shared {
        m.push((
            format!("{arch}.expert_shared_count"),
            4,
            1u32.to_le_bytes().to_vec(),
        ));
        m.push((
            format!("{arch}.expert_shared_feed_forward_length"),
            4,
            (N_FF_SHEXP as u32).to_le_bytes().to_vec(),
        ));
    }
    let _ = qk_norm;
    m
}

/// Deterministic TQ2_0 tensor bytes: `rows` rows of `cols` columns, each row
/// has `cols/256` blocks (64 trit bytes + f16 scale 0.02 at the end, matching
/// the generator validated in `lowbit.rs`).
pub fn make_tq2_0(rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nb = cols / 256;
    let mut out = vec![0u8; rows * nb * 66];
    let scale = rustllm_kernels::quant::f32_to_f16(0.02).to_le_bytes();
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 66;
            let blk = &mut out[off..off + 66];
            for v in &mut blk[0..64] {
                let mut byte = 0u8;
                for l in 0..4 {
                    byte |= ((lcg(state) % 3) as u8) << (2 * l);
                }
                *v = byte;
            }
            blk[64..66].copy_from_slice(&scale);
        }
    }
    out
}

pub fn make_q4_k(rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nb = cols / 256;
    let mut out = vec![0u8; rows * nb * 144];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 144;
            for k in 0..128 {
                out[off + 16 + k] = (lcg(state) & 0xff) as u8;
            }
            // scales: scale=1, min=0 for all 8 sub-blocks
            out[off..off + 4].copy_from_slice(&[1, 1, 1, 1]);
            out[off + 4..off + 8].copy_from_slice(&[0, 0, 0, 0]);
            out[off + 8..off + 12].copy_from_slice(&[1, 1, 1, 1]);
            let d = f32_to_f16(0.02);
            let dmin = f32_to_f16(0.0);
            out[off..off + 2].copy_from_slice(&d.to_le_bytes());
            out[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
        }
    }
    out
}

pub fn make_f32(n: usize, amp: f32, state: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        // Uniform in [-amp, amp].
        let u = (lcg(state) as f32 / u32::MAX as f32) * 2.0 - 1.0;
        out.extend_from_slice(&(u * amp).to_le_bytes());
    }
    out
}

fn f32_vec(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn moe_tensors(
    arch: &str,
    shared: bool,
    qk_norm: bool,
    router_zero: bool,
    state: &mut u64,
    expert_ty: TensorType,
) -> Vec<(String, Vec<u64>, TensorType, Vec<u8>)> {
    let n = N_EMBD as u64;
    let make_expert = |rows: usize, cols: usize, state: &mut u64| match expert_ty {
        TensorType::TQ2_0 => make_tq2_0(rows, cols, state),
        TensorType::Q4_K => make_q4_k(rows, cols, state),
        other => panic!("unsupported synthetic expert type {other:?}"),
    };
    let mut t: Vec<(String, Vec<u64>, TensorType, Vec<u8>)> = Vec::new();
    t.push((
        "token_embd.weight".into(),
        vec![n, VOCAB as u64],
        TensorType::TQ2_0,
        make_tq2_0(VOCAB, N_EMBD, state),
    ));
    t.push((
        "blk.0.attn_norm.weight".into(),
        vec![n],
        TensorType::F32,
        f32_vec(&(0..N_EMBD).map(|_| 0.8 + (lcg(state) % 100) as f32 / 500.0).collect::<Vec<_>>()),
    ));
    t.push((
        "blk.0.attn_q.weight".into(),
        vec![n, Q_DIM as u64],
        TensorType::TQ2_0,
        make_tq2_0(Q_DIM, N_EMBD, state),
    ));
    t.push((
        "blk.0.attn_k.weight".into(),
        vec![n, KV_DIM as u64],
        TensorType::TQ2_0,
        make_tq2_0(KV_DIM, N_EMBD, state),
    ));
    t.push((
        "blk.0.attn_v.weight".into(),
        vec![n, KV_DIM as u64],
        TensorType::TQ2_0,
        make_tq2_0(KV_DIM, N_EMBD, state),
    ));
    t.push((
        "blk.0.attn_output.weight".into(),
        vec![n, n],
        TensorType::TQ2_0,
        make_tq2_0(N_EMBD, Q_DIM, state),
    ));
    if qk_norm {
        // OLMoE normalizes the full Q/K projection per token; Qwen3 uses
        // per-head weights.
        let (q_len, k_len) = if arch == "olmoe" {
            (Q_DIM, KV_DIM)
        } else {
            (HEAD_DIM, HEAD_DIM)
        };
        t.push((
            "blk.0.attn_q_norm.weight".into(),
            vec![q_len as u64],
            TensorType::F32,
            f32_vec(&(0..q_len).map(|_| 0.9 + (lcg(state) % 50) as f32 / 250.0).collect::<Vec<_>>()),
        ));
        t.push((
            "blk.0.attn_k_norm.weight".into(),
            vec![k_len as u64],
            TensorType::F32,
            f32_vec(&(0..k_len).map(|_| 0.9 + (lcg(state) % 50) as f32 / 250.0).collect::<Vec<_>>()),
        ));
    }
    t.push((
        "blk.0.ffn_norm.weight".into(),
        vec![n],
        TensorType::F32,
        f32_vec(&(0..N_EMBD).map(|_| 0.8 + (lcg(state) % 100) as f32 / 500.0).collect::<Vec<_>>()),
    ));
    let router_bytes = if router_zero {
        vec![0u8; N_EXPERT * N_EMBD * 4]
    } else {
        make_f32(N_EXPERT * N_EMBD, 0.35, state)
    };
    t.push((
        "blk.0.ffn_gate_inp.weight".into(),
        vec![n, N_EXPERT as u64],
        TensorType::F32,
        router_bytes,
    ));
    let gate_rows = N_EXPERT * N_FF_EXP;
    t.push((
        "blk.0.ffn_gate_exps.weight".into(),
        vec![n, N_FF_EXP as u64, N_EXPERT as u64],
        expert_ty,
        make_expert(gate_rows, N_EMBD, state),
    ));
    t.push((
        "blk.0.ffn_up_exps.weight".into(),
        vec![n, N_FF_EXP as u64, N_EXPERT as u64],
        expert_ty,
        make_expert(gate_rows, N_EMBD, state),
    ));
    t.push((
        "blk.0.ffn_down_exps.weight".into(),
        vec![N_FF_EXP as u64, n, N_EXPERT as u64],
        expert_ty,
        make_expert(N_EXPERT * N_EMBD, N_FF_EXP, state),
    ));
    if shared {
        t.push((
            "blk.0.ffn_gate_inp_shexp.weight".into(),
            vec![n],
            TensorType::F32,
            make_f32(N_EMBD, 0.3, state),
        ));
        t.push((
            "blk.0.ffn_gate_shexp.weight".into(),
            vec![n, N_FF_SHEXP as u64],
            TensorType::TQ2_0,
            make_tq2_0(N_FF_SHEXP, N_EMBD, state),
        ));
        t.push((
            "blk.0.ffn_up_shexp.weight".into(),
            vec![n, N_FF_SHEXP as u64],
            TensorType::TQ2_0,
            make_tq2_0(N_FF_SHEXP, N_EMBD, state),
        ));
        t.push((
            "blk.0.ffn_down_shexp.weight".into(),
            vec![N_FF_SHEXP as u64, n],
            TensorType::TQ2_0,
            make_tq2_0(N_EMBD, N_FF_SHEXP, state),
        ));
    }
    t.push((
        "output_norm.weight".into(),
        vec![n],
        TensorType::F32,
        f32_vec(&(0..N_EMBD).map(|_| 0.8 + (lcg(state) % 100) as f32 / 500.0).collect::<Vec<_>>()),
    ));
    t.push((
        "output.weight".into(),
        vec![n, VOCAB as u64],
        TensorType::TQ2_0,
        make_tq2_0(VOCAB, N_EMBD, state),
    ));
    let _ = arch;
    t
}

pub fn qwen2moe_bytes(router_zero: bool) -> Vec<u8> {
    let mut state = 0x1357_9bdf_2468_ace0u64;
    let tensors = moe_tensors("qwen2moe", true, false, router_zero, &mut state, TensorType::TQ2_0);
    build_gguf(&meta_common("qwen2moe", true, false), &tensors)
}

/// Same synthetic Qwen2-MoE fixture with Q4_K routed-expert matrices (K-quant
/// fused decode and x86 VNNI/AVX2 low-bit paths).
pub fn qwen2moe_q4k_bytes(router_zero: bool) -> Vec<u8> {
    let mut state = 0x1357_9bdf_2468_ace0u64;
    let tensors = moe_tensors("qwen2moe", true, false, router_zero, &mut state, TensorType::Q4_K);
    build_gguf(&meta_common("qwen2moe", true, false), &tensors)
}

pub fn qwen3moe_bytes(router_zero: bool) -> Vec<u8> {
    let mut state = 0x2468_ace0_1357_9bdfu64;
    let tensors = moe_tensors("qwen3moe", false, true, router_zero, &mut state, TensorType::TQ2_0);
    build_gguf(&meta_common("qwen3moe", false, true), &tensors)
}

pub fn olmoe_bytes(router_zero: bool) -> Vec<u8> {
    let mut state = 0x1122_3344_5566_7788u64;
    let tensors = moe_tensors("olmoe", false, true, router_zero, &mut state, TensorType::TQ2_0);
    build_gguf(&meta_common("olmoe", false, true), &tensors)
}

// ---------------------------------------------------------------------------
// Independent FP32 reference forward pass (dequantizes all weights once)
// ---------------------------------------------------------------------------

fn load_f32_tensor(gguf: &GgufFile, name: &str) -> Vec<f32> {
    let view = gguf
        .tensor(name)
        .unwrap_or_else(|| panic!("missing tensor `{name}`"));
    let n = view.n_elements();
    let mut out = vec![0.0f32; n];
    dequantize_raw(view.ty(), view.data(), &mut out)
        .unwrap_or_else(|e| panic!("dequant `{name}`: {e}"));
    out
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert!(w.len() >= rows * cols);
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0f64;
        for c in 0..cols {
            s += row[c] as f64 * x[c] as f64;
        }
        y[r] = s as f32;
    }
    y
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut sum = 0.0f64;
    for &v in x {
        sum += v as f64 * v as f64;
    }
    let scale = 1.0f32 / ((sum / x.len() as f64) as f32 + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * scale * b).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softmax_inplace(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e as f64;
    }
    for v in x.iter_mut() {
        *v = (*v as f64 / sum) as f32;
    }
}

fn apply_rope(x: &mut [f32], n_heads: usize, hd: usize, pos: usize, theta: f32, layout: rustllm_kernels::RopeLayout) {
    let half = hd / 2;
    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];
    for j in 0..half {
        let inv = theta.powf(-(2.0 * j as f32) / hd as f32);
        let angle = pos as f32 * inv;
        cos[j] = angle.cos();
        sin[j] = angle.sin();
    }
    for h in 0..n_heads {
        let base = h * hd;
        match layout {
            rustllm_kernels::RopeLayout::Adjacent => {
                for j in 0..half {
                    let a = x[base + 2 * j];
                    let b = x[base + 2 * j + 1];
                    x[base + 2 * j] = a * cos[j] - b * sin[j];
                    x[base + 2 * j + 1] = a * sin[j] + b * cos[j];
                }
            }
            rustllm_kernels::RopeLayout::NeoX => {
                for j in 0..half {
                    let a = x[base + j];
                    let b = x[base + half + j];
                    x[base + j] = a * cos[j] - b * sin[j];
                    x[base + half + j] = a * sin[j] + b * cos[j];
                }
            }
        }
    }
}

/// Independent reference forward over the full token sequence; returns the
/// last token's logits.
pub fn reference_logits(gguf: &GgufFile, tokens: &[u32]) -> Vec<f32> {
    let cfg = ModelConfig::from_gguf(gguf).expect("config");
    assert!(cfg.n_layers == 1, "reference helper expects one layer");
    let ne = cfg.n_embd;
    let qd = cfg.q_dim;
    let kvd = cfg.kv_dim;
    let hd = cfg.head_dim;
    let n_head = cfg.n_head;
    let n_kv = cfg.n_head_kv;
    let group = cfg.group_size();
    let n_exp = cfg.n_expert;
    let k = cfg.n_expert_used;
    let width = cfg.n_ff_exp;
    let sw = cfg.n_ff_shexp;
    let n = tokens.len();
    let eps = cfg.rms_eps;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let emb = load_f32_tensor(gguf, "token_embd.weight");
    let mut x: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&tok| emb[tok as usize * ne..(tok as usize + 1) * ne].to_vec())
        .collect();

    let attn_norm = load_f32_tensor(gguf, "blk.0.attn_norm.weight");
    let wq = load_f32_tensor(gguf, "blk.0.attn_q.weight");
    let wk = load_f32_tensor(gguf, "blk.0.attn_k.weight");
    let wv = load_f32_tensor(gguf, "blk.0.attn_v.weight");
    let wo = load_f32_tensor(gguf, "blk.0.attn_output.weight");
    let q_norm = gguf.tensor("blk.0.attn_q_norm.weight").map(|_| load_f32_tensor(gguf, "blk.0.attn_q_norm.weight"));
    let k_norm = gguf.tensor("blk.0.attn_k_norm.weight").map(|_| load_f32_tensor(gguf, "blk.0.attn_k_norm.weight"));

    let mut q_all: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut k_all: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut v_all: Vec<Vec<f32>> = Vec::with_capacity(n);
    for t in 0..n {
        let xb = rmsnorm(&x[t], &attn_norm, eps);
        let mut q = matvec(&wq, qd, ne, &xb);
        let mut kk = matvec(&wk, kvd, ne, &xb);
        let vv = matvec(&wv, kvd, ne, &xb);
        if let (Some(qn), Some(kn)) = (&q_norm, &k_norm) {
            if qn.len() == qd {
                q = rmsnorm(&q, qn, eps);
            } else {
                for h in 0..n_head {
                    let off = h * hd;
                    let nq = rmsnorm(&q[off..off + hd], qn, eps);
                    q[off..off + hd].copy_from_slice(&nq);
                }
            }
            if kn.len() == kvd {
                kk = rmsnorm(&kk, kn, eps);
            } else {
                for h in 0..n_kv {
                    let off = h * hd;
                    let nk = rmsnorm(&kk[off..off + hd], kn, eps);
                    kk[off..off + hd].copy_from_slice(&nk);
                }
            }
        }
        apply_rope(&mut q, n_head, hd, t, cfg.rope_theta, cfg.rope_layout);
        apply_rope(&mut kk, n_kv, hd, t, cfg.rope_theta, cfg.rope_layout);
        q_all.push(q);
        k_all.push(kk);
        v_all.push(vv);
    }

    let mut attn_out = vec![vec![0.0f32; qd]; n];
    for t in 0..n {
        for hkv in 0..n_kv {
            for g in 0..group {
                let qh = hkv * group + g;
                let qv = &q_all[t][qh * hd..(qh + 1) * hd];
                let mut scores = vec![0.0f32; t + 1];
                for p in 0..=t {
                    let kv = &k_all[p][hkv * hd..(hkv + 1) * hd];
                    let mut s = 0.0f64;
                    for j in 0..hd {
                        s += qv[j] as f64 * kv[j] as f64;
                    }
                    scores[p] = (s as f32) * scale;
                }
                softmax_inplace(&mut scores);
                let out = &mut attn_out[t][qh * hd..(qh + 1) * hd];
                for p in 0..=t {
                    let vv = &v_all[p][hkv * hd..(hkv + 1) * hd];
                    for j in 0..hd {
                        out[j] += scores[p] * vv[j];
                    }
                }
            }
        }
    }
    for t in 0..n {
        let proj = matvec(&wo, ne, qd, &attn_out[t]);
        for i in 0..ne {
            x[t][i] += proj[i];
        }
    }

    let ffn_norm = load_f32_tensor(gguf, "blk.0.ffn_norm.weight");
    let router = load_f32_tensor(gguf, "blk.0.ffn_gate_inp.weight");
    let gate_all = load_f32_tensor(gguf, "blk.0.ffn_gate_exps.weight");
    let up_all = load_f32_tensor(gguf, "blk.0.ffn_up_exps.weight");
    let down_all = load_f32_tensor(gguf, "blk.0.ffn_down_exps.weight");
    let shared = cfg.n_expert_shared > 0;
    let sg_inp = if shared {
        Some(load_f32_tensor(gguf, "blk.0.ffn_gate_inp_shexp.weight"))
    } else {
        None
    };
    let sgate = if shared {
        Some(load_f32_tensor(gguf, "blk.0.ffn_gate_shexp.weight"))
    } else {
        None
    };
    let sup = if shared {
        Some(load_f32_tensor(gguf, "blk.0.ffn_up_shexp.weight"))
    } else {
        None
    };
    let sdown = if shared {
        Some(load_f32_tensor(gguf, "blk.0.ffn_down_shexp.weight"))
    } else {
        None
    };

    for t in 0..n {
        let xb = rmsnorm(&x[t], &ffn_norm, eps);
        let mut logits = matvec(&router, n_exp, ne, &xb);
        // Softmax gating.
        softmax_inplace(&mut logits);
        let mut ids: Vec<usize> = (0..n_exp).collect();
        ids.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap()
                .then_with(|| a.cmp(&b))
        });
        let selected = &ids[..k];
        let mut weights: Vec<f32> = selected.iter().map(|&e| logits[e]).collect();
        if cfg.moe_norm_topk {
            let sum: f32 = weights.iter().sum();
            let denom = sum.max(6.103_515_6e-5);
            for w in weights.iter_mut() {
                *w /= denom;
            }
        }
        if cfg.moe_weights_scale != 1.0 && cfg.moe_weights_scale != 0.0 {
            for w in weights.iter_mut() {
                *w *= cfg.moe_weights_scale;
            }
        }
        let mut acc = vec![0.0f32; ne];
        for (j, &e) in selected.iter().enumerate() {
            let wgt = weights[j];
            let gslice = &gate_all[e * width * ne..(e + 1) * width * ne];
            let uslice = &up_all[e * width * ne..(e + 1) * width * ne];
            let dslice = &down_all[e * ne * width..(e + 1) * ne * width];
            let g = matvec(gslice, width, ne, &xb);
            let u = matvec(uslice, width, ne, &xb);
            let h: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
            let d = matvec(dslice, ne, width, &h);
            for i in 0..ne {
                acc[i] += wgt * d[i];
            }
        }
        if let (Some(sg), Some(sgw), Some(suw), Some(sdw)) = (&sg_inp, &sgate, &sup, &sdown) {
            let mut gl = 0.0f64;
            for i in 0..ne {
                gl += xb[i] as f64 * sg[i] as f64;
            }
            let alpha = 1.0f32 / (1.0 + (-(gl as f32)).exp());
            let g = matvec(sgw, sw, ne, &xb);
            let u = matvec(suw, sw, ne, &xb);
            let h: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
            let d = matvec(sdw, ne, sw, &h);
            for i in 0..ne {
                acc[i] += alpha * d[i];
            }
        }
        for i in 0..ne {
            x[t][i] += acc[i];
        }
    }

    let out_norm = load_f32_tensor(gguf, "output_norm.weight");
    let out_w = load_f32_tensor(gguf, "output.weight");
    let last = rmsnorm(&x[n - 1], &out_norm, eps);
    matvec(&out_w, cfg.n_vocab, ne, &last)
}

/// Build a tiny synthetic dense F32 Llama-architecture GGUF fixture (for
/// speculative decoding / KV rollback tests without external tokenizers).
pub fn dense_model_bytes(
    seed: u64,
    n_embd: usize,
    n_ffn: usize,
    n_head: usize,
    n_head_kv: usize,
    vocab: usize,
    zero_output: bool,
) -> Vec<u8> {
    let hd = n_embd / n_head;
    let kv_dim = n_head_kv * hd;
    let mut state = seed;
    let norm = |n: usize| f32_vec(&vec![1.0f32; n]);
    let mat = |rows: usize, cols: usize, state: &mut u64| f32_vec(&(0..rows * cols).map(|_| rand_f32(state, 0.35)).collect::<Vec<_>>());
    let mut tensors: Vec<(String, Vec<u64>, TensorType, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_embd.weight".into(),
        vec![n_embd as u64, vocab as u64],
        TensorType::F32,
        mat(vocab, n_embd, &mut state),
    ));
    tensors.push(("blk.0.attn_norm.weight".into(), vec![n_embd as u64], TensorType::F32, norm(n_embd)));
    tensors.push((
        "blk.0.attn_q.weight".into(),
        vec![n_embd as u64, n_embd as u64],
        TensorType::F32,
        mat(n_embd, n_embd, &mut state),
    ));
    tensors.push((
        "blk.0.attn_k.weight".into(),
        vec![n_embd as u64, kv_dim as u64],
        TensorType::F32,
        mat(kv_dim, n_embd, &mut state),
    ));
    tensors.push((
        "blk.0.attn_v.weight".into(),
        vec![n_embd as u64, kv_dim as u64],
        TensorType::F32,
        mat(kv_dim, n_embd, &mut state),
    ));
    tensors.push((
        "blk.0.attn_output.weight".into(),
        vec![n_embd as u64, n_embd as u64],
        TensorType::F32,
        mat(n_embd, n_embd, &mut state),
    ));
    tensors.push(("blk.0.ffn_norm.weight".into(), vec![n_embd as u64], TensorType::F32, norm(n_embd)));
    tensors.push((
        "blk.0.ffn_gate.weight".into(),
        vec![n_embd as u64, n_ffn as u64],
        TensorType::F32,
        mat(n_ffn, n_embd, &mut state),
    ));
    tensors.push((
        "blk.0.ffn_up.weight".into(),
        vec![n_embd as u64, n_ffn as u64],
        TensorType::F32,
        mat(n_ffn, n_embd, &mut state),
    ));
    tensors.push((
        "blk.0.ffn_down.weight".into(),
        vec![n_ffn as u64, n_embd as u64],
        TensorType::F32,
        mat(n_embd, n_ffn, &mut state),
    ));
    tensors.push(("output_norm.weight".into(), vec![n_embd as u64], TensorType::F32, norm(n_embd)));
    let out = if zero_output {
        vec![0u8; vocab * n_embd * 4]
    } else {
        mat(vocab, n_embd, &mut state)
    };
    tensors.push((
        "output.weight".into(),
        vec![n_embd as u64, vocab as u64],
        TensorType::F32,
        out,
    ));
    let meta: Vec<(String, u32, Vec<u8>)> = vec![
        ("general.architecture".into(), 8, {
            let mut b = Vec::new();
            put_str(&mut b, "llama");
            b
        }),
        ("llama.block_count".into(), 4, 1u32.to_le_bytes().to_vec()),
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
        (
            "llama.attention.head_count".into(),
            4,
            (n_head as u32).to_le_bytes().to_vec(),
        ),
        (
            "llama.attention.head_count_kv".into(),
            4,
            (n_head_kv as u32).to_le_bytes().to_vec(),
        ),
        (
            "llama.rope.dimension_count".into(),
            4,
            (hd as u32).to_le_bytes().to_vec(),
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
        ("llama.context_length".into(), 4, 128u32.to_le_bytes().to_vec()),
        ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
    ];
    build_gguf(&meta, &tensors)
}

fn rand_f32(state: &mut u64, amp: f32) -> f32 {
    let u = lcg(state) as f32 / u32::MAX as f32;
    (u * 2.0 - 1.0) * amp
}

#[cfg(feature = "qwen4")]
pub mod qwen4;
#[cfg(feature = "qwen4")]
pub mod qwen4_model;
#[cfg(feature = "qwen4")]
pub mod qwen4_quant;
