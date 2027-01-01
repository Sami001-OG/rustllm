//! Deterministic synthetic mixed-quant Qwen4 split-GGUF fixture generator.
//!
//! Shapes and tensor types mirror the pinned Q4_K_M `qwen4exp` layout (Q05)
//! while remaining tiny enough for local tests: hidden 256, 2 layers (one
//! linear GDN + one full QSA with PLE), 4 routed experts (top-2), vocab 128,
//! 512-row IQ4_NL table. All five required storage types are exercised:
//! Q4_K (routed experts), Q8_0 (most projections/embedding/output), BF16
//! (HC ffn, indexer q/k, PLE conv), F32 (norms/router/vectors) and IQ4_NL
//! (PLE table). The first shard is metadata-only, mirroring the pinned
//! three-shard layout.

use rustllm_core::TensorType;
use rustllm_kernels::quant::f32_to_f16;
use std::fs;
use std::path::{Path, PathBuf};

use super::{build_gguf, lcg, put_str};

pub type Meta = (String, u32, Vec<u8>);
pub type QuantTensor = (String, Vec<u64>, TensorType, Vec<u8>);

pub const FIXTURE_TOKENS: &[u32] = &[4, 5, 1, 7, 8, 3];
pub const FIXTURE_PREFIX: usize = 4;

fn m_str(k: &str, v: &str) -> Meta {
    let mut b = Vec::new();
    put_str(&mut b, v);
    (k.to_string(), 8, b)
}
fn m_u32(k: &str, v: u32) -> Meta {
    (k.to_string(), 4, v.to_le_bytes().to_vec())
}
fn m_u16(k: &str, v: u16) -> Meta {
    (k.to_string(), 2, v.to_le_bytes().to_vec())
}
fn m_i32(k: &str, v: i32) -> Meta {
    (k.to_string(), 5, v.to_le_bytes().to_vec())
}
fn m_f32(k: &str, v: f32) -> Meta {
    (k.to_string(), 6, v.to_le_bytes().to_vec())
}
fn m_arr_i32(k: &str, vals: &[i32]) -> Meta {
    let mut b = Vec::new();
    b.extend_from_slice(&5u32.to_le_bytes());
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    (k.to_string(), 9, b)
}
fn m_arr_bool(k: &str, vals: &[bool]) -> Meta {
    let mut b = Vec::new();
    b.extend_from_slice(&7u32.to_le_bytes());
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        b.push(*v as u8);
    }
    (k.to_string(), 9, b)
}
fn m_arr_i64(k: &str, vals: &[i64]) -> Meta {
    let mut b = Vec::new();
    b.extend_from_slice(&11u32.to_le_bytes());
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    (k.to_string(), 9, b)
}

fn model_meta() -> Vec<Meta> {
    vec![
        m_str("general.architecture", "qwen4exp"),
        m_str("general.name", "qwen4-quant-binding-test"),
        m_u32("general.file_type", 15),
        m_u32("general.alignment", 32),
        m_u32("qwen4exp.block_count", 2),
        m_u32("qwen4exp.context_length", 64),
        m_u32("qwen4exp.embedding_length", 256),
        m_u32("qwen4exp.attention.head_count", 8),
        m_u32("qwen4exp.attention.head_count_kv", 1),
        m_u32("qwen4exp.attention.key_length", 8),
        m_u32("qwen4exp.attention.value_length", 8),
        m_u32("qwen4exp.rope.dimension_count", 8),
        m_arr_i32("qwen4exp.rope.dimension_sections", &[2, 2, 0, 0]),
        m_f32("qwen4exp.rope.freq_base", 1_000_000.0),
        m_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
        m_u32("qwen4exp.full_attention_interval", 2),
        m_arr_bool("qwen4exp.attention.recurrent_layers", &[true, false]),
        m_arr_i32("qwen4exp.attention.compress_ratios", &[0, 2]),
        m_u32("qwen4exp.expert_count", 4),
        m_u32("qwen4exp.expert_used_count", 2),
        m_u32("qwen4exp.expert_feed_forward_length", 256),
        m_u32("qwen4exp.expert_shared_feed_forward_length", 32),
        m_u32("qwen4exp.ssm.conv_kernel", 4),
        m_u32("qwen4exp.ssm.state_size", 4),
        m_u32("qwen4exp.ssm.group_count", 4),
        m_u32("qwen4exp.ssm.time_step_rank", 8),
        m_u32("qwen4exp.ssm.inner_size", 32),
        m_u32("qwen4exp.hyper_connection.count", 2),
        m_u32("qwen4exp.hyper_connection.low_rank", 32),
        m_u32("qwen4exp.attention.indexer.head_count", 1),
        m_u32("qwen4exp.attention.indexer.key_length", 8),
        m_u32("qwen4exp.attention.indexer.top_k", 4),
        m_arr_i32("qwen4exp.ple.layers", &[1]),
        m_u32("qwen4exp.ple.ngram_size", 3),
        m_u32("qwen4exp.ple.heads_per_ngram", 2),
        m_u32("qwen4exp.ple.conv_kernel", 4),
        m_u32("qwen4exp.ple.eos_token_id", 1),
        m_u32("qwen4exp.ple.image_token_id", 2),
        m_u32("qwen4exp.embedding_length_per_layer_input", 64),
        m_arr_i64("qwen4exp.ple.layer_multipliers", &[123, 456, 789]),
        m_arr_i64("qwen4exp.ple.head_offsets", &[0, 101, 204, 311]),
        m_arr_i64("qwen4exp.ple.head_vocab_sizes", &[101, 103, 107, 109]),
    ]
}

fn rand_f32(state: &mut u64, amp: f32) -> f32 {
    let u = (lcg(state) as f32) / (u32::MAX as f32);
    (u * 2.0 - 1.0) * amp
}

fn encode_f32_matrix(rows: usize, cols: usize, amp: f32, state: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 4);
    for _ in 0..rows * cols {
        out.extend_from_slice(&rand_f32(state, amp).to_le_bytes());
    }
    out
}

fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x8000) >> 16) as u16
}

fn encode_bf16_matrix(rows: usize, cols: usize, amp: f32, state: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 2);
    for _ in 0..rows * cols {
        out.extend_from_slice(&bf16_bits(rand_f32(state, amp)).to_le_bytes());
    }
    out
}

fn encode_q8_0_matrix(rows: usize, cols: usize, amp: f32, state: &mut u64) -> Vec<u8> {
    assert!(cols.is_multiple_of(32));
    let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
    for _ in 0..rows {
        for _ in 0..cols / 32 {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for v in vals.iter_mut() {
                *v = rand_f32(state, amp);
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for v in vals {
                out.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
    }
    out
}

fn encode_q4_k_matrix(rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
    assert!(cols.is_multiple_of(256));
    let d = f32_to_f16(0.012).to_le_bytes();
    let dmin = f32_to_f16(0.02).to_le_bytes();
    // Eight sub-blocks: scales=1, mins=4 -> d*q - dmin*4, signed range.
    let scales: [u8; 12] = [1, 1, 1, 1, 4, 4, 4, 4, 0x41, 0x41, 0x41, 0x41];
    let mut out = Vec::with_capacity(rows * (cols / 256) * 144);
    for _ in 0..rows * (cols / 256) {
        out.extend_from_slice(&d);
        out.extend_from_slice(&dmin);
        out.extend_from_slice(&scales);
        for _ in 0..128 {
            out.push((lcg(state) & 0xff) as u8);
        }
    }
    out
}

fn encode_iq4_nl_table(rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
    assert!(cols.is_multiple_of(32));
    let d = f32_to_f16(0.005).to_le_bytes();
    let mut out = Vec::with_capacity(rows * (cols / 32) * 18);
    for _ in 0..rows * (cols / 32) {
        out.extend_from_slice(&d);
        for _ in 0..16 {
            out.push((lcg(state) & 0xff) as u8);
        }
    }
    out
}

fn encode_bf16_vector(len: usize, amp: f32, state: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&bf16_bits(rand_f32(state, amp)).to_le_bytes());
    }
    out
}

/// F32 norm tensor in GGUF storage convention: converter folded `1 + w`.
fn encode_folded_norm(len: usize, state: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&(1.0 + rand_f32(state, 0.12)).to_le_bytes());
    }
    out
}

fn encode_direct_scale(len: usize, state: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&(0.9 + (rand_f32(state, 0.1))).to_le_bytes());
    }
    out
}

/// Build the 57 deterministic tensors of the synthetic quantized model.
pub fn build_quant_tensors() -> Vec<QuantTensor> {
    let mut st = 0x51A7_4E1D_2027u64;
    let mut t: Vec<QuantTensor> = Vec::new();
    let mut add = |name: &str, dims: &[u64], ty: TensorType, data: Vec<u8>| {
        t.push((name.to_string(), dims.to_vec(), ty, data));
    };
    let h = 256usize;
    let vocab = 128usize;
    let hc_dim = 512usize;
    let low = 32usize;

    add(
        "token_embd.weight",
        &[h as u64, vocab as u64],
        TensorType::Q8_0,
        encode_q8_0_matrix(vocab, h, 0.16, &mut st),
    );
    add(
        "output.weight",
        &[h as u64, vocab as u64],
        TensorType::Q8_0,
        encode_q8_0_matrix(vocab, h, 0.12, &mut st),
    );
    add(
        "output_hc_norm.weight",
        &[hc_dim as u64],
        TensorType::F32,
        encode_folded_norm(hc_dim, &mut st),
    );
    add(
        "output_hc_down.weight",
        &[hc_dim as u64, low as u64],
        TensorType::BF16,
        encode_bf16_matrix(low, hc_dim, 0.05, &mut st),
    );
    add(
        "output_hc_up.weight",
        &[low as u64, hc_dim as u64],
        TensorType::BF16,
        encode_bf16_matrix(hc_dim, low, 0.05, &mut st),
    );
    add(
        "per_layer_token_embd.weight",
        &[64, 512],
        TensorType::IQ4_NL,
        encode_iq4_nl_table(512, 64, &mut st),
    );

    for layer in 0..2usize {
        let p = format!("blk.{layer}.");
        // Hyper-connections on every layer.
        add(
            &format!("{p}hc_attn_norm.weight"),
            &[hc_dim as u64],
            TensorType::F32,
            encode_folded_norm(hc_dim, &mut st),
        );
        add(
            &format!("{p}hc_ffn_norm.weight"),
            &[hc_dim as u64],
            TensorType::F32,
            encode_folded_norm(hc_dim, &mut st),
        );
        add(
            &format!("{p}hc_attn_down_inject.weight"),
            &[hc_dim as u64, (low + 2) as u64],
            TensorType::Q8_0,
            encode_q8_0_matrix(low + 2, hc_dim, 0.05, &mut st),
        );
        add(
            &format!("{p}hc_ffn_down_inject.weight"),
            &[hc_dim as u64, (low + 2) as u64],
            TensorType::BF16,
            encode_bf16_matrix(low + 2, hc_dim, 0.05, &mut st),
        );
        add(
            &format!("{p}hc_attn_up.weight"),
            &[low as u64, hc_dim as u64],
            TensorType::Q8_0,
            encode_q8_0_matrix(hc_dim, low, 0.05, &mut st),
        );
        add(
            &format!("{p}hc_ffn_up.weight"),
            &[low as u64, hc_dim as u64],
            TensorType::BF16,
            encode_bf16_matrix(hc_dim, low, 0.05, &mut st),
        );
        // MoE router/shared/expert tensors on every layer.
        add(
            &format!("{p}ffn_gate_inp.weight"),
            &[h as u64, 4],
            TensorType::F32,
            encode_f32_matrix(4, h, 0.10, &mut st),
        );
        add(
            &format!("{p}ffn_gate_inp_shexp.weight"),
            &[h as u64],
            TensorType::F32,
            encode_f32_matrix(1, h, 0.10, &mut st),
        );
        add(
            &format!("{p}ffn_gate_exps.weight"),
            &[h as u64, 256, 4],
            TensorType::Q4_K,
            encode_q4_k_matrix(256 * 4, h, &mut st),
        );
        add(
            &format!("{p}ffn_up_exps.weight"),
            &[h as u64, 256, 4],
            TensorType::Q4_K,
            encode_q4_k_matrix(256 * 4, h, &mut st),
        );
        add(
            &format!("{p}ffn_down_exps.weight"),
            &[256, h as u64, 4],
            TensorType::Q4_K,
            encode_q4_k_matrix(h * 4, 256, &mut st),
        );
        add(
            &format!("{p}ffn_gate_shexp.weight"),
            &[h as u64, 32],
            TensorType::Q8_0,
            encode_q8_0_matrix(32, h, 0.06, &mut st),
        );
        add(
            &format!("{p}ffn_up_shexp.weight"),
            &[h as u64, 32],
            TensorType::Q8_0,
            encode_q8_0_matrix(32, h, 0.06, &mut st),
        );
        add(
            &format!("{p}ffn_down_shexp.weight"),
            &[32, h as u64],
            TensorType::Q8_0,
            encode_q8_0_matrix(h, 32, 0.06, &mut st),
        );
        if layer == 0 {
            // Linear attention (GDN).
            add(
                &format!("{p}attn_qkv_gate.weight"),
                &[h as u64, 96],
                TensorType::Q8_0,
                encode_q8_0_matrix(96, h, 0.06, &mut st),
            );
            add(
                &format!("{p}ssm_conv1d.weight"),
                &[4, 64],
                TensorType::F32,
                encode_f32_matrix(64, 4, 0.20, &mut st),
            );
            add(
                &format!("{p}ssm_beta_alpha.weight"),
                &[h as u64, 16],
                TensorType::BF16,
                encode_bf16_matrix(16, h, 0.06, &mut st),
            );
            add(
                &format!("{p}ssm_a"),
                &[8],
                TensorType::F32,
                encode_f32_matrix(1, 8, 0.20, &mut st),
            );
            add(
                &format!("{p}ssm_dt.bias"),
                &[8],
                TensorType::F32,
                encode_f32_matrix(1, 8, 0.20, &mut st),
            );
            add(
                &format!("{p}ssm_norm.weight"),
                &[4],
                TensorType::F32,
                encode_direct_scale(4, &mut st),
            );
            add(
                &format!("{p}ssm_out.weight"),
                &[32, h as u64],
                TensorType::Q8_0,
                encode_q8_0_matrix(h, 32, 0.06, &mut st),
            );
        } else {
            // Full attention (QSA) + PLE.
            add(
                &format!("{p}attn_q.weight"),
                &[h as u64, 128],
                TensorType::Q8_0,
                encode_q8_0_matrix(128, h, 0.06, &mut st),
            );
            add(
                &format!("{p}attn_k.weight"),
                &[h as u64, 8],
                TensorType::Q8_0,
                encode_q8_0_matrix(8, h, 0.06, &mut st),
            );
            add(
                &format!("{p}attn_v.weight"),
                &[h as u64, 8],
                TensorType::Q8_0,
                encode_q8_0_matrix(8, h, 0.06, &mut st),
            );
            add(
                &format!("{p}attn_output.weight"),
                &[64, h as u64],
                TensorType::Q8_0,
                encode_q8_0_matrix(h, 64, 0.06, &mut st),
            );
            add(
                &format!("{p}attn_q_norm.weight"),
                &[8],
                TensorType::F32,
                encode_folded_norm(8, &mut st),
            );
            add(
                &format!("{p}attn_k_norm.weight"),
                &[8],
                TensorType::F32,
                encode_folded_norm(8, &mut st),
            );
            add(
                &format!("{p}indexer.q_proj.weight"),
                &[h as u64, 8],
                TensorType::BF16,
                encode_bf16_matrix(8, h, 0.06, &mut st),
            );
            add(
                &format!("{p}indexer.k_proj.weight"),
                &[h as u64, 8],
                TensorType::BF16,
                encode_bf16_matrix(8, h, 0.06, &mut st),
            );
            add(
                &format!("{p}indexer.q_norm.weight"),
                &[8],
                TensorType::F32,
                encode_folded_norm(8, &mut st),
            );
            add(
                &format!("{p}indexer.k_norm.weight"),
                &[8],
                TensorType::F32,
                encode_folded_norm(8, &mut st),
            );
            add(
                &format!("{p}ple_key.weight"),
                &[h as u64, hc_dim as u64],
                TensorType::Q8_0,
                encode_q8_0_matrix(hc_dim, h, 0.06, &mut st),
            );
            add(
                &format!("{p}ple_value.weight"),
                &[h as u64, h as u64],
                TensorType::Q8_0,
                encode_q8_0_matrix(h, h, 0.06, &mut st),
            );
            add(
                &format!("{p}ple_conv1d.weight"),
                &[4, hc_dim as u64],
                TensorType::BF16,
                encode_bf16_vector(hc_dim * 4, 0.10, &mut st),
            );
            add(
                &format!("{p}ple_norm_conv.weight"),
                &[hc_dim as u64],
                TensorType::F32,
                encode_folded_norm(hc_dim, &mut st),
            );
            add(
                &format!("{p}ple_norm_key.weight"),
                &[hc_dim as u64],
                TensorType::F32,
                encode_folded_norm(hc_dim, &mut st),
            );
            add(
                &format!("{p}ple_norm_query.weight"),
                &[hc_dim as u64],
                TensorType::F32,
                encode_folded_norm(hc_dim, &mut st),
            );
        }
    }
    assert_eq!(t.len(), 57, "Qwen4 tiny quant layout tensor count");
    t
}

fn split_keys(no: u16, count: u16, tensors: i32) -> Vec<Meta> {
    vec![
        m_u16("split.no", no),
        m_u16("split.count", count),
        m_i32("split.tensors.count", tensors),
    ]
}

/// Write a valid two-shard fixture: shard 0 is metadata-only and shard 1 owns
/// every tensor. Returns `(shard0, shard1)` paths.
pub fn write_quant_fixture(dir: &Path, tag: &str) -> (PathBuf, PathBuf) {
    let tensors = build_quant_tensors();
    let count = tensors.len() as i32;
    let mut meta0 = model_meta();
    meta0.extend(split_keys(0, 2, count));
    let meta1 = split_keys(1, 2, count);
    let p0 = dir.join(format!("{tag}-00001-of-00002.gguf"));
    let p1 = dir.join(format!("{tag}-00002-of-00002.gguf"));
    fs::write(&p0, build_gguf(&meta0, &[])).unwrap();
    fs::write(&p1, build_gguf(&meta1, &tensors)).unwrap();
    (p0, p1)
}

/// Write a fixture after mutating the tensor list (for error-path tests).
pub fn write_mutated_fixture(
    dir: &Path,
    tag: &str,
    mutate: impl FnOnce(&mut Vec<QuantTensor>),
) -> (PathBuf, PathBuf) {
    let mut tensors = build_quant_tensors();
    mutate(&mut tensors);
    let count = tensors.len() as i32;
    let mut meta0 = model_meta();
    meta0.extend(split_keys(0, 2, count));
    let meta1 = split_keys(1, 2, count);
    let p0 = dir.join(format!("{tag}-00001-of-00002.gguf"));
    let p1 = dir.join(format!("{tag}-00002-of-00002.gguf"));
    fs::write(&p0, build_gguf(&meta0, &[])).unwrap();
    fs::write(&p1, build_gguf(&meta1, &tensors)).unwrap();
    (p0, p1)
}

/// Expected encoded byte length for a dense test tensor (used by mutations).
pub fn dense_bytes(ty: TensorType, rows: usize, cols: usize) -> usize {
    let rb = ty.row_bytes(cols).unwrap();
    rb * rows
}
