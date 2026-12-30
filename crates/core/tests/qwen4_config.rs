#![cfg(feature = "qwen4")]
//! Qwen4 config and load-only shape validation tests (Q05).
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_config

use rustllm_core::{
    validate_qwen4_layout, validate_qwen4_shapes, AlignmentPolicy, CoreError, GgufError, GgufFile,
    ModelConfig, Qwen4Config, Qwen4LayoutSummary, SplitGguf, TensorType,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rustllm_qwen4_{}_{}_{}", std::process::id(), tag, n));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

enum Meta {
    Str(String, String),
    U32(String, u32),
    U16(String, u16),
    I32(String, i32),
    F32(String, f32),
    ArrI32(String, Vec<i32>),
    ArrBool(String, Vec<bool>),
    ArrI64(String, Vec<i64>),
}

fn put_meta(out: &mut Vec<u8>, m: &Meta) {
    match m {
        Meta::Str(k, v) => {
            put_str(out, k);
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(out, v);
        }
        Meta::U32(k, v) => {
            put_str(out, k);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        Meta::U16(k, v) => {
            put_str(out, k);
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        Meta::I32(k, v) => {
            put_str(out, k);
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        Meta::F32(k, v) => {
            put_str(out, k);
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        Meta::ArrI32(k, vals) => {
            put_str(out, k);
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Meta::ArrBool(k, vals) => {
            put_str(out, k);
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&7u32.to_le_bytes());
            out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                out.push(*v as u8);
            }
        }
        Meta::ArrI64(k, vals) => {
            put_str(out, k);
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&11u32.to_le_bytes());
            out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}

fn type_size(ty: u32, dims: &[u64]) -> usize {
    let (be, bb): (u64, u64) = match ty {
        0 => (1, 4),   // F32
        8 => (32, 34), // Q8_0
        12 => (256, 144), // Q4_K
        20 => (32, 18), // IQ4_NL
        30 => (1, 2),  // BF16
        other => panic!("unhandled synthetic type {other}"),
    };
    let rows: u64 = dims[1..].iter().product::<u64>().max(1);
    ((dims[0] / be) * bb * rows) as usize
}

fn build_shard(meta: &[Meta], tensors: &[(String, Vec<u64>, u32)], opts: &SmallOpts) -> Vec<u8> {
    let alignment = 32usize;
    let mut offsets = Vec::new();
    let mut cursor = 0usize;
    for (i, (_, dims, ty)) in tensors.iter().enumerate() {
        let len = type_size(*ty, dims);
        let off = if opts.bad_overlap && i == 1 {
            offsets[0]
        } else if opts.bad_misalign && i == 0 {
            8
        } else {
            (cursor + alignment - 1) & !(alignment - 1)
        };
        offsets.push(off);
        cursor = off + len;
    }
    let mut meta_bytes = Vec::new();
    for m in meta {
        put_meta(&mut meta_bytes, m);
    }
    let mut infos = Vec::new();
    for ((name, dims, ty), off) in tensors.iter().zip(&offsets) {
        put_str(&mut infos, name);
        infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            infos.extend_from_slice(&d.to_le_bytes());
        }
        infos.extend_from_slice(&ty.to_le_bytes());
        infos.extend_from_slice(&(*off as u64).to_le_bytes());
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(if opts.bad_magic { b"GGUX" } else { b"GGUF" });
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    buf.extend_from_slice(&meta_bytes);
    buf.extend_from_slice(&infos);
    let data_offset = (buf.len() + alignment - 1) & !(alignment - 1);
    buf.resize(data_offset, 0);
    let max_end = offsets.iter().zip(tensors).map(|(o, (_, d, t))| o + type_size(*t, d)).max().unwrap_or(0);
    buf.resize(data_offset + max_end, 0);
    for (i, ((_, dims, ty), off)) in tensors.iter().zip(&offsets).enumerate() {
        let len = type_size(*ty, dims);
        for j in 0..len {
            buf[data_offset + off + j] = ((j * 13 + i * 7 + 1) & 0xff) as u8;
        }
    }
    if opts.truncate > 0 {
        let keep = buf.len().saturating_sub(opts.truncate);
        buf.truncate(keep);
    }
    buf
}

#[derive(Default, Clone)]
struct SmallOpts {
    bad_magic: bool,
    truncate: usize,
    bad_overlap: bool,
    bad_misalign: bool,
}

fn small_meta() -> Vec<(String, Meta)> {
    vec![
        ("general.architecture".into(), Meta::Str("general.architecture".into(), "qwen4exp".into())),
        ("general.name".into(), Meta::Str("general.name".into(), "qwen4-tiny".into())),
        ("general.file_type".into(), Meta::U32("general.file_type".into(), 15)),
        ("general.alignment".into(), Meta::U32("general.alignment".into(), 32)),
        ("qwen4exp.block_count".into(), Meta::U32("qwen4exp.block_count".into(), 2)),
        ("qwen4exp.context_length".into(), Meta::U32("qwen4exp.context_length".into(), 128)),
        ("qwen4exp.embedding_length".into(), Meta::U32("qwen4exp.embedding_length".into(), 256)),
        ("qwen4exp.attention.head_count".into(), Meta::U32("qwen4exp.attention.head_count".into(), 8)),
        ("qwen4exp.attention.head_count_kv".into(), Meta::U32("qwen4exp.attention.head_count_kv".into(), 1)),
        ("qwen4exp.attention.key_length".into(), Meta::U32("qwen4exp.attention.key_length".into(), 8)),
        ("qwen4exp.attention.value_length".into(), Meta::U32("qwen4exp.attention.value_length".into(), 8)),
        ("qwen4exp.rope.dimension_count".into(), Meta::U32("qwen4exp.rope.dimension_count".into(), 8)),
        ("qwen4exp.rope.dimension_sections".into(), Meta::ArrI32("qwen4exp.rope.dimension_sections".into(), vec![2, 2, 0, 0])),
        ("qwen4exp.rope.freq_base".into(), Meta::F32("qwen4exp.rope.freq_base".into(), 1_000_000.0)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Meta::F32("qwen4exp.attention.layer_norm_rms_epsilon".into(), 1e-6)),
        ("qwen4exp.full_attention_interval".into(), Meta::U32("qwen4exp.full_attention_interval".into(), 2)),
        ("qwen4exp.attention.recurrent_layers".into(), Meta::ArrBool("qwen4exp.attention.recurrent_layers".into(), vec![true, false])),
        ("qwen4exp.attention.compress_ratios".into(), Meta::ArrI32("qwen4exp.attention.compress_ratios".into(), vec![0, 2])),
        ("qwen4exp.expert_count".into(), Meta::U32("qwen4exp.expert_count".into(), 2)),
        ("qwen4exp.expert_used_count".into(), Meta::U32("qwen4exp.expert_used_count".into(), 1)),
        ("qwen4exp.expert_feed_forward_length".into(), Meta::U32("qwen4exp.expert_feed_forward_length".into(), 256)),
        ("qwen4exp.expert_shared_feed_forward_length".into(), Meta::U32("qwen4exp.expert_shared_feed_forward_length".into(), 32)),
        ("qwen4exp.ssm.conv_kernel".into(), Meta::U32("qwen4exp.ssm.conv_kernel".into(), 4)),
        ("qwen4exp.ssm.state_size".into(), Meta::U32("qwen4exp.ssm.state_size".into(), 4)),
        ("qwen4exp.ssm.group_count".into(), Meta::U32("qwen4exp.ssm.group_count".into(), 4)),
        ("qwen4exp.ssm.time_step_rank".into(), Meta::U32("qwen4exp.ssm.time_step_rank".into(), 8)),
        ("qwen4exp.ssm.inner_size".into(), Meta::U32("qwen4exp.ssm.inner_size".into(), 32)),
        ("qwen4exp.hyper_connection.count".into(), Meta::U32("qwen4exp.hyper_connection.count".into(), 2)),
        ("qwen4exp.hyper_connection.low_rank".into(), Meta::U32("qwen4exp.hyper_connection.low_rank".into(), 32)),
        ("qwen4exp.attention.indexer.head_count".into(), Meta::U32("qwen4exp.attention.indexer.head_count".into(), 1)),
        ("qwen4exp.attention.indexer.key_length".into(), Meta::U32("qwen4exp.attention.indexer.key_length".into(), 2)),
        ("qwen4exp.attention.indexer.top_k".into(), Meta::U32("qwen4exp.attention.indexer.top_k".into(), 4)),
        ("qwen4exp.ple.layers".into(), Meta::ArrI32("qwen4exp.ple.layers".into(), vec![0])),
        ("qwen4exp.ple.ngram_size".into(), Meta::U32("qwen4exp.ple.ngram_size".into(), 3)),
        ("qwen4exp.ple.heads_per_ngram".into(), Meta::U32("qwen4exp.ple.heads_per_ngram".into(), 2)),
        ("qwen4exp.ple.conv_kernel".into(), Meta::U32("qwen4exp.ple.conv_kernel".into(), 4)),
        ("qwen4exp.ple.eos_token_id".into(), Meta::U32("qwen4exp.ple.eos_token_id".into(), 2)),
        ("qwen4exp.ple.image_token_id".into(), Meta::U32("qwen4exp.ple.image_token_id".into(), 3)),
        ("qwen4exp.embedding_length_per_layer_input".into(), Meta::U32("qwen4exp.embedding_length_per_layer_input".into(), 64)),
        ("qwen4exp.ple.layer_multipliers".into(), Meta::ArrI64("qwen4exp.ple.layer_multipliers".into(), vec![123, 456, 789])),
        ("qwen4exp.ple.head_offsets".into(), Meta::ArrI64("qwen4exp.ple.head_offsets".into(), vec![0, 101, 204, 311])),
        ("qwen4exp.ple.head_vocab_sizes".into(), Meta::ArrI64("qwen4exp.ple.head_vocab_sizes".into(), vec![101, 103, 107, 109])),
    ]
}

fn small_tensors() -> Vec<(String, Vec<u64>, u32)> {
    let mut t: Vec<(String, Vec<u64>, u32)> = Vec::new();
    let mut add = |name: &str, dims: &[u64], ty: u32| t.push((name.to_string(), dims.to_vec(), ty));
    // Global tensors.
    add("token_embd.weight", &[256, 128], 8);
    add("output.weight", &[256, 128], 8);
    add("output_hc_norm.weight", &[512], 0);
    add("output_hc_down.weight", &[512, 32], 30);
    add("output_hc_up.weight", &[32, 512], 30);
    add("per_layer_token_embd.weight", &[64, 512], 20);
    for layer in 0..2u64 {
        let p = format!("blk.{layer}.");
        // HC and MoE on every layer.
        for (s, dims, ty) in [
            ("hc_attn_norm.weight", vec![512], 0),
            ("hc_ffn_norm.weight", vec![512], 0),
            ("hc_attn_down_inject.weight", vec![512, 34], 8),
            ("hc_ffn_down_inject.weight", vec![512, 34], 30),
            ("hc_attn_up.weight", vec![32, 512], 8),
            ("hc_ffn_up.weight", vec![32, 512], 30),
            ("ffn_gate_inp.weight", vec![256, 2], 0),
            ("ffn_gate_inp_shexp.weight", vec![256], 0),
            ("ffn_gate_exps.weight", vec![256, 256, 2], 12),
            ("ffn_up_exps.weight", vec![256, 256, 2], 12),
            ("ffn_down_exps.weight", vec![256, 256, 2], 12),
            ("ffn_gate_shexp.weight", vec![256, 32], 8),
            ("ffn_up_shexp.weight", vec![256, 32], 8),
            ("ffn_down_shexp.weight", vec![32, 256], 8),
        ] {
            add(&format!("{p}{s}"), &dims, ty);
        }
        if layer == 0 {
            for (s, dims, ty) in [
                ("attn_qkv_gate.weight", vec![256, 96], 8),
                ("ssm_conv1d.weight", vec![4, 64], 0),
                ("ssm_beta_alpha.weight", vec![256, 16], 30),
                ("ssm_a", vec![8], 0),
                ("ssm_dt.bias", vec![8], 0),
                ("ssm_norm.weight", vec![4], 0),
                ("ssm_out.weight", vec![32, 256], 8),
            ] {
                add(&format!("{p}{s}"), &dims, ty);
            }
            for (s, dims, ty) in [
                ("ple_key.weight", vec![256, 512], 8),
                ("ple_value.weight", vec![256, 256], 8),
                ("ple_conv1d.weight", vec![4, 512], 30),
                ("ple_norm_conv.weight", vec![512], 0),
                ("ple_norm_key.weight", vec![512], 0),
                ("ple_norm_query.weight", vec![512], 0),
            ] {
                add(&format!("{p}{s}"), &dims, ty);
            }
        } else {
            for (s, dims, ty) in [
                ("attn_q.weight", vec![256, 128], 8),
                ("attn_k.weight", vec![256, 8], 8),
                ("attn_v.weight", vec![256, 8], 8),
                ("attn_output.weight", vec![64, 256], 8),
                ("attn_q_norm.weight", vec![8], 0),
                ("attn_k_norm.weight", vec![8], 0),
                ("indexer.q_proj.weight", vec![256, 2], 30),
                ("indexer.k_proj.weight", vec![256, 2], 30),
                ("indexer.q_norm.weight", vec![2], 0),
                ("indexer.k_norm.weight", vec![2], 0),
            ] {
                add(&format!("{p}{s}"), &dims, ty);
            }
        }
    }
    t
}

fn shard_meta(full: &[(String, Meta)], no: u16, count: u16, tensors: i32, include_model: bool, tweak: Option<&str>) -> Vec<Meta> {
    let mut out = Vec::new();
    if include_model {
        for (key, meta) in full {
            if tweak == Some("drop_relu") && key == "qwen4exp.ssm.group_count" {
                continue;
            }
            match meta {
                Meta::U32(k, v) if tweak == Some("file_type14") && k == "general.file_type" => {
                    out.push(Meta::U32(k.clone(), 14));
                }
                Meta::Str(k, v) if tweak == Some("wrong_arch") && k == "general.architecture" => {
                    out.push(Meta::Str(k.clone(), "qwen3moe".into()));
                }
                Meta::ArrBool(k, v) if tweak == Some("bad_recurrent") && k == "qwen4exp.attention.recurrent_layers" => {
                    out.push(Meta::ArrBool(k.clone(), vec![true, true]));
                }
                Meta::ArrI32(k, v) if tweak == Some("bad_ratio") && k == "qwen4exp.attention.compress_ratios" => {
                    out.push(Meta::ArrI32(k.clone(), vec![3, 2]));
                }
                other => out.push(match other {
                    Meta::Str(k, v) => Meta::Str(k.clone(), v.clone()),
                    Meta::U32(k, v) => Meta::U32(k.clone(), *v),
                    Meta::U16(k, v) => Meta::U16(k.clone(), *v),
                    Meta::I32(k, v) => Meta::I32(k.clone(), *v),
                    Meta::F32(k, v) => Meta::F32(k.clone(), *v),
                    Meta::ArrI32(k, v) => Meta::ArrI32(k.clone(), v.clone()),
                    Meta::ArrBool(k, v) => Meta::ArrBool(k.clone(), v.clone()),
                    Meta::ArrI64(k, v) => Meta::ArrI64(k.clone(), v.clone()),
                }),
            }
        }
    }
    out.push(Meta::U16("split.no".into(), no));
    out.push(Meta::U16("split.count".into(), count));
    out.push(Meta::I32("split.tensors.count".into(), tensors));
    out
}

fn write_split(
    dir: &Path,
    tag: &str,
    tensors: &[(String, Vec<u64>, u32)],
    tweak: Option<&str>,
    opts: SmallOpts,
    bad_shard: bool,
) -> (PathBuf, PathBuf) {
    let full = small_meta();
    let m0 = shard_meta(&full, 0, 2, tensors.len() as i32, true, tweak);
    let m1 = shard_meta(&full, 1, 2, tensors.len() as i32, false, None);
    let p0 = dir.join(format!("{tag}-00001-of-00002.gguf"));
    let p1 = dir.join(format!("{tag}-00002-of-00002.gguf"));
    fs::write(&p0, build_shard(&m0, &[], &SmallOpts::default())).unwrap();
    fs::write(&p1, build_shard(&m1, tensors, &if bad_shard { opts } else { SmallOpts::default() })).unwrap();
    (p0, p1)
}

#[test]
fn tiny_synthetic_qwen4_config_and_layout_validate() {
    let dir = tmp_dir("tiny");
    let tensors = small_tensors();
    assert_eq!(tensors.len(), 57);
    let (p0, p1) = write_split(&dir, "tiny", &tensors, None, SmallOpts::default(), false);
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    assert_eq!(cfg.n_layers, 2);
    assert_eq!(cfg.n_embd, 256);
    assert_eq!(cfg.n_vocab, 128);
    assert_eq!(cfg.ple_padded_rows, 512);
    assert_eq!(cfg.ple_layers, vec![0]);
    assert_eq!(cfg.indexer_compress_ratio, 2);
    let summary: Qwen4LayoutSummary = validate_qwen4_layout(&cfg, &split).unwrap();
    assert_eq!(summary.tensor_count, 57);
    assert!(summary.total_bytes > 0);
    // Generic ModelConfig must reject qwen4exp explicitly instead of aliasing.
    let err = ModelConfig::from_gguf(split.primary()).unwrap_err();
    assert!(matches!(err, CoreError::Unsupported(ref m) if m.contains("qwen4exp")));
    // Unified file validation also works.
    let g = GgufFile::open(&p0, AlignmentPolicy::Gguf).unwrap();
    assert_eq!(g.get_str("general.architecture").unwrap(), "qwen4exp");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unsupported_configurations_fail_clearly() {
    let dir = tmp_dir("badcfg");
    let tensors = small_tensors();
    for (tag, tweak, expect_unsupported) in [
        ("wrong_arch", Some("wrong_arch"), false),
        ("file_type14", Some("file_type14"), true),
        ("bad_recurrent", Some("bad_recurrent"), true),
        ("bad_ratio", Some("bad_ratio"), false),
        ("drop_relu", Some("drop_relu"), false),
    ] {
        let (p0, p1) = write_split(&dir, tag, &tensors, tweak, SmallOpts::default(), false);
        let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
        let err = Qwen4Config::from_shards(&split).unwrap_err();
        match err {
            CoreError::Unsupported(m) => assert!(expect_unsupported, "{tag}: unexpected Unsupported: {m}"),
            CoreError::Config(m) => assert!(!expect_unsupported, "{tag}: unexpected Config: {m}"),
            other => panic!("{tag}: unexpected error {other:?}"),
        }
    }
    // Missing key (group_count) is not a ratio condition; it is handled by the drop_relu case above.
    // Wrong tensor shape.
    let mut bad = tensors.clone();
    bad[0].1 = vec![256, 64];
    let (p0, p1) = write_split(&dir, "bad_shape", &bad, None, SmallOpts::default(), false);
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    assert!(matches!(validate_qwen4_layout(&cfg, &split), Err(CoreError::Config(m)) if m.contains("dims")));
    // Wrong tensor type.
    let mut bad = tensors.clone();
    bad[0].2 = 30; // BF16 instead of Q8_0
    let (p0, p1) = write_split(&dir, "bad_type", &bad, None, SmallOpts::default(), false);
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    assert!(matches!(validate_qwen4_layout(&cfg, &split), Err(CoreError::Unsupported(m)) if m.contains("type")));
    // Missing required tensor (count mismatch).
    let mut bad = tensors.clone();
    bad.pop();
    let (p0, p1) = write_split(&dir, "missing", &bad, None, SmallOpts::default(), false);
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    assert!(matches!(validate_qwen4_layout(&cfg, &split), Err(CoreError::Config(m)) if m.contains("expected 57")));
    // Corrupt/truncated shard is rejected by the split loader before config.
    let (p0, p1) = write_split(&dir, "corrupt", &tensors, None, SmallOpts { truncate: 8, ..SmallOpts::default() }, true);
    assert!(SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).is_err());
    let (p0, p1) = write_split(&dir, "magic", &tensors, None, SmallOpts { bad_magic: true, ..SmallOpts::default() }, true);
    assert!(matches!(SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf), Err(GgufError::InvalidMagic)));
    let _ = fs::remove_dir_all(&dir);
}

fn real_reference_config() -> Qwen4Config {
    let mut recurrent = Vec::new();
    let mut compress = Vec::new();
    for i in 0..40 {
        let full = (i + 1) % 4 == 0;
        recurrent.push(!full);
        compress.push(if full { 4 } else { 0 });
    }
    Qwen4Config {
        n_layers: 40,
        n_embd: 2048,
        n_ctx_train: 1_048_576,
        n_vocab: 248_320,
        head_count: 16,
        head_count_kv: 2,
        head_dim: 256,
        q_dim: 4096,
        kv_dim: 512,
        rope_dim: 64,
        rope_sections: vec![11, 11, 10, 0],
        rope_theta: 10_000_000.0,
        rms_eps: 1e-6,
        full_attention_interval: 4,
        recurrent_layers: recurrent,
        compress_ratios: compress,
        indexer_compress_ratio: 4,
        expert_count: 256,
        expert_used_count: 8,
        expert_ff_exp: 512,
        expert_ff_shexp: 512,
        linear_key_heads: 16,
        linear_value_heads: 32,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_conv_kernel: 4,
        key_dim: 2048,
        value_dim: 4096,
        conv_dim: 8192,
        ssm_inner_size: 4096,
        ssm_group_count: 16,
        ssm_time_step_rank: 32,
        ssm_state_size: 128,
        hc_count: 4,
        hc_lowrank: 256,
        hc_dim: 8192,
        indexer_heads: 4,
        indexer_head_dim: 128,
        indexer_top_k: 2048,
        indexer_kv_heads: 1,
        ple_layers: vec![1],
        ngram_size: 3,
        heads_per_ngram: 8,
        ple_conv_kernel: 4,
        ple_eos_token_id: 248_044,
        ple_image_token_id: 248_056,
        ple_head_dim: 128,
        ple_embed_dim: 2048,
        ple_offsets: vec![0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747],
        ple_vocab_sizes: vec![10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339],
        ple_multipliers: vec![23703573157769, 20109073645365, 8052911324071],
        ple_padded_rows: 160003584,
        file_type: 15,
    }
}

#[test]
fn real_qwen4_inventory_passes_shape_validation() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/qwen4_inventory_shapes.tsv");
    let text = fs::read_to_string(&path).expect("read real inventory shape fixture");
    let tensors: Vec<(String, Vec<u64>, TensorType)> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 3, "bad shape fixture line: {line}");
            let dims = cols[1].split(',').map(|d| d.parse::<u64>().unwrap()).collect();
            let ty = TensorType::from_ggml_id(cols[2].parse::<u32>().unwrap());
            (cols[0].to_string(), dims, ty)
        })
        .collect();
    assert_eq!(tensors.len(), 882);
    let cfg = real_reference_config();
    let summary = validate_qwen4_shapes(&cfg, tensors).unwrap();
    assert_eq!(summary.tensor_count, 882);
    assert_eq!(summary.total_bytes, 32_886_833_664);
}
