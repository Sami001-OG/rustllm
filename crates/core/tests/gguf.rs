//! Synthetic GGUF v3 files exercise the parser's bounds, alignment and
//! zero-copy typed-view guarantees without needing any model download.

use rustllm_core::{AlignmentPolicy, GgufError, GgufFile, TensorType, ValueType};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("rustllm_gguf_{}_{}_{}.gguf", std::process::id(), tag, n))
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn kv_key(out: &mut Vec<u8>, key: &str, ty: u32) {
    put_str(out, key);
    out.extend_from_slice(&ty.to_le_bytes());
}

fn kv_u32(out: &mut Vec<u8>, key: &str, v: u32) {
    kv_key(out, key, 4);
    out.extend_from_slice(&v.to_le_bytes());
}

fn kv_bool(out: &mut Vec<u8>, key: &str, v: bool) {
    kv_key(out, key, 7);
    out.push(v as u8);
}

fn kv_str(out: &mut Vec<u8>, key: &str, v: &str) {
    kv_key(out, key, 8);
    put_str(out, v);
}

fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[&str]) {
    kv_key(out, key, 9);
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        put_str(out, v);
    }
}

fn kv_i32_array(out: &mut Vec<u8>, key: &str, vals: &[i32]) {
    kv_key(out, key, 9);
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn kv_f32(out: &mut Vec<u8>, key: &str, v: f32) {
    kv_key(out, key, 6);
    out.extend_from_slice(&v.to_le_bytes());
}

struct Spec {
    alignment: u32,
    filler_len: usize,
    bad_magic: bool,
    version: u32,
    misaligned_offset: bool,
    unknown_type: bool,
    truncate_data: usize,
    overlap: bool,
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            alignment: 64,
            filler_len: 0,
            bad_magic: false,
            version: 3,
            misaligned_offset: false,
            unknown_type: false,
            truncate_data: 0,
            overlap: false,
        }
    }
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

fn build_gguf(spec: &Spec) -> Vec<u8> {
    // (name, dims, type id, relative offset, byte length)
    let mut tensors: Vec<(&str, Vec<u64>, u32, usize, usize)> = vec![
        ("t.f32", vec![4], 0, 0, 16),
        ("t.q4_0", vec![32], 2, 64, 18),
        ("t.q8_0", vec![64], 8, 128, 68),
        ("t.q4_k", vec![256], 12, 256, 144),
        ("t.q6_k", vec![256], 14, 512, 210),
        ("t.q8_k", vec![256], 15, 768, 292),
    ];
    if spec.misaligned_offset {
        // Move t.f32 to offset 32: legal for 32-byte GGUF alignment but not 64.
        tensors[0].3 = 32;
    }
    if spec.unknown_type {
        tensors[1].2 = 99;
    }
    if spec.overlap {
        // t.q8_0 starts at 128 and spans 68 bytes (ends at 196); move t.q6_k
        // to 192 so its first 4 bytes overlap the tail of t.q8_0 while the
        // offset remains 64-byte aligned.
        tensors[4].3 = 192;
    }
    // Offset 32 tensor needs a 32-byte alignment for the valid-GGUF case.
    let effective_alignment = if spec.misaligned_offset { 32 } else { spec.alignment };

    let mut meta = Vec::new();
    kv_str(&mut meta, "general.architecture", "llama");
    if spec.filler_len > 0 {
        kv_str(&mut meta, "test.filler", &"x".repeat(spec.filler_len));
    }
    kv_u32(&mut meta, "general.alignment", spec.alignment);
    kv_str(&mut meta, "general.name", "synthetic-model");
    kv_bool(&mut meta, "test.flag", true);
    kv_f32(&mut meta, "test.eps", 1e-5);
    kv_str_array(&mut meta, "test.words", &["alpha", "beta", "gamma"]);
    kv_i32_array(&mut meta, "test.ints", &[-3, 0, 7, 42]);

    let mut infos = Vec::new();
    for (name, dims, ty, offset, _) in &tensors {
        put_str(&mut infos, name);
        infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            infos.extend_from_slice(&d.to_le_bytes());
        }
        infos.extend_from_slice(&ty.to_le_bytes());
        infos.extend_from_slice(&(*offset as u64).to_le_bytes());
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(if spec.bad_magic { b"GGUX" } else { b"GGUF" });
    buf.extend_from_slice(&spec.version.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    // metadata KV count: 7 (or 8 with filler)
    let kv_count = if spec.filler_len > 0 { 8u64 } else { 7u64 };
    buf.extend_from_slice(&kv_count.to_le_bytes());
    buf.extend_from_slice(&meta);
    buf.extend_from_slice(&infos);
    let header_end = buf.len();
    let data_offset = align_up(header_end, effective_alignment.max(32) as usize);
    buf.resize(data_offset, 0);

    let max_end = tensors.iter().map(|t| t.3 + t.4).max().unwrap();
    let data_start = buf.len();
    buf.resize(data_start + max_end, 0);
    let d = &mut buf[data_start..];
    // F32 values.
    let f32s: [f32; 4] = [1.5, -2.0, 3.25, 0.0];
    for (i, v) in f32s.iter().enumerate() {
        d[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    // Deterministic non-zero bytes for quantized tensors.
    for (ti, t) in tensors.iter().enumerate() {
        if ti >= 1 {
            for (j, b) in d[t.3..t.3 + t.4].iter_mut().enumerate() {
                *b = ((j * 37 + ti * 11 + 1) & 0xff) as u8;
            }
        }
    }
    if spec.truncate_data > 0 {
        let len = buf.len() - spec.truncate_data;
        buf.truncate(len);
    }
    buf
}

fn write_tmp(tag: &str, bytes: &[u8]) -> PathBuf {
    let path = tmp_path(tag);
    fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn valid_gguf_metadata_and_zero_copy_typed_views() {
    let spec = Spec::default();
    let path = write_tmp("valid", &build_gguf(&spec));
    let gguf = GgufFile::open(&path, AlignmentPolicy::Gguf).unwrap();
    let _ = fs::remove_file(&path);

    assert_eq!(gguf.version(), 3);
    assert_eq!(gguf.alignment(), 64);
    assert_eq!(gguf.data_offset() % 64, 0);
    assert!(gguf.is_cacheline_aligned());
    assert_eq!(gguf.tensor_infos().len(), 6);

    // Metadata scalar / array accessors.
    assert_eq!(gguf.get_str("general.architecture").unwrap(), "llama");
    assert_eq!(gguf.get_u32("general.alignment").unwrap(), 64);
    assert_eq!(gguf.get_u64("general.alignment").unwrap(), 64);
    assert!(gguf.get_bool("test.flag").unwrap());
    assert!((gguf.get_f32("test.eps").unwrap() - 1e-5).abs() < 1e-9);
    assert_eq!(gguf.get_str_array("test.words").unwrap(), vec!["alpha", "beta", "gamma"]);
    assert_eq!(gguf.get_i64_array("test.ints").unwrap(), vec![-3, 0, 7, 42]);
    assert_eq!(gguf.array_len("test.words"), Some(3));
    assert_eq!(gguf.get_str_array_elem("test.words", 2).unwrap(), "gamma");
    assert_eq!(gguf.value_type("test.flag"), Some(ValueType::Bool));
    assert!(matches!(gguf.get_u32("test.words"), Err(GgufError::WrongType { .. })));
    assert!(matches!(gguf.get_str("missing.key"), Err(GgufError::MissingKey(_))));

    // Zero-copy: every tensor's typed slice points inside the mapping.
    let base = gguf.base_addr();
    let end = base + gguf.bytes().len();
    let t = gguf.tensor("t.f32").unwrap();
    assert_eq!(t.ty(), TensorType::F32);
    assert_eq!(t.dims(), &[4u64]);
    let vals = t.as_f32().unwrap();
    assert_eq!(vals, &[1.5, -2.0, 3.25, 0.0]);
    let ptr = vals.as_ptr() as usize;
    assert!(ptr >= base && ptr + vals.len() * 4 <= end);
    assert_eq!(t.address_mod64(), 0);
    assert!(t.is_cacheline_aligned());

    assert_eq!(t.file_offset(), gguf.data_offset() + t.info().rel_offset);

    let q4 = gguf.tensor("t.q4_0").unwrap();
    assert_eq!(q4.ty(), TensorType::Q4_0);
    assert_eq!(q4.as_q4_0().unwrap().len(), 1);
    assert!(matches!(q4.as_q8_0(), Err(rustllm_core::TensorError::TypeMismatch { .. })));

    let q8 = gguf.tensor("t.q8_0").unwrap();
    assert_eq!(q8.as_q8_0().unwrap().len(), 2);
    assert_eq!(q8.n_elements(), 64);
    let q4k = gguf.tensor("t.q4_k").unwrap();
    assert_eq!(q4k.as_q4_k().unwrap().len(), 1);
    let q6k = gguf.tensor("t.q6_k").unwrap();
    assert_eq!(q6k.as_q6_k().unwrap().len(), 1);

    // Strict 64-byte mode accepts this file.
    let path = write_tmp("valid_strict", &build_gguf(&spec));
    let strict = GgufFile::open(&path, AlignmentPolicy::Require64).unwrap();
    let _ = fs::remove_file(&path);
    assert!(strict.is_cacheline_aligned());
}

fn find_filler_for_alignment(alignment: u32, misaligned: bool, want_mod: usize) -> Spec {
    for filler in 0..256usize {
        let spec = Spec {
            alignment,
            filler_len: filler,
            misaligned_offset: misaligned,
            ..Default::default()
        };
        let bytes = build_gguf(&spec);
        let p = tmp_path("probe");
        fs::write(&p, &bytes).unwrap();
        let off = GgufFile::open(&p, AlignmentPolicy::Gguf).ok().map(|g| g.data_offset());
        let _ = fs::remove_file(&p);
        if let Some(off) = off {
            if off % 64 == want_mod {
                return spec;
            }
        }
    }
    panic!("could not find filler length for alignment mod {want_mod}");
}

#[test]
fn strict64_rejects_32byte_data_section_but_gguf_policy_accepts() {
    let spec = find_filler_for_alignment(32, false, 32);
    let path = write_tmp("align32", &build_gguf(&spec));
    let gguf = GgufFile::open(&path, AlignmentPolicy::Gguf).unwrap();
    assert_eq!(gguf.data_offset() % 64, 32);
    assert!(!gguf.is_cacheline_aligned());
    // Tensor relative offsets are 64-aligned, but the base is 32 mod 64.
    assert_eq!(gguf.tensor("t.f32").unwrap().address_mod64(), 32);
    drop(gguf);
    let err = match GgufFile::open(&path, AlignmentPolicy::Require64) {
        Err(e) => e,
        Ok(_) => panic!("Require64 unexpectedly accepted a 32-byte data section"),
    };
    assert!(matches!(err, GgufError::MisalignedDataSection { offset, required: 64 } if offset % 64 == 32));
    let _ = fs::remove_file(&path);
}

#[test]
fn strict64_rejects_tensor_offset_not_multiple_of_64() {
    // Base is 64-aligned, declared alignment 32, one tensor at offset 32.
    let spec = find_filler_for_alignment(32, true, 0);
    let path = write_tmp("tensor_misalign", &build_gguf(&spec));
    let gguf = GgufFile::open(&path, AlignmentPolicy::Gguf).unwrap();
    assert_eq!(gguf.data_offset() % 64, 0);
    assert!(!gguf.is_cacheline_aligned());
    let err = match GgufFile::open(&path, AlignmentPolicy::Require64) {
        Err(e) => e,
        Ok(_) => panic!("Require64 unexpectedly accepted a 32-byte tensor offset"),
    };
    match err {
        GgufError::MisalignedTensor { name, offset, required, .. } => {
            assert_eq!(name, "t.f32");
            assert_eq!(offset, 32);
            assert_eq!(required, 64);
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let _ = fs::remove_file(&path);
}

#[test]
fn rejects_bad_magic_and_versions() {
    let p = write_tmp("magic", &build_gguf(&Spec { bad_magic: true, ..Default::default() }));
    assert!(matches!(GgufFile::open(&p, AlignmentPolicy::Gguf), Err(GgufError::InvalidMagic)));
    let _ = fs::remove_file(&p);

    for v in [0u32, 1, 2, 4] {
        let p = write_tmp("version", &build_gguf(&Spec { version: v, ..Default::default() }));
        assert!(matches!(
            GgufFile::open(&p, AlignmentPolicy::Gguf),
            Err(GgufError::UnsupportedVersion(x)) if x == v
        ));
        let _ = fs::remove_file(&p);
    }
}

#[test]
fn rejects_out_of_bounds_and_truncated_files() {
    // Header says tensors exist, data is truncated by 10 bytes.
    let p = write_tmp("trunc", &build_gguf(&Spec { truncate_data: 10, ..Default::default() }));
    assert!(matches!(
        GgufFile::open(&p, AlignmentPolicy::Gguf),
        Err(GgufError::TensorOutOfBounds { .. })
    ));
    let _ = fs::remove_file(&p);

    // Truncate in the middle of the metadata.
    let full = build_gguf(&Spec::default());
    let p = write_tmp("trunc_hdr", &full[..40]);
    assert!(matches!(
        GgufFile::open(&p, AlignmentPolicy::Gguf),
        Err(GgufError::UnexpectedEof { .. })
            | Err(GgufError::InvalidUtf8 { .. })
            | Err(GgufError::StringTooLong { .. })
            | Err(GgufError::InvalidTensorShape { .. })
    ));
    let _ = fs::remove_file(&p);
}

#[test]
fn rejects_bad_alignment_and_unknown_tensor_type() {
    let p = write_tmp("bad_align", &build_gguf(&Spec { alignment: 48, ..Default::default() }));
    assert!(matches!(
        GgufFile::open(&p, AlignmentPolicy::Gguf),
        Err(GgufError::InvalidAlignmentPolicy { alignment: 48, .. })
    ));
    let _ = fs::remove_file(&p);

    let p = write_tmp("unknown_type", &build_gguf(&Spec { unknown_type: true, ..Default::default() }));
    assert!(matches!(
        GgufFile::open(&p, AlignmentPolicy::Gguf),
        Err(GgufError::UnsupportedTensorType { type_id: 99, .. })
    ));
    let _ = fs::remove_file(&p);
}

#[test]
fn rejects_overlapping_tensor_ranges() {
    let p = write_tmp("overlap", &build_gguf(&Spec { overlap: true, ..Default::default() }));
    match GgufFile::open(&p, AlignmentPolicy::Gguf) {
        Err(GgufError::OverlappingTensors { first, second, .. }) => {
            assert!(first == "t.q8_0" || second == "t.q8_0");
            assert!(first == "t.q6_k" || second == "t.q6_k");
        }
        other => panic!("expected OverlappingTensors, got {:?}", other.err()),
    }
    let _ = fs::remove_file(&p);
}

#[test]
fn rejects_header_counts_exceeding_file_size() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x46554747u32.to_le_bytes());
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&100_000u64.to_le_bytes()); // tensor_count
    bytes.extend_from_slice(&100_000u64.to_le_bytes()); // kv_count
    let p = write_tmp("huge_counts", &bytes);
    assert!(matches!(
        GgufFile::open(&p, AlignmentPolicy::Gguf),
        Err(GgufError::InvalidTensorShape { .. })
    ));
    let _ = fs::remove_file(&p);
}

/// Build a tiny valid Llama GGUF with configurable RoPE scaling metadata and a
/// single F32 token_embd.weight tensor so ModelConfig::from_gguf can parse it.
fn minimal_llama_gguf(extra_kv: &[(&str, &str)]) -> Vec<u8> {
    let mut meta = Vec::new();
    let mut add_kv = |key: &str, ty: u32, val: &[u8]| {
        put_str(&mut meta, key);
        meta.extend_from_slice(&ty.to_le_bytes());
        meta.extend_from_slice(val);
    };
    add_kv("general.architecture", 8, &{
        let mut b = Vec::new();
        put_str(&mut b, "llama");
        b
    });
    add_kv("llama.block_count", 4, &1u32.to_le_bytes());
    add_kv("llama.embedding_length", 4, &16u32.to_le_bytes());
    add_kv("llama.feed_forward_length", 4, &32u32.to_le_bytes());
    add_kv("llama.attention.head_count", 4, &2u32.to_le_bytes());
    add_kv("llama.attention.head_count_kv", 4, &1u32.to_le_bytes());
    add_kv("llama.rope.dimension_count", 4, &8u32.to_le_bytes());
    add_kv("llama.rope.freq_base", 6, &10_000.0f32.to_le_bytes());
    add_kv("llama.context_length", 4, &128u32.to_le_bytes());
    for (k, v) in extra_kv {
        // Only string and F32 values are needed by the tests below.
        if let Ok(f) = v.parse::<f32>() {
            if *v != "0" || k.contains("ctx") || k.contains("length") {
                if f.is_finite() && v.contains('.') {
                    add_kv(k, 6, &f.to_le_bytes());
                    continue;
                }
            }
        }
        if let Ok(u) = v.parse::<u32>() {
            // Context lengths are U32 metadata in GGUF.
            if k.contains("original_context_length") {
                add_kv(k, 4, &u.to_le_bytes());
                continue;
            }
        }
        let mut b = Vec::new();
        put_str(&mut b, v);
        add_kv(k, 8, &b);
    }
    let mut infos = Vec::new();
    put_str(&mut infos, "token_embd.weight");
    infos.extend_from_slice(&2u32.to_le_bytes());
    infos.extend_from_slice(&16u64.to_le_bytes());
    infos.extend_from_slice(&32u64.to_le_bytes());
    infos.extend_from_slice(&0u32.to_le_bytes());
    infos.extend_from_slice(&0u64.to_le_bytes());
    let kv_count = 9u64 + extra_kv.len() as u64;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());
    buf.extend_from_slice(&meta);
    buf.extend_from_slice(&infos);
    let data_offset = align_up(buf.len(), 32);
    buf.resize(data_offset, 0);
    buf.resize(data_offset + 16 * 32 * 4, 0);
    buf
}

#[test]
fn parses_yarn_and_llama3_rope_config() {
    use rustllm_core::ModelConfig;
    let bytes = minimal_llama_gguf(&[
        ("llama.rope.scaling.type", "yarn"),
        ("llama.rope.scaling.factor", "4.0"),
        ("llama.rope.scaling.original_context_length", "128"),
        ("llama.rope.scaling.yarn_beta_fast", "16.0"),
        ("llama.rope.scaling.yarn_beta_slow", "2.0"),
    ]);
    let p = write_tmp("yarn_cfg", &bytes);
    let gguf = GgufFile::open(&p, AlignmentPolicy::Gguf).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let _ = fs::remove_file(&p);
    assert!((cfg.rope_freq_scale - 0.25).abs() < 1e-7);
    let y = cfg.rope_yarn.as_ref().expect("yarn params");
    assert_eq!(y.factor, 4.0);
    assert_eq!(y.orig_ctx, 128);
    assert_eq!(y.beta_fast, 16.0);
    assert_eq!(y.beta_slow, 2.0);
    assert_eq!(y.ext_factor, 1.0);
    // mscale = 0.1 * ln(4) + 1
    let expected = 0.1 * 4.0f32.ln() + 1.0;
    assert!((cfg.rope_attn_factor - expected).abs() < 1e-6, "{}", cfg.rope_attn_factor);

    // Bad factor is rejected.
    let bytes = minimal_llama_gguf(&[
        ("llama.rope.scaling.type", "yarn"),
        ("llama.rope.scaling.factor", "0.0"),
    ]);
    let p = write_tmp("yarn_bad", &bytes);
    let gguf = GgufFile::open(&p, AlignmentPolicy::Gguf).unwrap();
    assert!(ModelConfig::from_gguf(&gguf).is_err());
    let _ = fs::remove_file(&p);

    // Linear scaling with the legacy `rope.scale_linear` alias.
    let bytes = minimal_llama_gguf(&[
        ("llama.rope.scaling.type", "linear"),
        ("llama.rope.scale_linear", "2.0"),
    ]);
    let p = write_tmp("linear_alias", &bytes);
    let gguf = GgufFile::open(&p, AlignmentPolicy::Gguf).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert!((cfg.rope_freq_scale - 0.5).abs() < 1e-7);
    assert!(cfg.rope_yarn.is_none());
    let _ = fs::remove_file(&p);
}
