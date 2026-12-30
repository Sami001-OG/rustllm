#![cfg(feature = "split-gguf")]
//! Synthetic split-GGUF tests (Q04): zero-copy tensor lookup across shards.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features split-gguf --test split_gguf

use rustllm_core::{AlignmentPolicy, GgufError, GgufFile, SplitGguf, TensorType};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustllm_split_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

enum Meta {
    Str(&'static str, String),
    U16(&'static str, u16),
    I32(&'static str, i32),
    U32(&'static str, u32),
}

fn put_meta(out: &mut Vec<u8>, meta: &Meta) {
    match meta {
        Meta::Str(k, v) => {
            put_str(out, k);
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(out, v);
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
        Meta::U32(k, v) => {
            put_str(out, k);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

#[derive(Clone)]
struct TensorSpec {
    name: &'static str,
    dims: Vec<u64>,
    ty: u32,
    data: Vec<u8>,
    offset_override: Option<usize>,
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 37 + seed as usize * 11 + 1) & 0xff) as u8)
        .collect()
}

fn standard_tensors() -> Vec<TensorSpec> {
    let f32s: [f32; 8] = [1.5, -2.0, 3.25, 0.0, 5.5, -6.0, 7.125, 8.0];
    let data: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
    vec![
        TensorSpec {
            name: "token_embd.weight",
            dims: vec![4, 2],
            ty: 0, // F32
            data,
            offset_override: None,
        },
        TensorSpec {
            name: "blk.0.attn_q.weight",
            dims: vec![32, 1],
            ty: 8, // Q8_0
            data: pattern(34, 3),
            offset_override: None,
        },
        TensorSpec {
            name: "per_layer_token_embd.weight",
            dims: vec![32, 2],
            ty: 20, // IQ4_NL
            data: pattern(36, 5),
            offset_override: None,
        },
        TensorSpec {
            name: "blk.0.ffn_gate_exps.weight",
            dims: vec![256, 1],
            ty: 12, // Q4_K
            data: pattern(144, 7),
            offset_override: None,
        },
    ]
}

fn full_meta(no: u16, count: u16, tensors: i32) -> Vec<Meta> {
    vec![
        Meta::Str("general.architecture", "qwen4exp".into()),
        Meta::Str("general.name", "split-synthetic".into()),
        Meta::U32("general.alignment", 32),
        Meta::U16("split.no", no),
        Meta::U16("split.count", count),
        Meta::I32("split.tensors.count", tensors),
    ]
}

fn tail_meta(no: u16, count: u16, tensors: i32) -> Vec<Meta> {
    vec![
        Meta::U16("split.no", no),
        Meta::U16("split.count", count),
        Meta::I32("split.tensors.count", tensors),
    ]
}

fn plain_meta() -> Vec<Meta> {
    vec![
        Meta::Str("general.architecture", "qwen4exp".into()),
        Meta::Str("general.name", "split-synthetic".into()),
        Meta::U32("general.alignment", 32),
    ]
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

#[derive(Clone)]
struct BuildOpts {
    alignment: u32,
    bad_magic: bool,
    truncate_data: usize,
}

impl Default for BuildOpts {
    fn default() -> Self {
        Self {
            alignment: 32,
            bad_magic: false,
            truncate_data: 0,
        }
    }
}

fn build_gguf(meta: &[Meta], tensors: &[TensorSpec], opts: &BuildOpts) -> Vec<u8> {
    let alignment = opts.alignment.max(1) as usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor = 0usize;
    for t in tensors {
        let off = t
            .offset_override
            .unwrap_or_else(|| align_up(cursor, alignment));
        offsets.push(off);
        cursor = off + t.data.len();
    }
    let mut meta_bytes = Vec::new();
    for m in meta {
        put_meta(&mut meta_bytes, m);
    }
    let mut infos = Vec::new();
    for (t, off) in tensors.iter().zip(&offsets) {
        put_str(&mut infos, t.name);
        infos.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            infos.extend_from_slice(&d.to_le_bytes());
        }
        infos.extend_from_slice(&t.ty.to_le_bytes());
        infos.extend_from_slice(&(*off as u64).to_le_bytes());
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(if opts.bad_magic { b"GGUX" } else { b"GGUF" });
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    buf.extend_from_slice(&meta_bytes);
    buf.extend_from_slice(&infos);
    let data_offset = align_up(buf.len(), alignment);
    buf.resize(data_offset, 0);
    let data_len = offsets
        .iter()
        .zip(tensors)
        .map(|(off, t)| off + t.data.len())
        .max()
        .unwrap_or(0);
    buf.resize(data_offset + data_len, 0);
    for (t, off) in tensors.iter().zip(&offsets) {
        let start = data_offset + off;
        buf[start..start + t.data.len()].copy_from_slice(&t.data);
    }
    if opts.truncate_data > 0 {
        let keep = buf.len().saturating_sub(opts.truncate_data);
        buf.truncate(keep);
    }
    buf
}

fn names() -> [&'static str; 4] {
    [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "per_layer_token_embd.weight",
        "blk.0.ffn_gate_exps.weight",
    ]
}

#[test]
fn single_file_keeps_gguf_file_behavior() {
    let dir = tmp_dir("single");
    let bytes = build_gguf(&plain_meta(), &standard_tensors(), &BuildOpts::default());
    let path = write_file(&dir, "plain.gguf", &bytes);
    let single = GgufFile::open(&path, AlignmentPolicy::Gguf).unwrap();
    let split = SplitGguf::open(&[&path], AlignmentPolicy::Gguf).unwrap();
    let discovered = SplitGguf::open_first(&path, AlignmentPolicy::Gguf).unwrap();
    assert_eq!(split.shard_count(), 1);
    assert_eq!(discovered.shard_count(), 1);
    assert!(!split.is_split());
    assert!(!discovered.is_split());
    assert_eq!(split.tensor_count(), 4);
    assert_eq!(
        split.primary().get_str("general.architecture").unwrap(),
        "qwen4exp"
    );
    for name in names() {
        let a = single.tensor(name).unwrap();
        let b = split.tensor(name).unwrap();
        assert_eq!(a.name(), b.name());
        assert_eq!(a.dims(), b.dims());
        assert_eq!(a.ty(), b.ty());
        assert_eq!(a.byte_len(), b.byte_len());
        assert_eq!(a.data(), b.data());
        let loc = b.location();
        assert_eq!(loc.shard, 0);
        assert_eq!(loc.offset, a.file_offset());
        assert_eq!(loc.len, a.byte_len());
        assert_eq!(loc.rel_offset, a.info().rel_offset);
        assert_eq!(split.tensor_location(name), Some(loc));
    }
    let emb = split.tensor("token_embd.weight").unwrap();
    // Deref<Target = TensorView> forwards typed zero-copy views.
    assert_eq!(
        emb.as_f32().unwrap(),
        &[1.5, -2.0, 3.25, 0.0, 5.5, -6.0, 7.125, 8.0]
    );
    assert_eq!(
        split
            .tensor("blk.0.ffn_gate_exps.weight")
            .unwrap()
            .as_q4_k()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        split
            .tensor("per_layer_token_embd.weight")
            .unwrap()
            .as_iq4_nl()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        split
            .tensor("blk.0.attn_q.weight")
            .unwrap()
            .as_q8_0()
            .unwrap()
            .len(),
        1
    );
    assert!(split.tensor("does-not-exist").is_none());
    assert!(split.tensor_location("does-not-exist").is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn two_shards_reproduce_single_file_lookup_and_zero_copy() {
    let dir = tmp_dir("two");
    let single_bytes = build_gguf(&plain_meta(), &standard_tensors(), &BuildOpts::default());
    let single_path = write_file(&dir, "single.gguf", &single_bytes);
    let shard0 = write_file(
        &dir,
        "split-synthetic-00001-of-00002.gguf",
        &build_gguf(&full_meta(0, 2, 4), &[], &BuildOpts::default()),
    );
    let shard1 = write_file(
        &dir,
        "split-synthetic-00002-of-00002.gguf",
        &build_gguf(&tail_meta(1, 2, 4), &standard_tensors(), &BuildOpts::default()),
    );
    let single = GgufFile::open(&single_path, AlignmentPolicy::Gguf).unwrap();
    let split = SplitGguf::open(&[&shard0, &shard1], AlignmentPolicy::Gguf).unwrap();
    assert_eq!(split.shard_count(), 2);
    assert!(split.is_split());
    assert_eq!(split.tensor_count(), 4);
    assert_eq!(split.shard(0).unwrap().tensor_infos().len(), 0);
    assert_eq!(split.shard(1).unwrap().tensor_infos().len(), 4);
    assert_eq!(
        split.primary().get_u64("split.tensors.count").unwrap(),
        4
    );
    assert_eq!(
        split.tensors().map(|v| v.name()).collect::<Vec<_>>(),
        names()
    );
    for name in names() {
        let expected = single.tensor(name).unwrap();
        let view = split.tensor(name).unwrap();
        assert_eq!(view.name(), expected.name());
        assert_eq!(view.dims(), expected.dims());
        assert_eq!(view.ty(), expected.ty());
        assert_eq!(view.byte_len(), expected.byte_len());
        assert_eq!(view.data(), expected.data());
        let loc = view.location();
        assert_eq!(loc.shard, 1);
        let owner = split.shard(1).unwrap();
        assert_eq!(loc.offset, owner.tensor(name).unwrap().file_offset());
        assert_eq!(loc.len, owner.tensor(name).unwrap().byte_len());
        // Zero-copy: view data lives inside the owning shard's mmap, not a
        // concatenated buffer or heap copy.
        let base = owner.base_addr();
        let ptr = view.data().as_ptr() as usize;
        assert!(ptr >= base && ptr + view.byte_len() <= base + owner.bytes().len());
        assert_eq!(view.data().as_ptr(), owner.tensor(name).unwrap().data().as_ptr());
        // Typed views still work through the owning-shard TensorView.
        match view.ty() {
            TensorType::F32 => {
                assert_eq!(view.as_f32().unwrap(), expected.as_f32().unwrap());
            }
            TensorType::Q8_0 => {
                assert_eq!(view.as_q8_0().unwrap().len(), 1);
            }
            TensorType::IQ4_NL => {
                assert_eq!(view.as_iq4_nl().unwrap().len(), 2);
            }
            TensorType::Q4_K => {
                assert_eq!(view.as_q4_k().unwrap().len(), 1);
            }
            other => panic!("unexpected synthetic tensor type {other:?}"),
        }
    }
    // open_first discovers both sibling names from the 00001-of-00002 name.
    let discovered = SplitGguf::open_first(&shard0, AlignmentPolicy::Gguf).unwrap();
    assert_eq!(discovered.shard_count(), 2);
    assert_eq!(discovered.tensor_count(), 4);
    // Missing sibling is rejected as MissingShard.
    fs::remove_file(&shard1).unwrap();
    assert!(matches!(
        SplitGguf::open_first(&shard0, AlignmentPolicy::Gguf),
        Err(GgufError::MissingShard { expected: 2, actual: 1 })
    ));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn spread_tensors_and_order_validation() {
    let dir = tmp_dir("spread");
    let all = standard_tensors();
    let shard0 = write_file(
        &dir,
        "spread-00001-of-00002.gguf",
        &build_gguf(&full_meta(0, 2, 4), &all[..2], &BuildOpts::default()),
    );
    let shard1 = write_file(
        &dir,
        "spread-00002-of-00002.gguf",
        &build_gguf(&tail_meta(1, 2, 4), &all[2..], &BuildOpts::default()),
    );
    let split = SplitGguf::open(&[&shard0, &shard1], AlignmentPolicy::Gguf).unwrap();
    assert_eq!(split.tensor_location(names()[0]).unwrap().shard, 0);
    assert_eq!(split.tensor_location(names()[1]).unwrap().shard, 0);
    assert_eq!(split.tensor_location(names()[2]).unwrap().shard, 1);
    assert_eq!(split.tensor_location(names()[3]).unwrap().shard, 1);
    for (i, name) in names().iter().enumerate() {
        let expected = &all[i];
        let view = split.tensor(name).unwrap();
        assert_eq!(view.data(), expected.data.as_slice());
        assert_eq!(view.location().shard, if i < 2 { 0 } else { 1 });
    }
    // Reversed order violates split.no sequencing and must be rejected.
    assert!(matches!(
        SplitGguf::open(&[&shard1, &shard0], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn missing_and_mismatched_split_metadata_rejected() {
    let dir = tmp_dir("meta");
    let all = standard_tensors();
    let shard0 = write_file(
        &dir,
        "m-00001-of-00002.gguf",
        &build_gguf(&full_meta(0, 2, 4), &all[..2], &BuildOpts::default()),
    );
    let shard1 = write_file(
        &dir,
        "m-00002-of-00002.gguf",
        &build_gguf(&tail_meta(1, 2, 4), &all[2..], &BuildOpts::default()),
    );
    assert_eq!(
        SplitGguf::open(&[&shard0, &shard1], AlignmentPolicy::Gguf)
            .unwrap()
            .tensor_count(),
        4
    );
    // Only one shard of a two-shard model.
    assert!(matches!(
        SplitGguf::open(&[&shard0], AlignmentPolicy::Gguf),
        Err(GgufError::MissingShard { expected: 2, actual: 1 })
    ));

    let bad = |name: &str, bytes: Vec<u8>| write_file(&dir, name, &bytes);
    // Duplicate split.no.
    let p = bad(
        "bad-no-00002-of-00002.gguf",
        build_gguf(&tail_meta(0, 2, 4), &all[2..], &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));
    // Inconsistent split.count.
    let p = bad(
        "bad-count-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 3, 4), &all[2..], &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));
    // Inconsistent split.tensors.count.
    let p = bad(
        "bad-tcount-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 5), &all[2..], &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));
    // Missing one required split key in a later shard.
    let p = bad(
        "missing-key-00002-of-00002.gguf",
        build_gguf(
            &[
                Meta::U16("split.no", 1),
                Meta::I32("split.tensors.count", 4),
            ],
            &all[2..],
            &BuildOpts::default(),
        ),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));
    // Declared tensor total does not equal inspected tensor count.
    let p = bad(
        "short-tensors-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 4), &all[2..3], &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));
    // Multiple shards without any split metadata.
    let plain0 = bad(
        "plain0.gguf",
        build_gguf(&plain_meta(), &all[..2], &BuildOpts::default()),
    );
    let plain1 = bad(
        "plain1.gguf",
        build_gguf(&plain_meta(), &all[2..], &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&plain0, &plain1], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));
    // A single file declaring split.count=2 is incomplete without siblings.
    let solo = bad(
        "solo-declared-split.gguf",
        build_gguf(&full_meta(0, 2, 4), &all, &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&solo], AlignmentPolicy::Gguf),
        Err(GgufError::MissingShard { expected: 2, actual: 1 })
    ));
    // A single file declaring split.count=1 is valid.
    let one = bad(
        "one-split.gguf",
        build_gguf(&full_meta(0, 1, 4), &all, &BuildOpts::default()),
    );
    let ok = SplitGguf::open(&[&one], AlignmentPolicy::Gguf).unwrap();
    assert_eq!(ok.shard_count(), 1);
    assert_eq!(ok.tensor_count(), 4);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn corrupt_truncated_wrong_model_duplicate_and_bad_offsets_rejected() {
    let dir = tmp_dir("corrupt");
    let all = standard_tensors();
    let shard0 = write_file(
        &dir,
        "c-00001-of-00002.gguf",
        &build_gguf(&full_meta(0, 2, 4), &all[..2], &BuildOpts::default()),
    );
    let bad = |name: &str, bytes: Vec<u8>| write_file(&dir, name, &bytes);

    // Corrupt magic in shard 1.
    let opts = BuildOpts {
        bad_magic: true,
        ..BuildOpts::default()
    };
    let p = bad(
        "bad-magic-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 4), &all[2..], &opts),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::InvalidMagic)
    ));

    // Truncated tensor payload in shard 1.
    let opts = BuildOpts {
        truncate_data: 4,
        ..BuildOpts::default()
    };
    let p = bad(
        "truncated-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 4), &all[2..], &opts),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::TensorOutOfBounds { .. }) | Err(GgufError::UnexpectedEof { .. })
    ));

    // Misaligned tensor offset in shard 1.
    let mut bad_tensors = all[2..].to_vec();
    bad_tensors[0].offset_override = Some(16);
    let p = bad(
        "misaligned-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 4), &bad_tensors, &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::MisalignedTensor { .. })
    ));

    // Overlapping tensor byte ranges in shard 1.
    let mut overlap_tensors = all[2..].to_vec();
    let first_offset = align_up(0, 32);
    overlap_tensors[0].offset_override = Some(first_offset);
    // 32 is aligned but first tensor (IQ4_NL, 36 bytes) ends at 36, so this
    // overlaps by 4 bytes and must reach the overlap check.
    overlap_tensors[1].offset_override = Some(first_offset + 32);
    let p = bad(
        "overlap-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 4), &overlap_tensors, &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::OverlappingTensors { .. })
    ));

    // Wrong-model shard: shard 1 also declares metadata with a different architecture.
    let mut wrong_meta = tail_meta(1, 2, 4);
    wrong_meta.push(Meta::Str("general.architecture", "llama".into()));
    let p = bad(
        "wrong-model-00002-of-00002.gguf",
        build_gguf(&wrong_meta, &all[2..], &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&shard0, &p], AlignmentPolicy::Gguf),
        Err(GgufError::WrongModel { shard: 1, .. })
    ));

    // Split shards with no architecture metadata cannot be identity-validated.
    let no_arch0 = bad(
        "no-arch-00001-of-00002.gguf",
        build_gguf(
            &[
                Meta::U32("general.alignment", 32),
                Meta::U16("split.no", 0),
                Meta::U16("split.count", 2),
                Meta::I32("split.tensors.count", 4),
            ],
            &all[..2],
            &BuildOpts::default(),
        ),
    );
    let no_arch1 = bad(
        "no-arch-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 4), &all[2..], &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&no_arch0, &no_arch1], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));

    // Duplicate tensor name across shards (declared total 5 so the duplicate
    // check, not the count check, is reached).
    let dup0 = bad(
        "dup-00001-of-00002.gguf",
        build_gguf(&full_meta(0, 2, 5), &all[..1], &BuildOpts::default()),
    );
    let dup1 = bad(
        "dup-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 5), &all, &BuildOpts::default()),
    );
    assert!(matches!(
        SplitGguf::open(&[&dup0, &dup1], AlignmentPolicy::Gguf),
        Err(GgufError::DuplicateTensorAcrossShards { first_shard: 0, second_shard: 1, .. })
    ));

    // Strict alignment policy is applied to each shard independently.
    let strict_a = bad(
        "strict-bad-00002-of-00002.gguf",
        build_gguf(&tail_meta(1, 2, 4), &all[2..], &BuildOpts::default()),
    );
    assert!(SplitGguf::open(&[&shard0, &strict_a], AlignmentPolicy::Require64).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn memory_hints_resolve_to_owner_shard() {
    let dir = tmp_dir("hints");
    let all = standard_tensors();
    let shard0 = write_file(
        &dir,
        "h-00001-of-00002.gguf",
        &build_gguf(&full_meta(0, 2, 4), &all[..2], &BuildOpts::default()),
    );
    let shard1 = write_file(
        &dir,
        "h-00002-of-00002.gguf",
        &build_gguf(&tail_meta(1, 2, 4), &all[2..], &BuildOpts::default()),
    );
    let split = SplitGguf::open(&[&shard0, &shard1], AlignmentPolicy::Gguf).unwrap();
    for name in names() {
        let loc = split.tensor_location(name).unwrap();
        let owner = split.shard(loc.shard).unwrap();
        let local = owner.tensor(name).unwrap();
        assert_eq!(loc.offset, local.file_offset());
        assert_eq!(loc.len, local.byte_len());
        // Hints are no-ops/valid on the owning shard and must not panic for
        // missing names or invalid shard indexes.
        split.advise_tensor_dontneed(name).unwrap();
        split.advise_tensor_willneed(name).unwrap();
    }
    split.advise_tensor_dontneed("missing").unwrap();
    split.advise_tensor_willneed("missing").unwrap();
    split.advise_shard_range_willneed(99, 0, 1).unwrap();
    split
        .advise_shard_range_willneed(0, 0, split.shard(0).unwrap().bytes().len())
        .unwrap();
    let _ = fs::remove_dir_all(&dir);
}
