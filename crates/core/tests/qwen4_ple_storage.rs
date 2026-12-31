#![cfg(feature = "qwen4")]
//! Q09 storage-backed PLE table tests: resolve the owning shard, read and
//! dequantize only requested IQ4_NL rows, and verify a large sparse table is
//! not scanned or materialized.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_ple_storage

use rustllm_core::{AlignmentPolicy, Qwen4PleTable, SplitGguf};
use rustllm_kernels::qwen4_ple::PleRowSource;
use rustllm_kernels::quant::{KVALUES_IQ4NL, QK_IQ4_NL};
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rustllm_ple_{}_{}_{}", std::process::id(), tag, n));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    put_str(out, k);
    out.extend_from_slice(&8u32.to_le_bytes());
    put_str(out, v);
}

fn kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
    put_str(out, k);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn kv_u16(out: &mut Vec<u8>, k: &str, v: u16) {
    put_str(out, k);
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn kv_i32(out: &mut Vec<u8>, k: &str, v: i32) {
    put_str(out, k);
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// One deterministic IQ4_NL row (head_dim multiple of 32) and its independent
/// dequantized reference computed directly from the public kvalues table.
fn iq4_row(row: u64, head_dim: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(head_dim % QK_IQ4_NL, 0);
    let blocks = head_dim / QK_IQ4_NL;
    let mut bytes = Vec::with_capacity(blocks * 18);
    let mut layout = Vec::with_capacity(head_dim);
    let d = 0.5f32;
    let d_bits = 0x3800u16; // f16(0.5)
    for b in 0..blocks {
        bytes.extend_from_slice(&d_bits.to_le_bytes());
        let mut qs = [0u8; 16];
        for (j, q) in qs.iter_mut().enumerate() {
            let lo = ((row as usize + b * 3 + j) % 16) as u8;
            let hi = ((row as usize * 5 + b * 7 + j * 3 + 1) % 16) as u8;
            *q = lo | (hi << 4);
        }
        bytes.extend_from_slice(&qs);
        // Actual block layout: first 16 = low nibbles, next 16 = high nibbles.
        for j in 0..16 {
            layout.push(d * KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32);
        }
        for j in 0..16 {
            layout.push(d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
    (bytes, layout)
}

fn shard_meta(full: bool, no: u16) -> Vec<u8> {
    let mut meta = Vec::new();
    if full {
        kv_str(&mut meta, "general.architecture", "qwen4exp");
        kv_str(&mut meta, "general.name", "ple-storage-test");
        kv_u32(&mut meta, "general.file_type", 15);
        kv_u32(&mut meta, "general.alignment", 32);
    }
    kv_u16(&mut meta, "split.no", no);
    kv_u16(&mut meta, "split.count", 2);
    kv_i32(&mut meta, "split.tensors.count", 1);
    meta
}

fn write_shard(path: &Path, full_meta: bool, no: u16, table: Option<(usize, usize, &[u64])>) {
    let meta = shard_meta(full_meta, no);
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    let tensor_count = if table.is_some() { 1u64 } else { 0u64 };
    header.extend_from_slice(&tensor_count.to_le_bytes());
    let kv_count = if full_meta { 4 + 3 } else { 3 };
    header.extend_from_slice(&(kv_count as u64).to_le_bytes());
    header.extend_from_slice(&meta);
    let (rows, head_dim, row_list) = table.unwrap_or((0, 0, &[]));
    if table.is_some() {
        put_str(&mut header, "per_layer_token_embd.weight");
        header.extend_from_slice(&2u32.to_le_bytes());
        header.extend_from_slice(&(head_dim as u64).to_le_bytes());
        header.extend_from_slice(&(rows as u64).to_le_bytes());
        header.extend_from_slice(&20u32.to_le_bytes()); // IQ4_NL
        header.extend_from_slice(&0u64.to_le_bytes());
    }
    let data_offset = align_up(header.len(), 32);
    let row_bytes = if table.is_some() { (head_dim / QK_IQ4_NL) * 18 } else { 0 };
    let total_len = data_offset + rows * row_bytes;
    let mut file = OpenOptions::new().create(true).write(true).truncate(true).open(path).unwrap();
    file.write_all(&header).unwrap();
    if table.is_some() {
        file.set_len(total_len as u64).unwrap();
        for &row in row_list {
            let (bytes, _) = iq4_row(row, head_dim);
            file.seek(SeekFrom::Start((data_offset + row as usize * row_bytes) as u64)).unwrap();
            file.write_all(&bytes).unwrap();
        }
    } else {
        file.set_len(data_offset as u64).unwrap();
    }
    file.sync_all().unwrap();
}

#[test]
fn reads_selected_iq4_nl_rows_from_owning_shard_without_scan() {
    let dir = tmp_dir("small");
    let p0 = dir.join("ple-00001-of-00002.gguf");
    let p1 = dir.join("ple-00002-of-00002.gguf");
    write_shard(&p0, true, 0, None);
    // Table lives in shard index 1 (second file), mirroring the real Qwen4
    // Q4_K_M layout where per_layer_token_embd.weight is in 00002-of-00003.
    let rows = 17usize;
    let head_dim = 128usize;
    let all_rows: Vec<u64> = (0..rows as u64).collect();
    write_shard(&p1, false, 1, Some((rows, head_dim, &all_rows)));
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let table = Qwen4PleTable::new(&split).unwrap();
    assert_eq!(table.shard_index(), 1);
    assert_eq!(table.rows(), 17);
    assert_eq!(table.head_dim(), 128);
    assert_eq!(table.row_bytes(), 72);
    assert_eq!(table.rows_read(), 0);
    assert_eq!(table.location().shard, 1);
    assert_eq!(
        table.location().offset,
        split.shard(1).unwrap().tensor("per_layer_token_embd.weight").unwrap().file_offset()
    );
    let mut dst = vec![0.0f32; head_dim];
    for row in [0u64, 7, 16] {
        assert!(table.read_row(row, &mut dst));
        let (_, expected) = iq4_row(row, head_dim);
        assert_eq!(&dst[..], &expected[..], "row {row}");
    }
    assert_eq!(table.rows_read(), 3);
    // Out-of-range row and wrong destination length are rejected without reads.
    assert!(!table.read_row(17, &mut dst));
    let mut short = vec![0.0f32; head_dim - 1];
    assert!(!table.read_row(0, &mut short));
    assert!(table.try_read_row(17, &mut dst).is_err());
    assert_eq!(table.rows_read(), 3);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn large_sparse_table_reads_only_requested_rows_not_table_sized_scan() {
    let dir = tmp_dir("sparse");
    let p0 = dir.join("sparse-00001-of-00002.gguf");
    let p1 = dir.join("sparse-00002-of-00002.gguf");
    write_shard(&p0, true, 0, None);
    // 2,000,000 rows × 72 bytes = 144,000,000 bytes logical; only three rows
    // are written, so the file is mostly a sparse hole and must not be scanned.
    let rows = 2_000_000usize;
    let head_dim = 128usize;
    let selected = [0u64, 1_000_000, 1_999_999];
    write_shard(&p1, false, 1, Some((rows, head_dim, &selected)));
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let table = Qwen4PleTable::new(&split).unwrap();
    assert_eq!(table.shard_index(), 1);
    assert_eq!(table.rows(), rows);
    assert_eq!(table.row_bytes(), 72);
    assert_eq!(table.rows_read(), 0);
    let mut dst = vec![0.0f32; head_dim];
    for row in selected {
        assert!(table.read_row(row, &mut dst));
        let (_, expected) = iq4_row(row, head_dim);
        assert_eq!(&dst[..], &expected[..], "sparse row {row}");
    }
    assert_eq!(table.rows_read(), 3, "only requested rows should be read");
    let _ = fs::remove_dir_all(&dir);
}
