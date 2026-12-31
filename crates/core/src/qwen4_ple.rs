//! Storage-backed Qwen4 PLE n-gram table row reader (feature `qwen4`).
//!
//! Resolves `per_layer_token_embd.weight` through [`SplitGguf`] to its owning
//! shard and exposes on-demand single-row reads through the kernels
//! `PleRowSource` trait. Only the requested row bytes are read from the shard
//! mapping and dequantized; no table-sized buffer is allocated and no scan of
//! the table is performed.
//!
//! Pinned Q4_K_M layout (Q02 inventory): tensor
//! `per_layer_token_embd.weight`, owner shard `00002-of-00003` (zero-based
//! split index 1), GGUF dims `[128, 160003584]` = 128-dim rows × 160,003,584
//! padded rows, IQ4_NL (4 blocks × 18 = 72 bytes per row). This table belongs
//! to PLE block index 1 (`qwen4exp.ple.layers = [1]`, HF 1-based layer 2).

use crate::error::CoreError;
use crate::split_gguf::SplitGguf;
use rustllm_kernels::qwen4_ple::PleRowSource;
use rustllm_kernels::{dequantize_raw, TensorType};
use std::sync::atomic::{AtomicU64, Ordering};

/// Borrowed read-only view of the PLE n-gram table with row-granular reads.
pub struct Qwen4PleTable<'a> {
    view: crate::split_gguf::SplitTensorView<'a>,
    rows: usize,
    head_dim: usize,
    row_bytes: usize,
    ty: TensorType,
    rows_read: AtomicU64,
}

impl<'a> Qwen4PleTable<'a> {
    /// Resolve `per_layer_token_embd.weight` in the split model and validate
    /// its dimensions/type without touching table data.
    pub fn new(split: &'a SplitGguf) -> Result<Self, CoreError> {
        let view = split
            .tensor("per_layer_token_embd.weight")
            .ok_or_else(|| CoreError::Config("qwen4 PLE table `per_layer_token_embd.weight` is missing".into()))?;
        let dims = view.dims();
        if dims.len() != 2 {
            return Err(CoreError::Config(format!(
                "qwen4 PLE table must be 2-D [head_dim, rows], got {dims:?}"
            )));
        }
        let head_dim = usize::try_from(dims[0]).map_err(|_| CoreError::Config("PLE head_dim overflow".into()))?;
        let rows = usize::try_from(dims[1]).map_err(|_| CoreError::Config("PLE row count overflow".into()))?;
        if head_dim == 0 || rows == 0 {
            return Err(CoreError::Config("qwen4 PLE table dimensions must be non-zero".into()));
        }
        let ty = view.ty();
        // Pinned Q4_K_M uses IQ4_NL; F32 is accepted for synthetic fixtures.
        if !matches!(ty, TensorType::IQ4_NL | TensorType::F32) {
            return Err(CoreError::Unsupported(format!(
                "qwen4 PLE table type {} is not supported (expected IQ4_NL or F32)",
                ty.name()
            )));
        }
        let row_bytes = ty.row_bytes(head_dim).ok_or_else(|| {
            CoreError::Unsupported(format!(
                "qwen4 PLE table head_dim {head_dim} is incompatible with {} blocks",
                ty.name()
            ))
        })?;
        let expected_bytes = row_bytes
            .checked_mul(rows)
            .ok_or_else(|| CoreError::Config("qwen4 PLE table byte size overflow".into()))?;
        if expected_bytes != view.byte_len() {
            return Err(CoreError::Config(format!(
                "qwen4 PLE table byte length {} != rows {rows} * row_bytes {row_bytes} ({expected_bytes})",
                view.byte_len()
            )));
        }
        Ok(Self {
            view,
            rows,
            head_dim,
            row_bytes,
            ty,
            rows_read: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn ty(&self) -> TensorType {
        self.ty
    }

    /// Zero-based split index of the shard that owns the table (1 for the
    /// pinned Qwen4 three-shard release; 0 for single-file fixtures).
    #[inline]
    pub fn shard_index(&self) -> usize {
        self.view.location().shard
    }

    /// Local byte offset/length of the whole table inside its owning shard.
    #[inline]
    pub fn location(&self) -> crate::split_gguf::SplitTensorLocation {
        self.view.location()
    }

    /// Number of successful row reads so far (diagnostic; proves no scan).
    #[inline]
    pub fn rows_read(&self) -> u64 {
        self.rows_read.load(Ordering::Relaxed)
    }

    /// Fallible single-row read/dequantization into `dst` (`head_dim` f32).
    pub fn try_read_row(&self, row: u64, dst: &mut [f32]) -> Result<(), CoreError> {
        if dst.len() != self.head_dim {
            return Err(CoreError::Config(format!(
                "PLE row destination length {} != head_dim {}",
                dst.len(),
                self.head_dim
            )));
        }
        let row_usize = usize::try_from(row)
            .map_err(|_| CoreError::Config(format!("PLE row {row} does not fit in usize")))?;
        if row_usize >= self.rows {
            return Err(CoreError::Config(format!(
                "PLE row {row} out of range ({} rows)",
                self.rows
            )));
        }
        let start = row_usize
            .checked_mul(self.row_bytes)
            .ok_or_else(|| CoreError::Config("PLE row byte offset overflow".into()))?;
        let end = start
            .checked_add(self.row_bytes)
            .ok_or_else(|| CoreError::Config("PLE row byte end overflow".into()))?;
        let data = self.view.data();
        let row_bytes = data.get(start..end).ok_or_else(|| {
            CoreError::Config(format!("PLE row {row} byte range {start}..{end} is outside the tensor"))
        })?;
        dequantize_raw(self.ty, row_bytes, dst)
            .map_err(|e| CoreError::Config(format!("qwen4 PLE row {row} dequantization failed: {e}")))?;
        self.rows_read.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl PleRowSource for Qwen4PleTable<'_> {
    fn row_count(&self) -> usize {
        self.rows
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn read_row(&self, row: u64, dst: &mut [f32]) -> bool {
        self.try_read_row(row, dst).is_ok()
    }
}
