//! Linear/vector weight views shared by the opt-in Qwen4 block kernels.
//!
//! Dense synthetic/test weights keep the original borrowed `&[f32]` path so
//! FP32 fixtures remain bit-identical. Real Qwen4 mixed-quant tensors are
//! wrapped zero-copy as [`MatWeight`] and evaluated through the existing raw
//! quantized `matvec` kernels (Q8_0, BF16 fallback, Q4_K, ...), reusing the
//! block workspace's preallocated [`QuantScratch`] with no per-token heap
//! allocation.

use crate::{matvec, ComputeContext, MatWeight, QuantScratch, TensorType};

/// A linear weight matrix in output-major orientation (`nrows` outputs,
/// `ncols` inputs), either dense FP32 or a zero-copy GGUF quantized tensor.
#[derive(Clone, Copy)]
pub enum Qwen4LinearWeight<'a> {
    /// Borrowed dense FP32 matrix.
    F32(&'a [f32]),
    /// Borrowed raw quantized tensor plus its `(nrows, ncols)` orientation.
    Quant(MatWeight<'a>),
}

impl<'a> From<&'a [f32]> for Qwen4LinearWeight<'a> {
    fn from(value: &'a [f32]) -> Self {
        Self::F32(value)
    }
}

impl<'a> Qwen4LinearWeight<'a> {
    /// Wrap raw quantized tensor bytes with explicit output/input dimensions.
    pub fn from_quant(
        ty: TensorType,
        data: &'a [u8],
        nrows: usize,
        ncols: usize,
    ) -> Result<Self, String> {
        Ok(Self::Quant(MatWeight::new(ty, data, nrows, ncols)?))
    }

    /// Whether this weight is evaluated through the raw quantized kernel path.
    #[inline]
    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Quant(_))
    }

    /// Validate the expected `(rows, cols)` shape.
    #[inline]
    pub fn is_shape(&self, rows: usize, cols: usize) -> bool {
        match self {
            Self::F32(w) => w.len() == rows.saturating_mul(cols),
            Self::Quant(m) => {
                m.nrows == rows
                    && m.ncols == cols
                    && m.data.len()
                        == m.ty
                            .row_bytes(cols)
                            .unwrap_or(usize::MAX)
                            .saturating_mul(rows)
            }
        }
    }

    /// Output rows and input columns when the shape is known. Dense slices
    /// are untyped so their dimensions are supplied by the weight schema.
    #[inline]
    pub fn shape(&self) -> Option<(usize, usize)> {
        match self {
            Self::F32(_) => None,
            Self::Quant(m) => Some((m.nrows, m.ncols)),
        }
    }

    /// Dequantize/copy a single weight row into `dst` (`ncols` floats).
    /// Used for the token embedding lookup so no embedding table is expanded.
    pub fn row_into(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        match self {
            Self::F32(w) => {
                if dst.is_empty() || w.len() % dst.len() != 0 {
                    return Err(format!(
                        "dense weight length {} is not a multiple of row length {}",
                        w.len(),
                        dst.len()
                    ));
                }
                let cols = dst.len();
                let start = row
                    .checked_mul(cols)
                    .ok_or_else(|| "row offset overflow".to_string())?;
                let src = w
                    .get(start..start + cols)
                    .ok_or_else(|| format!("row {row} out of range for {} rows", w.len() / cols))?;
                dst.copy_from_slice(src);
                Ok(())
            }
            Self::Quant(m) => {
                if dst.len() != m.ncols {
                    return Err(format!(
                        "row destination length {} != ncols {}",
                        dst.len(),
                        m.ncols
                    ));
                }
                if row >= m.nrows {
                    return Err(format!("row {row} out of range for {} rows", m.nrows));
                }
                let rb = m.ty.row_bytes(m.ncols).ok_or_else(|| {
                    format!("unsupported row shape {} for {}", m.ncols, m.ty.name())
                })?;
                let start = row
                    .checked_mul(rb)
                    .ok_or_else(|| "row byte offset overflow".to_string())?;
                let raw = m
                    .data
                    .get(start..start + rb)
                    .ok_or_else(|| format!("row {row} byte range is outside tensor data"))?;
                crate::dequantize_raw(m.ty, raw, dst)
            }
        }
    }

    /// Batched matrix-matrix product for `batch` input vectors `[batch, ncols]`
    /// into `ys [batch, nrows]`. Dense FP32 weights keep the original token-major
    /// accumulation order; quantized weights use the existing batched
    /// `matmul_multi` raw kernels with caller-preallocated scratch.
    pub fn matvec_batch(
        &self,
        ctx: &ComputeContext,
        xs: &[f32],
        batch: usize,
        ys: &mut [f32],
        scratch: &mut QuantScratch,
    ) -> Result<(), String> {
        if batch == 0 {
            return if xs.is_empty() && ys.is_empty() {
                Ok(())
            } else {
                Err("zero-token batch requires empty input/output".into())
            };
        }
        match self {
            Self::F32(w) => {
                if ys.is_empty() || !ys.len().is_multiple_of(batch) {
                    return Err(format!(
                        "dense batch output length {} is not a multiple of batch {batch}",
                        ys.len()
                    ));
                }
                let rows = ys.len() / batch;
                if w.len() % rows != 0 {
                    return Err(format!(
                        "dense weight length {} is not a multiple of rows {rows}",
                        w.len()
                    ));
                }
                let cols = w.len() / rows;
                if xs.len() != batch * cols {
                    return Err(format!(
                        "batch input length {} != batch {batch} * dense ncols {cols}",
                        xs.len()
                    ));
                }
                for t in 0..batch {
                    let xt = &xs[t * cols..(t + 1) * cols];
                    let yt = &mut ys[t * rows..(t + 1) * rows];
                    for (o, out) in yt.iter_mut().enumerate() {
                        let row = &w[o * cols..(o + 1) * cols];
                        let mut acc = 0.0f32;
                        for i in 0..cols {
                            acc += row[i] * xt[i];
                        }
                        *out = acc;
                    }
                }
                Ok(())
            }
            Self::Quant(m) => {
                if ys.len() != batch * m.nrows {
                    return Err(format!(
                        "batch output length {} != batch {batch} * nrows {}",
                        ys.len(),
                        m.nrows
                    ));
                }
                if xs.len() != batch * m.ncols {
                    return Err(format!(
                        "batch input length {} != batch {batch} * ncols {}",
                        xs.len(),
                        m.ncols
                    ));
                }
                crate::matmul_multi(ctx, &[*m], xs, batch, &mut [ys], scratch)
            }
        }
    }

    /// Matrix-vector product into `y` (`nrows` floats). Dense weights use the
    /// original scalar accumulation order; quantized weights call [`matvec`]
    /// with the caller's reusable scratch and a single-threaded context.
    pub fn matvec(
        &self,
        ctx: &ComputeContext,
        x: &[f32],
        y: &mut [f32],
        scratch: &mut QuantScratch,
    ) -> Result<(), String> {
        match self {
            Self::F32(w) => {
                if y.is_empty() || w.len() % y.len() != 0 {
                    return Err(format!(
                        "dense weight length {} is not a multiple of output rows {}",
                        w.len(),
                        y.len()
                    ));
                }
                let cols = w.len() / y.len();
                if x.len() != cols {
                    return Err(format!("input length {} != dense ncols {}", x.len(), cols));
                }
                for (o, out) in y.iter_mut().enumerate() {
                    let row = &w[o * cols..(o + 1) * cols];
                    let mut acc = 0.0f32;
                    for i in 0..cols {
                        acc += row[i] * x[i];
                    }
                    *out = acc;
                }
                Ok(())
            }
            Self::Quant(m) => matvec(ctx, m, x, y, scratch),
        }
    }
}

/// A 1-D FP32-or-BF16 vector weight (Qwen4 PLE depthwise convolution uses
/// BF16 in the pinned Q4_K_M layout while synthetic fixtures are FP32).
#[derive(Clone, Copy)]
pub enum Qwen4VectorWeight<'a> {
    /// Borrowed dense FP32 values.
    F32(&'a [f32]),
    /// Borrowed little-endian BF16 bytes.
    BF16(&'a [u8]),
}

impl<'a> From<&'a [f32]> for Qwen4VectorWeight<'a> {
    fn from(value: &'a [f32]) -> Self {
        Self::F32(value)
    }
}

impl<'a> Qwen4VectorWeight<'a> {
    /// Wrap raw little-endian BF16 tensor bytes.
    pub fn bf16(bytes: &'a [u8]) -> Result<Self, String> {
        if !bytes.len().is_multiple_of(2) {
            return Err(format!(
                "BF16 vector byte length {} is not even",
                bytes.len()
            ));
        }
        Ok(Self::BF16(bytes))
    }

    /// Number of scalar elements.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::BF16(bytes) => bytes.len() / 2,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read element `index` as FP32 (exact BF16 widening for BF16 storage).
    #[inline]
    pub fn get(&self, index: usize) -> f32 {
        match self {
            Self::F32(v) => v[index],
            Self::BF16(bytes) => {
                let lo = bytes[2 * index];
                let hi = bytes[2 * index + 1];
                f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
            }
        }
    }

    /// Dequantize/copy the complete vector into `dst`.
    pub fn copy_to(&self, dst: &mut [f32]) -> Result<(), String> {
        if dst.len() != self.len() {
            return Err(format!(
                "vector destination length {} != weight length {}",
                dst.len(),
                self.len()
            ));
        }
        match self {
            Self::F32(v) => dst.copy_from_slice(v),
            Self::BF16(_) => {
                for (i, out) in dst.iter_mut().enumerate() {
                    *out = self.get(i);
                }
            }
        }
        Ok(())
    }
}
