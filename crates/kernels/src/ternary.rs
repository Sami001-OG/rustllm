//! Packed ternary (1.58-bit) weights `{-1, 0, +1}` with add/subtract-only
//! GEMV kernels.
//!
//! Layout: 32 weights per block, encoded with two bits each in a little-endian
//! `u64` (`0` = 0, `1` = +1, `2` = -1; `3` is reserved/invalid and treated as
//! zero). A per-block F16 scale (`d`) supports 1.58-bit group quantization;
//! pure ternary models use `d = 1.0`. The inner loop never multiplies weights
//! by activations: it conditionally adds or subtracts activation vectors
//! (NEON `vbsl`/`vadd`/`vsub` paths or scalar branches) and applies the block
//! scale once at the end.
//!
//! This kernel is provided for future ultra-compressed (BitNet-style) models;
//! the bundled Llama/Qwen2 checkpoints do not use it.

use crate::quant::{f16_to_f32, f32_to_f16};
use crate::{ComputeContext, KernelBackend, Simd};

pub const TERNARY_BLOCK: usize = 32;
pub const TERNARY_BLOCK_BYTES: usize = 10;

/// One packed ternary block: eight little-endian code bytes followed by an
/// F16 group scale. 10 bytes, alignment 2.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TernaryBlock {
    pub packed: [u8; 8],
    pub d: u16,
}

const _: () = {
    assert!(core::mem::size_of::<TernaryBlock>() == TERNARY_BLOCK_BYTES);
    assert!(core::mem::align_of::<TernaryBlock>() == 2);
};

impl Default for TernaryBlock {
    fn default() -> Self {
        Self { packed: [0; 8], d: 0 }
    }
}

/// Pack 32 ternary values (`-1`, `0`, `+1`) with an F16 scale into one block.
pub fn pack_ternary_block(vals: &[i8], scale: f32) -> Result<TernaryBlock, String> {
    if vals.len() != TERNARY_BLOCK {
        return Err(format!("ternary block requires 32 values, got {}", vals.len()));
    }
    let mut packed = 0u64;
    for (i, &v) in vals.iter().enumerate() {
        let code = match v {
            -1 => 2u64,
            0 => 0u64,
            1 => 1u64,
            other => return Err(format!("ternary value must be -1, 0 or +1 (got {other})")),
        };
        packed |= code << (2 * i);
    }
    Ok(TernaryBlock {
        packed: packed.to_le_bytes(),
        d: f32_to_f16(scale),
    })
}

/// Dequantize one block to 32 F32 values (reference/testing helper).
pub fn dequantize_ternary_block(block: &TernaryBlock, out: &mut [f32]) {
    debug_assert_eq!(out.len(), TERNARY_BLOCK);
    let d = f16_to_f32(block.d);
    let packed = u64::from_le_bytes(block.packed);
    for i in 0..TERNARY_BLOCK {
        let code = (packed >> (2 * i)) & 3;
        out[i] = match code {
            1 => d,
            2 => -d,
            _ => 0.0,
        };
    }
}

/// Packed ternary matrix view: `nrows` rows, `ncols` columns (multiple of 32),
/// row-major contiguous blocks.
#[derive(Clone, Copy)]
pub struct TernaryMatrix<'a> {
    pub blocks: &'a [TernaryBlock],
    pub nrows: usize,
    pub ncols: usize,
}

impl<'a> TernaryMatrix<'a> {
    pub fn new(blocks: &'a [TernaryBlock], nrows: usize, ncols: usize) -> Result<Self, String> {
        if ncols == 0 || ncols % TERNARY_BLOCK != 0 {
            return Err(format!("ternary ncols must be a positive multiple of 32 (got {ncols})"));
        }
        let need = nrows
            .checked_mul(ncols / TERNARY_BLOCK)
            .ok_or_else(|| "ternary matrix size overflow".to_string())?;
        if blocks.len() != need {
            return Err(format!("ternary matrix needs {need} blocks, got {}", blocks.len()));
        }
        Ok(Self { blocks, nrows, ncols })
    }

    #[inline]
    pub fn row_blocks(&self) -> usize {
        self.ncols / TERNARY_BLOCK
    }
}

/// Scalar add/subtract-only dot product of one ternary block with 32 f32
/// activations. Only one multiplication (by the block scale) is performed.
#[inline]
pub fn dot_ternary_f32(block: &TernaryBlock, x: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), TERNARY_BLOCK);
    let packed = u64::from_le_bytes(block.packed);
    let mut sum = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        match (packed >> (2 * i)) & 3 {
            1 => sum += xv,
            2 => sum -= xv,
            _ => {}
        }
    }
    sum * f16_to_f32(block.d)
}

/// Scalar accumulation variant without any multiplication: adds/subtracts the
/// ternary-weighted activation into `acc` (length 32). Callers apply the group
/// scale separately if needed.
pub fn ternary_accumulate_scalar(block: &TernaryBlock, x: &[f32], acc: &mut [f32]) {
    debug_assert_eq!(x.len(), TERNARY_BLOCK);
    debug_assert_eq!(acc.len(), TERNARY_BLOCK);
    let packed = u64::from_le_bytes(block.packed);
    for i in 0..TERNARY_BLOCK {
        match (packed >> (2 * i)) & 3 {
            1 => acc[i] += x[i],
            2 => acc[i] -= x[i],
            _ => {}
        }
    }
}

pub fn dequantize_ternary(matrix: &TernaryMatrix<'_>, out: &mut [f32]) {
    debug_assert_eq!(out.len(), matrix.nrows * matrix.ncols);
    for (r, row_out) in out.chunks_exact_mut(matrix.ncols).enumerate() {
        let rb = matrix.row_blocks();
        for b in 0..rb {
            dequantize_ternary_block(
                &matrix.blocks[r * rb + b],
                &mut row_out[b * TERNARY_BLOCK..(b + 1) * TERNARY_BLOCK],
            );
        }
    }
}

fn gemv_ternary_scalar_row(blocks: &[TernaryBlock], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, block) in blocks.iter().enumerate() {
        sum += dot_ternary_f32(block, &x[b * TERNARY_BLOCK..(b + 1) * TERNARY_BLOCK]);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
mod neon_ternary {
    use super::*;
    use core::arch::aarch64::*;

    const fn build_tables() -> ([[u32; 4]; 256], [[u32; 4]; 256]) {
        let mut pos = [[0u32; 4]; 256];
        let mut neg = [[0u32; 4]; 256];
        let mut v = 0usize;
        while v < 256 {
            let mut lane = 0usize;
            while lane < 4 {
                let code = (v >> (2 * lane)) & 3;
                if code == 1 {
                    pos[v][lane] = 0xffff_ffff;
                } else if code == 2 {
                    neg[v][lane] = 0xffff_ffff;
                }
                lane += 1;
            }
            v += 1;
        }
        (pos, neg)
    }
    static POS_MASKS: [[u32; 4]; 256] = build_tables().0;
    static NEG_MASKS: [[u32; 4]; 256] = build_tables().1;

    /// NEON add/subtract-only dot of one block with 32 activations.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_ternary_block(block: &TernaryBlock, x: &[f32]) -> f32 {
        let zero = vdupq_n_f32(0.0);
        let mut acc0 = zero;
        let mut acc1 = zero;
        // Each packed byte encodes four weights (two bits each).
        for byte_idx in 0..8usize {
            let b = block.packed[byte_idx] as usize;
            let xv = vld1q_f32(x.as_ptr().add(byte_idx * 4));
            let pos_mask = vld1q_u32(POS_MASKS[b].as_ptr());
            let neg_mask = vld1q_u32(NEG_MASKS[b].as_ptr());
            let posv = vbslq_f32(pos_mask, xv, zero);
            let negv = vbslq_f32(neg_mask, xv, zero);
            if byte_idx % 2 == 0 {
                acc0 = vaddq_f32(acc0, posv);
                acc0 = vsubq_f32(acc0, negv);
            } else {
                acc1 = vaddq_f32(acc1, posv);
                acc1 = vsubq_f32(acc1, negv);
            }
        }
        vaddvq_f32(vaddq_f32(acc0, acc1)) * f16_to_f32(block.d)
    }

    /// NEON row dot: four output rows at once share each activation load.
    #[target_feature(enable = "neon")]
    pub unsafe fn gemv_row(
        blocks: &[TernaryBlock],
        x: &[f32],
        nb: usize,
        out: &mut [f32],
    ) {
        let nrows = out.len();
        let zero = vdupq_n_f32(0.0);
        let bp = blocks.as_ptr();
        let mut r = 0usize;
        while r + 4 <= nrows {
            let rows = [
                bp.add(r * nb),
                bp.add((r + 1) * nb),
                bp.add((r + 2) * nb),
                bp.add((r + 3) * nb),
            ];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for b in 0..nb {
                let xb = x.as_ptr().add(b * TERNARY_BLOCK);
                macro_rules! row {
                    ($acc:ident, $ptr:expr) => {{
                        let blk = &*$ptr.add(b);
                        let mut a0 = zero;
                        let mut a1 = zero;
                        for byte_idx in 0..8usize {
                            let idx = blk.packed[byte_idx] as usize;
                            let xv = vld1q_f32(xb.add(byte_idx * 4));
                            let posv = vbslq_f32(vld1q_u32(POS_MASKS[idx].as_ptr()), xv, zero);
                            let negv = vbslq_f32(vld1q_u32(NEG_MASKS[idx].as_ptr()), xv, zero);
                            if byte_idx % 2 == 0 {
                                a0 = vsubq_f32(vaddq_f32(a0, posv), negv);
                            } else {
                                a1 = vsubq_f32(vaddq_f32(a1, posv), negv);
                            }
                        }
                        $acc += vaddvq_f32(vaddq_f32(a0, a1)) * f16_to_f32(blk.d);
                    }};
                }
                row!(s0, rows[0]);
                row!(s1, rows[1]);
                row!(s2, rows[2]);
                row!(s3, rows[3]);
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }
        while r < nrows {
            let row = bp.add(r * nb);
            let mut sum = 0.0f32;
            for b in 0..nb {
                sum += dot_ternary_block(&*row.add(b), &x[b * TERNARY_BLOCK..(b + 1) * TERNARY_BLOCK]);
            }
            out[r] = sum;
            r += 1;
        }
    }
}

/// GEMV for a packed ternary matrix: `y = W @ x`, zero heap allocation.
/// Uses four-row NEON add/subtract kernels when available, otherwise scalar.
pub fn ternary_matvec(
    ctx: &ComputeContext,
    matrix: &TernaryMatrix<'_>,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), String> {
    if x.len() != matrix.ncols {
        return Err(format!("ternary input length {} != ncols {}", x.len(), matrix.ncols));
    }
    if y.len() != matrix.nrows {
        return Err(format!("ternary output length {} != nrows {}", y.len(), matrix.nrows));
    }
    let nb = matrix.row_blocks();
    if ctx.resolved().simd != Simd::Scalar && ctx.backend() != KernelBackend::Scalar {
        #[cfg(target_arch = "aarch64")]
        {
            if ctx.resolved().simd != Simd::Scalar {
                struct P(*mut f32);
                // SAFETY: tasks write strictly disjoint output row ranges.
                unsafe impl Send for P {}
                unsafe impl Sync for P {}
                let nrows = matrix.nrows;
                let threads = ctx.threads();
                // Large outputs parallelize; small ones stay inline.
                let active = if nrows * nb >= 4096 { threads } else { 1 };
                if active <= 1 {
                    unsafe {
                        neon_ternary::gemv_row(&matrix.blocks, x, nb, y);
                    }
                    return Ok(());
                }
                let chunk = (nrows / (active * 8)).clamp(4, 32);
                let tasks = nrows.div_ceil(chunk);
                let op = P(y.as_mut_ptr());
                let op_ref = &op;
                ctx.par_for_limited(tasks, active, move |_wid, task| {
                    let r0 = task * chunk;
                    let r1 = (r0 + chunk).min(nrows);
                    let out = unsafe { core::slice::from_raw_parts_mut(op_ref.0.add(r0), r1 - r0) };
                    unsafe {
                        neon_ternary::gemv_row(&matrix.blocks[r0 * nb..r1 * nb], x, nb, out);
                    }
                });
                return Ok(());
            }
        }
    }
    for r in 0..matrix.nrows {
        y[r] = gemv_ternary_scalar_row(&matrix.blocks[r * nb..(r + 1) * nb], x);
    }
    Ok(())
}

/// Scalar reference GEMV used by tests and non-NEON hosts.
pub fn ternary_matvec_scalar(matrix: &TernaryMatrix<'_>, x: &[f32], y: &mut [f32]) {
    let nb = matrix.row_blocks();
    for r in 0..matrix.nrows {
        y[r] = gemv_ternary_scalar_row(&matrix.blocks[r * nb..(r + 1) * nb], x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ComputeContext;

    fn lcg(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    #[test]
    fn packing_and_scalar_dot_match_dequantized_reference() {
        let mut st = 0x1234_5678u64;
        for _ in 0..20 {
            let vals: Vec<i8> = (0..32)
                .map(|_| match lcg(&mut st) % 3 {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                })
                .collect();
            let scale = 0.25 + (lcg(&mut st) % 100) as f32 / 200.0;
            let block = pack_ternary_block(&vals, scale).unwrap();
            let x: Vec<f32> = (0..32).map(|_| ((lcg(&mut st) % 2000) as f32 - 1000.0) / 500.0).collect();
            let mut deq = [0.0f32; 32];
            dequantize_ternary_block(&block, &mut deq);
            let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let got = dot_ternary_f32(&block, &x);
            assert!((got - expected).abs() < 1e-3 * (1.0 + expected.abs()));
            // Accumulate variant (no scale) equals dot / scale.
            let mut acc = [0.0f32; 32];
            ternary_accumulate_scalar(&block, &x, &mut acc);
            let acc_sum: f32 = acc.iter().sum();
            assert!((acc_sum * scale - got).abs() < 1e-3 * (1.0 + got.abs()));
        }
    }

    #[test]
    fn rejects_invalid_values_and_shapes() {
        assert!(pack_ternary_block(&[0i8; 31], 1.0).is_err());
        let mut bad = [0i8; 32];
        bad[3] = 2;
        assert!(pack_ternary_block(&bad, 1.0).is_err());
        let blocks = vec![TernaryBlock::default(); 2];
        assert!(TernaryMatrix::new(&blocks, 1, 48).is_err());
        assert!(TernaryMatrix::new(&blocks, 2, 64).is_err());
        assert!(TernaryMatrix::new(&blocks, 1, 64).is_ok());
    }

    #[test]
    fn gemv_neon_vs_scalar_parallel() {
        let rows = 37usize;
        let cols = 96usize;
        let nb = cols / TERNARY_BLOCK;
        let mut st = 0xfeed_beefu64;
        let mut blocks = Vec::new();
        for _ in 0..rows * nb {
            let vals: Vec<i8> = (0..32)
                .map(|_| match lcg(&mut st) % 3 {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                })
                .collect();
            let scale = 0.05 + (lcg(&mut st) % 50) as f32 / 100.0;
            blocks.push(pack_ternary_block(&vals, scale).unwrap());
        }
        let matrix = TernaryMatrix::new(&blocks, rows, cols).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| ((lcg(&mut st) % 2000) as f32 - 1000.0) / 400.0).collect();
        let mut y_scalar = vec![0.0f32; rows];
        ternary_matvec_scalar(&matrix, &x, &mut y_scalar);
        for be in [KernelBackend::Scalar, KernelBackend::NeonBase, KernelBackend::Auto] {
            for threads in [1usize, 3] {
                let ctx = ComputeContext::new(be, threads).unwrap();
                let mut y = vec![0.0f32; rows];
                ternary_matvec(&ctx, &matrix, &x, &mut y).unwrap();
                for r in 0..rows {
                    assert!(
                        (y[r] - y_scalar[r]).abs() < 2e-3 * (1.0 + y_scalar[r].abs()),
                        "{be:?} t={threads} row {r}: {} vs {}",
                        y[r], y_scalar[r]
                    );
                }
            }
        }
    }
}
