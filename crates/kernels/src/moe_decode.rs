//! Fused single-token MoE expert FFN decode.
//!
//! One activation quantization is shared across every selected expert; the
//! gate/up/swiGLU rows and the down rows of all experts are split into
//! fine-grained row chunks and dynamically load-balanced across all pool
//! threads with two `parallel_for_limited` dispatches (gate/up+SwiGLU, then
//! down). This uses every thread even when fewer experts than threads were
//! selected, avoids re-quantizing the activation per expert, and performs no
//! heap allocation (all buffers are caller-provided slices).
//!
//! Raw weights are used as-is: K-quants take the native x86 VNNI/AVX2 or
//! NEON/im2col-free row kernels through `dot_k_family`, legacy/ternary types
//! use the existing q8_0 family dispatch. Unsupported shapes/types return
//! `Ok(false)` so the caller can keep its generic per-expert path.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Maximum per-worker scratch lanes (matches the core `MOE_WORKERS` scratch).
pub const MOE_DECODE_LANES: usize = 4;

/// One expert's gate/up/down matrices for [`moe_ffn_decode`].
#[derive(Clone, Copy)]
pub struct MoeFfnExpert<'a> {
    pub gate: MatWeight<'a>,
    pub up: MatWeight<'a>,
    pub down: MatWeight<'a>,
}

/// Caller-provided scratch buffers for [`moe_ffn_decode`] (all preallocated).
pub struct MoeDecodeScratch<'a> {
    /// SwiGLU hidden rows per expert `[experts * width]`.
    pub hidden: &'a mut [f32],
    /// Down-projection outputs per expert `[experts * ncols_in]`.
    pub down: &'a mut [f32],
    /// Per-lane temporary for the up projection rows `[lanes * width]`.
    pub worker_up: &'a mut [f32],
    /// Q8_K activation blocks for the input row `[ncols_in / 256]`.
    pub q8_k_in: &'a mut [BlockQ8_K],
    /// Q8_0 activation blocks for the input row `[ncols_in / 32]`.
    pub q8_0_in: &'a mut [BlockQ8_0],
    /// Per-expert Q8_K hidden blocks `[experts * width / 256]`.
    pub q8_k_hidden: &'a mut [BlockQ8_K],
    /// Per-expert Q8_0 hidden blocks `[experts * width / 32]`.
    pub q8_0_hidden: &'a mut [BlockQ8_0],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    KQuant,
    Q8_0,
}

fn family_of(ty: TensorType) -> Option<Family> {
    match ty {
        TensorType::Q4_K
        | TensorType::Q5_K
        | TensorType::Q6_K
        | TensorType::Q2_K
        | TensorType::Q3_K
        | TensorType::IQ4_XS => Some(Family::KQuant),
        TensorType::Q4_0
        | TensorType::Q5_0
        | TensorType::Q8_0
        | TensorType::IQ4_NL
        | TensorType::TQ1_0
        | TensorType::TQ2_0 => Some(Family::Q8_0),
        _ => None,
    }
}

/// Whether [`moe_ffn_decode`] can handle a single-token expert FFN with these
/// matrix types and dimensions. Kept in sync with the checks inside
/// `moe_ffn_decode` so callers can decide before touching expert caches.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_supported(
    resolved: Resolved,
    gate_ty: TensorType,
    up_ty: TensorType,
    down_ty: TensorType,
    ncols_in: usize,
    width: usize,
) -> bool {
    if resolved.f32_dequant {
        return false;
    }
    let Some(family) = family_of(gate_ty) else {
        return false;
    };
    if family_of(up_ty) != Some(family) || family_of(down_ty) != Some(family) {
        return false;
    }
    match family {
        Family::KQuant => ncols_in.is_multiple_of(QK_K) && width.is_multiple_of(QK_K),
        Family::Q8_0 => ncols_in.is_multiple_of(QK8_0) && width.is_multiple_of(QK8_0),
    }
}

#[inline(never)]
unsafe fn matvec_rows_q8k(
    ctx: &ComputeContext,
    resolved: Resolved,
    ty: TensorType,
    raw_rows: &[u8],
    nrows: usize,
    ncols: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) -> Result<(), String> {
    debug_assert!(out.len() >= nrows && raw_rows.len() == nrows * ty.row_bytes(ncols).unwrap_or(0));
    let _ = ctx;
    #[cfg(target_arch = "x86_64")]
    if ctx.backend() != KernelBackend::Scalar {
        match ty {
            TensorType::Q4_K if raw_k_vnni_available() => {
                let blocks: &[BlockQ4_K] = cast_blocks(raw_rows)?;
                x86_decode::gemv_q4(blocks, y, ncols / QK_K, &mut out[..nrows]);
                return Ok(());
            }
            TensorType::Q6_K if raw_k_vnni_available() => {
                let blocks: &[BlockQ6_K] = cast_blocks(raw_rows)?;
                x86_decode::gemv_q6(blocks, y, ncols / QK_K, &mut out[..nrows]);
                return Ok(());
            }
            TensorType::Q4_K if x86::avx2_fma_available() => {
                let blocks: &[BlockQ4_K] = cast_blocks(raw_rows)?;
                x86::gemm_q4_k_q8_k_avx2(
                    blocks,
                    y,
                    ncols / QK_K,
                    nrows,
                    1,
                    out.as_mut_ptr(),
                    1,
                );
                return Ok(());
            }
            TensorType::Q6_K if x86::avx2_fma_available() => {
                let blocks: &[BlockQ6_K] = cast_blocks(raw_rows)?;
                x86::gemm_q6_k_q8_k_avx2(
                    blocks,
                    y,
                    ncols / QK_K,
                    nrows,
                    1,
                    out.as_mut_ptr(),
                    1,
                );
                return Ok(());
            }
            _ => {}
        }
    }
    let row_bytes = ty
        .row_bytes(ncols)
        .ok_or("fused MoE: bad row shape")?;
    for r in 0..nrows {
        let row = &raw_rows[r * row_bytes..(r + 1) * row_bytes];
        out[r] = unsafe { dot_k_family(resolved, ty, row, y)? };
    }
    Ok(())
}

#[inline(never)]
unsafe fn matvec_rows_q8_0(
    ctx: &ComputeContext,
    resolved: Resolved,
    ty: TensorType,
    raw_rows: &[u8],
    nrows: usize,
    ncols: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) -> Result<(), String> {
    debug_assert!(out.len() >= nrows && raw_rows.len() == nrows * ty.row_bytes(ncols).unwrap_or(0));
    let _ = ctx;
    match ty {
        TensorType::TQ1_0 | TensorType::TQ2_0 => {
            let nb_q8 = ncols / QK8_0;
            if ty == TensorType::TQ1_0 {
                let blocks: &[BlockTQ1_0] = cast_blocks(raw_rows)?;
                gemm_tq1_0_dispatch(
                    resolved,
                    blocks,
                    y,
                    nb_q8,
                    nrows,
                    1,
                    out.as_mut_ptr(),
                    1,
                );
            } else {
                let blocks: &[BlockTQ2_0] = cast_blocks(raw_rows)?;
                gemm_tq2_0_dispatch(
                    resolved,
                    blocks,
                    y,
                    nb_q8,
                    nrows,
                    1,
                    out.as_mut_ptr(),
                    1,
                );
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        TensorType::Q5_0 | TensorType::Q8_0 if ctx.backend() != KernelBackend::Scalar => {
            let nb0 = ncols / QK8_0;
            let use512 = x86::avx512f_bw_available();
            match ty {
                TensorType::Q5_0 => {
                    let blocks: &[BlockQ5_0] = cast_blocks(raw_rows)?;
                    if use512 {
                        x86::gemm_q5_0_q8_0_avx512(
                            blocks, y, nb0, nrows, 1, out.as_mut_ptr(), 1,
                        );
                    } else {
                        x86::gemm_q5_0_q8_0_avx2(
                            blocks, y, nb0, nrows, 1, out.as_mut_ptr(), 1,
                        );
                    }
                }
                _ => {
                    let blocks: &[BlockQ8_0] = cast_blocks(raw_rows)?;
                    if use512 {
                        x86::gemm_q8_0_q8_0_avx512(
                            blocks, y, nb0, nrows, 1, out.as_mut_ptr(), 1,
                        );
                    } else {
                        x86::gemm_q8_0_q8_0_avx2(
                            blocks, y, nb0, nrows, 1, out.as_mut_ptr(), 1,
                        );
                    }
                }
            }
            return Ok(());
        }
        _ => {}
    }
    let row_bytes = ty
        .row_bytes(ncols)
        .ok_or("fused MoE: bad row shape")?;
    for r in 0..nrows {
        let row = &raw_rows[r * row_bytes..(r + 1) * row_bytes];
        out[r] = unsafe { dot_q8_0_family(resolved, ty, row, y)? };
    }
    Ok(())
}

#[inline]
fn row_chunks(rows: usize, threads: usize) -> (usize, usize) {
    let target = (threads * 2).max(1);
    let chunk = rows.div_ceil(target).max(1);
    (chunk, rows.div_ceil(chunk))
}

/// Run the fused single-token expert FFN for `experts` (in routing order):
/// writes each expert's down output into `scratch.down` (`expert_index *
/// ncols_in`). Returns `Ok(false)` when the shape/types are not eligible
/// (caller falls back to its generic per-expert path).
pub fn moe_ffn_decode(
    ctx: &ComputeContext,
    experts: &[MoeFfnExpert<'_>],
    x: &[f32],
    scratch: &mut MoeDecodeScratch<'_>,
) -> Result<bool, String> {
    let Some(first) = experts.first() else {
        return Ok(false);
    };
    let ncols_in = first.gate.ncols;
    let width = first.gate.nrows;
    let resolved = ctx.resolved();
    if !moe_ffn_supported(
        resolved,
        first.gate.ty,
        first.up.ty,
        first.down.ty,
        ncols_in,
        width,
    ) {
        return Ok(false);
    }
    if x.len() != ncols_in || width == 0 || ncols_in == 0 {
        return Ok(false);
    }
    let family = family_of(first.gate.ty).unwrap();
    for e in experts {
        if family_of(e.gate.ty) != Some(family)
            || family_of(e.up.ty) != Some(family)
            || family_of(e.down.ty) != Some(family)
        {
            return Ok(false);
        }
        if e.gate.nrows != width
            || e.up.nrows != width
            || e.gate.ncols != ncols_in
            || e.up.ncols != ncols_in
            || e.down.nrows != ncols_in
            || e.down.ncols != width
            || e.gate.data.len() != width * e.gate.ty.row_bytes(ncols_in).unwrap_or(0)
            || e.up.data.len() != width * e.up.ty.row_bytes(ncols_in).unwrap_or(0)
            || e.down.data.len() != ncols_in * e.down.ty.row_bytes(width).unwrap_or(0)
        {
            return Ok(false);
        }
    }
    let n_exp = experts.len();
    let threads = ctx.threads().min(MOE_DECODE_LANES).max(1);
    let (block_elems, nb_in_total, nb_width) = match family {
        Family::KQuant => (QK_K, ncols_in / QK_K, width / QK_K),
        Family::Q8_0 => (QK8_0, ncols_in / QK8_0, width / QK8_0),
    };
    let _ = block_elems;
    if scratch.hidden.len() < n_exp * width
        || scratch.down.len() < n_exp * ncols_in
        || scratch.worker_up.len() < threads * width
    {
        return Ok(false);
    }
    match family {
        Family::KQuant => {
            if scratch.q8_k_in.len() < nb_in_total
                || scratch.q8_k_hidden.len() < n_exp * nb_width
            {
                return Ok(false);
            }
        }
        Family::Q8_0 => {
            if scratch.q8_0_in.len() < nb_in_total
                || scratch.q8_0_hidden.len() < n_exp * nb_width
            {
                return Ok(false);
            }
        }
    }
    match family {
        Family::KQuant => quantize_row_q8_k(ctx, x, &mut scratch.q8_k_in[..nb_in_total]),
        Family::Q8_0 => quantize_row_q8_0(ctx, x, &mut scratch.q8_0_in[..nb_in_total]),
    }

    let MoeDecodeScratch {
        hidden,
        down,
        worker_up,
        q8_k_in,
        q8_0_in,
        q8_k_hidden,
        q8_0_hidden,
    } = scratch;
    let hidden_ptr = hidden.as_mut_ptr() as usize;
    let down_ptr = down.as_mut_ptr() as usize;
    let up_ptr = worker_up.as_mut_ptr() as usize;
    let y_k: &[BlockQ8_K] = match family {
        Family::KQuant => &q8_k_in[..nb_in_total],
        Family::Q8_0 => &[],
    };
    let y_0: &[BlockQ8_0] = match family {
        Family::KQuant => &[],
        Family::Q8_0 => &q8_0_in[..nb_in_total],
    };

    // Phase 1: gate/up rows + SwiGLU for every expert in one dynamic dispatch.
    let (gate_chunk, gate_tasks) = row_chunks(width, threads);
    let total1 = n_exp * gate_tasks;
    let failed = AtomicBool::new(false);
    {
        let failed_ref = &failed;
        ctx.parallel_for_limited(total1, threads, |wid: usize, task: usize| {
            let e = task / gate_tasks;
            let c = task % gate_tasks;
            let r0 = c * gate_chunk;
            if r0 >= width {
                return;
            }
            let r1 = (r0 + gate_chunk).min(width);
            let count = r1 - r0;
            let expert = unsafe { *experts.get_unchecked(e) };
            let (Some(gate_rb), Some(up_rb)) = (
                expert.gate.ty.row_bytes(ncols_in),
                expert.up.ty.row_bytes(ncols_in),
            ) else {
                failed_ref.store(true, Ordering::Relaxed);
                return;
            };
            let lane = wid.min(threads - 1);
            unsafe {
                let gate_rows = &expert.gate.data[r0 * gate_rb..r1 * gate_rb];
                let up_rows = &expert.up.data[r0 * up_rb..r1 * up_rb];
                let gate_out = core::slice::from_raw_parts_mut(
                    (hidden_ptr as *mut f32).add(e * width + r0),
                    count,
                );
                let up_out = core::slice::from_raw_parts_mut(
                    (up_ptr as *mut f32).add(lane * width),
                    count,
                );
                let res = match family {
                    Family::KQuant => matvec_rows_q8k(
                        ctx,
                        resolved,
                        expert.gate.ty,
                        gate_rows,
                        count,
                        ncols_in,
                        y_k,
                        gate_out,
                    )
                    .and_then(|_| {
                        matvec_rows_q8k(
                            ctx,
                            resolved,
                            expert.up.ty,
                            up_rows,
                            count,
                            ncols_in,
                            y_k,
                            up_out,
                        )
                    }),
                    Family::Q8_0 => matvec_rows_q8_0(
                        ctx,
                        resolved,
                        expert.gate.ty,
                        gate_rows,
                        count,
                        ncols_in,
                        y_0,
                        gate_out,
                    )
                    .and_then(|_| {
                        matvec_rows_q8_0(
                            ctx,
                            resolved,
                            expert.up.ty,
                            up_rows,
                            count,
                            ncols_in,
                            y_0,
                            up_out,
                        )
                    }),
                };
                if res.is_err() {
                    failed_ref.store(true, Ordering::Relaxed);
                    return;
                }
                silu_mul(ctx, gate_out, up_out);
            }
        });
    }
    if failed.load(Ordering::Relaxed) {
        return Err("fused MoE gate/up dispatch failed".into());
    }

    // Quantize each expert's SwiGLU hidden row for its down projection.
    match family {
        Family::KQuant => {
            for e in 0..n_exp {
                quantize_row_q8_k(
                    ctx,
                    &hidden[e * width..(e + 1) * width],
                    &mut q8_k_hidden[e * nb_width..(e + 1) * nb_width],
                );
            }
        }
        Family::Q8_0 => {
            for e in 0..n_exp {
                quantize_row_q8_0(
                    ctx,
                    &hidden[e * width..(e + 1) * width],
                    &mut q8_0_hidden[e * nb_width..(e + 1) * nb_width],
                );
            }
        }
    }

    // Phase 2: down rows for every expert in one dynamic dispatch.
    let (down_chunk, down_tasks) = row_chunks(ncols_in, threads);
    let total2 = n_exp * down_tasks;
    let failed = AtomicBool::new(false);
    {
        let failed_ref = &failed;
        ctx.parallel_for_limited(total2, threads, |_wid: usize, task: usize| {
            let e = task / down_tasks;
            let c = task % down_tasks;
            let r0 = c * down_chunk;
            if r0 >= ncols_in {
                return;
            }
            let r1 = (r0 + down_chunk).min(ncols_in);
            let count = r1 - r0;
            let expert = unsafe { *experts.get_unchecked(e) };
            let Some(down_rb) = expert.down.ty.row_bytes(width) else {
                failed_ref.store(true, Ordering::Relaxed);
                return;
            };
            unsafe {
                let down_rows = &expert.down.data[r0 * down_rb..r1 * down_rb];
                let out = core::slice::from_raw_parts_mut(
                    (down_ptr as *mut f32).add(e * ncols_in + r0),
                    count,
                );
                let res = match family {
                    Family::KQuant => matvec_rows_q8k(
                        ctx,
                        resolved,
                        expert.down.ty,
                        down_rows,
                        count,
                        width,
                        &q8_k_hidden[e * nb_width..(e + 1) * nb_width],
                        out,
                    ),
                    Family::Q8_0 => matvec_rows_q8_0(
                        ctx,
                        resolved,
                        expert.down.ty,
                        down_rows,
                        count,
                        width,
                        &q8_0_hidden[e * nb_width..(e + 1) * nb_width],
                        out,
                    ),
                };
                if res.is_err() {
                    failed_ref.store(true, Ordering::Relaxed);
                }
            }
        });
    }
    if failed.load(Ordering::Relaxed) {
        return Err("fused MoE down dispatch failed".into());
    }
    Ok(true)
}
