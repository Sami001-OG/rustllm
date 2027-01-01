//! aarch64 NEON kernels.
//!
//! Two families live here:
//! * baseline NEON (`target_feature = "neon"`), available on every AArch64 CPU;
//! * dot-product NEON (`target_feature = "neon,dotprod"`), using `sdot`/`vdotq_s32`
//!   for 4-way int8 dot products, selected at runtime.
//!
//! All functions are `unsafe` because they require the corresponding CPU
//! features; the safe dispatch layer in `lib.rs` performs runtime detection.

#![cfg(target_arch = "aarch64")]

use crate::quant::*;
use core::arch::aarch64::*;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn hsum_f32(v: float32x4_t) -> f32 {
    vaddvq_f32(v)
}

/// Baseline NEON signed int8 dot product of 16 bytes (widening multiply +
/// pairwise add-long). Available without the optional dotprod extension.
/// Convert one IEEE binary16 value to f32 with the NEON FCVTL instruction.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn h2f(h: u16) -> f32 {
    let hv = vdup_n_u16(h);
    let f = vcvt_f32_f16(vreinterpret_f16_u16(hv));
    vgetq_lane_f32::<0>(f)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot16_base(a: int8x16_t, b: int8x16_t, acc: int32x4_t) -> int32x4_t {
    let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let hi = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    vpadalq_s16(vpadalq_s16(acc, lo), hi)
}

// ---------------------------------------------------------------------------
// Vector math (shared by RMSNorm / SiLU / Softmax)
// ---------------------------------------------------------------------------

const LOG2E: f32 = core::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;

/// Vectorized `exp(x)` for `x <= 0` (arguments below -87 are flushed to ~0).
/// Maximum relative error is well under 1e-6 over the useful range.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn exp_nonpos(v: float32x4_t) -> float32x4_t {
    let v = vmaxq_f32(v, vdupq_n_f32(-87.0));
    let n = vcvtnq_s32_f32(vmulq_n_f32(v, LOG2E));
    let nf = vcvtq_f32_s32(n);
    // Cody-Waite range reduction: r = v - n*ln2, |r| <= ln2/2
    let mut r = vfmaq_n_f32(v, nf, -LN2_HI);
    r = vfmaq_n_f32(r, nf, -LN2_LO);
    // Degree-6 Taylor/minimax polynomial for exp(r).
    let mut p = vdupq_n_f32(1.0 / 720.0);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    // 2^n via exponent field; n is in [-126, 0] after the clamp above.
    let scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23));
    vmulq_f32(p, scale)
}

#[target_feature(enable = "neon")]
pub unsafe fn vec_add_inplace(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = vaddq_f32(vld1q_f32(dp.add(i)), vld1q_f32(sp.add(i)));
        let a1 = vaddq_f32(vld1q_f32(dp.add(i + 4)), vld1q_f32(sp.add(i + 4)));
        let a2 = vaddq_f32(vld1q_f32(dp.add(i + 8)), vld1q_f32(sp.add(i + 8)));
        let a3 = vaddq_f32(vld1q_f32(dp.add(i + 12)), vld1q_f32(sp.add(i + 12)));
        vst1q_f32(dp.add(i), a0);
        vst1q_f32(dp.add(i + 4), a1);
        vst1q_f32(dp.add(i + 8), a2);
        vst1q_f32(dp.add(i + 12), a3);
        i += 16;
    }
    while i + 4 <= n {
        let a = vaddq_f32(vld1q_f32(dp.add(i)), vld1q_f32(sp.add(i)));
        vst1q_f32(dp.add(i), a);
        i += 4;
    }
    while i < n {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn vec_scale_add(out: &mut [f32], p: f32, v: &[f32]) {
    debug_assert_eq!(out.len(), v.len());
    let n = out.len();
    let op = out.as_mut_ptr();
    let vp = v.as_ptr();
    let pv = vdupq_n_f32(p);
    let mut i = 0usize;
    while i + 16 <= n {
        let o0 = vfmaq_f32(vld1q_f32(op.add(i)), vld1q_f32(vp.add(i)), pv);
        let o1 = vfmaq_f32(vld1q_f32(op.add(i + 4)), vld1q_f32(vp.add(i + 4)), pv);
        let o2 = vfmaq_f32(vld1q_f32(op.add(i + 8)), vld1q_f32(vp.add(i + 8)), pv);
        let o3 = vfmaq_f32(vld1q_f32(op.add(i + 12)), vld1q_f32(vp.add(i + 12)), pv);
        vst1q_f32(op.add(i), o0);
        vst1q_f32(op.add(i + 4), o1);
        vst1q_f32(op.add(i + 8), o2);
        vst1q_f32(op.add(i + 12), o3);
        i += 16;
    }
    while i + 4 <= n {
        let o = vfmaq_f32(vld1q_f32(op.add(i)), vld1q_f32(vp.add(i)), pv);
        vst1q_f32(op.add(i), o);
        i += 4;
    }
    while i < n {
        *op.add(i) += p * *vp.add(i);
        i += 1;
    }
}

/// `out[t] = sum_j weights[t, j] * v[j]` for `t in 0..n_vec`.
#[target_feature(enable = "neon")]
pub unsafe fn weighted_sum(weights: &[f32], v: &[f32], out: &mut [f32], n_vec: usize, dim: usize) {
    debug_assert!(v.len() >= n_vec * dim);
    debug_assert_eq!(out.len(), dim);
    for o in out.iter_mut() {
        *o = 0.0;
    }
    for t in 0..n_vec {
        let p = weights[t];
        if p == 0.0 {
            continue;
        }
        vec_scale_add(out, p, &v[t * dim..t * dim + dim]);
    }
}

/// Dot product of an F16 vector with an F32 vector using FCVTL + FMA.
#[target_feature(enable = "neon")]
pub unsafe fn dot_f16_f32(a: &[u16], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let h = vld1q_u16(ap.add(i));
        let lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h)));
        let hi = vcvt_high_f32_f16(vreinterpretq_f16_u16(h));
        acc0 = vfmaq_f32(acc0, lo, vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, hi, vld1q_f32(bp.add(i + 4)));
        i += 8;
    }
    let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        s += h2f(*ap.add(i)) * *bp.add(i);
        i += 1;
    }
    s
}

// FCVTAS rounds exact halves away from zero, matching Rust f32::round.
// Narrow with saturation, then exclude -128 as required by both formats.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn quant16(x: *const f32, scale: f32) -> int8x16_t {
    let a = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x), scale));
    let b = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x.add(4)), scale));
    let c = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x.add(8)), scale));
    let d = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x.add(12)), scale));
    let lo = vqmovn_high_s32(vqmovn_s32(a), b);
    let hi = vqmovn_high_s32(vqmovn_s32(c), d);
    vmaxq_s8(vqmovn_high_s16(vqmovn_s16(lo), hi), vdupq_n_s8(-127))
}

#[target_feature(enable = "neon")]
pub unsafe fn quantize_row_q8_0(x: &[f32], dst: &mut [BlockQ8_0]) {
    for (src, block) in x.as_chunks::<32>().0.iter().zip(dst) {
        let mut max = vdupq_n_f32(0.);
        for chunk in src.as_chunks::<4>().0 {
            max = vmaxnmq_f32(max, vabsq_f32(vld1q_f32(chunk.as_ptr())));
        }
        let d = vmaxvq_f32(max) / 127.;
        let scale = if d == 0. { 0. } else { 1. / d };
        block.d = f32_to_f16(d);
        vst1q_s8(block.qs.as_mut_ptr(), quant16(src.as_ptr(), scale));
        vst1q_s8(block.qs.as_mut_ptr().add(16), quant16(src.as_ptr().add(16), scale));
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn quantize_row_q8_k(x: &[f32], dst: &mut [BlockQ8_K]) {
    for (src, block) in x.as_chunks::<256>().0.iter().zip(dst) {
        // The sign of the first absolute maximum is part of the format.
        let mut max = vdupq_n_f32(0.);
        for chunk in src.as_chunks::<4>().0 {
            max = vmaxq_f32(max, vabsq_f32(vld1q_f32(chunk.as_ptr())));
        }
        let magnitude = vmaxvq_f32(max);
        // Also preserve the reference's handling of NaNs and tiny scales.
        if !magnitude.is_finite() || magnitude < f32::MIN_POSITIVE * 128. {
            crate::scalar::quantize_row_q8_k(src, core::slice::from_mut(block));
            continue;
        }
        let peak = src.iter().find(|v| v.abs() == magnitude).copied().unwrap_or(magnitude);
        let scale = -127. / peak;
        block.d = 1. / scale;
        for (i, values) in src.as_chunks::<16>().0.iter().enumerate() {
            let q = quant16(values.as_ptr(), scale);
            block.bsums[i] = vaddlvq_s8(q);
            vst1q_s8(block.qs.as_mut_ptr().add(16 * i), q);
        }
    }
}

/// Vectorized Q8_0 -> F32 block dequantization (used for Q8_0 KV cache).
#[target_feature(enable = "neon")]
pub unsafe fn dequantize_q8_0(blocks: &[BlockQ8_0], out: &mut [f32]) {
    debug_assert_eq!(blocks.len() * 32, out.len());
    let op = out.as_mut_ptr();
    for (i, b) in blocks.iter().enumerate() {
        let dv = vdupq_n_f32(h2f(b.d));
        let p = b.qs.as_ptr();
        let dst = op.add(i * 32);
        let mut g = 0usize;
        while g < 4 {
            let b8 = vld1_s8(p.add(g * 8));
            let i16v = vmovl_s8(b8);
            let f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(i16v))), dv);
            let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(i16v))), dv);
            vst1q_f32(dst.add(g * 8), f0);
            vst1q_f32(dst.add(g * 8 + 4), f1);
            g += 1;
        }
    }
}

/// Vectorized F16 -> F32 conversion using hardware FCVTL.
#[target_feature(enable = "neon")]
pub unsafe fn dequantize_f16(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let h = vld1q_u16(sp.add(i));
        let lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h)));
        let hi = vcvt_high_f32_f16(vreinterpretq_f16_u16(h));
        vst1q_f32(dp.add(i), lo);
        vst1q_f32(dp.add(i + 4), hi);
        i += 8;
    }
    while i + 4 <= n {
        let h = vld1_u16(sp.add(i));
        let f = vcvt_f32_f16(vreinterpret_f16_u16(h));
        vst1q_f32(dp.add(i), f);
        i += 4;
    }
    while i < n {
        *dp.add(i) = h2f(*sp.add(i));
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
        s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut s = hsum_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    while i < n {
        s += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "neon")]
pub unsafe fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len();
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = vld1q_f32(xp.add(i));
        let v1 = vld1q_f32(xp.add(i + 4));
        let v2 = vld1q_f32(xp.add(i + 8));
        let v3 = vld1q_f32(xp.add(i + 12));
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
        s2 = vfmaq_f32(s2, v2, v2);
        s3 = vfmaq_f32(s3, v3, v3);
        i += 16;
    }
    while i + 4 <= n {
        let v = vld1q_f32(xp.add(i));
        s0 = vfmaq_f32(s0, v, v);
        i += 4;
    }
    let mut sum = hsum_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    while i < n {
        let v = *xp.add(i);
        sum += v * v;
        i += 1;
    }
    let scale = 1.0f32 / (sum / n as f32 + eps).sqrt();
    let sv = vdupq_n_f32(scale);
    i = 0;
    while i + 16 <= n {
        let o0 = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i)), sv), vld1q_f32(wp.add(i)));
        let o1 = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 4)), sv), vld1q_f32(wp.add(i + 4)));
        let o2 = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 8)), sv), vld1q_f32(wp.add(i + 8)));
        let o3 = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 12)), sv), vld1q_f32(wp.add(i + 12)));
        vst1q_f32(op.add(i), o0);
        vst1q_f32(op.add(i + 4), o1);
        vst1q_f32(op.add(i + 8), o2);
        vst1q_f32(op.add(i + 12), o3);
        i += 16;
    }
    while i + 4 <= n {
        let o = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i)), sv), vld1q_f32(wp.add(i)));
        vst1q_f32(op.add(i), o);
        i += 4;
    }
    while i < n {
        *op.add(i) = *xp.add(i) * scale * *wp.add(i);
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn silu_mul(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    let n = gate.len();
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let neg_one = vdupq_n_f32(-1.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let x = vld1q_f32(gp.add(i));
        let ax = vabsq_f32(x);
        let e = exp_nonpos(vmulq_f32(ax, neg_one));
        // sigmoid(x): x >= 0 -> 1/(1+e^-x); x < 0 -> e^x/(1+e^x)
        let pos = vdivq_f32(one, vaddq_f32(one, e));
        let neg = vdivq_f32(e, vaddq_f32(one, e));
        let is_neg = vcltq_f32(x, zero);
        let sig = vbslq_f32(is_neg, neg, pos);
        let r = vmulq_f32(vmulq_f32(x, sig), vld1q_f32(up_p.add(i)));
        vst1q_f32(gp.add(i), r);
        i += 4;
    }
    while i < n {
        let x = *gp.add(i);
        let e = (-x.abs()).exp();
        let sig = if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) };
        *gp.add(i) = x * sig * *up_p.add(i);
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn silu(x: &mut [f32]) {
    let n = x.len();
    let xp = x.as_mut_ptr();
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let v = vld1q_f32(xp.add(i));
        let e = exp_nonpos(vmulq_f32(vabsq_f32(v), vdupq_n_f32(-1.0)));
        let sig = vbslq_f32(vcltq_f32(v, zero), vdivq_f32(e, vaddq_f32(one, e)), vdivq_f32(one, vaddq_f32(one, e)));
        vst1q_f32(xp.add(i), vmulq_f32(v, sig));
        i += 4;
    }
    while i < n {
        let v = *xp.add(i);
        let e = (-v.abs()).exp();
        let sig = if v >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) };
        *xp.add(i) = v * sig;
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn softmax(x: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let xp = x.as_mut_ptr();
    // Pass 1: max
    let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 4 <= n {
        vmax = vmaxq_f32(vmax, vld1q_f32(xp.add(i)));
        i += 4;
    }
    let mut max = vmaxvq_f32(vmax);
    while i < n {
        max = max.max(*xp.add(i));
        i += 1;
    }
    // Pass 2: exp(x - max), fused with sum, overwriting x.
    let m = vdupq_n_f32(max);
    let mut vsum = vdupq_n_f32(0.0);
    i = 0;
    while i + 4 <= n {
        let e = exp_nonpos(vsubq_f32(vld1q_f32(xp.add(i)), m));
        vst1q_f32(xp.add(i), e);
        vsum = vaddq_f32(vsum, e);
        i += 4;
    }
    let mut sum = vaddvq_f32(vsum);
    while i < n {
        let e = (*xp.add(i) - max).exp();
        *xp.add(i) = e;
        sum += e;
        i += 1;
    }
    // Pass 3: normalize
    let inv = vdupq_n_f32(1.0 / sum);
    i = 0;
    while i + 4 <= n {
        vst1q_f32(xp.add(i), vmulq_f32(vld1q_f32(xp.add(i)), inv));
        i += 4;
    }
    while i < n {
        *xp.add(i) *= 1.0 / sum;
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn rope_neox(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = rope_dim / 2;
    debug_assert!(cos.len() >= half && sin.len() >= half);
    let base = x.as_mut_ptr();
    for h in 0..n_heads {
        let p = base.add(h * head_dim);
        let mut j = 0usize;
        while j + 4 <= half {
            let a = vld1q_f32(p.add(j));
            let b = vld1q_f32(p.add(half + j));
            let c = vld1q_f32(cos.as_ptr().add(j));
            let s = vld1q_f32(sin.as_ptr().add(j));
            let ra = vsubq_f32(vmulq_f32(a, c), vmulq_f32(b, s));
            let rb = vaddq_f32(vmulq_f32(a, s), vmulq_f32(b, c));
            vst1q_f32(p.add(j), ra);
            vst1q_f32(p.add(half + j), rb);
            j += 4;
        }
        while j < half {
            let a = *p.add(j);
            let b = *p.add(half + j);
            let c = *cos.as_ptr().add(j);
            let s = *sin.as_ptr().add(j);
            *p.add(j) = a * c - b * s;
            *p.add(half + j) = a * s + b * c;
            j += 1;
        }
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn rope_adjacent(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = rope_dim / 2;
    debug_assert!(cos.len() >= half && sin.len() >= half);
    let base = x.as_mut_ptr();
    for h in 0..n_heads {
        let p = base.add(h * head_dim);
        let mut j = 0usize; // index in pairs
        while j + 4 <= half {
            let v0 = vld1q_f32(p.add(2 * j));
            let v1 = vld1q_f32(p.add(2 * j + 4));
            let even = vuzp1q_f32(v0, v1); // pair element 0 of 4 pairs
            let odd = vuzp2q_f32(v0, v1); // pair element 1 of 4 pairs
            let c = vld1q_f32(cos.as_ptr().add(j));
            let s = vld1q_f32(sin.as_ptr().add(j));
            let re = vsubq_f32(vmulq_f32(even, c), vmulq_f32(odd, s));
            let ro = vaddq_f32(vmulq_f32(even, s), vmulq_f32(odd, c));
            let lo = vzip1q_f32(re, ro);
            let hi = vzip2q_f32(re, ro);
            vst1q_f32(p.add(2 * j), lo);
            vst1q_f32(p.add(2 * j + 4), hi);
            j += 4;
        }
        while j < half {
            let a = *p.add(2 * j);
            let b = *p.add(2 * j + 1);
            let c = *cos.as_ptr().add(j);
            let s = *sin.as_ptr().add(j);
            *p.add(2 * j) = a * c - b * s;
            *p.add(2 * j + 1) = a * s + b * c;
            j += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Quantized dot products: baseline NEON (no dotprod)
// ---------------------------------------------------------------------------

#[target_feature(enable = "neon")]
pub unsafe fn dot_q4_0_q8_0_base(x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let eight = vdupq_n_s8(8);
    let mut acc = vdupq_n_f32(0.0);
    for (xb, yb) in x.iter().zip(y.iter()) {
        let q = vld1q_u8(xb.qs.as_ptr());
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);
        let y0 = vld1q_s8(yb.qs.as_ptr());
        let y1 = vld1q_s8(yb.qs.as_ptr().add(16));
        let mut p = dot16_base(lo, y0, vdupq_n_s32(0));
        p = dot16_base(hi, y1, p);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * h2f(yb.d));
    }
    hsum_f32(acc)
}

const fn make_b2b_table() -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut out = 0u64;
        let mut bit = 0usize;
        while bit < 8 {
            if v & (1 << bit) == 0 {
                out |= 0x10u64 << (8 * bit);
            }
            bit += 1;
        }
        t[v] = out;
        v += 1;
    }
    t
}
static TABLE_B2B_1: [u64; 256] = make_b2b_table();

const fn make_b2b_set_table() -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut out = 0u64;
        let mut bit = 0usize;
        while bit < 8 {
            if v & (1 << bit) != 0 {
                out |= 0x10u64 << (8 * bit);
            }
            bit += 1;
        }
        t[v] = out;
        v += 1;
    }
    t
}
/// For each byte value, eight output bytes: 0x10 where the input bit is one.
static TABLE_B2B_SET: [u64; 256] = make_b2b_set_table();

#[inline(always)]
unsafe fn q5_0_set_bits(qh: u32) -> [u64; 4] {
    [
        TABLE_B2B_SET[(qh & 0xff) as usize],
        TABLE_B2B_SET[((qh >> 8) & 0xff) as usize],
        TABLE_B2B_SET[((qh >> 16) & 0xff) as usize],
        TABLE_B2B_SET[((qh >> 24) & 0xff) as usize],
    ]
}

// ---------------------------------------------------------------------------
// i8mm (ARMv8.6 integer matrix multiply extension) paths.
//
// Rust's `vusdotq_s32` intrinsic is still unstable, so the single instruction
// is emitted with inline assembly. Runtime dispatch only reaches these
// functions when both `i8mm` and `dotprod` are reported by the CPU.
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "neon,i8mm")]
unsafe fn usdot_s32(acc: int32x4_t, u: uint8x16_t, s: int8x16_t) -> int32x4_t {
    let mut out = acc;
    core::arch::asm!(
        "usdot {acc:v}.4s, {u:v}.16b, {s:v}.16b",
        acc = inout(vreg) out,
        u = in(vreg) u,
        s = in(vreg) s,
        options(pure, nomem, nostack)
    );
    out
}

/// Q4_0 x Q8_0 dot via i8mm `usdot` (unsigned nibbles + signed activations,
/// biased by `-8 * sum(q8)`).
#[target_feature(enable = "neon,i8mm")]
pub unsafe fn dot_q4_0_q8_0_i8mm(x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let nb = x.len();
    let mut i = 0usize;
    while i + 1 < nb {
        let (xb0, yb0, xb1, yb1) = (&x[i], &y[i], &x[i + 1], &y[i + 1]);
        let q0 = vld1q_u8(xb0.qs.as_ptr());
        let q1 = vld1q_u8(xb1.qs.as_ptr());
        let y0l = vld1q_s8(yb0.qs.as_ptr());
        let y0h = vld1q_s8(yb0.qs.as_ptr().add(16));
        let y1l = vld1q_s8(yb1.qs.as_ptr());
        let y1h = vld1q_s8(yb1.qs.as_ptr().add(16));
        let b0 = (vaddlvq_s8(y0l) as i32 + vaddlvq_s8(y0h) as i32) * 8;
        let b1 = (vaddlvq_s8(y1l) as i32 + vaddlvq_s8(y1h) as i32) * 8;
        let p0 = usdot_s32(zero, vandq_u8(q0, m4b), y0l);
        let p0 = usdot_s32(p0, vshrq_n_u8(q0, 4), y0h);
        let p1 = usdot_s32(zero, vandq_u8(q1, m4b), y1l);
        let p1 = usdot_s32(p1, vshrq_n_u8(q1, 4), y1h);
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(vaddq_s32(p0, vdupq_n_s32(-b0))), h2f(xb0.d) * h2f(yb0.d));
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(vaddq_s32(p1, vdupq_n_s32(-b1))), h2f(xb1.d) * h2f(yb1.d));
        i += 2;
    }
    if i < nb {
        let (xb, yb) = (&x[i], &y[i]);
        let q = vld1q_u8(xb.qs.as_ptr());
        let yl = vld1q_s8(yb.qs.as_ptr());
        let yh = vld1q_s8(yb.qs.as_ptr().add(16));
        let bias = (vaddlvq_s8(yl) as i32 + vaddlvq_s8(yh) as i32) * 8;
        let p = usdot_s32(zero, vandq_u8(q, m4b), yl);
        let p = usdot_s32(p, vshrq_n_u8(q, 4), yh);
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(vaddq_s32(p, vdupq_n_s32(-bias))), h2f(xb.d) * h2f(yb.d));
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
}

/// Q4_1 (affine min) x Q8_0 dot using dotprod; the constant activation sum
/// per 32-value block contributes the `m * sum(q8)` term.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_1_q8_0(x: &[BlockQ4_1], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);
    let mut addf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let q = vld1q_u8(xb.qs.as_ptr());
        let lo = vreinterpretq_s8_u8(vandq_u8(q, m4b));
        let hi = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
        let yl = vld1q_s8(yb.qs.as_ptr());
        let yh = vld1q_s8(yb.qs.as_ptr().add(16));
        let p = vdotq_s32(vdotq_s32(zero, lo, yl), hi, yh);
        let sumq = (vaddlvq_s8(yl) as i32) + (vaddlvq_s8(yh) as i32);
        let yd = h2f(yb.d);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * yd);
        addf += sumq as f32 * h2f(xb.m) * yd;
    }
    vaddvq_f32(acc) + addf
}

/// Q5_1 (affine min, 5-bit unsigned codes) x Q8_0 dot using dotprod.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q5_1_q8_0(x: &[BlockQ5_1], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);
    let mut addf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let t = q5_0_set_bits(u32::from_le_bytes(xb.qh));
        let slo = vld1q_u8(t.as_ptr() as *const u8);
        let shi = vld1q_u8((t.as_ptr() as *const u8).add(16));
        let q = vld1q_u8(xb.qs.as_ptr());
        let lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q, m4b), slo));
        let hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q, 4), shi));
        let yl = vld1q_s8(yb.qs.as_ptr());
        let yh = vld1q_s8(yb.qs.as_ptr().add(16));
        let p = vdotq_s32(vdotq_s32(zero, lo, yl), hi, yh);
        let sumq = (vaddlvq_s8(yl) as i32) + (vaddlvq_s8(yh) as i32);
        let yd = h2f(yb.d);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * yd);
        addf += sumq as f32 * h2f(xb.m) * yd;
    }
    vaddvq_f32(acc) + addf
}

/// Q5_0 x Q8_0 dot via i8mm `usdot` (unsigned 5-bit codes + signed activations,
/// biased by `-16 * sum(q8)`).
#[target_feature(enable = "neon,i8mm")]
pub unsafe fn dot_q5_0_q8_0_i8mm(x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);
    for (xb, yb) in x.iter().zip(y.iter()) {
        let t = q5_0_set_bits(u32::from_le_bytes(xb.qh));
        let slo = vld1q_u8(t.as_ptr() as *const u8);
        let shi = vld1q_u8((t.as_ptr() as *const u8).add(16));
        let q = vld1q_u8(xb.qs.as_ptr());
        let lo = vorrq_u8(vandq_u8(q, m4b), slo);
        let hi = vorrq_u8(vshrq_n_u8(q, 4), shi);
        let yl = vld1q_s8(yb.qs.as_ptr());
        let yh = vld1q_s8(yb.qs.as_ptr().add(16));
        let bias = (vaddlvq_s8(yl) as i32 + vaddlvq_s8(yh) as i32) * 16;
        let p = usdot_s32(usdot_s32(zero, lo, yl), hi, yh);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(vaddq_s32(p, vdupq_n_s32(-bias))), h2f(xb.d) * h2f(yb.d));
    }
    vaddvq_f32(acc)
}

/// Four-row Q4_0 GEMV using i8mm `usdot`; activation sums are computed once per
/// block and shared by all four rows.
#[target_feature(enable = "neon,i8mm")]
pub unsafe fn gemv_q4_0_q8_0_i8mm(x: &[BlockQ4_0], y: &[BlockQ8_0], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= nrows {
        let rows = [
            xp.add(r * nb),
            xp.add((r + 1) * nb),
            xp.add((r + 2) * nb),
            xp.add((r + 3) * nb),
        ];
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        for b in 0..nb {
            let yb = y.get_unchecked(b);
            let yl = vld1q_s8(yb.qs.as_ptr());
            let yh = vld1q_s8(yb.qs.as_ptr().add(16));
            let yd = h2f(yb.d);
            let bias = (vaddlvq_s8(yl) as i32 + vaddlvq_s8(yh) as i32) * 8;
            let biasv = vdupq_n_s32(-bias);
            macro_rules! row {
                ($acc:ident, $ptr:expr) => {{
                    let xb = &*$ptr.add(b);
                    let q = vld1q_u8(xb.qs.as_ptr());
                    let p = usdot_s32(zero, vandq_u8(q, m4b), yl);
                    let p = usdot_s32(p, vshrq_n_u8(q, 4), yh);
                    $acc = vfmaq_n_f32($acc, vcvtq_f32_s32(vaddq_s32(p, biasv)), h2f(xb.d) * yd);
                }};
            }
            row!(a0, rows[0]);
            row!(a1, rows[1]);
            row!(a2, rows[2]);
            row!(a3, rows[3]);
        }
        out[r] = vaddvq_f32(a0);
        out[r + 1] = vaddvq_f32(a1);
        out[r + 2] = vaddvq_f32(a2);
        out[r + 3] = vaddvq_f32(a3);
        r += 4;
    }
    while r < nrows {
        let xb = &*xp.add(r * nb);
        out[r] = dot_q4_0_q8_0_i8mm(core::slice::from_raw_parts(xb, nb), y);
        r += 1;
    }
}

/// Four-row Q5_0 GEMV using i8mm `usdot`.
#[target_feature(enable = "neon,i8mm")]
pub unsafe fn gemv_q5_0_q8_0_i8mm(x: &[BlockQ5_0], y: &[BlockQ8_0], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= nrows {
        let rows = [
            xp.add(r * nb),
            xp.add((r + 1) * nb),
            xp.add((r + 2) * nb),
            xp.add((r + 3) * nb),
        ];
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        for b in 0..nb {
            let yb = y.get_unchecked(b);
            let yl = vld1q_s8(yb.qs.as_ptr());
            let yh = vld1q_s8(yb.qs.as_ptr().add(16));
            let yd = h2f(yb.d);
            let bias = (vaddlvq_s8(yl) as i32 + vaddlvq_s8(yh) as i32) * 16;
            let biasv = vdupq_n_s32(-bias);
            macro_rules! row {
                ($acc:ident, $ptr:expr) => {{
                    let xb = &*$ptr.add(b);
                    let t = q5_0_set_bits(u32::from_le_bytes(xb.qh));
                    let slo = vld1q_u8(t.as_ptr() as *const u8);
                    let shi = vld1q_u8((t.as_ptr() as *const u8).add(16));
                    let q = vld1q_u8(xb.qs.as_ptr());
                    let lo = vorrq_u8(vandq_u8(q, m4b), slo);
                    let hi = vorrq_u8(vshrq_n_u8(q, 4), shi);
                    let p = usdot_s32(zero, lo, yl);
                    let p = usdot_s32(p, hi, yh);
                    $acc = vfmaq_n_f32($acc, vcvtq_f32_s32(vaddq_s32(p, biasv)), h2f(xb.d) * yd);
                }};
            }
            row!(a0, rows[0]);
            row!(a1, rows[1]);
            row!(a2, rows[2]);
            row!(a3, rows[3]);
        }
        out[r] = vaddvq_f32(a0);
        out[r + 1] = vaddvq_f32(a1);
        out[r + 2] = vaddvq_f32(a2);
        out[r + 3] = vaddvq_f32(a3);
        r += 4;
    }
    while r < nrows {
        let xb = &*xp.add(r * nb);
        out[r] = dot_q5_0_q8_0_i8mm(core::slice::from_raw_parts(xb, nb), y);
        r += 1;
    }
}

#[inline(always)]
unsafe fn q5_0_high_bits_table(qh: u32) -> [u64; 4] {
    [
        TABLE_B2B_1[(qh & 0xff) as usize],
        TABLE_B2B_1[((qh >> 8) & 0xff) as usize],
        TABLE_B2B_1[((qh >> 16) & 0xff) as usize],
        TABLE_B2B_1[((qh >> 24) & 0xff) as usize],
    ]
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q5_0_q8_0_table(x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);
    for (xb, yb) in x.iter().zip(y.iter()) {
        let t = q5_0_high_bits_table(u32::from_le_bytes(xb.qh));
        let qhl = vld1q_s8(t.as_ptr() as *const i8);
        let qhh = vld1q_s8((t.as_ptr() as *const i8).add(16));
        let q = vld1q_u8(xb.qs.as_ptr());
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), qhl);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), qhh);
        let p = vdotq_s32(
            vdotq_s32(zero, lo, vld1q_s8(yb.qs.as_ptr())),
            hi,
            vld1q_s8(yb.qs.as_ptr().add(16)),
        );
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * h2f(yb.d));
    }
    hsum_f32(acc)
}

#[target_feature(enable = "neon")]
pub unsafe fn dot_q5_0_q8_0_base(x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let mut acc = vdupq_n_f32(0.0);
    for (xb, yb) in x.iter().zip(y.iter()) {
        let t = q5_0_high_bits_table(u32::from_le_bytes(xb.qh));
        let qhl = vld1q_s8(t.as_ptr() as *const i8);
        let qhh = vld1q_s8((t.as_ptr() as *const i8).add(16));
        let q = vld1q_u8(xb.qs.as_ptr());
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), qhl);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), qhh);
        let y0 = vld1q_s8(yb.qs.as_ptr());
        let y1 = vld1q_s8(yb.qs.as_ptr().add(16));
        let mut p = dot16_base(lo, y0, vdupq_n_s32(0));
        p = dot16_base(hi, y1, p);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * h2f(yb.d));
    }
    hsum_f32(acc)
}

#[target_feature(enable = "neon")]
pub unsafe fn dot_q8_0_q8_0_base(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut acc = vdupq_n_f32(0.0);
    for (xb, yb) in x.iter().zip(y.iter()) {
        let x0 = vld1q_s8(xb.qs.as_ptr());
        let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
        let y0 = vld1q_s8(yb.qs.as_ptr());
        let y1 = vld1q_s8(yb.qs.as_ptr().add(16));
        let p = dot16_base(x1, y1, dot16_base(x0, y0, vdupq_n_s32(0)));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * h2f(yb.d));
    }
    hsum_f32(acc)
}

// ---------------------------------------------------------------------------
// Multi-row legacy GEMV kernels (dotprod)
// ---------------------------------------------------------------------------
//
// Processing four output rows at once keeps the quantized activation block in
// registers for all four rows, removes 3/4 of the activation loads and scale
// conversions, and exposes four independent accumulator chains to the
// out-of-order pipeline. All four rows are contiguous in memory.

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q4_0_q8_0(x: &[BlockQ4_0], y: &[BlockQ8_0], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    let m4b = vdupq_n_u8(0x0f);
    let eight = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= nrows {
        let rows = [
            xp.add(r * nb),
            xp.add((r + 1) * nb),
            xp.add((r + 2) * nb),
            xp.add((r + 3) * nb),
        ];
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        for b in 0..nb {
            let yb = y.get_unchecked(b);
            let ylo = vld1q_s8(yb.qs.as_ptr());
            let yhi = vld1q_s8(yb.qs.as_ptr().add(16));
            let yd = h2f(yb.d);
            macro_rules! row {
                ($acc:ident, $ptr:expr) => {{
                    let xb = &*$ptr.add(b);
                    let q = vld1q_u8(xb.qs.as_ptr());
                    let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), eight);
                    let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);
                    let p = vdotq_s32(vdotq_s32(zero, lo, ylo), hi, yhi);
                    $acc = vfmaq_n_f32($acc, vcvtq_f32_s32(p), h2f(xb.d) * yd);
                }};
            }
            row!(a0, rows[0]);
            row!(a1, rows[1]);
            row!(a2, rows[2]);
            row!(a3, rows[3]);
        }
        out[r] = vaddvq_f32(a0);
        out[r + 1] = vaddvq_f32(a1);
        out[r + 2] = vaddvq_f32(a2);
        out[r + 3] = vaddvq_f32(a3);
        r += 4;
    }
    while r < nrows {
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let xb = &*xp.add(r * nb + b);
            let yb = y.get_unchecked(b);
            let q = vld1q_u8(xb.qs.as_ptr());
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), eight);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);
            let p = vdotq_s32(
                vdotq_s32(zero, lo, vld1q_s8(yb.qs.as_ptr())),
                hi,
                vld1q_s8(yb.qs.as_ptr().add(16)),
            );
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * h2f(yb.d));
        }
        out[r] = vaddvq_f32(acc);
        r += 1;
    }
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q5_0_q8_0(x: &[BlockQ5_0], y: &[BlockQ8_0], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= nrows {
        let rows = [
            xp.add(r * nb),
            xp.add((r + 1) * nb),
            xp.add((r + 2) * nb),
            xp.add((r + 3) * nb),
        ];
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        for b in 0..nb {
            let yb = y.get_unchecked(b);
            let ylo = vld1q_s8(yb.qs.as_ptr());
            let yhi = vld1q_s8(yb.qs.as_ptr().add(16));
            let yd = h2f(yb.d);
            macro_rules! row {
                ($acc:ident, $ptr:expr) => {{
                    let xb = &*$ptr.add(b);
                    let t = q5_0_high_bits_table(u32::from_le_bytes(xb.qh));
                    let qhl = vld1q_s8(t.as_ptr() as *const i8);
                    let qhh = vld1q_s8((t.as_ptr() as *const i8).add(16));
                    let q = vld1q_u8(xb.qs.as_ptr());
                    let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), qhl);
                    let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), qhh);
                    let p = vdotq_s32(vdotq_s32(zero, lo, ylo), hi, yhi);
                    $acc = vfmaq_n_f32($acc, vcvtq_f32_s32(p), h2f(xb.d) * yd);
                }};
            }
            row!(a0, rows[0]);
            row!(a1, rows[1]);
            row!(a2, rows[2]);
            row!(a3, rows[3]);
        }
        out[r] = vaddvq_f32(a0);
        out[r + 1] = vaddvq_f32(a1);
        out[r + 2] = vaddvq_f32(a2);
        out[r + 3] = vaddvq_f32(a3);
        r += 4;
    }
    while r < nrows {
        let xb = &*xp.add(r * nb);
        out[r] = dot_q5_0_q8_0_table(core::slice::from_raw_parts(xb, nb), y);
        r += 1;
    }
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q8_0_q8_0(x: &[BlockQ8_0], y: &[BlockQ8_0], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= nrows {
        let rows = [
            xp.add(r * nb),
            xp.add((r + 1) * nb),
            xp.add((r + 2) * nb),
            xp.add((r + 3) * nb),
        ];
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        // Two blocks span 68 bytes. Unroll in pairs to cover four streams
        // with one hint per stream, keeping the original FP accumulation order.
        macro_rules! block {
          ($b:expr, $hint:expr) => {{
            let b = $b;
            let yb = y.get_unchecked(b);
            let ylo = vld1q_s8(yb.qs.as_ptr());
            let yhi = vld1q_s8(yb.qs.as_ptr().add(16));
            let yd = h2f(yb.d);
            macro_rules! row {
                ($acc:ident, $ptr:expr) => {{
                    // Four independent 34-byte streams can outrun hardware
                    // lookahead on mobile CPUs. Hint one line every two blocks.
                    // PRFM is a non-faulting hint; use wrapping pointer math
                    // because the last hint can extend past the row.
                    #[cfg(target_os = "android")]
                    if $hint {
                        core::arch::asm!(
                            "prfm pldl1strm, [{p}, #512]",
                            p = in(reg) $ptr.wrapping_add(b),
                            options(nostack, preserves_flags, readonly)
                        );
                    }
                    let xb = &*$ptr.add(b);
                    let p = vdotq_s32(
                        vdotq_s32(zero, vld1q_s8(xb.qs.as_ptr()), ylo),
                        vld1q_s8(xb.qs.as_ptr().add(16)),
                        yhi,
                    );
                    $acc = vfmaq_n_f32($acc, vcvtq_f32_s32(p), h2f(xb.d) * yd);
                }};
            }
            row!(a0, rows[0]);
            row!(a1, rows[1]);
            row!(a2, rows[2]);
            row!(a3, rows[3]);
          }};
        }
        let mut b = 0;
        while b + 1 < nb {
            block!(b, true);
            block!(b + 1, false);
            b += 2;
        }
        if b < nb {
            block!(b, false);
        }
        out[r] = vaddvq_f32(a0);
        out[r + 1] = vaddvq_f32(a1);
        out[r + 2] = vaddvq_f32(a2);
        out[r + 3] = vaddvq_f32(a3);
        r += 4;
    }
    while r < nrows {
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let xb = &*xp.add(r * nb + b);
            let yb = y.get_unchecked(b);
            let p = vdotq_s32(
                vdotq_s32(zero, vld1q_s8(xb.qs.as_ptr()), vld1q_s8(yb.qs.as_ptr())),
                vld1q_s8(xb.qs.as_ptr().add(16)),
                vld1q_s8(yb.qs.as_ptr().add(16)),
            );
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * h2f(yb.d));
        }
        out[r] = vaddvq_f32(acc);
        r += 1;
    }
}

// ---------------------------------------------------------------------------
// Batched multi-token GEMM tiles for prompt prefill (legacy quants)
// ---------------------------------------------------------------------------
//
// Tile shape: 2 output rows x 4 tokens (8 independent FMA accumulator vectors).
// Each weight row block is unpacked once and reused across four tokens; each
// quantized activation block is loaded once and shared by two output rows.
// Output is written token-major with caller-provided stride.

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q8_0_q8_0(
    x: &[BlockQ8_0],
    y: &[BlockQ8_0],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let mut r = 0usize;
    while r + 2 <= nrows {
        let row0 = xp.add(r * nb);
        let row1 = xp.add((r + 1) * nb);
        let mut t = 0usize;
        while t + 4 <= batch {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            for b in 0..nb {
                let w0 = &*row0.add(b);
                let w1 = &*row1.add(b);
                let l0 = vld1q_s8(w0.qs.as_ptr());
                let h0 = vld1q_s8(w0.qs.as_ptr().add(16));
                let l1 = vld1q_s8(w1.qs.as_ptr());
                let h1 = vld1q_s8(w1.qs.as_ptr().add(16));
                let d0 = h2f(w0.d);
                let d1 = h2f(w1.d);
                macro_rules! tok {
                    ($x0:ident, $x1:ident, $ti:expr) => {{
                        let yb = &*yp.add(($ti) * nb + b);
                        let yl = vld1q_s8(yb.qs.as_ptr());
                        let yh = vld1q_s8(yb.qs.as_ptr().add(16));
                        let yd = h2f(yb.d);
                        let p0 = vdotq_s32(vdotq_s32(zero, l0, yl), h0, yh);
                        let p1 = vdotq_s32(vdotq_s32(zero, l1, yl), h1, yh);
                        $x0 = vfmaq_n_f32($x0, vcvtq_f32_s32(p0), d0 * yd);
                        $x1 = vfmaq_n_f32($x1, vcvtq_f32_s32(p1), d1 * yd);
                    }};
                }
                tok!(a00, a10, t);
                tok!(a01, a11, t + 1);
                tok!(a02, a12, t + 2);
                tok!(a03, a13, t + 3);
            }
            *out.add(t * out_stride + r) = vaddvq_f32(a00);
            *out.add((t + 1) * out_stride + r) = vaddvq_f32(a01);
            *out.add((t + 2) * out_stride + r) = vaddvq_f32(a02);
            *out.add((t + 3) * out_stride + r) = vaddvq_f32(a03);
            *out.add(t * out_stride + r + 1) = vaddvq_f32(a10);
            *out.add((t + 1) * out_stride + r + 1) = vaddvq_f32(a11);
            *out.add((t + 2) * out_stride + r + 1) = vaddvq_f32(a12);
            *out.add((t + 3) * out_stride + r + 1) = vaddvq_f32(a13);
            t += 4;
        }
        while t < batch {
            let w0 = core::slice::from_raw_parts(row0, nb);
            let w1 = core::slice::from_raw_parts(row1, nb);
            let yt = core::slice::from_raw_parts(yp.add(t * nb), nb);
            *out.add(t * out_stride + r) = dot_q8_0_q8_0(w0, yt);
            *out.add(t * out_stride + r + 1) = dot_q8_0_q8_0(w1, yt);
            t += 1;
        }
        r += 2;
    }
    while r < nrows {
        let row = core::slice::from_raw_parts(xp.add(r * nb), nb);
        for t in 0..batch {
            let yt = core::slice::from_raw_parts(yp.add(t * nb), nb);
            *out.add(t * out_stride + r) = dot_q8_0_q8_0(row, yt);
        }
        r += 1;
    }
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q4_0_q8_0(
    x: &[BlockQ4_0],
    y: &[BlockQ8_0],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let m4b = vdupq_n_u8(0x0f);
    let eight = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let mut r = 0usize;
    while r + 2 <= nrows {
        let row0 = xp.add(r * nb);
        let row1 = xp.add((r + 1) * nb);
        let mut t = 0usize;
        while t + 4 <= batch {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            for b in 0..nb {
                let w0 = &*row0.add(b);
                let w1 = &*row1.add(b);
                let q0 = vld1q_u8(w0.qs.as_ptr());
                let q1 = vld1q_u8(w1.qs.as_ptr());
                let l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), eight);
                let h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), eight);
                let l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), eight);
                let h1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), eight);
                let d0 = h2f(w0.d);
                let d1 = h2f(w1.d);
                macro_rules! tok {
                    ($x0:ident, $x1:ident, $ti:expr) => {{
                        let yb = &*yp.add(($ti) * nb + b);
                        let yl = vld1q_s8(yb.qs.as_ptr());
                        let yh = vld1q_s8(yb.qs.as_ptr().add(16));
                        let yd = h2f(yb.d);
                        let p0 = vdotq_s32(vdotq_s32(zero, l0, yl), h0, yh);
                        let p1 = vdotq_s32(vdotq_s32(zero, l1, yl), h1, yh);
                        $x0 = vfmaq_n_f32($x0, vcvtq_f32_s32(p0), d0 * yd);
                        $x1 = vfmaq_n_f32($x1, vcvtq_f32_s32(p1), d1 * yd);
                    }};
                }
                tok!(a00, a10, t);
                tok!(a01, a11, t + 1);
                tok!(a02, a12, t + 2);
                tok!(a03, a13, t + 3);
            }
            *out.add(t * out_stride + r) = vaddvq_f32(a00);
            *out.add((t + 1) * out_stride + r) = vaddvq_f32(a01);
            *out.add((t + 2) * out_stride + r) = vaddvq_f32(a02);
            *out.add((t + 3) * out_stride + r) = vaddvq_f32(a03);
            *out.add(t * out_stride + r + 1) = vaddvq_f32(a10);
            *out.add((t + 1) * out_stride + r + 1) = vaddvq_f32(a11);
            *out.add((t + 2) * out_stride + r + 1) = vaddvq_f32(a12);
            *out.add((t + 3) * out_stride + r + 1) = vaddvq_f32(a13);
            t += 4;
        }
        while t < batch {
            let w0 = core::slice::from_raw_parts(row0, nb);
            let w1 = core::slice::from_raw_parts(row1, nb);
            let yt = core::slice::from_raw_parts(yp.add(t * nb), nb);
            *out.add(t * out_stride + r) = dot_q4_0_q8_0(w0, yt);
            *out.add(t * out_stride + r + 1) = dot_q4_0_q8_0(w1, yt);
            t += 1;
        }
        r += 2;
    }
    while r < nrows {
        let row = core::slice::from_raw_parts(xp.add(r * nb), nb);
        for t in 0..batch {
            let yt = core::slice::from_raw_parts(yp.add(t * nb), nb);
            *out.add(t * out_stride + r) = dot_q4_0_q8_0(row, yt);
        }
        r += 1;
    }
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q5_0_q8_0(
    x: &[BlockQ5_0],
    y: &[BlockQ8_0],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let m4b = vdupq_n_u8(0x0f);
    let bits = vld1q_u8([1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
    let il = vcombine_u8(vdup_n_u8(0), vdup_n_u8(1));
    let ih = vaddq_u8(il, vdupq_n_u8(2));
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let mut r = 0usize;
    while r + 2 <= nrows {
        let row0 = xp.add(r * nb);
        let row1 = xp.add((r + 1) * nb);
        let mut t = 0usize;
        while t + 4 <= batch {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            for b in 0..nb {
                let w0 = &*row0.add(b);
                let w1 = &*row1.add(b);
                // Expand the four high-bit bytes in registers instead of
                // indexing a separate lookup table eight times per tile.
                macro_rules! unpack {
                    ($w:expr) => {{
                        let h = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes($w.qh)));
                        let neg_lo = vceqzq_u8(vandq_u8(vqtbl1q_u8(h, il), bits));
                        let neg_hi = vceqzq_u8(vandq_u8(vqtbl1q_u8(h, ih), bits));
                        let q = vld1q_u8($w.qs.as_ptr());
                        (vreinterpretq_s8_u8(vbslq_u8(m4b, q, neg_lo)),
                         vreinterpretq_s8_u8(vsriq_n_u8::<4>(neg_hi, q)))
                    }};
                }
                let (l0, h0) = unpack!(w0);
                let (l1, h1) = unpack!(w1);
                let d0 = h2f(w0.d);
                let d1 = h2f(w1.d);
                macro_rules! tok {
                    ($x0:ident, $x1:ident, $ti:expr) => {{
                        let yb = &*yp.add(($ti) * nb + b);
                        let yl = vld1q_s8(yb.qs.as_ptr());
                        let yh = vld1q_s8(yb.qs.as_ptr().add(16));
                        let yd = h2f(yb.d);
                        let p0 = vdotq_s32(vdotq_s32(zero, l0, yl), h0, yh);
                        let p1 = vdotq_s32(vdotq_s32(zero, l1, yl), h1, yh);
                        $x0 = vfmaq_n_f32($x0, vcvtq_f32_s32(p0), d0 * yd);
                        $x1 = vfmaq_n_f32($x1, vcvtq_f32_s32(p1), d1 * yd);
                    }};
                }
                tok!(a00, a10, t);
                tok!(a01, a11, t + 1);
                tok!(a02, a12, t + 2);
                tok!(a03, a13, t + 3);
            }
            *out.add(t * out_stride + r) = vaddvq_f32(a00);
            *out.add((t + 1) * out_stride + r) = vaddvq_f32(a01);
            *out.add((t + 2) * out_stride + r) = vaddvq_f32(a02);
            *out.add((t + 3) * out_stride + r) = vaddvq_f32(a03);
            *out.add(t * out_stride + r + 1) = vaddvq_f32(a10);
            *out.add((t + 1) * out_stride + r + 1) = vaddvq_f32(a11);
            *out.add((t + 2) * out_stride + r + 1) = vaddvq_f32(a12);
            *out.add((t + 3) * out_stride + r + 1) = vaddvq_f32(a13);
            t += 4;
        }
        while t < batch {
            let w0 = core::slice::from_raw_parts(row0, nb);
            let w1 = core::slice::from_raw_parts(row1, nb);
            let yt = core::slice::from_raw_parts(yp.add(t * nb), nb);
            *out.add(t * out_stride + r) = dot_q5_0_q8_0_table(w0, yt);
            *out.add(t * out_stride + r + 1) = dot_q5_0_q8_0_table(w1, yt);
            t += 1;
        }
        r += 2;
    }
    while r < nrows {
        let row = core::slice::from_raw_parts(xp.add(r * nb), nb);
        for t in 0..batch {
            let yt = core::slice::from_raw_parts(yp.add(t * nb), nb);
            *out.add(t * out_stride + r) = dot_q5_0_q8_0_table(row, yt);
        }
        r += 1;
    }
}

// ---------------------------------------------------------------------------
// Quantized dot products: NEON + dotprod (vdotq_s32)
// ---------------------------------------------------------------------------

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_0_q8_0(x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let eight = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);
    for (xb, yb) in x.iter().zip(y.iter()) {
        let q = vld1q_u8(xb.qs.as_ptr());
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4b)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);
        let p = vdotq_s32(
            vdotq_s32(zero, lo, vld1q_s8(yb.qs.as_ptr())),
            hi,
            vld1q_s8(yb.qs.as_ptr().add(16)),
        );
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * h2f(yb.d));
    }
    hsum_f32(acc)
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q5_0_q8_0(x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    dot_q5_0_q8_0_table(x, y)
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q8_0_q8_0(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let zero = vdupq_n_s32(0);
    let mut acc = vdupq_n_f32(0.0);
    for (xb, yb) in x.iter().zip(y.iter()) {
        let p = vdotq_s32(
            vdotq_s32(
                zero,
                vld1q_s8(xb.qs.as_ptr()),
                vld1q_s8(yb.qs.as_ptr()),
            ),
            vld1q_s8(xb.qs.as_ptr().add(16)),
            vld1q_s8(yb.qs.as_ptr().add(16)),
        );
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), h2f(xb.d) * h2f(yb.d));
    }
    hsum_f32(acc)
}

#[inline(always)]
fn q4_k_scales(block: &BlockQ4_K) -> ([i32; 8], [i32; 8]) {
    let mut sc = [0i32; 8];
    let mut mn = [0i32; 8];
    for s in 0..8 {
        let (a, b) = get_scale_min_k4(s, &block.scales);
        sc[s] = a as i32;
        mn[s] = b as i32;
    }
    (sc, mn)
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_k_q8_k(x: &[BlockQ4_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let dw = h2f(xb.d);
        let dminw = h2f(xb.dmin);
        let dx = yb.d;
        let (sc, mn) = q4_k_scales(xb);
        let mut minsum = 0i32;
        for s in 0..8 {
            minsum += (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32) * mn[s];
        }
        let mut sumi = 0i32;
        let mut q4p = xb.qs.as_ptr();
        let mut q8p = yb.qs.as_ptr();
        for j in 0..4 {
            let q4a = vld1q_u8(q4p);
            let q4b = vld1q_u8(q4p.add(16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(q4a, m4b));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(q4b, m4b));
            let y0 = vld1q_s8(q8p);
            let y1 = vld1q_s8(q8p.add(16));
            let p0 = vdotq_s32(vdotq_s32(zero, lo0, y0), lo1, y1);
            sumi += vaddvq_s32(p0) * sc[2 * j];

            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q4a, 4));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q4b, 4));
            let y2 = vld1q_s8(q8p.add(32));
            let y3 = vld1q_s8(q8p.add(48));
            let p1 = vdotq_s32(vdotq_s32(zero, hi0, y2), hi1, y3);
            sumi += vaddvq_s32(p1) * sc[2 * j + 1];

            q4p = q4p.add(32);
            q8p = q8p.add(64);
        }
        sumf += dw * dx * sumi as f32 - dminw * dx * minsum as f32;
    }
    sumf
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q5_k_q8_k(x: &[BlockQ5_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let sixteen = vdupq_n_u8(16);
    let zero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let dw = h2f(xb.d);
        let dminw = h2f(xb.dmin);
        let dx = yb.d;
        let (sc, mn) = q4_k_scales_k5(xb);
        let mut minsum = 0i32;
        for s in 0..8 {
            minsum += (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32) * mn[s];
        }
        let qh0 = vld1q_u8(xb.qh.as_ptr());
        let qh1 = vld1q_u8(xb.qh.as_ptr().add(16));
        let mut sumi = 0i32;
        let mut q4p = xb.qs.as_ptr();
        let mut q8p = yb.qs.as_ptr();
        for j in 0..4 {
            let mask_lo = vdupq_n_u8(1u8 << (2 * j));
            let mask_hi = vdupq_n_u8(1u8 << (2 * j + 1));
            let q4a = vld1q_u8(q4p);
            let q4b = vld1q_u8(q4p.add(16));
            let lo0 = vaddq_u8(
                vandq_u8(q4a, m4b),
                vandq_u8(vtstq_u8(qh0, mask_lo), sixteen),
            );
            let lo1 = vaddq_u8(
                vandq_u8(q4b, m4b),
                vandq_u8(vtstq_u8(qh1, mask_lo), sixteen),
            );
            let p0 = vdotq_s32(
                vdotq_s32(zero, vreinterpretq_s8_u8(lo0), vld1q_s8(q8p)),
                vreinterpretq_s8_u8(lo1),
                vld1q_s8(q8p.add(16)),
            );
            sumi += vaddvq_s32(p0) * sc[2 * j];

            let hi0 = vaddq_u8(
                vshrq_n_u8(q4a, 4),
                vandq_u8(vtstq_u8(qh0, mask_hi), sixteen),
            );
            let hi1 = vaddq_u8(
                vshrq_n_u8(q4b, 4),
                vandq_u8(vtstq_u8(qh1, mask_hi), sixteen),
            );
            let p1 = vdotq_s32(
                vdotq_s32(zero, vreinterpretq_s8_u8(hi0), vld1q_s8(q8p.add(32))),
                vreinterpretq_s8_u8(hi1),
                vld1q_s8(q8p.add(48)),
            );
            sumi += vaddvq_s32(p1) * sc[2 * j + 1];

            q4p = q4p.add(32);
            q8p = q8p.add(64);
        }
        sumf += dw * dx * sumi as f32 - dminw * dx * minsum as f32;
    }
    sumf
}

#[inline(always)]
fn q4_k_scales_k5(block: &BlockQ5_K) -> ([i32; 8], [i32; 8]) {
    let mut sc = [0i32; 8];
    let mut mn = [0i32; 8];
    for s in 0..8 {
        let (a, b) = get_scale_min_k4(s, &block.scales);
        sc[s] = a as i32;
        mn[s] = b as i32;
    }
    (sc, mn)
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q6_k_q8_k(x: &[BlockQ6_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m4b = vdupq_n_u8(0x0f);
    let m3 = vdupq_n_u8(0x03);
    let zero = vdupq_n_s32(0);
    let sub32 = vdupq_n_s8(32);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let dw = h2f(xb.d);
        let dx = yb.d;
        let mut acc = zero;
        let mut ql = xb.ql.as_ptr();
        let mut qh = xb.qh.as_ptr();
        let mut q8 = yb.qs.as_ptr();
        let mut si = 0usize;
        for _half in 0..2 {
            let qh0 = vld1q_u8(qh);
            let qh1 = vld1q_u8(qh.add(16));
            let qh0_s2 = vshrq_n_u8(qh0, 2);
            let qh1_s2 = vshrq_n_u8(qh1, 2);
            let qh0_s4 = vshrq_n_u8(qh0, 4);
            let qh1_s4 = vshrq_n_u8(qh1, 4);
            let qh0_s6 = vshrq_n_u8(qh0, 6);
            let qh1_s6 = vshrq_n_u8(qh1, 6);
            qh = qh.add(32);

            let ql0 = vld1q_u8(ql);
            let ql1 = vld1q_u8(ql.add(16));
            let ql2 = vld1q_u8(ql.add(32));
            let ql3 = vld1q_u8(ql.add(48));
            ql = ql.add(64);

            // Codes are unsigned 0..63; subtracting 32 gives signed -32..31
            // so vdotq_s32 consumes them directly without a bsums correction.
            let v0 = vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qh0, m3), 4));
            let v1 = vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(qh1, m3), 4));
            let v2 = vorrq_u8(vandq_u8(ql2, m4b), vshlq_n_u8(vandq_u8(qh0_s2, m3), 4));
            let v3 = vorrq_u8(vandq_u8(ql3, m4b), vshlq_n_u8(vandq_u8(qh1_s2, m3), 4));
            let s0 = vsubq_s8(vreinterpretq_s8_u8(v0), sub32);
            let s1 = vsubq_s8(vreinterpretq_s8_u8(v1), sub32);
            let s2 = vsubq_s8(vreinterpretq_s8_u8(v2), sub32);
            let s3 = vsubq_s8(vreinterpretq_s8_u8(v3), sub32);
            acc = vmlaq_s32(acc, vdotq_s32(zero, s0, vld1q_s8(q8)), vdupq_n_s32(xb.scales[si] as i32));
            acc = vmlaq_s32(acc, vdotq_s32(zero, s1, vld1q_s8(q8.add(16))), vdupq_n_s32(xb.scales[si + 1] as i32));
            acc = vmlaq_s32(acc, vdotq_s32(zero, s2, vld1q_s8(q8.add(32))), vdupq_n_s32(xb.scales[si + 2] as i32));
            acc = vmlaq_s32(acc, vdotq_s32(zero, s3, vld1q_s8(q8.add(48))), vdupq_n_s32(xb.scales[si + 3] as i32));
            si += 4;

            let w0 = vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(qh0_s4, m3), 4));
            let w1 = vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(qh1_s4, m3), 4));
            let w2 = vorrq_u8(vshrq_n_u8(ql2, 4), vshlq_n_u8(vandq_u8(qh0_s6, m3), 4));
            let w3 = vorrq_u8(vshrq_n_u8(ql3, 4), vshlq_n_u8(vandq_u8(qh1_s6, m3), 4));
            let t0 = vsubq_s8(vreinterpretq_s8_u8(w0), sub32);
            let t1 = vsubq_s8(vreinterpretq_s8_u8(w1), sub32);
            let t2 = vsubq_s8(vreinterpretq_s8_u8(w2), sub32);
            let t3 = vsubq_s8(vreinterpretq_s8_u8(w3), sub32);
            acc = vmlaq_s32(acc, vdotq_s32(zero, t0, vld1q_s8(q8.add(64))), vdupq_n_s32(xb.scales[si] as i32));
            acc = vmlaq_s32(acc, vdotq_s32(zero, t1, vld1q_s8(q8.add(80))), vdupq_n_s32(xb.scales[si + 1] as i32));
            acc = vmlaq_s32(acc, vdotq_s32(zero, t2, vld1q_s8(q8.add(96))), vdupq_n_s32(xb.scales[si + 2] as i32));
            acc = vmlaq_s32(acc, vdotq_s32(zero, t3, vld1q_s8(q8.add(112))), vdupq_n_s32(xb.scales[si + 3] as i32));
            si += 4;
            q8 = q8.add(128);
        }
        let isum = vaddvq_s32(acc);
        sumf += dw * dx * isum as f32;
    }
    sumf
}

// ---------------------------------------------------------------------------
// Cache-optimal packed Q4_K GEMV (4-row interleaved blocks)
// ---------------------------------------------------------------------------

use crate::packed::{
    PackedQ4KBlock4, PackedQ5_0Block4, PackedQ6KBlock4, PackedTQ1_0Block4, PackedTQ2_0Block4,
    Q4K_PACK_GROUP,
};

/// Four-row packed Q4_K x Q8_K GEMV using NEON dotprod.
///
/// One Q8_K activation block is loaded once per 64-value chunk and reused for
/// all four output rows; each row's 32 packed nibble bytes are read as one
/// sequential 32-byte stream from the row-interleaved block. Low and high
/// nibbles accumulate into separate vectors per row so the eight sub-block
/// `vmla` operations per super-block form two independent dependency chains,
/// and each row is horizontally reduced only once per 256-value super-block.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q4k_packed4_dotprod(
    blocks: &[PackedQ4KBlock4],
    nb: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) {
    debug_assert!(nb > 0 && y.len() >= nb);
    let count = out.len();
    let groups = count.div_ceil(Q4K_PACK_GROUP);
    debug_assert!(blocks.len() >= groups * nb);
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let bp = blocks.as_ptr();
    for g in 0..groups {
        let valid = (count - g * Q4K_PACK_GROUP).min(Q4K_PACK_GROUP);
        let mut facc = [0.0f32; Q4K_PACK_GROUP];
        let gb = bp.add(g * nb);
        for b in 0..nb {
            let blk = &*gb.add(b);
            let yb = y.get_unchecked(b);
            let dx = yb.d;
            let q8p = yb.qs.as_ptr();
            // Each pair sums 32 i8 activations and fits in a signed i16.
            let sums = yb.bsums.as_ptr();
            let bpair = vpaddq_s16(vld1q_s16(sums), vld1q_s16(sums.add(8)));
            let mut acc_lo = [zero; Q4K_PACK_GROUP];
            let mut acc_hi = [zero; Q4K_PACK_GROUP];
            let meta_ptr = blk.meta.as_ptr();
            let qs_base = blk.qs.as_ptr();
            for c in 0..4 {
                let y0 = vld1q_s8(q8p.add(c * 64));
                let y1 = vld1q_s8(q8p.add(c * 64 + 16));
                let y2 = vld1q_s8(q8p.add(c * 64 + 32));
                let y3 = vld1q_s8(q8p.add(c * 64 + 48));
                macro_rules! accumulate {
                  ($row:expr) => {{
                    let r = $row;
                    let qp = qs_base.add((c * Q4K_PACK_GROUP + r) * 32);
                    let qa = vld1q_u8(qp);
                    let qb = vld1q_u8(qp.add(16));
                    let lo0 = vreinterpretq_s8_u8(vandq_u8(qa, m4b));
                    let lo1 = vreinterpretq_s8_u8(vandq_u8(qb, m4b));
                    let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
                    let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
                    let plo = vdotq_s32(vdotq_s32(zero, lo0, y0), lo1, y1);
                    let phi = vdotq_s32(vdotq_s32(zero, hi0, y2), hi1, y3);
                    let meta = &*meta_ptr.add(r);
                    let sc = meta.scales.as_ptr();
                    let sc0 = *sc.add(2 * c) as i32;
                    let sc1 = *sc.add(2 * c + 1) as i32;
                    acc_lo[r] = vmlaq_n_s32(acc_lo[r], plo, sc0);
                    acc_hi[r] = vmlaq_n_s32(acc_hi[r], phi, sc1);
                  }};
                }
                accumulate!(0);
                accumulate!(1);
                accumulate!(2);
                accumulate!(3);
            }
            for r in 0..valid {
                let meta = &*meta_ptr.add(r);
                let sumi = vaddvq_s32(vaddq_s32(acc_lo[r], acc_hi[r]));
                let mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(meta.mins.as_ptr())));
                let low = vmull_s16(vget_low_s16(bpair), vget_low_s16(mins));
                let minsum = vaddvq_s32(vmlal_high_s16(low, bpair, mins));
                let dw = h2f(meta.d);
                let dminw = h2f(meta.dmin);
                facc[r] += dw * dx * sumi as f32 - dminw * dx * minsum as f32;
            }
        }
        for r in 0..valid {
            out[g * Q4K_PACK_GROUP + r] = facc[r];
        }
    }
}


/// Four-row packed Q5_0 x Q8_0 GEMV. One vector of high bits and one
/// vector of scales serve all four rows. A clear high bit means -16.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q5_0_packed4_dotprod(
    blocks: &[PackedQ5_0Block4],
    nb: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    debug_assert!(nb > 0 && y.len() >= nb);
    let count = out.len();
    let groups = count.div_ceil(4);
    debug_assert!(blocks.len() >= groups * nb);
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let bp = blocks.as_ptr();
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let mut acc = [vdupq_n_f32(0.0); 4];
        let gb = bp.add(g * nb);
        for b in 0..nb {
            let blk = &*gb.add(b);
            #[cfg(target_os = "android")]
            core::arch::asm!(
                "prfm pldl1strm, [{p}, #768]",
                p = in(reg) blk,
                options(nostack, preserves_flags, readonly)
            );
            let yb = y.get_unchecked(b);
            let ylo = vld1q_s8(yb.qs.as_ptr());
            let yhi = vld1q_s8(yb.qs.as_ptr().add(16));
            let scales = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(blk.d.as_ptr())));
            let scale = vmulq_n_f32(scales, h2f(yb.d));
            let high = vld1q_u8(blk.qh.as_ptr());
            // Packed groups are padded to four rows, including the last one.
            macro_rules! row {
                ($r:expr) => {{
                    let negative_lo = vceqzq_u8(vandq_u8(high, vdupq_n_u8(1 << $r)));
                    let negative_hi = vceqzq_u8(vandq_u8(high, vdupq_n_u8(16 << $r)));
                    let q = vld1q_u8(blk.qs[$r].as_ptr());
                    let lo = vreinterpretq_s8_u8(vbslq_u8(m4b, q, negative_lo));
                    let hi = vreinterpretq_s8_u8(vsriq_n_u8::<4>(negative_hi, q));
                    let p = vdotq_s32(vdotq_s32(zero, lo, ylo), hi, yhi);
                    acc[$r] = vfmaq_laneq_f32::<$r>(acc[$r], vcvtq_f32_s32(p), scale);
                }};
            }
            row!(0);
            row!(1);
            row!(2);
            row!(3);
        }
        for r in 0..valid {
            out[g * 4 + r] = vaddvq_f32(acc[r]);
        }
    }
}

/// Four-row packed Q6_K x Q8_K GEMV using NEON dotprod.
///
/// Uses the signed (-32..31) Q6_K code representation so `vdotq_s32` works
/// directly. Each half-block loads its Q8_K vectors once and shares them across
/// all four rows; low/high nibble groups accumulate independently, sub-block
/// scales are applied as vector-lane multiplies (no per-scale broadcast), and
/// each row is reduced once per half-block.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_q6k_packed4_dotprod(
    blocks: &[PackedQ6KBlock4],
    nb: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) {
    debug_assert!(nb > 0 && y.len() >= nb);
    let count = out.len();
    let groups = count.div_ceil(4);
    debug_assert!(blocks.len() >= groups * nb);
    let m4b = vdupq_n_u8(0x0f);
    let m3 = vdupq_n_u8(0x03);
    let zero = vdupq_n_s32(0);
    let sub32 = vdupq_n_s8(32);
    let bp = blocks.as_ptr();
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let mut facc = [0.0f32; 4];
        let gb = bp.add(g * nb);
        for b in 0..nb {
            let blk = &*gb.add(b);
            let yb = y.get_unchecked(b);
            let dx = yb.d;
            let q8p = yb.qs.as_ptr();
            let mut isum = [0i32; 4];
            for half in 0..2 {
                let q8 = q8p.add(half * 128);
                let y0 = vld1q_s8(q8);
                let y1 = vld1q_s8(q8.add(16));
                let y2 = vld1q_s8(q8.add(32));
                let y3 = vld1q_s8(q8.add(48));
                let y4 = vld1q_s8(q8.add(64));
                let y5 = vld1q_s8(q8.add(80));
                let y6 = vld1q_s8(q8.add(96));
                let y7 = vld1q_s8(q8.add(112));
                let si = half * 8;
                for r in 0..valid {
                    let row = &blk.rows[r];
                    let qh = row.qh.as_ptr().add(half * 32);
                    let qh0 = vld1q_u8(qh);
                    let qh1 = vld1q_u8(qh.add(16));
                    let ql = row.ql.as_ptr().add(half * 64);
                    let ql0 = vld1q_u8(ql);
                    let ql1 = vld1q_u8(ql.add(16));
                    let ql2 = vld1q_u8(ql.add(32));
                    let ql3 = vld1q_u8(ql.add(48));

                    let sc8 = vld1_s8(row.scales.as_ptr().add(si));
                    let sc16 = vmovl_s8(sc8);
                    let sc_lo = vmovl_s16(vget_low_s16(sc16));
                    let sc_hi = vmovl_s16(vget_high_s16(sc16));

                    // Low nibbles, qh bits 0..3.
                    let v0 = vsliq_n_u8::<4>(vandq_u8(ql0, m4b), vandq_u8(qh0, m3));
                    let v1 = vsliq_n_u8::<4>(vandq_u8(ql1, m4b), vandq_u8(qh1, m3));
                    let v2 = vsliq_n_u8::<4>(
                        vandq_u8(ql2, m4b),
                        vandq_u8(vshrq_n_u8(qh0, 2), m3),
                    );
                    let v3 = vsliq_n_u8::<4>(
                        vandq_u8(ql3, m4b),
                        vandq_u8(vshrq_n_u8(qh1, 2), m3),
                    );
                    let s0 = vsubq_s8(vreinterpretq_s8_u8(v0), sub32);
                    let s1 = vsubq_s8(vreinterpretq_s8_u8(v1), sub32);
                    let s2 = vsubq_s8(vreinterpretq_s8_u8(v2), sub32);
                    let s3 = vsubq_s8(vreinterpretq_s8_u8(v3), sub32);
                    let mut a0 = vmlaq_laneq_s32::<0>(zero, vdotq_s32(zero, s0, y0), sc_lo);
                    a0 = vmlaq_laneq_s32::<1>(a0, vdotq_s32(zero, s1, y1), sc_lo);
                    a0 = vmlaq_laneq_s32::<2>(a0, vdotq_s32(zero, s2, y2), sc_lo);
                    a0 = vmlaq_laneq_s32::<3>(a0, vdotq_s32(zero, s3, y3), sc_lo);

                    // High nibbles, qh bits 4..7.
                    let w0 = vsliq_n_u8::<4>(
                        vshrq_n_u8(ql0, 4),
                        vandq_u8(vshrq_n_u8(qh0, 4), m3),
                    );
                    let w1 = vsliq_n_u8::<4>(
                        vshrq_n_u8(ql1, 4),
                        vandq_u8(vshrq_n_u8(qh1, 4), m3),
                    );
                    let w2 = vsliq_n_u8::<4>(
                        vshrq_n_u8(ql2, 4),
                        vandq_u8(vshrq_n_u8(qh0, 6), m3),
                    );
                    let w3 = vsliq_n_u8::<4>(
                        vshrq_n_u8(ql3, 4),
                        vandq_u8(vshrq_n_u8(qh1, 6), m3),
                    );
                    let t0 = vsubq_s8(vreinterpretq_s8_u8(w0), sub32);
                    let t1 = vsubq_s8(vreinterpretq_s8_u8(w1), sub32);
                    let t2 = vsubq_s8(vreinterpretq_s8_u8(w2), sub32);
                    let t3 = vsubq_s8(vreinterpretq_s8_u8(w3), sub32);
                    let mut a1 = vmlaq_laneq_s32::<0>(zero, vdotq_s32(zero, t0, y4), sc_hi);
                    a1 = vmlaq_laneq_s32::<1>(a1, vdotq_s32(zero, t1, y5), sc_hi);
                    a1 = vmlaq_laneq_s32::<2>(a1, vdotq_s32(zero, t2, y6), sc_hi);
                    a1 = vmlaq_laneq_s32::<3>(a1, vdotq_s32(zero, t3, y7), sc_hi);

                    isum[r] += vaddvq_s32(vaddq_s32(a0, a1));
                }
            }
            for r in 0..valid {
                facc[r] += h2f(blk.rows[r].d) * dx * isum[r] as f32;
            }
        }
        for r in 0..valid {
            out[g * 4 + r] = facc[r];
        }
    }
}

// ---------------------------------------------------------------------------
// Native 1.58-bit ternary (TQ1_0 / TQ2_0) multiplication-free kernels
// ---------------------------------------------------------------------------
//
// Weight trits are decoded with byte shifts/masks and small arithmetic tables
// (no floating-point multiply on weights in the inner loop); dot products are
// integer `vdotq_s32` (NEON dotprod) against Q8_0 activation blocks, with only
// the per-block final scale applied in f32. All 256-weight blocks map to eight
// Q8_0 activation blocks of 32 values.

const TQ_POW3_NEON: [u8; 5] = [1, 3, 9, 27, 81];
const TQ_QH_POW3: [u8; 16] = [1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27];

/// Decode 16 TQ1_0 base-3 packed bytes at one stage into signed int8 trits
/// ({-1,0,1}); exact match for ggml `((uint8_t)(q*pow3) * 3) >> 8 - 1`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn tq1_trits16(q_bytes: uint8x16_t, pow3: uint8x16_t) -> int8x16_t {
    let q = vmulq_u8(q_bytes, pow3);
    let lo = vshrq_n_u16(vmull_u8(vget_low_u8(q), vdup_n_u8(3)), 8);
    let hi = vshrq_n_u16(vmull_u8(vget_high_u8(q), vdup_n_u8(3)), 8);
    let xi = vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
    vsubq_s8(vreinterpretq_s8_u8(xi), vdupq_n_s8(1))
}

/// Decode 16 TQ2_0 bytes at 2-bit lane `l` into signed int8 code-1 values
/// ({-1,0,1,2}; valid ternary data only uses -1,0,1 but code 3 decodes to 2
/// exactly as the reference `(code - 1)` formula).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn tq2_trits16(q: uint8x16_t, l: usize) -> int8x16_t {
    let shifted = match l {
        0 => q,
        1 => vshrq_n_u8(q, 2),
        2 => vshrq_n_u8(q, 4),
        _ => vshrq_n_u8(q, 6),
    };
    let codes = vandq_u8(shifted, vdupq_n_u8(3));
    vsubq_s8(vreinterpretq_s8_u8(codes), vdupq_n_s8(1))
}

/// TQ1_0 x Q8_0 batched GEMM/GEMV kernel (rows x up to 4 tokens weight-
/// stationary tile). For batch == 1 this is the decode GEMV.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_tq1_0_q8_0_dotprod(
    x: &[BlockTQ1_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(nb_q8 > 0 && nb_q8.is_multiple_of(8));
    let nb_w = nb_q8 / 8;
    debug_assert!(x.len() >= nrows * nb_w);
    debug_assert!(y.len() >= batch * nb_q8);
    if batch == 0 || nrows == 0 {
        return;
    }
    let zero = vdupq_n_s32(0);
    let qh_pow3 = vld1q_u8(TQ_QH_POW3.as_ptr());
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb_w);
        let mut t0 = 0usize;
        while t0 < batch {
            let nt = (batch - t0).min(4);
            let mut acc = [vdupq_n_f32(0.0); 4];
            for bi in 0..nb_w {
                let xb = &*xrow.add(bi);
                let dw = h2f(xb.d);
                let qs_a = vld1q_u8(xb.qs.as_ptr());
                let qs_b = vld1q_u8(xb.qs.as_ptr().add(16));
                // Stages 0..5 over qs[0..32]: 32 values each (one Q8_0 block).
                for n in 0..5 {
                    let pow3v = vdupq_n_u8(TQ_POW3_NEON[n]);
                    let tlo = tq1_trits16(qs_a, pow3v);
                    let thi = tq1_trits16(qs_b, pow3v);
                    let blk_idx = bi * 8 + n;
                    for tt in 0..nt {
                        let yb = &*yp.add((t0 + tt) * nb_q8 + blk_idx);
                        let ylo = vld1q_s8(yb.qs.as_ptr());
                        let yhi = vld1q_s8(yb.qs.as_ptr().add(16));
                        let p = vdotq_s32(vdotq_s32(zero, tlo, ylo), thi, yhi);
                        acc[tt] = vfmaq_n_f32(acc[tt], vcvtq_f32_s32(p), dw * h2f(yb.d));
                    }
                }
                // Stages over tail qs[32..48]: 5 x 16 values; blocks 5/6/7.
                let qs_tail = vld1q_u8(xb.qs.as_ptr().add(32));
                for n in 0..5 {
                    let pow3v = vdupq_n_u8(TQ_POW3_NEON[n]);
                    let trit = tq1_trits16(qs_tail, pow3v);
                    let blk_idx = bi * 8 + 5 + n / 2;
                    let off = (n % 2) * 16;
                    for tt in 0..nt {
                        let yb = &*yp.add((t0 + tt) * nb_q8 + blk_idx);
                        let yv = vld1q_s8(yb.qs.as_ptr().add(off));
                        let p = vdotq_s32(zero, trit, yv);
                        acc[tt] = vfmaq_n_f32(acc[tt], vcvtq_f32_s32(p), dw * h2f(yb.d));
                    }
                }
                // qh[4] -> 16 values (4x4 trits), final half of Q8_0 block 7.
                let qh_word = u32::from_le_bytes(xb.qh);
                let qh_rep = vreinterpretq_u8_u32(vdupq_n_u32(qh_word));
                let qh_trit = tq1_trits16(qh_rep, qh_pow3);
                let blk_idx = bi * 8 + 7;
                for tt in 0..nt {
                    let yb = &*yp.add((t0 + tt) * nb_q8 + blk_idx);
                    let yv = vld1q_s8(yb.qs.as_ptr().add(16));
                    let p = vdotq_s32(zero, qh_trit, yv);
                    acc[tt] = vfmaq_n_f32(acc[tt], vcvtq_f32_s32(p), dw * h2f(yb.d));
                }
            }
            for tt in 0..nt {
                *out.add((t0 + tt) * out_stride + row) = vaddvq_f32(acc[tt]);
            }
            t0 += nt;
        }
    }
}

/// TQ2_0 x Q8_0 batched GEMM/GEMV kernel (rows x up to 4 tokens).
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_tq2_0_q8_0_dotprod(
    x: &[BlockTQ2_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(nb_q8 > 0 && nb_q8.is_multiple_of(8));
    let nb_w = nb_q8 / 8;
    debug_assert!(x.len() >= nrows * nb_w);
    debug_assert!(y.len() >= batch * nb_q8);
    if batch == 0 || nrows == 0 {
        return;
    }
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb_w);
        let mut t0 = 0usize;
        while t0 < batch {
            let nt = (batch - t0).min(4);
            let mut acc = [vdupq_n_f32(0.0); 4];
            for bi in 0..nb_w {
                let xb = &*xrow.add(bi);
                let dw = h2f(xb.d);
                for group in 0..2 {
                    let qs_lo = vld1q_u8(xb.qs.as_ptr().add(group * 32));
                    let qs_hi = vld1q_u8(xb.qs.as_ptr().add(group * 32 + 16));
                    for l in 0..4 {
                        let tlo = tq2_trits16(qs_lo, l);
                        let thi = tq2_trits16(qs_hi, l);
                        let blk_idx = bi * 8 + group * 4 + l;
                        for tt in 0..nt {
                            let yb = &*yp.add((t0 + tt) * nb_q8 + blk_idx);
                            let ylo = vld1q_s8(yb.qs.as_ptr());
                            let yhi = vld1q_s8(yb.qs.as_ptr().add(16));
                            let p = vdotq_s32(vdotq_s32(zero, tlo, ylo), thi, yhi);
                            acc[tt] = vfmaq_n_f32(acc[tt], vcvtq_f32_s32(p), dw * h2f(yb.d));
                        }
                    }
                }
            }
            for tt in 0..nt {
                *out.add((t0 + tt) * out_stride + row) = vaddvq_f32(acc[tt]);
            }
            t0 += nt;
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD reference dequantization for low-bit / ternary formats
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_i8x16_scaled(v: int8x16_t, scale: float32x4_t, dst: *mut f32) {
    let lo = vmovl_s8(vget_low_s8(v));
    let hi = vmovl_s8(vget_high_s8(v));
    let a0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), scale);
    let a1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), scale);
    let a2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), scale);
    let a3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), scale);
    vst1q_f32(dst, a0);
    vst1q_f32(dst.add(4), a1);
    vst1q_f32(dst.add(8), a2);
    vst1q_f32(dst.add(12), a3);
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_u8x16_affine(q: uint8x16_t, dl: f32, ml: f32, dst: *mut f32) {
    let dv = vdupq_n_f32(dl);
    let mv = vdupq_n_f32(ml);
    let lo = vmovl_u8(vget_low_u8(q));
    let hi = vmovl_u8(vget_high_u8(q));
    let a0 = vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), dv), mv);
    let a1 = vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), dv), mv);
    let a2 = vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), dv), mv);
    let a3 = vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), dv), mv);
    vst1q_f32(dst, a0);
    vst1q_f32(dst.add(4), a1);
    vst1q_f32(dst.add(8), a2);
    vst1q_f32(dst.add(12), a3);
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn shift_u8_2(q: uint8x16_t, shift: usize) -> uint8x16_t {
    match shift {
        0 => q,
        2 => vshrq_n_u8(q, 2),
        4 => vshrq_n_u8(q, 4),
        _ => vshrq_n_u8(q, 6),
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn dequantize_tq2_0(blocks: &[BlockTQ2_0], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    let op = out.as_mut_ptr();
    for (bi, b) in blocks.iter().enumerate() {
        let dv = vdupq_n_f32(h2f(b.d));
        let base = bi * QK_K;
        let mut o = 0usize;
        for group in 0..2 {
            let qlo = vld1q_u8(b.qs.as_ptr().add(group * 32));
            let qhi = vld1q_u8(b.qs.as_ptr().add(group * 32 + 16));
            for l in 0..4 {
                let tlo = tq2_trits16(qlo, l);
                let thi = tq2_trits16(qhi, l);
                store_i8x16_scaled(tlo, dv, op.add(base + o));
                store_i8x16_scaled(thi, dv, op.add(base + o + 16));
                o += 32;
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn dequantize_tq1_0(blocks: &[BlockTQ1_0], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    let op = out.as_mut_ptr();
    let qh_pow3 = vld1q_u8(TQ_QH_POW3.as_ptr());
    for (bi, b) in blocks.iter().enumerate() {
        let dv = vdupq_n_f32(h2f(b.d));
        let base = bi * QK_K;
        let mut o = 0usize;
        let qlo = vld1q_u8(b.qs.as_ptr());
        let qhi = vld1q_u8(b.qs.as_ptr().add(16));
        for n in 0..5 {
            let p3 = vdupq_n_u8(TQ_POW3_NEON[n]);
            let tlo = tq1_trits16(qlo, p3);
            let thi = tq1_trits16(qhi, p3);
            store_i8x16_scaled(tlo, dv, op.add(base + o));
            store_i8x16_scaled(thi, dv, op.add(base + o + 16));
            o += 32;
        }
        let qtail = vld1q_u8(b.qs.as_ptr().add(32));
        for n in 0..5 {
            let p3 = vdupq_n_u8(TQ_POW3_NEON[n]);
            let t = tq1_trits16(qtail, p3);
            store_i8x16_scaled(t, dv, op.add(base + o));
            o += 16;
        }
        let qh_word = u32::from_le_bytes(b.qh);
        let qh_rep = vreinterpretq_u8_u32(vdupq_n_u32(qh_word));
        let t = tq1_trits16(qh_rep, qh_pow3);
        store_i8x16_scaled(t, dv, op.add(base + o));
    }
}

/// Q3_K scale unpacking shared by native dot kernels.
#[inline]
fn q3_k_scales(block: &BlockQ3_K) -> [i32; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mut aux = [
        u32::from_le_bytes(block.scales[0..4].try_into().unwrap()),
        u32::from_le_bytes(block.scales[4..8].try_into().unwrap()),
        u32::from_le_bytes(block.scales[8..12].try_into().unwrap()),
        0u32,
    ];
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut scales = [0i32; 16];
    for i in 0..4 {
        let bytes = aux[i].to_le_bytes();
        for j in 0..4 {
            scales[i * 4 + j] = bytes[j] as i8 as i32;
        }
    }
    scales
}

/// Native NEON dotprod Q2_K x Q8_K.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q2_k_q8_k(x: &[BlockQ2_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m3 = vdupq_n_u8(3);
    let zero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let dw = h2f(xb.d);
        let dm = h2f(xb.dmin);
        let mut sum = 0i32;
        let mut minsum = 0i32;
        let mut is = 0usize;
        for half in 0..2 {
            let qptr = xb.qs.as_ptr().add(half * 32);
            for j in 0..4 {
                let shift = vdupq_n_s8(-((2 * j) as i8));
                for side in 0..2 {
                    let sc = xb.scales[is];
                    let qv = vld1q_u8(qptr.add(side * 16));
                    let nib = vreinterpretq_s8_u8(vandq_u8(vshlq_u8(qv, shift), m3));
                    let yv = vld1q_s8(yb.qs.as_ptr().add(is * 16));
                    let p = vdotq_s32(zero, nib, yv);
                    sum += vaddvq_s32(p) * (sc & 0x0f) as i32;
                    minsum += yb.bsums[is] as i32 * (sc >> 4) as i32;
                    is += 1;
                }
            }
        }
        sumf += dw * yb.d * sum as f32 - dm * yb.d * minsum as f32;
    }
    sumf
}

/// Native NEON dotprod Q3_K x Q8_K.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q3_k_q8_k(x: &[BlockQ3_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m3 = vdupq_n_u8(3);
    let four = vdupq_n_u8(4);
    let zero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d_all = h2f(xb.d);
        let scales = q3_k_scales(xb);
        let mut sum = 0i32;
        let mut is = 0usize;
        for half in 0..2 {
            let qptr = xb.qs.as_ptr().add(half * 32);
            for j in 0..4 {
                let bit = vdupq_n_u8(1u8 << (half * 4 + j));
                let shift = vdupq_n_s8(-((2 * j) as i8));
                for side in 0..2 {
                    let qv = vld1q_u8(qptr.add(side * 16));
                    let qbits = vandq_u8(vshlq_u8(qv, shift), m3);
                    let hm = vld1q_u8(xb.hmask.as_ptr().add(side * 16));
                    let set = vtstq_u8(hm, bit);
                    let sub = vandq_u8(vmvnq_u8(set), four);
                    let val = vsubq_s8(
                        vreinterpretq_s8_u8(qbits),
                        vreinterpretq_s8_u8(sub),
                    );
                    let yv = vld1q_s8(yb.qs.as_ptr().add(is * 16));
                    let p = vdotq_s32(zero, val, yv);
                    sum += vaddvq_s32(p) * (scales[is] - 32);
                    is += 1;
                }
            }
        }
        sumf += d_all * yb.d * sum as f32;
    }
    sumf
}

/// Native NEON dotprod IQ4_NL x Q8_0.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_iq4_nl_q8_0(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let table = vld1q_s8(KVALUES_IQ4NL.as_ptr() as *const i8);
    let m4 = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let qbytes = vld1q_u8(xb.qs.as_ptr());
        let lo = vqtbl1q_s8(table, vandq_u8(qbytes, m4));
        let hi = vqtbl1q_s8(table, vshrq_n_u8::<4>(qbytes));
        let y0 = vld1q_s8(yb.qs.as_ptr());
        let y1 = vld1q_s8(yb.qs.as_ptr().add(16));
        let p = vdotq_s32(vdotq_s32(zero, lo, y0), hi, y1);
        let sum = vaddvq_s32(p);
        sumf += h2f(xb.d) * h2f(yb.d) * sum as f32;
    }
    sumf
}

/// Native NEON dotprod IQ4_XS x Q8_K.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_iq4_xs_q8_k(x: &[BlockIQ4XS], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let table = vld1q_s8(KVALUES_IQ4NL.as_ptr() as *const i8);
    let m4 = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d = h2f(xb.d);
        let mut sum = 0i32;
        for ib in 0..8usize {
            let ls = ((xb.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32
                | ((((xb.scales_h >> (2 * ib)) & 3) as i32) << 4);
            let qbytes = vld1q_u8(xb.qs.as_ptr().add(ib * 16));
            let lo = vqtbl1q_s8(table, vandq_u8(qbytes, m4));
            let hi = vqtbl1q_s8(table, vshrq_n_u8::<4>(qbytes));
            let y0 = vld1q_s8(yb.qs.as_ptr().add(ib * 32));
            let y1 = vld1q_s8(yb.qs.as_ptr().add(ib * 32 + 16));
            let p = vdotq_s32(vdotq_s32(zero, lo, y0), hi, y1);
            sum += vaddvq_s32(p) * (ls - 32);
        }
        sumf += d * yb.d * sum as f32;
    }
    sumf
}

#[target_feature(enable = "neon")]
pub unsafe fn dequantize_q2_k(blocks: &[BlockQ2_K], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    let op = out.as_mut_ptr();
    let m3 = vdupq_n_u8(3);
    for (bi, b) in blocks.iter().enumerate() {
        let d = h2f(b.d);
        let dmin = h2f(b.dmin);
        let base = bi * QK_K;
        let mut o = 0usize;
        let mut is = 0usize;
        for half in 0..2 {
            let qlo = vld1q_u8(b.qs.as_ptr().add(half * 32));
            let qhi = vld1q_u8(b.qs.as_ptr().add(half * 32 + 16));
            for j in 0..4 {
                let shift = 2 * j;
                let v0 = vandq_u8(shift_u8_2(qlo, shift), m3);
                let sc = b.scales[is];
                is += 1;
                store_u8x16_affine(
                    v0,
                    d * (sc & 0x0f) as f32,
                    dmin * (sc >> 4) as f32,
                    op.add(base + o),
                );
                o += 16;
                let v1 = vandq_u8(shift_u8_2(qhi, shift), m3);
                let sc = b.scales[is];
                is += 1;
                store_u8x16_affine(
                    v1,
                    d * (sc & 0x0f) as f32,
                    dmin * (sc >> 4) as f32,
                    op.add(base + o),
                );
                o += 16;
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn dequantize_q3_k(blocks: &[BlockQ3_K], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let op = out.as_mut_ptr();
    let m3 = vdupq_n_u8(3);
    let four = vdupq_n_u8(4);
    for (bi, b) in blocks.iter().enumerate() {
        let d_all = h2f(b.d);
        let mut aux = [
            u32::from_le_bytes(b.scales[0..4].try_into().unwrap()),
            u32::from_le_bytes(b.scales[4..8].try_into().unwrap()),
            u32::from_le_bytes(b.scales[8..12].try_into().unwrap()),
            0u32,
        ];
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let mut scales = [0i8; 16];
        for i in 0..4 {
            let bytes = aux[i].to_le_bytes();
            scales[i * 4..i * 4 + 4].copy_from_slice(&[
                bytes[0] as i8,
                bytes[1] as i8,
                bytes[2] as i8,
                bytes[3] as i8,
            ]);
        }
        let hlo = vld1q_u8(b.hmask.as_ptr());
        let hhi = vld1q_u8(b.hmask.as_ptr().add(16));
        let base = bi * QK_K;
        let mut o = 0usize;
        let mut is = 0usize;
        for half in 0..2 {
            let qlo = vld1q_u8(b.qs.as_ptr().add(half * 32));
            let qhi = vld1q_u8(b.qs.as_ptr().add(half * 32 + 16));
            for j in 0..4 {
                let shift = 2 * j;
                let bit = 1u8 << (half * 4 + j);
                let bitv = vdupq_n_u8(bit);
                let mask0 = vtstq_u8(hlo, bitv);
                let sub0 = vandq_u8(vmvnq_u8(mask0), four);
                let q0 = vandq_u8(shift_u8_2(qlo, shift), m3);
                let val0 = vsubq_s8(vreinterpretq_s8_u8(q0), vreinterpretq_s8_u8(sub0));
                let dl0 = vdupq_n_f32(d_all * (scales[is] as i32 - 32) as f32);
                is += 1;
                store_i8x16_scaled(val0, dl0, op.add(base + o));
                o += 16;
                let mask1 = vtstq_u8(hhi, bitv);
                let sub1 = vandq_u8(vmvnq_u8(mask1), four);
                let q1 = vandq_u8(shift_u8_2(qhi, shift), m3);
                let val1 = vsubq_s8(vreinterpretq_s8_u8(q1), vreinterpretq_s8_u8(sub1));
                let dl1 = vdupq_n_f32(d_all * (scales[is] as i32 - 32) as f32);
                is += 1;
                store_i8x16_scaled(val1, dl1, op.add(base + o));
                o += 16;
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn dequantize_iq4_xs(blocks: &[BlockIQ4XS], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    let op = out.as_mut_ptr();
    let table = vld1q_s8(KVALUES_IQ4NL.as_ptr() as *const i8);
    let m4 = vdupq_n_u8(0x0f);
    for (bi, b) in blocks.iter().enumerate() {
        let d = h2f(b.d);
        let base = bi * QK_K;
        for ib in 0..8usize {
            let ls = ((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as u32
                | ((((b.scales_h >> (2 * ib)) & 3) as u32) << 4);
            let dl = vdupq_n_f32(d * (ls as i32 - 32) as f32);
            let qbytes = vld1q_u8(b.qs.as_ptr().add(ib * 16));
            let lo = vandq_u8(qbytes, m4);
            let hi = vshrq_n_u8(qbytes, 4);
            let vlo = vqtbl1q_s8(table, lo);
            let vhi = vqtbl1q_s8(table, hi);
            store_i8x16_scaled(vlo, dl, op.add(base + ib * 32));
            store_i8x16_scaled(vhi, dl, op.add(base + ib * 32 + 16));
        }
    }
}


/// Four-row packed TQ1_0 GEMV (NEON dotprod): Q8_0 activation chunks are
/// loaded once and shared across up to four packed rows.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_tq1_0_packed4_dotprod(
    blocks: &[PackedTQ1_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    assert!(nb_w > 0 && y.len() >= nb_w * 8);
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(blocks.len() >= groups * nb_w);
    let zero = vdupq_n_s32(0);
    let qh_pow3 = vld1q_u8(TQ_QH_POW3.as_ptr());
    let bp = blocks.as_ptr();
    let yp = y.as_ptr();
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let mut acc = [vdupq_n_f32(0.0); 4];
        let gb = bp.add(g * nb_w);
        for bi in 0..nb_w {
            let blk = &*gb.add(bi);
            let mut dw = [0.0f32; 4];
            for r in 0..valid {
                dw[r] = h2f(blk.rows[r].d);
            }
            for n in 0..5 {
                let yb = &*yp.add(bi * 8 + n);
                let ylo = vld1q_s8(yb.qs.as_ptr());
                let yhi = vld1q_s8(yb.qs.as_ptr().add(16));
                let yd = h2f(yb.d);
                let p3 = vdupq_n_u8(TQ_POW3_NEON[n]);
                for r in 0..valid {
                    let row = &blk.rows[r];
                    let qlo = vld1q_u8(row.qs.as_ptr());
                    let qhi = vld1q_u8(row.qs.as_ptr().add(16));
                    let tlo = tq1_trits16(qlo, p3);
                    let thi = tq1_trits16(qhi, p3);
                    let p = vdotq_s32(vdotq_s32(zero, tlo, ylo), thi, yhi);
                    acc[r] = vfmaq_n_f32(acc[r], vcvtq_f32_s32(p), dw[r] * yd);
                }
            }
            for n in 0..5 {
                let yb = &*yp.add(bi * 8 + 5 + n / 2);
                let yv = vld1q_s8(yb.qs.as_ptr().add((n % 2) * 16));
                let yd = h2f(yb.d);
                let p3 = vdupq_n_u8(TQ_POW3_NEON[n]);
                for r in 0..valid {
                    let row = &blk.rows[r];
                    let qt = vld1q_u8(row.qs.as_ptr().add(32));
                    let trit = tq1_trits16(qt, p3);
                    let p = vdotq_s32(zero, trit, yv);
                    acc[r] = vfmaq_n_f32(acc[r], vcvtq_f32_s32(p), dw[r] * yd);
                }
            }
            let yb = &*yp.add(bi * 8 + 7);
            let yv = vld1q_s8(yb.qs.as_ptr().add(16));
            let yd = h2f(yb.d);
            for r in 0..valid {
                let row = &blk.rows[r];
                let qh_word = u32::from_le_bytes(row.qh);
                let rep = vreinterpretq_u8_u32(vdupq_n_u32(qh_word));
                let trit = tq1_trits16(rep, qh_pow3);
                let p = vdotq_s32(zero, trit, yv);
                acc[r] = vfmaq_n_f32(acc[r], vcvtq_f32_s32(p), dw[r] * yd);
            }
        }
        for r in 0..valid {
            out[g * 4 + r] = vaddvq_f32(acc[r]);
        }
    }
}

/// Four-row packed TQ2_0 GEMV (NEON dotprod), activation chunks shared across
/// up to four rows.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemv_tq2_0_packed4_dotprod(
    blocks: &[PackedTQ2_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    assert!(nb_w > 0 && y.len() >= nb_w * 8);
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(blocks.len() >= groups * nb_w);
    let zero = vdupq_n_s32(0);
    let bp = blocks.as_ptr();
    let yp = y.as_ptr();
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let mut acc = [vdupq_n_f32(0.0); 4];
        let gb = bp.add(g * nb_w);
        for bi in 0..nb_w {
            let blk = &*gb.add(bi);
            let mut dw = [0.0f32; 4];
            for r in 0..valid {
                dw[r] = h2f(blk.rows[r].d);
            }
            for group in 0..2 {
                for l in 0..4 {
                    let yb = &*yp.add(bi * 8 + group * 4 + l);
                    let ylo = vld1q_s8(yb.qs.as_ptr());
                    let yhi = vld1q_s8(yb.qs.as_ptr().add(16));
                    let yd = h2f(yb.d);
                    for r in 0..valid {
                        let row = &blk.rows[r];
                        let qlo = vld1q_u8(row.qs.as_ptr().add(group * 32));
                        let qhi = vld1q_u8(row.qs.as_ptr().add(group * 32 + 16));
                        let tlo = tq2_trits16(qlo, l);
                        let thi = tq2_trits16(qhi, l);
                        let p = vdotq_s32(vdotq_s32(zero, tlo, ylo), thi, yhi);
                        acc[r] = vfmaq_n_f32(acc[r], vcvtq_f32_s32(p), dw[r] * yd);
                    }
                }
            }
        }
        for r in 0..valid {
            out[g * 4 + r] = vaddvq_f32(acc[r]);
        }
    }
}
