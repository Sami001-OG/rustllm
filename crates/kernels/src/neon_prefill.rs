//! Weight-stationary AArch64 dotprod prefill tiles for raw K-quant matrices.
//!
//! Each output row is decoded once per block and reused across four tokens,
//! avoiding the per-token weight reload/decode of the single-token dot path.
//! Output is token-major with caller-provided stride.

use crate::quant::*;
use core::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
unsafe fn h2f(h: u16) -> f32 {
    let hv = vdup_n_u16(h);
    let f = vcvt_f32_f16(vreinterpret_f16_u16(hv));
    vgetq_lane_f32::<0>(f)
}

#[inline(always)]
fn q4_k_scales(block: &BlockQ4_K) -> ([i32; 8], [i16; 8]) {
    let mut sc = [0i32; 8];
    let mut mn = [0i16; 8];
    for s in 0..8 {
        let (a, b) = get_scale_min_k4(s, &block.scales);
        sc[s] = a as i32;
        mn[s] = b as i16;
    }
    (sc, mn)
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q4_k_q8_k_dotprod(
    x: &[BlockQ4_K],
    y: &[BlockQ8_K],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    if batch == 0 || nrows == 0 {
        return;
    }
    debug_assert!(nb > 0 && x.len() >= nrows * nb && y.len() >= batch * nb);
    let m4b = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut t0 = 0usize;
        while t0 + 4 <= batch {
            let mut surf = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dw = h2f(xb.d);
                let dminw = h2f(xb.dmin);
                let (sc, mn) = q4_k_scales(xb);
                let mins = vld1q_s16(mn.as_ptr());
                let mut minsum = [0i32; 4];
                for tt in 0..4 {
                    let yb = &*yp.add((t0 + tt) * nb + b);
                    let sums = yb.bsums.as_ptr();
                    let pair = vpaddq_s16(vld1q_s16(sums), vld1q_s16(sums.add(8)));
                    let low = vmull_s16(vget_low_s16(pair), vget_low_s16(mins));
                    minsum[tt] = vaddvq_s32(vmlal_high_s16(low, pair, mins));
                }
                let mut a0 = zero;
                let mut a1 = zero;
                let mut a2 = zero;
                let mut a3 = zero;
                let mut q4p = xb.qs.as_ptr();
                for j in 0..4 {
                    let q4a = vld1q_u8(q4p);
                    let q4b = vld1q_u8(q4p.add(16));
                    let lo0 = vreinterpretq_s8_u8(vandq_u8(q4a, m4b));
                    let lo1 = vreinterpretq_s8_u8(vandq_u8(q4b, m4b));
                    let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q4a, 4));
                    let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q4b, 4));
                    macro_rules! q4_tok {
                        ($tt:expr, $acc:ident) => {{
                            let yb = &*yp.add((t0 + $tt) * nb + b);
                            let q8p = yb.qs.as_ptr();
                            let p0 = vdotq_s32(
                                vdotq_s32(zero, lo0, vld1q_s8(q8p.add(j * 64))),
                                lo1,
                                vld1q_s8(q8p.add(j * 64 + 16)),
                            );
                            let p1 = vdotq_s32(
                                vdotq_s32(zero, hi0, vld1q_s8(q8p.add(j * 64 + 32))),
                                hi1,
                                vld1q_s8(q8p.add(j * 64 + 48)),
                            );
                            $acc = vmlaq_n_s32($acc, p0, sc[2 * j]);
                            $acc = vmlaq_n_s32($acc, p1, sc[2 * j + 1]);
                        }};
                    }
                    q4_tok!(0, a0);
                    q4_tok!(1, a1);
                    q4_tok!(2, a2);
                    q4_tok!(3, a3);
                    q4p = q4p.add(32);
                }
                let acc = [a0, a1, a2, a3];
                for tt in 0..4 {
                    let yb = &*yp.add((t0 + tt) * nb + b);
                    let dx = yb.d;
                    let sumi = vaddvq_s32(acc[tt]);
                    surf[tt] += dw * dx * sumi as f32 - dminw * dx * minsum[tt] as f32;
                }
            }
            for tt in 0..4 {
                *out.add((t0 + tt) * out_stride + row) = surf[tt];
            }
            t0 += 4;
        }
        while t0 < batch {
            let xrow_s = core::slice::from_raw_parts(xrow, nb);
            let yt = core::slice::from_raw_parts(yp.add(t0 * nb), nb);
            *out.add(t0 * out_stride + row) = crate::neon::dot_q4_k_q8_k(xrow_s, yt);
            t0 += 1;
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q6_k_q8_k_dotprod(
    x: &[BlockQ6_K],
    y: &[BlockQ8_K],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    if batch == 0 || nrows == 0 {
        return;
    }
    debug_assert!(nb > 0 && x.len() >= nrows * nb && y.len() >= batch * nb);
    let m4b = vdupq_n_u8(0x0f);
    let m3 = vdupq_n_u8(0x03);
    let zero = vdupq_n_s32(0);
    let sub32 = vdupq_n_s8(32);
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut t0 = 0usize;
        while t0 + 4 <= batch {
            let mut surf = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dw = h2f(xb.d);
                let mut a0 = zero;
                let mut a1 = zero;
                let mut a2 = zero;
                let mut a3 = zero;
                for half in 0..2 {
                    let qh = xb.qh.as_ptr().add(half * 32);
                    let ql = xb.ql.as_ptr().add(half * 64);
                    let qh0 = vld1q_u8(qh);
                    let qh1 = vld1q_u8(qh.add(16));
                    let ql0 = vld1q_u8(ql);
                    let ql1 = vld1q_u8(ql.add(16));
                    let ql2 = vld1q_u8(ql.add(32));
                    let ql3 = vld1q_u8(ql.add(48));
                    let qh0_s2 = vshrq_n_u8(qh0, 2);
                    let qh1_s2 = vshrq_n_u8(qh1, 2);
                    let qh0_s4 = vshrq_n_u8(qh0, 4);
                    let qh1_s4 = vshrq_n_u8(qh1, 4);
                    let qh0_s6 = vshrq_n_u8(qh0, 6);
                    let qh1_s6 = vshrq_n_u8(qh1, 6);

                    let v0 = vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qh0, m3), 4));
                    let v1 = vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(qh1, m3), 4));
                    let v2 = vorrq_u8(vandq_u8(ql2, m4b), vshlq_n_u8(vandq_u8(qh0_s2, m3), 4));
                    let v3 = vorrq_u8(vandq_u8(ql3, m4b), vshlq_n_u8(vandq_u8(qh1_s2, m3), 4));
                    let s0 = vsubq_s8(vreinterpretq_s8_u8(v0), sub32);
                    let s1 = vsubq_s8(vreinterpretq_s8_u8(v1), sub32);
                    let s2 = vsubq_s8(vreinterpretq_s8_u8(v2), sub32);
                    let s3 = vsubq_s8(vreinterpretq_s8_u8(v3), sub32);

                    let w0 = vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(qh0_s4, m3), 4));
                    let w1 = vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(qh1_s4, m3), 4));
                    let w2 = vorrq_u8(vshrq_n_u8(ql2, 4), vshlq_n_u8(vandq_u8(qh0_s6, m3), 4));
                    let w3 = vorrq_u8(vshrq_n_u8(ql3, 4), vshlq_n_u8(vandq_u8(qh1_s6, m3), 4));
                    let u0 = vsubq_s8(vreinterpretq_s8_u8(w0), sub32);
                    let u1 = vsubq_s8(vreinterpretq_s8_u8(w1), sub32);
                    let u2 = vsubq_s8(vreinterpretq_s8_u8(w2), sub32);
                    let u3 = vsubq_s8(vreinterpretq_s8_u8(w3), sub32);

                    let sc8 = vld1_s8(xb.scales.as_ptr().add(half * 8));
                    let sc16 = vmovl_s8(sc8);
                    let sc_lo = vmovl_s16(vget_low_s16(sc16));
                    let sc_hi = vmovl_s16(vget_high_s16(sc16));
                    macro_rules! q6_tok {
                        ($tt:expr, $acc:ident) => {{
                            let yb = &*yp.add((t0 + $tt) * nb + b);
                            let q8p = yb.qs.as_ptr().add(half * 128);
                            $acc = vmlaq_laneq_s32::<0>($acc, vdotq_s32(zero, s0, vld1q_s8(q8p)), sc_lo);
                            $acc = vmlaq_laneq_s32::<1>($acc, vdotq_s32(zero, s1, vld1q_s8(q8p.add(16))), sc_lo);
                            $acc = vmlaq_laneq_s32::<2>($acc, vdotq_s32(zero, s2, vld1q_s8(q8p.add(32))), sc_lo);
                            $acc = vmlaq_laneq_s32::<3>($acc, vdotq_s32(zero, s3, vld1q_s8(q8p.add(48))), sc_lo);
                            $acc = vmlaq_laneq_s32::<0>($acc, vdotq_s32(zero, u0, vld1q_s8(q8p.add(64))), sc_hi);
                            $acc = vmlaq_laneq_s32::<1>($acc, vdotq_s32(zero, u1, vld1q_s8(q8p.add(80))), sc_hi);
                            $acc = vmlaq_laneq_s32::<2>($acc, vdotq_s32(zero, u2, vld1q_s8(q8p.add(96))), sc_hi);
                            $acc = vmlaq_laneq_s32::<3>($acc, vdotq_s32(zero, u3, vld1q_s8(q8p.add(112))), sc_hi);
                        }};
                    }
                    q6_tok!(0, a0);
                    q6_tok!(1, a1);
                    q6_tok!(2, a2);
                    q6_tok!(3, a3);
                }
                let acc = [a0, a1, a2, a3];
                for tt in 0..4 {
                    let yb = &*yp.add((t0 + tt) * nb + b);
                    let isum = vaddvq_s32(acc[tt]);
                    surf[tt] += dw * yb.d * isum as f32;
                }
            }
            for tt in 0..4 {
                *out.add((t0 + tt) * out_stride + row) = surf[tt];
            }
            t0 += 4;
        }
        while t0 < batch {
            let xrow_s = core::slice::from_raw_parts(xrow, nb);
            let yt = core::slice::from_raw_parts(yp.add(t0 * nb), nb);
            *out.add(t0 * out_stride + row) = crate::neon::dot_q6_k_q8_k(xrow_s, yt);
            t0 += 1;
        }
    }
}
