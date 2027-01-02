//! Portable scalar fallback kernels. These are used on non-aarch64 hosts, when
//! the NEON backend is explicitly disabled, and as the numerical reference in
//! SIMD parity tests.

use crate::quant::*;

// ---------------------------------------------------------------------------
// Dequantization
// ---------------------------------------------------------------------------

pub fn dequantize_q4_0(blocks: &[BlockQ4_0], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK4_0);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK4_0)) {
        let d = f16_to_f32(b.d);
        for j in 0..16 {
            dst[j] = ((b.qs[j] & 0x0f) as i32 - 8) as f32 * d;
            dst[j + 16] = ((b.qs[j] >> 4) as i32 - 8) as f32 * d;
        }
    }
}

pub fn dequantize_q4_1(blocks: &[BlockQ4_1], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK4_1);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK4_1)) {
        let d = f16_to_f32(b.d);
        let m = f16_to_f32(b.m);
        for j in 0..16 {
            dst[j] = (b.qs[j] & 0x0f) as f32 * d + m;
            dst[j + 16] = (b.qs[j] >> 4) as f32 * d + m;
        }
    }
}

pub fn dequantize_q5_0(blocks: &[BlockQ5_0], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK5_0);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK5_0)) {
        let d = f16_to_f32(b.d);
        let qh = u32::from_le_bytes(b.qh);
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = (((b.qs[j] & 0x0f) | xh0) as i32) - 16;
            let x1 = (((b.qs[j] >> 4) | xh1) as i32) - 16;
            dst[j] = x0 as f32 * d;
            dst[j + 16] = x1 as f32 * d;
        }
    }
}

pub fn dequantize_q5_1(blocks: &[BlockQ5_1], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK5_1);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK5_1)) {
        let d = f16_to_f32(b.d);
        let m = f16_to_f32(b.m);
        let qh = u32::from_le_bytes(b.qh);
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = ((b.qs[j] & 0x0f) | xh0) as f32;
            let x1 = ((b.qs[j] >> 4) | xh1) as f32;
            dst[j] = x0 * d + m;
            dst[j + 16] = x1 * d + m;
        }
    }
}

pub fn dequantize_q8_0(blocks: &[BlockQ8_0], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK8_0);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK8_0)) {
        let d = f16_to_f32(b.d);
        for j in 0..QK8_0 {
            dst[j] = b.qs[j] as f32 * d;
        }
    }
}

/// Exact reference dequantization for IQ4_NL blocks (non-linear 4-bit table).
pub fn dequantize_iq4_nl(blocks: &[BlockIQ4NL], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_IQ4_NL);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_IQ4_NL)) {
        let d = f16_to_f32(b.d);
        for j in 0..QK_IQ4_NL / 2 {
            dst[j] = d * KVALUES_IQ4NL[(b.qs[j] & 0x0f) as usize] as f32;
            dst[j + QK_IQ4_NL / 2] = d * KVALUES_IQ4NL[(b.qs[j] >> 4) as usize] as f32;
        }
    }
}

const TQ_POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Exact reference dequantization for TQ1_0 ternary blocks (256 values/block).
pub fn dequantize_tq1_0(blocks: &[BlockTQ1_0], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(b.d);
        let mut o = 0usize;
        // First 32 bytes: 5 stages x 32 values (base-3 digits packed via *3>>8).
        for n in 0..5 {
            for m in 0..32 {
                let q = b.qs[m].wrapping_mul(TQ_POW3[n]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                dst[o] = (xi - 1) as f32 * d;
                o += 1;
            }
        }
        // Tail 16 bytes: 5 stages x 16 values.
        for n in 0..5 {
            for m in 0..16 {
                let q = b.qs[32 + m].wrapping_mul(TQ_POW3[n]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                dst[o] = (xi - 1) as f32 * d;
                o += 1;
            }
        }
        // qh[4]: 4 stages x 4 values = 16 values.
        for n in 0..4 {
            for j in 0..4 {
                let q = b.qh[j].wrapping_mul(TQ_POW3[n]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                dst[o] = (xi - 1) as f32 * d;
                o += 1;
            }
        }
        debug_assert_eq!(o, QK_K);
    }
}

/// Exact reference dequantization for TQ2_0 ternary blocks (256 values/block).
pub fn dequantize_tq2_0(blocks: &[BlockTQ2_0], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(b.d);
        let mut o = 0usize;
        for group in 0..2 {
            let qs = &b.qs[group * 32..group * 32 + 32];
            for l in 0..4 {
                for m in 0..32 {
                    let code = (qs[m] >> (2 * l)) & 3;
                    dst[o] = (code as i32 - 1) as f32 * d;
                    o += 1;
                }
            }
        }
        debug_assert_eq!(o, QK_K);
    }
}

/// Exact reference dequantization for Q2_K blocks (matches ggml).
pub fn dequantize_q2_k(blocks: &[BlockQ2_K], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(b.d);
        let dmin = f16_to_f32(b.dmin);
        let mut o = 0usize;
        let mut is = 0usize;
        for half in 0..2 {
            let q = &b.qs[half * 32..half * 32 + 32];
            let mut shift = 0u32;
            for _j in 0..4 {
                let sc = b.scales[is];
                is += 1;
                let dl = d * (sc & 0x0f) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    let v = ((q[l] >> shift) & 3) as i32;
                    dst[o] = dl * v as f32 - ml;
                    o += 1;
                }
                let sc = b.scales[is];
                is += 1;
                let dl = d * (sc & 0x0f) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    let v = ((q[l + 16] >> shift) & 3) as i32;
                    dst[o] = dl * v as f32 - ml;
                    o += 1;
                }
                shift += 2;
            }
        }
        debug_assert_eq!(o, QK_K);
    }
}

/// Exact reference dequantization for Q3_K blocks (matches ggml).
pub fn dequantize_q3_k(blocks: &[BlockQ3_K], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        let d_all = f16_to_f32(b.d);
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
        let mut o = 0usize;
        let mut is = 0usize;
        for half in 0..2 {
            let q = &b.qs[half * 32..half * 32 + 32];
            let hm = &b.hmask;
            let mut shift = 0u32;
            for j in 0..4 {
                let bit = 1u8 << (half * 4 + j);
                let dl0 = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[l] >> shift) & 3) as i32;
                    let sub = if hm[l] & bit != 0 { 0 } else { 4 };
                    dst[o] = dl0 * (qv - sub) as f32;
                    o += 1;
                }
                let dl1 = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[l + 16] >> shift) & 3) as i32;
                    let sub = if hm[l + 16] & bit != 0 { 0 } else { 4 };
                    dst[o] = dl1 * (qv - sub) as f32;
                    o += 1;
                }
                shift += 2;
            }
        }
        debug_assert_eq!(o, QK_K);
    }
}

/// Exact reference dequantization for IQ4_XS blocks (non-linear 4-bit table).
pub fn dequantize_iq4_xs(blocks: &[BlockIQ4XS], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(b.d);
        let mut qs = 0usize;
        for ib in 0..8usize {
            let ls = ((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as u32
                | ((((b.scales_h >> (2 * ib)) & 3) as u32) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            for j in 0..16 {
                let byte = b.qs[qs + j];
                dst[ib * 32 + j] = dl * KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32;
                dst[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
            }
            qs += 16;
        }
    }
}

/// Scalar Q2_K dot with Q8_K activations (reference and fallback).
pub fn dot_q2_k_q8_k(x: &[BlockQ2_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let dw = f16_to_f32(xb.d);
        let dm = f16_to_f32(xb.dmin);
        let mut sum = 0i32;
        let mut minsum = 0i32;
        let mut is = 0usize;
        for half in 0..2 {
            let q = &xb.qs[half * 32..half * 32 + 32];
            for j in 0..4 {
                let shift = 2 * j;
                for side in 0..2 {
                    let sc = xb.scales[is];
                    let mut dot = 0i32;
                    for l in 0..16 {
                        let qv = ((q[side * 16 + l] >> shift) & 3) as i32;
                        dot += qv * yb.qs[is * 16 + l] as i32;
                    }
                    sum += dot * (sc & 0x0f) as i32;
                    minsum += yb.bsums[is] as i32 * (sc >> 4) as i32;
                    is += 1;
                }
            }
        }
        sumf += dw * yb.d * sum as f32 - dm * yb.d * minsum as f32;
    }
    sumf
}

pub(crate) fn scalar_q3_k_scales(b: &BlockQ3_K) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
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
        for j in 0..4 {
            scales[i * 4 + j] = bytes[j] as i8;
        }
    }
    scales
}

/// Scalar Q3_K dot with Q8_K activations (reference and fallback).
pub fn dot_q3_k_q8_k(x: &[BlockQ3_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d_all = f16_to_f32(xb.d);
        let scales = scalar_q3_k_scales(xb);
        let mut sum = 0i32;
        let mut is = 0usize;
        for half in 0..2 {
            let q = &xb.qs[half * 32..half * 32 + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let bit = 1u8 << (half * 4 + j);
                for side in 0..2 {
                    let mut dot = 0i32;
                    for l in 0..16 {
                        let qv = ((q[side * 16 + l] >> shift) & 3) as i32;
                        let sub = if xb.hmask[side * 16 + l] & bit != 0 { 0 } else { 4 };
                        dot += (qv - sub) * yb.qs[is * 16 + l] as i32;
                    }
                    sum += dot * (scales[is] as i32 - 32);
                    is += 1;
                }
            }
        }
        sumf += d_all * yb.d * sum as f32;
    }
    sumf
}

/// Scalar IQ4_NL dot with Q8_0 activations (reference and fallback).
pub fn dot_iq4_nl_q8_0(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let mut sum = 0i32;
        for j in 0..QK_IQ4_NL / 2 {
            let lo = KVALUES_IQ4NL[(xb.qs[j] & 0x0f) as usize] as i32;
            let hi = KVALUES_IQ4NL[(xb.qs[j] >> 4) as usize] as i32;
            sum += lo * yb.qs[j] as i32 + hi * yb.qs[j + QK_IQ4_NL / 2] as i32;
        }
        sumf += f16_to_f32(xb.d) * f16_to_f32(yb.d) * sum as f32;
    }
    sumf
}

/// Scalar IQ4_XS dot with Q8_K activations (reference and fallback).
pub fn dot_iq4_xs_q8_k(x: &[BlockIQ4XS], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d = f16_to_f32(xb.d);
        let mut sum = 0i32;
        for ib in 0..8usize {
            let ls = ((xb.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32
                | ((((xb.scales_h >> (2 * ib)) & 3) as i32) << 4);
            let mut dot = 0i32;
            for j in 0..16 {
                let byte = xb.qs[ib * 16 + j];
                let lo = KVALUES_IQ4NL[(byte & 0x0f) as usize] as i32;
                let hi = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
                dot += lo * yb.qs[ib * 32 + j] as i32 + hi * yb.qs[ib * 32 + j + 16] as i32;
            }
            sum += dot * (ls - 32);
        }
        sumf += d * yb.d * sum as f32;
    }
    sumf
}

/// Scalar ternary TQ1_0 dot with Q8_0 activations (reference / fallback).
pub fn dot_tq1_0_q8_0(x: &[BlockTQ1_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(y.len(), x.len() * 8);
    let mut sumf = 0.0f32;
    for (bi, xb) in x.iter().enumerate() {
        let d = f16_to_f32(xb.d);
        let base = bi * 8;
        for n in 0..5 {
            let mut isum = 0i32;
            for m in 0..32 {
                let q = xb.qs[m].wrapping_mul(TQ_POW3[n]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                isum += (xi - 1) * y[base + n].qs[m] as i32;
            }
            sumf += d * f16_to_f32(y[base + n].d) * isum as f32;
        }
        for n in 0..5 {
            let mut isum = 0i32;
            let blk = &y[base + 5 + n / 2];
            let off = (n % 2) * 16;
            for m in 0..16 {
                let q = xb.qs[32 + m].wrapping_mul(TQ_POW3[n]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                isum += (xi - 1) * blk.qs[off + m] as i32;
            }
            sumf += d * f16_to_f32(blk.d) * isum as f32;
        }
        let mut isum = 0i32;
        let blk = &y[base + 7];
        for n in 0..4 {
            for j in 0..4 {
                let q = xb.qh[j].wrapping_mul(TQ_POW3[n]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                isum += (xi - 1) * blk.qs[16 + n * 4 + j] as i32;
            }
        }
        sumf += d * f16_to_f32(blk.d) * isum as f32;
    }
    sumf
}

/// Scalar ternary TQ2_0 dot with Q8_0 activations (reference / fallback).
pub fn dot_tq2_0_q8_0(x: &[BlockTQ2_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(y.len(), x.len() * 8);
    let mut sumf = 0.0f32;
    for (bi, xb) in x.iter().enumerate() {
        let d = f16_to_f32(xb.d);
        let base = bi * 8;
        for group in 0..2 {
            let qs = &xb.qs[group * 32..group * 32 + 32];
            for l in 0..4 {
                let blk = &y[base + group * 4 + l];
                let mut isum = 0i32;
                for m in 0..32 {
                    let code = ((qs[m] >> (2 * l)) & 3) as i32;
                    isum += (code - 1) * blk.qs[m] as i32;
                }
                sumf += d * f16_to_f32(blk.d) * isum as f32;
            }
        }
    }
    sumf
}

pub fn dequantize_q4_k(blocks: &[BlockQ4_K], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(b.d);
        let dmin = f16_to_f32(b.dmin);
        for chunk in 0..4 {
            let (s0, m0) = get_scale_min_k4(2 * chunk, &b.scales);
            let (s1, m1) = get_scale_min_k4(2 * chunk + 1, &b.scales);
            let d1 = d * s0 as f32;
            let min1 = dmin * m0 as f32;
            let d2 = d * s1 as f32;
            let min2 = dmin * m1 as f32;
            let q = &b.qs[chunk * 32..chunk * 32 + 32];
            let o = chunk * 64;
            for l in 0..32 {
                dst[o + l] = d1 * (q[l] & 0x0f) as f32 - min1;
                dst[o + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
            }
        }
    }
}

pub fn dequantize_q5_k(blocks: &[BlockQ5_K], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(b.d);
        let dmin = f16_to_f32(b.dmin);
        for chunk in 0..4 {
            let (s0, m0) = get_scale_min_k4(2 * chunk, &b.scales);
            let (s1, m1) = get_scale_min_k4(2 * chunk + 1, &b.scales);
            let d1 = d * s0 as f32;
            let min1 = dmin * m0 as f32;
            let d2 = d * s1 as f32;
            let min2 = dmin * m1 as f32;
            let q = &b.qs[chunk * 32..chunk * 32 + 32];
            let qh = &b.qh[..32];
            let lo_mask = 1u8 << (2 * chunk);
            let hi_mask = 1u8 << (2 * chunk + 1);
            let o = chunk * 64;
            for l in 0..32 {
                let v0 = (q[l] & 0x0f) + if qh[l] & lo_mask != 0 { 16 } else { 0 };
                let v1 = (q[l] >> 4) + if qh[l] & hi_mask != 0 { 16 } else { 0 };
                dst[o + l] = d1 * v0 as f32 - min1;
                dst[o + 32 + l] = d2 * v1 as f32 - min2;
            }
        }
    }
}

/// Decode the 6-bit signed values (already centered: -32..31) of one Q6_K
/// super-block into `out`.
#[inline]
pub fn decode_q6_k_block(b: &BlockQ6_K, out: &mut [i8; QK_K]) {
    for half in 0..2 {
        let ql = &b.ql[half * 64..half * 64 + 64];
        let qh = &b.qh[half * 32..half * 32 + 32];
        let o = half * 128;
        for l in 0..32 {
            let q1 = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            out[o + l] = q1 as i8;
            out[o + 32 + l] = q2 as i8;
            out[o + 64 + l] = q3 as i8;
            out[o + 96 + l] = q4 as i8;
        }
    }
}

pub fn dequantize_q6_k(blocks: &[BlockQ6_K], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    let mut tmp = [0i8; QK_K];
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(b.d);
        decode_q6_k_block(b, &mut tmp);
        for s in 0..16 {
            let sc = b.scales[s] as f32 * d;
            for j in 0..16 {
                dst[s * 16 + j] = sc * tmp[s * 16 + j] as f32;
            }
        }
    }
}

pub fn dequantize_q8_k(blocks: &[BlockQ8_K], out: &mut [f32]) {
    debug_assert_eq!(out.len(), blocks.len() * QK_K);
    for (b, dst) in blocks.iter().zip(out.chunks_exact_mut(QK_K)) {
        for j in 0..QK_K {
            dst[j] = b.d * b.qs[j] as f32;
        }
    }
}

// ---------------------------------------------------------------------------
// Activation quantization
// ---------------------------------------------------------------------------

/// Quantize a row to Q8_0 blocks, matching `quantize_row_q8_0_ref` in ggml.
pub fn quantize_row_q8_0(x: &[f32], y: &mut [BlockQ8_0]) {
    debug_assert_eq!(x.len(), y.len() * QK8_0);
    for (xb, yb) in x.as_chunks::<QK8_0>().0.iter().zip(y.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in xb {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        yb.d = f32_to_f16(d);
        for j in 0..QK8_0 {
            yb.qs[j] = (xb[j] * id).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Quantize a row to Q8_K blocks, matching `quantize_row_q8_K_ref` in ggml.
pub fn quantize_row_q8_k(x: &[f32], y: &mut [BlockQ8_K]) {
    debug_assert_eq!(x.len(), y.len() * QK_K);
    for (xb, yb) in x.as_chunks::<QK_K>().0.iter().zip(y.iter_mut()) {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            yb.d = 0.0;
            yb.qs = [0; QK_K];
            yb.bsums = [0; QK_K / 16];
            continue;
        }
        let iscale = -127.0 / max;
        for j in 0..QK_K {
            let v = (iscale * xb[j]).round();
            yb.qs[j] = v.min(127.0).max(-127.0) as i8;
        }
        for s in 0..QK_K / 16 {
            let mut sum = 0i32;
            for j in 0..16 {
                sum += yb.qs[s * 16 + j] as i32;
            }
            yb.bsums[s] = sum as i16;
        }
        yb.d = 1.0 / iscale;
    }
}

// ---------------------------------------------------------------------------
// Dot products
// ---------------------------------------------------------------------------

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let chunks = n / 4;
    for c in 0..chunks {
        let i = c * 4;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for i in chunks * 4..n {
        s += a[i] * b[i];
    }
    s
}

pub fn dot_q4_0_q8_0(x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let mut sumi = 0i32;
        for j in 0..16 {
            let v0 = (xb.qs[j] & 0x0f) as i32 - 8;
            let v1 = (xb.qs[j] >> 4) as i32 - 8;
            sumi += v0 * yb.qs[j] as i32 + v1 * yb.qs[j + 16] as i32;
        }
        sumf += sumi as f32 * f16_to_f32(xb.d) * f16_to_f32(yb.d);
    }
    sumf
}

pub fn dot_q4_1_q8_0(x: &[BlockQ4_1], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let mut sumi = 0i32;
        let mut sumq = 0i32;
        for j in 0..16 {
            let v0 = (xb.qs[j] & 0x0f) as i32;
            let v1 = (xb.qs[j] >> 4) as i32;
            let y0 = yb.qs[j] as i32;
            let y1 = yb.qs[j + 16] as i32;
            sumi += v0 * y0 + v1 * y1;
            sumq += y0 + y1;
        }
        let d = f16_to_f32(xb.d) * f16_to_f32(yb.d);
        let m = f16_to_f32(xb.m) * f16_to_f32(yb.d);
        sumf += sumi as f32 * d + sumq as f32 * m;
    }
    sumf
}

pub fn dot_q5_1_q8_0(x: &[BlockQ5_1], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let qh = u32::from_le_bytes(xb.qh);
        let mut sumi = 0i32;
        let mut sumq = 0i32;
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let v0 = ((xb.qs[j] & 0x0f) | xh0) as i32;
            let v1 = ((xb.qs[j] >> 4) | xh1) as i32;
            let y0 = yb.qs[j] as i32;
            let y1 = yb.qs[j + 16] as i32;
            sumi += v0 * y0 + v1 * y1;
            sumq += y0 + y1;
        }
        let d = f16_to_f32(xb.d) * f16_to_f32(yb.d);
        let m = f16_to_f32(xb.m) * f16_to_f32(yb.d);
        sumf += sumi as f32 * d + sumq as f32 * m;
    }
    sumf
}

pub fn dot_q5_0_q8_0(x: &[BlockQ5_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let qh = u32::from_le_bytes(xb.qh);
        let mut sumi = 0i32;
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let v0 = ((xb.qs[j] & 0x0f) | xh0) as i32 - 16;
            let v1 = ((xb.qs[j] >> 4) | xh1) as i32 - 16;
            sumi += v0 * yb.qs[j] as i32 + v1 * yb.qs[j + 16] as i32;
        }
        sumf += sumi as f32 * f16_to_f32(xb.d) * f16_to_f32(yb.d);
    }
    sumf
}

pub fn dot_q8_0_q8_0(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let mut sumi = 0i32;
        for j in 0..QK8_0 {
            sumi += xb.qs[j] as i32 * yb.qs[j] as i32;
        }
        sumf += sumi as f32 * f16_to_f32(xb.d) * f16_to_f32(yb.d);
    }
    sumf
}

pub fn dot_q4_k_q8_k(x: &[BlockQ4_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d = f16_to_f32(xb.d) * yb.d;
        let dmin = f16_to_f32(xb.dmin) * yb.d;
        let mut sum = 0i32;
        let mut minsum = 0i32;
        for s in 0..8 {
            let (sc, mn) = get_scale_min_k4(s, &xb.scales);
            minsum += (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32) * mn as i32;
            let _ = sc;
        }
        for chunk in 0..4 {
            let qs = &xb.qs[chunk * 32..chunk * 32 + 32];
            let q8 = &yb.qs[chunk * 64..chunk * 64 + 64];
            let (sc0, _) = get_scale_min_k4(2 * chunk, &xb.scales);
            let (sc1, _) = get_scale_min_k4(2 * chunk + 1, &xb.scales);
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for l in 0..32 {
                dot0 += (qs[l] & 0x0f) as i32 * q8[l] as i32;
                dot1 += (qs[l] >> 4) as i32 * q8[32 + l] as i32;
            }
            sum += dot0 * sc0 as i32 + dot1 * sc1 as i32;
        }
        sumf += d * sum as f32 - dmin * minsum as f32;
    }
    sumf
}

pub fn dot_q5_k_q8_k(x: &[BlockQ5_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d = f16_to_f32(xb.d) * yb.d;
        let dmin = f16_to_f32(xb.dmin) * yb.d;
        let mut sum = 0i32;
        let mut minsum = 0i32;
        for s in 0..8 {
            let (_, mn) = get_scale_min_k4(s, &xb.scales);
            minsum += (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32) * mn as i32;
        }
        for chunk in 0..4 {
            let qs = &xb.qs[chunk * 32..chunk * 32 + 32];
            let qh = &xb.qh[..32];
            let q8 = &yb.qs[chunk * 64..chunk * 64 + 64];
            let (sc0, _) = get_scale_min_k4(2 * chunk, &xb.scales);
            let (sc1, _) = get_scale_min_k4(2 * chunk + 1, &xb.scales);
            let lo_mask = 1u8 << (2 * chunk);
            let hi_mask = 1u8 << (2 * chunk + 1);
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for l in 0..32 {
                let v0 = (qs[l] & 0x0f) as i32 + if qh[l] & lo_mask != 0 { 16 } else { 0 };
                let v1 = (qs[l] >> 4) as i32 + if qh[l] & hi_mask != 0 { 16 } else { 0 };
                dot0 += v0 * q8[l] as i32;
                dot1 += v1 * q8[32 + l] as i32;
            }
            sum += dot0 * sc0 as i32 + dot1 * sc1 as i32;
        }
        sumf += d * sum as f32 - dmin * minsum as f32;
    }
    sumf
}

pub fn dot_q6_k_q8_k(x: &[BlockQ6_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    let mut tmp = [0i8; QK_K];
    for (xb, yb) in x.iter().zip(y.iter()) {
        decode_q6_k_block(xb, &mut tmp);
        let mut sum = 0i32;
        for s in 0..16 {
            let mut dot = 0i32;
            for j in 0..16 {
                dot += tmp[s * 16 + j] as i32 * yb.qs[s * 16 + j] as i32;
            }
            sum += dot * xb.scales[s] as i32;
        }
        sumf += f16_to_f32(xb.d) * yb.d * sum as f32;
    }
    sumf
}

pub fn dot_f16_f32(a: &[u16], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for (&h, &x) in a.iter().zip(b.iter()) {
        s += f16_to_f32(h) * x;
    }
    s
}

/// Compute `out += p * v` (used for attention value accumulation).
pub fn axpy(out: &mut [f32], p: f32, v: &[f32]) {
    debug_assert_eq!(out.len(), v.len());
    for (o, &x) in out.iter_mut().zip(v.iter()) {
        *o += p * x;
    }
}

pub fn vec_add_inplace(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

// ---------------------------------------------------------------------------
// Higher level ops (scalar)
// ---------------------------------------------------------------------------

pub fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let scale = 1.0f32 / (sum / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * scale * w[i];
    }
}

#[inline]
pub fn silu_scalar(x: f32) -> f32 {
    // Stable for both signs and avoids overflow for large negative inputs.
    let e = (-x.abs()).exp();
    let sig = if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) };
    x * sig
}

pub fn silu(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = silu_scalar(*v);
    }
}

pub fn silu_mul(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu_scalar(*g) * u;
    }
}

pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}
