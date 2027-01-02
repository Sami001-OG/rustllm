//! Native AVX2 low-bit integer dot kernels for x86_64: Q2_K, Q3_K, IQ4_XS
//! (Q8_K activations) and IQ4_NL (Q8_0 activations).
//!
//! All kernels compute the same exact integer sums as the scalar reference
//! (`scalar::dot_q2_k_q8_k`, `dot_q3_k_q8_k`, `dot_iq4_xs_q8_k`,
//! `dot_iq4_nl_q8_0`) and combine per-block results in the same f32 order, so
//! results match the scalar path bit-for-bit. Unsigned-byte `vpmaddubsw`
//! tricks are used where exact for every i8 activation (Q2_K, Q3_K via the
//! Q8_K per-16 bsums); IQ4_NL/IQ4_XS use the abs/sign trick and explicitly
//! correct the one overflow case (`y == -128` with a negative table value)
//! so arbitrary byte inputs stay exact, not only quantizer-produced ones.

#![cfg(target_arch = "x86_64")]

use crate::quant::{
    f16_to_f32, BlockIQ4NL, BlockIQ4XS, BlockQ2_K, BlockQ3_K, BlockQ8_0, BlockQ8_K,
    KVALUES_IQ4NL,
};
use crate::scalar;
use core::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum128_i32(v: __m128i) -> i32 {
    let s = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4e));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    _mm_cvtsi128_si32(s)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_i32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    hsum128_i32(_mm_add_epi32(lo, hi))
}

/// Exact signed-byte dot product of 32 weight bytes `w` and 32 activation
/// bytes `y`, returned as i32.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8x32(w: __m256i, y: __m256i) -> i32 {
    let ones16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
    let abs_w = _mm256_sign_epi8(w, w);
    let signed_y = _mm256_sign_epi8(y, w);
    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, signed_y), ones16);
    let mut sum = hsum256_i32(p);
    // `vpsignb(-128, negative)` wraps to -128, so those lanes are short by
    // 256*|w|. The branch is taken rarely (never for quantizer outputs,
    // which clamp to [-127, 127]).
    let y_min = _mm256_cmpeq_epi8(y, _mm256_set1_epi8(i8::MIN));
    if _mm256_movemask_epi8(y_min) != 0 {
        let w_neg = _mm256_cmpgt_epi8(zero, w);
        let corr = _mm256_and_si256(_mm256_and_si256(y_min, w_neg), abs_w);
        let sad = _mm256_sad_epu8(corr, zero);
        let mut parts = [0i64; 4];
        _mm256_storeu_si256(parts.as_mut_ptr() as *mut __m256i, sad);
        let total: i64 = parts.iter().sum();
        sum += (total as i32).wrapping_mul(256);
    }
    sum
}

/// AVX2 Q2_K x Q8_K dot (exact scalar integer semantics).
#[target_feature(enable = "avx2")]
unsafe fn dot_q2_k_q8_k_avx2(x: &[BlockQ2_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let ones16 = _mm256_set1_epi16(1);
    let m3 = _mm256_set1_epi8(0x03);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let dw = f16_to_f32(xb.d);
        let dm = f16_to_f32(xb.dmin);
        let mut sum = 0i32;
        let mut minsum = 0i32;
        for half in 0..2usize {
            let q32 = _mm256_loadu_si256(
                xb.qs.as_ptr().add(half * 32) as *const __m256i
            );
            let mut is = half * 8;
            for j in 0..4usize {
                let shifted = match j {
                    0 => q32,
                    1 => _mm256_srli_epi16(q32, 2),
                    2 => _mm256_srli_epi16(q32, 4),
                    _ => _mm256_srli_epi16(q32, 6),
                };
                let qbits = _mm256_and_si256(shifted, m3);
                let y32 = _mm256_loadu_si256(yb.qs.as_ptr().add(is * 16) as *const __m256i);
                // qbits is unsigned 0..3, y32 signed: vpmaddubsw pair sums fit.
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(qbits, y32), ones16);
                let d0 = hsum128_i32(_mm256_castsi256_si128(p));
                let d1 = hsum128_i32(_mm256_extracti128_si256(p, 1));
                let sc0 = xb.scales[is];
                let sc1 = xb.scales[is + 1];
                sum += d0 * (sc0 & 0x0f) as i32 + d1 * (sc1 & 0x0f) as i32;
                minsum += yb.bsums[is] as i32 * (sc0 >> 4) as i32
                    + yb.bsums[is + 1] as i32 * (sc1 >> 4) as i32;
                is += 2;
            }
        }
        sumf += dw * yb.d * sum as f32 - dm * yb.d * minsum as f32;
    }
    sumf
}

/// AVX2 Q3_K x Q8_K dot (exact scalar integer semantics).
#[target_feature(enable = "avx2")]
unsafe fn dot_q3_k_q8_k_avx2(x: &[BlockQ3_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let ones16 = _mm256_set1_epi16(1);
    let m3 = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();
    let four = _mm256_set1_epi8(4);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d_all = f16_to_f32(xb.d);
        let scales = scalar::scalar_q3_k_scales(xb);
        let hm = _mm256_loadu_si256(xb.hmask.as_ptr() as *const __m256i);
        let mut sum = 0i32;
        for half in 0..2usize {
            let q32 = _mm256_loadu_si256(
                xb.qs.as_ptr().add(half * 32) as *const __m256i
            );
            let mut is = half * 8;
            for j in 0..4usize {
                let bit = _mm256_set1_epi8((1u8 << (half * 4 + j)) as i8);
                let shifted = match j {
                    0 => q32,
                    1 => _mm256_srli_epi16(q32, 2),
                    2 => _mm256_srli_epi16(q32, 4),
                    _ => _mm256_srli_epi16(q32, 6),
                };
                let qbits = _mm256_and_si256(shifted, m3);
                // true weight = qv - 4 (hm bit unset) or qv (set);
                // biased u8 = true + 4 = qv + (hm bit set ? 4 : 0), in 0..7.
                let unset = _mm256_cmpeq_epi8(_mm256_and_si256(hm, bit), zero);
                let biased = _mm256_add_epi8(qbits, _mm256_andnot_si256(unset, four));
                let y32 = _mm256_loadu_si256(yb.qs.as_ptr().add(is * 16) as *const __m256i);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(biased, y32), ones16);
                let d0 = hsum128_i32(_mm256_castsi256_si128(p));
                let d1 = hsum128_i32(_mm256_extracti128_si256(p, 1));
                let b0 = yb.bsums[is] as i32;
                let b1 = yb.bsums[is + 1] as i32;
                // sum(true * y) = sum(biased * y) - 4 * sum(y) per 16-sub-block
                let t0 = d0 - 4 * b0;
                let t1 = d1 - 4 * b1;
                sum += t0 * (scales[is] as i32 - 32) + t1 * (scales[is + 1] as i32 - 32);
                is += 2;
            }
        }
        sumf += d_all * yb.d * sum as f32;
    }
    sumf
}

/// AVX2 IQ4_NL x Q8_0 dot (exact scalar integer semantics).
#[target_feature(enable = "avx2")]
unsafe fn dot_iq4_nl_q8_0_avx2(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(
        KVALUES_IQ4NL.as_ptr() as *const __m128i,
    ));
    let m4 = _mm256_set1_epi8(0x0f);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let q = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            xb.qs.as_ptr() as *const __m128i,
        ));
        let lo = _mm256_and_si256(q, m4);
        let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
        // Low lane = low nibbles (paired with y[0..16]), high lane = high
        // nibbles (paired with y[16..32]).
        let idx = _mm256_permute2x128_si256(lo, hi, 0x20);
        let w = _mm256_shuffle_epi8(table, idx);
        let yv = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
        let sum = dot_i8x32(w, yv);
        sumf += f16_to_f32(xb.d) * f16_to_f32(yb.d) * sum as f32;
    }
    sumf
}

/// AVX2 IQ4_XS x Q8_K dot (exact scalar integer semantics).
#[target_feature(enable = "avx2")]
unsafe fn dot_iq4_xs_q8_k_avx2(x: &[BlockIQ4XS], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(
        KVALUES_IQ4NL.as_ptr() as *const __m128i,
    ));
    let m4 = _mm256_set1_epi8(0x0f);
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d = f16_to_f32(xb.d);
        let mut sum = 0i32;
        for ib in 0..8usize {
            let ls = ((xb.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32
                | ((((xb.scales_h >> (2 * ib)) & 3) as i32) << 4);
            let q = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                xb.qs.as_ptr().add(ib * 16) as *const __m128i,
            ));
            let lo = _mm256_and_si256(q, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            let idx = _mm256_permute2x128_si256(lo, hi, 0x20);
            let w = _mm256_shuffle_epi8(table, idx);
            let yv = _mm256_loadu_si256(
                yb.qs.as_ptr().add(ib * 32) as *const __m256i
            );
            let dot = dot_i8x32(w, yv);
            sum += dot * (ls - 32);
        }
        sumf += d * yb.d * sum as f32;
    }
    sumf
}


#[inline]
fn have_vnni() -> bool {
    crate::x86::avx512_vnni_available() && crate::x86::avx512f_bw_available()
}

#[inline]
fn have_vnni_vl() -> bool {
    have_vnni() && is_x86_feature_detected!("avx512vl")
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn dot_q2_k_q8_k_vnni(x: &[BlockQ2_K], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let m3 = _mm512_set1_epi8(0x03);
    let zero = _mm512_setzero_si512();
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let dw = f16_to_f32(xb.d);
        let dm = f16_to_f32(xb.dmin);
        let mut sum_acc = zero;
        let mut minsum = 0i32;
        let qall = _mm512_loadu_si512(xb.qs.as_ptr() as *const __m512i);
        let ybase = yb.qs.as_ptr();
        for j in 0..4usize {
            let qshift = match j {
                0 => qall,
                1 => _mm512_srli_epi16(qall, 2),
                2 => _mm512_srli_epi16(qall, 4),
                _ => _mm512_srli_epi16(qall, 6),
            };
            let qbits = _mm512_and_si512(qshift, m3);
            let ylo = _mm256_loadu_si256(ybase.add(j * 32) as *const __m256i);
            let yhi = _mm256_loadu_si256(ybase.add(128 + j * 32) as *const __m256i);
            let y512 = _mm512_inserti64x4(_mm512_castsi256_si512(ylo), yhi, 1);
            let p = _mm512_dpbusd_epi32(zero, qbits, y512);
            let is = [j * 2, j * 2 + 1, 8 + j * 2, 8 + j * 2 + 1];
            let mut sc4 = [0i32; 4];
            for k in 0..4 {
                let sc = xb.scales[is[k]];
                sc4[k] = (sc & 0x0f) as i32;
                minsum += yb.bsums[is[k]] as i32 * (sc >> 4) as i32;
            }
            let scv = _mm512_set_epi32(
                sc4[3], sc4[3], sc4[3], sc4[3], sc4[2], sc4[2], sc4[2], sc4[2],
                sc4[1], sc4[1], sc4[1], sc4[1], sc4[0], sc4[0], sc4[0], sc4[0],
            );
            sum_acc = _mm512_add_epi32(sum_acc, _mm512_mullo_epi32(p, scv));
        }
        let sum = _mm512_reduce_add_epi32(sum_acc);
        sumf += dw * yb.d * sum as f32 - dm * yb.d * minsum as f32;
    }
    sumf
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn dot_iq4_xs_q8_k_vnni(x: &[BlockIQ4XS], y: &[BlockQ8_K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let table = _mm512_broadcast_i32x4(_mm_loadu_si128(
        KVALUES_IQ4NL.as_ptr() as *const __m128i,
    ));
    let m4 = _mm256_set1_epi8(0x0f);
    let flip = _mm512_set1_epi8(i8::MIN);
    let zero = _mm512_setzero_si512();
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let d = f16_to_f32(xb.d);
        let mut sum_acc = zero;
        let mut bias = 0i32;
        for pair in 0..4usize {
            let ib0 = pair * 2;
            let ib1 = ib0 + 1;
            let qa = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                xb.qs.as_ptr().add(ib0 * 16) as *const __m128i,
            ));
            let qb = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                xb.qs.as_ptr().add(ib1 * 16) as *const __m128i,
            ));
            let ia = _mm256_permute2x128_si256(
                _mm256_and_si256(qa, m4),
                _mm256_and_si256(_mm256_srli_epi16(qa, 4), m4),
                0x20,
            );
            let ib = _mm256_permute2x128_si256(
                _mm256_and_si256(qb, m4),
                _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4),
                0x20,
            );
            let idx = _mm512_inserti64x4(_mm512_castsi256_si512(ia), ib, 1);
            let w = _mm512_shuffle_epi8(table, idx);
            let wb = _mm512_xor_si512(w, flip);
            let y512 = _mm512_loadu_si512(yb.qs.as_ptr().add(ib0 * 32) as *const __m512i);
            let p = _mm512_dpbusd_epi32(zero, wb, y512);
            let ls0 = ((xb.scales_l[ib0 / 2] >> (4 * (ib0 % 2))) & 0x0f) as i32
                | ((((xb.scales_h >> (2 * ib0)) & 3) as i32) << 4);
            let ls1 = ((xb.scales_l[ib1 / 2] >> (4 * (ib1 % 2))) & 0x0f) as i32
                | ((((xb.scales_h >> (2 * ib1)) & 3) as i32) << 4);
            let a0 = ls0 - 32;
            let a1 = ls1 - 32;
            let b0 = yb.bsums[ib0 * 2] as i32 + yb.bsums[ib0 * 2 + 1] as i32;
            let b1 = yb.bsums[ib1 * 2] as i32 + yb.bsums[ib1 * 2 + 1] as i32;
            bias -= 128 * (b0 * a0 + b1 * a1);
            let sv = _mm512_set_epi32(
                a1, a1, a1, a1, a1, a1, a1, a1, a0, a0, a0, a0, a0, a0, a0, a0,
            );
            sum_acc = _mm512_add_epi32(sum_acc, _mm512_mullo_epi32(p, sv));
        }
        let sum = _mm512_reduce_add_epi32(sum_acc) + bias;
        sumf += d * yb.d * sum as f32;
    }
    sumf
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni,avx512vl")]
unsafe fn dot_iq4_nl_q8_0_vnni(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(
        KVALUES_IQ4NL.as_ptr() as *const __m128i,
    ));
    let m4 = _mm256_set1_epi8(0x0f);
    let flip = _mm256_set1_epi8(i8::MIN);
    let ones = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let mut sumf = 0.0f32;
    for (xb, yb) in x.iter().zip(y.iter()) {
        let q = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            xb.qs.as_ptr() as *const __m128i,
        ));
        let lo = _mm256_and_si256(q, m4);
        let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
        let idx = _mm256_permute2x128_si256(lo, hi, 0x20);
        let w = _mm256_shuffle_epi8(table, idx);
        let wb = _mm256_xor_si256(w, flip);
        let yv = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
        let biased = hsum256_i32(_mm256_dpbusd_epi32(zero, wb, yv));
        let sum_y = hsum256_i32(_mm256_dpbusd_epi32(zero, ones, yv));
        let dot = biased - 128 * sum_y;
        sumf += f16_to_f32(xb.d) * f16_to_f32(yb.d) * dot as f32;
    }
    sumf
}

/// Native AVX2 / AVX-512 VNNI Q2_K x Q8_K dot (exact scalar semantics).
pub unsafe fn dot_q2_k_q8_k(x: &[BlockQ2_K], y: &[BlockQ8_K]) -> f32 {
    if have_vnni() {
        dot_q2_k_q8_k_vnni(x, y)
    } else {
        dot_q2_k_q8_k_avx2(x, y)
    }
}

/// Native AVX2 Q3_K x Q8_K dot (exact scalar semantics; AVX2 maddubs
/// handles the biased 0..7 weights faster than the VNNI layout here).
pub unsafe fn dot_q3_k_q8_k(x: &[BlockQ3_K], y: &[BlockQ8_K]) -> f32 {
    dot_q3_k_q8_k_avx2(x, y)
}

/// Native AVX2 / AVX-512 VNNI IQ4_NL x Q8_0 dot (exact scalar semantics).
pub unsafe fn dot_iq4_nl_q8_0(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    if have_vnni_vl() {
        dot_iq4_nl_q8_0_vnni(x, y)
    } else {
        dot_iq4_nl_q8_0_avx2(x, y)
    }
}

/// Native AVX2 / AVX-512 VNNI IQ4_XS x Q8_K dot (exact scalar semantics).
pub unsafe fn dot_iq4_xs_q8_k(x: &[BlockIQ4XS], y: &[BlockQ8_K]) -> f32 {
    if have_vnni() {
        dot_iq4_xs_q8_k_vnni(x, y)
    } else {
        dot_iq4_xs_q8_k_avx2(x, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{QK_IQ4_NL, QK_K};

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        crate::f32_to_f16(v)
    }

    #[test]
    fn avx2_paths_match_scalar_exactly_for_all_formats() {
        let mut state = 0x5eed_0bad_cafe_f00du64;
        for blocks in [1usize, 3] {
            // Q2_K
            let mut b2 = vec![0u8; blocks * core::mem::size_of::<BlockQ2_K>()];
            for x in b2.iter_mut() {
                *x = (lcg(&mut state) & 0xff) as u8;
            }
            for i in 0..blocks {
                let off = i * core::mem::size_of::<BlockQ2_K>();
                b2[off + 80..off + 82].copy_from_slice(&f32_to_f16_bits(0.01).to_le_bytes());
                b2[off + 82..off + 84].copy_from_slice(&f32_to_f16_bits(0.02).to_le_bytes());
            }
            let x2: &[BlockQ2_K] = bytemuck::cast_slice(&b2);
            let xf: Vec<f32> = (0..blocks * QK_K).map(|i| (i as f32 * 0.13).sin()).collect();
            let mut yk = vec![BlockQ8_K::default(); blocks];
            scalar::quantize_row_q8_k(&xf, &mut yk);
            assert_eq!(
                unsafe { dot_q2_k_q8_k_avx2(x2, &yk) }.to_bits(),
                scalar::dot_q2_k_q8_k(x2, &yk).to_bits()
            );
            // Q3_K
            let mut b3 = vec![0u8; blocks * core::mem::size_of::<BlockQ3_K>()];
            for x in b3.iter_mut() {
                *x = (lcg(&mut state) & 0xff) as u8;
            }
            for i in 0..blocks {
                let off = i * core::mem::size_of::<BlockQ3_K>();
                b3[off + 108..off + 110].copy_from_slice(&f32_to_f16_bits(0.02).to_le_bytes());
            }
            let x3: &[BlockQ3_K] = bytemuck::cast_slice(&b3);
            assert_eq!(
                unsafe { dot_q3_k_q8_k_avx2(x3, &yk) }.to_bits(),
                scalar::dot_q3_k_q8_k(x3, &yk).to_bits()
            );
            // IQ4_XS
            let mut bx = vec![0u8; blocks * core::mem::size_of::<BlockIQ4XS>()];
            for x in bx.iter_mut() {
                *x = (lcg(&mut state) & 0xff) as u8;
            }
            for i in 0..blocks {
                let off = i * core::mem::size_of::<BlockIQ4XS>();
                bx[off..off + 2].copy_from_slice(&f32_to_f16_bits(0.01).to_le_bytes());
            }
            let xx: &[BlockIQ4XS] = bytemuck::cast_slice(&bx);
            assert_eq!(
                unsafe { dot_iq4_xs_q8_k_avx2(xx, &yk) }.to_bits(),
                scalar::dot_iq4_xs_q8_k(xx, &yk).to_bits()
            );
            // IQ4_NL with random bytes (including -128)
            let mut bn = vec![0u8; blocks * core::mem::size_of::<BlockIQ4NL>()];
            for x in bn.iter_mut() {
                *x = (lcg(&mut state) & 0xff) as u8;
            }
            for i in 0..blocks {
                let off = i * core::mem::size_of::<BlockIQ4NL>();
                bn[off..off + 2].copy_from_slice(&f32_to_f16_bits(0.01).to_le_bytes());
            }
            let xn: &[BlockIQ4NL] = bytemuck::cast_slice(&bn);
            let mut y0 = vec![BlockQ8_0::default(); blocks];
            for y in y0.iter_mut() {
                for v in y.qs.iter_mut() {
                    *v = (lcg(&mut state) & 0xff) as i8;
                }
            }
            assert_eq!(
                unsafe { dot_iq4_nl_q8_0_avx2(xn, &y0) }.to_bits(),
                scalar::dot_iq4_nl_q8_0(xn, &y0).to_bits()
            );
        }
    }

    #[test]
    fn q2_k_matches_scalar_exactly() {
        let mut state = 0x1234_5678_9abc_def0u64;
        for blocks in [1usize, 2, 5] {
            let mut bytes = vec![0u8; blocks * core::mem::size_of::<BlockQ2_K>()];
            for b in bytes.iter_mut() {
                *b = (lcg(&mut state) & 0xff) as u8;
            }
            for i in 0..blocks {
                let off = i * core::mem::size_of::<BlockQ2_K>();
                let d = f32_to_f16_bits(0.004 + 0.001 * i as f32);
                let dm = f32_to_f16_bits(0.003 + 0.0005 * i as f32);
                bytes[off + 80..off + 82].copy_from_slice(&dm.to_le_bytes());
                bytes[off + 82..off + 84].copy_from_slice(&d.to_le_bytes());
            }
            let xb: &[BlockQ2_K] = bytemuck::cast_slice(&bytes);
            let x: Vec<f32> = (0..blocks * QK_K)
                .map(|i| ((i as f32 * 0.37).sin()) * 1.5)
                .collect();
            let mut yb = vec![BlockQ8_K::default(); blocks];
            scalar::quantize_row_q8_k(&x, &mut yb);
            let want = scalar::dot_q2_k_q8_k(xb, &yb);
            let got = unsafe { dot_q2_k_q8_k(xb, &yb) };
            assert_eq!(got.to_bits(), want.to_bits(), "Q2_K blocks={blocks}");
        }
    }

    #[test]
    fn q3_k_matches_scalar_exactly() {
        let mut state = 0x0fed_cba9_8765_4321u64;
        for blocks in [1usize, 2, 5] {
            let mut bytes = vec![0u8; blocks * core::mem::size_of::<BlockQ3_K>()];
            for b in bytes.iter_mut() {
                *b = (lcg(&mut state) & 0xff) as u8;
            }
            for i in 0..blocks {
                let off = i * core::mem::size_of::<BlockQ3_K>();
                let d = f32_to_f16_bits(0.004 + 0.001 * i as f32);
                bytes[off + 108..off + 110].copy_from_slice(&d.to_le_bytes());
            }
            let xb: &[BlockQ3_K] = bytemuck::cast_slice(&bytes);
            let x: Vec<f32> = (0..blocks * QK_K)
                .map(|i| ((i as f32 * 0.23).cos()) * 2.0)
                .collect();
            let mut yb = vec![BlockQ8_K::default(); blocks];
            scalar::quantize_row_q8_k(&x, &mut yb);
            let want = scalar::dot_q3_k_q8_k(xb, &yb);
            let got = unsafe { dot_q3_k_q8_k(xb, &yb) };
            assert_eq!(got.to_bits(), want.to_bits(), "Q3_K blocks={blocks}");
        }
    }

    #[test]
    fn iq4_nl_matches_scalar_exactly_including_min_int8_edges() {
        let mut state = 0x77aa_55cc_33ee_1199u64;
        for blocks in [1usize, 3, 7] {
            let mut bytes = vec![0u8; blocks * core::mem::size_of::<BlockIQ4NL>()];
            for b in bytes.iter_mut() {
                *b = (lcg(&mut state) & 0xff) as u8;
            }
            for i in 0..blocks {
                let off = i * core::mem::size_of::<BlockIQ4NL>();
                let d = f32_to_f16_bits(0.01 + 0.002 * i as f32);
                bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
            }
            let xb: &[BlockIQ4NL] = bytemuck::cast_slice(&bytes);
            // Quantizer-produced activations clamp to [-127, 127].
            let x: Vec<f32> = (0..blocks * QK_IQ4_NL)
                .map(|i| ((i as f32 * 0.41).sin()) * 0.9)
                .collect();
            let mut yb = vec![BlockQ8_0::default(); blocks];
            scalar::quantize_row_q8_0(&x, &mut yb);
            let want = scalar::dot_iq4_nl_q8_0(xb, &yb);
            let got = unsafe { dot_iq4_nl_q8_0(xb, &yb) };
            assert_eq!(got.to_bits(), want.to_bits(), "IQ4_NL blocks={blocks}");

            // Arbitrary activation bytes including -128 must also match.
            for y in yb.iter_mut() {
                for v in y.qs.iter_mut() {
                    *v = (lcg(&mut state) & 0xff) as i8;
                }
            }
            let want = scalar::dot_iq4_nl_q8_0(xb, &yb);
            let got = unsafe { dot_iq4_nl_q8_0(xb, &yb) };
            assert_eq!(got.to_bits(), want.to_bits(), "IQ4_NL raw-y blocks={blocks}");
        }
    }

    #[test]
    fn iq4_xs_matches_scalar_exactly_including_min_int8_edges() {
        let mut state = 0xdead_beef_0bad_f00du64;
        for blocks in [1usize, 2, 4] {
            let mut bytes = vec![0u8; blocks * core::mem::size_of::<BlockIQ4XS>()];
            for b in bytes.iter_mut() {
                *b = (lcg(&mut state) & 0xff) as u8;
            }
            for i in 0..blocks {
                let off = i * core::mem::size_of::<BlockIQ4XS>();
                let d = f32_to_f16_bits(0.005 + 0.001 * i as f32);
                bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
            }
            let xb: &[BlockIQ4XS] = bytemuck::cast_slice(&bytes);
            let x: Vec<f32> = (0..blocks * QK_K)
                .map(|i| ((i as f32 * 0.19).sin()) * 1.1)
                .collect();
            let mut yb = vec![BlockQ8_K::default(); blocks];
            scalar::quantize_row_q8_k(&x, &mut yb);
            let want = scalar::dot_iq4_xs_q8_k(xb, &yb);
            let got = unsafe { dot_iq4_xs_q8_k(xb, &yb) };
            assert_eq!(got.to_bits(), want.to_bits(), "IQ4_XS blocks={blocks}");

            for y in yb.iter_mut() {
                for v in y.qs.iter_mut() {
                    *v = (lcg(&mut state) & 0xff) as i8;
                }
                // Recompute bsums to match the overwritten qs.
                for s in 0..QK_K / 16 {
                    let mut sum = 0i32;
                    for j in 0..16 {
                        sum += y.qs[s * 16 + j] as i32;
                    }
                    y.bsums[s] = sum as i16;
                }
            }
            let want = scalar::dot_iq4_xs_q8_k(xb, &yb);
            let got = unsafe { dot_iq4_xs_q8_k(xb, &yb) };
            assert_eq!(got.to_bits(), want.to_bits(), "IQ4_XS raw-y blocks={blocks}");
        }
    }
}
