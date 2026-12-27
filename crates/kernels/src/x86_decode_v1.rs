#![allow(dead_code)]
//! Raw (zero-copy, unpacked) Q4_K / Q6_K x Q8_K one-token GEMV kernels for
//! AVX-512F + AVX-512BW + AVX-512VNNI (plus AVX2/FMA, no DQ/VL required).
//!
//! The integer arithmetic is exact and matches `scalar::dot_q4_k_q8_k` /
//! `scalar::dot_q6_k_q8_k`; floating-point accumulation is kept in scalar
//! block order so results track the scalar reference closely.

#![cfg(target_arch = "x86_64")]

use crate::quant::{f16_to_f32, BlockQ4_K, BlockQ6_K, BlockQ8_K};
use core::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn hsum512_epi32(v: __m512i) -> i32 {
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64(v, 1);
    let s = _mm256_add_epi32(lo, hi);
    let slo = _mm256_castsi256_si128(s);
    let shi = _mm256_extracti128_si256(s, 1);
    let s = _mm_add_epi32(slo, shi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    _mm_cvtsi128_si32(s)
}

/// Raw Q4_K x Q8_K GEMV: `out[r] = dot(x[r*nb..(r+1)*nb], y)`.
///
/// Four 64-element `vpdpbusd` groups cover one 256-weight super-block; each
/// group combines the low/high nibbles aligned with 64 contiguous activation
/// bytes. Scales and mins are unpacked with packed-bit SIMD/shift ops, and the
/// affine min term uses the Q8_K activation `bsums`.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q4(x: &[BlockQ4_K], y: &[BlockQ8_K], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    if nrows == 0 {
        return;
    }
    debug_assert!(nb > 0 && y.len() >= nb && x.len() >= nrows * nb);

    let m4_256 = _mm256_set1_epi8(0x0f);
    // p lanes 0..7 -> scale[2c], lanes 8..15 -> scale[2c+1].
    let idx0 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let two = _mm512_set1_epi32(2);
    let idx1 = _mm512_add_epi32(idx0, two);
    let idx2 = _mm512_add_epi32(idx1, two);
    let idx3 = _mm512_add_epi32(idx2, two);
    let mn_idx = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    let zero = _mm512_setzero_si512();

    let xp = x.as_ptr();
    let yp = y.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut sumf = 0.0f32;
        for b in 0..nb {
            let xb = &*xrow.add(b);
            let yb = &*yp.add(b);
            let yd = yb.d;

            // SIMD scale/min unpack (8 scales + 8 mins, in order) using
            // packed 6-bit fields from scales[0..12].
            let sp = xb.scales.as_ptr();
            let q03 = (sp as *const u32).read_unaligned();
            let q47 = (sp.add(4) as *const u32).read_unaligned();
            let q8b = (sp.add(8) as *const u32).read_unaligned();
            let sc03 = q03 & 0x3f3f_3f3f;
            let sc47 = (q8b & 0x0f0f_0f0f) | ((q03 >> 2) & 0x3030_3030);
            let mn03 = q47 & 0x3f3f_3f3f;
            let mn47 = ((q8b >> 4) & 0x0f0f_0f0f) | ((q47 >> 2) & 0x3030_3030);
            let sc_pack = sc03 as u64 | ((sc47 as u64) << 32);
            let mn_pack = mn03 as u64 | ((mn47 as u64) << 32);
            let sc16 = _mm512_cvtepu8_epi32(_mm_cvtsi64_si128(sc_pack as i64));
            let mn16 = _mm512_cvtepu8_epi32(_mm_cvtsi64_si128(mn_pack as i64));

            let qbase = xb.qs.as_ptr();
            let ybase = yb.qs.as_ptr();

            let q32 = _mm256_loadu_si256(qbase as *const __m256i);
            let lo = _mm256_and_si256(q32, m4_256);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4_256);
            let q64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let y64 = _mm512_loadu_si512(ybase as *const __m512i);
            let p0 = _mm512_dpbusd_epi32(zero, q64, y64);
            let s0 = _mm512_mullo_epi32(p0, _mm512_permutexvar_epi32(idx0, sc16));

            let q32 = _mm256_loadu_si256(qbase.add(32) as *const __m256i);
            let lo = _mm256_and_si256(q32, m4_256);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4_256);
            let q64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let y64 = _mm512_loadu_si512(ybase.add(64) as *const __m512i);
            let p1 = _mm512_dpbusd_epi32(zero, q64, y64);
            let s1 = _mm512_mullo_epi32(p1, _mm512_permutexvar_epi32(idx1, sc16));

            let q32 = _mm256_loadu_si256(qbase.add(64) as *const __m256i);
            let lo = _mm256_and_si256(q32, m4_256);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4_256);
            let q64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let y64 = _mm512_loadu_si512(ybase.add(128) as *const __m512i);
            let p2 = _mm512_dpbusd_epi32(zero, q64, y64);
            let s2 = _mm512_mullo_epi32(p2, _mm512_permutexvar_epi32(idx2, sc16));

            let q32 = _mm256_loadu_si256(qbase.add(96) as *const __m256i);
            let lo = _mm256_and_si256(q32, m4_256);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4_256);
            let q64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let y64 = _mm512_loadu_si512(ybase.add(192) as *const __m512i);
            let p3 = _mm512_dpbusd_epi32(zero, q64, y64);
            let s3 = _mm512_mullo_epi32(p3, _mm512_permutexvar_epi32(idx3, sc16));

            let acc = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
            let sumi = hsum512_epi32(acc);

            // One reduction for all 8 affine min terms via activation bsums.
            let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
            let bs32 = _mm512_cvtepi16_epi32(bs);
            let mn_rep = _mm512_permutexvar_epi32(mn_idx, mn16);
            let minsum = hsum512_epi32(_mm512_mullo_epi32(bs32, mn_rep));

            let d = f16_to_f32(xb.d) * yd;
            let dmin = f16_to_f32(xb.dmin) * yd;
            sumf += d * sumi as f32 - dmin * minsum as f32;
        }
        out[row] = sumf;
    }
}

/// Raw Q6_K x Q8_K GEMV: `out[r] = dot(x[r*nb..(r+1)*nb], y)`.
///
/// Q6_K codes are kept unsigned in 0..=63 and consumed by `vpdpbusd`; the
/// -32 centering is folded into the activation `bsums` term per 16-element
/// sub-block. Two 64-byte decoded groups per half cover a super-block, with
/// scales broadcast across each sub-block's four accumulator lanes.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q6(x: &[BlockQ6_K], y: &[BlockQ8_K], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    if nrows == 0 {
        return;
    }
    debug_assert!(nb > 0 && y.len() >= nb && x.len() >= nrows * nb);

    let m4 = _mm512_set1_epi8(0x0f);
    let three = _mm512_set1_epi8(0x03);
    // Four accumulator lanes per 16-element sub-block.
    let sidx0 = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    let four = _mm512_set1_epi32(4);
    let sidx1 = _mm512_add_epi32(sidx0, four);
    let sidx2 = _mm512_add_epi32(sidx1, four);
    let sidx3 = _mm512_add_epi32(sidx2, four);
    let zero = _mm512_setzero_si512();

    let xp = x.as_ptr();
    let yp = y.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut sumf = 0.0f32;
        for b in 0..nb {
            let xb = &*xrow.add(b);
            let yb = &*yp.add(b);
            let yd = yb.d;

            let scale16 =
                _mm512_cvtepi8_epi32(_mm_loadu_si128(xb.scales.as_ptr() as *const __m128i));
            let qlp = xb.ql.as_ptr();
            let qhp = xb.qh.as_ptr();
            let yp = yb.qs.as_ptr();

            // Half 0: columns 0..127.
            let ql0 = _mm512_loadu_si512(qlp as *const __m512i);
            let qhrep0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(qhp as *const __m256i));
            let qlo0 = _mm512_and_si512(ql0, m4);
            let qhi0 = _mm512_and_si512(_mm512_srli_epi16(ql0, 4), m4);
            let hlo0 = _mm512_slli_epi16(
                _mm512_and_si512(
                    _mm512_mask_blend_epi64(0xf0, qhrep0, _mm512_srli_epi16(qhrep0, 2)),
                    three,
                ),
                4,
            );
            let hhi0 = _mm512_slli_epi16(
                _mm512_and_si512(
                    _mm512_mask_blend_epi64(
                        0xf0,
                        _mm512_srli_epi16(qhrep0, 4),
                        _mm512_srli_epi16(qhrep0, 6),
                    ),
                    three,
                ),
                4,
            );
            let qv00 = _mm512_or_si512(qlo0, hlo0);
            let qv01 = _mm512_or_si512(qhi0, hhi0);
            let yv00 = _mm512_loadu_si512(yp as *const __m512i);
            let yv01 = _mm512_loadu_si512(yp.add(64) as *const __m512i);
            let p00 = _mm512_dpbusd_epi32(zero, qv00, yv00);
            let p01 = _mm512_dpbusd_epi32(zero, qv01, yv01);
            let s00 = _mm512_mullo_epi32(p00, _mm512_permutexvar_epi32(sidx0, scale16));
            let s01 = _mm512_mullo_epi32(p01, _mm512_permutexvar_epi32(sidx1, scale16));

            // Half 1: columns 128..255.
            let ql1 = _mm512_loadu_si512(qlp.add(64) as *const __m512i);
            let qhrep1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(qhp.add(32) as *const __m256i));
            let qlo1 = _mm512_and_si512(ql1, m4);
            let qhi1 = _mm512_and_si512(_mm512_srli_epi16(ql1, 4), m4);
            let hlo1 = _mm512_slli_epi16(
                _mm512_and_si512(
                    _mm512_mask_blend_epi64(0xf0, qhrep1, _mm512_srli_epi16(qhrep1, 2)),
                    three,
                ),
                4,
            );
            let hhi1 = _mm512_slli_epi16(
                _mm512_and_si512(
                    _mm512_mask_blend_epi64(
                        0xf0,
                        _mm512_srli_epi16(qhrep1, 4),
                        _mm512_srli_epi16(qhrep1, 6),
                    ),
                    three,
                ),
                4,
            );
            let qv10 = _mm512_or_si512(qlo1, hlo1);
            let qv11 = _mm512_or_si512(qhi1, hhi1);
            let yv10 = _mm512_loadu_si512(yp.add(128) as *const __m512i);
            let yv11 = _mm512_loadu_si512(yp.add(192) as *const __m512i);
            let p10 = _mm512_dpbusd_epi32(zero, qv10, yv10);
            let p11 = _mm512_dpbusd_epi32(zero, qv11, yv11);
            let s10 = _mm512_mullo_epi32(p10, _mm512_permutexvar_epi32(sidx2, scale16));
            let s11 = _mm512_mullo_epi32(p11, _mm512_permutexvar_epi32(sidx3, scale16));

            let mut acc = _mm512_add_epi32(_mm512_add_epi32(s00, s01), _mm512_add_epi32(s10, s11));

            // Fold the -32 bias into one vector lane per sub-block, then one
            // horizontal reduction for the whole super-block.
            let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
            let bs32 = _mm512_cvtepi16_epi32(bs);
            let bias = _mm512_slli_epi32(_mm512_mullo_epi32(scale16, bs32), 5);
            acc = _mm512_sub_epi32(acc, bias);
            let sumi = hsum512_epi32(acc);

            let d = f16_to_f32(xb.d) * yd;
            sumf += d * sumi as f32;
        }
        out[row] = sumf;
    }
}
