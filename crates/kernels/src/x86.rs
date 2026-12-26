//! x86_64 SIMD kernels for cache-optimal packed weights.
//!
//! Implements the same 4-row interleaved Q4_K layout as the ARM64 NEON
//! kernels: AVX2 (`vpmaddubsw`/`vpmaddwd`) and AVX-512 VNNI (`vpdpbusd`, two
//! output rows per 512-bit vector). Runtime dispatch chooses AVX-512 VNNI when
//! available, then AVX2, then the portable scalar kernel.

#![cfg(target_arch = "x86_64")]

use crate::packed::{PackedQ4KBlock4, Q4K_PACK_GROUP};
use crate::quant::*;
use core::arch::x86_64::*;

#[inline]
pub fn avx2_available() -> bool {
    is_x86_feature_detected!("avx2")
}

#[inline]
pub fn avx512_vnni_available() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni")
}

/// AVX2 four-row packed Q4_K x Q8_K GEMV.
#[target_feature(enable = "avx2")]
pub unsafe fn gemv_q4k_packed4_avx2(
    blocks: &[PackedQ4KBlock4],
    nb: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) {
    debug_assert!(nb > 0 && y.len() >= nb);
    let count = out.len();
    let groups = count.div_ceil(Q4K_PACK_GROUP);
    debug_assert!(blocks.len() >= groups * nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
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
            let meta_ptr = blk.meta.as_ptr();
            let qs_base = blk.qs.as_ptr();
            let mut acc = [_mm256_setzero_si256(); Q4K_PACK_GROUP];
            for c in 0..4 {
                let ylo = _mm256_loadu_si256(q8p.add(c * 64) as *const __m256i);
                let yhi = _mm256_loadu_si256(q8p.add(c * 64 + 32) as *const __m256i);
                for r in 0..Q4K_PACK_GROUP {
                    let q = _mm256_loadu_si256(
                        qs_base.add((c * Q4K_PACK_GROUP + r) * 32) as *const __m256i
                    );
                    let lo = _mm256_and_si256(q, m4);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                    let plo =
                        _mm256_madd_epi16(_mm256_maddubs_epi16(lo, ylo), ones);
                    let phi =
                        _mm256_madd_epi16(_mm256_maddubs_epi16(hi, yhi), ones);
                    let meta = &*meta_ptr.add(r);
                    let sc0 = *meta.scales.as_ptr().add(2 * c) as i32;
                    let sc1 = *meta.scales.as_ptr().add(2 * c + 1) as i32;
                    acc[r] = _mm256_add_epi32(
                        acc[r],
                        _mm256_mullo_epi32(plo, _mm256_set1_epi32(sc0)),
                    );
                    acc[r] = _mm256_add_epi32(
                        acc[r],
                        _mm256_mullo_epi32(phi, _mm256_set1_epi32(sc1)),
                    );
                }
            }
            for r in 0..valid {
                let meta = &*meta_ptr.add(r);
                let mut lanes = [0i32; 8];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc[r]);
                let sumi: i32 = lanes.iter().sum();
                let mins = meta.mins.as_ptr();
                let mut minsum = 0i32;
                for s in 0..8 {
                    minsum += (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32)
                        * *mins.add(s) as i32;
                }
                let dw = f16_to_f32(meta.d);
                let dminw = f16_to_f32(meta.dmin);
                facc[r] += dw * dx * sumi as f32 - dminw * dx * minsum as f32;
            }
        }
        for r in 0..valid {
            out[g * Q4K_PACK_GROUP + r] = facc[r];
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn scale_pair_512(lo: i32, hi: i32) -> __m512i {
    _mm512_set_epi32(hi, hi, hi, hi, hi, hi, hi, hi, lo, lo, lo, lo, lo, lo, lo, lo)
}

/// AVX-512 VNNI four-row packed Q4_K x Q8_K GEMV: two output rows are handled
/// per 512-bit data vector (`vpdpbusd` accumulates 64 byte products into 16
/// i32 lanes; lanes 0..8 are row A, lanes 8..16 row B).
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q4k_packed4_avx512_vnni(
    blocks: &[PackedQ4KBlock4],
    nb: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) {
    debug_assert!(nb > 0 && y.len() >= nb);
    let count = out.len();
    let groups = count.div_ceil(Q4K_PACK_GROUP);
    debug_assert!(blocks.len() >= groups * nb);
    let m4 = _mm512_set1_epi8(0x0f);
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
            let meta_ptr = blk.meta.as_ptr();
            let qs_base = blk.qs.as_ptr();
            let mut acc01 = _mm512_setzero_si512();
            let mut acc23 = _mm512_setzero_si512();
            for c in 0..4 {
                let ylo = _mm512_broadcast_i64x4(_mm256_loadu_si256(
                    q8p.add(c * 64) as *const __m256i,
                ));
                let yhi = _mm512_broadcast_i64x4(_mm256_loadu_si256(
                    q8p.add(c * 64 + 32) as *const __m256i,
                ));
                for pair in 0..2 {
                    let r0 = pair * 2;
                    let r1 = r0 + 1;
                    let q = _mm512_loadu_si512(
                        qs_base.add((c * Q4K_PACK_GROUP + r0) * 32) as *const __m512i
                    );
                    let lo = _mm512_and_si512(q, m4);
                    let hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), m4);
                    let plo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, ylo);
                    let phi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), hi, yhi);
                    let m0 = &*meta_ptr.add(r0);
                    let m1 = &*meta_ptr.add(r1);
                    let s0lo = *m0.scales.as_ptr().add(2 * c) as i32;
                    let s0hi = *m0.scales.as_ptr().add(2 * c + 1) as i32;
                    let s1lo = *m1.scales.as_ptr().add(2 * c) as i32;
                    let s1hi = *m1.scales.as_ptr().add(2 * c + 1) as i32;
                    let sv_lo = scale_pair_512(s0lo, s1lo);
                    let sv_hi = scale_pair_512(s0hi, s1hi);
                    if pair == 0 {
                        acc01 = _mm512_add_epi32(
                            acc01,
                            _mm512_add_epi32(
                                _mm512_mullo_epi32(plo, sv_lo),
                                _mm512_mullo_epi32(phi, sv_hi),
                            ),
                        );
                    } else {
                        acc23 = _mm512_add_epi32(
                            acc23,
                            _mm512_add_epi32(
                                _mm512_mullo_epi32(plo, sv_lo),
                                _mm512_mullo_epi32(phi, sv_hi),
                            ),
                        );
                    }
                }
            }
            let mut lanes01 = [0i32; 16];
            let mut lanes23 = [0i32; 16];
            _mm512_storeu_si512(lanes01.as_mut_ptr() as *mut __m512i, acc01);
            _mm512_storeu_si512(lanes23.as_mut_ptr() as *mut __m512i, acc23);
            let sums = [
                lanes01[..8].iter().sum::<i32>(),
                lanes01[8..].iter().sum::<i32>(),
                lanes23[..8].iter().sum::<i32>(),
                lanes23[8..].iter().sum::<i32>(),
            ];
            for r in 0..valid {
                let meta = &*meta_ptr.add(r);
                let mins = meta.mins.as_ptr();
                let mut minsum = 0i32;
                for s in 0..8 {
                    minsum += (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32)
                        * *mins.add(s) as i32;
                }
                let dw = f16_to_f32(meta.d);
                let dminw = f16_to_f32(meta.dmin);
                facc[r] += dw * dx * sums[r] as f32 - dminw * dx * minsum as f32;
            }
        }
        for r in 0..valid {
            out[g * Q4K_PACK_GROUP + r] = facc[r];
        }
    }
}
