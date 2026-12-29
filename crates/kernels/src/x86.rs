//! x86_64 SIMD kernels for cache-optimal packed weights.
//!
//! Implements the same 4-row interleaved Q4_K layout as the ARM64 NEON
//! kernels: AVX2 (`vpmaddubsw`/`vpmaddwd`) and AVX-512 VNNI (`vpdpbusd`, two
//! output rows per 512-bit vector). Runtime dispatch chooses AVX-512 VNNI when
//! available, then AVX2, then the portable scalar kernel.

#![cfg(target_arch = "x86_64")]

use crate::packed::{
    PackedQ4KBlock4, PackedTQ1_0Block4, PackedTQ2_0Block4, Q4K_PACK_GROUP,
};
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

/// AMD Zen 4 / Zen 5 cores execute 512-bit integer VNNI as two 256-bit
/// halves; the compact Q6_K decode kernel is substantially faster with
/// native 256-bit `vpdpbusd` on those parts.
pub fn prefer_vnni256_q6() -> bool {
    if !(avx512_vnni_available()
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx2"))
    {
        return false;
    }
    let leaf0 = core::arch::x86_64::__cpuid(0);
    let amd = leaf0.ebx == 0x6874_7541
        && leaf0.edx == 0x6974_6e65
        && leaf0.ecx == 0x444d_4163;
    if !amd {
        return false;
    }
    let leaf1 = core::arch::x86_64::__cpuid(1);
    let base_family = (leaf1.eax >> 8) & 0xf;
    let ext_family = (leaf1.eax >> 20) & 0xff;
    let family = if base_family == 0xf { base_family + ext_family } else { base_family };
    family >= 0x19
}

/// Quantize the shared activation row before launching parallel matrix tasks.
/// AVX-512's nearest rounding is ties-to-even, whereas GGML Q8_K needs ties
/// away from zero. Compare the fractional part instead of adding 0.5 (which
/// would round some values just below a half up to the next integer).
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn quantize_k(x: &[f32], dst: &mut [BlockQ8_K]) {
    let abs = _mm512_set1_epi32(i32::MAX);
    for (src, block) in x.as_chunks::<256>().0.iter().zip(dst) {
        let p = src.as_ptr();
        let mut max = _mm512_setzero_ps();
        let mut invalid = 0;
        for j in 0..16 {
            let v = _mm512_loadu_ps(p.add(j * 16));
            let mag = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs));
            invalid |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
            max = _mm512_max_ps(max, mag);
        }
        let magnitude = _mm512_reduce_max_ps(max);
        if invalid != 0 || !magnitude.is_finite() || magnitude < f32::MIN_POSITIVE * 128.0 {
            crate::scalar::quantize_row_q8_k(src, core::slice::from_mut(block));
            continue;
        }
        // The first maximum decides the sign even when later extrema tie.
        let mut peak = magnitude;
        for j in 0..16 {
            let v = _mm512_loadu_ps(p.add(j * 16));
            let mag = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs));
            let mask = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(mag, _mm512_set1_ps(magnitude));
            if mask != 0 {
                peak = src[j * 16 + mask.trailing_zeros() as usize];
                break;
            }
        }
        let scale = -127.0 / peak;
        block.d = 1.0 / scale;
        for j in 0..16 {
            let v = _mm512_mul_ps(_mm512_loadu_ps(p.add(j * 16)), _mm512_set1_ps(scale));
            let trunc = _mm512_cvttps_epi32(v);
            let rem = _mm512_sub_ps(v, _mm512_cvtepi32_ps(trunc));
            let inc = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(rem, _mm512_set1_ps(0.5));
            let dec = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(rem, _mm512_set1_ps(-0.5));
            let q = _mm512_mask_add_epi32(trunc, inc, trunc, _mm512_set1_epi32(1));
            let q = _mm512_mask_sub_epi32(q, dec, q, _mm512_set1_epi32(1));
            let bytes = _mm512_cvtepi32_epi8(q);
            _mm_storeu_si128(block.qs.as_mut_ptr().add(j * 16).cast(), bytes);
            block.bsums[j] = _mm512_reduce_add_epi32(q) as i16;
        }
    }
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

// ---------------------------------------------------------------------------
// Native 1.58-bit ternary (TQ1_0 / TQ2_0) x86_64 AVX2 / AVX-512 kernels
// ---------------------------------------------------------------------------

const TQ_POW3_X86: [u8; 5] = [1, 3, 9, 27, 81];
const TQ_QH_POW3_X86: [u8; 16] = [1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27];

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum512_ps(v: __m512) -> f32 {
    let mut lanes = [0.0f32; 16];
    _mm512_storeu_ps(lanes.as_mut_ptr(), v);
    lanes.iter().sum()
}

/// Signed trit dot (int32x8 lanes, each summing 4 products) for 32 values.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_trits32_avx2(trits_signed: __m256i, y: __m256i, ones16: __m256i) -> __m256i {
    let z = _mm256_setzero_si256();
    let pos = _mm256_max_epi8(trits_signed, z);
    let neg = _mm256_max_epi8(_mm256_sub_epi8(z, trits_signed), z);
    let plus = _mm256_madd_epi16(_mm256_maddubs_epi16(pos, y), ones16);
    let minus = _mm256_madd_epi16(_mm256_maddubs_epi16(neg, y), ones16);
    _mm256_sub_epi32(plus, minus)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tq1_trits16_avx2(q_bytes: __m128i, pow3_u16: __m256i) -> __m128i {
    let q16 = _mm256_cvtepu8_epi16(q_bytes);
    let prod = _mm256_mullo_epi16(q16, pow3_u16);
    let wrapped = _mm256_and_si256(prod, _mm256_set1_epi16(0x00ff));
    let xi16 = _mm256_srli_epi16(_mm256_mullo_epi16(wrapped, _mm256_set1_epi16(3)), 8);
    let lo = _mm256_castsi256_si128(xi16);
    let hi = _mm256_extracti128_si256(xi16, 1);
    let xi = _mm_packus_epi16(lo, hi);
    _mm_sub_epi8(xi, _mm_set1_epi8(1))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pair128_to_256(lo: __m128i, hi: __m128i) -> __m256i {
    _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1)
}

/// TQ2_0 x Q8_0 GEMV using AVX2 (masked add/sub + `vpmaddubsw`/`vpmaddwd`).
#[target_feature(enable = "avx2")]
pub unsafe fn gemv_tq2_0_q8_0_avx2(
    x: &[BlockTQ2_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    out: &mut [f32],
) {
    debug_assert!(nb_q8 > 0 && nb_q8.is_multiple_of(8));
    let nb_w = nb_q8 / 8;
    let nrows = out.len();
    debug_assert!(x.len() >= nrows * nb_w);
    let m2 = _mm256_set1_epi8(3);
    let one = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    for row in 0..nrows {
        let mut acc = _mm256_setzero_ps();
        for bi in 0..nb_w {
            let xb = x.get_unchecked(row * nb_w + bi);
            let dw = f16_to_f32(xb.d);
            for group in 0..2 {
                let q = _mm256_loadu_si256(xb.qs.as_ptr().add(group * 32) as *const __m256i);
                for l in 0..4 {
                    let shifted = match l {
                        0 => q,
                        1 => _mm256_srli_epi16(q, 2),
                        2 => _mm256_srli_epi16(q, 4),
                        _ => _mm256_srli_epi16(q, 6),
                    };
                    let codes = _mm256_and_si256(shifted, m2);
                    let trits = _mm256_sub_epi8(codes, one);
                    let yb = y.get_unchecked(bi * 8 + group * 4 + l);
                    let yv = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
                    let p = dot_trits32_avx2(trits, yv, ones16);
                    let scale = dw * f16_to_f32(yb.d);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
                }
            }
        }
        out[row] = hsum256_ps(acc);
    }
}

/// TQ1_0 x Q8_0 GEMV using AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn gemv_tq1_0_q8_0_avx2(
    x: &[BlockTQ1_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    out: &mut [f32],
) {
    debug_assert!(nb_q8 > 0 && nb_q8.is_multiple_of(8));
    let nb_w = nb_q8 / 8;
    let nrows = out.len();
    debug_assert!(x.len() >= nrows * nb_w);
    let ones16 = _mm256_set1_epi16(1);
    let zero256 = _mm256_setzero_si256();
    let qh_pow3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        TQ_QH_POW3_X86.as_ptr() as *const __m128i
    ));
    for row in 0..nrows {
        let mut acc = _mm256_setzero_ps();
        for bi in 0..nb_w {
            let xb = x.get_unchecked(row * nb_w + bi);
            let dw = f16_to_f32(xb.d);
            let qlo = _mm_loadu_si128(xb.qs.as_ptr() as *const __m128i);
            let qhi = _mm_loadu_si128(xb.qs.as_ptr().add(16) as *const __m128i);
            for n in 0..5 {
                let p3 = _mm256_set1_epi16(TQ_POW3_X86[n] as i16);
                let tlo = tq1_trits16_avx2(qlo, p3);
                let thi = tq1_trits16_avx2(qhi, p3);
                let trits = pair128_to_256(tlo, thi);
                let yb = y.get_unchecked(bi * 8 + n);
                let yv = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
                let p = dot_trits32_avx2(trits, yv, ones16);
                let scale = dw * f16_to_f32(yb.d);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
            }
            let qtail = _mm_loadu_si128(xb.qs.as_ptr().add(32) as *const __m128i);
            for n in 0..5 {
                let p3 = _mm256_set1_epi16(TQ_POW3_X86[n] as i16);
                let t16 = tq1_trits16_avx2(qtail, p3);
                let trits = pair128_to_256(t16, _mm_setzero_si128());
                let yb = y.get_unchecked(bi * 8 + 5 + n / 2);
                let y16 = _mm_loadu_si128(
                    yb.qs.as_ptr().add((n % 2) * 16) as *const __m128i
                );
                let yv = pair128_to_256(y16, _mm_setzero_si128());
                let p = dot_trits32_avx2(trits, yv, ones16);
                let scale = dw * f16_to_f32(yb.d);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
            }
            let qh_word = u32::from_le_bytes(xb.qh);
            let qh_rep = _mm_set1_epi32(qh_word as i32);
            let t16 = tq1_trits16_avx2(qh_rep, qh_pow3);
            let trits = pair128_to_256(t16, _mm_setzero_si128());
            let yb = y.get_unchecked(bi * 8 + 7);
            let y16 = _mm_loadu_si128(yb.qs.as_ptr().add(16) as *const __m128i);
            let yv = pair128_to_256(y16, _mm_setzero_si128());
            let p = dot_trits32_avx2(trits, yv, ones16);
            let scale = dw * f16_to_f32(yb.d);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
            let _ = zero256;
        }
        out[row] = hsum256_ps(acc);
    }
}

/// AVX-512 VNNI TQ2_0 x Q8_0 GEMV: 64 qs bytes (both 128-value groups)
/// processed at once per 2-bit lane with `vpdpbusd`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_tq2_0_q8_0_avx512_vnni(
    x: &[BlockTQ2_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    out: &mut [f32],
) {
    debug_assert!(nb_q8 > 0 && nb_q8.is_multiple_of(8));
    let nb_w = nb_q8 / 8;
    let nrows = out.len();
    debug_assert!(x.len() >= nrows * nb_w);
    let zero_i = _mm512_setzero_si512();
    let m2 = _mm512_set1_epi8(3);
    let one = _mm512_set1_epi8(1);
    for row in 0..nrows {
        let mut acc = _mm512_setzero_ps();
        for bi in 0..nb_w {
            let xb = x.get_unchecked(row * nb_w + bi);
            let dw = f16_to_f32(xb.d);
            let q = _mm512_loadu_si512(xb.qs.as_ptr() as *const __m512i);
            for l in 0..4 {
                let shifted = match l {
                    0 => q,
                    1 => _mm512_srli_epi16(q, 2),
                    2 => _mm512_srli_epi16(q, 4),
                    _ => _mm512_srli_epi16(q, 6),
                };
                let codes = _mm512_and_si512(shifted, m2);
                let trits = _mm512_sub_epi8(codes, one);
                let pos = _mm512_max_epi8(trits, zero_i);
                let neg = _mm512_max_epi8(_mm512_sub_epi8(zero_i, trits), zero_i);
                let ylo = y.get_unchecked(bi * 8 + l);
                let yhi = y.get_unchecked(bi * 8 + 4 + l);
                let vlo = _mm256_loadu_si256(ylo.qs.as_ptr() as *const __m256i);
                let vhi = _mm256_loadu_si256(yhi.qs.as_ptr() as *const __m256i);
                let yv = _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
                let plus = _mm512_dpbusd_epi32(zero_i, pos, yv);
                let minus = _mm512_dpbusd_epi32(zero_i, neg, yv);
                let p = _mm512_sub_epi32(plus, minus);
                let s0 = dw * f16_to_f32(ylo.d);
                let s1 = dw * f16_to_f32(yhi.d);
                let sv = _mm512_set_ps(
                    s1, s1, s1, s1, s1, s1, s1, s1, s0, s0, s0, s0, s0, s0, s0, s0,
                );
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), sv, acc);
            }
        }
        out[row] = hsum512_ps(acc);
    }
}

/// AVX-512-dispatched TQ1_0 GEMV (uses AVX2 256-bit ternary inner kernel; see
/// `GAPS.md` for the honest AVX-512 status of TQ1_0).
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_tq1_0_q8_0_avx512(
    x: &[BlockTQ1_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    out: &mut [f32],
) {
    gemv_tq1_0_q8_0_avx2(x, y, nb_q8, out);
}

/// x86 batched GEMM wrapper for TQ2_0 (token loop over the SIMD GEMV kernel).
#[target_feature(enable = "avx2")]
pub unsafe fn gemm_tq2_0_q8_0_avx2(
    x: &[BlockTQ2_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let nb_w = nb_q8 / 8;
    for t in 0..batch {
        let yt = &y[t * nb_q8..(t + 1) * nb_q8];
        let out_t = core::slice::from_raw_parts_mut(out.add(t * out_stride), nrows);
        gemv_tq2_0_q8_0_avx2(&x[..nrows * nb_w], yt, nb_q8, out_t);
    }
}

/// x86 batched GEMM wrapper for TQ1_0 (token loop over the SIMD GEMV kernel).
#[target_feature(enable = "avx2")]
pub unsafe fn gemm_tq1_0_q8_0_avx2(
    x: &[BlockTQ1_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let nb_w = nb_q8 / 8;
    for t in 0..batch {
        let yt = &y[t * nb_q8..(t + 1) * nb_q8];
        let out_t = core::slice::from_raw_parts_mut(out.add(t * out_stride), nrows);
        gemv_tq1_0_q8_0_avx2(&x[..nrows * nb_w], yt, nb_q8, out_t);
    }
}

/// x86 AVX-512 batched GEMM wrapper for TQ2_0.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemm_tq2_0_q8_0_avx512_vnni(
    x: &[BlockTQ2_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let nb_w = nb_q8 / 8;
    for t in 0..batch {
        let yt = &y[t * nb_q8..(t + 1) * nb_q8];
        let out_t = core::slice::from_raw_parts_mut(out.add(t * out_stride), nrows);
        gemv_tq2_0_q8_0_avx512_vnni(&x[..nrows * nb_w], yt, nb_q8, out_t);
    }
}

/// x86 AVX-512 batched GEMM wrapper for TQ1_0.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemm_tq1_0_q8_0_avx512(
    x: &[BlockTQ1_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let nb_w = nb_q8 / 8;
    for t in 0..batch {
        let yt = &y[t * nb_q8..(t + 1) * nb_q8];
        let out_t = core::slice::from_raw_parts_mut(out.add(t * out_stride), nrows);
        gemv_tq1_0_q8_0_avx512(&x[..nrows * nb_w], yt, nb_q8, out_t);
    }
}


/// Four-row packed TQ2_0 GEMV using AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn gemv_tq2_0_packed4_avx2(
    blocks: &[PackedTQ2_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(nb_w > 0 && y.len() >= nb_w * 8 && blocks.len() >= groups * nb_w);
    let m2 = _mm256_set1_epi8(3);
    let one = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let bp = blocks.as_ptr();
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let gb = bp.add(g * nb_w);
        for r in 0..valid {
            let mut acc = _mm256_setzero_ps();
            for bi in 0..nb_w {
                let blk = &*gb.add(bi);
                let row = &blk.rows[r];
                let dw = f16_to_f32(row.d);
                for group in 0..2 {
                    let q = _mm256_loadu_si256(
                        row.qs.as_ptr().add(group * 32) as *const __m256i
                    );
                    for l in 0..4 {
                        let shifted = match l {
                            0 => q,
                            1 => _mm256_srli_epi16(q, 2),
                            2 => _mm256_srli_epi16(q, 4),
                            _ => _mm256_srli_epi16(q, 6),
                        };
                        let codes = _mm256_and_si256(shifted, m2);
                        let trits = _mm256_sub_epi8(codes, one);
                        let yb = y.get_unchecked(bi * 8 + group * 4 + l);
                        let yv = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
                        let p = dot_trits32_avx2(trits, yv, ones16);
                        let scale = dw * f16_to_f32(yb.d);
                        acc = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(p),
                            _mm256_set1_ps(scale),
                            acc,
                        );
                    }
                }
            }
            out[g * 4 + r] = hsum256_ps(acc);
        }
    }
}

/// Four-row packed TQ1_0 GEMV using AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn gemv_tq1_0_packed4_avx2(
    blocks: &[PackedTQ1_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(nb_w > 0 && y.len() >= nb_w * 8 && blocks.len() >= groups * nb_w);
    let ones16 = _mm256_set1_epi16(1);
    let qh_pow3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        TQ_QH_POW3_X86.as_ptr() as *const __m128i
    ));
    let bp = blocks.as_ptr();
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let gb = bp.add(g * nb_w);
        for r in 0..valid {
            let mut acc = _mm256_setzero_ps();
            for bi in 0..nb_w {
                let blk = &*gb.add(bi);
                let row = &blk.rows[r];
                let dw = f16_to_f32(row.d);
                let qlo = _mm_loadu_si128(row.qs.as_ptr() as *const __m128i);
                let qhi = _mm_loadu_si128(row.qs.as_ptr().add(16) as *const __m128i);
                for n in 0..5 {
                    let p3 = _mm256_set1_epi16(TQ_POW3_X86[n] as i16);
                    let tlo = tq1_trits16_avx2(qlo, p3);
                    let thi = tq1_trits16_avx2(qhi, p3);
                    let trits = pair128_to_256(tlo, thi);
                    let yb = y.get_unchecked(bi * 8 + n);
                    let yv = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
                    let p = dot_trits32_avx2(trits, yv, ones16);
                    let scale = dw * f16_to_f32(yb.d);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
                }
                let qtail = _mm_loadu_si128(row.qs.as_ptr().add(32) as *const __m128i);
                for n in 0..5 {
                    let p3 = _mm256_set1_epi16(TQ_POW3_X86[n] as i16);
                    let t16 = tq1_trits16_avx2(qtail, p3);
                    let trits = pair128_to_256(t16, _mm_setzero_si128());
                    let yb = y.get_unchecked(bi * 8 + 5 + n / 2);
                    let y16 = _mm_loadu_si128(
                        yb.qs.as_ptr().add((n % 2) * 16) as *const __m128i
                    );
                    let yv = pair128_to_256(y16, _mm_setzero_si128());
                    let p = dot_trits32_avx2(trits, yv, ones16);
                    let scale = dw * f16_to_f32(yb.d);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
                }
                let qh_word = u32::from_le_bytes(row.qh);
                let qh_rep = _mm_set1_epi32(qh_word as i32);
                let t16 = tq1_trits16_avx2(qh_rep, qh_pow3);
                let trits = pair128_to_256(t16, _mm_setzero_si128());
                let yb = y.get_unchecked(bi * 8 + 7);
                let y16 = _mm_loadu_si128(yb.qs.as_ptr().add(16) as *const __m128i);
                let yv = pair128_to_256(y16, _mm_setzero_si128());
                let p = dot_trits32_avx2(trits, yv, ones16);
                let scale = dw * f16_to_f32(yb.d);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
            }
            out[g * 4 + r] = hsum256_ps(acc);
        }
    }
}

/// Four-row packed TQ2_0 GEMV using AVX-512 VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_tq2_0_packed4_avx512_vnni(
    blocks: &[PackedTQ2_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(nb_w > 0 && y.len() >= nb_w * 8 && blocks.len() >= groups * nb_w);
    let zero_i = _mm512_setzero_si512();
    let m2 = _mm512_set1_epi8(3);
    let one = _mm512_set1_epi8(1);
    let bp = blocks.as_ptr();
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let gb = bp.add(g * nb_w);
        for r in 0..valid {
            let mut acc = _mm512_setzero_ps();
            for bi in 0..nb_w {
                let blk = &*gb.add(bi);
                let row = &blk.rows[r];
                let dw = f16_to_f32(row.d);
                let q = _mm512_loadu_si512(row.qs.as_ptr() as *const __m512i);
                for l in 0..4 {
                    let shifted = match l {
                        0 => q,
                        1 => _mm512_srli_epi16(q, 2),
                        2 => _mm512_srli_epi16(q, 4),
                        _ => _mm512_srli_epi16(q, 6),
                    };
                    let codes = _mm512_and_si512(shifted, m2);
                    let trits = _mm512_sub_epi8(codes, one);
                    let pos = _mm512_max_epi8(trits, zero_i);
                    let neg = _mm512_max_epi8(_mm512_sub_epi8(zero_i, trits), zero_i);
                    let ylo = y.get_unchecked(bi * 8 + l);
                    let yhi = y.get_unchecked(bi * 8 + 4 + l);
                    let vlo = _mm256_loadu_si256(ylo.qs.as_ptr() as *const __m256i);
                    let vhi = _mm256_loadu_si256(yhi.qs.as_ptr() as *const __m256i);
                    let yv = _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
                    let plus = _mm512_dpbusd_epi32(zero_i, pos, yv);
                    let minus = _mm512_dpbusd_epi32(zero_i, neg, yv);
                    let p = _mm512_sub_epi32(plus, minus);
                    let s0 = dw * f16_to_f32(ylo.d);
                    let s1 = dw * f16_to_f32(yhi.d);
                    let sv = _mm512_set_ps(
                        s1, s1, s1, s1, s1, s1, s1, s1, s0, s0, s0, s0, s0, s0, s0, s0,
                    );
                    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), sv, acc);
                }
            }
            out[g * 4 + r] = hsum512_ps(acc);
        }
    }
}

/// Four-row packed TQ1_0 GEMV on AVX-512-capable CPUs (256-bit ternary inner
/// kernel; see GAPS.md).
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_tq1_0_packed4_avx512(
    blocks: &[PackedTQ1_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    gemv_tq1_0_packed4_avx2(blocks, nb_w, y, out);
}

// ---------------------------------------------------------------------------
// Native AVX2+FMA raw (unpacked) quantized kernels
// ---------------------------------------------------------------------------
//
// These kernels execute directly on zero-copy mmap GGUF slices (Q4_K, Q6_K,
// Q5_0, Q8_0) so MoE experts do not need load-time repacking RAM. Each GEMM
// tile is weight-stationary across up to four tokens: weight bytes are decoded
// once per block and dotted against all tokens in the tile.

#[inline]
pub fn avx2_fma_available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[inline]
pub fn bmi2_available() -> bool {
    is_x86_feature_detected!("bmi2")
}

#[inline]
pub fn avx512f_bw_available() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_i32(v: __m256i) -> i32 {
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v);
    lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7]
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_i8x16(ptr: *const i8) -> __m256i {
    _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr as *const __m128i))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn madd16_acc(acc: __m256i, a: __m256i, b: __m256i, scale: i32) -> __m256i {
    let p = _mm256_madd_epi16(a, b);
    _mm256_add_epi32(acc, _mm256_mullo_epi32(p, _mm256_set1_epi32(scale)))
}

/// Q4_K x Q8_K GEMV/4-token GEMM directly over raw block slices.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q4_k_q8_k_avx2(
    x: &[BlockQ4_K],
    y: &[BlockQ8_K],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let xp = x.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut tb = 0usize;
        while tb < batch {
            let bt = (batch - tb).min(4);
            let mut acc = [_mm256_setzero_si256(); 4];
            let mut fsum = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dx = f16_to_f32(xb.d);
                let dmin = f16_to_f32(xb.dmin);
                let mut sc = [0i32; 8];
                let mut mn = [0i32; 8];
                for s in 0..8 {
                    let (a, m) = get_scale_min_k4(s, &xb.scales);
                    sc[s] = a as i32;
                    mn[s] = m as i32;
                }
                for chunk in 0..4 {
                    let q = _mm256_loadu_si256(
                        xb.qs.as_ptr().add(chunk * 32) as *const __m256i
                    );
                    let lo = _mm256_and_si256(q, m4);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                    let lo0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo));
                    let lo1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo, 1));
                    let hi0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(hi));
                    let hi1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(hi, 1));
                    let s0 = sc[2 * chunk];
                    let s1 = sc[2 * chunk + 1];
                    for t in 0..bt {
                        let yb = &*y.as_ptr().add((tb + t) * nb + b);
                        let yp = yb.qs.as_ptr();
                        let ylo = _mm256_add_epi32(
                            _mm256_madd_epi16(
                                lo0,
                                load_i8x16(yp.add(chunk * 64)),
                            ),
                            _mm256_madd_epi16(
                                lo1,
                                load_i8x16(yp.add(chunk * 64 + 16)),
                            ),
                        );
                        acc[t] = _mm256_add_epi32(
                            acc[t],
                            _mm256_mullo_epi32(ylo, _mm256_set1_epi32(s0)),
                        );
                        let yhi = _mm256_add_epi32(
                            _mm256_madd_epi16(
                                hi0,
                                load_i8x16(yp.add(chunk * 64 + 32)),
                            ),
                            _mm256_madd_epi16(
                                hi1,
                                load_i8x16(yp.add(chunk * 64 + 48)),
                            ),
                        );
                        acc[t] = _mm256_add_epi32(
                            acc[t],
                            _mm256_mullo_epi32(yhi, _mm256_set1_epi32(s1)),
                        );
                    }
                }
                for t in 0..bt {
                    let yb = &*y.as_ptr().add((tb + t) * nb + b);
                    let mut minsum = 0i32;
                    for s in 0..8 {
                        minsum += (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32)
                            * mn[s];
                    }
                    let sumi = hsum256_i32(acc[t]);
                    fsum[t] += dx * yb.d * sumi as f32 - dmin * yb.d * minsum as f32;
                    acc[t] = _mm256_setzero_si256();
                }
            }
            for t in 0..bt {
                *out.add((tb + t) * out_stride + row) = fsum[t];
            }
            tb += bt;
        }
    }
}


/// Q5_0 high-bit byte-mask for 8 bits: byte j = 0x10 if bit j is set.
#[inline]
fn spread8_mask(b: u8) -> u64 {
    let b = b as u64;
    let x = (b & 1)
        | ((b & 2) << 7)
        | ((b & 4) << 14)
        | ((b & 8) << 21)
        | ((b & 16) << 28)
        | ((b & 32) << 35)
        | ((b & 64) << 42)
        | ((b & 128) << 49);
    x << 4
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q5_0_decode_vec(xb: &BlockQ5_0) -> __m256i {
    let qh = u32::from_le_bytes(xb.qh);
    let m_lo = _mm_set_epi64x(
        spread8_mask((qh >> 8) as u8) as i64,
        spread8_mask(qh as u8) as i64,
    );
    let m_hi = _mm_set_epi64x(
        spread8_mask((qh >> 24) as u8) as i64,
        spread8_mask((qh >> 16) as u8) as i64,
    );
    let hmask = _mm256_inserti128_si256(_mm256_castsi128_si256(m_lo), m_hi, 1);
    let q = _mm_loadu_si128(xb.qs.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(0x0f);
    let lo = _mm_and_si128(q, m4);
    let hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
    let vals = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    _mm256_add_epi8(vals, hmask)
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q5_0_q8_0_avx2(
    x: &[BlockQ5_0],
    y: &[BlockQ8_0],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let ones = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let xp = x.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut tb = 0usize;
        while tb < batch {
            let bt = (batch - tb).min(4);
            let mut fsum = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dx = f16_to_f32(xb.d);
                let vals = q5_0_decode_vec(xb);
                for t in 0..bt {
                    let yb = &*y.as_ptr().add((tb + t) * nb + b);
                    let yv = _mm256_loadu_si256(yb.qs.as_ptr() as *const __m256i);
                    let products = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(vals, yv),
                        ones16,
                    );
                    let ysum = hsum256_i32(_mm256_madd_epi16(
                        _mm256_maddubs_epi16(ones, yv),
                        ones16,
                    ));
                    let sumi = hsum256_i32(products) - 16 * ysum;
                    fsum[t] += sumi as f32 * dx * f16_to_f32(yb.d);
                }
            }
            for t in 0..bt {
                *out.add((tb + t) * out_stride + row) = fsum[t];
            }
            tb += bt;
        }
    }
}


#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q8_0_q8_0_avx2(
    x: &[BlockQ8_0],
    y: &[BlockQ8_0],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let xp = x.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut tb = 0usize;
        while tb < batch {
            let bt = (batch - tb).min(4);
            let mut fsum = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dx = f16_to_f32(xb.d);
                let xlo = load_i8x16(xb.qs.as_ptr());
                let xhi = load_i8x16(xb.qs.as_ptr().add(16));
                for t in 0..bt {
                    let yb = &*y.as_ptr().add((tb + t) * nb + b);
                    let p = _mm256_add_epi32(
                        _mm256_madd_epi16(xlo, load_i8x16(yb.qs.as_ptr())),
                        _mm256_madd_epi16(xhi, load_i8x16(yb.qs.as_ptr().add(16))),
                    );
                    fsum[t] += hsum256_i32(p) as f32 * dx * f16_to_f32(yb.d);
                }
            }
            for t in 0..bt {
                *out.add((tb + t) * out_stride + row) = fsum[t];
            }
            tb += bt;
        }
    }
}


#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q6_k_chunk(ql: __m128i, qh: __m128i, shift: i32, nibble_hi: bool) -> __m128i {
    let m4 = _mm_set1_epi8(0x0f);
    let m3 = _mm_set1_epi8(0x03);
    let low = if nibble_hi {
        _mm_and_si128(_mm_srli_epi16(ql, 4), m4)
    } else {
        _mm_and_si128(ql, m4)
    };
    let qbits = match shift {
        0 => qh,
        2 => _mm_srli_epi16(qh, 2),
        4 => _mm_srli_epi16(qh, 4),
        _ => _mm_srli_epi16(qh, 6),
    };
    let high = _mm_and_si128(
        _mm_slli_epi16(_mm_and_si128(qbits, m3), 4),
        _mm_set1_epi8(0x30),
    );
    _mm_or_si128(low, high)
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q6_k_q8_k_avx2(
    x: &[BlockQ6_K],
    y: &[BlockQ8_K],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let sub32 = _mm_set1_epi8(32);
    let xp = x.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut tb = 0usize;
        while tb < batch {
            let bt = (batch - tb).min(4);
            let mut fsum = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dx = f16_to_f32(xb.d);
                let mut acc = [_mm256_setzero_si256(); 4];
                for half in 0..2 {
                    let qh_off = half * 32;
                    let ql_off = half * 64;
                    let qh0 = _mm_loadu_si128(xb.qh.as_ptr().add(qh_off) as *const __m128i);
                    let qh1 = _mm_loadu_si128(xb.qh.as_ptr().add(qh_off + 16) as *const __m128i);
                    let ql0 = _mm_loadu_si128(xb.ql.as_ptr().add(ql_off) as *const __m128i);
                    let ql1 = _mm_loadu_si128(xb.ql.as_ptr().add(ql_off + 16) as *const __m128i);
                    let ql2 = _mm_loadu_si128(xb.ql.as_ptr().add(ql_off + 32) as *const __m128i);
                    let ql3 = _mm_loadu_si128(xb.ql.as_ptr().add(ql_off + 48) as *const __m128i);
                    let chunks = [
                        q6_k_chunk(ql0, qh0, 0, false),
                        q6_k_chunk(ql1, qh1, 0, false),
                        q6_k_chunk(ql2, qh0, 2, false),
                        q6_k_chunk(ql3, qh1, 2, false),
                        q6_k_chunk(ql0, qh0, 4, true),
                        q6_k_chunk(ql1, qh1, 4, true),
                        q6_k_chunk(ql2, qh0, 6, true),
                        q6_k_chunk(ql3, qh1, 6, true),
                    ];
                    let scale_base = half * 8;
                    for t in 0..bt {
                        let yb = &*y.as_ptr().add((tb + t) * nb + b);
                        let yp = yb.qs.as_ptr().add(half * 128);
                        for c in 0..8 {
                            let v = _mm_sub_epi8(chunks[c], sub32);
                            let v16 = _mm256_cvtepi8_epi16(v);
                            let y16 = load_i8x16(yp.add(c * 16));
                            acc[t] = madd16_acc(
                                acc[t],
                                v16,
                                y16,
                                xb.scales[scale_base + c] as i32,
                            );
                        }
                    }
                }
                for t in 0..bt {
                    let yb = &*y.as_ptr().add((tb + t) * nb + b);
                    fsum[t] += dx * yb.d * hsum256_i32(acc[t]) as f32;
                    acc[t] = _mm256_setzero_si256();
                }
            }
            for t in 0..bt {
                *out.add((tb + t) * out_stride + row) = fsum[t];
            }
            tb += bt;
        }
    }
}


// ---------------------------------------------------------------------------
// AVX-512F + AVX-512BW raw kernels (no VNNI required)
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hsum512_i32(v: __m512i) -> i32 {
    let mut lanes = [0i32; 16];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v);
    let mut s = 0i32;
    for i in 0..16 {
        s += lanes[i];
    }
    s
}

#[target_feature(enable = "avx512f,avx512bw,fma")]
pub unsafe fn gemm_q4_k_q8_k_avx512(
    x: &[BlockQ4_K],
    y: &[BlockQ8_K],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let xp = x.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut tb = 0usize;
        while tb < batch {
            let bt = (batch - tb).min(4);
            let mut acc = [_mm512_setzero_si512(); 4];
            let mut fsum = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dx = f16_to_f32(xb.d);
                let dmin = f16_to_f32(xb.dmin);
                let mut sc = [0i32; 8];
                let mut mn = [0i32; 8];
                for s in 0..8 {
                    let (a, m) = get_scale_min_k4(s, &xb.scales);
                    sc[s] = a as i32;
                    mn[s] = m as i32;
                }
                for chunk in 0..4 {
                    let q = _mm256_loadu_si256(
                        xb.qs.as_ptr().add(chunk * 32) as *const __m256i
                    );
                    let lo = _mm256_and_si256(q, m4);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                    let lo16 = _mm512_cvtepu8_epi16(lo);
                    let hi16 = _mm512_cvtepu8_epi16(hi);
                    let s0 = sc[2 * chunk];
                    let s1 = sc[2 * chunk + 1];
                    for t in 0..bt {
                        let yb = &*y.as_ptr().add((tb + t) * nb + b);
                        let yp = yb.qs.as_ptr();
                        let ylo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                            yp.add(chunk * 64) as *const __m256i,
                        ));
                        let p0 = _mm512_madd_epi16(lo16, ylo);
                        acc[t] = _mm512_add_epi32(
                            acc[t],
                            _mm512_mullo_epi32(p0, _mm512_set1_epi32(s0)),
                        );
                        let yhi = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                            yp.add(chunk * 64 + 32) as *const __m256i,
                        ));
                        let p1 = _mm512_madd_epi16(hi16, yhi);
                        acc[t] = _mm512_add_epi32(
                            acc[t],
                            _mm512_mullo_epi32(p1, _mm512_set1_epi32(s1)),
                        );
                    }
                }
                for t in 0..bt {
                    let yb = &*y.as_ptr().add((tb + t) * nb + b);
                    let mut minsum = 0i32;
                    for s in 0..8 {
                        minsum += (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32)
                            * mn[s];
                    }
                    let sumi = hsum512_i32(acc[t]);
                    fsum[t] += dx * yb.d * sumi as f32 - dmin * yb.d * minsum as f32;
                    acc[t] = _mm512_setzero_si512();
                }
            }
            for t in 0..bt {
                *out.add((tb + t) * out_stride + row) = fsum[t];
            }
            tb += bt;
        }
    }
}


#[target_feature(enable = "avx512f,avx512bw,fma")]
pub unsafe fn gemm_q5_0_q8_0_avx512(
    x: &[BlockQ5_0],
    y: &[BlockQ8_0],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let xp = x.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut tb = 0usize;
        while tb < batch {
            let bt = (batch - tb).min(4);
            let mut fsum = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dx = f16_to_f32(xb.d);
                // q5_0_decode_vec yields unsigned (q + 16) bytes in 0..=31;
                // subtract the 16 bias before signed i16 multiply-accumulate.
                let vals = _mm512_sub_epi16(
                    _mm512_cvtepu8_epi16(q5_0_decode_vec(xb)),
                    _mm512_set1_epi16(16),
                );
                for t in 0..bt {
                    let yb = &*y.as_ptr().add((tb + t) * nb + b);
                    let yv = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                        yb.qs.as_ptr() as *const __m256i,
                    ));
                    let p = _mm512_madd_epi16(vals, yv);
                    fsum[t] += hsum512_i32(p) as f32 * dx * f16_to_f32(yb.d);
                }
            }
            for t in 0..bt {
                *out.add((tb + t) * out_stride + row) = fsum[t];
            }
            tb += bt;
        }
    }
}


#[target_feature(enable = "avx512f,avx512bw,fma")]
pub unsafe fn gemm_q8_0_q8_0_avx512(
    x: &[BlockQ8_0],
    y: &[BlockQ8_0],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let xp = x.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut tb = 0usize;
        while tb < batch {
            let bt = (batch - tb).min(4);
            let mut fsum = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dx = f16_to_f32(xb.d);
                let xv = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                    xb.qs.as_ptr() as *const __m256i,
                ));
                for t in 0..bt {
                    let yb = &*y.as_ptr().add((tb + t) * nb + b);
                    let yv = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                        yb.qs.as_ptr() as *const __m256i,
                    ));
                    let p = _mm512_madd_epi16(xv, yv);
                    fsum[t] += hsum512_i32(p) as f32 * dx * f16_to_f32(yb.d);
                }
            }
            for t in 0..bt {
                *out.add((tb + t) * out_stride + row) = fsum[t];
            }
            tb += bt;
        }
    }
}


#[target_feature(enable = "avx512f,avx512bw,fma")]
pub unsafe fn gemm_q6_k_q8_k_avx512(
    x: &[BlockQ6_K],
    y: &[BlockQ8_K],
    nb: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    debug_assert!(x.len() >= nrows * nb && y.len() >= batch * nb);
    let sub32 = _mm256_set1_epi8(32);
    let xp = x.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut tb = 0usize;
        while tb < batch {
            let bt = (batch - tb).min(4);
            let mut fsum = [0.0f32; 4];
            for b in 0..nb {
                let xb = &*xrow.add(b);
                let dx = f16_to_f32(xb.d);
                let mut acc = [_mm512_setzero_si512(); 4];
                for half in 0..2 {
                    let qh_off = half * 32;
                    let ql_off = half * 64;
                    let qh0 = _mm_loadu_si128(xb.qh.as_ptr().add(qh_off) as *const __m128i);
                    let qh1 = _mm_loadu_si128(xb.qh.as_ptr().add(qh_off + 16) as *const __m128i);
                    let ql0 = _mm_loadu_si128(xb.ql.as_ptr().add(ql_off) as *const __m128i);
                    let ql1 = _mm_loadu_si128(xb.ql.as_ptr().add(ql_off + 16) as *const __m128i);
                    let ql2 = _mm_loadu_si128(xb.ql.as_ptr().add(ql_off + 32) as *const __m128i);
                    let ql3 = _mm_loadu_si128(xb.ql.as_ptr().add(ql_off + 48) as *const __m128i);
                    let chunks = [
                        q6_k_chunk(ql0, qh0, 0, false),
                        q6_k_chunk(ql1, qh1, 0, false),
                        q6_k_chunk(ql2, qh0, 2, false),
                        q6_k_chunk(ql3, qh1, 2, false),
                        q6_k_chunk(ql0, qh0, 4, true),
                        q6_k_chunk(ql1, qh1, 4, true),
                        q6_k_chunk(ql2, qh0, 6, true),
                        q6_k_chunk(ql3, qh1, 6, true),
                    ];
                    let scale_base = half * 8;
                    for t in 0..bt {
                        let yb = &*y.as_ptr().add((tb + t) * nb + b);
                        let yp = yb.qs.as_ptr().add(half * 128);
                        for pair in 0..4 {
                            let c0 = chunks[2 * pair];
                            let c1 = chunks[2 * pair + 1];
                            let combined = _mm256_inserti128_si256(
                                _mm256_castsi128_si256(c0),
                                c1,
                                1,
                            );
                            let signed = _mm256_sub_epi8(combined, sub32);
                            let v16 = _mm512_cvtepi8_epi16(signed);
                            let y16 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                                yp.add(pair * 32) as *const __m256i,
                            ));
                            let p = _mm512_madd_epi16(v16, y16);
                            let s0 = xb.scales[scale_base + 2 * pair] as i32;
                            let s1 = xb.scales[scale_base + 2 * pair + 1] as i32;
                            let sv = _mm512_inserti64x4(
                                _mm512_castsi256_si512(_mm256_set1_epi32(s0)),
                                _mm256_set1_epi32(s1),
                                1,
                            );
                            acc[t] = _mm512_add_epi32(
                                acc[t],
                                _mm512_mullo_epi32(p, sv),
                            );
                        }
                    }
                }
                for t in 0..bt {
                    let yb = &*y.as_ptr().add((tb + t) * nb + b);
                    fsum[t] += dx * yb.d * hsum512_i32(acc[t]) as f32;
                    acc[t] = _mm512_setzero_si512();
                }
            }
            for t in 0..bt {
                *out.add((tb + t) * out_stride + row) = fsum[t];
            }
            tb += bt;
        }
    }
}
