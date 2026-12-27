//! Raw (zero-copy, unpacked) Q4_K / Q6_K x Q8_K one-token GEMV kernels for
//! AVX-512F + AVX-512BW + AVX-512VNNI (plus AVX2/FMA, no DQ/VL required).
//!
//! Integer arithmetic is exact and matches `scalar::dot_q4_k_q8_k` /
//! `scalar::dot_q6_k_q8_k`. Each super-block's floating-point contribution is
//! still accumulated in scalar block order, preserving parity.

#![cfg(target_arch = "x86_64")]

use crate::quant::{BlockQ4_K, BlockQ6_K, BlockQ8_K};
use core::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    _mm_cvtsi128_si32(s)
}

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
/// `vpmaddubsw` forms signed-16 two-product partials; `vpdpwssd` applies the
/// packed 16-bit sub-block scales and accumulates four-product groups. The
/// affine min term uses one `vpmaddwd` against the activation `bsums`.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q4(x: &[BlockQ4_K], y: &[BlockQ8_K], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    if nrows == 0 {
        return;
    }
    debug_assert!(nb > 0 && y.len() >= nb && x.len() >= nrows * nb);

    let m4 = _mm512_set1_epi8(0x0f);
    let zero = _mm512_setzero_si512();

    // Nibble-pair deinterleave indices for two 32-byte q chunks at once.
    let pidx_lo = _mm512_set_epi64(11, 10, 9, 8, 3, 2, 1, 0);
    let pidx_hi = _mm512_set_epi64(15, 14, 13, 12, 7, 6, 5, 4);

    // Scale broadcast vectors: 16 i16 lanes for scale[2c], 16 for scale[2c+1].
    let sidx0 = _mm512_set_epi32(
        0x0001_0001,
        0x0001_0001,
        0x0001_0001,
        0x0001_0001,
        0x0001_0001,
        0x0001_0001,
        0x0001_0001,
        0x0001_0001,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    );
    let sstep = _mm512_set1_epi32(0x0002_0002);
    let sidx1 = _mm512_add_epi32(sidx0, sstep);
    let sidx2 = _mm512_add_epi32(sidx1, sstep);
    let sidx3 = _mm512_add_epi32(sidx2, sstep);

    // SIMD 6-bit Q4_K scale/min unpack masks.
    let shuf1 = _mm256_set_epi64x(
        0x8080_8080_8080_8080u64 as i64,
        0x0b0a_0908_0706_0504u64 as i64,
        0x8080_8080_8080_8080u64 as i64,
        0x0b0a_0908_0302_0100u64 as i64,
    );
    let shuf2 = _mm256_set_epi64x(
        0x8080_8080_8080_8080u64 as i64,
        0x0706_0504_8080_8080u64 as i64,
        0x8080_8080_8080_8080u64 as i64,
        0x0302_0100_8080_8080u64 as i64,
    );
    let mask_lo = _mm256_set_epi64x(
        0,
        0x0f0f_0f0f_3f3f_3f3fu64 as i64,
        0,
        0x0f0f_0f0f_3f3f_3f3fu64 as i64,
    );
    let mask_30 = _mm256_set1_epi8(0x30);
    // Upper lane bytes 8..11 take the shifted copy for the high-nibble mins.
    let mask_mn_hi = _mm256_set_epi64x(0x0000_0000_ffff_ffff, 0, 0, 0);

    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let mut rbase = 0usize;
    while rbase < nrows {
        let group = (nrows - rbase).min(4);
        let mut xrows = [xp; 4];
        let mut fsum = [0.0f32; 4];
        for rr in 0..group {
            xrows[rr] = xp.add((rbase + rr) * nb);
        }
        let xrows_p = xrows.as_ptr();
        let fsum_p = fsum.as_mut_ptr();

        for b in 0..nb {
            let yb = &*yp.add(b);
            let yd = yb.d;
            let yq = yb.qs.as_ptr();
            let y0 = _mm512_loadu_si512(yq as *const __m512i);
            let y1 = _mm512_loadu_si512(yq.add(64) as *const __m512i);
            let y2 = _mm512_loadu_si512(yq.add(128) as *const __m512i);
            let y3 = _mm512_loadu_si512(yq.add(192) as *const __m512i);
            let bsv = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

            for rr in 0..group {
                let xrow = *xrows_p.add(rr);
                let xb = &*xrow.add(b);

                // Unpack 8 scales and 8 mins with SIMD byte shuffles/masks.
                let raw = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    xb.scales.as_ptr() as *const __m128i
                ));
                let raw_hi = _mm256_srli_epi16(raw, 4);
                let raw_src = _mm256_blendv_epi8(raw, raw_hi, mask_mn_hi);
                let g1 = _mm256_shuffle_epi8(raw_src, shuf1);
                let g2 = _mm256_shuffle_epi8(raw, shuf2);
                let res = _mm256_or_si256(
                    _mm256_and_si256(g1, mask_lo),
                    _mm256_and_si256(_mm256_srli_epi16(g2, 2), mask_30),
                );
                let sc16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(res));
                let scz = _mm512_castsi256_si512(sc16);
                let mn8 = _mm256_extracti128_si256(res, 1);
                let mn_dup = _mm_unpacklo_epi32(mn8, mn8);
                let mn16 = _mm256_cvtepu8_epi16(mn_dup);
                let mn_rep = _mm256_unpacklo_epi16(mn16, mn16);

                let qbase = xb.qs.as_ptr();
                let qpair = _mm512_loadu_si512(qbase as *const __m512i);
                let qlo = _mm512_and_si512(qpair, m4);
                let qhi = _mm512_and_si512(_mm512_srli_epi16(qpair, 4), m4);
                let qc0 = _mm512_permutex2var_epi64(qlo, pidx_lo, qhi);
                let qc1 = _mm512_permutex2var_epi64(qlo, pidx_hi, qhi);
                let p0 = _mm512_maddubs_epi16(qc0, y0);
                let p1 = _mm512_maddubs_epi16(qc1, y1);
                let mut acc = _mm512_dpwssd_epi32(zero, p0, _mm512_permutexvar_epi16(sidx0, scz));
                acc = _mm512_dpwssd_epi32(acc, p1, _mm512_permutexvar_epi16(sidx1, scz));

                let qpair = _mm512_loadu_si512(qbase.add(64) as *const __m512i);
                let qlo = _mm512_and_si512(qpair, m4);
                let qhi = _mm512_and_si512(_mm512_srli_epi16(qpair, 4), m4);
                let qc2 = _mm512_permutex2var_epi64(qlo, pidx_lo, qhi);
                let qc3 = _mm512_permutex2var_epi64(qlo, pidx_hi, qhi);
                let p2 = _mm512_maddubs_epi16(qc2, y2);
                let p3 = _mm512_maddubs_epi16(qc3, y3);
                acc = _mm512_dpwssd_epi32(acc, p2, _mm512_permutexvar_epi16(sidx2, scz));
                acc = _mm512_dpwssd_epi32(acc, p3, _mm512_permutexvar_epi16(sidx3, scz));

                let sumi = hsum512_epi32(acc);
                let minsum = hsum256_epi32(_mm256_madd_epi16(bsv, mn_rep));

                // VCVTPH2PS converts d and dmin together (first two f16 lanes).
                let h = _mm512_cvtph_ps(_mm256_zextsi128_si256(_mm_loadu_si128(
                    xb as *const BlockQ4_K as *const __m128i,
                )));
                let f = _mm512_castps512_ps128(h);
                let dw = _mm_cvtss_f32(f);
                let dminw = _mm_cvtss_f32(_mm_shuffle_ps(f, f, 0x55));
                let d = dw * yd;
                let dmin = dminw * yd;
                *fsum_p.add(rr) += d * sumi as f32 - dmin * minsum as f32;
            }
        }
        for rr in 0..group {
            out[rbase + rr] = *fsum_p.add(rr);
        }
        rbase += group;
    }
}

/// Raw Q6_K x Q8_K GEMV: `out[r] = dot(x[r*nb..(r+1)*nb], y)`.
///
/// Unsigned 0..=63 codes are used directly with `vpmaddubsw` + `vpdpwssd`
/// (two-product i16 partials, packed i16 scales). The -32 centering is folded
/// into `vpmaddwd(bsums, scales)` before one 256-bit reduction per block.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q6(x: &[BlockQ6_K], y: &[BlockQ8_K], nb: usize, out: &mut [f32]) {
    let nrows = out.len();
    if nrows == 0 {
        return;
    }
    debug_assert!(nb > 0 && y.len() >= nb && x.len() >= nrows * nb);

    let m4 = _mm512_set1_epi8(0x0f);
    let three = _mm512_set1_epi8(0x03);
    let zero = _mm512_setzero_si512();

    // Per-16-bit-word qh right-shift counts: low 256 bits vs high 256 bits.
    let shift02 = _mm512_set_epi32(
        0x0002_0002,
        0x0002_0002,
        0x0002_0002,
        0x0002_0002,
        0x0002_0002,
        0x0002_0002,
        0x0002_0002,
        0x0002_0002,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    );
    let shift46 = _mm512_set_epi32(
        0x0006_0006,
        0x0006_0006,
        0x0006_0006,
        0x0006_0006,
        0x0006_0006,
        0x0006_0006,
        0x0006_0006,
        0x0006_0006,
        0x0004_0004,
        0x0004_0004,
        0x0004_0004,
        0x0004_0004,
        0x0004_0004,
        0x0004_0004,
        0x0004_0004,
        0x0004_0004,
    );

    // Scale broadcast vectors: each 16-element sub-block gets 8 i16 lanes.
    let sidx0 = _mm512_set_epi32(
        0x0003_0003,
        0x0003_0003,
        0x0003_0003,
        0x0003_0003,
        0x0002_0002,
        0x0002_0002,
        0x0002_0002,
        0x0002_0002,
        0x0001_0001,
        0x0001_0001,
        0x0001_0001,
        0x0001_0001,
        0,
        0,
        0,
        0,
    );
    let sstep = _mm512_set1_epi32(0x0004_0004);
    let sidx1 = _mm512_add_epi32(sidx0, sstep);
    let sidx2 = _mm512_add_epi32(sidx1, sstep);
    let sidx3 = _mm512_add_epi32(sidx2, sstep);

    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let mut rbase = 0usize;
    while rbase < nrows {
        let group = (nrows - rbase).min(4);
        let mut xrows = [xp; 4];
        let mut fsum = [0.0f32; 4];
        for rr in 0..group {
            xrows[rr] = xp.add((rbase + rr) * nb);
        }
        let xrows_p = xrows.as_ptr();
        let fsum_p = fsum.as_mut_ptr();

        for b in 0..nb {
            let yb = &*yp.add(b);
            let yd = yb.d;
            let yq = yb.qs.as_ptr();
            let y0 = _mm512_loadu_si512(yq as *const __m512i);
            let y1 = _mm512_loadu_si512(yq.add(64) as *const __m512i);
            let y2 = _mm512_loadu_si512(yq.add(128) as *const __m512i);
            let y3 = _mm512_loadu_si512(yq.add(192) as *const __m512i);
            let bsv = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

            for rr in 0..group {
                let xrow = *xrows_p.add(rr);
                let xb = &*xrow.add(b);
                let sc16 =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(xb.scales.as_ptr() as *const __m128i));
                let scz = _mm512_castsi256_si512(sc16);
                let qlp = xb.ql.as_ptr();
                let qhp = xb.qh.as_ptr();

                // Half 0: columns 0..127.
                let ql0 = _mm512_loadu_si512(qlp as *const __m512i);
                let qhrep0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(qhp as *const __m256i));
                let qlo0 = _mm512_and_si512(ql0, m4);
                let qhi0 = _mm512_and_si512(_mm512_srli_epi16(ql0, 4), m4);
                let hlo0 = _mm512_slli_epi16(
                    _mm512_and_si512(_mm512_srlv_epi16(qhrep0, shift02), three),
                    4,
                );
                let hhi0 = _mm512_slli_epi16(
                    _mm512_and_si512(_mm512_srlv_epi16(qhrep0, shift46), three),
                    4,
                );
                let qv0 = _mm512_or_si512(qlo0, hlo0);
                let qv1 = _mm512_or_si512(qhi0, hhi0);

                // Half 1: columns 128..255.
                let ql1 = _mm512_loadu_si512(qlp.add(64) as *const __m512i);
                let qhrep1 =
                    _mm512_broadcast_i64x4(_mm256_loadu_si256(qhp.add(32) as *const __m256i));
                let qlo1 = _mm512_and_si512(ql1, m4);
                let qhi1 = _mm512_and_si512(_mm512_srli_epi16(ql1, 4), m4);
                let hlo1 = _mm512_slli_epi16(
                    _mm512_and_si512(_mm512_srlv_epi16(qhrep1, shift02), three),
                    4,
                );
                let hhi1 = _mm512_slli_epi16(
                    _mm512_and_si512(_mm512_srlv_epi16(qhrep1, shift46), three),
                    4,
                );
                let qv2 = _mm512_or_si512(qlo1, hlo1);
                let qv3 = _mm512_or_si512(qhi1, hhi1);

                let p0 = _mm512_maddubs_epi16(qv0, y0);
                let p1 = _mm512_maddubs_epi16(qv1, y1);
                let p2 = _mm512_maddubs_epi16(qv2, y2);
                let p3 = _mm512_maddubs_epi16(qv3, y3);
                let mut acc = _mm512_dpwssd_epi32(zero, p0, _mm512_permutexvar_epi16(sidx0, scz));
                acc = _mm512_dpwssd_epi32(acc, p1, _mm512_permutexvar_epi16(sidx1, scz));
                acc = _mm512_dpwssd_epi32(acc, p2, _mm512_permutexvar_epi16(sidx2, scz));
                acc = _mm512_dpwssd_epi32(acc, p3, _mm512_permutexvar_epi16(sidx3, scz));

                let lo = _mm512_castsi512_si256(acc);
                let hi = _mm512_extracti64x4_epi64(acc, 1);
                let acc8 = _mm256_add_epi32(lo, hi);
                let bias = _mm256_slli_epi32(_mm256_madd_epi16(bsv, sc16), 5);
                let sumi = hsum256_epi32(_mm256_sub_epi32(acc8, bias));

                let d = _mm_cvtss_f32(_mm512_castps512_ps128(_mm512_cvtph_ps(_mm256_set1_epi16(
                    xb.d as i16,
                )))) * yd;
                *fsum_p.add(rr) += d * sumi as f32;
            }
        }
        for rr in 0..group {
            out[rbase + rr] = *fsum_p.add(rr);
        }
        rbase += group;
    }
}
