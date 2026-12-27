#![allow(dead_code)]
//! Eight-row interleaved Q4_K / Q6_K layouts for AVX-512 VNNI decode.
//!
//! The packed byte count equals `packed_bytes_for(Q4_K/Q6_K, rows, cols)`
//! when `rows` is a multiple of eight. Each output row occupies one of eight
//! lanes; scale metadata is pre-unpacked and activation vectors are broadcast
//! once per eight rows, eliminating horizontal reductions per block and row.

#![cfg(target_arch = "x86_64")]

use crate::quant::*;
use bytemuck::{Pod, Zeroable};

use core::arch::x86_64::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Q4Block {
    pub qs: [u8; 1024],
    pub meta: [u8; 160],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Q6Block {
    pub ql: [u8; 1024],
    pub qh: [u8; 512],
    pub scales: [u8; 128],
    pub d: [u16; 8],
}

unsafe impl Zeroable for Q4Block { fn zeroed() -> Self { unsafe { core::mem::zeroed() } } }
unsafe impl Pod for Q4Block {}
unsafe impl Zeroable for Q6Block { fn zeroed() -> Self { unsafe { core::mem::zeroed() } } }
unsafe impl Pod for Q6Block {}

const _: () = {
    assert!(core::mem::size_of::<Q4Block>() == 1184);
    assert!(core::mem::size_of::<Q6Block>() == 1680);
};

pub(crate) fn pack_q4(data: &[u8], nrows: usize, ncols: usize) -> Result<Vec<u8>, String> {
    if nrows == 0 || !nrows.is_multiple_of(8) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("x86 Q4_K packing needs non-zero rows multiple of 8 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(144)).ok_or("Q4_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q4_K raw length {} != {need}", data.len()));
    }
    let blocks = nrows / 8 * nb;
    let mut out: Vec<Q4Block> = Vec::new();
    out.try_reserve_exact(blocks).map_err(|_| "Q4_K packed allocation failed".to_string())?;
    out.resize(blocks, Q4Block::zeroed());
    for g in 0..nrows / 8 {
        for b in 0..nb {
            let dst = &mut out[g * nb + b];
            for r in 0..8 {
                let raw = &data[((g * 8 + r) * nb + b) * 144..][..144];
                dst.meta[r * 2..r * 2 + 2].copy_from_slice(&raw[0..2]);
                dst.meta[16 + r * 2..16 + r * 2 + 2].copy_from_slice(&raw[2..4]);
                let scales: &[u8; K_SCALE_SIZE] = raw[4..16].try_into().unwrap();
                for s in 0..8 {
                    let (sc, mn) = get_scale_min_k4(s, scales);
                    let off = (s / 2) * 16 + (s % 2) * 8 + r;
                    dst.meta[32 + off] = sc;
                    dst.meta[96 + off] = mn;
                }
                for c in 0..4 {
                    for j in 0..4 {
                        let src = 16 + c * 32 + j * 8;
                        let off = ((c * 4 + j) * 64) + r * 8;
                        dst.qs[off..off + 8].copy_from_slice(&raw[src..src + 8]);
                    }
                }
            }
        }
    }
    Ok(bytemuck::cast_slice(&out).to_vec())
}

pub(crate) fn pack_q6(data: &[u8], nrows: usize, ncols: usize) -> Result<Vec<u8>, String> {
    if nrows == 0 || !nrows.is_multiple_of(8) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("x86 Q6_K packing needs non-zero rows multiple of 8 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(210)).ok_or("Q6_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q6_K raw length {} != {need}", data.len()));
    }
    let blocks = nrows / 8 * nb;
    let mut out: Vec<Q6Block> = Vec::new();
    out.try_reserve_exact(blocks).map_err(|_| "Q6_K packed allocation failed".to_string())?;
    out.resize(blocks, Q6Block::zeroed());
    for g in 0..nrows / 8 {
        for b in 0..nb {
            let dst = &mut out[g * nb + b];
            for r in 0..8 {
                let raw = &data[((g * 8 + r) * nb + b) * 210..][..210];
                for chunk in 0..16 {
                    let off = chunk * 64 + r * 8;
                    dst.ql[off..off + 8].copy_from_slice(&raw[chunk * 8..chunk * 8 + 8]);
                }
                for chunk in 0..8 {
                    let off = chunk * 64 + r * 8;
                    dst.qh[off..off + 8].copy_from_slice(&raw[128 + chunk * 8..128 + chunk * 8 + 8]);
                }
                for s in 0..16 {
                    dst.scales[s * 8 + r] = raw[192 + s] as u8;
                }
                dst.d[r] = u16::from_le_bytes([raw[208], raw[209]]);
            }
        }
    }
    Ok(bytemuck::cast_slice(&out).to_vec())
}

#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn dup8(v: __m256) -> __m512 {
    _mm512_permutexvar_ps(
        _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0),
        _mm512_castps256_ps512(v),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn dup8_i32(v: __m256i) -> __m512i {
    _mm512_permutexvar_epi32(
        _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0),
        _mm512_castsi256_si512(v),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn swap_pairs(v: __m512i) -> __m512i {
    _mm512_permutexvar_epi32(
        _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1),
        v,
    )
}

#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn cvt8_half(p: *const u16) -> __m512 {
    dup8(_mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i)))
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q4(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    let blocks: &[Q4Block] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm512_set1_epi8(0x0f);
    for g in 0..groups {
        let mut fsum = _mm512_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let dy = yb.d;
            let mut total = _mm512_setzero_si512();
            let mut minsum = _mm256_setzero_si256();
            for c in 0..4 {
                let mut lo = _mm512_setzero_si512();
                let mut hi = _mm512_setzero_si512();
                let qbase = blk.qs.as_ptr().add(c * 256);
                let ybase = yb.qs.as_ptr().add(c * 64);
                for j in 0..4 {
                    let q = _mm512_loadu_si512(qbase.add(j * 64) as *const __m512i);
                    let wlo = _mm512_and_si512(q, m4);
                    let whi = _mm512_and_si512(_mm512_srli_epi16(q, 4), m4);
                    let ylo = _mm512_set1_epi64(ybase.add(j * 8).cast::<i64>().read_unaligned());
                    let yhi = _mm512_set1_epi64(ybase.add(32 + j * 8).cast::<i64>().read_unaligned());
                    lo = _mm512_dpbusd_epi32(lo, wlo, ylo);
                    hi = _mm512_dpbusd_epi32(hi, whi, yhi);
                }
                let meta = blk.meta.as_ptr();
                let sc_lo = dup8_i32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    meta.add(32 + c * 16) as *const __m128i,
                )));
                let sc_hi = dup8_i32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    meta.add(40 + c * 16) as *const __m128i,
                )));
                total = _mm512_add_epi32(total, _mm512_mullo_epi32(lo, sc_lo));
                total = _mm512_add_epi32(total, _mm512_mullo_epi32(hi, sc_hi));
                let mn_lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(meta.add(96 + c * 16) as *const __m128i));
                let mn_hi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(meta.add(104 + c * 16) as *const __m128i));
                let p0 = yb.bsums[4 * c] as i32 + yb.bsums[4 * c + 1] as i32;
                let p1 = yb.bsums[4 * c + 2] as i32 + yb.bsums[4 * c + 3] as i32;
                minsum = _mm256_add_epi32(minsum, _mm256_mullo_epi32(mn_lo, _mm256_set1_epi32(p0)));
                minsum = _mm256_add_epi32(minsum, _mm256_mullo_epi32(mn_hi, _mm256_set1_epi32(p1)));
            }
            let folded = _mm512_add_epi32(total, swap_pairs(total));
            let d = cvt8_half(blk.meta.as_ptr().cast::<u16>());
            let dmin = cvt8_half(blk.meta.as_ptr().add(16).cast::<u16>());
            let scale = _mm512_mul_ps(d, _mm512_set1_ps(dy));
            let mscale = _mm512_mul_ps(dmin, _mm512_set1_ps(dy));
            let sumf = _mm512_mul_ps(_mm512_cvtepi32_ps(folded), scale);
            let minf = dup8(_mm256_cvtepi32_ps(minsum));
            fsum = _mm512_add_ps(fsum, _mm512_sub_ps(sumf, _mm512_mul_ps(minf, mscale)));
        }
        let values: [f32; 16] = core::mem::transmute(fsum);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = values[2 * r];
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q6(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    let blocks: &[Q6Block] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm512_set1_epi8(0x0f);
    let m3 = _mm512_set1_epi8(0x03);
    let zero = _mm512_setzero_si512();
    for g in 0..groups {
        let mut fsum = _mm512_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let mut total = zero;
            for h in 0..2usize {
                for jp in 0..2usize {
                    let mut dots = [zero; 4];
                    for hh in 0..2usize {
                        let j = jp * 2 + hh;
                        let qh = _mm512_loadu_si512(
                            blk.qh.as_ptr().add((h * 4 + j) * 64) as *const __m512i,
                        );
                        let ql0 = _mm512_loadu_si512(
                            blk.ql.as_ptr().add((h * 8 + j) * 64) as *const __m512i,
                        );
                        let ql1 = _mm512_loadu_si512(
                            blk.ql.as_ptr().add((h * 8 + 4 + j) * 64) as *const __m512i,
                        );
                        let b0 = _mm512_slli_epi16(_mm512_and_si512(qh, m3), 4);
                        let b2 = _mm512_slli_epi16(
                            _mm512_and_si512(_mm512_srli_epi16(qh, 2), m3),
                            4,
                        );
                        let b4 = _mm512_slli_epi16(
                            _mm512_and_si512(_mm512_srli_epi16(qh, 4), m3),
                            4,
                        );
                        let b6 = _mm512_slli_epi16(
                            _mm512_and_si512(_mm512_srli_epi16(qh, 6), m3),
                            4,
                        );
                        let q1 = _mm512_or_si512(_mm512_and_si512(ql0, m4), b0);
                        let q3 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16(ql0, 4), m4),
                            b4,
                        );
                        let q2 = _mm512_or_si512(_mm512_and_si512(ql1, m4), b2);
                        let q4 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16(ql1, 4), m4),
                            b6,
                        );
                        let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                        dots[0] = _mm512_dpbusd_epi32(
                            dots[0],
                            q1,
                            _mm512_set1_epi64(yp.cast::<i64>().read_unaligned()),
                        );
                        dots[1] = _mm512_dpbusd_epi32(
                            dots[1],
                            q2,
                            _mm512_set1_epi64(yp.add(32).cast::<i64>().read_unaligned()),
                        );
                        dots[2] = _mm512_dpbusd_epi32(
                            dots[2],
                            q3,
                            _mm512_set1_epi64(yp.add(64).cast::<i64>().read_unaligned()),
                        );
                        dots[3] = _mm512_dpbusd_epi32(
                            dots[3],
                            q4,
                            _mm512_set1_epi64(yp.add(96).cast::<i64>().read_unaligned()),
                        );
                    }
                    for k in 0..4usize {
                        let s = h * 8 + k * 2 + jp;
                        let dot = _mm512_mask_sub_epi32(
                            dots[k],
                            0x5555,
                            dots[k],
                            _mm512_set1_epi32(32 * yb.bsums[s] as i32),
                        );
                        let sc = dup8_i32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            blk.scales.as_ptr().add(s * 8) as *const __m128i,
                        )));
                        total = _mm512_add_epi32(total, _mm512_mullo_epi32(dot, sc));
                    }
                }
            }
            let folded = _mm512_add_epi32(total, swap_pairs(total));
            let d = cvt8_half(blk.d.as_ptr());
            let scale = _mm512_mul_ps(d, _mm512_set1_ps(yb.d));
            fsum = _mm512_add_ps(fsum, _mm512_mul_ps(_mm512_cvtepi32_ps(folded), scale));
        }
        let values: [f32; 16] = core::mem::transmute(fsum);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = values[2 * r];
        }
    }
}
