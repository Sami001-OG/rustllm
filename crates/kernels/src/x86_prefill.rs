//! AVX-512 VNNI weight-stationary prefill tiles for raw Q4_K / Q6_K matrices.
//!
//! Each output row's weight block is decoded once and dotted against a tile of
//! 16, 8, or 4 activation tokens using `vpdpbusd`. Remaining tokens (1..3) use
//! the matching VNNI decode path. Requires AVX2+FMA+AVX512F/BW/VNNI (no DQ/VL).

#![cfg(target_arch = "x86_64")]

use crate::quant::*;
use core::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_i32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    _mm_cvtsi128_si32(s)
}

#[inline(always)]
fn q4_scales(block: &BlockQ4_K) -> ([i32; 8], [i32; 8]) {
    let mut sc = [0i32; 8];
    let mut mn = [0i32; 8];
    for s in 0..8 {
        let (a, m) = get_scale_min_k4(s, &block.scales);
        sc[s] = a as i32;
        mn[s] = m as i32;
    }
    (sc, mn)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn scale_pair_512(s0: i32, s1: i32) -> __m512i {
    _mm512_set_epi32(
        s1, s1, s1, s1, s1, s1, s1, s1, s0, s0, s0, s0, s0, s0, s0, s0,
    )
}

macro_rules! q4_step {
    ($acc:ident, $yptr:ident, $w:expr, $sv:expr, $zero:expr, $offset:expr) => {{
        let yv = _mm512_loadu_si512($yptr.add($offset) as *const __m512i);
        let p = _mm512_dpbusd_epi32($zero, $w, yv);
        $acc = _mm512_add_epi32($acc, _mm512_mullo_epi32(p, $sv));
    }};
}

macro_rules! q4_finish {
    ($acc:ident, $fsum:ident, $t:literal, $ybp:ident, $nb:expr,
     $dw:expr, $dminw:expr, $ones16:expr, $mnv:expr) => {{
        let yb = &*$ybp.add($t * $nb);
        let bsv = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
        let pair = _mm256_madd_epi16(bsv, $ones16);
        let minsum = hsum256_i32(_mm256_mullo_epi32(pair, $mnv));
        let sumi = _mm512_reduce_add_epi32($acc);
        let dx = yb.d;
        $fsum[$t] += $dw * dx * sumi as f32 - $dminw * dx * minsum as f32;
    }};
}

macro_rules! define_q4_tile {
    ($name:ident, $n:literal, $($acc:ident : $t:literal),+ $(,)?) => {
        #[inline]
        #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
        unsafe fn $name(
            xrow: *const BlockQ4_K,
            yp: *const BlockQ8_K,
            nb: usize,
            t0: usize,
            row: usize,
            out: *mut f32,
            out_stride: usize,
        ) {
            let zero = _mm512_setzero_si512();
            let m4 = _mm256_set1_epi8(0x0f);
            let ones16 = _mm256_set1_epi16(1);
            let ystep = nb * core::mem::size_of::<BlockQ8_K>();
            let mut fsum = [0.0f32; $n];
            for b in 0..nb {
                $(let mut $acc = zero;)+
                let xb = &*xrow.add(b);
                let dw = f16_to_f32(xb.d);
                let dminw = f16_to_f32(xb.dmin);
                let (sc, mn) = q4_scales(xb);
                let mnv = _mm256_loadu_si256(mn.as_ptr() as *const __m256i);
                let q8_base = core::ptr::addr_of!((*yp.add(t0 * nb + b)).qs).cast::<i8>();
                for chunk in 0..4 {
                    let q = _mm256_loadu_si256(
                        xb.qs.as_ptr().add(chunk * 32) as *const __m256i
                    );
                    let lo = _mm256_and_si256(q, m4);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                    let w = _mm512_inserti64x4(
                        _mm512_castsi256_si512(lo),
                        hi,
                        1,
                    );
                    let sv = scale_pair_512(sc[2 * chunk], sc[2 * chunk + 1]);
                    let yptr = q8_base.add(chunk * 64);
                    $(q4_step!($acc, yptr, w, sv, zero, $t * ystep);)+
                }
                let ybp = yp.add(t0 * nb + b);
                $(q4_finish!($acc, fsum, $t, ybp, nb, dw, dminw, ones16, mnv);)+
            }
            $(*out.add((t0 + $t) * out_stride + row) = fsum[$t];)+
        }
    };
}

macro_rules! q6_step {
    ($acc:ident, $yptr:ident, $wa:expr, $wb:expr, $sa:expr, $sb:expr,
     $zero:expr, $offset:expr) => {{
        let yv0 = _mm512_loadu_si512($yptr.add($offset) as *const __m512i);
        let p0 = _mm512_dpbusd_epi32($zero, $wa, yv0);
        $acc = _mm512_add_epi32($acc, _mm512_mullo_epi32(p0, $sa));
        let yv1 = _mm512_loadu_si512($yptr.add($offset + 64) as *const __m512i);
        let p1 = _mm512_dpbusd_epi32($zero, $wb, yv1);
        $acc = _mm512_add_epi32($acc, _mm512_mullo_epi32(p1, $sb));
    }};
}

macro_rules! q6_finish {
    ($acc:ident, $fsum:ident, $t:literal, $ybp:ident, $nb:expr,
     $dw:expr, $sc32:expr) => {{
        let yb = &*$ybp.add($t * $nb);
        let bsv16 = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
        let bsv32 = _mm512_cvtepi16_epi32(bsv16);
        let corr = _mm512_slli_epi32(_mm512_mullo_epi32(bsv32, $sc32), 5);
        let sumi = _mm512_reduce_add_epi32(_mm512_sub_epi32($acc, corr));
        $fsum[$t] += $dw * yb.d * sumi as f32;
    }};
}

macro_rules! define_q6_tile {
    ($name:ident, $n:literal, $($acc:ident : $t:literal),+ $(,)?) => {
        #[inline]
        #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
        unsafe fn $name(
            xrow: *const BlockQ6_K,
            yp: *const BlockQ8_K,
            nb: usize,
            t0: usize,
            row: usize,
            out: *mut f32,
            out_stride: usize,
        ) {
            let zero = _mm512_setzero_si512();
            let m4 = _mm512_set1_epi8(0x0f);
            let m3 = _mm256_set1_epi8(0x03);
            let idx_base = _mm512_set_epi32(
                3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0,
            );
            let ystep = nb * core::mem::size_of::<BlockQ8_K>();
            let mut fsum = [0.0f32; $n];
            for b in 0..nb {
                $(let mut $acc = zero;)+
                let xb = &*xrow.add(b);
                let dw = f16_to_f32(xb.d);
                let sc32 = _mm512_cvtepi8_epi32(_mm_loadu_si128(
                    xb.scales.as_ptr() as *const __m128i,
                ));
                let q8_base = core::ptr::addr_of!((*yp.add(t0 * nb + b)).qs).cast::<i8>();
                for half in 0..2usize {
                    let ql = _mm512_loadu_si512(
                        xb.ql.as_ptr().add(half * 64) as *const __m512i
                    );
                    let qh = _mm256_loadu_si256(
                        xb.qh.as_ptr().add(half * 32) as *const __m256i
                    );
                    let f0lo = _mm256_and_si256(qh, m3);
                    let f0hi = _mm256_and_si256(_mm256_srli_epi16(qh, 2), m3);
                    let f0 = _mm512_inserti64x4(
                        _mm512_castsi256_si512(f0lo),
                        f0hi,
                        1,
                    );
                    let w0 = _mm512_or_si512(
                        _mm512_and_si512(ql, m4),
                        _mm512_slli_epi16(f0, 4),
                    );
                    let f1lo = _mm256_and_si256(_mm256_srli_epi16(qh, 4), m3);
                    let f1hi = _mm256_and_si256(_mm256_srli_epi16(qh, 6), m3);
                    let f1 = _mm512_inserti64x4(
                        _mm512_castsi256_si512(f1lo),
                        f1hi,
                        1,
                    );
                    let w1 = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16(ql, 4), m4),
                        _mm512_slli_epi16(f1, 4),
                    );
                    let base = (half * 8) as i32;
                    let idx0 = _mm512_add_epi32(idx_base, _mm512_set1_epi32(base));
                    let idx1 = _mm512_add_epi32(
                        idx_base,
                        _mm512_set1_epi32(base + 4),
                    );
                    let sv0 = _mm512_permutexvar_epi32(idx0, sc32);
                    let sv1 = _mm512_permutexvar_epi32(idx1, sc32);
                    let yptr = q8_base.add(half * 128);
                    $(q6_step!($acc, yptr, w0, w1, sv0, sv1, zero, $t * ystep);)+
                }
                let ybp = yp.add(t0 * nb + b);
                $(q6_finish!($acc, fsum, $t, ybp, nb, dw, sc32);)+
            }
            $(*out.add((t0 + $t) * out_stride + row) = fsum[$t];)+
        }
    };
}

define_q4_tile!(q4_tile16, 16,
    a0:0, a1:1, a2:2, a3:3, a4:4, a5:5, a6:6, a7:7,
    a8:8, a9:9, a10:10, a11:11, a12:12, a13:13, a14:14, a15:15);
define_q4_tile!(q4_tile8, 8,
    a0:0, a1:1, a2:2, a3:3, a4:4, a5:5, a6:6, a7:7);
define_q4_tile!(q4_tile4, 4,
    a0:0, a1:1, a2:2, a3:3);

define_q6_tile!(q6_tile16, 16,
    a0:0, a1:1, a2:2, a3:3, a4:4, a5:5, a6:6, a7:7,
    a8:8, a9:9, a10:10, a11:11, a12:12, a13:13, a14:14, a15:15);
define_q6_tile!(q6_tile8, 8,
    a0:0, a1:1, a2:2, a3:3, a4:4, a5:5, a6:6, a7:7);
define_q6_tile!(q6_tile4, 4,
    a0:0, a1:1, a2:2, a3:3);

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemm_q4(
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
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut t0 = 0usize;
        while t0 + 16 <= batch {
            q4_tile16(xrow, yp, nb, t0, row, out, out_stride);
            t0 += 16;
        }
        if t0 + 8 <= batch {
            q4_tile8(xrow, yp, nb, t0, row, out, out_stride);
            t0 += 8;
        }
        if t0 + 4 <= batch {
            q4_tile4(xrow, yp, nb, t0, row, out, out_stride);
        }
    }
    for t in (batch & !3)..batch {
        let dst = core::slice::from_raw_parts_mut(out.add(t * out_stride), nrows);
        crate::x86_decode::gemv_q4(x, &y[t * nb..(t + 1) * nb], nb, dst);
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemm_q6(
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
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    for row in 0..nrows {
        let xrow = xp.add(row * nb);
        let mut t0 = 0usize;
        while t0 + 16 <= batch {
            q6_tile16(xrow, yp, nb, t0, row, out, out_stride);
            t0 += 16;
        }
        if t0 + 8 <= batch {
            q6_tile8(xrow, yp, nb, t0, row, out, out_stride);
            t0 += 8;
        }
        if t0 + 4 <= batch {
            q6_tile4(xrow, yp, nb, t0, row, out, out_stride);
        }
    }
    for t in (batch & !3)..batch {
        let dst = core::slice::from_raw_parts_mut(out.add(t * out_stride), nrows);
        crate::x86_decode::gemv_q6(x, &y[t * nb..(t + 1) * nb], nb, dst);
    }
}
