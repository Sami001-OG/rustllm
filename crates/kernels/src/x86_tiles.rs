//! One output token per VNNI dword lane. Transpose the shared activations once
//! before distributing output rows, avoiding all horizontal block reductions.
use crate::quant::*;
use core::arch::x86_64::*;

#[repr(C, align(64))]
#[derive(Clone, Copy, bytemuck::Zeroable)]
pub(crate) struct Tile {
    qs: [[i32; 16]; 64],
    sums: [[i16; 16]; 16],
    d: [f32; 16],
}

pub fn pack(src: &[BlockQ8_K], nb: usize, dst: &mut [Tile]) {
    for (group, tiles) in dst.chunks_exact_mut(nb).enumerate() {
        for (b, tile) in tiles.iter_mut().enumerate() {
            for t in 0..16 {
                let v = &src[(group * 16 + t) * nb + b];
                tile.d[t] = v.d;
                for j in 0..16 {
                    tile.sums[j][t] = v.bsums[j];
                }
                for j in 0..64 {
                    tile.qs[j][t] =
                        unsafe { v.qs.as_ptr().add(j * 4).cast::<i32>().read_unaligned() };
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block4_pair(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    y: &Tile,
) -> (__m512, __m512) {
    let zero = _mm512_setzero_si512();
    let (mut total0, mut total1) = (zero, zero);
    let (mut mins0, mut mins1) = (zero, zero);
    for c in 0..4 {
        let (mut lo0, mut lo1, mut hi0, mut hi1) = (zero, zero, zero, zero);
        for j in 0..8 {
            let a = _mm512_load_si512(y.qs[c * 16 + j].as_ptr().cast());
            let b = _mm512_load_si512(y.qs[c * 16 + 8 + j].as_ptr().cast());
            let q0 = x0.qs.as_ptr().add(c * 32 + j * 4).cast::<i32>().read_unaligned();
            lo0 = _mm512_dpbusd_epi32(lo0, _mm512_set1_epi32(q0 & 0x0f0f0f0f), a);
            hi0 = _mm512_dpbusd_epi32(hi0, _mm512_set1_epi32((q0 >> 4) & 0x0f0f0f0f), b);
            let q1 = x1.qs.as_ptr().add(c * 32 + j * 4).cast::<i32>().read_unaligned();
            lo1 = _mm512_dpbusd_epi32(lo1, _mm512_set1_epi32(q1 & 0x0f0f0f0f), a);
            hi1 = _mm512_dpbusd_epi32(hi1, _mm512_set1_epi32((q1 >> 4) & 0x0f0f0f0f), b);
        }
        macro_rules! apply {
            ($d0:expr, $d1:expr, $s:expr) => {{
                let s = $s;
                let sa = _mm256_load_si256(y.sums[2 * s].as_ptr().cast());
                let sb = _mm256_load_si256(y.sums[2 * s + 1].as_ptr().cast());
                let sum = _mm512_cvtepi16_epi32(_mm256_add_epi16(sa, sb));
                let (sc0, mn0) = get_scale_min_k4(s, &x0.scales);
                let (sc1, mn1) = get_scale_min_k4(s, &x1.scales);
                total0 = _mm512_add_epi32(total0, _mm512_mullo_epi32($d0, _mm512_set1_epi32(sc0 as i32)));
                total1 = _mm512_add_epi32(total1, _mm512_mullo_epi32($d1, _mm512_set1_epi32(sc1 as i32)));
                mins0 = _mm512_add_epi32(mins0, _mm512_mullo_epi32(sum, _mm512_set1_epi32(mn0 as i32)));
                mins1 = _mm512_add_epi32(mins1, _mm512_mullo_epi32(sum, _mm512_set1_epi32(mn1 as i32)));
            }};
        }
        apply!(lo0, lo1, 2 * c);
        apply!(hi0, hi1, 2 * c + 1);
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let out0 = _mm512_sub_ps(
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x0.d))), _mm512_cvtepi32_ps(total0)),
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x0.dmin))), _mm512_cvtepi32_ps(mins0)),
    );
    let out1 = _mm512_sub_ps(
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x1.d))), _mm512_cvtepi32_ps(total1)),
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x1.dmin))), _mm512_cvtepi32_ps(mins1)),
    );
    (out0, out1)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block4_quad(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    x2: &BlockQ4_K,
    x3: &BlockQ4_K,
    y: &Tile,
) -> (__m512, __m512, __m512, __m512) {
    let zero = _mm512_setzero_si512();
    let m4 = _mm256_set1_epi8(0x0f);
    let mut planes = [[0u32; 64]; 4];
    let xs = [x0, x1, x2, x3];
    for r in 0..4usize {
        for c in 0..4usize {
            let raw = _mm256_loadu_si256(xs[r].qs.as_ptr().add(c * 32).cast());
            let lo = _mm256_and_si256(raw, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            let dst = planes[r].as_mut_ptr().add(c * 16);
            _mm256_storeu_si256(dst.cast(), lo);
            _mm256_storeu_si256(dst.add(8).cast(), hi);
        }
    }
    let (mut total0, mut total1, mut total2, mut total3) = (zero, zero, zero, zero);
    let (mut mins0, mut mins1, mut mins2, mut mins3) = (zero, zero, zero, zero);
    for s in 0..8usize {
        let sa = _mm256_load_si256(y.sums[2 * s].as_ptr().cast());
        let sb = _mm256_load_si256(y.sums[2 * s + 1].as_ptr().cast());
        let sum = _mm512_cvtepi16_epi32(_mm256_add_epi16(sa, sb));
        let (mut d0, mut d1, mut d2, mut d3) = (zero, zero, zero, zero);
        for jj in 0..8usize {
            let idx = s * 8 + jj;
            let a = _mm512_load_si512(y.qs[idx].as_ptr().cast());
            d0 = _mm512_dpbusd_epi32(d0, _mm512_set1_epi32(planes[0][idx] as i32), a);
            d1 = _mm512_dpbusd_epi32(d1, _mm512_set1_epi32(planes[1][idx] as i32), a);
            d2 = _mm512_dpbusd_epi32(d2, _mm512_set1_epi32(planes[2][idx] as i32), a);
            d3 = _mm512_dpbusd_epi32(d3, _mm512_set1_epi32(planes[3][idx] as i32), a);
        }
        let (sc0, mn0) = get_scale_min_k4(s, &x0.scales);
        let (sc1, mn1) = get_scale_min_k4(s, &x1.scales);
        let (sc2, mn2) = get_scale_min_k4(s, &x2.scales);
        let (sc3, mn3) = get_scale_min_k4(s, &x3.scales);
        total0 = _mm512_add_epi32(total0, _mm512_mullo_epi32(d0, _mm512_set1_epi32(sc0 as i32)));
        total1 = _mm512_add_epi32(total1, _mm512_mullo_epi32(d1, _mm512_set1_epi32(sc1 as i32)));
        total2 = _mm512_add_epi32(total2, _mm512_mullo_epi32(d2, _mm512_set1_epi32(sc2 as i32)));
        total3 = _mm512_add_epi32(total3, _mm512_mullo_epi32(d3, _mm512_set1_epi32(sc3 as i32)));
        mins0 = _mm512_add_epi32(mins0, _mm512_mullo_epi32(sum, _mm512_set1_epi32(mn0 as i32)));
        mins1 = _mm512_add_epi32(mins1, _mm512_mullo_epi32(sum, _mm512_set1_epi32(mn1 as i32)));
        mins2 = _mm512_add_epi32(mins2, _mm512_mullo_epi32(sum, _mm512_set1_epi32(mn2 as i32)));
        mins3 = _mm512_add_epi32(mins3, _mm512_mullo_epi32(sum, _mm512_set1_epi32(mn3 as i32)));
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let out0 = _mm512_sub_ps(
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x0.d))), _mm512_cvtepi32_ps(total0)),
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x0.dmin))), _mm512_cvtepi32_ps(mins0)),
    );
    let out1 = _mm512_sub_ps(
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x1.d))), _mm512_cvtepi32_ps(total1)),
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x1.dmin))), _mm512_cvtepi32_ps(mins1)),
    );
    let out2 = _mm512_sub_ps(
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x2.d))), _mm512_cvtepi32_ps(total2)),
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x2.dmin))), _mm512_cvtepi32_ps(mins2)),
    );
    let out3 = _mm512_sub_ps(
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x3.d))), _mm512_cvtepi32_ps(total3)),
        _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x3.dmin))), _mm512_cvtepi32_ps(mins3)),
    );
    (out0, out1, out2, out3)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block4(x: &BlockQ4_K, y: &Tile, meta: *const u8, row: usize) -> __m512 {
    let zero = _mm512_setzero_si512();
    let mut total = zero;
    let mut mins = zero;
    let _ = (meta, row);
    for c in 0..4 {
        let mut lo = zero;
        let mut hi = zero;
        for j in 0..8 {
            let q =
                x.qs.as_ptr()
                    .add(c * 32 + j * 4)
                    .cast::<i32>()
                    .read_unaligned();
            let a = _mm512_load_si512(y.qs[c * 16 + j].as_ptr().cast());
            let b = _mm512_load_si512(y.qs[c * 16 + 8 + j].as_ptr().cast());
            lo = _mm512_dpbusd_epi32(lo, _mm512_set1_epi32(q & 0x0f0f0f0f), a);
            hi = _mm512_dpbusd_epi32(hi, _mm512_set1_epi32((q >> 4) & 0x0f0f0f0f), b);
        }
        for (i, dot) in [lo, hi].into_iter().enumerate() {
            let s = 2 * c + i;
            let (scale, min) = get_scale_min_k4(s, &x.scales);
            let a = _mm256_load_si256(y.sums[2 * s].as_ptr().cast());
            let b = _mm256_load_si256(y.sums[2 * s + 1].as_ptr().cast());
            let sum = _mm512_cvtepi16_epi32(_mm256_add_epi16(a, b));
            mins = _mm512_add_epi32(mins, _mm512_mullo_epi32(sum, _mm512_set1_epi32(min as i32)));
            total = _mm512_add_epi32(total, _mm512_mullo_epi32(dot, _mm512_set1_epi32(scale as i32)));
        }
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let (dw, dminw) = (f16_to_f32(x.d), f16_to_f32(x.dmin));
    let scale = _mm512_mul_ps(d, _mm512_set1_ps(dw));
    let min = _mm512_mul_ps(d, _mm512_set1_ps(dminw));
    _mm512_sub_ps(
        _mm512_mul_ps(scale, _mm512_cvtepi32_ps(total)),
        _mm512_mul_ps(min, _mm512_cvtepi32_ps(mins)),
    )
}

macro_rules! kernel {
    ($name:ident, $ty:ty, $block:ident) => {
        #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
        pub unsafe fn $name(
            x: &[$ty],
            tiles: &[Tile],
            nb: usize,
            rows: usize,
            out: *mut f32,
            stride: usize,
            x86_rows: &[u8],
        ) -> usize {
            let _ = x86_rows;
            for (g, tile) in tiles.chunks_exact(nb).enumerate() {
                let mut r = 0usize;
                while r + 4 <= rows {
                    let mut s0 = _mm512_setzero_ps();
                    let mut s1 = _mm512_setzero_ps();
                    let mut s2 = _mm512_setzero_ps();
                    let mut s3 = _mm512_setzero_ps();
                    for b in 0..nb {
                        let (a, c, e, f) = block4_quad(
                            x.get_unchecked(r * nb + b),
                            x.get_unchecked((r + 1) * nb + b),
                            x.get_unchecked((r + 2) * nb + b),
                            x.get_unchecked((r + 3) * nb + b),
                            tile.get_unchecked(b),
                        );
                        s0 = _mm512_add_ps(s0, a);
                        s1 = _mm512_add_ps(s1, c);
                        s2 = _mm512_add_ps(s2, e);
                        s3 = _mm512_add_ps(s3, f);
                    }
                    let v0: [f32; 16] = core::mem::transmute(s0);
                    let v1: [f32; 16] = core::mem::transmute(s1);
                    let v2: [f32; 16] = core::mem::transmute(s2);
                    let v3: [f32; 16] = core::mem::transmute(s3);
                    for t in 0..16 {
                        let base = out.add((g * 16 + t) * stride + r);
                        *base = v0[t];
                        *base.add(1) = v1[t];
                        *base.add(2) = v2[t];
                        *base.add(3) = v3[t];
                    }
                    r += 4;
                }
                while r + 2 <= rows {
                    let mut s0 = _mm512_setzero_ps();
                    let mut s1 = _mm512_setzero_ps();
                    for b in 0..nb {
                        let (a, c) = block4_pair(
                            x.get_unchecked(r * nb + b),
                            x.get_unchecked((r + 1) * nb + b),
                            tile.get_unchecked(b),
                        );
                        s0 = _mm512_add_ps(s0, a);
                        s1 = _mm512_add_ps(s1, c);
                    }
                    let v0: [f32; 16] = core::mem::transmute(s0);
                    let v1: [f32; 16] = core::mem::transmute(s1);
                    for t in 0..16 {
                        let base = out.add((g * 16 + t) * stride + r);
                        *base = v0[t];
                        *base.add(1) = v1[t];
                    }
                    r += 2;
                }
                while r < rows {
                    let mut sum = _mm512_setzero_ps();
                    for b in 0..nb {
                        sum = _mm512_add_ps(
                            sum,
                            $block(x.get_unchecked(r * nb + b), tile.get_unchecked(b), core::ptr::null(), 0),
                        );
                    }
                    let values: [f32; 16] = core::mem::transmute(sum);
                    for t in 0..16 {
                        *out.add((g * 16 + t) * stride + r) = values[t];
                    }
                    r += 1;
                }
            }
            tiles.len() / nb * 16
        }
    };
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block6(
    x: &BlockQ6_K,
    y: &Tile,
    _meta: *const u8,
    _row: usize,
) -> __m512 {
    let zero = _mm512_setzero_si512();
    let m4 = _mm512_set1_epi8(0x0f);
    let three = _mm512_set1_epi8(0x03);
    let mut total = zero;
    let ql = x.ql.as_ptr();
    let qh = x.qh.as_ptr();
    macro_rules! plane {
        ($qv:expr, $p:expr) => {{
            let qv: __m512i = $qv;
            let p: usize = $p;
            for q in 0..4usize {
                let s = p * 4 + q;
                let sum = _mm512_cvtepi16_epi32(_mm256_load_si256(y.sums[s].as_ptr().cast()));
                let mut dot = _mm512_sub_epi32(zero, _mm512_slli_epi32(sum, 5));
                for jj in 0..4usize {
                    let w = _mm512_permutexvar_epi32(
                        _mm512_set1_epi32((q * 4 + jj) as i32),
                        qv,
                    );
                    let a = _mm512_load_si512(y.qs[p * 16 + q * 4 + jj].as_ptr().cast());
                    dot = _mm512_dpbusd_epi32(dot, w, a);
                }
                total = _mm512_add_epi32(
                    total,
                    _mm512_mullo_epi32(dot, _mm512_set1_epi32(x.scales[s] as i32)),
                );
            }
        }};
    }
    for half in 0..2usize {
        let ql0 = _mm512_loadu_si512(ql.add(half * 64) as *const __m512i);
        let qhrep = _mm512_broadcast_i64x4(_mm256_loadu_si256(qh.add(half * 32) as *const __m256i));
        let qlo = _mm512_and_si512(ql0, m4);
        let qhi = _mm512_and_si512(_mm512_srli_epi16(ql0, 4), m4);
        let hlo = _mm512_slli_epi16(
            _mm512_and_si512(
                _mm512_mask_blend_epi64(0xf0, qhrep, _mm512_srli_epi16(qhrep, 2)),
                three,
            ),
            4,
        );
        let hhi = _mm512_slli_epi16(
            _mm512_and_si512(
                _mm512_mask_blend_epi64(0xf0, _mm512_srli_epi16(qhrep, 4), _mm512_srli_epi16(qhrep, 6)),
                three,
            ),
            4,
        );
        plane!(_mm512_or_si512(qlo, hlo), half * 2);
        plane!(_mm512_or_si512(qhi, hhi), half * 2 + 1);
    }
    let d = _mm512_mul_ps(
        _mm512_load_ps(y.d.as_ptr()),
        _mm512_set1_ps(f16_to_f32(x.d)),
    );
    _mm512_mul_ps(d, _mm512_cvtepi32_ps(total))
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block6_pair(x0: &BlockQ6_K, x1: &BlockQ6_K, y: &Tile) -> (__m512, __m512) {
    let zero = _mm512_setzero_si512();
    let m4 = _mm512_set1_epi8(0x0f);
    let three = _mm512_set1_epi8(0x03);
    let mut total0 = zero;
    let mut total1 = zero;
    macro_rules! plane_pair {
        ($a:expr, $b:expr, $p:expr) => {{
            let qa: __m512i = $a;
            let qb: __m512i = $b;
            let p: usize = $p;
            for q in 0..4usize {
                let s = p * 4 + q;
                let sum = _mm512_cvtepi16_epi32(_mm256_load_si256(y.sums[s].as_ptr().cast()));
                let neg = _mm512_sub_epi32(zero, _mm512_slli_epi32(sum, 5));
                let mut d0 = neg;
                let mut d1 = neg;
                for jj in 0..4usize {
                    let idx = _mm512_set1_epi32((q * 4 + jj) as i32);
                    let w0 = _mm512_permutexvar_epi32(idx, qa);
                    let w1 = _mm512_permutexvar_epi32(idx, qb);
                    let a = _mm512_load_si512(y.qs[p * 16 + q * 4 + jj].as_ptr().cast());
                    d0 = _mm512_dpbusd_epi32(d0, w0, a);
                    d1 = _mm512_dpbusd_epi32(d1, w1, a);
                }
                total0 = _mm512_add_epi32(total0, _mm512_mullo_epi32(d0, _mm512_set1_epi32(x0.scales[s] as i32)));
                total1 = _mm512_add_epi32(total1, _mm512_mullo_epi32(d1, _mm512_set1_epi32(x1.scales[s] as i32)));
            }
        }};
    }
    for half in 0..2usize {
        let qlo0 = _mm512_loadu_si512(x0.ql.as_ptr().add(half * 64) as *const __m512i);
        let qh0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(x0.qh.as_ptr().add(half * 32) as *const __m256i));
        let qlo1 = _mm512_loadu_si512(x1.ql.as_ptr().add(half * 64) as *const __m512i);
        let qh1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(x1.qh.as_ptr().add(half * 32) as *const __m256i));
        macro_rules! decode_planes {
            ($ql:expr, $qh:expr) => {{
                let ql: __m512i = $ql;
                let qh: __m512i = $qh;
                let l0 = _mm512_and_si512(ql, m4);
                let l1 = _mm512_and_si512(_mm512_srli_epi16(ql, 4), m4);
                let h0 = _mm512_slli_epi16(
                    _mm512_and_si512(_mm512_mask_blend_epi64(0xf0, qh, _mm512_srli_epi16(qh, 2)), three),
                    4,
                );
                let h1 = _mm512_slli_epi16(
                    _mm512_and_si512(
                        _mm512_mask_blend_epi64(0xf0, _mm512_srli_epi16(qh, 4), _mm512_srli_epi16(qh, 6)),
                        three,
                    ),
                    4,
                );
                (_mm512_or_si512(l0, h0), _mm512_or_si512(l1, h1))
            }};
        }
        let (p00, p01) = decode_planes!(qlo0, qh0);
        let (p10, p11) = decode_planes!(qlo1, qh1);
        plane_pair!(p00, p10, half * 2);
        plane_pair!(p01, p11, half * 2 + 1);
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let out0 = _mm512_mul_ps(
        _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x0.d))),
        _mm512_cvtepi32_ps(total0),
    );
    let out1 = _mm512_mul_ps(
        _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x1.d))),
        _mm512_cvtepi32_ps(total1),
    );
    (out0, out1)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block6_quad(
    x0: &BlockQ6_K,
    x1: &BlockQ6_K,
    x2: &BlockQ6_K,
    x3: &BlockQ6_K,
    y: &Tile,
) -> (__m512, __m512, __m512, __m512) {
    let zero = _mm512_setzero_si512();
    let m4 = _mm512_set1_epi8(0x0f);
    let three = _mm512_set1_epi8(0x03);
    let mut planes = [[0u32; 64]; 4];
    macro_rules! decode_planes {
        ($x:expr, $half:expr) => {{
            let x: &BlockQ6_K = $x;
            let half: usize = $half;
            let ql = _mm512_loadu_si512(x.ql.as_ptr().add(half * 64).cast());
            let qh = _mm512_broadcast_i64x4(_mm256_loadu_si256(x.qh.as_ptr().add(half * 32).cast()));
            let l0 = _mm512_and_si512(ql, m4);
            let l1 = _mm512_and_si512(_mm512_srli_epi16(ql, 4), m4);
            let h0 = _mm512_slli_epi16(
                _mm512_and_si512(_mm512_mask_blend_epi64(0xf0, qh, _mm512_srli_epi16(qh, 2)), three),
                4,
            );
            let h1 = _mm512_slli_epi16(
                _mm512_and_si512(
                    _mm512_mask_blend_epi64(0xf0, _mm512_srli_epi16(qh, 4), _mm512_srli_epi16(qh, 6)),
                    three,
                ),
                4,
            );
            (_mm512_or_si512(l0, h0), _mm512_or_si512(l1, h1))
        }};
    }
    let xs = [x0, x1, x2, x3];
    for half in 0..2usize {
        for r in 0..4usize {
            let (p0, p1) = decode_planes!(xs[r], half);
            _mm512_storeu_si512(planes[r].as_mut_ptr().add(half * 32) as *mut __m512i, p0);
            _mm512_storeu_si512(planes[r].as_mut_ptr().add(half * 32 + 16) as *mut __m512i, p1);
        }
    }
    let (mut total0, mut total1, mut total2, mut total3) = (zero, zero, zero, zero);
    for p in 0..4usize {
        for q in 0..4usize {
            let s = p * 4 + q;
            let sum = _mm512_cvtepi16_epi32(_mm256_load_si256(y.sums[s].as_ptr().cast()));
            let neg = _mm512_sub_epi32(zero, _mm512_slli_epi32(sum, 5));
            let (mut d0, mut d1, mut d2, mut d3) = (neg, neg, neg, neg);
            for jj in 0..4usize {
                let a = _mm512_load_si512(y.qs[p * 16 + q * 4 + jj].as_ptr().cast());
                let idx = p * 16 + q * 4 + jj;
                d0 = _mm512_dpbusd_epi32(d0, _mm512_set1_epi32(planes[0][idx] as i32), a);
                d1 = _mm512_dpbusd_epi32(d1, _mm512_set1_epi32(planes[1][idx] as i32), a);
                d2 = _mm512_dpbusd_epi32(d2, _mm512_set1_epi32(planes[2][idx] as i32), a);
                d3 = _mm512_dpbusd_epi32(d3, _mm512_set1_epi32(planes[3][idx] as i32), a);
            }
            total0 = _mm512_add_epi32(total0, _mm512_mullo_epi32(d0, _mm512_set1_epi32(x0.scales[s] as i32)));
            total1 = _mm512_add_epi32(total1, _mm512_mullo_epi32(d1, _mm512_set1_epi32(x1.scales[s] as i32)));
            total2 = _mm512_add_epi32(total2, _mm512_mullo_epi32(d2, _mm512_set1_epi32(x2.scales[s] as i32)));
            total3 = _mm512_add_epi32(total3, _mm512_mullo_epi32(d3, _mm512_set1_epi32(x3.scales[s] as i32)));
        }
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let out0 = _mm512_mul_ps(
        _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x0.d))),
        _mm512_cvtepi32_ps(total0),
    );
    let out1 = _mm512_mul_ps(
        _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x1.d))),
        _mm512_cvtepi32_ps(total1),
    );
    let out2 = _mm512_mul_ps(
        _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x2.d))),
        _mm512_cvtepi32_ps(total2),
    );
    let out3 = _mm512_mul_ps(
        _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x3.d))),
        _mm512_cvtepi32_ps(total3),
    );
    (out0, out1, out2, out3)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
pub unsafe fn q6(
    x: &[BlockQ6_K],
    tiles: &[Tile],
    nb: usize,
    rows: usize,
    out: *mut f32,
    stride: usize,
    _x86_rows: &[u8],
) -> usize {
    for (g, tile) in tiles.chunks_exact(nb).enumerate() {
        let mut r = 0usize;
        while r + 4 <= rows {
            let mut s0 = _mm512_setzero_ps();
            let mut s1 = _mm512_setzero_ps();
            let mut s2 = _mm512_setzero_ps();
            let mut s3 = _mm512_setzero_ps();
            for b in 0..nb {
                let (a, c, e, f) = block6_quad(
                    x.get_unchecked(r * nb + b),
                    x.get_unchecked((r + 1) * nb + b),
                    x.get_unchecked((r + 2) * nb + b),
                    x.get_unchecked((r + 3) * nb + b),
                    tile.get_unchecked(b),
                );
                s0 = _mm512_add_ps(s0, a);
                s1 = _mm512_add_ps(s1, c);
                s2 = _mm512_add_ps(s2, e);
                s3 = _mm512_add_ps(s3, f);
            }
            let v0: [f32; 16] = core::mem::transmute(s0);
            let v1: [f32; 16] = core::mem::transmute(s1);
            let v2: [f32; 16] = core::mem::transmute(s2);
            let v3: [f32; 16] = core::mem::transmute(s3);
            for t in 0..16 {
                let base = out.add((g * 16 + t) * stride + r);
                *base = v0[t];
                *base.add(1) = v1[t];
                *base.add(2) = v2[t];
                *base.add(3) = v3[t];
            }
            r += 4;
        }
        while r + 2 <= rows {
            let mut s0 = _mm512_setzero_ps();
            let mut s1 = _mm512_setzero_ps();
            for b in 0..nb {
                let (a, c) = block6_pair(
                    x.get_unchecked(r * nb + b),
                    x.get_unchecked((r + 1) * nb + b),
                    tile.get_unchecked(b),
                );
                s0 = _mm512_add_ps(s0, a);
                s1 = _mm512_add_ps(s1, c);
            }
            let v0: [f32; 16] = core::mem::transmute(s0);
            let v1: [f32; 16] = core::mem::transmute(s1);
            for t in 0..16 {
                let base = out.add((g * 16 + t) * stride + r);
                *base = v0[t];
                *base.add(1) = v1[t];
            }
            r += 2;
        }
        while r < rows {
            let mut sum = _mm512_setzero_ps();
            for b in 0..nb {
                sum = _mm512_add_ps(sum, block6(x.get_unchecked(r * nb + b), tile.get_unchecked(b), core::ptr::null(), 0));
            }
            let values: [f32; 16] = core::mem::transmute(sum);
            for t in 0..16 {
                *out.add((g * 16 + t) * stride + r) = values[t];
            }
            r += 1;
        }
    }
    tiles.len() / nb * 16
}

kernel!(q4, BlockQ4_K, block4);

/// AVX2 variant: eight output tokens per 256-bit dword lane.
#[repr(C, align(32))]
#[derive(Clone, Copy, bytemuck::Zeroable)]
pub(crate) struct Tile8 {
    qs: [[i32; 8]; 64],
    sums: [[i16; 8]; 16],
    d: [f32; 8],
}

pub fn pack8(src: &[BlockQ8_K], nb: usize, batch: usize, dst: &mut [Tile8]) {
    for (group, tiles) in dst.chunks_exact_mut(nb).enumerate() {
        for (b, tile) in tiles.iter_mut().enumerate() {
            for t in 0..8 {
                let row = group * 8 + t;
                let v = if row < batch { &src[row * nb + b] } else { continue };
                tile.d[t] = v.d;
                for j in 0..16 {
                    tile.sums[j][t] = v.bsums[j];
                }
                for j in 0..64 {
                    tile.qs[j][t] =
                        unsafe { v.qs.as_ptr().add(j * 4).cast::<i32>().read_unaligned() };
                }
            }
        }
    }
}


#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block4_quad_avx2(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    x2: &BlockQ4_K,
    x3: &BlockQ4_K,
    y: &Tile8,
) -> (__m256, __m256, __m256, __m256) {
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let m4 = _mm256_set1_epi8(0x0f);
    let mut planes = [[0u32; 64]; 4];
    let xs = [x0, x1, x2, x3];
    for r in 0..4usize {
        for c in 0..4usize {
            let raw = _mm256_loadu_si256(xs[r].qs.as_ptr().add(c * 32).cast());
            let lo = _mm256_and_si256(raw, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            let dst = planes[r].as_mut_ptr().add(c * 16);
            _mm256_storeu_si256(dst.cast(), lo);
            _mm256_storeu_si256(dst.add(8).cast(), hi);
        }
    }
    let (mut total0, mut total1, mut total2, mut total3) = (zero, zero, zero, zero);
    let (mut mins0, mut mins1, mut mins2, mut mins3) = (zero, zero, zero, zero);
    for s in 0..8usize {
        let sa = _mm_loadu_si128(y.sums[2 * s].as_ptr().cast());
        let sb = _mm_loadu_si128(y.sums[2 * s + 1].as_ptr().cast());
        let sum = _mm256_cvtepi16_epi32(_mm_add_epi16(sa, sb));
        // Each 16-bit lane covers two weights per dword; eight dwords span
        // one 32-weight sub-block. Worst-case sum is 8*2*15*128 = 30720,
        // which still fits i16, so keep one i32 MAD per sub-block instead of
        // one per dword.
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        for jj in 0..8usize {
            let idx = s * 8 + jj;
            let a = _mm256_load_si256(y.qs[idx].as_ptr().cast());
            a0 = _mm256_add_epi16(
                a0,
                _mm256_maddubs_epi16(_mm256_set1_epi32(planes[0][idx] as i32), a),
            );
            a1 = _mm256_add_epi16(
                a1,
                _mm256_maddubs_epi16(_mm256_set1_epi32(planes[1][idx] as i32), a),
            );
            a2 = _mm256_add_epi16(
                a2,
                _mm256_maddubs_epi16(_mm256_set1_epi32(planes[2][idx] as i32), a),
            );
            a3 = _mm256_add_epi16(
                a3,
                _mm256_maddubs_epi16(_mm256_set1_epi32(planes[3][idx] as i32), a),
            );
        }
        let d0 = _mm256_madd_epi16(a0, ones);
        let d1 = _mm256_madd_epi16(a1, ones);
        let d2 = _mm256_madd_epi16(a2, ones);
        let d3 = _mm256_madd_epi16(a3, ones);
        let (sc0, mn0) = get_scale_min_k4(s, &x0.scales);
        let (sc1, mn1) = get_scale_min_k4(s, &x1.scales);
        let (sc2, mn2) = get_scale_min_k4(s, &x2.scales);
        let (sc3, mn3) = get_scale_min_k4(s, &x3.scales);
        total0 = _mm256_add_epi32(total0, _mm256_mullo_epi32(d0, _mm256_set1_epi32(sc0 as i32)));
        total1 = _mm256_add_epi32(total1, _mm256_mullo_epi32(d1, _mm256_set1_epi32(sc1 as i32)));
        total2 = _mm256_add_epi32(total2, _mm256_mullo_epi32(d2, _mm256_set1_epi32(sc2 as i32)));
        total3 = _mm256_add_epi32(total3, _mm256_mullo_epi32(d3, _mm256_set1_epi32(sc3 as i32)));
        mins0 = _mm256_add_epi32(mins0, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn0 as i32)));
        mins1 = _mm256_add_epi32(mins1, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn1 as i32)));
        mins2 = _mm256_add_epi32(mins2, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn2 as i32)));
        mins3 = _mm256_add_epi32(mins3, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn3 as i32)));
    }
    let d = _mm256_load_ps(y.d.as_ptr());
    let out0 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.d))), _mm256_cvtepi32_ps(total0)),
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.dmin))), _mm256_cvtepi32_ps(mins0)),
    );
    let out1 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.d))), _mm256_cvtepi32_ps(total1)),
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.dmin))), _mm256_cvtepi32_ps(mins1)),
    );
    let out2 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x2.d))), _mm256_cvtepi32_ps(total2)),
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x2.dmin))), _mm256_cvtepi32_ps(mins2)),
    );
    let out3 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x3.d))), _mm256_cvtepi32_ps(total3)),
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x3.dmin))), _mm256_cvtepi32_ps(mins3)),
    );
    (out0, out1, out2, out3)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block4_avx2(x: &BlockQ4_K, y: &Tile8) -> __m256 {
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let mut total = zero;
    let mut mins = zero;
    for c in 0..4 {
        let mut lo = zero;
        let mut hi = zero;
        for j in 0..8 {
            let q = x.qs.as_ptr().add(c * 32 + j * 4).cast::<i32>().read_unaligned();
            let a = _mm256_load_si256(y.qs[c * 16 + j].as_ptr().cast());
            let b = _mm256_load_si256(y.qs[c * 16 + 8 + j].as_ptr().cast());
            lo = _mm256_add_epi16(
                lo,
                _mm256_maddubs_epi16(_mm256_set1_epi32(q & 0x0f0f0f0f), a),
            );
            hi = _mm256_add_epi16(
                hi,
                _mm256_maddubs_epi16(_mm256_set1_epi32((q >> 4) & 0x0f0f0f0f), b),
            );
        }
        let dlo = _mm256_madd_epi16(lo, ones);
        let dhi = _mm256_madd_epi16(hi, ones);
        for i in 0..2 {
            let s = 2 * c + i;
            let (scale, min) = get_scale_min_k4(s, &x.scales);
            let a = _mm_loadu_si128(y.sums[2 * s].as_ptr().cast());
            let b = _mm_loadu_si128(y.sums[2 * s + 1].as_ptr().cast());
            let sum = _mm256_cvtepi16_epi32(_mm_add_epi16(a, b));
            let dot = if i == 0 { dlo } else { dhi };
            mins = _mm256_add_epi32(mins, _mm256_mullo_epi32(sum, _mm256_set1_epi32(min as i32)));
            total = _mm256_add_epi32(total, _mm256_mullo_epi32(dot, _mm256_set1_epi32(scale as i32)));
        }
    }
    let d = _mm256_load_ps(y.d.as_ptr());
    let scale = _mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x.d)));
    let min = _mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x.dmin)));
    _mm256_sub_ps(
        _mm256_mul_ps(scale, _mm256_cvtepi32_ps(total)),
        _mm256_mul_ps(min, _mm256_cvtepi32_ps(mins)),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block4_pair_avx2(x0: &BlockQ4_K, x1: &BlockQ4_K, y: &Tile8) -> (__m256, __m256) {
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let (mut t0, mut t1) = (zero, zero);
    let (mut n0, mut n1) = (zero, zero);
    for c in 0..4 {
        let (mut l0, mut l1, mut h0, mut h1) = (zero, zero, zero, zero);
        for j in 0..8 {
            let off = c * 32 + j * 4;
            let a = _mm256_load_si256(y.qs[c * 16 + j].as_ptr().cast());
            let b = _mm256_load_si256(y.qs[c * 16 + 8 + j].as_ptr().cast());
            let q = x0.qs.as_ptr().add(off).cast::<i32>().read_unaligned();
            l0 = _mm256_add_epi16(l0, _mm256_maddubs_epi16(_mm256_set1_epi32(q & 0x0f0f0f0f), a));
            h0 = _mm256_add_epi16(h0, _mm256_maddubs_epi16(_mm256_set1_epi32((q >> 4) & 0x0f0f0f0f), b));
            let q = x1.qs.as_ptr().add(off).cast::<i32>().read_unaligned();
            l1 = _mm256_add_epi16(l1, _mm256_maddubs_epi16(_mm256_set1_epi32(q & 0x0f0f0f0f), a));
            h1 = _mm256_add_epi16(h1, _mm256_maddubs_epi16(_mm256_set1_epi32((q >> 4) & 0x0f0f0f0f), b));
        }
        let (dl0, dh0) = (_mm256_madd_epi16(l0, ones), _mm256_madd_epi16(h0, ones));
        let (dl1, dh1) = (_mm256_madd_epi16(l1, ones), _mm256_madd_epi16(h1, ones));
        for i in 0..2 {
            let s = 2 * c + i;
            let sa = _mm_loadu_si128(y.sums[2 * s].as_ptr().cast());
            let sb = _mm_loadu_si128(y.sums[2 * s + 1].as_ptr().cast());
            let sum = _mm256_cvtepi16_epi32(_mm_add_epi16(sa, sb));
            let (sc0, mn0) = get_scale_min_k4(s, &x0.scales);
            let (sc1, mn1) = get_scale_min_k4(s, &x1.scales);
            let (d0, d1) = if i == 0 { (dl0, dl1) } else { (dh0, dh1) };
            t0 = _mm256_add_epi32(t0, _mm256_mullo_epi32(d0, _mm256_set1_epi32(sc0 as i32)));
            t1 = _mm256_add_epi32(t1, _mm256_mullo_epi32(d1, _mm256_set1_epi32(sc1 as i32)));
            n0 = _mm256_add_epi32(n0, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn0 as i32)));
            n1 = _mm256_add_epi32(n1, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn1 as i32)));
        }
    }
    let d = _mm256_load_ps(y.d.as_ptr());
    let out0 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.d))), _mm256_cvtepi32_ps(t0)),
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.dmin))), _mm256_cvtepi32_ps(n0)),
    );
    let out1 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.d))), _mm256_cvtepi32_ps(t1)),
        _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.dmin))), _mm256_cvtepi32_ps(n1)),
    );
    (out0, out1)
}

#[target_feature(enable = "avx2")]
pub unsafe fn q4_avx2(
    x: &[BlockQ4_K],
    tiles: &[Tile8],
    nb: usize,
    rows: usize,
    out: *mut f32,
    stride: usize,
) -> usize {
    for (g, tile) in tiles.chunks_exact(nb).enumerate() {
        let mut r = 0usize;
        while r + 4 <= rows {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut s3 = _mm256_setzero_ps();
            for b in 0..nb {
                let (a, c, e, f) = block4_quad_avx2(
                    x.get_unchecked(r * nb + b),
                    x.get_unchecked((r + 1) * nb + b),
                    x.get_unchecked((r + 2) * nb + b),
                    x.get_unchecked((r + 3) * nb + b),
                    tile.get_unchecked(b),
                );
                s0 = _mm256_add_ps(s0, a);
                s1 = _mm256_add_ps(s1, c);
                s2 = _mm256_add_ps(s2, e);
                s3 = _mm256_add_ps(s3, f);
            }
            let v0: [f32; 8] = core::mem::transmute(s0);
            let v1: [f32; 8] = core::mem::transmute(s1);
            let v2: [f32; 8] = core::mem::transmute(s2);
            let v3: [f32; 8] = core::mem::transmute(s3);
            for t in 0..8 {
                let o = out.add((g * 8 + t) * stride + r);
                *o = v0[t];
                *o.add(1) = v1[t];
                *o.add(2) = v2[t];
                *o.add(3) = v3[t];
            }
            r += 4;
        }
        while r + 2 <= rows {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            for b in 0..nb {
                let (a, c) = block4_pair_avx2(
                    x.get_unchecked(r * nb + b),
                    x.get_unchecked((r + 1) * nb + b),
                    tile.get_unchecked(b),
                );
                s0 = _mm256_add_ps(s0, a);
                s1 = _mm256_add_ps(s1, c);
            }
            let v0: [f32; 8] = core::mem::transmute(s0);
            let v1: [f32; 8] = core::mem::transmute(s1);
            for t in 0..8 {
                let o = out.add((g * 8 + t) * stride + r);
                *o = v0[t];
                *o.add(1) = v1[t];
            }
            r += 2;
        }
        while r < rows {
            let mut sum = _mm256_setzero_ps();
            for b in 0..nb {
                sum = _mm256_add_ps(sum, block4_avx2(x.get_unchecked(r * nb + b), tile.get_unchecked(b)));
            }
            let values: [f32; 8] = core::mem::transmute(sum);
            for t in 0..8 {
                *out.add((g * 8 + t) * stride + r) = values[t];
            }
            r += 1;
        }
    }
    tiles.len() / nb * 8
}



#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block6_quad_avx2(
    x0: &BlockQ6_K,
    x1: &BlockQ6_K,
    x2: &BlockQ6_K,
    x3: &BlockQ6_K,
    y: &Tile8,
) -> (__m256, __m256, __m256, __m256) {
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let m4 = _mm_set1_epi8(0x0f);
    let m3 = _mm_set1_epi8(0x03);
    let (mut total0, mut total1, mut total2, mut total3) = (zero, zero, zero, zero);
    macro_rules! decode_row {
        ($x:expr, $s:expr) => {{
            let x: &BlockQ6_K = $x;
            let s: usize = $s;
            let ql0 = _mm_loadu_si128(x.ql.as_ptr().add(s / 8 * 64 + s % 4 * 16).cast());
            let qh0 = _mm_loadu_si128(x.qh.as_ptr().add(s / 8 * 32 + s % 2 * 16).cast());
            let ql = if (s & 4) != 0 {
                _mm_and_si128(_mm_srli_epi16(ql0, 4), m4)
            } else {
                _mm_and_si128(ql0, m4)
            };
            let shift = (s & 6) as i32;
            let qh = if shift == 0 {
                qh0
            } else {
                _mm_srl_epi16(qh0, _mm_cvtsi32_si128(shift))
            };
            _mm_or_si128(ql, _mm_slli_epi16(_mm_and_si128(qh, m3), 4))
        }};
    }
    macro_rules! jj {
        ($s:expr, $jj:expr, $d0:ident, $d1:ident, $d2:ident, $d3:ident, $q0:ident, $q1:ident, $q2:ident, $q3:ident) => {{
            let a = _mm256_load_si256(y.qs[$s * 4 + $jj].as_ptr().cast());
            let w0 = _mm256_set1_epi32(_mm_extract_epi32::<$jj>($q0) as i32);
            let w1 = _mm256_set1_epi32(_mm_extract_epi32::<$jj>($q1) as i32);
            let w2 = _mm256_set1_epi32(_mm_extract_epi32::<$jj>($q2) as i32);
            let w3 = _mm256_set1_epi32(_mm_extract_epi32::<$jj>($q3) as i32);
            $d0 = _mm256_add_epi32($d0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, a), ones));
            $d1 = _mm256_add_epi32($d1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, a), ones));
            $d2 = _mm256_add_epi32($d2, _mm256_madd_epi16(_mm256_maddubs_epi16(w2, a), ones));
            $d3 = _mm256_add_epi32($d3, _mm256_madd_epi16(_mm256_maddubs_epi16(w3, a), ones));
        }};
    }
    for s in 0..16usize {
        let sum = _mm256_cvtepi16_epi32(_mm_loadu_si128(y.sums[s].as_ptr().cast()));
        let neg = _mm256_sub_epi32(zero, _mm256_slli_epi32(sum, 5));
        let (mut d0, mut d1, mut d2, mut d3) = (neg, neg, neg, neg);
        let q0 = decode_row!(x0, s);
        let q1 = decode_row!(x1, s);
        let q2 = decode_row!(x2, s);
        let q3 = decode_row!(x3, s);
        jj!(s, 0, d0, d1, d2, d3, q0, q1, q2, q3);
        jj!(s, 1, d0, d1, d2, d3, q0, q1, q2, q3);
        jj!(s, 2, d0, d1, d2, d3, q0, q1, q2, q3);
        jj!(s, 3, d0, d1, d2, d3, q0, q1, q2, q3);
        total0 = _mm256_add_epi32(total0, _mm256_mullo_epi32(d0, _mm256_set1_epi32(x0.scales[s] as i32)));
        total1 = _mm256_add_epi32(total1, _mm256_mullo_epi32(d1, _mm256_set1_epi32(x1.scales[s] as i32)));
        total2 = _mm256_add_epi32(total2, _mm256_mullo_epi32(d2, _mm256_set1_epi32(x2.scales[s] as i32)));
        total3 = _mm256_add_epi32(total3, _mm256_mullo_epi32(d3, _mm256_set1_epi32(x3.scales[s] as i32)));
    }
    let d = _mm256_load_ps(y.d.as_ptr());
    let out0 = _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.d))), _mm256_cvtepi32_ps(total0));
    let out1 = _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.d))), _mm256_cvtepi32_ps(total1));
    let out2 = _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x2.d))), _mm256_cvtepi32_ps(total2));
    let out3 = _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x3.d))), _mm256_cvtepi32_ps(total3));
    (out0, out1, out2, out3)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block6_avx2(x: &BlockQ6_K, y: &Tile8) -> __m256 {
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let m4 = _mm_set1_epi8(0x0f);
    let m3 = _mm_set1_epi8(0x03);
    let mut total = zero;
    for s in 0..16usize {
        let sum = _mm256_cvtepi16_epi32(_mm_loadu_si128(y.sums[s].as_ptr().cast()));
        let mut dot = _mm256_sub_epi32(zero, _mm256_slli_epi32(sum, 5));
        let ql0 = _mm_loadu_si128(
            x.ql.as_ptr().add(s / 8 * 64 + s % 4 * 16).cast(),
        );
        let qh0 = _mm_loadu_si128(
            x.qh.as_ptr().add(s / 8 * 32 + s % 2 * 16).cast(),
        );
        let ql = if (s & 4) != 0 {
            _mm_and_si128(_mm_srli_epi16(ql0, 4), m4)
        } else {
            _mm_and_si128(ql0, m4)
        };
        let shift = (s & 6) as i32;
        let qh = if shift == 0 { qh0 } else { _mm_srl_epi16(qh0, _mm_cvtsi32_si128(shift)) };
        let qbytes = _mm_or_si128(ql, _mm_slli_epi16(_mm_and_si128(qh, m3), 4));
        let mut qarr = [0u8; 16];
        _mm_storeu_si128(qarr.as_mut_ptr().cast(), qbytes);
        for j in 0..4usize {
            let q = u32::from_ne_bytes(qarr[j * 4..j * 4 + 4].try_into().unwrap());
            let a = _mm256_load_si256(y.qs[s * 4 + j].as_ptr().cast());
            dot = _mm256_add_epi32(
                dot,
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(q as i32), a), ones),
            );
        }
        total = _mm256_add_epi32(total, _mm256_mullo_epi32(dot, _mm256_set1_epi32(x.scales[s] as i32)));
    }
    let d = _mm256_mul_ps(_mm256_load_ps(y.d.as_ptr()), _mm256_set1_ps(f16_to_f32(x.d)));
    _mm256_mul_ps(d, _mm256_cvtepi32_ps(total))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block6_pair_avx2(x0: &BlockQ6_K, x1: &BlockQ6_K, y: &Tile8) -> (__m256, __m256) {
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let m4 = _mm_set1_epi8(0x0f);
    let m3 = _mm_set1_epi8(0x03);
    let (mut t0, mut t1) = (zero, zero);
    for s in 0..16usize {
        let sum = _mm256_cvtepi16_epi32(_mm_loadu_si128(y.sums[s].as_ptr().cast()));
        let neg = _mm256_sub_epi32(zero, _mm256_slli_epi32(sum, 5));
        let (mut d0, mut d1) = (neg, neg);
        macro_rules! decode_row {
            ($x:expr) => {{
                let x: &BlockQ6_K = $x;
                let ql0 = _mm_loadu_si128(x.ql.as_ptr().add(s / 8 * 64 + s % 4 * 16).cast());
                let qh0 = _mm_loadu_si128(x.qh.as_ptr().add(s / 8 * 32 + s % 2 * 16).cast());
                let ql = if (s & 4) != 0 {
                    _mm_and_si128(_mm_srli_epi16(ql0, 4), m4)
                } else {
                    _mm_and_si128(ql0, m4)
                };
                let shift = (s & 6) as i32;
                let qh = if shift == 0 { qh0 } else { _mm_srl_epi16(qh0, _mm_cvtsi32_si128(shift)) };
                let qbytes = _mm_or_si128(ql, _mm_slli_epi16(_mm_and_si128(qh, m3), 4));
                let mut qarr = [0u8; 16];
                _mm_storeu_si128(qarr.as_mut_ptr().cast(), qbytes);
                qarr
            }};
        }
        let qarr0 = decode_row!(x0);
        let qarr1 = decode_row!(x1);
        for j in 0..4usize {
            let q0 = u32::from_ne_bytes(qarr0[j * 4..j * 4 + 4].try_into().unwrap());
            let q1 = u32::from_ne_bytes(qarr1[j * 4..j * 4 + 4].try_into().unwrap());
            let a = _mm256_load_si256(y.qs[s * 4 + j].as_ptr().cast());
            d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(q0 as i32), a), ones));
            d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(q1 as i32), a), ones));
        }
        t0 = _mm256_add_epi32(t0, _mm256_mullo_epi32(d0, _mm256_set1_epi32(x0.scales[s] as i32)));
        t1 = _mm256_add_epi32(t1, _mm256_mullo_epi32(d1, _mm256_set1_epi32(x1.scales[s] as i32)));
    }
    let d = _mm256_load_ps(y.d.as_ptr());
    let out0 = _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.d))), _mm256_cvtepi32_ps(t0));
    let out1 = _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.d))), _mm256_cvtepi32_ps(t1));
    (out0, out1)
}

#[target_feature(enable = "avx2")]
pub unsafe fn q6_avx2(
    x: &[BlockQ6_K],
    tiles: &[Tile8],
    nb: usize,
    rows: usize,
    out: *mut f32,
    stride: usize,
) -> usize {
    for (g, tile) in tiles.chunks_exact(nb).enumerate() {
        let mut r = 0usize;
        while r + 4 <= rows {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut s3 = _mm256_setzero_ps();
            for b in 0..nb {
                let (a, c, e, f) = block6_quad_avx2(
                    x.get_unchecked(r * nb + b),
                    x.get_unchecked((r + 1) * nb + b),
                    x.get_unchecked((r + 2) * nb + b),
                    x.get_unchecked((r + 3) * nb + b),
                    tile.get_unchecked(b),
                );
                s0 = _mm256_add_ps(s0, a);
                s1 = _mm256_add_ps(s1, c);
                s2 = _mm256_add_ps(s2, e);
                s3 = _mm256_add_ps(s3, f);
            }
            let v0: [f32; 8] = core::mem::transmute(s0);
            let v1: [f32; 8] = core::mem::transmute(s1);
            let v2: [f32; 8] = core::mem::transmute(s2);
            let v3: [f32; 8] = core::mem::transmute(s3);
            for t in 0..8 {
                let o = out.add((g * 8 + t) * stride + r);
                *o = v0[t];
                *o.add(1) = v1[t];
                *o.add(2) = v2[t];
                *o.add(3) = v3[t];
            }
            r += 4;
        }
        while r + 2 <= rows {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            for b in 0..nb {
                let (a, c) = block6_pair_avx2(
                    x.get_unchecked(r * nb + b),
                    x.get_unchecked((r + 1) * nb + b),
                    tile.get_unchecked(b),
                );
                s0 = _mm256_add_ps(s0, a);
                s1 = _mm256_add_ps(s1, c);
            }
            let v0: [f32; 8] = core::mem::transmute(s0);
            let v1: [f32; 8] = core::mem::transmute(s1);
            for t in 0..8 {
                let o = out.add((g * 8 + t) * stride + r);
                *o = v0[t];
                *o.add(1) = v1[t];
            }
            r += 2;
        }
        while r < rows {
            let mut sum = _mm256_setzero_ps();
            for b in 0..nb {
                sum = _mm256_add_ps(sum, block6_avx2(x.get_unchecked(r * nb + b), tile.get_unchecked(b)));
            }
            let values: [f32; 8] = core::mem::transmute(sum);
            for t in 0..8 {
                *out.add((g * 8 + t) * stride + r) = values[t];
            }
            r += 1;
        }
    }
    tiles.len() / nb * 8
}

/// Pre-phase13 AVX2 Q4 tile kernel kept in test builds as the A/B microbench
/// reference. It shares `Tile8` with the production kernel so the harness can
/// compare both implementations on the same inputs and activations.
#[cfg(test)]
pub(crate) mod baseline {
    use super::Tile8;
    use crate::quant::*;
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn block4_quad_avx2(
        x0: &BlockQ4_K,
        x1: &BlockQ4_K,
        x2: &BlockQ4_K,
        x3: &BlockQ4_K,
        y: &Tile8,
    ) -> (__m256, __m256, __m256, __m256) {
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let m4 = _mm256_set1_epi8(0x0f);
        let mut planes = [[0u32; 64]; 4];
        let xs = [x0, x1, x2, x3];
        for r in 0..4usize {
            for c in 0..4usize {
                let raw = _mm256_loadu_si256(xs[r].qs.as_ptr().add(c * 32).cast());
                let lo = _mm256_and_si256(raw, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
                let dst = planes[r].as_mut_ptr().add(c * 16);
                _mm256_storeu_si256(dst.cast(), lo);
                _mm256_storeu_si256(dst.add(8).cast(), hi);
            }
        }
        let (mut total0, mut total1, mut total2, mut total3) = (zero, zero, zero, zero);
        let (mut mins0, mut mins1, mut mins2, mut mins3) = (zero, zero, zero, zero);
        for s in 0..8usize {
            let sa = _mm_loadu_si128(y.sums[2 * s].as_ptr().cast());
            let sb = _mm_loadu_si128(y.sums[2 * s + 1].as_ptr().cast());
            let sum = _mm256_cvtepi16_epi32(_mm_add_epi16(sa, sb));
            let (mut d0, mut d1, mut d2, mut d3) = (zero, zero, zero, zero);
            for jj in 0..8usize {
                let idx = s * 8 + jj;
                let a = _mm256_load_si256(y.qs[idx].as_ptr().cast());
                d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(planes[0][idx] as i32), a), ones));
                d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(planes[1][idx] as i32), a), ones));
                d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(planes[2][idx] as i32), a), ones));
                d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(planes[3][idx] as i32), a), ones));
            }
            let (sc0, mn0) = get_scale_min_k4(s, &x0.scales);
            let (sc1, mn1) = get_scale_min_k4(s, &x1.scales);
            let (sc2, mn2) = get_scale_min_k4(s, &x2.scales);
            let (sc3, mn3) = get_scale_min_k4(s, &x3.scales);
            total0 = _mm256_add_epi32(total0, _mm256_mullo_epi32(d0, _mm256_set1_epi32(sc0 as i32)));
            total1 = _mm256_add_epi32(total1, _mm256_mullo_epi32(d1, _mm256_set1_epi32(sc1 as i32)));
            total2 = _mm256_add_epi32(total2, _mm256_mullo_epi32(d2, _mm256_set1_epi32(sc2 as i32)));
            total3 = _mm256_add_epi32(total3, _mm256_mullo_epi32(d3, _mm256_set1_epi32(sc3 as i32)));
            mins0 = _mm256_add_epi32(mins0, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn0 as i32)));
            mins1 = _mm256_add_epi32(mins1, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn1 as i32)));
            mins2 = _mm256_add_epi32(mins2, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn2 as i32)));
            mins3 = _mm256_add_epi32(mins3, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn3 as i32)));
        }
        let d = _mm256_load_ps(y.d.as_ptr());
        let out0 = _mm256_sub_ps(
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.d))), _mm256_cvtepi32_ps(total0)),
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.dmin))), _mm256_cvtepi32_ps(mins0)),
        );
        let out1 = _mm256_sub_ps(
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.d))), _mm256_cvtepi32_ps(total1)),
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.dmin))), _mm256_cvtepi32_ps(mins1)),
        );
        let out2 = _mm256_sub_ps(
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x2.d))), _mm256_cvtepi32_ps(total2)),
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x2.dmin))), _mm256_cvtepi32_ps(mins2)),
        );
        let out3 = _mm256_sub_ps(
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x3.d))), _mm256_cvtepi32_ps(total3)),
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x3.dmin))), _mm256_cvtepi32_ps(mins3)),
        );
        (out0, out1, out2, out3)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn block4_avx2(x: &BlockQ4_K, y: &Tile8) -> __m256 {
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let mut total = zero;
        let mut mins = zero;
        for c in 0..4 {
            let mut lo = zero;
            let mut hi = zero;
            for j in 0..8 {
                let q = x.qs.as_ptr().add(c * 32 + j * 4).cast::<i32>().read_unaligned();
                let a = _mm256_load_si256(y.qs[c * 16 + j].as_ptr().cast());
                let b = _mm256_load_si256(y.qs[c * 16 + 8 + j].as_ptr().cast());
                let plo = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_set1_epi32(q & 0x0f0f0f0f), a),
                    ones,
                );
                let phi = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_set1_epi32((q >> 4) & 0x0f0f0f0f), b),
                    ones,
                );
                lo = _mm256_add_epi32(lo, plo);
                hi = _mm256_add_epi32(hi, phi);
            }
            for i in 0..2 {
                let s = 2 * c + i;
                let (scale, min) = get_scale_min_k4(s, &x.scales);
                let a = _mm_loadu_si128(y.sums[2 * s].as_ptr().cast());
                let b = _mm_loadu_si128(y.sums[2 * s + 1].as_ptr().cast());
                let sum = _mm256_cvtepi16_epi32(_mm_add_epi16(a, b));
                let dot = if i == 0 { lo } else { hi };
                mins = _mm256_add_epi32(mins, _mm256_mullo_epi32(sum, _mm256_set1_epi32(min as i32)));
                total = _mm256_add_epi32(total, _mm256_mullo_epi32(dot, _mm256_set1_epi32(scale as i32)));
            }
        }
        let d = _mm256_load_ps(y.d.as_ptr());
        let scale = _mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x.d)));
        let min = _mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x.dmin)));
        _mm256_sub_ps(
            _mm256_mul_ps(scale, _mm256_cvtepi32_ps(total)),
            _mm256_mul_ps(min, _mm256_cvtepi32_ps(mins)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn block4_pair_avx2(x0: &BlockQ4_K, x1: &BlockQ4_K, y: &Tile8) -> (__m256, __m256) {
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let (mut t0, mut t1) = (zero, zero);
        let (mut n0, mut n1) = (zero, zero);
        for c in 0..4 {
            let (mut l0, mut l1, mut h0, mut h1) = (zero, zero, zero, zero);
            for j in 0..8 {
                let off = c * 32 + j * 4;
                let a = _mm256_load_si256(y.qs[c * 16 + j].as_ptr().cast());
                let b = _mm256_load_si256(y.qs[c * 16 + 8 + j].as_ptr().cast());
                let q = x0.qs.as_ptr().add(off).cast::<i32>().read_unaligned();
                l0 = _mm256_add_epi32(l0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(q & 0x0f0f0f0f), a), ones));
                h0 = _mm256_add_epi32(h0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32((q >> 4) & 0x0f0f0f0f), b), ones));
                let q = x1.qs.as_ptr().add(off).cast::<i32>().read_unaligned();
                l1 = _mm256_add_epi32(l1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(q & 0x0f0f0f0f), a), ones));
                h1 = _mm256_add_epi32(h1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32((q >> 4) & 0x0f0f0f0f), b), ones));
            }
            for i in 0..2 {
                let s = 2 * c + i;
                let sa = _mm_loadu_si128(y.sums[2 * s].as_ptr().cast());
                let sb = _mm_loadu_si128(y.sums[2 * s + 1].as_ptr().cast());
                let sum = _mm256_cvtepi16_epi32(_mm_add_epi16(sa, sb));
                let (sc0, mn0) = get_scale_min_k4(s, &x0.scales);
                let (sc1, mn1) = get_scale_min_k4(s, &x1.scales);
                let (d0, d1) = if i == 0 { (l0, l1) } else { (h0, h1) };
                t0 = _mm256_add_epi32(t0, _mm256_mullo_epi32(d0, _mm256_set1_epi32(sc0 as i32)));
                t1 = _mm256_add_epi32(t1, _mm256_mullo_epi32(d1, _mm256_set1_epi32(sc1 as i32)));
                n0 = _mm256_add_epi32(n0, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn0 as i32)));
                n1 = _mm256_add_epi32(n1, _mm256_mullo_epi32(sum, _mm256_set1_epi32(mn1 as i32)));
            }
        }
        let d = _mm256_load_ps(y.d.as_ptr());
        let out0 = _mm256_sub_ps(
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.d))), _mm256_cvtepi32_ps(t0)),
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x0.dmin))), _mm256_cvtepi32_ps(n0)),
        );
        let out1 = _mm256_sub_ps(
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.d))), _mm256_cvtepi32_ps(t1)),
            _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(f16_to_f32(x1.dmin))), _mm256_cvtepi32_ps(n1)),
        );
        (out0, out1)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn q4_avx2(
        x: &[BlockQ4_K],
        tiles: &[Tile8],
        nb: usize,
        rows: usize,
        out: *mut f32,
        stride: usize,
    ) -> usize {
        for (g, tile) in tiles.chunks_exact(nb).enumerate() {
            let mut r = 0usize;
            while r + 4 <= rows {
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut s2 = _mm256_setzero_ps();
                let mut s3 = _mm256_setzero_ps();
                for b in 0..nb {
                    let (a, c, e, f) = block4_quad_avx2(
                        x.get_unchecked(r * nb + b),
                        x.get_unchecked((r + 1) * nb + b),
                        x.get_unchecked((r + 2) * nb + b),
                        x.get_unchecked((r + 3) * nb + b),
                        tile.get_unchecked(b),
                    );
                    s0 = _mm256_add_ps(s0, a);
                    s1 = _mm256_add_ps(s1, c);
                    s2 = _mm256_add_ps(s2, e);
                    s3 = _mm256_add_ps(s3, f);
                }
                let v0: [f32; 8] = core::mem::transmute(s0);
                let v1: [f32; 8] = core::mem::transmute(s1);
                let v2: [f32; 8] = core::mem::transmute(s2);
                let v3: [f32; 8] = core::mem::transmute(s3);
                for t in 0..8 {
                    let o = out.add((g * 8 + t) * stride + r);
                    *o = v0[t];
                    *o.add(1) = v1[t];
                    *o.add(2) = v2[t];
                    *o.add(3) = v3[t];
                }
                r += 4;
            }
            while r + 2 <= rows {
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                for b in 0..nb {
                    let (a, c) = block4_pair_avx2(
                        x.get_unchecked(r * nb + b),
                        x.get_unchecked((r + 1) * nb + b),
                        tile.get_unchecked(b),
                    );
                    s0 = _mm256_add_ps(s0, a);
                    s1 = _mm256_add_ps(s1, c);
                }
                let v0: [f32; 8] = core::mem::transmute(s0);
                let v1: [f32; 8] = core::mem::transmute(s1);
                for t in 0..8 {
                    let o = out.add((g * 8 + t) * stride + r);
                    *o = v0[t];
                    *o.add(1) = v1[t];
                }
                r += 2;
            }
            while r < rows {
                let mut sum = _mm256_setzero_ps();
                for b in 0..nb {
                    sum = _mm256_add_ps(sum, block4_avx2(x.get_unchecked(r * nb + b), tile.get_unchecked(b)));
                }
                let values: [f32; 8] = core::mem::transmute(sum);
                for t in 0..8 {
                    *out.add((g * 8 + t) * stride + r) = values[t];
                }
                r += 1;
            }
        }
        tiles.len() / nb * 8
    }
}
