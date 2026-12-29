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
unsafe fn decode4_quad_vnni(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    x2: &BlockQ4_K,
    x3: &BlockQ4_K,
    planes: &mut [[u32; 64]; 4],
) {
    let m4 = _mm256_set1_epi8(0x0f);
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
}

#[inline(never)]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn eval4_quad_vnni(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    x2: &BlockQ4_K,
    x3: &BlockQ4_K,
    planes: &[[u32; 64]; 4],
    y: &Tile,
) -> (__m512, __m512, __m512, __m512) {
    let zero = _mm512_setzero_si512();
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
unsafe fn block4_quad(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    x2: &BlockQ4_K,
    x3: &BlockQ4_K,
    y: &Tile,
) -> (__m512, __m512, __m512, __m512) {
    let mut planes = [[0u32; 64]; 4];
    decode4_quad_vnni(x0, x1, x2, x3, &mut planes);
    eval4_quad_vnni(x0, x1, x2, x3, &planes, y)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn q4_twin(
    x: &[BlockQ4_K],
    tiles: &[Tile],
    nb: usize,
    rows: usize,
    out: *mut f32,
    stride: usize,
) {
    let groups = tiles.len() / nb;
    let mut g = 0usize;
    while g + 2 <= groups {
        let t0 = &tiles[g * nb..];
        let t1 = &tiles[(g + 1) * nb..];
        let mut r = 0usize;
        while r + 4 <= rows {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut b0 = _mm512_setzero_ps();
            let mut b1 = _mm512_setzero_ps();
            let mut b2 = _mm512_setzero_ps();
            let mut b3 = _mm512_setzero_ps();
            for b in 0..nb {
                let x0 = x.get_unchecked(r * nb + b);
                let x1 = x.get_unchecked((r + 1) * nb + b);
                let x2 = x.get_unchecked((r + 2) * nb + b);
                let x3 = x.get_unchecked((r + 3) * nb + b);
                let mut planes = [[0u32; 64]; 4];
                decode4_quad_vnni(x0, x1, x2, x3, &mut planes);
                let (u0, u1, u2, u3) =
                    eval4_quad_vnni(x0, x1, x2, x3, &planes, t0.get_unchecked(b));
                a0 = _mm512_add_ps(a0, u0);
                a1 = _mm512_add_ps(a1, u1);
                a2 = _mm512_add_ps(a2, u2);
                a3 = _mm512_add_ps(a3, u3);
                let (v0, v1, v2, v3) =
                    eval4_quad_vnni(x0, x1, x2, x3, &planes, t1.get_unchecked(b));
                b0 = _mm512_add_ps(b0, v0);
                b1 = _mm512_add_ps(b1, v1);
                b2 = _mm512_add_ps(b2, v2);
                b3 = _mm512_add_ps(b3, v3);
            }
            let av0: [f32; 16] = core::mem::transmute(a0);
            let av1: [f32; 16] = core::mem::transmute(a1);
            let av2: [f32; 16] = core::mem::transmute(a2);
            let av3: [f32; 16] = core::mem::transmute(a3);
            let bv0: [f32; 16] = core::mem::transmute(b0);
            let bv1: [f32; 16] = core::mem::transmute(b1);
            let bv2: [f32; 16] = core::mem::transmute(b2);
            let bv3: [f32; 16] = core::mem::transmute(b3);
            for t in 0..16 {
                let oa = out.add((g * 16 + t) * stride + r);
                *oa = av0[t];
                *oa.add(1) = av1[t];
                *oa.add(2) = av2[t];
                *oa.add(3) = av3[t];
                let ob = out.add(((g + 1) * 16 + t) * stride + r);
                *ob = bv0[t];
                *ob.add(1) = bv1[t];
                *ob.add(2) = bv2[t];
                *ob.add(3) = bv3[t];
            }
            r += 4;
        }
        g += 2;
    }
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
            let groups = tiles.len() / nb;
            if groups >= 2 && groups.is_multiple_of(2) && rows.is_multiple_of(4) {
                q4_twin(x, tiles, nb, rows, out, stride);
                return groups * 16;
            }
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
                        let x0 = x.get_unchecked(r * nb + b);
                        let x1 = x.get_unchecked((r + 1) * nb + b);
                        let (a, c, _, _) = block4_quad(x0, x1, x0, x1, tile.get_unchecked(b));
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
                        let xr = x.get_unchecked(r * nb + b);
                        let (a, _, _, _) = block4_quad(xr, xr, xr, xr, tile.get_unchecked(b));
                        sum = _mm512_add_ps(sum, a);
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
                let x0 = x.get_unchecked(r * nb + b);
                let x1 = x.get_unchecked((r + 1) * nb + b);
                let y = tile.get_unchecked(b);
                let (a, c, _, _) = block6_quad(x0, x1, x0, x1, y);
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
                let xr = x.get_unchecked(r * nb + b);
                let (a, _, _, _) = block6_quad(xr, xr, xr, xr, tile.get_unchecked(b));
                sum = _mm512_add_ps(sum, a);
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
unsafe fn decode4_quad_avx2(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    x2: &BlockQ4_K,
    x3: &BlockQ4_K,
    planes: &mut [[u32; 64]; 4],
) {
    let m4 = _mm256_set1_epi8(0x0f);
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
}

#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn eval4_quad_avx2(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    x2: &BlockQ4_K,
    x3: &BlockQ4_K,
    planes: &[[u32; 64]; 4],
    y: &Tile8,
) -> (__m256, __m256, __m256, __m256) {
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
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
unsafe fn block4_quad_avx2(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    x2: &BlockQ4_K,
    x3: &BlockQ4_K,
    y: &Tile8,
) -> (__m256, __m256, __m256, __m256) {
    let mut planes = [[0u32; 64]; 4];
    decode4_quad_avx2(x0, x1, x2, x3, &mut planes);
    eval4_quad_avx2(x0, x1, x2, x3, &planes, y)
}

#[target_feature(enable = "avx2")]
unsafe fn q4_avx2_twin(
    x: &[BlockQ4_K],
    tiles: &[Tile8],
    nb: usize,
    rows: usize,
    out: *mut f32,
    stride: usize,
) {
    let groups = tiles.len() / nb;
    let mut g = 0usize;
    while g + 2 <= groups {
        let t0 = &tiles[g * nb..];
        let t1 = &tiles[(g + 1) * nb..];
        let mut r = 0usize;
        while r + 4 <= rows {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut b0 = _mm256_setzero_ps();
            let mut b1 = _mm256_setzero_ps();
            let mut b2 = _mm256_setzero_ps();
            let mut b3 = _mm256_setzero_ps();
            for b in 0..nb {
                let x0 = x.get_unchecked(r * nb + b);
                let x1 = x.get_unchecked((r + 1) * nb + b);
                let x2 = x.get_unchecked((r + 2) * nb + b);
                let x3 = x.get_unchecked((r + 3) * nb + b);
                let mut planes = [[0u32; 64]; 4];
                decode4_quad_avx2(x0, x1, x2, x3, &mut planes);
                let (u0, u1, u2, u3) =
                    eval4_quad_avx2(x0, x1, x2, x3, &planes, t0.get_unchecked(b));
                a0 = _mm256_add_ps(a0, u0);
                a1 = _mm256_add_ps(a1, u1);
                a2 = _mm256_add_ps(a2, u2);
                a3 = _mm256_add_ps(a3, u3);
                let (v0, v1, v2, v3) =
                    eval4_quad_avx2(x0, x1, x2, x3, &planes, t1.get_unchecked(b));
                b0 = _mm256_add_ps(b0, v0);
                b1 = _mm256_add_ps(b1, v1);
                b2 = _mm256_add_ps(b2, v2);
                b3 = _mm256_add_ps(b3, v3);
            }
            let av0: [f32; 8] = core::mem::transmute(a0);
            let av1: [f32; 8] = core::mem::transmute(a1);
            let av2: [f32; 8] = core::mem::transmute(a2);
            let av3: [f32; 8] = core::mem::transmute(a3);
            let bv0: [f32; 8] = core::mem::transmute(b0);
            let bv1: [f32; 8] = core::mem::transmute(b1);
            let bv2: [f32; 8] = core::mem::transmute(b2);
            let bv3: [f32; 8] = core::mem::transmute(b3);
            for t in 0..8 {
                let oa = out.add((g * 8 + t) * stride + r);
                *oa = av0[t];
                *oa.add(1) = av1[t];
                *oa.add(2) = av2[t];
                *oa.add(3) = av3[t];
                let ob = out.add(((g + 1) * 8 + t) * stride + r);
                *ob = bv0[t];
                *ob.add(1) = bv1[t];
                *ob.add(2) = bv2[t];
                *ob.add(3) = bv3[t];
            }
            r += 4;
        }
        g += 2;
    }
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
    let groups = tiles.len() / nb;
    if groups >= 4 && groups.is_multiple_of(2) && rows.is_multiple_of(4) {
        q4_avx2_twin(x, tiles, nb, rows, out, stride);
        return groups * 8;
    }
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
                let x0 = x.get_unchecked(r * nb + b);
                let x1 = x.get_unchecked((r + 1) * nb + b);
                let (a, c, _, _) = block4_quad_avx2(x0, x1, x0, x1, tile.get_unchecked(b));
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
                let xr = x.get_unchecked(r * nb + b);
                let (a, _, _, _) = block4_quad_avx2(xr, xr, xr, xr, tile.get_unchecked(b));
                sum = _mm256_add_ps(sum, a);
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
    // Two Q6_K dwords (2x2 products per i16 lane) fit in i16 even at the
    // 63*128 extreme (32256), halving the i32 MAD count per sub-block.
    macro_rules! pair {
        ($s:expr, $ja:literal, $jb:literal, $d0:ident, $d1:ident, $d2:ident, $d3:ident,
         $q0:ident, $q1:ident, $q2:ident, $q3:ident) => {{
            let a0 = _mm256_load_si256(y.qs[$s * 4 + $ja].as_ptr().cast());
            let a1 = _mm256_load_si256(y.qs[$s * 4 + $jb].as_ptr().cast());
            let w00 = _mm256_set1_epi32(_mm_extract_epi32::<$ja>($q0) as i32);
            let w01 = _mm256_set1_epi32(_mm_extract_epi32::<$jb>($q0) as i32);
            let w10 = _mm256_set1_epi32(_mm_extract_epi32::<$ja>($q1) as i32);
            let w11 = _mm256_set1_epi32(_mm_extract_epi32::<$jb>($q1) as i32);
            let w20 = _mm256_set1_epi32(_mm_extract_epi32::<$ja>($q2) as i32);
            let w21 = _mm256_set1_epi32(_mm_extract_epi32::<$jb>($q2) as i32);
            let w30 = _mm256_set1_epi32(_mm_extract_epi32::<$ja>($q3) as i32);
            let w31 = _mm256_set1_epi32(_mm_extract_epi32::<$jb>($q3) as i32);
            let p0 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w00, a0),
                _mm256_maddubs_epi16(w01, a1),
            );
            let p1 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w10, a0),
                _mm256_maddubs_epi16(w11, a1),
            );
            let p2 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w20, a0),
                _mm256_maddubs_epi16(w21, a1),
            );
            let p3 = _mm256_add_epi16(
                _mm256_maddubs_epi16(w30, a0),
                _mm256_maddubs_epi16(w31, a1),
            );
            $d0 = _mm256_add_epi32($d0, _mm256_madd_epi16(p0, ones));
            $d1 = _mm256_add_epi32($d1, _mm256_madd_epi16(p1, ones));
            $d2 = _mm256_add_epi32($d2, _mm256_madd_epi16(p2, ones));
            $d3 = _mm256_add_epi32($d3, _mm256_madd_epi16(p3, ones));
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
        pair!(s, 0, 1, d0, d1, d2, d3, q0, q1, q2, q3);
        pair!(s, 2, 3, d0, d1, d2, d3, q0, q1, q2, q3);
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
                let x0 = x.get_unchecked(r * nb + b);
                let x1 = x.get_unchecked((r + 1) * nb + b);
                let y = tile.get_unchecked(b);
                let (a, c, _, _) = block6_quad_avx2(x0, x1, x0, x1, y);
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
                let xr = x.get_unchecked(r * nb + b);
                let (a, _, _, _) = block6_quad_avx2(xr, xr, xr, xr, tile.get_unchecked(b));
                sum = _mm256_add_ps(sum, a);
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
