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
unsafe fn block4x2(
    x0: &BlockQ4_K,
    x1: &BlockQ4_K,
    y: &Tile,
    m0: *const u8,
    m1: *const u8,
    r0: usize,
    r1: usize,
) -> (__m512, __m512) {
    let zero = _mm512_setzero_si512();
    let mut total = [zero; 2];
    let mut mins = [zero; 2];
    let xs = [x0, x1];
    let ms = [m0, m1];
    let rs = [r0, r1];
    for c in 0..4 {
        let mut lo = [zero; 2];
        let mut hi = [zero; 2];
        for j in 0..8 {
            let a = _mm512_load_si512(y.qs[c * 16 + j].as_ptr().cast());
            let b = _mm512_load_si512(y.qs[c * 16 + 8 + j].as_ptr().cast());
            for r in 0..2 {
                let q = xs[r].qs.as_ptr().add(c * 32 + j * 4).cast::<i32>().read_unaligned();
                lo[r] = _mm512_dpbusd_epi32(lo[r], _mm512_set1_epi32(q & 0x0f0f0f0f), a);
                hi[r] = _mm512_dpbusd_epi32(hi[r], _mm512_set1_epi32((q >> 4) & 0x0f0f0f0f), b);
            }
        }
        for i in 0..2 {
            let s = 2 * c + i;
            let a = _mm256_load_si256(y.sums[2 * s].as_ptr().cast());
            let b = _mm256_load_si256(y.sums[2 * s + 1].as_ptr().cast());
            let sum = _mm512_cvtepi16_epi32(_mm256_add_epi16(a, b));
            for r in 0..2 {
                let m = ms[r];
                let (scale, min) = if m.is_null() {
                    let (sc, mn) = get_scale_min_k4(s, &xs[r].scales);
                    (sc as i32, mn as i32)
                } else {
                    let off = c * 16 + i * 8 + rs[r];
                    (*m.add(32 + off) as i32, *m.add(96 + off) as i32)
                };
                let dot = if i == 0 { lo[r] } else { hi[r] };
                total[r] = _mm512_add_epi32(total[r], _mm512_mullo_epi32(dot, _mm512_set1_epi32(scale)));
                mins[r] = _mm512_add_epi32(mins[r], _mm512_mullo_epi32(sum, _mm512_set1_epi32(min)));
            }
        }
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let mut out = [_mm512_setzero_ps(); 2];
    for r in 0..2 {
        let m = ms[r];
        let (dw, dminw) = if m.is_null() {
            (f16_to_f32(xs[r].d), f16_to_f32(xs[r].dmin))
        } else {
            let d16 = u16::from_le_bytes([*m.add(rs[r] * 2), *m.add(rs[r] * 2 + 1)]);
            let m16 = u16::from_le_bytes([*m.add(16 + rs[r] * 2), *m.add(16 + rs[r] * 2 + 1)]);
            (f16_to_f32(d16), f16_to_f32(m16))
        };
        let scale = _mm512_mul_ps(d, _mm512_set1_ps(dw));
        let min = _mm512_mul_ps(d, _mm512_set1_ps(dminw));
        out[r] = _mm512_sub_ps(
            _mm512_mul_ps(scale, _mm512_cvtepi32_ps(total[r])),
            _mm512_mul_ps(min, _mm512_cvtepi32_ps(mins[r])),
        );
    }
    (out[0], out[1])
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block4(x: &BlockQ4_K, y: &Tile, meta: *const u8, row: usize) -> __m512 {
    let zero = _mm512_setzero_si512();
    let mut total = zero;
    let mut mins = zero;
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
            let (scale, min) = if meta.is_null() {
                let (sc, mn) = get_scale_min_k4(s, &x.scales);
                (sc as i32, mn as i32)
            } else {
                let off = c * 16 + i * 8 + row;
                (*meta.add(32 + off) as i32, *meta.add(96 + off) as i32)
            };
            let a = _mm256_load_si256(y.sums[2 * s].as_ptr().cast());
            let b = _mm256_load_si256(y.sums[2 * s + 1].as_ptr().cast());
            let sum = _mm512_cvtepi16_epi32(_mm256_add_epi16(a, b));
            mins = _mm512_add_epi32(mins, _mm512_mullo_epi32(sum, _mm512_set1_epi32(min)));
            total = _mm512_add_epi32(total, _mm512_mullo_epi32(dot, _mm512_set1_epi32(scale)));
        }
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let (dw, dminw) = if meta.is_null() {
        (f16_to_f32(x.d), f16_to_f32(x.dmin))
    } else {
        let d16 = u16::from_le_bytes([*meta.add(row * 2), *meta.add(row * 2 + 1)]);
        let m16 = u16::from_le_bytes([*meta.add(16 + row * 2), *meta.add(16 + row * 2 + 1)]);
        (f16_to_f32(d16), f16_to_f32(m16))
    };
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
            for (g, tile) in tiles.chunks_exact(nb).enumerate() {
                let mut r = 0usize;
                if !x86_rows.is_empty() {
                    while r + 2 <= rows {
                        let mut s0 = _mm512_setzero_ps();
                        let mut s1 = _mm512_setzero_ps();
                        let m0base = x86_rows.as_ptr().add((r / 8) * nb * 1184 + 1024);
                        let m1base = x86_rows.as_ptr().add(((r + 1) / 8) * nb * 1184 + 1024);
                        for b in 0..nb {
                            let (a, c) = block4x2(
                                x.get_unchecked(r * nb + b),
                                x.get_unchecked((r + 1) * nb + b),
                                tile.get_unchecked(b),
                                m0base.add(b * 1184),
                                m1base.add(b * 1184),
                                r % 8,
                                (r + 1) % 8,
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
                }
                while r < rows {
                    let mut sum = _mm512_setzero_ps();
                    let row_meta = if x86_rows.is_empty() {
                        core::ptr::null()
                    } else {
                        unsafe { x86_rows.as_ptr().add((r / 8) * nb * 1184 + 1024) }
                    };
                    for b in 0..nb {
                        let meta = if row_meta.is_null() {
                            row_meta
                        } else {
                            unsafe { row_meta.add(b * 1184) }
                        };
                        sum = _mm512_add_ps(
                            sum,
                            $block(x.get_unchecked(r * nb + b), tile.get_unchecked(b), meta, r % 8),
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
kernel!(q4, BlockQ4_K, block4);
