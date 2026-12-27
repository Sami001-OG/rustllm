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
unsafe fn block4(x: &BlockQ4_K, y: &Tile) -> __m512 {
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
            let (scale, min) = get_scale_min_k4(s, &x.scales);
            let a = _mm256_load_si256(y.sums[2 * s].as_ptr().cast());
            let b = _mm256_load_si256(y.sums[2 * s + 1].as_ptr().cast());
            let sum = _mm512_cvtepi16_epi32(_mm256_add_epi16(a, b));
            mins = _mm512_add_epi32(mins, _mm512_mullo_epi32(sum, _mm512_set1_epi32(min as i32)));
            total = _mm512_add_epi32(
                total,
                _mm512_mullo_epi32(dot, _mm512_set1_epi32(scale as i32)),
            );
        }
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let scale = _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x.d)));
    let min = _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x.dmin)));
    _mm512_sub_ps(
        _mm512_mul_ps(scale, _mm512_cvtepi32_ps(total)),
        _mm512_mul_ps(min, _mm512_cvtepi32_ps(mins)),
    )
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block6(x: &BlockQ6_K, y: &Tile) -> __m512 {
    let mut total = _mm512_setzero_si512();
    for s in 0..16 {
        let sum = _mm512_cvtepi16_epi32(_mm256_load_si256(y.sums[s].as_ptr().cast()));
        let mut dot = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32(sum, 5));
        for j in 0..4 {
            let l =
                x.ql.as_ptr()
                    .add(s / 8 * 64 + s % 4 * 16 + 4 * j)
                    .cast::<u32>()
                    .read_unaligned();
            let h =
                x.qh.as_ptr()
                    .add(s / 8 * 32 + s % 2 * 16 + 4 * j)
                    .cast::<u32>()
                    .read_unaligned();
            let q = ((l >> (s & 4)) & 0x0f0f0f0f) | (((h >> (s & 6)) & 0x03030303) << 4);
            let a = _mm512_load_si512(y.qs[s * 4 + j].as_ptr().cast());
            dot = _mm512_dpbusd_epi32(dot, _mm512_set1_epi32(q as i32), a);
        }
        total = _mm512_add_epi32(
            total,
            _mm512_mullo_epi32(dot, _mm512_set1_epi32(x.scales[s] as i32)),
        );
    }
    let d = _mm512_mul_ps(
        _mm512_load_ps(y.d.as_ptr()),
        _mm512_set1_ps(f16_to_f32(x.d)),
    );
    _mm512_mul_ps(d, _mm512_cvtepi32_ps(total))
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block4x4(x: [&BlockQ4_K; 4], y: &Tile) -> [__m512; 4] {
    let zero = _mm512_setzero_si512();
    let mut totals = [zero; 4];
    let mut mins = [zero; 4];
    for c in 0..4 {
        let mut lo = [zero; 4];
        let mut hi = [zero; 4];
        for j in 0..8 {
            let a = _mm512_load_si512(y.qs[c * 16 + j].as_ptr().cast());
            let b = _mm512_load_si512(y.qs[c * 16 + 8 + j].as_ptr().cast());
            for r in 0..4 {
                let q = x[r]
                    .qs
                    .as_ptr()
                    .add(c * 32 + j * 4)
                    .cast::<i32>()
                    .read_unaligned();
                lo[r] = _mm512_dpbusd_epi32(lo[r], _mm512_set1_epi32(q & 0x0f0f0f0f), a);
                hi[r] = _mm512_dpbusd_epi32(hi[r], _mm512_set1_epi32((q >> 4) & 0x0f0f0f0f), b);
            }
        }
        for (i, dots) in [lo, hi].into_iter().enumerate() {
            let s = 2 * c + i;
            let a = _mm256_load_si256(y.sums[2 * s].as_ptr().cast());
            let b = _mm256_load_si256(y.sums[2 * s + 1].as_ptr().cast());
            let sum = _mm512_cvtepi16_epi32(_mm256_add_epi16(a, b));
            for r in 0..4 {
                let (scale, min) = get_scale_min_k4(s, &x[r].scales);
                mins[r] = _mm512_add_epi32(
                    mins[r],
                    _mm512_mullo_epi32(sum, _mm512_set1_epi32(min as i32)),
                );
                totals[r] = _mm512_add_epi32(
                    totals[r],
                    _mm512_mullo_epi32(dots[r], _mm512_set1_epi32(scale as i32)),
                );
            }
        }
    }
    let d = _mm512_load_ps(y.d.as_ptr());
    let mut out = [_mm512_setzero_ps(); 4];
    for r in 0..4 {
        let scale = _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x[r].d)));
        let min = _mm512_mul_ps(d, _mm512_set1_ps(f16_to_f32(x[r].dmin)));
        out[r] = _mm512_sub_ps(
            _mm512_mul_ps(scale, _mm512_cvtepi32_ps(totals[r])),
            _mm512_mul_ps(min, _mm512_cvtepi32_ps(mins[r])),
        );
    }
    out
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn block6x4(x: [&BlockQ6_K; 4], y: &Tile) -> [__m512; 4] {
    let zero = _mm512_setzero_si512();
    let mut totals = [zero; 4];
    for s in 0..16 {
        let sum = _mm512_cvtepi16_epi32(_mm256_load_si256(y.sums[s].as_ptr().cast()));
        let neg = _mm512_sub_epi32(zero, _mm512_slli_epi32(sum, 5));
        let mut dots = [neg; 4];
        for j in 0..4 {
            let a = _mm512_load_si512(y.qs[s * 4 + j].as_ptr().cast());
            for r in 0..4 {
                let l = x[r]
                    .ql
                    .as_ptr()
                    .add(s / 8 * 64 + s % 4 * 16 + 4 * j)
                    .cast::<u32>()
                    .read_unaligned();
                let h = x[r]
                    .qh
                    .as_ptr()
                    .add(s / 8 * 32 + s % 2 * 16 + 4 * j)
                    .cast::<u32>()
                    .read_unaligned();
                let q = ((l >> (s & 4)) & 0x0f0f0f0f) | (((h >> (s & 6)) & 0x03030303) << 4);
                dots[r] = _mm512_dpbusd_epi32(dots[r], _mm512_set1_epi32(q as i32), a);
            }
        }
        for r in 0..4 {
            totals[r] = _mm512_add_epi32(
                totals[r],
                _mm512_mullo_epi32(dots[r], _mm512_set1_epi32(x[r].scales[s] as i32)),
            );
        }
    }
    let dtile = _mm512_load_ps(y.d.as_ptr());
    let mut out = [_mm512_setzero_ps(); 4];
    for r in 0..4 {
        let d = _mm512_mul_ps(dtile, _mm512_set1_ps(f16_to_f32(x[r].d)));
        out[r] = _mm512_mul_ps(d, _mm512_cvtepi32_ps(totals[r]));
    }
    out
}

macro_rules! kernel {
    ($name:ident, $ty:ty, $block:ident, $block4:ident) => {
        #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
        pub unsafe fn $name(
            x: &[$ty],
            tiles: &[Tile],
            nb: usize,
            rows: usize,
            out: *mut f32,
            stride: usize,
        ) -> usize {
            for (g, tile) in tiles.chunks_exact(nb).enumerate() {
                let mut r = 0;
                while r + 4 <= rows {
                    let mut sums = [_mm512_setzero_ps(); 4];
                    for b in 0..nb {
                        let y = tile.get_unchecked(b);
                        let x0 = x.get_unchecked(r * nb + b);
                        let x1 = x.get_unchecked((r + 1) * nb + b);
                        let x2 = x.get_unchecked((r + 2) * nb + b);
                        let x3 = x.get_unchecked((r + 3) * nb + b);
                        let res = $block4([x0, x1, x2, x3], y);
                        sums[0] = _mm512_add_ps(sums[0], res[0]);
                        sums[1] = _mm512_add_ps(sums[1], res[1]);
                        sums[2] = _mm512_add_ps(sums[2], res[2]);
                        sums[3] = _mm512_add_ps(sums[3], res[3]);
                    }
                    let values: [[f32; 16]; 4] = core::mem::transmute(sums);
                    for t in 0..16 {
                        let base = out.add((g * 16 + t) * stride + r);
                        *base = values[0][t];
                        *base.add(1) = values[1][t];
                        *base.add(2) = values[2][t];
                        *base.add(3) = values[3][t];
                    }
                    r += 4;
                }
                while r < rows {
                    let mut sum = _mm512_setzero_ps();
                    for b in 0..nb {
                        sum = _mm512_add_ps(
                            sum,
                            $block(x.get_unchecked(r * nb + b), tile.get_unchecked(b)),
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
kernel!(q4, BlockQ4_K, block4, block4x4);
kernel!(q6, BlockQ6_K, block6, block6x4);
