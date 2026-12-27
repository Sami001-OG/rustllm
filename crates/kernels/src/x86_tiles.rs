#![allow(dead_code)]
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
        ) -> usize {
            for (g, tile) in tiles.chunks_exact(nb).enumerate() {
                for r in 0..rows {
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
                }
            }
            tiles.len() / nb * 16
        }
    };
}
kernel!(q4, BlockQ4_K, block4);
kernel!(q6, BlockQ6_K, block6);
