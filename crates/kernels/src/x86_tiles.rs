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
unsafe fn block4(x: &BlockQ4_K, y: &Tile, meta: *const u8, row: usize) -> __m512 {
    let zero = _mm512_setzero_si512();
    let mut total = zero;
    let mut mins = zero;
    let m4_256 = _mm256_set1_epi8(0x0f);
    for c in 0..4 {
        let mut lo = zero;
        let mut hi = zero;
        let raw = _mm256_loadu_si256(x.qs.as_ptr().add(c * 32).cast());
        let qlo = _mm256_and_si256(raw, m4_256);
        let qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4_256);
        let packed = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
        for j in 0..8 {
            let wlo = _mm512_permutexvar_epi32(_mm512_set1_epi32(j as i32), packed);
            let whi = _mm512_permutexvar_epi32(_mm512_set1_epi32(8 + j as i32), packed);
            let a = _mm512_load_si512(y.qs[c * 16 + j].as_ptr().cast());
            let b = _mm512_load_si512(y.qs[c * 16 + 8 + j].as_ptr().cast());
            lo = _mm512_dpbusd_epi32(lo, wlo, a);
            hi = _mm512_dpbusd_epi32(hi, whi, b);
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
                for r in 0..rows {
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
                }
            }
            tiles.len() / nb * 16
        }
    };
}
kernel!(q4, BlockQ4_K, block4);
