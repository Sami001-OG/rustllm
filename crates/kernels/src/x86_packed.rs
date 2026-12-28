//! Eight-row interleaved Q4_K / Q6_K layouts for AVX-512 VNNI decode.
//!
//! The packed byte count equals `packed_bytes_for(Q4_K/Q6_K, rows, cols)`
//! when `rows` is a multiple of eight. Each output row occupies one of eight
//! lanes; scale metadata is pre-unpacked and activation vectors are broadcast
//! once per eight rows, eliminating horizontal reductions per block and row.

#![cfg(target_arch = "x86_64")]

use crate::quant::*;
use bytemuck::{Pod, Zeroable};

use core::arch::asm;
use core::arch::x86_64::*;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct Q4Block {
    pub meta: [u8; 128],
    pub qs: [u8; 1024],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct Q6Block {
    pub ql: [u8; 1024],
    pub qh: [u8; 512],
    pub scales: [u8; 128],
    pub d: [u16; 8],
    pub pad: [u8; 48],
}

unsafe impl Zeroable for Q4Block { fn zeroed() -> Self { unsafe { core::mem::zeroed() } } }
unsafe impl Pod for Q4Block {}
unsafe impl Zeroable for Q6Block { fn zeroed() -> Self { unsafe { core::mem::zeroed() } } }
unsafe impl Pod for Q6Block {}

const _: () = {
    assert!(core::mem::size_of::<Q4Block>() == 1152);
    assert!(core::mem::size_of::<Q6Block>() == 1728);
    assert!(core::mem::size_of::<Q4Block>() == 18 * 64);
    assert!(core::mem::size_of::<Q6Block>() == 27 * 64);
};

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedChunk([u8; 64]);
unsafe impl Zeroable for AlignedChunk {
    fn zeroed() -> Self {
        Self([0; 64])
    }
}
unsafe impl Pod for AlignedChunk {}

/// 64-byte aligned packed weight storage for the x86 GEMV layouts.
pub struct X86Packed {
    chunks: Vec<AlignedChunk>,
    bytes: usize,
}

impl X86Packed {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.chunks.as_ptr().cast::<u8>(), self.bytes) }
    }
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}

impl core::ops::Deref for X86Packed {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for X86Packed {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Expected byte length of the aligned x86 packed layout, if supported.
pub fn packed_bytes_x86(ty: TensorType, nrows: usize, ncols: usize) -> Option<usize> {
    if nrows == 0 || !nrows.is_multiple_of(8) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return None;
    }
    let blocks = (nrows / 8) * (ncols / QK_K);
    match ty {
        TensorType::Q4_K => blocks.checked_mul(core::mem::size_of::<Q4Block>()),
        TensorType::Q6_K => {
            let size = if q6_uses_compact_vnni256(ncols) {
                core::mem::size_of::<Q6BlockAmd>()
            } else {
                core::mem::size_of::<Q6Block>()
            };
            blocks.checked_mul(size)
        }
        _ => None,
    }
}

/// Whether Q6_K tensors of this width use the compact AMD VNNI-256 layout.
pub fn q6_uses_compact_vnni256(ncols: usize) -> bool {
    ncols.is_multiple_of(QK_K) && ncols / QK_K <= 128 && crate::x86::prefer_vnni256_q6()
}
/// Ask Linux to back large packed weight buffers with transparent huge pages
/// to cut TLB pressure during long decode sweeps. Best-effort only. Call this
/// before first-touching the allocation so huge pages are faulted in eagerly.
#[cfg(target_os = "linux")]
fn hugepage_hint_raw(ptr: *const u8, len: usize) {
    if len < (2 << 20) {
        return;
    }
    let start = (ptr as usize) & !4095usize;
    let end = (ptr as usize + len + 4095) & !4095usize;
    let ret: i64;
    unsafe {
        core::arch::asm!(
            "syscall",
            in("rax") 28i64,
            in("rdi") start as i64,
            in("rsi") (end - start) as i64,
            in("rdx") 14i64,
            lateout("rcx") _,
            lateout("r11") _,
            lateout("rax") ret,
            options(nostack)
        );
    }
    let _ = ret;
}

#[cfg(not(target_os = "linux"))]
fn hugepage_hint_raw(_ptr: *const u8, _len: usize) {}



/// Experimental 16-row expanded Q6_K block for 512-bit VNNI decode.
#[cfg(test)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Q6Block16 {
    pub qs: [u8; 4096],
    pub scales: [u8; 256],
    pub d: [u16; 16],
}
#[cfg(test)]
unsafe impl Zeroable for Q6Block16 { fn zeroed() -> Self { unsafe { core::mem::zeroed() } } }
#[cfg(test)]
unsafe impl Pod for Q6Block16 {}

#[cfg(test)]
const _: () = {
    assert!(core::mem::size_of::<Q6Block16>() == 4384);
};

pub(crate) fn pack_q4(data: &[u8], nrows: usize, ncols: usize) -> Result<X86Packed, String> {
    if nrows == 0 || !nrows.is_multiple_of(8) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("x86 Q4_K packing needs non-zero rows multiple of 8 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(144)).ok_or("Q4_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q4_K raw length {} != {need}", data.len()));
    }
    let blocks = nrows / 8 * nb;
    let chunks = (blocks * core::mem::size_of::<Q4Block>()).div_ceil(64);
    let mut storage: Vec<AlignedChunk> = Vec::new();
    storage.try_reserve_exact(chunks).map_err(|_| "Q4_K packed allocation failed".to_string())?;
    hugepage_hint_raw(storage.as_ptr().cast(), chunks * core::mem::size_of::<AlignedChunk>());
    storage.resize(chunks, AlignedChunk::zeroed());
    let out: &mut [Q4Block] = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<Q4Block>(), blocks)
    };
    for g in 0..nrows / 8 {
        for b in 0..nb {
            let dst = &mut out[g * nb + b];
            let mut scv = [[0u8; 8]; 8];
            let mut mnv = [[0u8; 8]; 8];
            for r in 0..8 {
                let raw = &data[((g * 8 + r) * nb + b) * 144..][..144];
                dst.meta[r * 2..r * 2 + 2].copy_from_slice(&raw[0..2]);
                dst.meta[16 + r * 2..16 + r * 2 + 2].copy_from_slice(&raw[2..4]);
                let scales: &[u8; K_SCALE_SIZE] = raw[4..16].try_into().unwrap();
                for s in 0..8 {
                    let (sc, mn) = get_scale_min_k4(s, scales);
                    scv[s][r] = sc;
                    mnv[s][r] = mn;
                }
                for c in 0..4 {
                    for j in 0..4 {
                        let src = 16 + c * 32 + j * 8;
                        let off = ((c * 4 + j) * 64) + r * 8;
                        dst.qs[off..off + 8].copy_from_slice(&raw[src..src + 8]);
                    }
                }
            }
            for c in 0..4 {
                let base = 32 + c * 24;
                for (f, vals) in [
                    (0usize, scv[2 * c]),
                    (1usize, scv[2 * c + 1]),
                    (2usize, mnv[2 * c]),
                    (3usize, mnv[2 * c + 1]),
                ] {
                    let mut packed = 0u64;
                    for r in 0..8 {
                        packed |= ((vals[r] & 0x3f) as u64) << (6 * r);
                    }
                    dst.meta[base + f * 6..base + f * 6 + 6]
                        .copy_from_slice(&packed.to_le_bytes()[..6]);
                }
            }
        }
    }
    let bytes = blocks * core::mem::size_of::<Q4Block>();
    let packed = X86Packed { chunks: storage, bytes };
    Ok(packed)
}

pub(crate) fn pack_q6(data: &[u8], nrows: usize, ncols: usize) -> Result<X86Packed, String> {
    if nrows == 0 || !nrows.is_multiple_of(8) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("x86 Q6_K packing needs non-zero rows multiple of 8 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(210)).ok_or("Q6_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q6_K raw length {} != {need}", data.len()));
    }
    let blocks = nrows / 8 * nb;
    let chunks = (blocks * core::mem::size_of::<Q6Block>()).div_ceil(64);
    let mut storage: Vec<AlignedChunk> = Vec::new();
    storage.try_reserve_exact(chunks).map_err(|_| "Q6_K packed allocation failed".to_string())?;
    hugepage_hint_raw(storage.as_ptr().cast(), chunks * core::mem::size_of::<AlignedChunk>());
    storage.resize(chunks, AlignedChunk::zeroed());
    let out: &mut [Q6Block] = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<Q6Block>(), blocks)
    };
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
    let bytes = blocks * core::mem::size_of::<Q6Block>();
    let packed = X86Packed { chunks: storage, bytes };
    Ok(packed)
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

#[inline(always)]
unsafe fn unpack_field6(ptr: *const u8) -> u64 {
    let raw = (ptr as *const u64).read_unaligned() & 0x0000_FFFF_FFFF_FFFF;
    let out: u64;
    asm!(
        "pdep {mask}, {src}, {out}",
        mask = in(reg) 0x3F3F_3F3F_3F3F_3F3Fu64,
        src = in(reg) raw,
        out = out(reg) out,
        options(nostack, nomem, pure, att_syntax)
    );
    out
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
                let fb = meta.add(32 + c * 24);
                let sc_lo = dup8_i32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                    unpack_field6(fb) as i64,
                )));
                let sc_hi = dup8_i32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                    unpack_field6(fb.add(6)) as i64,
                )));
                total = _mm512_add_epi32(total, _mm512_mullo_epi32(lo, sc_lo));
                total = _mm512_add_epi32(total, _mm512_mullo_epi32(hi, sc_hi));
                let mn_lo = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                    unpack_field6(fb.add(12)) as i64,
                ));
                let mn_hi = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                    unpack_field6(fb.add(18)) as i64,
                ));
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
    let c30 = _mm512_set1_epi8(0x30);
    let zero = _mm512_setzero_si512();
    for g in 0..groups {
        let mut fsum = _mm512_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let mut total = zero;
            macro_rules! chunk {
                ($d0:ident, $d1:ident, $d2:ident, $d3:ident, $h:expr, $j:expr) => {{
                    let qh = _mm512_loadu_si512(
                        blk.qh.as_ptr().add(($h * 4 + $j) * 64) as *const __m512i,
                    );
                    let ql0 = _mm512_loadu_si512(
                        blk.ql.as_ptr().add(($h * 8 + $j) * 64) as *const __m512i,
                    );
                    let ql1 = _mm512_loadu_si512(
                        blk.ql.as_ptr().add(($h * 8 + 4 + $j) * 64) as *const __m512i,
                    );
                    let b0 = _mm512_slli_epi16(_mm512_and_si512(qh, m3), 4);
                    let b2 = _mm512_and_si512(_mm512_slli_epi16(qh, 2), c30);
                    let b4 = _mm512_and_si512(qh, c30);
                    let b6 = _mm512_and_si512(_mm512_srli_epi16(qh, 2), c30);
                    let q1 = _mm512_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                    let q3 = _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16(ql0, 4), m4, b4);
                    let q2 = _mm512_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                    let q4 = _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16(ql1, 4), m4, b6);
                    let yp = yb.qs.as_ptr().add($h * 128 + $j * 8);
                    $d0 = _mm512_dpbusd_epi32($d0, q1, _mm512_set1_epi64(yp.cast::<i64>().read_unaligned()));
                    $d1 = _mm512_dpbusd_epi32($d1, q2, _mm512_set1_epi64(yp.add(32).cast::<i64>().read_unaligned()));
                    $d2 = _mm512_dpbusd_epi32($d2, q3, _mm512_set1_epi64(yp.add(64).cast::<i64>().read_unaligned()));
                    $d3 = _mm512_dpbusd_epi32($d3, q4, _mm512_set1_epi64(yp.add(96).cast::<i64>().read_unaligned()));
                }};
            }
            macro_rules! scale_add {
                ($dot:expr, $s:expr) => {{
                    let dot = _mm512_mask_sub_epi32(
                        $dot,
                        0x5555,
                        $dot,
                        _mm512_set1_epi32(32 * yb.bsums[$s] as i32),
                    );
                    let sc = dup8_i32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        blk.scales.as_ptr().add($s * 8) as *const __m128i,
                    )));
                    total = _mm512_add_epi32(total, _mm512_mullo_epi32(dot, sc));
                }};
            }
            macro_rules! pair {
                ($h:expr, $jp:expr) => {{
                    let mut d0 = zero;
                    let mut d1 = zero;
                    let mut d2 = zero;
                    let mut d3 = zero;
                    chunk!(d0, d1, d2, d3, $h, $jp * 2);
                    chunk!(d0, d1, d2, d3, $h, $jp * 2 + 1);
                    scale_add!(d0, $h * 8 + $jp);
                    scale_add!(d1, $h * 8 + 2 + $jp);
                    scale_add!(d2, $h * 8 + 4 + $jp);
                    scale_add!(d3, $h * 8 + 6 + $jp);
                }};
            }
            pair!(0, 0);
            pair!(0, 1);
            pair!(1, 0);
            pair!(1, 1);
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

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dup4_idx() -> __m256i {
    _mm256_set_epi32(3, 3, 2, 2, 1, 1, 0, 0)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dup4_hi_idx() -> __m256i {
    _mm256_set_epi32(7, 7, 6, 6, 5, 5, 4, 4)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fold4_idx() -> __m256i {
    _mm256_set_epi32(5, 5, 4, 4, 1, 1, 0, 0)
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_q4_avx2(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    let blocks: &[Q4Block] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
    let idx_lo = dup4_idx();
    let idx_hi = dup4_hi_idx();
    let fold_idx = fold4_idx();
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let dy = _mm256_set1_ps(yb.d);
            let meta = blk.meta.as_ptr();
            // Affine mins for all eight rows.
            let mut mn8 = zero;
            for c in 0..4usize {
                let fb = meta.add(32 + c * 24);
                let mn_lo = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                    unpack_field6(fb.add(12)) as i64,
                ));
                let mn_hi = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                    unpack_field6(fb.add(18)) as i64,
                ));
                let p0 = yb.bsums[4 * c] as i32 + yb.bsums[4 * c + 1] as i32;
                let p1 = yb.bsums[4 * c + 2] as i32 + yb.bsums[4 * c + 3] as i32;
                mn8 = _mm256_add_epi32(mn8, _mm256_mullo_epi32(mn_lo, _mm256_set1_epi32(p0)));
                mn8 = _mm256_add_epi32(mn8, _mm256_mullo_epi32(mn_hi, _mm256_set1_epi32(p1)));
            }
            let mnf = _mm256_cvtepi32_ps(mn8);
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(meta.cast::<__m128i>()));
            let dm8 = _mm256_cvtph_ps(_mm_loadu_si128(meta.add(16).cast::<__m128i>()));
            let out_half = |half: usize, fsum: &mut __m256| {
                let mut total = zero;
                let row_off = half * 32;
                for c in 0..4usize {
                    let mut lo16 = zero;
                    let mut hi16 = zero;
                    for j in 0..4usize {
                        let off = ((c * 4 + j) * 64) + row_off;
                        let q = _mm256_loadu_si256(blk.qs.as_ptr().add(off) as *const __m256i);
                        let wlo = _mm256_and_si256(q, m4);
                        let whi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                        let ylo = _mm256_set1_epi64x(
                            yb.qs.as_ptr().add(c * 64 + j * 8).cast::<i64>().read_unaligned(),
                        );
                        let yhi = _mm256_set1_epi64x(
                            yb.qs.as_ptr().add(c * 64 + 32 + j * 8).cast::<i64>().read_unaligned(),
                        );
                        lo16 = _mm256_add_epi16(lo16, _mm256_maddubs_epi16(wlo, ylo));
                        hi16 = _mm256_add_epi16(hi16, _mm256_maddubs_epi16(whi, yhi));
                    }
                    let lo = _mm256_madd_epi16(lo16, ones);
                    let hi = _mm256_madd_epi16(hi16, ones);
                    let idx = if half == 0 { idx_lo } else { idx_hi };
                    let fb = meta.add(32 + c * 24);
                    let sc_lo = _mm256_permutevar8x32_epi32(
                        _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                            unpack_field6(fb) as i64,
                        )),
                        idx,
                    );
                    let sc_hi = _mm256_permutevar8x32_epi32(
                        _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                            unpack_field6(fb.add(6)) as i64,
                        )),
                        idx,
                    );
                    total = _mm256_add_epi32(total, _mm256_mullo_epi32(lo, sc_lo));
                    total = _mm256_add_epi32(total, _mm256_mullo_epi32(hi, sc_hi));
                }
                let idx = if half == 0 { idx_lo } else { idx_hi };
                let folded = _mm256_permutevar8x32_epi32(
                    _mm256_hadd_epi32(total, total),
                    fold_idx,
                );
                let d = _mm256_permutevar8x32_ps(d8, idx);
                let dm = _mm256_permutevar8x32_ps(dm8, idx);
                let mn = _mm256_permutevar8x32_ps(mnf, idx);
                let scale = _mm256_mul_ps(d, dy);
                let dmin = _mm256_mul_ps(dm, dy);
                let sumf = _mm256_mul_ps(_mm256_cvtepi32_ps(folded), scale);
                let minf = _mm256_mul_ps(mn, dmin);
                *fsum = _mm256_add_ps(*fsum, _mm256_sub_ps(sumf, minf));
            };
            out_half(0, &mut fsum0);
            out_half(1, &mut fsum1);
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_q6_avx2(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    let blocks: &[Q6Block] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let ones = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
    let idx_lo = dup4_idx();
    let idx_hi = dup4_hi_idx();
    let fold_idx = fold4_idx();
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let dy = _mm256_set1_ps(yb.d);
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
            macro_rules! do_half {
                ($rowoff:expr, $idx:expr, $fsum:ident) => {{
                    let rowoff: usize = $rowoff;
                    let idx = $idx;
                    let mut total = zero;
                    let mut bias = zero;
                    for h in 0..2usize {
                        for jp in 0..2usize {
                            let mut p0 = zero;
                            let mut p1 = zero;
                            let mut p2 = zero;
                            let mut p3 = zero;
                            for hh in 0..2usize {
                                let j = jp * 2 + hh;
                                let qh = _mm256_loadu_si256(
                                    blk.qh.as_ptr().add((h * 4 + j) * 64 + rowoff).cast(),
                                );
                                let ql0 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + j) * 64 + rowoff).cast(),
                                );
                                let ql1 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + rowoff).cast(),
                                );
                                let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                                let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                                let b4 = _mm256_and_si256(qh, c30);
                                let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                                let q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4), b0);
                                let q3 = _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                    b4,
                                );
                                let q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4), b2);
                                let q4 = _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                    b6,
                                );
                                let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                                p0 = _mm256_add_epi16(
                                    p0,
                                    _mm256_maddubs_epi16(
                                        q1,
                                        _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned()),
                                    ),
                                );
                                p1 = _mm256_add_epi16(
                                    p1,
                                    _mm256_maddubs_epi16(
                                        q2,
                                        _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned()),
                                    ),
                                );
                                p2 = _mm256_add_epi16(
                                    p2,
                                    _mm256_maddubs_epi16(
                                        q3,
                                        _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned()),
                                    ),
                                );
                                p3 = _mm256_add_epi16(
                                    p3,
                                    _mm256_maddubs_epi16(
                                        q4,
                                        _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned()),
                                    ),
                                );
                            }
                            macro_rules! apply {
                                ($p:expr, $s:expr) => {{
                                    let s: usize = $s;
                                    let d = _mm256_madd_epi16($p, ones);
                                    let sc = _mm256_permutevar8x32_epi32(
                                        _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                            blk.scales.as_ptr().add(s * 8).cast(),
                                        )),
                                        idx,
                                    );
                                    total = _mm256_add_epi32(total, _mm256_mullo_epi32(d, sc));
                                    bias = _mm256_add_epi32(
                                        bias,
                                        _mm256_mullo_epi32(
                                            sc,
                                            _mm256_set1_epi32(32 * yb.bsums[s] as i32),
                                        ),
                                    );
                                }};
                            }
                            apply!(p0, h * 8 + jp);
                            apply!(p1, h * 8 + 2 + jp);
                            apply!(p2, h * 8 + 4 + jp);
                            apply!(p3, h * 8 + 6 + jp);
                        }
                    }
                    let folded = _mm256_sub_epi32(
                        _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(total, total), fold_idx),
                        bias,
                    );
                    let d = _mm256_permutevar8x32_ps(d8, idx);
                    let scale = _mm256_mul_ps(d, dy);
                    $fsum = _mm256_add_ps(
                        $fsum,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(folded), scale),
                    );
                }};
            }
            do_half!(0, idx_lo, fsum0);
            do_half!(32, idx_hi, fsum1);
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}


#[cfg(test)]
#[inline]
fn q6u(raw: &[u8], col: usize) -> u8 {
    let ql = &raw[0..128];
    let qh = &raw[128..192];
    let h = col / 128;
    let l = col % 128;
    if l < 32 {
        (ql[h * 64 + l] & 0x0f) | ((qh[h * 32 + l] & 3) << 4)
    } else if l < 64 {
        let idx = l - 32;
        (ql[h * 64 + 32 + idx] & 0x0f) | (((qh[h * 32 + idx] >> 2) & 3) << 4)
    } else if l < 96 {
        let idx = l - 64;
        (ql[h * 64 + idx] >> 4) | (((qh[h * 32 + idx] >> 4) & 3) << 4)
    } else {
        let idx = l - 96;
        (ql[h * 64 + 32 + idx] >> 4) | (((qh[h * 32 + idx] >> 6) & 3) << 4)
    }
}

/// Pack Q6_K into 16-row expanded-byte blocks (rows must be multiple of 16).
#[cfg(test)]
pub(crate) fn pack_q6_16(data: &[u8], nrows: usize, ncols: usize) -> Result<Vec<u8>, String> {
    if nrows == 0 || !nrows.is_multiple_of(16) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("x86 Q6_K16 packing needs non-zero rows multiple of 16 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(210)).ok_or("Q6_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q6_K raw length {} != {need}", data.len()));
    }
    let blocks = nrows / 16 * nb;
    let mut out: Vec<Q6Block16> = Vec::new();
    out.try_reserve_exact(blocks).map_err(|_| "Q6_K packed allocation failed".to_string())?;
    out.resize(blocks, Q6Block16::zeroed());
    for g in 0..nrows / 16 {
        for b in 0..nb {
            let dst = &mut out[g * nb + b];
            for r in 0..16 {
                let raw = &data[((g * 16 + r) * nb + b) * 210..][..210];
                dst.d[r] = u16::from_le_bytes([raw[208], raw[209]]);
                for s in 0..16 {
                    dst.scales[s * 16 + r] = raw[192 + s];
                }
            }
            // Pack 4-K chunks contiguous: qs[g*256 + c*64 + r*4 + j].
            for s in 0..16 {
                for c in 0..4 {
                    for r in 0..16 {
                        let raw = &data[((g * 16 + r) * nb + b) * 210..][..210];
                        for j in 0..4 {
                            dst.qs[s * 256 + c * 64 + r * 4 + j] = q6u(raw, s * 16 + c * 4 + j);
                        }
                    }
                }
            }
        }
    }
    Ok(bytemuck::cast_slice(&out).to_vec())
}

#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q6_16(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len() / 16;
    if groups == 0 || nb == 0 {
        return;
    }
    let blocks: &[Q6Block16] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    for g in 0..groups {
        let mut fsum = _mm512_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let mut total = _mm512_setzero_si512();
            for s in 0..16 {
                let qbase = blk.qs.as_ptr().add(s * 256);
                let ybase = yb.qs.as_ptr().add(s * 16);
                let mut acc = _mm512_setzero_si512();
                for c in 0..4 {
                    let q = _mm512_loadu_si512(qbase.add(c * 64).cast::<__m512i>());
                    let yv = _mm512_set1_epi32(ybase.add(c * 4).cast::<i32>().read_unaligned());
                    acc = _mm512_dpbusd_epi32(acc, q, yv);
                }
                let bs = 32 * yb.bsums[s] as i32;
                acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(bs));
                let sc = _mm512_cvtepi8_epi32(_mm_loadu_si128(blk.scales.as_ptr().add(s * 16).cast()));
                total = _mm512_add_epi32(total, _mm512_mullo_epi32(acc, sc));
            }
            let dv = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(blk.d.as_ptr().cast())),
                _mm512_set1_ps(yb.d),
            );
            fsum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(total), dv, fsum);
        }
        _mm512_storeu_ps(out.as_mut_ptr().add(g * 16), fsum);
    }
}

#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q6_vnni256(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    if nb > 128 {
        // Unusual ultra-wide layers: use the general kernel so the stack
        // correction table stays bounded.
        gemv_q6(data, nb, y, out);
        return;
    }
    let blocks: &[Q6Block] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let idx_lo = dup4_idx();
    let idx_hi = dup4_hi_idx();
    let swap_idx = _mm256_set_epi32(6, 7, 4, 5, 2, 3, 0, 1);
    let mut corr_buf = core::mem::MaybeUninit::<[u64; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut u64;
    for (b, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            *corr_ptr.add(b * 16 + s) = (32 * yb.bsums[s] as i32 as u32) as u64;
        }
    }
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let dy = _mm256_set1_ps(yb.d);
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
            macro_rules! do_half {
                ($rowoff:expr, $idx:expr, $fsum:ident) => {{
                    let rowoff: usize = $rowoff;
                    let idx = $idx;
                    let mut total = _mm256_setzero_si256();
                    for h in 0..2usize {
                        for jp in 0..2usize {
                            let mut d0 = _mm256_setzero_si256();
                            let mut d1 = _mm256_setzero_si256();
                            let mut d2 = _mm256_setzero_si256();
                            let mut d3 = _mm256_setzero_si256();
                            for hh in 0..2usize {
                                let j = jp * 2 + hh;
                                let qh = _mm256_loadu_si256(
                                    blk.qh.as_ptr().add((h * 4 + j) * 64 + rowoff).cast(),
                                );
                                let ql0 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + j) * 64 + rowoff).cast(),
                                );
                                let ql1 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + rowoff).cast(),
                                );
                                let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                                let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                                let b4 = _mm256_and_si256(qh, c30);
                                let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                                let q1 = _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                                let q3 = _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql0, 4),
                                    m4,
                                    b4,
                                );
                                let q2 = _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                                let q4 = _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql1, 4),
                                    m4,
                                    b6,
                                );
                                let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                                d0 = _mm256_dpbusd_epi32(
                                    d0,
                                    q1,
                                    _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned()),
                                );
                                d1 = _mm256_dpbusd_epi32(
                                    d1,
                                    q2,
                                    _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned()),
                                );
                                d2 = _mm256_dpbusd_epi32(
                                    d2,
                                    q3,
                                    _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned()),
                                );
                                d3 = _mm256_dpbusd_epi32(
                                    d3,
                                    q4,
                                    _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned()),
                                );
                            }
                            macro_rules! apply {
                                ($d:expr, $s:expr) => {{
                                    let s: usize = $s;
                                    let corr = _mm256_set1_epi64x(*corr_ptr.add(b * 16 + s) as i64);
                                    let dc = _mm256_sub_epi32($d, corr);
                                    let sc = _mm256_permutevar8x32_epi32(
                                        _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                            blk.scales.as_ptr().add(s * 8).cast(),
                                        )),
                                        idx,
                                    );
                                    total = _mm256_add_epi32(total, _mm256_mullo_epi32(dc, sc));
                                }};
                            }
                            apply!(d0, h * 8 + jp);
                            apply!(d1, h * 8 + 2 + jp);
                            apply!(d2, h * 8 + 4 + jp);
                            apply!(d3, h * 8 + 6 + jp);
                        }
                    }
                    let folded = _mm256_add_epi32(
                        total,
                        _mm256_permutevar8x32_epi32(total, swap_idx),
                    );
                    let d = _mm256_permutevar8x32_ps(d8, idx);
                    let scale = _mm256_mul_ps(d, dy);
                    $fsum = _mm256_add_ps(
                        $fsum,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(folded), scale),
                    );
                }};
            }
            do_half!(0, idx_lo, fsum0);
            do_half!(32, idx_hi, fsum1);
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}


/// Variant testing shared scale loads across both 4-row halves.
#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q6_vnni256_v2(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    if nb > 128 {
        gemv_q6(data, nb, y, out);
        return;
    }
    let blocks: &[Q6Block] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let idx_lo = dup4_idx();
    let idx_hi = dup4_hi_idx();
    let swap_idx = _mm256_set_epi32(6, 7, 4, 5, 2, 3, 0, 1);
    let mut corr_buf = core::mem::MaybeUninit::<[u64; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut u64;
    for (b, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            *corr_ptr.add(b * 16 + s) = (32 * yb.bsums[s] as i32 as u32) as u64;
        }
    }
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let dy = _mm256_set1_ps(yb.d);
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
            let mut total0 = _mm256_setzero_si256();
            let mut total1 = _mm256_setzero_si256();
            macro_rules! pair {
                ($h:expr, $jp:expr) => {{
                    let h: usize = $h;
                    let jp: usize = $jp;
                    let z = _mm256_setzero_si256();
                    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
                    for hh in 0..2usize {
                        let j = jp * 2 + hh;
                        let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                        let y0 = _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned());
                        let y1 = _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned());
                        let y2 = _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned());
                        let y3 = _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned());
                        macro_rules! unpack4 {
                            ($row:expr, $d0:ident, $d1:ident, $d2:ident, $d3:ident) => {{
                                let ro = $row;
                                let qh = _mm256_loadu_si256(
                                    blk.qh.as_ptr().add((h * 4 + j) * 64 + ro).cast(),
                                );
                                let ql0 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + j) * 64 + ro).cast(),
                                );
                                let ql1 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + ro).cast(),
                                );
                                let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                                let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                                let b4 = _mm256_and_si256(qh, c30);
                                let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                                let q1 = _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                                let q2 = _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                                let q3 = _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql0, 4),
                                    m4,
                                    b4,
                                );
                                let q4 = _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql1, 4),
                                    m4,
                                    b6,
                                );
                                $d0 = _mm256_dpbusd_epi32($d0, q1, y0);
                                $d1 = _mm256_dpbusd_epi32($d1, q2, y1);
                                $d2 = _mm256_dpbusd_epi32($d2, q3, y2);
                                $d3 = _mm256_dpbusd_epi32($d3, q4, y3);
                            }};
                        }
                        unpack4!(0usize, a0, a1, a2, a3);
                        unpack4!(32usize, c0, c1, c2, c3);
                    }
                    macro_rules! apply2 {
                        ($da:expr, $dc:expr, $s:expr) => {{
                            let s: usize = $s;
                            let corr = _mm256_set1_epi64x(*corr_ptr.add(b * 16 + s) as i64);
                            let sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                blk.scales.as_ptr().add(s * 8).cast(),
                            ));
                            let sc_lo = _mm256_permutevar8x32_epi32(sc32, idx_lo);
                            let sc_hi = _mm256_permutevar8x32_epi32(sc32, idx_hi);
                            total0 = _mm256_add_epi32(
                                total0,
                                _mm256_mullo_epi32(_mm256_sub_epi32($da, corr), sc_lo),
                            );
                            total1 = _mm256_add_epi32(
                                total1,
                                _mm256_mullo_epi32(_mm256_sub_epi32($dc, corr), sc_hi),
                            );
                        }};
                    }
                    apply2!(a0, c0, h * 8 + jp);
                    apply2!(a1, c1, h * 8 + 2 + jp);
                    apply2!(a2, c2, h * 8 + 4 + jp);
                    apply2!(a3, c3, h * 8 + 6 + jp);
                }};
            }
            pair!(0, 0);
            pair!(0, 1);
            pair!(1, 0);
            pair!(1, 1);
            let folded0 = _mm256_add_epi32(total0, _mm256_permutevar8x32_epi32(total0, swap_idx));
            let folded1 = _mm256_add_epi32(total1, _mm256_permutevar8x32_epi32(total1, swap_idx));
            let d0 = _mm256_permutevar8x32_ps(d8, idx_lo);
            let d1 = _mm256_permutevar8x32_ps(d8, idx_hi);
            fsum0 = _mm256_add_ps(
                fsum0,
                _mm256_mul_ps(_mm256_cvtepi32_ps(folded0), _mm256_mul_ps(d0, dy)),
            );
            fsum1 = _mm256_add_ps(
                fsum1,
                _mm256_mul_ps(_mm256_cvtepi32_ps(folded1), _mm256_mul_ps(d1, dy)),
            );
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}


/// Compact 32-byte aligned Q6_K block for the AMD 256-bit VNNI decode
/// kernel: scales and block scales are stored in lane order
/// `[r0, r1, r4, r5, r2, r3, r6, r7]`, so a single `vpshufd` turns one
/// sign-extended metadata vector into either the low or high four-row
/// scale vector.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct Q6BlockAmd {
    pub ql: [u8; 1024],
    pub qh: [u8; 512],
    pub scales: [u8; 128],
    pub d: [u16; 8],
    pub pad: [u8; 16],
}
unsafe impl Zeroable for Q6BlockAmd { fn zeroed() -> Self { unsafe { core::mem::zeroed() } } }
unsafe impl Pod for Q6BlockAmd {}
const _: () = { assert!(core::mem::size_of::<Q6BlockAmd>() == 1696); };

pub(crate) fn pack_q6_amd(data: &[u8], nrows: usize, ncols: usize) -> Result<X86Packed, String> {
    if nrows == 0 || !nrows.is_multiple_of(8) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("x86 Q6_K packing needs non-zero rows multiple of 8 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(210)).ok_or("Q6_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q6_K raw length {} != {need}", data.len()));
    }
    let blocks = nrows / 8 * nb;
    let chunks = (blocks * core::mem::size_of::<Q6BlockAmd>()).div_ceil(64);
    let mut storage: Vec<AlignedChunk> = Vec::new();
    storage.try_reserve_exact(chunks).map_err(|_| "Q6_K packed allocation failed".to_string())?;
    hugepage_hint_raw(storage.as_ptr().cast(), chunks * core::mem::size_of::<AlignedChunk>());
    storage.resize(chunks, AlignedChunk::zeroed());
    let out: &mut [Q6BlockAmd] = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<Q6BlockAmd>(), blocks)
    };
    const ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
    for g in 0..nrows / 8 {
        for b in 0..nb {
            let dst = &mut out[g * nb + b];
            let mut scales = [[0u8; 16]; 8];
            let mut d = [0u16; 8];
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
                    scales[r][s] = raw[192 + s] as u8;
                }
                d[r] = u16::from_le_bytes([raw[208], raw[209]]);
            }
            for (lane, &r) in ORDER.iter().enumerate() {
                for s in 0..16 {
                    dst.scales[s * 8 + lane] = scales[r][s];
                }
                dst.d[lane] = d[r];
            }
        }
    }
    let bytes = blocks * core::mem::size_of::<Q6BlockAmd>();
    Ok(X86Packed { chunks: storage, bytes })
}

/// Compact Q6_K decode kernel for AMD Zen 4/5 256-bit VNNI: 1696-byte
/// blocks, reordered scale metadata, single-instruction scale shuffles.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q6_vnni256_compact(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    debug_assert!(nb <= 128);
    if nb > 128 {
        return;
    }
    let blocks: &[Q6BlockAmd] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let swap_idx = _mm256_set_epi32(6, 7, 4, 5, 2, 3, 0, 1);
    let mut corr_buf = core::mem::MaybeUninit::<[u64; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut u64;
    for (b, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            *corr_ptr.add(b * 16 + s) = (32 * yb.bsums[s] as i32 as u32) as u64;
        }
    }
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            macro_rules! do_half {
                ($rowoff:expr, $imm:expr, $fsum:ident) => {{
                    let rowoff: usize = $rowoff;
                    let mut total = _mm256_setzero_si256();
                    for h in 0..2usize {
                        for jp in 0..2usize {
                            let z = _mm256_setzero_si256();
                            let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
                            for hh in 0..2usize {
                                let j = jp * 2 + hh;
                                let qh = _mm256_loadu_si256(
                                    blk.qh.as_ptr().add((h * 4 + j) * 64 + rowoff).cast(),
                                );
                                let ql0 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + j) * 64 + rowoff).cast(),
                                );
                                let ql1 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + rowoff).cast(),
                                );
                                let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                                let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                                let b4 = _mm256_and_si256(qh, c30);
                                let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                                let q1 = _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                                let q2 = _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                                let q3 = _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql0, 4),
                                    m4,
                                    b4,
                                );
                                let q4 = _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql1, 4),
                                    m4,
                                    b6,
                                );
                                let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                                d0 = _mm256_dpbusd_epi32(
                                    d0,
                                    q1,
                                    _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned()),
                                );
                                d1 = _mm256_dpbusd_epi32(
                                    d1,
                                    q2,
                                    _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned()),
                                );
                                d2 = _mm256_dpbusd_epi32(
                                    d2,
                                    q3,
                                    _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned()),
                                );
                                d3 = _mm256_dpbusd_epi32(
                                    d3,
                                    q4,
                                    _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned()),
                                );
                            }
                            macro_rules! apply {
                                ($d:expr, $s:expr) => {{
                                    let s: usize = $s;
                                    let corr = _mm256_set1_epi64x(*corr_ptr.add(b * 16 + s) as i64);
                                    let dc = _mm256_sub_epi32($d, corr);
                                    let sc = _mm256_shuffle_epi32::<$imm>(_mm256_cvtepi8_epi32(
                                        _mm_loadl_epi64(blk.scales.as_ptr().add(s * 8).cast()),
                                    ));
                                    total = _mm256_add_epi32(total, _mm256_mullo_epi32(dc, sc));
                                }};
                            }
                            apply!(d0, h * 8 + jp);
                            apply!(d1, h * 8 + 2 + jp);
                            apply!(d2, h * 8 + 4 + jp);
                            apply!(d3, h * 8 + 6 + jp);
                        }
                    }
                    let folded = _mm256_add_epi32(
                        total,
                        _mm256_permutevar8x32_epi32(total, swap_idx),
                    );
                    let dy = _mm256_set1_ps(yb.d);
                    let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
                    let d = _mm256_shuffle_ps::<$imm>(d8, d8);
                    let scale = _mm256_mul_ps(d, dy);
                    $fsum = _mm256_add_ps(
                        $fsum,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(folded), scale),
                    );
                }};
            }
            do_half!(0, 0x50, fsum0);
            do_half!(32, 0xFA, fsum1);
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}


/// Optimized 512-bit VNNI Q6 decode kernel using compact 8-row blocks and
/// packed-byte scale expansion (vmovq + vpunpcklbw + vpmovsxbd).
#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
pub unsafe fn gemv_q6_vnni512_opt(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    if nb > 128 {
        gemv_q6(data, nb, y, out);
        return;
    }
    let blocks: &[Q6Block] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm512_set1_epi8(0x0f);
    let m3 = _mm512_set1_epi8(0x03);
    let c30 = _mm512_set1_epi8(0x30);
    let mut corr_buf = core::mem::MaybeUninit::<[u32; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut u32;
    for (b, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            *corr_ptr.add(b * 16 + s) = 32 * yb.bsums[s] as i32 as u32;
        }
    }
    for g in 0..groups {
        let mut fsum = _mm512_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let z = _mm512_setzero_si512();
            let mut total = z;
            for h in 0..2usize {
                for jp in 0..2usize {
                    let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
                    for hh in 0..2usize {
                        let j = jp * 2 + hh;
                        let qh = _mm512_loadu_si512(blk.qh.as_ptr().add((h * 4 + j) * 64).cast());
                        let ql0 = _mm512_loadu_si512(blk.ql.as_ptr().add((h * 8 + j) * 64).cast());
                        let ql1 = _mm512_loadu_si512(blk.ql.as_ptr().add((h * 8 + 4 + j) * 64).cast());
                        let b0 = _mm512_slli_epi16(_mm512_and_si512(qh, m3), 4);
                        let b2 = _mm512_and_si512(_mm512_slli_epi16(qh, 2), c30);
                        let b4 = _mm512_and_si512(qh, c30);
                        let b6 = _mm512_and_si512(_mm512_srli_epi16(qh, 2), c30);
                        let q1 = _mm512_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                        let q2 = _mm512_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                        let q3 = _mm512_ternarylogic_epi32::<0xEA>(
                            _mm512_srli_epi16(ql0, 4),
                            m4,
                            b4,
                        );
                        let q4 = _mm512_ternarylogic_epi32::<0xEA>(
                            _mm512_srli_epi16(ql1, 4),
                            m4,
                            b6,
                        );
                        let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                        d0 = _mm512_dpbusd_epi32(
                            d0,
                            q1,
                            _mm512_set1_epi64(yp.cast::<i64>().read_unaligned()),
                        );
                        d1 = _mm512_dpbusd_epi32(
                            d1,
                            q2,
                            _mm512_set1_epi64(yp.add(32).cast::<i64>().read_unaligned()),
                        );
                        d2 = _mm512_dpbusd_epi32(
                            d2,
                            q3,
                            _mm512_set1_epi64(yp.add(64).cast::<i64>().read_unaligned()),
                        );
                        d3 = _mm512_dpbusd_epi32(
                            d3,
                            q4,
                            _mm512_set1_epi64(yp.add(96).cast::<i64>().read_unaligned()),
                        );
                    }
                    macro_rules! apply {
                        ($d:expr, $s:expr) => {{
                            let s: usize = $s;
                            let corr = _mm512_set1_epi32(*corr_ptr.add(b * 16 + s) as i32);
                            let dot = _mm512_mask_sub_epi32($d, 0x5555, $d, corr);
                            let sc8 = _mm_loadl_epi64(blk.scales.as_ptr().add(s * 8).cast::<__m128i>());
                            let sc = _mm512_cvtepi8_epi32(_mm_unpacklo_epi8(sc8, sc8));
                            total = _mm512_add_epi32(total, _mm512_mullo_epi32(dot, sc));
                        }};
                    }
                    apply!(d0, h * 8 + jp);
                    apply!(d1, h * 8 + 2 + jp);
                    apply!(d2, h * 8 + 4 + jp);
                    apply!(d3, h * 8 + 6 + jp);
                }
            }
            let folded = _mm512_add_epi32(total, swap_pairs(total));
            let dvec = dup8(_mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>())));
            let scale = _mm512_mul_ps(dvec, _mm512_set1_ps(yb.d));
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




/// Compact Q6_K decode kernel with precomputed 32-byte correction vectors.
#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q6_vnni256_amd5(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    if nb > 128 {
        gemv_q6(data, nb, y, out);
        return;
    }
    let blocks: &[Q6BlockAmd] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let swap_idx = _mm256_set_epi32(6, 7, 4, 5, 2, 3, 0, 1);
    #[allow(dead_code)]
    #[repr(align(32))]
    struct CorrVec([u32; 8]);
    let mut corr_buf = core::mem::MaybeUninit::<[CorrVec; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut CorrVec;
    for (cb, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            let c = 32 * yb.bsums[s] as i32 as u32;
            unsafe { core::ptr::write(corr_ptr.add(cb * 16 + s), CorrVec([c, 0, c, 0, c, 0, c, 0])); }
        }
    }
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            macro_rules! do_half {
                ($rowoff:expr, $imm:expr, $fsum:ident) => {{
                    let rowoff: usize = $rowoff;
                    let mut total = _mm256_setzero_si256();
                    for h in 0..2usize {
                        for jp in 0..2usize {
                            let z = _mm256_setzero_si256();
                            let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
                            for hh in 0..2usize {
                                let j = jp * 2 + hh;
                                let qh = _mm256_loadu_si256(
                                    blk.qh.as_ptr().add((h * 4 + j) * 64 + rowoff).cast(),
                                );
                                let ql0 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + j) * 64 + rowoff).cast(),
                                );
                                let ql1 = _mm256_loadu_si256(
                                    blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + rowoff).cast(),
                                );
                                let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                                let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                                let b4 = _mm256_and_si256(qh, c30);
                                let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                                let q1 = _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                                let q2 = _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                                let q3 = _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql0, 4),
                                    m4,
                                    b4,
                                );
                                let q4 = _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql1, 4),
                                    m4,
                                    b6,
                                );
                                let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                                d0 = _mm256_dpbusd_epi32(
                                    d0,
                                    q1,
                                    _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned()),
                                );
                                d1 = _mm256_dpbusd_epi32(
                                    d1,
                                    q2,
                                    _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned()),
                                );
                                d2 = _mm256_dpbusd_epi32(
                                    d2,
                                    q3,
                                    _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned()),
                                );
                                d3 = _mm256_dpbusd_epi32(
                                    d3,
                                    q4,
                                    _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned()),
                                );
                            }
                            macro_rules! apply {
                                ($d:expr, $s:expr) => {{
                                    let s: usize = $s;
                                    let corr = _mm256_load_si256(corr_ptr.add(b * 16 + s).cast::<__m256i>());
                                    let dc = _mm256_sub_epi32($d, corr);
                                    let sc = _mm256_shuffle_epi32::<$imm>(_mm256_cvtepi8_epi32(
                                        _mm_loadl_epi64(blk.scales.as_ptr().add(s * 8).cast()),
                                    ));
                                    total = _mm256_add_epi32(total, _mm256_mullo_epi32(dc, sc));
                                }};
                            }
                            apply!(d0, h * 8 + jp);
                            apply!(d1, h * 8 + 2 + jp);
                            apply!(d2, h * 8 + 4 + jp);
                            apply!(d3, h * 8 + 6 + jp);
                        }
                    }
                    let folded = _mm256_add_epi32(
                        total,
                        _mm256_permutevar8x32_epi32(total, swap_idx),
                    );
                    let dy = _mm256_set1_ps(yb.d);
                    let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
                    let d = _mm256_shuffle_ps::<$imm>(d8, d8);
                    let scale = _mm256_mul_ps(d, dy);
                    $fsum = _mm256_add_ps(
                        $fsum,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(folded), scale),
                    );
                }};
            }
            do_half!(0, 0x50, fsum0);
            do_half!(32, 0xFA, fsum1);
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}


/// Split-pass shared-metadata Q6 kernel: two low-register-pressure passes
/// per 64-column group share scale vectors and activation broadcasts.
#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q6_vnni256_amd4(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    if nb > 128 {
        gemv_q6(data, nb, y, out);
        return;
    }
    let blocks: &[Q6BlockAmd] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let swap_idx = _mm256_set_epi32(6, 7, 4, 5, 2, 3, 0, 1);
    let mut corr_buf = core::mem::MaybeUninit::<[u64; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut u64;
    for (cb, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            *corr_ptr.add(cb * 16 + s) = (32 * yb.bsums[s] as i32 as u32) as u64;
        }
    }
    let pair_count = core::hint::black_box(4usize);
    let hh_count = core::hint::black_box(2usize);
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let mut total0 = _mm256_setzero_si256();
            let mut total1 = _mm256_setzero_si256();
            macro_rules! apply2 {
                ($da:expr, $dc:expr, $s:expr) => {{
                    let s: usize = $s;
                    let corr = _mm256_set1_epi64x(*corr_ptr.add(b * 16 + s) as i64);
                    let sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        blk.scales.as_ptr().add(s * 8).cast(),
                    ));
                    let sc_lo = _mm256_shuffle_epi32::<0x50>(sc32);
                    let sc_hi = _mm256_shuffle_epi32::<0xFA>(sc32);
                    total0 = _mm256_add_epi32(
                        total0,
                        _mm256_mullo_epi32(_mm256_sub_epi32($da, corr), sc_lo),
                    );
                    total1 = _mm256_add_epi32(
                        total1,
                        _mm256_mullo_epi32(_mm256_sub_epi32($dc, corr), sc_hi),
                    );
                }};
            }
            for hj in 0..pair_count {
                let h = hj >> 1;
                let jp = hj & 1;
                // Pass A: q1 (y0) and q3 (y2) share qh/ql0 loads.
                {
                    let z = _mm256_setzero_si256();
                    let (mut a0, mut a2, mut c0, mut c2) = (z, z, z, z);
                    for hh in 0..hh_count {
                        let j = jp * 2 + hh;
                        let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                        let y0 = _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned());
                        let y2 = _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned());
                        let qh = _mm256_loadu_si256(
                            blk.qh.as_ptr().add((h * 4 + j) * 64).cast(),
                        );
                        let ql0 = _mm256_loadu_si256(
                            blk.ql.as_ptr().add((h * 8 + j) * 64).cast(),
                        );
                        let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                        let b4 = _mm256_and_si256(qh, c30);
                        let q1 = _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                        let q3 = _mm256_ternarylogic_epi32::<0xEA>(
                            _mm256_srli_epi16(ql0, 4),
                            m4,
                            b4,
                        );
                        a0 = _mm256_dpbusd_epi32(a0, q1, y0);
                        a2 = _mm256_dpbusd_epi32(a2, q3, y2);
                        let qh = _mm256_loadu_si256(
                            blk.qh.as_ptr().add((h * 4 + j) * 64 + 32).cast(),
                        );
                        let ql0 = _mm256_loadu_si256(
                            blk.ql.as_ptr().add((h * 8 + j) * 64 + 32).cast(),
                        );
                        let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                        let b4 = _mm256_and_si256(qh, c30);
                        let q1 = _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                        let q3 = _mm256_ternarylogic_epi32::<0xEA>(
                            _mm256_srli_epi16(ql0, 4),
                            m4,
                            b4,
                        );
                        c0 = _mm256_dpbusd_epi32(c0, q1, y0);
                        c2 = _mm256_dpbusd_epi32(c2, q3, y2);
                    }
                    apply2!(a0, c0, h * 8 + jp);
                    apply2!(a2, c2, h * 8 + 4 + jp);
                }
                // Pass B: q2 (y1) and q4 (y3) share qh/ql1 loads.
                {
                    let z = _mm256_setzero_si256();
                    let (mut a1, mut a3, mut c1, mut c3) = (z, z, z, z);
                    for hh in 0..hh_count {
                        let j = jp * 2 + hh;
                        let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                        let y1 = _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned());
                        let y3 = _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned());
                        let qh = _mm256_loadu_si256(
                            blk.qh.as_ptr().add((h * 4 + j) * 64).cast(),
                        );
                        let ql1 = _mm256_loadu_si256(
                            blk.ql.as_ptr().add((h * 8 + 4 + j) * 64).cast(),
                        );
                        let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                        let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                        let q2 = _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                        let q4 = _mm256_ternarylogic_epi32::<0xEA>(
                            _mm256_srli_epi16(ql1, 4),
                            m4,
                            b6,
                        );
                        a1 = _mm256_dpbusd_epi32(a1, q2, y1);
                        a3 = _mm256_dpbusd_epi32(a3, q4, y3);
                        let qh = _mm256_loadu_si256(
                            blk.qh.as_ptr().add((h * 4 + j) * 64 + 32).cast(),
                        );
                        let ql1 = _mm256_loadu_si256(
                            blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + 32).cast(),
                        );
                        let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                        let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                        let q2 = _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                        let q4 = _mm256_ternarylogic_epi32::<0xEA>(
                            _mm256_srli_epi16(ql1, 4),
                            m4,
                            b6,
                        );
                        c1 = _mm256_dpbusd_epi32(c1, q2, y1);
                        c3 = _mm256_dpbusd_epi32(c3, q4, y3);
                    }
                    apply2!(a1, c1, h * 8 + 2 + jp);
                    apply2!(a3, c3, h * 8 + 6 + jp);
                }
            }
            let folded0 = _mm256_add_epi32(total0, _mm256_permutevar8x32_epi32(total0, swap_idx));
            let folded1 = _mm256_add_epi32(total1, _mm256_permutevar8x32_epi32(total1, swap_idx));
            let dy = _mm256_set1_ps(yb.d);
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
            let d0 = _mm256_shuffle_ps::<0x50>(d8, d8);
            let d1 = _mm256_shuffle_ps::<0xFA>(d8, d8);
            fsum0 = _mm256_add_ps(
                fsum0,
                _mm256_mul_ps(_mm256_cvtepi32_ps(folded0), _mm256_mul_ps(d0, dy)),
            );
            fsum1 = _mm256_add_ps(
                fsum1,
                _mm256_mul_ps(_mm256_cvtepi32_ps(folded1), _mm256_mul_ps(d1, dy)),
            );
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}


/// Shared-metadata compact Q6 decode kernel: processes both four-row halves
/// together so each scale vector and activation broadcast is loaded once.
#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q6_vnni256_amd2(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    if nb > 128 {
        gemv_q6(data, nb, y, out);
        return;
    }
    let blocks: &[Q6BlockAmd] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let swap_idx = _mm256_set_epi32(6, 7, 4, 5, 2, 3, 0, 1);
    let mut corr_buf = core::mem::MaybeUninit::<[u64; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut u64;
    for (b, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            *corr_ptr.add(b * 16 + s) = (32 * yb.bsums[s] as i32 as u32) as u64;
        }
    }
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let mut total0 = _mm256_setzero_si256();
            let mut total1 = _mm256_setzero_si256();
            macro_rules! pair {
                ($h:expr, $jp:expr) => {{
                    let h: usize = $h;
                    let jp: usize = $jp;
                    let z = _mm256_setzero_si256();
                    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
                    for hh in 0..2usize {
                        let j = jp * 2 + hh;
                        let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                        let y0 = _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned());
                        let y1 = _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned());
                        let y2 = _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned());
                        let y3 = _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned());
                        {
                            let qh = _mm256_loadu_si256(
                                blk.qh.as_ptr().add((h * 4 + j) * 64).cast(),
                            );
                            let ql0 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + j) * 64).cast(),
                            );
                            let ql1 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + 4 + j) * 64).cast(),
                            );
                            let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                            let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                            let b4 = _mm256_and_si256(qh, c30);
                            let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                            a0 = _mm256_dpbusd_epi32(
                                a0,
                                _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0),
                                y0,
                            );
                            a1 = _mm256_dpbusd_epi32(
                                a1,
                                _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2),
                                y1,
                            );
                            a2 = _mm256_dpbusd_epi32(
                                a2,
                                _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql0, 4),
                                    m4,
                                    b4,
                                ),
                                y2,
                            );
                            a3 = _mm256_dpbusd_epi32(
                                a3,
                                _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql1, 4),
                                    m4,
                                    b6,
                                ),
                                y3,
                            );
                        }
                        {
                            let qh = _mm256_loadu_si256(
                                blk.qh.as_ptr().add((h * 4 + j) * 64 + 32).cast(),
                            );
                            let ql0 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + j) * 64 + 32).cast(),
                            );
                            let ql1 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + 32).cast(),
                            );
                            let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                            let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                            let b4 = _mm256_and_si256(qh, c30);
                            let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                            c0 = _mm256_dpbusd_epi32(
                                c0,
                                _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0),
                                y0,
                            );
                            c1 = _mm256_dpbusd_epi32(
                                c1,
                                _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2),
                                y1,
                            );
                            c2 = _mm256_dpbusd_epi32(
                                c2,
                                _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql0, 4),
                                    m4,
                                    b4,
                                ),
                                y2,
                            );
                            c3 = _mm256_dpbusd_epi32(
                                c3,
                                _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql1, 4),
                                    m4,
                                    b6,
                                ),
                                y3,
                            );
                        }
                    }
                    macro_rules! apply2 {
                        ($da:expr, $dc:expr, $s:expr) => {{
                            let s: usize = $s;
                            let corr = _mm256_set1_epi64x(*corr_ptr.add(b * 16 + s) as i64);
                            let sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                blk.scales.as_ptr().add(s * 8).cast(),
                            ));
                            let sc_lo = _mm256_shuffle_epi32::<0x50>(sc32);
                            let sc_hi = _mm256_shuffle_epi32::<0xFA>(sc32);
                            total0 = _mm256_add_epi32(
                                total0,
                                _mm256_mullo_epi32(_mm256_sub_epi32($da, corr), sc_lo),
                            );
                            total1 = _mm256_add_epi32(
                                total1,
                                _mm256_mullo_epi32(_mm256_sub_epi32($dc, corr), sc_hi),
                            );
                        }};
                    }
                    apply2!(a0, c0, h * 8 + jp);
                    apply2!(a1, c1, h * 8 + 2 + jp);
                    apply2!(a2, c2, h * 8 + 4 + jp);
                    apply2!(a3, c3, h * 8 + 6 + jp);
                }};
            }
            pair!(0, 0);
            pair!(0, 1);
            pair!(1, 0);
            pair!(1, 1);
            let folded0 = _mm256_add_epi32(total0, _mm256_permutevar8x32_epi32(total0, swap_idx));
            let folded1 = _mm256_add_epi32(total1, _mm256_permutevar8x32_epi32(total1, swap_idx));
            let dy = _mm256_set1_ps(yb.d);
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
            let d0 = _mm256_shuffle_ps::<0x50>(d8, d8);
            let d1 = _mm256_shuffle_ps::<0xFA>(d8, d8);
            fsum0 = _mm256_add_ps(
                fsum0,
                _mm256_mul_ps(_mm256_cvtepi32_ps(folded0), _mm256_mul_ps(d0, dy)),
            );
            fsum1 = _mm256_add_ps(
                fsum1,
                _mm256_mul_ps(_mm256_cvtepi32_ps(folded1), _mm256_mul_ps(d1, dy)),
            );
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}

/// Shared-metadata compact Q6 decode kernel: processes both four-row halves
/// together so each scale vector and activation broadcast is loaded once.
#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q6_vnni256_amd3(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    if nb > 128 {
        gemv_q6(data, nb, y, out);
        return;
    }
    let blocks: &[Q6BlockAmd] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let swap_idx = _mm256_set_epi32(6, 7, 4, 5, 2, 3, 0, 1);
    let mut corr_buf = core::mem::MaybeUninit::<[u64; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut u64;
    for (b, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            *corr_ptr.add(b * 16 + s) = (32 * yb.bsums[s] as i32 as u32) as u64;
        }
    }
    let pair_count = core::hint::black_box(4usize);
    for g in 0..groups {
        let mut fsum0 = _mm256_setzero_ps();
        let mut fsum1 = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = blocks.get_unchecked(g * nb + b);
            let yb = y.get_unchecked(b);
            let mut total0 = _mm256_setzero_si256();
            let mut total1 = _mm256_setzero_si256();
            for hj in 0..pair_count {
                    let h = hj >> 1;
                    let jp = hj & 1;
                    let z = _mm256_setzero_si256();
                    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
                    for hh in 0..2usize {
                        let j = jp * 2 + hh;
                        let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                        let y0 = _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned());
                        let y1 = _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned());
                        let y2 = _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned());
                        let y3 = _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned());
                        {
                            let qh = _mm256_loadu_si256(
                                blk.qh.as_ptr().add((h * 4 + j) * 64).cast(),
                            );
                            let ql0 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + j) * 64).cast(),
                            );
                            let ql1 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + 4 + j) * 64).cast(),
                            );
                            let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                            let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                            let b4 = _mm256_and_si256(qh, c30);
                            let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                            a0 = _mm256_dpbusd_epi32(
                                a0,
                                _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0),
                                y0,
                            );
                            a1 = _mm256_dpbusd_epi32(
                                a1,
                                _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2),
                                y1,
                            );
                            a2 = _mm256_dpbusd_epi32(
                                a2,
                                _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql0, 4),
                                    m4,
                                    b4,
                                ),
                                y2,
                            );
                            a3 = _mm256_dpbusd_epi32(
                                a3,
                                _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql1, 4),
                                    m4,
                                    b6,
                                ),
                                y3,
                            );
                        }
                        {
                            let qh = _mm256_loadu_si256(
                                blk.qh.as_ptr().add((h * 4 + j) * 64 + 32).cast(),
                            );
                            let ql0 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + j) * 64 + 32).cast(),
                            );
                            let ql1 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + 32).cast(),
                            );
                            let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                            let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                            let b4 = _mm256_and_si256(qh, c30);
                            let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                            c0 = _mm256_dpbusd_epi32(
                                c0,
                                _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0),
                                y0,
                            );
                            c1 = _mm256_dpbusd_epi32(
                                c1,
                                _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2),
                                y1,
                            );
                            c2 = _mm256_dpbusd_epi32(
                                c2,
                                _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql0, 4),
                                    m4,
                                    b4,
                                ),
                                y2,
                            );
                            c3 = _mm256_dpbusd_epi32(
                                c3,
                                _mm256_ternarylogic_epi32::<0xEA>(
                                    _mm256_srli_epi16(ql1, 4),
                                    m4,
                                    b6,
                                ),
                                y3,
                            );
                        }
                    }
                    macro_rules! apply2 {
                        ($da:expr, $dc:expr, $s:expr) => {{
                            let s: usize = $s;
                            let corr = _mm256_set1_epi64x(*corr_ptr.add(b * 16 + s) as i64);
                            let sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                blk.scales.as_ptr().add(s * 8).cast(),
                            ));
                            let sc_lo = _mm256_shuffle_epi32::<0x50>(sc32);
                            let sc_hi = _mm256_shuffle_epi32::<0xFA>(sc32);
                            total0 = _mm256_add_epi32(
                                total0,
                                _mm256_mullo_epi32(_mm256_sub_epi32($da, corr), sc_lo),
                            );
                            total1 = _mm256_add_epi32(
                                total1,
                                _mm256_mullo_epi32(_mm256_sub_epi32($dc, corr), sc_hi),
                            );
                        }};
                    }
                    apply2!(a0, c0, h * 8 + jp);
                    apply2!(a1, c1, h * 8 + 2 + jp);
                    apply2!(a2, c2, h * 8 + 4 + jp);
                    apply2!(a3, c3, h * 8 + 6 + jp);
            }
            let folded0 = _mm256_add_epi32(total0, _mm256_permutevar8x32_epi32(total0, swap_idx));
            let folded1 = _mm256_add_epi32(total1, _mm256_permutevar8x32_epi32(total1, swap_idx));
            let dy = _mm256_set1_ps(yb.d);
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
            let d0 = _mm256_shuffle_ps::<0x50>(d8, d8);
            let d1 = _mm256_shuffle_ps::<0xFA>(d8, d8);
            fsum0 = _mm256_add_ps(
                fsum0,
                _mm256_mul_ps(_mm256_cvtepi32_ps(folded0), _mm256_mul_ps(d0, dy)),
            );
            fsum1 = _mm256_add_ps(
                fsum1,
                _mm256_mul_ps(_mm256_cvtepi32_ps(folded1), _mm256_mul_ps(d1, dy)),
            );
        }
        let v0: [f32; 8] = core::mem::transmute(fsum0);
        let v1: [f32; 8] = core::mem::transmute(fsum1);
        let base = g * 8;
        let valid = (out.len() - base).min(8);
        for r in 0..valid {
            *out.get_unchecked_mut(base + r) = if r < 4 { v0[2 * r] } else { v1[2 * (r - 4)] };
        }
    }
}

/// Compact Q6 kernel that rolls both four-row halves through one low-register
/// loop so the whole hot path can stay in VEX-encoded ymm0-ymm15.
#[cfg(test)]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q6_vnni256_compact_rolled(data: &[u8], nb: usize, y: &[BlockQ8_K], out: &mut [f32]) {
    let groups = out.len().div_ceil(8);
    if groups == 0 || nb == 0 {
        return;
    }
    debug_assert!(nb <= 128);
    if nb > 128 {
        return;
    }
    let blocks: &[Q6BlockAmd] = bytemuck::cast_slice(data);
    debug_assert!(blocks.len() >= groups * nb && y.len() >= nb);
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(0x03);
    let c30 = _mm256_set1_epi8(0x30);
    let swap_idx = _mm256_set_epi32(6, 7, 4, 5, 2, 3, 0, 1);
    let mut corr_buf = core::mem::MaybeUninit::<[u64; 128 * 16]>::uninit();
    let corr_ptr = corr_buf.as_mut_ptr() as *mut u64;
    for (cb, yb) in y.iter().enumerate().take(nb) {
        for s in 0..16 {
            *corr_ptr.add(cb * 16 + s) = (32 * yb.bsums[s] as i32 as u32) as u64;
        }
    }
    let half_count = core::hint::black_box(2usize);
    for g in 0..groups {
        for half in 0..half_count {
            let rowoff = half * 32;
            let idx_lo = _mm256_set_epi32(3, 3, 2, 2, 1, 1, 0, 0);
            let idx_hi = _mm256_set_epi32(7, 7, 6, 6, 5, 5, 4, 4);
            let idx = if half == 0 { idx_lo } else { idx_hi };
            let mut fsum = _mm256_setzero_ps();
            for b in 0..nb {
                let blk = blocks.get_unchecked(g * nb + b);
                let yb = y.get_unchecked(b);
                let mut total = _mm256_setzero_si256();
                for h in 0..2usize {
                    for jp in 0..2usize {
                        let z = _mm256_setzero_si256();
                        let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
                        for hh in 0..2usize {
                            let j = jp * 2 + hh;
                            let qh = _mm256_loadu_si256(
                                blk.qh.as_ptr().add((h * 4 + j) * 64 + rowoff).cast(),
                            );
                            let ql0 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + j) * 64 + rowoff).cast(),
                            );
                            let ql1 = _mm256_loadu_si256(
                                blk.ql.as_ptr().add((h * 8 + 4 + j) * 64 + rowoff).cast(),
                            );
                            let b0 = _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4);
                            let b2 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), c30);
                            let b4 = _mm256_and_si256(qh, c30);
                            let b6 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), c30);
                            let q1 = _mm256_ternarylogic_epi32::<0xEA>(ql0, m4, b0);
                            let q2 = _mm256_ternarylogic_epi32::<0xEA>(ql1, m4, b2);
                            let q3 = _mm256_ternarylogic_epi32::<0xEA>(
                                _mm256_srli_epi16(ql0, 4),
                                m4,
                                b4,
                            );
                            let q4 = _mm256_ternarylogic_epi32::<0xEA>(
                                _mm256_srli_epi16(ql1, 4),
                                m4,
                                b6,
                            );
                            let yp = yb.qs.as_ptr().add(h * 128 + j * 8);
                            d0 = _mm256_dpbusd_epi32(
                                d0,
                                q1,
                                _mm256_set1_epi64x(yp.cast::<i64>().read_unaligned()),
                            );
                            d1 = _mm256_dpbusd_epi32(
                                d1,
                                q2,
                                _mm256_set1_epi64x(yp.add(32).cast::<i64>().read_unaligned()),
                            );
                            d2 = _mm256_dpbusd_epi32(
                                d2,
                                q3,
                                _mm256_set1_epi64x(yp.add(64).cast::<i64>().read_unaligned()),
                            );
                            d3 = _mm256_dpbusd_epi32(
                                d3,
                                q4,
                                _mm256_set1_epi64x(yp.add(96).cast::<i64>().read_unaligned()),
                            );
                        }
                        macro_rules! apply {
                            ($d:expr, $s:expr) => {{
                                let s: usize = $s;
                                let corr = _mm256_set1_epi64x(*corr_ptr.add(b * 16 + s) as i64);
                                let dc = _mm256_sub_epi32($d, corr);
                                let sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    blk.scales.as_ptr().add(s * 8).cast(),
                                ));
                                let sc = _mm256_permutevar8x32_epi32(sc32, idx);
                                total = _mm256_add_epi32(total, _mm256_mullo_epi32(dc, sc));
                            }};
                        }
                        apply!(d0, h * 8 + jp);
                        apply!(d1, h * 8 + 2 + jp);
                        apply!(d2, h * 8 + 4 + jp);
                        apply!(d3, h * 8 + 6 + jp);
                    }
                }
                let folded = _mm256_add_epi32(
                    total,
                    _mm256_permutevar8x32_epi32(total, swap_idx),
                );
                let dy = _mm256_set1_ps(yb.d);
                let d8 = _mm256_cvtph_ps(_mm_loadu_si128(blk.d.as_ptr().cast::<__m128i>()));
                let d = _mm256_permutevar8x32_ps(d8, idx);
                let scale = _mm256_mul_ps(d, dy);
                fsum = _mm256_add_ps(
                    fsum,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(folded), scale),
                );
            }
            let v: [f32; 8] = core::mem::transmute(fsum);
            let base = g * 8 + half * 4;
            let valid = (out.len() - base).min(4);
            for r in 0..valid {
                *out.get_unchecked_mut(base + r) = v[2 * r];
            }
        }
    }
}
