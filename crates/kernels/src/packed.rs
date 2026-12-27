//! Cache-optimal packed weight layouts.
//!
//! GGUF stores quantized matrices row-major, so a GEMV kernel that processes
//! several output rows at once must chase four separate row streams through
//! memory. The packed layout here groups four output rows together and
//! interleaves their Q4_K nibble chunks column-block by column-block:
//!
//! ```text
//! packed row group g, column block c, row r:
//!   meta[r] : d (f16), dmin (f16), 8 unpacked 6-bit scales, 8 unpacked 6-bit mins
//!   qs      : 4 chunks x row r's 32 packed nibble bytes (chunk-major, then row)
//! ```
//!
//! This keeps the nibble bytes themselves 4-bit packed (same bandwidth as
//! GGUF, +2.8% for pre-decoded scales/mins) while:
//! * letting one activation Q8_K block stay in registers across 4 rows;
//! * turning the 4-row weight access into one sequential stream;
//! * removing repeated 6-bit scale bitfield unpacking in the hot loop;
//! * keeping the exact same layout usable by ARM64 NEON dotprod/usdot,
//!   x86_64 AVX2, and x86_64 AVX-512 VNNI kernels.

use crate::quant::*;
use bytemuck::{Pod, Zeroable};

/// Number of output rows interleaved in one packed group.
pub const Q4K_PACK_GROUP: usize = 4;

/// Per-row metadata for one Q4_K superblock (20 bytes vs 16 in GGUF).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedQ4KMeta {
    /// Super-block scale `d` (f16 bits, same as GGUF).
    pub d: u16,
    /// Super-block min `dmin` (f16 bits, same as GGUF).
    pub dmin: u16,
    /// Pre-decoded 6-bit sub-block scales.
    pub scales: [u8; 8],
    /// Pre-decoded 6-bit sub-block mins.
    pub mins: [u8; 8],
}

const _: () = {
    assert!(core::mem::size_of::<PackedQ4KMeta>() == 20);
    assert!(core::mem::size_of::<BlockQ4_K>() == 144);
    assert!(core::mem::size_of::<PackedQ4KBlock4>() == 592);
};

/// One 4-row x 256-column packed Q4_K super-block (592 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedQ4KBlock4 {
    /// Metadata for the four rows (40 bytes).
    pub meta: [PackedQ4KMeta; 4],
    /// Interleaved nibble bytes: chunk-major, then row: `qs[(chunk*4 + row)*32 + l]`.
    pub qs: [u8; 512],
}

impl Default for PackedQ4KBlock4 {
    fn default() -> Self {
        <Self as Zeroable>::zeroed()
    }
}

/// One 4-row x 32-column packed Q5_0 block (4 x 22 = 88 bytes).
/// One sign byte per SIMD lane: bits 0..3 are the four rows' low
/// nibble high bits, bits 4..7 the upper nibble high bits.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedQ5_0Block4 {
    pub d: [u16; 4],
    pub qh: [u8; 16],
    pub qs: [[u8; 16]; 4],
}

impl Default for PackedQ5_0Block4 {
    fn default() -> Self {
        <Self as Zeroable>::zeroed()
    }
}

/// One packed Q6_K row (210 bytes): pre-grouped d + scales, then ql + qh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedQ6KRow {
    pub d: u16,
    pub scales: [i8; 16],
    pub ql: [u8; 128],
    pub qh: [u8; 64],
}

impl Default for PackedQ6KRow {
    fn default() -> Self {
        <Self as Zeroable>::zeroed()
    }
}

/// One 4-row x 256-column packed Q6_K block (4 x 210 = 840 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedQ6KBlock4 {
    pub rows: [PackedQ6KRow; 4],
}

impl Default for PackedQ6KBlock4 {
    fn default() -> Self {
        <Self as Zeroable>::zeroed()
    }
}

const _: () = {
    assert!(core::mem::size_of::<PackedQ5_0Block4>() == 88);
    assert!(core::mem::size_of::<PackedQ6KRow>() == 210);
    assert!(core::mem::size_of::<PackedQ6KBlock4>() == 840);
};

/// One packed TQ1_0 row (54 bytes: qs[48], qh[4], f16 d).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedTQ1_0Row {
    pub qs: [u8; 48],
    pub qh: [u8; 4],
    pub d: u16,
}

impl Default for PackedTQ1_0Row {
    fn default() -> Self {
        <Self as Zeroable>::zeroed()
    }
}

/// One 4-row x 256-column packed TQ1_0 block (4 x 54 = 216 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedTQ1_0Block4 {
    pub rows: [PackedTQ1_0Row; 4],
}

impl Default for PackedTQ1_0Block4 {
    fn default() -> Self {
        <Self as Zeroable>::zeroed()
    }
}

/// One packed TQ2_0 row (66 bytes: qs[64], f16 d).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedTQ2_0Row {
    pub qs: [u8; 64],
    pub d: u16,
}

impl Default for PackedTQ2_0Row {
    fn default() -> Self {
        <Self as Zeroable>::zeroed()
    }
}

/// One 4-row x 256-column packed TQ2_0 block (4 x 66 = 264 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PackedTQ2_0Block4 {
    pub rows: [PackedTQ2_0Row; 4],
}

impl Default for PackedTQ2_0Block4 {
    fn default() -> Self {
        <Self as Zeroable>::zeroed()
    }
}

const _: () = {
    assert!(core::mem::size_of::<PackedTQ1_0Row>() == 54);
    assert!(core::mem::size_of::<PackedTQ1_0Block4>() == 216);
    assert!(core::mem::size_of::<PackedTQ2_0Row>() == 66);
    assert!(core::mem::size_of::<PackedTQ2_0Block4>() == 264);
};

/// Owned packed tensor buffer. The variant matches the source tensor type.
#[derive(Clone, Debug)]
pub enum PackedTensorData {
    Q4K(Vec<PackedQ4KBlock4>),
    Q6K(Vec<PackedQ6KBlock4>),
    Q5_0(Vec<PackedQ5_0Block4>),
    TQ1_0(Vec<PackedTQ1_0Block4>),
    TQ2_0(Vec<PackedTQ2_0Block4>),
}

impl PackedTensorData {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Q4K(v) => bytemuck::cast_slice(v.as_slice()),
            Self::Q6K(v) => bytemuck::cast_slice(v.as_slice()),
            Self::Q5_0(v) => bytemuck::cast_slice(v.as_slice()),
            Self::TQ1_0(v) => bytemuck::cast_slice(v.as_slice()),
            Self::TQ2_0(v) => bytemuck::cast_slice(v.as_slice()),
        }
    }

    pub fn byte_len(&self) -> usize {
        self.as_bytes().len()
    }
}

/// Whether a GGUF tensor type has a cache-optimal packed representation.
pub fn repack_supported(ty: TensorType) -> bool {
    matches!(
        ty,
        TensorType::Q4_K
            | TensorType::Q6_K
            | TensorType::Q5_0
            | TensorType::TQ1_0
            | TensorType::TQ2_0
    )
}

/// Number of packed blocks for `ty` with `nrows x ncols` elements.
pub fn packed_block_count_for(ty: TensorType, nrows: usize, ncols: usize) -> Result<usize, String> {
    if nrows == 0 || ncols == 0 {
        return Err("packed matrix dimensions must be non-zero".into());
    }
    let groups = nrows.div_ceil(Q4K_PACK_GROUP);
    match ty {
        TensorType::Q4_K => {
            if !ncols.is_multiple_of(QK_K) { return Err(format!("packed Q4_K requires ncols multiple of {QK_K} (got {ncols})")); }
            groups.checked_mul(ncols / QK_K).ok_or_else(|| "packed Q4_K block count overflow".into())
        }
        TensorType::Q6_K => {
            if !ncols.is_multiple_of(QK_K) { return Err(format!("packed Q6_K requires ncols multiple of {QK_K} (got {ncols})")); }
            groups.checked_mul(ncols / QK_K).ok_or_else(|| "packed Q6_K block count overflow".into())
        }
        TensorType::Q5_0 => {
            if !ncols.is_multiple_of(QK8_0) { return Err(format!("packed Q5_0 requires ncols multiple of {QK8_0} (got {ncols})")); }
            groups.checked_mul(ncols / QK8_0).ok_or_else(|| "packed Q5_0 block count overflow".into())
        }
        TensorType::TQ1_0 | TensorType::TQ2_0 => {
            if !ncols.is_multiple_of(QK_K) { return Err(format!("packed {} requires ncols multiple of {QK_K} (got {ncols})", ty.name())); }
            groups.checked_mul(ncols / QK_K).ok_or_else(|| "packed ternary block count overflow".into())
        }
        other => Err(format!("no packed format for tensor type {}", other.name())),
    }
}

/// Expected packed byte length for `ty` (`nrows x ncols`).
pub fn packed_bytes_for(ty: TensorType, nrows: usize, ncols: usize) -> Result<usize, String> {
    let n = packed_block_count_for(ty, nrows, ncols)?;
    let bs = match ty {
        TensorType::Q4_K => core::mem::size_of::<PackedQ4KBlock4>(),
        TensorType::Q6_K => core::mem::size_of::<PackedQ6KBlock4>(),
        TensorType::Q5_0 => core::mem::size_of::<PackedQ5_0Block4>(),
        TensorType::TQ1_0 => core::mem::size_of::<PackedTQ1_0Block4>(),
        TensorType::TQ2_0 => core::mem::size_of::<PackedTQ2_0Block4>(),
        other => return Err(format!("no packed format for tensor type {}", other.name())),
    };
    n.checked_mul(bs).ok_or_else(|| "packed byte length overflow".into())
}

/// Pack a GGUF matrix of a supported type into its cache-optimal layout.
pub fn pack_tensor(
    ty: TensorType,
    data: &[u8],
    nrows: usize,
    ncols: usize,
) -> Result<PackedTensorData, String> {
    match ty {
        TensorType::Q4_K => Ok(PackedTensorData::Q4K(pack_q4_k(data, nrows, ncols)?)),
        TensorType::Q6_K => Ok(PackedTensorData::Q6K(pack_q6_k(data, nrows, ncols)?)),
        TensorType::Q5_0 => Ok(PackedTensorData::Q5_0(pack_q5_0(data, nrows, ncols)?)),
        TensorType::TQ1_0 => Ok(PackedTensorData::TQ1_0(pack_tq1_0(data, nrows, ncols)?)),
        TensorType::TQ2_0 => Ok(PackedTensorData::TQ2_0(pack_tq2_0(data, nrows, ncols)?)),
        other => Err(format!("no packed format for tensor type {}", other.name())),
    }
}

/// Pack Q6_K matrix rows into 4-row interleaved blocks.
pub fn pack_q6_k(data: &[u8], nrows: usize, ncols: usize) -> Result<Vec<PackedQ6KBlock4>, String> {
    if ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err(format!("packed Q6_K requires ncols multiple of {QK_K} (got {ncols})"));
    }
    let nb = ncols / QK_K;
    let row_bytes = nb.checked_mul(210).ok_or_else(|| "packed Q6_K row size overflow".to_string())?;
    let need = row_bytes.checked_mul(nrows).ok_or_else(|| "packed Q6_K size overflow".to_string())?;
    if data.len() != need {
        return Err(format!("packed Q6_K data length {} != {nrows}*{row_bytes}", data.len()));
    }
    let total = packed_block_count_for(TensorType::Q6_K, nrows, ncols)?;
    let mut out: Vec<PackedQ6KBlock4> = Vec::new();
    out.try_reserve_exact(total).map_err(|_| format!("failed to allocate {total} packed Q6_K blocks"))?;
    for g in 0..nrows.div_ceil(4) {
        for c in 0..nb {
            let mut block = PackedQ6KBlock4::default();
            for r in 0..4 {
                let row = g * 4 + r;
                if row >= nrows { continue; }
                let raw = &data[(row * nb + c) * 210..(row * nb + c + 1) * 210];
                let dst = &mut block.rows[r];
                dst.ql.copy_from_slice(&raw[0..128]);
                dst.qh.copy_from_slice(&raw[128..192]);
                for s in 0..16 { dst.scales[s] = raw[192 + s] as i8; }
                dst.d = u16::from_le_bytes([raw[208], raw[209]]);
            }
            out.push(block);
        }
    }
    Ok(out)
}

/// Transpose Q5_0 high bits once at load time; keep the original byte count.
pub fn pack_q5_0(data: &[u8], nrows: usize, ncols: usize) -> Result<Vec<PackedQ5_0Block4>, String> {
    if ncols == 0 || !ncols.is_multiple_of(QK8_0) {
        return Err(format!("packed Q5_0 requires ncols multiple of {QK8_0} (got {ncols})"));
    }
    let nb = ncols / QK8_0;
    let row_bytes = nb.checked_mul(22).ok_or_else(|| "packed Q5_0 row size overflow".to_string())?;
    let need = row_bytes.checked_mul(nrows).ok_or_else(|| "packed Q5_0 size overflow".to_string())?;
    if data.len() != need {
        return Err(format!("packed Q5_0 data length {} != {nrows}*{row_bytes}", data.len()));
    }
    let total = packed_block_count_for(TensorType::Q5_0, nrows, ncols)?;
    let mut out: Vec<PackedQ5_0Block4> = Vec::new();
    out.try_reserve_exact(total).map_err(|_| format!("failed to allocate {total} packed Q5_0 blocks"))?;
    for g in 0..nrows.div_ceil(4) {
        for c in 0..nb {
            let mut block = PackedQ5_0Block4::default();
            for r in 0..4 {
                let row = g * 4 + r;
                if row >= nrows { continue; }
                let raw = &data[(row * nb + c) * 22..(row * nb + c + 1) * 22];
                block.d[r] = u16::from_le_bytes([raw[0], raw[1]]);
                block.qs[r].copy_from_slice(&raw[6..]);
                let h = u32::from_le_bytes(raw[2..6].try_into().unwrap());
                for (i, lane) in block.qh.iter_mut().enumerate() {
                    let bits = ((h >> i) & 1) | (((h >> (16 + i)) & 1) << 4);
                    *lane |= (bits as u8) << r;
                }
            }
            out.push(block);
        }
    }
    Ok(out)
}

/// Number of packed Q4_K blocks for a matrix with `nrows x ncols` elements.
pub fn packed_q4k_block_count(nrows: usize, ncols: usize) -> Result<usize, String> {
    if nrows == 0 || ncols == 0 {
        return Err("packed Q4_K matrix dimensions must be non-zero".into());
    }
    if !ncols.is_multiple_of(QK_K) {
        return Err(format!(
            "packed Q4_K requires ncols to be a multiple of {QK_K} (got {ncols})"
        ));
    }
    let groups = nrows.div_ceil(Q4K_PACK_GROUP);
    groups
        .checked_mul(ncols / QK_K)
        .ok_or_else(|| "packed Q4_K block count overflow".to_string())
}

/// Expected packed byte length for a matrix, using the 4-row interleaved layout.
pub fn packed_q4k_bytes(nrows: usize, ncols: usize) -> Result<usize, String> {
    packed_q4k_block_count(nrows, ncols)?
        .checked_mul(core::mem::size_of::<PackedQ4KBlock4>())
        .ok_or_else(|| "packed Q4_K byte length overflow".to_string())
}

/// Pack a GGUF-layout Q4_K matrix (`nrows x ncols`) into 4-row interleaved
/// cache-optimal blocks. Rows are padded to a multiple of four with zero
/// weights; padded outputs are never read by the caller.
pub fn pack_q4_k(
    data: &[u8],
    nrows: usize,
    ncols: usize,
) -> Result<Vec<PackedQ4KBlock4>, String> {
    let nb = ncols / QK_K;
    if ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err(format!(
            "packed Q4_K requires ncols to be a multiple of {QK_K} (got {ncols})"
        ));
    }
    let row_bytes = nb
        .checked_mul(core::mem::size_of::<BlockQ4_K>())
        .ok_or_else(|| "packed Q4_K row size overflow".to_string())?;
    let need = row_bytes
        .checked_mul(nrows)
        .ok_or_else(|| "packed Q4_K matrix size overflow".to_string())?;
    if data.len() != need {
        return Err(format!(
            "packed Q4_K data length {} != {nrows}*{row_bytes}",
            data.len()
        ));
    }
    let total_blocks = packed_q4k_block_count(nrows, ncols)?;
    let mut out: Vec<PackedQ4KBlock4> = Vec::new();
    out.try_reserve_exact(total_blocks)
        .map_err(|_| format!("failed to allocate {total_blocks} packed Q4_K blocks"))?;
    let groups = nrows.div_ceil(Q4K_PACK_GROUP);
    for g in 0..groups {
        for c in 0..nb {
            let mut block = PackedQ4KBlock4::default();
            for r in 0..Q4K_PACK_GROUP {
                let row = g * Q4K_PACK_GROUP + r;
                if row >= nrows {
                    continue;
                }
                let raw = &data[(row * nb + c) * 144..(row * nb + c + 1) * 144];
                let meta = &mut block.meta[r];
                meta.d = u16::from_le_bytes([raw[0], raw[1]]);
                meta.dmin = u16::from_le_bytes([raw[2], raw[3]]);
                let scales: [u8; K_SCALE_SIZE] = raw[4..16].try_into().unwrap();
                for s in 0..8 {
                    let (sc, mn) = get_scale_min_k4(s, &scales);
                    meta.scales[s] = sc;
                    meta.mins[s] = mn;
                }
                for chunk in 0..4 {
                    let src = &raw[16 + chunk * 32..16 + (chunk + 1) * 32];
                    let dst = (chunk * Q4K_PACK_GROUP + r) * 32;
                    block.qs[dst..dst + 32].copy_from_slice(src);
                }
            }
            out.push(block);
        }
    }
    Ok(out)
}

/// Pack TQ1_0 matrix rows into 4-row interleaved blocks.
pub fn pack_tq1_0(data: &[u8], nrows: usize, ncols: usize) -> Result<Vec<PackedTQ1_0Block4>, String> {
    if ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err(format!("packed TQ1_0 requires ncols multiple of {QK_K} (got {ncols})"));
    }
    let nb = ncols / QK_K;
    let row_bytes = nb.checked_mul(54).ok_or_else(|| "packed TQ1_0 row size overflow".to_string())?;
    let need = row_bytes.checked_mul(nrows).ok_or_else(|| "packed TQ1_0 size overflow".to_string())?;
    if data.len() != need {
        return Err(format!("packed TQ1_0 data length {} != {nrows}*{row_bytes}", data.len()));
    }
    let total = packed_block_count_for(TensorType::TQ1_0, nrows, ncols)?;
    let mut out: Vec<PackedTQ1_0Block4> = Vec::new();
    out.try_reserve_exact(total).map_err(|_| format!("failed to allocate {total} packed TQ1_0 blocks"))?;
    for g in 0..nrows.div_ceil(4) {
        for c in 0..nb {
            let mut block = PackedTQ1_0Block4::default();
            for r in 0..4 {
                let row = g * 4 + r;
                if row >= nrows { continue; }
                let raw = &data[(row * nb + c) * 54..(row * nb + c + 1) * 54];
                let dst = &mut block.rows[r];
                dst.qs.copy_from_slice(&raw[0..48]);
                dst.qh.copy_from_slice(&raw[48..52]);
                dst.d = u16::from_le_bytes([raw[52], raw[53]]);
            }
            out.push(block);
        }
    }
    Ok(out)
}

/// Pack TQ2_0 matrix rows into 4-row interleaved blocks.
pub fn pack_tq2_0(data: &[u8], nrows: usize, ncols: usize) -> Result<Vec<PackedTQ2_0Block4>, String> {
    if ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err(format!("packed TQ2_0 requires ncols multiple of {QK_K} (got {ncols})"));
    }
    let nb = ncols / QK_K;
    let row_bytes = nb.checked_mul(66).ok_or_else(|| "packed TQ2_0 row size overflow".to_string())?;
    let need = row_bytes.checked_mul(nrows).ok_or_else(|| "packed TQ2_0 size overflow".to_string())?;
    if data.len() != need {
        return Err(format!("packed TQ2_0 data length {} != {nrows}*{row_bytes}", data.len()));
    }
    let total = packed_block_count_for(TensorType::TQ2_0, nrows, ncols)?;
    let mut out: Vec<PackedTQ2_0Block4> = Vec::new();
    out.try_reserve_exact(total).map_err(|_| format!("failed to allocate {total} packed TQ2_0 blocks"))?;
    for g in 0..nrows.div_ceil(4) {
        for c in 0..nb {
            let mut block = PackedTQ2_0Block4::default();
            for r in 0..4 {
                let row = g * 4 + r;
                if row >= nrows { continue; }
                let raw = &data[(row * nb + c) * 66..(row * nb + c + 1) * 66];
                let dst = &mut block.rows[r];
                dst.qs.copy_from_slice(&raw[0..64]);
                dst.d = u16::from_le_bytes([raw[64], raw[65]]);
            }
            out.push(block);
        }
    }
    Ok(out)
}

/// Portable scalar reference for the packed 4-row Q4_K GEMV kernel.
///
/// `blocks` holds the packed blocks for the task's output rows, `nb` is the
/// number of 256-column super-blocks per row, `y` is the activation Q8_K row
/// (`nb` blocks), and `out` receives one f32 per output row (length may not be
/// a multiple of four; the trailing padded rows are ignored).
pub fn gemv_q4k_packed4_scalar(
    blocks: &[PackedQ4KBlock4],
    nb: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) {
    assert!(nb > 0 && y.len() >= nb);
    let count = out.len();
    let groups = count.div_ceil(Q4K_PACK_GROUP);
    assert!(blocks.len() >= groups * nb);
    for g in 0..groups {
        let valid = (count - g * Q4K_PACK_GROUP).min(Q4K_PACK_GROUP);
        let mut facc = [0.0f32; Q4K_PACK_GROUP];
        for b in 0..nb {
            let blk = &blocks[g * nb + b];
            let yb = &y[b];
            let dx = yb.d;
            for r in 0..valid {
                let meta = &blk.meta[r];
                let dw = f16_to_f32(meta.d);
                let dminw = f16_to_f32(meta.dmin);
                let mut sum_scaled = 0i64;
                let mut minsum = 0i64;
                for c in 0..4 {
                    let qs = &blk.qs[(c * Q4K_PACK_GROUP + r) * 32
                        ..(c * Q4K_PACK_GROUP + r + 1) * 32];
                    let mut lo = 0i64;
                    let mut hi = 0i64;
                    for l in 0..32 {
                        let q = qs[l];
                        lo += (q & 0x0f) as i64 * yb.qs[c * 64 + l] as i64;
                        hi += (q >> 4) as i64 * yb.qs[c * 64 + 32 + l] as i64;
                    }
                    sum_scaled += lo * meta.scales[2 * c] as i64
                        + hi * meta.scales[2 * c + 1] as i64;
                    minsum += (yb.bsums[4 * c] as i64 + yb.bsums[4 * c + 1] as i64)
                        * meta.mins[2 * c] as i64
                        + (yb.bsums[4 * c + 2] as i64 + yb.bsums[4 * c + 3] as i64)
                            * meta.mins[2 * c + 1] as i64;
                }
                facc[r] += dw * dx * sum_scaled as f32 - dminw * dx * minsum as f32;
            }
        }
        for r in 0..valid {
            out[g * Q4K_PACK_GROUP + r] = facc[r];
        }
    }
}

/// Portable scalar reference for the 4-row packed Q6_K GEMV.
pub fn gemv_q6k_packed4_scalar(
    blocks: &[PackedQ6KBlock4],
    nb: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) {
    assert!(nb > 0 && y.len() >= nb);
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(blocks.len() >= groups * nb);
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let mut facc = [0.0f32; 4];
        for b in 0..nb {
            let blk = &blocks[g * nb + b];
            let yb = &y[b];
            for r in 0..valid {
                let row = &blk.rows[r];
                let orig = BlockQ6_K {
                    ql: row.ql,
                    qh: row.qh,
                    scales: row.scales,
                    d: row.d,
                };
                facc[r] += crate::scalar::dot_q6_k_q8_k(
                    core::slice::from_ref(&orig),
                    core::slice::from_ref(yb),
                );
            }
        }
        for r in 0..valid {
            out[g * 4 + r] = facc[r];
        }
    }
}

/// Portable scalar reference for the 4-row packed Q5_0 GEMV.
pub fn gemv_q5_0_packed4_scalar(
    blocks: &[PackedQ5_0Block4],
    nb: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    assert!(nb > 0 && y.len() >= nb);
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(blocks.len() >= groups * nb);
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        let mut facc = [0.0f32; 4];
        for b in 0..nb {
            let blk = &blocks[g * nb + b];
            let yb = &y[b];
            for r in 0..valid {
                let mut sum = 0i32;
                for i in 0..16 {
                    let q = blk.qs[r][i];
                    let h = blk.qh[i] >> r;
                    let lo = (q & 15) as i32 + ((h & 1) as i32 * 16) - 16;
                    let hi = (q >> 4) as i32 + (h & 16) as i32 - 16;
                    sum += lo * yb.qs[i] as i32 + hi * yb.qs[i + 16] as i32;
                }
                facc[r] += f16_to_f32(blk.d[r]) * f16_to_f32(yb.d) * sum as f32;
            }
        }
        for r in 0..valid {
            out[g * 4 + r] = facc[r];
        }
    }
}

/// Portable scalar reference for the 4-row packed TQ1_0 GEMV.
pub fn gemv_tq1_0_packed4_scalar(
    blocks: &[PackedTQ1_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    assert!(nb_w > 0 && y.len() >= nb_w * 8);
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(blocks.len() >= groups * nb_w);
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        for r in 0..valid {
            let mut sumf = 0.0f32;
            for bi in 0..nb_w {
                let row = &blocks[g * nb_w + bi].rows[r];
                let orig = BlockTQ1_0 { qs: row.qs, qh: row.qh, d: row.d };
                let yb = &y[bi * 8..(bi + 1) * 8];
                sumf += crate::scalar::dot_tq1_0_q8_0(core::slice::from_ref(&orig), yb);
            }
            out[g * 4 + r] = sumf;
        }
    }
}

/// Portable scalar reference for the 4-row packed TQ2_0 GEMV.
pub fn gemv_tq2_0_packed4_scalar(
    blocks: &[PackedTQ2_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    assert!(nb_w > 0 && y.len() >= nb_w * 8);
    let count = out.len();
    let groups = count.div_ceil(4);
    assert!(blocks.len() >= groups * nb_w);
    for g in 0..groups {
        let valid = (count - g * 4).min(4);
        for r in 0..valid {
            let mut sumf = 0.0f32;
            for bi in 0..nb_w {
                let row = &blocks[g * nb_w + bi].rows[r];
                let orig = BlockTQ2_0 { qs: row.qs, d: row.d };
                let yb = &y[bi * 8..(bi + 1) * 8];
                sumf += crate::scalar::dot_tq2_0_q8_0(core::slice::from_ref(&orig), yb);
            }
            out[g * 4 + r] = sumf;
        }
    }
}
