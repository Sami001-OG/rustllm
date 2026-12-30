//! GGML-compatible quantization block layouts, tensor types, and helpers.
//!
//! All block structs are `#[repr(C)]` and `Pod`, which allows zero-copy typed
//! views over mmap-backed GGUF tensor data. Sizes match `ggml` exactly.

use bytemuck::{Pod, Zeroable};

pub const QK4_0: usize = 32;
pub const QK4_1: usize = 32;
pub const QK5_0: usize = 32;
pub const QK5_1: usize = 32;
pub const QK8_0: usize = 32;
pub const QK8_1: usize = 32;
pub const QK_K: usize = 256;
pub const QK_TQ1_0: usize = QK_K;
pub const QK_TQ2_0: usize = QK_K;
pub const QK_IQ4_NL: usize = 32;
/// Non-linear 4-bit lookup table used by IQ4_NL / IQ4_XS (ggml kvalues_iq4nl).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
pub const K_SCALE_SIZE: usize = 12;

/// Legacy 4-bit block, symmetric around 8, block size 32.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; QK4_0 / 2],
}

/// Legacy 4-bit block with affine min, block size 32.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ4_1 {
    pub d: u16,
    pub m: u16,
    pub qs: [u8; QK4_1 / 2],
}

/// Legacy 5-bit block, symmetric around 16, block size 32.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ5_0 {
    pub d: u16,
    pub qh: [u8; 4],
    pub qs: [u8; QK5_0 / 2],
}

/// Legacy 5-bit block with affine min, block size 32.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ5_1 {
    pub d: u16,
    pub m: u16,
    pub qh: [u8; 4],
    pub qs: [u8; QK5_1 / 2],
}

/// Legacy 8-bit block, block size 32.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; QK8_0],
}

/// K-quant 4-bit super-block, 256 weights, 8 sub-blocks of 32.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ4_K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; K_SCALE_SIZE],
    pub qs: [u8; QK_K / 2],
}

/// K-quant 5-bit super-block, 256 weights, 8 sub-blocks of 32.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ5_K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; K_SCALE_SIZE],
    pub qh: [u8; QK_K / 8],
    pub qs: [u8; QK_K / 2],
}

/// K-quant 6-bit super-block, 256 weights, 16 sub-blocks of 16.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ6_K {
    pub ql: [u8; QK_K / 2],
    pub qh: [u8; QK_K / 4],
    pub scales: [i8; QK_K / 16],
    pub d: u16,
}

/// K-quant 8-bit activation super-block, 256 values.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BlockQ8_K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}


/// Ternary 1.58-bit block (5 trits/byte, ~1.69 bpw): 48 packed qs bytes,
/// 4 qh bytes (4 trits/byte) and one f16 scale. 256 elements, 54 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockTQ1_0 {
    pub qs: [u8; 48],
    pub qh: [u8; 4],
    pub d: u16,
}

/// Ternary 2.0-bit block (4 trits/byte, ~2.06 bpw): 64 packed qs bytes and one
/// f16 scale. 256 elements, 66 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockTQ2_0 {
    pub qs: [u8; 64],
    pub d: u16,
}

/// Q2_K block: 16 4-bit scales/mins, 64 packed 2-bit quants, f16 super-scale d
/// and f16 min scale dmin. 256 elements, 84 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ2_K {
    pub scales: [u8; QK_K / 16],
    pub qs: [u8; QK_K / 4],
    pub d: u16,
    pub dmin: u16,
}

/// Q3_K block: 32 high-bit mask bytes, 64 packed 2-bit low quants, 12 bytes of
/// packed 6-bit scales, f16 super-scale d. 256 elements, 110 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ3_K {
    pub hmask: [u8; QK_K / 8],
    pub qs: [u8; QK_K / 4],
    pub scales: [u8; 12],
    pub d: u16,
}

/// IQ4_NL block: f16 scale d and 16 bytes of non-linear 4-bit quants.
/// 32 elements, 18 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockIQ4NL {
    pub d: u16,
    pub qs: [u8; QK_IQ4_NL / 2],
}

/// IQ4_XS block: f16 scale d, 16-bit high scale bits, 4 low-scale bytes,
/// 128 bytes of non-linear 4-bit quants. 256 elements, 136 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockIQ4XS {
    pub d: u16,
    pub scales_h: u16,
    pub scales_l: [u8; QK_K / 64],
    pub qs: [u8; QK_K / 2],
}

// Manual Default impls (arrays larger than 32 do not implement Default).
macro_rules! impl_zero_default {
    ($($t:ty),* $(,)?) => { $(
        impl Default for $t {
            #[inline]
            fn default() -> Self { <Self as Zeroable>::zeroed() }
        }
    )* };
}
impl_zero_default!(
    BlockQ4_0, BlockQ4_1, BlockQ5_0, BlockQ5_1, BlockQ8_0, BlockQ4_K, BlockQ5_K, BlockQ6_K,
    BlockQ8_K, BlockTQ1_0, BlockTQ2_0, BlockQ2_K, BlockQ3_K, BlockIQ4NL, BlockIQ4XS
);

// Compile-time layout checks: these must match ggml-common.h byte for byte.
const _: () = {
    assert!(core::mem::size_of::<BlockQ4_0>() == 18);
    assert!(core::mem::size_of::<BlockQ4_1>() == 20);
    assert!(core::mem::size_of::<BlockQ5_0>() == 22);
    assert!(core::mem::size_of::<BlockQ5_1>() == 24);
    assert!(core::mem::size_of::<BlockQ8_0>() == 34);
    assert!(core::mem::size_of::<BlockQ4_K>() == 144);
    assert!(core::mem::size_of::<BlockQ5_K>() == 176);
    assert!(core::mem::size_of::<BlockQ6_K>() == 210);
    assert!(core::mem::size_of::<BlockQ8_K>() == 292);
    assert!(core::mem::size_of::<BlockTQ1_0>() == 54);
    assert!(core::mem::size_of::<BlockTQ2_0>() == 66);
    assert!(core::mem::size_of::<BlockQ2_K>() == 84);
    assert!(core::mem::size_of::<BlockQ3_K>() == 110);
    assert!(core::mem::size_of::<BlockIQ4NL>() == 18);
    assert!(core::mem::size_of::<BlockIQ4XS>() == 136);
    assert!(core::mem::align_of::<BlockQ8_K>() == 4);
};

/// GGML tensor types (numeric IDs are part of the GGUF file format).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1_M,
    BF16,
    TQ1_0,
    TQ2_0,
    Unknown(u32),
}

impl TensorType {
    pub fn from_ggml_id(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1_M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            other => Self::Unknown(other),
        }
    }

    pub fn ggml_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::Q8_K => 15,
            Self::IQ2_XXS => 16,
            Self::IQ2_XS => 17,
            Self::IQ3_XXS => 18,
            Self::IQ1_S => 19,
            Self::IQ4_NL => 20,
            Self::IQ3_S => 21,
            Self::IQ2_S => 22,
            Self::IQ4_XS => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::IQ1_M => 29,
            Self::BF16 => 30,
            Self::TQ1_0 => 34,
            Self::TQ2_0 => 35,
            Self::Unknown(v) => v,
        }
    }

    /// Number of elements in one quantization block (1 for non-quantized types).
    pub fn block_elems(self) -> Option<usize> {
        Some(match self {
            Self::F32 | Self::F16 | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::F64
            | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1
            | Self::IQ4_NL => 32,
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::Q8_K => 256,
            Self::IQ4_XS => 256,
            Self::TQ1_0 | Self::TQ2_0 => 256,
            _ => return None,
        })
    }

    /// Bytes in one quantization block.
    pub fn block_bytes(self) -> Option<usize> {
        Some(match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::BF16 => 2,
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::F64 => 8,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q8_K => 292,
            // Unsupported K-quants still have known sizes so the loader can
            // compute tensor extents and report them cleanly.
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ4_NL => 18,
            Self::IQ3_S => 110,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
            Self::IQ1_M => 56,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
            Self::Unknown(_) => return None,
        })
    }

    /// Byte size of a row with `cols` elements, if the type is known and
    /// `cols` is a multiple of the block size.
    pub fn row_bytes(self, cols: usize) -> Option<usize> {
        let be = self.block_elems()?;
        let bb = self.block_bytes()?;
        if !cols.is_multiple_of(be) {
            return None;
        }
        Some((cols / be) * bb)
    }

    /// Human-readable name matching common GGUF tooling.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1_M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
            Self::Unknown(_) => "UNKNOWN",
        }
    }

    /// Whether this crate can execute a matrix-vector product for this type.
    pub fn supports_matvec(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::Q4_0
                | Self::Q5_0
                | Self::Q8_0
                | Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::TQ1_0
                | Self::TQ2_0
                | Self::Q2_K
                | Self::Q3_K
                | Self::IQ4_NL
                | Self::IQ4_XS
                | Self::BF16
                | Self::Q8_K
        )
    }

    /// Whether dequantization to f32 is implemented.
    pub fn supports_dequant(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::BF16
                | Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q8_0
                | Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::Q8_K
                | Self::Q2_K
                | Self::Q3_K
                | Self::IQ4_NL
                | Self::IQ4_XS
                | Self::TQ1_0
                | Self::TQ2_0
        )
    }
}

/// IEEE 754 binary16 to binary32 conversion (exact, including subnormals).
///
/// The common case (normal and finite) is a branchless bit shuffle; zero,
/// subnormal, infinity and NaN values are routed to a cold out-of-line helper
/// so hot quantization loops stay small and predictable.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let e = (h >> 10) & 0x1f;
    if e == 0 || e == 31 {
        return f16_to_f32_slow(h);
    }
    let sign = ((h as u32) & 0x8000) << 16;
    let bits = sign | (((e as u32) + 112) << 23) | (((h & 0x03ff) as u32) << 13);
    f32::from_bits(bits)
}

#[cold]
#[inline(never)]
fn f16_to_f32_slow(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e: u32 = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else {
        sign | 0x7f80_0000 | (mant << 13)
    };
    f32::from_bits(bits)
}

/// IEEE 754 binary32 to binary16 conversion (round to nearest, ties to even).
#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf / NaN.
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7c00 | ((mant >> 13) as u16).max(0x0200);
    }

    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) == 1) {
            half += 1;
        }
        return sign | half as u16;
    }

    let mut h = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        // A carry into the exponent field correctly produces the next binade
        // (or +/-inf when rounding the largest finite value).
        h += 1;
    }
    sign | h as u16
}

/// Unpack the 6-bit scale and 6-bit min for sub-block `j` of a K-quant
/// super-block (`K_SCALE_SIZE == 12`).
#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8; K_SCALE_SIZE]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize a raw little-endian f16 vector (used for F16 KV cache and F16
/// tensors).
#[inline]
pub fn dequantize_f16(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_specials() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(1.0e6), 0x7c00);
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(0.0), 0);
        // Round to nearest even: halfway between 1.0 and next f16 down/up.
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3c00); // ties to even
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11) + 2.0f32.powi(-23)), 0x3c01);
    }

    #[test]
    fn f16_roundtrip_all_finite() {
        for h in 0u16..=0xffff {
            let f = f16_to_f32(h);
            if !f.is_finite() {
                continue;
            }
            let h2 = f32_to_f16(f);
            let f2 = f16_to_f32(h2);
            if f == 0.0 {
                assert_eq!(f2, 0.0);
                assert_eq!(f.to_bits(), f2.to_bits());
            } else {
                assert_eq!(f.to_bits(), f2.to_bits(), "roundtrip failed for {h:#06x}");
            }
        }
    }

    #[test]
    fn scale_min_extraction() {
        let mut q = [0u8; 12];
        for j in 0..4 {
            q[j] = (j as u8 + 1) | (0b10 << 6); // upper bits feed sub-block j+4 scale
            q[j + 4] = (j as u8 + 11) | (0b01 << 6); // upper bits feed sub-block j+4 min
        }
        // Low nibbles of scales[8..12]: low 4 bits of scales 4..8; high nibble: mins 4..8.
        for j in 0..4 {
            q[j + 8] = (j as u8 + 3) | ((j as u8 + 7) << 4);
        }
        for j in 0..4 {
            let (s, m) = get_scale_min_k4(j, &q);
            assert_eq!(s, (j as u8 + 1) & 63);
            assert_eq!(m, (j as u8 + 11) & 63);
        }
        for j in 4..8 {
            let k = j - 4;
            let (s, m) = get_scale_min_k4(j, &q);
            assert_eq!(s, (k as u8 + 3) | (0b10 << 4));
            assert_eq!(m, (k as u8 + 7) | (0b01 << 4));
        }
    }
}
