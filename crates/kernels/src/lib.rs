//! `rustllm-kernels`: portable scalar and hand-tuned ARM64 NEON kernels.
//!
//! The crate exposes a small safe API. Backend selection happens at runtime:
//! * `Auto` / `Neon`: best available AArch64 path (dotprod when present,
//!   otherwise baseline NEON; plain NEON is also used to execute the
//!   `vmlaq_f32` FP32 paths everywhere).
//! * `NeonBase`: force baseline NEON even if dotprod is available (useful for
//!   testing).
//! * `Scalar`: portable fallback, also used on x86 hosts.
//! * `F32Dequant`: dequantize weights and use FP32 vector dot products. This
//!   is a numerical reference mode, much slower than integer dot products.

#![allow(non_camel_case_types)]
#![allow(
    clippy::needless_range_loop,
    clippy::chunks_exact_to_as_chunks,
    clippy::too_many_arguments,
    clippy::manual_clamp,
    clippy::unnecessary_cast,
    clippy::field_reassign_with_default,
    clippy::if_same_then_else
)]
#![cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]

pub mod packed;
pub mod pool;
pub mod quant;
pub mod scalar;
pub mod ternary;

#[cfg(feature = "deepseek")]
pub mod deepseek;
#[cfg(feature = "gdn")]
pub mod gdn;
#[cfg(feature = "qwen4-hc")]
pub mod qwen4_hc;
#[cfg(feature = "qwen4-ple")]
pub mod qwen4_ple;
#[cfg(feature = "qwen4-moe")]
pub mod qwen4_moe;

#[cfg(feature = "qwen4-qsa")]
pub mod qwen4_qsa;

#[cfg(any(
    feature = "gdn",
    feature = "qwen4-qsa",
    feature = "qwen4-hc",
    feature = "qwen4-ple",
    feature = "qwen4-moe"
))]
pub mod qwen4_linear;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_prefill;

#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
mod x86_lowbit;
#[cfg(target_arch = "x86_64")]
mod x86_amx;
#[cfg(target_arch = "x86_64")]
mod x86_decode;
#[cfg(target_arch = "x86_64")]
mod x86_prefill;
#[cfg(target_arch = "x86_64")]
mod x86_ops;
#[cfg(target_arch = "x86_64")]
mod x86_packed;
#[cfg(target_arch = "x86_64")]
mod x86_tiles;

#[cfg(target_arch = "x86_64")]
fn x86_ops_available(ctx: &ComputeContext) -> bool {
    ctx.backend() != KernelBackend::Scalar && x86::avx2_fma_available()
}

#[cfg(target_arch = "x86_64")]
fn x86_ops_avx512() -> bool {
    x86::avx512f_bw_available() && x86::avx2_fma_available()
}

/// Pack Q4_K/Q6_K into the in-memory x86 eight-row layout when available.
/// Returns `Ok(None)` on other hosts or shapes that need the portable layout.
pub fn pack_tensor_x86(
    ty: TensorType,
    data: &[u8],
    nrows: usize,
    ncols: usize,
) -> Result<Option<X86Packed>, String> {
    let _ = (ty, data, nrows, ncols);
    #[cfg(target_arch = "x86_64")]
    if x86::avx2_fma_available() && x86::bmi2_available() && nrows.is_multiple_of(8) {
        match ty {
            TensorType::Q4_K => {
                let packed = if x86_packed::q4_uses_split_avx2() {
                    x86_packed::pack_q4_avx2(data, nrows, ncols)?
                } else {
                    x86_packed::pack_q4(data, nrows, ncols)?
                };
                return Ok(Some(packed));
            }
            TensorType::Q6_K => {
                let packed = if x86_packed::q6_uses_compact_layout(ncols) {
                    x86_packed::pack_q6_amd(data, nrows, ncols)?
                } else {
                    x86_packed::pack_q6(data, nrows, ncols)?
                };
                return Ok(Some(packed));
            }
            _ => {}
        }
    }
    Ok(None)
}

/// Whether this host can execute the AMX int8 prefill kernels.
pub fn x86_amx_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x86_amx::available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Pack Q4_K/Q6_K for AMX int8 prefill. Returns `Ok(None)` when unsupported.
pub fn pack_tensor_amx(
    ty: TensorType,
    data: &[u8],
    nrows: usize,
    ncols: usize,
) -> Result<Option<AmxPacked>, String> {
    let _ = (ty, data, nrows, ncols);
    #[cfg(target_arch = "x86_64")]
    if x86_amx::available() && nrows.is_multiple_of(32) && ncols.is_multiple_of(QK_K) {
        match ty {
            TensorType::Q4_K => return x86_amx::pack_q4(data, nrows, ncols).map(Some),
            TensorType::Q6_K => return x86_amx::pack_q6(data, nrows, ncols).map(Some),
            _ => {}
        }
    }
    Ok(None)
}

/// Bytes required for the AMX A-tile staging buffer for a batch and width.
pub fn amx_stage_bytes(cols: usize, batch: usize) -> usize {
    if cols == 0 || !(2..=32).contains(&batch) {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let b = x86_amx::staged_a_bytes(batch, cols);
        b.next_multiple_of(64)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Raw GGUF kernels for Q4_K/Q6_K need no secondary weight allocation.
#[inline]
pub fn raw_k_vnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x86::avx2_fma_available() && x86::avx512_vnni_available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

pub use packed::{
    pack_q4_k, pack_q5_0, pack_q6_k, pack_tensor, packed_block_count_for, packed_bytes_for,
    packed_q4k_block_count, packed_q4k_bytes, repack_supported, PackedQ4KBlock4, PackedQ4KMeta,
    PackedQ5_0Block4, PackedQ6KBlock4, PackedQ6KRow, PackedTQ1_0Block4, PackedTQ1_0Row,
    PackedTQ2_0Block4, PackedTQ2_0Row, PackedTensorData,
};
pub use pool::ThreadPool;
pub use quant::*;

mod moe_decode;
pub use moe_decode::{
    moe_ffn_decode, moe_ffn_decode_batch, moe_ffn_supported, MoeBatchScratch,
    MoeDecodeScratch, MoeFfnExpert, MOE_DECODE_LANES,
};
#[cfg(target_arch = "x86_64")]
pub use x86_amx::AmxPacked;
#[cfg(target_arch = "x86_64")]
pub use x86_packed::X86Packed;

/// Placeholder on targets without AMX support.
#[cfg(not(target_arch = "x86_64"))]
pub struct AmxPacked(Vec<u8>);

/// Placeholder on targets without x86 packed kernels.
#[cfg(not(target_arch = "x86_64"))]
pub struct X86Packed(Vec<u8>);

#[cfg(not(target_arch = "x86_64"))]
impl X86Packed {
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl core::ops::Deref for X86Packed {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl AmxPacked {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
pub use ternary::*;

/// A numerical matrix-vector / matrix-matrix backend selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelBackend {
    Auto,
    Scalar,
    Neon,
    NeonBase,
    F32Dequant,
}

/// Resolved SIMD capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Simd {
    Scalar,
    Neon,
    NeonDot,
    /// NEON + dotprod + i8mm (detected at runtime). Legacy unsigned-nibble
    /// quants use the `usdot` i8mm instruction via inline assembly.
    NeonI8mm,
}

/// Which RoPE pair layout the GGUF weights use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeLayout {
    /// Pairs of consecutive values `(2j, 2j+1)` — used by Llama / SmolLM GGUFs
    /// (the converter permutes Q/K weights).
    Adjacent,
    /// Split-half pairs `(j, j + rope_dim/2)` — used by Qwen2 and other NeoX
    /// style models.
    NeoX,
}

#[derive(Clone, Copy, Debug)]
pub struct Resolved {
    pub simd: Simd,
    pub f32_dequant: bool,
    /// Integer dot kernels are used for the low-bit formats
    /// Q2_K/Q3_K/IQ4_XS/IQ4_NL instead of the dequantize-row fallback. On
    /// `Scalar`/`NeonBase` backends these are the exact scalar reference dots.
    pub native_lowbit: bool,
    /// SIMD low-bit dots are selected (AArch64 dotprod/i8mm or x86_64 AVX2).
    pub lowbit_simd: bool,
}

#[cfg(target_arch = "aarch64")]
fn detect_simd() -> Simd {
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    let i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
    if i8mm && dotprod {
        // i8mm kernels only replace unsigned Q4_0/Q5_0 dots; the rest of the
        // engine still calls dotprod kernels, which i8mm-capable CPUs support.
        Simd::NeonI8mm
    } else if dotprod {
        Simd::NeonDot
    } else {
        Simd::Neon
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn detect_simd() -> Simd {
    Simd::Scalar
}

#[cfg(target_arch = "aarch64")]
fn lowbit_simd_available(simd: Simd) -> bool {
    matches!(simd, Simd::NeonDot | Simd::NeonI8mm)
}

#[cfg(target_arch = "x86_64")]
fn lowbit_simd_available(_simd: Simd) -> bool {
    x86::avx2_available()
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn lowbit_simd_available(_simd: Simd) -> bool {
    false
}

impl KernelBackend {
    pub fn resolve(self) -> Resolved {
        match self {
            KernelBackend::Auto | KernelBackend::Neon => {
                let simd = detect_simd();
                Resolved {
                    simd,
                    f32_dequant: false,
                    native_lowbit: true,
                    lowbit_simd: lowbit_simd_available(simd),
                }
            }
            KernelBackend::NeonBase => Resolved {
                simd: if cfg!(target_arch = "aarch64") {
                    Simd::Neon
                } else {
                    Simd::Scalar
                },
                f32_dequant: false,
                native_lowbit: true,
                lowbit_simd: false,
            },
            KernelBackend::Scalar => Resolved {
                simd: Simd::Scalar,
                f32_dequant: false,
                native_lowbit: true,
                lowbit_simd: false,
            },
            KernelBackend::F32Dequant => Resolved {
                simd: detect_simd(),
                f32_dequant: true,
                native_lowbit: false,
                lowbit_simd: false,
            },
        }
    }
}

/// Execution context shared by the runtime: resolved backend plus a reusable
/// thread pool. Creating the context spawns worker threads once.
pub struct ComputeContext {
    backend: KernelBackend,
    resolved: Resolved,
    pool: Option<ThreadPool>,
}

impl ComputeContext {
    pub fn new(backend: KernelBackend, threads: usize) -> Result<Self, String> {
        let threads = threads.max(1);
        let pool = if threads > 1 {
            Some(ThreadPool::new(threads)?)
        } else {
            None
        };
        Ok(Self {
            backend,
            resolved: backend.resolve(),
            pool,
        })
    }

    #[inline]
    pub fn backend(&self) -> KernelBackend {
        self.backend
    }

    #[inline]
    pub fn resolved(&self) -> Resolved {
        self.resolved
    }

    #[inline]
    pub fn threads(&self) -> usize {
        self.pool.as_ref().map_or(1, |p| p.threads())
    }

    #[inline]
    fn par_for_limited<F: Fn(usize, usize) + Sync>(
        &self,
        n_tasks: usize,
        max_threads: usize,
        f: F,
    ) {
        match &self.pool {
            Some(p) => p.parallel_for_limited(n_tasks, max_threads, f),
            None => {
                for t in 0..n_tasks {
                    f(0, t);
                }
            }
        }
    }

    /// Run `f(worker_id, task)` across a limited number of pool workers.
    /// Used by the runtime for cross-expert MoE dispatch without nested
    /// thread-pool jobs.
    #[inline]
    pub fn parallel_for_limited<F: Fn(usize, usize) + Sync>(
        &self,
        n_tasks: usize,
        max_threads: usize,
        f: F,
    ) {
        self.par_for_limited(n_tasks, max_threads, f);
    }
}

// ---------------------------------------------------------------------------
// Row dequantization / raw cast helpers
// ---------------------------------------------------------------------------

fn cast_blocks<T: bytemuck::Pod>(bytes: &[u8]) -> Result<&[T], String> {
    bytemuck::try_cast_slice(bytes).map_err(|e| format!("aligned block cast failed: {e}"))
}

/// Dequantize a raw tensor row (or any contiguous run of quant blocks) into
/// `out`. Returns an error for unsupported types or length mismatches.
pub fn dequantize_raw(ty: TensorType, bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    let be = ty
        .block_elems()
        .ok_or_else(|| format!("unknown block size for {}", ty.name()))?;
    let bb = ty
        .block_bytes()
        .ok_or_else(|| format!("unknown block bytes for {}", ty.name()))?;
    if !out.len().is_multiple_of(be) {
        return Err(format!(
            "output length {} is not a multiple of block size {be} for {}",
            out.len(),
            ty.name()
        ));
    }
    let nb = out.len() / be;
    if bytes.len() != nb * bb {
        return Err(format!(
            "byte length {} does not match {} blocks of {} ({} bytes)",
            bytes.len(),
            nb,
            ty.name(),
            bb
        ));
    }
    match ty {
        TensorType::F32 => {
            let src = cast_blocks::<f32>(bytes)?;
            out.copy_from_slice(src);
        }
        TensorType::F16 => {
            let src = cast_blocks::<u16>(bytes)?;
            dequantize_f16(src, out);
        }
        TensorType::BF16 => {
            let src = cast_blocks::<u16>(bytes)?;
            for (d, &s) in out.iter_mut().zip(src.iter()) {
                *d = f32::from_bits((s as u32) << 16);
            }
        }
        TensorType::Q4_0 => scalar::dequantize_q4_0(cast_blocks(bytes)?, out),
        TensorType::Q4_1 => scalar::dequantize_q4_1(cast_blocks(bytes)?, out),
        TensorType::Q5_0 => scalar::dequantize_q5_0(cast_blocks(bytes)?, out),
        TensorType::Q5_1 => scalar::dequantize_q5_1(cast_blocks(bytes)?, out),
        TensorType::Q8_0 => scalar::dequantize_q8_0(cast_blocks(bytes)?, out),
        TensorType::Q4_K => scalar::dequantize_q4_k(cast_blocks(bytes)?, out),
        TensorType::Q5_K => scalar::dequantize_q5_k(cast_blocks(bytes)?, out),
        TensorType::Q6_K => scalar::dequantize_q6_k(cast_blocks(bytes)?, out),
        TensorType::Q8_K => scalar::dequantize_q8_k(cast_blocks(bytes)?, out),
        TensorType::Q2_K => dequantize_q2_k_dispatch(bytes, out)?,
        TensorType::Q3_K => dequantize_q3_k_dispatch(bytes, out)?,
        TensorType::IQ4_NL => scalar::dequantize_iq4_nl(cast_blocks(bytes)?, out),
        TensorType::IQ4_XS => dequantize_iq4_xs_dispatch(bytes, out)?,
        TensorType::TQ1_0 => dequantize_tq1_0_dispatch(bytes, out)?,
        TensorType::TQ2_0 => dequantize_tq2_0_dispatch(bytes, out)?,
        other => {
            return Err(format!(
                "dequantization not implemented for {}",
                other.name()
            ))
        }
    }
    Ok(())
}

fn dequantize_row_into(ty: TensorType, row: &[u8], out: &mut [f32]) -> Result<(), String> {
    dequantize_raw(ty, row, out)
}

#[inline]
fn is_dequant_fallback_type(ty: TensorType) -> bool {
    matches!(
        ty,
        TensorType::Q2_K
            | TensorType::Q3_K
            | TensorType::IQ4_NL
            | TensorType::IQ4_XS
            | TensorType::BF16
            | TensorType::Q8_K
    )
}

/// Whether the resolved backend has native SIMD integer dot kernels for the
/// low-bit formats Q2_K/Q3_K/IQ4_XS and IQ4_NL. On hosts without them those
/// formats keep the allocation-free dequantize-row fallback.
#[inline]
fn has_native_lowbit_dot(resolved: Resolved) -> bool {
    resolved.native_lowbit
}

// ---------------------------------------------------------------------------
// Activation quantization scratch
// ---------------------------------------------------------------------------

/// Fallible calloc-style allocation for `Zeroable` types. Unlike
/// `try_reserve_exact` + `resize`, this does not touch untouched pages, so
/// pre-allocated KV/scratch capacity only becomes resident when used.
fn zeroed_vec<T: bytemuck::Zeroable>(len: usize, what: &str) -> Result<Vec<T>, String> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = std::alloc::Layout::array::<T>(len)
        .map_err(|_| format!("{what}: size overflow for {len} elements"))?;
    // SAFETY: layout has non-zero size (len > 0, T is Zeroable so not a ZST)
    // and correct alignment; the returned block is zero-initialized (calloc
    // semantics) and handed to a Vec with identical length/capacity.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) } as *mut T;
    if ptr.is_null() {
        return Err(format!("failed to allocate {what} ({len} elements)"));
    }
    Ok(unsafe { Vec::from_raw_parts(ptr, len, len) })
}

/// Reusable buffers for quantized activations. Allocated once by the engine;
/// every matvec/matmul call reuses these buffers without heap allocation.
pub struct QuantScratch {
    #[cfg(target_arch = "x86_64")]
    tiles: Vec<x86_tiles::Tile>,
    #[cfg(target_arch = "x86_64")]
    tiles8: Vec<x86_tiles::Tile8>,
    #[cfg(target_arch = "x86_64")]
    amx_a: Vec<x86_amx::AmxBytes>,
    pub q8_0: Vec<BlockQ8_0>,
    pub q8_k: Vec<BlockQ8_K>,
    /// Reusable F32 row buffer for dequantizing dequant-only weight types.
    pub dequant_row: Vec<f32>,
}

impl QuantScratch {
    pub fn tile_bytes(cols: usize, batch: usize) -> usize {
        let _ = (cols, batch);
        #[cfg(target_arch = "x86_64")]
        {
            let nb = cols.div_ceil(256).max(1);
            let amx_bytes = if x86_amx::available() {
                2 * amx_stage_bytes(cols, batch)
            } else {
                0
            };
            if raw_k_vnni_available() {
                return nb * (batch / 16) * core::mem::size_of::<x86_tiles::Tile>()
                    + amx_bytes;
            }
            if x86::avx2_fma_available() {
                return nb * (batch / 8) * core::mem::size_of::<x86_tiles::Tile8>()
                    + amx_bytes;
            }
            if x86_amx::available() {
                return amx_bytes;
            }
        }
        0
    }
    pub fn new(max_cols: usize, max_batch: usize) -> Self {
        Self::try_new(max_cols, max_batch).expect("failed to allocate QuantScratch")
    }

    /// Fallible variant used by the engine to report allocation failures
    /// instead of aborting when a request is unreasonably large.
    pub fn try_new(max_cols: usize, max_batch: usize) -> Result<Self, String> {
        let nb0 = max_cols.div_ceil(QK8_0).max(1);
        let nbk = max_cols.div_ceil(QK_K).max(1);
        let mb = max_batch.max(1);
        // Lazily backed zeroed allocation (calloc-style): pages are only
        // faulted when written, keeping peak RSS equal to actually-used scratch.
        Ok(Self {
            #[cfg(target_arch = "x86_64")]
            tiles: if raw_k_vnni_available() {
                zeroed_vec(nbk * (mb / 16), "VNNI activation tiles")?
            } else {
                Vec::new()
            },
            #[cfg(target_arch = "x86_64")]
            tiles8: if !raw_k_vnni_available() && x86::avx2_fma_available() {
                zeroed_vec(nbk * (mb / 8), "AVX2 activation tiles")?
            } else {
                Vec::new()
            },
            #[cfg(target_arch = "x86_64")]
            amx_a: if x86_amx::available() {
                zeroed_vec(
                    2 * amx_stage_bytes(max_cols, mb) / core::mem::size_of::<x86_amx::AmxBytes>(),
                    "AMX activation staging",
                )?
            } else {
                Vec::new()
            },
            q8_0: zeroed_vec(nb0 * mb, "Q8_0 activation blocks")?,
            q8_k: zeroed_vec(nbk * mb, "Q8_K activation blocks")?,
            dequant_row: zeroed_vec(max_cols.max(1), "dequantized weight row")?,
        })
    }

    pub fn bytes(&self) -> usize {
        #[cfg(target_arch = "x86_64")]
        let extra = core::mem::size_of_val(self.tiles.as_slice())
            + core::mem::size_of_val(self.tiles8.as_slice())
            + core::mem::size_of_val(self.amx_a.as_slice());
        #[cfg(not(target_arch = "x86_64"))]
        let extra = 0;
        self.q8_0.len() * core::mem::size_of::<BlockQ8_0>()
            + extra
            + self.q8_k.len() * core::mem::size_of::<BlockQ8_K>()
            + self.dequant_row.len() * core::mem::size_of::<f32>()
    }

    /// Exact heap bytes that [`QuantScratch::try_new`] allocates for this
    /// `(max_cols, max_batch)` pair, without constructing the scratch.
    pub fn bytes_for(max_cols: usize, max_batch: usize) -> usize {
        let nb0 = max_cols.div_ceil(QK8_0).max(1);
        let nbk = max_cols.div_ceil(QK_K).max(1);
        let mb = max_batch.max(1);
        #[allow(unused_mut)]
        let mut bytes = nb0 * mb * core::mem::size_of::<BlockQ8_0>()
            + nbk * mb * core::mem::size_of::<BlockQ8_K>()
            + max_cols.max(1) * core::mem::size_of::<f32>();
        #[cfg(target_arch = "x86_64")]
        {
            if raw_k_vnni_available() {
                bytes += nbk * (mb / 16) * core::mem::size_of::<x86_tiles::Tile>();
            } else if x86::avx2_fma_available() {
                bytes += nbk * (mb / 8) * core::mem::size_of::<x86_tiles::Tile8>();
            }
            if x86_amx::available() {
                let elems =
                    2 * amx_stage_bytes(max_cols, mb) / core::mem::size_of::<x86_amx::AmxBytes>();
                bytes += elems * core::mem::size_of::<x86_amx::AmxBytes>();
            }
        }
        bytes
    }
}

pub fn quantize_row_q8_0(_ctx: &ComputeContext, x: &[f32], dst: &mut [BlockQ8_0]) {
    #[cfg(target_arch = "aarch64")]
    if _ctx.resolved().simd != Simd::Scalar {
        return unsafe { neon::quantize_row_q8_0(x, dst) };
    }
    scalar::quantize_row_q8_0(x, dst);
}

pub fn quantize_row_q8_k(_ctx: &ComputeContext, x: &[f32], dst: &mut [BlockQ8_K]) {
    #[cfg(target_arch = "x86_64")]
    if _ctx.backend() != KernelBackend::Scalar && x86::avx512f_bw_available() {
        return unsafe { x86::quantize_k(x, dst) };
    }
    #[cfg(target_arch = "aarch64")]
    if _ctx.resolved().simd != Simd::Scalar {
        return unsafe { neon::quantize_row_q8_k(x, dst) };
    }
    scalar::quantize_row_q8_k(x, dst);
}

// ---------------------------------------------------------------------------
// High-level elementwise kernels
// ---------------------------------------------------------------------------

pub fn dot_f32(ctx: &ComputeContext, a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        return unsafe { if x86_ops_avx512() { x86_ops::dot_f32(a, b) } else { x86_ops::dot_f32_avx2(a, b) } };
    }
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            return unsafe { neon::dot_f32(a, b) };
        }
    }
    scalar::dot_f32(a, b)
}

/// Vectorized dequantization of Q8_0 blocks into F32.
pub fn dequantize_q8_0_slice(ctx: &ComputeContext, src: &[BlockQ8_0], dst: &mut [f32]) {
    debug_assert_eq!(src.len() * QK8_0, dst.len());
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe { neon::dequantize_q8_0(src, dst) };
            return;
        }
    }
    let _ = ctx;
    scalar::dequantize_q8_0(src, dst);
}

/// Vectorized dequantization of an F16 slice into F32.
pub fn dequantize_f16_slice(ctx: &ComputeContext, src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) && is_x86_feature_detected!("f16c") {
        unsafe { x86_ops::dequantize_f16(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe { neon::dequantize_f16(src, dst) };
            return;
        }
    }
    let _ = ctx;
    dequantize_f16(src, dst);
}

/// Dot product of an F16 vector with an F32 vector.
pub fn dot_f16_f32(ctx: &ComputeContext, a: &[u16], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            return unsafe { neon::dot_f16_f32(a, b) };
        }
    }
    scalar::dot_f16_f32(a, b)
}

pub fn vec_add_inplace(ctx: &ComputeContext, dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        return unsafe { if x86_ops_avx512() { x86_ops::vec_add_inplace(dst, src) } else { x86_ops::vec_add_inplace_avx2(dst, src) } };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe { neon::vec_add_inplace(dst, src) };
            return;
        }
    }
    scalar::vec_add_inplace(dst, src);
}

pub fn rmsnorm(ctx: &ComputeContext, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        return unsafe { if x86_ops_avx512() { x86_ops::rmsnorm(x, w, out, eps) } else { x86_ops::rmsnorm_avx2(x, w, out, eps) } };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe { neon::rmsnorm(x, w, out, eps) };
            return;
        }
    }
    scalar::rmsnorm(x, w, out, eps);
}

pub fn silu(ctx: &ComputeContext, x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        return unsafe { if x86_ops_avx512() { x86_ops::silu_mul(x, &[], true) } else { x86_ops::silu_mul_avx2(x, &[], true) } };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe { neon::silu(x) };
            return;
        }
    }
    scalar::silu(x);
}

/// In-place fused SwiGLU: `gate[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul(ctx: &ComputeContext, gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        return unsafe { if x86_ops_avx512() { x86_ops::silu_mul(gate, up, false) } else { x86_ops::silu_mul_avx2(gate, up, false) } };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe { neon::silu_mul(gate, up) };
            return;
        }
    }
    scalar::silu_mul(gate, up);
}

/// Numerically stable in-place softmax.
pub fn softmax(ctx: &ComputeContext, x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        return unsafe { if x86_ops_avx512() { x86_ops::softmax(x) } else { x86_ops::softmax_avx2(x) } };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe { neon::softmax(x) };
            return;
        }
    }
    scalar::softmax(x);
}

/// Rotate `n_heads` query or key heads in place using precomputed cos/sin.
pub fn rope(
    ctx: &ComputeContext,
    layout: RopeLayout,
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        unsafe {
            if x86_ops_avx512() {
                x86_ops::rope(layout, x, n_heads, head_dim, rope_dim, cos, sin);
            } else {
                x86_ops::rope_avx2(layout, x, n_heads, head_dim, rope_dim, cos, sin);
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe {
                match layout {
                    RopeLayout::Adjacent => {
                        neon::rope_adjacent(x, n_heads, head_dim, rope_dim, cos, sin)
                    }
                    RopeLayout::NeoX => neon::rope_neox(x, n_heads, head_dim, rope_dim, cos, sin),
                }
            }
            return;
        }
    }
    let half = rope_dim / 2;
    match layout {
        RopeLayout::Adjacent => {
            for h in 0..n_heads {
                let base = h * head_dim;
                for j in 0..half {
                    let a = x[base + 2 * j];
                    let b = x[base + 2 * j + 1];
                    let (c, s) = (cos[j], sin[j]);
                    x[base + 2 * j] = a * c - b * s;
                    x[base + 2 * j + 1] = a * s + b * c;
                }
            }
        }
        RopeLayout::NeoX => {
            for h in 0..n_heads {
                let base = h * head_dim;
                for j in 0..half {
                    let a = x[base + j];
                    let b = x[base + half + j];
                    let (c, s) = (cos[j], sin[j]);
                    x[base + j] = a * c - b * s;
                    x[base + half + j] = a * s + b * c;
                }
            }
        }
    }
}

/// `out[j] = sum_t weights[t] * v[t*dim + j]`.
/// Fused single-query attention head (scores, softmax, weighted sum).
pub fn attention_head(
    ctx: &ComputeContext,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let hd = q.len();
    debug_assert!(k.len() >= len * hd && v.len() >= len * hd && scores.len() >= len);
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        unsafe {
            if x86_ops_avx512() {
                x86_ops::attention_head(q, k, v, len, scale, scores, out);
            } else {
                x86_ops::attention_head_avx2(q, k, v, len, scale, scores, out);
            }
        }
        return;
    }
    for p in 0..len {
        scores[p] = dot_f32(ctx, q, &k[p * hd..(p + 1) * hd]) * scale;
    }
    softmax(ctx, &mut scores[..len]);
    weighted_sum(ctx, &scores[..len], &v[..len * hd], out, len, hd);
}

/// Flash-style online-softmax attention for one query head over `len` KV
/// positions. Keeps only a small fixed block of scores on the stack, rescales
/// the running output/sum by the block maximum, and never allocates a
/// full-length score buffer. Numerically stable for large logits; output is
/// exact zero when `len == 0`.
pub fn attention_head_online(
    ctx: &ComputeContext,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    scale: f32,
    out: &mut [f32],
) {
    const BLOCK: usize = 32;
    let hd = q.len();
    debug_assert!(k.len() >= len * hd && v.len() >= len * hd);
    debug_assert_eq!(out.len(), hd);
    if len == 0 {
        out.fill(0.0);
        return;
    }
    out.fill(0.0);
    let mut running_max = f32::NEG_INFINITY;
    let mut running_sum = 0.0f32;
    let mut block_scores = [0.0f32; BLOCK];
    let mut base = 0usize;
    while base < len {
        let n = BLOCK.min(len - base);
        let mut block_max = f32::NEG_INFINITY;
        for i in 0..n {
            let key = &k[(base + i) * hd..(base + i + 1) * hd];
            let score = dot_f32(ctx, q, key) * scale;
            block_scores[i] = score;
            if score > block_max {
                block_max = score;
            }
        }
        let new_max = running_max.max(block_max);
        if running_sum > 0.0 && new_max != running_max {
            let alpha = (running_max - new_max).exp();
            for o in out.iter_mut() {
                *o *= alpha;
            }
            running_sum *= alpha;
        }
        for i in 0..n {
            let w = (block_scores[i] - new_max).exp();
            running_sum += w;
            let value = &v[(base + i) * hd..(base + i + 1) * hd];
            for d in 0..hd {
                out[d] += w * value[d];
            }
        }
        running_max = new_max;
        base += BLOCK;
    }
    if running_sum > 0.0 {
        let inv = running_sum.recip();
        for o in out.iter_mut() {
            *o *= inv;
        }
    }
}

pub fn weighted_sum(
    ctx: &ComputeContext,
    weights: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_vec: usize,
    dim: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if x86_ops_available(ctx) {
        return unsafe { if x86_ops_avx512() { x86_ops::weighted_sum(weights, v, out, n_vec, dim) } else { x86_ops::weighted_sum_avx2(weights, v, out, n_vec, dim) } };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ctx.resolved().simd != Simd::Scalar {
            unsafe { neon::weighted_sum(weights, v, out, n_vec, dim) };
            return;
        }
    }
    debug_assert_eq!(out.len(), dim);
    for o in out.iter_mut() {
        *o = 0.0;
    }
    for t in 0..n_vec {
        let p = weights[t];
        for j in 0..dim {
            out[j] += p * v[t * dim + j];
        }
    }
}

// ---------------------------------------------------------------------------
// Matrix-vector / matrix-matrix products
// ---------------------------------------------------------------------------

/// A row-major weight matrix (`nrows` output rows, `ncols` input columns)
/// stored in GGML quantized layout. `data.len()` must equal
/// `nrows * row_bytes`.
#[derive(Clone, Copy)]
pub struct MatWeight<'a> {
    pub ty: TensorType,
    pub data: &'a [u8],
    pub nrows: usize,
    pub ncols: usize,
    pub bias: Option<&'a [f32]>,
    /// Optional cache-optimal packed copy of a Q4_K matrix (4-row interleaved
    /// blocks, see [`packed`]). When present and `batch == 1`, decode uses the
    /// packed kernels; prefill and F32-dequant reference mode keep using
    /// `data` (the original zero-copy GGUF rows).
    pub packed: Option<&'a [u8]>,
    /// Optional eight-row x86 VNNI packed layout (Q4_K/Q6_K only). Takes
    /// priority over `packed` for single-token decode and verification.
    pub x86_packed: Option<&'a [u8]>,
    /// Optional expanded int8 AMX prefill tiles (Q4_K/Q6_K, rows multiple 32).
    pub amx_packed: Option<&'a [u8]>,
}

impl<'a> MatWeight<'a> {
    pub fn new(ty: TensorType, data: &'a [u8], nrows: usize, ncols: usize) -> Result<Self, String> {
        let rb = ty
            .row_bytes(ncols)
            .ok_or_else(|| format!("unsupported shape {ncols} cols for {}", ty.name()))?;
        let need = rb
            .checked_mul(nrows)
            .ok_or_else(|| "matrix size overflow".to_string())?;
        if data.len() != need {
            return Err(format!(
                "matrix data length {} does not match {nrows}x{ncols} {} ({need} bytes)",
                data.len(),
                ty.name()
            ));
        }
        Ok(Self {
            ty,
            data,
            nrows,
            ncols,
            bias: None,
            packed: None,
            x86_packed: None,
            amx_packed: None,
        })
    }

    /// Attach AMX int8 prefill tiles for Q4_K/Q6_K.
    pub fn with_amx_packed(mut self, packed: Option<&'a [u8]>) -> Result<Self, String> {
        if let Some(p) = packed {
            #[cfg(target_arch = "x86_64")]
            {
                let block = match self.ty {
                    TensorType::Q4_K => core::mem::size_of::<x86_amx::Q4AmxBlock>(),
                    TensorType::Q6_K => core::mem::size_of::<x86_amx::Q6AmxBlock>(),
                    _ => return Err("AMX layout supports only Q4_K/Q6_K".into()),
                };
                if !self.nrows.is_multiple_of(32) || !self.ncols.is_multiple_of(QK_K) {
                    return Err("AMX layout requires rows % 32 == 0 and cols % 256 == 0".into());
                }
                let need = (self.nrows / 16) * (self.ncols / QK_K) * block;
                if p.len() != need {
                    return Err(format!("AMX packed data length {} != expected {need}", p.len()));
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = p;
                return Err("AMX layout is only available on x86_64".into());
            }
        }
        self.amx_packed = packed;
        Ok(self)
    }

    /// Attach an x86 eight-row interleaved Q4_K/Q6_K layout.
    pub fn with_x86_packed(mut self, packed: Option<&'a [u8]>) -> Result<Self, String> {
        if let Some(p) = packed {
            if !matches!(self.ty, TensorType::Q4_K | TensorType::Q6_K)
                || !self.nrows.is_multiple_of(8)
                || !self.ncols.is_multiple_of(QK_K)
            {
                return Err("x86 packed layout requires Q4_K/Q6_K with rows % 8 == 0".into());
            }
            #[cfg(target_arch = "x86_64")]
            {
                let need = x86_packed::packed_bytes_x86(self.ty, self.nrows, self.ncols)
                    .ok_or_else(|| "x86 packed layout requires Q4_K/Q6_K rows % 8 == 0".to_string())?;
                if p.len() != need {
                    return Err(format!(
                        "x86 packed {} data length {} != expected {need}",
                        self.ty.name(),
                        p.len()
                    ));
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = p;
                return Err("x86 packed layout is only available on x86_64".into());
            }
        }
        self.x86_packed = packed;
        Ok(self)
    }

    /// Attach a packed Q4_K representation created by [`pack_q4_k`].
    pub fn with_packed(mut self, packed: Option<&'a [u8]>) -> Result<Self, String> {
        if let Some(p) = packed {
            if !repack_supported(self.ty) {
                return Err(format!(
                    "no packed format for tensor type {}",
                    self.ty.name()
                ));
            }
            let need = packed_bytes_for(self.ty, self.nrows, self.ncols)?;
            if p.len() != need {
                return Err(format!(
                    "packed {} data length {} != expected {need} for {}x{}",
                    self.ty.name(),
                    p.len(),
                    self.nrows,
                    self.ncols
                ));
            }
            if !(p.as_ptr() as usize).is_multiple_of(2) {
                return Err("packed weight buffer is misaligned".into());
            }
            self.packed = Some(p);
        } else {
            self.packed = None;
        }
        Ok(self)
    }

    pub fn with_bias(mut self, bias: Option<&'a [f32]>) -> Result<Self, String> {
        if let Some(b) = bias {
            if b.len() != self.nrows {
                return Err(format!(
                    "bias length {} does not match {} rows",
                    b.len(),
                    self.nrows
                ));
            }
        }
        self.bias = bias;
        Ok(self)
    }
}

#[inline]
fn dequantize_tq1_0_dispatch(bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dequantize_tq1_0(cast_blocks(bytes)?, out) };
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scalar::dequantize_tq1_0(cast_blocks(bytes)?, out);
        Ok(())
    }
}

#[inline]
fn dequantize_tq2_0_dispatch(bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dequantize_tq2_0(cast_blocks(bytes)?, out) };
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scalar::dequantize_tq2_0(cast_blocks(bytes)?, out);
        Ok(())
    }
}

#[inline]
fn dequantize_q2_k_dispatch(bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dequantize_q2_k(cast_blocks(bytes)?, out) };
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scalar::dequantize_q2_k(cast_blocks(bytes)?, out);
        Ok(())
    }
}

#[inline]
fn dequantize_q3_k_dispatch(bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dequantize_q3_k(cast_blocks(bytes)?, out) };
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scalar::dequantize_q3_k(cast_blocks(bytes)?, out);
        Ok(())
    }
}

#[inline]
fn dequantize_iq4_xs_dispatch(bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dequantize_iq4_xs(cast_blocks(bytes)?, out) };
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scalar::dequantize_iq4_xs(cast_blocks(bytes)?, out);
        Ok(())
    }
}

#[inline]
unsafe fn dot_q8_0_family(
    resolved: Resolved,
    ty: TensorType,
    raw: &[u8],
    q8: &[BlockQ8_0],
) -> Result<f32, String> {
    #[cfg(target_arch = "aarch64")]
    {
        match resolved.simd {
            Simd::NeonDot | Simd::NeonI8mm => {
                return Ok(match ty {
                    TensorType::Q4_0 => {
                        if resolved.simd == Simd::NeonI8mm {
                            neon::dot_q4_0_q8_0_i8mm(cast_blocks(raw)?, q8)
                        } else {
                            neon::dot_q4_0_q8_0(cast_blocks(raw)?, q8)
                        }
                    }
                    TensorType::Q5_0 => {
                        if resolved.simd == Simd::NeonI8mm {
                            neon::dot_q5_0_q8_0_i8mm(cast_blocks(raw)?, q8)
                        } else {
                            neon::dot_q5_0_q8_0(cast_blocks(raw)?, q8)
                        }
                    }
                    TensorType::Q8_0 => neon::dot_q8_0_q8_0(cast_blocks(raw)?, q8),
                    // Q4_1/Q5_1 have dotprod kernels on ARM64 (affine min
                    // term via activation sums); baseline NEON/scalar use the
                    // scalar affine dot.
                    TensorType::Q4_1 => neon::dot_q4_1_q8_0(cast_blocks(raw)?, q8),
                    TensorType::Q5_1 => neon::dot_q5_1_q8_0(cast_blocks(raw)?, q8),
                    TensorType::IQ4_NL => neon::dot_iq4_nl_q8_0(cast_blocks(raw)?, q8),
                    _ => unreachable!(),
                });
            }
            Simd::Neon => {
                return Ok(match ty {
                    TensorType::Q4_0 => neon::dot_q4_0_q8_0_base(cast_blocks(raw)?, q8),
                    TensorType::Q5_0 => neon::dot_q5_0_q8_0_base(cast_blocks(raw)?, q8),
                    TensorType::Q8_0 => neon::dot_q8_0_q8_0_base(cast_blocks(raw)?, q8),
                    TensorType::Q4_1 => scalar::dot_q4_1_q8_0(cast_blocks(raw)?, q8),
                    TensorType::Q5_1 => scalar::dot_q5_1_q8_0(cast_blocks(raw)?, q8),
                    _ => unreachable!(),
                });
            }
            Simd::Scalar => {}
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if resolved.lowbit_simd && ty == TensorType::IQ4_NL {
            return Ok(x86_lowbit::dot_iq4_nl_q8_0(cast_blocks(raw)?, q8));
        }
    }
    Ok(match ty {
        TensorType::Q4_0 => scalar::dot_q4_0_q8_0(cast_blocks(raw)?, q8),
        TensorType::Q5_0 => scalar::dot_q5_0_q8_0(cast_blocks(raw)?, q8),
        TensorType::Q8_0 => scalar::dot_q8_0_q8_0(cast_blocks(raw)?, q8),
        TensorType::Q4_1 => scalar::dot_q4_1_q8_0(cast_blocks(raw)?, q8),
        TensorType::Q5_1 => scalar::dot_q5_1_q8_0(cast_blocks(raw)?, q8),
        TensorType::IQ4_NL => scalar::dot_iq4_nl_q8_0(cast_blocks(raw)?, q8),
        _ => unreachable!(),
    })
}

#[inline]
unsafe fn dot_k_family(
    resolved: Resolved,
    ty: TensorType,
    raw: &[u8],
    q8: &[BlockQ8_K],
) -> Result<f32, String> {
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm) {
            return Ok(match ty {
                TensorType::Q4_K => neon::dot_q4_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::Q5_K => neon::dot_q5_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::Q6_K => neon::dot_q6_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::Q2_K => neon::dot_q2_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::Q3_K => neon::dot_q3_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::IQ4_XS => neon::dot_iq4_xs_q8_k(cast_blocks(raw)?, q8),
                _ => unreachable!(),
            });
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if resolved.lowbit_simd {
            return Ok(match ty {
                TensorType::Q2_K => x86_lowbit::dot_q2_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::Q3_K => x86_lowbit::dot_q3_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::IQ4_XS => x86_lowbit::dot_iq4_xs_q8_k(cast_blocks(raw)?, q8),
                TensorType::Q4_K => scalar::dot_q4_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::Q5_K => scalar::dot_q5_k_q8_k(cast_blocks(raw)?, q8),
                TensorType::Q6_K => scalar::dot_q6_k_q8_k(cast_blocks(raw)?, q8),
                _ => unreachable!(),
            });
        }
    }
    // Baseline NEON without dotprod falls back to the scalar K-quant dot.
    Ok(match ty {
        TensorType::Q4_K => scalar::dot_q4_k_q8_k(cast_blocks(raw)?, q8),
        TensorType::Q5_K => scalar::dot_q5_k_q8_k(cast_blocks(raw)?, q8),
        TensorType::Q6_K => scalar::dot_q6_k_q8_k(cast_blocks(raw)?, q8),
        TensorType::Q2_K => scalar::dot_q2_k_q8_k(cast_blocks(raw)?, q8),
        TensorType::Q3_K => scalar::dot_q3_k_q8_k(cast_blocks(raw)?, q8),
        TensorType::IQ4_XS => scalar::dot_iq4_xs_q8_k(cast_blocks(raw)?, q8),
        _ => unreachable!(),
    })
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// Each task writes strictly disjoint output rows; the closure guarantees the
// pointers stay valid until the parallel_for barrier completes.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// Pick a thread count from estimated work units (32 weights x 1 token).
#[inline]
fn choose_threads(work_units: usize, max_threads: usize) -> usize {
    if max_threads <= 1 {
        return 1;
    }
    let want = if work_units < 1_500 {
        1
    } else if work_units < 5_500 {
        2
    } else if work_units < 30_000 {
        4
    } else {
        max_threads
    };
    want.min(max_threads).max(1)
}

const MAX_MULTI_WEIGHTS: usize = 8;
const F32_DEQUANT_MAX_COLS: usize = 16384;

#[inline]
unsafe fn gemv_legacy_dotprod(
    simd: Simd,
    ty: TensorType,
    raw: &[u8],
    nrows: usize,
    nb: usize,
    q8: &[BlockQ8_0],
    out: &mut [f32],
) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    {
        match ty {
            TensorType::Q4_0 => {
                let x: &[BlockQ4_0] = cast_blocks(raw)?;
                if x.len() != nrows * nb {
                    return Err("Q4_0 row chunk length mismatch".into());
                }
                if simd == Simd::NeonI8mm {
                    neon::gemv_q4_0_q8_0_i8mm(x, q8, nb, out);
                } else {
                    neon::gemv_q4_0_q8_0(x, q8, nb, out);
                }
            }
            TensorType::Q5_0 => {
                let x: &[BlockQ5_0] = cast_blocks(raw)?;
                if x.len() != nrows * nb {
                    return Err("Q5_0 row chunk length mismatch".into());
                }
                if simd == Simd::NeonI8mm {
                    neon::gemv_q5_0_q8_0_i8mm(x, q8, nb, out);
                } else {
                    neon::gemv_q5_0_q8_0(x, q8, nb, out);
                }
            }
            TensorType::Q8_0 => {
                let x: &[BlockQ8_0] = cast_blocks(raw)?;
                if x.len() != nrows * nb {
                    return Err("Q8_0 row chunk length mismatch".into());
                }
                neon::gemv_q8_0_q8_0(x, q8, nb, out);
            }
            _ => return Err("gemv_legacy_dotprod called with non-legacy type".into()),
        }
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (simd, ty, raw, nrows, nb, q8, out);
        Err("NEON dotprod unavailable".into())
    }
}

#[inline]
unsafe fn gemm_legacy_dotprod(
    ty: TensorType,
    raw: &[u8],
    nrows: usize,
    nb: usize,
    q8_all: &[BlockQ8_0],
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    {
        if q8_all.len() < batch * nb {
            return Err("gemm activation batch too small".into());
        }
        match ty {
            TensorType::Q4_0 => {
                let x: &[BlockQ4_0] = cast_blocks(raw)?;
                if x.len() != nrows * nb {
                    return Err("Q4_0 GEMM row chunk length mismatch".into());
                }
                neon::gemm_q4_0_q8_0(x, q8_all, nb, nrows, batch, out, out_stride);
            }
            TensorType::Q5_0 => {
                let x: &[BlockQ5_0] = cast_blocks(raw)?;
                if x.len() != nrows * nb {
                    return Err("Q5_0 GEMM row chunk length mismatch".into());
                }
                neon::gemm_q5_0_q8_0(x, q8_all, nb, nrows, batch, out, out_stride);
            }
            TensorType::Q8_0 => {
                let x: &[BlockQ8_0] = cast_blocks(raw)?;
                if x.len() != nrows * nb {
                    return Err("Q8_0 GEMM row chunk length mismatch".into());
                }
                neon::gemm_q8_0_q8_0(x, q8_all, nb, nrows, batch, out, out_stride);
            }
            _ => return Err("gemm_legacy_dotprod called with non-legacy type".into()),
        }
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (ty, raw, nrows, nb, q8_all, batch, out, out_stride);
        Err("NEON dotprod unavailable".into())
    }
}

#[inline]
unsafe fn gemm_k_dotprod(
    ty: TensorType,
    raw: &[u8],
    nrows: usize,
    nb: usize,
    q8_all: &[BlockQ8_K],
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) -> Result<(), String> {
    #[cfg(target_arch = "aarch64")]
    {
        if q8_all.len() < batch * nb {
            return Err("GEMM activation batch too small".into());
        }
        match ty {
            TensorType::Q4_K => {
                let x: &[BlockQ4_K] = cast_blocks(raw)?;
                if x.len() != nrows * nb {
                    return Err("Q4_K GEMM row chunk length mismatch".into());
                }
                neon_prefill::gemm_q4_k_q8_k_dotprod(x, q8_all, nb, nrows, batch, out, out_stride);
            }
            TensorType::Q6_K => {
                let x: &[BlockQ6_K] = cast_blocks(raw)?;
                if x.len() != nrows * nb {
                    return Err("Q6_K GEMM row chunk length mismatch".into());
                }
                neon_prefill::gemm_q6_k_q8_k_dotprod(x, q8_all, nb, nrows, batch, out, out_stride);
            }
            _ => return Err("gemm_k_dotprod called with non-K type".into()),
        }
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (ty, raw, nrows, nb, q8_all, batch, out, out_stride);
        Err("NEON dotprod unavailable".into())
    }
}

#[inline]
unsafe fn gemm_tq1_0_dispatch(
    resolved: Resolved,
    x: &[BlockTQ1_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm) {
            neon::gemm_tq1_0_q8_0_dotprod(x, y, nb_q8, nrows, batch, out, out_stride);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = resolved;
        if x86::avx512_vnni_available() {
            x86::gemm_tq1_0_q8_0_avx512(x, y, nb_q8, nrows, batch, out, out_stride);
            return;
        }
        if x86::avx2_available() {
            x86::gemm_tq1_0_q8_0_avx2(x, y, nb_q8, nrows, batch, out, out_stride);
            return;
        }
    }
    let _ = resolved;
    let nb_w = nb_q8 / 8;
    for t in 0..batch {
        let yt = &y[t * nb_q8..(t + 1) * nb_q8];
        for row in 0..nrows {
            let xrow = &x[row * nb_w..(row + 1) * nb_w];
            *out.add(t * out_stride + row) = scalar::dot_tq1_0_q8_0(xrow, yt);
        }
    }
}

#[inline]
unsafe fn gemm_tq2_0_dispatch(
    resolved: Resolved,
    x: &[BlockTQ2_0],
    y: &[BlockQ8_0],
    nb_q8: usize,
    nrows: usize,
    batch: usize,
    out: *mut f32,
    out_stride: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm) {
            neon::gemm_tq2_0_q8_0_dotprod(x, y, nb_q8, nrows, batch, out, out_stride);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = resolved;
        if x86::avx512_vnni_available() {
            x86::gemm_tq2_0_q8_0_avx512_vnni(x, y, nb_q8, nrows, batch, out, out_stride);
            return;
        }
        if x86::avx2_available() {
            x86::gemm_tq2_0_q8_0_avx2(x, y, nb_q8, nrows, batch, out, out_stride);
            return;
        }
    }
    let _ = resolved;
    let nb_w = nb_q8 / 8;
    for t in 0..batch {
        let yt = &y[t * nb_q8..(t + 1) * nb_q8];
        for row in 0..nrows {
            let xrow = &x[row * nb_w..(row + 1) * nb_w];
            *out.add(t * out_stride + row) = scalar::dot_tq2_0_q8_0(xrow, yt);
        }
    }
}

#[inline]
unsafe fn gemv_tq1_0_packed_dispatch(
    resolved: Resolved,
    blocks: &[PackedTQ1_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm) {
            neon::gemv_tq1_0_packed4_dotprod(blocks, nb_w, y, out);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = resolved;
        if x86::avx512_vnni_available() {
            x86::gemv_tq1_0_packed4_avx512(blocks, nb_w, y, out);
            return;
        }
        if x86::avx2_available() {
            x86::gemv_tq1_0_packed4_avx2(blocks, nb_w, y, out);
            return;
        }
    }
    let _ = resolved;
    packed::gemv_tq1_0_packed4_scalar(blocks, nb_w, y, out);
}

#[inline]
unsafe fn gemv_tq2_0_packed_dispatch(
    resolved: Resolved,
    blocks: &[PackedTQ2_0Block4],
    nb_w: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm) {
            neon::gemv_tq2_0_packed4_dotprod(blocks, nb_w, y, out);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = resolved;
        if x86::avx512_vnni_available() {
            x86::gemv_tq2_0_packed4_avx512_vnni(blocks, nb_w, y, out);
            return;
        }
        if x86::avx2_available() {
            x86::gemv_tq2_0_packed4_avx2(blocks, nb_w, y, out);
            return;
        }
    }
    let _ = resolved;
    packed::gemv_tq2_0_packed4_scalar(blocks, nb_w, y, out);
}

/// Dispatch the 4-row packed Q4_K GEMV to the best available SIMD kernel.
#[inline]
unsafe fn gemv_q4k_packed_dispatch(
    resolved: Resolved,
    blocks: &[PackedQ4KBlock4],
    nb: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm) {
            neon::gemv_q4k_packed4_dotprod(blocks, nb, y, out);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = resolved;
        if x86::avx512_vnni_available() {
            x86::gemv_q4k_packed4_avx512_vnni(blocks, nb, y, out);
            return;
        }
        if x86::avx2_available() {
            x86::gemv_q4k_packed4_avx2(blocks, nb, y, out);
            return;
        }
    }
    let _ = resolved;
    packed::gemv_q4k_packed4_scalar(blocks, nb, y, out);
}

#[inline]
unsafe fn gemv_q6k_packed_dispatch(
    resolved: Resolved,
    blocks: &[PackedQ6KBlock4],
    nb: usize,
    y: &[BlockQ8_K],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm) {
            neon::gemv_q6k_packed4_dotprod(blocks, nb, y, out);
            return;
        }
    }
    let _ = resolved;
    packed::gemv_q6k_packed4_scalar(blocks, nb, y, out);
}

#[inline]
unsafe fn gemv_q5_0_packed_dispatch(
    resolved: Resolved,
    blocks: &[PackedQ5_0Block4],
    nb: usize,
    y: &[BlockQ8_0],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm) {
            neon::gemv_q5_0_packed4_dotprod(blocks, nb, y, out);
            return;
        }
    }
    let _ = resolved;
    packed::gemv_q5_0_packed4_scalar(blocks, nb, y, out);
}

/// Fused matrix-matrix product over one or more weight matrices sharing the
/// same input activation batch.
///
/// * `xs` has shape `[batch, ncols]` (token-major).
/// * `ys[w]` has shape `[batch, weights[w].nrows]` (token-major) and receives
///   the output for weight `w`.
///
/// Weight rows are processed stationarily across all `batch` tokens: a row is
/// loaded once from memory and dotted against every token's quantized
/// activation. This is the core of both single-token decode (`batch == 1`)
/// and batched prompt prefill (`batch > 1`), without any heap allocation.
pub fn matmul_multi(
    ctx: &ComputeContext,
    weights: &[MatWeight<'_>],
    xs: &[f32],
    batch: usize,
    ys: &mut [&mut [f32]],
    scratch: &mut QuantScratch,
) -> Result<(), String> {
    matmul_multi_impl(ctx, weights, xs, batch, ys, scratch, true, false)
}

/// Batched verification variant: without repacking this is identical to
/// [`matmul_multi`] (raw batch kernels are bit-exact with single-token raw
/// kernels); when a packed copy exists, each token is evaluated with the
/// exact same packed GEMV kernel used by single-token decode so speculative
/// verification logits are bit-identical to sequential decoding.
pub fn matmul_multi_verify(
    ctx: &ComputeContext,
    weights: &[MatWeight<'_>],
    xs: &[f32],
    batch: usize,
    ys: &mut [&mut [f32]],
    scratch: &mut QuantScratch,
) -> Result<(), String> {
    if batch == 1 {
        matmul_multi_impl(ctx, weights, xs, batch, ys, scratch, true, false)
    } else {
        matmul_multi_impl(ctx, weights, xs, batch, ys, scratch, true, true)
    }
}

/// Serial variant of [`matmul_multi`] used inside an outer thread-pool job
/// (for example cross-expert MoE decode) to avoid nested pool barriers.
pub fn matmul_multi_serial(
    ctx: &ComputeContext,
    weights: &[MatWeight<'_>],
    xs: &[f32],
    batch: usize,
    ys: &mut [&mut [f32]],
    scratch: &mut QuantScratch,
) -> Result<(), String> {
    matmul_multi_impl(ctx, weights, xs, batch, ys, scratch, false, false)
}

#[inline(never)]
unsafe fn packed_gemv_chunk(
    resolved: Resolved,
    ty: TensorType,
    packed_bytes: &[u8],
    ncols: usize,
    r0: usize,
    count: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    q8_0_all: &[BlockQ8_0],
    q8_k_all: &[BlockQ8_K],
    tok: usize,
    nb0: usize,
    nbk: usize,
) -> Result<(), String> {
    let nb_col = match ty {
        TensorType::Q4_K | TensorType::Q6_K | TensorType::TQ1_0 | TensorType::TQ2_0 => ncols / QK_K,
        TensorType::Q5_0 => ncols / QK8_0,
        _ => return Ok(()),
    };
    let block_size = match ty {
        TensorType::Q4_K => core::mem::size_of::<PackedQ4KBlock4>(),
        TensorType::Q6_K => core::mem::size_of::<PackedQ6KBlock4>(),
        TensorType::Q5_0 => core::mem::size_of::<PackedQ5_0Block4>(),
        TensorType::TQ1_0 => core::mem::size_of::<PackedTQ1_0Block4>(),
        TensorType::TQ2_0 => core::mem::size_of::<PackedTQ2_0Block4>(),
        _ => return Ok(()),
    };
    let per_group = nb_col * block_size;
    let start_group = r0 / 4;
    let groups = count.div_ceil(4);
    let slice = packed_bytes
        .get(start_group * per_group..(start_group + groups) * per_group)
        .ok_or_else(|| "packed weight slice out of bounds".to_string())?;
    match ty {
        TensorType::Q4_K => {
            let blocks: &[PackedQ4KBlock4] =
                bytemuck::try_cast_slice(slice).map_err(|_| "packed Q4_K alignment".to_string())?;
            let y = q8_k_all.get_unchecked(tok * nbk..tok * nbk + nb_col);
            gemv_q4k_packed_dispatch(resolved, blocks, nb_col, y, out_slice);
        }
        TensorType::Q6_K => {
            let blocks: &[PackedQ6KBlock4] =
                bytemuck::try_cast_slice(slice).map_err(|_| "packed Q6_K alignment".to_string())?;
            let y = q8_k_all.get_unchecked(tok * nbk..tok * nbk + nb_col);
            gemv_q6k_packed_dispatch(resolved, blocks, nb_col, y, out_slice);
        }
        TensorType::Q5_0 => {
            let blocks: &[PackedQ5_0Block4] =
                bytemuck::try_cast_slice(slice).map_err(|_| "packed Q5_0 alignment".to_string())?;
            let y = q8_0_all.get_unchecked(tok * nb0..tok * nb0 + nb_col);
            gemv_q5_0_packed_dispatch(resolved, blocks, nb_col, y, out_slice);
        }
        TensorType::TQ1_0 => {
            let blocks: &[PackedTQ1_0Block4] = bytemuck::try_cast_slice(slice)
                .map_err(|_| "packed TQ1_0 alignment".to_string())?;
            let y = q8_0_all.get_unchecked(tok * nb0..tok * nb0 + nb_col * 8);
            gemv_tq1_0_packed_dispatch(resolved, blocks, nb_col, y, out_slice);
        }
        TensorType::TQ2_0 => {
            let blocks: &[PackedTQ2_0Block4] = bytemuck::try_cast_slice(slice)
                .map_err(|_| "packed TQ2_0 alignment".to_string())?;
            let y = q8_0_all.get_unchecked(tok * nb0..tok * nb0 + nb_col * 8);
            gemv_tq2_0_packed_dispatch(resolved, blocks, nb_col, y, out_slice);
        }
        _ => {}
    }
    if let Some(b) = bias {
        for (i, v) in out_slice.iter_mut().enumerate() {
            *v += *b.get_unchecked(r0 + i);
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn x86_raw_gemm(
    ty: TensorType,
    raw: &[u8],
    q8_0_all: &[BlockQ8_0],
    q8_k_all: &[BlockQ8_K],
    nb0: usize,
    nbk: usize,
    batch: usize,
    count: usize,
    out: *mut f32,
    out_stride: usize,
    exact_batch: bool,
    tiles: &[x86_tiles::Tile],
    tiles8: &[x86_tiles::Tile8],
    x86_rows: Option<&[u8]>,
) -> bool {
    let use512 = x86::avx512f_bw_available();
    let vnni = raw_k_vnni_available();
    match ty {
        TensorType::Q4_K => match cast_blocks::<BlockQ4_K>(raw) {
            Ok(blocks) => {
                let y = q8_k_all.get_unchecked(..batch * nbk);
                if vnni && (batch < 4 || exact_batch) {
                    for t in 0..batch {
                        let dst = core::slice::from_raw_parts_mut(out.add(t * out_stride), count);
                        x86_decode::gemv_q4(blocks, &y[t * nbk..(t + 1) * nbk], nbk, dst);
                    }
                } else if vnni {
                    if let Some(xp) = x86_rows {
                        let done = if tiles.is_empty() {
                            0
                        } else {
                            x86_tiles::q4(blocks, tiles, nbk, count, out, out_stride, xp)
                        };
                        for t in done..batch {
                            let dst =
                                core::slice::from_raw_parts_mut(out.add(t * out_stride), count);
                            if x86::bmi2_available() {
                                x86_packed::gemv_q4(
                                    xp,
                                    nbk,
                                    &y[t * nbk..(t + 1) * nbk],
                                    dst,
                                );
                            } else {
                                x86_packed::gemv_q4_avx2(
                                    xp,
                                    nbk,
                                    &y[t * nbk..(t + 1) * nbk],
                                    dst,
                                );
                            }
                        }
                    } else {
                        let done = x86_tiles::q4(blocks, tiles, nbk, count, out, out_stride, &[]);
                        if done < batch {
                            x86_prefill::gemm_q4(
                                blocks,
                                &y[done * nbk..],
                                nbk,
                                count,
                                batch - done,
                                out.add(done * out_stride),
                                out_stride,
                            );
                        }
                    }
                } else if x86::avx2_fma_available() {
                    let done = if tiles8.is_empty() {
                        0
                    } else {
                        x86_tiles::q4_avx2(blocks, tiles8, nbk, count, out, out_stride)
                    };
                    if let Some(xp) = x86_rows {
                        let mut t = done;
                        while t + 2 <= batch {
                            let (lo, hi) = y.split_at((t + 1) * nbk);
                            let dst0 =
                                core::slice::from_raw_parts_mut(out.add(t * out_stride), count);
                            let dst1 = core::slice::from_raw_parts_mut(
                                out.add((t + 1) * out_stride),
                                count,
                            );
                            x86_packed::gemv_q4_avx2_pair(
                                xp,
                                nbk,
                                &lo[t * nbk..],
                                &hi[..nbk],
                                dst0,
                                dst1,
                            );
                            t += 2;
                        }
                        while t < batch {
                            let dst = core::slice::from_raw_parts_mut(out.add(t * out_stride), count);
                            x86_packed::gemv_q4_avx2(xp, nbk, &y[t * nbk..(t + 1) * nbk], dst);
                            t += 1;
                        }
                    } else if done < batch {
                        x86::gemm_q4_k_q8_k_avx2(
                            blocks,
                            &y[done * nbk..],
                            nbk,
                            count,
                            batch - done,
                            out.add(done * out_stride),
                            out_stride,
                        );
                    }
                } else if use512 {
                    x86::gemm_q4_k_q8_k_avx512(blocks, y, nbk, count, batch, out, out_stride);
                } else {
                    x86::gemm_q4_k_q8_k_avx2(blocks, y, nbk, count, batch, out, out_stride);
                }
                true
            }
            Err(_) => false,
        },
        TensorType::Q6_K => match cast_blocks::<BlockQ6_K>(raw) {
            Ok(blocks) => {
                let y = q8_k_all.get_unchecked(..batch * nbk);
                if vnni && (batch < 4 || exact_batch) {
                    for t in 0..batch {
                        let dst = core::slice::from_raw_parts_mut(out.add(t * out_stride), count);
                        x86_decode::gemv_q6(blocks, &y[t * nbk..(t + 1) * nbk], nbk, dst);
                    }
                } else if vnni {
                    if tiles.is_empty() {
                        x86_prefill::gemm_q6(blocks, y, nbk, count, batch, out, out_stride);
                    } else {
                        let done = x86_tiles::q6(blocks, tiles, nbk, count, out, out_stride, &[]);
                        if done < batch {
                            x86_prefill::gemm_q6(
                                blocks,
                                &y[done * nbk..],
                                nbk,
                                count,
                                batch - done,
                                out.add(done * out_stride),
                                out_stride,
                            );
                        }
                    }
                } else if x86::avx2_fma_available() {
                    let done = if tiles8.is_empty() {
                        0
                    } else {
                        x86_tiles::q6_avx2(blocks, tiles8, nbk, count, out, out_stride)
                    };
                    if let Some(xp) = x86_rows {
                        for t in done..batch {
                            let dst = core::slice::from_raw_parts_mut(out.add(t * out_stride), count);
                            if x86_packed::q6_uses_compact_layout(nbk * QK_K) {
                                x86_packed::gemv_q6_avx2_compact(xp, nbk, &y[t * nbk..(t + 1) * nbk], dst);
                            } else {
                                x86_packed::gemv_q6_avx2(xp, nbk, &y[t * nbk..(t + 1) * nbk], dst);
                            }
                        }
                    } else if done < batch {
                        x86::gemm_q6_k_q8_k_avx2(
                            blocks,
                            &y[done * nbk..],
                            nbk,
                            count,
                            batch - done,
                            out.add(done * out_stride),
                            out_stride,
                        );
                    }
                } else if use512 {
                    x86::gemm_q6_k_q8_k_avx512(blocks, y, nbk, count, batch, out, out_stride);
                } else {
                    x86::gemm_q6_k_q8_k_avx2(blocks, y, nbk, count, batch, out, out_stride);
                }
                true
            }
            Err(_) => false,
        },
        TensorType::Q5_0 => match cast_blocks::<BlockQ5_0>(raw) {
            Ok(blocks) => {
                let y = q8_0_all.get_unchecked(..batch * nb0);
                if use512 {
                    x86::gemm_q5_0_q8_0_avx512(blocks, y, nb0, count, batch, out, out_stride);
                } else {
                    x86::gemm_q5_0_q8_0_avx2(blocks, y, nb0, count, batch, out, out_stride);
                }
                true
            }
            Err(_) => false,
        },
        TensorType::Q8_0 => match cast_blocks::<BlockQ8_0>(raw) {
            Ok(blocks) => {
                let y = q8_0_all.get_unchecked(..batch * nb0);
                if use512 {
                    x86::gemm_q8_0_q8_0_avx512(blocks, y, nb0, count, batch, out, out_stride);
                } else {
                    x86::gemm_q8_0_q8_0_avx2(blocks, y, nb0, count, batch, out, out_stride);
                }
                true
            }
            Err(_) => false,
        },
        _ => false,
    }
}

fn matmul_multi_impl(
    ctx: &ComputeContext,
    weights: &[MatWeight<'_>],
    xs: &[f32],
    batch: usize,
    ys: &mut [&mut [f32]],
    scratch: &mut QuantScratch,
    parallel: bool,
    packed_per_token_batch: bool,
) -> Result<(), String> {
    let nw = weights.len();
    if nw == 0 || nw > MAX_MULTI_WEIGHTS {
        return Err(format!(
            "matmul_multi supports 1..={MAX_MULTI_WEIGHTS} weights"
        ));
    }
    if ys.len() != nw {
        return Err("output slice count does not match weight count".into());
    }
    if batch == 0 {
        return Ok(());
    }
    let ncols = weights[0].ncols;
    if ncols == 0 {
        return Err("zero-width matrix".into());
    }
    if xs.len() != batch * ncols {
        return Err(format!(
            "activation batch length {} != batch {batch} * ncols {ncols}",
            xs.len()
        ));
    }

    let resolved = ctx.resolved();
    let mut need_q8_0 = false;
    let mut need_q8_k = false;
    let mut has_dequant_fallback = false;
    let mut row_bytes = [0usize; MAX_MULTI_WEIGHTS];
    for (w, mw) in weights.iter().enumerate() {
        if mw.ncols != ncols {
            return Err("all fused weights must share ncols".into());
        }
        let rb = mw
            .ty
            .row_bytes(ncols)
            .ok_or_else(|| format!("shape {ncols} not supported for {}", mw.ty.name()))?;
        row_bytes[w] = rb;
        if mw.data.len() != rb * mw.nrows {
            return Err(format!(
                "weight {w} data length {} != {rb}*{ }",
                mw.data.len(),
                mw.nrows
            ));
        }
        if let Some(p) = mw.packed {
            if !repack_supported(mw.ty) {
                return Err(format!(
                    "no packed format for weight {w} type {}",
                    mw.ty.name()
                ));
            }
            let need = packed_bytes_for(mw.ty, mw.nrows, ncols)?;
            if p.len() != need {
                return Err(format!(
                    "weight {w} packed length {} != expected {need}",
                    p.len()
                ));
            }
        }
        if ys[w].len() != batch * mw.nrows {
            return Err(format!(
                "output {w} length {} != batch {batch} * rows {}",
                ys[w].len(),
                mw.nrows
            ));
        }
        if let Some(b) = mw.bias {
            if b.len() != mw.nrows {
                return Err(format!("weight {w} bias length mismatch"));
            }
        }
        if !resolved.f32_dequant {
            match mw.ty {
                TensorType::Q4_0
                | TensorType::Q4_1
                | TensorType::Q5_0
                | TensorType::Q5_1
                | TensorType::Q8_0
                | TensorType::TQ1_0
                | TensorType::TQ2_0 => need_q8_0 = true,
                TensorType::Q4_K | TensorType::Q5_K | TensorType::Q6_K => need_q8_k = true,
                TensorType::IQ4_NL if has_native_lowbit_dot(resolved) => need_q8_0 = true,
                TensorType::Q2_K | TensorType::Q3_K | TensorType::IQ4_XS
                    if has_native_lowbit_dot(resolved) =>
                {
                    need_q8_k = true
                }
                TensorType::F32 | TensorType::F16 => {}
                other if is_dequant_fallback_type(other) => has_dequant_fallback = true,
                other => {
                    return Err(format!(
                        "matvec not implemented for tensor type {}",
                        other.name()
                    ))
                }
            }
        } else if !weights[w].ty.supports_dequant() {
            return Err(format!(
                "dequantization not implemented for {}",
                weights[w].ty.name()
            ));
        }
    }
    if resolved.f32_dequant && ncols > F32_DEQUANT_MAX_COLS {
        return Err(format!(
            "F32Dequant reference mode supports ncols <= {F32_DEQUANT_MAX_COLS}"
        ));
    }

    let nb0 = if need_q8_0 {
        if !ncols.is_multiple_of(QK8_0) {
            return Err(format!(
                "ncols {ncols} not a multiple of 32 for legacy quants"
            ));
        }
        ncols / QK8_0
    } else {
        0
    };
    let nbk = if need_q8_k {
        if !ncols.is_multiple_of(QK_K) {
            return Err(format!("ncols {ncols} not a multiple of 256 for K-quants"));
        }
        ncols / QK_K
    } else {
        0
    };
    if scratch.q8_0.len() < batch * nb0 {
        return Err("QuantScratch too small for q8_0 activations".into());
    }
    if scratch.q8_k.len() < batch * nbk {
        return Err("QuantScratch too small for q8_k activations".into());
    }

    // Dequant-fallback path for formats without a native integer dot kernel
    // (Q2_K/Q3_K/IQ4_XS/BF16/Q8_K): dequantize each row into the pre-allocated
    // `scratch.dequant_row` and dot in FP32. Correct and allocation-free, but
    // intentionally sequential/slower; standard weights in a mixed fused call
    // still use their native SIMD paths.
    if has_dequant_fallback && !resolved.f32_dequant {
        for w in 0..nw {
            let mw = weights[w];
            if !is_dequant_fallback_type(mw.ty) {
                let ys_w: &mut [&mut [f32]] = &mut ys[w..w + 1];
                matmul_multi(ctx, &weights[w..w + 1], xs, batch, ys_w, scratch)?;
                continue;
            }
            let rb = row_bytes[w];
            for row in 0..mw.nrows {
                let raw = &mw.data[row * rb..(row + 1) * rb];
                dequantize_row_into(mw.ty, raw, &mut scratch.dequant_row[..ncols])?;
                let bias = mw.bias.map(|b| b[row]).unwrap_or(0.0);
                for t in 0..batch {
                    let x = &xs[t * ncols..(t + 1) * ncols];
                    ys[w][t * mw.nrows + row] =
                        dot_f32(ctx, &scratch.dequant_row[..ncols], x) + bias;
                }
            }
        }
        return Ok(());
    }

    // Reference backend: dequantize each weight row into a single reusable
    // buffer and use FP32 dot products. Kept sequential and allocation-light;
    // this mode is for numerical verification, not throughput.
    if resolved.f32_dequant {
        let mut tmp = vec![0.0f32; ncols];
        for w in 0..nw {
            let mw = weights[w];
            let rb = row_bytes[w];
            for row in 0..mw.nrows {
                let raw = &mw.data[row * rb..(row + 1) * rb];
                dequantize_row_into(mw.ty, raw, &mut tmp)?;
                let bias = mw.bias.map(|b| b[row]).unwrap_or(0.0);
                for t in 0..batch {
                    let x = &xs[t * ncols..(t + 1) * ncols];
                    ys[w][t * mw.nrows + row] = dot_f32(ctx, &tmp, x) + bias;
                }
            }
        }
        return Ok(());
    }

    if need_q8_0 {
        for t in 0..batch {
            let x = &xs[t * ncols..(t + 1) * ncols];
            let dst = &mut scratch.q8_0[t * nb0..(t + 1) * nb0];
            quantize_row_q8_0(ctx, x, dst);
        }
    }
    if need_q8_k {
        for t in 0..batch {
            let x = &xs[t * ncols..(t + 1) * ncols];
            let dst = &mut scratch.q8_k[t * nbk..(t + 1) * nbk];
            quantize_row_q8_k(ctx, x, dst);
        }
    }

    #[cfg(target_arch = "x86_64")]
    let mut amx_kinds: u8 = 0;
    #[cfg(target_arch = "x86_64")]
    let mut amx_stage_slot = 0usize;
    #[cfg(target_arch = "x86_64")]
    if ctx.backend() != KernelBackend::Scalar
        && !resolved.f32_dequant
        && (2..=32).contains(&batch)
        && !packed_per_token_batch
        && nbk > 0
        && x86_amx::available()
    {
        for mw in weights.iter() {
            if mw.amx_packed.is_some() {
                match mw.ty {
                    TensorType::Q4_K => amx_kinds |= 1,
                    TensorType::Q6_K => amx_kinds |= 2,
                    _ => {}
                }
            }
        }
        if amx_kinds != 0 {
            let need = x86_amx::staged_a_bytes(batch, ncols);
            let have = scratch.amx_a.len() * core::mem::size_of::<x86_amx::AmxBytes>();
            if need > 0 && have >= 2 * need {
                let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut scratch.amx_a);
                let q8 = &scratch.q8_k[..batch * nbk];
                unsafe {
                    if amx_kinds & 1 != 0 {
                        x86_amx::stage_a(TensorType::Q4_K, q8, nbk, batch, &mut bytes[..need]);
                    }
                    if amx_kinds & 2 != 0 {
                        x86_amx::stage_a(TensorType::Q6_K, q8, nbk, batch, &mut bytes[need..2 * need]);
                    }
                }
                amx_stage_slot = need;
            } else {
                amx_kinds = 0;
            }
        }
    }

    // Estimate work in units of one 32-element block x one row x one token.
    // Small matrices are faster on 1-2 threads because wake-up/coordination
    // costs exceed the parallel gain; large matrices scale to all threads.
    let mut work_units = 0usize;
    for mw in weights.iter() {
        if resolved.f32_dequant || matches!(mw.ty, TensorType::F32 | TensorType::F16) {
            work_units = work_units
                .saturating_add(mw.nrows.saturating_mul(ncols).saturating_mul(batch) / 32);
        } else {
            let nb = match mw.ty {
                TensorType::Q4_0
                | TensorType::Q4_1
                | TensorType::Q5_0
                | TensorType::Q5_1
                | TensorType::Q8_0
                | TensorType::TQ1_0
                | TensorType::TQ2_0 => ncols / 32,
                TensorType::Q4_K | TensorType::Q5_K | TensorType::Q6_K => ncols / 256,
                _ => 1,
            };
            work_units =
                work_units.saturating_add(mw.nrows.saturating_mul(nb).saturating_mul(batch));
        }
    }
    let max_threads = ctx.threads();
    let threads = choose_threads(work_units, max_threads);
    // Larger chunks amortize per-task dispatch overhead; wide big.LITTLE
    // pools use smaller chunks so slow efficiency cores do not become tail
    // stragglers.
    let max_chunk = if batch > 1 {
        8
    } else if threads <= 2 {
        32
    } else {
        16
    };
    #[cfg(target_arch = "x86_64")]
    let x86_tile_prefill = batch > 1
        && !packed_per_token_batch
        && ctx.backend() != KernelBackend::Scalar
        && nbk > 0
        && ((batch >= 16
            && raw_k_vnni_available()
            && scratch.tiles.len() >= (batch / 16) * nbk)
            || (batch >= 8
                && !raw_k_vnni_available()
                && x86::avx2_fma_available()
                && scratch.tiles8.len() >= (batch / 8) * nbk));
    #[cfg(not(target_arch = "x86_64"))]
    let x86_tile_prefill = false;

    // Build the static task -> (weight, row range) map on the stack.
    let mut task_starts = [0usize; MAX_MULTI_WEIGHTS + 1];
    let mut chunks = [1usize; MAX_MULTI_WEIGHTS];
    let mut total_tasks = 0usize;
    for w in 0..nw {
        let rows = weights[w].nrows;
        #[cfg(target_arch = "x86_64")]
        let x86_packed = batch == 1 && weights[w].x86_packed.is_some();
        #[cfg(not(target_arch = "x86_64"))]
        let x86_packed = false;
        // Packed x86 decode streams a contiguous group-major buffer; longer
        // per-task runs amortize dispatch and give the hardware prefetcher a
        // long sequential stream instead of many short interleaved chunks.
        #[cfg(target_arch = "x86_64")]
        let amx_active = {
            let bit = match weights[w].ty {
                TensorType::Q4_K => 1,
                TensorType::Q6_K => 2,
                _ => 0,
            };
            (2..=32).contains(&batch) && weights[w].amx_packed.is_some() && (amx_kinds & bit) != 0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let amx_active = false;
        let target = if amx_active {
            threads * 2
        } else if x86_packed {
            threads
        } else {
            threads * 8
        };
        // Keep vocabulary projection streams long enough for the prefetcher.
        // Avoid increasing the tail latency of smaller layer projections.
        let limit = if amx_active {
            4096
        } else if x86_packed {
            2048
        } else if cfg!(all(target_arch = "aarch64", target_os = "android"))
            && batch == 1
            && rows >= 16384
            && weights[w].ty == TensorType::Q8_0
        {
            128
        } else {
            max_chunk
        };
        let mut chunk = (rows / target.max(1)).clamp(1, limit);
        if amx_active {
            chunk = chunk.max(32);
            chunk = chunk.div_ceil(32) * 32;
        } else if x86_packed {
            let max_tasks = rows.div_ceil(limit.max(8)).max(1);
            let tasks = max_tasks.div_ceil(threads.max(1)).saturating_mul(threads.max(1));
            chunk = rows.div_ceil(tasks).max(8);
            chunk = chunk.div_ceil(8) * 8;
        } else if x86_tile_prefill {
            let max_tasks = rows.div_ceil(4096).max(1);
            let tasks = max_tasks.div_ceil(threads.max(1)).saturating_mul(threads.max(1));
            chunk = rows.div_ceil(tasks).max(8);
            chunk = chunk.div_ceil(8) * 8;
        } else if weights[w].packed.is_some() || weights[w].x86_packed.is_some() {
            // Packed blocks group rows: keep task starts aligned so each task
            // maps directly to whole packed row groups.
            chunk = chunk.max(8);
            chunk = chunk.div_ceil(8) * 8;
        }
        chunks[w] = chunk;
        task_starts[w] = total_tasks;
        total_tasks += rows.div_ceil(chunk);
    }
    task_starts[nw] = total_tasks;

    let mut out_ptrs = [SendPtr(core::ptr::null_mut()); MAX_MULTI_WEIGHTS];
    for w in 0..nw {
        out_ptrs[w] = SendPtr(ys[w].as_mut_ptr());
    }
    let out_ptrs_ref = &out_ptrs;
    let weights_ref = &weights[..nw];
    let row_bytes_ref = &row_bytes;
    let q8_0_all: &[BlockQ8_0] = &scratch.q8_0;
    let q8_k_all: &[BlockQ8_K] = &scratch.q8_k;
    let n_tasks = total_tasks;

    // Keep an explicit Scalar backend truly scalar on x86_64 (the AVX2/AVX-512
    // fast paths below are an implementation detail of Auto/Neon backends).
    #[cfg(target_arch = "x86_64")]
    let allow_x86_raw = ctx.backend() != KernelBackend::Scalar;
    #[cfg(target_arch = "x86_64")]
    let tiles = if allow_x86_raw
        && !packed_per_token_batch
        && nbk > 0
        && batch >= 16
        && raw_k_vnni_available()
        && scratch.tiles.len() >= (batch / 16) * nbk
    {
        let dst = &mut scratch.tiles[..(batch / 16) * nbk];
        x86_tiles::pack(q8_k_all, nbk, dst);
        &*dst
    } else {
        &[]
    };
    #[cfg(target_arch = "x86_64")]
    let tiles8 = if allow_x86_raw
        && !packed_per_token_batch
        && nbk > 0
        && batch >= 8
        && !raw_k_vnni_available()
        && x86::avx2_fma_available()
        && scratch.tiles8.len() >= (batch / 8) * nbk
    {
        let dst = &mut scratch.tiles8[..(batch / 8) * nbk];
        x86_tiles::pack8(q8_k_all, nbk, batch, dst);
        &*dst
    } else {
        &[]
    };

    #[cfg(target_arch = "x86_64")]
    let amx_a_all: &[u8] = if amx_kinds != 0 {
        bytemuck::cast_slice(&scratch.amx_a)
    } else {
        &[]
    };
    let run_task = move |_wid: usize, task: usize| {
        // Locate the weight owning this task.
        let mut w = 0usize;
        while w + 1 < nw && task >= task_starts[w + 1] {
            w += 1;
        }
        let mw = unsafe { *weights_ref.get_unchecked(w) };
        let local = task - task_starts[w];
        let chunk = chunks[w];
        let r0 = local * chunk;
        let r1 = (r0 + chunk).min(mw.nrows);
        let ty = mw.ty;
        let rb = row_bytes_ref[w];
        let q8_0_tok = nb0;
        let q8_k_tok = nbk;
        let out_base = out_ptrs_ref[w].0;
        #[cfg(target_arch = "x86_64")]
        let x86_rows: Option<&[u8]> = mw.x86_packed.and_then(|xp| {
            let block_size = match ty {
                TensorType::Q4_K => core::mem::size_of::<x86_packed::Q4Block>(),
                TensorType::Q6_K => {
                    if x86_packed::q6_uses_compact_layout(ncols) {
                        core::mem::size_of::<x86_packed::Q6BlockAmd>()
                    } else {
                        core::mem::size_of::<x86_packed::Q6Block>()
                    }
                }
                _ => return None,
            };
            let count = r1 - r0;
            if !r0.is_multiple_of(8) || !count.is_multiple_of(8) {
                return None;
            }
            let start = (r0 / 8) * nbk * block_size;
            let end = start + (count / 8) * nbk * block_size;
            xp.get(start..end)
        });

        #[cfg(target_arch = "x86_64")]
        if let Some(ap) = mw.amx_packed {
            let count = r1 - r0;
            let kind_bit = match ty {
                TensorType::Q4_K => 1u8,
                TensorType::Q6_K => 2u8,
                _ => 0u8,
            };
            if (2..=32).contains(&batch)
                && kind_bit != 0
                && (amx_kinds & kind_bit) != 0
                && amx_stage_slot > 0
                && !packed_per_token_batch
                && allow_x86_raw
                && !resolved.f32_dequant
                && r0.is_multiple_of(32)
                && count.is_multiple_of(32)
            {
                let (block, a_slice) = match ty {
                    TensorType::Q4_K => (
                        core::mem::size_of::<x86_amx::Q4AmxBlock>(),
                        &amx_a_all[..amx_stage_slot],
                    ),
                    TensorType::Q6_K => (
                        core::mem::size_of::<x86_amx::Q6AmxBlock>(),
                        &amx_a_all[amx_stage_slot..2 * amx_stage_slot],
                    ),
                    _ => (0, &[][..]),
                };
                if block > 0 {
                    let start = (r0 / 16) * nbk * block;
                    let end = start + (count / 16) * nbk * block;
                    if let Some(slice) = ap.get(start..end) {
                        unsafe {
                            match ty {
                                TensorType::Q4_K => x86_amx::gemm_q4(
                                    slice, a_slice, q8_k_all, nbk, batch, count,
                                    out_base.add(r0), mw.nrows,
                                ),
                                TensorType::Q6_K => x86_amx::gemm_q6(
                                    slice, a_slice, q8_k_all, nbk, batch, count,
                                    out_base.add(r0), mw.nrows,
                                ),
                                _ => {}
                            }
                        }
                        if let Some(b) = mw.bias {
                            for t in 0..batch {
                                for i in 0..count {
                                    unsafe {
                                        *out_base.add(t * mw.nrows + r0 + i) += *b.get_unchecked(r0 + i);
                                    }
                                }
                            }
                        }
                        return;
                    }
                }
            }
        }

        // Fast path: decode with a cache-optimal 4-row interleaved packed copy
        // when the model was loaded with repacking enabled. Verification batches
        // loop tokens through the same packed GEMV kernel to stay bit-identical
        // to single-token decode.
        if !resolved.f32_dequant && (batch == 1 || packed_per_token_batch) {
            #[cfg(target_arch = "x86_64")]
            if let Some(xp) = mw.x86_packed {
                let count = r1 - r0;
                let block_size = match ty {
                    TensorType::Q4_K => core::mem::size_of::<x86_packed::Q4Block>(),
                    TensorType::Q6_K => {
                    if x86_packed::q6_uses_compact_layout(ncols) {
                        core::mem::size_of::<x86_packed::Q6BlockAmd>()
                    } else {
                        core::mem::size_of::<x86_packed::Q6Block>()
                    }
                }
                    _ => 0,
                };
                if block_size > 0 && r0.is_multiple_of(8) && count.is_multiple_of(8) {
                    let groups = count / 8;
                    let start = (r0 / 8) * nbk * block_size;
                    let end = start + groups * nbk * block_size;
                    if let Some(slice) = xp.get(start..end) {
                        for t in 0..batch {
                            let dst = unsafe {
                                core::slice::from_raw_parts_mut(
                                    out_base.add(t * mw.nrows + r0),
                                    count,
                                )
                            };
                            let y = unsafe {
                                q8_k_all.get_unchecked(t * q8_k_tok..(t + 1) * q8_k_tok)
                            };
                            let handled = unsafe {
                                match ty {
                                    TensorType::Q4_K
                                        if raw_k_vnni_available() && x86::bmi2_available() =>
                                    {
                                        x86_packed::gemv_q4(slice, nbk, y, dst);
                                        true
                                    }
                                    TensorType::Q4_K
                                        if x86::avx2_fma_available() && x86::bmi2_available() =>
                                    {
                                        x86_packed::gemv_q4_avx2(slice, nbk, y, dst);
                                        true
                                    }
                                    TensorType::Q6_K if raw_k_vnni_available() => {
                                        if x86_packed::q6_uses_compact_layout(nbk * QK_K) {
                                            x86_packed::gemv_q6_vnni256_compact(slice, nbk, y, dst);
                                        } else {
                                            x86_packed::gemv_q6(slice, nbk, y, dst);
                                        }
                                        true
                                    }
                                    TensorType::Q6_K if x86::avx2_fma_available() => {
                                        if x86_packed::q6_uses_compact_layout(nbk * QK_K) {
                                            x86_packed::gemv_q6_avx2_compact(slice, nbk, y, dst);
                                        } else {
                                            x86_packed::gemv_q6_avx2(slice, nbk, y, dst);
                                        }
                                        true
                                    }
                                    _ => false,
                                }
                            };
                            if !handled {
                                for v in dst.iter_mut() {
                                    *v = f32::NAN;
                                }
                            }
                            if let Some(b) = mw.bias {
                                for (i, v) in dst.iter_mut().enumerate() {
                                    *v += unsafe { *b.get_unchecked(r0 + i) };
                                }
                            }
                        }
                        return;
                    }
                }
            }
            if let Some(packed_bytes) = mw.packed {
                let count = r1 - r0;
                let valid_type = matches!(
                    ty,
                    TensorType::Q4_K
                        | TensorType::Q6_K
                        | TensorType::Q5_0
                        | TensorType::TQ1_0
                        | TensorType::TQ2_0
                );
                // x86_64 has native zero-copy AVX2/AVX-512 kernels for
                // Q6_K/Q5_0; the packed fallback for those two formats is
                // scalar-only there, so bypass it in favor of the raw path.
                #[cfg(target_arch = "x86_64")]
                let valid_type = valid_type
                    && allow_x86_raw
                    && !matches!(ty, TensorType::Q6_K | TensorType::Q5_0);
                if valid_type {
                    if batch == 1 {
                        let out_slice =
                            unsafe { core::slice::from_raw_parts_mut(out_base.add(r0), count) };
                        let res = unsafe {
                            packed_gemv_chunk(
                                resolved,
                                ty,
                                packed_bytes,
                                ncols,
                                r0,
                                count,
                                out_slice,
                                mw.bias,
                                q8_0_all,
                                q8_k_all,
                                0,
                                nb0,
                                nbk,
                            )
                        };
                        if res.is_err() {
                            for v in out_slice.iter_mut() {
                                *v = f32::NAN;
                            }
                        }
                    } else {
                        for t in 0..batch {
                            let out_slice = unsafe {
                                core::slice::from_raw_parts_mut(
                                    out_base.add(t * mw.nrows + r0),
                                    count,
                                )
                            };
                            let res = unsafe {
                                packed_gemv_chunk(
                                    resolved,
                                    ty,
                                    packed_bytes,
                                    ncols,
                                    r0,
                                    count,
                                    out_slice,
                                    mw.bias,
                                    q8_0_all,
                                    q8_k_all,
                                    t,
                                    nb0,
                                    nbk,
                                )
                            };
                            if res.is_err() {
                                for v in out_slice.iter_mut() {
                                    *v = f32::NAN;
                                }
                            }
                        }
                    }
                    return;
                }
            }
        }

        // Fast path: raw unpacked x86_64 AVX2+FMA (or AVX-512F/BW without
        // VNNI) GEMV / 4-token GEMM for Q4_K/Q6_K/Q5_0/Q8_0 directly over
        // mmap slices (zero-copy MoE). Kept out-of-line so the task closure
        // does not carry the whole x86 dispatch table.
        #[cfg(target_arch = "x86_64")]
        if allow_x86_raw
            && !resolved.f32_dequant
            && x86::avx2_fma_available()
            && matches!(
                ty,
                TensorType::Q4_K | TensorType::Q6_K | TensorType::Q5_0 | TensorType::Q8_0
            )
        {
            let count = r1 - r0;
            let raw = unsafe { mw.data.get_unchecked(r0 * rb..r1 * rb) };
            let ok = unsafe {
                x86_raw_gemm(
                    ty,
                    raw,
                    q8_0_all,
                    q8_k_all,
                    nb0,
                    nbk,
                    batch,
                    count,
                    out_base.add(r0),
                    mw.nrows,
                    packed_per_token_batch,
                    tiles,
                    tiles8,
                    x86_rows,
                )
            };
            for t in 0..batch {
                let slice = unsafe {
                    core::slice::from_raw_parts_mut(out_base.add(t * mw.nrows + r0), count)
                };
                if !ok {
                    for v in slice.iter_mut() {
                        *v = f32::NAN;
                    }
                } else if let Some(b) = mw.bias {
                    for (i, v) in slice.iter_mut().enumerate() {
                        *v += unsafe { *b.get_unchecked(r0 + i) };
                    }
                }
            }
            return;
        }

        // Fast path: native ternary 1.58-bit TQ1_0 / TQ2_0 multiplication-free
        // SIMD GEMV (batch == 1) / 4-token-tiled GEMM (batch > 1).
        if !resolved.f32_dequant && matches!(ty, TensorType::TQ1_0 | TensorType::TQ2_0) {
            let count = r1 - r0;
            let raw = unsafe { mw.data.get_unchecked(r0 * rb..r1 * rb) };
            let nb_q8 = ncols / QK8_0;
            let ok = unsafe {
                match ty {
                    TensorType::TQ1_0 => match cast_blocks::<BlockTQ1_0>(raw) {
                        Ok(blocks) => {
                            let y = q8_0_all.get_unchecked(..batch * nb_q8);
                            gemm_tq1_0_dispatch(
                                resolved,
                                blocks,
                                y,
                                nb_q8,
                                count,
                                batch,
                                out_base.add(r0),
                                mw.nrows,
                            );
                            true
                        }
                        Err(_) => false,
                    },
                    TensorType::TQ2_0 => match cast_blocks::<BlockTQ2_0>(raw) {
                        Ok(blocks) => {
                            let y = q8_0_all.get_unchecked(..batch * nb_q8);
                            gemm_tq2_0_dispatch(
                                resolved,
                                blocks,
                                y,
                                nb_q8,
                                count,
                                batch,
                                out_base.add(r0),
                                mw.nrows,
                            );
                            true
                        }
                        Err(_) => false,
                    },
                    _ => false,
                }
            };
            for t in 0..batch {
                let slice = unsafe {
                    core::slice::from_raw_parts_mut(out_base.add(t * mw.nrows + r0), count)
                };
                if !ok {
                    for v in slice.iter_mut() {
                        *v = f32::NAN;
                    }
                } else if let Some(b) = mw.bias {
                    for (i, v) in slice.iter_mut().enumerate() {
                        *v += unsafe { *b.get_unchecked(r0 + i) };
                    }
                }
            }
            return;
        }

        // Fast path: raw Q4_K/Q6_K on dotprod use weight-stationary 4-token
        // GEMM tiles so each decoded weight block is reused across four tokens.
        if !resolved.f32_dequant
            && matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm)
            && batch >= 4
            && matches!(ty, TensorType::Q4_K | TensorType::Q6_K)
        {
            let count = r1 - r0;
            let raw = unsafe { mw.data.get_unchecked(r0 * rb..r1 * rb) };
            let q8_batch = unsafe { q8_k_all.get_unchecked(..batch * q8_k_tok) };
            let res = unsafe {
                gemm_k_dotprod(
                    ty,
                    raw,
                    count,
                    q8_k_tok,
                    q8_batch,
                    batch,
                    out_base.add(r0),
                    mw.nrows,
                )
            };
            if res.is_err() {
                for t in 0..batch {
                    for row in r0..r1 {
                        unsafe { *out_base.add(t * mw.nrows + row) = f32::NAN };
                    }
                }
            }
            if let Some(b) = mw.bias {
                for t in 0..batch {
                    for row in r0..r1 {
                        unsafe {
                            *out_base.add(t * mw.nrows + row) += *b.get_unchecked(row);
                        }
                    }
                }
            }
            return;
        }

        // Fast path: legacy quants on the dotprod backend use multi-row GEMV
        // kernels (4 output rows share each activation load).
        let fast_legacy = matches!(ty, TensorType::Q4_0 | TensorType::Q5_0 | TensorType::Q8_0);
        if !resolved.f32_dequant
            && matches!(resolved.simd, Simd::NeonDot | Simd::NeonI8mm)
            && fast_legacy
        {
            let count = r1 - r0;
            let raw = unsafe { mw.data.get_unchecked(r0 * rb..r1 * rb) };
            if batch >= 4 {
                // Batched prefill: 2-row x 4-token GEMM tiles reuse each
                // unpacked weight block across four tokens.
                let q8_batch = unsafe { q8_0_all.get_unchecked(..batch * q8_0_tok) };
                let res = unsafe {
                    gemm_legacy_dotprod(
                        ty,
                        raw,
                        count,
                        q8_0_tok,
                        q8_batch,
                        batch,
                        out_base.add(r0),
                        mw.nrows,
                    )
                };
                if res.is_err() {
                    for t in 0..batch {
                        for row in r0..r1 {
                            unsafe { *out_base.add(t * mw.nrows + row) = f32::NAN };
                        }
                    }
                }
                if let Some(b) = mw.bias {
                    for t in 0..batch {
                        for row in r0..r1 {
                            unsafe {
                                *out_base.add(t * mw.nrows + row) += *b.get_unchecked(row);
                            }
                        }
                    }
                }
            } else {
                for t in 0..batch {
                    let out_slice = unsafe {
                        core::slice::from_raw_parts_mut(out_base.add(t * mw.nrows + r0), count)
                    };
                    let q8 = unsafe { q8_0_all.get_unchecked(t * q8_0_tok..(t + 1) * q8_0_tok) };
                    let res = unsafe {
                        gemv_legacy_dotprod(resolved.simd, ty, raw, count, q8_0_tok, q8, out_slice)
                    };
                    if res.is_err() {
                        for v in out_slice.iter_mut() {
                            *v = f32::NAN;
                        }
                    }
                    if let Some(b) = mw.bias {
                        for (i, v) in out_slice.iter_mut().enumerate() {
                            *v += unsafe { *b.get_unchecked(r0 + i) };
                        }
                    }
                }
            }
        } else {
            for row in r0..r1 {
                let raw = unsafe { mw.data.get_unchecked(row * rb..(row + 1) * rb) };
                let bias = mw.bias.map(|b| unsafe { *b.get_unchecked(row) });
                for t in 0..batch {
                    let x = unsafe { xs.get_unchecked(t * ncols..(t + 1) * ncols) };
                    let val = match ty {
                        TensorType::F32 => {
                            let row_f = cast_blocks::<f32>(raw).unwrap();
                            dot_f32(ctx, row_f, x)
                        }
                        TensorType::F16 => {
                            let row_h = cast_blocks::<u16>(raw).unwrap();
                            dot_f16_f32(ctx, row_h, x)
                        }
                        TensorType::Q4_0
                        | TensorType::Q5_0
                        | TensorType::Q8_0
                        | TensorType::Q4_1
                        | TensorType::Q5_1
                        | TensorType::IQ4_NL => {
                            let q8 =
                                unsafe { q8_0_all.get_unchecked(t * q8_0_tok..(t + 1) * q8_0_tok) };
                            unsafe { dot_q8_0_family(resolved, ty, raw, q8).unwrap_or(f32::NAN) }
                        }
                        TensorType::Q4_K
                        | TensorType::Q5_K
                        | TensorType::Q6_K
                        | TensorType::Q2_K
                        | TensorType::Q3_K
                        | TensorType::IQ4_XS => {
                            let q8 =
                                unsafe { q8_k_all.get_unchecked(t * q8_k_tok..(t + 1) * q8_k_tok) };
                            unsafe { dot_k_family(resolved, ty, raw, q8).unwrap_or(f32::NAN) }
                        }
                        _ => f32::NAN,
                    };
                    let val = val + bias.unwrap_or(0.0);
                    unsafe {
                        *out_base.add(t * mw.nrows + row) = val;
                    }
                }
            }
        }
    };
    if parallel {
        ctx.par_for_limited(n_tasks, threads, run_task);
    } else {
        for task in 0..n_tasks {
            run_task(0, task);
        }
    }

    Ok(())
}

/// Single matrix-vector product (zero heap allocation, reuses scratch).
pub fn matvec(
    ctx: &ComputeContext,
    weight: &MatWeight<'_>,
    x: &[f32],
    y: &mut [f32],
    scratch: &mut QuantScratch,
) -> Result<(), String> {
    if x.len() != weight.ncols {
        return Err(format!(
            "input length {} != ncols {}",
            x.len(),
            weight.ncols
        ));
    }
    if y.len() != weight.nrows {
        return Err(format!(
            "output length {} != nrows {}",
            y.len(),
            weight.nrows
        ));
    }
    let mut ys = [y];
    matmul_multi(ctx, &[*weight], x, 1, &mut ys, scratch)
}

/// Three-matrix fused QKV projection.
pub fn matvec3(
    ctx: &ComputeContext,
    w0: &MatWeight<'_>,
    w1: &MatWeight<'_>,
    w2: &MatWeight<'_>,
    x: &[f32],
    y0: &mut [f32],
    y1: &mut [f32],
    y2: &mut [f32],
    scratch: &mut QuantScratch,
) -> Result<(), String> {
    let mut ys = [y0, y1, y2];
    matmul_multi(ctx, &[*w0, *w1, *w2], x, 1, &mut ys, scratch)
}

/// Two-matrix fused projection (e.g. SwiGLU gate + up).
pub fn matvec2(
    ctx: &ComputeContext,
    w0: &MatWeight<'_>,
    w1: &MatWeight<'_>,
    x: &[f32],
    y0: &mut [f32],
    y1: &mut [f32],
    scratch: &mut QuantScratch,
) -> Result<(), String> {
    let mut ys = [y0, y1];
    matmul_multi(ctx, &[*w0, *w1], x, 1, &mut ys, scratch)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn rand_f32(state: &mut u64, scale: f32) -> f32 {
        let u = (lcg(state) as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn make_q8_0(x: &[f32]) -> Vec<BlockQ8_0> {
        let mut out = vec![BlockQ8_0::default(); x.len() / QK8_0];
        scalar::quantize_row_q8_0(x, &mut out);
        out
    }

    fn make_q8_k(x: &[f32]) -> Vec<BlockQ8_K> {
        let mut out = vec![BlockQ8_K::default(); x.len() / QK_K];
        scalar::quantize_row_q8_k(x, &mut out);
        out
    }

    fn build_row(ty: TensorType, cols: usize, rng: &mut u64) -> (Vec<u8>, Vec<f32>) {
        let mut w = vec![0.0f32; cols];
        for v in w.iter_mut() {
            *v = rand_f32(rng, 1.0);
        }
        let bytes = match ty {
            TensorType::Q4_0 => {
                let d = 0.05f32;
                let blocks: Vec<BlockQ4_0> = w
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(|c| {
                        let mut b = BlockQ4_0::default();
                        b.d = f32_to_f16(d);
                        for j in 0..16 {
                            let q0 = ((c[j] / d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            let q1 = ((c[j + 16] / d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            b.qs[j] = (q0 & 0xf) | ((q1 & 0xf) << 4);
                        }
                        b
                    })
                    .collect();
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::Q4_1 => {
                let blocks: Vec<BlockQ4_1> = w
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(|_| {
                        let mut b = BlockQ4_1::default();
                        b.d = f32_to_f16(0.02);
                        b.m = f32_to_f16(-0.05);
                        for j in 0..16 {
                            let q0 = (lcg(rng) & 0x0f) as u8;
                            let q1 = (lcg(rng) & 0x0f) as u8;
                            b.qs[j] = q0 | (q1 << 4);
                        }
                        b
                    })
                    .collect();
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::Q5_0 => {
                let d = 0.05f32;
                let blocks: Vec<BlockQ5_0> = w
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(|c| {
                        let mut b = BlockQ5_0::default();
                        b.d = f32_to_f16(d);
                        let mut qh = 0u32;
                        for j in 0..16 {
                            let q0 = ((c[j] / d).round().clamp(-16.0, 15.0) as i32 + 16) as u8;
                            let q1 = ((c[j + 16] / d).round().clamp(-16.0, 15.0) as i32 + 16) as u8;
                            b.qs[j] = (q0 & 0xf) | ((q1 & 0xf) << 4);
                            if q0 & 0x10 != 0 {
                                qh |= 1 << j;
                            }
                            if q1 & 0x10 != 0 {
                                qh |= 1 << (j + 16);
                            }
                        }
                        b.qh = qh.to_le_bytes();
                        b
                    })
                    .collect();
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::Q5_1 => {
                let blocks: Vec<BlockQ5_1> = w
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(|_| {
                        let mut b = BlockQ5_1::default();
                        b.d = f32_to_f16(0.02);
                        b.m = f32_to_f16(-0.05);
                        for j in 0..16 {
                            let q0 = (lcg(rng) & 0x0f) as u8;
                            let q1 = (lcg(rng) & 0x0f) as u8;
                            b.qs[j] = q0 | (q1 << 4);
                        }
                        for v in b.qh.iter_mut() {
                            *v = (lcg(rng) & 0xff) as u8;
                        }
                        b
                    })
                    .collect();
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::Q8_0 => {
                let mut blocks = vec![BlockQ8_0::default(); cols / 32];
                let x: Vec<f32> = w.iter().map(|v| v * 3.0).collect();
                scalar::quantize_row_q8_0(&x, &mut blocks);
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::Q4_K => {
                // Build every super-block from 8 sub-block scales/mins.
                let mut blocks = Vec::new();
                for c in w.as_chunks::<256>().0 {
                    let mut b = BlockQ4_K::default();
                    b.d = f32_to_f16(0.02);
                    b.dmin = f32_to_f16(0.01);
                    let mut scales = [0u8; 12];
                    let mut sf = [0u8; 8];
                    let mut mf = [0u8; 8];
                    for s in 0..8 {
                        sf[s] = (1 + lcg(rng) % 63) as u8;
                        mf[s] = (lcg(rng) % 32) as u8;
                    }
                    for s in 0..4 {
                        scales[s] = (sf[s] & 63) | ((sf[s + 4] >> 4) << 6);
                        scales[s + 4] = (mf[s] & 63) | ((mf[s + 4] >> 4) << 6);
                        scales[8 + s] = (sf[s + 4] & 0xf) | ((mf[s + 4] & 0xf) << 4);
                    }
                    b.scales = scales;
                    for chunk in 0..4 {
                        for l in 0..32 {
                            let q = (lcg(rng) & 0xf) as u8;
                            b.qs[chunk * 32 + l] = q;
                        }
                    }
                    let _ = c;
                    blocks.push(b);
                }
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::Q5_K => {
                let mut blocks = Vec::new();
                for _ in w.as_chunks::<256>().0 {
                    let mut b = BlockQ5_K::default();
                    b.d = f32_to_f16(0.02);
                    b.dmin = f32_to_f16(0.01);
                    for s in 0..4 {
                        b.scales[s] = (lcg(rng) % 64) as u8;
                        b.scales[s + 4] = (lcg(rng) % 64) as u8;
                    }
                    for s in 0..4 {
                        b.scales[8 + s] = (lcg(rng) & 0xff) as u8;
                    }
                    for v in b.qh.iter_mut() {
                        *v = (lcg(rng) & 0xff) as u8;
                    }
                    for v in b.qs.iter_mut() {
                        *v = (lcg(rng) & 0xff) as u8;
                    }
                    blocks.push(b);
                }
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::Q6_K => {
                let mut blocks = Vec::new();
                for _ in w.as_chunks::<256>().0 {
                    let mut b = BlockQ6_K::default();
                    b.d = f32_to_f16(0.01);
                    for v in b.ql.iter_mut() {
                        *v = (lcg(rng) & 0xff) as u8;
                    }
                    for v in b.qh.iter_mut() {
                        *v = (lcg(rng) & 0xff) as u8;
                    }
                    for v in b.scales.iter_mut() {
                        *v = ((lcg(rng) % 64) as i8) - 32;
                    }
                    blocks.push(b);
                }
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::TQ1_0 => {
                let mut blocks = Vec::new();
                for _ in w.as_chunks::<256>().0 {
                    let mut b = BlockTQ1_0::default();
                    b.d = f32_to_f16(0.01);
                    for v in b.qs.iter_mut() {
                        *v = (lcg(rng) & 0xff) as u8;
                    }
                    for v in b.qh.iter_mut() {
                        *v = (lcg(rng) & 0xff) as u8;
                    }
                    blocks.push(b);
                }
                bytemuck::cast_slice(&blocks).to_vec()
            }
            TensorType::TQ2_0 => {
                let mut blocks = Vec::new();
                for _ in w.as_chunks::<256>().0 {
                    let mut b = BlockTQ2_0::default();
                    b.d = f32_to_f16(0.01);
                    // Valid ternary 2-bit codes 0,1,2 (code 3 is never emitted).
                    for v in b.qs.iter_mut() {
                        let mut byte = 0u8;
                        for l in 0..4 {
                            let code = (lcg(rng) % 3) as u8;
                            byte |= code << (2 * l);
                        }
                        *v = byte;
                    }
                    blocks.push(b);
                }
                bytemuck::cast_slice(&blocks).to_vec()
            }
            _ => unreachable!(),
        };
        // Materialize the true dequantized values for reference comparison.
        let mut deq = vec![0.0f32; cols];
        dequantize_raw(ty, &bytes, &mut deq).unwrap();
        (bytes, deq)
    }

    #[test]
    fn activation_quantization_matches_scalar_bytes() {
        let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
        let mut rng = 0x984b_78af_20ca_1e11;
        let mut x: Vec<f32> = (0..256 * 16).map(|_| rand_f32(&mut rng, 3.0)).collect();
        x[..256].fill(0.);
        x[256..262].copy_from_slice(&[-127., 127., 0.5, -0.5, 1.5, -1.5]);
        x[262] = 0.5_f32.next_down();
        x[263] = -x[262];
        x[512..515].copy_from_slice(&[127., -127., f32::NAN]);
        x[768] = f32::INFINITY;
        x[1024..1280].fill(f32::from_bits(1));
        let mut actual = vec![BlockQ8_0::default(); x.len() / 32];
        quantize_row_q8_0(&ctx, &x, &mut actual);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&actual),
            bytemuck::cast_slice::<_, u8>(&make_q8_0(&x))
        );
        let mut actual = vec![BlockQ8_K::default(); x.len() / 256];
        quantize_row_q8_k(&ctx, &x, &mut actual);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&actual),
            bytemuck::cast_slice::<_, u8>(&make_q8_k(&x))
        );
    }

    #[test]
    fn simd_vs_scalar_dots_and_dequant() {
        let mut rng = 0x1234_5678_9abc_def0u64;
        for &ty in &[
            TensorType::Q4_0,
            TensorType::Q4_1,
            TensorType::Q5_0,
            TensorType::Q5_1,
            TensorType::Q8_0,
            TensorType::Q4_K,
            TensorType::Q5_K,
            TensorType::Q6_K,
            TensorType::TQ1_0,
            TensorType::TQ2_0,
        ] {
            for cols in [64usize, 256, 512] {
                if cols % ty.block_elems().unwrap() != 0 {
                    continue;
                }
                let (bytes, deq) = build_row(ty, cols, &mut rng);
                let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.5)).collect();
                let mut expected = 0.0f32;
                for (a, b) in deq.iter().zip(x.iter()) {
                    expected += a * b;
                }
                let q8_0 = make_q8_0(&x);
                let q8_k = if cols % QK_K == 0 {
                    make_q8_k(&x)
                } else {
                    Vec::new()
                };
                // Quantized-activation dot is compared against its own reference
                // using the dequantized activation vector.
                let xq: Vec<f32> = match ty {
                    TensorType::Q4_0
                    | TensorType::Q4_1
                    | TensorType::Q5_0
                    | TensorType::Q5_1
                    | TensorType::Q8_0
                    | TensorType::TQ1_0
                    | TensorType::TQ2_0 => {
                        let mut v = vec![0.0f32; cols];
                        scalar::dequantize_q8_0(&q8_0, &mut v);
                        v
                    }
                    _ => {
                        let mut v = vec![0.0f32; cols];
                        scalar::dequantize_q8_k(&q8_k, &mut v);
                        v
                    }
                };
                let quant_expected: f32 = deq.iter().zip(xq.iter()).map(|(a, b)| a * b).sum();

                let scalar_dot = match ty {
                    TensorType::Q4_0 => scalar::dot_q4_0_q8_0(bytemuck::cast_slice(&bytes), &q8_0),
                    TensorType::Q4_1 => scalar::dot_q4_1_q8_0(bytemuck::cast_slice(&bytes), &q8_0),
                    TensorType::Q5_0 => scalar::dot_q5_0_q8_0(bytemuck::cast_slice(&bytes), &q8_0),
                    TensorType::Q5_1 => scalar::dot_q5_1_q8_0(bytemuck::cast_slice(&bytes), &q8_0),
                    TensorType::Q8_0 => scalar::dot_q8_0_q8_0(bytemuck::cast_slice(&bytes), &q8_0),
                    TensorType::Q4_K => scalar::dot_q4_k_q8_k(bytemuck::cast_slice(&bytes), &q8_k),
                    TensorType::Q5_K => scalar::dot_q5_k_q8_k(bytemuck::cast_slice(&bytes), &q8_k),
                    TensorType::Q6_K => scalar::dot_q6_k_q8_k(bytemuck::cast_slice(&bytes), &q8_k),
                    TensorType::TQ1_0 => {
                        scalar::dot_tq1_0_q8_0(bytemuck::cast_slice(&bytes), &q8_0)
                    }
                    TensorType::TQ2_0 => {
                        scalar::dot_tq2_0_q8_0(bytemuck::cast_slice(&bytes), &q8_0)
                    }
                    _ => unreachable!(),
                };
                assert!(
                    (scalar_dot - quant_expected).abs() <= 1e-2 * (1.0 + quant_expected.abs()),
                    "scalar dot mismatch for {} cols {cols}: {scalar_dot} vs {quant_expected}",
                    ty.name()
                );
                // The dequantized dot differs only by activation quantization.
                assert!(
                    (expected - quant_expected).abs() <= 0.08 * (1.0 + expected.abs()),
                    "activation quant error too large for {}: {expected} vs {quant_expected}",
                    ty.name()
                );

                #[cfg(target_arch = "aarch64")]
                {
                    let backends = [
                        KernelBackend::Neon,
                        KernelBackend::NeonBase,
                        KernelBackend::Scalar,
                    ];
                    for be in backends {
                        let ctx = ComputeContext::new(be, 1).unwrap();
                        let mut scratch = QuantScratch::new(cols, 1);
                        let mut y = vec![0.0f32; 1];
                        let mw = MatWeight::new(ty, &bytes, 1, cols).unwrap();
                        matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap();
                        let ref_dot = match be {
                            KernelBackend::Scalar => scalar_dot,
                            _ => {
                                // Compare NEON against the scalar quantized dot.
                                scalar_dot
                            }
                        };
                        let tol = 2e-3 * (1.0 + ref_dot.abs());
                        assert!(
                            (y[0] - ref_dot).abs() <= tol,
                            "backend {:?} {} cols {cols}: {} vs scalar {} (diff {})",
                            be,
                            ty.name(),
                            y[0],
                            ref_dot,
                            (y[0] - ref_dot).abs()
                        );
                        assert!(y[0].is_finite());
                    }
                }
            }
        }
    }

    #[test]
    fn multrow_matvec_matches_reference() {
        let mut rng = 0x5151_2222_3333_4444u64;
        let cols = 512usize;
        let rows = 17usize;
        for ty in [
            TensorType::Q4_0,
            TensorType::Q4_1,
            TensorType::Q5_0,
            TensorType::Q5_1,
            TensorType::Q8_0,
            TensorType::Q4_K,
            TensorType::Q6_K,
            TensorType::TQ1_0,
            TensorType::TQ2_0,
        ] {
            let mut data = Vec::new();
            let mut deq_rows = Vec::new();
            for _ in 0..rows {
                let (b, d) = build_row(ty, cols, &mut rng);
                data.extend_from_slice(&b);
                deq_rows.push(d);
            }
            let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.3)).collect();
            let mut xq = vec![0.0f32; cols];
            let legacy = matches!(
                ty,
                TensorType::Q4_0
                    | TensorType::Q4_1
                    | TensorType::Q5_0
                    | TensorType::Q5_1
                    | TensorType::Q8_0
                    | TensorType::TQ1_0
                    | TensorType::TQ2_0
            );
            if legacy {
                let mut q8 = vec![BlockQ8_0::default(); cols / 32];
                scalar::quantize_row_q8_0(&x, &mut q8);
                scalar::dequantize_q8_0(&q8, &mut xq);
            } else {
                let mut qk = vec![BlockQ8_K::default(); cols / 256];
                scalar::quantize_row_q8_k(&x, &mut qk);
                scalar::dequantize_q8_k(&qk, &mut xq);
            }
            let mut expected = vec![0.0f32; rows];
            for r in 0..rows {
                expected[r] = scalar::dot_f32(&deq_rows[r], &xq);
            }
            for be in [
                KernelBackend::Scalar,
                KernelBackend::NeonBase,
                KernelBackend::Neon,
            ] {
                for rows_run in [rows, 4, 1] {
                    let ctx = ComputeContext::new(be, 3).unwrap();
                    let rb = ty.row_bytes(cols).unwrap();
                    let mw = MatWeight::new(ty, &data[..rb * rows_run], rows_run, cols).unwrap();
                    let mut y = vec![0.0f32; rows_run];
                    let mut scratch = QuantScratch::new(cols, 1);
                    matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap();
                    for r in 0..rows_run {
                        assert!(
                            (y[r] - expected[r]).abs() <= 2e-3 * (1.0 + expected[r].abs()),
                            "{be:?} {} rows {rows_run} row {r}: {} vs {}",
                            ty.name(),
                            y[r],
                            expected[r]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn batch_gemm_matches_single_token_matvec() {
        let mut rng = 0x0bad_f00d_1234_5678u64;
        let rows = 7usize;
        for ty in [
            TensorType::Q4_K,
            TensorType::Q6_K,
            TensorType::Q4_0,
            TensorType::Q5_0,
            TensorType::Q8_0,
            TensorType::TQ1_0,
            TensorType::TQ2_0,
        ] {
            // Exercise the Q8 pair-loop tail and multiple K superblocks.
            let cols = if ty == TensorType::Q8_0 { 288 } else { 512 };
            let mut data = Vec::new();
            for _ in 0..rows {
                let (b, _) = build_row(ty, cols, &mut rng);
                data.extend_from_slice(&b);
            }
            let ctx = ComputeContext::new(KernelBackend::Neon, 3).unwrap();
            let mw = MatWeight::new(ty, &data, rows, cols).unwrap();
            for batch in [1usize, 2, 3, 4, 5, 7, 8, 9, 12] {
                let xs: Vec<f32> = (0..batch * cols).map(|_| rand_f32(&mut rng, 1.2)).collect();
                let mut y = vec![0.0f32; batch * rows];
                let mut scratch = QuantScratch::new(cols, 12);
                {
                    let mut ys = [&mut y[..]];
                    matmul_multi(&ctx, &[mw], &xs, batch, &mut ys, &mut scratch).unwrap();
                }
                let mut expected = vec![0.0f32; batch * rows];
                for t in 0..batch {
                    let x = &xs[t * cols..(t + 1) * cols];
                    let mut s2 = QuantScratch::new(cols, 1);
                    matvec(
                        &ctx,
                        &mw,
                        x,
                        &mut expected[t * rows..(t + 1) * rows],
                        &mut s2,
                    )
                    .unwrap();
                }
                for i in 0..batch * rows {
                    assert!(
                        (y[i] - expected[i]).abs() <= 2e-3 * (1.0 + expected[i].abs()),
                        "{} batch {batch} idx {i}: {} vs {}",
                        ty.name(),
                        y[i],
                        expected[i]
                    );
                }
            }
        }
    }

    #[test]
    fn f32_dequant_matches_reference() {
        let mut rng = 0xdead_beef_cafe_1234u64;
        let cols = 512;
        // Q4_K requires 256-multiple columns; cols=512 works.
        let (bytes, deq) = build_row(TensorType::Q4_K, cols, &mut rng);
        let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.0)).collect();
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let mut scratch = QuantScratch::new(cols, 1);
        for be in [KernelBackend::F32Dequant, KernelBackend::F32Dequant] {
            let ctx = ComputeContext::new(be, 2).unwrap();
            let mw = MatWeight::new(TensorType::Q4_K, &bytes, 1, cols).unwrap();
            let mut y = [0.0f32; 1];
            matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap();
            assert!((y[0] - expected).abs() < 1e-3 * (1.0 + expected.abs()));
        }
    }

    #[test]
    fn multi_matmul_matches_single() {
        let mut rng = 0xfeed_face_0000_1111u64;
        let cols = 256;
        let rows = 19usize;
        let batch = 5usize;
        let mut weights: Vec<MatWeight> = Vec::new();
        let mut bytes_store: Vec<(Vec<u8>, Vec<f32>)> = Vec::new();
        for &ty in &[TensorType::Q4_K, TensorType::Q6_K] {
            bytes_store.push(build_row(ty, cols * rows, &mut rng));
        }
        // Build contiguous matrices with the same generator logic by reusing
        // rows materialized in a single huge "row".
        let mut all_bytes: Vec<Vec<u8>> = Vec::new();
        let mut all_ones: Vec<Vec<f32>> = Vec::new();
        for ty in [TensorType::Q4_K, TensorType::Q6_K] {
            let row_size = ty.row_bytes(cols).unwrap();
            let mut buf = Vec::with_capacity(row_size * rows);
            let mut deq = Vec::with_capacity(cols * rows);
            for _ in 0..rows {
                let (b, d) = build_row(ty, cols, &mut rng);
                buf.extend_from_slice(&b);
                deq.extend_from_slice(&d);
            }
            all_bytes.push(buf);
            all_ones.push(deq);
        }
        for w in 0..2 {
            weights.push(
                MatWeight::new(
                    [TensorType::Q4_K, TensorType::Q6_K][w],
                    &all_bytes[w],
                    rows,
                    cols,
                )
                .unwrap(),
            );
        }
        let xs: Vec<f32> = (0..batch * cols).map(|_| rand_f32(&mut rng, 1.0)).collect();
        let ctx = ComputeContext::new(KernelBackend::Neon, 3).unwrap();
        let mut scratch = QuantScratch::new(cols, batch);
        let mut y0 = vec![0.0f32; batch * rows];
        let mut y1 = vec![0.0f32; batch * rows];
        {
            let mut ys = [&mut y0[..], &mut y1[..]];
            matmul_multi(&ctx, &weights, &xs, batch, &mut ys, &mut scratch).unwrap();
        }
        // Compare batched result against single-token matvec calls.
        for t in 0..batch {
            let x = &xs[t * cols..(t + 1) * cols];
            let mut r0 = vec![0.0f32; rows];
            let mut r1 = vec![0.0f32; rows];
            let mut s2 = QuantScratch::new(cols, 1);
            matvec(&ctx, &weights[0], x, &mut r0, &mut s2).unwrap();
            matvec(&ctx, &weights[1], x, &mut r1, &mut s2).unwrap();
            for r in 0..rows {
                assert!((y0[t * rows + r] - r0[r]).abs() < 1e-4 * (1.0 + r0[r].abs()));
                assert!((y1[t * rows + r] - r1[r]).abs() < 1e-4 * (1.0 + r1[r].abs()));
            }
        }
    }

    #[test]
    fn ops_simd_vs_scalar() {
        let mut rng = 0x0f0f_1111_2222_3333u64;
        let ctx_neon = ComputeContext::new(KernelBackend::Neon, 1).unwrap();
        let ctx_scalar = ComputeContext::new(KernelBackend::Scalar, 1).unwrap();

        // RMSNorm
        let n = 896usize;
        let x: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng, 2.0)).collect();
        let w: Vec<f32> = (0..n)
            .map(|_| 0.5 + (lcg(&mut rng) % 1000) as f32 / 1000.0)
            .collect();
        let mut o_s = vec![0.0f32; n];
        let mut o_n = vec![0.0f32; n];
        rmsnorm(&ctx_scalar, &x, &w, &mut o_s, 1e-5);
        rmsnorm(&ctx_neon, &x, &w, &mut o_n, 1e-5);
        for i in 0..n {
            assert!((o_s[i] - o_n[i]).abs() < 1e-4 * (1.0 + o_s[i].abs()));
        }

        // SiLU/SwiGLU
        let gate: Vec<f32> = (0..1000).map(|_| rand_f32(&mut rng, 8.0)).collect();
        let up: Vec<f32> = (0..1000).map(|_| rand_f32(&mut rng, 2.0)).collect();
        let mut g_s = gate.clone();
        let mut g_n = gate.clone();
        silu_mul(&ctx_scalar, &mut g_s, &up);
        silu_mul(&ctx_neon, &mut g_n, &up);
        for i in 0..gate.len() {
            assert!(
                (g_s[i] - g_n[i]).abs() < 5e-4 * (1.0 + g_s[i].abs()),
                "silu mismatch at {i}: {} vs {}",
                g_s[i],
                g_n[i]
            );
        }

        // Softmax
        let mut s_s: Vec<f32> = (0..777).map(|_| rand_f32(&mut rng, 12.0)).collect();
        let mut s_n = s_s.clone();
        softmax(&ctx_scalar, &mut s_s);
        softmax(&ctx_neon, &mut s_n);
        let sum: f32 = s_n.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        for i in 0..s_s.len() {
            assert!((s_s[i] - s_n[i]).abs() < 2e-5 * (1.0 + s_s[i]));
        }

        // RoPE both layouts
        let heads = 7usize;
        let hd = 64usize;
        let half = hd / 2;
        let cos: Vec<f32> = (0..half).map(|j| ((j as f32) * 0.1).cos()).collect();
        let sin: Vec<f32> = (0..half).map(|j| ((j as f32) * 0.1).sin()).collect();
        let base: Vec<f32> = (0..heads * hd).map(|_| rand_f32(&mut rng, 1.0)).collect();
        for layout in [RopeLayout::Adjacent, RopeLayout::NeoX] {
            let mut a = base.clone();
            let mut b = base.clone();
            rope(&ctx_scalar, layout, &mut a, heads, hd, hd, &cos, &sin);
            rope(&ctx_neon, layout, &mut b, heads, hd, hd, &cos, &sin);
            for i in 0..a.len() {
                assert!(
                    (a[i] - b[i]).abs() < 1e-5,
                    "rope {layout:?} mismatch at {i}"
                );
            }
        }

        // weighted_sum
        let n_vec = 37usize;
        let dim = 64usize;
        let ws: Vec<f32> = (0..n_vec).map(|_| rand_f32(&mut rng, 1.0)).collect();
        let v: Vec<f32> = (0..n_vec * dim).map(|_| rand_f32(&mut rng, 1.0)).collect();
        let mut o_s = vec![0.0f32; dim];
        let mut o_n = vec![0.0f32; dim];
        weighted_sum(&ctx_scalar, &ws, &v, &mut o_s, n_vec, dim);
        weighted_sum(&ctx_neon, &ws, &v, &mut o_n, n_vec, dim);
        for i in 0..dim {
            assert!((o_s[i] - o_n[i]).abs() < 1e-4 * (1.0 + o_s[i].abs()));
        }
    }

    #[test]
    fn packed_q4k_matvec_matches_unpacked_reference() {
        let mut rng = 0x2468_ace0_1357_9bdfu64;
        for cols in [256usize, 512] {
            for rows in [1usize, 3, 4, 5, 17] {
                let mut data = Vec::new();
                for _ in 0..rows {
                    let (b, _) = build_row(TensorType::Q4_K, cols, &mut rng);
                    data.extend_from_slice(&b);
                }
                let packed = pack_q4_k(&data, rows, cols).unwrap();
                assert_eq!(
                    packed.len() * core::mem::size_of::<PackedQ4KBlock4>(),
                    packed_q4k_bytes(rows, cols).unwrap()
                );
                let packed_bytes: &[u8] = bytemuck::cast_slice(&packed);
                let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.3)).collect();
                let qk = make_q8_k(&x);
                let nb = cols / 256;
                let mut expected_packed = vec![0.0f32; rows];
                packed::gemv_q4k_packed4_scalar(&packed, nb, &qk, &mut expected_packed);
                // Compare against the original unpacked Q4_K scalar dot too.
                let rb = TensorType::Q4_K.row_bytes(cols).unwrap();
                for r in 0..rows {
                    let row_blocks: &[BlockQ4_K] =
                        bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                    let ref_dot = scalar::dot_q4_k_q8_k(row_blocks, &qk);
                    assert!(
                        (expected_packed[r] - ref_dot).abs() <= 1e-3 * (1.0 + ref_dot.abs()),
                        "packed scalar mismatch rows={rows} cols={cols} r={r}: {} vs {ref_dot}",
                        expected_packed[r]
                    );
                }
                for be in [
                    KernelBackend::Auto,
                    KernelBackend::Neon,
                    KernelBackend::NeonBase,
                    KernelBackend::Scalar,
                ] {
                    let ctx = ComputeContext::new(be, 1).unwrap();
                    let mw = MatWeight::new(TensorType::Q4_K, &data, rows, cols)
                        .unwrap()
                        .with_packed(Some(packed_bytes))
                        .unwrap();
                    let mut y = vec![0.0f32; rows];
                    let mut scratch = QuantScratch::new(cols, 1);
                    matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap();
                    for r in 0..rows {
                        assert!(
                            (y[r] - expected_packed[r]).abs()
                                <= 2e-3 * (1.0 + expected_packed[r].abs()),
                            "{be:?} packed mismatch rows={rows} cols={cols} r={r}: {} vs {}",
                            y[r],
                            expected_packed[r]
                        );
                    }
                }

                // Batch > 1 (prefill) must keep using the original unpacked
                // rows and produce identical results with/without packing.
                let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
                let batch = 3usize;
                let xs: Vec<f32> = (0..batch * cols).map(|_| rand_f32(&mut rng, 0.7)).collect();
                let mw_plain = MatWeight::new(TensorType::Q4_K, &data, rows, cols).unwrap();
                let mw_packed = MatWeight::new(TensorType::Q4_K, &data, rows, cols)
                    .unwrap()
                    .with_packed(Some(packed_bytes))
                    .unwrap();
                let mut y_plain = vec![0.0f32; batch * rows];
                let mut y_packed = vec![0.0f32; batch * rows];
                let mut scratch = QuantScratch::new(cols, batch);
                {
                    let mut ys = [&mut y_plain[..]];
                    matmul_multi(&ctx, &[mw_plain], &xs, batch, &mut ys, &mut scratch).unwrap();
                }
                {
                    let mut ys = [&mut y_packed[..]];
                    matmul_multi(&ctx, &[mw_packed], &xs, batch, &mut ys, &mut scratch).unwrap();
                }
                assert_eq!(y_plain, y_packed);
            }
        }
        // Wrong packed length / type is rejected at attachment.
        assert!(MatWeight::new(TensorType::Q4_0, &[0u8; 18], 1, 32)
            .unwrap()
            .with_packed(Some(&[0u8; 592]))
            .is_err());
    }

    #[test]
    fn packed_q5_0_and_q6_k_match_unpacked_reference() {
        let mut rng = 0x1357_9bdf_2468_ace0u64;
        for (ty, col_list) in [
            (TensorType::Q5_0, &[64usize, 256][..]),
            (TensorType::Q6_K, &[256usize, 512][..]),
        ] {
            for &cols in col_list {
                for rows in [1usize, 3, 4, 5, 17] {
                    let mut data = Vec::new();
                    for _ in 0..rows {
                        let (b, _) = build_row(ty, cols, &mut rng);
                        data.extend_from_slice(&b);
                    }
                    let packed = pack_tensor(ty, &data, rows, cols).unwrap();
                    let packed_bytes = packed.as_bytes();
                    assert_eq!(
                        packed_bytes.len(),
                        packed_bytes_for(ty, rows, cols).unwrap()
                    );
                    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.2)).collect();
                    let rb = ty.row_bytes(cols).unwrap();
                    for be in [
                        KernelBackend::Auto,
                        KernelBackend::Neon,
                        KernelBackend::NeonBase,
                        KernelBackend::Scalar,
                    ] {
                        let ctx = ComputeContext::new(be, 1).unwrap();
                        let mw = MatWeight::new(ty, &data, rows, cols)
                            .unwrap()
                            .with_packed(Some(packed_bytes))
                            .unwrap();
                        let mut y = vec![0.0f32; rows];
                        let mut scratch = QuantScratch::new(cols, 1);
                        matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap();
                        // Reference: original unpacked scalar quantized dot.
                        let mut xq = vec![0.0f32; cols];
                        let mut expected = vec![0.0f32; rows];
                        if ty == TensorType::Q5_0 {
                            let mut q8 = vec![BlockQ8_0::default(); cols / 32];
                            scalar::quantize_row_q8_0(&x, &mut q8);
                            scalar::dequantize_q8_0(&q8, &mut xq);
                            for r in 0..rows {
                                let blocks: &[BlockQ5_0] =
                                    bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                                expected[r] = scalar::dot_q5_0_q8_0(blocks, &q8);
                            }
                        } else {
                            let mut qk = vec![BlockQ8_K::default(); cols / 256];
                            scalar::quantize_row_q8_k(&x, &mut qk);
                            scalar::dequantize_q8_k(&qk, &mut xq);
                            for r in 0..rows {
                                let blocks: &[BlockQ6_K] =
                                    bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                                expected[r] = scalar::dot_q6_k_q8_k(blocks, &qk);
                            }
                        }
                        for r in 0..rows {
                            assert!(
                                (y[r] - expected[r]).abs() <= 2e-3 * (1.0 + expected[r].abs()),
                                "{be:?} packed {} rows={rows} cols={cols} r={r}: {} vs {}",
                                ty.name(),
                                y[r],
                                expected[r]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lowbit_native_simd_dot_matches_scalar_reference() {
        let mut rng = 0x77aa_55cc_33ee_1199u64;
        let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
        for ty in [
            TensorType::Q2_K,
            TensorType::Q3_K,
            TensorType::IQ4_XS,
            TensorType::IQ4_NL,
        ] {
            for &cols in &[256usize, 512] {
                if ty == TensorType::IQ4_NL && cols == 512 {
                    // legacy 32-element blocks also support multi-row/multi-block
                }
                let bb = ty.block_bytes().unwrap();
                let nblocks = cols / ty.block_elems().unwrap();
                let mut bytes = vec![0u8; bb * nblocks];
                for v in bytes.iter_mut() {
                    *v = (lcg(&mut rng) & 0xff) as u8;
                }
                for i in 0..nblocks {
                    let off = i * bb;
                    let (dpos, dmpos) = match ty {
                        TensorType::Q2_K => (off + bb - 4, Some(off + bb - 2)),
                        TensorType::Q3_K => (off + bb - 2, None),
                        TensorType::IQ4_XS => (off, None),
                        TensorType::IQ4_NL => (off, None),
                        _ => unreachable!(),
                    };
                    bytes[dpos..dpos + 2]
                        .copy_from_slice(&f32_to_f16(0.004 + 0.001 * i as f32).to_le_bytes());
                    if let Some(p) = dmpos {
                        bytes[p..p + 2]
                            .copy_from_slice(&f32_to_f16(0.003 + 0.0005 * i as f32).to_le_bytes());
                    }
                    // Keep sign/scale bytes bounded so the reference is well-conditioned.
                    if ty == TensorType::IQ4_XS {
                        bytes[off + 2] &= 0x3f;
                    }
                }
                let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.0)).collect();
                let mw = MatWeight::new(ty, &bytes, 1, cols).unwrap();
                let mut scratch = QuantScratch::new(cols, 1);
                let mut got = [0.0f32; 1];
                matvec(&ctx, &mw, &x, &mut got, &mut scratch).unwrap();
                let q8_k = if cols % QK_K == 0 {
                    make_q8_k(&x)
                } else {
                    Vec::new()
                };
                let q8_0 = make_q8_0(&x);
                let expected = match ty {
                    TensorType::Q2_K => {
                        scalar::dot_q2_k_q8_k(bytemuck::cast_slice(&bytes), &q8_k)
                    }
                    TensorType::Q3_K => {
                        scalar::dot_q3_k_q8_k(bytemuck::cast_slice(&bytes), &q8_k)
                    }
                    TensorType::IQ4_XS => {
                        scalar::dot_iq4_xs_q8_k(bytemuck::cast_slice(&bytes), &q8_k)
                    }
                    TensorType::IQ4_NL => {
                        scalar::dot_iq4_nl_q8_0(bytemuck::cast_slice(&bytes), &q8_0)
                    }
                    _ => unreachable!(),
                };
                assert!(got[0].is_finite(), "{} produced non-finite dot", ty.name());
                assert!(
                    (got[0] - expected).abs() <= 2e-3 * (1.0 + expected.abs()),
                    "{} cols {cols}: SIMD dot {} vs scalar reference {}",
                    ty.name(),
                    got[0],
                    expected
                );
            }
        }
    }

    #[test]
    fn lowbit_dequant_simd_matches_scalar() {
        let mut rng = 0x55aa_1234_dead_beefu64;
        // Random bytes cover all packed branches; d/dmin fields are replaced
        // with small finite f16 values after filling.
        fn set_f16(bytes: &mut [u8], off: usize, v: f32) {
            bytes[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        // TQ1_0 and TQ2_0
        for ty in [
            TensorType::TQ1_0,
            TensorType::TQ2_0,
            TensorType::Q2_K,
            TensorType::Q3_K,
            TensorType::IQ4_XS,
        ] {
            let bb = ty.block_bytes().unwrap();
            let nblocks = 4usize;
            let mut bytes = vec![0u8; bb * nblocks];
            let mut blocks = vec![0u8; nblocks * bb];
            // Fill deterministic raw bytes with bytemuck-safe typed Vec where possible.
            let raw_slice: &mut [u8] = &mut blocks;
            for v in raw_slice.iter_mut() {
                *v = (lcg(&mut rng) & 0xff) as u8;
            }
            for i in 0..nblocks {
                let off = i * bb;
                match ty {
                    TensorType::TQ1_0 | TensorType::TQ2_0 | TensorType::Q3_K => {
                        set_f16(raw_slice, off + bb - 2, 0.01 + 0.003 * i as f32);
                    }
                    TensorType::Q2_K => {
                        set_f16(raw_slice, off + bb - 4, 0.01);
                        set_f16(raw_slice, off + bb - 2, 0.02);
                    }
                    TensorType::IQ4_XS => {
                        set_f16(raw_slice, off, 0.01 + 0.002 * i as f32);
                    }
                    _ => unreachable!(),
                }
            }
            bytes.copy_from_slice(&blocks);
            // scalar reference
            let mut expected = vec![0.0f32; nblocks * 256];
            match ty {
                TensorType::TQ1_0 => {
                    scalar::dequantize_tq1_0(bytemuck::cast_slice(&bytes), &mut expected)
                }
                TensorType::TQ2_0 => {
                    scalar::dequantize_tq2_0(bytemuck::cast_slice(&bytes), &mut expected)
                }
                TensorType::Q2_K => {
                    scalar::dequantize_q2_k(bytemuck::cast_slice(&bytes), &mut expected)
                }
                TensorType::Q3_K => {
                    scalar::dequantize_q3_k(bytemuck::cast_slice(&bytes), &mut expected)
                }
                TensorType::IQ4_XS => {
                    scalar::dequantize_iq4_xs(bytemuck::cast_slice(&bytes), &mut expected)
                }
                _ => unreachable!(),
            }
            let mut actual = vec![0.0f32; nblocks * 256];
            dequantize_raw(ty, &bytes, &mut actual).unwrap();
            let mut max_err = 0.0f32;
            for (a, b) in actual.iter().zip(expected.iter()) {
                assert!(a.is_finite() && b.is_finite());
                max_err = max_err.max((a - b).abs());
            }
            assert!(
                max_err < 1e-4,
                "{} scalar vs SIMD dequant max_abs_err {max_err}",
                ty.name()
            );
            // Hand-check the all-zero TQ blocks decode to -d trits.
            if ty == TensorType::TQ1_0 || ty == TensorType::TQ2_0 {
                let mut zero = vec![0u8; bb];
                let d_pos = if ty == TensorType::TQ1_0 {
                    bb - 2
                } else {
                    bb - 2
                };
                zero[d_pos..d_pos + 2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
                let mut out = vec![0.0f32; 256];
                dequantize_raw(ty, &zero, &mut out).unwrap();
                assert!(out.iter().all(|&v| v == -2.0));
            }
        }
    }

    #[test]
    fn packed_ternary_matvec_matches_raw_reference() {
        let mut rng = 0x9876_5432_10fe_dcbau64;
        for ty in [TensorType::TQ1_0, TensorType::TQ2_0] {
            for cols in [256usize, 512] {
                for rows in [1usize, 3, 4, 5, 17] {
                    let mut data = Vec::new();
                    for _ in 0..rows {
                        let (b, _) = build_row(ty, cols, &mut rng);
                        data.extend_from_slice(&b);
                    }
                    let packed = pack_tensor(ty, &data, rows, cols).unwrap();
                    let packed_bytes = packed.as_bytes();
                    assert_eq!(
                        packed_bytes.len(),
                        packed_bytes_for(ty, rows, cols).unwrap()
                    );
                    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.0)).collect();
                    let mut q8 = vec![BlockQ8_0::default(); cols / 32];
                    scalar::quantize_row_q8_0(&x, &mut q8);
                    let mut expected = vec![0.0f32; rows];
                    for r in 0..rows {
                        let row = match ty {
                            TensorType::TQ1_0 => {
                                let rb = 54 * (cols / 256);
                                let blocks: &[BlockTQ1_0] =
                                    bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                                scalar::dot_tq1_0_q8_0(blocks, &q8)
                            }
                            _ => {
                                let rb = 66 * (cols / 256);
                                let blocks: &[BlockTQ2_0] =
                                    bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                                scalar::dot_tq2_0_q8_0(blocks, &q8)
                            }
                        };
                        expected[r] = row;
                    }
                    for be in [
                        KernelBackend::Auto,
                        KernelBackend::Neon,
                        KernelBackend::NeonBase,
                        KernelBackend::Scalar,
                    ] {
                        let ctx = ComputeContext::new(be, 1).unwrap();
                        let mw = MatWeight::new(ty, &data, rows, cols)
                            .unwrap()
                            .with_packed(Some(packed_bytes))
                            .unwrap();
                        let mut y = vec![0.0f32; rows];
                        let mut scratch = QuantScratch::new(cols, 1);
                        matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap();
                        let mut max_err = 0.0f32;
                        for r in 0..rows {
                            max_err = max_err.max((y[r] - expected[r]).abs());
                        }
                        assert!(
                            max_err < 1e-4,
                            "{be:?} packed {} rows={rows} cols={cols} max_err={max_err}",
                            ty.name()
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vnni_k_quant_prefill_decode_and_verify() {
        if !raw_k_vnni_available() {
            eprintln!("VNNI K kernels unavailable; skipping");
            return;
        }
        eprintln!("Testing raw AVX-512 VNNI Q4_K and Q6_K");
        let mut rng = 0x3b81_fdcc_9b17_ae45;
        let ctx = ComputeContext::new(KernelBackend::Auto, 2).unwrap();
        let scalar_ctx = ComputeContext::new(KernelBackend::Scalar, 1).unwrap();
        for ty in [TensorType::Q4_K, TensorType::Q6_K] {
            // Multi-block matrices, non-tile-aligned row count, and tails
            // including the 21-token cloud benchmark prompt.
            let cols = 1536;
            let rows = 19;
            let mut bytes = Vec::new();
            for _ in 0..rows {
                bytes.extend_from_slice(&build_row(ty, cols, &mut rng).0);
            }
            let mw = MatWeight::new(ty, &bytes, rows, cols).unwrap();
            let mut scratch = QuantScratch::new(cols, 33);
            let all: Vec<_> = (0..cols * 33).map(|_| rand_f32(&mut rng, 1.5)).collect();
            let mut reference = vec![0.0; rows * 33];
            let mut decoded = vec![0.0; rows * 33];
            for (t, x) in all.chunks_exact(cols).enumerate() {
                let range = t * rows..(t + 1) * rows;
                matvec(
                    &scalar_ctx,
                    &mw,
                    x,
                    &mut reference[range.clone()],
                    &mut scratch,
                )
                .unwrap();
                matvec(&ctx, &mw, x, &mut decoded[range], &mut scratch).unwrap();
            }
            for batch in [1, 2, 3, 4, 7, 8, 12, 15, 16, 17, 21, 32, 33] {
                let x = &all[..batch * cols];
                let mut out = vec![f32::NAN; rows * batch];
                matmul_multi(&ctx, &[mw], x, batch, &mut [&mut out], &mut scratch).unwrap();
                for (i, &v) in out.iter().enumerate() {
                    assert!(
                        (v - reference[i]).abs() < 1e-4,
                        "{ty:?} batch={batch} index={i}: {v} vs {}",
                        reference[i]
                    );
                    assert!(
                        (decoded[i] - reference[i]).abs() < 1e-4,
                        "{ty:?} decode index={i}"
                    );
                }
                matmul_multi_verify(&ctx, &[mw], x, batch, &mut [&mut out], &mut scratch).unwrap();
                assert_eq!(out, decoded[..rows * batch], "{ty:?} verify batch={batch}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_raw_avx2_avx512_gemv_gemm_parity() {
        use crate::x86;
        if !x86::avx2_fma_available() {
            return;
        }
        let mut rng = 0x55aa_1234_9876_fedcu64;
        for ty in [
            TensorType::Q4_K,
            TensorType::Q6_K,
            TensorType::Q5_0,
            TensorType::Q8_0,
        ] {
            let col_list: &[usize] = match ty {
                TensorType::Q4_K | TensorType::Q6_K => &[256, 512],
                _ => &[64, 256],
            };
            for &cols in col_list {
                let rows = 3usize;
                let batch = 5usize;
                let mut data = Vec::new();
                for _ in 0..rows {
                    let (b, _) = build_row(ty, cols, &mut rng);
                    data.extend_from_slice(&b);
                }
                let xs: Vec<f32> = (0..batch * cols).map(|_| rand_f32(&mut rng, 1.0)).collect();
                let mut y_expected = vec![0.0f32; batch * rows];
                if ty == TensorType::Q4_K || ty == TensorType::Q6_K {
                    let nb = cols / 256;
                    let mut qk = vec![BlockQ8_K::default(); batch * nb];
                    for t in 0..batch {
                        scalar::quantize_row_q8_k(
                            &xs[t * cols..(t + 1) * cols],
                            &mut qk[t * nb..(t + 1) * nb],
                        );
                    }
                    let rb = ty.row_bytes(cols).unwrap();
                    for r in 0..rows {
                        for t in 0..batch {
                            let yt = &qk[t * nb..(t + 1) * nb];
                            let row = &data[r * rb..(r + 1) * rb];
                            y_expected[t * rows + r] = if ty == TensorType::Q4_K {
                                scalar::dot_q4_k_q8_k(bytemuck::cast_slice(row), yt)
                            } else {
                                scalar::dot_q6_k_q8_k(bytemuck::cast_slice(row), yt)
                            };
                        }
                    }
                    let blocks_k: &[u8] = &data;
                    let nb = cols / 256;
                    if ty == TensorType::Q4_K {
                        let blocks: &[BlockQ4_K] = bytemuck::cast_slice(blocks_k);
                        let mut y = vec![0.0f32; rows];
                        let mut scratch = QuantScratch::new(cols, 1);
                        let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
                        let mw = MatWeight::new(ty, &data, rows, cols).unwrap();
                        matvec(&ctx, &mw, &xs[..cols], &mut y, &mut scratch).unwrap();
                        for r in 0..rows {
                            assert!((y[r] - y_expected[r]).abs() < 1e-4, "Q4_K dispatch {r}");
                        }
                        let mut y2 = vec![0.0f32; batch * rows];
                        unsafe {
                            x86::gemm_q4_k_q8_k_avx2(
                                blocks,
                                &qk,
                                nb,
                                rows,
                                batch,
                                y2.as_mut_ptr(),
                                rows,
                            );
                        }
                        for i in 0..y2.len() {
                            assert!((y2[i] - y_expected[i]).abs() < 1e-4, "Q4_K avx2 gemm {i}");
                        }
                        if x86::avx512f_bw_available() {
                            let mut y3 = vec![0.0f32; batch * rows];
                            unsafe {
                                x86::gemm_q4_k_q8_k_avx512(
                                    blocks,
                                    &qk,
                                    nb,
                                    rows,
                                    batch,
                                    y3.as_mut_ptr(),
                                    rows,
                                );
                            }
                            for i in 0..y3.len() {
                                assert!(
                                    (y3[i] - y_expected[i]).abs() < 1e-4,
                                    "Q4_K avx512 gemm {i}"
                                );
                            }
                        }
                    } else {
                        let blocks: &[BlockQ6_K] = bytemuck::cast_slice(blocks_k);
                        let mut y = vec![0.0f32; rows];
                        let mut scratch = QuantScratch::new(cols, 1);
                        let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
                        let mw = MatWeight::new(ty, &data, rows, cols).unwrap();
                        matvec(&ctx, &mw, &xs[..cols], &mut y, &mut scratch).unwrap();
                        for r in 0..rows {
                            assert!((y[r] - y_expected[r]).abs() < 1e-4, "Q6_K dispatch {r}");
                        }
                        let mut y2 = vec![0.0f32; batch * rows];
                        unsafe {
                            x86::gemm_q6_k_q8_k_avx2(
                                blocks,
                                &qk,
                                nb,
                                rows,
                                batch,
                                y2.as_mut_ptr(),
                                rows,
                            );
                        }
                        for i in 0..y2.len() {
                            assert!((y2[i] - y_expected[i]).abs() < 1e-4, "Q6_K avx2 gemm {i}");
                        }
                        if x86::avx512f_bw_available() {
                            let mut y3 = vec![0.0f32; batch * rows];
                            unsafe {
                                x86::gemm_q6_k_q8_k_avx512(
                                    blocks,
                                    &qk,
                                    nb,
                                    rows,
                                    batch,
                                    y3.as_mut_ptr(),
                                    rows,
                                );
                            }
                            for i in 0..y3.len() {
                                assert!(
                                    (y3[i] - y_expected[i]).abs() < 1e-4,
                                    "Q6_K avx512 gemm {i}"
                                );
                            }
                        }
                    }
                } else {
                    let nb = cols / 32;
                    let mut q8 = vec![BlockQ8_0::default(); batch * nb];
                    for t in 0..batch {
                        scalar::quantize_row_q8_0(
                            &xs[t * cols..(t + 1) * cols],
                            &mut q8[t * nb..(t + 1) * nb],
                        );
                    }
                    let rb = ty.row_bytes(cols).unwrap();
                    for r in 0..rows {
                        for t in 0..batch {
                            let yt = &q8[t * nb..(t + 1) * nb];
                            let row = &data[r * rb..(r + 1) * rb];
                            y_expected[t * rows + r] = if ty == TensorType::Q5_0 {
                                scalar::dot_q5_0_q8_0(bytemuck::cast_slice(row), yt)
                            } else {
                                scalar::dot_q8_0_q8_0(bytemuck::cast_slice(row), yt)
                            };
                        }
                    }
                    if ty == TensorType::Q5_0 {
                        let blocks: &[BlockQ5_0] = bytemuck::cast_slice(&data);
                        let mut y = vec![0.0f32; rows];
                        let mut scratch = QuantScratch::new(cols, 1);
                        let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
                        let mw = MatWeight::new(ty, &data, rows, cols).unwrap();
                        matvec(&ctx, &mw, &xs[..cols], &mut y, &mut scratch).unwrap();
                        for r in 0..rows {
                            assert!((y[r] - y_expected[r]).abs() < 1e-4, "Q5_0 dispatch {r}");
                        }
                        let mut y2 = vec![0.0f32; batch * rows];
                        unsafe {
                            x86::gemm_q5_0_q8_0_avx2(
                                blocks,
                                &q8,
                                nb,
                                rows,
                                batch,
                                y2.as_mut_ptr(),
                                rows,
                            );
                        }
                        for i in 0..y2.len() {
                            assert!((y2[i] - y_expected[i]).abs() < 1e-4, "Q5_0 avx2 gemm {i}");
                        }
                        if x86::avx512f_bw_available() {
                            let mut y3 = vec![0.0f32; batch * rows];
                            unsafe {
                                x86::gemm_q5_0_q8_0_avx512(
                                    blocks,
                                    &q8,
                                    nb,
                                    rows,
                                    batch,
                                    y3.as_mut_ptr(),
                                    rows,
                                );
                            }
                            for i in 0..y3.len() {
                                assert!(
                                    (y3[i] - y_expected[i]).abs() < 1e-4,
                                    "Q5_0 avx512 gemm {i}"
                                );
                            }
                        }
                    } else {
                        let blocks: &[BlockQ8_0] = bytemuck::cast_slice(&data);
                        let mut y = vec![0.0f32; rows];
                        let mut scratch = QuantScratch::new(cols, 1);
                        let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
                        let mw = MatWeight::new(ty, &data, rows, cols).unwrap();
                        matvec(&ctx, &mw, &xs[..cols], &mut y, &mut scratch).unwrap();
                        for r in 0..rows {
                            assert!((y[r] - y_expected[r]).abs() < 1e-4, "Q8_0 dispatch {r}");
                        }
                        let mut y2 = vec![0.0f32; batch * rows];
                        unsafe {
                            x86::gemm_q8_0_q8_0_avx2(
                                blocks,
                                &q8,
                                nb,
                                rows,
                                batch,
                                y2.as_mut_ptr(),
                                rows,
                            );
                        }
                        for i in 0..y2.len() {
                            assert!((y2[i] - y_expected[i]).abs() < 1e-4, "Q8_0 avx2 gemm {i}");
                        }
                        if x86::avx512f_bw_available() {
                            let mut y3 = vec![0.0f32; batch * rows];
                            unsafe {
                                x86::gemm_q8_0_q8_0_avx512(
                                    blocks,
                                    &q8,
                                    nb,
                                    rows,
                                    batch,
                                    y3.as_mut_ptr(),
                                    rows,
                                );
                            }
                            for i in 0..y3.len() {
                                assert!(
                                    (y3[i] - y_expected[i]).abs() < 1e-4,
                                    "Q8_0 avx512 gemm {i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_packed_gemv_variants_match_scalar() {
        use crate::x86;
        if !x86::avx2_fma_available() {
            return;
        }
        let mut rng = 0x77aa_55cc_33ee_1199u64;
        let cols = 512usize;
        let nb = cols / QK_K;
        let rows = 16usize;
        let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.3)).collect();
        let mut q8 = vec![BlockQ8_K::default(); nb];
        scalar::quantize_row_q8_k(&x, &mut q8);
        let mut data4 = Vec::new();
        let mut data6 = Vec::new();
        for _ in 0..rows {
            data4.extend_from_slice(&build_row(TensorType::Q4_K, cols, &mut rng).0);
            data6.extend_from_slice(&build_row(TensorType::Q6_K, cols, &mut rng).0);
        }
        let rb4 = TensorType::Q4_K.row_bytes(cols).unwrap();
        let rb6 = TensorType::Q6_K.row_bytes(cols).unwrap();
        let mut ref4 = vec![0.0f32; rows];
        for (r, v) in ref4.iter_mut().enumerate() {
            let row: &[BlockQ4_K] = bytemuck::cast_slice(&data4[r * rb4..(r + 1) * rb4]);
            *v = scalar::dot_q4_k_q8_k(row, &q8);
        }
        let mut ref6 = vec![0.0f32; rows];
        for (r, v) in ref6.iter_mut().enumerate() {
            let row: &[BlockQ6_K] = bytemuck::cast_slice(&data6[r * rb6..(r + 1) * rb6]);
            *v = scalar::dot_q6_k_q8_k(row, &q8);
        }
        let check = |label: &str, out: &[f32], reference: &[f32]| {
            let maxdiff = out
                .iter()
                .zip(reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(maxdiff < 1e-3, "{label} maxdiff {maxdiff:e}");
        };
        let mut out4 = vec![0.0f32; rows];
        let p4 = x86_packed::pack_q4(&data4, rows, cols).unwrap();
        if raw_k_vnni_available() {
            unsafe { x86_packed::gemv_q4(&p4, nb, &q8, &mut out4) };
            check("Q4 VNNI", &out4, &ref4);
            let p6 = x86_packed::pack_q6(&data6, rows, cols).unwrap();
            let mut out6 = vec![0.0f32; rows];
            unsafe { x86_packed::gemv_q6(&p6, nb, &q8, &mut out6) };
            check("Q6 VNNI512", &out6, &ref6);
            if is_x86_feature_detected!("avx512vl") {
                let p6c = x86_packed::pack_q6_amd(&data6, rows, cols).unwrap();
                let mut outc = vec![0.0f32; rows];
                unsafe { x86_packed::gemv_q6_vnni256_compact(&p6c, nb, &q8, &mut outc) };
                check("Q6 VNNI256 compact", &outc, &ref6);
            }
        }
        let p4s = x86_packed::pack_q4_avx2(&data4, rows, cols).unwrap();
        out4.fill(0.0);
        unsafe { x86_packed::gemv_q4_avx2(&p4s, nb, &q8, &mut out4) };
        check("Q4 AVX2 split", &out4, &ref4);
        let x2: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng, 1.1)).collect();
        let mut q8b = vec![BlockQ8_K::default(); nb];
        scalar::quantize_row_q8_k(&x2, &mut q8b);
        let mut ref4b = vec![0.0f32; rows];
        for (r, v) in ref4b.iter_mut().enumerate() {
            let row: &[BlockQ4_K] = bytemuck::cast_slice(&data4[r * rb4..(r + 1) * rb4]);
            *v = scalar::dot_q4_k_q8_k(row, &q8b);
        }
        let mut out4b = vec![0.0f32; rows];
        unsafe { x86_packed::gemv_q4_avx2(&p4s, nb, &q8b, &mut out4b) };
        check("Q4 AVX2 split B", &out4b, &ref4b);
        let (mut out4p0, mut out4p1) = (vec![0.0f32; rows], vec![0.0f32; rows]);
        unsafe {
            x86_packed::gemv_q4_avx2_pair(&p4s, nb, &q8, &q8b, &mut out4p0, &mut out4p1);
        }
        check("Q4 AVX2 pair A", &out4p0, &ref4);
        check("Q4 AVX2 pair B", &out4p1, &ref4b);
        assert_eq!(out4p0, out4);
        assert_eq!(out4p1, out4b);
        let p6 = x86_packed::pack_q6(&data6, rows, cols).unwrap();
        let mut out6 = vec![0.0f32; rows];
        unsafe { x86_packed::gemv_q6_avx2(&p6, nb, &q8, &mut out6) };
        check("Q6 AVX2 packed", &out6, &ref6);
        let p6c = x86_packed::pack_q6_amd(&data6, rows, cols).unwrap();
        out6.fill(0.0);
        unsafe { x86_packed::gemv_q6_avx2_compact(&p6c, nb, &q8, &mut out6) };
        check("Q6 AVX2 compact", &out6, &ref6);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_prefill_tiles_match_scalar() {
        use crate::x86;
        if !x86::avx2_fma_available() {
            return;
        }
        let mut rng = 0x9182_7364_5a4b_3c2du64;
        let cols = 512usize;
        let rows = 11usize;
        let max_batch = 21usize;
        let all: Vec<f32> = (0..max_batch * cols).map(|_| rand_f32(&mut rng, 1.4)).collect();
        let ctx = ComputeContext::new(KernelBackend::Auto, 2).unwrap();
        let scalar_ctx = ComputeContext::new(KernelBackend::Scalar, 1).unwrap();
        for ty in [TensorType::Q4_K, TensorType::Q6_K] {
            let mut bytes = Vec::new();
            for _ in 0..rows {
                bytes.extend_from_slice(&build_row(ty, cols, &mut rng).0);
            }
            let mw = MatWeight::new(ty, &bytes, rows, cols).unwrap();
            let mut scratch = QuantScratch::new(cols, max_batch);
            let mut reference = vec![0.0f32; rows * max_batch];
            for t in 0..max_batch {
                let x = &all[t * cols..(t + 1) * cols];
                matvec(
                    &scalar_ctx,
                    &mw,
                    x,
                    &mut reference[t * rows..(t + 1) * rows],
                    &mut scratch,
                )
                .unwrap();
            }
            for batch in [5usize, 8, 16, 21] {
                let x = &all[..batch * cols];
                let mut out = vec![f32::NAN; rows * batch];
                matmul_multi(&ctx, &[mw], x, batch, &mut [&mut out], &mut scratch).unwrap();
                for (i, &v) in out.iter().enumerate() {
                    assert!(
                        (v - reference[i]).abs() < 1e-4,
                        "{ty:?} batch={batch} index={i}: {v} vs {}",
                        reference[i]
                    );
                }
            }
            // Exercise the AVX2 tile-8 kernels directly on every x86 host,
            // including VNNI machines that normally select the 512-bit tiles.
            let nb = cols / QK_K;
            let mut q8_tokens = vec![BlockQ8_K::default(); 8 * nb];
            for t in 0..8 {
                scalar::quantize_row_q8_k(
                    &all[t * cols..(t + 1) * cols],
                    &mut q8_tokens[t * nb..(t + 1) * nb],
                );
            }
            let mut tiles8: Vec<x86_tiles::Tile8> = vec![bytemuck::Zeroable::zeroed(); nb];
            x86_tiles::pack8(&q8_tokens, nb, 8, &mut tiles8);
            let mut out8 = vec![0.0f32; rows * 8];
            match ty {
                TensorType::Q4_K => unsafe {
                    let blocks: &[BlockQ4_K] = bytemuck::cast_slice(&bytes);
                    x86_tiles::q4_avx2(blocks, &tiles8, nb, rows, out8.as_mut_ptr(), rows);
                },
                TensorType::Q6_K => unsafe {
                    let blocks: &[BlockQ6_K] = bytemuck::cast_slice(&bytes);
                    x86_tiles::q6_avx2(blocks, &tiles8, nb, rows, out8.as_mut_ptr(), rows);
                },
                _ => unreachable!(),
            }
            for t in 0..8 {
                for r in 0..rows {
                    let v = out8[t * rows + r];
                    let want = reference[t * rows + r];
                    assert!(
                        (v - want).abs() < 1e-4,
                        "{ty:?} avx2 tile t={t} r={r}: {v} vs {want}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_avx2_tile_extreme_accumulation_matches_scalar() {
        use crate::x86;
        if !x86::avx2_fma_available() {
            return;
        }
        let cols = 256usize;
        let nb = cols / QK_K;
        let rows = 11usize;
        let mut q8_tokens = vec![BlockQ8_K::default(); 8 * nb];
        for t in 0..8 {
            for b in 0..nb {
                let yb = &mut q8_tokens[t * nb + b];
                yb.d = 0.01 + 0.001 * t as f32;
                let fill = if t % 2 == 0 { 127i8 } else { -128i8 };
                yb.qs.fill(fill);
                yb.bsums.fill(16 * fill as i16);
            }
        }
        let mut tiles: Vec<x86_tiles::Tile8> = vec![bytemuck::Zeroable::zeroed(); nb];
        x86_tiles::pack8(&q8_tokens, nb, 8, &mut tiles);

        // Q4_K: maximum nibbles and non-zero scales force the worst-case
        // 16-bit partial sum for each 32-weight sub-block.
        let mut blocks4 = vec![
            BlockQ4_K {
                d: 0x3c00,
                dmin: 0x3c00,
                scales: [63u8; 12],
                qs: [0xffu8; 128],
            };
            rows * nb
        ];
        for (i, blk) in blocks4.iter_mut().enumerate() {
            blk.d = f32_to_f16(0.005 + 0.0002 * i as f32);
            blk.dmin = f32_to_f16(0.004 + 0.0001 * i as f32);
        }
        let mut out4 = vec![0.0f32; rows * 8];
        unsafe {
            x86_tiles::q4_avx2(&blocks4, &tiles, nb, rows, out4.as_mut_ptr(), rows);
        }
        for t in 0..8 {
            let y = &q8_tokens[t * nb..(t + 1) * nb];
            for r in 0..rows {
                let row = &blocks4[r * nb..(r + 1) * nb];
                let want = scalar::dot_q4_k_q8_k(row, y);
                let got = out4[t * rows + r];
                assert!(
                    (got - want).abs() <= 2e-3 * (1.0 + want.abs()),
                    "extreme Q4 AVX2 tile t={t} r={r}: {got} vs scalar {want}"
                );
            }
        }

        // Q6_K: maximum 6-bit codes and scales exercise the paired i16
        // accumulation edge (2 dwords x 2 products x 63 x 128 = 32256).
        let mut blocks6 = vec![
            BlockQ6_K {
                ql: [0xffu8; 128],
                qh: [0xffu8; 64],
                scales: [127i8; 16],
                d: 0x3c00,
            };
            rows * nb
        ];
        for (i, blk) in blocks6.iter_mut().enumerate() {
            blk.d = f32_to_f16(0.0005 + 0.00002 * i as f32);
        }
        let mut out6 = vec![0.0f32; rows * 8];
        unsafe {
            x86_tiles::q6_avx2(&blocks6, &tiles, nb, rows, out6.as_mut_ptr(), rows);
        }
        for t in 0..8 {
            let y = &q8_tokens[t * nb..(t + 1) * nb];
            for r in 0..rows {
                let row = &blocks6[r * nb..(r + 1) * nb];
                let want = scalar::dot_q6_k_q8_k(row, y);
                let got = out6[t * rows + r];
                assert!(
                    (got - want).abs() <= 2e-3 * (1.0 + want.abs()),
                    "extreme Q6 AVX2 tile t={t} r={r}: {got} vs scalar {want}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn benchmark_avx2_q4_prefill_tiles() {
        use std::time::Instant;
        if !x86::avx2_fma_available() {
            eprintln!("AVX2 unavailable; skipping AVX2 Q4 prefill tile benchmark");
            return;
        }
        let cols = 1536usize;
        let nb = cols / QK_K;
        let rows = 3072usize;
        let batch = 16usize;
        let groups = batch / 8;
        let mut rng = 0x7763_2026_1229_a5c3u64;
        let mut q8_tokens = vec![BlockQ8_K::default(); batch * nb];
        for t in 0..batch {
            let x: Vec<f32> = (0..cols)
                .map(|i| {
                    rand_f32(&mut rng, 1.5)
                        * ((i % 17) as f32 / 17.0 + 0.2 + 0.013 * t as f32)
                })
                .collect();
            scalar::quantize_row_q8_k(&x, &mut q8_tokens[t * nb..(t + 1) * nb]);
        }
        let mut data = Vec::new();
        for _ in 0..rows {
            data.extend_from_slice(&build_row(TensorType::Q4_K, cols, &mut rng).0);
        }
        let blocks: &[BlockQ4_K] = bytemuck::cast_slice(&data);
        let mut tiles: Vec<x86_tiles::Tile8> =
            vec![bytemuck::Zeroable::zeroed(); groups * nb];
        x86_tiles::pack8(&q8_tokens, nb, batch, &mut tiles);
        let mut out_tile = vec![0.0f32; rows * batch];
        unsafe {
            x86_tiles::q4_avx2(blocks, &tiles, nb, rows, out_tile.as_mut_ptr(), rows);
        }
        // Tail A/B: 4 tokens via four single-token GEMVs versus two paired GEMVs.
        let packed = x86_packed::pack_q4_avx2(&data, rows, cols).unwrap();
        let mut tail_single = vec![0.0f32; rows * 4];
        let mut tail_pair = vec![0.0f32; rows * 4];
        for t in 0..4 {
            unsafe {
                x86_packed::gemv_q4_avx2(
                    &packed,
                    nb,
                    &q8_tokens[t * nb..(t + 1) * nb],
                    &mut tail_single[t * rows..(t + 1) * rows],
                );
            }
        }
        for pair in 0..2 {
            let t = pair * 2;
            unsafe {
                let (lo, hi) = tail_pair.split_at_mut((t + 1) * rows);
                x86_packed::gemv_q4_avx2_pair(
                    &packed,
                    nb,
                    &q8_tokens[t * nb..(t + 1) * nb],
                    &q8_tokens[(t + 1) * nb..(t + 2) * nb],
                    &mut lo[t * rows..],
                    &mut hi[..rows],
                );
            }
        }
        let tail_maxdiff = tail_single
            .iter()
            .zip(&tail_pair)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(tail_maxdiff, 0.0, "paired Q4 tail differs from single GEMV");
        let mut tile_ns = Vec::new();
        let mut single_ns = Vec::new();
        let mut pair_ns = Vec::new();
        fn time_one(f: &mut dyn FnMut()) -> f64 {
            let t = Instant::now();
            f();
            t.elapsed().as_nanos() as f64
        }
        for _ in 0..12 {
            tile_ns.push(time_one(&mut || unsafe {
                x86_tiles::q4_avx2(blocks, &tiles, nb, rows, out_tile.as_mut_ptr(), rows);
                std::hint::black_box(&out_tile);
            }));
            single_ns.push(time_one(&mut || unsafe {
                for t in 0..4 {
                    x86_packed::gemv_q4_avx2(
                        &packed,
                        nb,
                        &q8_tokens[t * nb..(t + 1) * nb],
                        &mut tail_single[t * rows..(t + 1) * rows],
                    );
                }
                std::hint::black_box(&tail_single);
            }));
            pair_ns.push(time_one(&mut || unsafe {
                for pair in 0..2 {
                    let t = pair * 2;
                    let (lo, hi) = tail_pair.split_at_mut((t + 1) * rows);
                    x86_packed::gemv_q4_avx2_pair(
                        &packed,
                        nb,
                        &q8_tokens[t * nb..(t + 1) * nb],
                        &q8_tokens[(t + 1) * nb..(t + 2) * nb],
                        &mut lo[t * rows..],
                        &mut hi[..rows],
                    );
                }
                std::hint::black_box(&tail_pair);
            }));
        }
        for v in [&mut tile_ns, &mut single_ns, &mut pair_ns] {
            v.sort_by(|a, b| a.total_cmp(b));
        }
        let tile_ms = tile_ns[6] / 1e6;
        let single_ms = single_ns[6] / 1e6;
        let pair_ms = pair_ns[6] / 1e6;
        let macs = rows as f64 * cols as f64 * batch as f64;
        eprintln!(
            "AVX2 Q4_K tile prefill {batch}x{rows}x{cols}: {tile_ms:.3} ms ({:.1} GFLOP/s); 4-token packed tail single {single_ms:.3} ms vs paired {pair_ms:.3} ms ({:.3}x), maxdiff=0",
            2.0 * macs / (tile_ms * 1e6),
            single_ms / pair_ms,
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_multitile_q4_tiles_match_scalar() {
        use crate::x86;
        if !x86::avx2_fma_available() {
            return;
        }
        let mut rng = 0x7135_a9c1_4e82_d6f0u64;
        let cols = 512usize;
        let nb = cols / QK_K;
        let rows = 12usize;
        let max_batch = 32usize;
        let mut q8_tokens = vec![BlockQ8_K::default(); max_batch * nb];
        for t in 0..max_batch {
            let x: Vec<f32> = (0..cols)
                .map(|i| rand_f32(&mut rng, 1.25) * (1.0 + 0.01 * (i % 13) as f32))
                .collect();
            scalar::quantize_row_q8_k(&x, &mut q8_tokens[t * nb..(t + 1) * nb]);
        }
        let mut data = Vec::new();
        for _ in 0..rows {
            data.extend_from_slice(&build_row(TensorType::Q4_K, cols, &mut rng).0);
        }
        let blocks: &[BlockQ4_K] = bytemuck::cast_slice(&data);
        let check = |label: &str, out: &[f32], batch: usize| {
            for t in 0..batch {
                let y = &q8_tokens[t * nb..(t + 1) * nb];
                for r in 0..rows {
                    let want = scalar::dot_q4_k_q8_k(&blocks[r * nb..(r + 1) * nb], y);
                    let got = out[t * rows + r];
                    assert!(
                        (got - want).abs() <= 1e-4,
                        "{label} batch={batch} t={t} r={r}: {got} vs {want}"
                    );
                }
            }
        };
        for &batch in &[8usize, 16, 32] {
            let mut tiles8: Vec<x86_tiles::Tile8> =
                vec![bytemuck::Zeroable::zeroed(); (batch / 8) * nb];
            x86_tiles::pack8(&q8_tokens, nb, batch, &mut tiles8);
            let mut out = vec![0.0f32; rows * batch];
            unsafe {
                x86_tiles::q4_avx2(blocks, &tiles8, nb, rows, out.as_mut_ptr(), rows);
            }
            check("AVX2", &out, batch);
        }
        if raw_k_vnni_available() {
            for &batch in &[16usize, 32] {
                let mut tiles: Vec<x86_tiles::Tile> =
                    vec![bytemuck::Zeroable::zeroed(); (batch / 16) * nb];
                x86_tiles::pack(&q8_tokens, nb, &mut tiles);
                let mut out = vec![0.0f32; rows * batch];
                unsafe {
                    x86_tiles::q4(blocks, &tiles, nb, rows, out.as_mut_ptr(), rows, &[]);
                }
                check("VNNI", &out, batch);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn benchmark_q4_multitile_prefill() {
        use std::time::Instant;
        if !x86::avx2_fma_available() {
            eprintln!("AVX2 unavailable; skipping Q4 multi-tile benchmark");
            return;
        }
        fn checksum(out: &[f32]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for v in out {
                h ^= v.to_bits() as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }
        let max_batch = 32usize;
        for (shape, rows, cols) in [("gate_up", 8960usize, 1536usize), ("down", 1536usize, 8960usize)] {
            let nb = cols / QK_K;
            let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ rows as u64 ^ ((cols as u64) << 32);
            let mut data = Vec::new();
            for _ in 0..rows {
                data.extend_from_slice(&build_row(TensorType::Q4_K, cols, &mut rng).0);
            }
            let blocks: &[BlockQ4_K] = bytemuck::cast_slice(&data);
            let mut q8_tokens = vec![BlockQ8_K::default(); max_batch * nb];
            for t in 0..max_batch {
                let x: Vec<f32> = (0..cols)
                    .map(|i| rand_f32(&mut rng, 1.4) * (1.0 + 0.013 * t as f32) * (0.9 + 0.02 * (i % 7) as f32))
                    .collect();
                scalar::quantize_row_q8_k(&x, &mut q8_tokens[t * nb..(t + 1) * nb]);
            }
            for &batch in &[32usize, 16, 8] {
                let mut tiles8: Vec<x86_tiles::Tile8> =
                    vec![bytemuck::Zeroable::zeroed(); (batch / 8) * nb];
                x86_tiles::pack8(&q8_tokens, nb, batch, &mut tiles8);
                let mut out = vec![0.0f32; rows * batch];
                unsafe {
                    x86_tiles::q4_avx2(blocks, &tiles8, nb, rows, out.as_mut_ptr(), rows);
                }
                let mut times = Vec::new();
                for _ in 0..5 {
                    let t = Instant::now();
                    unsafe {
                        x86_tiles::q4_avx2(blocks, &tiles8, nb, rows, out.as_mut_ptr(), rows);
                    }
                    std::hint::black_box(&out);
                    times.push(t.elapsed().as_secs_f64());
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let ms = times[2] * 1e3;
                let gflops = 2.0 * rows as f64 * cols as f64 * batch as f64 / (ms * 1e6);
                eprintln!(
                    "Q4BENCH kernel=avx2 shape={shape} rows={rows} cols={cols} batch={batch} ms={ms:.3} gflops={gflops:.1} checksum={:016x}",
                    checksum(&out)
                );
            }
            if raw_k_vnni_available() {
                for &batch in &[32usize, 16] {
                    let mut tiles: Vec<x86_tiles::Tile> =
                        vec![bytemuck::Zeroable::zeroed(); (batch / 16) * nb];
                    x86_tiles::pack(&q8_tokens, nb, &mut tiles);
                    let mut out = vec![0.0f32; rows * batch];
                    unsafe {
                        x86_tiles::q4(blocks, &tiles, nb, rows, out.as_mut_ptr(), rows, &[]);
                    }
                    let mut times = Vec::new();
                    for _ in 0..5 {
                        let t = Instant::now();
                        unsafe {
                            x86_tiles::q4(blocks, &tiles, nb, rows, out.as_mut_ptr(), rows, &[]);
                        }
                        std::hint::black_box(&out);
                        times.push(t.elapsed().as_secs_f64());
                    }
                    times.sort_by(|a, b| a.total_cmp(b));
                    let ms = times[2] * 1e3;
                    let gflops = 2.0 * rows as f64 * cols as f64 * batch as f64 / (ms * 1e6);
                    eprintln!(
                        "Q4BENCH kernel=vnni shape={shape} rows={rows} cols={cols} batch={batch} ms={ms:.3} gflops={gflops:.1} checksum={:016x}",
                        checksum(&out)
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn benchmark_amx_kernels() {
        use std::time::Instant;
        if !x86_amx::available() {
            eprintln!("AMX unavailable; skipping AMX kernel benchmark");
            return;
        }
        let cols = 1536usize;
        let nb = cols / QK_K;
        let rows = 3072usize;
        let mut rng = 0x71c3_5f2a_9d4b_2222u64;
        let mut q8 = vec![BlockQ8_K::default(); nb * 21];
        for t in 0..21 {
            let xt: Vec<f32> = (0..cols)
                .map(|i| rand_f32(&mut rng, 1.5) * ((i % 17) as f32 / 17.0 + 0.2 + 0.013 * t as f32))
                .collect();
            scalar::quantize_row_q8_k(&xt, &mut q8[t * nb..(t + 1) * nb]);
        }
        let astage = x86_amx::staged_a_bytes(21, cols);
        let mut abuf = zeroed_vec::<x86_amx::AmxBytes>(astage / 64, "AMX bench A").unwrap();
        let abytes: &mut [u8] = bytemuck::cast_slice_mut(&mut abuf);
        for ty in [TensorType::Q4_K, TensorType::Q6_K] {
            let mut data = Vec::new();
            for _ in 0..rows {
                data.extend_from_slice(&build_row(ty, cols, &mut rng).0);
            }
            let raw_bytes = data.len();
            let tp = Instant::now();
            let packed = if ty == TensorType::Q4_K {
                x86_amx::pack_q4(&data, rows, cols).unwrap()
            } else {
                x86_amx::pack_q6(&data, rows, cols).unwrap()
            };
            let pack_ms = tp.elapsed().as_secs_f64() * 1e3;
            unsafe { x86_amx::stage_a(ty, &q8, nb, 21, &mut abytes[..astage]) };
            let mut out = vec![0.0f32; rows * 21];
            let t = Instant::now();
            for _ in 0..8 {
                unsafe {
                    if ty == TensorType::Q4_K {
                        x86_amx::gemm_q4(packed.as_bytes(), &abytes[..astage], &q8, nb, 21, rows, out.as_mut_ptr(), rows);
                    } else {
                        x86_amx::gemm_q6(packed.as_bytes(), &abytes[..astage], &q8, nb, 21, rows, out.as_mut_ptr(), rows);
                    }
                }
                std::hint::black_box(&out);
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / 8.0;
            let gflop = 2.0 * rows as f64 * cols as f64 * 21.0 / (ms * 1e6);
            eprintln!(
                "AMX {ty:?} 21x{rows}x{cols}: {ms:.3} ms ({gflop:.1} GFLOP/s), raw {raw_bytes} B -> packed {} B ({:.2}x), pack {pack_ms:.1} ms",
                packed.len(),
                packed.len() as f64 / raw_bytes as f64
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn benchmark_vnni_kernels() {
        use std::time::Instant;
        let cols = 1536usize;
        let nb = cols / QK_K;
        let rows = 3072usize;
        let mut rng = 0x29f2_1e0a_bbe7_1111u64;
        let x: Vec<f32> = (0..cols)
            .map(|i| rand_f32(&mut rng, 1.5) * ((i % 17) as f32 / 17.0 + 0.2))
            .collect();
        let mut q8 = vec![BlockQ8_K::default(); nb];
        scalar::quantize_row_q8_k(&x, &mut q8);
        let mut data4 = Vec::new();
        let mut data6 = Vec::new();
        for _ in 0..rows {
            data4.extend_from_slice(&build_row(TensorType::Q4_K, cols, &mut rng).0);
            data6.extend_from_slice(&build_row(TensorType::Q6_K, cols, &mut rng).0);
        }
        let rb4 = TensorType::Q4_K.row_bytes(cols).unwrap();
        let rb6 = TensorType::Q6_K.row_bytes(cols).unwrap();
        let mut ref4 = vec![0.0f32; rows];
        for (r, v) in ref4.iter_mut().enumerate() {
            let row: &[BlockQ4_K] = bytemuck::cast_slice(&data4[r * rb4..(r + 1) * rb4]);
            *v = scalar::dot_q4_k_q8_k(row, &q8);
        }
        let mut ref6 = vec![0.0f32; rows];
        for (r, v) in ref6.iter_mut().enumerate() {
            let row: &[BlockQ6_K] = bytemuck::cast_slice(&data6[r * rb6..(r + 1) * rb6]);
            *v = scalar::dot_q6_k_q8_k(row, &q8);
        }
        let bytes4 = rows * rb4;
        let bytes6 = rows * rb6;
        let bench = |label: &str, bytes: usize, out: &mut [f32], reference: &[f32], f: &dyn Fn(&mut [f32])| {
            let t = Instant::now();
            for _ in 0..16 {
                f(out);
                std::hint::black_box(&*out);
            }
            let secs = t.elapsed().as_secs_f64() / 16.0;
            let maxdiff = out
                .iter()
                .zip(reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "{label} {rows}x{cols}: {:.3} ms ({:.1} GB/s), maxdiff={maxdiff:e}",
                secs * 1e3,
                bytes as f64 / secs / 1e9
            );
            assert!(maxdiff < 1e-3, "{label} maxdiff {maxdiff:e}");
        };

        let mut out = vec![0.0f32; rows];
        if raw_k_vnni_available() {
            let p4 = x86_packed::pack_q4(&data4, rows, cols).unwrap();
            bench("Q4_K VNNI packed8 GEMV", bytes4, &mut out, &ref4, &|o| unsafe {
                x86_packed::gemv_q4(&p4, nb, &q8, o);
            });
            let p4a = x86_packed::pack_q4_avx2(&data4, rows, cols).unwrap();
            out.fill(0.0);
            bench("Q4_K AVX2 split GEMV", bytes4, &mut out, &ref4, &|o| unsafe {
                x86_packed::gemv_q4_avx2(&p4a, nb, &q8, o);
            });
            let p6 = x86_packed::pack_q6(&data6, rows, cols).unwrap();
            out.fill(0.0);
            bench("Q6_K VNNI512 packed8 GEMV", bytes6, &mut out, &ref6, &|o| unsafe {
                x86_packed::gemv_q6(&p6, nb, &q8, o);
            });
            let p6c = x86_packed::pack_q6_amd(&data6, rows, cols).unwrap();
            out.fill(0.0);
            bench("Q6_K VNNI256 compact GEMV", bytes6, &mut out, &ref6, &|o| unsafe {
                x86_packed::gemv_q6_vnni256_compact(&p6c, nb, &q8, o);
            });
            out.fill(0.0);
            bench("Q6_K AVX2 compact GEMV", bytes6, &mut out, &ref6, &|o| unsafe {
                x86_packed::gemv_q6_avx2_compact(&p6c, nb, &q8, o);
            });
        } else if x86::avx2_fma_available() {
            let p4 = x86_packed::pack_q4_avx2(&data4, rows, cols).unwrap();
            bench("Q4_K AVX2 split GEMV", bytes4, &mut out, &ref4, &|o| unsafe {
                x86_packed::gemv_q4_avx2(&p4, nb, &q8, o);
            });
            let p6 = x86_packed::pack_q6(&data6, rows, cols).unwrap();
            out.fill(0.0);
            bench("Q6_K AVX2 packed8 GEMV", bytes6, &mut out, &ref6, &|o| unsafe {
                x86_packed::gemv_q6_avx2(&p6, nb, &q8, o);
            });
            let p6c = x86_packed::pack_q6_amd(&data6, rows, cols).unwrap();
            out.fill(0.0);
            bench("Q6_K AVX2 compact GEMV", bytes6, &mut out, &ref6, &|o| unsafe {
                x86_packed::gemv_q6_avx2_compact(&p6c, nb, &q8, o);
            });
        } else {
            eprintln!("no AVX-512 VNNI or AVX2; skipping kernel benchmark");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_ops_accuracy() {
        if !x86::avx2_fma_available() {
            eprintln!("x86 ops: AVX2 unavailable; skipping accuracy test");
            return;
        }
        fn same_bits(label: &str, got: &[f32], want: &[f32]) {
            assert_eq!(got.len(), want.len(), "{label} length");
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{label}[{i}]: {g:?} ({:#x}) vs {w:?} ({:#x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }
        }
        // Rust arithmetic does not guarantee a NaN sign or payload. Only
        // canonicalize NaNs in arithmetic edge cases, never in F16 conversion.
        fn same_arithmetic(label: &str, got: &[f32], want: &[f32]) {
            let canonical = |xs: &[f32]| {
                xs.iter().map(|&x| if x.is_nan() { f32::NAN } else { x }).collect::<Vec<_>>()
            };
            same_bits(label, &canonical(got), &canonical(want));
        }
        let mut rng = 0x1357_9bdf_2468_ace0u64;
        let scalar = ComputeContext::new(KernelBackend::Scalar, 1).unwrap();
        let simd = ComputeContext::new(KernelBackend::Neon, 1).unwrap();
        let avx512 = x86::avx512f_bw_available();
        let lens = [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65];
        for &n in &lens {
            let a: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng, 1.5)).collect();
            let b: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng, 1.5)).collect();
            let want = scalar::dot_f32(&a, &b);
            assert_eq!(dot_f32(&simd, &a, &b).to_bits(), want.to_bits(), "dot {n}");
            if avx512 {
                let g = unsafe { x86_ops::dot_f32_avx2(&a, &b) };
                assert_eq!(g.to_bits(), want.to_bits(), "dot avx2 {n}");
            }
            let mut ds = a.clone();
            let mut dg = a.clone();
            vec_add_inplace(&scalar, &mut ds, &b);
            vec_add_inplace(&simd, &mut dg, &b);
            same_bits("vec_add", &dg, &ds);
            if avx512 {
                let mut da = a.clone();
                unsafe { x86_ops::vec_add_inplace_avx2(&mut da, &b) };
                same_bits("vec_add avx2", &da, &ds);
            }
            if n > 0 {
                let w: Vec<f32> = (0..n).map(|_| 0.5 + rand_f32(&mut rng, 0.5).abs()).collect();
                let mut os = vec![0.0f32; n];
                let mut og = vec![0.0f32; n];
                rmsnorm(&scalar, &a, &w, &mut os, 1e-5);
                rmsnorm(&simd, &a, &w, &mut og, 1e-5);
                same_bits("rmsnorm", &og, &os);
                if avx512 {
                    let mut oa = vec![0.0f32; n];
                    unsafe { x86_ops::rmsnorm_avx2(&a, &w, &mut oa, 1e-5) };
                    same_bits("rmsnorm avx2", &oa, &os);
                }
                let mut ss: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng, 12.0)).collect();
                let mut sg = ss.clone();
                softmax(&scalar, &mut ss);
                softmax(&simd, &mut sg);
                same_bits("softmax", &sg, &ss);
                if avx512 {
                    let mut av: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng, 12.0)).collect();
                    let mut a2 = av.clone();
                    scalar::softmax(&mut a2);
                    unsafe { x86_ops::softmax_avx2(&mut av) };
                    same_bits("softmax avx2", &av, &a2);
                }
            }
            let up: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng, 2.0)).collect();
            let mut gs = a.clone();
            let mut gg = a.clone();
            silu_mul(&scalar, &mut gs, &up);
            silu_mul(&simd, &mut gg, &up);
            same_bits("silu_mul", &gg, &gs);
            if avx512 {
                let mut ga = a.clone();
                unsafe { x86_ops::silu_mul_avx2(&mut ga, &up, false) };
                same_bits("silu_mul avx2", &ga, &gs);
            }
        }
        // Adversarial values around exp/stability and signed-zero/NaN edges.
        let adv = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            1e38,
            -1e38,
            88.0,
            -88.0,
            100.0,
            -100.0,
            1.0,
            -1.0,
            1e-30,
            -1e-30,
            f32::from_bits(0x7fa0_1234),
        ];
        for start in [0usize, 1, 2, 3] {
            let gate = &adv[start..];
            let up: Vec<f32> = (0..gate.len())
                .map(|i| rand_f32(&mut rng, 1.25) + i as f32 * 0.03)
                .collect();
            let mut gs = gate.to_vec();
            let mut gg = gate.to_vec();
            silu_mul(&scalar, &mut gs, &up);
            silu_mul(&simd, &mut gg, &up);
            same_arithmetic("silu adversarial", &gg, &gs);
            if avx512 {
                let mut ga = gate.to_vec();
                unsafe { x86_ops::silu_mul_avx2(&mut ga, &up, false) };
                same_arithmetic("silu adversarial avx2", &ga, &gs);
            }
            let mut ss = gate.to_vec();
            let mut sg = gate.to_vec();
            softmax(&scalar, &mut ss);
            softmax(&simd, &mut sg);
            same_arithmetic("softmax adversarial", &sg, &ss);
            if avx512 {
                let mut sa = gate.to_vec();
                unsafe { x86_ops::softmax_avx2(&mut sa) };
                same_arithmetic("softmax adversarial avx2", &sa, &ss);
            }
        }
        for &dim in &[1usize, 3, 7, 8, 9, 15, 16, 17, 32, 33] {
            let n_vec = 9usize;
            let ws: Vec<f32> = (0..n_vec).map(|_| rand_f32(&mut rng, 1.0)).collect();
            let v: Vec<f32> = (0..n_vec * dim).map(|_| rand_f32(&mut rng, 1.0)).collect();
            let mut os = vec![0.0f32; dim];
            let mut og = vec![0.0f32; dim];
            weighted_sum(&scalar, &ws, &v, &mut os, n_vec, dim);
            weighted_sum(&simd, &ws, &v, &mut og, n_vec, dim);
            same_bits("weighted_sum", &og, &os);
            if avx512 {
                let mut oa = vec![0.0f32; dim];
                unsafe { x86_ops::weighted_sum_avx2(&ws, &v, &mut oa, n_vec, dim) };
                same_bits("weighted_sum avx2", &oa, &os);
            }
        }
        // F16C conversion must match scalar f16_to_f32 for every bit pattern.
        if is_x86_feature_detected!("f16c") {
            let all_u16: Vec<u16> = (0..=u16::MAX).collect();
            let mut f16_ref = vec![0.0f32; all_u16.len()];
            dequantize_f16(&all_u16, &mut f16_ref);
            let mut f16_got = vec![0.0f32; all_u16.len()];
            unsafe { x86_ops::dequantize_f16(&all_u16, &mut f16_got) };
            same_bits("dequantize_f16", &f16_got, &f16_ref);
            for &n in &[1usize, 7, 8, 9, 15, 16, 17, 19] {
                let src = &all_u16[..n];
                let mut want = vec![0.0f32; n];
                dequantize_f16(src, &mut want);
                let mut got = vec![0.0f32; n];
                unsafe { x86_ops::dequantize_f16(src, &mut got) };
                same_bits("dequantize_f16 tail", &got, &want);
            }
        }
        // RoPE both layouts including partial SIMD tails.
        for layout in [RopeLayout::Adjacent, RopeLayout::NeoX] {
            for rope_dim in [12usize, 16, 32] {
                let hd = 48usize;
                let n_heads = 2usize;
                let base: Vec<f32> = (0..n_heads * hd).map(|_| rand_f32(&mut rng, 1.5)).collect();
                let cos: Vec<f32> = (0..rope_dim / 2).map(|i| (i as f32 * 0.1).cos()).collect();
                let sin: Vec<f32> = (0..rope_dim / 2).map(|i| (i as f32 * 0.1).sin()).collect();
                let mut want = base.clone();
                let mut got = base.clone();
                rope(&scalar, layout, &mut want, n_heads, hd, rope_dim, &cos, &sin);
                rope(&simd, layout, &mut got, n_heads, hd, rope_dim, &cos, &sin);
                same_bits("rope", &got, &want);
                if avx512 {
                    let mut g = base.clone();
                    unsafe { x86_ops::rope_avx2(layout, &mut g, n_heads, hd, rope_dim, &cos, &sin) };
                    same_bits("rope avx2", &g, &want);
                }
            }
        }
    }

    #[test]
    fn online_attention_matches_materialized_scores() {
        let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
        let mut rng = 0x1357_9bdf_2468_ace0u64;
        for &(hd, len, scale) in &[
            (7usize, 1usize, 0.5f32),
            (16, 33, 1.0 / 4.0),
            (64, 97, 0.125),
            (256, 65, 1.0 / 16.0),
        ] {
            let q: Vec<f32> = (0..hd).map(|_| rand_f32(&mut rng, 1.5)).collect();
            let k: Vec<f32> = (0..len * hd).map(|_| rand_f32(&mut rng, 1.5)).collect();
            let v: Vec<f32> = (0..len * hd).map(|_| rand_f32(&mut rng, 1.5)).collect();
            let mut scores = vec![0.0f32; len];
            let mut reference = vec![0.0f32; hd];
            attention_head(&ctx, &q, &k, &v, len, scale, &mut scores, &mut reference);
            let mut got = vec![f32::NAN; hd];
            attention_head_online(&ctx, &q, &k, &v, len, scale, &mut got);
            for (i, (&g, &r)) in got.iter().zip(reference.iter()).enumerate() {
                assert!(g.is_finite());
                assert!(
                    (g - r).abs() <= 2e-5 * (1.0 + r.abs()),
                    "online attention hd {hd} len {len} out[{i}] {g} vs {r}"
                );
            }
            // Large logits must not overflow (max-shift stability).
            let big: Vec<f32> = k.iter().map(|v| v * 1000.0).collect();
            let mut big_scores = vec![0.0f32; len];
            let mut big_ref = vec![0.0f32; hd];
            attention_head(
                &ctx,
                &q,
                &big,
                &v,
                len,
                scale,
                &mut big_scores,
                &mut big_ref,
            );
            let mut big_got = vec![0.0f32; hd];
            attention_head_online(&ctx, &q, &big, &v, len, scale, &mut big_got);
            assert!(big_got.iter().all(|v| v.is_finite()));
            for (&g, &r) in big_got.iter().zip(big_ref.iter()) {
                assert!((g - r).abs() <= 1e-4 * (1.0 + r.abs()));
            }
        }
        // Empty history yields zero output.
        let mut empty = vec![9.0f32; 4];
        attention_head_online(&ctx, &[1.0; 4], &[], &[], 0, 0.5, &mut empty);
        assert!(empty.iter().all(|&v| v == 0.0));

    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_attention_bitwise_matches_scalar() {
        if !x86::avx2_fma_available() {
            return;
        }
        fn same_bits(label: &str, got: &[f32], want: &[f32]) {
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{label}[{i}]: {g:?} vs {w:?}");
            }
        }
        let mut rng = 0x2468_ace0_1357_9bdfu64;
        let scalar = ComputeContext::new(KernelBackend::Scalar, 1).unwrap();
        let simd = ComputeContext::new(KernelBackend::Neon, 1).unwrap();
        let avx512 = x86::avx512f_bw_available();
        for &hd in &[7usize, 8, 9, 15, 16, 17, 33, 64] {
            for &len in &[1usize, 2, 5, 8, 17] {
                let q: Vec<f32> = (0..hd).map(|_| rand_f32(&mut rng, 1.5)).collect();
                let k: Vec<f32> = (0..len * hd).map(|_| rand_f32(&mut rng, 1.5)).collect();
                let v: Vec<f32> = (0..len * hd).map(|_| rand_f32(&mut rng, 1.5)).collect();
                let scale = 0.77f32;
                let mut s_ref = vec![f32::NAN; len + 2];
                let mut s_got = s_ref.clone();
                let mut o_ref = vec![0.0f32; hd];
                let mut o_got = vec![0.0f32; hd];
                attention_head(&scalar, &q, &k, &v, len, scale, &mut s_ref, &mut o_ref);
                attention_head(&simd, &q, &k, &v, len, scale, &mut s_got, &mut o_got);
                same_bits("attention scores", &s_got[..len], &s_ref[..len]);
                same_bits("attention out", &o_got, &o_ref);
                assert_eq!(s_got[len].to_bits(), f32::NAN.to_bits());
                if avx512 {
                    let mut s_a = vec![0.0f32; len];
                    let mut o_a = vec![0.0f32; hd];
                    unsafe {
                        x86_ops::attention_head_avx2(
                            &q, &k, &v, len, scale, &mut s_a, &mut o_a,
                        );
                    }
                    same_bits("attention avx2 scores", &s_a, &s_ref[..len]);
                    same_bits("attention avx2 out", &o_a, &o_ref);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_amx_multiblock_mixed_sign_exact_parity() {
        if !x86_amx::available() {
            eprintln!("AMX unavailable; skipping AMX exact multi-block parity test");
            return;
        }
        const COLS: usize = 768;
        const NB: usize = COLS / QK_K;
        const ROWS: usize = 32;
        const BATCH: usize = 21;
        let mut rng = 0x4d31_9a72_c5e8_1f06u64;
        let mut x = vec![0.0f32; BATCH * COLS];
        for t in 0..BATCH {
            for i in 0..COLS {
                let magnitude = 0.25 + (i % 17) as f32 * 0.03125
                    + if i % 61 == t % 61 { 5.0 } else { 0.0 };
                let sign = if ((i / 7 + t) & 1) == 0 { 1.0 } else { -1.0 };
                x[t * COLS + i] = sign * magnitude;
            }
        }
        let mut q8 = vec![BlockQ8_K::default(); BATCH * NB];
        for t in 0..BATCH {
            scalar::quantize_row_q8_k(&x[t * COLS..(t + 1) * COLS], &mut q8[t * NB..(t + 1) * NB]);
        }
        assert!(q8.iter().any(|b| b.d != 0.0 && b.qs.iter().any(|&q| q < 0) && b.qs.iter().any(|&q| q > 0)));
        let astage = x86_amx::staged_a_bytes(BATCH, COLS);
        let mut abuf = zeroed_vec::<x86_amx::AmxBytes>(astage.div_ceil(64), "AMX exact test A").unwrap();
        let abytes: &mut [u8] = bytemuck::cast_slice_mut(&mut abuf);
        for (ty, name) in [(TensorType::Q4_K, "Q4_K"), (TensorType::Q6_K, "Q6_K")] {
            let mut data = Vec::new();
            for r in 0..ROWS {
                for b in 0..NB {
                    let mixed = if (r + b) & 1 == 0 { 1.0 } else { -1.0 };
                    match ty {
                        TensorType::Q4_K => {
                            let mut blk = BlockQ4_K::default();
                            let scales = [0.0068f32, 0.0283, 0.1133, 0.375];
                            let mins = [0.0034f32, 0.0156, 0.0547];
                            blk.d = f32_to_f16(mixed * scales[(r + 3 * b) % scales.len()]);
                            blk.dmin = f32_to_f16(-mixed * mins[(r + b) % mins.len()]);
                            for v in blk.scales.iter_mut() { *v = lcg(&mut rng) as u8; }
                            for v in blk.qs.iter_mut() { *v = lcg(&mut rng) as u8; }
                            data.extend_from_slice(bytemuck::bytes_of(&blk));
                        }
                        TensorType::Q6_K => {
                            let mut blk = BlockQ6_K::default();
                            let scales = [0.0034f32, 0.0137, 0.0547];
                            let sub = [-63i8, -31, -17, -5, 3, 11, 29, 45];
                            blk.d = f32_to_f16(mixed * scales[(r + b) % scales.len()]);
                            for v in blk.ql.iter_mut() { *v = lcg(&mut rng) as u8; }
                            for v in blk.qh.iter_mut() { *v = lcg(&mut rng) as u8; }
                            for (j, v) in blk.scales.iter_mut().enumerate() {
                                *v = sub[(j + r + b) % sub.len()];
                            }
                            data.extend_from_slice(bytemuck::bytes_of(&blk));
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let packed = if ty == TensorType::Q4_K {
                x86_amx::pack_q4(&data, ROWS, COLS).unwrap()
            } else {
                x86_amx::pack_q6(&data, ROWS, COLS).unwrap()
            };
            unsafe { x86_amx::stage_a(ty, &q8, NB, BATCH, &mut abytes[..astage]) };
            let mut out = vec![f32::NAN; BATCH * ROWS];
            unsafe {
                if ty == TensorType::Q4_K {
                    x86_amx::gemm_q4(packed.as_bytes(), &abytes[..astage], &q8, NB, BATCH, ROWS, out.as_mut_ptr(), ROWS);
                } else {
                    x86_amx::gemm_q6(packed.as_bytes(), &abytes[..astage], &q8, NB, BATCH, ROWS, out.as_mut_ptr(), ROWS);
                }
            }
            let rb = ty.row_bytes(COLS).unwrap();
            let mut nonzero = false;
            for t in 0..BATCH {
                for r in 0..ROWS {
                    let refv = if ty == TensorType::Q4_K {
                        let blocks: &[BlockQ4_K] = bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                        scalar::dot_q4_k_q8_k(blocks, &q8[t * NB..(t + 1) * NB])
                    } else {
                        let blocks: &[BlockQ6_K] = bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                        scalar::dot_q6_k_q8_k(blocks, &q8[t * NB..(t + 1) * NB])
                    };
                    let got = out[t * ROWS + r];
                    nonzero |= refv != 0.0;
                    assert_eq!(
                        got.to_bits(),
                        refv.to_bits(),
                        "AMX {name} exact mismatch t={t} r={r}: got {got:e} ({:#010x}) != scalar {refv:e} ({:#010x})",
                        got.to_bits(),
                        refv.to_bits()
                    );
                }
            }
            assert!(nonzero, "AMX {name} exact parity inputs produced only zero outputs");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_amx_gemm_matches_scalar() {
        if !x86_amx::available() {
            eprintln!("AMX unavailable; skipping AMX parity test");
            return;
        }
        let cols = 512usize;
        let rows = 64usize;
        let nb = cols / QK_K;
        let batch = 21usize;
        let mut rng = 0x55aa_1122_3344_7788u64;
        let x: Vec<f32> = (0..batch * cols).map(|i| rand_f32(&mut rng, 1.3) * (1.0 + 0.01 * (i % 11) as f32)).collect();
        let mut q8 = vec![BlockQ8_K::default(); batch * nb];
        for t in 0..batch {
            scalar::quantize_row_q8_k(&x[t * cols..(t + 1) * cols], &mut q8[t * nb..(t + 1) * nb]);
        }
        let astage = x86_amx::staged_a_bytes(batch, cols);
        let mut abuf = zeroed_vec::<x86_amx::AmxBytes>(astage.div_ceil(64), "test AMX A").unwrap();
        let abytes: &mut [u8] = bytemuck::cast_slice_mut(&mut abuf);
        for (ty, name) in [(TensorType::Q4_K, "Q4_K"), (TensorType::Q6_K, "Q6_K")] {
            let mut data = Vec::new();
            for _ in 0..rows {
                data.extend_from_slice(&build_row(ty, cols, &mut rng).0);
            }
            let packed = if ty == TensorType::Q4_K {
                x86_amx::pack_q4(&data, rows, cols).unwrap()
            } else {
                x86_amx::pack_q6(&data, rows, cols).unwrap()
            };
            unsafe { x86_amx::stage_a(ty, &q8, nb, batch, &mut abytes[..astage]) };
            let mut out = vec![0.0f32; batch * rows];
            unsafe {
                if ty == TensorType::Q4_K {
                    x86_amx::gemm_q4(packed.as_bytes(), &abytes[..astage], &q8, nb, batch, rows, out.as_mut_ptr(), rows);
                } else {
                    x86_amx::gemm_q6(packed.as_bytes(), &abytes[..astage], &q8, nb, batch, rows, out.as_mut_ptr(), rows);
                }
            }
            let rb = ty.row_bytes(cols).unwrap();
            let mut maxdiff = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    let row_blocks: &[BlockQ4_K] = if ty == TensorType::Q4_K {
                        bytemuck::cast_slice(&data[r * rb..(r + 1) * rb])
                    } else {
                        &[]
                    };
                    let _ = row_blocks;
                    let refv = if ty == TensorType::Q4_K {
                        let b: &[BlockQ4_K] = bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                        scalar::dot_q4_k_q8_k(b, &q8[t * nb..(t + 1) * nb])
                    } else {
                        let b: &[BlockQ6_K] = bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                        scalar::dot_q6_k_q8_k(b, &q8[t * nb..(t + 1) * nb])
                    };
                    maxdiff = maxdiff.max((out[t * rows + r] - refv).abs());
                    assert!((out[t * rows + r] - refv).abs() < 2e-3 * (1.0 + refv.abs()), "AMX {name} mismatch t={t} r={r}: {} vs {refv}", out[t * rows + r]);
                }
            }
            let t0 = std::time::Instant::now();
            let iters = 8;
            for _ in 0..iters {
                unsafe {
                    if ty == TensorType::Q4_K {
                        x86_amx::gemm_q4(packed.as_bytes(), &abytes[..astage], &q8, nb, batch, rows, out.as_mut_ptr(), rows);
                    } else {
                        x86_amx::gemm_q6(packed.as_bytes(), &abytes[..astage], &q8, nb, batch, rows, out.as_mut_ptr(), rows);
                    }
                }
                std::hint::black_box(&out);
            }
            eprintln!("AMX {name} {batch}x{rows}x{cols}: {:.3} ms maxdiff={maxdiff:e}", t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
        }
    }

}
