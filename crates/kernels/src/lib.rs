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

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_prefill;

#[cfg(target_arch = "x86_64")]
mod x86;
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
            TensorType::Q4_K => return x86_packed::pack_q4(data, nrows, ncols).map(Some),
            TensorType::Q6_K => {
                let packed = if x86_packed::q6_uses_compact_vnni256(ncols) {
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

impl KernelBackend {
    pub fn resolve(self) -> Resolved {
        match self {
            KernelBackend::Auto | KernelBackend::Neon => Resolved {
                simd: detect_simd(),
                f32_dequant: false,
            },
            KernelBackend::NeonBase => Resolved {
                simd: if cfg!(target_arch = "aarch64") {
                    Simd::Neon
                } else {
                    Simd::Scalar
                },
                f32_dequant: false,
            },
            KernelBackend::Scalar => Resolved {
                simd: Simd::Scalar,
                f32_dequant: false,
            },
            KernelBackend::F32Dequant => Resolved {
                simd: detect_simd(),
                f32_dequant: true,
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
            | TensorType::IQ4_XS
            | TensorType::BF16
            | TensorType::Q8_K
    )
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
            let amx_bytes = 2 * amx_stage_bytes(cols, batch);
            if raw_k_vnni_available() {
                return nb * batch.div_ceil(16) * core::mem::size_of::<x86_tiles::Tile>()
                    + amx_bytes;
            }
            if x86::avx2_fma_available() {
                let mut bytes = nb * batch.div_ceil(8) * core::mem::size_of::<x86_tiles::Tile8>();
                bytes += amx_bytes;
                return bytes;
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
                zeroed_vec(nbk * mb.div_ceil(16), "VNNI activation tiles")?
            } else {
                Vec::new()
            },
            #[cfg(target_arch = "x86_64")]
            tiles8: if !raw_k_vnni_available() && x86::avx2_fma_available() {
                zeroed_vec(nbk * mb.div_ceil(8), "AVX2 activation tiles")?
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
    Ok(match ty {
        TensorType::Q4_0 => scalar::dot_q4_0_q8_0(cast_blocks(raw)?, q8),
        TensorType::Q5_0 => scalar::dot_q5_0_q8_0(cast_blocks(raw)?, q8),
        TensorType::Q8_0 => scalar::dot_q8_0_q8_0(cast_blocks(raw)?, q8),
        TensorType::Q4_1 => scalar::dot_q4_1_q8_0(cast_blocks(raw)?, q8),
        TensorType::Q5_1 => scalar::dot_q5_1_q8_0(cast_blocks(raw)?, q8),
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
                _ => unreachable!(),
            });
        }
    }
    // Baseline NEON without dotprod falls back to the scalar K-quant dot.
    Ok(match ty {
        TensorType::Q4_K => scalar::dot_q4_k_q8_k(cast_blocks(raw)?, q8),
        TensorType::Q5_K => scalar::dot_q5_k_q8_k(cast_blocks(raw)?, q8),
        TensorType::Q6_K => scalar::dot_q6_k_q8_k(cast_blocks(raw)?, q8),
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
                            x86_tiles::q4(blocks, tiles, nbk, count, out, out_stride, xp, batch)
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
                        let done = x86_tiles::q4(blocks, tiles, nbk, count, out, out_stride, &[], batch);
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
                        x86_tiles::q4_avx2(blocks, tiles8, nbk, count, out, out_stride, batch)
                    };
                    if let Some(xp) = x86_rows {
                        for t in done..batch {
                            let dst = core::slice::from_raw_parts_mut(out.add(t * out_stride), count);
                            x86_packed::gemv_q4_avx2(xp, nbk, &y[t * nbk..(t + 1) * nbk], dst);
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
                        let done = x86_tiles::q6(blocks, tiles, nbk, count, out, out_stride, &[], batch);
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
                        x86_tiles::q6_avx2(blocks, tiles8, nbk, count, out, out_stride, batch)
                    };
                    if let Some(xp) = x86_rows {
                        for t in done..batch {
                            let dst = core::slice::from_raw_parts_mut(out.add(t * out_stride), count);
                            x86_packed::gemv_q6_avx2(xp, nbk, &y[t * nbk..(t + 1) * nbk], dst);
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
    // stragglers. Multi-token prefill uses small row chunks because each row
    // is reused across the whole batch.
    let max_chunk = if batch > 1 {
        8
    } else if threads <= 2 {
        32
    } else {
        16
    };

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
    let tile_groups = if batch >= 16 {
        let r = batch % 16;
        if r == 0 {
            batch / 16
        } else if r >= 3 {
            batch.div_ceil(16)
        } else {
            batch / 16
        }
    } else {
        0
    };
    let tiles = if allow_x86_raw
        && !packed_per_token_batch
        && nbk > 0
        && batch >= 16
        && raw_k_vnni_available()
        && scratch.tiles.len() >= tile_groups * nbk
    {
        let dst = &mut scratch.tiles[..tile_groups * nbk];
        x86_tiles::pack_padded(q8_k_all, nbk, batch, dst);
        &*dst
    } else {
        &[]
    };
    #[cfg(target_arch = "x86_64")]
    let tile_groups8 = if batch >= 8 {
        let r = batch % 8;
        if r == 0 {
            batch / 8
        } else if r >= 3 {
            batch.div_ceil(8)
        } else {
            batch / 8
        }
    } else {
        0
    };
    let tiles8 = if allow_x86_raw
        && !packed_per_token_batch
        && nbk > 0
        && batch >= 8
        && !raw_k_vnni_available()
        && x86::avx2_fma_available()
        && scratch.tiles8.len() >= tile_groups8 * nbk
    {
        let dst = &mut scratch.tiles8[..tile_groups8 * nbk];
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
                    if x86_packed::q6_uses_compact_vnni256(ncols) {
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
                    if x86_packed::q6_uses_compact_vnni256(ncols) {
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
                                        if x86_packed::q6_uses_compact_vnni256(nbk * QK_K) {
                                            x86_packed::gemv_q6_vnni256_compact(slice, nbk, y, dst);
                                        } else {
                                            x86_packed::gemv_q6(slice, nbk, y, dst);
                                        }
                                        true
                                    }
                                    TensorType::Q6_K if x86::avx2_fma_available() => {
                                        x86_packed::gemv_q6_avx2(slice, nbk, y, dst);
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
                        | TensorType::Q5_1 => {
                            let q8 =
                                unsafe { q8_0_all.get_unchecked(t * q8_0_tok..(t + 1) * q8_0_tok) };
                            unsafe { dot_q8_0_family(resolved, ty, raw, q8).unwrap_or(f32::NAN) }
                        }
                        TensorType::Q4_K | TensorType::Q5_K | TensorType::Q6_K => {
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
    #[ignore]
    fn benchmark_vnni_shapes() {
        use std::time::Instant;
        if !raw_k_vnni_available() {
            eprintln!("no VNNI; skip shapes");
            return;
        }
        let mut rng = 0x55aa_1234_9876_4321u64;
        for (ty, rows, cols) in [
            (TensorType::Q6_K, 1536usize, 8960usize),
            (TensorType::Q4_K, 1536usize, 8960usize),
            (TensorType::Q4_K, 8960usize, 1536usize),
        ] {
            let nb = cols / 256;
            let mut data = Vec::new();
            for _ in 0..rows {
                data.extend_from_slice(&build_row(ty, cols, &mut rng).0);
            }
            let bytes = data.len();
            let packed = if ty == TensorType::Q4_K {
                x86_packed::pack_q4(&data, rows, cols).unwrap()
            } else {
                x86_packed::pack_q6(&data, rows, cols).unwrap()
            };
            let q6 = ty == TensorType::Q6_K;
            let block = if q6 { core::mem::size_of::<x86_packed::Q6Block>() } else { core::mem::size_of::<x86_packed::Q4Block>() };
            let mut q8 = vec![BlockQ8_K::default(); nb];
            let x: Vec<f32> = (0..cols).map(|i| rand_f32(&mut rng, 1.5) + 0.01*(i%7) as f32).collect();
            let mut q8full = vec![BlockQ8_K::default(); cols.div_ceil(256)];
            scalar::quantize_row_q8_k(&x, &mut q8full[..cols/256]);
            q8.copy_from_slice(&q8full[..nb]);
            let yref = &q8[..nb];
            for tasks in [4usize, 8, 16, 32] {
                let rp = rows / tasks;
                let mut out = vec![0.0f32; rows];
                let t = Instant::now();
                for _ in 0..5 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in out.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block;
                            let end = start + (rp / 8) * nb * block;
                            let pslice = &packed[start..end];
                            scope.spawn(move || unsafe {
                                if q6 {
                                    if x86::prefer_vnni256_q6() {
                                        x86_packed::gemv_q6_vnni256(pslice, nb, yref, chunk);
                                    } else {
                                        x86_packed::gemv_q6(pslice, nb, yref, chunk);
                                    }
                                } else if raw_k_vnni_available() && x86::bmi2_available() {
                                    x86_packed::gemv_q4(pslice, nb, yref, chunk);
                                } else {
                                    x86_packed::gemv_q4_avx2(pslice, nb, yref, chunk);
                                }
                            });
                        }
                    });
                }
                let secs = t.elapsed().as_secs_f64() / 5.0;
                eprintln!("SHAPE {ty:?} {rows}x{cols} tasks={tasks}: {:.2} ms, {:.1} GB/s", secs * 1e3, bytes as f64 / secs / 1e9);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn benchmark_decode_profile() {
        use std::time::Instant;
        if !raw_k_vnni_available() {
            eprintln!("no AVX-512 VNNI; skipping decode profile");
            return;
        }
        let ctx = ComputeContext::new(KernelBackend::Auto, 4).unwrap();
        // Barrier cost with 8 tiny tasks.
        let t = Instant::now();
        let iters = 2000usize;
        for _ in 0..iters {
            ctx.par_for_limited(8, 4, |_, _| {});
        }
        eprintln!("POOL barrier 8 tasks x4t: {:.2} us/job", t.elapsed().as_secs_f64() * 1e6 / iters as f64);
        let mut rng = 0x1234_5678_9abc_def1u64;
        let mut scratch = QuantScratch::new(8960, 1);
        // Quantize one random activation of each width.
        let q8_nb = 8960 / QK_K;
        let x_full: Vec<f32> = (0..8960).map(|i| rand_f32(&mut rng, 1.0) + 0.01 * (i % 13) as f32).collect();
        let mut q8_full = vec![BlockQ8_K::default(); q8_nb];
        scalar::quantize_row_q8_k(&x_full, &mut q8_full);
        let make = |ty: TensorType, rows: usize, cols: usize, rng: &mut u64| -> (Vec<u8>, X86Packed) {
            let mut pat = Vec::new();
            for _ in 0..64.min(rows) {
                pat.extend_from_slice(&build_row(ty, cols, rng).0);
            }
            let row_bytes = ty.row_bytes(cols).unwrap();
            let pat_rows = pat.len() / row_bytes;
            let mut data = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                let src = &pat[(r % pat_rows) * row_bytes..][..row_bytes];
                data[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(src);
            }
            let packed = pack_tensor_x86(ty, &data, rows, cols).unwrap().unwrap();
            (data, packed)
        };
        let time_matmul = |label: &str, weights: &[MatWeight<'_>], batch: usize, xs: &[f32], ys: &mut [&mut [f32]], scratch: &mut QuantScratch| -> f64 {
            let t = Instant::now();
            let reps = 12usize;
            for _ in 0..reps {
                matmul_multi(&ctx, weights, xs, batch, ys, scratch).unwrap();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!("DECODE {label:24} {ms:.3} ms/call");
            ms
        };
        // Fused QKV: q 1536x1536 Q4_K, k 256x1536 Q4_K, v 256x1536 Q6_K.
        let (qd, qp) = make(TensorType::Q4_K, 1536, 1536, &mut rng);
        let (kd, kp) = make(TensorType::Q4_K, 256, 1536, &mut rng);
        let (vd, vp) = make(TensorType::Q6_K, 256, 1536, &mut rng);
        let wq = MatWeight::new(TensorType::Q4_K, &qd, 1536, 1536).unwrap().with_x86_packed(Some(&qp)).unwrap();
        let wk = MatWeight::new(TensorType::Q4_K, &kd, 256, 1536).unwrap().with_x86_packed(Some(&kp)).unwrap();
        let wv = MatWeight::new(TensorType::Q6_K, &vd, 256, 1536).unwrap().with_x86_packed(Some(&vp)).unwrap();
        let mut yq = vec![0.0f32; 1536];
        let mut yk = vec![0.0f32; 256];
        let mut yv = vec![0.0f32; 256];
        let t_qkv = {
            let mut ys: [&mut [f32]; 3] = [&mut yq, &mut yk, &mut yv];
            time_matmul("QKV fused 1536+256+256", &[wq, wk, wv], 1, &x_full[..1536], &mut ys, &mut scratch)
        };
        let (od, op) = make(TensorType::Q4_K, 1536, 1536, &mut rng);
        let wo = MatWeight::new(TensorType::Q4_K, &od, 1536, 1536).unwrap().with_x86_packed(Some(&op)).unwrap();
        let mut yo = vec![0.0f32; 1536];
        let t_o = {
            let mut ys: [&mut [f32]; 1] = [&mut yo];
            time_matmul("O 1536x1536 Q4", &[wo], 1, &x_full[..1536], &mut ys, &mut scratch)
        };
        let (gd, gp) = make(TensorType::Q4_K, 8960, 1536, &mut rng);
        let (ud, up) = make(TensorType::Q4_K, 8960, 1536, &mut rng);
        let wg = MatWeight::new(TensorType::Q4_K, &gd, 8960, 1536).unwrap().with_x86_packed(Some(&gp)).unwrap();
        let wu = MatWeight::new(TensorType::Q4_K, &ud, 8960, 1536).unwrap().with_x86_packed(Some(&up)).unwrap();
        let mut yg = vec![0.0f32; 8960];
        let mut yu = vec![0.0f32; 8960];
        let t_gu = {
            let mut ys: [&mut [f32]; 2] = [&mut yg, &mut yu];
            time_matmul("gate+up 8960x1536 Q4", &[wg, wu], 1, &x_full[..1536], &mut ys, &mut scratch)
        };
        let (dd, dp) = make(TensorType::Q6_K, 1536, 8960, &mut rng);
        let wd = MatWeight::new(TensorType::Q6_K, &dd, 1536, 8960).unwrap().with_x86_packed(Some(&dp)).unwrap();
        let mut yd = vec![0.0f32; 1536];
        let t_d = {
            let mut ys: [&mut [f32]; 1] = [&mut yd];
            time_matmul("down 1536x8960 Q6", &[wd], 1, &x_full[..8960], &mut ys, &mut scratch)
        };
        let (outd, outp) = make(TensorType::Q6_K, 151936, 1536, &mut rng);
        let wout = MatWeight::new(TensorType::Q6_K, &outd, 151936, 1536).unwrap().with_x86_packed(Some(&outp)).unwrap();
        let mut yout = vec![0.0f32; 151936];
        let t_out = {
            let mut ys: [&mut [f32]; 1] = [&mut yout];
            time_matmul("output 151936x1536 Q6", &[wout], 1, &x_full[..1536], &mut ys, &mut scratch)
        };
        let layers = 28usize;
        let total = layers as f64 * (t_qkv + t_o + t_gu + t_d) + t_out;
        eprintln!(
            "DECODE total matmul 28 layers + output: {total:.2} ms/token ({:.2} tok/s), breakdown QKV {:.2} O {:.2} GU {:.2} D {:.2} OUT {:.2} ms/layer",
            total,
            t_qkv, t_o, t_gu, t_d, t_out
        );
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
        let x: Vec<f32> = (0..cols).map(|i| rand_f32(&mut rng, 1.5) * ((i % 17) as f32 / 17.0 + 0.2)).collect();
        let mut q8 = vec![BlockQ8_K::default(); nb * 21];
        for t in 0..21 {
            let xt: Vec<f32> = x.iter().map(|v| v * (1.0 + 0.013 * t as f32)).collect();
            scalar::quantize_row_q8_k(&xt, &mut q8[t * nb..(t + 1) * nb]);
        }
        if !raw_k_vnni_available() {
            if !x86::avx2_fma_available() {
                eprintln!("no AVX-512 VNNI or AVX2; skipping kernel benchmark");
                return;
            }
            let mut data = Vec::new();
            for _ in 0..rows {
                data.extend_from_slice(&build_row(TensorType::Q4_K, cols, &mut rng).0);
            }
            let bytes = rows * TensorType::Q4_K.row_bytes(cols).unwrap();
            let packed_data = x86_packed::pack_q4(&data, rows, cols).unwrap();
            let mut out = vec![0.0f32; rows];
            let t = Instant::now();
            for _ in 0..16 {
                unsafe { x86_packed::gemv_q4_avx2(&packed_data, nb, &q8[..nb], &mut out); }
                std::hint::black_box(&out);
            }
            let tp = t.elapsed().as_secs_f64() / 16.0;
            let rb = TensorType::Q4_K.row_bytes(cols).unwrap();
            let mut maxdiff = 0.0f32;
            for r in 0..rows {
                let row_blocks: &[BlockQ4_K] = bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                let refv = scalar::dot_q4_k_q8_k(row_blocks, &q8[..nb]);
                maxdiff = maxdiff.max((out[r] - refv).abs());
            }
            eprintln!("Q4_K AVX2 packed8 GEMV {rows}x{cols}: {:.3} ms ({:.1} GB/s), maxdiff={maxdiff:e}", tp * 1e3, bytes as f64 / tp / 1e9);
            assert!(maxdiff < 1e-3);
            let mut data6 = Vec::new();
            for _ in 0..rows {
                data6.extend_from_slice(&build_row(TensorType::Q6_K, cols, &mut rng).0);
            }
            let bytes6 = rows * TensorType::Q6_K.row_bytes(cols).unwrap();
            let packed6 = x86_packed::pack_q6(&data6, rows, cols).unwrap();
            let mut out6 = vec![0.0f32; rows];
            let t = Instant::now();
            for _ in 0..16 {
                unsafe { x86_packed::gemv_q6_avx2(&packed6, nb, &q8[..nb], &mut out6); }
                std::hint::black_box(&out6);
            }
            let tp = t.elapsed().as_secs_f64() / 16.0;
            let rb6 = TensorType::Q6_K.row_bytes(cols).unwrap();
            let mut maxdiff6 = 0.0f32;
            for r in 0..rows {
                let row_blocks: &[BlockQ6_K] = bytemuck::cast_slice(&data6[r * rb6..(r + 1) * rb6]);
                let refv = scalar::dot_q6_k_q8_k(row_blocks, &q8[..nb]);
                maxdiff6 = maxdiff6.max((out6[r] - refv).abs());
            }
            eprintln!("Q6_K AVX2 packed8 GEMV {rows}x{cols}: {:.3} ms ({:.1} GB/s), maxdiff={maxdiff6:e}", tp * 1e3, bytes6 as f64 / tp / 1e9);
            assert!(maxdiff6 < 1e-3);
            let mut tiles8: Vec<x86_tiles::Tile8> = vec![bytemuck::Zeroable::zeroed(); nb * 2];
            x86_tiles::pack8(&q8, nb, 16, &mut tiles8);
            let mut outt = vec![0.0f32; rows * 16];
            let t = Instant::now();
            for _ in 0..8 { unsafe { x86_tiles::q4_avx2(bytemuck::cast_slice(&data), &tiles8, nb, rows, outt.as_mut_ptr(), rows, 16); } std::hint::black_box(&outt); }
            let tp = t.elapsed().as_secs_f64() / 8.0;
            let mut md = 0.0f32;
            for r in 0..64 {
                let row_blocks: &[BlockQ4_K] = bytemuck::cast_slice(&data[r * rb..(r + 1) * rb]);
                for t in 0..16 {
                    let refv = scalar::dot_q4_k_q8_k(row_blocks, &q8[t * nb..(t + 1) * nb]);
                    md = md.max((outt[t * rows + r] - refv).abs());
                }
            }
            eprintln!("Q4_K AVX2 tile8 B16: {:.3} ms, maxdiff={md:e}", tp * 1e3);
            assert!(md < 1e-3);
            let mut outt6 = vec![0.0f32; rows * 16];
            let t = Instant::now();
            for _ in 0..8 { unsafe { x86_tiles::q6_avx2(bytemuck::cast_slice(&data6), &tiles8, nb, rows, outt6.as_mut_ptr(), rows, 16); } std::hint::black_box(&outt6); }
            let tp = t.elapsed().as_secs_f64() / 8.0;
            let mut md = 0.0f32;
            for r in 0..64 {
                let row_blocks: &[BlockQ6_K] = bytemuck::cast_slice(&data6[r * rb6..(r + 1) * rb6]);
                for t in 0..16 {
                    let refv = scalar::dot_q6_k_q8_k(row_blocks, &q8[t * nb..(t + 1) * nb]);
                    md = md.max((outt6[t * rows + r] - refv).abs());
                }
            }
            eprintln!("Q6_K AVX2 tile8 B16: {:.3} ms, maxdiff={md:e}", tp * 1e3);
            assert!(md < 1e-3);
            return;
        }
        for ty in [TensorType::Q4_K, TensorType::Q6_K] {
            let mut data = Vec::new();
            for _ in 0..rows {
                data.extend_from_slice(&build_row(ty, cols, &mut rng).0);
            }
            let bytes = rows * ty.row_bytes(cols).unwrap();
            let q4 = ty == TensorType::Q4_K;
            let f4: &[BlockQ4_K] = if q4 { bytemuck::cast_slice(&data) } else { &[] };
            let f6: &[BlockQ6_K] = if !q4 { bytemuck::cast_slice(&data) } else { &[] };
            let mut out_raw = vec![0.0f32; rows];
            let mut out_packed = vec![0.0f32; rows];
            let packed_data = if q4 { x86_packed::pack_q4(&data, rows, cols).unwrap() } else { x86_packed::pack_q6(&data, rows, cols).unwrap() };
            let run_decode = |use_packed: bool, out: &mut [f32]| {
                let t = Instant::now();
                for _ in 0..16 {
                    unsafe {
                        if use_packed {
                            if q4 { x86_packed::gemv_q4(&packed_data, nb, &q8[..nb], out) } else { x86_packed::gemv_q6(&packed_data, nb, &q8[..nb], out) }
                        } else if q4 { x86_decode::gemv_q4(f4, &q8[..nb], nb, out) } else { x86_decode::gemv_q6(f6, &q8[..nb], nb, out) }
                    }
                    std::hint::black_box(&*out);
                }
                t.elapsed().as_secs_f64() / 16.0
            };
            let tr = run_decode(false, &mut out_raw);
            let tp = run_decode(true, &mut out_packed);
            let diff = out_raw.iter().zip(&out_packed).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("{ty:?} GEMV {rows}x{cols}: raw {:.3} ms ({:.1} GB/s), packed8 {:.3} ms ({:.1} GB/s), maxdiff {diff:e}", tr * 1e3, bytes as f64 / tr / 1e9, tp * 1e3, bytes as f64 / tp / 1e9);
            assert!(diff < 1e-3);
            for batch in [4usize, 5, 8, 16, 21] {
                let mut out_b = vec![0.0f32; rows * batch];
                let t = Instant::now();
                for _ in 0..8 {
                    unsafe {
                        if q4 { x86_prefill::gemm_q4(f4, &q8[..batch * nb], nb, rows, batch, out_b.as_mut_ptr(), rows); }
                        else { x86_prefill::gemm_q6(f6, &q8[..batch * nb], nb, rows, batch, out_b.as_mut_ptr(), rows); }
                    }
                    std::hint::black_box(&out_b);
                }
                let tp = t.elapsed().as_secs_f64() / 8.0;
                if q4 {
                    eprintln!("{ty:?} rowtile B={batch}: {:.3} ms", tp * 1e3);
                } else if batch == 16 {
                    let mut out_t = vec![0.0f32; rows * 16];
                    let mut tiles6: Vec<x86_tiles::Tile> = vec![bytemuck::Zeroable::zeroed(); nb];
                    x86_tiles::pack_padded(&q8[..16 * nb], nb, 16, &mut tiles6);
                    let t = Instant::now();
                    for _ in 0..8 { unsafe { x86_tiles::q6(f6, &tiles6, nb, rows, out_t.as_mut_ptr(), rows, &[], 16); } std::hint::black_box(&out_t); }
                    let tt = t.elapsed().as_secs_f64() / 8.0;
                    let diff = out_t.iter().zip(&out_b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    eprintln!("{ty:?} rowtile B={batch}: {:.3} ms; tile16 {:.3} ms maxdiff={diff:e}", tp * 1e3, tt * 1e3);
                    let mut tiles8: Vec<x86_tiles::Tile8> = vec![bytemuck::Zeroable::zeroed(); nb * 2];
                    x86_tiles::pack8(&q8, nb, 16, &mut tiles8);
                    let mut out8 = vec![0.0f32; rows * 16];
                    let t = Instant::now();
                    for _ in 0..8 { unsafe { x86_tiles::q6_avx2(f6, &tiles8, nb, rows, out8.as_mut_ptr(), rows, 16); } std::hint::black_box(&out8); }
                    let ta = t.elapsed().as_secs_f64() / 8.0;
                    let diff8 = out8.iter().zip(&out_b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    eprintln!("{ty:?} tile AVX2 B16: {:.3} ms maxdiff={diff8:e}", ta * 1e3);
                } else {
                    eprintln!("{ty:?} rowtile B={batch}: {:.3} ms", tp * 1e3);
                }
            }
            if q4 {
                for (label, need) in [("T16", 16usize), ("T32", 32)] {
                    let mut tokens = vec![BlockQ8_K::default(); need * nb];
                    tokens[..16 * nb].copy_from_slice(&q8[..16 * nb]);
                    let mut tiles: Vec<x86_tiles::Tile> = vec![bytemuck::Zeroable::zeroed(); nb * (need / 16)];
                    x86_tiles::pack_padded(&tokens, nb, need, &mut tiles);
                    let mut out = vec![0.0f32; rows * need];
                    let t = Instant::now();
                    for _ in 0..8 { unsafe { x86_tiles::q4(f4, &tiles, nb, rows, out.as_mut_ptr(), rows, &packed_data, need); } std::hint::black_box(&out); }
                    let tt = t.elapsed().as_secs_f64() / 8.0;
                    let mut out_ref = vec![0.0f32; rows * need];
                    unsafe { x86_prefill::gemm_q4(f4, &q8[..16 * nb], nb, rows, 16, out_ref.as_mut_ptr(), rows); }
                    let diff = out[..rows * 16].iter().zip(&out_ref[..rows * 16]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    eprintln!("Q4_K tile {label}: {:.3} ms maxdiff_ref={diff:e}", tt * 1e3);
                }
                let mut tiles8: Vec<x86_tiles::Tile8> = vec![bytemuck::Zeroable::zeroed(); nb * 2];
                x86_tiles::pack8(&q8, nb, 16, &mut tiles8);
                let mut out8 = vec![0.0f32; rows * 16];
                let t = Instant::now();
                for _ in 0..8 { unsafe { x86_tiles::q4_avx2(f4, &tiles8, nb, rows, out8.as_mut_ptr(), rows, 16); } std::hint::black_box(&out8); }
                let tp = t.elapsed().as_secs_f64() / 8.0;
                eprintln!("Q4_K tile AVX2 B16: {:.3} ms", tp * 1e3);
            }
        }
        let big_rows = 65536usize;
        for ty in [TensorType::Q4_K, TensorType::Q6_K] {
            let q4 = ty == TensorType::Q4_K;
            let mut data = Vec::new();
            for _ in 0..big_rows {
                data.extend_from_slice(&build_row(ty, cols, &mut rng).0);
            }
            let bytes = big_rows * ty.row_bytes(cols).unwrap();
            let packed_data = if q4 { x86_packed::pack_q4(&data, big_rows, cols).unwrap() } else { x86_packed::pack_q6(&data, big_rows, cols).unwrap() };
            let block = if q4 { core::mem::size_of::<x86_packed::Q4Block>() } else { core::mem::size_of::<x86_packed::Q6Block>() };
            let mut out = vec![0.0f32; big_rows];
            let t = Instant::now();
            for _ in 0..3 {
                unsafe { if q4 { x86_packed::gemv_q4(&packed_data, nb, &q8[..nb], &mut out) } else { x86_packed::gemv_q6(&packed_data, nb, &q8[..nb], &mut out) } }
                std::hint::black_box(&out);
            }
            let ts = t.elapsed().as_secs_f64() / 3.0;
            let threads = 4usize;
            let rp = big_rows / threads;
            let t = Instant::now();
            for _ in 0..3 {
                std::thread::scope(|scope| {
                    for (i, chunk) in out.chunks_mut(rp).enumerate() {
                        let start = i * (rp / 8) * nb * block;
                        let end = start + (rp / 8) * nb * block;
                        let pslice = &packed_data[start..end];
                        let yref = &q8[..nb];
                        scope.spawn(move || unsafe {
                            if q4 { x86_packed::gemv_q4(pslice, nb, yref, chunk) } else { x86_packed::gemv_q6(pslice, nb, yref, chunk) }
                        });
                    }
                });
            }
            let tp = t.elapsed().as_secs_f64() / 3.0;
            eprintln!("{ty:?} STREAM {big_rows}x{cols} ({:.1} MB): 1t {:.1} GB/s, 4t {:.1} GB/s", bytes as f64 / 1e6, bytes as f64 / ts / 1e9, bytes as f64 / tp / 1e9);
            if !q4 {
                // 256-bit maddubs path on the same packed layout.
                let mut outa = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_avx2(&packed_data, nb, &q8[..nb], &mut outa); }
                    std::hint::black_box(&outa);
                }
                let ta = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in outa.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block;
                            let end = start + (rp / 8) * nb * block;
                            let pslice = &packed_data[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_avx2(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let ta4 = t.elapsed().as_secs_f64() / 3.0;
                let da = out.iter().zip(&outa).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K AVX2-256 STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {da:e}", bytes as f64 / ta / 1e9, bytes as f64 / ta4 / 1e9);
                // 16-row expanded-byte VNNI layout.
                let packed16 = x86_packed::pack_q6_16(&data, big_rows, cols).unwrap();
                let block16 = core::mem::size_of::<x86_packed::Q6Block16>();
                let mut out16 = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_16(&packed16, nb, &q8[..nb], &mut out16); }
                    std::hint::black_box(&out16);
                }
                let ta = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in out16.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 16) * nb * block16;
                            let end = start + (rp / 16) * nb * block16;
                            let pslice = &packed16[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_16(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let ta4 = t.elapsed().as_secs_f64() / 3.0;
                let d16 = out.iter().zip(&out16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K EXPANDED16 STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {d16:e}", bytes as f64 / ta / 1e9, bytes as f64 / ta4 / 1e9);
                let mut outv = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_vnni256(&packed_data, nb, &q8[..nb], &mut outv); }
                    std::hint::black_box(&outv);
                }
                let ta = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in outv.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block;
                            let end = start + (rp / 8) * nb * block;
                            let pslice = &packed_data[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_vnni256(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let ta4 = t.elapsed().as_secs_f64() / 3.0;
                let dv = out.iter().zip(&outv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K VNNI256 STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {dv:e}", bytes as f64 / ta / 1e9, bytes as f64 / ta4 / 1e9);
                let mut outv2 = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_vnni256_v2(&packed_data, nb, &q8[..nb], &mut outv2); }
                    std::hint::black_box(&outv2);
                }
                let tb1 = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in outv2.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block;
                            let end = start + (rp / 8) * nb * block;
                            let pslice = &packed_data[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_vnni256_v2(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let tb4 = t.elapsed().as_secs_f64() / 3.0;
                let dv2 = out.iter().zip(&outv2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K VNNI256V2 STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {dv2:e}", bytes as f64 / tb1 / 1e9, bytes as f64 / tb4 / 1e9);
                let packed_amd = x86_packed::pack_q6_amd(&data, big_rows, cols).unwrap();
                let block_amd = core::mem::size_of::<x86_packed::Q6BlockAmd>();
                let mut outa2 = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_vnni256_compact(&packed_amd, nb, &q8[..nb], &mut outa2); }
                    std::hint::black_box(&outa2);
                }
                let tc1 = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in outa2.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block_amd;
                            let end = start + (rp / 8) * nb * block_amd;
                            let pslice = &packed_amd[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_vnni256_compact(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let tc4 = t.elapsed().as_secs_f64() / 3.0;
                let dca = out.iter().zip(&outa2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K VNNI256AMD STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {dca:e}", bytes as f64 / tc1 / 1e9, bytes as f64 / tc4 / 1e9);
                let mut outr = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_vnni256_compact_rolled(&packed_amd, nb, &q8[..nb], &mut outr); }
                    std::hint::black_box(&outr);
                }
                let tr1 = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in outr.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block_amd;
                            let end = start + (rp / 8) * nb * block_amd;
                            let pslice = &packed_amd[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_vnni256_compact_rolled(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let tr4 = t.elapsed().as_secs_f64() / 3.0;
                let dr = out.iter().zip(&outr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K VNNI256ROLL STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {dr:e}", bytes as f64 / tr1 / 1e9, bytes as f64 / tr4 / 1e9);
                let mut outa3 = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_vnni256_amd2(&packed_amd, nb, &q8[..nb], &mut outa3); }
                    std::hint::black_box(&outa3);
                }
                let te1 = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in outa3.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block_amd;
                            let end = start + (rp / 8) * nb * block_amd;
                            let pslice = &packed_amd[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_vnni256_amd2(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let te4 = t.elapsed().as_secs_f64() / 3.0;
                let dca2 = out.iter().zip(&outa3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K VNNI256AMD2 STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {dca2:e}", bytes as f64 / te1 / 1e9, bytes as f64 / te4 / 1e9);
                let mut outa4 = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_vnni256_amd3(&packed_amd, nb, &q8[..nb], &mut outa4); }
                    std::hint::black_box(&outa4);
                }
                let tf1 = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in outa4.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block_amd;
                            let end = start + (rp / 8) * nb * block_amd;
                            let pslice = &packed_amd[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_vnni256_amd3(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let tf4 = t.elapsed().as_secs_f64() / 3.0;
                let dca3 = out.iter().zip(&outa4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K VNNI256AMD3 STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {dca3:e}", bytes as f64 / tf1 / 1e9, bytes as f64 / tf4 / 1e9);
                for (label, kernel) in [("AMD5", x86_packed::gemv_q6_vnni256_amd5 as unsafe fn(&[u8], usize, &[BlockQ8_K], &mut [f32])), ("AMD4", x86_packed::gemv_q6_vnni256_amd4)] {
                    let mut outx = vec![0.0f32; big_rows];
                    let t = Instant::now();
                    for _ in 0..3 {
                        unsafe { kernel(&packed_amd, nb, &q8[..nb], &mut outx); }
                        std::hint::black_box(&outx);
                    }
                    let tx1 = t.elapsed().as_secs_f64() / 3.0;
                    let t = Instant::now();
                    for _ in 0..3 {
                        std::thread::scope(|scope| {
                            for (i, chunk) in outx.chunks_mut(rp).enumerate() {
                                let start = i * (rp / 8) * nb * block_amd;
                                let end = start + (rp / 8) * nb * block_amd;
                                let pslice = &packed_amd[start..end];
                                let yref = &q8[..nb];
                                scope.spawn(move || unsafe {
                                    kernel(pslice, nb, yref, chunk);
                                });
                            }
                        });
                    }
                    let tx4 = t.elapsed().as_secs_f64() / 3.0;
                    let dx = out.iter().zip(&outx).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    eprintln!("Q6_K VNNI256{label} STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {dx:e}", bytes as f64 / tx1 / 1e9, bytes as f64 / tx4 / 1e9);
                }
                let mut out5 = vec![0.0f32; big_rows];
                let t = Instant::now();
                for _ in 0..3 {
                    unsafe { x86_packed::gemv_q6_vnni512_opt(&packed_data, nb, &q8[..nb], &mut out5); }
                    std::hint::black_box(&out5);
                }
                let td1 = t.elapsed().as_secs_f64() / 3.0;
                let t = Instant::now();
                for _ in 0..3 {
                    std::thread::scope(|scope| {
                        for (i, chunk) in out5.chunks_mut(rp).enumerate() {
                            let start = i * (rp / 8) * nb * block;
                            let end = start + (rp / 8) * nb * block;
                            let pslice = &packed_data[start..end];
                            let yref = &q8[..nb];
                            scope.spawn(move || unsafe {
                                x86_packed::gemv_q6_vnni512_opt(pslice, nb, yref, chunk);
                            });
                        }
                    });
                }
                let td4 = t.elapsed().as_secs_f64() / 3.0;
                let d5 = out.iter().zip(&out5).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("Q6_K VNNI512OPT STREAM: 1t {:.1} GB/s, 4t {:.1} GB/s, maxdiff {d5:e}", bytes as f64 / td1 / 1e9, bytes as f64 / td4 / 1e9);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_ops_accuracy() {
        if !x86::avx2_fma_available() {
            eprintln!("x86 ops: AVX2 unavailable; skipping accuracy test");
            return;
        }
        let mut rng = 0x1357_9bdf_2468_ace0u64;
        let n = 1000usize;
        let ctx = ComputeContext::new(KernelBackend::Neon, 1).unwrap();
        let scalar = ComputeContext::new(KernelBackend::Scalar, 1).unwrap();
        // exp accuracy over silu/softmax range
        let xs: Vec<f32> = (0..4096).map(|i| -(i as f32) * 0.02).collect();
        let mut max_rel = 0.0f32;
        if x86::avx512f_bw_available() {
            for c in xs.chunks_exact(16) {
                let v = unsafe { x86_ops::exp512(core::arch::x86_64::_mm512_loadu_ps(c.as_ptr())) };
                let mut got = [0.0f32; 16];
                unsafe { core::arch::x86_64::_mm512_storeu_ps(got.as_mut_ptr(), v) };
                for (g, &x) in got.iter().zip(c) {
                    let e = x.exp();
                    if e > 1e-30 { max_rel = max_rel.max(((g - e) / e).abs()); }
                }
            }
        } else {
            for c in xs.chunks_exact(8) {
                let v = unsafe { x86_ops::exp256_bench(c) };
                for (g, &x) in v.iter().zip(c) {
                    let e = x.exp();
                    if e > 1e-30 { max_rel = max_rel.max(((g - e) / e).abs()); }
                }
            }
        }
        eprintln!("x86_ops exp max_rel={max_rel:e}");
        assert!(max_rel < 1e-5, "exp rel err {max_rel}");
        // dot_f32
        let a: Vec<f32> = (0..128).map(|_| rand_f32(&mut rng, 1.5)).collect();
        let b: Vec<f32> = (0..128).map(|_| rand_f32(&mut rng, 1.5)).collect();
        let ds = scalar::dot_f32(&a, &b);
        let dg = dot_f32(&ctx, &a, &b);
        eprintln!("x86_ops dot scalar={ds} auto={dg} diff={:e}", dg - ds);
        assert!((dg - ds).abs() < 1e-3);
        // silu_mul
        let gate: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng, 8.0)).collect();
        let up: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng, 2.0)).collect();
        let mut gs = gate.clone(); let mut ga = gate.clone();
        silu_mul(&scalar, &mut gs, &up);
        silu_mul(&ctx, &mut ga, &up);
        let err = gs.iter().zip(&ga).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        eprintln!("x86_ops silu max_abs={err:e}");
        assert!(err < 1e-4);
        // softmax
        let mut ss: Vec<f32> = (0..777).map(|_| rand_f32(&mut rng, 12.0)).collect();
        let mut sa = ss.clone();
        softmax(&scalar, &mut ss); softmax(&ctx, &mut sa);
        let err = ss.iter().zip(&sa).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        eprintln!("x86_ops softmax max_abs={err:e}");
        assert!(err < 1e-5);
        // rmsnorm
        let x: Vec<f32> = (0..896).map(|_| rand_f32(&mut rng, 2.0)).collect();
        let w: Vec<f32> = (0..896).map(|_| 0.5 + rand_f32(&mut rng, 0.5).abs()).collect();
        let mut os=vec![0.0f32;896]; let mut oa=vec![0.0f32;896];
        rmsnorm(&scalar,&x,&w,&mut os,1e-5); rmsnorm(&ctx,&x,&w,&mut oa,1e-5);
        let err=os.iter().zip(&oa).map(|(a,b)|(a-b).abs()).fold(0.0f32,f32::max);
        eprintln!("x86_ops rmsnorm max_abs={err:e}");
        assert!(err < 1e-4);
        // weighted_sum
        let n_vec=37; let dim=64;
        let ws: Vec<f32>=(0..n_vec).map(|_| rand_f32(&mut rng,1.0)).collect();
        let v: Vec<f32>=(0..n_vec*dim).map(|_| rand_f32(&mut rng,1.0)).collect();
        let mut os=vec![0.0f32;dim]; let mut oa=vec![0.0f32;dim];
        weighted_sum(&scalar,&ws,&v,&mut os,n_vec,dim); weighted_sum(&ctx,&ws,&v,&mut oa,n_vec,dim);
        let err=os.iter().zip(&oa).map(|(a,b)|(a-b).abs()).fold(0.0f32,f32::max);
        eprintln!("x86_ops weighted max_abs={err:e}");
        assert!(err < 1e-4);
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
