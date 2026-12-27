//! Shared GPU backend plumbing for feature-gated CUDA / Metal / Vulkan crates.
//!
//! The concrete GPU crates implement [`GpuDevice`] with their per-platform
//! APIs and expose `pub type XBackend = GpuBackend<XDevice>`. `GpuBackend`
//! implements [`Backend`] and provides hybrid layer splitting: layers
//! `0..layer_limit` are routed to the GPU device, while remaining layers and
//! unsupported weight formats fall back seamlessly to the native CPU SIMD
//! backend. GPU-resident KV mirrors for pinned layers are updated alongside
//! the engine's KV cache so rollback/prefill semantics stay identical.

use crate::backend::{Backend, CpuBackend};
use crate::budget::GpuMemoryInfo;
use crate::config::ModelConfig;
use crate::error::CoreError;
use crate::kv_cache::{KvCache, KvCacheDtype};
use crate::model::{FfnWeights, ModelWeights};
use rustllm_kernels::quant::TensorType;
use rustllm_kernels::{KernelBackend, MatWeight, QuantScratch, Resolved, RopeLayout};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Weight formats with native GPU dequant-GEMV kernels. Other formats are
/// executed losslessly through the CPU fallback for that operation.
#[inline]
pub fn gpu_supported_weight_type(ty: TensorType) -> bool {
    matches!(
        ty,
        TensorType::F32
            | TensorType::Q4_K
            | TensorType::Q6_K
            | TensorType::Q8_0
            | TensorType::TQ1_0
            | TensorType::TQ2_0
    )
}

/// Low-level compute device implemented by `crates/gpu-{cuda,metal,vulkan}`.
///
/// All methods take `&self` and are internally synchronized by the device;
/// the engine invokes them from a single main thread (or serializes GPU
/// layer work through `parallel_for`).
pub trait GpuDevice: Send + Sync {
    /// Resident GPU buffer handle (raw quantized weights / embedding tables).
    type Buffer: Send + Sync;

    fn device_name(&self) -> String;
    fn memory_info(&self) -> GpuMemoryInfo;

    /// Allocate pinned staging buffers and GPU-resident KV cache mirrors.
    /// Called once during `Engine` construction before decode begins.
    fn prepare(
        &self,
        cfg: &ModelConfig,
        max_seq: usize,
        max_batch: usize,
        gpu_layers: usize,
    ) -> Result<(), CoreError>;

    /// Upload raw GGUF weight bytes (padded internally as needed).
    fn upload_weights(&self, data: &[u8]) -> Result<Self::Buffer, CoreError>;

    /// Upload weight bytes that are guaranteed to outlive the backend (model
    /// mmap slices during `prepare_model`). Backends with unified memory
    /// (Apple Metal) may wrap the slice zero-copy; the default copies.
    ///
    /// # Safety
    /// `data` must stay valid for at least as long as the returned buffer and
    /// this backend.
    unsafe fn upload_weights_static(&self, data: &[u8]) -> Result<Self::Buffer, CoreError> {
        self.upload_weights(data)
    }

    /// Quantized dequant-GEMV / batched GEMM: `out[t*nrows + row] =
    /// dot(W[row,:], xs[t*ncols..])` for `t in 0..batch`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        ty: TensorType,
        weight: &Self::Buffer,
        xs: &[f32],
        batch: usize,
        ncols: usize,
        nrows: usize,
        out: &mut [f32],
    ) -> Result<(), CoreError>;

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) -> Result<(), CoreError>;

    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        layout: RopeLayout,
        x: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), CoreError>;

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), CoreError>;
    fn softmax(&self, x: &mut [f32]) -> Result<(), CoreError>;
    fn add_residual(&self, dst: &mut [f32], src: &[f32]) -> Result<(), CoreError>;
    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) -> Result<(), CoreError>;
    fn dot(&self, a: &[f32], b: &[f32]) -> Result<f32, CoreError>;

    /// Append the current chunk's K/V rows to the GPU KV mirror for `layer`.
    #[allow(clippy::too_many_arguments)]
    fn copy_kv(
        &self,
        cfg: &ModelConfig,
        layer: usize,
        start_pos: usize,
        k: &[f32],
        v: &[f32],
        n_tokens: usize,
    ) -> Result<(), CoreError>;

    /// Online-softmax FlashAttention over the GPU KV mirror for `layer`.
    #[allow(clippy::too_many_arguments)]
    fn attention_gqa(
        &self,
        cfg: &ModelConfig,
        layer: usize,
        q: &[f32],
        n_tokens: usize,
        start_pos: usize,
        out: &mut [f32],
    ) -> Result<(), CoreError>;

    fn reset_kv(&self);
    fn truncate_kv(&self, new_len: usize);
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct WeightKey {
    ptr: usize,
    len: usize,
    ty: u32,
    nrows: usize,
    ncols: usize,
}

impl WeightKey {
    fn new(mw: &MatWeight<'_>) -> Self {
        Self {
            ptr: mw.data.as_ptr() as usize,
            len: mw.data.len(),
            ty: mw.ty.ggml_id(),
            nrows: mw.nrows,
            ncols: mw.ncols,
        }
    }
}

/// Generic hybrid GPU/CPU backend. Layers `< gpu_layers` execute on `D`;
/// remaining layers and unsupported weight formats execute on the CPU SIMD
/// backend without changing numerical semantics.
pub struct GpuBackend<D: GpuDevice> {
    device: D,
    cpu: CpuBackend,
    layer_limit: Option<usize>,
    gpu_layers: AtomicUsize,
    active_layer: AtomicUsize,
    weights: Mutex<HashMap<WeightKey, D::Buffer>>,
}

impl<D: GpuDevice> GpuBackend<D> {
    pub fn new(
        device: D,
        cpu: CpuBackend,
        layer_limit: Option<usize>,
    ) -> Result<Self, CoreError> {
        Ok(Self {
            device,
            cpu,
            layer_limit,
            gpu_layers: AtomicUsize::new(0),
            active_layer: AtomicUsize::new(0),
            weights: Mutex::new(HashMap::new()),
        })
    }

    pub fn device(&self) -> &D {
        &self.device
    }

    pub fn gpu_layer_count(&self) -> usize {
        self.gpu_layers.load(Ordering::Relaxed)
    }

    #[inline]
    fn on_gpu(&self) -> bool {
        self.active_layer.load(Ordering::Relaxed) < self.gpu_layers.load(Ordering::Relaxed)
    }

    fn preload(
        cache: &mut HashMap<WeightKey, D::Buffer>,
        device: &D,
        mw: &MatWeight<'_>,
    ) -> Result<(), CoreError> {
        if !gpu_supported_weight_type(mw.ty) {
            return Ok(());
        }
        let key = WeightKey::new(mw);
        if cache.contains_key(&key) {
            return Ok(());
        }
        let buf = unsafe { device.upload_weights_static(mw.data) }?;
        cache.insert(key, buf);
        Ok(())
    }

    fn preload_layer(
        cache: &mut HashMap<WeightKey, D::Buffer>,
        device: &D,
        lw: &crate::model::LayerWeights<'_>,
    ) -> Result<(), CoreError> {
        for mw in [&lw.attn_q, &lw.attn_k, &lw.attn_v, &lw.attn_output] {
            Self::preload(cache, device, mw)?;
        }
        match &lw.ffn {
            FfnWeights::Dense { gate, up, down } => {
                Self::preload(cache, device, gate)?;
                Self::preload(cache, device, up)?;
                Self::preload(cache, device, down)?;
            }
            FfnWeights::Moe(m) => {
                Self::preload(cache, device, &m.router)?;
                if let Some(g) = &m.shared_gate {
                    Self::preload(cache, device, g)?;
                }
                if let Some(u) = &m.shared_up {
                    Self::preload(cache, device, u)?;
                }
                if let Some(d) = &m.shared_down {
                    Self::preload(cache, device, d)?;
                }
                let ex = &m.experts;
                for e in 0..ex.n_expert {
                    let gate = MatWeight::new(
                        ex.gate.ty,
                        ex.gate_expert_slice(e),
                        ex.n_ff_exp,
                        ex.n_embd,
                    )
                    .map_err(CoreError::Kernel)?;
                    let up = MatWeight::new(
                        ex.up.ty,
                        ex.up_expert_slice(e),
                        ex.n_ff_exp,
                        ex.n_embd,
                    )
                    .map_err(CoreError::Kernel)?;
                    let down = MatWeight::new(
                        ex.down.ty,
                        ex.down_expert_slice(e),
                        ex.n_embd,
                        ex.n_ff_exp,
                    )
                    .map_err(CoreError::Kernel)?;
                    Self::preload(cache, device, &gate)?;
                    Self::preload(cache, device, &up)?;
                    Self::preload(cache, device, &down)?;
                }
            }
        }
        Ok(())
    }
}

impl<D: GpuDevice> Backend for GpuBackend<D> {
    fn prepare_model(
        &mut self,
        cfg: &ModelConfig,
        weights: &ModelWeights<'_>,
        max_seq: usize,
        max_batch: usize,
    ) -> Result<(), CoreError> {
        let limit = self.layer_limit.unwrap_or(cfg.n_layers).min(cfg.n_layers);
        self.device.prepare(cfg, max_seq, max_batch, limit)?;
        self.gpu_layers.store(limit, Ordering::Relaxed);
        self.active_layer.store(0, Ordering::Relaxed);
        let mut cache = self
            .weights
            .lock()
            .map_err(|_| CoreError::Kernel("GPU weight cache mutex poisoned".into()))?;
        cache.clear();
        for lw in weights.layers.iter().take(limit) {
            Self::preload_layer(&mut cache, &self.device, lw)?;
        }
        Ok(())
    }

    fn begin_layer(&self, layer: usize) {
        self.active_layer.store(layer, Ordering::Relaxed);
    }

    fn reset_kv(&self) {
        self.device.reset_kv();
    }

    fn truncate_kv(&self, new_len: usize) {
        self.device.truncate_kv(new_len);
    }

    fn matmul_quant(
        &self,
        weights: &[MatWeight<'_>],
        xs: &[f32],
        batch: usize,
        ys: &mut [&mut [f32]],
        quant: &mut QuantScratch,
        exact_batch: bool,
    ) -> Result<(), CoreError> {
        if self.on_gpu() && !weights.is_empty() {
            let mut ready = true;
            if let Ok(cache) = self.weights.lock() {
                for mw in weights {
                    if !gpu_supported_weight_type(mw.ty)
                        || !cache.contains_key(&WeightKey::new(mw))
                    {
                        ready = false;
                        break;
                    }
                }
                if ready {
                    for (w, mw) in weights.iter().enumerate() {
                        let Some(buf) = cache.get(&WeightKey::new(mw)) else {
                            return Err(CoreError::Kernel("GPU weight disappeared".into()));
                        };
                        self.device.gemm(
                            mw.ty,
                            buf,
                            xs,
                            batch,
                            mw.ncols,
                            mw.nrows,
                            ys[w],
                        )?;
                        if let Some(bias) = mw.bias {
                            for t in 0..batch {
                                let row = &mut ys[w][t * mw.nrows..(t + 1) * mw.nrows];
                                for (v, &b) in row.iter_mut().zip(bias.iter()) {
                                    *v += b;
                                }
                            }
                        }
                    }
                    return Ok(());
                }
            }
        }
        self.cpu
            .matmul_quant(weights, xs, batch, ys, quant, exact_batch)
    }

    fn matmul_quant_serial(
        &self,
        weights: &[MatWeight<'_>],
        xs: &[f32],
        batch: usize,
        ys: &mut [&mut [f32]],
        quant: &mut QuantScratch,
    ) -> Result<(), CoreError> {
        if self.on_gpu() {
            return self.matmul_quant(weights, xs, batch, ys, quant, false);
        }
        self.cpu
            .matmul_quant_serial(weights, xs, batch, ys, quant)
    }

    fn parallel_for(
        &self,
        n_tasks: usize,
        max_threads: usize,
        f: &(dyn Fn(usize, usize) + Sync),
    ) {
        if self.on_gpu() {
            for task in 0..n_tasks {
                f(0, task);
            }
        } else {
            self.cpu.parallel_for(n_tasks, max_threads, f);
        }
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
        if self.on_gpu() && self.device.rmsnorm(x, w, out, eps).is_ok() {
            return;
        }
        self.cpu.rmsnorm(x, w, out, eps);
    }

    fn rope(
        &self,
        layout: RopeLayout,
        x: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        cos: &[f32],
        sin: &[f32],
    ) {
        if self.on_gpu()
            && self
                .device
                .rope(layout, x, n_heads, head_dim, rope_dim, cos, sin)
                .is_ok()
        {
            return;
        }
        self.cpu
            .rope(layout, x, n_heads, head_dim, rope_dim, cos, sin);
    }

    fn attention_gqa(
        &self,
        cfg: &ModelConfig,
        kv: &KvCache,
        layer: usize,
        q: &[f32],
        n_tokens: usize,
        start_pos: usize,
        attn_k: &mut [f32],
        attn_v: &mut [f32],
        scores: &mut [f32],
        out: &mut [f32],
        prefix_exact_q8_k: bool,
    ) -> Result<(), CoreError> {
        // GPU FlashAttention reads the F16 GPU KV mirror. Q8_0 KV cache uses
        // per-channel K scales reconstructed on CPU, so attention falls back to
        // the CPU path for exact parity while matmuls remain on the GPU.
        if layer < self.gpu_layers.load(Ordering::Relaxed)
            && kv.dtype() == KvCacheDtype::F16
        {
            return self
                .device
                .attention_gqa(cfg, layer, q, n_tokens, start_pos, out);
        }
        self.cpu.attention_gqa(
            cfg,
            kv,
            layer,
            q,
            n_tokens,
            start_pos,
            attn_k,
            attn_v,
            scores,
            out,
            prefix_exact_q8_k,
        )
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) {
        if self.on_gpu() && self.device.swiglu(gate, up).is_ok() {
            return;
        }
        self.cpu.swiglu(gate, up);
    }

    fn softmax(&self, x: &mut [f32]) {
        if self.on_gpu() && self.device.softmax(x).is_ok() {
            return;
        }
        self.cpu.softmax(x);
    }

    fn add_residual(&self, dst: &mut [f32], src: &[f32]) {
        if self.on_gpu() && self.device.add_residual(dst, src).is_ok() {
            return;
        }
        self.cpu.add_residual(dst, src);
    }

    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        if self.on_gpu() && self.device.axpy(dst, src, alpha).is_ok() {
            return;
        }
        self.cpu.axpy(dst, src, alpha);
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        if self.on_gpu() {
            if let Ok(v) = self.device.dot(a, b) {
                return v;
            }
        }
        self.cpu.dot(a, b)
    }

    fn copy_kv(
        &self,
        cfg: &ModelConfig,
        kv: &mut KvCache,
        layer: usize,
        start_pos: usize,
        k: &[f32],
        v: &[f32],
        n_tokens: usize,
    ) -> Result<(), CoreError> {
        if layer < self.gpu_layers.load(Ordering::Relaxed) {
            // Keep the CPU KV cache metadata/rollback state in sync so
            // truncate/reset and Q8/F16 bookkeeping remain exact.
            self.cpu
                .copy_kv(cfg, kv, layer, start_pos, k, v, n_tokens)?;
            if kv.dtype() == KvCacheDtype::F16 {
                self.device
                    .copy_kv(cfg, layer, start_pos, k, v, n_tokens)?;
            }
            return Ok(());
        }
        self.cpu.copy_kv(cfg, kv, layer, start_pos, k, v, n_tokens)
    }

    #[inline]
    fn threads(&self) -> usize {
        self.cpu.threads()
    }

    #[inline]
    fn kernel_backend(&self) -> KernelBackend {
        self.cpu.kernel_backend()
    }

    #[inline]
    fn resolved(&self) -> Resolved {
        self.cpu.resolved()
    }
}
