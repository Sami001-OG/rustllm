//! Shared GPU backend plumbing for feature-gated CUDA / Metal / Vulkan crates.
//!
//! The concrete GPU crates implement [`GpuDevice`] and [`GpuResident`] with
//! their per-platform APIs and expose `pub type XBackend = GpuBackend<XDevice>`.
//! `GpuBackend` implements [`Backend`] and provides both hybrid layer splitting
//! and a device-resident forward for GPU-pinned dense layers. The resident path
//! keeps activations, norms, RoPE, KV updates, attention and projections on the
//! device for layers `0..gpu_layers` and only copies the hidden state at the
//! hybrid boundary (or the final logits when every layer and the LM head run
//! on the GPU).

use crate::backend::{Backend, CpuBackend};
use crate::budget::GpuMemoryInfo;
use crate::config::ModelConfig;
use crate::error::CoreError;
use crate::kv_cache::{KvCache, KvCacheDtype};
use crate::model::{FfnWeights, LayerWeights, ModelWeights};
use rustllm_kernels::quant::TensorType;
use rustllm_kernels::{KernelBackend, MatWeight, QuantScratch, Resolved, RopeLayout};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Weight formats with native GPU dequant-GEMV kernels.
#[inline]
pub fn gpu_supported_weight_type(ty: TensorType) -> bool {
    matches!(
        ty,
        TensorType::F32
            | TensorType::F16
            | TensorType::Q4_K
            | TensorType::Q5_0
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

    /// Whether uploaded weights are copied into device memory and the host
    /// mmap pages can be advised `MADV_DONTNEED` afterwards (false for unified
    /// memory backends that wrap host pointers zero-copy).
    fn can_release_host_weight_pages(&self) -> bool {
        true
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

/// Device-resident tensor/operation interface used by the shared hybrid
/// layer loop. Implementations launch kernels directly against persistent GPU
/// buffers without copying through the host for each operation.
pub trait GpuResident: GpuDevice {
    /// Persistent F32 device tensor (activations, norms, biases, RoPE tables).
    type F32Tensor: Send + Sync;

    fn f32_alloc(&self, len: usize) -> Result<Self::F32Tensor, CoreError>;
    fn f32_upload(&self, data: &[f32]) -> Result<Self::F32Tensor, CoreError>;
    fn f32_write(
        &self,
        dst: &Self::F32Tensor,
        offset: usize,
        data: &[f32],
    ) -> Result<(), CoreError>;
    fn f32_read(
        &self,
        src: &Self::F32Tensor,
        offset: usize,
        out: &mut [f32],
    ) -> Result<(), CoreError>;

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_rows_dev(
        &self,
        x: &Self::F32Tensor,
        x_off: usize,
        w: &Self::F32Tensor,
        out: &Self::F32Tensor,
        out_off: usize,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), CoreError>;

    #[allow(clippy::too_many_arguments)]
    fn gemm_dev(
        &self,
        ty: TensorType,
        weight: &Self::Buffer,
        xs: &Self::F32Tensor,
        xs_off: usize,
        batch: usize,
        ncols: usize,
        nrows: usize,
        out: &Self::F32Tensor,
        out_off: usize,
    ) -> Result<(), CoreError>;

    #[allow(clippy::too_many_arguments)]
    fn rope_dev(
        &self,
        layout: RopeLayout,
        x: &Self::F32Tensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        cos: &Self::F32Tensor,
        sin: &Self::F32Tensor,
    ) -> Result<(), CoreError>;

    #[allow(clippy::too_many_arguments)]
    fn copy_kv_dev(
        &self,
        cfg: &ModelConfig,
        layer: usize,
        start_pos: usize,
        k: &Self::F32Tensor,
        v: &Self::F32Tensor,
        n_tokens: usize,
    ) -> Result<(), CoreError>;

    #[allow(clippy::too_many_arguments)]
    fn attention_dev(
        &self,
        cfg: &ModelConfig,
        layer: usize,
        q: &Self::F32Tensor,
        n_tokens: usize,
        start_pos: usize,
        out: &Self::F32Tensor,
    ) -> Result<(), CoreError>;

    fn swiglu_dev(
        &self,
        gate: &Self::F32Tensor,
        up: &Self::F32Tensor,
        n: usize,
    ) -> Result<(), CoreError>;

    fn add_residual_dev(
        &self,
        dst: &Self::F32Tensor,
        dst_off: usize,
        src: &Self::F32Tensor,
        src_off: usize,
        n: usize,
    ) -> Result<(), CoreError>;

    fn bias_add_dev(
        &self,
        out: &Self::F32Tensor,
        out_off: usize,
        bias: &Self::F32Tensor,
        batch: usize,
        nrows: usize,
    ) -> Result<(), CoreError>;

    fn copy_f32_dev(
        &self,
        dst: &Self::F32Tensor,
        dst_off: usize,
        src: &Self::F32Tensor,
        src_off: usize,
        n: usize,
    ) -> Result<(), CoreError>;

    /// Wait for all queued resident work to complete on the device stream.
    fn sync_dev(&self) -> Result<(), CoreError>;
}

/// Ask the OS to drop clean, file-backed mmap pages for a weight tensor that
/// has just been copied to VRAM, keeping host RSS/VmHWM near the planned CPU
/// budget for fully offloaded models. Page-aligned to include partial edges.
#[cfg(unix)]
fn release_host_weight_pages(data: &[u8]) {
    if data.is_empty() {
        return;
    }
    const PAGE: usize = 4096;
    let start = (data.as_ptr() as usize) & !(PAGE - 1);
    let end = ((data.as_ptr() as usize) + data.len() + PAGE - 1) & !(PAGE - 1);
    unsafe {
        libc::madvise(
            start as *mut libc::c_void,
            end - start,
            libc::MADV_DONTNEED,
        );
    }
}

#[cfg(not(unix))]
fn release_host_weight_pages(_data: &[u8]) {}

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

struct ResidentNorms<D: GpuResident> {
    attn: D::F32Tensor,
    ffn: D::F32Tensor,
}

/// Persistent activation buffers and per-layer vectors for the resident loop.
struct ResidentState<D: GpuResident> {
    limit: usize,
    max_batch: usize,
    dense_ok: bool,
    x: D::F32Tensor,
    xb: D::F32Tensor,
    q: D::F32Tensor,
    k: D::F32Tensor,
    v: D::F32Tensor,
    attn_out: D::F32Tensor,
    proj: D::F32Tensor,
    gate: D::F32Tensor,
    up: D::F32Tensor,
    rope_cos: D::F32Tensor,
    rope_sin: D::F32Tensor,
    x_last: D::F32Tensor,
    logits: D::F32Tensor,
    norms: Vec<ResidentNorms<D>>,
    output_norm: Option<D::F32Tensor>,
}

/// Generic hybrid GPU/CPU backend. Layers `< gpu_layers` execute on `D`;
/// remaining layers execute on the CPU SIMD backend without changing
/// numerical semantics.
pub struct GpuBackend<D: GpuDevice + GpuResident> {
    device: D,
    cpu: CpuBackend,
    layer_limit: Option<usize>,
    gpu_layers: AtomicUsize,
    active_layer: AtomicUsize,
    weights: Mutex<HashMap<WeightKey, D::Buffer>>,
    biases: Mutex<HashMap<WeightKey, D::F32Tensor>>,
    resident: Option<ResidentState<D>>,
}

impl<D: GpuDevice + GpuResident> GpuBackend<D> {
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
            biases: Mutex::new(HashMap::new()),
            resident: None,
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

    fn preload_one(
        cache: &mut HashMap<WeightKey, D::Buffer>,
        biases: &mut HashMap<WeightKey, D::F32Tensor>,
        device: &D,
        mw: &MatWeight<'_>,
    ) -> Result<(), CoreError> {
        if !gpu_supported_weight_type(mw.ty) {
            return Ok(());
        }
        let key = WeightKey::new(mw);
        if let std::collections::hash_map::Entry::Vacant(slot) = cache.entry(key) {
            let buf = unsafe { device.upload_weights_static(mw.data) }?;
            slot.insert(buf);
            if device.can_release_host_weight_pages() {
                release_host_weight_pages(mw.data);
            }
        }
        if let Some(bias) = mw.bias {
            if let std::collections::hash_map::Entry::Vacant(slot) = biases.entry(key) {
                slot.insert(device.f32_upload(bias)?);
            }
        }
        Ok(())
    }

    fn preload_layer(
        cache: &mut HashMap<WeightKey, D::Buffer>,
        biases: &mut HashMap<WeightKey, D::F32Tensor>,
        device: &D,
        lw: &LayerWeights<'_>,
    ) -> Result<(), CoreError> {
        for mw in [&lw.attn_q, &lw.attn_k, &lw.attn_v, &lw.attn_output] {
            Self::preload_one(cache, biases, device, mw)?;
        }
        match &lw.ffn {
            FfnWeights::Dense { gate, up, down } => {
                Self::preload_one(cache, biases, device, gate)?;
                Self::preload_one(cache, biases, device, up)?;
                Self::preload_one(cache, biases, device, down)?;
            }
            FfnWeights::Moe(m) => {
                Self::preload_one(cache, biases, device, &m.router)?;
                if let Some(g) = &m.shared_gate {
                    Self::preload_one(cache, biases, device, g)?;
                }
                if let Some(u) = &m.shared_up {
                    Self::preload_one(cache, biases, device, u)?;
                }
                if let Some(d) = &m.shared_down {
                    Self::preload_one(cache, biases, device, d)?;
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
                    Self::preload_one(cache, biases, device, &gate)?;
                    Self::preload_one(cache, biases, device, &up)?;
                    Self::preload_one(cache, biases, device, &down)?;
                }
            }
        }
        Ok(())
    }

    fn check_supported(layer: usize, mw: &MatWeight<'_>) -> Result<(), CoreError> {
        if !gpu_supported_weight_type(mw.ty) {
            return Err(CoreError::Unsupported(format!(
                "GPU layer {layer}: weight type {} has no native GPU kernel; use --gpu-layers off or reduce --gpu-layers",
                mw.ty.name()
            )));
        }
        Ok(())
    }
}

impl<D: GpuDevice + GpuResident> Backend for GpuBackend<D> {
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
        let mut biases = self
            .biases
            .lock()
            .map_err(|_| CoreError::Kernel("GPU bias cache mutex poisoned".into()))?;
        cache.clear();
        biases.clear();
        self.resident = None;
        if limit == 0 {
            return Ok(());
        }
        for (i, lw) in weights.layers.iter().take(limit).enumerate() {
            Self::check_supported(i, &lw.attn_q)?;
            Self::check_supported(i, &lw.attn_k)?;
            Self::check_supported(i, &lw.attn_v)?;
            Self::check_supported(i, &lw.attn_output)?;
            match &lw.ffn {
                FfnWeights::Dense { gate, up, down } => {
                    Self::check_supported(i, gate)?;
                    Self::check_supported(i, up)?;
                    Self::check_supported(i, down)?;
                }
                FfnWeights::Moe(m) => {
                    Self::check_supported(i, &m.router)?;
                    if !gpu_supported_weight_type(m.experts.gate.ty)
                        || !gpu_supported_weight_type(m.experts.up.ty)
                        || !gpu_supported_weight_type(m.experts.down.ty)
                    {
                        return Err(CoreError::Unsupported(format!(
                            "GPU layer {i}: MoE expert weight type {} is not supported on GPU",
                            m.experts.gate.ty.name()
                        )));
                    }
                }
            }
            Self::preload_layer(&mut cache, &mut biases, &self.device, lw)?;
        }
        if limit == cfg.n_layers {
            Self::preload_one(&mut cache, &mut biases, &self.device, &weights.output)?;
        }

        let mb = max_batch.max(1);
        let ne = cfg.n_embd;
        let qd = cfg.q_dim;
        let kvd = cfg.kv_dim;
        let ffn = cfg.n_ffn.max(1);
        let rope_half = (cfg.rope_dim / 2).max(1);
        let dense_ok = weights.layers.iter().take(limit).all(|lw| {
            matches!(lw.ffn, FfnWeights::Dense { .. })
                && lw.q_norm.is_none()
                && lw.k_norm.is_none()
        });
        let mut norms = Vec::with_capacity(limit);
        for lw in weights.layers.iter().take(limit) {
            norms.push(ResidentNorms {
                attn: self.device.f32_upload(lw.attn_norm)?,
                ffn: self.device.f32_upload(lw.ffn_norm)?,
            });
        }
        let output_norm = if limit == cfg.n_layers {
            Some(self.device.f32_upload(weights.output_norm)?)
        } else {
            None
        };
        let logits_len = if limit == cfg.n_layers {
            mb.saturating_mul(cfg.n_vocab).max(1)
        } else {
            1
        };
        let resident = ResidentState {
            limit,
            max_batch: mb,
            dense_ok,
            x: self.device.f32_alloc(mb * ne)?,
            xb: self.device.f32_alloc(mb * ne)?,
            q: self.device.f32_alloc(mb * qd)?,
            k: self.device.f32_alloc(mb * kvd)?,
            v: self.device.f32_alloc(mb * kvd)?,
            attn_out: self.device.f32_alloc(mb * qd)?,
            proj: self.device.f32_alloc(mb * ne)?,
            gate: self.device.f32_alloc(mb * ffn)?,
            up: self.device.f32_alloc(mb * ffn)?,
            rope_cos: self.device.f32_alloc(mb * rope_half)?,
            rope_sin: self.device.f32_alloc(mb * rope_half)?,
            x_last: self.device.f32_alloc(ne)?,
            logits: self.device.f32_alloc(logits_len)?,
            norms,
            output_norm,
        };
        self.resident = Some(resident);
        Ok(())
    }

    fn gpu_forward_resident(
        &self,
        cfg: &ModelConfig,
        weights: &ModelWeights<'_>,
        kv_dtype: KvCacheDtype,
        start_pos: usize,
        n_tokens: usize,
        hidden: &mut [f32],
        rope_cos: &[f32],
        rope_sin: &[f32],
        want_logits: bool,
        all_logits: bool,
        logits_out: &mut [f32],
    ) -> Result<usize, CoreError> {
        let Some(res) = self.resident.as_ref() else {
            return Ok(0);
        };
        if !res.dense_ok
            || res.limit == 0
            || kv_dtype != KvCacheDtype::F16
            || n_tokens == 0
            || n_tokens > res.max_batch
        {
            return Ok(0);
        }
        let ne = cfg.n_embd;
        let ffn = cfg.n_ffn;
        let vocab = cfg.n_vocab;
        let hd = cfg.head_dim;
        let rope_half = cfg.rope_dim / 2;
        if hidden.len() < n_tokens * ne
            || rope_cos.len() < n_tokens * rope_half
            || rope_sin.len() < n_tokens * rope_half
        {
            return Ok(0);
        }
        let dev = &self.device;
        let cache = self
            .weights
            .lock()
            .map_err(|_| CoreError::Kernel("GPU weight cache mutex poisoned".into()))?;
        let biases = self
            .biases
            .lock()
            .map_err(|_| CoreError::Kernel("GPU bias cache mutex poisoned".into()))?;

        dev.f32_write(&res.x, 0, &hidden[..n_tokens * ne])?;
        dev.f32_write(&res.rope_cos, 0, &rope_cos[..n_tokens * rope_half])?;
        dev.f32_write(&res.rope_sin, 0, &rope_sin[..n_tokens * rope_half])?;

        let gemm = |mw: &MatWeight<'_>,
                    xs: &D::F32Tensor,
                    xs_off: usize,
                    batch: usize,
                    out: &D::F32Tensor,
                    out_off: usize|
         -> Result<(), CoreError> {
            let key = WeightKey::new(mw);
            let wbuf = cache.get(&key).ok_or_else(|| {
                CoreError::Kernel(format!(
                    "GPU weight cache missing pinned {}x{} {}",
                    mw.nrows,
                    mw.ncols,
                    mw.ty.name()
                ))
            })?;
            dev.gemm_dev(
                mw.ty,
                wbuf,
                xs,
                xs_off,
                batch,
                mw.ncols,
                mw.nrows,
                out,
                out_off,
            )?;
            if let Some(b) = biases.get(&key) {
                dev.bias_add_dev(out, out_off, b, batch, mw.nrows)?;
            }
            Ok(())
        };

        for l in 0..res.limit {
            let lw = &weights.layers[l];
            let norms = &res.norms[l];
            dev.rmsnorm_rows_dev(
                &res.x,
                0,
                &norms.attn,
                &res.xb,
                0,
                n_tokens,
                ne,
                cfg.rms_eps,
            )?;
            gemm(&lw.attn_q, &res.xb, 0, n_tokens, &res.q, 0)?;
            gemm(&lw.attn_k, &res.xb, 0, n_tokens, &res.k, 0)?;
            gemm(&lw.attn_v, &res.xb, 0, n_tokens, &res.v, 0)?;
            dev.rope_dev(
                cfg.rope_layout,
                &res.q,
                n_tokens,
                cfg.n_head,
                hd,
                cfg.rope_dim,
                &res.rope_cos,
                &res.rope_sin,
            )?;
            dev.rope_dev(
                cfg.rope_layout,
                &res.k,
                n_tokens,
                cfg.n_head_kv,
                hd,
                cfg.rope_dim,
                &res.rope_cos,
                &res.rope_sin,
            )?;
            dev.copy_kv_dev(cfg, l, start_pos, &res.k, &res.v, n_tokens)?;
            dev.attention_dev(cfg, l, &res.q, n_tokens, start_pos, &res.attn_out)?;
            gemm(&lw.attn_output, &res.attn_out, 0, n_tokens, &res.proj, 0)?;
            dev.add_residual_dev(&res.x, 0, &res.proj, 0, n_tokens * ne)?;
            dev.rmsnorm_rows_dev(
                &res.x,
                0,
                &norms.ffn,
                &res.xb,
                0,
                n_tokens,
                ne,
                cfg.rms_eps,
            )?;
            let FfnWeights::Dense { gate, up, down } = &lw.ffn else {
                return Err(CoreError::Kernel(
                    "resident GPU layer has non-dense FFN".into(),
                ));
            };
            gemm(gate, &res.xb, 0, n_tokens, &res.gate, 0)?;
            gemm(up, &res.xb, 0, n_tokens, &res.up, 0)?;
            dev.swiglu_dev(&res.gate, &res.up, n_tokens * ffn)?;
            gemm(down, &res.gate, 0, n_tokens, &res.proj, 0)?;
            dev.add_residual_dev(&res.x, 0, &res.proj, 0, n_tokens * ne)?;
        }

        if res.limit == cfg.n_layers {
            if want_logits {
                let out_norm = res.output_norm.as_ref().ok_or_else(|| {
                    CoreError::Kernel("resident GPU output norm missing".into())
                })?;
                let rows = if all_logits { n_tokens } else { 1 };
                if all_logits {
                    dev.rmsnorm_rows_dev(
                        &res.x,
                        0,
                        out_norm,
                        &res.xb,
                        0,
                        rows,
                        ne,
                        cfg.rms_eps,
                    )?;
                } else {
                    dev.copy_f32_dev(
                        &res.x_last,
                        0,
                        &res.x,
                        (n_tokens - 1) * ne,
                        ne,
                    )?;
                    dev.rmsnorm_rows_dev(
                        &res.x_last,
                        0,
                        out_norm,
                        &res.xb,
                        0,
                        1,
                        ne,
                        cfg.rms_eps,
                    )?;
                }
                gemm(&weights.output, &res.xb, 0, rows, &res.logits, 0)?;
                if logits_out.len() < rows * vocab {
                    return Err(CoreError::Format("logits buffer size mismatch".into()));
                }
                dev.f32_read(&res.logits, 0, &mut logits_out[..rows * vocab])?;
            } else {
                dev.sync_dev()?;
            }
        } else {
            dev.f32_read(&res.x, 0, &mut hidden[..n_tokens * ne])?;
        }
        Ok(res.limit)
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
            let cache = self
                .weights
                .lock()
                .map_err(|_| CoreError::Kernel("GPU weight cache mutex poisoned".into()))?;
            for (w, mw) in weights.iter().enumerate() {
                if !gpu_supported_weight_type(mw.ty) {
                    return Err(CoreError::Unsupported(format!(
                        "GPU layer weight type {} has no native GPU kernel",
                        mw.ty.name()
                    )));
                }
                let key = WeightKey::new(mw);
                let Some(buf) = cache.get(&key) else {
                    return Err(CoreError::Kernel(format!(
                        "GPU weight missing from cache for pinned {}x{} {}",
                        mw.nrows,
                        mw.ncols,
                        mw.ty.name()
                    )));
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
        if self.on_gpu() {
            if let Err(e) = self.device.rmsnorm(x, w, out, eps) {
                eprintln!("rustllm GPU rmsnorm fallback: {e}");
                self.cpu.rmsnorm(x, w, out, eps);
            }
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
        if self.on_gpu() {
            if let Err(e) =
                self.device
                    .rope(layout, x, n_heads, head_dim, rope_dim, cos, sin)
            {
                eprintln!("rustllm GPU rope fallback: {e}");
                self.cpu
                    .rope(layout, x, n_heads, head_dim, rope_dim, cos, sin);
            }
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
        if self.on_gpu() {
            if let Err(e) = self.device.swiglu(gate, up) {
                eprintln!("rustllm GPU swiglu fallback: {e}");
                self.cpu.swiglu(gate, up);
            }
            return;
        }
        self.cpu.swiglu(gate, up);
    }

    fn softmax(&self, x: &mut [f32]) {
        if self.on_gpu() {
            if let Err(e) = self.device.softmax(x) {
                eprintln!("rustllm GPU softmax fallback: {e}");
                self.cpu.softmax(x);
            }
            return;
        }
        self.cpu.softmax(x);
    }

    fn add_residual(&self, dst: &mut [f32], src: &[f32]) {
        if self.on_gpu() {
            if let Err(e) = self.device.add_residual(dst, src) {
                eprintln!("rustllm GPU add_residual fallback: {e}");
                self.cpu.add_residual(dst, src);
            }
            return;
        }
        self.cpu.add_residual(dst, src);
    }

    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        if self.on_gpu() {
            if let Err(e) = self.device.axpy(dst, src, alpha) {
                eprintln!("rustllm GPU axpy fallback: {e}");
                self.cpu.axpy(dst, src, alpha);
            }
            return;
        }
        self.cpu.axpy(dst, src, alpha);
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        if self.on_gpu() {
            match self.device.dot(a, b) {
                Ok(v) => return v,
                Err(e) => eprintln!("rustllm GPU dot fallback: {e}"),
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
