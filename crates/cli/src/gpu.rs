//! Feature-gated GPU backend selection and hybrid engine construction.
//!
//! Default CPU builds alias `CliBackend` to `CpuBackend` and link zero GPU
//! code/dependencies. With `--features vulkan|cuda|metal`, GPU backends are
//! probed at runtime and wrapped in a static enum implementing `Backend` so
//! the CLI keeps one monomorphized engine path (GPU layers + CPU fallback).

use rustllm_core::budget::GpuMemoryInfo;

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
use rustllm_core::{
    Backend, CoreError, CpuBackend, Engine, EngineConfig, KvCache, Model, ModelConfig,
    ModelWeights,
};
#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
use rustllm_kernels::{KernelBackend, MatWeight, QuantScratch, Resolved, RopeLayout};
#[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
use rustllm_core::{Engine, EngineConfig, Model};

#[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
pub type CliBackend = rustllm_core::CpuBackend;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum GpuKind {
    Cuda,
    Metal,
    Vulkan,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuProbe {
    pub kind: GpuKind,
    pub memory: GpuMemoryInfo,
}

/// Probe compiled-in GPU backends (first working device wins). Returns None in
/// CPU-only builds or when no GPU backend/driver is available.
pub fn probe_gpu() -> Option<GpuProbe> {
    #[cfg(feature = "metal")]
    if let Some(memory) = rustllm_gpu_metal::query_device_memory() {
        return Some(GpuProbe { kind: GpuKind::Metal, memory });
    }
    #[cfg(feature = "cuda")]
    if let Some(memory) = rustllm_gpu_cuda::query_device_memory() {
        return Some(GpuProbe { kind: GpuKind::Cuda, memory });
    }
    #[cfg(feature = "vulkan")]
    if let Some(memory) = rustllm_gpu_vulkan::query_device_memory() {
        return Some(GpuProbe { kind: GpuKind::Vulkan, memory });
    }
    None
}

#[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
pub fn build_engine<'m>(
    model: &'m Model,
    cfg: EngineConfig,
    _gpu: Option<GpuKind>,
    _pinned: usize,
    _threads: usize,
) -> Result<Engine<'m, CliBackend>, String> {
    Engine::new(model, cfg).map_err(|e| e.to_string())
}

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
pub enum ActiveBackend {
    Cpu(CpuBackend),
    #[cfg(feature = "cuda")]
    Cuda(rustllm_gpu_cuda::CudaBackend),
    #[cfg(feature = "metal")]
    Metal(rustllm_gpu_metal::MetalBackend),
    #[cfg(feature = "vulkan")]
    Vulkan(rustllm_gpu_vulkan::VulkanBackend),
}

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
pub type CliBackend = ActiveBackend;

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
impl Backend for ActiveBackend {
    fn prepare_model(
        &mut self,
        cfg: &ModelConfig,
        weights: &ModelWeights<'_>,
        max_seq: usize,
        max_batch: usize,
    ) -> Result<(), CoreError> {
        match self {
            Self::Cpu(b) => b.prepare_model(cfg, weights, max_seq, max_batch),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.prepare_model(cfg, weights, max_seq, max_batch),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.prepare_model(cfg, weights, max_seq, max_batch),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.prepare_model(cfg, weights, max_seq, max_batch),
        }
    }

    fn begin_layer(&self, layer: usize) {
        match self {
            Self::Cpu(b) => b.begin_layer(layer),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.begin_layer(layer),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.begin_layer(layer),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.begin_layer(layer),
        }
    }

    fn reset_kv(&self) {
        match self {
            Self::Cpu(b) => b.reset_kv(),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.reset_kv(),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.reset_kv(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.reset_kv(),
        }
    }

    fn truncate_kv(&self, new_len: usize) {
        match self {
            Self::Cpu(b) => b.truncate_kv(new_len),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.truncate_kv(new_len),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.truncate_kv(new_len),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.truncate_kv(new_len),
        }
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
        match self {
            Self::Cpu(b) => b.matmul_quant(weights, xs, batch, ys, quant, exact_batch),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.matmul_quant(weights, xs, batch, ys, quant, exact_batch),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.matmul_quant(weights, xs, batch, ys, quant, exact_batch),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.matmul_quant(weights, xs, batch, ys, quant, exact_batch),
        }
    }

    fn matmul_quant_serial(
        &self,
        weights: &[MatWeight<'_>],
        xs: &[f32],
        batch: usize,
        ys: &mut [&mut [f32]],
        quant: &mut QuantScratch,
    ) -> Result<(), CoreError> {
        match self {
            Self::Cpu(b) => b.matmul_quant_serial(weights, xs, batch, ys, quant),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.matmul_quant_serial(weights, xs, batch, ys, quant),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.matmul_quant_serial(weights, xs, batch, ys, quant),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.matmul_quant_serial(weights, xs, batch, ys, quant),
        }
    }

    fn parallel_for(
        &self,
        n_tasks: usize,
        max_threads: usize,
        f: &(dyn Fn(usize, usize) + Sync),
    ) {
        match self {
            Self::Cpu(b) => b.parallel_for(n_tasks, max_threads, f),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.parallel_for(n_tasks, max_threads, f),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.parallel_for(n_tasks, max_threads, f),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.parallel_for(n_tasks, max_threads, f),
        }
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
        match self {
            Self::Cpu(b) => b.rmsnorm(x, w, out, eps),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.rmsnorm(x, w, out, eps),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.rmsnorm(x, w, out, eps),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.rmsnorm(x, w, out, eps),
        }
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
        match self {
            Self::Cpu(b) => b.rope(layout, x, n_heads, head_dim, rope_dim, cos, sin),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.rope(layout, x, n_heads, head_dim, rope_dim, cos, sin),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.rope(layout, x, n_heads, head_dim, rope_dim, cos, sin),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.rope(layout, x, n_heads, head_dim, rope_dim, cos, sin),
        }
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
        match self {
            Self::Cpu(b) => b.attention_gqa(cfg, kv, layer, q, n_tokens, start_pos, attn_k, attn_v, scores, out, prefix_exact_q8_k),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.attention_gqa(cfg, kv, layer, q, n_tokens, start_pos, attn_k, attn_v, scores, out, prefix_exact_q8_k),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.attention_gqa(cfg, kv, layer, q, n_tokens, start_pos, attn_k, attn_v, scores, out, prefix_exact_q8_k),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.attention_gqa(cfg, kv, layer, q, n_tokens, start_pos, attn_k, attn_v, scores, out, prefix_exact_q8_k),
        }
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) {
        match self {
            Self::Cpu(b) => b.swiglu(gate, up),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.swiglu(gate, up),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.swiglu(gate, up),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.swiglu(gate, up),
        }
    }

    fn softmax(&self, x: &mut [f32]) {
        match self {
            Self::Cpu(b) => b.softmax(x),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.softmax(x),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.softmax(x),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.softmax(x),
        }
    }

    fn add_residual(&self, dst: &mut [f32], src: &[f32]) {
        match self {
            Self::Cpu(b) => b.add_residual(dst, src),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.add_residual(dst, src),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.add_residual(dst, src),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.add_residual(dst, src),
        }
    }

    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        match self {
            Self::Cpu(b) => b.axpy(dst, src, alpha),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.axpy(dst, src, alpha),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.axpy(dst, src, alpha),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.axpy(dst, src, alpha),
        }
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Self::Cpu(be) => be.dot(a, b),
            #[cfg(feature = "cuda")]
            Self::Cuda(be) => be.dot(a, b),
            #[cfg(feature = "metal")]
            Self::Metal(be) => be.dot(a, b),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(be) => be.dot(a, b),
        }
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
        match self {
            Self::Cpu(b) => b.copy_kv(cfg, kv, layer, start_pos, k, v, n_tokens),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.copy_kv(cfg, kv, layer, start_pos, k, v, n_tokens),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.copy_kv(cfg, kv, layer, start_pos, k, v, n_tokens),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.copy_kv(cfg, kv, layer, start_pos, k, v, n_tokens),
        }
    }

    fn threads(&self) -> usize {
        match self {
            Self::Cpu(b) => b.threads(),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.threads(),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.threads(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.threads(),
        }
    }

    fn kernel_backend(&self) -> KernelBackend {
        match self {
            Self::Cpu(b) => b.kernel_backend(),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.kernel_backend(),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.kernel_backend(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.kernel_backend(),
        }
    }

    fn resolved(&self) -> Resolved {
        match self {
            Self::Cpu(b) => b.resolved(),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.resolved(),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.resolved(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => b.resolved(),
        }
    }
}

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
fn cpu_backend(cfg: &EngineConfig) -> Result<CpuBackend, String> {
    CpuBackend::new(cfg.backend, cfg.threads.max(1)).map_err(|e| e.to_string())
}

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
pub fn build_engine<'m>(
    model: &'m Model,
    cfg: EngineConfig,
    gpu: Option<GpuKind>,
    pinned: usize,
    threads: usize,
) -> Result<Engine<'m, CliBackend>, String> {
    if let Some(kind) = gpu {
        if pinned > 0 {
            let backend = match kind {
                #[cfg(feature = "cuda")]
                GpuKind::Cuda => ActiveBackend::Cuda(
                    rustllm_gpu_cuda::new_backend(Some(pinned), threads)
                        .map_err(|e| e.to_string())?,
                ),
                #[cfg(feature = "metal")]
                GpuKind::Metal => ActiveBackend::Metal(
                    rustllm_gpu_metal::new_backend(Some(pinned), threads)
                        .map_err(|e| e.to_string())?,
                ),
                #[cfg(feature = "vulkan")]
                GpuKind::Vulkan => ActiveBackend::Vulkan(
                    rustllm_gpu_vulkan::new_backend(Some(pinned), threads)
                        .map_err(|e| e.to_string())?,
                ),
                #[allow(unreachable_patterns)]
                _ => return Err("requested GPU backend is not compiled in".into()),
            };
            return Engine::new_with_backend(model, cfg, backend).map_err(|e| e.to_string());
        }
    }
    let backend = ActiveBackend::Cpu(cpu_backend(&cfg)?);
    Engine::new_with_backend(model, cfg, backend).map_err(|e| e.to_string())
}
