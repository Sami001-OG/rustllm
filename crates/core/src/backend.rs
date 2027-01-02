//! Execution backend abstraction (`Backend` trait + CPU implementation).
//!
//! `Engine` is generic over `Backend` so the CPU path is monomorphized with no
//! vtable dispatch, while future GPU backends (CUDA / Metal / Vulkan) can
//! implement the same trait. Every hot transformer operation in the forward
//! pass is routed through this trait:
//!
//! * `matmul_quant` — quantized matrix-vector / batched matrix-matrix products
//! * `rmsnorm`
//! * `rope`
//! * `attention_gqa` — KV materialization + causal grouped-query attention
//! * `swiglu`
//! * `softmax`
//! * `add_residual`
//! * `copy_kv` — token KV vectors into the cache

use crate::config::ModelConfig;
use crate::error::CoreError;
use crate::kv_cache::{KvCache, KvCacheDtype};
use crate::model::ModelWeights;
use rustllm_kernels::{
    self as kernels, ComputeContext, KernelBackend, MatWeight, MoeBatchScratch, MoeDecodeScratch, MoeFfnExpert,
    QuantScratch, Resolved, RopeLayout, TensorType,
};

/// Static-dispatch execution backend used by [`crate::Engine`].
pub trait Backend: Sync {
    /// Quantized matrix multiply over one or more weight matrices sharing the
    /// same activation batch.
    fn matmul_quant(
        &self,
        weights: &[MatWeight<'_>],
        xs: &[f32],
        batch: usize,
        ys: &mut [&mut [f32]],
        quant: &mut QuantScratch,
        exact_batch: bool,
    ) -> Result<(), CoreError>;

    /// Serial variant for use inside an outer thread-pool dispatch.
    fn matmul_quant_serial(
        &self,
        weights: &[MatWeight<'_>],
        xs: &[f32],
        batch: usize,
        ys: &mut [&mut [f32]],
        quant: &mut QuantScratch,
    ) -> Result<(), CoreError> {
        self.matmul_quant(weights, xs, batch, ys, quant, false)
    }

    /// Run `f(worker_id, task)` using at most `max_threads` workers, without
    /// nesting thread-pool jobs. Default is sequential for non-CPU backends.
    fn parallel_for(
        &self,
        n_tasks: usize,
        max_threads: usize,
        f: &(dyn Fn(usize, usize) + Sync),
    ) {
        let _ = max_threads;
        for task in 0..n_tasks {
            f(0, task);
        }
    }

    /// Whether [`Backend::moe_decode`] can run a single-token fused expert
    /// FFN with these matrix types and dimensions. Default: false.
    fn moe_decode_supported(
        &self,
        gate_ty: TensorType,
        up_ty: TensorType,
        down_ty: TensorType,
        ncols_in: usize,
        width: usize,
    ) -> bool {
        let _ = (gate_ty, up_ty, down_ty, ncols_in, width);
        false
    }

    /// Fused single-token expert FFN decode (gate/up/SwiGLU/down for all
    /// selected experts in one call using `scratch`). Returns `Ok(false)` when
    /// unsupported; the default backend leaves `scratch` untouched.
    fn moe_decode(
        &self,
        experts: &[MoeFfnExpert<'_>],
        x: &[f32],
        scratch: &mut MoeDecodeScratch<'_>,
    ) -> Result<bool, CoreError> {
        let _ = (experts, x, scratch);
        Ok(false)
    }

    /// Fused batched (prefill/verification) expert FFN for `n_tokens` tokens.
    /// Default: unsupported (`Ok(false)`).
    #[allow(clippy::too_many_arguments)]
    fn moe_decode_batch(
        &self,
        experts: &[MoeFfnExpert<'_>],
        x: &[f32],
        n_tokens: usize,
        selected: &[u32],
        route_weights: &[f32],
        unique_experts: &[u32],
        scratch: &mut MoeBatchScratch<'_>,
    ) -> Result<bool, CoreError> {
        let _ = (experts, x, n_tokens, selected, route_weights, unique_experts, scratch);
        Ok(false)
    }

    /// RMSNorm: `out = x / rms(x) * w`.
    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32);

    /// Apply RoPE in place to `n_heads` heads.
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
    );

    /// Append the current chunk's K/V rows to the cache and compute causal GQA
    /// attention for all tokens in the chunk.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<(), CoreError>;

    /// Fused SiLU-gated linear unit: `gate[i] = silu(gate[i]) * up[i]`.
    fn swiglu(&self, gate: &mut [f32], up: &[f32]);

    /// Numerically stable in-place softmax.
    fn softmax(&self, x: &mut [f32]);

    /// Residual add: `dst += src`.
    fn add_residual(&self, dst: &mut [f32], src: &[f32]);

    /// Scaled vector accumulation: `dst += alpha * src` (MoE expert mixing).
    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32);

    /// Dot product of two equal-length F32 vectors (shared-expert gate).
    fn dot(&self, a: &[f32], b: &[f32]) -> f32;

    /// Append `n_tokens` of K and V vectors for one layer into the KV cache.
    #[allow(clippy::too_many_arguments)]
    fn copy_kv(
        &self,
        cfg: &ModelConfig,
        kv: &mut KvCache,
        layer: usize,
        start_pos: usize,
        k: &[f32],
        v: &[f32],
        n_tokens: usize,
    ) -> Result<(), CoreError>;

    /// Device-resident forward for the leading GPU-pinned dense layers.
    ///
    /// The caller has already dequantized the chunk's token embeddings into
    /// `hidden` (`n_tokens * n_embd`) and computed RoPE tables (`n_tokens *
    /// rope_half`). Implementations keep every activation, KV mirror update,
    /// norm, RoPE, attention and projection on the device for layers
    /// `0..gpu_layers`, downloading only the boundary hidden state (partial
    /// hybrid) or the final logits (all layers + LM head resident).
    ///
    /// Returns the number of leading layers executed (`0` when the backend
    /// cannot take the resident path for this model/chunk, in which case the
    /// engine runs its per-op path). `want_logits && all_logits == false` asks
    /// for only the last token's logits; `all_logits` asks for every token.
    #[allow(clippy::too_many_arguments)]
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
        let _ = (
            cfg, weights, kv_dtype, start_pos, n_tokens, hidden, rope_cos, rope_sin,
            want_logits, all_logits, logits_out,
        );
        Ok(0)
    }

    /// Model setup hook called once by `Engine::new_with_backend` before any
    /// prefill/decode. GPU backends use it to allocate pinned staging buffers,
    /// KV mirror storage and preload pinned-layer weights; CPU backends keep
    /// the default no-op.
    fn prepare_model(
        &mut self,
        cfg: &ModelConfig,
        weights: &ModelWeights<'_>,
        max_seq: usize,
        max_batch: usize,
    ) -> Result<(), CoreError> {
        let _ = (cfg, weights, max_seq, max_batch);
        Ok(())
    }

    /// Notify a hybrid backend which transformer layer is executing. Called
    /// once per layer in order; CPU backends keep the default no-op.
    fn begin_layer(&self, layer: usize) {
        let _ = layer;
    }

    /// Drop all GPU-resident KV mirror state on sequence reset.
    fn reset_kv(&self) {}

    /// Truncate GPU-resident KV mirror state after rollback.
    fn truncate_kv(&self, new_len: usize) {
        let _ = new_len;
    }

    /// Whether this backend can execute `RepackMode::Stream` directly from the
    /// read-only GGUF mapping and drop completed layer pages.
    fn supports_stream_release(&self) -> bool {
        false
    }

    fn threads(&self) -> usize;
    fn kernel_backend(&self) -> KernelBackend;
    fn resolved(&self) -> Resolved;
}

/// Native CPU backend: kernel dispatch through `rustllm_kernels` with the
/// runtime-selected SIMD path (NEON dotprod/i8mm, AVX2/AVX-512 packed, scalar).
pub struct CpuBackend {
    ctx: ComputeContext,
}

impl CpuBackend {
    pub fn new(backend: KernelBackend, threads: usize) -> Result<Self, CoreError> {
        let ctx = ComputeContext::new(backend, threads).map_err(CoreError::Kernel)?;
        Ok(Self { ctx })
    }

    #[inline]
    pub fn context(&self) -> &ComputeContext {
        &self.ctx
    }
}

impl Backend for CpuBackend {
    fn matmul_quant(
        &self,
        weights: &[MatWeight<'_>],
        xs: &[f32],
        batch: usize,
        ys: &mut [&mut [f32]],
        quant: &mut QuantScratch,
        exact_batch: bool,
    ) -> Result<(), CoreError> {
        let r = if exact_batch {
            kernels::matmul_multi_verify(&self.ctx, weights, xs, batch, ys, quant)
        } else {
            kernels::matmul_multi(&self.ctx, weights, xs, batch, ys, quant)
        };
        r.map_err(CoreError::Kernel)
    }

    fn matmul_quant_serial(
        &self,
        weights: &[MatWeight<'_>],
        xs: &[f32],
        batch: usize,
        ys: &mut [&mut [f32]],
        quant: &mut QuantScratch,
    ) -> Result<(), CoreError> {
        kernels::matmul_multi_serial(&self.ctx, weights, xs, batch, ys, quant)
            .map_err(CoreError::Kernel)
    }

    fn parallel_for(
        &self,
        n_tasks: usize,
        max_threads: usize,
        f: &(dyn Fn(usize, usize) + Sync),
    ) {
        self.ctx
            .parallel_for_limited(n_tasks, max_threads, f);
    }

    fn moe_decode_supported(
        &self,
        gate_ty: TensorType,
        up_ty: TensorType,
        down_ty: TensorType,
        ncols_in: usize,
        width: usize,
    ) -> bool {
        kernels::moe_ffn_supported(
            self.ctx.resolved(),
            gate_ty,
            up_ty,
            down_ty,
            ncols_in,
            width,
        )
    }

    fn moe_decode(
        &self,
        experts: &[MoeFfnExpert<'_>],
        x: &[f32],
        scratch: &mut MoeDecodeScratch<'_>,
    ) -> Result<bool, CoreError> {
        kernels::moe_ffn_decode(&self.ctx, experts, x, scratch).map_err(CoreError::Kernel)
    }

    fn moe_decode_batch(
        &self,
        experts: &[MoeFfnExpert<'_>],
        x: &[f32],
        n_tokens: usize,
        selected: &[u32],
        route_weights: &[f32],
        unique_experts: &[u32],
        scratch: &mut MoeBatchScratch<'_>,
    ) -> Result<bool, CoreError> {
        kernels::moe_ffn_decode_batch(
            &self.ctx,
            experts,
            x,
            n_tokens,
            selected,
            route_weights,
            unique_experts,
            scratch,
        )
        .map_err(CoreError::Kernel)
    }

    #[inline]
    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
        kernels::rmsnorm(&self.ctx, x, w, out, eps);
    }

    #[inline]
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
        kernels::rope(
            &self.ctx, layout, x, n_heads, head_dim, rope_dim, cos, sin,
        );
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
        let hd = cfg.head_dim;
        let qd = cfg.q_dim;
        let n_kv = cfg.n_head_kv;
        let group = cfg.group_size();
        let total_len = start_pos + n_tokens;
        debug_assert!(q.len() >= n_tokens * qd);
        debug_assert!(out.len() >= n_tokens * qd);
        debug_assert!(attn_k.len() >= total_len * hd && attn_v.len() >= total_len * hd);
        debug_assert!(scores.len() >= start_pos + n_tokens);
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let prefix_q8 = prefix_exact_q8_k && kv.dtype() == KvCacheDtype::Q8_0;
        let active_start = start_pos - (start_pos % crate::kv_cache::KV_K_GROUP);
        let head_stride = (attn_k.len() / 2).min(attn_v.len() / 2);
        debug_assert!(head_stride >= total_len * hd);
        if prefix_q8 {
            for h in 0..n_kv {
                kv.dequantize_head(
                    &self.ctx,
                    layer,
                    h,
                    total_len,
                    &mut attn_k[..total_len * hd],
                    &mut attn_v[..total_len * hd],
                )?;
                for t in 0..n_tokens {
                    let valid = start_pos + t + 1;
                    let _ = kv.dequantize_k_prefix_q8(
                        layer,
                        h,
                        active_start,
                        valid,
                        &mut attn_k[..total_len * hd],
                    );
                    for g in 0..group {
                        let qh = h * group + g;
                        let q_off = t * qd + qh * hd;
                        let q_slice = &q[q_off..q_off + hd];
                        let out_slice = &mut out[q_off..q_off + hd];
                        kernels::attention_head_online(
                            &self.ctx,
                            q_slice,
                            &attn_k[..valid * hd],
                            &attn_v[..valid * hd],
                            valid,
                            attn_scale,
                            out_slice,
                        );
                    }
                }
            }
        } else {
            let q_ref: &[f32] = q;
            let threads = self.ctx.threads();
            let mut h0 = 0usize;
            while h0 < n_kv {
                let hcnt = (n_kv - h0).min(2);
                for slot in 0..hcnt {
                    let base = slot * head_stride;
                    kv.dequantize_head(
                        &self.ctx,
                        layer,
                        h0 + slot,
                        total_len,
                        &mut attn_k[base..base + total_len * hd],
                        &mut attn_v[base..base + total_len * hd],
                    )?;
                }
                // Borrow the materialized head slices only after the mutable
                // dequantization above has completed.
                let k_used = &attn_k[..hcnt * head_stride];
                let v_used = &attn_v[..hcnt * head_stride];
                let out_base = out.as_mut_ptr() as usize;
                let tasks = hcnt * group;
                self.ctx.parallel_for_limited(tasks, threads, |_, task| {
                    let slot = task / group;
                    let g = task % group;
                    let qh = (h0 + slot) * group + g;
                    let k_ref = &k_used[slot * head_stride..slot * head_stride + total_len * hd];
                    let v_ref = &v_used[slot * head_stride..slot * head_stride + total_len * hd];
                    for t in 0..n_tokens {
                        let valid = start_pos + t + 1;
                        let q_off = t * qd + qh * hd;
                        let q_slice = &q_ref[q_off..q_off + hd];
                        unsafe {
                            let out_slice = core::slice::from_raw_parts_mut(
                                (out_base as *mut f32).add(q_off),
                                hd,
                            );
                            kernels::attention_head_online(
                                &self.ctx,
                                q_slice,
                                k_ref,
                                v_ref,
                                valid,
                                attn_scale,
                                out_slice,
                            );
                        }
                    }
                });
                h0 += hcnt;
            }
        }
        Ok(())
    }

    #[inline]
    fn swiglu(&self, gate: &mut [f32], up: &[f32]) {
        kernels::silu_mul(&self.ctx, gate, up);
    }

    #[inline]
    fn softmax(&self, x: &mut [f32]) {
        kernels::softmax(&self.ctx, x);
    }

    #[inline]
    fn add_residual(&self, dst: &mut [f32], src: &[f32]) {
        kernels::vec_add_inplace(&self.ctx, dst, src);
    }

    #[inline]
    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) {
        debug_assert_eq!(dst.len(), src.len());
        if alpha == 1.0 {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        } else if alpha == 0.0 {
            // no-op
        } else {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += alpha * s;
            }
        }
    }

    #[inline]
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        kernels::dot_f32(&self.ctx, a, b)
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
        let hd = cfg.head_dim;
        let n_kv = cfg.n_head_kv;
        let kvd = cfg.kv_dim;
        if k.len() < n_tokens * kvd || v.len() < n_tokens * kvd {
            return Err(CoreError::Format("KV copy buffer too small".into()));
        }
        for t in 0..n_tokens {
            let pos = start_pos + t;
            for h in 0..n_kv {
                let off = t * kvd + h * hd;
                kv.append(
                    layer,
                    h,
                    pos,
                    &k[off..off + hd],
                    &v[off..off + hd],
                )?;
            }
        }
        Ok(())
    }

    #[inline]
    fn supports_stream_release(&self) -> bool {
        true
    }

    #[inline]
    fn threads(&self) -> usize {
        self.ctx.threads()
    }

    #[inline]
    fn kernel_backend(&self) -> KernelBackend {
        self.ctx.backend()
    }

    #[inline]
    fn resolved(&self) -> Resolved {
        self.ctx.resolved()
    }
}
