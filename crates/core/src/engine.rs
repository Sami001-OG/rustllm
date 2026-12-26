use crate::config::ModelConfig;
use crate::error::CoreError;
use crate::kv_cache::{KvCache, KvCacheDtype};
use crate::model::{Model, ModelWeights};
use crate::scratch::Scratch;
use rustllm_kernels::{
    self as kernels, ComputeContext, KernelBackend, Resolved,
};

/// Runtime configuration for an inference [`Engine`].
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Maximum context length (KV cache capacity). Decode fails cleanly when
    /// the context is full.
    pub max_seq: usize,
    pub kv_dtype: KvCacheDtype,
    pub backend: KernelBackend,
    /// Total worker threads including the calling thread.
    pub threads: usize,
    /// Maximum number of tokens processed in one batched prefill chunk.
    pub prefill_batch: usize,
    /// Optional override of the RoPE pair layout (normally derived from the
    /// architecture: Llama/SmolLM -> Adjacent, Qwen2 -> NeoX).
    pub rope_layout_override: Option<rustllm_kernels::RopeLayout>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_seq: 2048,
            kv_dtype: KvCacheDtype::F16,
            backend: KernelBackend::Auto,
            threads: default_threads(),
            prefill_batch: 32,
            rope_layout_override: None,
        }
    }
}

/// Pick a sensible default thread count for big.LITTLE mobile CPUs.
///
/// On Linux/Android we read the scheduler's per-core capacity
/// (`/sys/devices/system/cpu/cpuN/cpu_capacity`) and use only the largest
/// (performance) cores, clamped to 1..=4 threads. Decode is memory-bandwidth
/// bound, and on asymmetric SoCs like 2x Cortex-A76 + 6x Cortex-A55 using the
/// efficiency cores adds synchronization overhead without throughput. When
/// capacity information is unavailable we fall back to a conservative core
/// count heuristic. The CLI/benchmark flags can always override this.
pub fn default_threads() -> usize {
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        let mut caps: Vec<usize> = Vec::new();
        for e in entries.flatten() {
            let name = e.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            if let Ok(s) = std::fs::read_to_string(e.path().join("cpu_capacity")) {
                if let Ok(v) = s.trim().parse::<usize>() {
                    caps.push(v);
                }
            }
        }
        if !caps.is_empty() {
            let max = *caps.iter().max().unwrap();
            let big = caps.iter().filter(|&&c| c == max).count();
            return big.clamp(1, 4);
        }
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    match cores {
        0 | 1 => 1,
        2..=4 => cores - 1,
        _ => 6.min(cores - 1),
    }
}

/// Transformer inference engine: owns resolved weight handles, thread pool,
/// KV cache, and pre-allocated scratch buffers. After construction, prefill
/// and decode perform zero heap allocations.
pub struct Engine<'m> {
    model: &'m Model,
    cfg: ModelConfig,
    weights: ModelWeights<'m>,
    ctx: ComputeContext,
    kv: KvCache,
    scratch: Scratch,
    max_seq: usize,
    prefill_batch: usize,
    pos: usize,
}

impl<'m> Engine<'m> {
    pub fn new(model: &'m Model, config: EngineConfig) -> Result<Self, CoreError> {
        let mut cfg = model.config().clone();
        if let Some(layout) = config.rope_layout_override {
            cfg.rope_layout = layout;
        }
        if config.max_seq == 0 {
            return Err(CoreError::Config("max_seq must be greater than zero".into()));
        }
        let max_seq = config.max_seq;
        let prefill_batch = config.prefill_batch.clamp(1, 128);
        let weights = model.weights()?;
        let ctx = ComputeContext::new(config.backend, config.threads).map_err(CoreError::Kernel)?;
        let kv = KvCache::for_config(&cfg, max_seq, config.kv_dtype)?;
        let scratch = Scratch::new(&cfg, max_seq, prefill_batch)?;
        Ok(Self {
            model,
            cfg,
            weights,
            ctx,
            kv,
            scratch,
            max_seq,
            prefill_batch,
            pos: 0,
        })
    }

    pub fn model(&self) -> &'m Model {
        self.model
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn weights(&self) -> &ModelWeights<'m> {
        &self.weights
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }

    #[inline]
    pub fn threads(&self) -> usize {
        self.ctx.threads()
    }

    #[inline]
    pub fn backend(&self) -> KernelBackend {
        self.ctx.backend()
    }

    #[inline]
    pub fn resolved(&self) -> Resolved {
        self.ctx.resolved()
    }

    #[inline]
    pub fn kv_dtype(&self) -> KvCacheDtype {
        self.kv.dtype()
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.kv.bytes()
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch.bytes()
    }

    /// Reset the sequence position (KV cache contents are logically discarded;
    /// new appends overwrite old entries).
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Run batched prefill over `tokens` starting at the current position and
    /// return the logits for the last token in `logits_out` (`n_vocab` floats).
    ///
    /// Long prompts are processed in chunks of `prefill_batch` tokens; KV cache
    /// entries for earlier chunks remain valid across chunks.
    pub fn prefill(&mut self, tokens: &[u32], logits_out: &mut [f32]) -> Result<(), CoreError> {
        if tokens.is_empty() {
            return Err(CoreError::Config("prefill requires at least one token".into()));
        }
        if logits_out.len() != self.cfg.n_vocab {
            return Err(CoreError::Format(format!(
                "logits buffer length {} != vocab size {}",
                logits_out.len(),
                self.cfg.n_vocab
            )));
        }
        let start = self.pos;
        let total = tokens.len();
        if start
            .checked_add(total)
            .map_or(true, |end| end > self.max_seq)
        {
            return Err(CoreError::ContextOverflow {
                used: start,
                requested: total,
                capacity: self.max_seq,
            });
        }
        for &tok in tokens {
            if tok as usize >= self.cfg.n_vocab {
                return Err(CoreError::InvalidToken {
                    token: tok,
                    vocab: self.cfg.n_vocab,
                });
            }
        }

        // In offline-sidecar mode, release any resident packed sidecar pages
        // before prefill reads the raw GGUF matrix rows (prefill still uses
        // the zero-copy rows; decode uses the packed sidecar).
        self.model.release_sidecar_pages();
        let mut off = 0usize;
        while off < total {
            let n = (total - off).min(self.prefill_batch);
            let is_last = off + n == total;
            let chunk = &tokens[off..off + n];
            // For intermediate chunks the logits buffer is not touched.
            if is_last {
                forward_chunk(
                    &self.cfg,
                    &self.weights,
                    &self.ctx,
                    &mut self.kv,
                    &mut self.scratch,
                    start + off,
                    chunk,
                    true,
                    logits_out,
                )?;
            } else {
                forward_chunk(
                    &self.cfg,
                    &self.weights,
                    &self.ctx,
                    &mut self.kv,
                    &mut self.scratch,
                    start + off,
                    chunk,
                    false,
                    &mut [],
                )?;
            }
            off += n;
        }
        self.model.release_raw_packed_pages();
        self.pos = start + total;
        Ok(())
    }

    /// Decode a single token at the current position. Zero heap allocations.
    pub fn decode(&mut self, token: u32, logits_out: &mut [f32]) -> Result<(), CoreError> {
        if token as usize >= self.cfg.n_vocab {
            return Err(CoreError::InvalidToken {
                token,
                vocab: self.cfg.n_vocab,
            });
        }
        if logits_out.len() != self.cfg.n_vocab {
            return Err(CoreError::Format(format!(
                "logits buffer length {} != vocab size {}",
                logits_out.len(),
                self.cfg.n_vocab
            )));
        }
        if self.pos >= self.max_seq {
            return Err(CoreError::ContextOverflow {
                used: self.pos,
                requested: 1,
                capacity: self.max_seq,
            });
        }
        forward_chunk(
            &self.cfg,
            &self.weights,
            &self.ctx,
            &mut self.kv,
            &mut self.scratch,
            self.pos,
            &[token],
            true,
            logits_out,
        )?;
        self.pos += 1;
        Ok(())
    }
}

#[inline]
fn fill_rope_tables(
    inv_freq: &[f32],
    cos: &mut [f32],
    sin: &mut [f32],
    pos: usize,
    mscale: f32,
) {
    let pos_f = pos as f32;
    for j in 0..inv_freq.len() {
        let angle = pos_f * inv_freq[j];
        let (s, c) = angle.sin_cos();
        cos[j] = c * mscale;
        sin[j] = s * mscale;
    }
}

/// Process one batch (`tokens.len() <= prefill_batch`) through all layers.
/// All buffers live in `sc`; no heap allocation occurs.
#[allow(clippy::too_many_arguments)]
fn forward_chunk(
    cfg: &ModelConfig,
    w: &ModelWeights<'_>,
    ctx: &ComputeContext,
    kv: &mut KvCache,
    sc: &mut Scratch,
    start_pos: usize,
    tokens: &[u32],
    want_logits: bool,
    logits_out: &mut [f32],
) -> Result<(), CoreError> {
    let n = tokens.len();
    debug_assert!(n >= 1 && n <= sc.max_batch);
    let ne = cfg.n_embd;
    let qd = cfg.q_dim;
    let kvd = cfg.kv_dim;
    let ffn = cfg.n_ffn;
    let hd = cfg.head_dim;
    let n_head = cfg.n_head;
    let n_kv = cfg.n_head_kv;
    let group = cfg.group_size();
    let total_len = start_pos + n;
    if total_len > sc.max_seq || total_len > kv.max_seq() {
        return Err(CoreError::ContextOverflow {
            used: start_pos,
            requested: n,
            capacity: kv.max_seq(),
        });
    }
    if want_logits && logits_out.len() != cfg.n_vocab {
        return Err(CoreError::Format("logits buffer size mismatch".into()));
    }

    // ---- Token embeddings (dequantize one row per token into the arena) ----
    let emb_ty = w.token_embd.ty();
    let emb_row_bytes = emb_ty
        .row_bytes(ne)
        .ok_or_else(|| CoreError::Config(format!("unsupported token embedding type {}", emb_ty.name())))?;
    let emb_data = w.token_embd.data();
    for (t, &tok) in tokens.iter().enumerate() {
        let off = tok as usize * emb_row_bytes;
        let row = &emb_data[off..off + emb_row_bytes];
        kernels::dequantize_raw(emb_ty, row, &mut sc.x[t * ne..(t + 1) * ne])
            .map_err(CoreError::Kernel)?;
    }

    let attn_scale = 1.0f32 / (hd as f32).sqrt();

    for l in 0..cfg.n_layers {
        let lw = &w.layers[l];

        // ---- Pre-attention RMSNorm ----
        for t in 0..n {
            let (before, after) = sc.x.split_at(t * ne);
            let _ = before;
            let x_t = &after[..ne];
            let (xb_before, xb_after) = sc.xb.split_at_mut(t * ne);
            let _ = xb_before;
            kernels::rmsnorm(ctx, x_t, lw.attn_norm, &mut xb_after[..ne], cfg.rms_eps);
        }

        // ---- Fused QKV projections ----
        {
            let xs: &[f32] = &sc.xb[..n * ne];
            let mut ys: [&mut [f32]; 3] = [
                &mut sc.q[..n * qd],
                &mut sc.k[..n * kvd],
                &mut sc.v[..n * kvd],
            ];
            let ws = [lw.attn_q, lw.attn_k, lw.attn_v];
            kernels::matmul_multi(ctx, &ws, xs, n, &mut ys, &mut sc.quant)
                .map_err(CoreError::Kernel)?;
        }

        // ---- RoPE for Q and K at each token's absolute position ----
        for t in 0..n {
            let abs_pos = start_pos + t;
            fill_rope_tables(
                &sc.rope_inv_freq,
                &mut sc.rope_cos,
                &mut sc.rope_sin,
                abs_pos,
                cfg.rope_attn_factor,
            );
            let q_slice = &mut sc.q[t * qd..(t + 1) * qd];
            kernels::rope(
                ctx,
                cfg.rope_layout,
                q_slice,
                n_head,
                hd,
                cfg.rope_dim,
                &sc.rope_cos,
                &sc.rope_sin,
            );
            let k_slice = &mut sc.k[t * kvd..(t + 1) * kvd];
            kernels::rope(
                ctx,
                cfg.rope_layout,
                k_slice,
                n_kv,
                hd,
                cfg.rope_dim,
                &sc.rope_cos,
                &sc.rope_sin,
            );
        }

        // ---- Append the whole chunk to the KV cache before attention ----
        for t in 0..n {
            let pos = start_pos + t;
            for h in 0..n_kv {
                let off = t * kvd + h * hd;
                kv.append(l, h, pos, &sc.k[off..off + hd], &sc.v[off..off + hd])?;
            }
        }

        // ---- GQA causal attention ----
        // Each KV head is dequantized once per layer/chunk into F32 scratch
        // and shared by every query token and query head in its GQA group.
        for h in 0..n_kv {
            let active_len = total_len;
            kv.dequantize_head(
                ctx,
                l,
                h,
                active_len,
                &mut sc.attn_k[..active_len * hd],
                &mut sc.attn_v[..active_len * hd],
            )?;
            for g in 0..group {
                let qh = h * group + g;
                for t in 0..n {
                    let valid = start_pos + t + 1;
                    let q_off = t * qd + qh * hd;
                    let scores = &mut sc.attn_scores[..valid];
                    let q_slice = &sc.q[q_off..q_off + hd];
                    for p in 0..valid {
                        let k_slice = &sc.attn_k[p * hd..(p + 1) * hd];
                        scores[p] = kernels::dot_f32(ctx, q_slice, k_slice) * attn_scale;
                    }
                    kernels::softmax(ctx, scores);
                    let out = &mut sc.attn_out[q_off..q_off + hd];
                    kernels::weighted_sum(
                        ctx,
                        scores,
                        &sc.attn_v[..valid * hd],
                        out,
                        valid,
                        hd,
                    );
                }
            }
        }

        // ---- Attention output projection + residual ----
        {
            let mut ys: [&mut [f32]; 1] = [&mut sc.proj[..n * ne]];
            let ws = [lw.attn_output];
            kernels::matmul_multi(ctx, &ws, &sc.attn_out[..n * qd], n, &mut ys, &mut sc.quant)
                .map_err(CoreError::Kernel)?;
        }
        for t in 0..n {
            let (_, x_after) = sc.x.split_at_mut(t * ne);
            kernels::vec_add_inplace(ctx, &mut x_after[..ne], &sc.proj[t * ne..(t + 1) * ne]);
        }

        // ---- Pre-FFN RMSNorm ----
        for t in 0..n {
            let x_t = &sc.x[t * ne..(t + 1) * ne];
            let (_, xb_after) = sc.xb.split_at_mut(t * ne);
            kernels::rmsnorm(ctx, x_t, lw.ffn_norm, &mut xb_after[..ne], cfg.rms_eps);
        }

        // ---- Fused SwiGLU gate + up projections ----
        {
            let xs: &[f32] = &sc.xb[..n * ne];
            let mut ys: [&mut [f32]; 2] = [&mut sc.gate[..n * ffn], &mut sc.up[..n * ffn]];
            let ws = [lw.ffn_gate, lw.ffn_up];
            kernels::matmul_multi(ctx, &ws, xs, n, &mut ys, &mut sc.quant)
                .map_err(CoreError::Kernel)?;
        }
        for t in 0..n {
            let (_, gate_after) = sc.gate.split_at_mut(t * ffn);
            kernels::silu_mul(
                ctx,
                &mut gate_after[..ffn],
                &sc.up[t * ffn..(t + 1) * ffn],
            );
        }

        // ---- Down projection + residual ----
        {
            let xs: &[f32] = &sc.gate[..n * ffn];
            let mut ys: [&mut [f32]; 1] = [&mut sc.proj[..n * ne]];
            let ws = [lw.ffn_down];
            kernels::matmul_multi(ctx, &ws, xs, n, &mut ys, &mut sc.quant)
                .map_err(CoreError::Kernel)?;
        }
        for t in 0..n {
            let (_, x_after) = sc.x.split_at_mut(t * ne);
            kernels::vec_add_inplace(ctx, &mut x_after[..ne], &sc.proj[t * ne..(t + 1) * ne]);
        }
    }

    // ---- Final norm + LM head for the last token in the chunk ----
    if want_logits {
        let last = n - 1;
        {
            let x_last = &sc.x[last * ne..(last + 1) * ne];
            kernels::rmsnorm(ctx, x_last, w.output_norm, &mut sc.xb[..ne], cfg.rms_eps);
        }
        let mut ys: [&mut [f32]; 1] = [logits_out];
        let ws = [w.output];
        kernels::matmul_multi(ctx, &ws, &sc.xb[..ne], 1, &mut ys, &mut sc.quant)
            .map_err(CoreError::Kernel)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::fill_rope_tables;

    #[test]
    fn rope_tables_apply_magnitude_scale() {
        let inv = [0.5f32, 0.25];
        let mut cos = [0.0f32; 2];
        let mut sin = [0.0f32; 2];
        fill_rope_tables(&inv, &mut cos, &mut sin, 2, 1.25);
        for (j, &f) in inv.iter().enumerate() {
            let angle = 2.0f32 * f;
            let (s, c) = angle.sin_cos();
            assert!((cos[j] - c * 1.25).abs() < 1e-6);
            assert!((sin[j] - s * 1.25).abs() < 1e-6);
        }
    }
}
