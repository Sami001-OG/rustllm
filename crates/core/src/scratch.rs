use crate::config::ModelConfig;
use crate::error::CoreError;
use rustllm_kernels::QuantScratch;

/// Fixed number of per-worker scratch lanes for cross-expert MoE decode.
pub const MOE_WORKERS: usize = 4;

/// All activation scratchpads, allocated once when the engine is created.
///
/// Buffers are sized for the maximum prefill batch and full context so the
/// decode loop (`batch == 1`) and prefill never resize or allocate. Every
/// buffer is token-major: token `t` starts at `t * stride`.
pub struct Scratch {
    pub max_batch: usize,
    pub max_seq: usize,
    pub n_embd: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub n_ffn: usize,
    pub n_vocab: usize,
    pub rope_half: usize,

    /// Residual stream `[max_batch, n_embd]`.
    pub x: Vec<f32>,
    /// Normalized activations `[max_batch, n_embd]`.
    pub xb: Vec<f32>,
    /// Projection output / second residual buffer `[max_batch, max(n_embd, n_ffn)]`.
    pub proj: Vec<f32>,
    /// Query vectors `[max_batch, q_dim]`.
    pub q: Vec<f32>,
    /// Key vectors `[max_batch, kv_dim]`.
    pub k: Vec<f32>,
    /// Value vectors `[max_batch, kv_dim]`.
    pub v: Vec<f32>,
    /// Attention output before the `attn_output` projection `[max_batch, q_dim]`.
    pub attn_out: Vec<f32>,
    /// SwiGLU gate `[max_batch, n_ffn]`.
    pub gate: Vec<f32>,
    /// SwiGLU up `[max_batch, n_ffn]`.
    pub up: Vec<f32>,

    /// Dequantized K sequence for the current KV head `[max_seq, head_dim]`.
    pub attn_k: Vec<f32>,
    /// Dequantized V sequence for the current KV head `[max_seq, head_dim]`.
    pub attn_v: Vec<f32>,
    /// Attention scores `[max_seq]`.
    pub attn_scores: Vec<f32>,
    /// Precomputed RoPE inverse frequencies `[rope_dim/2]`.
    pub rope_inv_freq: Vec<f32>,
    /// RoPE cos table for the current position `[rope_dim/2]`.
    pub rope_cos: Vec<f32>,
    /// RoPE sin table for the current position `[rope_dim/2]`.
    pub rope_sin: Vec<f32>,

    /// Quantized activation blocks reused by every matmul.
    pub quant: QuantScratch,

    /// Per-head temporary for optional Q/K RMSNorm (Qwen3 family).
    pub qk_norm_tmp: Vec<f32>,

    /// MoE router logits `[max_batch, n_expert]` (empty for dense models).
    pub moe_logits: Vec<f32>,
    /// Selected expert ids `[max_batch, n_expert_used]`.
    pub moe_selected: Vec<u32>,
    /// Selected expert weights `[max_batch, n_expert_used]`.
    pub moe_weights: Vec<f32>,
    /// MoE hidden gate / SwiGLU buffer `[max_batch, max(n_ff_exp, n_ff_shexp)]`.
    pub moe_hidden: Vec<f32>,
    /// MoE hidden up buffer.
    pub moe_up: Vec<f32>,
    /// MoE down-projection output / per-expert scratch `[max_batch, n_embd]`.
    pub moe_down: Vec<f32>,
    /// Unique selected experts for the current chunk `[max_batch * n_expert_used]`.
    pub moe_unique_experts: Vec<u32>,
    /// Token indices routed to the expert currently being computed `[max_batch]`.
    pub moe_gather_tokens: Vec<u32>,
    /// Router weights for the gathered tokens `[max_batch]`.
    pub moe_gather_weights: Vec<f32>,
    /// Gathered normalized activations for batched expert matmuls
    /// `[max_batch, n_embd]`.
    pub moe_xbatch: Vec<f32>,
    /// Cached expert status for parallel decode dispatch
    /// `[max_batch * n_expert_used]` (`slot >= 0` hit, `-1` miss no admit,
    /// `-2` miss admit).
    pub moe_expert_status: Vec<i32>,
    /// Per-worker gate/SwiGLU hidden buffers `[MOE_WORKERS, moe_width]`.
    pub moe_worker_hidden: Vec<f32>,
    /// Per-worker up buffers `[MOE_WORKERS, moe_width]`.
    pub moe_worker_up: Vec<f32>,
    /// Per-worker quantized-activation scratch for serial expert matmuls.
    pub moe_worker_quant: Vec<QuantScratch>,
    /// Fused MoE decode: SwiGLU hidden rows per selected expert
    /// `[max(max_batch, n_expert_used) * moe_width]`.
    pub moe_fused_hidden: Vec<f32>,
    /// Fused MoE decode: Q8_K activation blocks for the input row.
    pub moe_q8k_in: Vec<rustllm_kernels::BlockQ8_K>,
    /// Fused MoE decode: Q8_0 activation blocks for the input row.
    pub moe_q8_0_in: Vec<rustllm_kernels::BlockQ8_0>,
    /// Fused MoE decode: per-expert Q8_K hidden rows.
    pub moe_fused_hidden_q8k: Vec<rustllm_kernels::BlockQ8_K>,
    /// Fused MoE decode: per-expert Q8_0 hidden rows.
    pub moe_fused_hidden_q8_0: Vec<rustllm_kernels::BlockQ8_0>,
    /// Diagnostic count of fused MoE decode passes (single-token + batched).
    pub moe_fused_steps: u64,
    /// Fused batched MoE decode: per-pair SwiGLU hidden rows.
    pub moe_batch_hidden: Vec<f32>,
    /// Fused batched MoE decode: per-pair up-projection rows.
    pub moe_batch_up: Vec<f32>,
    /// Fused batched MoE decode: per-pair down outputs.
    pub moe_batch_down: Vec<f32>,
    /// Fused batched MoE decode: token index per routed pair.
    pub moe_pair_tokens: Vec<u32>,
    /// Fused batched MoE decode: routing weight per routed pair.
    pub moe_pair_weights: Vec<f32>,
    /// Fused batched MoE decode: pair ranges per unique expert.
    pub moe_pair_offsets: Vec<u32>,
    /// Fused batched MoE decode: Q8_K activation rows for all input tokens.
    pub moe_batch_x_q8k: Vec<rustllm_kernels::BlockQ8_K>,
    /// Fused batched MoE decode: Q8_0 activation rows for all input tokens.
    pub moe_batch_x_q8_0: Vec<rustllm_kernels::BlockQ8_0>,
    /// Fused batched MoE decode: gathered Q8_K rows per routed pair.
    pub moe_batch_gather_q8k: Vec<rustllm_kernels::BlockQ8_K>,
    /// Fused batched MoE decode: gathered Q8_0 rows per routed pair.
    pub moe_batch_gather_q8_0: Vec<rustllm_kernels::BlockQ8_0>,
    /// Fused batched MoE decode: Q8_K hidden rows per routed pair.
    pub moe_batch_hidden_q8k: Vec<rustllm_kernels::BlockQ8_K>,
    /// Fused batched MoE decode: Q8_0 hidden rows per routed pair.
    pub moe_batch_hidden_q8_0: Vec<rustllm_kernels::BlockQ8_0>,
    /// M02 benchmark-only preallocated MoE expert-reuse trace (None for dense
    /// models or when the feature is disabled).
    #[cfg(feature = "moe-trace")]
    pub moe_trace: Option<crate::moe_trace::MoeExpertTrace>,
    /// Metadata for the chunk currently being traced.
    #[cfg(feature = "moe-trace")]
    pub moe_trace_chunk: Option<crate::moe_trace::MoeTraceChunk>,
    /// Phase set by Engine before invoking forward_chunk.
    #[cfg(feature = "moe-trace")]
    pub moe_trace_phase: crate::moe_trace::MoeTracePhase,
    /// M03 experimental expert-level page policy runtime state.
    #[cfg(feature = "moe-page-policy")]
    pub moe_page_policy: Option<crate::moe_page_policy::MoeExpertPageState>,
}

/// YaRN correction dimension for `n_rot` rotations (ggml `rope_yarn_corr_dim`).
fn yarn_corr_dim(n_dims: usize, n_ctx_orig: usize, n_rot: f32, base: f32) -> f32 {
    n_dims as f32 * (n_ctx_orig as f32 / (n_rot * 2.0 * core::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

/// Truncated YaRN correction range `[start, end]` in dimension-pair indices,
/// matching `ggml_rope_yarn_corr_dims(..., truncate=true)`.
fn yarn_corr_dims(n_dims: usize, n_ctx_orig: usize, base: f32, beta_fast: f32, beta_slow: f32) -> [f32; 2] {
    let start = yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, base).floor().max(0.0);
    let end = yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, base)
        .ceil()
        .min((n_dims.saturating_sub(1)) as f32);
    [start, end]
}

fn alloc_f32(len: usize, what: &str) -> Result<Vec<f32>, CoreError> {
    crate::error::zeroed_vec(len, &format!("scratch buffer `{what}` ({len} f32)"))
}

impl Scratch {
    pub fn new(cfg: &ModelConfig, max_seq: usize, max_batch: usize) -> Result<Self, CoreError> {
        let max_batch = max_batch.max(1);
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim;
        let kv_dim = cfg.kv_dim;
        let n_ffn = cfg.n_ffn;
        let n_vocab = cfg.n_vocab;
        let hd = cfg.head_dim;
        let rope_half = cfg.rope_dim / 2;
        let proj_cols = n_embd.max(q_dim).max(n_ffn);
        let moe_width = if cfg.n_expert > 0 {
            cfg.n_ff_exp
                .max(if cfg.n_expert_shared > 0 { cfg.n_ff_shexp } else { 0 })
        } else {
            0
        };
        let quant_cols = n_embd.max(n_ffn).max(q_dim).max(kv_dim).max(moe_width);
        let yarn_corr = cfg.rope_yarn.as_ref().map(|y| {
            yarn_corr_dims(cfg.rope_dim, y.orig_ctx, cfg.rope_theta, y.beta_fast, y.beta_slow)
        });
        let rope_inv_freq: Vec<f32> = (0..rope_half)
            .map(|j| {
                let exponent = -(2.0 * j as f32) / cfg.rope_dim as f32;
                let factor = cfg
                    .rope_freqs
                    .as_ref()
                    .and_then(|f| f.get(j).copied())
                    .unwrap_or(1.0);
                let base_inv = cfg.rope_theta.powf(exponent) / factor;
                if let (Some(y), Some(dims)) = (cfg.rope_yarn.as_ref(), yarn_corr) {
                    // ggml rope_yarn_ramp: dims beyond `high` are fully
                    // interpolated (freq / factor), dims below `low` are
                    // extrapolated (unchanged), with a linear ramp between.
                    let denom = (dims[1] - dims[0]).max(0.001);
                    let y_ramp = (j as f32 - dims[0]) / denom;
                    let ramp = 1.0 - y_ramp.clamp(0.0, 1.0);
                    let mix = ramp * y.ext_factor;
                    let scale = cfg.rope_freq_scale * (1.0 - mix) + mix;
                    base_inv * scale
                } else {
                    base_inv * cfg.rope_freq_scale
                }
            })
            .collect();

        let quant = QuantScratch::try_new(quant_cols, max_batch).map_err(CoreError::Kernel)?;
        #[cfg(feature = "moe-trace")]
        let moe_trace = if cfg.n_expert > 0 {
            Some(crate::moe_trace::MoeExpertTrace::new(
                cfg.n_layers,
                cfg.n_expert,
                crate::moe_trace::MOE_TRACE_CAPACITY,
            ))
        } else {
            None
        };
        #[cfg(feature = "moe-page-policy")]
        let moe_page_policy = if cfg.n_expert > 0 {
            Some(crate::moe_page_policy::MoeExpertPageState::new(
                cfg.n_layers,
                cfg.n_expert,
            ))
        } else {
            None
        };
        Ok(Self {
            max_batch,
            max_seq,
            n_embd,
            q_dim,
            kv_dim,
            n_ffn,
            n_vocab,
            rope_half,
            x: alloc_f32(max_batch * n_embd, "x")?,
            xb: alloc_f32(max_batch * n_embd, "xb")?,
            proj: alloc_f32(max_batch * proj_cols, "proj")?,
            q: alloc_f32(max_batch * q_dim, "q")?,
            k: alloc_f32(max_batch * kv_dim, "k")?,
            v: alloc_f32(max_batch * kv_dim, "v")?,
            attn_out: alloc_f32(max_batch * q_dim, "attn_out")?,
            gate: alloc_f32(max_batch * n_ffn, "gate")?,
            up: alloc_f32(max_batch * n_ffn, "up")?,
            attn_k: alloc_f32(2 * max_seq * hd, "attn_k")?,
            attn_v: alloc_f32(2 * max_seq * hd, "attn_v")?,
            attn_scores: alloc_f32(max_seq * cfg.n_head.max(1), "attn_scores")?,
            rope_inv_freq,
            rope_cos: alloc_f32(rope_half * max_batch, "rope_cos")?,
            rope_sin: alloc_f32(rope_half * max_batch, "rope_sin")?,
            quant,
            qk_norm_tmp: alloc_f32(hd.max(q_dim).max(kv_dim), "qk_norm_tmp")?,
            moe_logits: alloc_f32(max_batch * cfg.n_expert, "moe_logits")?,
            moe_selected: crate::error::zeroed_vec(
                max_batch * cfg.n_expert_used,
                &format!("scratch buffer `moe_selected` ({} u32)", max_batch * cfg.n_expert_used),
            )?,
            moe_weights: alloc_f32(max_batch * cfg.n_expert_used, "moe_weights")?,
            moe_hidden: alloc_f32(max_batch * moe_width, "moe_hidden")?,
            moe_up: alloc_f32(max_batch * moe_width, "moe_up")?,
            moe_down: alloc_f32(
                if cfg.n_expert > 0 {
                    max_batch.max(cfg.n_expert_used) * n_embd
                } else {
                    0
                },
                "moe_down",
            )?,
            moe_unique_experts: crate::error::zeroed_vec(
                max_batch * cfg.n_expert_used,
                &format!(
                    "scratch buffer `moe_unique_experts` ({} u32)",
                    max_batch * cfg.n_expert_used
                ),
            )?,
            moe_gather_tokens: crate::error::zeroed_vec(
                if cfg.n_expert > 0 { max_batch } else { 0 },
                &format!("scratch buffer `moe_gather_tokens` ({max_batch} u32)"),
            )?,
            moe_gather_weights: alloc_f32(
                if cfg.n_expert > 0 { max_batch } else { 0 },
                "moe_gather_weights",
            )?,
            moe_xbatch: alloc_f32(
                if cfg.n_expert > 0 { max_batch * n_embd } else { 0 },
                "moe_xbatch",
            )?,
            moe_expert_status: crate::error::zeroed_vec(
                if cfg.n_expert > 0 { max_batch * cfg.n_expert_used } else { 0 },
                "moe_expert_status",
            )?,
            moe_worker_hidden: alloc_f32(
                if cfg.n_expert > 0 { MOE_WORKERS * moe_width } else { 0 },
                "moe_worker_hidden",
            )?,
            moe_worker_up: alloc_f32(
                if cfg.n_expert > 0 { MOE_WORKERS * moe_width } else { 0 },
                "moe_worker_up",
            )?,
            moe_worker_quant: {
                let mut v = Vec::new();
                if cfg.n_expert > 0 {
                    v.try_reserve_exact(MOE_WORKERS).map_err(|_| {
                        CoreError::Config("failed to reserve MoE worker quant scratch".into())
                    })?;
                    for _ in 0..MOE_WORKERS {
                        v.push(
                            QuantScratch::try_new(quant_cols, 1)
                                .map_err(CoreError::Kernel)?,
                        );
                    }
                }
                v
            },
            moe_fused_hidden: alloc_f32(
                if cfg.n_expert > 0 {
                    max_batch.max(cfg.n_expert_used) * moe_width
                } else {
                    0
                },
                "moe_fused_hidden",
            )?,
            moe_q8k_in: crate::error::zeroed_vec(
                if cfg.n_expert > 0 { n_embd.div_ceil(256) } else { 0 },
                "moe_q8k_in",
            )?,
            moe_q8_0_in: crate::error::zeroed_vec(
                if cfg.n_expert > 0 { n_embd.div_ceil(32) } else { 0 },
                "moe_q8_0_in",
            )?,
            moe_fused_hidden_q8k: crate::error::zeroed_vec(
                if cfg.n_expert > 0 {
                    max_batch.max(cfg.n_expert_used) * moe_width.div_ceil(256)
                } else {
                    0
                },
                "moe_fused_hidden_q8k",
            )?,
            moe_fused_hidden_q8_0: crate::error::zeroed_vec(
                if cfg.n_expert > 0 {
                    max_batch.max(cfg.n_expert_used) * moe_width.div_ceil(32)
                } else {
                    0
                },
                "moe_fused_hidden_q8_0",
            )?,
            moe_fused_steps: 0,
            moe_batch_hidden: alloc_f32(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used * moe_width
                } else {
                    0
                },
                "moe_batch_hidden",
            )?,
            moe_batch_up: alloc_f32(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used * moe_width
                } else {
                    0
                },
                "moe_batch_up",
            )?,
            moe_batch_down: alloc_f32(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used * n_embd
                } else {
                    0
                },
                "moe_batch_down",
            )?,
            moe_pair_tokens: crate::error::zeroed_vec(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used
                } else {
                    0
                },
                "moe_pair_tokens",
            )?,
            moe_pair_weights: alloc_f32(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used
                } else {
                    0
                },
                "moe_pair_weights",
            )?,
            moe_pair_offsets: crate::error::zeroed_vec(
                if cfg.n_expert > 0 { cfg.n_expert + 1 } else { 0 },
                "moe_pair_offsets",
            )?,
            moe_batch_x_q8k: crate::error::zeroed_vec(
                if cfg.n_expert > 0 { max_batch * n_embd.div_ceil(256) } else { 0 },
                "moe_batch_x_q8k",
            )?,
            moe_batch_x_q8_0: crate::error::zeroed_vec(
                if cfg.n_expert > 0 { max_batch * n_embd.div_ceil(32) } else { 0 },
                "moe_batch_x_q8_0",
            )?,
            moe_batch_gather_q8k: crate::error::zeroed_vec(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used * n_embd.div_ceil(256)
                } else {
                    0
                },
                "moe_batch_gather_q8k",
            )?,
            moe_batch_gather_q8_0: crate::error::zeroed_vec(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used * n_embd.div_ceil(32)
                } else {
                    0
                },
                "moe_batch_gather_q8_0",
            )?,
            moe_batch_hidden_q8k: crate::error::zeroed_vec(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used * moe_width.div_ceil(256)
                } else {
                    0
                },
                "moe_batch_hidden_q8k",
            )?,
            moe_batch_hidden_q8_0: crate::error::zeroed_vec(
                if cfg.n_expert > 0 {
                    max_batch * cfg.n_expert_used * moe_width.div_ceil(32)
                } else {
                    0
                },
                "moe_batch_hidden_q8_0",
            )?,
            #[cfg(feature = "moe-trace")]
            moe_trace,
            #[cfg(feature = "moe-trace")]
            moe_trace_chunk: None,
            #[cfg(feature = "moe-trace")]
            moe_trace_phase: crate::moe_trace::MoeTracePhase::Prefill,
            #[cfg(feature = "moe-page-policy")]
            moe_page_policy,
        })
    }

    /// Exact byte size that [`Scratch::new`] would allocate for these
    /// dimensions, without touching/allocating memory. Used by the memory
    /// budget planner.
    pub fn estimate_bytes(cfg: &ModelConfig, max_seq: usize, max_batch: usize) -> usize {
        let max_batch = max_batch.max(1);
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim;
        let kv_dim = cfg.kv_dim;
        let n_ffn = cfg.n_ffn;
        let hd = cfg.head_dim;
        let rope_half = cfg.rope_dim / 2;
        let proj_cols = n_embd.max(q_dim).max(n_ffn);
        let moe_width = if cfg.n_expert > 0 {
            cfg.n_ff_exp
                .max(if cfg.n_expert_shared > 0 { cfg.n_ff_shexp } else { 0 })
        } else {
            0
        };
        let quant_cols = n_embd.max(n_ffn).max(q_dim).max(kv_dim).max(moe_width);
        let mut f32_count = max_batch
            * (2 * n_embd + proj_cols + 2 * q_dim + 2 * kv_dim + 2 * n_ffn)
            + hd.max(q_dim).max(kv_dim)
            + 4 * max_seq * hd
            + max_seq * cfg.n_head.max(1)
            + rope_half
            + 2 * max_batch * rope_half;
        if cfg.n_expert > 0 {
            // logits, selected/weights/unique/status, gather tokens+weights,
            // hidden/up, xbatch
            f32_count += max_batch
                * (cfg.n_expert
                    + 4 * cfg.n_expert_used
                    + 2
                    + 2 * moe_width
                    + n_embd);
            // per-expert down outputs (indexed by unique expert slot)
            f32_count += max_batch.max(cfg.n_expert_used) * n_embd;
            // per-worker hidden/up
            f32_count += 2 * MOE_WORKERS * moe_width;
            // fused decode hidden rows per selected expert
            f32_count += max_batch.max(cfg.n_expert_used) * moe_width;
            // fused batched decode pair buffers + pair tokens/weights/offsets
            let pair_cap = max_batch * cfg.n_expert_used;
            f32_count += pair_cap * (2 * moe_width + n_embd + 2) + cfg.n_expert + 1;
        }
        let nb0 = quant_cols.div_ceil(32).max(1);
        let nbk = quant_cols.div_ceil(256).max(1);
        let mut quant_bytes = nb0 * max_batch * core::mem::size_of::<rustllm_kernels::BlockQ8_0>()
            + QuantScratch::tile_bytes(quant_cols, max_batch)
            + nbk * max_batch * core::mem::size_of::<rustllm_kernels::BlockQ8_K>()
            + quant_cols.max(1) * core::mem::size_of::<f32>();
        if cfg.n_expert > 0 {
            let worker_bytes = nb0 * core::mem::size_of::<rustllm_kernels::BlockQ8_0>()
                + nbk * core::mem::size_of::<rustllm_kernels::BlockQ8_K>()
                + quant_cols.max(1) * core::mem::size_of::<f32>();
            quant_bytes += MOE_WORKERS * worker_bytes;
            let fused_slots = max_batch.max(cfg.n_expert_used);
            quant_bytes += n_embd.div_ceil(256) * core::mem::size_of::<rustllm_kernels::BlockQ8_K>()
                + n_embd.div_ceil(32) * core::mem::size_of::<rustllm_kernels::BlockQ8_0>()
                + fused_slots * moe_width.div_ceil(256)
                    * core::mem::size_of::<rustllm_kernels::BlockQ8_K>()
                + fused_slots * moe_width.div_ceil(32)
                    * core::mem::size_of::<rustllm_kernels::BlockQ8_0>();
            let pair_cap = max_batch * cfg.n_expert_used;
            quant_bytes += (max_batch + pair_cap)
                * n_embd.div_ceil(256)
                * core::mem::size_of::<rustllm_kernels::BlockQ8_K>()
                + (max_batch + pair_cap)
                    * n_embd.div_ceil(32)
                    * core::mem::size_of::<rustllm_kernels::BlockQ8_0>()
                + pair_cap
                    * moe_width.div_ceil(256)
                    * core::mem::size_of::<rustllm_kernels::BlockQ8_K>()
                + pair_cap
                    * moe_width.div_ceil(32)
                    * core::mem::size_of::<rustllm_kernels::BlockQ8_0>();
        }
        f32_count * core::mem::size_of::<f32>() + quant_bytes
    }

    pub fn bytes(&self) -> usize {
        let v = |x: &Vec<f32>| x.len() * core::mem::size_of::<f32>();
        (v(&self.x)
            + v(&self.xb)
            + v(&self.proj)
            + v(&self.q)
            + v(&self.k)
            + v(&self.v)
            + v(&self.attn_out)
            + v(&self.gate)
            + v(&self.up)
            + v(&self.attn_k)
            + v(&self.attn_v)
            + v(&self.attn_scores)
            + v(&self.rope_inv_freq)
            + v(&self.rope_cos)
            + v(&self.rope_sin)
            + v(&self.qk_norm_tmp)
            + v(&self.moe_logits)
            + v(&self.moe_weights)
            + v(&self.moe_hidden)
            + v(&self.moe_up)
            + v(&self.moe_down)
            + v(&self.moe_gather_weights)
            + v(&self.moe_xbatch)
            + v(&self.moe_worker_hidden)
            + v(&self.moe_worker_up)
            + v(&self.moe_fused_hidden)
            + v(&self.moe_batch_hidden)
            + v(&self.moe_batch_up)
            + v(&self.moe_batch_down)
            + v(&self.moe_pair_weights)
            + self.moe_selected.len() * core::mem::size_of::<u32>()
            + self.moe_unique_experts.len() * core::mem::size_of::<u32>()
            + self.moe_gather_tokens.len() * core::mem::size_of::<u32>()
            + self.moe_expert_status.len() * core::mem::size_of::<i32>()
            + self.moe_pair_tokens.len() * core::mem::size_of::<u32>()
            + self.moe_pair_offsets.len() * core::mem::size_of::<u32>())
            + self.quant.bytes()
            + self
                .moe_worker_quant
                .iter()
                .map(|q| q.bytes())
                .sum::<usize>()
            + (self.moe_q8k_in.len()
                + self.moe_fused_hidden_q8k.len()
                + self.moe_batch_x_q8k.len()
                + self.moe_batch_gather_q8k.len()
                + self.moe_batch_hidden_q8k.len())
                * core::mem::size_of::<rustllm_kernels::BlockQ8_K>()
            + (self.moe_q8_0_in.len()
                + self.moe_fused_hidden_q8_0.len()
                + self.moe_batch_x_q8_0.len()
                + self.moe_batch_gather_q8_0.len()
                + self.moe_batch_hidden_q8_0.len())
                * core::mem::size_of::<rustllm_kernels::BlockQ8_0>()
    }
}

// ---------------------------------------------------------------------------
// Qwen4 reusable hybrid workspaces + residual stream buffers (Q11)
// ---------------------------------------------------------------------------

#[cfg(feature = "qwen4")]
use crate::config::Qwen4Config;
#[cfg(feature = "qwen4")]
use crate::qwen4_shapes;
#[cfg(feature = "qwen4")]
use rustllm_kernels::gdn::GdnWorkspace;
#[cfg(feature = "qwen4")]
use rustllm_kernels::qwen4_hc::Qwen4HcWorkspace;
#[cfg(feature = "qwen4")]
use rustllm_kernels::qwen4_moe::Qwen4MoeWorkspace;
#[cfg(feature = "qwen4")]
use rustllm_kernels::qwen4_ple::PleWorkspace;
#[cfg(feature = "qwen4")]
use rustllm_kernels::qwen4_qsa::QsaBlockWorkspace;

/// Preallocated Qwen4 hybrid workspaces. One workspace per block type is
/// reused across every layer of that type (linear GDN layers share `gdn`,
/// full-attention layers share `qsa`, PLE layers share `ple`, all layers
/// share `hc`/`moe` and the batch-resident residual-stream buffers).
#[cfg(feature = "qwen4")]
pub struct Qwen4Scratch {
    pub max_batch: usize,
    pub max_seq: usize,
    pub gdn: GdnWorkspace,
    pub qsa: QsaBlockWorkspace,
    pub ple: PleWorkspace,
    pub hc: Qwen4HcWorkspace,
    pub moe: Qwen4MoeWorkspace,
    /// Hyper-connection residual streams `[max_batch, hc_dim]`.
    pub hyper: Vec<f32>,
    /// PLE residual contribution `[max_batch, hc_dim]`.
    pub ple_out: Vec<f32>,
    /// Mixed hidden activations entering a mixer `[max_batch, hidden]`.
    pub mixed: Vec<f32>,
    /// Attention/MoE block output `[max_batch, hidden]`.
    pub block_out: Vec<f32>,
    /// Hyper-connection join weights `[max_batch, hc_count]`.
    pub injection: Vec<f32>,
}

#[cfg(feature = "qwen4")]
impl Qwen4Scratch {
    pub fn new(
        config: &Qwen4Config,
        max_seq: usize,
        max_batch: usize,
    ) -> Result<Self, CoreError> {
        qwen4_shapes::validate_runtime_config(config, max_seq)?;
        let max_batch = qwen4_shapes::normalize_prefill_batch(max_batch);
        let gdn = GdnWorkspace::new(qwen4_shapes::gdn_shape(config), max_batch);
        let qsa = QsaBlockWorkspace::new(qwen4_shapes::qsa_config(config, max_seq), max_batch);
        let ple = PleWorkspace::new_shape(qwen4_shapes::ple_shape(config), max_batch);
        let hc = Qwen4HcWorkspace::new(qwen4_shapes::hc_config(config), max_batch);
        let moe = Qwen4MoeWorkspace::new(qwen4_shapes::moe_config(config), max_batch);
        let hyper = alloc_f32(max_batch * config.hc_dim, "qwen4.hyper")?;
        let ple_out = alloc_f32(max_batch * config.hc_dim, "qwen4.ple_out")?;
        let mixed = alloc_f32(max_batch * config.n_embd, "qwen4.mixed")?;
        let block_out = alloc_f32(max_batch * config.n_embd, "qwen4.block_out")?;
        let injection = alloc_f32(max_batch * config.hc_count, "qwen4.injection")?;
        Ok(Self {
            max_batch,
            max_seq,
            gdn,
            qsa,
            ple,
            hc,
            moe,
            hyper,
            ple_out,
            mixed,
            block_out,
            injection,
        })
    }

    /// Block workspace payload bytes (GDN + QSA + PLE + HC + MoE).
    pub fn workspace_bytes(config: &Qwen4Config, max_seq: usize, max_batch: usize) -> Result<usize, CoreError> {
        qwen4_shapes::validate_runtime_config(config, max_seq)?;
        let batch = qwen4_shapes::normalize_prefill_batch(max_batch);
        let mut total = GdnWorkspace::allocation_bytes(qwen4_shapes::gdn_shape(config), batch);
        total = total
            .checked_add(QsaBlockWorkspace::allocation_bytes(
                qwen4_shapes::qsa_config(config, max_seq),
                batch,
            ))
            .and_then(|v| v.checked_add(PleWorkspace::allocation_bytes_shape(qwen4_shapes::ple_shape(config), batch)))
            .and_then(|v| v.checked_add(Qwen4HcWorkspace::allocation_bytes(qwen4_shapes::hc_config(config), batch)))
            .and_then(|v| v.checked_add(Qwen4MoeWorkspace::allocation_bytes(qwen4_shapes::moe_config(config), batch)))
            .ok_or_else(|| CoreError::Config("qwen4: workspace size overflow".into()))?;
        Ok(total)
    }

    /// Batch-resident residual/hyper-connection stream buffer bytes.
    pub fn residual_stream_bytes(config: &Qwen4Config, max_batch: usize) -> Result<usize, CoreError> {
        // Validate scalar geometry via a minimal config check independent of
        // max_seq is done by callers; all fields used here are plain sizes.
        let batch = qwen4_shapes::normalize_prefill_batch(max_batch);
        let elems = batch
            .checked_mul(2 * config.hc_dim + 2 * config.n_embd + config.hc_count)
            .ok_or_else(|| CoreError::Config("qwen4: residual stream size overflow".into()))?;
        elems
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or_else(|| CoreError::Config("qwen4: residual stream byte overflow".into()))
    }

    /// Exact heap bytes allocated by [`Qwen4Scratch::new`]: all shared block
    /// workspaces plus the batch residual streams.
    pub fn allocation_bytes(
        config: &Qwen4Config,
        max_seq: usize,
        max_batch: usize,
    ) -> Result<usize, CoreError> {
        let workspace = Self::workspace_bytes(config, max_seq, max_batch)?;
        let residual = Self::residual_stream_bytes(config, max_batch)?;
        workspace
            .checked_add(residual)
            .ok_or_else(|| CoreError::Config("qwen4: scratch size overflow".into()))
    }

    pub fn scratch_bytes(&self) -> usize {
        self.gdn.scratch_bytes()
            + self.qsa.scratch_bytes()
            + self.ple.scratch_bytes()
            + self.hc.scratch_bytes()
            + self.moe.scratch_bytes()
            + (self.hyper.len()
                + self.ple_out.len()
                + self.mixed.len()
                + self.block_out.len()
                + self.injection.len())
                * core::mem::size_of::<f32>()
    }

    pub fn residual_bytes(&self) -> usize {
        (self.hyper.len()
            + self.ple_out.len()
            + self.mixed.len()
            + self.block_out.len()
            + self.injection.len())
            * core::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Architecture, ModelConfig};
    use rustllm_kernels::RopeLayout;

    #[test]
    fn rope_freqs_divide_inverse_frequencies() {
        let cfg = ModelConfig {
            arch: Architecture::Llama,
            n_vocab: 32,
            n_ctx_train: 128,
            n_embd: 16,
            n_layers: 1,
            n_ffn: 32,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 4,
            q_dim: 16,
            kv_dim: 8,
            rope_dim: 4,
            rope_theta: 10_000.0,
            rope_freq_scale: 1.0,
            rope_attn_factor: 1.0,
            rope_yarn: None,
            rope_layout: RopeLayout::Adjacent,
            rms_eps: 1e-5,
            has_qkv_bias: false,
            rope_freqs: Some(vec![4.0, 1.0]),
            n_expert: 0,
            n_expert_used: 0,
            n_expert_shared: 0,
            n_ff_exp: 32,
            n_ff_shexp: 32,
            moe_norm_topk: false,
            moe_gating: crate::config::MoeGating::Softmax,
            moe_weights_scale: 1.0,
            n_expert_groups: 0,
            n_group_used: 0,
        };
        let sc = Scratch::new(&cfg, 16, 1).unwrap();
        assert_eq!(sc.rope_inv_freq.len(), 2);
        // j=0: theta^0 / 4.0 = 0.25; j=1: theta^(-0.5) / 1.0 = 0.01
        assert!((sc.rope_inv_freq[0] - 0.25).abs() < 1e-7);
        assert!((sc.rope_inv_freq[1] - 0.01).abs() < 1e-7);

        let mut cfg_linear = cfg.clone();
        cfg_linear.rope_freqs = None;
        cfg_linear.rope_freq_scale = 0.25; // linear scaling factor 4
        let sc2 = Scratch::new(&cfg_linear, 16, 1).unwrap();
        assert!((sc2.rope_inv_freq[0] - 0.25).abs() < 1e-7);
        assert!((sc2.rope_inv_freq[1] - 0.0025).abs() < 1e-7);

        // llama3 tag without factors is rejected by config::from_gguf; here
        // verify the frequency table maths matches ggml's YaRN formulas.
    }

    #[test]
    fn estimate_bytes_matches_allocation() {
        let cfg = ModelConfig {
            arch: Architecture::Llama,
            n_vocab: 32,
            n_ctx_train: 128,
            n_embd: 16,
            n_layers: 1,
            n_ffn: 32,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 4,
            q_dim: 16,
            kv_dim: 8,
            rope_dim: 4,
            rope_theta: 10_000.0,
            rope_freq_scale: 1.0,
            rope_attn_factor: 1.0,
            rope_yarn: None,
            rope_layout: RopeLayout::Adjacent,
            rms_eps: 1e-5,
            has_qkv_bias: false,
            rope_freqs: None,
            n_expert: 0,
            n_expert_used: 0,
            n_expert_shared: 0,
            n_ff_exp: 32,
            n_ff_shexp: 32,
            moe_norm_topk: false,
            moe_gating: crate::config::MoeGating::Softmax,
            moe_weights_scale: 1.0,
            n_expert_groups: 0,
            n_group_used: 0,
        };
        for (seq, batch) in [(16usize, 1usize), (64, 7), (2048, 32)] {
            let sc = Scratch::new(&cfg, seq, batch).unwrap();
            assert_eq!(Scratch::estimate_bytes(&cfg, seq, batch), sc.bytes());
        }
        let mut moe = cfg.clone();
        moe.n_expert = 8;
        moe.n_expert_used = 3;
        moe.n_expert_shared = 1;
        moe.n_ff_exp = 48;
        moe.n_ff_shexp = 40;
        for (seq, batch) in [(16usize, 1usize), (64, 7), (128, 16)] {
            let sc = Scratch::new(&moe, seq, batch).unwrap();
            assert_eq!(Scratch::estimate_bytes(&moe, seq, batch), sc.bytes());
        }
    }

    #[test]
    fn yarn_scaling_matches_ggml_formula() {
        use crate::config::RopeYarn;
        let cfg = ModelConfig {
            arch: Architecture::Llama,
            n_vocab: 32,
            n_ctx_train: 128,
            n_embd: 16,
            n_layers: 1,
            n_ffn: 32,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 4,
            q_dim: 16,
            kv_dim: 8,
            rope_dim: 8,
            rope_theta: 10_000.0,
            rope_freq_scale: 0.25,
            rope_attn_factor: 1.0,
            rope_yarn: Some(RopeYarn {
                factor: 4.0,
                orig_ctx: 128,
                beta_fast: 32.0,
                beta_slow: 1.0,
                ext_factor: 1.0,
            }),
            rope_layout: RopeLayout::Adjacent,
            rms_eps: 1e-5,
            has_qkv_bias: false,
            rope_freqs: None,
            n_expert: 0,
            n_expert_used: 0,
            n_expert_shared: 0,
            n_ff_exp: 32,
            n_ff_shexp: 32,
            moe_norm_topk: false,
            moe_gating: crate::config::MoeGating::Softmax,
            moe_weights_scale: 1.0,
            n_expert_groups: 0,
            n_group_used: 0,
        };
        // n_dims=8, n_ctx_orig=128, base=10000, betas 32/1:
        // corr_dim(32) = -0.196 -> floor -1 -> clamped 0;
        // corr_dim(1) = 1.309 -> ceil 2 -> dims [0, 2].
        assert_eq!(yarn_corr_dims(8, 128, 10_000.0, 32.0, 1.0), [0.0, 2.0]);
        let sc = Scratch::new(&cfg, 16, 1).unwrap();
        // base inv_freq = [1, 0.1, 0.01, 0.001]; ramp = [1, 0.5, 0, 0];
        // mix = ramp; scale = 0.25*(1-mix)+mix = [1, 0.625, 0.25, 0.25].
        let expected = [1.0f32, 0.0625, 0.0025, 0.00025];
        for (j, e) in expected.iter().enumerate() {
            assert!((sc.rope_inv_freq[j] - e).abs() < 1e-7, "j={j}: {} vs {e}", sc.rope_inv_freq[j]);
        }
        // ext_factor = 0 disables interpolation entirely.
        let mut cfg_no_ext = cfg.clone();
        cfg_no_ext.rope_yarn.as_mut().unwrap().ext_factor = 0.0;
        let sc_no = Scratch::new(&cfg_no_ext, 16, 1).unwrap();
        let expected_no = [0.25f32, 0.025, 0.0025, 0.00025];
        for (j, e) in expected_no.iter().enumerate() {
            assert!((sc_no.rope_inv_freq[j] - e).abs() < 1e-7, "noext j={j}");
        }
    }
}
