use crate::error::CoreError;
use crate::gguf::GgufFile;
#[cfg(feature = "qwen4")]
use crate::split_gguf::SplitGguf;
use rustllm_kernels::quant::TensorType;
use rustllm_kernels::RopeLayout;

/// Supported transformer families (GGUF `general.architecture`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Mixtral,
    Olmoe,
}

impl Architecture {
    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen2Moe => "qwen2moe",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Mixtral => "mixtral",
            Self::Olmoe => "olmoe",
        }
    }

    fn uses_neox_rope(self) -> bool {
        matches!(
            self,
            Self::Qwen2 | Self::Qwen2Moe | Self::Qwen3 | Self::Qwen3Moe | Self::Olmoe
        )
    }
}

/// Expert router activation function (`<arch>.expert_gating_func`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeGating {
    Softmax,
    Sigmoid,
}

/// YaRN RoPE scaling parameters extracted from GGUF metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeYarn {
    /// Context extension factor (`rope.scaling.factor`), > 1.
    pub factor: f32,
    /// Original training context length (`rope.scaling.original_context_length`).
    pub orig_ctx: usize,
    /// Low-frequency correction dimension (`rope.scaling.yarn_beta_fast`).
    pub beta_fast: f32,
    /// High-frequency correction dimension (`rope.scaling.yarn_beta_slow`).
    pub beta_slow: f32,
    /// Extrapolation mix factor (`rope.scaling.yarn_ext_factor`).
    pub ext_factor: f32,
}

/// Hyper-parameters extracted from GGUF metadata and validated.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: Architecture,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub n_embd: usize,
    pub n_layers: usize,
    pub n_ffn: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Query/output projection width (`n_head * head_dim`).
    pub q_dim: usize,
    /// Key/value projection width (`n_head_kv * head_dim`).
    pub kv_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    /// Multiplicative frequency scale (1.0 for unscaled RoPE; 1/factor for linear scaling).
    pub rope_freq_scale: f32,
    /// Magnitude multiplier applied to RoPE cos/sin tables (1.0 unless YaRN
    /// or explicit `rope.scaling.attn_factor` metadata requests scaling).
    pub rope_attn_factor: f32,
    /// Present when `rope.scaling.type` is `yarn`.
    pub rope_yarn: Option<RopeYarn>,
    pub rope_layout: RopeLayout,
    pub rms_eps: f32,
    /// False when Qwen2-style Q/K/V biases are present (inferred from tensors).
    pub has_qkv_bias: bool,
    /// Optional per-frequency RoPE factors from GGUF `rope_freqs.weight`
    /// (length `rope_dim / 2`). Llama-3.1/3.2 checkpoints store their smooth
    /// llama3 RoPE scaling here; inverse frequencies are divided by these
    /// factors at runtime.
    pub rope_freqs: Option<Vec<f32>>,
    /// Number of routed experts per MoE layer (0 for dense models).
    pub n_expert: usize,
    /// Top-k experts activated per token (0 for dense models).
    pub n_expert_used: usize,
    /// Number of dense shared experts per layer (0 or 1 supported).
    pub n_expert_shared: usize,
    /// Per-expert FFN intermediate width (`expert_feed_forward_length`,
    /// defaults to `n_ffn`).
    pub n_ff_exp: usize,
    /// Shared-expert FFN intermediate width (`expert_shared_feed_forward_length`,
    /// defaults to `n_ffn`).
    pub n_ff_shexp: usize,
    /// Renormalize selected top-k router weights to sum to 1.
    pub moe_norm_topk: bool,
    /// Router gating activation function.
    pub moe_gating: MoeGating,
    /// Router weight multiplier (`expert_weights_scale`; 0.0/1.0 = no scale).
    pub moe_weights_scale: f32,
    /// DeepSeek-V3-style group-limited routing: number of expert groups
    /// (0 or 1 = disabled).
    pub n_expert_groups: usize,
    /// Number of highest-scoring expert groups kept per token when
    /// `n_expert_groups > 1`.
    pub n_group_used: usize,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, CoreError> {
        let arch_str = gguf
            .get_str("general.architecture")
            .map_err(|e| CoreError::Config(format!("missing general.architecture: {e}")))?;
        let arch = match arch_str {
            "llama" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            "qwen2moe" => Architecture::Qwen2Moe,
            "qwen3" => Architecture::Qwen3,
            "qwen3moe" => Architecture::Qwen3Moe,
            "mixtral" => Architecture::Mixtral,
            "olmoe" => Architecture::Olmoe,
            #[cfg(feature = "qwen4")]
            "qwen4exp" => {
                return Err(CoreError::Unsupported(
                    "architecture `qwen4exp` is experimental: use Qwen4Config::from_shards and split-gguf load-only path; generation is disabled until Qwen4 operators are wired"
                        .into(),
                ));
            }
            other => {
                return Err(CoreError::Unsupported(format!(
                    "architecture `{other}` (supported: llama, qwen2, qwen2moe, qwen3, qwen3moe, mixtral, olmoe)"
                )))
            }
        };
        let prefix = arch.name();
        let key = |suffix: &str| format!("{prefix}.{suffix}");

        let req_u64 = |suffix: &str| -> Result<u64, CoreError> {
            let k = key(suffix);
            gguf.get_u64(&k)
                .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))
        };
        let opt_u64 = |suffix: &str| -> Result<Option<u64>, CoreError> {
            let k = key(suffix);
            if gguf.contains_key(&k) {
                Ok(Some(
                    gguf.get_u64(&k)
                        .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))?,
                ))
            } else {
                Ok(None)
            }
        };

        let n_layers = req_u64("block_count")? as usize;
        let n_embd = req_u64("embedding_length")? as usize;
        let n_ffn = req_u64("feed_forward_length")? as usize;
        let n_head = req_u64("attention.head_count")? as usize;
        let n_head_kv = opt_u64("attention.head_count_kv")?.unwrap_or(n_head as u64) as usize;
        let n_ctx_train = opt_u64("context_length")?.unwrap_or(2048) as usize;
        let head_dim_opt = opt_u64("attention.key_length")?.map(|v| v as usize);
        let head_dim_v_opt = opt_u64("attention.value_length")?.map(|v| v as usize);
        let rope_dim_opt = opt_u64("rope.dimension_count")?.map(|v| v as usize);

        if n_layers == 0 || n_embd == 0 || n_ffn == 0 || n_head == 0 || n_head_kv == 0 {
            return Err(CoreError::Config("zero-valued model dimension".into()));
        }
        if !n_head.is_multiple_of(n_head_kv) {
            return Err(CoreError::Config(format!(
                "n_head ({n_head}) must be divisible by n_head_kv ({n_head_kv})"
            )));
        }
        if !n_embd.is_multiple_of(n_head) {
            return Err(CoreError::Config(format!(
                "n_embd ({n_embd}) must be divisible by n_head ({n_head})"
            )));
        }
        let head_dim = head_dim_opt.unwrap_or(n_embd / n_head);
        if let Some(hd_v) = head_dim_v_opt {
            if hd_v != head_dim {
                return Err(CoreError::Unsupported(format!(
                    "different key/value head dimensions ({head_dim} vs {hd_v}) are not supported"
                )));
            }
        }
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(CoreError::Config(format!(
                "head_dim ({head_dim}) must be a positive even number for RoPE"
            )));
        }
        let rope_dim = rope_dim_opt.unwrap_or(head_dim);
        if rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
            return Err(CoreError::Config(format!(
                "invalid rope.dimension_count {rope_dim} for head_dim {head_dim}"
            )));
        }
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;

        let k = key("rope.freq_base");
        let rope_theta = if gguf.contains_key(&k) {
            gguf.get_f32(&k)
                .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))?
        } else {
            10_000.0
        };
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(CoreError::Config(format!("invalid rope.freq_base {rope_theta}")));
        }

        let k = key("attention.layer_norm_rms_epsilon");
        let rms_eps = if gguf.contains_key(&k) {
            gguf.get_f32(&k)
                .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))?
        } else {
            1e-5
        };
        if !rms_eps.is_finite() || rms_eps < 0.0 {
            return Err(CoreError::Config(format!("invalid rms epsilon {rms_eps}")));
        }

        // RoPE frequency scaling: none, linear, YaRN, or Llama-3 smooth
        // scaling via `rope_freqs.weight` (handled below).
        let mut rope_freq_scale = 1.0f32;
        let mut rope_yarn: Option<RopeYarn> = None;
        let opt_f32 = |gguf: &GgufFile, suffix: &str| -> Result<Option<f32>, CoreError> {
            let k = key(suffix);
            if gguf.contains_key(&k) {
                Ok(Some(
                    gguf.get_f32(&k)
                        .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))?,
                ))
            } else {
                Ok(None)
            }
        };
        let mut rope_attn_factor = opt_f32(gguf, "rope.scaling.attn_factor")?.unwrap_or(1.0);
        if !rope_attn_factor.is_finite() || rope_attn_factor <= 0.0 {
            return Err(CoreError::Config(format!(
                "invalid rope.scaling.attn_factor {rope_attn_factor}"
            )));
        }
        let scaling_key = key("rope.scaling.type");
        if let Some(st) = gguf.get_str_opt(&scaling_key) {
            match st {
                "none" => {}
                "linear" => {
                    // Newer GGUFs use `rope.scaling.factor`; accept the
                    // legacy `rope.scale_linear` alias as well.
                    let factor = match opt_f32(gguf, "rope.scaling.factor")? {
                        Some(v) => v,
                        None => opt_f32(gguf, "rope.scale_linear")?.ok_or_else(|| {
                            CoreError::Config(
                                "linear rope scaling requested without rope.scaling.factor".into(),
                            )
                        })?,
                    };
                    if !factor.is_finite() || factor <= 0.0 {
                        return Err(CoreError::Config(format!("invalid rope scaling factor {factor}")));
                    }
                    rope_freq_scale = 1.0 / factor;
                }
                "yarn" => {
                    let factor = match opt_f32(gguf, "rope.scaling.factor")? {
                        Some(v) => v,
                        None => opt_f32(gguf, "rope.scale_linear")?.unwrap_or(1.0),
                    };
                    if !factor.is_finite() || factor <= 0.0 {
                        return Err(CoreError::Config(format!("invalid rope scaling factor {factor}")));
                    }
                    let orig_ctx_u64 = opt_u64("rope.scaling.original_context_length")?
                        .unwrap_or(n_ctx_train as u64);
                    let orig_ctx = usize::try_from(orig_ctx_u64).map_err(|_| {
                        CoreError::Config(format!("invalid YaRN original_context_length {orig_ctx_u64}"))
                    })?;
                    // llama.cpp treats 0 as "use n_ctx_train".
                    let orig_ctx = if orig_ctx == 0 { n_ctx_train } else { orig_ctx };
                    let beta_fast = opt_f32(gguf, "rope.scaling.yarn_beta_fast")?.unwrap_or(32.0);
                    let beta_slow = opt_f32(gguf, "rope.scaling.yarn_beta_slow")?.unwrap_or(1.0);
                    let ext_factor = opt_f32(gguf, "rope.scaling.yarn_ext_factor")?.unwrap_or(1.0);
                    let yarn_attn_meta =
                        opt_f32(gguf, "rope.scaling.yarn_attn_factor")?.unwrap_or(1.0);
                    let log_mul = opt_f32(gguf, "rope.scaling.yarn_log_multiplier")?.unwrap_or(0.0);
                    if !beta_fast.is_finite()
                        || beta_fast <= 0.0
                        || !beta_slow.is_finite()
                        || beta_slow <= 0.0
                    {
                        return Err(CoreError::Config(format!(
                            "invalid YaRN beta values (fast {beta_fast}, slow {beta_slow})"
                        )));
                    }
                    if !ext_factor.is_finite() {
                        return Err(CoreError::Config(format!(
                            "invalid YaRN extrapolation factor {ext_factor}"
                        )));
                    }
                    if !yarn_attn_meta.is_finite() || yarn_attn_meta <= 0.0 {
                        return Err(CoreError::Config(format!(
                            "invalid YaRN attention factor {yarn_attn_meta}"
                        )));
                    }
                    if !log_mul.is_finite() || log_mul < 0.0 {
                        return Err(CoreError::Config(format!(
                            "invalid YaRN log multiplier {log_mul}"
                        )));
                    }
                    rope_freq_scale = 1.0 / factor;
                    let get_mscale = |scale: f32, m: f32| -> f32 {
                        if scale <= 1.0 {
                            1.0
                        } else {
                            0.1 * m * scale.ln() + 1.0
                        }
                    };
                    // Match llama.cpp's effective magnitude factor:
                    // with extrapolation enabled, ggml recomputes mscale from
                    // the factor (or log multiplier); with ext_factor == 0 the
                    // explicit yarn_attn_factor metadata is used. The metadata
                    // `attn_factor` multiplies on top.
                    let mscale = if ext_factor == 0.0 {
                        yarn_attn_meta
                    } else if log_mul != 0.0 {
                        let denom = get_mscale(factor, log_mul);
                        if denom.abs() < 1e-6 {
                            1.0
                        } else {
                            get_mscale(factor, 1.0) / denom
                        }
                    } else {
                        get_mscale(factor, 1.0)
                    };
                    rope_attn_factor *= mscale;
                    rope_yarn = Some(RopeYarn {
                        factor,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                        ext_factor,
                    });
                }
                "llama3" => {
                    // Llama-3 scaling factors are stored in `rope_freqs.weight`;
                    // this metadata tag (when present) is handled below.
                }
                other => {
                    return Err(CoreError::Unsupported(format!(
                        "rope scaling type `{other}` (supported: none, linear, yarn, llama3 via rope_freqs.weight)"
                    )))
                }
            }
        }

        let rope_layout = if arch.uses_neox_rope() {
            // Qwen2/Qwen3/OLMoE families keep split-half (NeoX) RoPE.
            RopeLayout::NeoX
        } else {
            // Llama/SmolLM/Mixtral Q/K weights are permuted for adjacent RoPE.
            RopeLayout::Adjacent
        };

        let n_vocab = match gguf.tensor("token_embd.weight") {
            Some(t) if t.dims().len() == 2 => t.dims()[1] as usize,
            _ => opt_u64("vocab_size")?.map(|v| v as usize).ok_or_else(|| {
                CoreError::Config("cannot determine vocab size (no token_embd.weight or vocab_size)".into())
            })?,
        };

        let has_qkv_bias = gguf
            .tensor("blk.0.attn_q.bias")
            .map(|t| t.ty() == TensorType::F32 || t.ty() == TensorType::F16)
            .unwrap_or(false);

        let rope_freqs = if let Some(view) = gguf.tensor("rope_freqs.weight") {
            let half = rope_dim / 2;
            if view.dims() != [half as u64] {
                return Err(CoreError::Config(format!(
                    "rope_freqs.weight has dims {:?}, expected [{half}]",
                    view.dims()
                )));
            }
            if view.ty() != TensorType::F32 {
                return Err(CoreError::Unsupported(format!(
                    "rope_freqs.weight has type {}, expected F32",
                    view.ty().name()
                )));
            }
            let factors = view.as_f32()?;
            if factors.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(CoreError::Config(
                    "rope_freqs.weight contains non-finite or non-positive factors".into(),
                ));
            }
            Some(factors.to_vec())
        } else {
            None
        };
        if gguf.get_str_opt(&key("rope.scaling.type")) == Some("llama3") && rope_freqs.is_none() {
            return Err(CoreError::Config(
                "rope.scaling.type is llama3 but rope_freqs.weight is missing".into(),
            ));
        }

        // ---- Mixture-of-Experts hyper-parameters ---------------------------
        // Some MoE exporters store per-layer uniform arrays for expert routing
        // widths/counts; accept them when every layer agrees.
        let opt_uniform_usize = |suffix: &str| -> Result<Option<usize>, CoreError> {
            let k = key(suffix);
            match gguf.value_type(&k) {
                None => Ok(None),
                Some(crate::gguf::ValueType::Array) => {
                    let arr = gguf
                        .get_i64_array(&k)
                        .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))?;
                    if arr.is_empty() {
                        return Ok(None);
                    }
                    let first = arr[0];
                    if arr.iter().any(|&v| v != first) {
                        return Err(CoreError::Unsupported(format!(
                            "per-layer varying `{k}` arrays are not supported"
                        )));
                    }
                    if first < 0 {
                        return Err(CoreError::Config(format!(
                            "metadata key `{k}` has negative value {first}"
                        )));
                    }
                    Ok(Some(first as usize))
                }
                Some(_) => {
                    let v = gguf
                        .get_u64(&k)
                        .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))?;
                    Ok(Some(v as usize))
                }
            }
        };
        let n_expert = opt_u64("expert_count")?.unwrap_or(0) as usize;
        let n_expert_used = opt_uniform_usize("expert_used_count")?.unwrap_or(0);
        if n_expert > 0 {
            if n_expert_used == 0 || n_expert_used > n_expert {
                return Err(CoreError::Config(format!(
                    "invalid expert routing: expert_count={n_expert}, expert_used_count={n_expert_used}"
                )));
            }
        } else if n_expert_used != 0 {
            return Err(CoreError::Config(
                "expert_used_count present without expert_count".into(),
            ));
        }
        let has_shexp_tensor = gguf.tensor("blk.0.ffn_gate_shexp.weight").is_some();
        let n_expert_shared = opt_u64("expert_shared_count")?
            .map(|v| v as usize)
            .unwrap_or(if n_expert > 0 && has_shexp_tensor { 1 } else { 0 });
        if n_expert_shared > 1 {
            return Err(CoreError::Unsupported(format!(
                "expert_shared_count={n_expert_shared} > 1 is not supported"
            )));
        }
        if n_expert_shared > 0 && n_expert == 0 {
            return Err(CoreError::Config(
                "shared experts require expert_count > 0".into(),
            ));
        }
        let fallback_ff_exp = if n_expert > 0 && arch == Architecture::Olmoe {
            // OLMoE stores its expert width directly in `feed_forward_length`
            // and has no separate `expert_feed_forward_length` key.
            n_ffn
        } else if n_expert > 0 && n_expert_used > 0 {
            (n_ffn / n_expert_used).max(1)
        } else {
            n_ffn
        };
        let n_ff_exp = opt_uniform_usize("expert_feed_forward_length")?
            .unwrap_or(fallback_ff_exp);
        let n_ff_shexp = opt_uniform_usize("expert_shared_feed_forward_length")?
            .unwrap_or(n_ffn);
        if n_expert > 0
            && (n_ff_exp == 0 || (n_expert_shared > 0 && n_ff_shexp == 0))
        {
            return Err(CoreError::Config(
                "MoE expert feed-forward length must be non-zero".into(),
            ));
        }
        let default_norm = matches!(
            arch,
            Architecture::Llama | Architecture::Mixtral | Architecture::Qwen3Moe
        );
        let norm_key = key("expert_weights_norm");
        let moe_norm_topk = if gguf.contains_key(&norm_key) {
            gguf.get_bool(&norm_key)
                .map_err(|e| CoreError::Config(format!("metadata key `{norm_key}`: {e}")))?
        } else {
            default_norm
        };
        let moe_weights_scale = {
            let k = key("expert_weights_scale");
            if gguf.contains_key(&k) {
                let v = gguf.get_f32(&k)
                    .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))?;
                if !v.is_finite() || v < 0.0 {
                    return Err(CoreError::Config(format!("invalid expert_weights_scale {v}")));
                }
                if v == 0.0 { 1.0 } else { v }
            } else {
                1.0
            }
        };
        let moe_gating = {
            let k = key("expert_gating_func");
            if gguf.contains_key(&k) {
                if let Some(s) = gguf.get_str_opt(&k) {
                    match s {
                        "softmax" => MoeGating::Softmax,
                        "sigmoid" => MoeGating::Sigmoid,
                        other => {
                            return Err(CoreError::Unsupported(format!(
                                "expert_gating_func=`{other}` (supported: softmax, sigmoid)"
                            )))
                        }
                    }
                } else {
                    match gguf.get_u64(&k)
                        .map_err(|e| CoreError::Config(format!("metadata key `{k}`: {e}")))?
                    {
                        0 | 1 => MoeGating::Softmax,
                        2 => MoeGating::Sigmoid,
                        v => {
                            return Err(CoreError::Unsupported(format!(
                                "expert_gating_func={v} (supported: 1=softmax, 2=sigmoid)"
                            )))
                        }
                    }
                }
            } else {
                MoeGating::Softmax
            }
        };

        let n_expert_groups = opt_u64("expert_group_count")?.unwrap_or(0) as usize;
        let n_group_used = opt_u64("expert_group_used_count")?.unwrap_or(0) as usize;
        let (n_expert_groups, n_group_used) = if n_expert_groups > 1 {
            if n_expert == 0 {
                return Err(CoreError::Config(
                    "expert_group_count requires expert_count > 0".into(),
                ));
            }
            if !n_expert.is_multiple_of(n_expert_groups) {
                return Err(CoreError::Config(format!(
                    "expert_count {n_expert} is not divisible by expert_group_count {n_expert_groups}"
                )));
            }
            if n_expert_groups > 64 {
                return Err(CoreError::Unsupported(format!(
                    "expert_group_count={n_expert_groups} > 64 is not supported"
                )));
            }
            if n_group_used == 0 || n_group_used >= n_expert_groups {
                return Err(CoreError::Config(format!(
                    "invalid expert group routing: groups={n_expert_groups}, group_used={n_group_used}"
                )));
            }
            let per_group = n_expert / n_expert_groups;
            if n_expert_used > n_group_used * per_group {
                return Err(CoreError::Config(format!(
                    "expert_used_count {n_expert_used} exceeds capacity {} of {n_group_used} selected groups",
                    n_group_used * per_group
                )));
            }
            (n_expert_groups, n_group_used)
        } else {
            (0, 0)
        };

        Ok(Self {
            arch,
            n_vocab,
            n_ctx_train,
            n_embd,
            n_layers,
            n_ffn,
            n_head,
            n_head_kv,
            head_dim,
            q_dim,
            kv_dim,
            rope_dim,
            rope_theta,
            rope_freq_scale,
            rope_attn_factor,
            rope_yarn,
            rope_layout,
            rms_eps,
            has_qkv_bias,
            rope_freqs,
            n_expert,
            n_expert_used,
            n_expert_shared,
            n_ff_exp,
            n_ff_shexp,
            moe_norm_topk,
            moe_gating,
            moe_weights_scale,
            n_expert_groups,
            n_group_used,
        })
    }

    pub fn group_size(&self) -> usize {
        self.n_head / self.n_head_kv
    }

    /// Bytes of FP32 KV cache per token across all layers (K and V).
    pub fn kv_bytes_per_token_f32(&self) -> usize {
        self.n_layers * self.kv_dim * 2 * 4
    }

    /// Estimate raw weight bytes from tensor views (for reporting only).
    pub fn estimate_scratch_bytes(&self, max_seq: usize, max_batch: usize) -> usize {
        let b = max_batch;
        let emb = self.n_embd;
        let q = self.q_dim;
        let kv = self.kv_dim;
        let ffn = self.n_ffn;
        let v = self.n_vocab;

        (b * (3 * emb + 2 * q + 2 * kv + 2 * ffn + 2) + 2 * max_seq * self.head_dim + max_seq + v + v) * 4
    }
}

// ---------------------------------------------------------------------------
// Experimental Qwen4 (`qwen4exp`) configuration (Q05, opt-in `qwen4` feature)
// ---------------------------------------------------------------------------
#[cfg(feature = "qwen4")]
#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ctx_train: usize,
    pub n_vocab: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub rope_dim: usize,
    pub rope_sections: Vec<u64>,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub full_attention_interval: usize,
    pub recurrent_layers: Vec<bool>,
    pub compress_ratios: Vec<u32>,
    pub indexer_compress_ratio: u32,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ff_exp: usize,
    pub expert_ff_shexp: usize,
    pub linear_key_heads: usize,
    pub linear_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_dim: usize,
    pub ssm_inner_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_state_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub hc_dim: usize,
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_kv_heads: usize,
    pub ple_layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: usize,
    pub ple_image_token_id: usize,
    pub ple_head_dim: usize,
    pub ple_embed_dim: usize,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab_sizes: Vec<u64>,
    pub ple_multipliers: Vec<i64>,
    pub ple_padded_rows: u64,
    pub file_type: u32,
}

#[cfg(feature = "qwen4")]
impl Qwen4Config {
    /// Parse and validate `qwen4exp` metadata from the split GGUF's primary
    /// shard (which carries the full metadata block in the pinned layout).
    /// No weights are allocated and generation is not enabled.
    pub fn from_shards(split: &SplitGguf) -> Result<Self, CoreError> {
        let gguf = split.primary();
        let arch = gguf
            .get_str("general.architecture")
            .map_err(|e| CoreError::Config(format!("qwen4exp: general.architecture: {e}")))?;
        if arch != "qwen4exp" {
            return Err(CoreError::Config(format!(
                "expected architecture `qwen4exp`, got `{arch}`"
            )));
        }
        let file_type = gguf
            .get_u32("general.file_type")
            .map_err(|e| CoreError::Config(format!("qwen4exp: general.file_type: {e}")))?;
        if file_type != 15 {
            return Err(CoreError::Unsupported(format!(
                "qwen4exp: only the pinned Q4_K_M layout (general.file_type=15) is validated; got file_type={file_type}"
            )));
        }
        let req_u64 = |suffix: &str| -> Result<u64, CoreError> {
            let k = format!("qwen4exp.{suffix}");
            gguf.get_u64(&k)
                .map_err(|e| CoreError::Config(format!("qwen4exp metadata `{k}`: {e}")))
        };
        let req_usize = |suffix: &str| -> Result<usize, CoreError> {
            let v = req_u64(suffix)?;
            usize::try_from(v).map_err(|_| {
                CoreError::Config(format!("qwen4exp.{suffix}={v} does not fit in usize"))
            })
        };
        let req_i64_arr = |suffix: &str| -> Result<Vec<i64>, CoreError> {
            let k = format!("qwen4exp.{suffix}");
            gguf.get_i64_array(&k)
                .map_err(|e| CoreError::Config(format!("qwen4exp metadata `{k}`: {e}")))
        };
        let n_layers = req_usize("block_count")?;
        let n_embd = req_usize("embedding_length")?;
        let n_ctx_train = req_usize("context_length")?;
        if n_layers == 0 || n_embd == 0 || n_ctx_train == 0 {
            return Err(CoreError::Config("qwen4exp: zero-valued block/embedding/context size".into()));
        }
        let head_count = req_usize("attention.head_count")?;
        let head_count_kv = req_usize("attention.head_count_kv")?;
        let head_dim = req_usize("attention.key_length")?;
        let value_head_dim = req_usize("attention.value_length")?;
        if head_count == 0 || head_count_kv == 0 || head_dim == 0 || head_dim != value_head_dim {
            return Err(CoreError::Config(format!(
                "qwen4exp: invalid attention heads/kv heads/head dims ({head_count}/{head_count_kv}/{head_dim}/{value_head_dim})"
            )));
        }
        if !head_count.is_multiple_of(head_count_kv) {
            return Err(CoreError::Config(format!(
                "qwen4exp: head_count {head_count} must be divisible by head_count_kv {head_count_kv}"
            )));
        }
        let q_dim = head_count.checked_mul(head_dim).ok_or_else(|| CoreError::Config("qwen4exp: q_dim overflow".into()))?;
        let kv_dim = head_count_kv.checked_mul(head_dim).ok_or_else(|| CoreError::Config("qwen4exp: kv_dim overflow".into()))?;
        let rope_dim = req_usize("rope.dimension_count")?;
        if rope_dim == 0 || rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(CoreError::Config(format!("qwen4exp: invalid rope.dimension_count {rope_dim} for head_dim {head_dim}")));
        }
        let rope_sections = req_i64_arr("rope.dimension_sections")?
            .into_iter()
            .map(|v| u64::try_from(v).map_err(|_| CoreError::Config("qwen4exp: negative rope.dimension_sections".into())))
            .collect::<Result<Vec<_>, _>>()?;
        if rope_sections.len() != 4 || rope_sections.iter().sum::<u64>() != (rope_dim / 2) as u64 {
            return Err(CoreError::Config(format!(
                "qwen4exp: rope.dimension_sections {rope_sections:?} must have 4 entries summing to rope_dim/2 ({})",
                rope_dim / 2
            )));
        }
        let rope_theta = gguf
            .get_f32("qwen4exp.rope.freq_base")
            .map_err(|e| CoreError::Config(format!("qwen4exp metadata `qwen4exp.rope.freq_base`: {e}")))?;
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(CoreError::Config(format!("qwen4exp: invalid rope.freq_base {rope_theta}")));
        }
        let rms_eps = gguf
            .get_f32("qwen4exp.attention.layer_norm_rms_epsilon")
            .map_err(|e| CoreError::Config(format!("qwen4exp metadata `qwen4exp.attention.layer_norm_rms_epsilon`: {e}")))?;
        if !rms_eps.is_finite() || rms_eps < 0.0 {
            return Err(CoreError::Config(format!("qwen4exp: invalid rms epsilon {rms_eps}")));
        }
        let full_attention_interval = req_usize("full_attention_interval")?;
        if full_attention_interval == 0 {
            return Err(CoreError::Config("qwen4exp: full_attention_interval must be > 0".into()));
        }
        let rec_raw = req_i64_arr("attention.recurrent_layers")?;
        if rec_raw.len() != n_layers {
            return Err(CoreError::Config(format!(
                "qwen4exp: attention.recurrent_layers len {} != block_count {n_layers}",
                rec_raw.len()
            )));
        }
        let mut recurrent_layers = Vec::with_capacity(n_layers);
        for (i, &v) in rec_raw.iter().enumerate() {
            let rec = match v {
                0 => false,
                1 => true,
                other => return Err(CoreError::Config(format!("qwen4exp: recurrent_layers[{i}]={other} is not 0/1"))),
            };
            let expect_full = (i + 1) % full_attention_interval == 0;
            if rec == expect_full {
                return Err(CoreError::Unsupported(format!(
                    "qwen4exp: layer {i} recurrent={rec} does not match full_attention_interval={full_attention_interval} (only the pinned hybrid pattern is supported)"
                )));
            }
            recurrent_layers.push(rec);
        }
        let comp_raw = req_i64_arr("attention.compress_ratios")?;
        if comp_raw.len() != n_layers {
            return Err(CoreError::Config(format!(
                "qwen4exp: attention.compress_ratios len {} != block_count {n_layers}",
                comp_raw.len()
            )));
        }
        let mut compress_ratios = Vec::with_capacity(n_layers);
        let mut full_ratio: Option<u32> = None;
        for (i, &v) in comp_raw.iter().enumerate() {
            let ratio = u32::try_from(v).map_err(|_| CoreError::Config(format!("qwen4exp: invalid compress_ratios[{i}]={v}")))?;
            if recurrent_layers[i] {
                if ratio != 0 {
                    return Err(CoreError::Config(format!("qwen4exp: linear layer {i} has compress ratio {ratio}, expected 0")));
                }
            } else {
                if ratio == 0 {
                    return Err(CoreError::Config(format!("qwen4exp: full-attention layer {i} has zero compress ratio")));
                }
                match full_ratio {
                    None => full_ratio = Some(ratio),
                    Some(prev) if prev == ratio => {}
                    Some(prev) => return Err(CoreError::Unsupported(format!("qwen4exp: varying compression ratios ({prev} vs {ratio}) not supported"))),
                }
            }
            compress_ratios.push(ratio);
        }
        let indexer_compress_ratio = full_ratio.ok_or_else(|| CoreError::Config("qwen4exp: no full-attention layer".into()))?;
        let expert_count = req_usize("expert_count")?;
        let expert_used_count = req_usize("expert_used_count")?;
        let expert_ff_exp = req_usize("expert_feed_forward_length")?;
        let expert_ff_shexp = req_usize("expert_shared_feed_forward_length")?;
        if expert_count == 0 || expert_used_count == 0 || expert_used_count > expert_count || expert_ff_exp == 0 || expert_ff_shexp == 0 {
            return Err(CoreError::Config(format!(
                "qwen4exp: invalid MoE metadata (count={expert_count}, used={expert_used_count}, routed_ff={expert_ff_exp}, shared_ff={expert_ff_shexp})"
            )));
        }
        let linear_conv_kernel = req_usize("ssm.conv_kernel")?;
        let ssm_state_size = req_usize("ssm.state_size")?;
        let ssm_group_count = req_usize("ssm.group_count")?;
        let ssm_time_step_rank = req_usize("ssm.time_step_rank")?;
        let ssm_inner_size = req_usize("ssm.inner_size")?;
        if linear_conv_kernel < 2 || ssm_state_size == 0 || ssm_group_count == 0 || ssm_time_step_rank == 0 || ssm_inner_size == 0 {
            return Err(CoreError::Config("qwen4exp: invalid ssm.* dimensions".into()));
        }
        let linear_key_heads = ssm_group_count;
        let linear_value_heads = ssm_time_step_rank;
        let linear_key_head_dim = ssm_state_size;
        let linear_value_head_dim = ssm_state_size;
        if !linear_value_heads.is_multiple_of(linear_key_heads) {
            return Err(CoreError::Config(format!(
                "qwen4exp: linear_value_heads {linear_value_heads} not divisible by linear_key_heads {linear_key_heads}"
            )));
        }
        let key_dim = linear_key_heads.checked_mul(linear_key_head_dim).ok_or_else(|| CoreError::Config("qwen4exp: key_dim overflow".into()))?;
        let value_dim = linear_value_heads.checked_mul(linear_value_head_dim).ok_or_else(|| CoreError::Config("qwen4exp: value_dim overflow".into()))?;
        if ssm_inner_size != value_dim {
            return Err(CoreError::Config(format!("qwen4exp: ssm.inner_size {ssm_inner_size} != value_dim {value_dim}")));
        }
        let conv_dim = key_dim.checked_mul(2).and_then(|v| v.checked_add(value_dim)).ok_or_else(|| CoreError::Config("qwen4exp: conv_dim overflow".into()))?;
        let hc_count = req_usize("hyper_connection.count")?;
        let hc_lowrank = req_usize("hyper_connection.low_rank")?;
        if hc_count == 0 || hc_lowrank == 0 {
            return Err(CoreError::Config("qwen4exp: hyper-connection count/low_rank must be > 0".into()));
        }
        let hc_dim = hc_count.checked_mul(n_embd).ok_or_else(|| CoreError::Config("qwen4exp: hc_dim overflow".into()))?;
        let indexer_heads = req_usize("attention.indexer.head_count")?;
        let indexer_head_dim = req_usize("attention.indexer.key_length")?;
        let indexer_top_k = req_usize("attention.indexer.top_k")?;
        if indexer_heads == 0 || indexer_head_dim == 0 || indexer_top_k == 0 {
            return Err(CoreError::Config("qwen4exp: invalid indexer head/key/top_k dimensions".into()));
        }
        if !indexer_top_k.is_multiple_of(indexer_compress_ratio as usize) {
            return Err(CoreError::Config(format!(
                "qwen4exp: indexer top_k {indexer_top_k} is not divisible by compress ratio {indexer_compress_ratio}"
            )));
        }
        let ple_layers_raw = req_i64_arr("ple.layers")?;
        if ple_layers_raw.is_empty() {
            return Err(CoreError::Config("qwen4exp: ple.layers is empty".into()));
        }
        let mut ple_layers = Vec::with_capacity(ple_layers_raw.len());
        for &v in &ple_layers_raw {
            let layer = usize::try_from(v).map_err(|_| CoreError::Config(format!("qwen4exp: invalid ple.layers entry {v}")))?;
            if layer >= n_layers {
                return Err(CoreError::Config(format!("qwen4exp: ple layer {layer} out of range for {n_layers} layers")));
            }
            if ple_layers.contains(&layer) {
                return Err(CoreError::Config(format!("qwen4exp: duplicate PLE layer {layer}")));
            }
            ple_layers.push(layer);
        }
        let ngram_size = req_usize("ple.ngram_size")?;
        let heads_per_ngram = req_usize("ple.heads_per_ngram")?;
        let ple_conv_kernel = req_usize("ple.conv_kernel")?;
        let ple_eos_token_id = req_usize("ple.eos_token_id")?;
        let ple_image_token_id = req_usize("ple.image_token_id")?;
        let ple_head_dim = req_usize("embedding_length_per_layer_input")?;
        if ngram_size < 2 || heads_per_ngram == 0 || ple_conv_kernel < 2 || ple_head_dim == 0 {
            return Err(CoreError::Config("qwen4exp: invalid PLE ngram/heads/conv/head_dim metadata".into()));
        }
        let ngram_heads = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .ok_or_else(|| CoreError::Config("qwen4exp: ngram head count overflow".into()))?;
        let ple_embed_dim = ngram_heads
            .checked_mul(ple_head_dim)
            .ok_or_else(|| CoreError::Config("qwen4exp: ple_embed_dim overflow".into()))?;
        if ple_embed_dim != n_embd {
            return Err(CoreError::Unsupported(format!(
                "qwen4exp: ple_embed_dim {ple_embed_dim} != embedding_length {n_embd} is not supported"
            )));
        }
        let ple_multipliers = req_i64_arr("ple.layer_multipliers")?;
        if ple_multipliers.len() != ngram_size || ple_multipliers.iter().any(|&v| v <= 0) {
            return Err(CoreError::Config(format!(
                "qwen4exp: ple.layer_multipliers must have {ngram_size} positive values"
            )));
        }
        let ple_offsets_raw = req_i64_arr("ple.head_offsets")?;
        let ple_vocab_raw = req_i64_arr("ple.head_vocab_sizes")?;
        if ple_offsets_raw.len() != ngram_heads || ple_vocab_raw.len() != ngram_heads {
            return Err(CoreError::Config(format!(
                "qwen4exp: ple head offsets/sizes length ({}, {}) != ngram_heads {ngram_heads}",
                ple_offsets_raw.len(), ple_vocab_raw.len()
            )));
        }
        let ple_offsets = ple_offsets_raw.into_iter().map(|v| u64::try_from(v).map_err(|_| CoreError::Config("qwen4exp: negative ple.head_offsets".into()))).collect::<Result<Vec<_>, _>>()?;
        let ple_vocab_sizes = ple_vocab_raw.into_iter().map(|v| u64::try_from(v).map_err(|_| CoreError::Config("qwen4exp: negative ple.head_vocab_sizes".into()))).collect::<Result<Vec<_>, _>>()?;
        let mut expected_offset = 0u64;
        for i in 0..ngram_heads {
            if ple_offsets[i] != expected_offset || ple_vocab_sizes[i] == 0 {
                return Err(CoreError::Config(format!("qwen4exp: inconsistent PLE head offset/size at head {i}")));
            }
            expected_offset = expected_offset.checked_add(ple_vocab_sizes[i]).ok_or_else(|| CoreError::Config("qwen4exp: PLE vocab size overflow".into()))?;
        }
        let padded = expected_offset
            .checked_add(511)
            .map(|v| v / 512 * 512)
            .ok_or_else(|| CoreError::Config("qwen4exp: PLE padded row overflow".into()))?;
        let emb = split.tensor("token_embd.weight").ok_or_else(|| CoreError::Config("qwen4exp: missing token_embd.weight to determine vocab size".into()))?;
        if emb.dims().len() != 2 || emb.dims()[0] != n_embd as u64 || emb.dims()[1] == 0 || emb.dims()[1] > u64::from(u32::MAX) {
            return Err(CoreError::Config(format!("qwen4exp: invalid token_embd.weight dims {:?} for embedding_length {n_embd}", emb.dims())));
        }
        let n_vocab = emb.dims()[1] as usize;
        if ple_eos_token_id >= n_vocab || ple_image_token_id >= n_vocab {
            return Err(CoreError::Config("qwen4exp: PLE eos/image token id out of vocabulary".into()));
        }
        Ok(Self {
            n_layers, n_embd, n_ctx_train, n_vocab,
            head_count, head_count_kv, head_dim, q_dim, kv_dim,
            rope_dim, rope_sections, rope_theta, rms_eps,
            full_attention_interval, recurrent_layers, compress_ratios, indexer_compress_ratio,
            expert_count, expert_used_count, expert_ff_exp, expert_ff_shexp,
            linear_key_heads, linear_value_heads, linear_key_head_dim, linear_value_head_dim,
            linear_conv_kernel, key_dim, value_dim, conv_dim,
            ssm_inner_size, ssm_group_count, ssm_time_step_rank, ssm_state_size,
            hc_count, hc_lowrank, hc_dim,
            indexer_heads, indexer_head_dim, indexer_top_k, indexer_kv_heads: 1,
            ple_layers, ngram_size, heads_per_ngram, ple_conv_kernel,
            ple_eos_token_id, ple_image_token_id, ple_head_dim, ple_embed_dim,
            ple_offsets, ple_vocab_sizes, ple_multipliers, ple_padded_rows: padded,
            file_type,
        })
    }
}
