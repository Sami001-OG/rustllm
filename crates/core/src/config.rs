use crate::error::CoreError;
use crate::gguf::GgufFile;
use rustllm_kernels::quant::TensorType;
use rustllm_kernels::RopeLayout;

/// Supported transformer families (GGUF `general.architecture`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
}

impl Architecture {
    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
        }
    }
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
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, CoreError> {
        let arch_str = gguf
            .get_str("general.architecture")
            .map_err(|e| CoreError::Config(format!("missing general.architecture: {e}")))?;
        let arch = match arch_str {
            "llama" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            other => {
                return Err(CoreError::Unsupported(format!(
                    "architecture `{other}` (supported: llama, qwen2)"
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
        if n_head % n_head_kv != 0 {
            return Err(CoreError::Config(format!(
                "n_head ({n_head}) must be divisible by n_head_kv ({n_head_kv})"
            )));
        }
        if n_embd % n_head != 0 {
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

        let rope_layout = match arch {
            // GGUF Llama/SmolLM Q/K weights are permuted by the converter for
            // consecutive-pair (NORM) RoPE; Qwen2 GGUFs keep split-half (NeoX).
            Architecture::Llama => RopeLayout::Adjacent,
            Architecture::Qwen2 => RopeLayout::NeoX,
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
        let bytes_f32 = (b * (3 * emb + 2 * q + 2 * kv + 2 * ffn + 2) + 2 * max_seq * self.head_dim + max_seq + v + v) * 4;
        bytes_f32
    }
}
