//! Conversions/validation from validated [`Qwen4Config`] metadata to the
//! feature-gated block kernel configurations used by hybrid state, scratch
//! and (future I01) model wiring. Kept opt-in with the `qwen4` feature.

use crate::config::Qwen4Config;
use crate::error::CoreError;
use rustllm_kernels::gdn::GdnBlockShape;
use rustllm_kernels::qwen4_hc::Qwen4HcConfig;
use rustllm_kernels::qwen4_moe::Qwen4MoeConfig;
use rustllm_kernels::qwen4_ple::PleShape;
use rustllm_kernels::qwen4_qsa::QsaBlockConfig;

/// Maximum token batch a single Qwen4 scratch/workspace allocation is sized
/// for (matches the generic engine's prefill clamp).
pub const QWEN4_MAX_PREFILL_BATCH: usize = 128;

/// Normalize the prefill batch exactly like the generic engine (`>=1`,
/// capped at 128) so planning and allocation agree.
pub fn normalize_prefill_batch(prefill_batch: usize) -> usize {
    prefill_batch.clamp(1, QWEN4_MAX_PREFILL_BATCH)
}

/// Validate the subset of `Qwen4Config` invariants required to size and
/// allocate hybrid state/workspaces. `Qwen4Config::from_shards` performs the
/// full GGUF metadata/shape validation; this also protects manually
/// constructed configs and keeps `max_seq` inside the trained context.
pub fn validate_runtime_config(cfg: &Qwen4Config, max_seq: usize) -> Result<(), CoreError> {
    if max_seq == 0 {
        return Err(CoreError::Config("qwen4: max_seq must be greater than zero".into()));
    }
    if cfg.n_ctx_train == 0 || max_seq > cfg.n_ctx_train {
        return Err(CoreError::Config(format!(
            "qwen4: max_seq {max_seq} exceeds training context {}",
            cfg.n_ctx_train
        )));
    }
    if cfg.n_layers == 0 || cfg.n_embd == 0 || cfg.n_vocab == 0 {
        return Err(CoreError::Config(
            "qwen4: layer count, embedding length and vocab must be positive".into(),
        ));
    }
    if cfg.recurrent_layers.len() != cfg.n_layers {
        return Err(CoreError::Config(format!(
            "qwen4: recurrent_layers length {} != n_layers {}",
            cfg.recurrent_layers.len(),
            cfg.n_layers
        )));
    }
    if cfg.compress_ratios.len() != cfg.n_layers {
        return Err(CoreError::Config(format!(
            "qwen4: compress_ratios length {} != n_layers {}",
            cfg.compress_ratios.len(),
            cfg.n_layers
        )));
    }
    if cfg.recurrent_layers.iter().all(|&r| r) {
        return Err(CoreError::Config(
            "qwen4: at least one full-attention layer is required".into(),
        ));
    }
    if cfg.ple_layers.is_empty() {
        return Err(CoreError::Config("qwen4: at least one PLE layer is required".into()));
    }
    for (i, &layer) in cfg.ple_layers.iter().enumerate() {
        if layer >= cfg.n_layers {
            return Err(CoreError::Config(format!(
                "qwen4: PLE layer {layer} out of range for {} layers",
                cfg.n_layers
            )));
        }
        if cfg.ple_layers[..i].contains(&layer) {
            return Err(CoreError::Config(format!("qwen4: duplicate PLE layer {layer}")));
        }
    }
    if cfg.head_count == 0
        || cfg.head_count_kv == 0
        || !cfg.head_count.is_multiple_of(cfg.head_count_kv)
        || cfg.head_dim == 0
        || cfg.q_dim != cfg.head_count * cfg.head_dim
        || cfg.kv_dim != cfg.head_count_kv * cfg.head_dim
    {
        return Err(CoreError::Config("qwen4: inconsistent attention head dimensions".into()));
    }
    if cfg.rope_dim == 0
        || !cfg.rope_dim.is_multiple_of(2)
        || cfg.rope_dim > cfg.head_dim
        || cfg.rope_dim > cfg.indexer_head_dim
    {
        return Err(CoreError::Config("qwen4: invalid rotary dimensions".into()));
    }
    if !(cfg.rope_theta.is_finite() && cfg.rope_theta > 0.0)
        || !(cfg.rms_eps.is_finite() && cfg.rms_eps >= 0.0)
    {
        return Err(CoreError::Config("qwen4: invalid rope/norm constants".into()));
    }
    if cfg.linear_key_heads == 0
        || cfg.linear_value_heads == 0
        || !cfg.linear_value_heads.is_multiple_of(cfg.linear_key_heads)
        || cfg.linear_key_head_dim == 0
        || cfg.linear_value_head_dim == 0
        || cfg.linear_conv_kernel < 2
        || cfg.key_dim != cfg.linear_key_heads * cfg.linear_key_head_dim
        || cfg.value_dim != cfg.linear_value_heads * cfg.linear_value_head_dim
        || cfg.conv_dim != 2 * cfg.key_dim + cfg.value_dim
        || cfg.ssm_inner_size != cfg.value_dim
    {
        return Err(CoreError::Config("qwen4: inconsistent Gated DeltaNet dimensions".into()));
    }
    if cfg.indexer_heads == 0
        || cfg.indexer_kv_heads != 1
        || cfg.indexer_head_dim == 0
        || cfg.indexer_top_k == 0
        || cfg.indexer_compress_ratio == 0
        || !cfg.indexer_top_k.is_multiple_of(cfg.indexer_compress_ratio as usize)
    {
        return Err(CoreError::Config("qwen4: inconsistent QSA indexer dimensions".into()));
    }
    for (layer, &recurrent) in cfg.recurrent_layers.iter().enumerate() {
        let ratio = cfg.compress_ratios[layer];
        if recurrent && ratio != 0 {
            return Err(CoreError::Config(format!(
                "qwen4: linear layer {layer} has nonzero compress ratio {ratio}"
            )));
        }
        if !recurrent && ratio != cfg.indexer_compress_ratio {
            return Err(CoreError::Config(format!(
                "qwen4: full-attention layer {layer} compress ratio {ratio} != indexer ratio {}",
                cfg.indexer_compress_ratio
            )));
        }
    }
    if cfg.hc_count == 0
        || cfg.hc_lowrank == 0
        || cfg.hc_dim != cfg.hc_count * cfg.n_embd
    {
        return Err(CoreError::Config("qwen4: inconsistent hyper-connection dimensions".into()));
    }
    if cfg.expert_count == 0
        || cfg.expert_used_count == 0
        || cfg.expert_used_count > cfg.expert_count
        || cfg.expert_ff_exp == 0
        || cfg.expert_ff_shexp == 0
    {
        return Err(CoreError::Config("qwen4: inconsistent MoE dimensions".into()));
    }
    let ngram_heads = (cfg.ngram_size as u64)
        .checked_sub(1)
        .and_then(|n| n.checked_mul(cfg.heads_per_ngram as u64))
        .ok_or_else(|| CoreError::Config("qwen4: PLE n-gram head overflow".into()))?;
    if cfg.ngram_size < 2
        || cfg.heads_per_ngram == 0
        || cfg.ple_conv_kernel < 2
        || cfg.ple_head_dim == 0
        || ngram_heads.checked_mul(cfg.ple_head_dim as u64) != Some(cfg.ple_embed_dim as u64)
        || cfg.ple_embed_dim != cfg.n_embd
    {
        return Err(CoreError::Config("qwen4: inconsistent PLE dimensions".into()));
    }
    if cfg.ple_multipliers.len() != cfg.ngram_size
        || cfg.ple_multipliers.iter().any(|&m| m <= 0)
        || cfg.ple_offsets.len() != ngram_heads as usize
        || cfg.ple_vocab_sizes.len() != ngram_heads as usize
    {
        return Err(CoreError::Config("qwen4: inconsistent PLE metadata tables".into()));
    }
    Ok(())
}

pub(crate) fn gdn_shape(cfg: &Qwen4Config) -> GdnBlockShape {
    GdnBlockShape {
        hidden_size: cfg.n_embd,
        num_k_heads: cfg.linear_key_heads,
        num_v_heads: cfg.linear_value_heads,
        key_dim: cfg.linear_key_head_dim,
        value_dim: cfg.linear_value_head_dim,
        conv_kernel: cfg.linear_conv_kernel,
    }
}

pub(crate) fn qsa_config(cfg: &Qwen4Config, max_seq: usize) -> QsaBlockConfig {
    QsaBlockConfig {
        hidden_size: cfg.n_embd,
        num_heads: cfg.head_count,
        num_kv_heads: cfg.head_count_kv,
        head_dim: cfg.head_dim,
        rotary_dim: cfg.rope_dim,
        rope_theta: cfg.rope_theta,
        rms_eps: cfg.rms_eps,
        indexer_heads: cfg.indexer_heads,
        indexer_kv_heads: cfg.indexer_kv_heads,
        indexer_head_dim: cfg.indexer_head_dim,
        group_size: cfg.indexer_compress_ratio as usize,
        token_budget: cfg.indexer_top_k,
        max_seq,
    }
}

pub(crate) fn ple_shape(cfg: &Qwen4Config) -> PleShape {
    PleShape {
        hidden_size: cfg.n_embd,
        hc_count: cfg.hc_count,
        ple_embed_dim: cfg.ple_embed_dim,
        conv_kernel: cfg.ple_conv_kernel,
        ngram_size: cfg.ngram_size,
        heads_per_ngram: cfg.heads_per_ngram,
        eos_token_id: cfg.ple_eos_token_id as u32,
        rms_eps: cfg.rms_eps,
    }
}

pub(crate) fn hc_config(cfg: &Qwen4Config) -> Qwen4HcConfig {
    Qwen4HcConfig {
        hidden_size: cfg.n_embd,
        hc_count: cfg.hc_count,
        hc_lowrank: cfg.hc_lowrank,
        rms_eps: cfg.rms_eps,
    }
}

pub(crate) fn moe_config(cfg: &Qwen4Config) -> Qwen4MoeConfig {
    Qwen4MoeConfig {
        hidden_size: cfg.n_embd,
        num_experts: cfg.expert_count,
        top_k: cfg.expert_used_count,
        moe_intermediate: cfg.expert_ff_exp,
        shared_intermediate: cfg.expert_ff_shexp,
        norm_topk_prob: true,
    }
}
