//! Standalone reference-only FP32 Qwen4 QSA indexer selection primitive
//! (feature `qwen4-qsa`).
//!
//! Scope: cache-free, single-sequence prefill selection on synthetic tensors.
//! This module is not wired into the engine, model loader, CLI, or tokenizer,
//! and makes no end-to-end model or compatibility claim.
//!
//! Semantics follow the Hugging Face `transformers` `qwen4_moe` modeling
//! source at commit `312d00aad03056da5ae56c1302b5db594b92e711`
//! (`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`):
//!
//! * `Qwen4MoeTextRMSNorm.forward`: RMS norm over the last dimension with
//!   `hidden_states.to(float32)`, `rsqrt(mean(x^2) + eps)`, then multiply by
//!   `1.0 + weight` (the stored parameter is zero-based, initialized to zero).
//! * `apply_rotary_pos_emb`: partial RoPE over the first `rotary_dim`
//!   elements of each head. With `x1 = x[:R/2]`, `x2 = x[R/2:R]`,
//!   `cos`/`sin` of length `R` (the official MRoPE helper emits
//!   `[freq, freq]` via `recomposition_frequencies`):
//!   `out[:R/2] = x1*cos[:R/2] - x2*sin[:R/2]`,
//!   `out[R/2:R] = x2*cos[R/2:] + x1*sin[R/2:]`, and `out[R:] = x[R:]`.
//! * `prepare_compression_groups` / `Qwen4MoeTextQSAIndexer.forward`: every
//!   group of `compress_ratio` (4) valid tokens is pooled by the arithmetic
//!   mean of its raw index keys, RMS-normalized by `k_layernorm`, then
//!   partial-RoPE rotated with the `cos`/`sin` of the group's first slot.
//!   Incomplete and all-padding groups are formed from zero-filled slots and
//!   are excluded later by the selector. Queries are RMS-normalized by
//!   `q_layernorm` and partial-RoPE rotated with their own `cos`/`sin`.
//! * `Qwen4MoeTextIndexerSelector.forward`: the score of query `i` against
//!   compressed group `g` is
//!   `scores[i,g] = sum_h relu(dot(q[i,h], k[g])) / sqrt(index_head_dim)`.
//!   The indexer is MQA with one shared key head, so `k[g]` is shared by all
//!   `indexer_n_heads`.
//! * `select_compression_indices` / `select_topk_indices`: only complete
//!   groups visible at the query's causal position are candidates. The token
//!   budget is divided by `compress_ratio` to obtain a group budget; the
//!   highest-scoring groups are selected, expanded to their four token ranks,
//!   padded with `-1` to `token_budget`, and optionally followed by the
//!   `group_size - 1` tokens of the current incomplete tail group (outside
//!   the token budget). Token ranks are mapped through the cumulative valid
//!   token counts to physical indices.
//!
//! Reference-float32 limits:
//!
//! * All arithmetic is FP32. The official model uses bf16/fp16 activations and
//!   casts the pooled key mean and RoPE coefficients back to the input dtype;
//!   this module intentionally does not emulate that rounding.
//! * The caller supplies already-projected `q`/`k` tensors (no projection
//!   matmul), norm weights, and precomputed `cos`/`sin` (no MRoPE frequency
//!   construction for text/vision position grids).
//! * Single sequence, cache-free prefill only: no batch dimension, no
//!   incremental cache carry/tail storage, no static-cache negative prefix,
//!   and no packed-sequence mask jumps (`increment > 1` is rejected).
//! * Top-k ties use the official deterministic mode (`stable=True` descending
//!   sort, so equal scores prefer the lower group index). The default
//!   non-deterministic `torch.topk` tie order is not reproduced.
//! * No sparse attention, output gate, value cache, or full QSA layer is
//!   implemented here.

/// Qwen4-35B-A3B RMSNorm epsilon (`text_config.rms_norm_eps = 1e-6`).
use crate::qwen4_linear::Qwen4LinearWeight;
use crate::{ComputeContext, KernelBackend, QuantScratch};

pub const QWEN4_RMS_NORM_EPS: f32 = 1e-6;

/// Shape parameters for the QSA indexer selector.
///
/// `QWEN4` mirrors the published Qwen/Qwen4-35B-A3B `text_config`:
/// `indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`,
/// `indexer_compress_ratio = 4`, `indexer_budget = 2048`, and
/// `rotary_dim = int(head_dim * partial_rotary_factor) = int(256 * 0.25) = 64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaIndexerConfig {
    pub n_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub group_size: usize,
    pub token_budget: usize,
}

impl QsaIndexerConfig {
    /// Published Qwen4-35B-A3B sparse-attention indexer parameters.
    pub const QWEN4: Self = Self {
        n_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        group_size: 4,
        token_budget: 2048,
    };

    /// Total selected-index width per query, including the `group_size - 1`
    /// out-of-budget tail slots (`2048 + 3 = 2051` for `QWEN4`).
    pub fn selection_width(self) -> usize {
        self.validate();
        self.token_budget + self.group_size - 1
    }

    fn validate(self) {
        assert!(self.n_heads > 0, "n_heads must be positive");
        assert!(self.head_dim > 0, "head_dim must be positive");
        assert!(self.rotary_dim.is_multiple_of(2), "rotary_dim must be even");
        assert!(
            self.rotary_dim <= self.head_dim,
            "rotary_dim must not exceed head_dim"
        );
        assert!(self.group_size > 0, "group_size must be positive");
        assert!(self.token_budget > 0, "token_budget must be positive");
        assert!(
            self.token_budget.is_multiple_of(self.group_size),
            "token_budget must be divisible by group_size"
        );
    }
}

/// One row of `Qwen4MoeTextRMSNorm` in FP32.
///
/// `weight` is the stored zero-based parameter; the effective scale is
/// `1.0 + weight[i]`. The official module computes the variance and applies
/// `rsqrt(variance + eps)` in FP32 before scaling.
pub fn rms_norm_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "x and weight lengths must match");
    assert!(!x.is_empty(), "RMSNorm row must not be empty");
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let variance = sum_sq / x.len() as f32;
    let inv_rms = (variance + eps).sqrt().recip();
    x.iter()
        .zip(weight)
        .map(|(&v, &w)| v * inv_rms * (1.0 + w))
        .collect()
}

/// Apply the official `apply_rotary_pos_emb` partial rotation to one vector.
///
/// `x` has length `head_dim`; `cos` and `sin` have the same even length
/// `rotary_dim <= head_dim`. The first `rotary_dim` elements are rotated
/// using the two-half `rotate_half` layout; the remaining `head_dim -
/// rotary_dim` elements are copied unchanged.
pub fn apply_partial_rope(x: &[f32], cos: &[f32], sin: &[f32]) -> Vec<f32> {
    assert_eq!(cos.len(), sin.len(), "cos and sin lengths must match");
    let rotary_dim = cos.len();
    assert!(rotary_dim.is_multiple_of(2), "rotary_dim must be even");
    assert!(
        rotary_dim <= x.len(),
        "rotary_dim must not exceed vector length"
    );
    let half = rotary_dim / 2;
    let mut out = vec![0.0f32; x.len()];
    for i in 0..half {
        let x1 = x[i];
        let x2 = x[i + half];
        out[i] = x1 * cos[i] - x2 * sin[i];
        out[i + half] = x2 * cos[i + half] + x1 * sin[i + half];
    }
    out[rotary_dim..].copy_from_slice(&x[rotary_dim..]);
    out
}

/// Validate and index a single-sequence cumulative valid-token mask.
///
/// The mask must have `seq_len + 1` entries, start at zero, be nondecreasing,
/// and increase by at most one per physical token. This matches the
/// cache-free prefill mask produced by `create_compression_mask` for a single
/// sequence (including left padding) while rejecting packed-sequence jumps.
fn valid_token_map(cumulative_mask: &[usize], seq_len: usize) -> Vec<i32> {
    assert_eq!(
        cumulative_mask.len(),
        seq_len + 1,
        "cumulative_mask must have seq_len + 1 entries"
    );
    assert_eq!(
        cumulative_mask[0], 0,
        "cumulative_mask must start at zero (cache-free prefill only)"
    );
    let mut rank_to_physical = Vec::new();
    for i in 0..seq_len {
        let before = cumulative_mask[i];
        let after = cumulative_mask[i + 1];
        assert!(after >= before, "cumulative_mask must be nondecreasing");
        let increment = after - before;
        assert!(
            increment <= 1,
            "packed-sequence mask jumps are unsupported (increment {increment})"
        );
        if increment == 1 {
            assert_eq!(
                after,
                rank_to_physical.len() + 1,
                "cumulative_mask must increment by one at each valid token"
            );
            rank_to_physical.push(i as i32);
        }
    }
    rank_to_physical
}

fn validate_sequence_inputs(
    config: QsaIndexerConfig,
    seq_len: usize,
    key_len: usize,
    cos_len: usize,
    sin_len: usize,
    weight_len: usize,
) {
    config.validate();
    assert!(
        key_len == seq_len * config.head_dim,
        "keys must have shape [seq_len, head_dim]"
    );
    assert_eq!(
        cos_len,
        seq_len * config.rotary_dim,
        "cos must have shape [seq_len, rotary_dim]"
    );
    assert_eq!(
        sin_len,
        seq_len * config.rotary_dim,
        "sin must have shape [seq_len, rotary_dim]"
    );
    assert_eq!(
        weight_len, config.head_dim,
        "norm weight must have shape [head_dim]"
    );
}

/// Compress per-token index keys into zero-padded groups of `group_size`.
///
/// `keys` is `[seq_len, head_dim]` (raw projection before `k_layernorm`),
/// `cos`/`sin` are `[seq_len, rotary_dim]`, and `norm_weight` is the stored
/// `[head_dim]` zero-based `k_layernorm` parameter. Returns
/// `[ceil(seq_len / group_size), head_dim]` FP32 rows. Each group is:
/// mean of the group's valid key slots (zero-filled slots contribute zero) ->
/// `rms_norm_row(..., norm_weight, eps)` -> `apply_partial_rope` with the
/// `cos`/`sin` at slot 0 of the group. Groups containing only padding are all
/// zeros and are masked by the selector.
pub fn compress_index_keys(
    config: QsaIndexerConfig,
    keys: &[f32],
    cos: &[f32],
    sin: &[f32],
    norm_weight: &[f32],
    eps: f32,
    cumulative_mask: &[usize],
) -> Vec<f32> {
    assert!(config.head_dim > 0, "head_dim must be positive");
    let seq_len = keys.len() / config.head_dim;
    assert_eq!(
        keys.len(),
        seq_len * config.head_dim,
        "keys must be a whole number of head_dim rows"
    );
    validate_sequence_inputs(
        config,
        seq_len,
        keys.len(),
        cos.len(),
        sin.len(),
        norm_weight.len(),
    );
    let _ = valid_token_map(cumulative_mask, seq_len);

    let group_size = config.group_size;
    let head_dim = config.head_dim;
    let rotary_dim = config.rotary_dim;
    let num_groups = seq_len.div_ceil(group_size);
    let slots = num_groups * group_size;

    // prepare_compression_groups scatters valid tokens by their cumulative
    // valid-token rank into a zero-initialized window of group_size slots per
    // candidate group, then takes the first num_groups groups.
    let mut key_window = vec![0.0f32; slots * head_dim];
    let mut cos_window = vec![0.0f32; slots * rotary_dim];
    let mut sin_window = vec![0.0f32; slots * rotary_dim];
    for i in 0..seq_len {
        if cumulative_mask[i + 1] == cumulative_mask[i] {
            continue;
        }
        let rank = cumulative_mask[i + 1] - 1;
        assert!(rank < slots, "valid token rank exceeds group window");
        key_window[rank * head_dim..(rank + 1) * head_dim]
            .copy_from_slice(&keys[i * head_dim..(i + 1) * head_dim]);
        if rotary_dim > 0 {
            cos_window[rank * rotary_dim..(rank + 1) * rotary_dim]
                .copy_from_slice(&cos[i * rotary_dim..(i + 1) * rotary_dim]);
            sin_window[rank * rotary_dim..(rank + 1) * rotary_dim]
                .copy_from_slice(&sin[i * rotary_dim..(i + 1) * rotary_dim]);
        }
    }

    let mut out = vec![0.0f32; num_groups * head_dim];
    let mut mean = vec![0.0f32; head_dim];
    for g in 0..num_groups {
        let group_base = g * group_size;
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for slot in 0..group_size {
                acc += key_window[(group_base + slot) * head_dim + d];
            }
            mean[d] = acc / group_size as f32;
        }
        let normalized = rms_norm_row(&mean, norm_weight, eps);
        let first_slot = group_base;
        let group_cos = &cos_window[first_slot * rotary_dim..(first_slot + 1) * rotary_dim];
        let group_sin = &sin_window[first_slot * rotary_dim..(first_slot + 1) * rotary_dim];
        let rotated = apply_partial_rope(&normalized, group_cos, group_sin);
        out[g * head_dim..(g + 1) * head_dim].copy_from_slice(&rotated);
    }
    out
}

/// Port of `select_compression_indices` for one cache-free prefill sequence.
///
/// `scores` is `[seq_len, ceil(seq_len / group_size)]`, with one row per
/// physical query token and one column per compressed candidate group. The
/// cumulative mask has `seq_len + 1` entries starting at zero with increments
/// of 0 (padding) or 1 (valid token). `-inf` marks an unavailable candidate;
/// `NaN` scores are rejected.
///
/// Returns `[seq_len, token_budget + group_size - 1]` row-major indices:
/// the first `token_budget` entries hold selected complete groups expanded in
/// descending-score order (padded with `-1`), followed by the
/// `group_size - 1` out-of-budget tail slots. Unavailable slots are `-1`.
pub fn select_compression_indices(
    config: QsaIndexerConfig,
    scores: &[f32],
    cumulative_mask: &[usize],
) -> Vec<i32> {
    config.validate();
    let seq_len = cumulative_mask.len().saturating_sub(1);
    let group_size = config.group_size;
    let num_groups = seq_len.div_ceil(group_size);
    assert_eq!(
        scores.len(),
        seq_len * num_groups,
        "scores must have shape [seq_len, ceil(seq_len / group_size)]"
    );
    for &score in scores {
        assert!(!score.is_nan(), "scores must not contain NaN");
    }
    let rank_to_physical = valid_token_map(cumulative_mask, seq_len);
    let width = config.selection_width();
    let mut out = vec![-1i32; seq_len * width];
    let group_budget = config.token_budget / group_size;
    let k = group_budget.min(num_groups);

    for q in 0..seq_len {
        let valid_increment = cumulative_mask[q + 1] > cumulative_mask[q];
        let query_count = if valid_increment {
            cumulative_mask[q + 1]
        } else {
            0
        };
        let complete_groups = query_count / group_size;
        let row_score = &scores[q * num_groups..(q + 1) * num_groups];

        // Deterministic select_topk_indices: masked invalid groups become
        // -inf; stable descending sort breaks ties toward the lower index.
        let mut ranked: Vec<(f32, usize)> = (0..num_groups)
            .map(|g| {
                let score = if g < complete_groups {
                    row_score[g]
                } else {
                    f32::NEG_INFINITY
                };
                (score, g)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let row_out = &mut out[q * width..(q + 1) * width];
        for (j, &(score, group)) in ranked.iter().take(k).enumerate() {
            if score == f32::NEG_INFINITY {
                // masked_fill(top_scores == -inf, -1), expanded as -1 tokens
                continue;
            }
            for offset in 0..group_size {
                let slot = j * group_size + offset;
                if slot < config.token_budget {
                    let rank = group * group_size + offset;
                    row_out[slot] = rank_to_physical[rank];
                }
            }
        }

        // tail = complete_groups * group_size + offsets[:-1], masked by
        // query_count, then mapped from valid-token ranks to physical indices.
        let tail_base = complete_groups * group_size;
        for offset in 0..group_size - 1 {
            let rank = tail_base + offset;
            if rank < query_count {
                row_out[config.token_budget + offset] = rank_to_physical[rank];
            }
        }
    }
    out
}

/// Full reference QSA indexer selection for one cache-free prefill sequence.
///
/// Inputs are already projected and shaped as:
/// * `queries`: `[seq_len, n_heads, head_dim]` raw indexer Q projection;
/// * `keys`: `[seq_len, head_dim]` raw shared indexer K projection (MQA, one
///   key head);
/// * `cos`, `sin`: `[seq_len, rotary_dim]` precomputed RoPE coefficients for
///   each physical token;
/// * `query_norm_weight`, `key_norm_weight`: `[head_dim]` stored zero-based
///   `Qwen4MoeTextRMSNorm` parameters (effective scale `1 + weight`);
/// * `cumulative_mask`: `[seq_len + 1]` cumulative valid-token counts for
///   prefix prefill (starts at zero, increments 0 or 1).
///
/// Returns `[seq_len, selection_width()]` row-major FP32-selected physical KV
/// indices, matching `Qwen4MoeTextIndexerSelector.forward` with the official
/// default `include_tail=True` and deterministic top-k tie breaking.
pub fn qsa_indexer_select(
    config: QsaIndexerConfig,
    queries: &[f32],
    keys: &[f32],
    cos: &[f32],
    sin: &[f32],
    query_norm_weight: &[f32],
    key_norm_weight: &[f32],
    eps: f32,
    cumulative_mask: &[usize],
) -> Vec<i32> {
    config.validate();
    assert!(config.head_dim > 0, "head_dim must be positive");
    let seq_len = keys.len() / config.head_dim;
    assert_eq!(
        keys.len(),
        seq_len * config.head_dim,
        "keys must be a whole number of head_dim rows"
    );
    validate_sequence_inputs(
        config,
        seq_len,
        keys.len(),
        cos.len(),
        sin.len(),
        query_norm_weight.len(),
    );
    assert_eq!(
        key_norm_weight.len(),
        config.head_dim,
        "key norm weight must have shape [head_dim]"
    );
    assert_eq!(
        queries.len(),
        seq_len * config.n_heads * config.head_dim,
        "queries must have shape [seq_len, n_heads, head_dim]"
    );
    let _ = valid_token_map(cumulative_mask, seq_len);

    let head_dim = config.head_dim;
    let rotary_dim = config.rotary_dim;

    // q_layernorm -> apply_rotary_pos_emb on each query head.
    let mut q_rope = vec![0.0f32; seq_len * config.n_heads * head_dim];
    for i in 0..seq_len {
        let token_cos = &cos[i * rotary_dim..(i + 1) * rotary_dim];
        let token_sin = &sin[i * rotary_dim..(i + 1) * rotary_dim];
        for h in 0..config.n_heads {
            let base = (i * config.n_heads + h) * head_dim;
            let normalized = rms_norm_row(&queries[base..base + head_dim], query_norm_weight, eps);
            let rotated = apply_partial_rope(&normalized, token_cos, token_sin);
            q_rope[base..base + head_dim].copy_from_slice(&rotated);
        }
    }

    // put keys: mean -> k_layernorm -> grouped partial RoPE.
    let compressed_keys = compress_index_keys(
        config,
        keys,
        cos,
        sin,
        key_norm_weight,
        eps,
        cumulative_mask,
    );
    let num_groups = seq_len.div_ceil(config.group_size);

    // scores[q, g] = sum_h relu(dot(q[q,h], k[g])) / sqrt(head_dim)
    let inv_sqrt_head_dim = (head_dim as f32).sqrt().recip();
    let mut scores = vec![0.0f32; seq_len * num_groups];
    for q in 0..seq_len {
        for g in 0..num_groups {
            let key_row = &compressed_keys[g * head_dim..(g + 1) * head_dim];
            let mut sum_relu = 0.0f32;
            for h in 0..config.n_heads {
                let q_row = &q_rope
                    [(q * config.n_heads + h) * head_dim..(q * config.n_heads + h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_row[d] * key_row[d];
                }
                sum_relu += dot.max(0.0);
            }
            scores[q * num_groups + g] = sum_relu * inv_sqrt_head_dim;
        }
    }

    select_compression_indices(config, &scores, cumulative_mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= atol,
                "{label}[{i}]: got {g}, want {w} (atol {atol})"
            );
        }
    }

    #[test]
    fn rms_norm_matches_zero_based_weight_semantics() {
        let x = [3.0f32, -4.0, 0.0, 5.0];
        let weight = [0.0f32, 0.5, -0.25, 1.0];
        let got = rms_norm_row(&x, &weight, QWEN4_RMS_NORM_EPS);
        let mean_sq = (9.0 + 16.0 + 0.0 + 25.0) / 4.0;
        let inv = 1.0 / (mean_sq + QWEN4_RMS_NORM_EPS).sqrt();
        let want = [
            3.0 * inv * 1.0,
            -4.0 * inv * 1.5,
            0.0 * inv * 0.75,
            5.0 * inv * 2.0,
        ];
        assert_close("rms norm", &got, &want, 1e-6);

        // Stored weight -1 cancels the zero-based effective scale.
        let canceled = rms_norm_row(&[2.0, 2.0], &[-1.0, -1.0], 1e-6);
        assert_close("canceled weight", &canceled, &[0.0, 0.0], 1e-7);
    }

    #[test]
    fn partial_rope_rotates_only_first_rotary_dim_with_half_layout() {
        let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        // Deliberately non-duplicated halves so the two-half layout is tested.
        let cos = [0.6f32, 0.8, 0.2, 0.9];
        let sin = [0.8f32, 0.6, 0.9, 0.2];
        let got = apply_partial_rope(&x, &cos, &sin);
        let want = [-1.8f32, -0.8, 1.5, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert_close("partial rope", &got, &want, 1e-6);

        // Official MRoPE recomposition emits duplicated halves, preserving
        // the width of a rotated pair (rotation matrix property).
        let theta = 0.7f32;
        let (s, c) = theta.sin_cos();
        let dup_cos = [c, c];
        let dup_sin = [s, s];
        let rotated = apply_partial_rope(&[1.0, 0.0, 9.0], &dup_cos, &dup_sin);
        assert_close("duplicated rope", &rotated, &[c, s, 9.0], 1e-6);
    }

    #[test]
    fn compress_keys_pools_valid_tokens_then_norms_then_group_start_rope() {
        let config = QsaIndexerConfig {
            n_heads: 2,
            head_dim: 4,
            rotary_dim: 2,
            group_size: 4,
            token_budget: 8,
        };
        // Two leading padding tokens, then eight valid tokens (seq_len = 10).
        let seq_len = 10;
        let mask = [0usize, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8];
        let mut keys = vec![0.0f32; seq_len * config.head_dim];
        let mut cos = vec![0.0f32; seq_len * config.rotary_dim];
        let mut sin = vec![0.0f32; seq_len * config.rotary_dim];
        let mut rank = 0usize;
        for i in 0..seq_len {
            if mask[i + 1] > mask[i] {
                // Key token values distinguish each valid rank.
                keys[i * 4..(i + 1) * 4].copy_from_slice(&[
                    rank as f32 + 1.0,
                    rank as f32 + 2.0,
                    -(rank as f32) - 1.5,
                    0.5 * rank as f32 - 0.25,
                ]);
                let angle = 0.1 + 0.07 * rank as f32;
                let (s, c) = angle.sin_cos();
                cos[i * 2] = c;
                cos[i * 2 + 1] = c;
                sin[i * 2] = s;
                sin[i * 2 + 1] = s;
                rank += 1;
            } else {
                // Nonzero padding keys/cos/sin must be ignored by the pool.
                keys[i * 4..(i + 1) * 4].fill(99.0);
                cos[i * 2..(i + 1) * 2].fill(7.0);
                sin[i * 2..(i + 1) * 2].fill(7.0);
            }
        }
        let weight = [0.0f32, 0.25, -0.5, 1.0];
        let got = compress_index_keys(
            config,
            &keys,
            &cos,
            &sin,
            &weight,
            QWEN4_RMS_NORM_EPS,
            &mask,
        );
        // num_groups = ceil(10 / 4) = 3: groups 0 and 1 are complete, group 2
        // is all-padding zeros (one candidate slot beyond valid_count).
        assert_eq!(got.len(), 3 * config.head_dim);
        assert_close("all-padding group", &got[8..12], &[0.0; 4], 0.0);

        let token_key = |r: usize| -> [f32; 4] {
            [
                r as f32 + 1.0,
                r as f32 + 2.0,
                -(r as f32) - 1.5,
                0.5 * r as f32 - 0.25,
            ]
        };
        for g in 0..2 {
            let mut mean = [0.0f32; 4];
            for slot in 0..4 {
                let key = token_key(g * 4 + slot);
                for d in 0..4 {
                    mean[d] += key[d];
                }
            }
            for d in 0..4 {
                mean[d] /= 4.0;
            }
            // k_layernorm effective scale is 1 + weight.
            let mut normed = [0.0f32; 4];
            let mean_sq: f32 = mean.iter().map(|v| v * v).sum::<f32>() / 4.0;
            let inv = 1.0 / (mean_sq + QWEN4_RMS_NORM_EPS).sqrt();
            for d in 0..4 {
                normed[d] = mean[d] * inv * (1.0 + weight[d]);
            }
            // Group RoPE uses slot 0 (valid rank 4*g), not later tokens.
            // rotary_dim = 2, so only dims 0 and 1 rotate (half = 1);
            // dims 2 and 3 pass through unchanged.
            let first_rank = g * 4;
            let angle = 0.1 + 0.07 * first_rank as f32;
            let (s, c) = angle.sin_cos();
            let want = [
                normed[0] * c - normed[1] * s,
                normed[1] * c + normed[0] * s,
                normed[2],
                normed[3],
            ];
            assert_close(
                &format!("compressed group {g}"),
                &got[g * 4..(g + 1) * 4],
                &want,
                1e-5,
            );
        }
    }

    #[test]
    fn selection_honors_budget_visibility_tail_and_padding_mapping() {
        let config = QsaIndexerConfig {
            n_heads: 1,
            head_dim: 4,
            rotary_dim: 2,
            group_size: 4,
            token_budget: 8, // two selected groups of four tokens
        };
        let seq_len = 13usize; // 13 physical tokens, 11 valid after two pads
        let mut mask = vec![0usize];
        let mut valid_rank = 0usize;
        for i in 0..seq_len {
            if i < 2 {
                mask.push(0);
            } else {
                valid_rank += 1;
                mask.push(valid_rank);
            }
        }
        // seq_len = 13 physical tokens, 11 valid tokens -> num_groups = 4,
        // complete_groups over time reaches floor(11/4) = 2.
        let num_groups = seq_len.div_ceil(4);
        let mut scores = vec![0.0f32; seq_len * num_groups];
        for q in 0..seq_len {
            for g in 0..num_groups {
                // Group score increases with group index so visibility and
                // top-k truncation matter, but ties are tested separately.
                scores[q * num_groups + g] = (g + 1) as f32 + 0.01 * q as f32;
            }
        }
        let selected = select_compression_indices(config, &scores, &mask);
        let width = config.selection_width(); // 8 + 3 = 11
        assert_eq!(selected.len(), seq_len * width);

        // Padding queries select nothing.
        for q in 0..2 {
            assert!(selected[q * width..(q + 1) * width]
                .iter()
                .all(|&x| x == -1));
        }

        // Physical index 5 is the 4th valid token (rank 3, query_count 4):
        // only group 0 is complete/visible. The second selection is -1, and
        // the tail slots are all -1 because the incomplete group is empty.
        let row = &selected[5 * width..6 * width];
        assert_eq!(row, &[2, 3, 4, 5, -1, -1, -1, -1, -1, -1, -1]);

        // Physical index 7 has query_count 6: one complete group and two tail
        // tokens from the incomplete group (valid ranks 4 and 5 -> physical
        // tokens 6 and 7).
        let row = &selected[7 * width..8 * width];
        assert_eq!(row, &[2, 3, 4, 5, -1, -1, -1, -1, 6, 7, -1]);

        // Last physical token has query_count 11: complete groups 0 and 1.
        // Budget 8 selects both (higher scores, group 1 then group 0), all
        // four tokens of each, and the three available tail tokens from
        // valid ranks 8, 9, 10 (physical tokens 10, 11, 12).
        let row = &selected[12 * width..13 * width];
        assert_eq!(row, &[6, 7, 8, 9, 2, 3, 4, 5, 10, 11, 12]);
    }

    #[test]
    fn selection_truncates_to_group_budget_and_breaks_ties_by_lower_index() {
        let config = QsaIndexerConfig {
            n_heads: 1,
            head_dim: 4,
            rotary_dim: 2,
            group_size: 4,
            token_budget: 4, // one selected group of four tokens
        };
        let seq_len = 13; // three complete groups (12 tokens) + 1 tail token
        let mask: Vec<usize> = (0..=seq_len).collect();
        let num_groups = seq_len.div_ceil(4);
        let mut scores = vec![0.0f32; seq_len * num_groups];
        for q in 0..seq_len {
            for g in 0..num_groups {
                // Complete groups 0,1,2 tie at 1.0; group 3 is incomplete.
                scores[q * num_groups + g] = if g < 3 { 1.0 } else { 1e9 };
            }
        }
        let selected = select_compression_indices(config, &scores, &mask);
        let width = config.selection_width(); // 4 + 3 = 7
        let row = &selected[12 * width..13 * width];
        // Deterministic stable sort picks group 0 among the tie, ignores the
        // higher-scored incomplete group 3, and appends tail rank 12.
        assert_eq!(row, &[0, 1, 2, 3, 12, -1, -1]);

        // Before any complete group exists, all budget slots are -1 and the
        // tail still returns the currently available incomplete-group tokens.
        let row3 = &selected[2 * width..3 * width]; // query_count = 3
        assert_eq!(row3, &[-1, -1, -1, -1, 0, 1, 2]);
    }

    #[test]
    fn integrated_indexer_select_matches_staged_reference() {
        let config = QsaIndexerConfig {
            n_heads: 2,
            head_dim: 4,
            rotary_dim: 2,
            group_size: 4,
            token_budget: 8,
        };
        // One leading pad, then six valid tokens (seq_len = 7).
        let seq_len = 7;
        let mask = [0usize, 0, 1, 2, 3, 4, 5, 6];
        let mut queries = vec![0.0f32; seq_len * config.n_heads * config.head_dim];
        let mut keys = vec![0.0f32; seq_len * config.head_dim];
        let mut cos = vec![0.0f32; seq_len * config.rotary_dim];
        let mut sin = vec![0.0f32; seq_len * config.rotary_dim];
        let mut state = 0x1234_5678u32;
        let mut next = || -> f32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 16_777_216.0) - 0.5
        };
        for v in &mut queries {
            *v = next();
        }
        for v in &mut keys {
            *v = next();
        }
        for i in 0..seq_len {
            let angle = 0.2 + 0.15 * i as f32;
            let (s, c) = angle.sin_cos();
            cos[i * 2] = c;
            cos[i * 2 + 1] = c;
            sin[i * 2] = s;
            sin[i * 2 + 1] = s;
        }
        // Padding token values should be ignored by compression and by the
        // padding query row's all -1 selection.
        keys[0..4].fill(42.0);
        let q_weight = [0.0f32, 0.125, -0.375, 0.25];
        let k_weight = [-0.25f32, 0.5, 0.0, 0.75];

        let got = qsa_indexer_select(
            config,
            &queries,
            &keys,
            &cos,
            &sin,
            &q_weight,
            &k_weight,
            QWEN4_RMS_NORM_EPS,
            &mask,
        );

        // Independent staged assembly using the tested primitives.
        let mut q_rope = vec![0.0f32; queries.len()];
        for i in 0..seq_len {
            let tc = &cos[i * 2..(i + 1) * 2];
            let ts = &sin[i * 2..(i + 1) * 2];
            for h in 0..config.n_heads {
                let base = (i * config.n_heads + h) * 4;
                let normed = rms_norm_row(&queries[base..base + 4], &q_weight, 1e-6);
                q_rope[base..base + 4].copy_from_slice(&apply_partial_rope(&normed, tc, ts));
            }
        }
        let groups = compress_index_keys(config, &keys, &cos, &sin, &k_weight, 1e-6, &mask);
        let num_groups = seq_len.div_ceil(4);
        let mut scores = vec![0.0f32; seq_len * num_groups];
        for q in 0..seq_len {
            for g in 0..num_groups {
                let mut total = 0.0f32;
                for h in 0..config.n_heads {
                    let base = (q * config.n_heads + h) * 4;
                    let mut dot = 0.0f32;
                    for d in 0..4 {
                        dot += q_rope[base + d] * groups[g * 4 + d];
                    }
                    total += dot.max(0.0);
                }
                scores[q * num_groups + g] = total / 2.0; // sqrt(head_dim)
            }
        }
        let want = select_compression_indices(config, &scores, &mask);
        assert_eq!(got, want);
        let width = config.selection_width();
        assert_eq!(got.len(), seq_len * width);
        assert!(got[..width].iter().all(|&x| x == -1));
        // Golden rows computed from a line-by-line NumPy translation of the
        // official prepare_compression_groups + QSAIndexerSelector + deterministic
        // select_compression_indices (single batch, no cache, fp32).
        assert_eq!(
            &got[4 * width..5 * width],
            &[1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1]
        );
        assert_eq!(
            &got[6 * width..7 * width],
            &[1, 2, 3, 4, -1, -1, -1, -1, 5, 6, -1]
        );
    }

    #[test]
    fn qwen4_config_official_dimensions_width_and_smoke() {
        let config = QsaIndexerConfig::QWEN4;
        assert_eq!(config.selection_width(), 2051);
        let seq_len = 13usize; // three complete groups + one tail token
        let mask: Vec<usize> = (0..=seq_len).collect();
        let num_groups = seq_len.div_ceil(4);
        let mut scores = vec![0.0f32; seq_len * num_groups];
        for q in 0..seq_len {
            for g in 0..num_groups {
                let base = match g {
                    0 => 0.5,
                    1 => 1.0,
                    _ => 0.1,
                };
                scores[q * num_groups + g] = base + 0.001 * q as f32 + 0.0001 * g as f32;
            }
        }
        let selected = select_compression_indices(config, &scores, &mask);
        let width = config.selection_width();
        assert_eq!(selected.len(), seq_len * width);
        let row = &selected[12 * width..13 * width];
        // Group 1 beats group 0 despite lower index; group 2 is the third
        // complete group. The fourth candidate group is incomplete (masked
        // to -1), and the remaining budget slots are -1 padding.
        assert_eq!(&row[0..4], &[4, 5, 6, 7]);
        assert_eq!(&row[4..8], &[0, 1, 2, 3]);
        assert_eq!(&row[8..12], &[8, 9, 10, 11]);
        assert!(row[12..2048].iter().all(|&x| x == -1));
        // Tail: valid rank 12 is the 13th physical token, then -1, -1.
        assert_eq!(&row[2048..2051], &[12, -1, -1]);

        // Full official-indexer smoke at D=128, H=4, rotary_dim=64.
        let h = config.n_heads;
        let d = config.head_dim;
        let r = config.rotary_dim;
        let small_seq = 8usize;
        let small_mask: Vec<usize> = (0..=small_seq).collect();
        let mut queries = vec![0.0f32; small_seq * h * d];
        let mut keys = vec![0.0f32; small_seq * d];
        let mut state = 0x9e37_79b9u32;
        let mut next = || -> f32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 16_777_216.0) - 0.5
        };
        for v in &mut queries {
            *v = next();
        }
        for v in &mut keys {
            *v = next();
        }
        let mut cos = vec![0.0f32; small_seq * r];
        let mut sin = vec![0.0f32; small_seq * r];
        for i in 0..small_seq {
            let (s, c) = (0.05 * i as f32).sin_cos();
            for j in 0..r {
                // Official recomposition_frequencies duplicates each half.
                let pair = j % (r / 2);
                let (ss, cc) = ((pair as f32 + 1.0) * 0.03).sin_cos();
                cos[i * r + j] = c * cc;
                sin[i * r + j] = s * ss;
            }
        }
        let q_weight = vec![0.0f32; d];
        let k_weight = vec![0.0f32; d];
        let selected = qsa_indexer_select(
            config,
            &queries,
            &keys,
            &cos,
            &sin,
            &q_weight,
            &k_weight,
            QWEN4_RMS_NORM_EPS,
            &small_mask,
        );
        assert_eq!(selected.len(), small_seq * width);
        // First two complete groups exist only from the 8th token onward.
        let row7 = &selected[7 * width..8 * width];
        assert!(row7[..8].iter().any(|&x| x >= 0));
        assert!(row7[8..].iter().all(|&x| x == -1));
    }

    #[test]
    #[should_panic(expected = "packed-sequence mask jumps are unsupported")]
    fn packed_sequence_mask_jump_is_rejected() {
        let config = QsaIndexerConfig {
            n_heads: 1,
            head_dim: 4,
            rotary_dim: 2,
            group_size: 4,
            token_budget: 8,
        };
        // Jumps from 2 to 6: packed sequence boundary, unsupported here.
        let mask = [0usize, 1, 2, 6, 7, 8];
        let scores = vec![0.0f32; 5 * 2];
        let _ = select_compression_indices(config, &scores, &mask);
    }
}

// ===========================================================================
// Complete single-layer QSA block with cached indexer/group and KV state (Q07)
// ===========================================================================

/// Complete sparse-attention block configuration (single sequence, text-only
/// MRoPE positions, no padding). Qwen4-35B-A3B full-attention dimensions:
/// hidden 2048, 16 query heads, 2 KV heads, head_dim 256, rotary_dim 64,
/// indexer 4 heads / 1 shared key head / dim 128, compression 4, budget 2048.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaBlockConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub indexer_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub group_size: usize,
    pub token_budget: usize,
    pub max_seq: usize,
}

impl QsaBlockConfig {
    pub fn validate(self) {
        assert!(self.hidden_size > 0, "hidden_size must be positive");
        assert!(self.num_heads > 0, "num_heads must be positive");
        assert!(self.num_kv_heads > 0, "num_kv_heads must be positive");
        assert!(
            self.num_heads.is_multiple_of(self.num_kv_heads),
            "num_heads must be divisible by num_kv_heads"
        );
        assert!(self.head_dim > 0, "head_dim must be positive");
        assert!(
            self.rotary_dim.is_multiple_of(2),
            "rotary_dim must be even"
        );
        assert!(self.rotary_dim > 0, "rotary_dim must be positive");
        assert!(
            self.rotary_dim <= self.head_dim && self.rotary_dim <= self.indexer_head_dim,
            "rotary_dim must fit in both attention and indexer head dimensions"
        );
        assert!(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "rope_theta must be finite and positive"
        );
        assert!(
            self.rms_eps.is_finite() && self.rms_eps >= 0.0,
            "rms_eps must be finite and non-negative"
        );
        assert!(self.indexer_heads > 0, "indexer_heads must be positive");
        assert_eq!(
            self.indexer_kv_heads, 1,
            "Qwen4 QSA indexer uses exactly one shared key head"
        );
        assert!(self.indexer_head_dim > 0, "indexer_head_dim must be positive");
        assert!(self.group_size > 0, "group_size must be positive");
        assert!(self.token_budget >= self.group_size, "token_budget must be >= group_size");
        assert!(
            self.token_budget.is_multiple_of(self.group_size),
            "token_budget must be divisible by group_size"
        );
        assert!(self.max_seq > 0, "max_seq must be positive");
    }

    /// Number of selected-index slots per query (budget + group_size - 1 tail).
    pub fn selection_width(self) -> usize {
        self.validate();
        self.token_budget + self.group_size - 1
    }

    pub fn group_budget(self) -> usize {
        self.token_budget / self.group_size
    }

    pub fn max_groups(self) -> usize {
        self.max_seq.div_ceil(self.group_size)
    }

    pub fn kv_cache_bytes(self) -> usize {
        self.max_seq * self.num_kv_heads * self.head_dim * 2 * core::mem::size_of::<f32>()
    }

    pub fn indexer_state_bytes(self) -> usize {
        let groups = self.max_groups() * self.indexer_head_dim;
        let tail = self.group_size * (self.indexer_head_dim + 2 * self.rotary_dim);
        (groups + tail) * core::mem::size_of::<f32>()
    }
}

/// Borrowed FP32 block weights in the Q03 fixture / HF linear convention
/// (output-major matrices `[out_features, in_features]`; norm weights are
/// stored zero-based and applied as `1 + weight`).
#[derive(Clone, Copy)]
pub struct QsaBlockWeights<'a> {
    pub q_proj: Qwen4LinearWeight<'a>,
    pub k_proj: Qwen4LinearWeight<'a>,
    pub v_proj: Qwen4LinearWeight<'a>,
    pub o_proj: Qwen4LinearWeight<'a>,
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub indexer_q_proj: Qwen4LinearWeight<'a>,
    pub indexer_k_proj: Qwen4LinearWeight<'a>,
    pub indexer_q_norm: &'a [f32],
    pub indexer_k_norm: &'a [f32],
}

/// Persistent single-sequence state:
/// * full-history RoPE'd keys and values for every token (budgeted for the
///   actual retained history, not only selected positions);
/// * compressed indexer keys for completed groups;
/// * raw indexer key + RoPE coefficients for the partial tail group.
pub struct QsaBlockState {
    config: QsaBlockConfig,
    /// `[max_seq, num_kv_heads, head_dim]`
    kv_keys: Vec<f32>,
    kv_values: Vec<f32>,
    /// `[max_groups, indexer_head_dim]` completed group summaries.
    group_keys: Vec<f32>,
    /// `[group_size, indexer_head_dim]` raw tail keys.
    tail_keys: Vec<f32>,
    /// `[group_size, rotary_dim]` per-slot RoPE coefficients for tail tokens.
    tail_cos: Vec<f32>,
    tail_sin: Vec<f32>,
    len: usize,
    num_groups: usize,
    tail_len: usize,
}

impl QsaBlockState {
    pub fn new(config: QsaBlockConfig) -> Self {
        config.validate();
        let max_seq = config.max_seq;
        let kv_len = max_seq * config.num_kv_heads * config.head_dim;
        let groups = config.max_groups();
        let g = config.group_size;
        Self {
            config,
            kv_keys: vec![0.0; kv_len],
            kv_values: vec![0.0; kv_len],
            group_keys: vec![0.0; groups * config.indexer_head_dim],
            tail_keys: vec![0.0; g * config.indexer_head_dim],
            tail_cos: vec![0.0; g * config.rotary_dim],
            tail_sin: vec![0.0; g * config.rotary_dim],
            len: 0,
            num_groups: 0,
            tail_len: 0,
        }
    }

    pub fn config(&self) -> QsaBlockConfig {
        self.config
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn num_complete_groups(&self) -> usize {
        self.num_groups
    }

    #[inline]
    pub fn tail_len(&self) -> usize {
        self.tail_len
    }

    /// Reset sequence position, KV history, indexer groups and tail. Buffers
    /// stay allocated; no allocation occurs.
    pub fn reset(&mut self) {
        self.kv_keys.fill(0.0);
        self.kv_values.fill(0.0);
        self.group_keys.fill(0.0);
        self.tail_keys.fill(0.0);
        self.tail_cos.fill(0.0);
        self.tail_sin.fill(0.0);
        self.len = 0;
        self.num_groups = 0;
        self.tail_len = 0;
    }

    /// Total persistent state bytes: retained KV history + indexer group/tail.
    pub fn state_bytes(&self) -> usize {
        (self.kv_keys.len()
            + self.kv_values.len()
            + self.group_keys.len()
            + self.tail_keys.len()
            + self.tail_cos.len()
            + self.tail_sin.len())
            * core::mem::size_of::<f32>()
    }

    /// Exact heap payload bytes allocated by `QsaBlockState::new(config)`.
    pub fn allocation_bytes(config: QsaBlockConfig) -> usize {
        config.validate();
        config.kv_cache_bytes() + config.indexer_state_bytes()
    }

    pub fn kv_keys(&self) -> &[f32] {
        &self.kv_keys
    }

    pub fn kv_values(&self) -> &[f32] {
        &self.kv_values
    }

    pub fn group_keys(&self) -> &[f32] {
        &self.group_keys
    }

    pub fn tail_keys(&self) -> &[f32] {
        &self.tail_keys
    }

    pub fn tail_cos(&self) -> &[f32] {
        &self.tail_cos
    }

    pub fn tail_sin(&self) -> &[f32] {
        &self.tail_sin
    }
}

/// Preallocated trial scratch for one QSA block. Attention work is proportional
/// to the selected budget (`width = token_budget + group_size - 1`), not to a
/// context-squared matrix: there is no `[T, T]` or `[heads, T, T]` buffer.
pub struct QsaBlockWorkspace {
    config: QsaBlockConfig,
    max_tokens: usize,
    inv_freq: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    k_out: Vec<f32>,
    v_out: Vec<f32>,
    q_proj_out: Vec<f32>,
    idx_q_out: Vec<f32>,
    idx_k_out: Vec<f32>,
    last_query_rope: Vec<f32>,
    last_key_rope: Vec<f32>,
    last_value: Vec<f32>,
    last_gate: Vec<f32>,
    last_indexer_q: Vec<f32>,
    mean: Vec<f32>,
    scores: Vec<f32>,
    group_order: Vec<usize>,
    used_groups: Vec<bool>,
    selected_indices: Vec<i32>,
    attention_weights: Vec<f32>,
    attention_output: Vec<f32>,
    gated_output: Vec<f32>,
    ctx: ComputeContext,
    quant: QuantScratch,
}

impl QsaBlockWorkspace {
    pub fn new(config: QsaBlockConfig, max_tokens: usize) -> Self {
        config.validate();
        let t = max_tokens.max(1);
        let width = config.selection_width();
        let half = config.rotary_dim / 2;
        let inv_freq = (0..half)
            .map(|i| {
                let exp = (2 * i) as f32 / config.rotary_dim as f32;
                (config.rope_theta.powf(exp)).recip()
            })
            .collect();
        let q_out = 2 * config.num_heads * config.head_dim;
        let kv_out = config.num_kv_heads * config.head_dim;
        let ctx = ComputeContext::new(KernelBackend::Auto, 1)
            .expect("single-threaded QSA compute context");
        let quant = QuantScratch::new(
            config
                .hidden_size
                .max(config.num_heads * config.head_dim),
            t,
        );
        let idx_q_out = config.indexer_heads * config.indexer_head_dim;
        let idx_k_out = config.indexer_kv_heads * config.indexer_head_dim;
        Self {
            config,
            max_tokens,
            inv_freq,
            cos: vec![0.0; config.rotary_dim],
            sin: vec![0.0; config.rotary_dim],
            k_out: vec![0.0; t * kv_out],
            v_out: vec![0.0; t * kv_out],
            q_proj_out: vec![0.0; t * q_out],
            idx_q_out: vec![0.0; t * idx_q_out],
            idx_k_out: vec![0.0; t * idx_k_out],
            last_query_rope: vec![0.0; config.num_heads * config.head_dim],
            last_key_rope: vec![0.0; kv_out],
            last_value: vec![0.0; kv_out],
            last_gate: vec![0.0; config.num_heads * config.head_dim],
            last_indexer_q: vec![0.0; config.indexer_heads * config.indexer_head_dim],
            mean: vec![0.0; config.indexer_head_dim],
            scores: vec![0.0; config.max_groups()],
            group_order: vec![0; config.group_budget()],
            used_groups: vec![false; config.max_groups()],
            selected_indices: vec![-1; t * width],
            attention_weights: vec![0.0; config.num_heads * width],
            attention_output: vec![0.0; config.num_heads * config.head_dim],
            gated_output: vec![0.0; t * config.num_heads * config.head_dim],
            ctx,
            quant,
        }
    }

    pub fn config(&self) -> QsaBlockConfig {
        self.config
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Exact heap payload bytes allocated by `QsaBlockWorkspace::new(config, max_tokens)`.
    pub fn allocation_bytes(config: QsaBlockConfig, max_tokens: usize) -> usize {
        config.validate();
        let t = max_tokens.max(1);
        let width = config.selection_width();
        let half = config.rotary_dim / 2;
        // The projections and gated output rows are batch-sized; per-token
        // stage/attention scratch stays single-row and is overwritten each
        // token so the last-token stages have their existing semantics.
        let q_out = 2 * config.num_heads * config.head_dim;
        let kv_out = config.num_kv_heads * config.head_dim;
        let idx_q = config.indexer_heads * config.indexer_head_dim;
        let idx_k = config.indexer_kv_heads * config.indexer_head_dim;
        let nh = config.num_heads;
        let head_dim = config.head_dim;
        let f32_elems = half
            + 2 * config.rotary_dim
            + 2 * t * kv_out
            + t * q_out
            + t * idx_q
            + t * idx_k
            + nh * head_dim
            + 2 * kv_out
            + nh * head_dim
            + idx_q
            + config.indexer_head_dim
            + config.max_groups()
            + nh * width
            + nh * head_dim
            + t * nh * head_dim;
        f32_elems * core::mem::size_of::<f32>()
            + config.group_budget() * core::mem::size_of::<usize>()
            + config.max_groups() * core::mem::size_of::<bool>()
            + t * width * core::mem::size_of::<i32>()
            + QuantScratch::bytes_for(
                config.hidden_size.max(config.num_heads * config.head_dim),
                t,
            )
    }

    pub fn scratch_bytes(&self) -> usize {
        let f32_elems = self.inv_freq.len()
            + self.cos.len()
            + self.sin.len()
            + self.k_out.len()
            + self.v_out.len()
            + self.q_proj_out.len()
            + self.idx_q_out.len()
            + self.idx_k_out.len()
            + self.last_query_rope.len()
            + self.last_key_rope.len()
            + self.last_value.len()
            + self.last_gate.len()
            + self.last_indexer_q.len()
            + self.mean.len()
            + self.scores.len()
            + self.attention_weights.len()
            + self.attention_output.len()
            + self.gated_output.len();
        f32_elems * core::mem::size_of::<f32>()
            + self.group_order.len() * core::mem::size_of::<usize>()
            + self.used_groups.len() * core::mem::size_of::<bool>()
            + self.selected_indices.len() * core::mem::size_of::<i32>()
            + self.quant.bytes()
    }
}

/// Borrowed stage outputs of a QSA block forward. `selected_indices` is
/// `[T, selection_width]`; `output` is `[T, hidden_size]`; the `last_*` slices
/// hold the last processed token: query/key/value/gate/indexer_q/attention
/// output are `[heads, dim]` flattened, and `last_attention_weights` is
/// `[num_heads, selection_width]` (selected-slot order, zero for invalid slots).
pub struct QsaBlockStages<'a> {
    pub selected_indices: &'a [i32],
    pub output: &'a [f32],
    pub last_query_rope: &'a [f32],
    pub last_key_rope: &'a [f32],
    pub last_value: &'a [f32],
    pub last_gate: &'a [f32],
    pub last_indexer_q: &'a [f32],
    pub last_attention_weights: &'a [f32],
    pub last_attention_output: &'a [f32],
}

#[inline]
fn qsa_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn qsa_linear_batch(
    xs: &[f32],
    weight: &Qwen4LinearWeight<'_>,
    out: &mut [f32],
    rows_out: usize,
    cols: usize,
    tokens: usize,
    ctx: &ComputeContext,
    scratch: &mut QuantScratch,
) {
    assert_eq!(xs.len(), tokens * cols, "linear batch input length");
    assert!(weight.is_shape(rows_out, cols), "linear weight shape");
    assert_eq!(out.len(), tokens * rows_out, "linear batch output length");
    weight
        .matvec_batch(ctx, xs, tokens, out, scratch)
        .expect("QSA batched linear matmul failed");
}

fn qsa_rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    assert_eq!(x.len(), weight.len(), "RMSNorm row/weight length");
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let inv = (sum / x.len() as f32 + eps).sqrt().recip();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = *v * inv * (1.0 + w);
    }
}

fn qsa_rope_in_place(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let r = cos.len();
    assert_eq!(sin.len(), r, "cos/sin length");
    assert!(r.is_multiple_of(2) && r <= x.len(), "rotary dimensions");
    let half = r / 2;
    for i in 0..half {
        let x1 = x[i];
        let x2 = x[i + half];
        x[i] = x1 * cos[i] - x2 * sin[i];
        x[i + half] = x2 * cos[i + half] + x1 * sin[i + half];
    }
}

fn qsa_fill_rope(
    position: usize,
    inv_freq: &[f32],
    cos: &mut [f32],
    sin: &mut [f32],
) {
    let half = inv_freq.len();
    let pos = position as f32;
    for i in 0..half {
        let angle = pos * inv_freq[i];
        let (s, c) = angle.sin_cos();
        cos[i] = c;
        cos[i + half] = c;
        sin[i] = s;
        sin[i + half] = s;
    }
}

/// Run one complete Qwen Sparse Attention block on `tokens = hidden.len() /
/// hidden_size` consecutive tokens, using `state.len()` as the first position.
/// Writes `[tokens, hidden_size]` into `out`, updates the cached KV history,
/// completed indexer group summaries and partial tail. No heap allocation.
pub fn qsa_block_forward<'a>(
    state: &mut QsaBlockState,
    workspace: &'a mut QsaBlockWorkspace,
    weights: &QsaBlockWeights<'_>,
    hidden: &[f32],
    out: &'a mut [f32],
) -> QsaBlockStages<'a> {
    let config = state.config;
    config.validate();
    assert_eq!(config, workspace.config, "QSA workspace/state config mismatch");
    let h = config.hidden_size;
    let tokens = hidden.len() / h;
    assert_eq!(hidden.len(), tokens * h, "hidden length must be a multiple of hidden_size");
    assert!(tokens <= workspace.max_tokens, "tokens exceed workspace capacity");
    assert!(state.len + tokens <= config.max_seq, "sequence exceeds max_seq/state capacity");
    assert_eq!(out.len(), tokens * h, "output length mismatch");
    let hq = config.num_heads;
    let hkv = config.num_kv_heads;
    let d = config.head_dim;
    let rd = config.rotary_dim;
    let idxh = config.indexer_heads;
    let idxd = config.indexer_head_dim;
    let gs = config.group_size;
    let budget = config.token_budget;
    let width = config.selection_width();
    let kb = config.group_budget();
    let rep = hq / hkv;

    assert!(weights.q_proj.is_shape(2 * hq * d, h), "q_proj shape");
    assert!(weights.k_proj.is_shape(hkv * d, h), "k_proj shape");
    assert!(weights.v_proj.is_shape(hkv * d, h), "v_proj shape");
    assert!(weights.o_proj.is_shape(h, hq * d), "o_proj shape");
    assert_eq!(weights.q_norm.len(), d, "q_norm length");
    assert_eq!(weights.k_norm.len(), d, "k_norm length");
    assert!(
        weights.indexer_q_proj.is_shape(idxh * idxd, h),
        "indexer_q_proj shape"
    );
    assert!(
        weights
            .indexer_k_proj
            .is_shape(config.indexer_kv_heads * idxd, h),
        "indexer_k_proj shape"
    );
    assert_eq!(weights.indexer_q_norm.len(), idxd, "indexer_q_norm length");
    assert_eq!(weights.indexer_k_norm.len(), idxd, "indexer_k_norm length");

    if tokens == 0 {
        return QsaBlockStages {
            selected_indices: &workspace.selected_indices[..0],
            output: &out[..0],
            last_query_rope: &workspace.last_query_rope[..0],
            last_key_rope: &workspace.last_key_rope[..0],
            last_value: &workspace.last_value[..0],
            last_gate: &workspace.last_gate[..0],
            last_indexer_q: &workspace.last_indexer_q[..0],
            last_attention_weights: &workspace.attention_weights[..0],
            last_attention_output: &workspace.attention_output[..0],
        };
    }

    let inv_sqrt_idxd = 1.0f32 / (idxd as f32).sqrt();
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();

    // Batched input projections: all token rows are projected stationarily
    // before the sequential recurrent/state update over the chunk.
    qsa_linear_batch(
        &hidden[..tokens * h],
        &weights.q_proj,
        &mut workspace.q_proj_out[..tokens * 2 * hq * d],
        2 * hq * d,
        h,
        tokens,
        &workspace.ctx,
        &mut workspace.quant,
    );
    qsa_linear_batch(
        &hidden[..tokens * h],
        &weights.k_proj,
        &mut workspace.k_out[..tokens * hkv * d],
        hkv * d,
        h,
        tokens,
        &workspace.ctx,
        &mut workspace.quant,
    );
    qsa_linear_batch(
        &hidden[..tokens * h],
        &weights.v_proj,
        &mut workspace.v_out[..tokens * hkv * d],
        hkv * d,
        h,
        tokens,
        &workspace.ctx,
        &mut workspace.quant,
    );
    qsa_linear_batch(
        &hidden[..tokens * h],
        &weights.indexer_q_proj,
        &mut workspace.idx_q_out[..tokens * idxh * idxd],
        idxh * idxd,
        h,
        tokens,
        &workspace.ctx,
        &mut workspace.quant,
    );
    qsa_linear_batch(
        &hidden[..tokens * h],
        &weights.indexer_k_proj,
        &mut workspace.idx_k_out[..tokens * config.indexer_kv_heads * idxd],
        config.indexer_kv_heads * idxd,
        h,
        tokens,
        &workspace.ctx,
        &mut workspace.quant,
    );

    for local_t in 0..tokens {
        // `state.len` is the next token position and advances after each token.
        let t = state.len;
        let pos = t;

        // RoPE coefficients for this token (text-only: all MRoPE grids equal).
        qsa_fill_rope(pos, &workspace.inv_freq, &mut workspace.cos, &mut workspace.sin);

        // Attention q/k/v projections were computed as a batch above;
        // q_proj is shaped [heads, 2*head_dim]: first D rows per head are
        // query, next D rows are the sigmoid gate.
        let q_proj_t = &workspace.q_proj_out[local_t * 2 * hq * d..(local_t + 1) * 2 * hq * d];
        let k_proj_t = &workspace.k_out[local_t * hkv * d..(local_t + 1) * hkv * d];
        let v_proj_t = &workspace.v_out[local_t * hkv * d..(local_t + 1) * hkv * d];
        for head in 0..hq {
            let q_src = &q_proj_t[head * 2 * d..head * 2 * d + d];
            let q_dst = &mut workspace.last_query_rope[head * d..(head + 1) * d];
            q_dst.copy_from_slice(q_src);
            qsa_rms_norm_in_place(q_dst, weights.q_norm, config.rms_eps);
            qsa_rope_in_place(q_dst, &workspace.cos, &workspace.sin);
            let g_src = &q_proj_t[head * 2 * d + d..head * 2 * d + 2 * d];
            workspace.last_gate[head * d..(head + 1) * d].copy_from_slice(g_src);
        }
        for head in 0..hkv {
            let k_dst = &mut workspace.last_key_rope[head * d..(head + 1) * d];
            k_dst.copy_from_slice(&k_proj_t[head * d..(head + 1) * d]);
            qsa_rms_norm_in_place(k_dst, weights.k_norm, config.rms_eps);
            qsa_rope_in_place(k_dst, &workspace.cos, &workspace.sin);
        }
        workspace.last_value[..hkv * d].copy_from_slice(&v_proj_t[..hkv * d]);

        // Append this token's K/V to the retained full-history cache.
        let kv_base = t * hkv * d;
        state.kv_keys[kv_base..kv_base + hkv * d]
            .copy_from_slice(&workspace.last_key_rope[..hkv * d]);
        state.kv_values[kv_base..kv_base + hkv * d]
            .copy_from_slice(&workspace.last_value[..hkv * d]);

        // Indexer projections were computed as a batch above; qk is
        // [q (idxh*idxd) | k (idxd, shared)] per token.
        let idx_q_t = &workspace.idx_q_out[local_t * idxh * idxd..(local_t + 1) * idxh * idxd];
        let idx_k_t = &workspace.idx_k_out
            [local_t * config.indexer_kv_heads * idxd
                ..(local_t + 1) * config.indexer_kv_heads * idxd];
        for h_i in 0..idxh {
            let dst = &mut workspace.last_indexer_q[h_i * idxd..(h_i + 1) * idxd];
            dst.copy_from_slice(&idx_q_t[h_i * idxd..(h_i + 1) * idxd]);
            qsa_rms_norm_in_place(dst, weights.indexer_q_norm, config.rms_eps);
            qsa_rope_in_place(dst, &workspace.cos, &workspace.sin);
        }
        let raw_k = &idx_k_t[..idxd];

        // Append raw index key + RoPE coefficients to the partial group tail.
        let s = state.tail_len;
        assert!(s < gs, "tail length invariant");
        state.tail_keys[s * idxd..(s + 1) * idxd].copy_from_slice(raw_k);
        state.tail_cos[s * rd..(s + 1) * rd].copy_from_slice(&workspace.cos);
        state.tail_sin[s * rd..(s + 1) * rd].copy_from_slice(&workspace.sin);
        state.tail_len += 1;
        if state.tail_len == gs {
            // Pool raw keys by arithmetic mean -> k_layernorm -> partial RoPE
            // with the group's first slot cos/sin -> completed group summary.
            for val in workspace.mean.iter_mut() {
                *val = 0.0;
            }
            for slot in 0..gs {
                let row = &state.tail_keys[slot * idxd..(slot + 1) * idxd];
                for d_i in 0..idxd {
                    workspace.mean[d_i] += row[d_i];
                }
            }
            for val in workspace.mean.iter_mut() {
                *val /= gs as f32;
            }
            qsa_rms_norm_in_place(&mut workspace.mean, weights.indexer_k_norm, config.rms_eps);
            let g_cos = &state.tail_cos[..rd];
            let g_sin = &state.tail_sin[..rd];
            qsa_rope_in_place(&mut workspace.mean, g_cos, g_sin);
            let g_idx = state.num_groups;
            assert!(g_idx < config.max_groups(), "indexer group capacity");
            state.group_keys[g_idx * idxd..(g_idx + 1) * idxd].copy_from_slice(&workspace.mean);
            state.num_groups += 1;
            state.tail_len = 0;
        }
        state.len = t + 1;
        let valid_count = state.len;
        let complete_groups = state.num_groups;
        assert_eq!(complete_groups, valid_count / gs, "group count invariant");

        // Indexer scores against visible complete groups; deterministic top-k.
        for g_idx in 0..complete_groups {
            let key_row = &state.group_keys[g_idx * idxd..(g_idx + 1) * idxd];
            let mut sum_relu = 0.0f32;
            for h_i in 0..idxh {
                let q_row = &workspace.last_indexer_q[h_i * idxd..(h_i + 1) * idxd];
                let mut dot = 0.0f32;
                for d_i in 0..idxd {
                    dot += q_row[d_i] * key_row[d_i];
                }
                sum_relu += dot.max(0.0);
            }
            workspace.scores[g_idx] = sum_relu * inv_sqrt_idxd;
        }
        for used in workspace.used_groups[..complete_groups].iter_mut() {
            *used = false;
        }
        let take = kb.min(complete_groups);
        for j in 0..take {
            let mut best = f32::NEG_INFINITY;
            let mut best_g = usize::MAX;
            for g_idx in 0..complete_groups {
                if !workspace.used_groups[g_idx] && workspace.scores[g_idx] > best {
                    best = workspace.scores[g_idx];
                    best_g = g_idx;
                }
            }
            if best_g == usize::MAX {
                workspace.group_order[j] = usize::MAX;
            } else {
                workspace.used_groups[best_g] = true;
                workspace.group_order[j] = best_g;
            }
        }
        let row = &mut workspace.selected_indices[local_t * width..(local_t + 1) * width];
        for v in row.iter_mut() {
            *v = -1;
        }
        for j in 0..take {
            let grp = workspace.group_order[j];
            if grp == usize::MAX {
                continue;
            }
            for offset in 0..gs {
                let slot = j * gs + offset;
                if slot < budget {
                    row[slot] = (grp * gs + offset) as i32;
                }
            }
        }
        let tail_base = complete_groups * gs;
        for offset in 0..gs - 1 {
            let rank = tail_base + offset;
            if rank < valid_count {
                row[budget + offset] = rank as i32;
            }
        }

        // Sparse attention for the current query token over selected positions
        // only. Storage/work is O(heads * selection_width), never O(T^2).
        let mut max_logit = f32::NEG_INFINITY;
        for h_i in 0..hq {
            let q_row = &workspace.last_query_rope[h_i * d..(h_i + 1) * d];
            let kh = h_i / rep;
            for slot in 0..width {
                let idx = row[slot];
                let w_off = h_i * width + slot;
                if idx < 0 {
                    workspace.attention_weights[w_off] = f32::NEG_INFINITY;
                    continue;
                }
                let key_row = &state.kv_keys[(idx as usize * hkv + kh) * d
                    ..(idx as usize * hkv + kh + 1) * d];
                let mut dot = 0.0f32;
                for d_i in 0..d {
                    dot += q_row[d_i] * key_row[d_i];
                }
                let logit = dot * inv_sqrt_d;
                workspace.attention_weights[w_off] = logit;
                if logit > max_logit {
                    max_logit = logit;
                }
            }
        }
        for h_i in 0..hq {
            let mut sum = 0.0f32;
            for slot in 0..width {
                let w = &mut workspace.attention_weights[h_i * width + slot];
                if *w == f32::NEG_INFINITY {
                    *w = 0.0;
                } else {
                    let e = (*w - max_logit).exp();
                    *w = e;
                    sum += e;
                }
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for slot in 0..width {
                workspace.attention_weights[h_i * width + slot] *= inv;
            }
        }
        for h_i in 0..hq {
            let dst = &mut workspace.attention_output[h_i * d..(h_i + 1) * d];
            for d_i in 0..d {
                let mut acc = 0.0f32;
                let kh = h_i / rep;
                for slot in 0..width {
                    let idx = row[slot];
                    if idx < 0 {
                        continue;
                    }
                    let w = workspace.attention_weights[h_i * width + slot];
                    let v = state.kv_values[(idx as usize * hkv + kh) * d + d_i];
                    acc += w * v;
                }
                dst[d_i] = acc;
            }
        }
        // Output gate (sigmoid) into the batch-sized gated output buffer;
        // the output projection runs once for the whole chunk below.
        let gated_t =
            &mut workspace.gated_output[local_t * hq * d..(local_t + 1) * hq * d];
        for h_i in 0..hq {
            for d_i in 0..d {
                let off = h_i * d + d_i;
                gated_t[off] =
                    workspace.attention_output[off] * qsa_sigmoid(workspace.last_gate[off]);
            }
        }
    }
    qsa_linear_batch(
        &workspace.gated_output[..tokens * hq * d],
        &weights.o_proj,
        out,
        h,
        hq * d,
        tokens,
        &workspace.ctx,
        &mut workspace.quant,
    );

    QsaBlockStages {
        selected_indices: &workspace.selected_indices[..tokens * width],
        output: &out[..tokens * h],
        last_query_rope: &workspace.last_query_rope[..hq * d],
        last_key_rope: &workspace.last_key_rope[..hkv * d],
        last_value: &workspace.last_value[..hkv * d],
        last_gate: &workspace.last_gate[..hq * d],
        last_indexer_q: &workspace.last_indexer_q[..idxh * idxd],
        last_attention_weights: &workspace.attention_weights[..hq * width],
        last_attention_output: &workspace.attention_output[..hq * d],
    }
}
