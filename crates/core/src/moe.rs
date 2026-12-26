//! Mixture-of-Experts router (top-k selection, softmax/sigmoid gating,
//! optional top-k renormalization and router weight scaling).
//!
//! All functions operate on caller-provided scratch slices: zero heap
//! allocation during decode.

use crate::config::{ModelConfig, MoeGating};

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Convert router logits in place to gating probabilities according to the
/// model's configured gating function.
pub fn gate_probs(logits: &mut [f32], gating: MoeGating) {
    let n = logits.len();
    if n == 0 {
        return;
    }
    match gating {
        MoeGating::Softmax => {
            let mut max = f32::NEG_INFINITY;
            for &v in logits.iter() {
                let v = if v.is_nan() { f32::NEG_INFINITY } else { v };
                if v > max {
                    max = v;
                }
            }
            if !max.is_finite() {
                let u = 1.0 / n as f32;
                for v in logits.iter_mut() {
                    *v = u;
                }
                return;
            }
            let mut sum = 0.0f32;
            for v in logits.iter_mut() {
                let e = if v.is_nan() { 0.0 } else { (*v - max).exp() };
                *v = e;
                sum += e;
            }
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                for v in logits.iter_mut() {
                    *v *= inv;
                }
            } else {
                let u = 1.0 / n as f32;
                for v in logits.iter_mut() {
                    *v = u;
                }
            }
        }
        MoeGating::Sigmoid => {
            for v in logits.iter_mut() {
                let x = if v.is_nan() { f32::NEG_INFINITY } else { *v };
                *v = sigmoid(x);
            }
        }
    }
}

/// Route one token: run gating over `logits` (length `n_expert`), select the
/// top `cfg.n_expert_used` experts into `selected`/`weights`, optionally
/// renormalize the selected weights, and apply `moe_weights_scale`.
///
/// `selected` and `weights` must have length >= `n_expert_used`.
pub fn route_token(
    logits: &mut [f32],
    cfg: &ModelConfig,
    selected: &mut [u32],
    weights: &mut [f32],
) {
    let n = logits.len();
    let k = cfg.n_expert_used.min(n);
    assert!(k > 0, "MoE routing requires at least one used expert");
    assert!(selected.len() >= k && weights.len() >= k);
    gate_probs(logits, cfg.moe_gating);
    // DeepSeek-V3-style group-limited routing: score each contiguous expert
    // group by the sum of its top-2 probabilities, keep the highest-scoring
    // `n_group_used` groups, and restrict top-k selection to those groups.
    let mut group_mask: [bool; 64] = [true; 64];
    if cfg.n_expert_groups > 1 {
        let groups = cfg.n_expert_groups.min(64);
        let per_group = n / groups;
        let group_used = cfg.n_group_used.clamp(1, groups - 1);
        let mut group_scores = [f32::NEG_INFINITY; 64];
        for g in 0..groups {
            let mut m1 = f32::NEG_INFINITY;
            let mut m2 = f32::NEG_INFINITY;
            for &p in &logits[g * per_group..(g + 1) * per_group] {
                if p > m1 {
                    m2 = m1;
                    m1 = p;
                } else if p > m2 {
                    m2 = p;
                }
            }
            group_scores[g] = if per_group >= 2 {
                m1 + m2
            } else {
                m1
            };
        }
        let mut group_taken = [false; 64];
        // Initially mask all groups; unmask the selected ones.
        for m in group_mask[..groups].iter_mut() {
            *m = false;
        }
        for _ in 0..group_used {
            let mut best_g = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            let mut found = false;
            for g in 0..groups {
                if group_taken[g] {
                    continue;
                }
                let sc = group_scores[g];
                if !found || sc > best_score {
                    found = true;
                    best_score = sc;
                    best_g = g;
                }
            }
            if found {
                group_taken[best_g] = true;
                group_mask[best_g] = true;
            }
        }
    }
    // Deterministic top-k selection: highest probability, lowest expert id on
    // exact ties (stable across SIMD/non-SIMD paths).
    let per_group = if cfg.n_expert_groups > 1 {
        n / cfg.n_expert_groups.min(64)
    } else {
        n
    };
    for slot in 0..k {
        let mut best_e = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        let mut found = false;
        for e in 0..n {
            let eu = e as u32;
            if selected[..slot].contains(&eu) {
                continue;
            }
            if cfg.n_expert_groups > 1 && !group_mask[e / per_group] {
                continue;
            }
            let p = logits[e];
            if !found || p > best_p || (p == best_p && e < best_e) {
                found = true;
                best_p = p;
                best_e = e;
            }
        }
        selected[slot] = best_e as u32;
        weights[slot] = best_p;
    }
    if cfg.moe_norm_topk {
        let mut sum = 0.0f32;
        for &w in weights[..k].iter() {
            sum += w;
        }
        // Match ggml's clamp of the selected-weight sum to the smallest F16
        // normal to avoid division by zero.
        let denom = sum.max(6.103515625e-5);
        for w in weights[..k].iter_mut() {
            *w /= denom;
        }
    }
    let scale = if cfg.moe_weights_scale == 0.0 {
        1.0
    } else {
        cfg.moe_weights_scale
    };
    if scale != 1.0 {
        for w in weights[..k].iter_mut() {
            *w *= scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Architecture;

    fn cfg(n_expert: usize, used: usize) -> ModelConfig {
        ModelConfig {
            arch: Architecture::Llama,
            n_vocab: 32,
            n_ctx_train: 64,
            n_embd: 16,
            n_layers: 1,
            n_ffn: 32,
            n_ff_exp: 32,
            n_ff_shexp: 32,
            n_head: 2,
            n_head_kv: 2,
            head_dim: 8,
            q_dim: 16,
            kv_dim: 16,
            rope_dim: 8,
            rope_theta: 10000.0,
            rope_freq_scale: 1.0,
            rope_attn_factor: 1.0,
            rope_yarn: None,
            rope_layout: rustllm_kernels::RopeLayout::Adjacent,
            rms_eps: 1e-5,
            has_qkv_bias: false,
            rope_freqs: None,
            n_expert,
            n_expert_used: used,
            n_expert_shared: 0,
            moe_norm_topk: false,
            moe_gating: MoeGating::Softmax,
            moe_weights_scale: 1.0,
            n_expert_groups: 0,
            n_group_used: 0,
        }
    }

    #[test]
    fn softmax_topk_norm_and_scale() {
        let mut c = cfg(4, 2);
        c.moe_norm_topk = true;
        c.moe_weights_scale = 2.0;
        let mut logits = [1.0f32, 3.0, 2.0, 0.0];
        let mut sel = [0u32; 2];
        let mut w = [0.0f32; 2];
        route_token(&mut logits, &c, &mut sel, &mut w);
        assert_eq!(sel, [1, 2]);
        // `logits` was converted in place to softmax probabilities; top-2
        // weights are renormalized to sum to 1 and then scaled by 2.
        let (p1, p2) = (logits[1], logits[2]);
        assert!((w[0] - 2.0 * p1 / (p1 + p2)).abs() < 1e-6);
        assert!((w[1] - 2.0 * p2 / (p1 + p2)).abs() < 1e-6);
    }

    #[test]
    fn ties_select_lowest_ids_and_sigmoid_gating() {
        let mut c = cfg(4, 2);
        c.moe_gating = MoeGating::Sigmoid;
        let mut logits = [0.0f32, 0.0, 0.0, 0.0];
        let mut sel = [0u32; 2];
        let mut w = [0.0f32; 2];
        route_token(&mut logits, &c, &mut sel, &mut w);
        assert_eq!(sel, [0, 1]);
        assert!((w[0] - 0.5).abs() < 1e-6 && (w[1] - 0.5).abs() < 1e-6);

        // Sigmoid differs from softmax for non-zero logits.
        let mut logits2 = [2.0f32, 2.0, -1.0, -2.0];
        route_token(&mut logits2, &c, &mut sel, &mut w);
        assert_eq!(sel, [0, 1]);
        let s = sigmoid(2.0);
        assert!((w[0] - s).abs() < 1e-6);
    }

    #[test]
    fn group_limited_routing_masks_non_selected_groups() {
        let mut c = cfg(8, 2);
        c.n_expert_groups = 2;
        c.n_group_used = 1;
        // Group 0 logits [0.1, 0.2, 0.0, 0.3] top-2 sum ~ softmax(0.2+0.3)
        // Group 1 logits [5.0, 4.0, 0.1, 0.0] clearly wins; only experts 4/5
        // from group 1 may be selected even though group-0 experts have
        // larger probability than unused group-1 experts.
        let mut logits = [0.0f32, 0.0, 0.0, 0.0, 5.0, 4.0, 0.1, 0.0];
        let mut sel = [0u32; 2];
        let mut w = [0.0f32; 2];
        route_token(&mut logits, &c, &mut sel, &mut w);
        assert_eq!(sel, [4, 5]);
        assert!(w[0] >= w[1] && w[0] > 0.0);
    }
}
