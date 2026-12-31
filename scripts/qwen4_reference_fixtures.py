#!/usr/bin/env python3
"""Generate independent FP32 numerical fixtures for Qwen4 (Q03).

The reference equations are translated directly from the pinned Hugging Face
Transformers implementation:
  revision 312d00aad03056da5ae56c1302b5db594b92e711
  src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
  src/transformers/masking_utils.py

No Rust implementation is imported or used to generate expected values.
Expected values are FP32 reference math. BF16 / quantized execution is NOT
covered by these tolerances and must use separately declared tolerances.

Run:
  python3 scripts/qwen4_reference_fixtures.py --out docs/qwen4/fixtures
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

F32 = np.float32
TRANSFORMERS_REVISION = "312d00aad03056da5ae56c1302b5db594b92e711"
MODELING_SHA256 = "c2db686744c4bec884daf5b17e626788e94b61a2a4828b2ac4f13bb6071d9432"
MASKING_SHA256 = "02b57054f1090f847466869d7e7d4d73b2a43ed7ac36c4d97dd4bc52ac70bce3"
CONFIGURATION_SHA256 = "5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a"

SOURCE = {
    "implementation": "huggingface/transformers",
    "revision": TRANSFORMERS_REVISION,
    "files": {
        "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py": MODELING_SHA256,
        "src/transformers/masking_utils.py": MASKING_SHA256,
        "src/transformers/models/qwen4_moe/configuration_qwen4_moe.py": CONFIGURATION_SHA256,
    },
    "urls": [
        f"https://github.com/huggingface/transformers/blob/{TRANSFORMERS_REVISION}/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py",
        f"https://github.com/huggingface/transformers/blob/{TRANSFORMERS_REVISION}/src/transformers/masking_utils.py",
        f"https://github.com/huggingface/transformers/blob/{TRANSFORMERS_REVISION}/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py",
    ],
}

TOLERANCE = {
    "reference_dtype": "float32",
    "fp32_max_abs": 1e-4,
    "fp32_cosine_min": 0.9999,
    "discrete_indices": "exact (deterministic tie-free selection)",
    "note": "These fixtures exercise FP32 reference math only. BF16/quantized execution must declare separate tolerances and is not validated by these values.",
}


# ---------------------------------------------------------------------------
# Numeric primitives (NumPy float32)
# ---------------------------------------------------------------------------
def _f32(x):
    return np.asarray(x, dtype=np.float32)


def _sigmoid(x):
    x = _f32(x)
    # Stable sigmoid for large magnitudes.
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out.astype(np.float32)


def _silu(x):
    x = _f32(x)
    return (x * _sigmoid(x)).astype(np.float32)


def _softplus(x):
    x = _f32(x)
    return np.logaddexp(np.float32(0.0), x).astype(np.float32)


def _l2norm(x, eps=1e-6):
    x = _f32(x)
    inv = 1.0 / np.sqrt(np.sum(x * x, axis=-1, keepdims=True, dtype=np.float32) + F32(eps))
    return (x * inv).astype(np.float32)


def _rms_norm(x, weight, eps=1e-6, group_size=None):
    """Qwen4MoeTextRMSNorm: variance per group, then elementwise (1+weight)."""
    x = _f32(x)
    w = _f32(weight)
    gs = int(group_size if group_size is not None else x.shape[-1])
    if x.shape[-1] % gs != 0:
        raise ValueError(f"last dim {x.shape[-1]} not divisible by group_size {gs}")
    g = x.reshape(*x.shape[:-1], -1, gs)
    var = np.mean(g * g, axis=-1, keepdims=True, dtype=np.float32)
    y = g * (F32(1.0) / np.sqrt(var + F32(eps)))
    y = y.reshape(x.shape)
    if w.shape != (x.shape[-1],):
        raise ValueError(f"RMSNorm weight shape {w.shape} != ({x.shape[-1]},)")
    return (y * (F32(1.0) + w)).astype(np.float32)


def _rms_norm_gated(x, gate, weight, eps=1e-6, activation="sigmoid"):
    """Qwen4MoeTextRMSNormGated (norm before activation gate)."""
    x = _f32(x)
    gate = _f32(gate)
    w = _f32(weight)
    var = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    xn = x * (F32(1.0) / np.sqrt(var + F32(eps)))
    xn = w * xn
    if activation == "sigmoid":
        act = _sigmoid(gate)
    elif activation == "silu":
        act = _silu(gate)
    else:
        raise ValueError(f"unsupported gated norm activation {activation}")
    return (xn * act).astype(np.float32)


def _linear(x, weight, bias=None):
    y = _f32(x) @ _f32(weight).T
    if bias is not None:
        y = y + _f32(bias)
    return y.astype(np.float32)


def _softmax(x):
    x = _f32(x)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def _causal_conv_stream(x, weight, dilation=1, activation=None, initial_state=None):
    """Causal depthwise conv1d with streaming state [B, state_len, channels].

    Matches PyTorch Conv1d(groups=channels, padding=(K-1)*dilation) followed by
    causal_conv1d_fn's first seq_len outputs, and the cached single-token update.
    weight: [channels, K]; x: [B, T, channels].
    """
    x = _f32(x)
    w = _f32(weight)
    B, T, C = x.shape
    K = w.shape[1]
    if w.shape[0] != C:
        raise ValueError(f"conv weight channels {w.shape[0]} != {C}")
    d = int(dilation)
    state_len = (K - 1) * d
    if initial_state is None:
        state = np.zeros((B, state_len, C), dtype=np.float32)
    else:
        state = _f32(initial_state).copy()
        if state.shape != (B, state_len, C):
            raise ValueError(f"conv state {state.shape} != {(B, state_len, C)}")
    out = np.zeros_like(x)
    for t in range(T):
        window = np.concatenate([state, x[:, t : t + 1, :]], axis=1)  # [B, state_len+1, C]
        acc = np.zeros((B, C), dtype=np.float32)
        for j in range(K):
            acc += window[:, j * d, :] * w[:, j][None, :]
        out[:, t, :] = acc
        state = window[:, 1:, :]
    if activation == "silu":
        out = _silu(out)
    elif activation is not None:
        raise ValueError(f"unsupported conv activation {activation}")
    return out.astype(np.float32), state.astype(np.float32)


def _randn(rng, shape, scale=0.2):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _cosine(a, b):
    a = _f32(a).ravel().astype(np.float64)
    b = _f32(b).ravel().astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def _max_abs(a, b):
    return float(np.max(np.abs(_f32(a) - _f32(b)))) if np.size(a) else 0.0


def _fixture_header(name, seed, config, extra_notes=None):
    return {
        "schema_version": 1,
        "fixture": name,
        "source": SOURCE,
        "generator": {
            "script": "scripts/qwen4_reference_fixtures.py",
            "seed": seed,
            "rng": "numpy.random.default_rng(PCG64)",
            "reference_dtype": "float32",
            "notes": extra_notes or "",
        },
        "tolerance": TOLERANCE,
        "config": config,
    }


# ---------------------------------------------------------------------------
# Gated DeltaNet
# ---------------------------------------------------------------------------
def _gdn_forward(hidden, weights, cfg, initial_conv_state=None, initial_recurrent_state=None):
    """Translation of Qwen4MoeTextGatedDeltaNet.forward (FP32 reference)."""
    h = _f32(hidden)
    B, T, H = h.shape
    kh = int(cfg["linear_num_key_heads"])
    vh = int(cfg["linear_num_value_heads"])
    kd = int(cfg["linear_key_head_dim"])
    vd = int(cfg["linear_value_head_dim"])
    K = int(cfg["linear_conv_kernel_dim"])
    key_dim = kh * kd
    value_dim = vh * vd
    conv_dim = 2 * key_dim + value_dim

    mixed = _linear(h, weights["in_proj_qkv.weight"])       # [B,T,conv_dim]
    z = _linear(h, weights["in_proj_z.weight"]).reshape(B, T, vh, vd)
    b = _linear(h, weights["in_proj_b.weight"])
    a = _linear(h, weights["in_proj_a.weight"])

    conv_w = _f32(weights["conv1d.weight"]).reshape(conv_dim, K)
    conv_out, conv_state = _causal_conv_stream(
        mixed, conv_w, dilation=1, activation="silu", initial_state=initial_conv_state
    )
    query, key, value = np.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
    query = query.reshape(B, T, kh, kd)
    key = key.reshape(B, T, kh, kd)
    value = value.reshape(B, T, vh, vd)

    beta = _sigmoid(b)  # [B,T,V]
    g = (-np.exp(_f32(weights["A_log"])) * _softplus(a + _f32(weights["dt_bias"]))).astype(np.float32)

    # Grouped value heads: each K head serves V//K consecutive V heads.
    rep = vh // kh
    q = np.repeat(query, rep, axis=2)  # [B,T,V,kd]
    k = np.repeat(key, rep, axis=2)
    q = _l2norm(q, eps=1e-6) * F32(kd ** -0.5)
    k = _l2norm(k, eps=1e-6)

    state = np.zeros((B, vh, kd, vd), dtype=np.float32)
    if initial_recurrent_state is not None:
        state = _f32(initial_recurrent_state).copy()
    core = np.zeros((B, T, vh, vd), dtype=np.float32)
    for t in range(T):
        decay_t = np.exp(g[:, t, :])[:, :, None, None]  # [B,V,1,1]
        state = state * decay_t
        k_t = k[:, t, :, :]
        q_t = q[:, t, :, :]
        v_t = value[:, t, :, :]
        kv_mem = np.sum(state * k_t[..., None], axis=-2)  # [B,V,vd]
        delta = (v_t - kv_mem) * beta[:, t, :, None]
        state = state + k_t[..., None] * delta[:, :, None, :]
        core[:, t, :, :] = np.sum(state * q_t[..., None], axis=-2)

    # Gated norm over each value head, then output projection.
    flat = core.reshape(-1, vd)
    z_flat = z.reshape(-1, vd)
    normed_flat = _rms_norm_gated(
        flat, z_flat, np.asarray(weights["norm.weight"], dtype=np.float32),
        eps=float(cfg["rms_norm_eps"]),
        activation="sigmoid" if cfg.get("output_gate_type") == "sigmoid" else "silu",
    )
    normed = normed_flat.reshape(B, T, value_dim)
    output = _linear(normed, weights["out_proj.weight"])
    return {
        "conv_output": conv_out,
        "beta": beta,
        "g": g,
        "query": q.astype(np.float32),
        "key": k.astype(np.float32),
        "value": value.astype(np.float32),
        "core_attn_output": core,
        "normed_output": normed,
        "output": output.astype(np.float32),
        "recurrent_state": state.astype(np.float32),
        "conv_state": conv_state,
    }


def _solve_unit_lower(L, B):
    """Solve (I + strict_lower(L)) X = B along the second-last axis."""
    X = B.copy()
    n = L.shape[-1]
    for i in range(1, n):
        # X[..., i, :] -= sum_{j<i} L[..., i, j] * X[..., j, :]
        X[..., i, :] = X[..., i, :] - np.einsum("...j,...jd->...d", L[..., i, :i], X[..., :i, :])
    return X


def _gdn_chunk_core(q, k, value, g, beta, chunk_size, initial_state=None):
    """Reference translation of torch_chunk_gated_delta_rule (for cross-check)."""
    # q,k,value: [B,T,V,dim] after l2norm/scaling; beta/g: [B,T,V]
    q = _f32(q); k = _f32(k); value = _f32(value); beta = _f32(beta); g = _f32(g)
    B, T, V, kd = k.shape
    vd = value.shape[-1]
    pad = (chunk_size - T % chunk_size) % chunk_size
    nc = (T + pad) // chunk_size
    qt = np.transpose(q, (0, 2, 1, 3))
    kt = np.transpose(k, (0, 2, 1, 3))
    vt = np.transpose(value, (0, 2, 1, 3))
    bt = np.transpose(beta, (0, 2, 1))
    gt = np.transpose(g, (0, 2, 1))
    if pad:
        qt = np.concatenate([qt, np.zeros((B, V, pad, kd), np.float32)], axis=2)
        kt = np.concatenate([kt, np.zeros((B, V, pad, kd), np.float32)], axis=2)
        vt = np.concatenate([vt, np.zeros((B, V, pad, vd), np.float32)], axis=2)
        bt = np.concatenate([bt, np.zeros((B, V, pad), np.float32)], axis=2)
        gt = np.concatenate([gt, np.zeros((B, V, pad), np.float32)], axis=2)
    out = np.zeros((B, V, T + pad, vd), dtype=np.float32)
    state = np.zeros((B, V, kd, vd), dtype=np.float32)
    if initial_state is not None:
        state = _f32(initial_state).copy()
    for b in range(B):
        for v in range(V):
            qv = qt[b, v].reshape(nc, chunk_size, kd)
            kv = kt[b, v].reshape(nc, chunk_size, kd)
            vv = vt[b, v].reshape(nc, chunk_size, vd)
            bv = bt[b, v].reshape(nc, chunk_size)
            gv = gt[b, v].reshape(nc, chunk_size)
            st = state[b, v].copy()
            strict_upper = np.triu(np.ones((chunk_size, chunk_size), dtype=bool), 1)
            for c in range(nc):
                qc, kc, vc = qv[c], kv[c], vv[c]
                betac = bv[c][:, None]
                v_beta = vc * betac
                k_beta = kc * betac
                cum = np.cumsum(gv[c], axis=0)
                pw = cum[:, None] - cum[None, :]
                pw = np.where(strict_upper, -np.inf, pw)
                pw = np.exp(pw).astype(np.float32)
                ut = (k_beta @ kc.T) * pw
                intra = (qc @ kc.T) * pw
                decayed_k_beta = k_beta * np.exp(cum)[:, None]
                new_values = _solve_unit_lower(ut, v_beta)
                k_cumdecay = _solve_unit_lower(ut, decayed_k_beta)
                q_dec = qc * np.exp(cum)[:, None]
                k_dec = kc * np.exp(cum[-1] - cum)[:, None]
                chunk_decay = np.float32(np.exp(cum[-1]))
                v_new = new_values - k_cumdecay @ st
                out[b, v, c * chunk_size : (c + 1) * chunk_size, :] = q_dec @ st + intra @ v_new
                st = st * chunk_decay + k_dec.T @ v_new
            state[b, v] = st
    out = np.transpose(out[:, :, :T, :], (0, 2, 1, 3)).astype(np.float32)
    return out, state


def build_gdn_fixture():
    seed = 0x51A7
    rng = np.random.default_rng(seed)
    cfg = {
        "hidden_size": 12,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
    }
    kh, vh = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    kd, vd = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    H = cfg["hidden_size"]
    key_dim, value_dim = kh * kd, vh * vd
    conv_dim = 2 * key_dim + value_dim
    weights = {
        "in_proj_qkv.weight": _randn(rng, (conv_dim, H), 0.20),
        "in_proj_z.weight": _randn(rng, (value_dim, H), 0.20),
        "in_proj_b.weight": _randn(rng, (vh, H), 0.20),
        "in_proj_a.weight": _randn(rng, (vh, H), 0.20),
        "conv1d.weight": _randn(rng, (conv_dim, 1, cfg["linear_conv_kernel_dim"]), 0.25),
        "dt_bias": _randn(rng, (vh,), 0.20),
        "A_log": (np.log(rng.uniform(0.2, 4.0, size=(vh,)))).astype(np.float32),
        "norm.weight": (1.0 + _randn(rng, (vd,), 0.10)).astype(np.float32),
        "out_proj.weight": _randn(rng, (H, value_dim), 0.20),
    }
    prefix_len = 6
    hidden_prefix = _randn(rng, (1, prefix_len, H), 0.7)
    hidden_cont = _randn(rng, (1, 1, H), 0.7)
    pref = _gdn_forward(hidden_prefix, weights, cfg)
    cont = _gdn_forward(
        hidden_cont, weights, cfg,
        initial_conv_state=pref["conv_state"],
        initial_recurrent_state=pref["recurrent_state"],
    )
    reset = _gdn_forward(hidden_cont, weights, cfg)
    # Full prefix+continuation run must equal prefix + independent single-token step.
    full_hidden = np.concatenate([hidden_prefix, hidden_cont], axis=1)
    full = _gdn_forward(full_hidden, weights, cfg)
    checks = {
        "prefix_continuation_output_max_abs": _max_abs(cont["output"], full["output"][:, -1:, :]),
        "prefix_continuation_state_max_abs": _max_abs(cont["recurrent_state"], full["recurrent_state"]),
        "reset_matches_fresh_output": _max_abs(reset["output"], _gdn_forward(hidden_cont, weights, cfg)["output"]),
        "reset_state_is_independent_of_prefix": not np.array_equal(reset["recurrent_state"], cont["recurrent_state"]),
        "recurrent_output_max_abs": float(np.max(np.abs(pref["core_attn_output"]))),
    }
    # Cross-check the recurrent reference against the pinned chunk algorithm.
    chunk_out, chunk_state = _gdn_chunk_core(
        pref["query"], pref["key"], pref["value"], pref["g"], pref["beta"], chunk_size=3
    )
    checks["chunk_vs_recurrent_output_max_abs"] = _max_abs(chunk_out, pref["core_attn_output"])
    checks["chunk_vs_recurrent_state_max_abs"] = _max_abs(chunk_state, pref["recurrent_state"])
    assert checks["prefix_continuation_output_max_abs"] < 1e-4, checks
    assert checks["prefix_continuation_state_max_abs"] < 1e-4, checks
    assert checks["chunk_vs_recurrent_output_max_abs"] < 2e-4, checks
    assert checks["chunk_vs_recurrent_state_max_abs"] < 2e-4, checks
    assert checks["reset_state_is_independent_of_prefix"], checks
    out = _fixture_header(
        "gdn", seed, cfg,
        "Pinned Qwen4MoeTextGatedDeltaNet with tiny grouped heads; all reference arithmetic FP32.",
    )
    out.update({
        "shapes": {
            "hidden_prefix": [1, prefix_len, H],
            "hidden_continuation": [1, 1, H],
            "conv_state": [1, cfg["linear_conv_kernel_dim"] - 1, conv_dim],
            "recurrent_state": [1, vh, kd, vd],
        },
        "weights": weights,
        "inputs": {"hidden_prefix": hidden_prefix, "hidden_continuation": hidden_cont},
        "expected": {
            "prefix": pref,
            "continuation": cont,
            "reset_single_token": reset,
            "full_prefix_plus_continuation": {
                "output": full["output"],
                "recurrent_state": full["recurrent_state"],
            },
        },
        "checks": checks,
    })
    return out


# ---------------------------------------------------------------------------
# Qwen Sparse Attention + indexer
# ---------------------------------------------------------------------------
def _rope_cos_sin(positions, head_dim, partial_rotary_factor, rope_theta):
    """Text-only subset of Qwen4MoeTextRotaryEmbedding (all three grids equal)."""
    rotary_dim = int(head_dim * partial_rotary_factor)
    dim = rotary_dim
    # Pinned: inv_freq = 1.0 / (base ** (arange(0, dim, 2, dtype=float) / dim))
    inv_freq = (1.0 / (float(rope_theta) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))).astype(np.float32)
    pos = _f32(positions)  # [B,T]
    freqs = pos[..., None] * inv_freq[None, None, :]  # [B,T,dim/2]
    cos = np.cos(freqs).astype(np.float32)
    sin = np.sin(freqs).astype(np.float32)
    # recomposition_frequencies: for text-only positions all 3 grids are equal,
    # then cat((freqs, freqs), dim=-1).
    return np.concatenate([cos, cos], axis=-1), np.concatenate([sin, sin], axis=-1)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rotary(x, cos, sin, unsqueeze_dim):
    cos_e = np.expand_dims(cos, axis=unsqueeze_dim)
    sin_e = np.expand_dims(sin, axis=unsqueeze_dim)
    rotary_dim = cos_e.shape[-1]
    x_rope, x_nope = x[..., :rotary_dim], x[..., rotary_dim:]
    out_rope = x_rope * cos_e + _rotate_half(x_rope) * sin_e
    return np.concatenate([out_rope.astype(np.float32), x_nope], axis=-1)


def _prepare_compression_groups_full(states, group_size):
    """No-padding, full-sequence case of prepare_compression_groups."""
    B, T, D = states.shape
    num_candidates = (T + group_size - 1) // group_size
    window = np.zeros((B, (num_candidates + 1) * group_size, D), dtype=np.float32)
    window[:, :T, :] = states
    groups = window.reshape(B, num_candidates + 1, group_size, D)
    new_groups = T // group_size
    return groups[:, :-1, :, :], groups[:, new_groups, :, :]


def _select_compression_indices(scores, attention_mask, budget, group_size):
    """Translation of select_compression_indices + select_topk_indices (deterministic topk)."""
    scores = _f32(scores)  # [B,T,G]
    mask = np.asarray(attention_mask)  # [B,T+1] cumulative counts
    B, T, G = scores.shape
    counts = mask[:, -(T + 1):, None]
    increments = np.diff(counts, axis=1)
    query_counts = counts[:, 1:].copy()
    query_counts[increments == 0] = 0
    sequence_starts = np.maximum.accumulate(np.where(increments > 1, query_counts - 1, 0), axis=1)
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size
    candidates = np.arange(G)
    invalid = (candidates[None, None, :] < first_group) | (candidates[None, None, :] >= complete_groups)
    masked = np.where(invalid, np.float32(-np.inf), scores)
    group_budget = budget // group_size
    groups = np.full((B, T, group_budget), -1, dtype=np.int64)
    finite_masked = masked.copy()
    for b in range(B):
        for t in range(T):
            row = finite_masked[b, t]
            # torch.topk returns sorted descending; stable argsort matches on
            # tie-free rows (generator asserts tie-free selection).
            order = np.argsort(-row, kind="stable")[:group_budget]
            vals = row[order]
            groups[b, t] = np.where(vals == np.float32(-np.inf), -1, order)
    offsets = np.arange(group_size)
    idx = (groups[..., None] * group_size + offsets[None, None, None, :]).reshape(B, T, -1)
    idx = np.maximum(idx, -1)
    if idx.shape[-1] < budget:
        idx = np.concatenate([idx, np.full((B, T, budget - idx.shape[-1]), -1, dtype=np.int64)], axis=-1)
    tail = complete_groups * group_size + offsets[None, None, :-1]
    tail = np.where(tail >= query_counts, -1, tail)
    idx = np.concatenate([idx, tail], axis=-1)  # [B,T,N]
    # Convert token ranks to KV indices with searchsorted(right=True) - 1.
    flat = idx.reshape(B, -1)
    out = np.empty_like(flat)
    plus = int(mask[0, 0])
    for b in range(B):
        out[b] = np.searchsorted(mask[b], flat[b], side="right").astype(np.int64) - 1 + plus
    return out.reshape(idx.shape), groups


def _qsa_forward(hidden, weights, cfg, positions=None):
    h = _f32(hidden)
    B, T, H = h.shape
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    eps = float(cfg["rms_norm_eps"])
    if positions is None:
        positions = np.broadcast_to(np.arange(T, dtype=np.int64)[None, :], (B, T))
    cos, sin = _rope_cos_sin(positions, hd, float(cfg["partial_rotary_factor"]), float(cfg["rope_theta"]))

    # Q projection with fused gate: [B,T,2*num_heads*head_dim]
    qg = _linear(h, weights["q_proj.weight"]).reshape(B, T, hq, hd * 2)
    query, gate = np.split(qg, 2, axis=-1)
    gate = gate.reshape(B, T, hq * hd)
    query = _rms_norm(query, weights["q_norm.weight"], eps)
    key = _rms_norm(_linear(h, weights["k_proj.weight"]).reshape(B, T, hkv, hd), weights["k_norm.weight"], eps)
    value = _linear(h, weights["v_proj.weight"]).reshape(B, T, hkv, hd)

    # Attention path transposes to [B,H,T,D], then RoPE with cos unsqueeze_dim=1.
    q_t = np.transpose(query, (0, 2, 1, 3))
    k_t = np.transpose(key, (0, 2, 1, 3))
    v_t = np.transpose(value, (0, 2, 1, 3))
    q_rot, k_rot = _apply_rotary(q_t, cos, sin, 1), _apply_rotary(k_t, cos, sin, 1)

    # Indexer.
    idxq = int(cfg["indexer_n_heads"])
    idxkv = int(cfg["indexer_kv_heads"])
    idxd = int(cfg["indexer_head_dim"])
    g = int(cfg["indexer_compress_ratio"])
    qk = _linear(h, weights["indexer.index_qk_proj.weight"])
    q_i, k_i = np.split(qk, [idxq * idxd], axis=-1)
    q_i = q_i.reshape(B, T, idxq, idxd)
    k_i = k_i.reshape(B, T, idxkv, idxd).squeeze(2)  # [B,T,idxd]
    q_i = _rms_norm(q_i, weights["indexer.q_layernorm.weight"], eps)
    q_i = _apply_rotary(q_i, cos, sin, 2)  # [B,T,idxq,idxd]
    rope_dim = cos.shape[-1]
    states = np.concatenate([
        k_i,
        np.broadcast_to(cos[:, :, None, :], (B, T, 1, rope_dim)).squeeze(2),
        np.broadcast_to(sin[:, :, None, :], (B, T, 1, rope_dim)).squeeze(2),
    ], axis=-1)  # [B,T,idxd+2*rope_dim]
    groups, tail = _prepare_compression_groups_full(states, g)
    keys_g = groups[..., :idxd]
    cos_g = groups[..., idxd : idxd + rope_dim]
    sin_g = groups[..., idxd + rope_dim :]
    k_comp = _rms_norm(keys_g.mean(axis=2, dtype=np.float32), weights["indexer.k_layernorm.weight"], eps)
    k_comp = _apply_rotary(k_comp[:, :, None, :], cos_g[:, :, 0, :], sin_g[:, :, 0, :], 2)[:, :, 0, :]

    scores = np.einsum("bqhd,bkd->bqhk", q_i.astype(np.float32), k_comp.astype(np.float32))
    scores = np.sum(np.maximum(scores, 0.0), axis=-2) / F32(math.sqrt(idxd))
    attention_mask = np.broadcast_to(np.arange(T + 1, dtype=np.int64)[None, :], (B, T + 1)).copy()
    selected, selected_groups = _select_compression_indices(scores, attention_mask, int(cfg["indexer_budget"]), g)

    # Selection mask and eager attention.
    kv_len = T
    sel_mask = np.zeros((B, T, kv_len), dtype=bool)
    for b in range(B):
        for t in range(T):
            for ix in selected[b, t]:
                if 0 <= ix < kv_len:
                    sel_mask[b, t, ix] = True
    mask_add = np.where(sel_mask, F32(0.0), F32(np.finfo(np.float32).min))[:, None, :, :]
    rep = hq // hkv
    k_rep = np.repeat(k_rot, rep, axis=1)  # repeat_kv along head axis
    v_rep = np.repeat(v_t, rep, axis=1)
    attn_weights = np.einsum("bhtd,bhsd->bhts", q_rot, k_rep) * F32(hd ** -0.5) + mask_add
    attn_weights = _softmax(attn_weights)
    attn_out = np.einsum("bhts,bhsd->bhtd", attn_weights, v_rep)
    attn_out = np.transpose(attn_out, (0, 2, 1, 3)).reshape(B, T, hq * hd)  # [B,T,H*D]
    gated = attn_out * _sigmoid(gate)
    block_out = _linear(gated, weights["o_proj.weight"])
    return {
        "query_rope": q_rot,
        "key_rope": k_rot,
        "value": v_t,
        "gate": gate,
        "indexer_q": q_i,
        "indexer_compressed_k": k_comp,
        "indexer_group_tail": tail,
        "indexer_group_scores": scores,
        "selected_indices": selected,
        "selected_groups": selected_groups,
        "selection_mask": sel_mask,
        "attention_weights": attn_weights,
        "attention_output": attn_out,
        "block_output": block_out,
    }


def build_qsa_fixture():
    seed = 0x951A
    rng = np.random.default_rng(seed)
    cfg = {
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 4,
        "indexer_compress_ratio": 4,
        "indexer_budget": 4,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
    }
    H = cfg["hidden_size"]
    hq, hkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    idxh, idxd = cfg["indexer_n_heads"], cfg["indexer_head_dim"]
    weights = {
        "q_proj.weight": _randn(rng, (hq * hd * 2, H), 0.22),
        "k_proj.weight": _randn(rng, (hkv * hd, H), 0.22),
        "v_proj.weight": _randn(rng, (hkv * hd, H), 0.22),
        "o_proj.weight": _randn(rng, (H, hq * hd), 0.22),
        "q_norm.weight": _randn(rng, (hd,), 0.10),
        "k_norm.weight": _randn(rng, (hd,), 0.10),
        "indexer.index_qk_proj.weight": _randn(rng, ((idxh + cfg["indexer_kv_heads"]) * idxd, H), 0.25),
        "indexer.q_layernorm.weight": _randn(rng, (idxd,), 0.10),
        "indexer.k_layernorm.weight": _randn(rng, (idxd,), 0.10),
    }
    T = 13
    hidden = _randn(rng, (1, T, H), 0.8)
    full = _qsa_forward(hidden, weights, cfg, positions=np.arange(T)[None, :])

    # Tie-free selection check over all rows / groups with finite scores.
    margins = []
    for b in range(1):
        for t in range(T):
            sc = full["indexer_group_scores"][b, t]
            finite = np.sort(sc[np.isfinite(sc)])[::-1]
            if finite.size >= 2:
                diffs = finite[:-1] - finite[1:]
                diffs = diffs[diffs > 0]
                if diffs.size:
                    margins.append(float(diffs.min()))
    min_margin = min(margins) if margins else None
    assert min_margin is None or min_margin > 1e-5, min_margin

    # Causal/no-future-leakage and prefix-limited continuation checks.
    prefix_checks = {}
    row_equal_max = 0.0
    for plen in (1, 4, 8, 10, 11, 12, 13):
        part = _qsa_forward(hidden[:, :plen], weights, cfg, positions=np.arange(plen)[None, :])
        t = plen - 1
        same_idx = np.array_equal(part["selected_indices"][0, t], full["selected_indices"][0, t])
        diff = _max_abs(part["block_output"][0, t], full["block_output"][0, t])
        row_equal_max = max(row_equal_max, diff)
        assert same_idx, (plen, part["selected_indices"][0, t], full["selected_indices"][0, t])
        assert diff < 1e-4, (plen, diff)
        prefix_checks[f"prefix_len_{plen}"] = {
            "position": t,
            "selected_indices": part["selected_indices"][0, t].tolist(),
            "block_output_row": part["block_output"][0, t].tolist(),
        }
    # No selected index may exceed its query position.
    for t in range(T):
        vals = [int(x) for x in full["selected_indices"][0, t] if x >= 0]
        assert all(v <= t for v in vals), (t, vals)
    # Every query must select at least its own position (no all-masked rows).
    for t in range(T):
        vals = [int(x) for x in full["selected_indices"][0, t] if x >= 0]
        assert t in vals, (t, vals)

    boundary_positions = [3, 4, 7, 8, 11, 12]
    boundaries = {
        str(t): {
            "selected_indices": full["selected_indices"][0, t].tolist(),
            "block_output_row": full["block_output"][0, t].tolist(),
        }
        for t in boundary_positions
    }
    out = _fixture_header(
        "qsa", seed, cfg,
        "Pinned Qwen4MoeTextAttention + Qwen4MoeTextQSAIndexer; no-padding full-sequence reference (rows are causal and equal prefix-limited runs).",
    )
    out.update({
        "shapes": {
            "hidden_states": [1, T, H],
            "attention_query_rope": [1, hq, T, hd],
            "attention_key_rope": [1, hkv, T, hd],
            "attention_value": [1, hkv, T, hd],
            "indexer_q": [1, T, idxh, idxd],
            "indexer_compressed_k": [1, (T + cfg["indexer_compress_ratio"] - 1) // cfg["indexer_compress_ratio"], idxd],
            "selected_indices": list(full["selected_indices"].shape),
            "block_output": [1, T, H],
        },
        "weights": weights,
        "inputs": {"hidden_states": hidden, "positions": np.arange(T, dtype=np.int64)[None, :]},
        "expected": {
            "full": full,
            "continuation": {
                "prefix_len_10_plus_token_10": prefix_checks["prefix_len_11"],
                "prefix_len_11_plus_token_11": prefix_checks["prefix_len_12"],
                "prefix_len_12_plus_token_12": prefix_checks["prefix_len_13"],
            },
            "start_single_token_position_0": prefix_checks["prefix_len_1"],
            "group_boundaries": boundaries,
            "prefix_checks": prefix_checks,
        },
        "checks": {
            "min_positive_group_score_gap": min_margin,
            "max_row_diff_prefix_limited_vs_full": row_equal_max,
            "selected_indices_in_causal_range": True,
            "every_query_selects_itself": True,
            "compression_group_size": cfg["indexer_compress_ratio"],
            "token_budget": cfg["indexer_budget"],
        },
    })
    return out


# ---------------------------------------------------------------------------
# Gated residual / hyper-connections
# ---------------------------------------------------------------------------
def _gated_residual(hyper_input, weights, cfg, use_combine=True):
    x = _f32(hyper_input)
    B, T, D = x.shape
    H = int(cfg["hidden_size"])
    hc = int(cfg["hc_count"])
    eps = float(cfg["rms_norm_eps"])
    if D != hc * H:
        raise ValueError(f"HC input last dim {D} != hc*hidden {hc*H}")
    normed = _rms_norm(x, weights["hc_norm.weight"], eps, group_size=H)
    mix = _linear(normed, weights["input_mix_weight_down.weight"]) / F32(hc)
    mix = _silu(mix)
    mix = _sigmoid(_linear(mix, weights["input_mix_weight_up.weight"]))
    mix = mix.reshape(B, T, hc, H)
    normed_g = normed.reshape(B, T, hc, H)
    mixed_input = np.mean(mix * normed_g, axis=-2, dtype=np.float32)  # [B,T,H]
    if not use_combine:
        return {"normed": normed, "mixed_input": mixed_input, "injection_weights": None}
    inj = (F32(2.0) * _sigmoid(_linear(normed, weights["block_inject_weight.weight"]) / F32(hc))).astype(np.float32)
    return {"normed": normed, "mixed_input": mixed_input, "injection_weights": inj}


def _join_hc(hidden_block_out, hyper_input, injection_weights, cfg):
    hc = int(cfg["hc_count"])
    B, T, H = hidden_block_out.shape
    inj = hidden_block_out[:, :, None, :] * injection_weights[:, :, :, None]  # [B,T,hc,H]
    return (hyper_input + inj.reshape(B, T, hc * H)).astype(np.float32)


def build_gated_residual_fixture():
    seed = 0x4C11
    rng = np.random.default_rng(seed)
    cfg = {"hidden_size": 6, "hc_count": 4, "hc_lowrank": 5, "rms_norm_eps": 1e-6}
    H, hc, lr = cfg["hidden_size"], cfg["hc_count"], cfg["hc_lowrank"]
    HC = hc * H

    def hc_weights(with_block=True):
        w = {
            "hc_norm.weight": _randn(rng, (HC,), 0.10),
            "input_mix_weight_down.weight": _randn(rng, (lr, HC), 0.22),
            "input_mix_weight_up.weight": _randn(rng, (HC, lr), 0.22),
        }
        if with_block:
            w["block_inject_weight.weight"] = _randn(rng, (hc, HC), 0.22)
        return w

    weights = {
        "attn_hyper_connection": hc_weights(True),
        "mlp_hyper_connection": hc_weights(True),
        "hyper_connection_mixer": hc_weights(False),
        "attn_map": _randn(rng, (H, H), 0.30),
        "mlp_map": _randn(rng, (H, H), 0.30),
    }
    T = 3
    hyper0 = _randn(rng, (1, T, HC), 0.8)
    attn_hc = _gated_residual(hyper0, weights["attn_hyper_connection"], cfg, use_combine=True)
    attn_block_out = _linear(attn_hc["mixed_input"], weights["attn_map"])
    hyper1 = _join_hc(attn_block_out, hyper0, attn_hc["injection_weights"], cfg)
    mlp_hc = _gated_residual(hyper1, weights["mlp_hyper_connection"], cfg, use_combine=True)
    mlp_block_out = _linear(mlp_hc["mixed_input"], weights["mlp_map"])
    hyper2 = _join_hc(mlp_block_out, hyper1, mlp_hc["injection_weights"], cfg)
    final = _gated_residual(hyper2, weights["hyper_connection_mixer"], cfg, use_combine=False)
    out = _fixture_header(
        "gated_residual", seed, cfg,
        "Pinned Qwen4MoeTextGatedResidual equations; two deterministic HC joins plus final mixer.",
    )
    out.update({
        "shapes": {
            "hyper_input": [1, T, HC],
            "mixed_input": [1, T, H],
            "injection_weights": [1, T, hc],
            "hyper_after_join": [1, T, HC],
            "final_output": [1, T, H],
        },
        "weights": weights,
        "inputs": {"hyper_input": hyper0},
        "expected": {
            "attn_hyper_connection": attn_hc,
            "attn_block_output": attn_block_out,
            "hyper_after_attn_join": hyper1,
            "mlp_hyper_connection": mlp_hc,
            "mlp_block_output": mlp_block_out,
            "hyper_after_mlp_join": hyper2,
            "final_mixer": final,
            "final_output": final["mixed_input"],
        },
        "checks": {
            "hc_norm_group_size": H,
            "mean_over_streams": "mixed_input averages hc weights*normed streams",
            "block_inject": "2*sigmoid(block_inject_weight(normed)/hc_count)",
            "join": "hyper_input + (block_out[:,:,None,:] * injection_weights[:,:,:,None]).flatten(-2)",
        },
    })
    return out


# ---------------------------------------------------------------------------
# PLE / n-gram embeddings
# ---------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value):
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed):
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    out = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        out.append(2 * (_splitmix64(value) % half_bound) + 1)
    return np.array(out, dtype=np.int64)


def _is_prime(value):
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    d = 3
    while d <= math.isqrt(value):
        if value % d == 0:
            return False
        d += 2
    return True


def _find_nth_prime_after(start, count):
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _ngram_embedding_forward(tokens, previous_context, table, params):
    tokens = np.asarray(tokens, dtype=np.int64)
    B, T = tokens.shape
    eos = int(params["eos_token_id"])
    ctx_len = int(params["ngram_size"]) - 1
    hist = np.concatenate([np.asarray(previous_context, dtype=np.int64), tokens], axis=1)
    L = hist.shape[1]
    positions = np.arange(L, dtype=np.int64)
    shifted = []
    for shift in range(int(params["ngram_size"])):
        if shift == 0:
            shifted.append(hist.copy())
            continue
        eos_pos = np.where(hist == eos, positions[None, :], -1).astype(np.int64)
        prev_incl = np.maximum.accumulate(eos_pos, axis=1)
        prev_eos = np.concatenate([np.full((B, 1), -1, dtype=np.int64), prev_incl[:, :-1]], axis=1)
        seg_start = prev_eos + 1
        pos_in_seg = positions[None, :] - seg_start
        src_pos = positions - shift
        gather = np.maximum(src_pos, 0)
        gather_b = np.broadcast_to(gather[None, :], (B, L))
        sh = np.take_along_axis(hist, gather_b, axis=1)
        valid = (pos_in_seg >= shift) & (src_pos[None, :] >= 0)
        shifted.append(np.where(valid, sh, eos))
    mult = [int(x) for x in params["layer_multipliers"]]
    sizes = [int(x) for x in params["head_vocab_sizes"]]
    offsets = [int(x) for x in params["head_offsets"]]
    hpng = int(params["heads_per_ngram"])
    blocks = []
    for ngram in range(2, int(params["ngram_size"]) + 1):
        start = (ngram - 2) * hpng
        end = start + hpng
        mixed = shifted[0].astype(np.int64) * np.int64(mult[0])
        for p in range(1, ngram):
            mixed = np.bitwise_xor(mixed, shifted[p].astype(np.int64) * np.int64(mult[p]))
        hs = np.array(sizes[start:end], dtype=np.int64)
        ho = np.array(offsets[start:end], dtype=np.int64)
        ids = np.remainder(mixed[..., None], hs[None, None, :]) + ho[None, None, :]
        blocks.append(ids)
    ngram_ids = np.concatenate(blocks, axis=-1)[:, -T:, :]  # [B,T,ngram_heads]
    head_dim = int(table.shape[1])
    emb = table[ngram_ids]  # [B,T,ngram_heads,head_dim]
    flat = emb.reshape(B, T, -1)
    return {
        "token_history": hist,
        "shifted_tokens": np.stack(shifted, axis=0),
        "ngram_ids": ngram_ids,
        "embeddings": flat,
    }


def _ple_forward(hidden, tokens, table, weights, cfg, previous_context, initial_short_conv_state=None):
    h = _f32(hidden)
    B, T, D = h.shape
    H = int(cfg["hidden_size"])
    hc = int(cfg["hc_count"])
    eps = float(cfg["rms_norm_eps"])
    if D != hc * H:
        raise ValueError("PLE hidden input last dim != hc*hidden")
    params = {
        "ngram_size": cfg["ngram_size"],
        "eos_token_id": cfg["eos_token_id"],
        "heads_per_ngram": cfg["heads_per_ngram"],
        "layer_multipliers": cfg["layer_multipliers"],
        "head_vocab_sizes": cfg["head_vocab_sizes"],
        "head_offsets": cfg["head_offsets"],
    }
    emb = _ngram_embedding_forward(tokens, previous_context, table, params)
    embeddings = emb["embeddings"]  # [B,T,ple_dim]
    key = _linear(embeddings, weights["key_proj.weight"])
    key_normed = _rms_norm(key, weights["norm_key.weight"], eps, group_size=H).reshape(B, T, hc, H)
    value = _linear(embeddings, weights["value_proj.weight"])  # [B,T,H]
    query_normed = _rms_norm(h, weights["norm_query.weight"], eps, group_size=H).reshape(B, T, hc, H)
    gate = np.sum(key_normed * query_normed, axis=-1, keepdims=True, dtype=np.float32) / F32(math.sqrt(H))
    gate = np.sign(gate) * np.sqrt(np.maximum(np.abs(gate), F32(1e-6)))
    gated_value = _sigmoid(gate) * value[:, :, None, :]  # [B,T,hc,H]
    gated_flat = gated_value.reshape(B, T, hc * H)
    gated_normed = _rms_norm(gated_flat, weights["norm_conv.weight"], eps, group_size=H)
    K = int(cfg["ple_conv_kernel_size"])
    conv_w = _f32(weights["conv1d.weight"]).reshape(hc * H, K)
    conv_out, conv_state = _causal_conv_stream(
        gated_normed, conv_w, dilation=int(cfg["ngram_size"]), activation="silu",
        initial_state=initial_short_conv_state,
    )
    output = (gated_flat + conv_out).astype(np.float32)
    return {
        "token_history": emb["token_history"],
        "shifted_tokens": emb["shifted_tokens"],
        "ngram_ids": emb["ngram_ids"],
        "embeddings": embeddings,
        "key": key,
        "key_normed": key_normed,
        "value": value,
        "query_normed": query_normed,
        "gate": gate.astype(np.float32),
        "gated_value": gated_flat,
        "gated_value_normed": gated_normed,
        "conv_output": conv_out,
        "output": output,
        "short_conv_state": conv_state,
        "input_ids_context_after": np.concatenate([previous_context, tokens], axis=1)[:, -int(cfg["ngram_size"]) + 1 :],
    }


def build_ple_fixture():
    seed = 0xB1E
    rng = np.random.default_rng(seed)
    H, hc = 6, 2
    ngram_size, heads_per_ngram = 3, 2
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ple_dim = 8
    head_dim = ple_dim // ngram_heads
    vocab_size = 19
    ngram_base = 101
    divisor = 8
    seed_cfg = 12345
    ple_layer_index = 0
    sizes, offsets = [], []
    total = 0
    for head_idx in range(ngram_heads):
        gh = ple_layer_index * ngram_heads + head_idx
        size = _find_nth_prime_after(ngram_base - 1, gh + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    padded = math.ceil(total / divisor) * divisor
    mult = _build_layer_multipliers(vocab_size, ngram_size, ple_layer_index, seed_cfg)
    eos = 1
    cfg = {
        "hidden_size": H,
        "hc_count": hc,
        "ple_embed_dim": ple_dim,
        "ple_conv_kernel_size": 4,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "vocab_size": vocab_size,
        "ngram_vocab_size_base": ngram_base,
        "make_ngram_vocab_size_divisible_by": divisor,
        "seed": seed_cfg,
        "eos_token_id": eos,
        "rms_norm_eps": 1e-6,
        "layer_multipliers": [int(x) for x in mult],
        "head_vocab_sizes": sizes,
        "head_offsets": offsets,
        "padded_ngram_vocab_size": padded,
        "head_dim_per_ngram": head_dim,
    }
    table = _randn(rng, (padded, head_dim), 0.35)
    weights = {
        "key_proj.weight": _randn(rng, (hc * H, ple_dim), 0.25),
        "value_proj.weight": _randn(rng, (H, ple_dim), 0.25),
        "norm_key.weight": _randn(rng, (hc * H,), 0.10),
        "norm_query.weight": _randn(rng, (hc * H,), 0.10),
        "norm_conv.weight": _randn(rng, (hc * H,), 0.10),
        "conv1d.weight": _randn(rng, (hc * H, 1, 4), 0.25),
    }
    # Tokens include an EOS in the middle of the prefix to exercise segment resets.
    prefix_tokens = np.array([[4, 5, eos, 7, 8, 9]], dtype=np.int64)
    cont_tokens = np.array([[10]], dtype=np.int64)
    T = prefix_tokens.shape[1]
    hidden_prefix = _randn(rng, (1, T, hc * H), 0.8)
    hidden_cont = _randn(rng, (1, 1, hc * H), 0.8)
    eos_ctx = np.full((1, ngram_size - 1), eos, dtype=np.int64)
    pref = _ple_forward(hidden_prefix, prefix_tokens, table, weights, cfg, previous_context=eos_ctx)
    cont = _ple_forward(
        hidden_cont, cont_tokens, table, weights, cfg,
        previous_context=pref["input_ids_context_after"],
        initial_short_conv_state=pref["short_conv_state"],
    )
    reset = _ple_forward(hidden_cont, cont_tokens, table, weights, cfg, previous_context=eos_ctx)
    # Full prefix+continuation run must reproduce the continuation outputs.
    full = _ple_forward(
        np.concatenate([hidden_prefix, hidden_cont], axis=1), np.concatenate([prefix_tokens, cont_tokens], axis=1),
        table, weights, cfg, previous_context=eos_ctx,
    )
    checks = {
        "prefix_continuation_output_max_abs": _max_abs(cont["output"], full["output"][:, -1:, :]),
        "prefix_continuation_ngram_ids_equal": bool(np.array_equal(cont["ngram_ids"], full["ngram_ids"][:, -1:, :])),
        "reset_ngram_ids_equal_fresh": bool(np.array_equal(reset["ngram_ids"], cont["ngram_ids"])),
        "reset_output_differs_from_continuation": _max_abs(reset["output"], cont["output"]),
        "prefix_after_eos_row_ngram_ids": pref["ngram_ids"][0, 3].tolist(),
        "short_conv_dilation": ngram_size,
        "short_conv_state_len": (4 - 1) * ngram_size,
    }
    assert checks["prefix_continuation_output_max_abs"] < 1e-4, checks
    assert checks["prefix_continuation_ngram_ids_equal"], checks
    out = _fixture_header(
        "ple", seed_cfg, cfg,
        "Pinned Qwen4MoeTextNGramEmbedding + Qwen4MoeTextPLELayer with tiny prime-sized table; RNG seed is fixture seed 0x%X, config seed is %d." % (seed, seed_cfg),
    )
    out["generator"]["seed"] = seed
    out.update({
        "shapes": {
            "hidden_prefix": [1, T, hc * H],
            "hidden_continuation": [1, 1, hc * H],
            "table": [padded, head_dim],
            "ngram_ids": [1, T, ngram_heads],
            "gated_value": [1, T, hc * H],
            "short_conv_state": [1, (4 - 1) * ngram_size, hc * H],
        },
        "table": table,
        "weights": weights,
        "inputs": {
            "prefix_tokens": prefix_tokens,
            "continuation_tokens": cont_tokens,
            "hidden_prefix": hidden_prefix,
            "hidden_continuation": hidden_cont,
            "initial_previous_context": eos_ctx,
        },
        "expected": {
            "prefix": pref,
            "continuation": cont,
            "reset_single_token": reset,
            "full_prefix_plus_continuation": {
                "output": full["output"],
                "ngram_ids": full["ngram_ids"],
            },
        },
        "checks": checks,
    })
    return out


# ---------------------------------------------------------------------------
# Routed + shared MoE
# ---------------------------------------------------------------------------
def _moe_forward(hidden, weights, cfg):
    x = _f32(hidden)
    B, T, H = x.shape
    E = int(cfg["num_experts"])
    topk = int(cfg["num_experts_per_tok"])
    inter = int(cfg["moe_intermediate_size"])
    shared_inter = int(cfg["shared_expert_intermediate_size"])
    x2 = x.reshape(-1, H)  # [N,H]
    logits = _linear(x2, weights["gate.weight"])  # [N,E]
    probs = _softmax(logits)
    order = np.argsort(-probs, axis=-1, kind="stable")
    selected = order[:, :topk]
    top_vals = np.take_along_axis(probs, selected, axis=1)
    scores = top_vals / np.sum(top_vals, axis=-1, keepdims=True) if cfg.get("norm_topk_prob", True) else top_vals
    scores = scores.astype(np.float32)
    # Tie check at the top-k cutoff and among selected.
    finite_gaps = []
    for i in range(probs.shape[0]):
        o = order[i]
        if o.size > topk:
            finite_gaps.append(float(probs[i, o[topk - 1]] - probs[i, o[topk]]))
        finite_gaps.extend(float(probs[i, o[j]] - probs[i, o[j + 1]]) for j in range(topk - 1))
    min_gap = min(finite_gaps) if finite_gaps else None
    assert min_gap is None or min_gap > 1e-5, min_gap

    expert_out = np.zeros_like(x2)
    gu = _f32(weights["experts.gate_up_proj"])   # [E, 2*inter, H]
    dn = _f32(weights["experts.down_proj"])      # [E, H, inter]
    for i in range(x2.shape[0]):
        for j in range(topk):
            e = int(selected[i, j])
            gate, up = np.split(_linear(x2[i], gu[e]), 2)
            cur = _silu(gate) * up
            cur = _linear(cur, dn[e])
            expert_out[i] += cur * scores[i, j]
    # Shared expert MLP and sigmoid gate.
    shared_gate = _linear(x2, weights["shared_expert.gate_proj.weight"])
    shared_up = _linear(x2, weights["shared_expert.up_proj.weight"])
    shared_hidden = _silu(shared_gate) * shared_up
    shared_out = _linear(shared_hidden, weights["shared_expert.down_proj.weight"])
    shared_gate_sig = _sigmoid(_linear(x2, weights["shared_expert_gate.weight"]))
    shared_gated = shared_gate_sig * shared_out
    total = expert_out + shared_gated
    return {
        "router_logits": logits,
        "router_probs": probs,
        "selected_experts": selected.astype(np.int64),
        "routing_weights": scores,
        "expert_output": expert_out.astype(np.float32),
        "shared_output": shared_out.astype(np.float32),
        "shared_gate": shared_gate_sig.astype(np.float32),
        "shared_gated_output": shared_gated.astype(np.float32),
        "output": total.reshape(B, T, H).astype(np.float32),
    }, min_gap


def build_moe_fixture():
    seed = 0x30E
    rng = np.random.default_rng(seed)
    cfg = {
        "hidden_size": 8,
        "num_experts": 6,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 6,
        "shared_expert_intermediate_size": 5,
        "hidden_act": "silu",
        "norm_topk_prob": True,
    }
    H, E, topk, inter, sinter = (
        cfg["hidden_size"], cfg["num_experts"], cfg["num_experts_per_tok"],
        cfg["moe_intermediate_size"], cfg["shared_expert_intermediate_size"],
    )
    weights = {
        "gate.weight": _randn(rng, (E, H), 0.35),
        "experts.gate_up_proj": _randn(rng, (E, 2 * inter, H), 0.25),
        "experts.down_proj": _randn(rng, (E, H, inter), 0.25),
        "shared_expert.gate_proj.weight": _randn(rng, (sinter, H), 0.25),
        "shared_expert.up_proj.weight": _randn(rng, (sinter, H), 0.25),
        "shared_expert.down_proj.weight": _randn(rng, (H, sinter), 0.25),
        "shared_expert_gate.weight": _randn(rng, (1, H), 0.25),
    }
    T = 3
    hidden = _randn(rng, (1, T, H), 0.8)
    res, min_gap = _moe_forward(hidden, weights, cfg)
    out = _fixture_header(
        "moe", seed, cfg,
        "Pinned Qwen4MoeTextSparseMoeBlock: softmax top-k router with top-k renormalization, routed experts, shared expert and sigmoid shared gate.",
    )
    out.update({
        "shapes": {
            "hidden_states": [1, T, H],
            "router_logits": [T, E],
            "selected_experts": [T, topk],
            "routing_weights": [T, topk],
            "output": [1, T, H],
        },
        "weights": weights,
        "inputs": {"hidden_states": hidden},
        "expected": res,
        "checks": {
            "min_positive_router_probability_gap": min_gap,
            "topk_selection": "numpy argsort descending stable == torch.topk on tie-free rows; no tie at cutoff",
            "norm_topk_prob": True,
            "shared_gate": "sigmoid(shared_expert_gate(x))",
        },
    })
    return out



# ---------------------------------------------------------------------------
# Complete tiny hybrid model (I01)
# ---------------------------------------------------------------------------
def _model_hc_weights(rng, hc_dim, lowrank, hc, with_block):
    w = {
        "hc_norm.weight": _randn(rng, (hc_dim,), 0.10),
        "input_mix_weight_down.weight": _randn(rng, (lowrank, hc_dim), 0.22),
        "input_mix_weight_up.weight": _randn(rng, (hc_dim, lowrank), 0.22),
    }
    if with_block:
        w["block_inject_weight.weight"] = _randn(rng, (hc, hc_dim), 0.22)
    return w


def _model_reference_configs(cfg):
    H = int(cfg["n_embd"])
    return {
        "gdn": {
            "hidden_size": H,
            "linear_num_key_heads": int(cfg["linear_key_heads"]),
            "linear_num_value_heads": int(cfg["linear_value_heads"]),
            "linear_key_head_dim": int(cfg["linear_key_head_dim"]),
            "linear_value_head_dim": int(cfg["linear_value_head_dim"]),
            "linear_conv_kernel_dim": int(cfg["linear_conv_kernel"]),
            "rms_norm_eps": float(cfg["rms_eps"]),
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
        },
        "qsa": {
            "hidden_size": H,
            "num_attention_heads": int(cfg["head_count"]),
            "num_key_value_heads": int(cfg["head_count_kv"]),
            "head_dim": int(cfg["head_dim"]),
            "partial_rotary_factor": float(cfg["rope_dim"]) / float(cfg["head_dim"]),
            "rope_theta": float(cfg["rope_theta"]),
            "rms_norm_eps": float(cfg["rms_eps"]),
            "indexer_n_heads": int(cfg["indexer_heads"]),
            "indexer_kv_heads": int(cfg["indexer_kv_heads"]),
            "indexer_head_dim": int(cfg["indexer_head_dim"]),
            "indexer_compress_ratio": int(cfg["indexer_compress_ratio"]),
            "indexer_budget": int(cfg["indexer_top_k"]),
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
        },
        "hc": {
            "hidden_size": H,
            "hc_count": int(cfg["hc_count"]),
            "hc_lowrank": int(cfg["hc_lowrank"]),
            "rms_norm_eps": float(cfg["rms_eps"]),
        },
        "ple": {
            "hidden_size": H,
            "hc_count": int(cfg["hc_count"]),
            "ple_embed_dim": int(cfg["ple_embed_dim"]),
            "ple_conv_kernel_size": int(cfg["ple_conv_kernel"]),
            "ngram_size": int(cfg["ngram_size"]),
            "heads_per_ngram": int(cfg["heads_per_ngram"]),
            "eos_token_id": int(cfg["ple_eos_token_id"]),
            "rms_norm_eps": float(cfg["rms_eps"]),
            "layer_multipliers": [int(x) for x in cfg["ple_multipliers"]],
            "head_vocab_sizes": [int(x) for x in cfg["ple_vocab_sizes"]],
            "head_offsets": [int(x) for x in cfg["ple_offsets"]],
        },
        "moe": {
            "hidden_size": H,
            "num_experts": int(cfg["expert_count"]),
            "num_experts_per_tok": int(cfg["expert_used_count"]),
            "moe_intermediate_size": int(cfg["expert_ff_exp"]),
            "shared_expert_intermediate_size": int(cfg["expert_ff_shexp"]),
            "hidden_act": "silu",
            "norm_topk_prob": True,
        },
    }


def _qwen4_model_forward(tokens, weights, table, cfg):
    """Independent FP32 complete tiny Qwen4 forward (text-only, causal)."""
    ref = _model_reference_configs(cfg)
    tokens = np.asarray(tokens, dtype=np.int64)
    B, T = tokens.shape
    H = int(cfg["n_embd"])
    hc = int(cfg["hc_count"])
    hc_dim = hc * H
    positions = np.broadcast_to(np.arange(T, dtype=np.int64)[None, :], (B, T))
    embed = _f32(weights["token_embd.weight"])[tokens]  # [B,T,H]
    # torch repeat(1, 1, hc_count) repeats the hidden dimension hc times.
    hyper = np.tile(embed, (1, 1, hc)).astype(np.float32)
    eos_ctx = np.full((B, int(cfg["ngram_size"]) - 1), int(cfg["ple_eos_token_id"]), dtype=np.int64)
    traces = []
    for layer_idx in range(int(cfg["n_layers"])):
        lw = weights["layers"][layer_idx]
        tr = {"hyper_in": hyper.copy()}
        if "ple" in lw:
            ple = _ple_forward(hyper, tokens, table, lw["ple"], ref["ple"], previous_context=eos_ctx)
            tr["ple_output"] = ple["output"]
            tr["ple_ngram_ids"] = ple["ngram_ids"]
            hyper = (hyper + ple["output"]).astype(np.float32)
            tr["hyper_after_ple"] = hyper.copy()
        attn_hc = _gated_residual(hyper, lw["attn_hyper_connection"], ref["hc"], use_combine=True)
        if cfg["recurrent_layers"][layer_idx]:
            attn_res = _gdn_forward(attn_hc["mixed_input"], lw["attention"], ref["gdn"])
            attn_out = attn_res["output"]
        else:
            attn_res = _qsa_forward(attn_hc["mixed_input"], lw["attention"], ref["qsa"], positions=positions)
            attn_out = attn_res["block_output"]
            tr["selected_indices"] = attn_res["selected_indices"]
        tr["attn_mixed_input"] = attn_hc["mixed_input"]
        tr["attn_injection"] = attn_hc["injection_weights"]
        tr["attn_output"] = attn_out
        hyper_attn = _join_hc(attn_out, hyper, attn_hc["injection_weights"], ref["hc"])
        tr["hyper_after_attn"] = hyper_attn
        mlp_hc = _gated_residual(hyper_attn, lw["mlp_hyper_connection"], ref["hc"], use_combine=True)
        moe_res, min_gap = _moe_forward(mlp_hc["mixed_input"], lw["mlp"], ref["moe"])
        tr["mlp_mixed_input"] = mlp_hc["mixed_input"]
        tr["mlp_injection"] = mlp_hc["injection_weights"]
        tr["mlp_output"] = moe_res["output"]
        tr["selected_experts"] = moe_res["selected_experts"]
        tr["routing_weights"] = moe_res["routing_weights"]
        tr["min_router_probability_gap"] = min_gap
        hyper_out = _join_hc(moe_res["output"], hyper_attn, mlp_hc["injection_weights"], ref["hc"])
        tr["hyper_out"] = hyper_out
        hyper = hyper_out
        traces.append(tr)
    final = _gated_residual(hyper, weights["hyper_connection_mixer"], ref["hc"], use_combine=False)
    final_hidden = final["mixed_input"]
    logits = _linear(final_hidden, weights["output.weight"])
    greedy = np.argmax(logits, axis=-1).astype(np.int64)
    return {
        "layer_outputs": np.stack([tr["hyper_out"] for tr in traces], axis=0),
        "final_hidden": final_hidden,
        "logits": logits,
        "greedy_tokens": greedy,
        "traces": traces,
    }


def _model_summary(result):
    return {
        "layer_outputs": result["layer_outputs"],
        "final_hidden": result["final_hidden"],
        "logits": result["logits"],
        "greedy_tokens": result["greedy_tokens"],
    }


def build_model_fixture():
    seed = 0x1A01
    rng = np.random.default_rng(seed)
    H = 8
    hc = 2
    lr = 3
    hc_dim = hc * H
    V = 32
    ngram_size, heads_per_ngram = 3, 2
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ple_embed_dim = 8
    ple_head_dim = ple_embed_dim // ngram_heads
    ngram_base = 101
    divisor = 8
    seed_cfg = 12345
    sizes, offsets = [], []
    total = 0
    for head_idx in range(ngram_heads):
        size = _find_nth_prime_after(ngram_base - 1, head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    padded = math.ceil(total / divisor) * divisor
    multipliers = [int(x) for x in _build_layer_multipliers(V, ngram_size, 0, seed_cfg)]
    eos = 1
    cfg = {
        "n_layers": 2,
        "n_embd": H,
        "n_ctx_train": 32,
        "n_vocab": V,
        "head_count": 2,
        "head_count_kv": 1,
        "head_dim": 4,
        "q_dim": 8,
        "kv_dim": 4,
        "rope_dim": 2,
        "rope_sections": [1, 0, 0, 0],
        "rope_theta": 1000000.0,
        "rms_eps": 1e-6,
        "full_attention_interval": 2,
        "recurrent_layers": [True, False],
        "compress_ratios": [0, 2],
        "indexer_compress_ratio": 2,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_ff_exp": 4,
        "expert_ff_shexp": 4,
        "linear_key_heads": 1,
        "linear_value_heads": 2,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 2,
        "linear_conv_kernel": 3,
        "key_dim": 2,
        "value_dim": 4,
        "conv_dim": 8,
        "ssm_inner_size": 4,
        "ssm_group_count": 1,
        "ssm_time_step_rank": 2,
        "ssm_state_size": 2,
        "hc_count": hc,
        "hc_lowrank": lr,
        "hc_dim": hc_dim,
        "indexer_heads": 1,
        "indexer_head_dim": 2,
        "indexer_top_k": 2,
        "indexer_kv_heads": 1,
        "ple_layers": [1],
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ple_conv_kernel": 4,
        "ple_eos_token_id": eos,
        "ple_image_token_id": 2,
        "ple_head_dim": ple_head_dim,
        "ple_embed_dim": ple_embed_dim,
        "ple_offsets": offsets,
        "ple_vocab_sizes": sizes,
        "ple_multipliers": multipliers,
        "ple_padded_rows": padded,
        "file_type": 15,
    }
    table = _randn(rng, (padded, ple_head_dim), 0.35)
    weights = {
        "token_embd.weight": _randn(rng, (V, H), 0.40),
        "output.weight": _randn(rng, (V, H), 0.35),
        "hyper_connection_mixer": _model_hc_weights(rng, hc_dim, lr, hc, False),
    }
    layers = []
    for layer_idx in range(int(cfg["n_layers"])):
        lw = {
            "attn_hyper_connection": _model_hc_weights(rng, hc_dim, lr, hc, True),
            "mlp_hyper_connection": _model_hc_weights(rng, hc_dim, lr, hc, True),
        }
        if cfg["recurrent_layers"][layer_idx]:
            kh, vh = int(cfg["linear_key_heads"]), int(cfg["linear_value_heads"])
            kd, vd = int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
            key_dim, value_dim = kh * kd, vh * vd
            conv_dim = 2 * key_dim + value_dim
            lw["attention"] = {
                "in_proj_qkv.weight": _randn(rng, (conv_dim, H), 0.20),
                "in_proj_z.weight": _randn(rng, (value_dim, H), 0.20),
                "in_proj_b.weight": _randn(rng, (vh, H), 0.20),
                "in_proj_a.weight": _randn(rng, (vh, H), 0.20),
                "conv1d.weight": _randn(rng, (conv_dim, 1, int(cfg["linear_conv_kernel"])), 0.25),
                "dt_bias": _randn(rng, (vh,), 0.20),
                "A_log": np.log(rng.uniform(0.2, 4.0, size=(vh,))).astype(np.float32),
                "norm.weight": (1.0 + _randn(rng, (vd,), 0.10)).astype(np.float32),
                "out_proj.weight": _randn(rng, (H, value_dim), 0.20),
            }
        else:
            hq, hkv, hd = int(cfg["head_count"]), int(cfg["head_count_kv"]), int(cfg["head_dim"])
            idxh, idxd = int(cfg["indexer_heads"]), int(cfg["indexer_head_dim"])
            lw["attention"] = {
                "q_proj.weight": _randn(rng, (hq * hd * 2, H), 0.22),
                "k_proj.weight": _randn(rng, (hkv * hd, H), 0.22),
                "v_proj.weight": _randn(rng, (hkv * hd, H), 0.22),
                "o_proj.weight": _randn(rng, (H, hq * hd), 0.22),
                "q_norm.weight": _randn(rng, (hd,), 0.10),
                "k_norm.weight": _randn(rng, (hd,), 0.10),
                "indexer.index_qk_proj.weight": _randn(rng, ((idxh + int(cfg["indexer_kv_heads"])) * idxd, H), 0.25),
                "indexer.q_layernorm.weight": _randn(rng, (idxd,), 0.10),
                "indexer.k_layernorm.weight": _randn(rng, (idxd,), 0.10),
            }
        E, topk = int(cfg["expert_count"]), int(cfg["expert_used_count"])
        inter, sinter = int(cfg["expert_ff_exp"]), int(cfg["expert_ff_shexp"])
        lw["mlp"] = {
            "gate.weight": _randn(rng, (E, H), 0.35),
            "experts.gate_up_proj": _randn(rng, (E, 2 * inter, H), 0.25),
            "experts.down_proj": _randn(rng, (E, H, inter), 0.25),
            "shared_expert.gate_proj.weight": _randn(rng, (sinter, H), 0.25),
            "shared_expert.up_proj.weight": _randn(rng, (sinter, H), 0.25),
            "shared_expert.down_proj.weight": _randn(rng, (H, sinter), 0.25),
            "shared_expert_gate.weight": _randn(rng, (1, H), 0.25),
        }
        if layer_idx in cfg["ple_layers"]:
            lw["ple"] = {
                "key_proj.weight": _randn(rng, (hc_dim, ple_embed_dim), 0.25),
                "value_proj.weight": _randn(rng, (H, ple_embed_dim), 0.25),
                "norm_key.weight": _randn(rng, (hc_dim,), 0.10),
                "norm_query.weight": _randn(rng, (hc_dim,), 0.10),
                "norm_conv.weight": _randn(rng, (hc_dim,), 0.10),
                "conv1d.weight": _randn(rng, (hc_dim, 1, int(cfg["ple_conv_kernel"])), 0.25),
            }
        layers.append(lw)
    weights["layers"] = layers

    tokens_full = np.array([[4, 5, eos, 7, 8, 9, 3]], dtype=np.int64)
    prefix_len = 5
    tokens_prefix = tokens_full[:, :prefix_len]
    full = _qwen4_model_forward(tokens_full, weights, table, cfg)
    prefix = _qwen4_model_forward(tokens_prefix, weights, table, cfg)
    # Causal prefix consistency check.
    checks = {
        "prefix_vs_full_layer_outputs_max_abs": _max_abs(
            prefix["layer_outputs"], full["layer_outputs"][:, :, :prefix_len, :]
        ),
        "prefix_vs_full_final_hidden_max_abs": _max_abs(
            prefix["final_hidden"], full["final_hidden"][:, :prefix_len, :]
        ),
        "prefix_vs_full_logits_max_abs": _max_abs(
            prefix["logits"], full["logits"][:, :prefix_len, :]
        ),
        "prefix_greedy_matches_full": bool(
            np.array_equal(prefix["greedy_tokens"], full["greedy_tokens"][:, :prefix_len])
        ),
        "router_min_positive_probability_gap": min(
            tr["min_router_probability_gap"] for tr in full["traces"]
        ),
    }
    assert checks["prefix_vs_full_layer_outputs_max_abs"] < 1e-4, checks
    assert checks["prefix_vs_full_final_hidden_max_abs"] < 1e-4, checks
    assert checks["prefix_vs_full_logits_max_abs"] < 1e-4, checks
    assert checks["prefix_greedy_matches_full"], checks
    # QSA selection in the full layer must be causal (no future leakage).
    for layer_idx, tr in enumerate(full["traces"]):
        if "selected_indices" in tr:
            sel = np.asarray(tr["selected_indices"])[0]
            for t in range(sel.shape[0]):
                valid = [int(x) for x in sel[t] if x >= 0]
                assert all(x <= t for x in valid), (layer_idx, t, sel[t])
    out = _fixture_header(
        "model", seed, cfg,
        "Complete tiny Qwen4 hybrid model: 2 layers (linear GDN + full QSA), PLE on layer 1, hyper-connections, routed/shared MoE, final mixer and lm_head; independent FP32 forward.",
    )
    out.update({
        "shapes": {
            "tokens_full": [1, 7],
            "layer_outputs": [2, 1, 7, hc_dim],
            "logits": [1, 7, V],
            "table": [padded, ple_head_dim],
        },
        "table": table,
        "weights": weights,
        "inputs": {
            "tokens_full": tokens_full,
            "tokens_prefix": tokens_prefix,
            "prefix_length": prefix_len,
            "continuation_tokens": tokens_full[:, prefix_len:].T.tolist(),
        },
        "expected": {
            "full": _model_summary(full),
            "prefix": _model_summary(prefix),
        },
        "checks": checks,
    })
    return out


FIXTURE_BUILDERS = {
    "gdn": build_gdn_fixture,
    "qsa": build_qsa_fixture,
    "gated_residual": build_gated_residual_fixture,
    "ple": build_ple_fixture,
    "moe": build_moe_fixture,
    "model": build_model_fixture,
}


def _json_convert(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "iu":
            return obj.tolist()
        return np.asarray(obj, dtype=np.float32).tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _json_convert(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_convert(v) for v in obj]
    return obj


def generate_all(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, builder in FIXTURE_BUILDERS.items():
        fixture = _json_convert(builder())
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        results[name] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("docs/qwen4/fixtures"))
    args = ap.parse_args(argv)
    results = generate_all(args.out)
    for name, info in results.items():
        print(f"{name}: {info['path']} ({info['bytes']} bytes, sha256 {info['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
