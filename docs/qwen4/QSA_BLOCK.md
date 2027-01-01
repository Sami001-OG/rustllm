# Q07: Qwen Sparse Attention (QSA) + indexer block

Status: **Q07 complete — complete single-sequence FP32 QSA block implemented behind `rustllm-kernels` feature `qwen4-qsa`, verified against the Q03 `qsa` fixture at every prefix, group boundary, continuation step and reset, with zero heap allocations in prefill/decode/reset after state/workspace construction.**

Generation remains disabled; engine/model integration is still pending.

## API (`rustllm_kernels::qwen4_qsa`)

| Item | Purpose |
|---|---|
| `QsaBlockConfig` | hidden size, Q/KV heads, head dim, rotary dim, RoPE theta, RMS eps, indexer heads (1 shared key head), indexer head dim, group size, token budget, max sequence |
| `QsaBlockWeights<'a>` | Weight views: dense FP32 or quantized `q_proj`, `k_proj`, `v_proj`, `o_proj`, separate `indexer_q_proj`/`indexer_k_proj`, and F32 `q_norm`, `k_norm`, `indexer_q_norm`, `indexer_k_norm` |
| `QsaBlockState` | Persistent retained KV history `[max_seq, H_kv, D]` keys+values, completed indexer group summaries, raw tail keys and tail cos/sin; `reset()` clears in place |
| `QsaBlockWorkspace` | Preallocated scratch for max prefill tokens; no `[T, T]` or `[heads, T, T]` matrix |
| `QsaBlockStages<'a>` | `selected_indices [T, width]`, `output [T, hidden]`, plus last-token `query_rope`, `key_rope`, `value`, `gate`, `indexer_q`, selected-slot `attention_weights`, `attention_output` |
| `qsa_block_forward` | Processes consecutive tokens from `state.len()`, updates KV/indexer state, selects sparse positions, attends only over selected slots, applies output gate and projection; **no heap allocation** |

## Equations and order

Matches the pinned Transformers `Qwen4MoeTextAttention` / `Qwen4MoeTextQSAIndexer` and the Q03 fixture:

1. Token RoPE coefficients from text-only MRoPE (all grids identical): `inv_freq[i] = theta^(-2i/rotary_dim)`, `cos/sin = cat([cos,cos])`/`sin` duplicated halves. Qwen4 real: `head_dim=256`, `partial_rotary_factor=0.25` → `rotary_dim=64`, `theta=1e7`.
2. Q projection is shaped `[heads, 2*head_dim]` per token: first `D` rows per head are query, next `D` rows are gate. `q_norm`/`k_norm` are zero-centred RMSNorm (`1 + weight`), then partial two-half RoPE on the first `rotary_dim` elements. Gate is the raw projection (not normalized), reshaped `[heads*D]`.
3. Append current RoPE'd key and value to full-history KV cache at position `t = state.len()`.
4. Indexer `qk_proj` splits `idx_heads*idx_dim` query rows and one shared key head (`idx_dim`). Indexer q is zero-centred RMSNorm + RoPE. Raw index key and token cos/sin are appended to the tail group; when `group_size` tokens accumulate, the group summary is `RMSNorm(mean(raw tail keys), k_layernorm) → partial RoPE(group first-slot cos/sin)`, appended to completed groups. The partial tail stores raw keys/coefficients for the next token.
5. Selection per query: score visible complete groups by `sum_relu(dot(indexer_q[h], group_key)) / sqrt(idx_dim)`, deterministic descending top-k with group budget `token_budget / group_size` (ties prefer lower group index). Expand selected groups to token ranks; append up to `group_size-1` tail ranks; pad unavailable slots with `-1`. Width = `token_budget + group_size - 1` (2051 for Qwen4).
6. Sparse attention: for each query head, attend only over the valid selected slots (`budget + tail`, max 2051 real) with stabilized FP32 softmax, using the grouped KV head `hq / (Hq/Hkv)`; no dense context² weight matrix is materialized. Multiply by sigmoid gate and apply `o_proj`.
7. State/workspace allocation happens only in `new`; `reset` and `forward` allocate nothing.

## State and workspace budget

Real Qwen4 full-attention layer at `max_seq = 2048`:

- retained KV history: `2048 * 2 * 256 * 2 * 4 = 8,388,608` bytes (**8 MiB** per layer/sequence; all history retained, not only selected tokens);
- indexer state: `512` group summaries × 128 dims + tail `4 × (128 + 2×64)` = 266,240 bytes (~260 KiB);
- total persistent state: `QsaBlockState::state_bytes()` = **8,654,848 bytes (~8.25 MiB)** per full-attention layer/sequence at 2K context (10 full layers ≈ 82.5 MiB before other runtime memory).

Workspace scratch is O(heads × selection_width) plus small projections; attention weights scratch is `[heads, selection_width]` (16 × 2051 × 4 = 131,264 bytes real), not `[heads, T, T]`. `selected_indices` scratch is `[max_tokens, width]` (prefill tokens only).

Tiny Q03 fixture (`max_seq=13`): state bytes 1024 = KV 832 + indexer 192; width 7; 4 candidate groups, 3 complete + 1 tail at 13 tokens.

## Verification

- `crates/kernels/tests/qsa_block.rs` loads `docs/qwen4/fixtures/qsa.json` and verifies:
  - full 13-token prefill: selected indices exact and block output within `1e-4` / cosine ≥ `0.9999`;
  - prefix-limited runs for every prefix length 1..=13: selected indices, `query_rope`, `key_rope`, `value`, `gate`, `indexer_q`, `attention_output`, block output, and dense reconstructed attention-weight rows match the fixture; unselected weights are zero;
  - group boundaries positions 3/4, 7/8, 11/12 and budget overflow rows (e.g. token 3 selects exactly 0..3; token 7 selects 4..7; token 11 selects 8..11; token 12 adds tail token 12) match;
  - independent single-token continuations after prefix lengths 10, 11, 12 match fixture rows and equal full-run rows (no future leakage; every selected index ≤ query position);
  - reset clears counters/state in place and reproduces the full run.
- `crates/kernels/tests/qsa_block_zero_alloc.rs` asserts **0 allocations** for prefill + reset + 4 incremental token/reset cycles after warmup.
- Existing QSA indexer reference tests (selection, compression, RoPE/norm, padding mapping) remain green.

Commands:

```sh
cargo test --locked -p rustllm-kernels --release --features gdn,qwen4-qsa
cargo clippy --locked -p rustllm-kernels --features gdn,qwen4-qsa --all-targets -- -D warnings
```

## Limitations / integration notes

- Single sequence, no padding, no packed-sequence jumps, no static-cache negative prefix. Q03 fixture and this kernel are no-padding; padding/packed support is deferred.
- Matrix weights accept dense FP32 or zero-copy `Qwen4LinearWeight` handles. Real Q4_K_M QSA weights (`attn_q/k/v/output` Q8_0, separate `indexer.q_proj/k_proj` BF16, F32 folded norms) are bound by `qwen4_split_weights` without per-token allocation (see [`QUANT_BINDING.md`](QUANT_BINDING.md)); quantized tolerance is separate from Q03 FP32 tolerance.
- Indexer q/k/group projections still use scalar nested loops and run sequentially per token; no SIMD/NEON optimization yet. Prefill indexer scoring is O(T × groups × indexer_heads × indexer_dim) time but stores only O(T × width) selection indices and O(heads × width) attention weights.
- State rollback/speculation, KV cache dtype conversion (F16/Q8), engine scheduling, and memory-budget planning remain Q11/I01 work.
- Default CLI features do not enable `qwen4-qsa`; default binary size unchanged. x86_64 binary size not remeasured locally.
