# Q06: Gated DeltaNet block kernel

Status: **Q06 complete — complete FP32 Gated DeltaNet block implemented behind `rustllm-kernels` feature `gdn`, verified stage-by-stage against the regenerated Q03 fixture with zero allocations in prefill/decode/reset after workspace construction.**

Generation is still disabled; this is a block kernel, not engine/model integration.

## API (`rustllm_kernels::gdn`)

| Item | Purpose |
|---|---|
| `GdnBlockShape` | `hidden_size`, `num_k_heads`, `num_v_heads`, `key_dim`, `value_dim`, `conv_kernel`; validates grouping and computes `conv_dim`, `conv_state_len`, `recurrent_len`, `state_bytes` |
| `GdnBlockWeights<'a>` | Weight views: dense FP32 or zero-copy quantized `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`; borrowed F32 `conv1d` (`[conv_dim, conv_kernel]` row-major), `dt_bias`, `a_log`, `norm_weight` |
| `GdnBlockState` | Persistent per-layer/per-sequence FP32 recurrent state `[H_v, D_k, D_v]` plus raw convolution history `[conv_kernel - 1, conv_dim]`; `reset()` zeroes both |
| `GdnWorkspace` | Preallocated scratch for `max_tokens`; allocate once per prefill capacity and reuse for incremental decode |
| `GdnBlockStages<'a>` | Borrowed stage slices: `conv_output`, `beta`, `g`, `query`, `key`, `value`, `core_attn_output`, `normed_output`, `output` |
| `gdn_block_forward` | Runs projections → causal depthwise conv + SiLU → split/group-repeat/L2-normalize q/k → recurrence → sigmoid-gated RMSNorm → output projection; performs **no heap allocation** |

## Preprocessing order and layout

Matches the pinned Transformers `Qwen4MoeTextGatedDeltaNet.forward` and the Q03 `gdn` fixture:

1. `in_proj_qkv(x)`, `in_proj_z(x)`, `in_proj_b(x)`, `in_proj_a(x)` (output-major FP32 matrices).
2. `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`.
3. Depthwise causal convolution (`kernel = conv_kernel`, initial history zeros) with SiLU activation. The pre-conv raw `mixed_qkv` tail (last `K-1` rows) is kept in `GdnBlockState::conv_state` for incremental calls.
4. Split activated conv output into q / k / v. q and k are repeated across grouped value heads (`repeat_interleave`), L2-normalized with eps `1e-6`; q is scaled by `D_k^-0.5`.
5. Recurrent update per token/value head: decay state by `exp(g)`, compute `delta = beta*(v - kᵀS)`, update `S += k⊗delta`, output `qᵀS` into `core_attn_output`.
6. Gated RMSNorm per value head with `norm_weight` and **sigmoid** gate `z` (Qwen4 `output_gate_type = sigmoid`); variance uses eps `1e-6`.
7. Output projection `out_proj` to `[T, hidden_size]`.

Row-major stage layouts: `conv_output [T, conv_dim]`, `beta`/`g [T, H_v]`, `query`/`key [T, H_v, D_k]`, `value`/`core_attn_output [T, H_v, D_v]`, `normed_output [T, H_v*D_v]`, `output [T, hidden_size]`. State layouts: recurrent `[H_v, D_k, D_v]`, conv `[K-1, conv_dim]` with oldest row first (the Q03 fixture stores `[1, K-1, conv_dim]`).

## Memory accounting

For real Qwen4-35B-A3B dimensions (`hidden=2048`, `H_k=16`, `H_v=32`, `D_k=D_v=128`, `K=4`):

- recurrent state: `32 * 128 * 128 * 4 = 2,097,152` bytes = **2 MiB** per layer per sequence;
- convolution history: `(4-1) * (2*16*128 + 32*128) * 4 = 98,304` bytes = **96 KiB** per layer per sequence;
- total persistent state: **2,195,456 bytes (~2.094 MiB)** per linear layer per sequence. Across 30 linear layers this is ~62.85 MiB before PLE/attention/KV state, exceeding the earlier rough 60 MiB estimate because conv history adds 2.8125 MiB.

`GdnWorkspace::scratch_bytes()` reports prefill/decode scratch; size the workspace to the maximum tokens processed in one call (prefill chunk size, or 1 for pure incremental decode). Per-token allocation is zero; workspace construction is the only allocation.

## Verification

- `crates/kernels/tests/gdn_block.rs` loads `docs/qwen4/fixtures/gdn.json` and compares **every stage** plus `recurrent_state`/`conv_state` for: multi-token prefix (6 tokens), independent single-token continuation reusing state/workspace, full prefix+continuation run, and reset single-token run. All within fixture tolerance `fp32_max_abs <= 1e-4`, cosine `>= 0.9999`; discrete shapes/lengths exact.
- `crates/kernels/tests/gdn_block_zero_alloc.rs` installs a counting global allocator and asserts **0 allocations** for prefill + reset + 8 incremental tokens after warmup.
- Real-dimension state-byte assertions are in `gdn_block.rs` (`2,097,152` recurrent + `98,304` conv = `2,195,456`).
- Existing `gdn` unit tests (recurrent/chunk parity, Qwen4 dims) remain green.

Commands:

```sh
python3 scripts/qwen4_reference_fixtures.py --out docs/qwen4/fixtures   # after generator fix (see below)
python3 -m unittest discover -s scripts -p 'test_*.py' -q
cargo test --locked -p rustllm-kernels --release --features gdn,qwen4-qsa
cargo clippy --locked -p rustllm-kernels --features gdn,qwen4-qsa --all-targets -- -D warnings
```

## Fixture correction found during Q06

The initial Q03 GDN reference passed `np.ones(vd)` as the gated-norm weight and ignored the fixture's `weights["norm.weight"]`. The pinned Transformers `Qwen4MoeTextRMSNormGated` multiplies by `self.weight`; the generator was corrected to use `weights["norm.weight"]`, and `docs/qwen4/fixtures/gdn.json` was regenerated. New fixture: 104,426 bytes, sha256 `ee2764dc95919e8fe9b443d5bc6568f584ceeb174c39b1d09212cbc1f65d49d6` (old: 104,443 bytes). Other fixtures are byte-identical. The `0.108` `normed_output` divergence found before the fix was therefore a Q03 generator defect, not a Q06 kernel defect; after correction all stages match within tolerance.

## Integration notes / remaining work

- Matrix weights accept dense FP32 or zero-copy `Qwen4LinearWeight` quantized handles; vectors remain borrowed F32. Real Q4_K_M GDN tensors (`attn_qkv_gate` fused `[qkv|z]` Q8_0, `ssm_beta_alpha` fused `[beta|alpha]` BF16, `ssm_out` Q8_0, F32 conv/bias/A/norm) are bound by `qwen4_split_weights` without per-token allocation (see [`QUANT_BINDING.md`](QUANT_BINDING.md)); quantized tolerance is separate from Q03 FP32 tolerance.
- `output_gate_type` is fixed to sigmoid in this block (matches Qwen4 config); SiLU gated norm is not exposed.
- Engine integration, hybrid layer scheduling, state rollback/speculation and KV/state budgeting are Q11/I01 work. Generation remains disabled.
- Default CLI features do not enable `gdn`; default build size is unchanged. Feature builds (with `serde_json` dev-dependency for fixture tests) passed; default workspace tests/clippy are recorded in PROGRESS.
