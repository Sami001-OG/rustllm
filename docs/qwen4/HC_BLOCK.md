# Q08: Qwen4 hyper-connections, residual joins and final mixer

Status: **Q08 complete — exact FP32 Qwen4 hyper-connection equations, both residual joins and the final mixer implemented behind `rustllm-kernels` feature `qwen4-hc`; verified against the Q03 `gated_residual` two-block fixture with zero allocations after workspace construction.**

Generation remains disabled; engine/model integration is still pending.

## API (`rustllm_kernels::qwen4_hc`)

| Item | Purpose |
|---|---|
| `Qwen4HcConfig` | `hidden_size`, `hc_count`, `hc_lowrank`, `rms_eps`; `hc_dim() = hc_count * hidden_size` |
| `Qwen4HcWeights<'a>` | Weight views: borrowed F32 `hc_norm` `[hc_dim]` (zero-centred), dense FP32 or zero-copy quantized `down` `[lowrank, hc_dim]`, `up` `[hc_dim, lowrank]`, optional `block_inject` `[hc_count, hc_dim]` |
| `Qwen4HcWorkspace` | Per-token scratch: `normed [hc_dim]`, `low [lowrank]`, `gate [hc_dim]`; reusable, no per-token allocation |
| `qwen4_hc_prepare` | Grouped norm, down/up mixing, optional injection weights; writes `mixed_out [T, hidden]`, optional `injection_out [T, hc]` and optional `normed_debug [T, hc_dim]` |
| `qwen4_hc_join` | Residual join `hyper_input + block_out * injection` across streams |
| `qwen4_hc_final_mix` | Final mixer (`block_inject = None`) returning `[T, hidden]` |

## Equations

Matches pinned `Qwen4MoeTextGatedResidual.forward` and `Qwen4MoeTextDecoderLayer.forward` (Transformers `312d00aa...`):

```text
normed = grouped_zero_centred_RMSNorm(hyper_input, group_size=hidden_size, eps) * (1 + hc_norm_weight)
low    = silu(input_mix_weight_down(normed) / hc_count)
mix    = sigmoid(input_mix_weight_up(low))                  # reshape [hc_count, hidden]
mixed  = mean_stream(mix * normed)                          # [hidden]
inject = 2 * sigmoid(block_inject_weight(normed) / hc_count)  # combine blocks only
joined = hyper_input + (block_out[:, None, :] * inject[:, :, None]).flatten_streams()
```

`qwen4_hc_join` operates on all tokens: `hyper_input/hyper_out [T, hc_dim]`, `block_out [T, hidden]`, `injection [T, hc_count]`. The final mixer uses the same norm/down/up/mix path with no block injection. No DeepSeek/other mixer is substituted.

## Fixture parity

`crates/kernels/tests/qwen4_hc_block.rs` loads `docs/qwen4/fixtures/gated_residual.json` and checks, within `fp32_max_abs <= 1e-4` / cosine `>= 0.9999`:

1. Attn HC `normed`, `mixed_input`, `injection_weights`; `attn_block_output`; `hyper_after_attn_join`.
2. MLP HC on the joined streams: `normed`, `mixed_input`, `injection_weights`; `mlp_block_output`; `hyper_after_mlp_join`.
3. Final mixer `normed`, `mixed_input == final_output`; `injection_weights` is null in the fixture; convenience `qwen4_hc_final_mix` yields the same output.

`crates/kernels/tests/qwen4_hc_zero_alloc.rs` asserts **0 allocations** for prepare (with/without debug output), join and final mixer after warmup/workspace construction.

Fixture dimensions: hidden 6, HC 4, lowrank 5, T=3; real Qwen4 dimensions hidden 2048, HC 4, lowrank 256, `hc_dim=8192`; FP32 workspace buffers `(8192 + 256 + 8192) * 4 = 66,560` bytes, plus `QuantScratch` for mixed-quant weights (`50,816` bytes at `max_cols=8192, batch=1` on AArch64), total scratch `117,376` bytes (test asserts this).

## Commands actually run

```sh
cargo test --locked -p rustllm-kernels --release --features gdn,qwen4-qsa,qwen4-hc
cargo clippy --locked -p rustllm-kernels --features gdn,qwen4-qsa,qwen4-hc --all-targets -- -D warnings
```

Outcome on 2026-12-31: library 31 tests passed; `gdn_block`, `gdn_block_zero_alloc`, `qsa_block`, `qsa_block_zero_alloc`, `qwen4_hc_block`, `qwen4_hc_zero_alloc` each 1 passed; feature Clippy clean; script tests 21 passed; default workspace tests and Clippy exit 0; default stripped AArch64 CLI 761,240 bytes unchanged (feature is off by default).

## Integration notes / remaining work

- Weights accept dense FP32 slices or zero-copy quantized `Qwen4LinearWeight` handles; real Q4_K_M HC tensors (merged Q8_0/BF16 fused down+inject plus F32 folded norms) are bound by `qwen4_split_weights` with fused-row splitting and norm un-folding, without per-token allocation (see [`QUANT_BINDING.md`](QUANT_BINDING.md)).
- `block_inject` is optional and validated only when injection output is requested; final mixer must pass `None`.
- Engine integration, PLE injection into hyper streams, hybrid state/rollback and budget accounting remain Q09–Q11/I01. Generation is disabled.
- x86_64 default binary size was not remeasured locally.
