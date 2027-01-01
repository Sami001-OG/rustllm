# Q10: Qwen4 routed and shared MoE experts

Status: **Q10 complete — Qwen4 MoE block implemented behind `rustllm-kernels/qwen4-moe`, verified against the Q03 `moe` fixture with direct, hot-cached and cache-disabled expert sources, and audited against the existing core router/cache/engine paths.**

Generation remains disabled; engine integration and Qwen4 config wiring are still Q11/I01.

## Audit of existing paths against Q02/Q03

| Existing code | Qwen4 fixture / Q02 layout finding | Evidence |
|---|---|---|
| `crates/core/src/moe.rs::route_token` | FP32 softmax, deterministic top-k (highest probability, lowest expert id on exact ties), optional top-k renormalization, optional weight scale. Qwen4 needs `MoeGating::Softmax`, `moe_norm_topk=true`, scale 1, no groups. Called on fixture router logits, its selected IDs are **exact** and weights match within tolerance. It clamps the normalization sum to the smallest F16 normal (`6.1035e-5`) like ggml; fixture sums are normal so no difference. | `qwen4_moe_cache` test asserts selected IDs and weights against fixture for all 3 tokens |
| `crates/core/src/model.rs::moe_weights` / `stacked_expert_info` | Router `ffn_gate_inp.weight` expects `[n_expert, n_embd]`; routed stacked experts expect `[n_embd, n_ff_exp, n_expert]` gate/up and `[n_ff_exp, n_embd, n_expert]` down; shared branch expects `ffn_gate_inp_shexp.weight` F32 `[n_embd]` (or `[n_embd,1]`), `ffn_gate/up_shexp` and `ffn_down_shexp`. All match Q02 inventory shapes for `qwen4exp` (`ffn_gate/up_exps [2048,512,256]`, `ffn_down_exps [512,2048,256]`, `ffn_gate_inp [2048,256]`, shared `[2048,512]`/`[512,2048]`, shared gate `[2048]`). | Code inspection + Q02 inventory; not yet wired to `Qwen4Config`/split loader |
| `crates/core/src/engine.rs::forward_moe_into_proj` | Routes all tokens before touching experts; builds unique selected list; routed expert path = gate+up SwiGLU then down, weighted sum via `axpy`; shared branch computes SwiGLU shared output and adds `sigmoid(dot(x, ffn_gate_inp_shexp)) * shared_out` to the routed output. This matches Qwen4 shared-expert gate semantics. No all-expert load is required for routing. | Code inspection; existing MoE tests + Q10 kernel fixture parity |
| `crates/core/src/moe_cache.rs::MoeHotCache` | Fixed preallocated cache of raw gate/up/down expert bytes; LFU/LRU admission; zero capacity disables caching (pure streaming). Q10 core test wraps it in a `Qwen4MoeExpertSource`, stores per-expert FP32 bytes, verifies cache hits on repeated expert 5 and exact output parity vs fixture/direct/disabled cache. | `qwen4_moe_cache` test |

No alias to Qwen2-MoE/Qwen3-MoE is introduced. Existing `ModelConfig::from_gguf` still rejects `qwen4exp` (Q05 behavior).

## New kernel (`crates/kernels/src/qwen4_moe.rs`, feature `qwen4-moe`)

| Item | Purpose |
|---|---|
| `Qwen4MoeConfig` | hidden 2048, 256 routed experts, top-8, routed/shared intermediate 512, `norm_topk_prob=true` for real Qwen4; validated generally |
| `Qwen4MoeWeights<'a>` | Dense FP32 or zero-copy quantized router `[E,H]`, shared gate/up/down; borrowed F32 shared gate input `[H]` |
| `Qwen4MoeExpertSource` | Trait `expert_ffn(expert, x, gate_scratch, up_scratch, out) -> bool`; called **only for selected expert ids**, allowing streaming/caching and preventing all-expert loading for routing |
| `DenseExpertWeights<'a>` | FP32 direct source: gate/up `[E, inter, H]`, down `[E, H, inter]` in GGUF/HF output-major layout; only the requested expert slice is touched |
| `Qwen4MoeWorkspace` | Preallocated scratch for `max_tokens`: logits, probs, selected IDs, weights, expert/shared outputs, token scratch; no per-token allocation |
| `Qwen4MoeStages<'a>` | Borrowed `router_logits`, `router_probs`, `selected_experts`, `routing_weights`, `expert_output`, `shared_output`, `shared_gate`, `shared_gated_output`, `output` |
| `qwen4_moe_forward` | Complete routed + shared block forward |

### Exact computation

1. `router_logits[t] = x[t] @ router^T`; store raw logits; float32 softmax into probabilities.
2. Top-k selection: deterministic descending probability, lower expert id on exact ties (matches pinned `torch.topk` on the tie-free fixture and stable selection); renormalize selected weights to sum 1 when `norm_topk_prob` (Qwen4 true).
3. Shared expert: `shared_hidden = silu(shared_gate(x)) * shared_up(x)`; `shared_out = shared_down(shared_hidden)`; `alpha = sigmoid(dot(x, shared_gate_inp))`; `shared_gated = alpha * shared_out`.
4. Routed experts: for each token and each selected slot, request `expert_ffn(expert, x, ...)` from the source; `expert_out[t] += routing_weight * expert_ffn_output`. Scratch buffers hold the SwiGLU intermediate.
5. `output[t] = expert_out[t] + shared_gated[t]`.

No allocation occurs in `qwen4_moe_forward` after workspace construction. Real-dimension workspace/scratch sizes are reported by `Qwen4MoeWorkspace::scratch_bytes()`.

## Verification

- `crates/kernels/tests/qwen4_moe_block.rs` loads `docs/qwen4/fixtures/moe.json` and compares:
  - `selected_experts` exactly (`[[2,5],[5,3],[1,5]]`), routing weights sum to 1, no duplicate expert per token;
  - router logits/probs, routing weights, `expert_output`, `shared_output`, `shared_gate`, `shared_gated_output` and final `output` within fixture `fp32_max_abs <= 1e-4` / cosine `>= 0.9999`;
  - empty call no-op; real dimensions config validation.
- `crates/kernels/tests/qwen4_moe_zero_alloc.rs` asserts **0 allocations** across four measured forward calls after warmup.
- `crates/core/tests/qwen4_moe_cache.rs`:
  - runs existing `moe::route_token` on fixture router logits and verifies selected IDs exact / weights match;
  - runs Qwen4 block with `DenseExpertWeights` (no cache), `MoeHotCache` capacity 6 (raw byte cache; asserts `hits > 0` for repeated expert 5 and output equals fixture/direct within 1e-6), and cache capacity 0 (disabled/streaming; matches fixture, zero hits);
  - verifies shared/expert/final outputs against fixture in all modes.

Commands run:

```sh
cargo test --locked -p rustllm-kernels --release --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple,qwen4-moe
cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_moe_cache
cargo clippy --locked -p rustllm-kernels --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple,qwen4-moe --all-targets -- -D warnings
cargo clippy --locked -p rustllm-core --features qwen4 --all-targets -- -D warnings
```

Observed: `qwen4_moe_block` 1 passed, `qwen4_moe_zero_alloc` 1 passed, `qwen4_moe_cache` 1 passed, all other feature tests/unit tests remain green; feature Clippy clean.

## Limitations / remaining work

- Kernel weights accept dense FP32 or zero-copy quantized linear handles; F32 `shared_gate_inp` stays borrowed. Real Q4_K_M routed experts (Q4_K, 120 tensors) are bound through `Qwen4QuantExperts`, a streaming `Qwen4MoeExpertSource` that slices only selected experts and reuses preallocated `QuantScratch`; shared experts are Q8_0 and router/shared gate F32 (see [`QUANT_BINDING.md`](QUANT_BINDING.md)). Quantized tolerance is separate.
- Existing engine `forward_moe_into_proj` already matches Qwen4 shared gate and router semantics structurally, but it is driven by `ModelConfig`/`GgufFile` and is not yet connected to `Qwen4Config`/`SplitGguf`; Q11/I01 must add hybrid Qwen4 model execution and memory planning.
- Cache test uses raw FP32 expert bytes (576 B/expert fixture); real cache slot sizing for Q4_K experts (`gate+up+down` byte sizes) remains Q11/I05 tuning.
- Generation remains disabled. Default CLI binaries do not enable `qwen4-moe`/`qwen4`; default size unchanged (761,240 B local AArch64, x86_64 not remeasured locally).
