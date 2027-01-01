# I03 prerequisite: mixed-quant Qwen4 split-GGUF binding

Status: **DONE — Qwen4 Q4_K_M tensor binding (`Qwen4SplitWeights` / `Qwen4QuantExperts`) is implemented behind the single opt-in `rustllm-core/qwen4` feature and verified on a synthetic quantized split-GGUF fixture against an equivalent fully dequantized FP32 model within a predeclared quantized tolerance, with a zero-allocation forward/sampling harness and explicit layout/split error tests.**

Real Qwen4-35B-A3B weights are **not** downloaded or executed locally. I02/I03 real-checkpoint execution remains **BLOCKED: infrastructure**. Opt-in CLI `run`/`logits` wiring over this binding is implemented separately and verified on a synthetic split fixture ([`CLI_WIRING.md`](CLI_WIRING.md)); this task makes no real-model parity, tokenizer, or speed claim.

## Bound tensors and layouts

`crates/core/src/qwen4_split_weights.rs` validates the full Qwen4 layout with the Q05 validator and binds every tensor zero-copy from `SplitGguf` mappings. Linear weights are `Qwen4LinearWeight` views:

- `F32(&[f32])`: borrowed dense slice;
- `Quant(MatWeight)`: borrowed raw GGUF bytes executed through the existing `rustllm_kernels::matvec` kernel for Q8_0, Q4_K, or the BF16 dequant-row fallback.

Each Qwen4 block workspace owns one small single-threaded `ComputeContext` and `QuantScratch` (`QuantScratch::bytes_for` matches its allocation exactly). No per-token allocation occurs in any linear projection.

| Qwen4 tensor family | Bound form |
|---|---|
| `token_embd.weight`, `output.weight` | Q8_0 `MatWeight`; token rows are dequantized one at a time into a preallocated scratch row, output uses quantized `matvec` |
| GDN `attn_qkv_gate.weight` (Q8_0) | split by row into `in_proj_qkv` (first `conv_dim = 2*key_dim + value_dim` rows) and `in_proj_z` (last `value_dim` rows) |
| GDN `ssm_beta_alpha.weight` (BF16) | split by row into `in_proj_b` (first `num_v_heads`) and `in_proj_a` (last `num_v_heads`) |
| GDN `ssm_out.weight` (Q8_0) | `out_proj` quantized matrix |
| GDN `ssm_conv1d.weight`, `ssm_a`, `ssm_dt.bias`, `ssm_norm.weight` | borrowed F32; `ssm_norm.weight` is a direct gated-RMSNorm gain and is **not** un-folded |
| QSA `attn_q.weight`, `attn_k.weight`, `attn_v.weight`, `attn_output.weight` (Q8_0) | quantized matrices |
| QSA `indexer.q_proj.weight`, `indexer.k_proj.weight` (BF16) | separate quantized matrices (the Q07 kernel now accepts separate indexer q/k projections; the old fused fixture tensor is split by rows in test loaders) |
| HC `hc_{attn,ffn}_down_inject.weight` (Q8_0/BF16) | split by row into `down` (`hc_lowrank` rows) and `block_inject` (`hc_count` rows) |
| HC `hc_{attn,ffn}_up.weight`, `output_hc_down.weight`, `output_hc_up.weight` (Q8_0/BF16) | quantized matrices |
| MoE `ffn_gate_inp.weight` (F32), `ffn_gate_inp_shexp.weight` (F32) | borrowed F32 |
| MoE `ffn_gate_shexp`/`ffn_up_shexp`/`ffn_down_shexp` (Q8_0) | quantized shared-expert matrices |
| Routed experts `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` (Q4_K) | `Qwen4QuantExperts<'a>` streaming bank; only selected expert row slices are passed to Q4_K `matvec` |
| PLE `ple_key`/`ple_value` (Q8_0) | quantized matrices |
| PLE `ple_conv1d.weight` (BF16) | `Qwen4VectorWeight::BF16`, read on demand as exact BF16→F32 values |
| PLE `per_layer_token_embd.weight` (IQ4_NL) | `Qwen4PleTable`, row-by-row IQ4_NL dequantization from its owning shard, no scan |

Fused-row order and tensor interpretation were checked against the pinned llama.cpp conversion build `d6affb538d63b02a8d7166b8a0ff3a1add18d522`: `conversion/qwen4exp.py` `_SHARED_INPUT_MERGES` (merged tuples `(HC_ATTN_DOWN_INJECT, (HC_ATTN_DOWN, HC_ATTN_INJECT))`, `(HC_FFN_DOWN_INJECT, ...)`, `(ATTN_QKV_GATE, (ATTN_QKV, ATTN_GATE))`, `(SSM_BETA_ALPHA_CAT, (SSM_BETA, SSM_ALPHA))`) and `src/models/qwen4exp.cpp` (`build_qkvz`, `build_hc_mix`, `gc`/`build_qwen4exp` tensor views). No model weights were downloaded.

### Folded RMSNorm convention

The pinned Transformers `Qwen4MoeTextRMSNorm` computes with `1.0 + weight` (modeling file at commit `312d00aad03056da5ae56c1302b5db594b92e711`, line 90). The llama.cpp converter (`conversion/qwen.py`, `Qwen3NextModel.modify_tensors`, and `conversion/qwen4exp.py` for PLE/indexer norms) stores those gains as `1 + weight`; llama.cpp applies them without another `+1` (and comments in `qwen4exp.cpp` `build_hc_mix`: “the converter folded each gamma to (1 + w)”). rustllm's kernels use the zero-centred convention `1 + stored_weight`, so the binding subtracts `1.0` from the GGUF F32 values for:

- `output_hc_norm.weight`, per-layer `hc_attn_norm.weight`, `hc_ffn_norm.weight`;
- QSA `attn_q_norm.weight`, `attn_k_norm.weight`, `indexer.q_norm.weight`, `indexer.k_norm.weight`;
- PLE `ple_norm_key.weight`, `ple_norm_query.weight`, `ple_norm_conv.weight`.

`ssm_norm.weight` is excluded (gated RMSNorm direct gain) and stays unchanged. The synthetic fixture deliberately stores folded `1 + w` norms and tests both the binding and the equivalent-FP32 reference through the same convention, so omitting the un-fold would fail parity.

## Selected-expert and table streaming

- `Qwen4QuantExperts` validates that all three routed-expert tensors are Q4_K with exact `experts * per_expert_bytes` lengths and keeps only borrowed slices. `expert_ffn` slices the selected expert, builds `MatWeight`s for gate/up (`[inter, hidden]`) and down (`[hidden, inter]`), and runs `matvec` into preallocated scratch. `expert_ffn_batch` groups all tokens in a prefill chunk that selected the same expert and runs gate/up/down through batched `matmul_multi` using the MoE workspace's preallocated `QuantScratch`; per-expert `AtomicU64` call counters increment by the number of token-expert evaluations and are exposed through `Qwen4SplitWeights::expert_calls` / `total_expert_calls`.
- Binding performs zero expert calls and zero PLE table row reads.
- A full 6-token forward calls exactly `6 * top_k` (12 for the synthetic top-2 model) routed expert FFNs per layer, not `6 * num_experts`; unselected experts can remain at 0.
- PLE uses `Qwen4PleTable` with its `rows_read` counter; only n-gram rows selected by the kernel are read (4 rows per token for the synthetic 3-gram/2-heads-per-gram config), never all 512 synthetic rows.

## Synthetic quantized fixture

`crates/core/tests/common/qwen4_quant.rs` deterministically generates a two-shard GGUF at test runtime (shard 0 metadata-only, shard 1 all tensors), mirroring the pinned shard-0 metadata-only layout. It is **not** committed as binary storage and is not a substitute for the real checkpoint.

- Config: 2 layers (layer 0 linear GDN, layer 1 full QSA + PLE), hidden 256, vocab 128, context 64, HC 2 streams/lowrank 32 (`hc_dim=512`), indexer heads 1/kv 1/head dim 8/compress ratio 2/top-k 4, GDN key heads 4/value heads 8/dims 4/conv kernel 4 (`key_dim=16`, `value_dim=32`, `conv_dim=64`), 4 routed experts top-2 (intermediate 256), shared intermediate 32, PLE layer 1 with 3-gram/2 heads per n-gram/head dim 64/padded rows 512.
- 57 tensors using all five required types: Q4_K (routed experts), Q8_0 (embeddings/output/dense projections/shared expert), BF16 (HC ffn, indexer q/k, PLE conv), F32 (router, vectors, folded/direct norms), IQ4_NL (512×64 PLE table). Fused tensors are encoded in the same merged row orders as the real converter.
- Tokens `[4, 5, 1, 7, 8, 3]`, prefix 4 (includes PLE EOS token id 1 and QSA compression boundaries).

## Verification

Commands actually run:

```sh
cargo test --locked -p rustllm-kernels --release --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple,qwen4-moe
cargo test --locked -p rustllm-core --release --features qwen4
cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_quant_model --test qwen4_quant_model_alloc
cargo clippy --locked -p rustllm-kernels --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple,qwen4-moe --all-targets -- -D warnings
cargo clippy --locked -p rustllm-core --features qwen4 --all-targets -- -D warnings
cargo test --locked --workspace --release
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo build --locked --release -p rustllm-cli --bin rustllm
```

Outcomes (recorded on 2027-01-01):

- Kernel feature suite: EXIT=0; library 31 unit tests plus every GDN/QSA/HC/PLE/MoE block, zero-allocation and allocation-prediction integration test passed. `qwen4_hc_block` updated for the added `QuantScratch` accounting.
- Core `qwen4` suite: EXIT=0; existing I01/Q05/Q09/Q10/Q11 tests and the two new quant tests pass (33 library tests plus all integration tests; `qwen4_quant_model` 2 passed; `qwen4_quant_model_alloc` harness=false passed).
- `qwen4_quant_model` (2 tests):
  - layout summary 57 tensors; binding table shard 1 / 512 rows / head dim 64; zero table rows read and zero expert calls at bind time;
  - `predeclared tolerance`: `QUANT_MAX_ABS = 0.035`, `QUANT_COS_MIN = 0.9997` against the equivalent dequantized FP32 model (per-layer hyper traces and logits). Observed maxima on the recorded run: layer 0 `max_abs=5.61291e-3`, cosine `0.999952423`; layer 1 `max_abs=1.8376708e-2`, cosine `0.999893108`; logits `max_abs=2.3363262e-2`, cosine `0.999922859`; greedy tokens matched;
  - split prefill `[2,2]` + incremental `[1,1]`, prefix run and reset/re-prefix matched the single-chunk quantized run exactly (`max_abs=0`, cosine `1.0`); prefix rows matched full-run prefix rows exactly;
  - after full + split + prefix + reset-prefix (20 tokens), each layer had exactly `20*2 = 40` routed expert FFN evaluations, individual expert call counts never exceeded 20, and the PLE table had exactly `20*4 = 80` row reads;
  - error test rejects wrong tensor type (token embeddings BF16), wrong shape (shared gate rows 31), unsupported type (token embeddings Q4_0), bad split metadata/order (explicit open with only shard 0 -> `GgufError::MissingShard { expected: 2, actual: 1 }`; reversed shard order -> `GgufError::SplitMismatch`; missing sibling discovery via `open_first` -> `MissingShard`), and direct `Qwen4QuantExperts::new` with non-Q4_K gate type.
- `qwen4_quant_model_alloc` (harness=false, global counting allocator): after binding/model/runtime/scratch construction and warmup, full prefill + greedy sampling, reset + split prefill + incremental decode + sampling, prefix/reset-prefix, and invariants performed **0 heap allocations**; counters reached `26*2=52` expert FFNs per layer and `26*4=104` PLE table row reads (warmup 6 + measured 20 tokens).
- Feature clippy kernels/core: EXIT=0 with `-D warnings`.
- Default features: `cargo test --locked --workspace --release` EXIT=0 (no FAILED lines); `cargo clippy --locked --workspace --all-targets -- -D warnings` EXIT=0; `cargo build --locked --release -p rustllm-cli --bin rustllm` EXIT=0 with `target/release/rustllm` **761,352 bytes** (AArch64, limit 920,000, unchanged; x86_64 size not remeasured locally). Python script tests 34 OK and bench tests OK unchanged.

## Memory behaviour and remaining work

- All large weights (Q4_K/Q8_0/BF16 matrices, F32 tensors, Q4_K experts, IQ4_NL table) remain borrowed from split shard mappings. Binding copies only adjusted norm vectors (about 2.65 MiB at real Qwen4 dimensions: `2,783,232` bytes), per-layer expert scratch/call counters (~0.56 MiB for 40 layers at real dimensions) and creates small block scratch in the runtime/model; no 10+ GiB dense or 120 GiB all-expert FP32 expansion exists.
- Real Q4_K_M remains 30.64 GiB on disk and is not fetched. Full real-model parity with pinned Transformers, real tokenizer IDs, hosted fixed-RAM behavior, GPU offload and rollback/speculation remain blocked or out of scope for this prerequisite; experimental opt-in CLI wiring on a synthetic split fixture is recorded in [`CLI_WIRING.md`](CLI_WIRING.md). Prefill projections across GDN/QSA/PLE/HC/MoE and Q4_K routed experts are now batched across prefill tokens via `matvec_batch`/`matmul_multi` (sequential per-token recurrent/attention state updates and the output head remain); multi-threading and further fusion remain follow-up work.
- Hosted I02 remains **BLOCKED: infrastructure**; D02+ DeepSeek full-model validation remains **BLOCKED: storage/infrastructure**.
