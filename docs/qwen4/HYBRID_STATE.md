# Q11: Qwen4 hybrid sequence state and memory planning

Status: **Q11 complete — per-layer hybrid state, shared reusable workspaces, exact allocation-size prediction, prompt splitting/reset/independent-session checks, explicit rollback/GPU/speculation rejection, and CPU memory planning exist behind `rustllm-core/qwen4`.**

Generation remains disabled; full model weights, logits and the tiny complete-model wiring are I01 work.

## What was added

| File | Q11 addition |
|---|---|
| `crates/core/src/kv_cache.rs` | `Qwen4LayerState::{Linear(GdnBlockState), Full(QsaBlockState)}` and `Qwen4HybridState`: one linear state per GDN layer, one KV/indexer state per full QSA layer, and `PleState` per PLE layer. `new`, `payload_bytes`, `allocation_bytes`, `heap_bytes`, `reset`, `begin_chunk`, `finish_chunk`, `validate_invariants`, state accessors and explicit `truncate` rejection. |
| `crates/core/src/scratch.rs` | `Qwen4Scratch`: one `GdnWorkspace`, one `QsaBlockWorkspace`, one `PleWorkspace`, one `Qwen4HcWorkspace` and one `Qwen4MoeWorkspace`, each reused across all layers of its type, plus batch-resident residual-stream buffers (`hyper`, `ple_out`, `mixed`, `block_out`, `injection`). `workspace_bytes`, `residual_stream_bytes`, `allocation_bytes`, `scratch_bytes`. |
| `crates/core/src/engine.rs` | `Qwen4RuntimeState { sequence: Qwen4HybridState, scratch: Qwen4Scratch }` with exact `allocation_bytes`, `begin_chunk`/`finish_chunk` batch+context validation, `reset`, and explicitly rejected `truncate`/`rollback_to`. `validate_qwen4_execution_path` rejects an active GPU backend, `GpuLayersMode::Fixed(n>0)`, and speculative decoding. |
| `crates/core/src/budget.rs` | `Qwen4MemoryInputs`, `Qwen4MemoryPlan`, `plan_qwen4_memory`, `QWEN4_PAGE_BYTES = 4096`. Accounts for every requested category, validates per-shard hot pages, caps context to training context, reports budget fit, and rejects GPU/speculative paths. |
| `crates/core/src/qwen4_shapes.rs` | Validated conversion from `Qwen4Config` to the block-kernel configs and shared `max_seq`/prefill-batch validation (`prefill_batch` normalized to `1..=128`, matching the generic engine). |
| Kernel helpers | `GdnBlockState::allocation_bytes`, `GdnWorkspace::allocation_bytes`, `QsaBlockState::allocation_bytes` + state read accessors, `QsaBlockWorkspace::allocation_bytes` (exact f32/usize/bool/i32 accounting), `PleShape` + `PleState::new_shape`/`PleWorkspace::new_shape` + `allocation_bytes_shape` (construct state/workspace without cloning metadata tables), plus allocation-size helpers for HC/MoE workspaces. |

Kernel `PleState` now stores only the scalar EOS id plus the two state vectors; `PleWorkspace` stores only scalar shape geometry, so no cloned `PleConfig` vectors are hidden in state/workspace allocations. Existing fixture/zero-allocation tests were updated to the borrowed `&PleConfig` constructors and still pass.

## Memory accounting

Let `B = normalized prefill_batch`, `C = planned context` (capped to `n_ctx_train`), `L_lin`/`L_full`/`L_ple` the counts of linear/full/PLE layers. All predicted sizes use the same checked formulas as the allocation methods:

* **Recurrent state**: `L_lin * H_v * D_k * D_v * 4` (GDN recurrent state).
* **Convolution state**: `L_lin * (K-1) * (2*key_dim + value_dim) * 4` (GDN convolution history).
* **KV/index summaries**: per full layer, retained KV `C * H_kv * D * 2 * 4` plus indexer state `(ceil(C/group)*idx_dim + group*(idx_dim + 2*rotary_dim))*4`.
* **PLE history/state**: per PLE layer, token context `(ngram_size-1)*4` plus short-convolution history `(ple_conv_kernel-1)*ngram_size*hc_dim*4`.
* **Residual streams**: `B * (2*hc_dim + 2*hidden + hc_count) * 4` for hyper + PLE output + mixed + block output + injection buffers.
* **Shared workspaces**: one GDN, QSA, PLE, HC and MoE workspace at batch `B` (independent of layer count).
* **Tokenizer**: caller-supplied `tokenizer_bytes` included in the total (use a measured tokenizer heap size or conservative estimate in I01/CLI).
* **Runtime**: logits `vocab*4` + sampling scratch `vocab*12 + 2048*4` + 2 MiB worker/allocator overhead.
* **Active weights**: caller-supplied `active_weight_bytes` (base/resident tensors and selected expert rows/buffers).
* **Per-shard mapped hot pages**: per-shard `shard_hot_bytes` rounded up to 4096-byte pages, validated against the shard's page-rounded file size; shard file sizes are also summed as `model_file_bytes` for storage reporting, not resident RAM.
* **State container overhead**: `state_payload_bytes` is the persistent payload; `state_allocation_bytes` additionally includes the small owning `Vec` containers and is what the allocation harness measures.

### Pinned Qwen4-35B-A3B dimensions (Q4_K_M inventory)

At context 2048 and prefill batch 32:

| Category | Bytes |
|---|---:|
| 30 GDN layers: recurrent state | 62,914,560
| 30 GDN layers: convolution state | 2,949,120
| 10 QSA layers: retained KV history | 83,886,080
| 10 QSA layers: indexer group + tail summaries | 2,662,400
| 1 PLE layer: token history + short convolution | 294,920
| **Persistent state payload** | **152,707,080** (~145.63 MiB)
| Shared block workspaces (GDN 5,556,736 + QSA 2,547,904 + PLE 1,893,532 + HC 2,740,224 + MoE 1,662,336) | 14,400,732
| Batch-32 residual stream buffers | 2,621,952
| **Scratch total** | **17,022,684** (~16.23 MiB)
| Runtime overhead (vocab 248,320) | 6,078,464
| Model file bytes across the 3 pinned shards (storage, not RAM) | 32,897,838,496 |

`state_allocation_bytes` equals `152,707,080 + 40*size_of::<Qwen4LayerState>() + 4 + size_of::<PleState>()` on the target ABI (exact value exposed by `Qwen4HybridState::allocation_bytes`). Tokenizer, active weights and per-shard hot pages are added from `Qwen4MemoryInputs`; tests verify a concrete example's total and page rounding.

Workspace totals now include preallocated `QuantScratch` and batch activation buffers for all five block workspaces so prefill projections run through batched `Qwen4LinearWeight::matvec_batch` / `matmul_multi`: GDN all five projections, QSA q/k/v/o/indexer projections (state/attention update remains sequential per token), PLE key/value projections (table row fetch and recurrent short conv remain sequential), HC down/up/block-inject projections, and MoE router/shared projections plus Q4_K routed-expert FFNs grouped by selected expert. Batch-32 `QuantScratch` sizes at these dimensions are GDN 305,152 + QSA 305,152 + PLE 16,512 + HC 610,304 + MoE 152,576 B (AArch64 formula, `QuantScratch::bytes_for`); the remaining workspace growth is batch-sized projection/activation buffers (e.g. QSA q_proj rows 8,192 x 32, PLE key/value rows 8,192/2,048 x 32, HC normed/gate 8,192 x 32, MoE routed gather/output buffers). Scratch total rises from 9,943,132 to 17,022,684 B (+7.08 MiB) at context 2048/batch 32; persistent state remains 152,707,080 B. The mixed-quant split-GGUF binding also owns about 3.23 MiB of metadata at real dimensions (adjusted zero-centred norm vectors, per-layer expert streaming scratch/counters and the output-projection scratch), with no large tensor copies; see [`QUANT_BINDING.md`](QUANT_BINDING.md).

## Explicitly unsupported paths

* **Rollback/speculation**: `Qwen4HybridState::truncate`, `Qwen4RuntimeState::truncate` and `rollback_to` return `CoreError::Unsupported` and leave state unchanged; no checkpoint history is silently fabricated. `plan_qwen4_memory` rejects `Qwen4MemoryInputs.speculative = true`. Speculative decoding must not be enabled for Qwen4 until exact recurrent/convolution/PLE checkpointing is implemented and tested.
* **GPU**: `validate_qwen4_execution_path` rejects an active GPU backend and `GpuLayersMode::Fixed(n>0)` with `CoreError::Unsupported`; Qwen4 kernels/state are CPU-only. `GpuLayersMode::Off`, `Fixed(0)`, and the default `Auto` with no active GPU backend (equivalent to zero pinned layers) are accepted. `plan_qwen4_memory` applies the same validation. No silent GPU offload/fallback is reported.
* **Context/batch**: `max_seq` must be `1..=n_ctx_train`; `planned_ctx` caps requested context to `n_ctx_train` with a warning in the plan. Chunk lengths above the scratch prefill batch are rejected before mutation; context overflow is checked before mutation; `finish_chunk` verifies full-attention layer positions advanced exactly.

## Verification

Commands actually run on 2026-12-31:

```sh
cargo test --locked -p rustllm-kernels --release --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple,qwen4-moe
cargo test --locked -p rustllm-core --release --features qwen4
cargo clippy --locked -p rustllm-kernels --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple,qwen4-moe --all-targets -- -D warnings
cargo clippy --locked -p rustllm-core --features qwen4 --all-targets -- -D warnings
```

Outcomes:

* Kernels feature suite: EXIT=0; library 31 passed; `gdn_block`, `gdn_block_zero_alloc`, `qsa_block`, `qsa_block_zero_alloc`, `qwen4_hc_block`, `qwen4_hc_zero_alloc`, `ple_block`, `ple_block_zero_alloc`, `qwen4_moe_block`, `qwen4_moe_zero_alloc` all pass; new `qwen4_allocations` passes: each kernel `allocation_bytes` equals actual instrumented heap bytes and reported state/scratch bytes.
* Core `qwen4` suite: EXIT=0; `qwen4_state` 4 passed:
  * real Qwen4 state/scratch formulas and tiny formulas match exact allocation helpers;
  * prompt split `[3,1,2,1]` vs single 7-token chunk matches outputs and all final GDN recurrent/conv, PLE history/short-conv, and QSA KV/group/tail state, including a PLE EOS reset and QSA group boundaries; independent continuation matches; reset reaches all-zero/EOS state and matches a fresh session and original causal prefix; two independent sessions do not affect each other; rollback/GPU/speculation/batch/context errors are explicit;
  * memory plan accounts for all categories, page-rounds per-shard hot pages, caps context, reports exact budget fit, and rejects unsupported paths/bad shard inputs.
  * `qwen4_alloc` (harness-free global allocator): `Qwen4HybridState::new`, `Qwen4Scratch::new` and `Qwen4RuntimeState::new` heap-byte deltas equal their `allocation_bytes` predictions, including owning containers; prefill+reset across chunks performs **0 heap allocations** after warmup.
  * `qwen4_config` 3, `qwen4_ple_storage` 2, `qwen4_moe_cache` 1 all pass; other core unit/integration tests remain green.
* Feature Clippy: kernels and core both clean with `-D warnings`.
* Default workspace tests: EXIT=0, no FAILED lines; default workspace Clippy `-D warnings`: EXIT=0; default release `rustllm-cli` stripped AArch64 binary: **761,240 bytes** (limit 920,000), unchanged because Qwen4 features remain off by default. x86_64 size not remeasured locally.

## Remaining work

* Kernel weight views support both dense FP32 and zero-copy quantized tensors; mixed-quant split-GGUF binding is implemented and synthetically verified in [`QUANT_BINDING.md`](QUANT_BINDING.md), while real-checkpoint execution remains I02/I03 work.
* `tokenizer_bytes` and `active_weight_bytes` are explicit planning inputs; the I01/CLI path must supply measured/conservative values from the loaded tokenizer and split shard policy. No full 30.6 GiB download/run was done for Q11.
* No generation/logits/sampler integration yet; generation remains disabled.
* Exact rollback of recurrent/convolution/PLE state is not implemented; speculative decoding stays disabled.
