# M02 — Trace expert reuse and simulate retention policies offline

Status: **M02 complete — benchmark-only `moe-trace` feature records preallocated unique routed-expert accesses (layer, expert, bytes, phase, chunk/token metadata, reuse distance), preserves exact outputs when toggled off/on, adds zero-allocation coverage, and provides deterministic offline whole-layer/LRU/frequency retention simulation at identical byte budgets.**

## Implementation

### `crates/core/src/moe_trace.rs` (feature `moe-trace`, default off)

- `MoeTracePhase::{Prefill, Decode, Verify}` and `MoeTraceChunk { seq, phase, start_pos, tokens }`.
- `MoeTraceRecord { layer, expert, bytes, phase, chunk_seq, chunk_start_pos, chunk_tokens, reuse_distance, first_access }`. `bytes` is the actual routed expert payload byte size (`gate+up+down`); `reuse_distance` is the number of unique-expert access events since the same `(layer, expert)` was last accessed (`0` / `first_access=true` on first access).
- `MoeExpertTrace::new(n_layers, n_experts, capacity)` preallocates a fixed record array (`MOE_TRACE_CAPACITY = 16,384` by default) plus per-(layer, expert) last-seen slots. Once full, new events increment `dropped_events` without allocating or overwriting earlier records; reuse accounting still advances. `clear()` resets in place, `set_enabled(bool)` toggles tracing without changing computation, and `begin_chunk`/`record_event` never allocate.
- `layer_weight_bytes(gguf, n_layers)` sums actual `blk.<N>.*` tensor payload bytes for the whole-layer simulation.
- `simulate_moe_retention(trace, layer_bytes, policy, budget_bytes)` compares at one identical byte budget:
  - `WholeLayer`: current greedy whole-layer retention in model order while full layer tensor bytes fit; accesses to kept layers hit, cold layers miss.
  - `Lru`: byte-capacity per-(layer, expert) LRU with deterministic tie-breaking.
  - `Frequency`: byte-capacity LFU with LRU tie-breaking.
  - Results use explicit `simulated_misses` naming and never report or label disk/storage reads.

### Engine/scratch wiring

- `Scratch` owns the preallocated trace (for MoE models) and current chunk metadata; `Engine` sets phase before prefill/verify/decode and exposes under the feature: `moe_trace()`, `clear_moe_trace()`, `set_moe_trace_enabled(bool)`.
- `forward_moe_into_proj` records the ordered unique selected expert list immediately after routing, once per `(layer, unique expert, chunk)`, before prefetch/cache/expert dispatch. The same selected expert list used for computation is recorded.
- Default builds do not compile the module/field/feature; default binary remains unchanged.

## Verification

Commands actually run on 2026-12-31:

```sh
cargo test --locked -p rustllm-core --release --features moe-trace --test moe_trace --test moe_trace_zero_alloc
cargo test --locked -p rustllm-core --release --features moe-trace --test moe --test moe_zero_alloc --test stream_zero_alloc
cargo clippy --locked -p rustllm-core --features moe-trace --all-targets -- -D warnings
```

Outcomes:

- `moe_trace` 3 tests passed:
  - synthetic Qwen2-MoE trace records only actual unique experts per chunk, expert bytes `EXPERT_BYTES`, prefill/verify/decode phases with `chunk_start_pos`/`chunk_tokens` (prefill start 0/4 tokens, decode 4/1, verify 5/2), no duplicate `(layer, expert)` per chunk, reuse distances positive on repeated expert access, and actual layer tensor bytes from GGUF.
  - tracing disabled yields zero recorded events; enabled vs disabled prefill/decode/verify logits are identical/exact; `clear_moe_trace` resets in place.
  - bounded trace drops events past capacity while advancing total/reuse accounting; disabling rejects `begin_chunk`; whole-layer/LRU/frequency simulations at identical budgets match expected hits/misses/evictions and show LFU retaining a hot expert where LRU evicts it.
- `moe_trace_zero_alloc` harness-free test passed: after warmup, `clear_moe_trace`, reset, prefill/decode/verify with tracing enabled allocated **0** times.
- Existing `moe` (6), `moe_zero_alloc` (1), and `stream_zero_alloc` pass with feature enabled; feature Clippy clean.
- CI adds a `moe-trace` feature test+clippy step in `.github/workflows/ci.yml`.

## Limitations / remaining work

- Trace capacity is fixed at compile-time `MOE_TRACE_CAPACITY`; overflow is explicit via `dropped_events` (no silent overwrite). No hosted benchmark trace has been collected yet; M04/M05 remain hosted tasks.
- Simulator estimates cache misses only under the declared policies and byte-cost model; it makes no claim about physical disk reads or latency.
- M03 (one experimental expert-level policy) builds on this evidence; M04/M05 need authorized free hosted cgroup runs; I02–I05/R01–R03/D01+ remain queued.
