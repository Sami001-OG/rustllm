# M03 — Experimental expert-level mapped-page retention policy

Status: **M03 complete — `moe-page-policy` feature adds an opt-in (default-off) frequency-based expert page-retention policy for Stream MoE models, with startup metadata keyed by model mapping/shard/layer/expert, actual all-projection byte accounting, shared/dense preservation, owned-whole-page-only eviction hints, deterministic retention/eviction, refault parity, zero allocations and reset safety. Prefetch remains unchanged (separate change).**

## Policy choice from M02

M02's offline simulator compares whole-layer, LRU and frequency (LFU+LRU tie-break) retention at identical byte budgets; its deterministic hot-expert case shows frequency retaining a hot expert that LRU evicts. M03 implements the simplest expert-level candidate from that evidence: **per-layer LFU with LRU and expert-id tie-breaking over mapped pages**, with no heap weight copies. Shared expert and dense/non-expert tensors are not keyed by this policy; existing whole-layer release remains for them, and disabling the candidate (`enabled=false`) restores the existing Stream whole-layer/dense policy exactly.

## Implementation (`crates/core/src/moe_page_policy.rs`)

- **Startup metadata** built by `MoeExpertPagePlan::build(&GgufFile, &ModelConfig)` during `RepackMode::Stream` loading (no weight access):
  - `MoeExpertKey { model_id, shard=0, layer, expert }`; `model_id` identifies the owning mapping in this process (not a persistent file hash).
  - Per expert, actual `gate+up+down` `expert_bytes`, `owned_bytes` in whole OS pages wholly inside the three expert projection slices, `shared_edge_pages` (deduplicated partial/edge pages) and `shared_edge_bytes = pages * page_size`.
  - Flat preallocated `ranges` CSR for owned pages; non-expert layer ranges CSR (attention, norms, router, shared expert, dense tensors) preserved for existing release behavior.
  - `totals()` reports experts/expert bytes/owned bytes/ranges/shared edge pages and bytes.
- **Runtime state** `MoeExpertPageState` preallocates frequency, last-used, retained masks and ordering arrays at `Scratch` construction: no allocation in observe/release/reset.
  - `observe(layer, expert)` counts unique routed-expert accesses from `forward_moe_into_proj` (same selected unique list as computation).
  - `release_layer(plan, gguf, layer, evict_file_cache)` runs only at the existing end-of-layer point after all layer consumers/parallel expert tasks joined. It selects observed experts in `(freq desc, last-used desc, expert id asc)` order within the per-layer `hot_bytes` owned-page budget; retained experts' pages are **not** hinted, non-retained observed experts' owned ranges receive `MADV_DONTNEED` (and `fadvise(DONTNEED)` only on cold layers under the existing Stream file-cache plan). Shared edge pages are never hinted by this policy and are accounted in stats; partial edge pages outside owned ranges are never touched.
  - Switching `enabled=false` (or configuring non-Stream/non-MoE) either restores existing policy or returns `Unsupported`; dense policy and default builds are untouched (feature off by default). `Engine::reset()` clears policy frequencies/stats/masks in place so a new sequence starts without stale retention state.
- `Engine` feature methods: `configure_moe_expert_page_policy(enabled, hot_bytes)`, `moe_expert_page_policy_stats()`, `moe_expert_page_policy_retained(layer)`; `Model::moe_page_plan()` exposes metadata under the feature.

### Prefetch

Deliberately **not changed** in M03; expert prefetch remains disabled in Stream mode as before. Any prefetch addition must be a separate measured change.

## Verification

Commands actually run on 2026-12-31:

```sh
cargo test --locked -p rustllm-core --release --features moe-page-policy --test moe_page_policy --test moe_page_policy_zero_alloc
cargo test --locked -p rustllm-core --release --features moe-page-policy --test stream --test moe --test moe_zero_alloc
cargo clippy --locked -p rustllm-core --features moe-page-policy --all-targets -- -D warnings
```

Observed:

- `moe_page_policy` 3 tests pass:
  - metadata: 4 experts × actual `EXPERT_BYTES` all projections; page-aligned non-overlapping owned ranges sum to `owned_bytes`; shared edge pages/bytes nonzero and accounted; totals match; non-Stream Off model has no plan and switch returns `Unsupported`.
  - deterministic eviction/switch/reset: zero-router synthetic selects experts 0→1; one-expert budget retains expert 1 and evicts expert 0's exact owned bytes/ranges; stats/accesses/shared-edge accounting exact; reset clears counters and rerun gives bit-identical logits/mask/stats; zero budget evicts both; disabled switch records no policy accesses/releases and gives bit-identical output.
  - refault parity/reset: Stream expert-policy logs across prefill/decode/verify and two reset+refault cycles match Off baseline within `1e-5` with identical argmax.
- `moe_page_policy_zero_alloc` harness-free test: after warmup, reset + prefill/decode/verify + reset with policy enabled allocated **0** times.
- Existing `stream` 4, `moe` 6, `moe_zero_alloc` 1 pass with feature enabled; feature Clippy clean.
- Default binary unchanged (feature off); CI optional-feature step added.

## Limitations / remaining work

- Experimental policy requires Linux/Android `RepackMode::Stream` MoE model; generic Model is single-file (`shard=0`); split-model shard mapping integration remains future work.
- Shared edge pages are conservatively retained (not advised) by the expert policy and reported; they are not heap copies. No host benchmark of this policy yet; M04/M05 require authorized free hosted cgroup runs and are blocked locally.
- Prefetch deliberately not added; M04/M05/I02–I05/R01–R03/D01+ remain.
