# M04 — fixed-cap paired policy benchmark support (local)

Status: **M04 local harness/CLI support DONE; actual hosted M04 measurement remains BLOCKED: infrastructure.** No real fixed-cap old-vs-policy pair run was executed on this local host: Termux lacks an authorized cgroup v2 fixed-cap setup and no local MoE OLMoE artifact is present. Mocked end-to-end tests and unit/CLI build checks only; no performance or policy-benefit claim is made.

## What was added

### 1. Opt-in CLI switch for the M03 policy

`crates/cli/Cargo.toml` gains default-off feature `moe-page-policy` (`rustllm-core/moe-page-policy`). With the feature built:

- `rustllm run --stream-weights --moe-page-policy-hot-mb <MB> ...` enables `Engine::configure_moe_expert_page_policy(true, MB * 1024 * 1024)` before inference; prints the M03 stats line under `--stats`:
  `moe page policy: enabled=true budget_bytes=... accesses=... releases=... retained_experts=... evicted_experts=... discard_ranges=... discard_bytes=... shared_edge_pages=... shared_edge_bytes=...`
- `rustllm logits --stream-weights --moe-page-policy-hot-mb <MB> ...` configures the same policy for the old-vs-policy logits parity check and prints the same stats line.
- Without `--stream-weights`, with speculative decoding, or on non-run/logits commands the flag is rejected during argument validation; Stream/non-MoE models return the existing core `Unsupported` error (`MoE expert page policy requires an MoE model`). Default builds do not contain the flag or feature code; `target/release/rustllm` remains **761,352 bytes**. Optional feature build (`--features bench-trace,moe-page-policy`) measured **786,720 bytes** AArch64 (optional build size reported separately, not part of the default budget claim).

### 2. `bench/paired_memory.py`

Standalone M04 paired harness importing `memory_limit.py`'s cgroup v2 manager, cold-eviction runner, command builders, trace/stats validation and parity helpers:

- Fixed cap: profile `memory_limit_bytes`/`memory.high`/`memory.swap.max=0`, fresh cgroup per sample, targeted model-file cold eviction (`mincore` resident pages must be 0), swap/oom/process-remnant enforcement recorded per sample.
- At least `--pairs 6` required. Each pair runs:
  - old: plain `--stream-weights` (`build_run_cmd` with token trace)
  - new: identical command plus `--moe-page-policy-hot-mb <N>`
  - llama.cpp `tools/llama_run.cpp` helper (`--llama-run` required) under the same cap
  - pair order alternates: odd pair `old → new`, even pair `new → old`; llama.cpp follows both in each pair.
- Exact same model/prompt/threads/context/decode tokens and `--moe-cache-mb` profile value across old/new; every old/new run carries a token trace.
- Per-sample validation:
  - old/new run stats (`prompt_tokens`, `threads`, `generated`, `decode_tokens`), exact route/window trace validation and zero MoE cache when the profile requires it;
  - new-policy `moe page policy:` stats must be present, `enabled=true`, `budget_bytes == policy_hot_mb * 1024 * 1024`, and `accesses > 0`; old-stream must not report enabled policy;
  - old-vs-new generated stdout byte parity and sampled token-trace exact parity per pair, plus cross-pair generated-ID consistency against pair 1 (quality gate);
  - old-vs-policy logits parity via `--stream-weights` logits runs in fresh cgroups (`compare_logits`: exact bytes/top match/cosine threshold). A failed policy stats line or logits parity fails the overall status.
  - llama.cpp validation/byte/token-trace parity same semantics as `memory_limit.py`: process-level OOM/timeout/failure recorded honestly as a warning per sample; if the process succeeds but validation/parity fails, overall status fails.
- Report and artifacts: `summary.json`, `report.md`, `manifest.json`, `kernel-probe.json`, and per-sample JSON (`pair-01-old-stream.json`, `pair-01-new-policy.json`, `pair-01-llama-run.json`, ..., `logits-old-stream.json`, `logits-new-policy.json`).
- Statistics: each sample is reported; paired `new - old` differences for peak memory, storage reads, wall duration, prefill/TTFT/decode timings and tok/s; paired medians, direction-aware count of pairs where new is better/tied, and a deterministic paired bootstrap 95% percentile CI for the median difference (`2000` resamples, fixed seed `20261231`; uncertainty is not extrapolated beyond host/run conditions).
- Exit codes match the memory harness conventions: `0` passed, `1` failed evidence/quality, `2` unsupported environment/flags.

### Hosted invocation (when infrastructure is available)

```sh
# Build policy-enabled CLI and llama.cpp helper on the authorized runner
cargo build --locked --release -p rustllm-cli --features bench-trace,moe-page-policy --bin rustllm
# tools/build_llama_run.sh produces $LLAMA_RUN; OLMoE prompt/parity files as in large-model.yml
python3 bench/paired_memory.py \
  --profile olmoe-1gib \
  -m models/test.gguf \
  --rustllm target/release/rustllm \
  --llama-run "$LLAMA_RUN" \
  --prompt-file "$PROMPT_FILE" --parity-prompt-file "$PARITY_PROMPT_FILE" \
  --prompt-tokens "$PROMPT_TOKENS" --decode-tokens "$DECODE_TOKENS" \
  --threads 4 --ctx-size "$CTX_SIZE" --timeout 1800 \
  --pairs 6 --policy-hot-mb <PER_LAYER_BUDGET_MB> \
  -o results/paired-memory
```

No paid service, weight upload, or unverified hosted run was added. Local cgroup host limitations remain `BLOCKED: infrastructure`; this support does not fabricate M04 evidence.

## Verification actually run (2027-01-01)

```sh
PYTHONPATH=bench python3 -m unittest discover -s bench -p 'test_paired_memory.py' -q
PYTHONPATH=bench python3 -m unittest discover -s bench -p 'test_*.py' -q
python3 -m py_compile bench/paired_memory.py bench/test_paired_memory.py
cargo clippy --locked -p rustllm-cli --features bench-trace,moe-page-policy --all-targets -- -D warnings
cargo build --locked --release -p rustllm-cli --features bench-trace,moe-page-policy --bin rustllm
cargo build --locked --release -p rustllm-cli --bin rustllm
cargo test --locked --workspace --release
cargo clippy --locked --workspace --all-targets -- -D warnings
```

Observed:

- `test_paired_memory.py`: **9 tests OK**:
  - policy stats parser and command builders (policy flag only on new runs/logits; old retains `--stream-weights`, traces, `--moe-cache-mb 0`);
  - deterministic bootstrap CI bounds;
  - full 6-pair mocked flow: alternating order `[old,new] / [new,old]` ×3, per-pair llama after both, logits runs last, policy flag only on new runs, all old/new/llama/logits cases saved, policy stats/budget/accesses validated, text + token traces exact, cross-pair trace consistency, logits parity passed, paired stats report `pairs_used=6`, `new better=6` on storage/peak/decode tok/s with medians and 95% CI, report tables/statistics present;
  - missing policy stats line -> failed evidence; old-vs-new text mismatch -> failed quality; cross-pair/new trace mismatch -> failed quality; missing logits policy stats -> failed; llama OOM recorded honestly as a sample warning without failing overall; `--pairs < 6` rejected.
- Full bench suite: **79 tests OK** (includes all prior M01–M03/Python bench tests).
- `cargo clippy --locked -p rustllm-cli --features bench-trace,moe-page-policy --all-targets -- -D warnings`: clean.
- Feature CLI debug build help shows `--token-trace` and `--moe-page-policy-hot-mb`; `run` without `--stream-weights` rejects with `--moe-page-policy-hot-mb requires --stream-weights`; streaming dense local model `logits ... --stream-weights --moe-page-policy-hot-mb 1` returns `unsupported: MoE expert page policy requires an MoE model` (expected).
- Optional feature release CLI binary **786,720 bytes**; default release CLI binary **761,352 bytes** unchanged; default workspace tests/clippy EXIT=0.
- Skips/not run: no actual cgroup v2 fixed-cap pair sequence, no local MoE model run, no policy-vs-baseline performance/memory claims, no x86_64 size; workflow `large-model.yml` was not wired to execute `paired_memory.py` in this local-only task (hosted M04 work remains blocked).

## Remaining risk / blocker

- A real M04 result requires an authorized free Linux host with cgroup v2 delegation/root, enough storage for OLMoE/Qwen references, and a measured per-layer `--policy-hot-mb` choice; until then M04 measurement is **BLOCKED: infrastructure** and M05 (`olmoe-512mib`) remains blocked on real M04 evidence.
- The paired harness is validated with deterministic mocks only; real cgroup enforcement/cold-eviction behavior remains covered by the existing `memory_limit.py` tests and must be confirmed in the hosted run.
- The M03 shared-edge-page retention caveat, split-shard limitation, and opt-in status remain unchanged.
