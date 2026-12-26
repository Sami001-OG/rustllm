# Speculative decoding benchmarks (AArch64 phone)

- Device: MT6785V/CD (Cortex-A76/A55, 2 performance cores used), Android/Termux, 5.6 GiB RAM
- Build: release, default stripped CPU binary, commit working tree Phase 4
- Common flags: `--no-repack --temp 0 -t 2 -c 512 --stats` (paired baseline and speculative runs in one session; phone thermal drift makes absolute tok/s vary by ~10–20%, so paired runs are reported as ranges/medians)
- All outputs compared byte-for-byte with the target-only greedy output (`diff`) — identical in every run.

## Qwen2.5-0.5B-Instruct Q4_K_M — repetition prompt, 48 tokens

Prompt (26 tokens): `The capital of France is Paris. The capital of France is Paris. The capital of France is Paris. The capital of France is`

| Mode | Run | Decode tok/s | VmHWM (MiB) | Speculative stats |
|---|---|---:|---:|---|
| baseline | 1 | 17.7 (47 tok / 2660.7 ms) | 392.7 | — |
| baseline | 2 | 13.5 (47 tok / 3473.9 ms) | 391.9 | — |
| n-gram (`--speculate-ngram`, default size 3/max draft 5) | 1 | 31.0 (47 tok / 1516.9 ms) | 396.3 | drafted=40 accepted=40 ratio=1.000 mean_accepted_per_step=5.00 target_steps=8 emitted=48 target_step_speedup=6.00× |
| n-gram (`--speculate-ngram`, default size 3/max draft 5) | 2 | 28.9 (47 tok / 1626.9 ms) | 396.6 | same stats |

Paired median wall-clock decode speedup: **1.92×** (29.95 vs 15.6 tok/s; range over the two paired runs 1.6–2.1× under thermal drift), with **100% drafted-token acceptance** (40/40) and **6.00× target-step reduction**.

## Qwen2.5-0.5B-Instruct Q4_K_M — self draft model (Mode A smoke/benchmark), 24 tokens

Prompt: `The capital of France is`; draft model = the same Qwen file (`--draft-model`, `--draft-k auto`).

| Mode | Decode tok/s | VmHWM (MiB) | Speculative stats |
|---|---:|---:|---|
| baseline | 13.3 (23 tok / 1725.4 ms) | 390.1 | — |
| draft (self) | 4.5 (23 tok / 5164.1 ms) | 783.4 | drafted=20 accepted=20 ratio=1.000 mean_accepted_per_step=5.00 target_steps=4 emitted=24 target_step_speedup=6.00× |

Self-speculation is mathematically lossless and accepts every draft, but on this CPU phone the draft model duplicates the full target cost (two model copies, ~2× RSS) so wall-clock throughput is lower than target-only decode. Mode A is intended for a genuinely smaller draft model; see GAPS.md for the remaining CPU batch-verification gap.

## SmolLM2-360M-Instruct Q4_K_M — repetition prompt, 48 tokens

| Mode | Run | Decode tok/s | VmHWM (MiB) | Speculative stats |
|---|---|---:|---:|---|
| baseline | 1 | 16.8 (47 tok / 2802.7 ms) | 269.0 | — |
| baseline | 2 | 16.8 (47 tok / 2801.3 ms) | 268.1 | — |
| n-gram | 1 | 17.5 (47 tok / 2683.8 ms) | 270.3 | drafted=15 accepted=8 ratio=0.533 mean_accepted_per_step=0.20 target_steps=40 emitted=48 target_step_speedup=1.20× |
| n-gram | 2 | 17.3 (47 tok / 2715.0 ms) | 271.0 | same stats |

SmolLM2 followed the repeated phrase less rigidly than Qwen (only 8/15 drafts accepted, 1.20× target-step reduction), giving a modest ~3% wall-clock gain.

## SmolLM2-360M target + SmolLM2-135M draft (Mode A), 24 tokens

Prompt: `The capital of France is`; `--draft-model SmolLM2-135M-Instruct-Q4_K_M.gguf --draft-k auto` (shared SmolLM2 vocabulary, compatibility validated). Both model files were transient downloads in `models/` for these runs and deleted afterwards to preserve the <400 MB local model budget.

| Mode | Run | Decode tok/s | VmHWM (MiB) | Speculative stats |
|---|---|---:|---:|---|
| baseline | 1 | 17.2 (23 tok / 1338.8 ms) | 267.0 | — |
| baseline | 2 | 16.8 (23 tok / 1365.8 ms) | 267.2 | — |
| draft 360M→135M | 1 | 5.3 (23 tok / 4352.4 ms) | 372.2 | drafted=27 accepted=17 ratio=0.630 mean_accepted_per_step=2.12 target_steps=8 emitted=24 target_step_speedup=3.00× |
| draft 360M→135M | 2 | 5.6 (23 tok / 4121.0 ms) | 372.6 | same stats |

The smaller draft model is valid and raises target-step efficiency to 3.00× (2.12 accepted/step), but on this AArch64 phone the target verifier still evaluates each draft token through single-token compute (no weight-stationary K-quant batch kernel on ARM64), so wall-clock decode is slower. Honest conclusion: this phone benefits from zero-cost n-gram self-speculation; draft-model Mode A requires a faster batched target verifier (and/or x86 weight-stationary raw kernels) to win wall-clock time.

## Correctness / distribution verification

- `crates/core/tests/speculative.rs`: dense + Qwen2-MoE target with dense draft greedy parity for F16 and Q8_0 KV, engine-level KV rollback exact logits after crossing a 32-token Q8_0 group boundary, stochastic draft/ngram verification chi-squared/TVD distribution test (30k trials, TVD < 0.015, χ² < 35), and conditional real-model greedy parity (Qwen2.5-0.5B and transient SmolLM2-135M) for draft-model and n-gram modes.
- `crates/core/tests/speculative_zero_alloc.rs`: 0 heap allocations during drafting, batched verification, forced rejection, KV rollback and stochastic rejection sampling.
- Output byte equality verified via CLI `diff` for every benchmark run above (Qwen draft/ngram F16, Qwen Q8_0 earlier smoke checks, SmolLM2 draft/ngram F16).
