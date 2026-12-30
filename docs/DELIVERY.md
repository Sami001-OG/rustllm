# Delivery plan: low-memory Qwen4 first

Read [the handoff](PROGRESS.md) for the current task. Each numbered item is a separate work unit. If too big for one session, split it into named subtasks in the handoff. Items below describe **planned work**, not existing flags or supported models.

## What counts as delivered

1. **Compatibility milestone:** a CPU CLI loads one pinned, publicly obtainable Qwen4-35B-A3B GGUF and produces independently verified text. A large-memory reference run is acceptable at this milestone.
2. **Low-memory v1:** the same artifact runs under a verified 8 GiB Linux cgroup with swap disabled, then attempt 6 GiB. Initial acceptance workload: four CPU threads, context capacity 2,048, actual 128-token prompt, 64 generated tokens. Also test a near-full context. Aim for at least 1 tok/s sustained decode at 8 GiB. Report slower results as compatibility-only until performance meets the target.
3. **Product:** documented CLI, reproducible build, download integrity checks, tested fallback, optional separate local API. No universal speed claim. Stretch targets: 30% lower total peak and 20% higher sustained decode than a matched llama.cpp configuration on a workload chosen **before** measuring.
4. **Later:** DeepSeek-V4.1-Flash-1214 text inference. This has a separate feasibility and correctness gate.

Do not confuse disk size, active parameters, total parameters, process RSS or file-cache-inclusive memory. A complete model must fit on storage. Before promising speed, estimate the I/O ceiling: sustained storage bytes/s divided by measured storage bytes per decoded token. Compute and page faults reduce the achievable rate further.

## Order for one worker

Start **Q01 → Q02 → Q03 → Q04 → Q05**. Then Q06–Q11 in order. M01–M05 can proceed independently whenever the Q path is blocked. Do not make 512 MiB OLMoE performance a prerequisite for Qwen4. Finish integration I01–I05, then release R01–R03. Use the same model for implementation and review in separate sessions if necessary.

## Q — Qwen4 compatibility

### Q01 — Identify the actual checkpoint (first assignment)

**Scope:** documentation and a small machine-readable manifest only. Do not change Rust code.

1. Read `scripts/cloud_model.py` for the pinning pattern and `crates/core/src/{gguf,config}.rs` for existing capabilities. Inspect the [official config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json), [GGUF repository](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and its conversion notes. Resolve `main` to immutable revisions. Check license, availability, required auxiliary assets and whether text-only is possible. Use Hugging Face API metadata, not a full weight download.
2. Select **one** supported or closest-to-supported Q4 release. List every required shard in order, exact bytes, LFS SHA-256, revision and filename. Distinguish main text, n-gram, MTP and vision files by evidence, not filename guesses. Do not mix files from different conversions. Record any unknowns explicitly.
3. Create `docs/qwen4/manifest.json` and `docs/qwen4/COMPATIBILITY.md`. Include source URLs, pinned Transformers reference and a llama.cpp revision known to support this exact conversion. The old Qwen2.5 benchmark pin is **not** proof of Qwen4 support. List expected operators and missing support.
4. Validate JSON with `python3 -m json.tool docs/qwen4/manifest.json` and independently check file totals, unique shard numbers and digest lengths against the API. Record the size and free remote storage required. If no verified compatible artifact exists, mark Q01 blocked; save the metadata and start M01.

**Done:** another worker can identify all required files and the correct reference without searching or guessing. No local model download.

### Q02 — Extract real GGUF metadata

Build a bounded metadata-only inspector in `scripts/` with synthetic tests. Use HTTP ranges only if the server returns 206 and the exact requested `Content-Range`; abort on 200 before reading the body. Cap aggregate responses, e.g. 32 MiB, and never save tensor payloads. If headers exceed the cap, inspect on a free hosted runner with sufficient disk. Store a compact inventory: actual `general.architecture`, split keys, tokenizer type, metadata types, tensor names, dimensions, quant types, offsets and shard ownership. Separate HF names from GGUF names. Check `gguf` tooling independently. **Pass:** shard totals reconcile; a table maps each required tensor family to a consumer, shape, and support status. Missing types become prerequisite tickets.

### Q03 — Independent numerical fixtures

Pin the exact upstream implementation. Starting source to verify: [Transformers Qwen4 MoE](https://github.com/huggingface/transformers/blob/312d00aad03056da5ae56c1302b5db594b92e711/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py). Use deterministic tiny synthetic tensors and an independent Python reference. Store a small generator, input seed, shapes, dtype, expected intermediate outputs, tolerance and source revision. Include a multi-token prefix, independent single-token continuation, reset and a boundary at a compression group. **Pass:** reproducible fixtures; distinguish FP32 reference math from BF16/quantized execution. Never generate expected values using the Rust implementation under test.

### Q04 — Split GGUF tensor access

In `crates/core/src/gguf.rs` or a sibling module, map shards read-only. Resolve tensor names to `(shard, local range)` without concatenating data. Preserve mapping lifetime and validate checked arithmetic, split numbering, tensor counts, offsets, duplicates, wrong-model and missing shards. Keep single-file behavior. Bind memory hints to the owning shard only. **Pass:** two tiny synthetic shards reproduce a single-file tensor lookup; corrupt/truncated/mixed inputs reject without panic. No full weight copy.

### Q05 — Configuration, tokenizer and load-only validation

Use Q02’s exact architecture key and layout in `config.rs`, `model.rs` and `crates/tokenizer`. Validate dimensions and tensor types before allocation. Add an opt-in experimental path; do not alias to Qwen3 or silently approximate missing operators. Test plain text, whitespace, Unicode, special tokens and a chat example against independently generated token IDs. **Pass:** synthetic model validates, unsupported configurations fail clearly, and the real inventory passes shape checks. Generation stays disabled until wired.

### Q06 — Complete one linear-attention block

Start with `crates/kernels/src/gdn.rs`. Add depthwise causal convolution, projections, activation, decay and update gates, grouped heads, recurrent state, gated norm and output projection in small separate steps. Verify preprocessing order and dtype from Q03. Check 16 key/32 value heads and 128-wide state against the pinned config. A 32×128×128 FP32 state costs 2 MiB per layer per sequence; account for conv history too. **Pass:** compare each stage, output and state to Q03; prefill versus incremental and reset agree; no per-token allocation. Do not use the allocating chunk reference as the production decode path.

### Q07 — Complete one sparse-attention block

Start with `crates/kernels/src/qwen4_qsa.rs` (prefill indexer reference only). Implement cached group summaries, partial group tail, causal selection, Q/K norm, confirmed rotary layout, grouped KV gathering, stable softmax, gate and projection. Use a small synthetic selection budget to force pruning. **Pass:** selected positions and outputs match Q03 before/at/after group boundaries and budget overflow. No future-token leakage; incremental matches full prefix. Avoid a context-squared score matrix. Budget KV for the actual retained history, not just selected positions.

### Q08 — Residual streams and mixer

Implement the exact Qwen4 hyper-connection equations, norms and final mixer from Q03. Do not substitute DeepSeek’s mixer. **Pass:** reference matches at both residual joins and final output on a deterministic two-block fixture.

### Q09 — Storage-backed PLE/n-gram embeddings

Verify token history, hashing, vocabulary partitions, table row mapping and target layer from pinned sources. Resolve the correct shard, dequantize only selected rows (reuse IQ4_NL where applicable), then apply the specified projection, gate and convolution. **Pass:** known token sequences map to reference row IDs and vectors, including start/reset boundaries; a large sparse synthetic file shows no table-sized allocation or scan. Never omit this table merely to fit the RAM target.

### Q10 — Routed and shared experts

Inspect `moe.rs`, `model.rs`, `engine.rs::forward_moe_into_proj` and `moe_cache.rs`. Verify actual router activation, normalization, top-k ties, shared gate, projection packing and dimensions against Q02–Q03. **Pass:** selected IDs, weights, shared result and final FFN match a tiny independent reference, with and without cache. Never load all routed weights just to select experts.

### Q11 — Hybrid sequence state and memory planning

Add per-layer state to `engine.rs`, `kv_cache.rs`, `scratch.rs` and `budget.rs`. Account for recurrent state, convolution, PLE history, KV/index summaries, residual streams, tokenizer, scratch, runtime, per-shard hot pages and active weights. Reuse workspace across layers. Implement reset and exact rollback, or explicitly reject speculative/rollback paths for this model until implemented. **Pass:** predicted allocation sizes match instrumented synthetic allocations; prompt splitting, reset and independent sessions are correct. No silent unsupported GPU or speculative path.

## M — Improve memory efficiency without guessing

**M01 — Fix the evidence gap.** Audit `bench/memory_limit.py`, `tools/llama_run.cpp`, and `crates/cli/src/main.rs`. Correct README claims of generated-ID equality where only text was compared. Capture actual sampled rustllm IDs in an opt-in benchmark trace, not by re-tokenizing generated text. Compare both traces, prompt IDs, lengths, EOG and output bytes separately. Keep default stdout unchanged. Test two different ID sequences decoding to identical bytes; flag the difference. Log `rustllm plan` outside the measured run, before cold eviction. Distinguish load-inclusive first token from post-load TTFT. Keep test-only instrumentation out of the default binary if necessary.

**M02 — Trace expert reuse.** Instrument the unique routed expert list in `forward_moe_into_proj` behind a benchmark-only feature. Preallocate counters or a bounded trace; record layer, expert, bytes, token/chunk and reuse distance. Separate prefill from decode. No allocations in the measured loop. Compare identical outputs with tracing off/on. Simulate current whole-layer retention, LRU and frequency-based retention offline at identical byte budgets; estimate misses, never label them disk reads.

**M03 — Build one experimental expert-level policy.** Choose the simplest winner from M02. Key by model/shard/layer/expert, account actual bytes for all projections, avoid heap weight copies and preserve shared/dense tensors. Release mapping pages only after all consumers finish. Hint eviction only on owned whole pages; account shared edge pages. Allocate metadata at startup. Preserve current dense policy and a switch to disable the candidate. **Pass:** deterministic eviction tests, refault parity, no allocation, no stale accesses after reset. Try prefetch only as a separate measured change.

**M04 — Compare under a fixed cap.** Use fresh cgroups, swap disabled, identical prompts, GGUF, KV, threads and context. Run old and new policy on the same host with alternating order, at least six pairs; include plain streaming and llama.cpp. Report each sample and paired medians, failures and uncertainty. Reject an optimization that sacrifices quality; keep a slower memory-saving mode opt-in and label it. Existing memory profiles run once; the standard workflow’s `repeats` setting does not repeat them. Add explicit repetition support if needed.

**M05 — Test a real 512 MiB limit.** Add a separate opt-in `olmoe-512mib` profile only after M04. Set `memory.max=536870912`, `memory.swap.max=0`, record and verify `memory.high`, and check actual `memory.peak`. Keep the original eight-token workload for comparison, then an independent 64-token workload with a recorded stop policy. Do not waive a failed planner check, OOM, or parity mismatch. Initial stretch goal: ≥1.5 decode tok/s and ≤3 GiB reads on the eight-token case. Missing speed goals are not functional failures; report both.

## I — Integration and proof

1. **I01: tiny complete model.** Wire Q04–Q11 behind one opt-in feature. Exercise both attention types, PLE, mixer, routed/shared experts and head. Check per-layer outputs, final logits, sampled IDs, split-prefill and incremental decode against Q03. Use defined FP32 tolerances and track the first divergent layer. Run an allocation harness after warmup. Add CI for the optional features, not just default builds.
2. **I02: hosted feasibility.** Check disk, RAM, download access and time limits before fetching. Reserve space for toolchain, reference, weights and artifacts. Do not require two copies of the model. Use only free hosted resources. If insufficient, save a runnable hosted job/notebook and mark `BLOCKED: infrastructure`; no paid fallback. Verify every file’s hash and size. Never upload weights or credentials in reports.
3. **I03: first real generation.** On a compatible host run the independent pinned reference first, then rustllm with the same artifact. Compare input IDs, layer samples, logits, eight greedy tokens and decoded bytes on at least three prompts. For quantized comparisons predeclare tolerance and top-token checks; investigate divergence, do not adjust thresholds after seeing results. Record context, settings, cold/warm load, storage and errors. Only now mark Qwen4 text generation supported for the tested format.
4. **I04: memory ladder.** Start with a feasible reference cap, then 16, 12, 8 and 6 GiB in descending order as resources permit. At each step verify kernel readback, swap, OOM, cold residency of **every shard**, total peak, process RSS, reads per token, time to first token including load, prefill, decode and parity. Test short, 128/64 and near-full context workloads. Stop descending after a failing cap; profile the dominant cost. Do not mistake a successful rustllm gate for a successful optional llama.cpp comparison.
5. **I05: optimize one bottleneck per patch.** If storage dominates, use M02–M04 and row-level lookup; if KV dominates, evaluate compression; if compute dominates, profile SIMD kernels. Add IQ2/IQ3 only for a verified artifact and measure quality against the original quant on fixed prompts and held-out perplexity. MTP/speculation waits for verified state rollback. Compare against both tuned and explicitly matched llama.cpp settings, document any disabled features.

## R — Ship and extend

- **R01:** default CLI remains small. Publish optional Qwen4 build instructions, exact model manifest, tested RAM/storage/context limits, one real invocation, expected output, unsupported options and troubleshooting. Test clean installation. Report optional build size separately.
- **R02:** add a separate optional localhost API with model listing, chat completions, streaming, cancellation and per-session limits. Test concurrent memory use and reset. Keep server dependencies out of the CPU CLI.
- **R03:** rerun full checks and publish reproducible benchmark evidence. Require review before merge/release. State supported OSes per feature; Linux/Android file hints do not imply Windows/macOS streaming. Mark compatibility, low-memory and performance goals separately.
- **D01 onward:** repeat Q01–Q05 for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). First prove storage and format feasibility. Then separate tickets for FP8/FP4/MXFP4 as actually used, compressed sliding-window attention and indexers, Engram, hyper-connections, model-specific routing, hybrid state and full-model validation. DSpark comes after correct greedy decode. Do not assume a hundreds-of-GB checkpoint fits free hosting.

## Checks and hard constraints

Run from the repository root. Use the smallest relevant subset per task; run the full set before integration. Check `rustc` and Python availability first.

```sh
git diff --check
python3 -m unittest discover -s bench -p 'test_*.py'
cargo test --locked -p rustllm-core --release --test gguf --test lowbit
cargo test --locked -p rustllm-core --release --test moe --test stream --test stream_zero_alloc --test moe_zero_alloc
cargo test --locked -p rustllm-kernels --release --features gdn,qwen4-qsa
cargo clippy --locked -p rustllm-kernels --features gdn,qwen4-qsa --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace --release
cargo tree --locked -p rustllm-cli
```

Existing manual hosted profiles, only from an authorized pushed branch using free infrastructure:

```sh
gh workflow run large-model.yml --ref YOUR_BRANCH -f memory_benchmark=olmoe-1gib
gh workflow run large-model.yml --ref YOUR_BRANCH -f memory_benchmark=olmoe-2gib
gh workflow run large-model.yml --ref YOUR_BRANCH -f memory_benchmark=qwen2.5-7b-4gib
```

- Keep local GGUF storage **under 400 MB total**. The existing 0.5B file nearly fills it. Use tiny temporary synthetic data, remote metadata and hosted weights only. On Termux use `$PREFIX/tmp/opencode`, not `/tmp`.
- Default stripped CPU binary ≤960,000 bytes x86_64 and ≤920,000 bytes arm64; no default GPU dependencies. Preserve dynamic GPU loading, graceful CPU fallback, `--gpu-strict` and `--gpu-layers off`. Check Linux, Windows, macOS and Android CI.
- Preserve zero allocations on warmed inference paths, exact speculative greedy parity, GPU/scalar cosine ≥0.9999 and synthetic hybrid max absolute error <1e-4. A flaky allocation failure needs diagnosis, not a disabled assertion.
- Use fresh per-process cgroups, no global cache drops, no parent control changes. Save code SHA, model digests, CPU flags, raw counters, commands, outputs and failures. Do not sum duplicate stacked storage devices. Report whether read attribution is a fallback.
- If hardware, tooling or access is unavailable, mark the affected check `NOT RUN`. Never replace a real gate with a mocked or synthetic result.
