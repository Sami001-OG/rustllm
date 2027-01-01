# I03 local prerequisite: opt-in Qwen4 CLI generation wiring

Status: **DONE locally on a synthetic split fixture; real Qwen4 checkpoint generation/parity remains BLOCKED: infrastructure (I02/I03).** The default CLI build does not include this path; it lives behind the opt-in `rustllm-cli/qwen4` feature (which enables `rustllm-core/qwen4` and `rustllm-tokenizer/qwen4`).

## What is wired

`rustllm run` and `rustllm logits` detect a Qwen4 split GGUF when the supplied path (the first shard, e.g. `*-00001-of-00003.gguf`) declares `general.architecture = "qwen4exp"`. They then use:

1. `SplitGguf::open_first` (explicit sibling discovery for standard split filenames, or a single GGUF);
2. `Qwen4Config::from_shards` metadata/config validation;
3. `Qwen4SplitWeights::from_split` mixed-quant layout/binding (`Qwen4LinearWeight`, streaming `Qwen4QuantExperts`, streaming `Qwen4PleTable`; see `QUANT_BINDING.md`);
4. the GGUF tokenizer from the primary shard (`Tokenizer::from_gguf(split.primary())`);
5. `Qwen4RuntimeState` with the existing hybrid GDN/QSA/PLE/HC/MoE workspaces and zero-allocation `Qwen4Model::forward_chunk`.

### `run`

- Prompt tokenization from `-p/--prompt` or `--prompt-file`; optional Qwen4 official text-chat rendering (`--chat`, `--system`, feature-gated `--reasoning-effort xhigh|high|low|off`, default high; anti-injection data segments and pre-filled think tag), raw `--no-special` unchanged.
- Chunked prompt prefill (chunks of `min(runtime max batch, 32)` tokens, one preallocated `chunk * vocab` logits buffer; last-token logits copied to the front) then single-token incremental decode.
- Sampling and stops use the same CLI paths: `--temp`, `--top-k`, `--top-p`, `--min-p`, penalties, `--seed`, `--stop`, `--stop-token`, tokenizer EOS ids, `--n-predict`, `--ctx-size` (must be `1..=cfg.n_ctx_train`) and context-limit stop.
- Streaming stdout plus optional `--stats`:
  `loaded in ... | prompt_tokens=... | threads=1 backend=Qwen4CPU kv=FP32 ctx=...`
  and the same prefill/TTFT/decode/generated/VmHWM/first-token lines as the CPU CLI (the Qwen4 path is single-threaded; `--threads` is not used to parallelize Qwen4 blocks).
- With `bench-trace`, `--token-trace PATH` writes the same sampled-token JSON trace as the generic path (prompt IDs, generated IDs, EOG/stop reason).

### `logits`

- `--tokens 1,2,3` or prompt/chat tokenization; processes the token sequence with the validated Qwen4 model and writes last-token `[vocab]` f32 logits to `-o/--output` (default `logits.bin`), plus the standard `tokens=N ids=[...]` / `top5=[...]` stdout summary.
- Uses a minimal `max_seq = ids.len()` runtime (batch 1) so logits inspection does not allocate full training context.

### Explicitly rejected in the Qwen4 path

`--stream-weights`, generic `--max-ram`/`--max-vram` planning, `--draft-model`, `--speculate-ngram`, `--moe-cache-mb`, non-F16 `--kv-cache` modes, GPU execution/`--gpu-strict`/fixed GPU layers, and speculative decoding all return explicit errors (exit code 2) rather than silently ignoring options. The Qwen4 hybrid state layout is fixed FP32 (the default `--kv-cache f16` flag is accepted for CLI compatibility). `plan`/`pack` remain generic-architecture paths; use the cgroup memory harness for hard caps and the manifest/first-shard layout for model files. Only the first shard path is auto-detected; pass `*-00001-of-*.gguf`.

## Automated test and synthetic fixture

- `scripts/qwen4_synthetic_cli_fixture.py OUT_DIR` generates a deterministic 57-tensor, 2-shard synthetic Q4_K_M-layout fixture (same tiny Qwen4 layout/types as the core quant tests) plus minimal GPT-2 tokenizer metadata (128 tokens; ASCII bytes 33..126) sufficient for CLI plumbing tests. It is **not** a real Qwen4 tokenizer/model and makes no real-checkpoint claim.
- `crates/cli/tests/qwen4_cli.rs` (`required-features = ["qwen4", "bench-trace"]`) runs the real built CLI binary on that fixture:
  - `tokenize -p hi --ids-only` -> `[104, 105]`;
  - `run -n 1` trace first-token ID == `run -n 5` first-token ID == `logits` top-5 first ID;
  - `run -n 5 --stats --token-trace`: deterministic stdout/trace across repeated runs, trace prompt/generated counts/stop reason, stats fields;
  - `logits --tokens 104,105` and `logits -p hi` produce identical 128-float (512-byte) finite logits;
  - unsupported options return exit code 2 with explicit messages.
- CI Qwen4 optional-feature step now also builds/tests `rustllm-cli` with `qwen4,bench-trace` and runs CLI feature Clippy.

## Verification actually run (2027-01-01)

```sh
python3 scripts/qwen4_synthetic_cli_fixture.py "$TMP/fixture"
cargo test --locked -p rustllm-cli --release --features qwen4,bench-trace --test qwen4_cli
cargo clippy --locked -p rustllm-cli --features qwen4,bench-trace --all-targets -- -D warnings
cargo build --locked --release -p rustllm-cli --features qwen4,bench-trace --bin rustllm
cargo build --locked --release -p rustllm-cli --bin rustllm
cargo test --locked --workspace --release
cargo clippy --locked --workspace --all-targets -- -D warnings
```

Observed synthetic CLI smoke (debug feature build; fixture ~1.6 MiB + 3.6 KiB metadata shard):

- `tokenize -p hi --ids-only` -> `[104, 105]`.
- `run -p hi -n 5 --temp 0 --ctx-size 32 --stats --token-trace ...`: prompt_tokens=2, generated 5; trace generated IDs `[80, 68, 36, 72, 33]`, stdout bytes `50 44 24 48 21 0a` (`PD$H!\n`); stats reported `threads=1 backend=Qwen4CPU kv=FP32 ctx=32`, prefill/decode/TTFT lines.
- `logits --tokens 104,105 -o logits.bin`: `tokens=2 ids=[104, 105]`, top-5 first token 80, 128 finite f32 logits (512 bytes), byte-identical to `logits -p hi`.
- Error cases: `--stream-weights` -> `qwen4: --stream-weights is not supported...`; `--kv-cache q8_0` -> unsupported; `--ctx-size 128` -> exceeds Qwen4 training context 64; `--speculate-ngram` -> unsupported; `--gpu-strict` -> GPU execution not implemented (all exit 2).
- `qwen4_cli` test: 1 passed; feature Clippy clean; default workspace tests/clippy EXIT=0.
- Binary sizes: default stripped `target/release/rustllm` remains **761,352 bytes** (AArch64, unchanged, within 920,000 B budget); optional `--features qwen4,bench-trace` CLI build is **944,392 bytes** (reported separately; exceeds the default AArch64 budget, which is why the feature stays default-off). x86_64 sizes not locally remeasured.

## Remaining real-checkpoint gaps

- No real `Qwen4-35B-A3B-Q4_K_M` download/execution locally; I02/I03 real generation remains **BLOCKED: infrastructure**.
- Official tiktoken-model raw and text-chat rendering/tokenization parity is verified in [`TOKENIZER_PARITY.md`](TOKENIZER_PARITY.md); full Qwen4 tool-calling/reasoning-content encoder semantics and real-model execution remain pending.
- Real-checkpoint layer/logit/tolerance/greedy-ID parity against pinned Transformers (I03), the 16/12/8/6 GiB memory ladder/cold-shard residency (I04), and bottleneck optimization (I05) remain pending hosted execution.
- Qwen4 path is currently single-threaded: prefill now batches projections across tokens via `Qwen4LinearWeight::matvec_batch`/`matmul_multi` for GDN (all five projections), QSA (q/k/v/o/indexer projections; per-token sparse state/attention update remains sequential), PLE (key/value projections; history/table fetch/conv remain sequential), HC (down/up/block-inject), and MoE (router/shared projections and Q4_K routed-expert FFNs grouped by expert). The output head and per-token recurrent/attention state updates remain per-token; decode is batch-1. Further fusion, multi-threading and real-model performance tuning remain I05 work.
- Qwen4 rollback/speculation and GPU execution remain explicitly unsupported; DeepSeek D02+ remains **BLOCKED: storage/infrastructure**.
