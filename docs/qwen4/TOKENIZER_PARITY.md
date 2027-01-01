# Qwen4 official tokenizer / tiktoken parity (local, tokenizer-only)

Status: **Official tiktoken-model raw encoding and official Qwen4 chat-protocol segment tokenization parity verified locally using only small tokenizer assets and the metadata-only shard 0; real model weights/chat CLI protocol still pending.**

## What was checked

Pinned official source `Qwen/Qwen4-35B-A3B` revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`:

- `tiktoken.model` (4,827,458 B), `tokenizer_config.json` (7,334 B), `encoding_qwen4.py` (32,745 B), `tokenizer-compat/tokenizer.json` (13,305,274 B, sha256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`);
- GGUF metadata-only shard 0 `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (10,948,032 B, sha256 `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c`) downloaded transiently to temp for the real GGUF tokenizer test and not retained. No model tensor shards were downloaded.

Implementation added:

- `scripts/qwen4_official_tokenizer_reference.py`: pure-Python tiktoken-model BPE encoder (no `tiktoken`/`transformers` packages installed locally) plus the official pure-Python `Qwen4ChatEncoder` from `encoding_qwen4.py` to generate fixture cases. It reproduces the exact 36-token README-tokenizer.md chat example (`248045, 8678, 198, 24342, ... , 248068`).
- `docs/qwen4/fixtures/tokenizer_official_cases.{json,tsv}`: 8 raw tokenization cases (plain, whitespace/CRLF, Unicode, special tokens enabled/disabled, reserved special, chat example raw) and 4 official chat protocol cases covering 36 per-segment encodings (README example, simple user default/high effort, system+user reasoning_effort=off with pre-filled think close, special-looking text in user data with anti-injection ordinary encoding).
- `crates/tokenizer/tests/qwen4_tokenizer.rs`: new test `qwen4_tokenizer_matches_official_tiktoken_reference_cases` compares rustllm's real GGUF tokenizer against all 8 raw cases and all 36 official chat segments (exact IDs, raw decode roundtrip).
- `scripts/test_qwen4_official_tokenizer_cases.py`: fixture/TSV/README-example consistency check (no assets needed).

## Results actually observed

- `QWEN4_TOKENIZER_GGUF=<transient shard0> cargo test --locked -p rustllm-tokenizer --release --features qwen4 --test qwen4_tokenizer` -> **3 tests passed**: existing tokenizer-compat fixture cases, existing manual checks, and new official tiktoken-model reference cases (8 raw + 36 chat segments exact).
- Existing 6 tokenizer-compat cases also passed on the real shard0.
- New fixture consistency test passed.

## Remaining gap

- The Rust **tokenizer** matches official tiktoken-model encoding per raw text and per official chat segment, but the Qwen4 CLI `--chat` path still uses the generic ChatML formatter rather than porting the full official `Qwen4ChatEncoder` protocol (reasoning-effort system prompt, tool/assistant parsing, anti-injection segment assembly). Implementing that renderer in CLI/core and comparing against the official chat fixture is the next tokenizer/chat step.
- Real Qwen4 model generation/parity (I03/I04/I05) remains **BLOCKED: infrastructure**; official tiktoken binary package itself was not installed locally (pure-Python reference over official tiktoken.model/official encoding code used).
