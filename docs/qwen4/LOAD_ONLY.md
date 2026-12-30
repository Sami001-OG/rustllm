# Qwen4 experimental load-only path (Q05)

Status: **Q05 complete — Qwen4 (`qwen4exp`) config, tokenizer and load-only shape validation exist behind opt-in features. Generation remains disabled.**

No Qwen4 operator/forward path is wired yet. `ModelConfig::from_gguf` still rejects `qwen4exp` explicitly; it is never aliased to Qwen3. The default `rustllm-cli` binary does not enable these features; local AArch64 default stripped size after Q05 is **761,240 bytes**, unchanged.

## Opt-in features and API

| Crate | Feature | What it enables |
|---|---|---|
| `rustllm-core` | `qwen4` (implies `split-gguf`) | `Qwen4Config::from_shards`, `validate_qwen4_layout`, `validate_qwen4_shapes`, `Qwen4LayoutSummary` |
| `rustllm-core` | `split-gguf` | `SplitGguf`, `SplitTensorView`, `SplitTensorLocation` (Q04) |
| `rustllm-tokenizer` | `qwen4` | `PreType::Qwen4` regex splitter (with Unicode marks table) and Qwen4 `ignore_merges` whole-piece lookup |

`Qwen4Config::from_shards(&split)` reads the primary shard's `qwen4exp.*` metadata and validates:

- exact architecture key `general.architecture = qwen4exp`; pinned `general.file_type = 15` (Q4_K_M); Qwen4 file types other than 15 are rejected as unsupported;
- 40-layer hybrid invariants generically: `recurrent_layers` length = layers, matches `full_attention_interval` (full layer iff `(i+1) % interval == 0`), compress ratio 0 on linear layers and one shared positive ratio on full layers, and `indexer.top_k` divisible by that ratio;
- attention head/kv dimensions (key/value lengths equal, divisibility, RoPE dimension even and ≤ head dim, 4-section M-RoPE sections summing to `rope_dim/2`), positive 64-shard metadata;
- GDN dimensions (`ssm.inner_size = value_dim`, group count = key heads, time-step rank = value heads, state size = key/value head dim, conv kernel > 1);
- MoE counts/top-k/widths, hyper-connection stream count and low rank;
- indexer dimensions, PLE layer indices, n-gram size/heads/conv kernel, eos/image IDs < vocab, positive multipliers, contiguous PLE head offsets/sizes and padded row count (512-row alignment);
- derived `token_embd.weight` vocab size and embedding length match.

Errors are explicit `CoreError::Config` (missing/malformed/inconsistent metadata or wrong shape) or `CoreError::Unsupported` (unvalidated file type, non-pinned hybrid pattern, varying compression ratios, unsupported PLE width, wrong tensor type). No weight allocation or engine load is performed.

`validate_qwen4_layout(&cfg, &split)` validates every tensor name, exact GGUF dims, quant type set and checked byte length, rejects duplicates/missing/extra/invalid-layer tensors, and returns `Qwen4LayoutSummary { tensor_count, total_bytes }`. Layout rules follow [`INVENTORY.md`](INVENTORY.md):

- global: `token_embd.weight`, `output.weight`, `output_hc_norm/down/up.weight`, `per_layer_token_embd.weight` (IQ4_NL, `[ple_head_dim, padded_rows]`);
- every block: HC norm/down_inject/up and MoE router/experts/shared tensors (14);
- linear-attention blocks: `attn_qkv_gate.weight` (merged qkv+z, width `2*key_dim + 2*value_dim`), `ssm_conv1d`, `ssm_beta_alpha`, `ssm_a`, `ssm_dt.bias`, `ssm_norm`, `ssm_out` (7);
- full-attention blocks: Q/K/V/O, Q/K norms, indexer q/k projections and q/k norms (10);
- PLE blocks: `ple_key`, `ple_value`, `ple_conv1d`, `ple_norm_conv/key/query` (6 each).

For the pinned Q4_K_M release this is **882 tensors** and **32,886,833,664 payload bytes**, matching [`inventory.json`](inventory.json) exactly. `docs/qwen4/fixtures/qwen4_inventory_shapes.tsv` contains all 882 names/dims/type IDs extracted from the Q02 inventory; the Rust test `real_qwen4_inventory_passes_shape_validation` passes it through production shape rules and checks the count and byte total. The tiny synthetic split model test (`tiny_synthetic_qwen4_config_and_layout_validate`, 57 tensors, 2 layers: one linear+PLE and one full-attention) exercises `Qwen4Config::from_shards` + `SplitGguf` end to end. Unsupported/malformed configs and wrong dims/types/missing/corrupt shards are rejected in tests.

## Tokenizer

`Tokenizer::from_gguf` (feature `qwen4`) now recognizes `tokenizer.ggml.pre = qwen4` (also `qwen35`) as `PreType::Qwen4` and implements the pinned Qwen4 pre-tokenization regex:

```text
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

It also enables whole-piece `ignore_merges` lookup before BPE merging (64-bit hash + byte-equality verification against the flat token byte table). Unicode mark ranges (`\p{M}`) are feature-gated in `crates/tokenizer/src/unicode_tables.rs`.

Independent reference and fixtures:

- `scripts/qwen4_tokenizer_reference.py` is a pure-Python BPE reference over the pinned official `tokenizer-compat/tokenizer.json` (sha256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`), implementing the same regex with Python `unicodedata`, `ignore_merges=True` and special-token scanning. It does not call Rust.
- Fixtures in [`fixtures/tokenizer_cases.json`](fixtures/tokenizer_cases.json) and `fixtures/tokenizer_cases.tsv` cover plain text, whitespace/CRLF, Unicode (accented/CJK/emoji/combining mark), special tokens with parsing on/off, and a chat-formatted example. The Python reference's chat prefix independently reproduces the first 12 token IDs printed in the official `README-tokenizer.md` compatibility example (`248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046`).
- `crates/tokenizer/tests/qwen4_tokenizer.rs` loads a real Qwen4 GGUF carrying tokenizer metadata (via `QWEN4_TOKENIZER_GGUF`) and checks all six fixture cases exactly, decode roundtrips, and manual special/whitespace/Unicode checks. The run recorded in PROGRESS used only the **metadata-only shard 00001** (`10,948,032` bytes, zero tensors) downloaded to `$PREFIX/tmp/opencode/qwen4-q01`; it contains no tensor payloads. The file was not placed in `models/` and is not committed.

**Tokenizer caveat:** the official model card warns that `tokenizer-compat` Jinja tokenization can produce different token IDs from the custom tiktoken `Qwen4Tokenizer` in control-token cases; `tiktoken`/`transformers` were not installable on the Termux phone, so the independent oracle is the official `tokenizer-compat` BPE asset, not an executed tiktoken tokenizer. Q05 tokenizer equivalence is for the GGUF-embedded tokenizer metadata; prompt/chat parity against the official Python encoder remains an I03/Q05 follow-up risk.

## Reproduction commands

```sh
cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_config
QWEN4_TOKENIZER_GGUF=/path/to/shard-00001.gguf cargo test --locked -p rustllm-tokenizer --release --features qwen4 --test qwen4_tokenizer
cargo clippy --locked -p rustllm-core --features qwen4 --all-targets -- -D warnings
cargo clippy --locked -p rustllm-tokenizer --features qwen4 --all-targets -- -D warnings
cargo test --locked --workspace --release   # default features unchanged
```

Actual Q05 run outcomes on 2026-12-30: `qwen4_config` 3 passed; `rustllm-tokenizer --features qwen4` all unit/integration tests passed including 2 tokenizer fixture tests with the metadata-only shard; feature Clippy clean; default workspace tests exit 0; default workspace clippy exit 0; default stripped AArch64 `rustllm` 761,240 bytes.

## Still disabled / next steps

- **Generation is disabled.** `Qwen4Config`/layout validation does not construct a `Model`, engine, KV/recurrent state or logits. Q06–Q11 must build GDN, QSA, HC, PLE, MoE execution and hybrid state, then I01 wires a tiny complete model behind the feature and only then may generation be enabled.
- The generic `ModelConfig::from_gguf` path rejects `qwen4exp`; do not bypass this by aliasing to Qwen3.
- `Qwen4Config::from_shards` currently validates only the pinned `file_type=15` Q4_K_M tensor-type layout; other quant releases need explicit support and new tests.
- Official tiktoken `Qwen4Tokenizer` execution and full Jinja chat-template compatibility remain unverified (see caveat above).
- Default x86_64 binary size was not rebuilt locally; default compiled code is feature-gated unchanged and CI should confirm the ≤960,000 byte limit.
