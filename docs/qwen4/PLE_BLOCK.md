# Q09: Storage-backed PLE n-gram embeddings

Status: **Q09 complete — n-gram token history/hashing, row-ID mapping, PLE layer math and storage-backed IQ4_NL row lookup implemented behind opt-in features; verified against the Q03 `ple` fixture and a large sparse synthetic table with no table-sized allocation or scan.**

Generation remains disabled; engine/model integration is still pending.

## Pinned facts verified (Q01/Q02/Q03)

- Qwen4 target layer: GGUF `qwen4exp.ple.layers = [1]` (zero-based block 1, HF 1-based layer 2); `Q4_K_M` PLE families exist on block 1 only (`docs/qwen4/inventory.json`).
- PLE EOS token id: `qwen4exp.ple.eos_token_id = 248044`; PLE image token id `248056`.
- N-gram config: `ngram_size = 3`, `heads_per_ngram = 8` → `(3-1)*8 = 16` heads; `embedding_length_per_layer_input = 128`; `ple_embed_dim = 16*128 = 2048`.
- Head partitions: 16 prime-sized vocabularies with contiguous offsets and total padded to a multiple of 512 (`per_layer_token_embd.weight` rows = 160,003,584; Q02 inventory). Exact multipliers/offsets/vocab sizes are GGUF metadata (`ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`).
- Table tensor: `per_layer_token_embd.weight`, GGUF dims `[128, 160003584]` = 128-dim rows × 160,003,584, IQ4_NL (4 blocks × 18 = 72 bytes/row), owner **shard `00002-of-00003` (zero-based shard index 1)**, ~10.73 GiB. It is required and must never be omitted to fit RAM.
- Q03 fixture: 4 heads (2 heads/ngram × 2 n-grams), head dim 2, table shape `[424, 2]`, EOS 1, sequence `[4,5,1,7,8,9]` + continuation `[10]`, EOS reset at index 2 (`prefix_after_eos_row_ngram_ids = [83,137,245,406]`).

## API

### Kernels (`rustllm-kernels/qwen4-ple`, `crates/kernels/src/qwen4_ple.rs`)

| Item | Purpose |
|---|---|
| `PleRowSource` | Trait: `row_count`, `head_dim`, `read_row(row, dst) -> bool`; block fetches only selected rows |
| `PleConfig` | hidden, HC, PLE dim, conv kernel, n-gram size, heads/ngram, EOS, RMS eps, multipliers, head offsets/vocab sizes |
| `PleState` | Previous `ngram_size-1` token context (EOS-initialized) + raw short-conv history `[(K-1)*dilation, hc_dim]`; `reset()` refills EOS/zeros in place |
| `PleWorkspace` | Preallocated scratch for `max_tokens`; no per-token allocations; `scratch_bytes()` |
| `PleBlockWeights<'a>` | Weight views: dense FP32 or quantized `key_proj [hc_dim, ple_dim]` / `value_proj [hidden, ple_dim]`, zero-centred F32 `norm_key/query/conv [hc_dim]`, `conv1d [hc_dim, kernel]` as FP32 or BF16 vector |
| `PleBlockStages<'a>` | `ngram_ids [T, heads]`, `output [T, hc_dim]` plus last-token embeddings/key/key_normed/value/query_normed/gate/gated_value/gated_value_normed/conv_output |
| `ple_shifted_tokens` | Pure per-token history/shift helper with exact start/EOS reset semantics |
| `ple_row_ids` | Pure XOR/hash/partition mapping to row IDs (u128 arithmetic; exact remainder + offset) |
| `qwen4_ple_forward` | Full PLE block forward; no heap allocation |

### Core (`rustllm-core/qwen4`, `crates/core/src/qwen4_ple.rs`)

`Qwen4PleTable<'a>`:
- resolves `per_layer_token_embd.weight` via `SplitGguf::tensor` (owner shard, local location); validates 2-D `[head_dim, rows]` dims, non-zero sizes, exact `rows * row_bytes == view.byte_len()`, type IQ4_NL (pinned) or F32 (synthetic tests), and head-dim block divisibility at construction;
- `shard_index()` / `location()` identify the owning shard and local byte range; `rows_read()` diagnostic counter proves reads are on demand;
- `try_read_row(row, dst)` indexes only `row * row_bytes..(row+1)*row_bytes` in the owning shard's mmap view (`SplitTensorView::data`), calls `rustllm_kernels::dequantize_raw` into `dst` (`dequantize_iq4_nl` for IQ4_NL), and increments `rows_read`; out-of-range row / wrong `dst` length / bad range return errors;
- implements `PleRowSource`; no table-sized `Vec` is created and no row scan occurs.

## Equations and preprocessing order

Matches pinned `Qwen4MoeTextNGramEmbedding` / `Qwen4MoeTextPLELayer` (Transformers `312d00aa...`) and Q03 fixture:

1. Previous context = last `ngram_size-1` tokens (init/reset EOS). For current token `t`, `shifted[0]=t`; for `shift >= 1`, find last EOS in previous context, segment start after it; if `pos_in_segment >= shift && context_len >= shift` use `previous_context[context_len-shift]`, else EOS (this reproduces `_shift_right_ignore_eos` start/reset behavior).
2. For each n-gram order `n=2..=ngram_size`: `mixed = XOR_{p<n}(shifted[p] * layer_multiplier[p])`; for each head in that n-gram's block: `id = mixed % head_vocab_size[h] + head_offset[h]`.
3. Fetch only those `ngram_heads` rows from `PleRowSource`, contiguous into `embeddings [ple_embed_dim]` (head row dim = `ple_embed_dim / ngram_heads`).
4. `key = key_proj @ embeddings`; `key_normed = grouped_zero_centred_RMSNorm(key, group=hidden, 1+weight)`; `value = value_proj @ embeddings`; `query_normed = grouped_zero_centred_RMSNorm(hyper_input, group=hidden, 1+weight)`.
5. Per stream: `g = dot(key_normed_stream, query_normed_stream) / sqrt(hidden)`; `gate = sign(g) * sqrt(max(|g|, 1e-6))` (sign(0)=0); `gated_value_stream = sigmoid(gate) * value`.
6. `gated_normed = grouped_zero_centred_RMSNorm(gated_value, group=hidden, 1+weight)`; depthwise causal convolution over `gated_normed`, kernel `conv_kernel`, dilation `ngram_size`, state length `(K-1)*ngram_size`, SiLU activation; `output = gated_value + conv_out`.
7. Update history context to last `context_len` tokens. `reset()` restores EOS context and zeros conv state.

Real PLE state per sequence: conv history `9 * (4*2048) * 4 = 294,912` bytes + token history `2 * 4 = 8` bytes = **294,920 bytes (~288 KiB)**; table remains in its shard and is not loaded into RAM (only selected rows, 72 bytes each for IQ4_NL, are dequantized on demand).

## Verification

- `crates/kernels/tests/ple_block.rs` loads `docs/qwen4/fixtures/ple.json` and checks:
  - pure shifted-token and row-ID mapping including start and after-EOS reset (`[7, EOS, EOS] -> [83,137,245,406]`);
  - full prefix n-gram IDs exact, output and short-conv state within `1e-4` / cosine ≥ 0.9999, context after = `[8,9]`;
  - prefix-limited runs for every token: ngram IDs and all last-token stages (`embeddings`, `key`, `key_normed`, `value`, `query_normed`, `gate`, `gated_value`, `gated_value_normed`, `conv_output`, `output`) match fixture rows;
  - independent continuation token `[10]`: IDs, stages, short-conv state and context `[9,10]`; full prefix+continuation matches continuation row/state;
  - reset returns EOS context/zero conv state and matches fixture `reset_single_token`, differing from continuation;
  - empty call is a no-op; real-dimension state bytes asserted.
- `crates/kernels/tests/ple_block_zero_alloc.rs` asserts **0 allocations** for PLE prefill + reset + 4 incremental token/reset cycles after warmup (in-memory table source).
- `crates/core/tests/qwen4_ple_storage.rs`:
  - synthetic two-shard split with table in shard index 1; `Qwen4PleTable` reports `shard_index()==1`, `rows=17`, `head_dim=128`, `row_bytes=72`, location matches owning shard tensor; reads rows 0/7/16 and matches independent IQ4_NL `kvalues` dequantization; `rows_read` only increments for successful reads; bad rows/dst lengths rejected.
  - large sparse table: logical `2,000,000` rows × 72 bytes = `144,000,000` bytes with only 3 rows written; construction does zero row reads, three `read_row` calls return exact independently computed rows, `rows_read==3` (no scan/table-sized allocation).

Commands actually run:

```sh
cargo test --locked -p rustllm-kernels --release --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple
cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_ple_storage --test qwen4_config
cargo clippy --locked -p rustllm-kernels --features gdn,qwen4-qsa,qwen4-hc,qwen4-ple --all-targets -- -D warnings
cargo clippy --locked -p rustllm-core --features qwen4 --all-targets -- -D warnings
```

Outcomes: kernels library 31 tests passed; `ple_block` 1 and `ple_block_zero_alloc` 1 passed; `qwen4_ple_storage` 2 passed; `qwen4_config` 3 passed; feature Clippy clean for both crates. Default workspace tests/Clippy and binary size are recorded in PROGRESS.

## Limitations / remaining work

- PLE block accepts dense FP32 or zero-copy quantized linear weights and a BF16 `conv1d` vector; real Q4_K_M PLE tensors (`ple_key`/`ple_value` Q8_0, `ple_conv1d` BF16, F32 folded norms) are bound by `qwen4_split_weights` without per-token allocation (see [`QUANT_BINDING.md`](QUANT_BINDING.md)). Table row dequantization reuses IQ4_NL exactly; F32 is accepted for synthetic fixtures only.
- Single sequence, no padding/packed batch; token history is `u32` tokens and EOS reset semantics match pinned text-only path.
- `PleWorkspace` stores `[max_tokens, ngram_heads]` row IDs for stage/debug access; production integration may shrink or remove that buffer. No table-sized allocation exists in either path.
- Engine integration (PLE residual add into hyper streams, scheduling, state rollback, memory budget) remains Q10–Q11/I01. Generation is disabled.
- Default CLI features do not enable `qwen4-ple` or `qwen4`; default binary size unchanged. x86_64 binary size not remeasured locally.
