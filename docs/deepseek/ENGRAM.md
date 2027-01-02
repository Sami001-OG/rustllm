# DeepSeek Engram derivations in Rust (D02-local follow-up)

Status: **hash multipliers derived exactly in Rust (NumPy PCG64 port, verified
byte-for-byte against NumPy golden vectors); compressed-token map builder
implemented with a documented std-only normalizer subset; real `tokenizer.json`
loading and full Unicode normalization tables remain open gaps.**

Reference: `deepseek-ai/DeepSeek-V4.1-Flash-1214` revision
`1589ebaad349c28fa53ee02584ff0b48c1728522`, `inference/engram.py` sha256
`11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897`
(recorded in `docs/deepseek/manifest.json`).

Code: [`crates/core/src/deepseek/engram.rs`](../../crates/core/src/deepseek/engram.rs)
(feature `deepseek`), exposed as `rustllm_core::deepseek::engram`.

## Hash multipliers (`compute_hash_multipliers`) — exact port

`engram_hash_multipliers(layer_ids, max_ngram_size, compressed_vocab_size)`
reproduces `np.random.default_rng(10007 * layer_id).integers(0, bound,
(max_ngram_size,), dtype=np.int64) * 2 + 1` with
`bound = max(1, (i64::MAX // compressed_vocab_size) // 2)`:

- NumPy `SeedSequence(seed)` integer entropy splitting, pool mixing
  (`INIT_A`/`MULT_A`/`MIX_MULT_L`/`MIX_MULT_R`, `XSHIFT = 16`) and
  `generate_state(4, uint64)` (`INIT_B`/`MULT_B`, cyclic pool read, 8 uint32
  words viewed as 4 little-endian uint64).
- PCG64 XSL-RR 128/64 (`pcg64_set_seed`, `pcg_setseq_128_srandom_r`, step,
  output, buffered `next_u32`).
- `Generator.integers(..., endpoint=False, use_masked=False)` Lemire paths:
  `rng == 0`, 32-bit buffered path (`rng <= 0xFFFFFFFF`, including the
  `rng == 0xFFFFFFFF` `next_uint32` special case), 64-bit path with rejection,
  and `rng == u64::MAX`.

Verification: `scripts/engram_numpy_vectors.py` regenerates
[`fixtures/engram_numpy_vectors.json`](fixtures/engram_numpy_vectors.json)
(8 cases: tiny fixture shape, real config shape, 32-bit paths, 64-bit 5-gram,
range-clamped bound, vocab 1 max bound, multi-word seed) with NumPy 2.2.6 and
the pinned formula. `crates/core/tests/deepseek_engram.rs` asserts the Rust
derivation equals every vector byte-for-byte and that the tiny fixture config
derives the fixture's expected multipliers:

```sh
python3 scripts/engram_numpy_vectors.py
cargo test --locked -p rustllm-core --release --features deepseek --test deepseek_engram
cargo test --locked -p rustllm-core --release --features deepseek --test deepseek_tiny
```

Observed: 2/2 `deepseek_engram` tests and 2/2 `deepseek_tiny` tests passed.

The loader now derives multipliers from config
(`engram_layer_ids`, `engram_max_ngram_size`, `engram_compressed_vocab_size`);
the fixture no longer stores `engram_multipliers.weight` or
`engram_token_map.weight` tensors (176 tensors, down from 178).

## Compressed-token map (`build_compressed_token_map`) — documented subset

`build_compressed_token_map(tokens: &[&[u8]])` takes per-token decoded bytes
(what `rustllm_tokenizer::Tokenizer::token_bytes` returns; the real
`tokenizer.json` is not loadable by rustllm's GGUF-only tokenizer) and
reproduces the pinned pipeline:

`NFKC -> NFD -> StripAccents -> Lowercase -> replace [ \t\r\n]+ with " " ->
replace a lone " " with U+E000 -> strip whitespace -> replace U+E000 with " "`,
empty-normalized keys falling back to the original text, and tokens whose
decoded text contains U+FFFD (partial UTF-8 byte tokens) keyed by raw bytes
(equivalent to `engram.py`'s `id_to_token` fallback because vocabulary entries
are unique; stored in a separate key variant so raw and text keys never
collide). Compressed ids are dense and assigned in first-appearance order.

Implemented without the `tokenizers` crate or Unicode tables:

- NFKC folding of ASCII fullwidth forms `U+FF01..=U+FF5E` and the NFKC space
  characters (`U+00A0`, `U+2000..=U+200A`, `U+202F`, `U+205F`, `U+3000`);
- `NFD + StripAccents` for precomposed Latin letters in Latin-1 Supplement,
  Latin Extended-A/B and Latin Extended Additional whose decomposition is one
  ASCII letter plus combining marks (488 characters, folded to the base
  letter), and dropping combining diacritical marks `U+0300..=U+036F`;
- Unicode lowercase via `char::to_lowercase`, exact `[ \t\r\n]+` collapse,
  sentinel handling and whitespace trim.

**Remaining gap:** full Unicode NFKC/NFD compatibility and canonical
decomposition tables are not implemented (ligatures such as `ﬁ`, super/
subscripts, circled forms, Greek/Cyrillic/Hangul/CJK compatibility forms,
canonical reordering and locale-specific casing may map differently), and
`tokenizer.json` loading is still absent. A real-checkpoint run must supply
token bytes from a tokenizer with the same 129,280-token vocabulary and
`engram_compressed_vocab_size` from `inference/config.json`; the derived
`(lookup, compressed_size)` must satisfy `compressed_size ==
engram_compressed_vocab_size` as in `engram.py`.

`DeepSeekModel::from_checkpoint_with_token_map(ckpt, cfg, Some(map))` accepts
the derived map (validated: length == `vocab_size`, every entry in
`0..engram_compressed_vocab_size`, `engram_pad_token_id` in range). A legacy
`engram_token_map.weight` tensor is still honoured when no map is supplied;
absence is an explicit error naming the derivation function.
