# D01: DeepSeek-V4.1-Flash-1214 storage and format feasibility

Status: **metadata pinned; execution/loading BLOCKED: storage + format + infrastructure**. No model weights were downloaded, converted, loaded, or executed. This task repeats the Qwen4 Q01/Q02 metadata stages only and proves that the official checkpoint cannot fit local/free-hosted constraints as-is.

## Pinned official source

- Repository: `deepseek-ai/DeepSeek-V4.1-Flash-1214`, revision `1589ebaad349c28fa53ee02584ff0b48c1728522` (main resolved 2026-12-31).
- License: MIT. Public, ungated, not private. Hugging Face pipeline tag `image-text-to-text`.
- Created 2026-12-12T15:40:56Z; last modified 2026-12-14T15:00:11Z.
- Architecture: `DeepseekV41ForCausalLM`, `model_type` `deepseek_v41`, Transformers version field 5.6.0. `config.json` also defines a vision encoder (`deepseek_v41_vision`).
- Files: 85 files in the pinned tree, total 510,311,320,090 B (475.263 GiB). Includes 48 safetensors shards totaling **510,296,712,944 B (475.251 GiB)**, plus `tokenizer.json` (6,367,257 B), `model.safetensors.index.json` (7,470,294 B), `config.json`, inference/encoding reference code, chat template, and assets.
- `model.safetensors.index.json` has 96,085 weight-map entries and `metadata.total_size` 510,286,023,000 B. The inspected shard headers contain exactly 96,085 tensors whose payloads sum to that same 510,286,023,000 B.
- Pinned small-file SHA-256 hashes and the complete 48-shard list (with LFS SHA-256 and byte sizes) are recorded in [`manifest.json`](manifest.json). Header-derived metadata is in [`inventory.json`](inventory.json).

## Format actually used by the pinned files

`config.json` declares:

```json
"quantization_config": {
  "quant_method": "fp8",
  "activation_scheme": "dynamic",
  "weight_block_size": [32, 32],
  "scale_fmt": "ue8m0",
  "expert_dtype": "fp4"
}
```

The safetensors headers use five dtypes (byte totals and tensor counts from bounded metadata reads only):

| Dtype | Tensors | Payload bytes | GiB | Share |
|---|---:|---:|---:|---:|
| `I8` (packed FP4 expert weights) | 47,232 | 278,585,671,680 | 259.453 | 54.59% |
| `F8_E4M3` | 357 | 204,015,223,296 | 190.004 | 39.98% |
| `F8_E8M0` (UE8M0 scales) | 47,589 | 23,563,015,184 | 21.945 | 4.62% |
| `BF16` | 520 | 3,952,883,712 | 3.681 | 0.77% |
| `F32` | 387 | 169,229,128 | 0.158 | 0.03% |

Group view (top storage consumers):

| Group | Tensors | Bytes | GiB | Share |
|---|---:|---:|---:|---:|
| `layers.ffn.experts` (routed experts) | 92,160 | 288,777,830,400 | 268.945 | 56.59% |
| `layers.engram` (engram tables/projections) | 12 | 203,073,076,240 | 189.127 | 39.80% |
| `mtp` | 2,401 | 7,932,874,632 | 7.388 | 1.55% |
| `layers.attn` | 563 | 5,151,556,608 | 4.798 | 1.01% |
| `layers.ffn.shared_experts` | 240 | 1,416,960,000 | 1.320 | 0.28% |
| `embed` / `head` combined | 2 | 2,647,654,400 | 2.466 | 0.52% |
| `vision` + `aligner` | 263 | 970,506,240 | 0.904 | 0.19% |
| all remaining groups | — | 2,039,482,496 | 1.899 | 0.40% |

Observed tensor shapes and pinned reference source (small files only; not executed) establish these format details:

- **Routed expert weights are FP4 packed two values per `I8` byte along K.** Example: `layers.0.ffn.experts.0.w1.weight` is `I8` shape `[2304, 2560]`, i.e. logical `[2304, 5120]` FP4; its `w1.scale` is `F8_E8M0` shape `[2304, 160]` (one scale per 32 logical K elements, 1x32 blocks). There are 384 experts x 40 layers x 3 matrices (`w1`, `w2`, `w3`) = 46,080 expert weight tensors and 46,080 matching scale tensors.
- `inference/convert.py` (pinned revision) defines the FP4 table `[0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]`, extracts the low nibble then high nibble along K, and scales each 32-value block with `F8_E8M0` if run with `--expert-dtype fp4`. `inference/model.py` comments confirm `fp4_block_size = 32` and packed `[N, K//2]`.
- **FP8 E4M3 tensors use 32x32 blocks with UE8M0 scales.** Example: `layers.0.ffn.shared_experts.w1.weight` is `F8_E4M3` shape `[2304, 5120]` with `w1.scale` `F8_E8M0` shape `[72, 160]` = `(2304/32, 5120/32)`. Attention projections and shared experts follow this layout.
- **Engram embedding tables are enormous `F8_E4M3` row-scaled tables.** `layers.1.engram.embed.weight` is `F8_E4M3` `[384006168, 256]` = 98,305,579,008 B (91.555 GiB), and `layers.14.engram.embed.weight` is `[384016682, 256]` = 98,308,270,592 B (91.558 GiB). Their scale tensors are `F8_E8M0` `[rows, 8]` (one scale per 32 values along each 256-wide row). Combined engram weights + scales are 189.127 GiB.
- Architecture/config facts (from `config.json` / `inference/config.json`, not executed): 40 text layers, hidden 5120, 64 attention heads, 1 KV head, head_dim 512, Q/KV LoRA ranks 1280/1024, 8 output groups, 384 routed experts/top-6 plus 1 shared expert, sqrtsoftplus router, `swiglu_limit=10.0`, sliding window 128, compressed sparse attention with `compress_ratios` and two-level indexers (index top-k 512), hyper-connections multiplier 4, engram layers `[1, 14]` with n-gram 4 and vocab 16,000,000, 3 MTP/DSpark layers, and a vision encoder/aligner.
- **No GGUF release is published in the official repository.** Community conversions exist (for example `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` revision `d84dcdef7b153330554f89c54070152486b12b8f`), but are not official and are still enormous: its smallest listed quant, `UD-IQ1_S`, is 5 shards totaling 232,979,612,925 B (216.98 GiB); `UD-IQ2_XXS` is 279.84 GiB; `UD-Q4_K_XL` is 472.04 GiB. None can be stored or tested locally under the 400 MB GGUF policy, and none was downloaded or pinned as an execution artifact.

## Storage feasibility

| Constraint/place | Capacity or requirement | Result |
|---|---|---|
| Local rustllm GGUF policy | < 400 MB local model storage | Official artifact is 475.251 GiB → **impossible locally** |
| Local Termux disk at D01 time | ~0.86 GiB free of ~49 GiB (measured in I02 preflight) | Far below artifact or any community GGUF → **blocked** |
| Standard free GitHub Actions public runner (documented) | 14 GB guaranteed SSD; 16 GB RAM; 6 h job | 475 GiB artifact and any 217 GiB+ GGUF do not fit → **blocked** |
| Free Colab (observed/documented limits) | ~12.7 GiB RAM; disk varies (~60–226 GiB), dynamic limits | Even smallest 217 GiB community GGUF is not reliably storable, and official checkpoint is 2x larger → **blocked/unverified** |
| Native conversion output | `inference/README.md` writes one converted checkpoint per tensor-parallel rank (`MP=8` example); output size not measured | Requires additional storage beyond 475 GiB → **blocked** |

**Conclusion:** storage feasibility fails for every local/free option available without paid infrastructure. Format feasibility for rustllm also currently fails: the repository has no DeepSeek-V4.1 config, tokenizer parity, safetensors loader, FP8 E4M3/UE8M0 or packed-FP4 dequantization kernels, Engram, hyper-connection, sliding-window/compressed attention/indexer, MoE/router, hybrid state, MTP/DSpark, or vision handling. The 475.251 GiB official artifact cannot be downloaded or executed in this session.

## What was measured

Commands actually run:

```sh
# Metadata-only inspection of all 48 shards over HTTP Range (no tensor payload).
python3 scripts/safetensors_inspect.py manifest \
  --manifest docs/deepseek/manifest.json --out docs/deepseek/inventory.json

# Unit tests (offline synthetic headers + manifest behavior).
python3 -m unittest discover -s scripts -p 'test_safetensors_inspect.py' -v   # 7 tests OK
python3 -m unittest discover -s scripts -p 'test_*.py' -q                    # 34 tests OK
```

Measured results:

- 48 shards, 96,085 tensors, file bytes 510,296,712,944; payload bytes 510,286,023,000; headers 10,689,560 JSON bytes + 48 x 8-byte length fields = 10,689,944 B. All consistency checks passed: shard byte sum matches manifest; header+payload equals file size; dtype byte sum equals payload; payload equals `model.safetensors.index.json` `metadata.total_size`; tensor count equals weight-map entry count.
- Remote inspection used **144 Range requests** and **10,689,992 response bytes** (about 10.20 MiB) with a 32 MiB cap; no tensor payload bytes were requested or saved. The 8-byte probe/read requests explain the small difference from header+payload metadata bytes.
- Manifest SHA-256 and key small-file SHA-256 values are recorded in `docs/deepseek/manifest.json`.
- Tests cover valid mixed dtype headers, duplicate JSON keys, shape/dtype byte mismatches, gaps/overlaps/truncation, unsupported dtype, header-length cap, local manifest aggregation/consistency checks, and mismatched manifest/remote sizes.
- Skips/not run: no weights downloaded, no reference model execution, no tokenizer parity, no Rust changes, no kernels, no hosted run, no conversion.

## Remaining blockers and separate follow-on tickets

D01 is complete as a feasibility/pinning stage, but actual DeepSeek support remains blocked and should be split into separate tasks (no code assumed yet):

1. **Format/kernel tickets** (can start locally with small synthetic fixtures and pinned formulas, no 475 GiB artifact): safetensors/config loader; FP8 E4M3 with UE8M0 32x32 block scales and packed FP4 e2m1fn with 1x32 scales (including the low/high nibble order and `convert.py` FP4-to-FP8 cast path); sliding-window plus compressed sparse attention and two-level indexers; Engram lookup/compression; hyper-connections; sqrtsoftplus/noaux_tc router (384/top-6) and shared expert; hybrid state and memory planning; DSpark/MTP only after correct greedy decode.
2. **D02+ full-model validation** is **BLOCKED: storage/infrastructure**: it needs either the 475.251 GiB official checkpoint or a pinned community GGUF (smallest 216.98 GiB) on an authorized host with sufficient disk, RAM, and time, plus a memory-efficient reference plan. No paid service or credentials are used, and no artifact should be downloaded locally.
3. **Free hosted feasibility** repeats I02's conclusion: no verified free host can hold the official checkpoint (or the smallest community GGUF), let alone run a full reference alongside it. Any future hosted job must preflight disk/RAM first and refuse to fetch when insufficient.

## Explicit unknowns

- Exact upstream Transformers execution and tokenizer parity were not run locally; `inference/` and `config.json` are pinned source references only.
- No full-model logits, generated tokens, quality, or speed measurements exist for DeepSeek in rustllm.
- Conversion output size, runtime memory, and whether any free service could host a multi-hundred-GiB artifact are unverified and treated as infeasible unless measured on an authorized host.
- Community GGUF repositories were inspected only for storage-size feasibility; their hashes/provenance/quality are not validated and they are not selected as official artifacts.
