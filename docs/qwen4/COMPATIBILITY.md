# Qwen4-35B-A3B compatibility and pinned checkpoint (Q01)

Status: **Q01 complete — checkpoint pinned, no rustllm Qwen4 execution yet.**
Machine-readable source of truth: [`manifest.json`](manifest.json).

This document identifies the exact artifact, the independent reference sources, what is required for text-only generation, and what rustllm still lacks. All URLs and hashes below come from Hugging Face / GitHub API metadata, the pinned `convert.log`, and pinned source files. No model weights were downloaded locally.

> **Q02 update:** the real GGUF metadata and tensor inventory have now been extracted with bounded HTTP Range reads. See [`INVENTORY.md`](INVENTORY.md) and [`inventory.json`](inventory.json). This file remains the Q01 checkpoint-pinning record.

> **Q03 update:** deterministic FP32 component fixtures generated independently from the pinned Transformers equations are in [`FIXTURES.md`](FIXTURES.md) and `fixtures/`.

> **Q04 update:** read-only split-GGUF tensor access is implemented behind the opt-in `rustllm-core` feature `split-gguf` (`SplitGguf`, `SplitTensorView`, `SplitTensorLocation` in `crates/core/src/split_gguf.rs`). Default builds are unchanged; Q05 still needs to wire this into model configuration/loading.

> **Q05 update:** experimental load-only validation and Qwen4 tokenizer support are implemented behind opt-in features (`rustllm-core/qwen4`, `rustllm-tokenizer/qwen4`). See [`LOAD_ONLY.md`](LOAD_ONLY.md). Generation remains disabled; Q06–Q11 operators are still missing.

> **Q06 update:** the complete FP32 Gated DeltaNet block (projections, causal conv, gates, grouped recurrence/state, gated norm, output projection) is implemented behind `rustllm-kernels/gdn`; see [`GDN_BLOCK.md`](GDN_BLOCK.md). Engine/model integration remains pending.

> **Q07 update:** the complete single-sequence FP32 Qwen Sparse Attention + indexer block (cached KV/group/tail state, deterministic selection, sparse attention, gate, projection) is implemented behind `rustllm-kernels/qwen4-qsa`; see [`QSA_BLOCK.md`](QSA_BLOCK.md). Engine/model integration remains pending.

> **Q08 update:** exact FP32 Qwen4 hyper-connections, residual joins and final mixer are implemented behind `rustllm-kernels/qwen4-hc`; see [`HC_BLOCK.md`](HC_BLOCK.md). Engine/model integration remains pending.

> **Q09 update:** storage-backed PLE n-gram row mapping/layer math and IQ4_NL table reader are implemented behind `rustllm-kernels/qwen4-ple` and `rustllm-core/qwen4`; see [`PLE_BLOCK.md`](PLE_BLOCK.md). Engine/model integration remains pending.

> **Q10 update:** Qwen4 routed/shared MoE block and cache/direct/disabled-cache fixture verification are implemented behind `rustllm-kernels/qwen4-moe` and `rustllm-core/qwen4`; see [`MOE_BLOCK.md`](MOE_BLOCK.md). Engine/model integration remains pending.

> **Q11 update:** hybrid per-layer state, shared reusable workspaces, exact allocation-size prediction, reset/prompt-splitting/session checks, explicit rollback/GPU/speculation rejection, and CPU memory planning are implemented behind `rustllm-core/qwen4`; see [`HYBRID_STATE.md`](HYBRID_STATE.md).

> **I01 update:** complete tiny Qwen4 FP32 model wiring (both attention types, PLE, hyper-connections, routed/shared MoE, final mixer, lm_head, split prefill and incremental decode) passes the independent composite fixture with zero-allocation forward after warmup; see [`MODEL_TINY.md`](MODEL_TINY.md). CLI generation remains disabled and real Q4_K_M loading is later work.
> **I03 binding prerequisite update:** mixed-quant Q4_K/Q8_0/BF16/F32/IQ4_NL split-GGUF tensor binding (`qwen4_split_weights`) and streaming Q4_K routed-expert bank are implemented behind `rustllm-core/qwen4` and verified on a synthetic quantized fixture against an equivalent dequantized FP32 model, with fused-row splitting, norm un-folding, selected-expert/table-read proof and zero-allocation forward; see [`QUANT_BINDING.md`](QUANT_BINDING.md). Real Qwen4-35B-A3B weights are still not downloaded/executed locally; I02/I03 hosted execution remains BLOCKED: infrastructure and CLI generation remains disabled.
> **I03 CLI wiring prerequisite update:** opt-in `rustllm-cli/qwen4` now provides `run`/`logits` over split Qwen4 GGUFs using the mixed-quant binding, chunked prompt prefill, incremental decode, sampling/stops, `--stats`, `--token-trace` and logits output; verified end-to-end on a generated synthetic split fixture with explicit unsupported-option errors. Default CLI build is unchanged and real-checkpoint/tokenizer parity remains BLOCKED: infrastructure; see [`CLI_WIRING.md`](CLI_WIRING.md).
> **I02 update:** hosted feasibility preflight script and free-runner workflow saved and tested; local disk/RAM are insufficient, remote shard HEADs match exact sizes, and a free host with enough resources for both the 30.64 GiB artifact and pinned full reference is not yet verified. Status: **BLOCKED: infrastructure**; see [`HOSTED_FEASIBILITY.md`](HOSTED_FEASIBILITY.md).

## 1. Pinned sources

| Item | Pinned value |
|---|---|
| Official model | `Qwen/Qwen4-35B-A3B` (`main` → `c93e56b88723044caa5fb44d752795e41f7a0cc8`) |
| License | Apache-2.0 (both official model and GGUF repository) |
| Official config | `text_config.model_type = qwen4_moe`, `architectures = ["Qwen4MoeForConditionalGeneration"]`, `text_config` present |
| Selected GGUF repository | `ggml-org/Qwen4-35B-A3B-GGUF` (`main` → `3491e7cd686ae33d406931faf76db98fc6cb9c06`) |
| GGUF architecture key | `general.architecture = qwen4exp` (from `convert.log`; **not** `qwen4_moe` and not `qwen4`) |
| GGUF base model pin | `.src_sha` contains `PRIMARY=c93e56b88723044caa5fb44d752795e41f7a0cc8`; `convert.log` indexes the 33 official `model-*.safetensors` files |
| Independent Transformers reference | `huggingface/transformers` commit `312d00aad03056da5ae56c1302b5db594b92e711`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` (blob SHA-1 `bf84828e31f7c0ca03f5e655b5df46cb2bda1475`) |
| llama.cpp support PR | <https://github.com/ggml-org/llama.cpp/pull/33626> (merged 2026-12-03, merge commit `74e7f44650e264c311e777cd894e24f9847dc050`) |
| llama.cpp conversion build | `d6affb538d63b02a8d7166b8a0ff3a1add18d522` (short `d6affb5`, date 2026-12-13), recorded by `convert.log`; this commit modifies `conversion/qwen4exp.py` and `src/models/qwen4exp.cpp` |

Evidence for the llama.cpp revision:

- `ggml-org/Qwen4-35B-A3B-GGUF` `README.md` line 32 links PR #33626 for `qwen4_moe` support.
- `convert.log` lines 2235, 3309, 4687, 7254, 7351 all record:
  `version: 1.1.1-dev (build 1, commit d6affb5)`.
- At `d6affb538d63b02a8d7166b8a0ff3a1add18d522`, the repository contains `conversion/qwen4exp.py` (registers `Qwen4Exp*` and `Qwen4Moe*` classes) and `src/models/qwen4exp.cpp`, and `src/llama-arch.cpp` maps `LLM_ARCH_QWEN4EXP → "qwen4exp"`.
- The initial PR merge commit `74e7f446...` is earlier than `d6affb5`; use `d6affb5` as the conversion-matched reference revision unless a newer revision is independently verified.

**Do not reuse the old Qwen2.5 llama.cpp benchmark pin as evidence of Qwen4 support.**

## 2. Selected release: Q4_K_M (main text + PLE)

Selected `Qwen4-35B-A3B-Q4_K_M` because:

- It is the smallest Q4-class release in this repository (Q2_K is smaller but is a different quant class; Q8_0 is 45.64 GiB).
- It has no imatrix requirement (README line 26).
- Its observed quantizer types are `q4_K` (120 tensors), `q8_0` (304), `iq4_nl` (1), `bf16` (133), and `f32` (324), totaling 882 tensors. rustllm has kernels or dequantization fallbacks for these formats, although Qwen4 integration and real-model verification are still required.
- `llama-quantize` was invoked with type argument `Q4_K` and output name `Qwen4-35B-A3B-Q4_K_M.gguf` (`convert.log` line 3308). The repository's `Q4_K` shards are byte-identical to the `Q4_K_M` shards; use one naming scheme and never mix shards from different releases.

### Required shards, in order

All three files are required for text inference. Download only from the pinned revision URLs in `manifest.json`.

| # | Filename | Bytes | GiB | LFS SHA-256 |
|---:|---|---:|---:|---|
| 1 | `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 10,948,032 | 0.0102 | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| 2 | `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | 27,989,660,224 | 26.0674 | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| 3 | `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | 4,897,230,240 | 4.5609 | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |
| | **Total** | **32,897,838,496** | **30.6385** | |

Evidence: `manifest.json` shard entries were generated from `https://huggingface.co/api/models/ggml-org/Qwen4-35B-A3B-GGUF/tree/main?recursive=true&expand=false` at revision `3491e7cd...`; each file's reported size equals its LFS size and the digest is 64 hex characters. `convert.log` reports `split.count = 3` and `split.tensors.count = 882`; its main conversion used `--no-mtp`.

## 3. What is required for text-only, and what is optional

| Asset / data | Required for text? | Evidence and notes |
|---|---|---|
| The 3 `Q4_K_M` shards above | **Yes** | Main conversion uses `--no-mtp` and produces the three-shard text/PLE GGUF (`convert.log` line 5 and lines 1187–1189; metadata lines 3365–3378). |
| PLE n-gram table | **Yes (inside main shards)** | Tensor `per_layer_token_embd.weight`, IQ4_NL, recorded shape `[128, 160003584, 1, 1]` (`convert.log` line 3802; README lines 26, 30). It is about **10,986.57 MiB (10.73 GiB)** of the Q4_K_M artifact. It must not be dropped to meet a RAM target. README says llama.cpp lazy-loads it under `--lazy-mode auto`. |
| Tokenizer | **Yes (embedded in main shards)** | Main GGUF metadata contains `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen4`, 248,320 tokens, 247,587 merges, EOS ID 248046, padding ID 248044, and a chat template (`convert.log` lines 3365–3378). See tokenizer caveat below. |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (614,194,208 B) | No | Vision encoder only. Converted by a separate `convert_hf_to_gguf.py ... --mmproj` invocation (`convert.log` line 1806); README line 31 calls it the Q8_0 mmproj for the vision encoder. |
| `mtp-Qwen4-35B-A3B-*.gguf` sidecars (BF16 / Q8_0 / Q4_0) | No for base greedy generation | MTP is converted separately with `--mtp` (`convert.log` line 1465) and quantized separately (`convert.log` lines 7253, 7350). README line 31 calls them MTP sidecars for speculative decoding. Do not include them in the Q01 text-only baseline. |

**Text-only execution is inferred, not yet run.** The main GGUF was converted with `--no-mtp` and the mmproj is a separate file, but Q01 did not execute llama.cpp, rustllm, or any model. Q02/I03 must verify text-only behavior directly.

### Tokenizer caveat

The official repository ships a custom `Qwen4Tokenizer` that depends on `tiktoken` and requires `trust_remote_code=True`; `tokenizer-compat/` Jinja files are compatibility-only and the official `README-tokenizer.md` explicitly warns that tokenizing the rendered template can produce different token IDs from the reference tokenizer. The GGUF embeds a GPT-2-style tokenizer (`tokenizer.ggml.pre = qwen4`) and a chat template. Do not assume GGUF chat-template tokenization equals the reference tokenizer until Q05 compares exact token IDs.

EOS also needs care:

- Official `config.json`: `bos_token_id = 248044`, `eos_token_id = 248044`.
- Official `generation_config.json`: `eos_token_id = [248046, 248044]`, `pad_token_id = 248044`.
- GGUF metadata: `tokenizer.ggml.eos_token_id = 248046`, `padding_token_id = 248044`, PLE EOS = 248044.

Q05 must resolve this from the pinned reference and tests, not guess.

## 4. Architecture facts from pinned sources

Official `config.json` (`text_config`, pinned revision) and GGUF metadata agree on the following high-level layout:

| Component | Published / observed values |
|---|---|
| Layers | 40 total: 30 `linear_attention` + 10 `full_attention` (full attention at indices 3, 7, …, 39; interval 4) |
| Hidden size | 2,048 |
| Gated DeltaNet (linear layers) | 16 key heads, 32 value heads, key/value head dim 128, causal conv kernel 4, FP32 state; GGUF `ssm.inner_size = 4096`, `ssm.group_count = 16`, `ssm.time_step_rank = 32` |
| Qwen Sparse Attention (full layers) | 16 query heads, 2 KV heads, head dim 256, partial RoPE dimension 64 (`rope_theta = 1e7`), grouped KV; config `rope_parameters` has `mrope_section = [11, 11, 10]`, GGUF `rope.dimension_sections = [11, 11, 10, 0]` |
| QSA indexer | 4 index query heads, 1 shared key head, index dim 128, compression ratio 4, budget 2,048 tokens (512 blocks), partial group tail; GGUF `attention.indexer.*` keys |
| MoE | 256 routed experts, top-8 plus one shared expert; hidden act SiLU; routed and shared intermediate size 512; gate projections and gate-inp tensors |
| Hyper-connections | 4 residual streams (`hc_count = 4`), bottleneck rank 256 (`hc_lowrank = 256`); separate attention/FFN norm, down/up and inject projections; final output HC mixer |
| PLE n-gram embeddings | Layer index 1 in GGUF = layer 2 in HF 1-based config; n-gram size 3; 8 heads per n-gram; 16 heads with offsets/vocab sizes and exact multipliers; conv kernel 4; IQ4_NL embedding table 160,003,584 rows × 128 |
| Output | Vocab 248,320, untied embeddings (`tie_word_embeddings = false`), sigmoid output gate, final HC mixer; context length 1,048,576 native |
| MTP | 1 layer in a separate sidecar; not part of Q01 text baseline |
| Vision | Separate Q8_0 mmproj; Qwen3-VL-style vision tower; not required for text-only |

## 5. Expected operators/tensor families vs. current rustllm support

| Area / expected operator or tensor family | Evidence in pinned artifact | Current rustllm status | Task that must close it |
|---|---|---|---|
| `qwen4exp` metadata and configuration | `convert.log` lines 3315–3378; 40 layers, GDN/QSA/HC/PLE metadata | **Missing.** `crates/core/src/config.rs` rejects unknown architectures; no Qwen4 variant. | Q05 |
| Split GGUF mapping | `split.no`, `split.count = 3`, `split.tensors.count = 882`; shard files above | **Missing.** Existing `GgufFile` maps one file; no multi-shard tensor resolver. | Q04 |
| Gated DeltaNet block | `attn_qkv_gate`, `ssm_conv1d`, `ssm_beta_alpha`, `ssm_a`, `ssm_dt.bias`, `ssm_norm`, `ssm_out`; `ssm_*` metadata | **Prototype only.** `crates/kernels/src/gdn.rs` is feature-gated and allocating; no causal conv, production step path, or engine state. | Q06 |
| Qwen Sparse Attention + indexer | `attn_q`, `attn_k`, `attn_v`, `attn_q/k_norm`, `attn_output`, `indexer.q_proj`, `indexer.k_proj`, `indexer.q/k_norm`; compress ratios and top-k metadata | **Prototype only.** `crates/kernels/src/qwen4_qsa.rs` covers cache-free selection; no cached group summaries, incremental KV/index state, tail handling, or sparse gather. | Q07 |
| Hyper-connections | `hc_attn_norm`, `hc_attn_up`, `hc_attn_down_inject`, `hc_ffn_norm`, `hc_ffn_up`, `hc_ffn_down_inject`, `output_hc_*` | **Missing.** Existing transformer layers use one residual stream. | Q08 |
| PLE n-gram embeddings | `per_layer_token_embd.weight` (IQ4_NL) and `blk.1.ple_key/value/norm_*/conv1d` | **Missing.** IQ4_NL scalar row dequantization exists, but no storage-backed n-gram hash lookup, history state, projection/gating/conv, or table-sized allocation strategy. | Q09 |
| Routed and shared MoE | `ffn_gate_inp`, `ffn_gate/up/down_exps`, `ffn_gate_inp_shexp`, `ffn_gate/up/down_shexp` | **Partially reusable, not integrated.** Existing MoE supports uniform top-k experts and one shared expert, but Qwen4 router normalization/gating, shared gate semantics and expert streaming need exact verification. Never load all 256 routed experts to route. | Q10 / I01 |
| Output head and final mixer | `token_embd.weight`, `output.weight`, `output_hc_down/up/norm` | Standard untied output head exists; HC mixer and output gate are missing. | Q08 / I01 |
| KV, recurrent, convolution and PLE sequence state | 30 linear layers × FP32 recurrent state; 10 full layers × sparse-KV state; indexer summaries; PLE history; HC streams | **Missing.** Existing KV cache handles standard dense layers only; no memory planning for hybrid state. | Q11 |
| Tokenizer and chat | GGUF `tokenizer.ggml.*`; official `tokenization_qwen4.py`, `encoding_qwen4.py`, `tiktoken.model` | **Not verified / likely incomplete.** GGUF BPE metadata exists, but Qwen4 pre-tokenization/`qwen4` mode, control-token IDs and reference-parity tests are absent. Jinja chat templates are not evaluated by rustllm. | Q05 |
| Quantization paths | Q4_K_M type counts: q4_K 120, q8_0 304, iq4_nl 1, f32 324, bf16 133 | Q4_K/Q8_0 kernels exist; IQ4_NL has a native AArch64 NEON dotprod matvec and streaming table row read, with dequantize-row fallback elsewhere; BF16 uses dequantize-row fallback. No Qwen4 full-model test. | Q02/Q09/I01/I05 |
| MTP sidecars / speculative decoding | `mtp-*.gguf`, `nextn.*` tensors; 1 MTP layer | **Not supported.** Do not enable speculation until recurrent/conv state rollback exists and the sidecar is separately validated. | after I03 / I05 |
| Vision encoder | `mmproj-Qwen4-35B-A3B-Q8_0.gguf`; `v.blk.*` tensors | **Out of scope for text-only v1.** | not required for Q01–I05 |

## 6. Storage requirement

| Item | Value |
|---|---:|
| Selected 3-shard download | 32,897,838,496 bytes = 30.6385 GiB |
| Artifact floor before any temporary files | 30.6385 GiB |
| Recommended free space before a hosted run | **40 GiB** (artifact + ~9.36 GiB headroom for toolchain, logs, reference build and temporary files) |
| Free hosted capacity verified in Q01 | **No — `null` in manifest; I02 must verify** |
| Local phone policy | **Do not download.** The artifact is ~82× the <400 MB local GGUF limit. |

Do not create a second complete copy of the model. Verify each file's pinned size and SHA-256 before use. Hosted storage/RAM checks must happen before any download (I02).

## 7. Explicit unknowns and next checks

- **Q02:** extract actual GGUF metadata, tensor names/dims/types, offsets and shard ownership with a bounded inspector (HTTP Range only if 206 and exact `Content-Range`; never save tensor payloads). Confirm the `qwen4exp` tensor inventory against `convert.log` and the table above.
- **Q02/Q05:** confirm whether text-only execution without `mmproj`/MTP works in the matched llama.cpp revision; the separate conversion outputs strongly suggest yes, but that run is **NOT RUN**.
- **Q05:** resolve GGUF-vs-official tokenizer and EOS differences with independent reference token IDs; do not assume chat-template tokenization matches `Qwen4Tokenizer`.
- **Q03:** verify the pinned Transformers equations and generate independent fixtures (FP32 reference math; deterministic seeds and tolerance). Do not use rustllm output as expected values.
- **I02:** find a free host with verified storage, RAM, download access and time limits before fetching the 30.64 GiB artifact.

No claim of Qwen4 compatibility, correctness, speed, or memory footprint is made by Q01.
