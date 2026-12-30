# Qwen4-35B-A3B GGUF inventory (Q02)

Status: **Q02 complete — real metadata/tensor-info inventory extracted without downloading tensor payloads.**
Selected artifact: pinned `Q4_K_M` three-shard release from [`manifest.json`](manifest.json).
Compact machine-readable inventory: [`inventory.json`](inventory.json) (882 tensors, 63 metadata keys, 43 tensor families).

## How it was produced

```sh
python3 scripts/gguf_inspect.py manifest --manifest docs/qwen4/manifest.json --out docs/qwen4/inventory.json
python3 -m unittest discover -s scripts -p 'test_*.py' -v
```

- `scripts/gguf_inspect.py` reads only the GGUF header, metadata and tensor-info table. It never requests tensor data ranges and never writes raw metadata/payload files.
- Remote reads use HTTP Range requests. A `bytes=0-0` probe discovers the length; every response must be `206` with the exact requested `Content-Range`. A `200` response is closed and rejected **without reading its body**. The shared response cap defaults to 32 MiB (`33,554,432` bytes).
- This run used 14 range requests and 11,079,107 response bytes (10.57 MiB), far below the 32 MiB cap. Shard 00001 accounts for 10,948,033 bytes; shards 00002 and 00003 account for 65,537 bytes each (probe + one header chunk).
- All three headers fit under the cap; the hosted-runner fallback was not needed. No full weight download or local model storage was used.
- Synthetic tests: **11 tests pass** (`python3 -m unittest discover -s scripts -p 'test_*.py' -v`), including HTTP Range/local equivalence, exact-Content-Range enforcement, 200-without-reading-body, byte-budget rejection before request, local header cap, corrupt/truncated magic, overlap rejection, unknown-type ticket, expected-type mismatch, and independent `llama-gguf` comparison.
- Independent tooling check: local `llama-gguf` (`version: 1.2.0 (build 0, commit unknown)`) run on the synthetic split fixture (`llama-gguf FILE r n`) agreed with all 5 inspected tensor names, byte sizes and relative offsets. The test that invokes it executed and passed (not skipped).
- Independent conversion-log cross-check: all **882/882** tensor names, GGUF dimensions and final quant types in this inventory match the Q4_K_M quantizer section of `convert.log`; final type counts also match (after case normalization: `q4_K` ↔ `Q4_K`, etc.).

## Reconciliation and shard ownership

| Shard index (JSON, 0-based) | Filename | split.no | Declared tensors | Inspected tensors | File bytes (from Content-Range) | data_offset | data_extent_end | trailing | Range reqs | Response bytes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 0 | 0 | 0 | 10,948,032 | 10,948,032 | 10,948,032 | 0 | 10 | 10,948,033 |
| 1 | `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | 1 | 118 | 118 | 27,989,660,224 | 8,768 | 27,989,660,224 | 0 | 2 | 65,537 |
| 2 | `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | 2 | 764 | 764 | 4,897,230,240 | 48,032 | 4,897,230,240 | 0 | 2 | 65,537 |
| **Total** | 3 shards | 0..2 | 882 | **882** | **32,897,838,496** | 11,004,832 | **32,897,838,496** | **0** | **14** | **11,079,107** |

- Actual `general.architecture`: **`qwen4exp`**. `general.file_type = 15` (final Q4_K_M value; the BF16 source log had 32) and `general.quantization_version = 2`.
- Split keys agree across all three shards: `split.no` = [0, 1, 2], `split.count` = [3, 3, 3], `split.tensors.count` = [882, 882, 882]. The shard order in the manifest matches `split.no` 0,1,2.
- `split.tensors.count = 882` equals the sum of inspected shards `0 + 118 + 764 = 882`; all 882 tensor names are unique across shards.
- **Byte reconciliation:** sum of shard file sizes (32,897,838,496) equals manifest `total_bytes` (32,897,838,496); sum of tensor payload bytes (32,886,833,664) + sum of shard `data_offset` (11,004,832) = 32,897,838,496; trailing bytes = 0. Per-shard `data_extent_end - data_offset` equals tensor payload bytes, so no inter-tensor alignment gaps were observed. Every relative tensor offset is a multiple of 32 and every tensor ends within its shard file.
- **Important ownership:** shard `00001-of-00003` is **metadata-only** (`0` tensors; `data_offset = file size = 10,948,032`). Shard `00002-of-00003` has 118 tensors, including the giant PLE table `per_layer_token_embd.weight`; shard `00003-of-00003` has 764 tensors. A loader must use all three shards; shard 00001 is not the model by itself.

### Quant type counts and bytes

| Type | Tensor count | Payload bytes | GiB | convert.log count match |
|---|---:|---:|---:|---|
| `F32` | 324 | 90,952,192 | 0.0847 | yes |
| `Q8_0` | 304 | 2,775,531,520 | 2.5849 | yes |
| `BF16` | 133 | 380,698,624 | 0.3546 | yes |
| `Q4_K` | 120 | 18,119,393,280 | 16.8750 | yes |
| `IQ4_NL` | 1 | 11,520,258,048 | 10.7291 | yes |
| **Total** | **882** | **32,886,833,664** | **30.6283** | |

All five quant types present are known to the inspector and have at least a rustllm kernel or dequantize-row fallback. `prerequisite_tickets` is empty: no unknown quant type and no unmapped tensor family was found.

## Metadata inventory

Shard `00001` carries **63 metadata keys**; shards `00002` and `00003` each carry only the three split keys (`split.no`, `split.count`, `split.tensors.count`). The merged inventory records all 63 keys, their types, which shards contain them, and consistency across shards in `inventory.json` (`metadata_fields` and `shards[*].metadata`). Shard 00001 key types: `uint32`=33, `array`=11, `string`=8, `float32`=4, `bool`=3, `int32`=2, `uint16`=2.

Selected actual metadata values from shard 00001:

| Key | Type | Actual value |
|---|---|---|
| `general.architecture` | string | `qwen4exp` |
| `general.name` | string | `Qwen4-35B-A3B` |
| `general.size_label` | string | `256x23B` |
| `general.license` | string | `apache-2.0` |
| `qwen4exp.block_count` | uint32 | `40` |
| `qwen4exp.context_length` | uint32 | `1048576` |
| `qwen4exp.embedding_length` | uint32 | `2048` |
| `qwen4exp.attention.head_count` | uint32 | `16` |
| `qwen4exp.attention.head_count_kv` | uint32 | `2` |
| `qwen4exp.attention.key_length` | uint32 | `256` |
| `qwen4exp.attention.value_length` | uint32 | `256` |
| `qwen4exp.rope.dimension_count` | uint32 | `64` |
| `qwen4exp.rope.dimension_sections` | array | `[11, 11, 10, 0]` |
| `qwen4exp.rope.freq_base` | float32 | `10000000.0` |
| `qwen4exp.attention.layer_norm_rms_epsilon` | float32 | `9.999999974752427e-07` |
| `qwen4exp.full_attention_interval` | uint32 | `4` |
| `qwen4exp.attention.recurrent_layers` | array | `[True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False]` |
| `qwen4exp.attention.compress_ratios` | array | `[0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4]` |
| `qwen4exp.expert_count` | uint32 | `256` |
| `qwen4exp.expert_used_count` | uint32 | `8` |
| `qwen4exp.expert_feed_forward_length` | uint32 | `512` |
| `qwen4exp.expert_shared_feed_forward_length` | uint32 | `512` |
| `qwen4exp.ssm.conv_kernel` | uint32 | `4` |
| `qwen4exp.ssm.state_size` | uint32 | `128` |
| `qwen4exp.ssm.group_count` | uint32 | `16` |
| `qwen4exp.ssm.time_step_rank` | uint32 | `32` |
| `qwen4exp.ssm.inner_size` | uint32 | `4096` |
| `qwen4exp.hyper_connection.count` | uint32 | `4` |
| `qwen4exp.hyper_connection.low_rank` | uint32 | `256` |
| `qwen4exp.attention.indexer.head_count` | uint32 | `4` |
| `qwen4exp.attention.indexer.key_length` | uint32 | `128` |
| `qwen4exp.attention.indexer.top_k` | uint32 | `2048` |
| `qwen4exp.ple.layers` | array | `[1]` |
| `qwen4exp.ple.ngram_size` | uint32 | `3` |
| `qwen4exp.ple.heads_per_ngram` | uint32 | `8` |
| `qwen4exp.ple.conv_kernel` | uint32 | `4` |
| `qwen4exp.ple.eos_token_id` | uint32 | `248044` |
| `qwen4exp.ple.image_token_id` | uint32 | `248056` |
| `qwen4exp.embedding_length_per_layer_input` | uint32 | `128` |
| `qwen4exp.ple.layer_multipliers` | array | `[23703573157769, 20109073645365, 8052911324071]` |
| `qwen4exp.ple.head_offsets` | array | `[0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]` |
| `qwen4exp.ple.head_vocab_sizes` | array | `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]` |
| `general.sampling.top_k` | int32 | `20` |
| `general.sampling.top_p` | float32 | `0.949999988079071` |
| `general.sampling.temp` | float32 | `1.0` |

Tokenizer summary (embedded in shard 00001; `general.type = model`, not a standalone tokenizer file):

| Field | Actual value |
|---|---|
| `model` | `gpt2` |
| `pre` | `qwen4` |
| `token_count` | `248320` |
| `token_type_count` | `248320` |
| `scores_count` | `None` |
| `merge_count` | `247587` |
| `eos_token_id` | `248046` |
| `padding_token_id` | `248044` |
| `bos_token_id` | `None` |
| `unk_token_id` | `None` |
| `add_bos_token` | `false` |
| `add_eos_token` | `false` |
| `chat_template_present` | `true` |
| `tokenizer.chat_template` | 11670 chars; sha256 `fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f` |
| `tokenizer.ggml.tokens` | 248320 strings; sha256 `b7f4906b5bf6a845baf3f41fdcdcd70f0f2f234eb702aabb830ce1536604e5d6` |
| `tokenizer.ggml.merges` | 247587 strings; sha256 `a03ec8e1a8fc69401c889dcbe881f59aa304a924aeb9e6a18e991d3ce771e218` |
| `tokenizer.ggml.token_type` | 248320 int32; sha256 `39e0a506ff6f3a62269875ea731f098f4570587ba4d7ee2ceb269001fab60aff` |

Tokenizer caveat remains for Q05: GGUF stores `gpt2`/`qwen4` metadata and a compatibility chat template; the official reference is a custom `tiktoken` `Qwen4Tokenizer`. The GGUF has no `tokenizer.ggml.scores` key. Do not assume prompt/chat token IDs match the official reference until tested.

## Required tensor families: consumer, observed shape and support status

All 43 GGUF families in the main Q4_K_M model are listed. `Layers` are GGUF block indices (0-based); shapes are actual GGUF dimensions. Shard numbers in this table are 1-based file sequence numbers (`2` = `00002-of-00003`; JSON `shard` values are 0-based). All families are required for the base text model; none is an optional sidecar.

| GGUF family | n | Consumer | Observed shape; quant; layers | Shard(s) | rustllm support → task |
|---|---:|---|---|---|---|
| `attn_k.weight` | 10 | QSA key projection (full attention layers) | `[2048,512]` Q8_0; layers 3,7,11,15,19,23,27,31,35,39 | 3 | existing projection primitive; QSA block MISSING → **Q07** |
| `attn_k_norm.weight` | 10 | QSA per-head key RMS norm | `[256]` F32; layers 3,7,11,15,19,23,27,31,35,39 | 3 | existing RMS norm primitive; QSA block MISSING → **Q07** |
| `attn_output.weight` | 10 | QSA output projection | `[4096,2048]` Q8_0; layers 3,7,11,15,19,23,27,31,35,39 | 3 | existing projection primitive; QSA block MISSING → **Q07** |
| `attn_q.weight` | 10 | QSA query projection (full attention layers) | `[2048,8192]` Q8_0; layers 3,7,11,15,19,23,27,31,35,39 | 3 | existing projection primitive; QSA block MISSING → **Q07** |
| `attn_q_norm.weight` | 10 | QSA per-head query RMS norm | `[256]` F32; layers 3,7,11,15,19,23,27,31,35,39 | 3 | existing RMS norm primitive; QSA block MISSING → **Q07** |
| `attn_qkv_gate.weight` | 30 | Gated DeltaNet QKV projection merged with output gate | `[2048,12288]` Q8_0; layers 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 | 3 | MISSING (GDN production path); reference prototype only → **Q06** |
| `attn_v.weight` | 10 | QSA value projection (full attention layers) | `[2048,512]` Q8_0; layers 3,7,11,15,19,23,27,31,35,39 | 3 | existing projection primitive; QSA block MISSING → **Q07** |
| `ffn_down_exps.weight` | 40 | routed expert down projection (expert FFN) | `[512,2048,256]` Q4_K; layers 0-39 | 2,3 | existing stacked MoE/projection primitive; Qwen4 layout, top-k and streaming integration pending → **Q10/Q05/I01** |
| `ffn_down_shexp.weight` | 40 | shared expert down projection | `[512,2048]` Q8_0; layers 0-39 | 2,3 | existing single shared expert path reusable; integration pending → **Q10** |
| `ffn_gate_exps.weight` | 40 | routed expert up/gate projection (expert FFN) | `[2048,512,256]` Q4_K; layers 0-39 | 2,3 | existing stacked MoE/projection primitive; Qwen4 layout, top-k and streaming integration pending → **Q10/Q05/I01** |
| `ffn_gate_inp.weight` | 40 | MoE router gate logits (256 experts, top-8) | `[2048,256]` F32; layers 0-39 | 2,3 | existing MoE router reusable; Qwen4 routing semantics and loader integration pending → **Q10/I01** |
| `ffn_gate_inp_shexp.weight` | 40 | shared-expert gate | `[2048]` F32; layers 0-39 | 3 | existing single shared-expert gate concept; exact Qwen4 semantics need verification → **Q10** |
| `ffn_gate_shexp.weight` | 40 | shared expert gate projection | `[2048,512]` Q8_0; layers 0-39 | 3 | existing single shared expert path reusable; integration pending → **Q10** |
| `ffn_up_exps.weight` | 40 | routed expert up projection (expert FFN) | `[2048,512,256]` Q4_K; layers 0-39 | 2,3 | existing stacked MoE/projection primitive; Qwen4 layout, top-k and streaming integration pending → **Q10/Q05/I01** |
| `ffn_up_shexp.weight` | 40 | shared expert up projection | `[2048,512]` Q8_0; layers 0-39 | 3 | existing single shared expert path reusable; integration pending → **Q10** |
| `hc_attn_down_inject.weight` | 40 | attention HC down projection merged with block injection | `[8192,260]` Q8_0; layers 0-39 | 3 | MISSING (hyper-connections) → **Q08** |
| `hc_attn_norm.weight` | 40 | attention hyper-connection stream norm | `[8192]` F32; layers 0-39 | 2,3 | MISSING (hyper-connections) → **Q08** |
| `hc_attn_up.weight` | 40 | attention HC up projection | `[256,8192]` Q8_0; layers 0-39 | 2,3 | MISSING (hyper-connections) → **Q08** |
| `hc_ffn_down_inject.weight` | 40 | FFN HC down projection merged with block injection | `[8192,260]` BF16; layers 0-39 | 3 | MISSING (hyper-connections) → **Q08** |
| `hc_ffn_norm.weight` | 40 | FFN hyper-connection stream norm | `[8192]` F32; layers 0-39 | 2,3 | MISSING (hyper-connections) → **Q08** |
| `hc_ffn_up.weight` | 40 | FFN HC up projection | `[256,8192]` BF16; layers 0-39 | 2,3 | MISSING (hyper-connections) → **Q08** |
| `indexer.k_norm.weight` | 10 | QSA indexer key norm | `[128]` F32; layers 3,7,11,15,19,23,27,31,35,39 | 3 | MISSING (QSA indexer) → **Q07** |
| `indexer.k_proj.weight` | 10 | QSA shared indexer key projection | `[2048,128]` BF16; layers 3,7,11,15,19,23,27,31,35,39 | 3 | MISSING cached indexer state/gather; cache-free reference prototype only → **Q07** |
| `indexer.q_norm.weight` | 10 | QSA indexer query norm | `[128]` F32; layers 3,7,11,15,19,23,27,31,35,39 | 3 | MISSING (QSA indexer) → **Q07** |
| `indexer.q_proj.weight` | 10 | QSA indexer query projection | `[2048,512]` BF16; layers 3,7,11,15,19,23,27,31,35,39 | 3 | MISSING cached indexer state/gather; cache-free reference prototype only → **Q07** |
| `output.weight` | 1 | LM output projection | `[2048,248320]` Q8_0; layers - | 3 | existing untied output head path; config/loader integration pending → **Q05/I01** |
| `output_hc_down.weight` | 1 | final hyper-connection mixer down projection | `[8192,256]` BF16; layers - | 3 | MISSING (hyper-connections) → **Q08** |
| `output_hc_norm.weight` | 1 | final hyper-connection mixer norm | `[8192]` F32; layers - | 3 | MISSING (hyper-connections) → **Q08** |
| `output_hc_up.weight` | 1 | final hyper-connection mixer up projection | `[256,8192]` BF16; layers - | 3 | MISSING (hyper-connections) → **Q08** |
| `per_layer_token_embd.weight` | 1 | PLE n-gram embedding table lookup at layer 2 (GGUF layer index 1) | `[128,160003584]` IQ4_NL; layers - | 2 | MISSING storage-backed PLE/hash lookup; IQ4_NL scalar dequant exists → **Q09** |
| `ple_conv1d.weight` | 1 | PLE causal convolution (kernel 4) | `[4,8192]` BF16; layers 1 | 3 | MISSING (PLE convolution/history) → **Q09** |
| `ple_key.weight` | 1 | PLE key projection | `[2048,8192]` Q8_0; layers 1 | 3 | MISSING (PLE pipeline) → **Q09** |
| `ple_norm_conv.weight` | 1 | PLE convolution norm | `[8192]` F32; layers 1 | 3 | MISSING (PLE pipeline) → **Q09** |
| `ple_norm_key.weight` | 1 | PLE key norm | `[8192]` F32; layers 1 | 3 | MISSING (PLE pipeline) → **Q09** |
| `ple_norm_query.weight` | 1 | PLE query norm | `[8192]` F32; layers 1 | 3 | MISSING (PLE pipeline) → **Q09** |
| `ple_value.weight` | 1 | PLE value projection | `[2048,2048]` Q8_0; layers 1 | 3 | MISSING (PLE pipeline) → **Q09** |
| `ssm_a` | 30 | Gated DeltaNet decay A parameter | `[32]` F32; layers 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 | 3 | MISSING (GDN state/decay) → **Q06** |
| `ssm_beta_alpha.weight` | 30 | Gated DeltaNet beta/decay gates (merged) | `[2048,64]` BF16; layers 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 | 3 | MISSING (GDN production path); reference prototype only → **Q06** |
| `ssm_conv1d.weight` | 30 | Gated DeltaNet causal depthwise convolution (kernel 4) | `[4,8192]` F32; layers 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 | 2,3 | MISSING (GDN convolution/state) → **Q06** |
| `ssm_dt.bias` | 30 | Gated DeltaNet time-step bias | `[32]` F32; layers 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 | 3 | MISSING (GDN state/decay) → **Q06** |
| `ssm_norm.weight` | 30 | Gated DeltaNet gated RMS norm | `[128]` F32; layers 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 | 3 | MISSING (GDN gated norm) → **Q06** |
| `ssm_out.weight` | 30 | Gated DeltaNet output projection | `[4096,2048]` Q8_0; layers 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 | 3 | MISSING (GDN production path) → **Q06** |
| `token_embd.weight` | 1 | input token embedding lookup | `[2048,248320]` Q8_0; layers - | 3 | existing core embedding path; config/loader integration pending → **Q05/Q11** |

## HF names vs GGUF names (kept separate)

HF names below are the official `Qwen/Qwen4-35B-A3B` checkpoint tensor names from `model.safetensors.index.json` at revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`; `{L}` is the HF layer index. GGUF names are the `qwen4exp` layout in the selected GGUF. Do not bind HF `gate_up_proj`/`index_qk_proj`/`ngram_embedding.shard_*` directly: the converter splits, merges or concatenates them as noted.

| GGUF family | HF source name(s) |
|---|---|
| `attn_k.weight` | `model.language_model.layers.{L}.self_attn.k_proj.weight` |
| `attn_k_norm.weight` | `model.language_model.layers.{L}.self_attn.k_norm.weight` |
| `attn_output.weight` | `model.language_model.layers.{L}.self_attn.o_proj.weight` |
| `attn_q.weight` | `model.language_model.layers.{L}.self_attn.q_proj.weight` |
| `attn_q_norm.weight` | `model.language_model.layers.{L}.self_attn.q_norm.weight` |
| `attn_qkv_gate.weight` | `model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight`<br>`model.language_model.layers.{L}.linear_attn.in_proj_z.weight` |
| `attn_v.weight` | `model.language_model.layers.{L}.self_attn.v_proj.weight` |
| `ffn_down_exps.weight` | `model.language_model.layers.{L}.mlp.experts.down_proj` |
| `ffn_down_shexp.weight` | `model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight` |
| `ffn_gate_exps.weight` | `model.language_model.layers.{L}.mlp.experts.gate_up_proj (gate half)` |
| `ffn_gate_inp.weight` | `model.language_model.layers.{L}.mlp.gate.weight` |
| `ffn_gate_inp_shexp.weight` | `model.language_model.layers.{L}.mlp.shared_expert_gate.weight` |
| `ffn_gate_shexp.weight` | `model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight` |
| `ffn_up_exps.weight` | `model.language_model.layers.{L}.mlp.experts.gate_up_proj (up half)` |
| `ffn_up_shexp.weight` | `model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight` |
| `hc_attn_down_inject.weight` | `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight`<br>`model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` |
| `hc_attn_norm.weight` | `model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight` |
| `hc_attn_up.weight` | `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` |
| `hc_ffn_down_inject.weight` | `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight`<br>`model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` |
| `hc_ffn_norm.weight` | `model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight` |
| `hc_ffn_up.weight` | `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` |
| `indexer.k_norm.weight` | `model.language_model.layers.{L}.self_attn.indexer.k_layernorm.weight` |
| `indexer.k_proj.weight` | `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight (last 128 rows)` |
| `indexer.q_norm.weight` | `model.language_model.layers.{L}.self_attn.indexer.q_layernorm.weight` |
| `indexer.q_proj.weight` | `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight (first 512 rows)` |
| `output.weight` | `lm_head.weight` |
| `output_hc_down.weight` | `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` |
| `output_hc_norm.weight` | `model.language_model.hyper_connection_mixer.hc_norm.weight` |
| `output_hc_up.weight` | `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` |
| `per_layer_token_embd.weight` | `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight .. shard_127.weight` |
| `ple_conv1d.weight` | `model.language_model.layers.1.ple.conv1d.weight` |
| `ple_key.weight` | `model.language_model.layers.1.ple.key_proj.weight` |
| `ple_norm_conv.weight` | `model.language_model.layers.1.ple.norm_conv.weight` |
| `ple_norm_key.weight` | `model.language_model.layers.1.ple.norm_key.weight` |
| `ple_norm_query.weight` | `model.language_model.layers.1.ple.norm_query.weight` |
| `ple_value.weight` | `model.language_model.layers.1.ple.value_proj.weight` |
| `ssm_a` | `model.language_model.layers.{L}.linear_attn.A_log` |
| `ssm_beta_alpha.weight` | `model.language_model.layers.{L}.linear_attn.in_proj_b.weight`<br>`model.language_model.layers.{L}.linear_attn.in_proj_a.weight` |
| `ssm_conv1d.weight` | `model.language_model.layers.{L}.linear_attn.conv1d.weight` |
| `ssm_dt.bias` | `model.language_model.layers.{L}.linear_attn.dt_bias` |
| `ssm_norm.weight` | `model.language_model.layers.{L}.linear_attn.norm.weight` |
| `ssm_out.weight` | `model.language_model.layers.{L}.linear_attn.out_proj.weight` |
| `token_embd.weight` | `model.language_model.embed_tokens.weight` |

Converter details confirmed from llama.cpp `conversion/qwen.py` and `conversion/qwen4exp.py` at `d6affb5`: HF `experts.gate_up_proj` splits on dim -2 into first-half gate / second-half up; HF `linear_attn.in_proj_qkv` + `in_proj_z` merge into `attn_qkv_gate`; `in_proj_b` + `in_proj_a` merge into `ssm_beta_alpha`; HF `indexer.index_qk_proj` splits into 512-row query + 128-row key projections; HF 128 PLE `ngram_embedding.shard_*` tensors concatenate into `per_layer_token_embd.weight`; hyper-connection down+inject pairs merge into `hc_*_down_inject.weight`; QSA/GDN group-V reordering is applied to linear-attention projections during conversion. Use the GGUF tensors as stored, not the HF orientation.

## Not in the main text baseline

- **MTP sidecars** (`mtp-Qwen4-35B-A3B-*.gguf`) are separate optional assets from `manifest.json`, not part of these 882 tensors. Do not include them in the base text model; MTP/speculation waits for state rollback (Q11/I05).
- **Vision mmproj** (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`) is a separate optional vision encoder, not required for text-only. Its `v.*` tensors are not in this inventory.
- **Other quant releases** (Q2_K, Q8_0, Q4_K alias) are not mixed into this inventory; see `manifest.json`.

## Open items after Q02

- **Q04:** implement split mapping with these exact shard ownership/offset rules; shard 00001 has zero tensors and must still supply metadata/tokenizer.
- **Q05:** use `qwen4exp` metadata, validate dimensions before allocation, and resolve tokenizer/EOS differences against the official reference.
- **Q06–Q11:** implement GDN, QSA/indexer, hyper-connections, storage-backed PLE lookup, routed/shared MoE, and hybrid state planning according to the family table.
- No missing quant type ticket was generated. Missing architecture operators remain tracked by Q06–Q11; no Qwen4 execution or parity is claimed yet.
