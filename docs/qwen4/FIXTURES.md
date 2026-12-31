# Qwen4 independent numerical fixtures (Q03)

Status: **Q03 complete — deterministic FP32 fixtures generated from the pinned Transformers equations.** They are independent of the Rust implementation; no Rust code or output generated any expected value.

## Pinned upstream source

| File | Revision / SHA-256 |
|---|---|
| `huggingface/transformers` | `312d00aad03056da5ae56c1302b5db594b92e711` |
| `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` | `c2db686744c4bec884daf5b17e626788e94b61a2a4828b2ac4f13bb6071d9432` |
| `src/transformers/masking_utils.py` | `02b57054f1090f847466869d7e7d4d73b2a43ed7ac36c4d97dd4bc52ac70bce3` |
| `src/transformers/models/qwen4_moe/configuration_qwen4_moe.py` | `5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a` |

URLs and hashes are repeated inside every fixture under `source`. The revision matches the Transformers reference pinned in [`manifest.json`](manifest.json). `modeling_qwen4_moe.py` and `configuration_qwen4_moe.py` SHA-256 values were also checked against the downloaded pinned files during Q03.

**Important environment caveat:** the Termux lab has neither PyTorch nor Transformers installed, so the pinned Transformers classes were **not executed** here. The reference implementation is a direct NumPy FP32 transcription of the pinned equations, with independent internal cross-checks (GDN chunk vs recurrent, QSA prefix-limited vs full-sequence, PLE manual hash rows, HC join recomputation, MoE output sum). Before I03 (real generation/quantized comparisons), a free hosted run should execute the pinned Transformers code on the same seeds/shapes to confirm the transcription within FP32 tolerance. This is recorded as an open risk in the handoff.

## Generation and verification

```sh
python3 scripts/qwen4_reference_fixtures.py --out docs/qwen4/fixtures
python3 -m unittest discover -s scripts -p 'test_*.py' -v
```

The generator is deterministic: `numpy.random.default_rng(PCG64)` with the stored per-fixture seed. `scripts/test_qwen4_reference_fixtures.py` regenerates every fixture into a temporary directory and requires byte-identical JSON. It also checks provenance, finiteness, shapes and structural invariants. On 2026-12-31: **22 script tests pass** (11 GGUF inspector + 11 fixture/reference tests, including the I01 composite model fixture; includes independent reference checks). Regenerating after any change is required and changes the hashes below.

## Stored fixtures

| File | Seed | Config summary | Bytes | SHA-256 | Generator invariant checks |
|---|---:|---|---:|---|---|
| [`fixtures/gdn.json`](fixtures/gdn.json) | 20903 (`0x51A7`) | hidden 12; 2 K heads / 4 V heads; k/v dim 4; conv kernel 4; silu conv; sigmoid gated norm | 104,426 | `ee2764dc95919e8fe9b443d5bc6568f584ceeb174c39b1d09212cbc1f65d49d6` | prefix→continuation vs full: max_abs 5.96e-8 output, 7.45e-9 state; chunk vs recurrent: 5.59e-9 output, 7.45e-9 state; reset output identical to fresh (0.0) |
| [`fixtures/qsa.json`](fixtures/qsa.json) | 38170 (`0x951A`) | hidden 8; 2 Q / 1 KV head; head dim 8; partial RoPE 0.25 (rotary dim 2); indexer 2 Q / 1 shared K head; index dim 4; compression 4; budget 4; T=13 | 91,913 | `a57f7fc977a2bd64dcbdf733afce1d03463621b840fdef2ae3af34ea1d5b9d62` | prefix-limited vs full rows max_abs 4.47e-8; all selected indices causal and self-selecting; minimum positive group-score gap 0.0309 (tie-free); boundaries at positions 3/4, 7/8, 11/12 stored |
| [`fixtures/gated_residual.json`](fixtures/gated_residual.json) | 19473 (`0x4C11`) | hidden 6; HC streams 4; low-rank 5; two HC joins + final mixer; T=3 | 57,610 | `c83e7805ee2605ae5754aa397c66a7f1b78b8e8c791968305b3fc827315602b9` | both join equations recomputed from expected fields; final mixer has no injection weights; all shapes checked |
| [`fixtures/ple.json`](fixtures/ple.json) | 2846 (`0xB1E`); config seed 12345 | hidden 6; HC 2; PLE dim 8; n-gram size 3; 2 heads/ngram (4 heads); 4 n-gram heads; prime base 101; table 424×2; kernel 4, dilation 3; EOS 1 | 89,019 | `5617ee8b5ac0058c8c7809c690a16a2bf3e8778c28e9627c8b2ea86b2b7412b6` | manual literal n-gram hash check for all 6 prefix tokens; EOS reset row `[7, EOS, EOS]` gives IDs `[83, 137, 245, 406]`; prefix→continuation max_abs 8.94e-8; context [8,9,10] vs reset [EOS,EOS,10] |
| [`fixtures/moe.json`](fixtures/moe.json) | 782 (`0x30E`) | hidden 8; 6 experts; top-2 + shared expert; routed inter 6; shared inter 5; silu; top-k renormalized; T=3 | 43,834 | `13d3e0d41622af1321300c9c191be512b90107e9365e6c8d816ff4020e378789` | min positive router-probability gap 0.007996 (tie-free at cutoff); selected experts unique per token; routing weights sum to 1; output = expert + shared-gated output |
| [`fixtures/model.json`](fixtures/model.json) | 6657 (`0x1A01`) | 2 layers: linear GDN + full QSA/PLE; hidden 8; HC 2 (lowrank 3); 4 experts top-2 + shared; PLE 3-gram 4 heads × dim 2 (424 padded rows); vocab 32; T=7 | 184,789 | `bee32142ddf9edb1a6ccab4c12e035a12ffac05be418478e298061e5fd32150d` | prefix (T=5) vs full causal layer outputs/final hidden/logits max_abs 0.0; greedy tokens match; router min positive gap 0.0013999; QSA selected indices causal |

Every fixture also contains `schema_version`, `source`, `generator` (script, seed, RNG, reference dtype), `tolerance`, `config`, `shapes`, `weights`, `inputs`, `expected` and `checks`.

## Numeric contract and tolerances

- **Reference dtype:** all expected values are **FP32 reference math** (`numpy.float32` arrays; BLAS float32 accumulation where used). The fixture JSON stores decimal floats; consumers should parse them as `f64` then cast to `f32` or compare in `f64` against the declared tolerance.
- **Continuous fields:** `fp32_max_abs <= 1e-4` and cosine `>= 0.9999` against the expected arrays. For individual intermediate stages of very small magnitude, prefer checking both absolute and relative error and record the first divergent stage.
- **Discrete selections:** QSA `selected_indices` and MoE `selected_experts` must match **exactly**. The generator records tie-free margins; if a Rust implementation produces a tie at these margins, treat it as a bug or report the divergence, do not silently change the fixture.
- **BF16 / quantized execution is NOT covered.** These fixtures validate FP32 equations only. BF16, Q4_K, Q8_0, IQ4_NL or storage-backed execution must be compared with separately declared tolerances (or against a separate BF16/quantized reference) before claiming parity. Do not reuse the 1e-4 FP32 threshold as an automatic quantized threshold.
- Do not use Rust implementation output to regenerate or alter these expected values.

## What each fixture provides

### `gdn.json` — Gated DeltaNet (`Qwen4MoeTextGatedDeltaNet`)

- Weights use HF module shapes: `in_proj_qkv.weight` `[32,12]`, `in_proj_z.weight` `[16,12]`, `in_proj_b.weight` `[4,12]`, `in_proj_a.weight` `[4,12]`, `conv1d.weight` `[32,1,4]`, `dt_bias` `[4]`, `A_log` `[4]`, `norm.weight` `[4]`, `out_proj.weight` `[12,16]`.
- Input: multi-token prefix `[1,6,12]`; independent continuation `[1,1,12]`; reset single-token run of the same continuation with zero state.
- `expected.prefix`: `conv_output` (after SiLU; pre-quant/FP32), `beta`, `g`, `query` and `key` after repetition to 4 V heads, L2 norm (eps 1e-6) and `query` scaling by `4^-0.5`, `value`, `core_attn_output` `[1,6,4,4]` (pre gated norm), `normed_output` `[1,6,16]` (after sigmoid-gated RMSNorm), `output`, `recurrent_state` `[1,4,4,4]`, `conv_state` `[1,3,32]`.
- Conv-state layout in this fixture is **`[B, kernel-1, conv_dim]`** (raw `mixed_qkv` tail), not the HF `[B, C, state_len]` layout; values are identical under transpose. `conv_state` after prefix is the tail of the raw pre-conv projection, as required by `causal_conv1d_update`.
- `expected.continuation`: same fields for one token using prefix `conv_state` and `recurrent_state`; `expected.reset_single_token`: same token with zero states; `full_prefix_plus_continuation` gives full-run output/state.
- Generator cross-checks the pinned `torch_chunk_gated_delta_rule` algorithm (chunk size 3) against the recurrent algorithm used for expected values (max diff <1e-8).
- **Q06 correction:** the initial generator passed an all-ones norm weight instead of `weights["norm.weight"]` for the gated RMSNorm; the pinned `RMSNormGated` multiplies by `self.weight`. The generator was fixed and `gdn.json` regenerated (104,426 bytes, sha256 `ee2764dc95919e8fe9b443d5bc6568f584ceeb174c39b1d09212cbc1f65d49d6`); all other fixtures are byte-identical. The Q06 block kernel matches the corrected fixture for every stage.

### `qsa.json` — Qwen Sparse Attention + indexer (`Qwen4MoeTextAttention`, `Qwen4MoeTextQSAIndexer`)

- Weights: `q_proj.weight` `[32,8]` (query and gate interleaved by head-half as in the pinned reshape/chunk), `k_proj.weight` `[8,8]`, `v_proj.weight` `[8,8]`, `o_proj.weight` `[8,16]`, `q_norm.weight` `[8]`, `k_norm.weight` `[8]`, `indexer.index_qk_proj.weight` `[12,8]`, `indexer.q_layernorm.weight` `[4]`, `indexer.k_layernorm.weight` `[4]`. All RMSNorm weights are zero-centred (`1 + weight`).
- Input: hidden states `[1,13,8]`, sequential text positions `0..12`. The full reference is no-padding.
- `expected.full`: `query_rope` `[1,2,13,8]` (post q_norm/RoPE, `[B,H,T,D]`), `key_rope` `[1,1,13,8]`, `value` `[1,1,13,8]`, `gate` `[1,13,16]`, `indexer_q` `[1,13,2,4]`, `indexer_compressed_k` `[1,4,4]`, `indexer_group_tail` `[1,4,8]` (raw k+cos+sin of incomplete group), `indexer_group_scores` `[1,13,4]` (after ReLU-sum over index heads / sqrt(4), before invalid-group masking), `selected_indices` `[1,13,7]`, `selected_groups` `[1,13,1]`, `selection_mask` `[1,13,13]` boolean, `attention_weights` `[1,2,13,13]`, `attention_output` `[1,13,16]` (after GQA/attention, before gate), `block_output` `[1,13,8]`.
- Selection layout is exactly `budget//group_size` expanded groups (`4` slots here) followed by up to `group_size-1` tail slots (`3` here), with `-1` for unavailable positions. For token 0, only the tail slot holds index `0`; tokens 3, 7, 11 select exactly groups `[0..3]`, `[4..7]`, `[8..11]`; token 12 adds the tail token `12`.
- `expected.continuation`: for token index 10 (after prefix length 10), index 11, and index 12 (just after a complete compression group); each stores `selected_indices` and `block_output_row` from a separately run prefix-limited reference. `start_single_token_position_0` gives the fresh first-token result. `group_boundaries` gives rows at positions 3/4, 7/8, 11/12.
- Group-score selection is tie-free (min positive gap 0.0309), so deterministic descending ordering matches `torch.topk`. `attention_weights` mask uses `float32` minimum for unselected entries as in eager attention.

### `gated_residual.json` — hyper-connections (`Qwen4MoeTextGatedResidual`)

- Weights under `attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer`: `hc_norm.weight` `[24]` (zero-centred), `input_mix_weight_down.weight` `[5,24]`, `input_mix_weight_up.weight` `[24,5]`, and for the two blocks `block_inject_weight.weight` `[4,24]`. Synthetic linear maps `attn_map` and `mlp_map` `[6,6]` stand in for the block mixers.
- Input `hyper_input` `[1,3,24]` (4 streams × hidden 6). Expected: `attn_hyper_connection.{normed,mixed_input,injection_weights}`, `attn_block_output`, `hyper_after_attn_join`, `mlp_hyper_connection.*`, `mlp_block_output`, `hyper_after_mlp_join`, `final_mixer` (no injection weights), `final_output`.
- Join formula: `hyper_input + (block_output[:,:,None,:] * injection_weights[:,:,:,None]).reshape(B,T,hc*hidden)`. `injection_weights = 2*sigmoid(block_inject_weight(normed)/hc_count)`. `mixed_input` averages `mixed_weight * normed` over the stream dimension, with `mixed_weight = sigmoid(up(silu(down(normed)/hc_count)))`.

### `ple.json` — PLE n-gram embeddings + PLE layer (`Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`)

- Configuration computes prime head sizes from base 101 for 4 heads: `[101,103,107,109]`, offsets `[0,101,204,311]`, total 420, padded to 424; per-head dim 2; table `[424,2]`. Layer multipliers are computed by the pinned `_build_layer_multipliers` (seed 12345, ple layer index 0): `[274790532542569045, 41377190615121, 186871998398677571]` (the fixture's large integer values are exact JSON ints).
- `inputs.prefix_tokens = [[4,5,1,7,8,9]]` with `eos_token_id = 1` in the middle; `continuation_tokens = [[10]]`; initial previous context `[EOS,EOS]`.
- `expected.prefix`: `token_history` `[1,8]`, `shifted_tokens` `[3,1,8]` (shift 0..2; EOS substitutions), `ngram_ids` `[1,6,4]`, `embeddings` `[1,6,8]`, `key`, `key_normed` `[1,6,2,6]`, `value`, `query_normed`, `gate` `[1,6,2,1]`, `gated_value` `[1,6,12]`, `gated_value_normed`, `conv_output`, `output`, `short_conv_state` `[1,9,12]`, `input_ids_context_after` `[1,2]` (`[8,9]`).
- `expected.continuation`: token 10 with previous context `[8,9]` and prefix short-conv state; `expected.reset_single_token`: token 10 with `[EOS,EOS]` and zero conv state. `full_prefix_plus_continuation` gives the full run. Short convolution is depthwise kernel 4 with dilation 3 (`ngram_size`), state length 9, SiLU activation.
- Manual independent verification in tests recomputes all six prefix rows' n-gram IDs from the literal multiplier/XOR/remainder equations and confirms the EOS reset row.

### `moe.json` — routed/shared MoE (`Qwen4MoeTextSparseMoeBlock`)

- Weights: `gate.weight` `[6,8]`, `experts.gate_up_proj` `[6,12,8]` (first 6 rows gate, next 6 up), `experts.down_proj` `[6,8,6]`, `shared_expert.{gate,up}_proj.weight` `[5,8]`, `shared_expert.down_proj.weight` `[8,5]`, `shared_expert_gate.weight` `[1,8]`.
- Input `[1,3,8]`; expected router logits `[3,6]`, softmax probabilities, `selected_experts` `[3,2]`, renormalized `routing_weights` `[3,2]`, `expert_output`, shared MLP `shared_output`, `shared_gate` (sigmoid), `shared_gated_output`, and `output` `[1,3,8]`.
- Top-k selection is tie-free at the recorded 0.007996 probability gap; ordering matches descending top-k. Do not assume a specific order if a future fixture has a tie.

### `model.json` — complete tiny hybrid model (I01)

- Config: 2 layers, layer 0 linear GDN and layer 1 full QSA + PLE (`ple_layers=[1]`), hidden 8, HC 2 streams (lowrank 3), 4 routed experts top-2 with shared expert, PLE 3-gram with 2 heads/ngram (4 heads × dim 2, padded table 424×2), vocab 32.
- Weights: `token_embd.weight` `[32,8]`, `output.weight` `[32,8]`, `hyper_connection_mixer`, and per-layer `attn_hyper_connection`, `mlp_hyper_connection`, `attention` (GDN or QSA), `mlp` (MoE) and optional `ple`.
- Inputs: tokens `[4,5,1,7,8,9,3]`, prefix length 5, continuation tokens `[[9],[3]]`; includes PLE EOS at position 2 and QSA group boundaries/tail.
- Expected: full and prefix `layer_outputs` `[L,1,T,hc_dim]`, `final_hidden` `[1,T,H]`, `logits` `[1,T,32]`, `greedy_tokens`; full greedy IDs `[16,28,6,16,0,25,7]`.
- Checks: prefix vs full layer outputs/final hidden/logits max_abs 0.0; greedy prefix/full match; router minimum positive probability gap 0.0013999; all selected QSA positions causal.

## Task consumption map

| Task | Use these fixture fields / checks |
|---|---|
| Q06 GDN | `gdn.json` prefix -> continuation -> reset; compare all intermediate stages and states; matching chunk versus recurrent behavior is expected at FP32 tolerance. |
| Q07 QSA/indexer | `qsa.json` selected indices exact, selection mask, attention weights/output, block output; continuation rows at prefix lengths 10/11/12; group boundaries 3/4, 7/8, 11/12; prefix-limited and full rows agree. |
| Q08 hyper-connections | `gated_residual.json` both HC mixers, injection weights, joins and final mixer. |
| Q09 PLE | `ple.json` ngram_ids exact, embeddings, gated value/norm, short conv, output; prefix/continuation/reset context and state; no table-sized allocation/scan in implementation. |
| Q10 MoE | `moe.json` selected IDs exact, routing weights, expert output, shared gate/output, final output. |
| I01 integration | `model.json` supplies the tiny complete hybrid model (2 layers: GDN and QSA+PLE, HC, MoE, final mixer/head), full/prefix per-layer outputs, logits and greedy IDs for the opt-in `Qwen4Model` split-prefill/incremental tests (`MODEL_TINY.md`). |

## Remaining risks

- Upstream Transformers was not executed on a machine with torch; a hosted cross-check is recommended before I03. The fixture source/hashes and equations are pinned so this can be automated without changing expected values unless a real transcription discrepancy is found.
- These fixtures are intentionally tiny synthetic dimensions, not the real Q4_K_M checkpoint or its quantized/GGUF layout. Real-model parity is I03; quantized/BF16 tolerances are separate.
- All group/top-k selections are tie-free by construction; tests must not weaken discrete checks to hide a tie.
- The tiny complete FP32 model wiring exists behind `rustllm-core/qwen4` (I01, see [`MODEL_TINY.md`](MODEL_TINY.md)); real Q4_K_M weight wrapping, CLI generation and hosted verification remain later tasks.
