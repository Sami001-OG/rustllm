# CPU attention and low-bit quantized kernels

Status: **CPU Flash-style online-softmax attention integrated into GQA; native AArch64 NEON dotprod matvec kernels added for Q2_K/Q3_K/IQ4_XS/IQ4_NL. Verified locally on synthetic tests and the local Qwen2.5-0.5B smoke model; real Qwen4 throughput and x86 low-bit SIMD are not measured.**

## Online-softmax GQA attention

- `rustllm_kernels::attention_head_online(ctx, q, k, v, len, scale, out)` processes KV positions in fixed 32-entry blocks, tracks the running maximum/sum/output, rescales on block maxima, and keeps only a stack `[f32; 32]` score block. No full-length `scores` buffer is written or allocated.
- The CPU backend `attention_gqa` now calls `attention_head_online` for every query token and query head in both the F32-materialized KV path and the exact Q8_0-K prefix path. GQA query-head groups still share each materialized KV head; causal visibility remains `start_pos + t + 1`.
- Large-logit stability comes from the max-shift online rescale; empty history returns an all-zero output. The existing materialized `attention_head` remains available as the score-buffer SIMD path/reference.
- Verification:
  - Unit test `online_attention_matches_materialized_scores` compares online outputs against the materialized-scores reference across head dims 7/16/64/256, lengths 1/33/65/97, large (1000x) logits, and empty history.
  - Integration test `attention_online_zero_alloc` (global counting allocator) confirms zero heap allocations after warmup for lengths 1/32/33/257/1025 at head dim 256.
  - `cargo test --locked -p rustllm-core --release --test decode_attention` passed on the local Qwen2.5-0.5B Q4_K_M model for F16 and Q8_0 KV caches (batched prefill vs mixed prefill/decode logits match).
  - Default CLI binary after both changes: **765,248 bytes** AArch64 (limit 920,000).

## Native low-bit quantized dot kernels

Previously Q2_K, Q3_K, IQ4_XS, IQ4_NL, BF16 and Q8_K used the allocation-free dequantize-row fallback for matrix multiplication. The four low-bit random-access formats now have native AArch64 NEON `dotprod` integer kernels (selected at runtime only when the resolved SIMD level is `NeonDot` or `NeonI8mm`):

| Tensor type | Activation blocks | Added kernel |
|---|---|---|
| `Q2_K` | `BlockQ8_K` | `neon::dot_q2_k_q8_k` (masked 2-bit subblocks, low scales + min/bsums term) |
| `Q3_K` | `BlockQ8_K` | `neon::dot_q3_k_q8_k` (unpacked 6-bit scales, hmask sign adjustment) |
| `IQ4_XS` | `BlockQ8_K` | `neon::dot_iq4_xs_q8_k` (table lookup via `vqtbl1q_s8` + per-subblock scales) |
| `IQ4_NL` | `BlockQ8_0` | `neon::dot_iq4_nl_q8_0` (table lookup, 32-element blocks) |

- Matching portable scalar reference dot functions live in `rustllm_kernels::scalar` and are used by tests.
- `matmul_multi` validation now requests `q8_k`/`q8_0` activation scratch for these types when native low-bit dot is available; the per-row path dispatches to `dot_k_family`/`dot_q8_0_family`. Other hosts/backends (x86, scalar, baseline NEON without dotprod) retain the previous dequantize-row fallback (BF16 and Q8_K still fallback everywhere).
- Verification: `lowbit_native_simd_dot_matches_scalar_reference` passed for all four types at 256/512-element rows against scalar reference dots; `lowbit_dequant_simd_matches_scalar` remains passing.
- Honest limits: no x86 AVX2/AVX-512 kernels for these four formats were added or benchmarked; no AArch64 baseline-NEON (no-dotprod) native kernel exists; no real Qwen4 Q2_K/weighted kernels were benchmarked locally (real checkpoint remains BLOCKED: infrastructure). Speed improvements are inferred from removing per-row dequantize+FP32 dot traffic, not measured on full models.
