# Profiling notes (decode hot path)

Device: 2× Cortex-A76 (performance cores) + 6× Cortex-A55, big.LITTLE, Termux
Android aarch64. Measurements below are from per-stage `Instant` instrumentation
of `forward_chunk` during the optimization loop (2 pinned performance cores,
SmolLM2-135M-Instruct Q4_K_M, short context). Numbers are indicative; the final
code is slightly faster after fused FMA and row-chunk tuning.

| Stage (summed over 30 layers unless noted) | ms / token | Share |
|---|---:|---:|
| SwiGLU gate + up projections (Q5_0, fused) | 7.9 | 41% |
| FFN down projection (Q4_K/Q6_K, mixed per layer) | 3.1 | 16% |
| LM head (Q8_0, tied embeddings) | 3.5 | 18% |
| QKV projections (Q5_0 + Q8_0, fused) | 2.6 | 13% |
| Attention output projection (Q5_0) | 1.5 | 8% |
| Attention (GQA score + softmax + V sum, dequantized KV) | 0.4 | 2% |
| RMSNorm ×2, residual adds, SwiGLU, embedding lookup, RoPE | 0.4 | 2% |
| **Total** | **19.4** | **100%** |

## Bottleneck findings and fixes

1. **Per-task stack zeroing (largest win, ~2–3×):** the matmul worker closure
   originally declared a 64 KB `[f32; 16384]` dequant buffer on its stack even
   for quantized hot paths. Every dynamically claimed row chunk paid for it.
   Moving the F32-dequant reference path out of the closure and removing the
   stack buffer cut Q5_0 matvec time from ~0.75 ms to ~0.19 ms for 1536×576.
2. **Task granularity:** very small chunks (8 rows) with 2 threads spent a
   visible fraction of time in task dispatch and atomic claiming. Using up to
   32-row chunks for ≤2-thread jobs raised SmolLM2 decode from ~50 to ~65 tok/s;
   wider big.LITTLE pools keep smaller chunks to avoid slow little-core tail
   stragglers.
3. **Core placement:** Android's scheduler sometimes placed both participating
   threads on Cortex-A55 efficiency cores (observed 30 tok/s vs 69 tok/s for the
   identical binary). `ThreadPool::new` now detects heterogeneous capacity via
   `/sys/devices/system/cpu/cpuN/cpu_capacity`, pins the caller and workers to
   performance cores first, and restores the caller's affinity on drop.
4. **Activation/data reuse:** four-row GEMV kernels share each quantized
   activation block and its scale across four output rows and keep four
   independent accumulators in flight. Table-based Q5_0 high-bit expansion beat
   a NEON variable-shift/integer-multiply expansion by ~2.4× on multi-row Q5_0
   on Cortex-A76 in an A/B microbenchmark.
5. **Cheaper scalar work:** hardware `FCVTL` (`vcvt_f32_f16`) replaces branchy
   software F16→F32 conversions for scale factors and F16 KV-cache
   materialization; vector fused multiply-add (`fmla`) replaced split
   multiply/add sequences.
6. **Memory footprint:** all 30-layer decode-time activation tensors live in
   the pre-allocated scratch arena; KV heads are dequantized once per GQA group;
   the model itself is never copied. Peak RSS stays close to the mapped weights
   plus KV/scratch (~108 MiB for a 101 MiB SmolLM2 file, ~392 MiB for a 380 MiB
   Qwen2.5 file), versus ~186 MiB / ~701 MiB observed for llama.cpp 1.2.0.

## Follow-up: packed weights, Q6_K kernel, and Q8_0 KV fix

- **Load-time packed weights** (`kernels::packed`): Q4_K/Q6_K/Q5_0 decode
  weights are repacked into 4-row interleaved blocks (Q4_K chunk-major ×
  row-major nibbles with pre-decoded 6-bit scales/mins, +2.8% metadata; Q5_0
  raw 22-byte blocks interleaved per 32-column block; Q6_K rows with
  pre-grouped d/scales). One Q8 activation block is shared across four output
  rows, scale products are folded into vector accumulators, and each row is
  horizontally reduced once per super-block. AArch64 NEON dotprod kernels,
  portable scalar fallbacks, and x86_64 Q4_K AVX2 + AVX-512 VNNI kernels
  (runtime feature dispatch) are implemented; x86 SIMD is compile-checked
  only on this device.
- Qwen2.5-0.5B is only ~7.7% Q4_K by bytes (29 MiB) — its mix is 173 MiB Q5_0,
  43 MiB Q6_K, 146 MiB Q8_0 — so packing **Q4_K alone** gave just ~2–3% decode
  gain. Extending the same packing to Q5_0/Q6_K lifted paired decode to
  **17.93 vs 16.35** and **19.94 vs 18.96 tok/s** (~5–9% gain over
  `--no-repack`), with RSS **392→628 MiB** and load +0.3–1.2 s. Full-model
  packed-vs-unpacked decode logits agree to cosine >0.99999, max abs <0.05.
- **Q6_K kernel**: subtract-32 signed codes allow direct `vdotq_s32` with no
  `bsums` min-term loop, vector scale accumulation, and one horizontal reduction
  per super-block (instead of 16).
- **Q8_0 KV cache**: per-channel K quantization in 32-token groups + per-token
  V Q8_0 blocks (same 136 B/head/token at hd=64) raised Qwen2.5-0.5B Q8_0 KV
  canonical cosine from 0.991–0.992 to **0.999316 / 0.999171** (argmax matches).
- Latest full benchmark: Rustllm Qwen2.5-0.5B TTFT 182 ms, prefill 44.0 tok/s,
  decode 22.5 tok/s, RSS 628 MiB vs llama.cpp 319 ms / 30.0 tok/s / 19.3 tok/s /
  701 MiB; SmolLM2 58 ms / 138.9 / 71.7 / 178 MiB vs llama.cpp 84 ms / 114.6 /
  72.1 / 186 MiB. Decode ratios remain sensitive to thermal throttling; paired
  A/B is the preferred way to measure kernel wins.

## Remaining open work

- Long-context decode still materializes F32 KV per head/layer and has no
  fused GQA FlashAttention/online-softmax kernel (direct-KV and unrolled
  register-resident experiments were slower and reverted).
- Offline `.rustllm-pack` sidecar implemented (`rustllm pack`): auto-mmapped
  at load, with MADV_DONTNEED ping-pong between raw GGUF rows (prefill) and
  sidecar pages (decode). Spot check Qwen2.5-0.5B: bench VmHWM **397.2 MiB**
  (vs 627.8 in-memory repack, 391.9 no-repack) and decode **21.6 vs 19.4
  tok/s** (`--no-repack`); repeated-prefill benchmark pays ~60 ms minor-fault
  overhead. Sidecar costs ~235 MiB disk and is not stored in `models/` under
  the <400 MB budget.
- Remaining: x86_64 AVX2/AVX-512 packed kernels need runtime validation on
  x86 hardware; batch>1 prefill still uses original GGUF rows; packed
  Q5_0/Q6_K kernels are AArch64-only.
- K-quant quant coverage/perf (IQ/Q2_K/Q3_K unsupported; Q4_1/Q5_1 scalar-only)
  and the other open items tracked in `GAPS.md`.
