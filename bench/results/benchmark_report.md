# rustllm multi-engine benchmark

- Date: **2026-12-26 14:27:11 +06**
- Device: **8 CPUs, Cortex-A76**
- Prompt (raw, 40 chars): `Write a short paragraph about the ocean.`
- Decode tokens: **32**, threads: **2**, ctx: **2048**, repeat: **3**
- llama.cpp available: **True**

## Results

| Engine | Model | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Decode (ms/tok) | Peak RSS (MiB) | Runtime footprint (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| rustllm | SmolLM2-135M-Instruct Q4_K_M | 57.71 | 138.87 | 71.66 | 13.96 | 178.1 | 0.72 |
| llama.cpp | SmolLM2-135M-Instruct Q4_K_M | 83.65 | 114.64 | 72.11 | 13.87 | 186.4 | 12.18 |
| llama.cpp | Qwen2.5-0.5B-Instruct Q4_K_M | 318.78 | 29.96 | 19.31 | 51.80 | 700.8 | 12.18 |
| rustllm | Qwen2.5-0.5B-Instruct Q4_K_M | 182.08 | 44.01 | 22.49 | 44.46 | 627.8 | 0.72 |

### rustllm vs llama.cpp

| Model | TTFT ratio (lower is better) | Prefill ratio | Decode ratio | RSS ratio | Footprint ratio |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct Q4_K_M | 0.69x | 1.21x | 0.99x | 0.96x | 0.06x |
| Qwen2.5-0.5B-Instruct Q4_K_M | 0.57x | 1.47x | 1.17x | 0.90x | 0.06x |

Ratios are `rustllm / llama.cpp`: >1 is better for prefill/decode, <1 is better for TTFT/RSS/footprint.

## Profiling details (rustllm)

| Model | Threads | SIMD | KV cache | Prompt tok | Prefill ms | Decode ms/tok | Peak RSS (MiB) | Minor faults | Major faults |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct Q4_K_M | 2 | NeonDot | F16 | 8 | 57.61 | 13.96 | 178.1 | 22909 | 17 |
| Qwen2.5-0.5B-Instruct Q4_K_M | 2 | NeonDot | F16 | 8 | 181.76 | 44.46 | 627.8 | 73395 | 2 |

## Other engines (auto-detected)

| Engine | Status | Details | Install / run instructions |
|---|---|---|---|
| Candle | skipped: not installed | no `candle`/`candle-cli` binary and no CANDLE_RUNNER | git clone https://github.com/huggingface/candle && cargo run --release --example quantized -- --model <gguf> --prompt <text> |
| ONNX Runtime | skipped: not installed | onnxruntime Python module not found | pip install onnxruntime onnxruntime-genai optimum[onnxruntime] && optimum-cli export onnx --model Qwen/Qwen2.5-0.5B-Instruct onnx/ |
| MNN | skipped: not installed | no MNNConvert/mnn/MNN module | pip install MNN && MNNConvert -f GGUF --modelFile <model.gguf> --MNNModel model.mnn --bizCode MNN; then run the MNN LLM demo |
| ExecuTorch | skipped: not installed | no executorch/etrun binary or Python package | pip install executorch && python -m executorch.examples.models.llama.export_llama --model-name qwen2.5-0.5b ... (requires .pte export) |
| MLC-LLM | skipped: not installed | no mlc_llm/mlc_chat CLI or Python package | pip install mlc-llm && mlc_llm convert_weight <hf-model> --quantization q4f16_1 -o dist/ && mlc_llm compile dist/... --device android |

## Methodology & caveats

- **rustllm**: `rustllm-bench` uses greedy sampling (`--temp 0`), F16 KV cache, automatic NEON dotprod kernels, and its default performance-core thread count unless `--threads` is given. By default it repacks Q4_K/Q6_K/Q5_0 decode weights into cache-optimal 4-row interleaved blocks at load time (Q4_K only on x86_64); this adds packed buffer RSS (~235 MiB for Qwen2.5-0.5B) in exchange for decode speed and can be disabled with `--no-repack`; an offline `rustllm pack` sidecar (auto-mmapped if present) avoids that RSS cost with a small repeated-prefill page-fault overhead. TTFT includes prompt prefill plus the first sampled token; decode tok/s measures `Engine::decode` forward passes (excluding sampling/text printing). Each configuration warms up 24 tokens and reports the median of `--repeat` measured passes. Peak RSS is `VmHWM`.
- **llama.cpp**: `llama-bench` runs with matching thread count and token counts (`-p <prompt_tokens> -n <decode_tokens>`); prefill/decode throughput are its `avg_ts` medians. TTFT is estimated as `prompt_tokens/prefill_tps + 1/decode_tps` because `llama-bench` does not emit a wall-clock TTFT. Peak RSS is measured with `getrusage(RUSAGE_CHILDREN)` in an isolated helper process during the benchmark (including model mapping). llama.cpp 1.2.0's mobile build accelerates Q8_0/Q6_K/Q4_K via KleidiAI weight repacking (lossy per-row int8); rustllm's default load-time repacking is lossless (same quantized values in a cache-optimal 4-row layout).
- **Footprint**: rustllm is a single stripped `lto=fat` executable (~0.72 MB). llama.cpp's footprint sums the `llama-bench` launcher, libllama/libllama-common/libllama-bench-impl, libggml/libggml-base and the CPU backend library reported as loaded.
- Results are single-run medians on a thermally throttled phone-class SoC; run-to-run variance of ±10–20% was observed under sustained load. Engine order alternates per model (`--order auto`) because the second benchmark on a hot device can be slower; in earlier cool-device runs llama.cpp was up to ~12% faster on SmolLM2 decode and ~24% faster on Qwen2.5-0.5B decode. The companion `verify_parity.py` report covers numerical agreement.

