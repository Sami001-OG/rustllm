# OLMoE-1B-7B real MoE benchmark (CPU)

- Date: **2026-12-26 16:10:23 UTC**
- Device: **2 CPUs, Intel(R) Xeon(R) CPU @ 2.00GHz**
- Model: `OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` (4213512672 bytes, OLMoE 1B active / 7B total, 16 layers, 64 experts top-8)
- Prompt (5 tokens): `The capital of France is`; decode tokens: 8; threads: 2; repeat: 3
- rustllm run with `--no-repack` (MoE expert tensors are 3D and never packed; avoids ~hundreds of MiB of packed 2D attention buffers).
- Note: llama.cpp results appear twice to bracket drift; `llama-bench` uses synthetic prompt/decode token counts matching our prompt token length, so TTFT is estimated as prefill + one decode step. Peak RSS for llama.cpp uses `getrusage(RUSAGE_CHILDREN)`, rustllm uses `VmHWM`.

| Run | Engine | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Decode (ms/tok) | Peak RSS (MiB) | MoE cache cap/hits/misses/prefetch |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | llama.cpp | 368.9 | 17.32 | 12.47 | 80.2 | 7091.6 |  |
| 2 | rustllm (cache 0 MiB) | 3496.4 | 1.43 | 1.99 | 503.4 | 2449.1 | 0/0/5360/5360 |
| 3 | rustllm (cache 64 MiB) | 2385.4 | 2.10 | 1.43 | 701.3 | 2512.2 | 16/220/5140/5140 |
| 4 | llama.cpp | 362.5 | 17.63 | 12.68 | 78.9 | 7091.7 |  |

