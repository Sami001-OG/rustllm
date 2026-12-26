# OLMoE-1B-7B real MoE benchmark (CPU)

- Date: **2026-12-26 16:11:15 UTC**
- Device: **2 CPUs, Intel(R) Xeon(R) CPU @ 2.00GHz**
- Model: `OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` (4213512672 bytes, OLMoE 1B active / 7B total, 16 layers, 64 experts top-8)
- Prompt (5 tokens): `The capital of France is`; decode tokens: 8; threads: 2; repeat: 1
- rustllm run with `--no-repack` (MoE expert tensors are 3D and never packed; avoids ~hundreds of MiB of packed 2D attention buffers).
- Note: llama.cpp results appear twice to bracket drift; `llama-bench` uses synthetic prompt/decode token counts matching our prompt token length, so TTFT is estimated as prefill + one decode step. Peak RSS for llama.cpp uses `getrusage(RUSAGE_CHILDREN)`, rustllm uses `VmHWM`.

| Run | Engine | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Decode (ms/tok) | Peak RSS (MiB) | MoE cache cap/hits/misses/prefetch |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | llama.cpp | 347.2 | 18.61 | 12.75 | 78.5 | 7091.8 |  |
| 2 | rustllm (cache 0 MiB) | 2434.2 | 2.05 | 1.99 | 503.1 | 2449.2 | 0/0/2680/2680 |
| 3 | rustllm (cache 64 MiB) | 3839.2 | 1.30 | 1.99 | 501.7 | 2512.3 | 16/90/2590/2590 |
| 4 | llama.cpp | 365.7 | 18.12 | 11.13 | 89.9 | 7091.6 |  |

