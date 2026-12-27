# Paired CPU throughput

Completed 4/4 cases.

Rates in tokens/s. Δ is the median of within-pair differences (rustllm − llama.cpp).

| Model | Threads | Prompt / decode tokens | Phase | rustllm | llama.cpp | Δ | 95% interval | Wins |
|---|---:|---:|---|---:|---:|---:|---|---:|
| [Qwen2.5-0.5B-Instruct-Q4_K_M.gguf](case-001.json) | 2 | 21 / 32 | prefill | 51.00 | 40.17 | +11.34 | +0.71 to +15.10 | 9/10 |
| [Qwen2.5-0.5B-Instruct-Q4_K_M.gguf](case-001.json) | 2 | 21 / 32 | decode | 22.54 | 19.43 | +0.74 | -3.98 to +4.94 | 5/10 |
| [Qwen2.5-0.5B-Instruct-Q4_K_M.gguf](case-002.json) | 4 | 21 / 32 | prefill | 45.98 | 33.28 | +13.76 | +2.04 to +20.85 | 10/10 |
| [Qwen2.5-0.5B-Instruct-Q4_K_M.gguf](case-002.json) | 4 | 21 / 32 | decode | 18.09 | 16.16 | +2.28 | -1.15 to +12.05 | 8/10 |
| [SmolLM2-135M-Instruct-Q4_K_M.gguf](case-003.json) | 2 | 21 / 32 | prefill | 121.34 | 83.92 | +54.92 | +26.98 to +96.53 | 10/10 |
| [SmolLM2-135M-Instruct-Q4_K_M.gguf](case-003.json) | 2 | 21 / 32 | decode | 57.81 | 54.31 | +4.72 | -5.50 to +12.60 | 8/10 |
| [SmolLM2-135M-Instruct-Q4_K_M.gguf](case-004.json) | 4 | 21 / 32 | prefill | 164.31 | 111.33 | +59.78 | -24.86 to +113.23 | 8/10 |
| [SmolLM2-135M-Instruct-Q4_K_M.gguf](case-004.json) | 4 | 21 / 32 | decode | 54.01 | 36.73 | +10.48 | -7.36 to +41.97 | 8/10 |

Both engines use the same GGUF, thread count, F16 KV and token counts. llama-bench uses separate synthetic sequences with matching decode depth. rustllm uses the actual prompt and greedy generation. Warmup and batching differ.

Intervals use the paired sign method (minimum six pairs). They assume independent pairs; thermal drift can violate that assumption. Intervals are per case, not adjusted for multiple comparisons. See [manifest](manifest.json) for inputs and CPU affinity.
