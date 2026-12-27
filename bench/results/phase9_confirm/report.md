# Paired CPU throughput

Completed 2/2 cases.

Rates in tokens/s. Δ is the median of within-pair differences (rustllm − llama.cpp).

| Model | Threads | Prompt / decode tokens | Phase | rustllm | llama.cpp | Δ | 95% interval | Wins |
|---|---:|---:|---|---:|---:|---:|---|---:|
| [SmolLM2-135M-Instruct-Q4_K_M.gguf](case-001.json) | 4 | 21 / 64 | prefill | 152.26 | 105.22 | +54.00 | +40.15 to +73.13 | 20/24 |
| [SmolLM2-135M-Instruct-Q4_K_M.gguf](case-001.json) | 4 | 21 / 64 | decode | 56.21 | 43.43 | +12.47 | +5.89 to +15.97 | 18/24 |
| [Qwen2.5-0.5B-Instruct-Q4_K_M.gguf](case-002.json) | 4 | 21 / 64 | prefill | 43.66 | 34.17 | +8.25 | +3.06 to +11.62 | 19/24 |
| [Qwen2.5-0.5B-Instruct-Q4_K_M.gguf](case-002.json) | 4 | 21 / 64 | decode | 18.62 | 16.01 | +2.39 | +1.27 to +4.10 | 19/24 |

Both engines use the same GGUF, thread count, F16 KV and token counts. llama-bench uses separate synthetic sequences with matching decode depth. rustllm uses the actual prompt and greedy generation. Warmup and batching differ.

Intervals use the paired sign method (minimum six pairs). They assume independent pairs; thermal drift can violate that assumption. Intervals are per case, not adjusted for multiple comparisons. See [manifest](manifest.json) for inputs and CPU affinity.
