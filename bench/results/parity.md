# rustllm parity verification

- llama.cpp reference available: **True**
- tokenizer comparisons: **14**, failures: **0**

## Tokenizer parity vs `llama-tokenize`

| Model | Prompt | Match | Token count |
|---|---|---:|---:|
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `Hello, world!` | PASS | 4 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `I have 123 apples and 4567 oranges.` | PASS | 15 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `It's 12:45, isn't it?` | PASS | 13 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `  multiple   spaces\nand newline` | PASS | 8 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `café naïve 🚀 日本語` | PASS | 15 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `<|im_start|>user\nHi<|im_end|>\n` | PASS | 6 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>` | PASS | 38 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `Hello, world!` | PASS | 4 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `I have 123 apples and 4567 oranges.` | PASS | 15 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `It's 12:45, isn't it?` | PASS | 13 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `  multiple   spaces\nand newline` | PASS | 7 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `café naïve 🚀 日本語` | PASS | 10 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `<|im_start|>user\nHi<|im_end|>\n` | PASS | 6 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>` | PASS | 29 |

## Full-vocabulary logits parity (FP16 KV cache)

Reference = llama.cpp via libllama with `LLAMA_NO_EXTRA_BUFFERS=1` (canonical ggml kernels). The default llama.cpp mobile build repacks Q8_0/Q6_K tensors through KleidiAI (lossy per-row int8), so its logits are also shown for transparency.

| Model | Prompt | Ref | Cosine | Max abs | Mean abs | Top-1 match | Top-5 overlap |
|---|---|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `The capital of France is` | llama.cpp canonical | 0.999176 | 0.8263 | 0.1458 | YES (7042 vs 7042) | 5/5 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `The capital of France is` | rustllm Q8_0 KV vs canonical | 0.999109 | 0.8240 | 0.1463 | YES (7042 vs 7042) | 4/5 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `The capital of France is` | rustllm vs llama.cpp default (KleidiAI repack) | 0.985171 | 2.4332 | 0.9853 | YES (7042 vs 7042) | 5/5 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `The quick brown fox jumps over the lazy dog.` | llama.cpp canonical | 0.999329 | 0.7386 | 0.1487 | YES (198 vs 198) | 5/5 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `The quick brown fox jumps over the lazy dog.` | rustllm Q8_0 KV vs canonical | 0.999371 | 0.6415 | 0.1263 | YES (198 vs 198) | 5/5 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | `The quick brown fox jumps over the lazy dog.` | rustllm vs llama.cpp default (KleidiAI repack) | 0.988041 | 1.7729 | 0.8055 | YES (198 vs 198) | 5/5 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `The capital of France is` | llama.cpp canonical | 0.999447 | 0.6256 | 0.0998 | YES (12095 vs 12095) | 5/5 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `The capital of France is` | rustllm Q8_0 KV vs canonical | 0.999316 | 0.6826 | 0.1127 | YES (12095 vs 12095) | 4/5 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `The capital of France is` | rustllm vs llama.cpp default (KleidiAI repack) | 0.998373 | 1.1249 | 0.1757 | YES (12095 vs 12095) | 4/5 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `Write a short paragraph about the ocean.` | llama.cpp canonical | 0.999325 | 0.8584 | 0.1338 | YES (576 vs 576) | 5/5 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `Write a short paragraph about the ocean.` | rustllm Q8_0 KV vs canonical | 0.999171 | 0.8634 | 0.1940 | YES (576 vs 576) | 4/5 |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | `Write a short paragraph about the ocean.` | rustllm vs llama.cpp default (KleidiAI repack) | 0.998246 | 1.3879 | 0.2186 | YES (576 vs 576) | 4/5 |

## End-to-end greedy chat tests (`--chat --temp 0`)

| Model | Prompt | Expected | Result | Output |
|---|---|---|---|---|
| SmolLM2-135M-Instruct-Q4_K_M.gguf | What is the capital of France? Answer in one word. | `Paris` | PASS | `The capital of France is Paris.` |
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | What is the capital of France? Answer in one word. | `Paris` | PASS | `Paris` |

