# OLMoE-1B-7B real MoE parity report

- Model: `OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` (4213512672 bytes)
- Tokenizer: 5/5 exact matches vs `llama-tokenize`

| Prompt | Tokens | Cosine | Max abs | Mean abs | Top-1 (ours/ref) | Match | Top-5 overlap |
|---|---:|---:|---:|---:|---|---|---:|
| The capital of France is | 5 | 0.999859 | 0.3790 | 0.0687 | 7785 / 7785 | True | 5/5 |
| Write a short paragraph about the ocean. | 8 | 0.999473 | 0.5346 | 0.1019 | 187 / 187 | True | 5/5 |
| 1, 2, 3, 4, 5 | 9 | 0.999231 | 0.6571 | 0.1035 | 13 / 13 | True | 5/5 |

Q8_0 KV-cache check:

| Prompt | Cosine vs canonical | Top-1 match | Cosine vs F16 |
|---|---:|---|---:|
| The capital of France is | 0.999842 | True | 0.999868 |
| Write a short paragraph about the ocean. | 0.999504 | True | 0.999612 |
| 1, 2, 3, 4, 5 | 0.999327 | True | 0.999428 |

