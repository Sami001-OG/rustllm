# Qwen2.5 Instruct Q4_K_M on hosted Linux x86-64

[Manual workflow](https://github.com/Sami001-OG/rustllm/actions/workflows/large-model.yml)
at rustllm `e96c209` vs llama.cpp `fd36a77`. Each case ran six alternating
pairs with four threads, F16 KV, 21 prompt tokens and 16 timed decode
steps. The numbers below are per-engine median tokens/s. Each model ran on
a separate VM; compare engines **within a row**, not across machines.

| Model / raw samples | Host CPU | Prefill rustllm | Prefill llama.cpp | Decode rustllm | Decode llama.cpp | Run |
|---|---|---:|---:|---:|---:|---|
| [1.5B](1.5B/case-001.json) | Intel Xeon 6975P-C | 19.36 | 183.55 | 12.94 | 20.59 | [52156394089](https://github.com/Sami001-OG/rustllm/actions/runs/52156394089) |
| [3B](3B/case-001.json) | AMD EPYC 9V74 | 9.28 | 44.84 | 7.74 | 17.07 | [52157045667](https://github.com/Sami001-OG/rustllm/actions/runs/52157045667) |
| [7B](7B/case-001.json) | AMD EPYC 9V74 | 4.03 | 20.41 | 3.62 | 7.60 | [52157044472](https://github.com/Sami001-OG/rustllm/actions/runs/52157044472) |

All three model checksums matched. Both tokenizers produced identical IDs
for the test prompt. Each rustllm CLI smoke test generated eight tokens.
These checks do not establish full logit or generation parity with llama.cpp.
The throughput reference uses separate synthetic prefill and decode sequences
with matching token counts and starting depth. Warmups and batching differ.
llama.cpp won all 18 decode pairs and all 18 prefill pairs.

Each directory includes `metadata.json` with revisions, model SHA-256, VM
details and the matrix command, and `tokenizer.json` with both token lists.
The CLI's generic `Scalar` label on x86-64 does not determine which x86
matrix kernels ran: the raw AVX dispatch is separate. Profiling is needed
before attributing the gap to any specific kernel. No CUDA timings here.
