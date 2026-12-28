# Phase 11 hosted CPU results

Qwen2.5-Instruct Q4_K_M comparisons against llama.cpp `fd36a77cf9f29abaabf0ab43dbd0667110077e15`
using `.github/workflows/large-model.yml`: four CPU threads, six alternating engine pairs,
F16 KV, 21 prompt tokens and 16 measured decode tokens per engine. Rates are median tokens/s.
Each case records its commit, CPU, flags, model SHA-256 and raw paired samples in the linked files.

| Case / raw samples | Commit | CPU class (see hardware.txt) | Prefill rustllm | Prefill llama.cpp | Δ prefill [95% CI] | Decode rustllm | Decode llama.cpp | Δ decode [95% CI] | Run |
|---|---|---|---:|---:|---|---:|---:|---|---|
| [1.5B_xeon8370c_vnni_nonamx](1.5B_xeon8370c_vnni_nonamx/case-001.json) | `2cad0f0` | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz · VNNI | 90.23 | 77.48 | +13.23 [11.51, 14.42] (6/6 pairs) | 27.87 | 24.02 | +3.74 [3.02, 3.99] (6/6 pairs) | [52239869843](https://github.com/Sami001-OG/rustllm/actions/runs/52239869843) |
| [1.5B_epyc9v74_vnni](1.5B_epyc9v74_vnni/case-001.json) | `b37aab2` | AMD EPYC 9V74 80-Core Processor · VNNI | 96.64 | 94.74 | +1.66 [1.29, 3.14] (6/6 pairs) | 30.63 | 34.72 | -4.08 [-7.31, -3.94] (0/6 pairs) | [52250415507](https://github.com/Sami001-OG/rustllm/actions/runs/52250415507) |
| [1.5B_epyc9v45_vnni](1.5B_epyc9v45_vnni/case-001.json) | `b37aab2` | AMD EPYC 9V45 96-Core Processor · VNNI | 151.61 | 173.51 | -21.07 [-25.21, -17.39] (0/6 pairs) | 36.38 | 39.85 | -3.51 [-7.25, -2.47] (0/6 pairs) | [52249252183](https://github.com/Sami001-OG/rustllm/actions/runs/52249252183) |
| [1.5B_xeon8573_amx](1.5B_xeon8573_amx/case-001.json) | `b37aab2` | INTEL(R) XEON(R) PLATINUM 8573C · AMX | 104.14 | 182.48 | -78.38 [-86.05, -73.85] (0/6 pairs) | 25.55 | 21.34 | +4.04 [3.81, 4.46] (6/6 pairs) | [52250419502](https://github.com/Sami001-OG/rustllm/actions/runs/52250419502) |
| [3B_xeon8370c_vnni_nonamx](3B_xeon8370c_vnni_nonamx/case-001.json) | `b37aab2` | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz · VNNI | 44.49 | 37.67 | +6.59 [6.24, 9.67] (6/6 pairs) | 14.06 | 12.61 | +1.42 [1.02, 1.67] (6/6 pairs) | [52249256689](https://github.com/Sami001-OG/rustllm/actions/runs/52249256689) |
| [7B_epyc7763_avx2](7B_epyc7763_avx2/case-001.json) | `b37aab2` | AMD EPYC 7763 64-Core Processor · AVX2 only | 10.35 | 13.07 | -2.70 [-2.77, -1.90] (0/6 pairs) | 5.50 | 6.91 | -1.56 [-2.02, 0.71] (1/6 pairs) | [52249261351](https://github.com/Sami001-OG/rustllm/actions/runs/52249261351) |

Notes and limitations:
- Cloud runners are shared and heterogeneous. The same CPU model name can appear with or without
  AMX flags; llama.cpp is built with `-DGGML_NATIVE=ON` and benefits from AMX on capable hosts.
  Compare engines within a row, not across rows or hardware classes.
- rustllm prefill includes the final LM head logits for the last prompt token; llama-bench measures
  separate synthetic `-p 21 -n 0` prefill and `-p 0 -n 16` decode workloads, so token contents,
  starting KV depth and warmups are not byte-identical. Raw `case-001.json` lists all disclosures.
- Paired Δ is the median within-pair difference (rustllm − llama.cpp); the CI is the exact
  distribution-free 95% sign/order-statistic interval from six pairs (it spans the full range for n=6).
  Thermal drift and engine warmup differences limit generalization; no CPU affinity or frequency lock.
- Every listed run passed model SHA-256 and tokenizer ID equality checks and generated eight tokens.
  Full-vocabulary Auto-vs-scalar logits differ by normal floating-point reordering across layers
  (cosine 0.996–1.0 depending on runner path; top token identical); the eight-token greedy text is
  byte-identical to the scalar backend (`cli-text.txt`/`scalar-text.txt` gate in the workflow).
  This is not a GPU-vs-scalar parity claim; GPU gates remain unchanged.
- The 1.5B Xeon 8370C case was collected at commit `2cad0f0`; subsequent commits changed AVX2/
  cleanup/docs paths and restored the same paired VNNI tile code. The 3B win uses final commit `b37aab2`.
- Universal inference leadership is not established. Significant absolute wins were measured on
  non-AMX VNNI Xeon 8370C for 3B (and 1.5B prefill on EPYC 9V74 and decode on Xeon 8573);
  AMX-capable Xeons still favor llama.cpp prefill and AVX2-only EPYC 7763 remains behind.
- Two further final-commit 7B AVX2-only EPYC 7763 reruns (runs 52250922932 and 52250927932)
  were consistent: prefill 10.43/10.52 vs llama.cpp 12.86/12.84 tok/s; decode 5.91/6.06
  vs 7.66/7.56 tok/s. One further 7B VNNI run was not available in the final sample window;
  earlier Phase 11 7B VNNI EPYC 9V45 measurements (commit `412161e`, before the paired Q6
  prefill kernel) were 24.81 vs 37.77 tok/s prefill and 8.76 vs 9.53 tok/s decode.
