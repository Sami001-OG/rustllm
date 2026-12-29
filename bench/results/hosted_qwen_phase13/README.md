# Phase 13 hosted CPU results

Public `ubuntu-latest` runners, 4 threads, F16 KV, context 2048, 6 paired repetitions.
Both engines use revision-pinned Qwen2.5 Instruct Q4_K_M GGUF files (model SHA-256 checked by the workflow):
1.5B = `986,048,768` bytes (`1adf0b...f3370`); 7B = `4,683,074,240` bytes (`65b8fc...21423`).
All rustllm runs used a **958,360-byte** x86_64 CPU binary (`<960,000`). llama.cpp revision:
`fd36a77cf9f29abaabf0ab43dbd0667110077e15`.

Rates are tokens/s. Paired deltas are median within-pair differences (rustllm - llama.cpp) with the
exact 95% sign interval, recomputed from each `case-001.json` `raw_samples` with `bench/paired_stats.py`.
Peak RAM is rustllm VmHWM (median of raw `peak_rss_mb` samples); llama.cpp RSS (where available) is
`os.wait4` `ru_maxrss`. Only raw case, metadata, hardware, tokenizer, parity and auto/scalar text
evidence is stored here; no weights or build/kernel logs were copied.

## Revision `ff5083b` (tag `bench-phase13-memory-1`)

Workload: short prompt (21 tokens), 16 measured decode tokens. All 7 runs succeeded.

| Run / files | Model | CPU / class | VmHWM (MiB) | Prefill rustllm / llama.cpp; paired delta [95% CI], wins | Decode rustllm / llama.cpp; paired delta [95% CI], wins |
|---|---|---:|---:|---|---|
| [52502937540](ff5083b_52502937540_7B_epyc9v74/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502937540)) | 7B | AMD EPYC 9V74; AVX2 + AVX-512F/BW/VNNI, non-AMX | 8378.165 | 25.49 / 20.73; **+4.93** [+3.14, +6.43], 6/6 | 8.03 / 7.40; **+0.56** [+0.23, +1.10], 6/6 |
| [52502937875](ff5083b_52502937875_1.5B_xeon8573c/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502937875)) | 1.5B | Intel Xeon Platinum 8573C; AVX2 + AVX-512F/BW/VNNI, AMX flags not exposed | 1905.60 | 91.81 / 83.64; **+9.11** [+6.12, +10.27], 6/6 | 25.14 / 22.85; **+2.17** [+1.76, +2.50], 6/6 |
| [52502937750](ff5083b_52502937750_1.5B_epyc9v45/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502937750)) | 1.5B | AMD EPYC 9V45; AVX2 + AVX-512F/BW/VNNI, non-AMX | 1899.085 | 175.83 / 172.88; **+2.95** [-3.62, +8.75], 5/6 | 42.32 / 39.70; **+2.60** [-1.67, +4.11], 5/6 |
| [52502937522](ff5083b_52502937522_1.5B_xeon6975p_amx/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502937522)) | 1.5B | Intel Xeon 6975P-C; AVX2 + AVX-512F/BW/VNNI, **AMX** (`amx_tile`, `amx_int8`) | 3253.19 | 195.26 / 189.57; **+6.76** [-15.22, +11.64], 4/6 | 32.05 / 21.81; **+10.29** [+7.86, +10.90], 6/6 |
| [52503792107](ff5083b_52503792107_1.5B_xeon6975p_amx/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52503792107)) | 1.5B | Intel Xeon 6975P-C; AVX2 + AVX-512F/BW/VNNI, **AMX** (`amx_tile`, `amx_int8`) | 3253.25 | 195.02 / 187.50; **+7.81** [-12.41, +36.51], 5/6 | 32.64 / 21.40; **+11.29** [+10.92, +13.31], 6/6 |
| [52505532706](ff5083b_52505532706_1.5B_xeon8573c/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52505532706)) | 1.5B | Intel Xeon Platinum 8573C; AVX2 + AVX-512F/BW/VNNI, AMX flags not exposed | 1905.64 | 90.84 / 81.40; **+10.09** [+7.98, +12.89], 6/6 | 25.20 / 23.14; **+2.28** [+1.15, +2.94], 6/6 |
| [52506934231](ff5083b_52506934231_1.5B_epyc9v74/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52506934231)) | 1.5B | AMD EPYC 9V74; AVX2 + AVX-512F/BW/VNNI, non-AMX | 1899.14 | 119.91 / 92.53; **+28.25** [+23.67, +54.81], 6/6 | 33.56 / 31.98; **+1.53** [+0.85, +2.77], 6/6 |

Logit parity (absolute `logit-parity.json` values match the corresponding Phase 12 artifacts):
1.5B non-AMX cosine `0.9968152506421591`, max diff `1.078691005706787`, top token 220 both
(EPYC 9V45, EPYC 9V74, Xeon Platinum 8573C);
1.5B AMX cosine `0.9952992748763938`, max diff `1.3047504425048828`, top token 220 both
(Xeon 6975P-C);
7B cosine `0.9997826583119075`, max diff `0.7686276435852051`, top token 220 both.
Tokenizer match true for all seven; auto/scalar greedy text identical for all seven
(` 11, 13,\n`). This is an Auto-vs-scalar CPU parity check, not a GPU-vs-scalar parity claim.

## Kernel-only timing evidence (not model throughput)

Direct AVX2 Q4_K prefill microbenchmarks from `x86 VNNI kernel bench`
(`cargo test --release --locked -p rustllm-kernels --lib benchmark_avx2_q4_prefill_tiles -- --ignored --nocapture`).
These measure kernels in isolation on a representative 16x3072x1536 shape, are not equivalent to end-to-end
model throughput, and are reported separately from the model runs above. All runs passed parity tests
(27 passed, 0 failed, 3 ignored) with `maxdiff=0`.

| Commit | Run | CPU | Kernel-only result |
|---|---|---|---|
| `27b1dd9` | [52495175416](https://github.com/Sami001-OG/rustllm/actions/runs/52495175416) | Intel Xeon 6975P-C | tile baseline 1.492 ms (101.2 GFLOP/s) -> new 1.236 ms (122.1 GFLOP/s), **1.207x**, `maxdiff=0`; est. 21-token Q4 matmul 1.150x if 5 tail tokens unchanged |
| `27b1dd9` | [52495636790](https://github.com/Sami001-OG/rustllm/actions/runs/52495636790) | AMD EPYC 7763 | tile baseline 1.680 ms (89.9 GFLOP/s) -> new 1.481 ms (101.9 GFLOP/s), **1.134x**, `maxdiff=0`; est. 21-token Q4 matmul 1.099x |
| `27b1dd9` | [52495643433](https://github.com/Sami001-OG/rustllm/actions/runs/52495643433) | AMD EPYC 9V74 | tile baseline 1.321 ms (114.3 GFLOP/s) -> new 1.161 ms (130.0 GFLOP/s), **1.138x**, `maxdiff=0`; est. 21-token Q4 matmul 1.102x |
| `3cc95ed` | [52500897392](https://github.com/Sami001-OG/rustllm/actions/runs/52500897392) | Intel Xeon 6975P-C | Q4 tile 1.293 ms (116.8 GFLOP/s); 4-token packed tail single 0.484 ms -> paired 0.351 ms, **1.380x**, `maxdiff=0` |
| `3cc95ed` | [52500904324](https://github.com/Sami001-OG/rustllm/actions/runs/52500904324) | Intel Xeon 6975P-C | Q4 tile 1.340 ms (112.7 GFLOP/s); 4-token packed tail single 0.498 ms -> paired 0.355 ms, **1.402x**, `maxdiff=0` |
| `3cc95ed` | [52501669565](https://github.com/Sami001-OG/rustllm/actions/runs/52501669565) | AMD EPYC 7763 | Q4 tile 1.499 ms (100.7 GFLOP/s); 4-token packed tail single 0.504 ms -> paired 0.387 ms, **1.304x**, `maxdiff=0` |

Note: no `ff5083b` short end-to-end run above landed on an AMD EPYC 7763 host; EPYC 7763 evidence in
this section is kernel-only.

## Revision `ac34676` (tag `bench-phase13-lengths-1`)

Longer-workload revision. The 128p run succeeded; the 512p run failed the greedy auto/scalar text gate.
Both runs used the same 1.5B model and 958,360-byte binary as above.

### Successful: 128 prompt tokens / 64 decode tokens

- [52502657810](ac34676_52502657810_1.5B_128p64d/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502657810)),
  AMD EPYC 7763, AVX2/BMI2, no AVX-512/VNNI, non-AMX.
- Peak RAM: rustllm VmHWM **1900.02 MiB**; llama.cpp prefill 1619.33 MiB, decode 1622.87 MiB,
  pair max 1622.87 MiB (rustllm / llama.cpp pair max 1.17x).
- Prefill: rustllm 66.36, llama.cpp 73.64, paired delta **-7.48** [-9.16, +17.24], 1/6.
- Decode: rustllm 31.50, llama.cpp 32.82, paired delta **-1.36** [-3.05, +13.09], 1/6.
- Parity: tokenizer match true (128/128 tokens both); logit cosine `0.9976649824576902`,
  max diff `0.923857569694519`, top token 576 both; auto and scalar greedy texts both exactly
  ` The optimized results are the best results for`.

### Failed: 512 prompt tokens / 64 decode tokens

- [52502663257](ac34676_52502663257_1.5B_512p64d_failed/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502663257)),
  Intel Xeon Platinum 8573C, AVX2 + AVX-512F/BW/VNNI, non-AMX (AMX flags not exposed), concluded **failure**.
- Failed the greedy auto-vs-scalar text gate on the 128-token parity prompt:
  - auto: ` The optimized results are 1.5`
  - scalar: ` The optimized results are the best results for`
- Parity prompt logits still had matching top token 576 (cosine `0.9977313900710427`, max diff
  `0.9557515382766724`), so token-level logits were close but greedy decoding diverged.
- No `case-001.json`, throughput table, peak-RSS samples, or tokenizer comparison were produced:
  the workflow failed before the matrix/tokenizer-report stages. Its `metadata.json` records
  `"tokenizer": null`; metadata, hardware, logit parity and the mismatched auto/scalar texts are preserved.

## Caveats

- Shared, heterogeneous public runners; CPU model/flags vary between runs and AMX exposure can differ
  even within one CPU name. Compare paired samples within a run; the 7 `ff5083b` short runs include six
  1.5B runs across non-AMX VNNI and AMX hosts plus one 7B EPYC 9V74 run, while the `ac34676` 128p host
  is AVX2-only and has a different workload.
- `n=6` sign intervals are very wide (as shown) and are descriptive, not proof of significance.
- rustllm peak RSS is process VmHWM; llama.cpp RSS is per-invocation `ru_maxrss` (prefill/decode separate
  processes), and warmup/repacking/page-fault scopes differ.
- The `ac34676` 512p parity check used a 128-token capped parity prompt per workflow metadata; the greedy
  gate failure is preserved as evidence and was not retried or hidden.
