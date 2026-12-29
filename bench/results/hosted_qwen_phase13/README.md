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

Workload: short prompt (21 tokens), 16 measured decode tokens. All 4 runs succeeded.

| Run / files | Model | CPU / class | VmHWM (MiB) | Prefill rustllm / llama.cpp; paired delta [95% CI], wins | Decode rustllm / llama.cpp; paired delta [95% CI], wins |
|---|---|---:|---:|---|---|
| [52502937540](ff5083b_52502937540_7B_epyc9v74/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502937540)) | 7B | AMD EPYC 9V74; AVX2 + AVX-512F/BW/VNNI, non-AMX | 8378.165 | 25.49 / 20.73; **+4.93** [+3.14, +6.43], 6/6 | 8.03 / 7.40; **+0.56** [+0.23, +1.10], 6/6 |
| [52502937875](ff5083b_52502937875_1.5B_xeon8573c/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502937875)) | 1.5B | Intel Xeon Platinum 8573C; AVX2 + AVX-512F/BW/VNNI, AMX flags not exposed | 1905.60 | 91.81 / 83.64; **+9.11** [+6.12, +10.27], 6/6 | 25.14 / 22.85; **+2.17** [+1.76, +2.50], 6/6 |
| [52502937750](ff5083b_52502937750_1.5B_epyc9v45/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502937750)) | 1.5B | AMD EPYC 9V45; AVX2 + AVX-512F/BW/VNNI, non-AMX | 1899.085 | 175.83 / 172.88; **+2.95** [-3.62, +8.75], 5/6 | 42.32 / 39.70; **+2.60** [-1.67, +4.11], 5/6 |
| [52502937522](ff5083b_52502937522_1.5B_xeon6975p_amx/) ([run](https://github.com/Sami001-OG/rustllm/actions/runs/52502937522)) | 1.5B | Intel Xeon 6975P-C; AVX2 + AVX-512F/BW/VNNI, **AMX** (`amx_tile`, `amx_int8`) | 3253.19 | 195.26 / 189.57; **+6.76** [-15.22, +11.64], 4/6 | 32.05 / 21.81; **+10.29** [+7.86, +10.90], 6/6 |

Logit parity (absolute `logit-parity.json` values match the corresponding Phase 12 artifacts):
1.5B non-AMX cosine `0.9968152506421591`, max diff `1.078691005706787`, top token 220 both;
1.5B AMX cosine `0.9952992748763938`, max diff `1.3047504425048828`, top token 220 both;
7B cosine `0.9997826583119075`, max diff `0.7686276435852051`, top token 220 both.
Tokenizer match true for all four; auto/scalar greedy text identical for all four.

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
  even within one CPU name. Compare paired samples within a run; the 4 `ff5083b` 1.5B runs mix non-AMX
  VNNI and one AMX host, while the `ac34676` 128p host is AVX2-only and has a different workload.
- `n=6` sign intervals are very wide (as shown) and are descriptive, not proof of significance.
- rustllm peak RSS is process VmHWM; llama.cpp RSS is per-invocation `ru_maxrss` (prefill/decode separate
  processes), and warmup/repacking/page-fault scopes differ.
- The `ac34676` 512p parity check used a 128-token capped parity prompt per workflow metadata; the greedy
  gate failure is preserved as evidence and was not retried or hidden.
