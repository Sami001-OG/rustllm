# Phase 12 hosted CPU results

Qwen2.5-Instruct Q4_K_M comparisons against llama.cpp `fd36a77cf9f29abaabf0ab43dbd0667110077e15`
using `.github/workflows/large-model.yml`: four CPU threads, six alternating engine pairs,
F16 KV, 21 prompt tokens and 16 measured decode tokens per engine. Rates are median tokens/s.
Each case records its commit, CPU, flags, model SHA-256 and raw paired samples in the linked files.

All rows below were collected at commit `387727b09239ddaaee5e4cf2a413a59388d0ee7f`
(tag `bench-v21`). Paired Δ is the median within-pair difference (rustllm − llama.cpp)
and the 95% interval is the paired sign/order-statistic interval from six pairs.

| Case / raw samples | Commit | CPU class (see hardware.txt) | Prefill rustllm | Prefill llama.cpp | Δ prefill [95% CI] | Decode rustllm | Decode llama.cpp | Δ decode [95% CI] | Run |
|---|---|---|---:|---:|---|---:|---:|---|---|
| [1.5B_epyc9v74_vnni](1.5B_epyc9v74_vnni/case-001.json) | `387727b` | AMD EPYC 9V74 80-Core · VNNI | 120.16 | 94.15 | +25.98 [+25.17, +31.16] (6/6) | 35.23 | 33.70 | +1.28 [+0.66, +2.26] (6/6) | [52470280107](https://github.com/Sami001-OG/rustllm/actions/runs/52470280107) |
| [1.5B_epyc9v45_vnni](1.5B_epyc9v45_vnni/case-001.json) | `387727b` | AMD EPYC 9V45 96-Core · VNNI | 185.83 | 184.12 | +1.71 [-5.15, +5.13] (5/6) | 45.34 | 42.86 | +2.35 [+1.26, +5.72] (6/6) | [52470341102](https://github.com/Sami001-OG/rustllm/actions/runs/52470341102) |
| [1.5B_xeon6975p_amx](1.5B_xeon6975p_amx/case-001.json) | `387727b` | Intel Xeon 6975P-C · AMX | 192.77 | 182.52 | +11.54 [+6.59, +27.60] (6/6) | 32.76 | 20.22 | +12.22 [+11.49, +14.56] (6/6) | [52470329092](https://github.com/Sami001-OG/rustllm/actions/runs/52470329092) |
| [1.5B_xeon8370c_vnni_nonamx](1.5B_xeon8370c_vnni_nonamx/case-001.json) | `387727b` | Intel Xeon 8370C · VNNI, no AMX | 86.50 | 82.07 | +3.83 [+1.74, +8.78] (6/6) | 27.71 | 23.42 | +3.84 [+3.67, +5.01] (6/6) | [52470316648](https://github.com/Sami001-OG/rustllm/actions/runs/52470316648) |
| [1.5B_epyc7763_avx2](1.5B_epyc7763_avx2/case-001.json) | `387727b` | AMD EPYC 7763 · AVX2 only | 54.38 | 61.01 | -6.52 [-10.33, -6.18] (0/6) | 32.42 | 33.22 | -0.31 [-2.51, +12.07] (2/6) | [52470335554](https://github.com/Sami001-OG/rustllm/actions/runs/52470335554) |
| [3B_epyc9v74_vnni](3B_epyc9v74_vnni/case-001.json) | `387727b` | AMD EPYC 9V74 80-Core · VNNI | 58.92 | 44.98 | +13.76 [+12.83, +14.67] (6/6) | 18.23 | 16.57 | +1.30 [-0.13, +1.84] (5/6) | [52471601398](https://github.com/Sami001-OG/rustllm/actions/runs/52471601398) |
| [3B_epyc9v45_vnni](3B_epyc9v45_vnni/case-001.json) | `387727b` | AMD EPYC 9V45 96-Core · VNNI | 84.18 | 82.18 | +1.40 [+0.41, +7.32] (6/6) | 21.41 | 20.84 | +0.82 [-0.26, +2.82] (4/6) | [52474052742](https://github.com/Sami001-OG/rustllm/actions/runs/52474052742) |
| [3B_xeon6975p_amx](3B_xeon6975p_amx/case-001.json) | `387727b` | Intel Xeon 6975P-C · AMX | 97.92 | 93.58 | +4.58 [+0.47, +7.70] (6/6) | 17.29 | 11.51 | +5.74 [+5.39, +6.15] (6/6) | [52471563133](https://github.com/Sami001-OG/rustllm/actions/runs/52471563133) |
| [3B_xeon8370c_vnni_nonamx](3B_xeon8370c_vnni_nonamx/case-001.json) | `387727b` | Intel Xeon 8370C · VNNI, no AMX | 37.78 | 35.70 | +2.11 [+0.83, +3.37] (6/6) | 13.41 | 11.72 | +1.67 [+1.23, +2.24] (6/6) | [52471586839](https://github.com/Sami001-OG/rustllm/actions/runs/52471586839) |
| [3B_epyc7763_avx2](3B_epyc7763_avx2/case-001.json) | `387727b` | AMD EPYC 7763 · AVX2 only | 27.09 | 29.24 | -2.32 [-7.63, -1.85] (0/6) | 17.66 | 17.35 | +0.51 [-7.41, +2.12] (5/6) | [52471571055](https://github.com/Sami001-OG/rustllm/actions/runs/52471571055) |
| [7B_epyc9v74_vnni](7B_epyc9v74_vnni/case-001.json) | `387727b` | AMD EPYC 9V74 80-Core · VNNI | 25.99 | 21.03 | +4.96 [+2.26, +5.07] (6/6) | 8.36 | 8.02 | +0.40 [+0.17, +1.04] (6/6) | [52471627244](https://github.com/Sami001-OG/rustllm/actions/runs/52471627244) |
| [7B_epyc9v45_vnni](7B_epyc9v45_vnni/case-001.json) | `387727b` | AMD EPYC 9V45 96-Core · VNNI | 37.06 | 37.84 | -0.16 [-3.20, +2.90] (3/6) | 9.86 | 9.46 | +0.50 [-0.18, +1.19] (5/6) | [52471638140](https://github.com/Sami001-OG/rustllm/actions/runs/52471638140) |
| [7B_epyc7763_avx2](7B_epyc7763_avx2/case-001.json) | `387727b` | AMD EPYC 7763 · AVX2 only | 11.82 | 12.30 | -0.63 [-1.15, -0.29] (0/6) | 7.30 | 7.18 | +0.05 [-1.83, +1.13] (3/6) | [52471648839](https://github.com/Sami001-OG/rustllm/actions/runs/52471648839) |

Notes and limitations:
- Cloud runners are shared and heterogeneous. The same CPU model name can appear with or without
  AMX flags; llama.cpp is built with `-DGGML_NATIVE=ON` and uses AMX on AMX-capable hosts. Compare
  engines within a row, not across rows or hardware classes. `rustllm` enables Linux AMX tile
  permission at runtime; non-AMX hosts take the AVX-512 VNNI or AVX2 paths.
- rustllm prefill includes the final LM head logits for the last prompt token; llama-bench measures
  separate synthetic `-p 21 -n 0` prefill and `-p 0 -n 16` decode workloads, so token contents,
  starting KV depth and warmups are not byte-identical. Raw `case-001.json` lists all disclosures.
- All 14 listed runs passed model SHA-256 and tokenizer ID equality checks and generated eight
  tokens in CLI smoke. Full-vocabulary Auto-vs-scalar logits differed only by normal floating-point
  reordering across layers (cosine 0.995–1.000, identical top token 220); eight-token greedy CLI
  text was byte-identical to the scalar backend (`cli-text.txt`/`scalar-text.txt` gate). This is not
  a GPU-vs-scalar parity claim; GPU gates remain unchanged.
- **Binary and weight/RSS bytes:** the release x86_64 default CPU `rustllm` binary was 954,408 bytes
  in these runs (<1,000,000 and <960 KiB), and `cargo tree -p rustllm-cli` has zero GPU crates.
  Local AArch64 Termux release binary is 758,272 bytes. No GPU bits are present in the default
  build. GGUF sizes are 986,048,768 B (1.5B), 1,929,903,264 B (3B), and 4,683,074,240 B (7B).
  Median rustllm VmHWM was 1,899 MiB (1.5B AMD/non-AMX Xeon), 3,493 MiB (1.5B AMX Xeon),
  3,703 MiB (3B AMD/non-AMX Xeon), 6,887 MiB (3B AMX Xeon), and 8,959 MiB (7B AMD). VmHWM is
  recorded for rustllm only and is not paired with llama-bench; AMX hosts allocate expanded int8
  Q4_K/Q6_K tiles (4416 B per tile) in addition to the compact decode layout.
- **Phase 12 kernel changes included here:** 256-bit VNNI AMX-compatible Q6 decode uses a compact
  1696-byte contiguous-chunk AMD layout with reordered FP16/d metadata and `vpshufd` scale
  expansion; AVX2-only Q4 packed decode uses a split-half 1152-byte layout, and AVX2 Q6 decode uses
  the compact layout with a fused signed-16-bit bias table; AVX-512/AVX2 prefill tiles decode each
  weight block into a small L1 buffer and process four rows per tile with memory-broadcast dwords;
  decode/prefill task sizing balances chunks across the thread pool; AMX prefill pipelines TMUL
  groups against the AVX-512 scale pass and folds signed minima with `vpdpwssd`. All packed kernel
  layouts are bit-exact (`maxdiff=0`) to scalar/raw references in `kernel-bench.log` and the
  non-ignored `x86_packed_gemv_variants_match_scalar`/`x86_prefill_tiles_match_scalar` tests.
- **Residual gaps (honest):** rustllm leads both phases on EPYC 9V74 across 1.5B/3B/7B and on the
  Xeon 6975P AMX and Xeon 8370C non-AMX rows (6/6 pairs except 3B EPYC 9V74 decode: 5/6, CI crosses
  zero). On EPYC 9V45, 3B prefill wins +1.40 (6/6, CI +0.41 to +7.32); 1.5B prefill is +1.71
  (5/6, CI crosses zero), 7B prefill is essentially tied (−0.16, 3/6), and decode is positive at
  +2.35/+0.82/+0.50 for 1.5B/3B/7B (some intervals cross zero). The legacy AVX2-only EPYC 7763 path
  is near parity on decode (3B +0.51 5/6, 7B +0.05 3/6, 1.5B −0.31 2/6; all CIs cross zero) while
  its AVX2 prefill remains behind by 5–12% (−6.52/−2.32/−0.63 tok/s at 1.5B/3B/7B). Universal
  inference leadership is not established; these are hardware- and revision-specific paired
  measurements.
