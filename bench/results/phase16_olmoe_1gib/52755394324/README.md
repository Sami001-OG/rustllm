# Phase 16 cold 1 GiB OLMoE gate — run `52755394324`

Hosted workflow dispatch of **Large model CPU comparison**
(`memory_benchmark=olmoe-1gib`), run
[52755394324](https://github.com/Sami001-OG/rustllm/actions/runs/52755394324),
run number `467`, branch `phase16-low-memory`, commit
`1106b1c051f4527b525f9995e4a1a8b7ea8ea904`. Job
`cgroup v2 memory limit (olmoe-1gib)` **succeeded** (5m37s; run 5m46s);
comparison job skipped. Artifact `large-model-memory-467` was downloaded to
`$PREFIX/tmp/opencode/phase16-1gib/52755394324`; only raw `summary.json`,
`hardware.txt`, model size/SHA-256 metadata, and this README are archived here.
No weights, logit binaries, or host secrets are included.

## Conditions and enforcement

- **Profile:** `olmoe-1gib` (`OLMoE-1B-7B 1 GiB gate`), budgeted run capped at
  `--stream-weights --max-ram 1024 --moe-cache-mb 0`.
- **Model pin:** OLMoE-1B-7B-0924-Instruct Q4_K_M GGUF from pinned Hugging Face
  revision `02ab6ea6894a8418eb14f6d8ee1bfb08bd298080`, `4,213,512,672` bytes,
  SHA-256 `8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`
  (`model-size.txt`, `model-sha256.txt`).
- **Prompt:** `"The capital of France is"`, SHA-256
  `bbaff4d2ecd5892d4a442b0f53131641bf6e6f284761dd20fc0664bc97145762`;
  token IDs `[510, 5347, 273, 6181, 310]` matched expected and were shared by
  both logits and the matched llama.cpp helper.
- **Hardware:** Intel Xeon Platinum 8573C, 4 vCPU, 15 GiB RAM, Ubuntu 26.04.1
  LTS, kernel `7.0.0-1024-azure` (`hardware.txt`). rustc/cargo 1.101.0;
  `rustllm` 957,352 B; `rustllm-bench` reports 885,184 B; llama.cpp pinned at
  `fd36a77cf9f29abaabf0ab43dbd0667110077e15` (`llama.cpp 1.2.0-dev`, helper
  `llama-run 1`). This is the same CPU model as run `52745854114`, but still a
  single shared hosted host.
- **Workload:** 4 threads, F16 KV, context 256, 5-token prompt, 8 greedy
  generated tokens; `budget_run_max_ram_mb=1024` in the manifest.
- **Enforcement:** every case used a fresh cgroup v2 with kernel-readback
  `memory.max=1073741824` B (1 GiB), `memory.high=939524096` B (896 MiB),
  `memory.swap.max=0`, and cold target verification (`resident_pages=0`).
  Kernel probes passed: 64 MiB file-cache charge (`71,032,832` B peak, 0 over
  cap) and 32 MiB OOM probe killed with peak `33,554,432` B and 0 swap.
  Storage reads use labeled `single_device_fallback` on `8:0` (filesystem
  candidate `8:1`).

## Results

| Case | Exit | OOM | VmHWM MiB | memory.peak MiB | Peak≤1GiB | Over B | Swap B | Read MiB / GiB | Wall s | Prefill tok/s | TTFT ms | Decode tok/s | Generated |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| baseline `--no-repack --moe-cache-mb 0` | 0 | false | 875.2 | 896.996 | true | 0 | 0 | 5126.844 / 5.007 | 34.352 | 0.3 | 17218.2 | 0.4 | 8 |
| `--stream-weights --moe-cache-mb 0` | 0 | false | 140.3 | 896.996 | true | 0 | 0 | 4635.855 / 4.527 | 19.680 | 0.6 | 8339.6 | 0.6 | 8 |
| **`--stream-weights --max-ram 1024 --moe-cache-mb 0`** | 0 | false | 142.2 | **479.234** | true | 0 | 0 | **6110.676 / 5.967** | **26.104** | 0.6 | 8349.4 | **0.4** | 8 |
| `rustllm-bench --stream-weights` | 0 | false | 141.67† | 896.984 | true | 0 | 0 | 5211.906 / 5.090 | 22.200 | 0.6 | 8340.033 | 0.579* | 9* (8 measured) |
| baseline logits `--no-repack --moe-cache-mb 0` | 0 | false | — | 896.883 | true | 0 | 0 | 2009.172 / 1.962 | 8.520 | — | — | — | — |
| stream logits `--stream-weights --moe-cache-mb 0` | 0 | false | — | 896.750 | true | 0 | 0 | 1981.570 / 1.935 | 8.393 | — | — | — | — |
| `llama-run-cpu` | 0 | false | — | 896.996 | true | 0 | 0 | 9838.934 / 9.608 | 41.705 | 0.568 | 8797.005 | 0.445 | 8 |

† Bench-only `peak_rss_mb` surrogate (`peak_rss_mb=141.67`); cgroup peak is
separate. *From bench JSON; `decode_ms_per_tok=1727.173`.

All cases: swap current/peak/events = 0, `memory.events.max=0`, OOM false,
`oom_kill=0`, peak over 1 GiB cap 0 B, cold resident pages 0.
`memory.events.high` reclaim counts: baseline 10939, stream 10651, **budget 0**,
bench 12132, baseline logits 3262, stream logits 3054, llama-run 15447. The
non-budget peaks cluster just above `memory.high` (~897 MiB) but ~127 MiB below
the hard 1 GiB cap; the budgeted peak is well below both.

### Plan / budget fit

The planner accepted the `--max-ram 1024` budgeted run: exit 0, loaded context
256 (not reduced), F16 KV, 4 threads, no planner-fit rejection. Bench JSON
reports `stream_file_bytes=4,211,730,432` B, `stream_working_bytes=414,640,128`
B, `planned_cpu_bytes=454,877,312` B (433.8 MiB), and unbudgeted
`usable_cpu_bytes=13,185,842,790` B (~12.28 GiB). Under `--max-ram 1024` the
effective usable CPU budget is capped at 1024 MiB, so the 433.8 MiB planned CPU
peak fits with ~590.2 MiB headroom; the observed budget peak is 479.234 MiB with
zero `memory.events.high` reclaim. No `rustllm plan` output was logged, so exact
retained/cold layer counts are **not** claimed.

### Budgeted run comparison

- **Memory:** budget peak **479.234 MiB**, about **417.8 MiB lower** than
  baseline (896.996) and stream (896.996), and below `memory.high` (896 MiB)
  with zero high reclaim events. `VmHWM` is 142.2 MiB, nearly identical to
  stream (140.3 MiB) and far below baseline (875.2 MiB).
- **I/O and speed:** budget reads **5.967 GiB** versus 5.007 GiB baseline
  (+19.2%) and 4.527 GiB stream (+31.8%). Wall time is **26.104 s** versus
  34.352 s baseline and 19.680 s stream, driven by decode at **0.4 tok/s**
  (decode 17712.5 ms) versus 0.6 tok/s for stream. Prefill/TTFT is essentially
  unchanged (~0.6 tok/s, ~8.34 s).

### Parity and zero MoE cache

- **Greedy text:** baseline, stream, and budget outputs are byte-identical
  32-byte strings `" Paris.\n\nThe currency of France\n"` (SHA-256
  `049a4b1ef0ce403a7528738cc5fdd06d647ae5d7357127e8c9ba8bd57a59aed9`);
  generated counts 8/8/8 requested 8.
- **Logits:** all 50,304 values exactly equal (`cosine=1.0`, `max_abs=0.0`,
  top 7785 both, `passed=true`).
- **Matched llama-run-cpu helper:** status **passed**, validation passed, byte
  parity true for 31 B after stripping rustllm's single trailing newline,
  SHA-256 `77cdd0abb035830cf198e5a7abb84236f337056090b97c83696b7be8af08d18f`.
  Generated token IDs `[7785, 15, 187, 187, 510, 14731, 273, 6181]`, 8/8
  tokens, `decode_calls=7`, `decode_tokens_measured=7`,
  `stopped_on_eog=false`, `stop_reason=max_tokens`. Helper timings: load
  17105.229 ms, context init 20.806 ms, prefill 8796.438 ms, TTFT 8797.005 ms,
  decode 15735.646 ms, total 41659.796 ms.
- **Zero MoE heap cache:** baseline, stream, and budget runs all report
  `capacity 0 experts (0.0 MiB)`, hits 0, misses 1340, evictions 0, prefetches
  1340; bench JSON reports `moe_cache_capacity=0`, `moe_cache_bytes=0`, hits 0,
  misses 1468, evictions 0, prefetches 1468. Both logits commands were invoked
  with `--moe-cache-mb 0`.

## Limitations

Single cold run per case on one shared hosted Xeon 8573C host; host-specific,
no repeated samples or confidence intervals. Storage reads are cumulative
block-device reads via labeled single-device fallback, not unique model bytes.
`llama-bench` was not supplied (skipped). `memory.peak` includes charged file
cache; `VmHWM` is process RSS high-water mark (bench value is the labeled
`peak_rss_mb` surrogate; helper VmHWM unavailable).
