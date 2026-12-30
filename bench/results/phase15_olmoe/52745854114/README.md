# Phase 15 cold 2 GiB OLMoE adaptive-cache gate — run `52745854114`

Hosted workflow dispatch of **Large model CPU comparison**
(`memory_benchmark=olmoe-2gib`), run
[52745854114](https://github.com/Sami001-OG/rustllm/actions/runs/52745854114),
run number `466`, branch `phase15-moe-adaptive`, commit
`1092e1e927434300da2390490bff8467e68f1a19`. Job
`cgroup v2 memory limit (olmoe-2gib)` **succeeded** (4m42s; run 4m50s);
comparison job skipped. Artifact `large-model-memory-466` was downloaded to
`$PREFIX/tmp/opencode/phase14-olmoe/52745854114`; only raw `summary.json`,
`hardware.txt`, and this README are archived here. No weights, logit binaries,
or host secrets are included.

## Conditions and enforcement

- **Model:** OLMoE-1B-7B-0924-Instruct Q4_K_M, `4,213,512,672` bytes, SHA-256
  `8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`.
- **Prompt:** `"The capital of France is"`, SHA-256
  `bbaff4d2ecd5892d4a442b0f53131641bf6e6f284761dd20fc0664bc97145762`;
  token IDs `[510, 5347, 273, 6181, 310]` matched expected and were shared by
  logits and the matched llama.cpp helper.
- **Hardware:** Intel Xeon Platinum 8573C, 4 vCPU, 15 GiB RAM, Ubuntu 26.04.1
  LTS, kernel `7.0.0-1024-azure` (`hardware.txt`). rustc/cargo 1.101.0;
  `rustllm` 957,352 B; `rustllm-bench` reports 885,184 B; llama.cpp pinned at
  `fd36a77cf9f29abaabf0ab43dbd0667110077e15` (`llama.cpp 1.2.0-dev`, helper
  `llama-run 1`). This is a different host CPU from run `52740895420` (EPYC
  9V74), so cross-run absolute speeds are not comparable.
- **Workload:** 4 threads, F16 KV, context 256, 5-token prompt, 8 greedy tokens.
- **Enforcement:** every case used a fresh cgroup v2 with kernel-readback
  `memory.max=2147483648` B (2 GiB), `memory.high=2013265920` B (1920 MiB),
  `memory.swap.max=0`, cold target verification (`resident_pages=0`), and
  kernel probes passed (64 MiB file-cache charge; 32 MiB OOM probe killed,
  swap 0). Storage reads use labeled `single_device_fallback` on `8:0`
  (filesystem candidate `8:1`).

## Results

| Case | Exit | OOM | VmHWM MiB | memory.peak MiB | Peak≤2GiB | Over B | Swap B | Read MiB / GiB | Wall s | Prefill tok/s | TTFT ms | Decode tok/s | Generated |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| baseline `--no-repack` | 0 | false | 1870.9 | 1920.926 | true | 0 | 0 | 3204.898 / 3.130 | 13.548 | 0.6 | 8431.9 | 1.4 | 8 |
| `--stream-weights` | 0 | false | 142.9 | 1920.965 | true | 0 | 0 | 3146.371 / 3.073 | 13.277 | 0.6 | 8244.4 | 1.4 | 8 |
| **`--stream-weights --max-ram 2048`** | 0 | false | 142.9 | **1038.543** | true | 0 | 0 | **5115.430 / 4.996** | **21.618** | 0.6 | 8283.1 | **0.5** | 8 |
| `rustllm-bench --stream-weights` | 0 | false | 143.0† | 1920.961 | true | 0 | 0 | 3353.676 / 3.275 | 14.131 | 0.607* | 8239.006* | 1.367* | 9* (8 measured) |
| baseline logits | 0 | false | — | 1920.516 | true | 0 | 0 | 2013.824 / 1.967 | 8.506 | — | — | — | — |
| stream logits | 0 | false | — | 1920.559 | true | 0 | 0 | 1968.488 / 1.922 | 8.283 | — | — | — | — |
| `llama-run-cpu` | 0 | false | — | 1920.980 | true | 0 | 0 | 7152.203 / 6.985 | 30.227 | 0.784 | 6379.025 | 1.032 | 8 |

† Bench-only `peak_rss_mb` surrogate (`peak_rss_mb=143.00`); cgroup peak is
separate. *From bench JSON; `decode_ms_per_tok=731.502`.

All cases: swap current/peak/events = 0, `memory.events.max=0`, OOM false,
`oom_kill=0`, peak over 2 GiB cap 0 B, cold resident pages 0. `memory.events.high`
reclaim counts: baseline 2420, stream 2363, **budget 0**, bench 2727 baseline
logits 201, stream logits 123, llama-run 11002.

### Budgeted run comparison

- **Memory:** budget peak **1038.543 MiB**, about **882 MiB lower** than
  baseline (1920.926) and stream (1920.965), and below `memory.high` (1920 MiB)
  with zero `memory.high` reclaim events. `VmHWM` is 142.9 MiB, same as stream.
- **I/O and speed:** budget reads **4.996 GiB** versus 3.130 GiB baseline
  (+59.6%) and 3.073 GiB stream (+62.6%). Wall time is **21.618 s** versus
  13.548 s baseline and 13.277 s stream, driven by decode falling to **0.5
  tok/s** (decode 13295.1 ms) versus 1.4 tok/s (~5 s decode) for baseline/stream.
  Prefill/TTFT is essentially unchanged (~0.6 tok/s, 8.24–8.43 s). Budget run is
  still faster in wall time than matched llama.cpp (30.227 s).
- **Parity:** baseline/stream/budget greedy text are byte-identical 32-byte
  outputs `" Paris.\n\nThe currency of France\n"` (SHA-256
  `049a4b1ef0ce403a7528738cc5fdd06d647ae5d7357127e8c9ba8bd57a59aed9`);
  generated counts 8/8/8. Logits all 50,304 values exactly equal (`cosine=1.0`,
  `max_abs=0.0`, top 7785); llama-run byte parity true for 31 B after stripping
  rustllm's single trailing newline, SHA-256
  `77cdd0abb035830cf198e5a7abb84236f337056090b97c83696b7be8af08d18f`.
- **Zero MoE heap cache:** baseline, stream, and budget runs all report
  `capacity 0 experts (0.0 MiB)`, hits 0, misses 1340, prefetches 1340; bench
  JSON reports `moe_cache_capacity=0`, `moe_cache_bytes=0`, misses 1468. Both
  logits commands passed `--moe-cache-mb 0`.
- **Helper:** llama-run-cpu passed validation/parity, exit 0, no timeout/OOM;
  load 16989.343 ms, prefill 6378.488 ms, decode 6783.279 ms, total
  30172.494 ms; helper JSON has no process VmHWM field.

### Plan output / cold layers

No `rustllm plan` output was logged in the artifact, so exact retained-layer
and cold-layer counts are **not available** from this run. Bench JSON on the
unbudgeted bench reports `stream_file_bytes=4211730432`,
`stream_working_bytes=414640128`, `planned_cpu_bytes=454877312`,
`usable_cpu_bytes=12855821926`; the budgeted CLI case has no plan line in its
stats output. The observed budget peak below `memory.high` with zero high
reclaim events and ~1.9 GiB extra reads versus unbudgeted stream is consistent
with adaptive file-cache retention/cold eviction, but retained/cold layer
counts are not claimed.

## Limitations

Single cold run per case on one shared Xeon 8573C host; host-specific, no
repeated samples or CIs. Storage reads are cumulative block-device reads via
labeled single-device fallback, not unique model bytes. `llama-bench` was not
supplied (skipped). `memory.peak` includes charged file cache; `VmHWM` is
process RSS high-water mark (bench value is the labeled `peak_rss_mb` surrogate;
helper VmHWM unavailable).
