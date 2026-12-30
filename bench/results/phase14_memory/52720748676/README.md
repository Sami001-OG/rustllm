# Phase 14 cold 4 GiB cgroup v2 memory benchmark — run `52720748676`

Hosted workflow dispatch of **Large model CPU comparison** (`memory_benchmark=qwen2.5-7b-4gib`), run
[52720748676](https://github.com/Sami001-OG/rustllm/actions/runs/52720748676), branch `phase14-memory`,
commit `444775354a2aee22ad63da740d10847ae2a52cb3`. Job `4 GiB cgroup v2 memory limit (Qwen2.5-7B)`
**succeeded** (40m31s); comparison job skipped. Artifact `large-model-memory-462` downloaded to
`$PREFIX/tmp/opencode/phase14-7b/52720748676`; only `summary.json` and `hardware.txt` are archived here
(no model weights, logit binaries, or host secrets).

## Conditions and enforcement

- **Model:** revision-pinned Qwen2.5-7B-Instruct Q4_K_M GGUF, `4,683,074,240` bytes (4.36 GiB),
  SHA-256 `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`.
  Prompt `"The first 100 prime numbers are 2, 3, 5, 7,"` (21 tokens, SHA-256
  `2c238599676da0826e3d4041694d5b1f24a0c86ff2451c3e20399d8c3dadfed9`).
- **Hardware:** Intel Xeon 6975P-C, 4 vCPU, 15 GiB RAM, Ubuntu 26.04.1 LTS, kernel
  `7.0.0-1021-aws` (see `hardware.txt`); rustc/cargo 1.101.0; llama.cpp pinned at
  `fd36a77cf9f29abaabf0ab43dbd0667110077e15` (`llama-bench 1.2.0-dev`).
- **Binary sizes:** `rustllm` **956,936 B**; `rustllm-bench` reports **884,992 B** in its benchmark JSON.
- **Workload:** 4 threads, F16 KV cache, context 2048, 21-token prompt, 16 greedy decode tokens.
- **Limit:** fresh cgroup v2 per run with `memory.max=4,294,967,296` B (4 GiB), `memory.high=3968 MiB`,
  `memory.swap.max=0`, verified by kernel readback. Before each run the model was evicted with
  `fsync` + `POSIX_FADV_DONTNEED` and confirmed cold with `mincore` (0 resident pages). Kernel probes
  passed: 64 MiB file cache charged with 0 over-cap, and a 32 MiB OOM probe killed with 0 swap.
- **Accounting:** `memory.peak` includes charged file cache; `Peak<=cap` is a strict byte comparison
  against configured `memory.max`; `VmHWM` is process RSS high-water mark. Storage read bytes come from
  the explicit backing device `252:0` (no fallback source).

## Results

| Case | Exit | OOM | VmHWM MiB | memory.peak MiB | Peak<=4GiB | Over cap B | Swap B | Read MiB / GiB | Wall s | Prefill tok/s | TTFT ms | Decode tok/s | Generated |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| `rustllm run --no-repack` | 0 | false | 3953.9 | 3968.973 | true | 0 | 0 | 35283.32 / 34.456 | 76.836 | 2.8 | 7631.6 | 0.2 | 16 |
| `rustllm run --stream-weights` | 0 | false | 591.5 | 3968.977 | true | 0 | 0 | 63851.004 / 62.354 | 141.444 | 2.4 | 8887.4 | 0.1 | 16 |
| `rustllm run --stream-weights --max-ram 4096` | 0 | false | 597.6 | **3636.043** | true | 0 | 0 | **14827.301 / 14.480** | **32.718** | 2.3 | 8972.5 | **0.6** | 16 |
| `rustllm-bench --stream-weights` (`-n 17`, 16 measured) | 0 | false | 595.77 (peak RSS) | 3968.961 | true | 0 | 0 | 67751.617 / 66.164 | 150.215 | 2.334 | 8996.6 | 0.113 | 17 |
| `rustllm logits --no-repack` | 0 | false | — | 3968.719 | true | 0 | 0 | 4174.781 / 4.077 | 9.075 | — | — | — | — |
| `rustllm logits --stream-weights` | 0 | false | — | 3968.848 | true | 0 | 0 | 4174.781 / 4.077 | 9.053 | — | — | — | — |
| `llama-bench -ngl 0` | **timed out** | false | — | 4061.516 | true | 0 | 0 | 101343.895 / 98.969 | 1800.163 | — | — | — | — |

All cases: `memory.swap.current=0`, `memory.swap.peak=0`, `memory.swap.events={high:0,max:0,fail:0}`,
`memory.events.max=0`, `oom=0`, `oom_kill=0`, and cold-file resident pages `0`.

### Three-way CLI exact parity

- **Greedy text:** all three CLI runs (`--no-repack`, `--stream-weights`, `--stream-weights --max-ram 4096`)
  produced byte-identical 17-byte output `" 11, 13, 17, 19,\n"` (SHA-256
  `731cf2cb56ceed23c62a24b042e6459fac4f249fe94dea751bde26498cfd0b8a`), exact match `true` for both
  baseline-vs-stream and baseline-vs-budget.
- **Logits (baseline vs stream):** all `152,064` logits exactly equal (`cosine=1.0`, `max_abs=0.0`,
  top token `220` both, `passed=true`). Budget logits were not recorded; budget parity is proven by
  exact text only.
- **Generated counts:** baseline `16`, stream `16`, budget `16` (requested `16`, match `true`).

### Key observations

- **Budgeted streaming helps at 4 GiB:** `--max-ram 4096` lowers cgroup peak from ~3969 MiB to
  3636.043 MiB (no `memory.high` reclaim events, vs 37k–58k for the other CLI runs), cuts storage reads
  from 62.354 GiB (stream) / 34.456 GiB (baseline) to 14.48 GiB, and finishes in 32.718 s with
  0.6 tok/s decode vs 76.836 s (0.2 tok/s) baseline and 141.444 s (0.1 tok/s) unbudgeted stream.
  Process `VmHWM` remains ~598 MiB. Reported stream-weights planning values: `stream_file_bytes=4,677,120,000`,
  `stream_working_bytes=902,756,352`, `planned_cpu_bytes=1,041,745,664`, `usable_cpu_bytes=12,740,288,512`.
- **Unbudgeted streaming still trades IO/speed for lower process RSS:** VmHWM drops 3953.9 → 591.5 MiB,
  but cgroup peak is essentially unchanged (3968.977 vs 3968.973 MiB) and reads/speed worsen.
- **No llama.cpp speed comparison:** `llama-bench` hit the harness 1800 s timeout, was killed with
  signal 9 (`timed_out=true`, `exit_code=-9`), and produced no JSON/throughput. It was **not** OOM-killed
  (OOM false, `oom_kill=0`, swap 0), and its strict peak 4061.516 MiB stayed <= 4 GiB with 0 over-cap.
  It read 98.969 GiB while reclaiming under `memory.high`.

## Limitations

- Single cold-cache run per case on one shared hosted Intel Xeon 6975P-C host (different host/kernel from
  the earlier EPYC run `52711506717`); no repeated samples, confidence intervals, or paired statistics.
  Absolute speeds are host-specific and not extrapolated.
- `llama-bench` is unusable for speed comparison due to timeout; synthetic `llama-bench` workloads and
  separate prefill/decode phases would not match the CLI prompt/decode path in any case.
- Budget logits were not measured (text exactness only). Reads are cumulative block-device IO during each
  cold run, not unique model bytes; `memory.peak` includes reclaimed/charged file cache.
- `--max-ram` is advisory in the engine and relies on the external cgroup for the hard cap; prefill speed
  is essentially unchanged (~2.3–2.8 tok/s), with gains concentrated in decode IO.
