# Phase 14 cold 4 GiB cgroup memory benchmark — Qwen2.5-7B

Hosted `ubuntu-latest` workflow dispatch of [Large model CPU comparison](https://github.com/Sami001-OG/rustllm/actions/runs/52711506717)
(run `52711506717`, `memory_benchmark=qwen2.5-7b-4gib`) at revision
`1ba3ce4f3e0270a734fe052ff366f8f127b0612a` (branch `phase14-memory`), workflow
`.github/workflows/large-model.yml` and harness `bench/memory_limit.py`.
Run concluded **passed** (all steps succeeded; standard comparison job skipped).

## Method and enforcement

- Model: revision-pinned Qwen2.5-7B-Instruct Q4_K_M GGUF, `4,683,074,240` bytes,
  SHA-256 `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`
  (`model-sha256.txt`). Prompt: `"The first 100 prime numbers are 2, 3, 5, 7,"`
  (21 tokens, SHA-256 `2c238599676da0826e3d4041694d5b1f24a0c86ff2451c3e20399d8c3dadfed9`).
- Hardware: AMD EPYC 9V45, 4 vCPU, 15 GiB runner RAM, Ubuntu 26.04.1 LTS,
  kernel `7.0.0-1024-azure` (`hardware.txt`). CPU binary size `958,680` bytes
  (`cpu-binary-bytes.txt`); pinned llama.cpp commit
  `fd36a77cf9f29abaabf0ab43dbd0667110077e15`.
- Workload: 4 threads, F16 KV, context 2048, 21-token prompt, 16 generated
  tokens (greedy). `rustllm run` used the real prompt; `rustllm-bench` ran
  directly with `-n 17` to measure exactly 16 decode passes.
- Every engine invocation got a fresh cgroup v2 under `/sys/fs/cgroup` with
  `memory.max=4,294,967,296` bytes (4 GiB), `memory.high=3,968 MiB` and
  `memory.swap.max=0`, verified by kernel readback. Parent
  `cgroup.subtree_control` was read-only (never written); missing controllers
  would fail unsupported. Before **each** run the model file was evicted with
  targeted `fsync` + `POSIX_FADV_DONTNEED` and verified cold with `mincore`
  (0 resident pages); no global cache drops were used.
- Kernel probes before model runs passed (`kernel-probe.json`): a 64 MiB file
  read charged `67,108,864` bytes of file cache (peak `70,770,688` bytes); an
  over-limit anonymous allocation under a 32 MiB cap was OOM-killed (exit
  `-9`, `oom_kill=1`, peak `33,554,432` bytes, over-cap `0`, swap `0`) with a
  40 MiB bounded touch guard.
- Peak accounting: `memory.peak` is the kernel cgroup peak including charged
  file cache; `VmHWM` is the engine process RSS high-water mark. `Peak<=cap`
  is a strict byte comparison with configured `memory.max`; any overshoot
  would be reported in bytes rather than relabeled below the cap.

## Measured results

All cases exited `0`, had `oom_killed=false`, `swap_current_bytes=0`, strict
`memory.peak <= 4 GiB` (over-cap `0` bytes), and passed cold-file verification.

| Case | VmHWM (MiB) | memory.peak (MiB) | Peak<=4GiB | Storage read (MiB / GiB) | Duration (s) | Prefill tok/s | TTFT (ms) | Decode tok/s | Generated |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `rustllm run --no-repack` | 3954.1 | 3968.977 | True | 34811.031 MiB / 33.995 GiB | 88.277 | 2.0 | 10315.6 | 0.2 | 16 |
| `rustllm run --stream-weights` | 590.3 | 3968.980 | True | 63663.957 MiB / 62.172 GiB | 161.430 | 2.0 | 10298.9 | 0.1 | 16 |
| `rustllm-bench --stream-weights` | 594.48 | 3968.965 | True | 67540.160 MiB / 65.957 GiB | 171.282 | 2.035 | 10319.665 | 0.099 | 17 (`decode_tokens_measured=16`) |
| `rustllm logits --no-repack` | — | 3968.672 | True | 4174.781 MiB / 4.077 GiB | 10.449 | — | — | — | — |
| `rustllm logits --stream-weights` | — | 3968.629 | True | 4174.781 MiB / 4.077 GiB | 10.390 | — | — | — | — |
| `llama-bench -ngl 0` | — | 3969.230 | True | 22806.848 MiB / 22.272 GiB | 58.121 | 9.128242 (pp, 21) | — | 0.489607 (tg, 16) | 16 |

- **Parity:** greedy text exact match (`" 11, 13, 17, 19,\n"`, 17 bytes);
  all 152,064 logits exactly equal (`cosine=1.0`, `max_abs=0.0`, top token
  `220` both, `passed=true`); generated counts `16/16`.
- **--no-repack also fits:** the baseline completed without OOM or swap under
  the same hard 4 GiB cap, with strict `memory.peak` 3968.977 MiB <= 4096 MiB.
- **No observed total peak advantage:** both CLI runs reached essentially the
  same file-cache-inclusive cgroup peak (~3968.98 MiB, at the 3968 MiB
  `memory.high` reclaim level plus overhead; baseline 3968.977 vs stream
  3968.980 MiB, ~3 KiB higher for stream). Stream weights lowered process
  `VmHWM` (590.3 vs 3954.1 MiB) but did not lower total cgroup `memory.peak`.
  In this cold-cache single-run test stream weights read more storage
  (63663.957 MiB = 62.17 GiB vs 34811.031 MiB = 33.99 GiB) and decoded slower
  (0.1 vs 0.2 tok/s). These are single host-specific observations; no
  extrapolation to other hosts, models, context lengths, cache states or
  repeated statistically paired runs is claimed.
- **I/O accounting caveat:** `io.stat` reported only device `259:0` while the
  filesystem candidate was `259:1`; storage values therefore use the explicit
  `single_device_fallback` selection (not a sum across stacked devices).
- **llama-bench workload mismatch:** llama.cpp numbers are from `llama-bench`
  with `-ngl 0`, synthetic token workloads and separate prefill/decode tests
  (21-token prompt benchmark at `9.128242 tok/s`; 16-token generation at
  `0.489607 tok/s`), one repetition; they are not the same prompt/generation
  path as the rustllm CLI runs and are not a paired apples-to-apples speed
  comparison.

Raw evidence archived here: `summary.json`, `kernel-probe.json`,
`hardware.txt`, `model-sha256.txt`, `cpu-binary-bytes.txt`. No model weights,
logit binaries, or host secrets are included.
