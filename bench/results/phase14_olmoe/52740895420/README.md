# Phase 14 cold 2 GiB cgroup v2 OLMoE gate — run `52740895420`

Hosted workflow dispatch of **Large model CPU comparison**
(`memory_benchmark=olmoe-2gib`), run
[52740895420](https://github.com/Sami001-OG/rustllm/actions/runs/52740895420),
run number `464`, branch `phase14-memory`, commit
`b5aa660e661a3b61868b0fd1b93508e4c15fb8eb`. Job
`cgroup v2 memory limit (olmoe-2gib)` **succeeded** (3m24s; run 3m33s);
comparison job skipped. Artifact `large-model-memory-464` was downloaded to
`$PREFIX/tmp/opencode/phase14-olmoe/52740895420`; only raw `summary.json`,
`hardware.txt`, model size/SHA-256 metadata, and this README are archived here.
No model weights, logit binaries, or host secrets are included.

## Conditions and enforcement

- **Model:** revision-pinned OLMoE-1B-7B-0924-Instruct Q4_K_M GGUF,
  `4,213,512,672` bytes, SHA-256
  `8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`
  (`model-size.txt`, `model-sha256.txt`).
- **Prompt:** `"The capital of France is"`, 24 bytes, SHA-256
  `bbaff4d2ecd5892d4a442b0f53131641bf6e6f284761dd20fc0664bc97145762`;
  tokenizer IDs `[510, 5347, 273, 6181, 310]` match expected IDs and were
  passed identically to logits and the matched llama.cpp helper.
- **Hardware:** AMD EPYC 9V74, 4 vCPU, 15 GiB RAM, Ubuntu 26.04.1 LTS, kernel
  `7.0.0-1024-azure` (`hardware.txt`); rustc/cargo 1.101.0; `rustllm`
  **957,640 B**; `rustllm-bench` reports **885,392 B**; llama.cpp pinned at
  `fd36a77cf9f29abaabf0ab43dbd0667110077e15` (`llama.cpp 1.2.0-dev`); matched
  helper `llama-run 1` built against that revision.
- **Workload:** 4 threads, F16 KV cache, context 256, 5-token prompt, up to 8
  greedy generated tokens, single run per case.
- **Limit and enforcement:** fresh cgroup v2 per run; kernel readback for every
  case confirmed `memory.max=2147483648` B (2 GiB), `memory.high=2013265920` B
  (1920 MiB), `memory.swap.max=0`, fresh cgroup, and cold file residency 0
  pages via targeted `fsync` + `POSIX_FADV_DONTNEED` + `mincore`. Kernel probes
  passed: 64 MiB file cache charged (`71,032,832` B peak, 0 over cap) and a
  32 MiB OOM probe killed with peak `33,554,432` B and 0 swap.
- **Peak accounting:** `memory.peak` includes charged file cache; `Peak<=cap` is
  a strict byte comparison against configured `memory.max`. `VmHWM` is process
  RSS high-water mark; the bench-only `peak_rss_mb` surrogate is labeled in the
  report. Storage reads use the explicit `single_device_fallback` device `259:0`
  (filesystem candidate `259:1` was absent from `io.stat`); reads are not summed
  across stacked devices.

## Results

| Case | Exit | OOM | VmHWM MiB | memory.peak MiB | Peak<=2GiB | Over B | Swap B | Read MiB / GiB | Wall s | Prefill tok/s | TTFT ms | Decode tok/s | Generated |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| `rustllm run --no-repack --moe-cache-mb 0` | 0 | false | 1871.2 | 1920.988 | true | 0 | 0 | 3194.711 / 3.120 | 7.911 | 1.0 | 4818.1 | 2.3 | 8 |
| `rustllm run --stream-weights --moe-cache-mb 0` | 0 | false | 142.9 | 1920.953 | true | 0 | 0 | 3135.996 / 3.062 | 7.735 | 1.1 | 4724.0 | 2.4 | 8 |
| `rustllm-bench --stream-weights` | 0 | false | 142.62† | 1920.938 | true | 0 | 0 | 3355.832 / 3.277 | 8.296 | 1.065 | 4695.417 | 2.250 | 9 (8 measured) |
| `rustllm logits --no-repack --moe-cache-mb 0` | 0 | false | — | 1920.727 | true | 0 | 0 | 2005.340 / 1.958 | 4.905 | — | — | — | — |
| `rustllm logits --stream-weights --moe-cache-mb 0` | 0 | false | — | 1920.836 | true | 0 | 0 | 1963.188 / 1.917 | 4.746 | — | — | — | — |
| `llama-run-cpu` (matched helper) | 0 | false | — | 1920.949 | true | 0 | 0 | 7146.832 / 6.979 | 18.077 | 1.327 | 3767.25 | 1.728 | 8 |

† Bench-only `peak_rss_mb` surrogate (process RSS high-water mark); cgroup
`memory.peak` is separately reported.

All cases: `swap_current=0`, `swap_peak=0`, `swap_events={high:0,max:0,fail:0}`,
`memory.events.max=0`, `oom=false`, `oom_kill=0`, peak over configured cap 0 B,
cold-file resident pages 0. `memory.events.high` reclaim counts:
baseline run 2322, stream run 2284, bench 2710, baseline logits 188, stream
logits 113, llama-run 10285. Bench JSON: `decode_ms_per_tok=444.539`,
`peak_rss_mb=142.62`.

### Parity and zero MoE cache

- **Greedy text (rustllm baseline vs stream):** byte-identical 32-byte output
  `" Paris.\n\nThe currency of France\n"`, SHA-256
  `049a4b1ef0ce403a7528738cc5fdd06d647ae5d7357127e8c9ba8bd57a59aed9`;
  generated counts `8/8`, requested `8`, match true.
- **Logits (baseline vs stream):** all `50,304` values exactly equal
  (`cosine=1.0`, `max_abs=0.0`, top token `7785` both, `passed=true`).
- **Matched llama-run-cpu helper:** status **passed**, validation passed.
  Helper emitted 31 bytes `" Paris.\n\nThe currency of France"` (hex
  `2050617269732e0a0a5468652063757272656e6379206f66204672616e6365`,
  SHA-256 `77cdd0abb035830cf198e5a7abb84236f337056090b97c83696b7be8af08d18f`),
  exactly matching rustllm stdout after stripping its single trailing newline
  (`exact_match=true`, trailing newline stripped true). Generated token IDs
  `[7785, 15, 187, 187, 510, 14731, 273, 6181]`, 8/8 tokens,
  `decode_calls=7`, `decode_tokens_measured=7`, `stopped_on_eog=false`,
  `eog_token=null`, `stop_reason=max_tokens`.
- **Helper metadata:** `schema=1`, `engine=llama.cpp`, version `1.2.0-dev`,
  commit `fd36a77cf9f29abaabf0ab43dbd0667110077e15`, model desc
  `olmoe A1.7B Q4_K - Medium`, model file bytes `4,213,512,672`, model tensor
  bytes `4,211,730,432`, model params `6,919,161,856`, prompt IDs match,
  `n_gen_requested=8`, `threads=4`, `ctx=256`, batch/ubatch `256`,
  `kv_cache=f16`, `gpu_layers=0`, `devices=cpu`, `load_mode=mmap`,
  `lazy_mode=off`, `use_extra_bufts=false`, `warmup=false`, `greedy=true`,
  `eog_source=llama_vocab_is_eog`. Helper timings: load `10163.615` ms,
  context init `18.038` ms, prefill `3766.81` ms, first sample `0.44` ms,
  TTFT `3767.25` ms, decode `4050.996` ms (`578.714` ms/token), total
  `18001.095` ms.
- **Zero MoE heap cache:** baseline run and stream run both report
  `capacity 0 experts (0.0 MiB)`, `hits=0`, `misses=1340`, `evictions=0`,
  `prefetches=1340`. Bench JSON reports `moe_cache_capacity=0`,
  `moe_cache_bytes=0`, `hits=0`, `misses=1468`. Both logits commands were
  invoked with `--moe-cache-mb 0` (logits does not emit a cache stats line).

## Notes and limitations

- Single cold-cache run per case on one shared hosted AMD EPYC 9V74 host; no
  repeated samples, confidence intervals, or paired statistics.
- `llama-run-cpu` passed without timeout or OOM; its wall time includes
  `load_ms=10163.615` ms under the 2 GiB cap and it read 6.979 GiB. The helper
  JSON does not report process VmHWM; only cgroup `memory.peak` is available.
- `llama-bench` was not supplied and is explicitly skipped in this workflow;
  no llama-bench throughput is claimed. The matched helper uses the same prompt
  token IDs and greedy decode budget as rustllm, not the synthetic llama-bench
  workload.
- Storage reads are cumulative block-device reads during each cold run using
  the labeled single-device fallback, not unique model bytes; `memory.peak`
  includes reclaimable charged file cache.
