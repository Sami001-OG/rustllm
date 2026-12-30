# Phase 14 cold 4 GiB cgroup v2 memory benchmark — run `52741967112`

Hosted **Large model CPU comparison** dispatch (`memory_benchmark=qwen2.5-7b-4gib`), run
[52741967112](https://github.com/Sami001-OG/rustllm/actions/runs/52741967112), branch `phase14-memory`,
commit `b5aa660e661a3b61868b0fd1b93508e4c15fb8eb`. Job `cgroup v2 memory limit (qwen2.5-7b-4gib)`
**succeeded** (`completed success`); comparison job skipped. Artifact `large-model-memory-465`
downloaded to `$PREFIX/tmp/opencode/phase14-7b/52741967112`; only raw `summary.json` and
`hardware.txt` are archived here. Gate: **passed** (`status=passed`, `exit_code=0`, `errors=[]`,
`all_required_peaks_at_or_below_limit=true`, 38/38 script tests OK).

## Conditions

- **Model:** revision-pinned Qwen2.5-7B-Instruct Q4_K_M GGUF, `4,683,074,240` B, SHA-256
  `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`. Prompt
  `"The first 100 prime numbers are 2, 3, 5, 7,"` (21 tokens, SHA-256
  `2c238599676da0826e3d4041694d5b1f24a0c86ff2451c3e20399d8c3dadfed9`); 16 greedy decode tokens,
  4 threads, F16 KV, context 2048.
- **Hardware:** AMD EPYC 7763, 4 vCPU, 15 GiB RAM, Ubuntu 26.04.1 LTS, kernel `7.0.0-1024-azure`
  (`hardware.txt`); rustc/cargo 1.101.0. CPU flags include SSE2/SSSE3/SSE4.1/SSE4.2, AVX, F16C, FMA,
  AVX2, BMI1/BMI2, AES, SHA-NI, VAES, VPCLMULQDQ; **no AVX-512** and no AMX. `rustllm-bench` reports
  `simd=Scalar`, `backend=Auto` on this host.
- **Artifacts/toolchain:** `rustllm` binary **957,640 B**; `rustllm-bench` reports **885,392 B**.
  llama.cpp pinned/fetched at `fd36a77cf9f29abaabf0ab43dbd0667110077e15` (`ggml-org/llama.cpp`);
  helper built against that tree: `llama-run 1; llama.cpp 1.2.0-dev; commit fd36a77...`.
- **Limit/enforcement:** fresh cgroup v2 per case with `memory.max=4,294,967,296` B (4 GiB),
  `memory.high=4,160,749,568` B (3968 MiB), `memory.swap.max=0`; verified by readback. Model file
  evicted with `fadvise(DONTNEED)` + `mincore` before every run (0/1,143,329 resident pages, all cases).
  Kernel probes passed: 64 MiB file-cache charged (peak 70,770,688 B, 0 over cap) and 32 MiB OOM
  probe killed (`-9`, `oom_kill=1`, peak 33,554,432 B, 0 over cap, swap 0).
- **Accounting:** `memory.peak` includes charged file cache; `Peak<=cap` is strict byte comparison to
  `memory.max`. `VmHWM` is process RSS peak. Reads are labeled fallback device `8:0`
  (`single_device_fallback`, manifest backing candidate `8:1`) — warning on every case, not a gate failure.

## Results

| Case | Exit | OOM | VmHWM MiB | memory.peak MiB | Peak<=4GiB | Over cap B | Swap B | Read MiB / GiB | Wall s | Prefill tok/s | TTFT ms | Decode tok/s | Generated |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| `rustllm run --no-repack` | 0 | false | 3954.0 | 3968.98 | true | 0 | 0 | 34299.238 / 33.495 | 87.025 | 2.0 | 10322.0 | 0.2 | 16 |
| `rustllm run --stream-weights` | 0 | false | 590.2 | 3968.977 | true | 0 | 0 | 63677.23 / 62.185 | 161.487 | 2.0 | 10298.1 | 0.1 | 16 |
| `rustllm run --stream-weights --max-ram 4096` | 0 | false | 596.3 | **3635.199** | true | 0 | 0 | **14819.977 / 14.473** | **41.164** | 2.0 | 10310.7 | **0.5** | 16 |
| `rustllm-bench --stream-weights` (`-n 17`, 16 measured) | 0 | false | 595.23 (surrogate) | 3968.977 | true | 0 | 0 | 67664.23 / 66.078 | 171.643 | 2.035 | 10319.332 | 0.099 | 17 |
| `rustllm logits --no-repack` | 0 | false | — | 3968.824 | true | 0 | 0 | 4174.781 / 4.077 | 10.464 | — | — | — | — |
| `rustllm logits --stream-weights` | 0 | false | — | 3968.695 | true | 0 | 0 | 4174.781 / 4.077 | 10.402 | — | — | — | — |
| `llama-run` (matched prompt IDs) | 0 | false | — | 3968.98 | true | 0 | 0 | 18484.707 / 18.051 | 47.774 | 5.496 | 3822.406 | 0.46 | 16 |

All cases: `memory.swap.current=0`, `memory.swap.peak=0`, `memory.swap.events={high:0,max:0,fail:0}`,
`memory.events.max=0`, `oom=0`, `oom_kill=0`. Budget case had `memory.events.high=0`; other rustllm
cases 213–61297 and llama-run 4739. No timeouts, nonzero exits, launch errors, or leftover processes.

## Parity

- **Baseline / stream / budget text:** byte-identical 17 B `" 11, 13, 17, 19,\n"` (SHA-256
  `731cf2cb56ceed23c62a24b042e6459fac4f249fe94dea751bde26498cfd0b8a`); baseline-vs-stream and
  baseline-vs-budget `exact_match=true`.
- **Logits (baseline vs stream):** all 152,064 logits exactly equal (`cosine=1.0`, `max_abs=0.0`,
  top token 220 both, `passed=true`). Budget logits not recorded; budget parity is exact text only.
- **llama-run vs rustllm:** `validation_passed=true`; generated 16 bytes `" 11, 13, 17, 19,"`
  (SHA-256 `7408d0e6485b80be8aff908ae2927ec6203fc5aed52613e8335c2e7b279f2baa`) exactly match rustllm
  stdout after stripping the single trailing CLI newline (raw 17 B); 16/16 generated,
  `decode_calls=15`, `stopped_on_eog=false`, `stop_reason=max_tokens`.
- **Helper metadata validated:** `qwen2 7B Q4_K - Medium`; exact 21 prompt token IDs
  `785,1156,220,16,15,15,10250,5109,525,220,17,11,220,18,11,220,20,11,220,22,11`; 4 threads,
  ctx 2048, batch 2048, ubatch 512, F16 KV, CPU, mmap, greedy, no warmup, `eog_source=llama_vocab_is_eog`;
  load 11,177.065 ms, context init 59.607 ms, prefill 3,820.908 ms, first sample 1.499 ms,
  decode 32,597.13 ms (`2173.142` ms/tok), total 47,657.473 ms.

## Failures / warnings and notes

- **Failures:** none. All seven cases exit 0, none OOM-killed or timed out; only warnings are the
  seven `storage read_bytes uses labeled fallback single_device_fallback` entries. Build log warning
  only: `ccache not found` (cmake). `llama-bench` skipped because the workflow now supplies `llama-run`.
- At 4 GiB, `--max-ram 4096` lowers cgroup peak from ~3969 to 3635 MiB, cuts reads to 14.473 GiB and
  wall to 41.164 s (0.5 tok/s decode) vs baseline 87.025 s (0.2) and unbudgeted stream 161.487 s
  (0.1). Unbudgeted streaming lowers VmHWM (590/596 vs 3954 MiB) but not cgroup peak or reads.
- `llama-run` has ~2.7× faster prefill/TTFT than rustllm CLI on this host (5.496 vs ~2.0 tok/s;
  3822 vs ~10310 ms) and decode 0.46 tok/s vs 0.5 budgeted / 0.1–0.2 rustllm, with exact byte parity.

## Limitations

Single cold-cache run per case on one shared hosted AMD EPYC 7763 host (no repeats/CIs); different
host/kernel from run `52720748676` (Intel Xeon 6975P-C). Reads are cumulative block-device IO using
the labeled fallback device, not unique model bytes; `memory.peak` includes reclaimed/charged file
cache. `--max-ram` is advisory and the cgroup supplies the hard cap.
