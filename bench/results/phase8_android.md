# Phase 8: Android CPU comparison

## Optimized ARM build

Qwen2.5-0.5B-Instruct Q4_K_M on the MT6785V/CD phone, Termux llama-cpp
1.2.0, CPU only, F16 KV. Each row is eight pairs, alternating engine order.
Rates are medians in tokens/s; Δ is rustllm minus llama.cpp, calculated
before rounding. Wins count individual pairs, not ratios of medians.

| Prompt / threads / decode steps | Prefill rustllm | llama.cpp | Δ | Decode rustllm | llama.cpp | Δ | Decode wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Primes / 4 / 32](phase8_quant_4t_32.json) | 47.01 | 35.85 | +11.16 | 22.83 | 20.00 | +2.83 | 8/8 |
| [Primes / 4 / 64](phase8_quant_4t_64.json) | 44.22 | 33.62 | +10.60 | 20.94 | 17.30 | +3.63 | 8/8 |
| [Ocean / 4 / 64](phase8_quant_ocean.json) | 40.88 | 29.27 | +11.61 | 19.31 | 17.34 | +1.97 | 7/8 |
| [Primes / 2 / 32](phase8_quant_2t_32.json) | 34.74 | 27.88 | +6.87 | 18.15 | 18.04 | +0.11 | 6/8 |

Prefill won all 32 pairs. The four-thread decode lead was 11.4–21.0%;
the two-thread decode result is effectively a tie. Both engines inherited
the same allowed CPUs (`f0` = cores 4–7, `c0` = cores 6–7); internal
thread placement can differ. Frequencies and temperature were uncontrolled.
Earlier builds sometimes lost: before vectorized activation quantization,
the four-thread 64-step run scored 21.61 vs 23.08 tok/s over 12 pairs.
The temperature and speed of both engines varied, so these are comparisons
within each run, not a causal estimate of any one optimization.

`rustllm-bench` times engine forward passes, excluding sampling. It uses
real prompt tokens and greedy generation; `llama-bench` measures separate
synthetic prefill and decode sequences. Counts and starting KV depth match,
but token IDs and warmups differ. These results do not measure startup
or end-to-end chat latency.

```sh
cargo build --release --bin rustllm --bin rustllm-bench
model=models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
prompt='The first 100 prime numbers are 2, 3, 5, 7,'
taskset f0 python3 bench/paired_cpu.py -m "$model" --threads 4 --repeat 8 \
  --decode-tokens 64 --prompt "$prompt"
```

Use 32 steps for the short run, omit `--prompt` for the ocean prompt,
or use `taskset c0` with `--threads 2` and 32 steps for the two-core run.
The CPU masks are device-specific. Rebuild old `.rustllm-pack` sidecars
to use the new Q5_0 high-bit layout. Measurements used in-memory packing.

The 748,696-byte Termux CLI produced byte-identical text to the v0.2.0
Android CPU release for 65 greedy tokens on both prompts. A version-2
sidecar and a rejected version-1 header with in-memory repacking produced
the same output on the primes check.

## Original baseline

2026-12-27 · Android/Termux AArch64 · MT6785V/CD · rustllm `8f6c376`
(`cargo build --release -p rustllm-cli`) · Termux `llama-cpp` 1.2.0.

Model: `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (397,808,192 bytes),
SHA-256 `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`.

### Paired benchmark

| Median throughput | rustllm-bench | llama-bench | rustllm / llama.cpp |
|---|---:|---:|---:|
| Prefill (tok/s) | 32.67 | 28.84 | 113.3% |
| Decode (tok/s) | 13.81 | 15.49 | 89.1% |

[Raw samples and commands](phase8_android.json). Both engines used two threads
and F16 KV. Each of four pairs measured 21 prefill tokens and 32 decode
steps starting at depth 21. Engine order alternated. llama-bench uses
synthetic tokens in separate processes for each phase; rustllm-bench
uses the input prompt and greedy sampling. Both use their own warmup.
Rustllm decode ranged from 11.21 to 18.87 tok/s, so the gap to 90% is
smaller than the run-to-run variation. Repeat under controlled conditions
before attributing the gap to a kernel.

With `llama-bench` supporting `-d` and JSON samples on PATH:

```sh
cargo build --release --bin rustllm --bin rustllm-bench
python3 bench/paired_cpu.py -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  --prompt 'The first 100 prime numbers are 2, 3, 5, 7,' \
  --threads 2 --repeat 4 --decode-tokens 32
```

### Independent decode check

Four pairs of fresh processes, alternating which engine went first. Both used
two threads, CPU only, F16 KV, 21 tokens of starting context and 32 timed
decode steps. The first token comes from prefill, so rustllm generates 33.

| Engine (tok/s) | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Median |
|---|---:|---:|---:|---:|---:|
| rustllm | 18.6 | 12.9 | 12.7 | 12.7 | 12.80 |
| llama-bench | 17.8151 | 15.1027 | 14.2930 | 14.3812 | 14.74 |

The ratio of medians was **86.8%**. Both engines slowed after the first
pair. CPU frequency, scheduling and temperature were uncontrolled. This
sample falls below the proposed 90% target; it does not establish a regression.
`llama-bench` uses synthetic tokens and its own warmup. The rustllm CLI
also times greedy sampling and output, so this is not a kernel-only comparison.

From the repository root, run the following pair, reversing order on even pairs:

```sh
model=models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
target/release/rustllm run -m "$model" -p 'The first 100 prime numbers are 2, 3, 5, 7,' \
  --gpu-layers off -t 2 -n 33 --stats >/dev/null
llama-bench -m "$model" -p 0 -n 32 -d 21 -ngl 0 -t 2 -r 1 -o json
```
