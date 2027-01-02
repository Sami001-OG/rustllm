# rustllm

[![CI](https://github.com/Sami001-OG/rustllm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Sami001-OG/rustllm/actions/workflows/ci.yml)
[![Release](https://github.com/Sami001-OG/rustllm/actions/workflows/release.yml/badge.svg)](https://github.com/Sami001-OG/rustllm/actions/workflows/release.yml)
[![Open CUDA test in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sami001-OG/rustllm/blob/main/bench/colab_cuda.ipynb)

A universal pure-Rust LLM inference engine for **Linux, Windows, macOS (Apple
Silicon), and Android** on ARM64 and x86_64 CPUs — with optional CUDA, Metal,
and Vulkan GPU backends. It reads GGUF v3 files directly from `memmap2`, runs
hand-written NEON (`sdot` / `fmla`) and x86_64 AVX2/AVX-512 kernels with
portable scalar fallbacks, optionally repacks decode weights into cache-optimal
interleaved blocks at load time (4-row NEON blocks for Q4_K/Q6_K/Q5_0 on
AArch64; 8-row x86 blocks for Q4_K/Q6_K on AVX2/FMA and AVX-512 VNNI hosts).
x86_64 prefill uses eight-token AVX2 or sixteen-token AVX-512 tiled kernels
with vectorized elementwise/attention fallbacks; portable offline sidecars
remain supported. The engine keeps decode scratch in pre-allocated
buffers, supports Mixture-of-Experts models with a pre-allocated hot-expert
cache and background mmap expert prefetch, 1.58-bit ternary weights
(TQ1_0/TQ2_0), lossless speculative decoding (draft-model and zero-RAM n-gram),
and optional feature-gated **Vulkan / CUDA / Metal** GPU backends with hybrid
GPU/CPU layer offload. The default CPU-only binary is a single stripped
well-under-1-MB executable (currently **743,200 bytes** AArch64 Termux /
**752,184 bytes** Android NDK / **840,440 bytes** Linux x86_64 / **629,248
bytes** Windows x86_64 / **766,720 bytes** macOS arm64 / **586,088 bytes**
x86_64-musl cross; strictly <1,000,000 bytes and within <=920 KB AArch64 /
<=960 KB x86_64 targets); every
GPU backend and dependency is feature- and target-gated and absent from the
default `cargo tree`.

> **Status snapshot (honest):** on the development device (2× Cortex-A76 +
> 6× Cortex-A55, Termux/Android), the latest alternating-order benchmark run
> has `rustllm` ahead of llama.cpp 1.2.0 on TTFT (0.69× SmolLM2 / 0.57× Qwen),
> prefill (1.21× / 1.47×), Qwen2.5 decode (1.17×) and near-parity on SmolLM2
> decode (0.99×), with lower peak RSS (0.96× / 0.90× even with default weight
> repacking) and runtime footprint (0.06×). Throughput is sensitive to phone
> thermal throttling: earlier cool-device runs had llama.cpp ahead on decode,
> and paired A/B runs show load-time repacking adds ~5–9% decode speed on
> Qwen2.5 at ~235 MiB extra RSS (`--no-repack` restores zero-copy low RSS). See
> [Measured results](#measured-results),
> [`bench/results/benchmark_report.md`](bench/results/benchmark_report.md), and
> [`GAPS.md`](GAPS.md) for the full audit / remaining-work register.

## Pre-built binary quick install

Tagged releases (`v*`) attach pre-built, stripped binaries for every platform
plus `SHA256SUMS.txt` and a size table generated into the release body.
**`v0.2.0` is published** at <https://github.com/Sami001-OG/rustllm/releases/tag/v0.2.0>
with all 12 archives + `SHA256SUMS.txt` (all 12 checksums verified locally after
download) and a 12-row size/usage body.

**Linux / macOS / Termux (curl + tar):**

```bash
curl -L -O https://github.com/Sami001-OG/rustllm/releases/latest/download/rustllm-linux-x86_64-cpu.tar.gz
tar -xzf rustllm-linux-x86_64-cpu.tar.gz
./rustllm --help
# Swap the asset name for your OS/backend:
#   rustllm-linux-x86_64-{cuda,vulkan}.tar.gz
#   rustllm-linux-aarch64-cpu.tar.gz
#   rustllm-macos-aarch64-{cpu,metal}.tar.gz
#   rustllm-android-aarch64-{cpu,vulkan}.tar.gz
curl -L -O https://github.com/Sami001-OG/rustllm/releases/latest/download/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt --ignore-missing   # macOS: shasum -a 256 -c
```

**Windows (PowerShell):**

```powershell
Invoke-WebRequest -Uri 'https://github.com/Sami001-OG/rustllm/releases/latest/download/rustllm-windows-x86_64-cpu.zip' -OutFile rustllm.zip
Expand-Archive rustllm.zip -DestinationPath .
.\rustllm.exe --help
# GPU variants: rustllm-windows-x86_64-cuda.zip / rustllm-windows-x86_64-vulkan.zip
```

Default CPU archives contain a single stripped binary strictly smaller than
1,000,000 bytes. CUDA archives load the NVIDIA driver dynamically and need no
CUDA Toolkit; Vulkan archives dynamically load the Vulkan loader/ICD; Metal
archives use Apple Silicon unified memory. If a GPU/driver is unavailable the
feature-gated binary logs one clear fallback line and runs on `CpuBackend`
automatically; pass `--gpu-strict` to fail instead, or `--gpu-layers off` to
force pure CPU without probing any GPU.

## Universal Hardware Support Matrix

**Status legend:** **(a) locally verified on silicon** = executed on real local
hardware (the AArch64 Android/Termux phone, or native x86_64 Linux under QEMU
where noted); **(b) CI-verified** = executed on GitHub Actions hosted runners
(see the badges at the top and the CI run log in `GAPS.md`; hosted runners
expose real Windows/Linux/Android and an Apple Paravirtual Metal GPU);
**(c) pending real GPU silicon benchmark** = no NVIDIA dGPU, real mobile/desktop
Vulkan ICD, or bare-metal Apple GPU was available for throughput benchmarks, so
CUDA/real-Vulkan GPU runtime parity and all GPU performance numbers remain to be
measured on dedicated GPU hardware (macOS CI does execute the Metal parity
suite on an Apple Paravirtual device).

| OS / target | CPU / GPU backend | Release binary variant | Honest verification status |
|---|---|---|---|
| Linux x86_64 | CPU (AVX2 / AVX-512 raw + packed kernels, scalar fallback) | `rustllm-linux-x86_64-cpu.tar.gz` | **CI-verified** on `ubuntu-latest` (run `52106732485`; size **840,440 bytes** <1,000,000) and **release-verified** in `v0.2.0` (release run `52108015439`, extra `strip --strip-all` → **840,432 bytes**, checksum verified): clippy, all 100 workspace release tests (native x86_64 AVX2/AVX-512 kernels), zero-GPU tree check, headless Vulkan/CUDA builds + graceful fallback. Local `x86_64-unknown-linux-musl` cross build is **586,088 bytes**; full x86_64 release test suite also passes under `qemu-x86_64 -cpu max` (AVX2 path). |
| Linux x86_64 | Vulkan (AMD / Intel / NVIDIA) | `rustllm-linux-x86_64-vulkan.tar.gz` | Compile-checked locally; headless naga/SPIR-V + fallback tests run in CI. **Pending real Vulkan GPU silicon** parity (`gpu_parity --ignored`) and benchmark. |
| Linux x86_64 | CUDA (NVIDIA, dynamic driver, embedded PTX) | `rustllm-linux-x86_64-cuda.tar.gz` | Compile/clippy clean locally for `x86_64-unknown-linux-musl`; PTX structural + clang NVPTX recompile tests pass; clean no-driver error test. **Pending real NVIDIA GPU silicon** parity and benchmark. |
| Linux ARM64 (glibc) | CPU (NEON / dotprod / i8mm dispatch) | `rustllm-linux-aarch64-cpu.tar.gz` | Architecture/kernels locally verified on AArch64 Android/Termux silicon (current CPU binary **743,200 bytes**); **release-verified** in tag `v0.2.0` release run `52108015439`: glibc ARM64 cross-build stripped binary **791,384 bytes** (<1,000,000), checksum verified. |
| Android ARM64 (Termux/NDK) | CPU (NEON / dotprod / i8mm dispatch) | `rustllm-android-aarch64-cpu.tar.gz` | **CI-verified** on `ubuntu-latest` NDK cross-build (run `52106732485`) and **release-verified** in `v0.2.0` (release run `52108015439`, checksum verified, extracted archive `--help` smoke-tested on the Android AArch64 phone): **752,184 bytes** (<1,000,000, <=920 KB target), zero GPU deps in `cargo tree`, Vulkan variant builds cleanly. Local Termux AArch64 build is **743,200 bytes**; NEON/dotprod tests verified locally. |
| Android ARM64 | Vulkan (Mali / Adreno / other vendor ICD) | `rustllm-android-aarch64-vulkan.tar.gz` | Executed locally on this AArch64 phone via Mesa **lavapipe/llvmpipe software Vulkan** (not a mobile GPU): 14 SPIR-V entries, quantized GEMM/vector/FlashAttention parity, CLI greedy parity and synthetic hybrid `gpu_parity` pass. **Pending real mobile GPU silicon** parity/benchmark. |
| macOS ARM64 (Apple Silicon) | CPU (NEON / dotprod / i8mm dispatch) | `rustllm-macos-aarch64-cpu.tar.gz` | **CI-verified** on `macos-latest` (run `52106732485`) and **release-verified** in `v0.2.0` (release run `52108015439`, checksum verified): native ARM64 release workspace tests pass (all 100 tests), zero-GPU tree check, stripped default binary **766,720 bytes** (<1,000,000). |
| macOS ARM64 (Apple Silicon) | Metal (Apple GPU, `MTLStorageModeShared` unified memory) | `rustllm-macos-aarch64-metal.tar.gz` | **CI-verified on real Metal hardware** (GitHub `macos-latest` exposes `Apple Paravirtual device`, 4778 MiB, unified memory): `metal_device_parity_against_cpu_scalar_reference` passes all 6 GEMM formats + RMSNorm/SwiGLU/Softmax/residual/axpy/dot/RoPE/FlashAttention vs CPU references (run `52099567885`/`52104549530`), and the ignored synthetic-GGUF hybrid `gpu_parity` test executed on the Metal device in run `52104549530` with **cosine 1.0000000, max_abs 0.000008** (dense F32 + Q8_0 embedding + F16 KV + 1-of-2 layer split). Apple `xcrun -sdk macosx metal -std=macos-metal2.0/2.3 -Wall -Werror` compiled every shader (`attention/matmul/ops.metal` + `simdgroup.metal`) with **zero warnings** in CI run `52106732485` (after replacing naga's `array[1]` params typedef with fixed `params_t[16]` to satisfy `-Warray-bounds`). Bare-metal Apple GPU throughput benchmarks remain pending. |
| Windows x86_64 | CPU (AVX2 / AVX-512 raw + packed kernels, scalar fallback) | `rustllm-windows-x86_64-cpu.zip` | **CI-verified** on `windows-latest` (run `52106732485`) and **release-verified** in `v0.2.0` (release run `52108015439`, checksum verified): full workspace release tests, zero-GPU tree check, stripped `rustllm.exe` **629,248 bytes** (<1,000,000; MSVC `/OPT:REF,/OPT:ICF`, unwind tables retained because Windows requires them), headless Vulkan/CUDA feature builds + graceful no-GPU fallback. |
| Windows x86_64 | CUDA (NVIDIA, dynamic `nvcuda.dll`) | `rustllm-windows-x86_64-cuda.zip` | Cross-compile check clean locally (`x86_64-pc-windows-msvc`); headless PTX + graceful no-driver fallback tests run in Windows CI. **Pending real NVIDIA GPU silicon** parity/benchmark. |
| Windows x86_64 | Vulkan (AMD / Intel / NVIDIA) | `rustllm-windows-x86_64-vulkan.zip` | Cross-compile check clean locally (`x86_64-pc-windows-msvc`); headless naga/SPIR-V + graceful fallback tests run in Windows CI. **Pending real Vulkan GPU silicon** parity/benchmark. |
| Linux / Android / Windows / macOS | Any GPU backend without hardware (software Vulkan lavapipe on local phone) | `cargo build --release -p rustllm-cli --features vulkan` | Locally executed on real AArch64 CPU silicon with Mesa lavapipe: `gpu_parity` synthetic GGUF (dense F32 + Q8_0 embedding + F16 KV + hybrid 1-of-2 layer split) cosine **1.0000000**, max_abs **0.000002**; Qwen2.5-0.5B 8-token greedy output byte-identical CPU vs GPU for both F16 and Q8_0 KV; missing-driver fallback logs one line and exits 0, `--gpu-strict` exits 2, `--gpu-layers off` emits no GPU probe. |
| All targets (mobile bindings) | UniFFI Kotlin + Swift | `rustllm-mobile-bindings.zip` | Bindings generated/built on-device (Android AArch64) in earlier passes; archive job in release workflow (CI/release packaging pending first run). Native app integration remains a consumer step. |

### Latest results snapshot (Phases 4–7)

- **Speculative decoding (AArch64 phone, Qwen2.5-0.5B Q4_K_M):** zero-RAM
  n-gram repetition decode reached median **1.92×** wall-clock speedup (29.95
  vs 15.6 tok/s, 40/40 accepted, 6.00× target-step reduction, byte-identical
  greedy output, ~396 MiB VmHWM). Draft-model mode is mathematically lossless
  and gives 3.00×–6.00× target-step reduction but is wall-clock slower on this
  ARM64 phone (Qwen self-draft 4.5 vs 13.3 tok/s; SmolLM2-360M+135M draft
  5.3–5.6 vs 16.8–17.2 tok/s) because K-token verification still uses
  per-token compute on ARM64; x86_64 raw 4-token kernels were added but need a
  native rerun (`bench/results/speculative.*`). `zero_alloc`,
  `moe_zero_alloc`, and `speculative_zero_alloc` remain **0 heap allocations**.
- **x86_64 MoE (OLMoE-1B-7B Q4_K_M, 2 vCPU Xeon 2.0 GHz, 2 threads, `--no-repack`, repeat=3):**
  llama.cpp v1.2.0 ran 368.9/362.5 ms TTFT, 17.32/17.63 prefill tok/s,
  12.47/12.68 decode tok/s at 7091.6/7091.7 MiB peak RSS; rustllm ran
  3496.4 ms TTFT / 1.43 prefill / 1.99 decode tok/s / 2449.1 MiB with cache 0
  MiB, and 2385.4 ms TTFT / 2.10 prefill / 1.43 decode tok/s / 2512.2 MiB with
  the 64 MiB hot cache (cap 16, 220 hits / 5140 misses / 115 evictions).
  Honest caveat: rustllm uses ~2.8× less peak RSS but was ~6–9× slower on
  decode in that pre-Phase-4-kernel benchmark; the newer raw AVX2/AVX-512F+BW
  MoE kernels await a native x86_64 benchmark rerun (`bench/results/olmoe_*`).
- **Binary sizes (Phase 11 / `v0.2.0` release):** local AArch64 Android/Termux
  **754,216 bytes**; hosted Linux x86_64 default stripped CPU **910,848 bytes**
  (Phase 11 runs, below both 1,000,000 and 960 KB targets); CI/release NDK Android arm64
  **752,184 bytes**; CI native Linux x86_64 glibc **840,440 bytes** (release
  after extra strip **840,432 bytes**); release Linux arm64 glibc **791,384
  bytes**; CI/release native Windows x86_64 **629,248 bytes**; CI/release
  native macOS arm64 **766,720 bytes**; local
  `x86_64-unknown-linux-musl` cross build **586,088 bytes** — all CPU binaries
  strictly <1,000,000 and within <=920 KB AArch64 / <=960 KB x86_64 targets.
  GPU feature variants in the `v0.2.0` release: Linux x86_64 CUDA 1,107,608 B
  / Vulkan 2,149,048 B, Windows CUDA 888,832 B / Vulkan 1,840,128 B, macOS
  Metal 882,784 B, Android Vulkan 1,891,960 B (exact values in the release
  body table). Default `cargo tree -p rustllm-cli` contains zero GPU crates.
- **GPU status:** Vulkan is runtime-verified via Mesa lavapipe (software
  Vulkan) on the phone; CUDA and Metal are compile/PTX/MSL-validated with
  hardware-gated `gpu_parity` tests and graceful fallback. Real NVIDIA, Apple,
  and mobile/desktop Vulkan GPU benchmarks remain pending (see `GAPS.md`).

## Workspace

```
crates/
  kernels/    ARM64 NEON + scalar (+ x86_64 AVX2/AVX-512 VNNI packed Q4_K/Q6_K,
              tiled prefill and elementwise kernels), GGML/TQ1_0/TQ2_0/Q2_K/
              Q3_K/IQ4_XS block layouts, cache-optimal packed weight layouts,
              multiplication-free ternary GEMV/GEMM,
              spin-then-park thread pool
  core/       GGUF v3 zero-copy loader, tensor views, model config, load-time
              weight repacking, FP16/outlier-robust Q8_0 KV cache, scratch arena,
              static-dispatch Backend trait + CpuBackend, live memory-budget
              planner, dense + MoE transformer engine, hot-expert LRU cache,
              mmap prefetch, sampler
  tokenizer/  byte-level BPE tokenizer (GPT-2 / Qwen2 / Llama-3 / SmolLM)
              loaded directly from GGUF metadata, HF-compatible pre-tokenizers
  cli/        `rustllm` streaming CLI (run/inspect/tokenize/logits), optional
              UniFFI mobile bindings (feature `uniffi`)
  gpu-vulkan/ Vulkan 1.2+ compute backend (`--features vulkan`): ash dynamic
              loader + naga WGSL->SPIR-V, custom quant GEMV/GEMM, FlashAttention
  gpu-cuda/   CUDA backend (`--features cuda`): cudarc dynamic driver loading +
              embedded custom PTX kernels (DP4A Q8_0 warp GEMV, etc.)
  gpu-metal/  Apple Metal backend (`--features metal`): objc2-metal unified
              memory buffers + custom MSL compute shaders + simdgroup kernel
  bench/      `rustllm-bench` profiler (TTFT, prefill, decode, RSS, page faults)
bench/        multi-engine benchmark + logit-parity Python drivers & reports
bindings/     generated Kotlin + Swift UniFFI bindings
scripts/      Android NDK, iOS, llama.cpp reference, UniFFI binding scripts
tools/        C++ llama.cpp logit dumpers and matched llama-run memory-trial helper
GAPS.md       audit register: every gap found, fixes, evidence, and open items
models/       local GGUF model(s) (not committed; Qwen2.5-0.5B Q4_K_M ≈ 380 MiB kept locally)
```

## Quick start

```bash
# Build (Termux: pkg install rust clang; Debian/Ubuntu: rustup + clang)
cargo build --release

# Streaming generation (greedy; default threads = performance-core count)
./target/release/rustllm run -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
    -p "The capital of France is" -n 32 --stats

# Chat mode (ChatML for Qwen2.5 / SmolLM2, Llama-3 headers when present)
./target/release/rustllm run -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
    --chat -p "What is the capital of France? Answer in one word." -n 24 --temp 0

# Sampling: --temp 0.7 --top-k 40 --top-p 0.95 --min-p 0.05 --seed 42
# Penalties: --repeat-penalty 1.1 --repeat-last-n 64 --presence-penalty 0.1 --frequency-penalty 0.05
# Low-RSS / strict zero-copy: add --no-repack (disables load-time Q4_K/Q6_K/Q5_0 packing)
# Linux/Android CPU: estimate and stream a model with a 4096 MiB planning budget
./target/release/rustllm plan -m MODEL.gguf --stream-weights --max-ram 4096
./target/release/rustllm run -m MODEL.gguf --stream-weights --max-ram 4096 -c 2048 -p "Hello" -n 16 --stats
# Offline packed sidecar (built once, auto-mmapped at load → low RSS + fast decode):
./target/release/rustllm pack -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
# Low-memory KV cache: --kv-cache q8_0 (per-channel K groups + per-token V, >0.999 canonical cosine)
# Lossless speculative decoding (greedy --temp 0 stays 100% token-identical):
#   Mode B zero-RAM n-gram self-speculation (great for repeated/copied spans):
./target/release/rustllm run -m MODEL -p "..." --temp 0 --stats   # adaptive n-gram self-speculation is on by default
./target/release/rustllm run -m MODEL -p "..." --temp 0 --speculate-ngram --ngram-size 3 --ngram-max-draft 5 --stats
./target/release/rustllm run -m MODEL -p "..." --temp 0 --no-speculate-ngram --stats   # baseline, no speculation
#   Mode A draft model (same tokenizer/vocab; --draft-k auto adapts 1..8 from acceptance EMA):
./target/release/rustllm run -m MODEL --draft-model DRAFT.gguf --draft-k auto --stats
#   Plan target + draft RAM (weights, KV, scratch, runtime overhead) before running:
./target/release/rustllm plan -m MODEL --draft-model DRAFT.gguf
# GPU backends are strictly feature-gated; the default CPU build stays <1 MB:
#   cargo build --release -p rustllm-cli --features vulkan   (Linux/Android/Windows)
#   cargo build --release -p rustllm-cli --features cuda     (Linux/Windows x86_64/ARM64)
#   cargo build --release -p rustllm-cli --features metal    (macOS/iOS Apple Silicon)
# With a GPU feature compiled in, --gpu-layers auto (default) pins 0..N leading
# layers + F16-precision KV mirror on the GPU and runs remaining layers on CPU
# SIMD. Missing GPU/driver logs one clear reason and falls back to CPU
# automatically; --gpu-strict errors instead; --gpu-layers off skips probing.
./target/release/rustllm plan -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --gpu-layers auto
./target/release/rustllm run -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --gpu-layers 1 -p "..." -n 32 --stats
./target/release/rustllm run -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --gpu-layers 1 --gpu-strict -p "..." -n 32  # require GPU
./target/release/rustllm run -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --gpu-layers off -p "..."  # force pure CPU
# Memory layout before running (live RAM, safety headroom, repack/KV/context/GPU/MoE plan):
./target/release/rustllm plan -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
./target/release/rustllm plan -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --max-ram 600 --max-vram 2048 --gpu-layers auto
# Budget-aware run (auto-selects repack/KV dtype/context when memory flags are given):
./target/release/rustllm run -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --max-ram 600 -p "..." -n 32
# MoE models: hot-expert cache budget (default 64 MiB; 0 = pure mmap streaming):
./target/release/rustllm run -m models/moe-model.gguf --moe-cache-mb 64 -p "..." --stats
# Real OLMoE validation/benchmark (requires transient 4.21 GB model in models/):
#   curl -L -o models/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
#     https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/main/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
#   python3 bench/verify_olmoe.py ; python3 bench/bench_olmoe.py
# On x86_64 hardware run the MoE suite natively:
#   cargo test -p rustllm-core --release --test moe
# Stop handling: --stop "User:" --stop-token 151645 --kv-cache q8_0 -c 2048

# Tools
./target/release/rustllm inspect  -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --tensors
./target/release/rustllm tokenize -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
    -p "Hello, world!" --ids-only
./target/release/rustllm logits   -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
    -p "The capital of France is" -o logits.bin

# Profiler
./target/release/rustllm-bench -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
    -p "Write a short paragraph about the ocean." -n 32 --repeat 3
./target/release/rustllm-bench ... --json
```

Release profile: `opt-level = "s"`, `lto = "fat"`, `codegen-units = 1`,
`strip = true`, `panic = "abort"` (workspace `Cargo.toml`). `opt-level = "s"`
was needed to keep the native Linux x86_64 glibc build below 1,000,000 bytes
(prebuilt std sections added ~200 KB versus the build-std musl cross build);
paired AArch64 Qwen2.5 decode timing measured the same 17.5 tok/s as
`opt-level = 3`. `.cargo/config.toml` also disables unwind tables on
Linux/Android/macOS, drops the build ID on Linux/Android, and enables MSVC
`/OPT:REF` + `/OPT:ICF` on Windows (Windows targets require unwind tables, so
that flag is intentionally not disabled there). This keeps the default
stripped CPU binary strictly <1,000,000 bytes on every platform.

## Implementation summary by phase

### Upgrade Phase 1 — Static `Backend` trait + live memory-budget planner
- **Static-dispatch `Backend` trait** (`core::backend`): `matmul_quant`,
  `rmsnorm`, `rope`, `attention_gqa`, `swiglu`, `softmax`, `add_residual`,
  `copy_kv`. `Engine<'m, B: Backend = CpuBackend>` monomorphizes the CPU path
  (`Engine::new` unchanged, zero vtable/boxing); GPU backends can plug in via
  `Engine::new_with_backend` in Phase 5.
- **Live Memory-Budget Planner** (`core::budget`, `rustllm plan`): queries live
  available RAM (`/proc/meminfo` on Linux/Android, `GlobalMemoryStatusEx` on
  Windows, `sysctl`/`vm_stat` on macOS), reserves configurable OS headroom
  (default max(15%, 512 MiB)), and computes exact memory for: weight layout
  (`sidecar` valid `.rustllm-pack` > `in-memory repack` > `zero-copy mmap`),
  KV dtype (`F16` preferred, outlier-robust `Q8_0` fallback) and maximum safe
  context length, pinned GPU layer prefix from VRAM budget (planning
  projection until Phase 5 GPU backends), and MoE hot-expert cache capacity
  (metadata-driven, consumed by the Phase 3 MoE engine).
- CLI flags: `--max-ram <MB>`, `--max-vram <MB>`, `--gpu-layers auto|off|N`
  (plan; `run` auto-applies the planned KV dtype/context/repack when any
  memory flag is set and rejects over-budget requests before loading).

### Upgrade Phase 2 — Native 1.58-bit ternary (`TQ1_0`/`TQ2_0`) + full low-bit support
- Added GGML-exact block layouts, `TensorType` IDs (TQ1_0=34, TQ2_0=35),
  GGUF v3 typed views (`as_tq1_0`, `as_tq2_0`, `as_q2_k`, `as_q3_k`,
  `as_iq4_xs`) and exact reference dequantization for **TQ1_0** (5 trits/byte,
  54 B/256 weights, ~1.69 bpw), **TQ2_0** (4 trits/byte, 66 B/256, ~2.06 bpw),
  **Q2_K**, **Q3_K** and **IQ4_XS** (non-linear 16-entry table).
- **Multiplication-free ternary kernels**: TQ1_0/TQ2_0 decode trits via byte
  shifts/masks/arithmetic tables (zero floating-point weight multiplies in the
  inner loop) and compute integer dot products against Q8_0 activation blocks,
  applying only per-block scales in f32.
  - AArch64 NEON dotprod GEMV + up to 4-token weight-stationary GEMM tile.
  - x86_64 AVX2 GEMV/GEMM (masked add/sub + `vpmaddubsw`/`vpmaddwd`) and
    AVX-512 VNNI TQ2_0 GEMV (`vpdpbusd`, both 128-value groups per lane);
    TQ1_0 AVX-512 dispatch currently uses the AVX2 inner kernel (documented).
  - Portable scalar fallback; all backends tested on-device for TQ1_0/TQ2_0
    matvec and batch GEMM (scalar-vs-SIMD max_abs_err < 1e-4).
- NEON-vectorized dequantization for all five new formats with scalar reference
  parity max_abs_err < 1e-4; synthetic GGUF fixtures validate parser + views.
- **Offline `rustllm pack` sidecar extended** to TQ1_0, TQ2_0, Q4_K, Q6_K and
  Q5_0 on both AArch64 and x86_64 (4-row interleaved packed layouts). Packed
  kernels: all five on AArch64 NEON; x86_64 has AVX2/AVX-512 packed kernels for
  Q4_K and TQ1_0/TQ2_0 (Q6_K/Q5_0 x86 packed paths use the scalar fallback,
  matching existing raw x86 scalar kernels — see `GAPS.md`).
- Synthetic tiny ternary-model forward tests: TQ1_0 and TQ2_0 GGUF models run
  Auto vs Scalar vs F32-dequant reference; scalar-vs-SIMD forward parity
  max_abs_err < 1e-4 and cosine >= 0.9999, and F32 reference cosine >= 0.999.

### Upgrade Phase 3 — Mixture-of-Experts runtime + hot-expert cache + mmap prefetch
- **MoE GGUF loading and forward pass**: supports `qwen2moe` (routed experts +
  sigmoid-gated shared expert), `qwen3moe` and `qwen3` (per-head QK RMSNorm
  before RoPE), `olmoe` (full-projection Q/K RMSNorm before RoPE, expert width
  from `feed_forward_length`), and `mixtral`/`llama`-architecture MoE
  checkpoints. Router metadata supports `expert_count`, `expert_used_count`
  (scalar or uniform per-layer array), `expert_shared_count`,
  `expert_feed_forward_length`, `expert_shared_feed_forward_length`,
  `expert_weights_norm`, `expert_weights_scale`, `expert_gating_func`
  (softmax/sigmoid, integer or string form), and DeepSeek-V3-style
  group-limited routing (`expert_group_count`, `expert_group_used_count`).
  Stacked 3D `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` tensors are used
  zero-copy from the mmap; optional `ffn_*_shexp` shared-expert weights use the
  same quantized kernels. Routing is deterministic top-k (highest weight,
  lowest expert id on ties), with optional top-k renormalization clamped like
  ggml (`6.103515625e-5`).
- **Grouped expert prefill**: for multi-token chunks, tokens selecting the same
  expert are gathered and computed as one batched gate/up/down matmul group
  (reusing K-quant weight rows across tokens), with weighted scatter into the
  residual accumulator. Decode (batch 1) shares the same path with a single
  token per expert. A per-chunk unique-expert list deduplicates cache lookups
  and prefetch requests.
- **Hot-expert cache** (`core::moe_cache::MoeHotCache`): pre-allocated pinned
  slots holding gate+up+down bytes per `(layer, expert)`, ranked by weighted
  LFU with LRU tie-breaking. Free slots fill eagerly; once full, a fixed-size
  direct-mapped second-touch admission filter promotes only experts that miss
  at least twice, avoiding copying cold one-off experts during large-MoE
  decode. Capacity is derived from `EngineConfig::moe_cache_bytes` (default
  64 MiB; `--moe-cache-mb MB` on the CLI; auto-memory `plan` uses the planned
  MoE headroom) and capped at total expert instances; `0` streams directly from
  the mmap. Hits/misses/evictions/prefetches are exposed via
  `Engine::moe_cache_stats()` / `rustllm run --stats` / `rustllm-bench --json`.
- **Background mmap prefetch** (`core::prefetch::MmapPrefetcher`): a dedicated
  worker thread with a pre-allocated 256-entry ring buffer issues
  `MADV_WILLNEED` for unique missed expert gate/up/down ranges while the main
  thread routes/computes. Enqueueing uses only mutex-protected pre-allocated
  storage (zero heap allocations during decode); when the queue is full or on
  non-Unix targets it falls back to the synchronous advice path.
- **Zero-allocation MoE decode**: router/gating buffers, expert hidden buffers,
  grouped-prefill gather buffers, selected ids/weights and the cache are all
  allocated in `Engine`/`Scratch` construction. A counting-allocator test
  (`moe_zero_alloc.rs`) proves **0 heap allocations** across MoE prefill, 8
  decode steps and sampling in both cached and pure-streaming modes.
- **Real OLMoE-1B-7B validation** (`bench/verify_olmoe.py`,
  `bench/results/olmoe_parity.*`): transient 4.21 GB OLMoE Q4_K_M GGUF
  (16 layers, 64 experts top-8, Q4_K/Q6_K/F32) removed after testing to honour
  the <400 MB local-model budget. Tokenizer **5/5** exact matches vs
  `llama-tokenize`. On this x86_64 host (llama.cpp v1.2.0 built with
  `-march=native`, AVX-512F/BW, no VNNI), full-vocab canonical logits cosine
  **0.999859 / 0.999473 / 0.999231**, **3/3 argmax matches, 5/5 top-5 overlap**;
  Q8_0 KV cosine **0.999842 / 0.999504 / 0.999327** (3/3 argmax matches).
  The earlier Android/Termux phone run reported **0.999793 / 0.996743 /
  0.999831** and Q8_0 KV **0.999902 / 0.997359 / 0.999317** (same argmax 3/3
  and top-5 5/5); its below-0.999 middle-prompt cosine did not reproduce on
  x86_64 with the native llama.cpp reference, so it is attributable to the
  phone reference backend's quantized accumulation/KleidiAI path near a top-k
  routing boundary rather than a rustllm bug.
- **Real OLMoE head-to-head benchmark** (`bench/bench_olmoe.py`,
  `bench/results/olmoe_benchmark.*` and `olmoe_benchmark_repeat3.*`):
  2 vCPU x86_64 `Intel Xeon 2.00 GHz`, 12 GiB RAM, 2 threads, prompt "The
  capital of France is" (5 tokens), 8 decode tokens, `--no-repack`, F16 KV,
  llama.cpp v1.2.0. Quick config (`OLMOE_N=8 OLMOE_REPEAT=1`):

  | Engine | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak RSS (MiB) | MoE cache cap/hits/misses/evictions/prefetch |
  |---|---:|---:|---:|---:|---|
  | llama.cpp (first) | 347.2 | 18.61 | 12.75 | 7091.8 | — |
  | rustllm (cache 0 MiB) | 2434.2 | 2.05 | 1.99 | 2449.2 | 0/0/2680/0/2680 |
  | rustllm (cache 64 MiB) | 3839.2 | 1.30 | 1.99 | 2512.3 | 16/90/2590/59/2590 |
  | llama.cpp (last) | 365.7 | 18.12 | 11.13 | 7091.6 | — |

  Longer `OLMOE_REPEAT=3` run: llama.cpp 368.9/362.5 ms TTFT, 17.32/17.63
  prefill, 12.47/12.68 decode tok/s, 7091.6/7091.7 MiB RSS; rustllm cache 0
  MiB 3496.4 ms TTFT, 1.43 prefill, 1.99 decode tok/s, 2449.1 MiB RSS
  (0/0/5360/0/5360 hits/misses/evictions/prefetches); rustllm cache 64 MiB
  2385.4 ms TTFT, 2.10 prefill, 1.43 decode tok/s, 2512.2 MiB RSS
  (cap 16, 220 hits / 5140 misses / 115 evictions / 5140 prefetches).
  Honest caveat: on this x86_64 host rustllm's streaming per-token MoE expert
  reads are ~6–9× slower than llama.cpp's AVX-512 repacked matmul, while using
  ~2.8× less peak RSS; 64 MiB cache improves prefill/TTFT but adds little
  decode benefit at 8 tokens. Phone-era single-run `rustllm-bench` numbers
  remain in `bench/results/olmoe_rustllm_single.json`.
- **Synthetic verification**: Qwen2-MoE, Qwen3-MoE, OLMoE fixtures show Auto
  vs Scalar prefill/decode parity **max_abs_err < 1e-4, cosine >= 0.9999,
  identical argmax**, and vs independent FP32-dequantized reference **cosine >=
  0.999** with matching argmax; router-zero fixtures verify exact cache
  statistics and grouped-prefill behavior; metadata array/gating/group-routing
  parsing is covered.

### Upgrade Phase 4 — Lossless speculative decoding, x86 MoE throughput, binary-size recovery
- **Zero-allocation KV rollback** (`core::kv_cache`, `core::engine`):
  `KvCache::{len, reset, truncate, dequantize_k_prefix_q8}` and
  `Engine::{truncate, verify_tokens}`. F16 truncation is exact and O(1). Q8_0
  keeps the outlier-robust per-channel K quantization in 32-token groups and
  adds a pre-allocated f32 K rollback ring (`min(max_seq, 64)` recent positions
  per head) so truncating inside an incomplete group recomputes the exact
  prefix scales/codes without allocation; group-aligned truncation is exact at
  any distance, and a partial-group rollback beyond the ring horizon returns an
  explicit error instead of silently losing precision. `verify_tokens` adds
  all-token logits and prefix-exact Q8 K attention (`dequantize_k_prefix_q8`)
  for batched verification without future draft tokens influencing earlier
  group scales. Covered by `truncate_restores_exact_f16_and_q8_kv_across_groups`
  and `engine_kv_rollback_logits_exact_f16_and_q8` (exact logits after crossing
  a 32-token Q8_0 group boundary).
- **Mode B — zero-RAM n-gram self-speculation** (`core::speculative::NgramIndex`,
  CLI adaptive n-gram self-speculation by default (gated on measured acceptance; disable with `--no-speculate-ngram`, or force the always-propose mode with `--speculate-ngram`), `--ngram-size N` default 3, `--ngram-max-draft N`
  default 5, 1..8): pre-allocated token ring + open-addressed hash index
  (`NgramIndex::try_new`); no token hash-map allocations or KV-cache draft cost.
  Deterministic proposals are verified as point-mass delta proposals with exact
  Leviathan/Chen stochastic acceptance when `--temp > 0`.
- **Mode A — draft-model speculative decoding** (`--draft-model PATH`,
  `--draft-k auto|1..8`): validates shared vocabulary/tokenizer via
  `Tokenizer::compatible_with`; greedy verification uses precomputed target
  logits, stochastic verification uses exact draft/target distributions, `p/q`
  rejection sampling and max(0, p-q) residual sampling in pre-allocated
  scratch (`SamplingScratch`, `p_buf`, `res_buf`, `q_all`). Adaptive K uses an
  acceptance EMA. Target and draft KV caches roll back synchronously after each
  step; all buffers are pre-allocated so `speculative_zero_alloc.rs` proves
  **0 heap allocations** across drafting, batched verification, forced
  rejection, rollback and stochastic sampling.
- **Planner integration**: `plan_model_path_with_draft` adds the draft model's
  weights, KV cache, scratch and runtime overhead at the planned context to
  `MemoryPlan::planned_cpu_bytes`, with a warning when the combined plan
  exceeds the CPU budget; `rustllm plan --draft-model DRAFT.gguf` prints the
  included draft bytes.
- **Exact batched verification**: `Engine::verify_tokens` runs one batched
  forward over the K draft tokens using an exact per-token path for packed
  weights and prefix-exact Q8 K attention, so greedy verification logits match
  sequential target decoding bit-for-bit (NEON dot kernels were also aligned to
  single-accumulator reduction order). Greedy CLI outputs are byte-identical to
  target-only decoding on Qwen2.5-0.5B (F16 and Q8_0 KV), transient
  SmolLM2-135M and synthetic Qwen2-MoE-target/dense-draft fixtures, including
  greedy with history penalties (`verify_greedy_penalized_step`).
- **Stats**: `--stats` prints `mode`, `drafted`, `accepted`, `ratio`,
  `mean_accepted_per_step`, `target_steps`, `emitted`,
  `target_step_speedup` and `decode_tok_s`.
- **x86_64 MoE throughput without extra RSS** (`kernels::x86`): raw zero-copy
  AVX2+FMA and AVX-512F/BW (no VNNI requirement) Q4_K/Q6_K/Q5_0/Q8_0 kernels
  operate directly on mmap GGUF rows with adaptive runtime dispatch
  (AVX-512F/BW -> AVX2+FMA -> portable), including weight-stationary 4-token
  GEMM tiles for prefill/verification. Cross-expert MoE decode now uses one
  outer `Backend::parallel_for` dispatch across active experts (`Backend: Sync`,
  `matmul_quant_serial`, per-worker pre-allocated `Scratch`/`QuantScratch` with
  no nested pool barriers), with cache admission after the barrier and no extra
  RSS. Synthetic Qwen2-MoE parallel-vs-serial decode parity passes for F16/Q8_0
  (max_abs < 1e-4, cosine >= 0.9999); x86 raw kernels have an x86-only parity
  test (`x86_raw_avx2_avx512_gemv_gemm_parity`). The x86_64 runtime path is
  compile/clippy-verified here on an AArch64 phone; native x86 hardware results
  from the previous pass remain in `bench/results/olmoe_*` and should be
  refreshed with the new kernel on an x86_64 host (see `GAPS.md`).
- **Binary size recovery**: `.cargo/config.toml` disables unwind tables
  (`panic = "abort"` release) and drops the build ID for Android/Linux targets; non-generic `EngineParts` /
  `build_engine_parts` / validation helpers, shared sampler selection/sort
  helpers, compact argument/error helpers and removed unused wrappers keep the
  default stripped CPU `rustllm` binary well under 1,000,000 bytes:
  **AArch64 899,672 bytes** and **x86_64 musl
  cross build 808,648 bytes** (built with `-Z build-std=std
  -Z build-std-features=panic-unwind`, which also avoids unused std backtrace
  symbolization in the static musl binary; native x86_64 default gnu builds
  remain <1 MB).
- **Benchmarks** (`bench/results/speculative.md`, `.json`): on the AArch64
  phone Qwen2.5-0.5B repetition prompt n-gram speculation reached **1.92x**
  median wall-clock decode (29.95 vs 15.6 tok/s, 6.00x target-step reduction,
  100% acceptance, identical output, ~396 MiB VmHWM); SmolLM2-360M repetition
  gave modest ~3% (1.20x target-step, 53% acceptance). Draft-model mode was
  validated with Qwen self-draft and transient SmolLM2-360M target +
  SmolLM2-135M draft: exact greedy parity and 3.00x–6.00x target-step
  reduction, but wall-clock decode is slower on this ARM64 phone because batch
  verification still evaluates K tokens through per-token compute (see
  `GAPS.md` open performance row); the x86 raw 4-token GEMM is intended to
  close that gap for zero-copy K-quants on x86.

### Upgrade Phase 5 — Native per-platform GPU backends & hybrid GPU/CPU offloading
- **Three strictly feature-gated + target-gated crates** (inert and dependency-free
  in the default CPU build, verified by `cargo tree -p rustllm-cli` containing
  no GPU deps):
  - **`crates/gpu-vulkan`** (`--features vulkan`, Linux/Android/Windows): `ash`
    loads `libvulkan` dynamically at runtime; pure-Rust `naga` validates and
    translates the custom WGSL compute shaders (`matmul.wgsl`, `ops.wgsl`,
    `attention.wgsl`) to SPIR-V with zero C/C++ toolchain. Compute kernels
    implement dequant-GEMV/batched GEMM for F32, Q4_K, Q6_K, Q8_0, TQ1_0 and
    TQ2_0, fused RMSNorm, RoPE (adjacent/NeoX), SwiGLU, Softmax, residual,
    axpy, dot, and online-softmax tiled FlashAttention over a GPU-resident
    KV mirror per pinned layer (F16-rounded to match the engine's default F16
    KV cache precision; `--kv-cache q8_0` routes pinned-layer attention to the
    CPU Q8_0 path for exact parity while keeping matmuls on the GPU).
  - **`crates/gpu-cuda`** (`--features cuda`, Linux/Windows x86_64/ARM64):
    `cudarc` 0.19.10 with `dynamic-loading` (only an NVIDIA driver is required;
    no CUDA Toolkit/runtime link) loads embedded PTX compiled offline from
    `cuda/kernels.cu` via clang's LLVM NVPTX backend. 15 custom kernels:
    4-token weight-stationary warp-reduction dequant-GEMV/GEMM for F32, Q4_K,
    Q6_K, Q8_0, TQ1_0, TQ2_0; a real `dp4a.s32.s32` warp-level Q8_0 GEMV with
    on-the-fly Q8_0 activation quantization; fused RMSNorm/RoPE/SwiGLU/
    Softmax/residual/axpy/dot; online FlashAttention.
  - **`crates/gpu-metal`** (`--features metal`, macOS/iOS Apple Silicon):
    `objc2-metal` compiles and dispatches custom MSL compute shaders
    (`matmul.metal`, `ops.metal`, `attention.metal`, plus an optional
    `simdgroup_matrix` 8x8 F32 micro-kernel) using `MTLStorageModeShared`
    unified buffers directly as host/GPU storage (zero-copy; `contents`
    pointers are written/read in place) with `newBufferWithBytesNoCopy`
    zero-copy wrapping for page-aligned model slices where possible.
- **Hybrid GPU + CPU layer splitting** (`core::gpu::{GpuDevice, GpuBackend}`):
  `GpuBackend<D>` implements `Backend` via new hooks
  `Backend::{prepare_model, begin_layer, reset_kv, truncate_kv}`. During
  `prepare_model`, layers `0..gpu_layers` preload their supported weight
  matrices into persistent GPU buffers and allocate pinned staging buffers +
  per-layer GPU KV mirrors; `begin_layer` routes layers `< gpu_layers` to the
  GPU and remaining layers to the native CPU SIMD backend. Unsupported weight
  formats fall back losslessly per operation to CPU; Engine reset/truncate
  hooks keep GPU KV mirrors coherent with speculative rollback. CLI
  `--features vulkan|cuda|metal` probes the device at runtime, feeds its
  reported memory into the planner (`--gpu-layers auto|N|off`, `--max-vram`),
  and constructs a feature-gated `ActiveBackend` enum without affecting the
  default CPU code path.
- **Verification** (`bench/results/gpu_backends.md`): Vulkan was executed on
  Mesa **lavapipe/llvmpipe** software Vulkan on this phone: all 14 WGSL entry
  points validate to SPIR-V; parity vs CPU scalar `Backend` for all six GEMM
  formats reached cosine **1.0000000 / 0.9999985 / 0.9999715 / 0.9999959 /
  0.9999931 / 0.9999959** (F32/Q8_0/Q4_K/Q6_K/TQ1_0/TQ2_0; all >= 0.9999);
  vector ops, RoPE and FlashAttention parity pass; `rustllm plan --gpu-layers
  auto` pins 24/24 Qwen2.5-0.5B layers on the 5.6 GiB lavapipe device and
  `run --gpu-layers 1` matches CPU greedy output byte-for-byte for 8 tokens
  (`Paris. It is the largest city in`, VmHWM 471 MiB; software Vulkan
  throughput is not representative of real GPUs). CUDA and Metal crates were
  compile/clippy-checked cleanly for x86_64 Linux (build-std) and aarch64
  macOS (build-std) respectively, including the full Apple workspace; PTX is
  recompiled from CUDA source by clang in default tests; their parity test
  suites compile and skip gracefully when no CUDA/Metal device is present.
  Honest caveat: no NVIDIA/Apple/real GPU hardware was available locally, so
  real CUDA/Metal runtime execution and hardware performance benchmarks remain
  to be run on target machines (see `GAPS.md`).

### Upgrade Phases 6–7 — Cross-platform CI, pre-built releases & hardware-readiness hardening
- **GitHub Actions CI (`.github/workflows/ci.yml`)** on `push` to `main`,
  `pull_request`, and `workflow_dispatch` with four jobs using
  `actions/checkout@v4`, `dtolnay/rust-toolchain@stable`, and
  `Swatinem/rust-cache@v2`:
  - `linux-x86_64` (`ubuntu-latest`): `cargo clippy --workspace --all-targets
    -- -D warnings`, `cargo test --workspace --release` (AVX2/AVX-512 raw +
    packed kernels, MoE, speculative, zero-alloc suites), default CPU build +
    zero-GPU `cargo tree` isolation + strict `<1,000,000` byte guard, then
    headless `--features vulkan` and `--features cuda` tests/builds with
    synthetic-GGUF `plan` + graceful no-GPU fallback checks.
  - `windows-x86_64` (`windows-latest`): release workspace tests, default
    `rustllm.exe` build + tree isolation + `<1,000,000` byte guard, headless
    Vulkan and CUDA feature tests + synthetic `plan`/`off` fallback checks.
  - `macos-aarch64` (`macos-latest`, Apple Silicon): release workspace tests
    (native ARM64 NEON/dotprod), default build + tree isolation +
    `<1,000,000` byte guard (ad-hoc `codesign`), Metal feature tests/build,
    and `xcrun -sdk macosx metal -std=metal2.0|2.3 -Wall -Werror -c` over every
    committed `.metal` shader including `simdgroup.metal` (zero warnings treated
    as failure).
  - `android-aarch64` (`ubuntu-latest`): NDK clang cross-compile of the
    default CPU binary for `aarch64-linux-android` with zero-GPU tree check +
    `<1,000,000` byte guard, plus `--features vulkan` cross-build.
- **Automated releases (`.github/workflows/release.yml`)** on `v*` tags and
  `workflow_dispatch` (`permissions: contents: write`): builds/strips/archives
  all **12** pre-built artifacts — `rustllm-linux-x86_64-{cpu,cuda,vulkan}.tar.gz`,
  `rustllm-linux-aarch64-cpu.tar.gz`,
  `rustllm-windows-x86_64-{cpu,cuda,vulkan}.zip`,
  `rustllm-macos-aarch64-{cpu,metal}.tar.gz`,
  `rustllm-android-aarch64-{cpu,vulkan}.tar.gz`, and
  `rustllm-mobile-bindings.zip` (Kotlin + Swift UniFFI) — generates
  `SHA256SUMS.txt`, writes a release body with a per-artifact binary/archive
  size table + curl/tar and PowerShell quick-start commands, and publishes via
  `softprops/action-gh-release@v2`. macOS archives are ad-hoc signed after
  stripping so Apple Silicon executes them. Default CPU variants are guarded
  `<1,000,000` bytes at build time.
- **Runtime GPU hardening**: GPU probe APIs now return typed errors
  (`probe_device_memory`) instead of `Option`; CUDA pre-flights dynamic
  `cuda`/`nvcuda` driver library candidates with `libloading` before `cudarc`
  so a missing NVIDIA driver returns a clean `CoreError` instead of hitting
  `cudarc`'s internal panic; CLI logs one clear fallback line and runs
  `CpuBackend` automatically. New `--gpu-strict` conflicts with
  `--gpu-layers off` and exits non-zero on any missing GPU/driver/planner
  pin failure; `--gpu-layers off` skips GPU probing entirely. Default and
  Vulkan binaries show only `libdl/libm/libc` in `readelf -d` (no
  `libvulkan`/`libcuda` link dependency). Hybrid GPU attention uses an
  F16-rounded KV mirror matching the engine's default F16 KV cache for strict
  parity, while `--kv-cache q8_0` routes pinned-layer attention to CPU Q8_0
  for exact Q8 K reconstruction and keeps matmuls on GPU. Metal `copy_kv` now
  writes `[layer][kv_head][pos][dim]` matching `attention.metal` for GQA
  `n_head_kv > 1` (previously a contiguous `[layer][pos][kv_head][dim]` copy
  would have mismatched the generated MSL attention kernel). `.cargo/config.toml`
  disables unwind tables on Linux/Android/macOS (Windows requires them), adds
  MSVC `/OPT:REF` + `/OPT:ICF`, and builds were cross-checked for Linux/Android
  AArch64, `x86_64-unknown-linux-musl`, `aarch64-apple-darwin`, and
  `x86_64-pc-windows-msvc` (default, CUDA, Vulkan, all-targets).
- **Headless shader/PTX/MSL validation & parity harness**:
  - Vulkan: `wgsl_entry_points_and_bindings_match_host_layout` validates every
    WGSL module through `naga` + SPIR-V emission, asserts all 14 compute entry
    names match host pipelines and that storage-buffer bindings match the
    8-binding host descriptor layout (`0,1,2,7` matmul/ops; `0,1,2,3,7`
    attention).
  - CUDA: PTX structural test verifies `.version`/`.target sm_70`/
    `.address_size 64`, exactly the 15 host `REQUIRED_ENTRIES` with balanced
    braces and non-empty `ret;` bodies, DP4A/warp-shuffle presence, plus clang
    NVPTX recompilation; `cuda_driver_init_is_graceful_without_gpu` asserts
    missing-driver init returns a typed `CoreError` rather than panicking.
  - Metal: host/MSL entry-point and buffer-binding validation (`0,1,2,7` +
    `_mslBufferSizes` binding 20; attention `0,1,2,3,7` + 20), balanced
    delimiters, `simdgroup.metal` (with `<metal_simdgroup_matrix>` and
    `metal2.3` CI compile).
  - `tests/gpu_parity.rs` in every GPU crate: `#[ignore]` integration test
    builds a deterministic synthetic 2-layer dense Llama GGUF in memory (F32
    transformer blocks, quantized Q8_0 token embedding, F16 KV cache) and runs
    a forward pass with `GpuBackend` pinned to layer 0 only (hybrid GPU/CPU
    split), asserting cosine >= 0.9999 and max_abs < 1e-4 vs CPU scalar. The
    Vulkan test was executed locally on lavapipe (release): cosine
    **1.0000000**, max_abs **0.000002**. Run on real hardware with
    `cargo test -p rustllm-gpu-{vulkan,cuda,metal} --features <backend> --test
    gpu_parity -- --ignored --nocapture`.
- **Synthetic CI fixture**: `scripts/make_synthetic_gguf.py` writes a tiny
  deterministic GGUF v3 model (no downloads) used by headless CI `plan`/fallback
  checks.
- **Local verification for this phase** (AArch64 phone + cross-target checks +
  CI runs `52095535017`, `52099567885`, `52102661445`): default workspace **100
  tests pass** in `cargo test --workspace --release` under the final
  `opt-level = "s"` profile;
  zero-alloc tests (`zero_alloc`, `moe_zero_alloc`, `speculative_zero_alloc`)
  pass; Vulkan feature suite **4 lib tests pass** on lavapipe plus ignored
  `gpu_parity` passes; `cargo clippy --workspace --all-targets -- -D warnings`
  clean for host default, `--features vulkan`, `x86_64-unknown-linux-musl
  --features cuda`, `aarch64-apple-darwin` workspace + `--features metal`;
  `x86_64-pc-windows-msvc` workspace/all-targets + CUDA/Vulkan cross checks
  clean; CLI fallback verified with forced missing ICD (one-line reason, exit
  0; `--gpu-strict` exit 2; `--gpu-layers off` zero stderr), lavapipe
  `plan --gpu-layers auto` pins 2/2 synthetic layers, and Qwen2.5-0.5B
  8-token greedy output matches CPU byte-for-byte with `--gpu-layers 1
  --gpu-strict` for both F16 and Q8_0 KV. Default stripped CPU sizes after
  switching release codegen to `opt-level = "s"`: **AArch64 Android/Termux
  743,200 bytes**, **NDK Android arm64 752,184 bytes**, **Linux x86_64 glibc
  840,440 bytes** (release 840,432), **Linux arm64 glibc release 791,384 bytes**,
  **Windows x86_64 629,248 bytes**, **macOS arm64 766,720 bytes**,
  **`x86_64-unknown-linux-musl` cross build 586,088 bytes**; default
  `cargo tree -p rustllm-cli` contains zero GPU crates. Workflows were
  YAML-validated (`PyYAML 6.0.5`), all bash `run` blocks checked with `bash -n`,
  PowerShell blocks balance-checked, and the release job's SHA256SUMS +
  `RELEASE_BODY.md` generation dry-run with 12 mock artifacts (12 table rows,
  12 checksum entries).
- **Honest audit trail**: GitHub Actions CI is **all green** on `main`
  (runs `52106732485` and `52107998204`; see `GAPS.md` CI run log). Linux
  x86_64 (`840,440` B), Windows x86_64 (`629,248` B), macOS arm64 (`766,720` B)
  and Android arm64 NDK (`752,184` B) pass tests, clippy, zero-GPU tree +
  `<1,000,000` size guards and headless GPU checks; macOS also passes Metal
  parity unit tests, the ignored synthetic-GGUF hybrid `gpu_parity` test
  (cosine **1.0000000**, max_abs **0.000008**) and Apple `xcrun metal -Wall
  -Werror` zero-warning shader compilation on an Apple Paravirtual GPU. Tag
  **`v0.2.0`** was pushed and the release workflow published all 12 archives +
  `SHA256SUMS.txt` (checksums verified after download) + size/usage body
  (release run `52108015439`; macOS job was initially canceled by hosted-runner
  capacity at 15 min, then succeeded on failed-job rerun). CUDA/real
  mobile/desktop Vulkan GPU runtime parity and all real-GPU throughput
  benchmarks remain pending dedicated GPU silicon.

### Phase 1 — Zero-copy GGUF v3 loader (`core::gguf`, `core::config`, `core::model`)
- Bounds-checked GGUF v3 parser over `memmap2`; metadata KVs are validated and
  skipped during load, then decoded lazily on access (zero per-token metadata
  allocations). String arrays (vocab, merges) borrow directly from the mapping.
- Validates magic/version, tensor shapes, block alignment, duplicate names,
  file-length bounds, **overlapping tensor byte ranges**, and metadata array
  lengths before allocation.
- **Alignment:** standard GGUF alignment (`general.alignment`, default 32) is
  always enforced. `AlignmentPolicy::Require64` additionally enforces 64-byte
  alignment of the data section and every tensor offset; `GgufFile` reports
  `is_cacheline_aligned()` and each tensor's `address_mod64()` for the relaxed
  mode. Real GGUF files commonly start at 32 mod 64, so the default policy is
  `Gguf`; `rustllm inspect --strict-align` shows the strict check.
- Typed read-only tensor views: `as_f32`, `as_f16`, `as_q4_0`, `as_q5_0`,
  `as_q8_0`, `as_q4_k`, `as_q5_k`, `as_q6_k`; all borrow the mmap directly.
- Extracts Llama / Qwen2 / Qwen3 / MoE (Qwen2-MoE, Qwen3-MoE, Mixtral)
  hyper-parameters, GQA ratios, RoPE layout (`Adjacent` for Llama/SmolLM/
  Llama-3/Mixtral GGUFs, `NeoX`/split-half for Qwen2/Qwen3 families), linear
  and YaRN RoPE scaling (`rope.scaling.type=yarn`, factor, original context,
  beta/ext/attn factors), optional `rope_freqs.weight` factors (Llama-3.1/3.2
  smooth RoPE scaling), tied/untied LM head, QKV bias presence, and MoE
  routing/expert metadata (see Upgrade Phase 3).

### Phase 2 — Quantization, KV cache, arena memory (`core::kv_cache`, `core::scratch`, `kernels::quant`)
- GGML-compatible block structs with compile-time size/alignment checks:
  `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`,
  `TQ1_0`, `TQ2_0`, `Q2_K`, `Q3_K`, `IQ4_XS`.
- Q4_K_M GGUFs from Bartowski use `Q4_K`, `Q5_0`, `Q6_K`, `Q8_0` and `F32`; all
  are implemented. `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`,
  `Q6_K`, `TQ1_0`, `TQ2_0`, `Q2_K`, `Q3_K`, `IQ4_XS`, `BF16`, `Q8_K`, `F16`
  and `F32` are runnable; Q4_0/Q5_0/Q8_0 have dedicated NEON GEMV/GEMM kernels,
  Q4_1/Q5_1 have NEON dotprod affine dot kernels, TQ1_0/TQ2_0 have
  multiplication-free NEON/AVX2/AVX-512 ternary kernels. `Q2_K`/`Q3_K`/
  `IQ4_XS`/`BF16`/`Q8_K` execute matvec/matmul through a zero-allocation
  dequantize-row + FP32-dot fallback (correct, sequential/slower; no native
  integer dot kernel yet).
- **Pre-allocated KV cache** in F16 or Q8_0, layout `[layer][kv_head][pos][dim]`
  with GQA: each KV head is dequantized once per layer/head and shared across
  its query-head group. The Q8_0 option uses **symmetric per-channel int8 K
  quantization in 32-token groups** (f16 scale per channel/group, online scale
  growth rescales only the current group) plus **per-token Q8_0 blocks for V**.
  This fixes Qwen2.5 outlier-channel drift at the same 136 B/head/token
  footprint (`hd=64`): Qwen2.5 Q8_0 KV cosine vs canonical F16 is now
  0.999316 / 0.999171 (previously 0.9921 / 0.9905).
- **Scratch arena** sized up front for max batch × embedding/FFN/QKV, attention
  K/V f32 views, scores, RoPE tables, quantized activations (Q8_0 and Q8_K) and
  sampling state (including a penalty working copy). KV/scratch and
  `SamplingScratch` allocations are fallible (`try` paths returning
  `CoreError`) and calloc-style zeroed so untouched capacity stays lazily backed
  (does not inflate peak RSS). A counting-allocator integration test
  (`crates/core/tests/zero_alloc.rs`) verifies **0 allocations** across prefill,
  8 decode steps and penalized/min-p/radix-top-p sampling on the test model.

### Phase 3 — ARM64 NEON kernels + scalar fallbacks (`kernels`)
- Baseline NEON (`vmull`/`vpadal`, `fma`, `vcvt_f32_f16`) and runtime-detected
  **NEON + dotprod** (`vdotq_s32`) paths; scalar fallback on every host. The
  scalar fallback also compiles cleanly for `x86_64-linux-android` and
  `armv7-linux-androideabi` (checked).
- **i8mm** (`Simd::NeonI8mm`, detected only when both `i8mm` and `dotprod` are
  reported): Q4_0/Q5_0 single-row and 4-row GEMV use `usdot` emitted via inline
  assembly (Rust's `vusdotq_s32` intrinsic is still unstable), with unsigned
  nibble accumulators and activation-sum bias correction. Dotprod kernels handle
  Q8_0/K-quants on the same CPUs. Compile-verified; not executable on the
  Cortex-A76/A55 test device.
- Quantized dot products and multi-row GEMV (4 rows share activation loads) for
  `Q4_0`, `Q5_0`, `Q8_0`; NEON dotprod affine dot kernels for `Q4_1`/`Q5_1`
  (activation-sum bias correction; scalar fallback on baseline/other hosts);
  `Q4_K`, `Q5_K`, `Q6_K` K-quant dots; Q8_0/Q8_K activation quantization
  matching ggml.
- **Batched multi-token GEMM tiles** (2 output rows × 4 tokens, 8 independent
  FMA accumulators) for Q4_0/Q5_0/Q8_0 prefill: each unpacked weight block is
  reused across 4 tokens and each activation block across 2 rows. ARM dotprod
  also reuses raw Q4_K/Q6_K weights across four prefill tokens. See the
  [paired Android measurements](bench/results/phase8_android.md) for the
  Qwen2.5-0.5B comparison with llama-bench.
- **Cache-optimal packed weights** (`kernels::packed`, enabled by default for
  decode): Q4_K matrices are repacked at load into 4-row interleaved blocks
  with pre-decoded 6-bit scales/mins and chunk-major × row-major nibble layout
  (592 B per 4×256 block, +2.8% metadata); Q5_0 groups four scales and
  transposes the high bits by lane (88 B per 4×32 block). Q6_K shares
  activation loads across four rows and reduces each half-block separately.
  The new Q5_0 layout requires **sidecar version 2**. Older sidecars are
  ignored; run `rustllm pack -m MODEL.gguf` again to restore mmap loading.
  AArch64 uses NEON dotprod (`vdotq_s32`); x86_64 Q4_K uses runtime-detected
  **AVX2** (`vpmaddubsw`/`vpmaddwd`) and **AVX-512 VNNI** (`vpdpbusd`, two rows
  per 512-bit vector) kernels; portable scalar fallbacks are tested on every
  backend. Q6_K dot also uses signed `code-32` operands directly (no bsums
  min-term loop) with vector scale accumulation.
- **Load-time packing tradeoff & offline sidecar:** `Model::load` / CLI /
  `rustllm-bench` repack Q4_K/Q6_K/Q5_0 on AArch64 (Q4_K only on x86_64),
  adding ~235 MiB RSS and ~0.3–1.2 s load time for Qwen2.5-0.5B in exchange for
  ~5–9% faster paired decode; `--no-repack` (`RepackMode::Off`) keeps strict
  zero-copy GGUF views. `rustllm pack -m MODEL` builds an offline
  `<MODEL>.rustllm-pack` sidecar once; `Model::load` auto-mmaps a valid sidecar
  (source size/mtime fingerprint + magic/version/bounds/coverage validation;
  stale/corrupt sidecars fall back to in-memory packing). In sidecar mode,
  prefill still reads raw GGUF rows and decode reads sidecar pages; resident
  raw packed-tensor pages are dropped with `MADV_DONTNEED` after prefill and
  sidecar pages before the next prefill, keeping Qwen2.5-0.5B peak RSS at
  **397 MiB** (vs 628 MiB in-memory repack) while decode stays fast (sidecar
  bench: 21.6 vs 19.4 tok/s `--no-repack`; repeated-prefill bench pays ~60 ms
  minor-fault overhead, single-run CLI VmHWM 396.8 MiB). Prefill and
  F32-dequant reference mode keep using original GGUF rows. Full-model
  packed-vs-unpacked decode logits agree with cosine >0.99999 and max abs <0.05
  (`crates/core/tests/packed_decode.rs`, including sidecar round-trip).
- Fused batched QKV and gate+up projections (`matmul_multi`), residual adds.
- Fused RMSNorm, vectorized SiLU/SwiGLU (NEON polynomial `exp`), RoPE
  (`Adjacent` and `NeoX`), numerically stable Softmax, weighted value sum.
- `dequantize_f16_slice` and `dequantize_q8_0_slice` use hardware vector
  conversion for KV-cache materialization.
- **Packed ternary 1.58-bit GEMV** (`kernels::ternary`, `TernaryBlock` =
  32 weights / 10 bytes): NEON `vbsl` + `vadd`/`vsub` paths and scalar
  add/subtract reference; no activation multiplications in the inner loop
  (one F16 group scale at the end). Intended for future BitNet-style models.
- **Thread pool** (`kernels::pool`): persistent workers, dynamic task claiming,
  per-worker spin-then-park waits, limited-width jobs for small matrices, and
  big.LITTLE placement on Linux/Android (caller + workers are pinned to
  performance cores first using `/sys/devices/system/cpu/*/cpu_capacity`,
  restoring the caller's affinity on drop).

### Phase 4 — Transformer forward pass (`core::engine`)
- Embedding lookup (dequantizing only the selected row) → pre-attention RMSNorm
  → QKV (with optional F32 bias) → RoPE → KV append → GQA causal attention →
  O projection + residual → pre-FFN RMSNorm → SwiGLU gate/up → down + residual
  → final RMSNorm → LM head (tied or separate).
- **Batched prefill** chunks (up to `prefill_batch`, default 32) use the
  multi-token GEMM tiles for legacy quants and weight-stationary row loops for
  K-quants; single-token decode uses zero-allocation GEMV.
- **YaRN RoPE scaling** (`rope.scaling.type=yarn`) implements ggml's
  correction-dim ramp, interpolation/extrapolation mixing, and magnitude
  scaling (`attn_factor`/mscale); covered by `yarn_scaling_matches_ggml_formula`
  and a synthetic GGUF config parse test.
- **Llama-3.1/3.2 smooth RoPE scaling** via `rope_freqs.weight` is applied to
  the inverse frequencies; validated transiently on Llama-3.2-1B-Instruct
  Q4_K_M across four raw prompts (cosine 0.998876–0.999527, identical argmax
  on all; chat `Paris.`; file not kept due to the 400 MB model budget).
- Context overflow and invalid token ids return clean errors; KV cache reset is
  O(1) (`pos = 0`).

### Phase 5 — Tokenizer, sampling, streaming CLI (`tokenizer`, `cli`)
- Byte-level BPE built directly from GGUF `tokens`, `merges`, `token_type` and
  `tokenizer.ggml.pre`; no `tokenizer.json` needed. Hand-written pre-tokenizers
  match llama.cpp's GPT-2, Qwen2, Llama-3 and SmolLM (`num1` then GPT-2)
  rules, including Unicode category tables and GPT-2 byte alphabet. Special
  tokens are parsed longest-first; vocab/merge maps use a fast FxHash-style
  hasher. Tokenization matches `llama-tokenize` exactly on all tested prompts
  for Qwen2.5, SmolLM2 and (transiently) Llama-3.2-1B (including long
  unbroken pieces exercising the heap BPE path), including BOS defaults
  (`llama-bpe` adds BOS when the GGUF omits `add_bos_token`, matching
  llama.cpp). `add_space_prefix` is correctly ignored for byte-level BPE.
  Pieces longer than 48 bytes use a linked-list + min-heap merge
  (`O(n log n)`) with lazy stale-entry discard; short pieces keep the direct
  scan and the heap path is verified output-identical to the reference merge.
- Greedy / temperature / top-k / top-p / min-p sampling with pre-allocated
  workspace (zero allocations per token) and deterministic xorshift64* RNG.
  Optional repetition/presence/frequency penalties use a recent-token history
  window (`--repeat-penalty`, `--repeat-last-n`, `--presence-penalty`,
  `--frequency-penalty`, `--min-p`). Large top-p candidate sets use a two-pass
  2048-bin radix cutoff instead of sorting the whole vocabulary (removes the
  ~9 ms/token `top_k=0` overhead).
- Streaming CLI with incremental UTF-8 detokenization and byte-level stop
  sequence holdback (`StopStream`), EOS ids, extra `--stop-token`s, and
  `--stats` timing/RSS output. The same streaming/stop logic and full sampling
  options (`SamplingOptions`, `generate_with_options`,
  `generate_streaming_with_options`, `default_sampling_options`) are exposed
  through UniFFI.
- Supported tokenizer pre-types: `qwen2`, `llama3`/`llama-bpe`, `smollm`,
  `gpt2` and compatible aliases.

### Phase 6 — Verification (`bench/verify_parity.py`, `bench/results/parity.md`)
- Tokenizer parity: 14/14 prompts match `llama-tokenize` (7 per model).
- Full-vocabulary logits parity against llama.cpp's **canonical ggml** path
  (`LLAMA_NO_EXTRA_BUFFERS=1`, which disables KleidiAI's lossy per-row int8
  weight repacking) using `tools/llama_logits.cpp` linked against `libllama`:

| Model / prompt | Cosine | Mean abs diff | Argmax match | Top-5 overlap |
|---|---:|---:|---|---:|
| SmolLM2-135M `The capital of France is` | 0.999176 | 0.1458 | yes (7042) | 5/5 |
| SmolLM2-135M `The quick brown fox…` | 0.999329 | 0.1487 | yes (198) | 5/5 |
| Qwen2.5-0.5B `The capital of France is` | 0.999447 | 0.0998 | yes (12095) | 5/5 |
| Qwen2.5-0.5B `Write a short paragraph…` | 0.999325 | 0.1338 | yes (576) | 5/5 |
| Llama-3.2-1B `The capital of France is` (transient check) | 0.999008 | 0.0907 | yes (12366) | 4/5 |

- Q8_0 KV-cache logits (per-channel K groups + per-token V): SmolLM2
  0.999109 / 0.999371 cosine; Qwen2.5-0.5B **0.999316 / 0.999171** cosine
  (was 0.9905–0.9921 with blockwise K), identical argmax on all; F16 KV remains
  the default. The Q8_0 cache uses the same 136 B/head/token as before at
  `head_dim=64`.
- Note: llama.cpp's **default** Termux build (KleidiAI backend) re-quantizes
  Q8_0/Q6_K tensors to per-row int8 and diverges more from canonical ggml on
  SmolLM2 (cosine ≈0.985 vs canonical); rustllm matches canonical ggml.
- End-to-end greedy chat tests pass (`Qwen2.5-0.5B` → `Paris`,
  `SmolLM2-135M` → `The capital of France is Paris.`; Llama-3.2-1B transient
  check → `Paris.`).
- A dedicated parity/integration test compares batched prefill logits against
  prefill + single-token decode logits for F16 and Q8_0 KV configs
  (`crates/core/tests/decode_attention.rs`, cosine > 0.999, identical argmax).

Run it yourself:
```bash
python3 bench/verify_parity.py
```

**Model storage budget:** to respect the requested < 400 MB model-storage
budget, only `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (397.8 MB) is kept in
`models/`. `SmolLM2-135M-Instruct-Q4_K_M.gguf` (~105 MB) was used for the
SmolLM2 measurements above, was removed again to stay within the budget, and
can be restored on demand with:
```bash
curl -L -o models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf
curl -L -o models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
```
The parity and benchmark drivers automatically run every supported model
present in `models/` and skip missing ones.

### Larger models on hosted hardware

Both paths use revision-pinned Qwen2.5 Instruct Q4_K_M GGUFs from
[bartowski](https://huggingface.co/bartowski). `scripts/cloud_model.py`
checks the byte count and SHA-256 before use. Start with 1.5B (0.99 GB);
3B and 7B require 1.93 GB and 4.68 GB for the weights alone.

- **CPU:** [Run the GitHub workflow](https://github.com/Sami001-OG/rustllm/actions/workflows/large-model.yml)
  from **Run workflow** on `main`. Download the report artifact from the
  completed run. See [Phase 10 1.5B, 3B and 7B baseline results](bench/results/hosted_qwen/README.md)
  and [Phase 11 optimized results](bench/results/hosted_qwen_phase11/README.md).
  The machine is shared and heterogeneous (AMX flags vary even within one CPU
  model name), so compare paired samples within a run and hardware class.
- **CUDA:** [Open the notebook in Colab](https://colab.research.google.com/github/Sami001-OG/rustllm/blob/main/bench/colab_cuda.ipynb).
  Select an NVIDIA GPU runtime and **Run all**. Free GPU availability varies.
  The default test pins one layer. The notebook checks synthetic parity,
  runs the real GGUF on CPU and strict hybrid CUDA, checks decoded text
  bytes, and downloads a ZIP of results and logs. Inspect `report.json`
  for `status`, hardware, layers and timings. A skipped GPU parity test or
  a CPU-only run cannot pass. Unsupported operations within a hybrid layer
  can still run on CPU. The ZIP excludes weights.

The notebook checks out a specific revision to keep its procedure stable.
On a Linux NVIDIA machine with stable Rust and Python 3.10+ you can instead
run the current checkout directly:

```sh
python3 scripts/cloud_cuda.py --size 1.5B --layers 1 --repeat 3 --out cuda-report
```

Use a new output directory per run. The CLI comparison includes sampling
and output, whereas the CPU matrix below times forward passes. CUDA testing
compares rustllm with itself, not with llama.cpp's GPU backend.

### Phase 11 — x86 packed and tiled kernels

The x86_64 CPU path now includes:

- **8-row packed Q4_K/Q6_K decode** (`kernels::x86_packed`, layout selected
  automatically at load time on x86_64 AVX2/FMA hosts; AVX-512 VNNI kernels
  when available and AVX2 fallbacks otherwise). Meta scales/mins are
  pre-unpacked; batches are accumulated across super-blocks without per-block
  horizontal reductions. Microbenchmarks in `kernel-bench.log` are bit-exact
  to the scalar/raw references (`maxdiff=0`) on both EPYC 7763 AVX2-only and
  VNNI Xeon/EPYC runners.
- **16-token AVX-512 VNNI prefill tiles** (`x86_tiles`, Metadata-backed two-row
  shared-tile Q4_K and two-row shared-tile Q6_K kernels) plus **8-token AVX2
  prefill tiles** with shared activation loads for AVX2-only hosts.
- **AVX-512/AVX2 elementwise kernels** (`x86_ops`: dot, weighted sum, RMSNorm,
  SiLU/SwiGLU with accurate vector `exp`, softmax, residual add). Synthetic
  accuracy test `x86_ops_accuracy` reports max relative exp error `1.7e-7`,
  silu max abs `1.2e-7`, softmax `9.3e-10`, weighted sum `9.5e-7`, RMSNorm/dot
  exact against scalar on the VNNI runner. Full-model Auto-vs-scalar logits
  differ only by floating-point reordering (cosine 0.996–1.0; same top token),
  while the eight-token greedy text is byte-identical to the scalar backend.
- **Longer packed decode task chunks** (up to 2048 rows) for sequential
  streaming, and an AVX2-only fallback for non-VNNI hosts.

Results are preserved in
[`bench/results/hosted_qwen_phase11/`](bench/results/hosted_qwen_phase11/README.md)
with raw paired samples, metadata, tokenizer IDs, logits and smoke logs.
Summary at four threads, six alternating pairs (median tokens/s; Δ is paired
median rustllm − llama.cpp, 95% distribution-free CI):

| Model / hardware class | Prefill Δ | Decode Δ | Outcome |
|---|---:|---:|---|
| Qwen2.5-1.5B, Intel Xeon 8370C (VNNI, no AMX) | 90.23 vs 77.48 (+13.23 [11.51, 14.42]) | 27.87 vs 24.02 (+3.74 [3.02, 3.99]) | **rustllm wins 6/6 both** |
| Qwen2.5-1.5B, AMD EPYC 9V74 (VNNI) | 96.64 vs 94.74 (+1.66 [1.29, 3.14]) | 30.63 vs 34.72 (−4.08 [−7.31, −3.94]) | prefill wins 6/6; decode behind |
| Qwen2.5-1.5B, AMD EPYC 9V45 (VNNI) | 151.61 vs 173.51 (−21.07) | 36.38 vs 39.85 (−3.51) | behind both |
| Qwen2.5-1.5B, Intel Xeon 8573C (AMX) | 104.14 vs 182.48 (−78.38) | 25.55 vs 21.34 (+4.04 [3.81, 4.46]) | decode wins 6/6; AMX prefill ahead |
| Qwen2.5-3B, Intel Xeon 8370C (VNNI, no AMX) | 44.49 vs 37.67 (+6.59 [6.24, 9.67]) | 14.06 vs 12.61 (+1.42 [1.02, 1.67]) | **rustllm wins 6/6 both** |
| Qwen2.5-7B, AMD EPYC 7763 (AVX2 only) | 10.35 vs 13.07 (−2.70) | 5.50 vs 6.91 (−1.56) | AVX2 path behind ~20% |

Honest scope: this is a measured hardware-specific win, not universal
leadership. AMX-enabled Xeons let llama.cpp's `-DGGML_NATIVE=ON` build use AMX
for prefill; AVX2-only EPYC remains ~20% behind. On non-AMX VNNI Xeon 8370C
rustllm beats llama.cpp in both phases on 1.5B and 3B with all six pairs
winning; on EPYC 9V74 prefill also wins. See the results README for full
methodology, disclosures (rustllm prefill includes the final LM-head logits;
llama-bench uses separate synthetic workloads) and limitations.

### Phase 12 — AMX prefill, compact x86 decode, tile L1 staging

Phase 12 focuses on closing the remaining x86_64 gaps against llama.cpp:

- **AMX prefill** (`x86_amx`): inline `asm!` `ldtilecfg`/`tileloadd`/`tilezero`/`tdpbssd`/
  `tilestored` kernels gated on CPUID leaf-7 and Linux `arch_prctl` tile permission,
  with pre-expanded int8 Q4_K/Q6_K tiles, signed-16 minima folded via `vpdpwssd`,
  mixed Q4/Q6 staging, and TMUL groups pipelined against the AVX-512 scale pass.
- **Compact contiguous decode layouts** (`x86_packed`): 1152-byte Q4_K blocks
  (18×64 aligned) with BMI2 `pdep` scale/mins unpack; on AMD Zen 4/5 with
  AVX-512VL+VNNI, Q6_K uses a 1696-byte 32-byte-aligned layout with eight
  contiguous 192-byte chunks (qh/ql0/ql1) and reordered scale/d metadata so a single
  `vpshufd` per half expands scales; AVX2-only hosts use a split-half 1152-byte Q4_K
  layout and the compact Q6_K layout with a fused signed-16-bit bias table. General
  AVX-512 VNNI hosts retain the aligned 1728-byte Q6_K layout.
- **Prefill tiles** (`x86_tiles`): sixteen-token AVX-512 VNNI and eight-token AVX2
  tiles decode each raw weight block into a small L1 byte buffer and process four
  output rows per tile with memory-broadcast weights, halving activation loads.
- **Scheduling and cache hints**: balanced task chunks across the thread pool for both
  decode and packed tile prefill, early `madvise(MADV_HUGEPAGE)` before first touch of
  packed weights, lock-free thread-pool hot path, cached RoPE tables, parallel
  SwiGLU, and F16C KV dequant / fused attention heads.

Results are preserved in
[`bench/results/hosted_qwen_phase12/`](bench/results/hosted_qwen_phase12/README.md)
with raw paired samples, metadata, hardware flags, tokenizer IDs, logits and smoke
logs at commit `387727b`. Summary at four threads, six alternating pairs (median
tokens/s; Δ is paired median rustllm − llama.cpp):

| Model / hardware class | Prefill Δ [95% CI] | Decode Δ [95% CI] | Outcome |
|---|---:|---:|---|
| Qwen2.5-1.5B, AMD EPYC 9V74 (VNNI) | +25.98 [+25.17, +31.16] (6/6) | +1.28 [+0.66, +2.26] (6/6) | **rustllm wins both** |
| Qwen2.5-1.5B, AMD EPYC 9V45 (VNNI) | +1.71 [−5.15, +5.13] (5/6) | +2.35 [+1.26, +5.72] (6/6) | wins both, prefill CI crosses 0 |
| Qwen2.5-1.5B, Intel Xeon 6975P (AMX) | +11.54 [+6.59, +27.60] (6/6) | +12.22 [+11.49, +14.56] (6/6) | **rustllm wins both** |
| Qwen2.5-1.5B, Intel Xeon 8370C (VNNI, no AMX) | +3.83 [+1.74, +8.78] (6/6) | +3.84 [+3.67, +5.01] (6/6) | **rustllm wins both** |
| Qwen2.5-3B, AMD EPYC 9V74 (VNNI) | +13.76 [+12.83, +14.67] (6/6) | +1.30 [−0.13, +1.84] (5/6) | wins both |
| Qwen2.5-3B, AMD EPYC 9V45 (VNNI) | +1.40 [+0.41, +7.32] (6/6) | +0.82 [−0.26, +2.82] (4/6) | wins both, decode CI crosses 0 |
| Qwen2.5-3B, Intel Xeon 6975P (AMX) | +4.58 [+0.47, +7.70] (6/6) | +5.74 [+5.39, +6.15] (6/6) | **rustllm wins both** |
| Qwen2.5-3B, Intel Xeon 8370C (VNNI, no AMX) | +2.11 [+0.83, +3.37] (6/6) | +1.67 [+1.23, +2.24] (6/6) | **rustllm wins both** |
| Qwen2.5-7B, AMD EPYC 9V74 (VNNI) | +4.96 [+2.26, +5.07] (6/6) | +0.40 [+0.17, +1.04] (6/6) | **rustllm wins both** |
| Qwen2.5-7B, AMD EPYC 9V45 (VNNI) | −0.16 [−3.20, +2.90] (3/6) | +0.50 [−0.18, +1.19] (5/6) | prefill tied; decode positive |
| Qwen2.5-1.5B/3B/7B, AMD EPYC 7763 (AVX2 only) | −6.52 / −2.32 / −0.63 | −0.31 / +0.51 / +0.05 | decode near parity; AVX2 prefill still behind |

The x86_64 release binary measured **954,408 bytes** in these runs (<1,000,000 and
<960 KiB), local AArch64 Termux release is **758,272 bytes**, and default
`cargo tree -p rustllm-cli` contains zero GPU crates. All 14 listed runs pass scalar
logit parity (cosine 0.995–1.000, identical top token), byte-identical eight-token
greedy text, prompt tokenizer ID equality, and the non-ignored packed/prefill parity tests;
`zero_alloc`, `moe_zero_alloc`, and `speculative_zero_alloc` remain zero-allocation.
Honest scope: rustllm now beats llama.cpp in both phases on the measured EPYC 9V74,
AMX Xeon 6975P, and non-AMX Xeon 8370C rows and on EPYC 9V45 1.5B/3B, with 7B EPYC
9V45 prefill tied; the legacy AVX2-only EPYC 7763 decode path is near parity but its
AVX2 prefill remains 5–12% behind. These are hosted hardware-specific measurements,
not a universal leadership claim; full methodology, disclosures, byte/RSS data and
residual gaps are in the results README.

### Phase 14 — File-backed CPU weight streaming

Try `--no-repack` first. On Linux and Android, `--stream-weights` also releases
completed layers from the process mapping and disables the MoE heap cache.
It requires the complete GGUF on storage. The OS can retain file pages in
memory, so process RSS alone does not measure the total cost. `--max-ram`
guides planning; it does not impose a kernel memory limit.

For dense and MoE models, combining `--stream-weights` with `--max-ram` also
asks the OS to discard cached file pages for layers outside the estimated
budget. The planner selects whole layers in model order at startup, keeping
early layers hot while the explicit budget allows; the MoE heap cache stays
disabled in Stream mode. These hints can affect other processes reading the
same GGUF. Without an explicit budget, streaming only releases the process's
mappings.

In the [cold 7B trial](https://github.com/Sami001-OG/rustllm/actions/runs/52711506717),
both modes generated the same 16 tokens under a 4 GiB Linux cgroup with swap
disabled. Streaming cut process peak RSS from 3,954 to 590 MiB, but both
cgroups peaked near 3,969 MiB including file cache. Streaming read 62.2 GiB
instead of 34.0 GiB and took 161 seconds instead of 88. Use the manual
`large-model.yml` option `memory_benchmark=qwen2.5-7b-4gib` to reproduce
the [measurement](bench/results/phase14_memory/README.md).

In a [second cold trial on a Xeon 6975P-C](bench/results/phase14_memory/52720748676/README.md),
`--stream-weights --max-ram 4096` reduced peak memory including file cache
from 3,969 to 3,636 MiB versus `--no-repack` on the same host. Storage reads
fell from 34.46 to 14.48 GiB and wall time from 76.84 to 32.72 seconds for
the same 16 generated tokens. First-token latency increased from 7.63 to
8.97 seconds. This was one run per mode; llama-bench timed out, so that
trial has no llama.cpp result.

A [matched 4 GiB 7B run on AVX2-only EPYC 7763](bench/results/phase14_memory/52741967112/README.md)
completed all cases without OOM or swap. With `--stream-weights --max-ram 4096`,
rustllm produced greedy output bytes identical to llama.cpp's and matched the
shared prompt tokenizer IDs, peaked at **3,635 MiB**
including file cache versus 3,969 MiB, read **14.473 GiB** versus 18.051 GiB,
and finished in **41.164 s** versus 47.774 s (decode 0.5 versus 0.46 tok/s).
That earlier trial compared text bytes, not independent sampled-ID traces; the
M01 trace harness below adds separate prompt-ID, sampled-ID, length, EOG and
byte comparisons for new runs.
llama.cpp remained faster at prefill/TTFT (5.496 versus ~2.0 tok/s; 3.822
versus 10.311 s). This is one cold run per mode on a shared host; llama.cpp
process VmHWM was not captured.

In the [cold 2 GiB OLMoE-1B-7B trial](bench/results/phase14_olmoe/52740895420/README.md)
on EPYC 9V74, `--stream-weights --moe-cache-mb 0` and the matched pinned
llama.cpp helper both ran the same five prompt token IDs and eight greedy
tokens to completion without OOM or swap. Rustllm produced greedy text
byte-identical to llama.cpp's (that historical run did not capture independent
sampled-ID traces from both engines), used **142.9 MiB** process VmHWM, read **3.062 GiB**
from storage versus 6.979 GiB, finished in **7.735 s** versus 18.077 s, and
decoded **2.4 tok/s** versus 1.728 tok/s. Its prefill/TTFT was slower
(4.724 s versus 3.767 s). Both cgroups peaked near 1,921 MiB including file
cache, and llama.cpp process VmHWM was not captured. This is one cold run on
one shared host, not a universal throughput claim.

In a [separate paired 2 GiB OLMoE run on Xeon 8573C](bench/results/phase15_olmoe/52745854114/README.md),
unbudgeted streaming still decoded fastest (1.4 tok/s, 3.073 GiB reads,
13.277 s) versus matched llama.cpp (1.032 tok/s, 6.985 GiB reads, 30.227 s).
Adding `--stream-weights --max-ram 2048` extended whole-layer adaptive file
cache to MoE and lowered total cgroup peak to **1,039 MiB** with zero
`memory.high` reclaim events, but increased reads to 4.996 GiB, wall time to
21.618 s, and reduced decode to 0.5 tok/s. The explicit budget trades speed
for a lower actual memory footprint; it is optional.

In an [opt-in hard 1 GiB OLMoE gate](bench/results/phase16_olmoe_1gib/52755394324/README.md),
the 4.21 GB model completed with exact baseline/llama.cpp output, zero swap
and zero OOM. The budgeted run peaked at **479 MiB including file cache**
(142 MiB process VmHWM), read 5.967 GiB and took 26.104 s (0.4 tok/s decode);
matched llama.cpp took 41.705 s, read 9.608 GiB and decoded 0.445 tok/s.
Unbudgeted streaming took 19.680 s at 0.6 tok/s with a 897 MiB cgroup peak.
These are single cold runs on a shared Xeon 8573C host.

`bench/memory_limit.py --profile olmoe` also runs a fourth cold capped CLI
comparison with `--stream-weights --max-ram 2048 --moe-cache-mb 0` alongside
the no-repack baseline, unbudgeted stream, bench, logits and matched llama.cpp
helper. The gate requires exact greedy text and generated-count parity, zero
MoE heap cache on all three CLI runs, and the same per-run cgroup checks
(strict `memory.peak <= 2 GiB`, zero swap, no OOM, zero cold resident pages,
positive storage read and positive wall time). Qwen's 4 GiB profile and its
`--max-ram 4096` behavior are unchanged.

`bench/memory_limit.py --profile olmoe-1gib` applies the same pinned OLMoE
model, exact prompt workload and case set under a hard 1 GiB cap
(`memory.max=1073741824`, `memory.high=896 MiB`, `memory.swap.max=0`) with the
required fourth CLI run budgeted at
`--stream-weights --max-ram 1024 --moe-cache-mb 0`. It reuses the pinned
OLMoE-1B-7B fetch digest/size and requires zero MoE heap cache on all three CLI
runs and bench, exact greedy/logits parity, cold eviction, positive storage
reads, zero swap/OOM and strict `memory.peak <= 1 GiB` for every required run.
The budgeted rustllm run is a strict gate member, so a planner fit rejection or
budget-run failure fails the gate honestly; matched `llama-run` failures/OOMs
under the cap are still recorded without failing the gate by themselves.
Select `memory_benchmark=olmoe-1gib` in `large-model.yml` to run this profile;
the workflow maps it to the existing `olmoe-2gib` pinned fetch (same SHA-256
and byte size) and passes `--profile olmoe-1gib`.

The `memory-limit` workflow job now uses a matched real-prompt CPU llama.cpp
case in place of synthetic `llama-bench`: it builds pinned llama.cpp shared
libraries and the [`tools/llama_run.cpp`](tools/llama_run.cpp) helper with
`tools/build_llama_run.sh`, then passes `--llama-run` to
`bench/memory_limit.py`. For each profile the helper consumes the exact
`rustllm tokenize --ids-only` IDs, `--n-gen` equal to the profile decode
count (16 Qwen / 8 OLMoE), 4 threads and the profile context size, and runs
in the same fresh cold cgroup v2 with a hard cap and swap disabled. The
harness validates JSON metadata, prompt IDs, generated count and EOG
semantics, and byte parity with `rustllm run` stdout after stripping at most
one trailing CLI newline, and reports cgroup peak, storage reads, wall time
and throughput. A helper OOM or failure under the cap is recorded honestly
without failing the run by itself; malformed or mismatched helper output
fails the benchmark. `--llama-bench` remains supported as an optional
synthetic comparison and is still built for the standard compare job.

Memory profiles build the CLI with the opt-in `bench-trace` feature and pass
`--token-trace PATH` for each baseline/stream/budget run. The CLI writes the
actual sampled token IDs (plus prompt IDs, lengths, EOG token/reason) to JSON;
the harness validates each trace and compares prompt IDs, generated IDs,
lengths, EOG/stop reason and output bytes separately against both the other
rustllm run and the matched llama.cpp helper. Different sampled-ID sequences
that happen to decode to identical bytes are flagged as failures. The traces
are disabled in the default build, so default stdout and CPU binary size stay
unchanged. `rustllm plan` is also logged outside the measured cgroup before
cold eviction, and reports distinguish post-load TTFT from load-inclusive
first-token latency (the historical single-run measurements above did not yet
separate or record all of these fields).

### Phase 13 — Hosted CPU results (`b65b220`)

On EPYC 9V74 with VNNI, rustllm beat llama.cpp in all 18 prefill pairs across three
four-thread Qwen2.5 Q4_K_M runs. Median paired gains were +19.07 and +19.95 tok/s for
1.5B (512 prompt / 64 decode tokens) and +18.37 tok/s for 3B (128/64).
Decode gains were smaller (+0.65, +0.82 and +0.24 tok/s); all three 95% intervals
included zero. Peak RSS was higher for rustllm. The x86_64 CLI was **955,928 bytes**.

All three runs matched prompt tokenizer IDs and produced exact auto/scalar logits and identical
eight-token greedy text on the full prompt (historical runs did not capture independent sampled-ID traces). Earlier `9af37fa` runs on AVX2-only EPYC
7763 trailed in both phases. Shared runners and llama-bench's separate synthetic workloads
limit comparisons. See [raw data, CPU flags and failed checks](bench/results/hosted_qwen_phase13/README.md).

### Phase 9 — Paired CPU benchmark matrix

Build both Rust binaries and install `llama-bench` with JSON samples and
`-d` support. From the repo root with Python 3.10+:

```bash
cargo build --release --bin rustllm --bin rustllm-bench
python3 bench/matrix.py -m models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  --threads 2 4 --decode-tokens 32 64 --repeat 10 -o bench/results/my-run
```

Pass additional GGUF paths after `-m`, repeat `--prompt` for multiple prompts,
or set `--bin-dir` and `--llama-bench` for other installations. Use a **new**
output directory. Rerun the same command with `--resume` after interruption:
completed cases are reused when the manifest matches, and the interrupted
case starts over. The manifest includes model, sidecar, executable and script
hashes, but not all dynamically loaded libraries. Early EOS stops the matrix
rather than silently comparing shorter generations. Reports contain prompt
text and local paths. `python3 bench/test_paired_stats.py` checks the statistics.

**Android results:** [40-pair sweep](bench/results/phase9_android/report.md)
and [48-pair four-thread confirmation](bench/results/phase9_confirm/report.md)
on MT6785V/CD, rustllm `b04664d`, Termux llama-cpp 1.2.0 (verified separately
with `llama-bench --version`). Both used `taskset f0` (CPUs 4–7 on this
phone) and `--prompt 'The first 100 prime numbers are 2, 3, 5, 7,'`.
The sweep used Qwen then SmolLM2 at 2 and 4 threads, 32 steps and 10 pairs
per case. Its decode intervals all included zero. The confirmation reversed
model order, used 4 threads and 64 steps, and collected 24 pairs per model.
Median paired decode gains were **+12.47 tok/s** for SmolLM2-135M and
**+2.39 tok/s** for Qwen2.5-0.5B. These are forward-pass comparisons: the
reference uses synthetic tokens with matching counts and starting depth,
not identical token sequences. Thermal drift and engine-specific warmups
limit generalization. The CPU mask is device-specific.

### Phase 7 — Profiling, multi-engine benchmark, mobile packaging

**Benchmark driver** (`bench/benchmark.py`):
- Auto-detects `rustllm`, llama.cpp (`llama-bench` adapter), and probes for
  Candle, ONNX Runtime, MNN, ExecuTorch and MLC-LLM. Missing engines are skipped
  cleanly with install/export instructions in the report.
- Measures identical models/prompts/token counts/threads; reports TTFT,
  prefill tok/s, decode tok/s, decode ms/token, peak RSS, runtime footprint,
  minor/major page faults, SIMD level and KV cache type. Outputs
  `bench/results/benchmark_report.md` and `.json`.

**Latest measured results** (2 performance cores, raw prompt 8 tokens, decode
32 tokens, ctx 2048, repeat 3, greedy; Android aarch64, 2× Cortex-A76 +
6× Cortex-A55; llama.cpp 1.2.0 via `llama-bench`):

| Engine | Model | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak RSS (MiB) | Runtime footprint (MB) |
|---|---|---:|---:|---:|---:|---:|
| rustllm | SmolLM2-135M-Instruct Q4_K_M | **57.7** | **138.9** | 71.7 | **178.1** | **0.72** |
| llama.cpp | SmolLM2-135M-Instruct Q4_K_M | 83.7 | 114.6 | **72.1** | 186.4 | 12.18 |
| llama.cpp | Qwen2.5-0.5B-Instruct Q4_K_M | 318.8 | 30.0 | 19.3 | 700.8 | 12.18 |
| rustllm | Qwen2.5-0.5B-Instruct Q4_K_M | **182.1** | **44.0** | **22.5** | **627.8** | **0.72** |

- Ratios (`rustllm/llama.cpp`): SmolLM2 TTFT 0.69×, prefill 1.21×, decode
  0.99×, RSS 0.96×; Qwen2.5 TTFT 0.57×, prefill 1.47×, decode 1.17×,
  RSS 0.90×; footprint 0.06× for both.
- Paired same-session A/B with `--no-repack` on Qwen2.5-0.5B measured
  **17.93 vs 16.35** and **19.94 vs 18.96 tok/s** decode (~5–9% gain from
  packing), with RSS **628 vs 392 MiB** and load time ~+0.3–1.2 s. SmolLM2 RSS
  is 178.1 MiB with packing vs ~109 MiB unpacked.
- Engine order alternates per model (`--order auto`) because the second
  benchmark on a hot phone runs slower; thermal throttling can swing
  throughput ±10–40%, and earlier runs had llama.cpp decode ahead by up to
  ~12% (SmolLM2) and ~24% (Qwen2.5) before repacking. Treat decode ratios as
  thermal-sensitive; TTFT/footprint wins are robust and RSS depends on whether
  default weight packing is enabled.
- rustllm runtime footprint: 0.73 MB stripped binary (LTO, no shared libs; measured 0.72 MB in the benchmark run before the offline pack/external-runner additions);
  llama.cpp footprint: launcher + libllama / libllama-common /
  libllama-bench-impl / libggml / libggml-base + the CPU backend library
  actually loaded (verified via `/proc/<pid>/maps`) = 12.18 MB.
- llama.cpp TTFT is estimated from `llama-bench` prefill/decode throughput
  (`prompt_tokens/prefill + 1/decode`) because `llama-bench` emits no wall TTFT.
- Results are recorded in `bench/results/benchmark_results.json` with device,
  date, repeat count and raw values.

**Optimization loop findings:**
- Stage profiling showed matvec/matmul projections account for >95% of decode
  time; attention and elementwise ops are <1 ms/token at short context.
- Biggest wins came from (in order): removing a 64 KB per-task dequant stack
  frame from the matmul worker closure (~2–3× speedup), multi-row GEMV kernels
  for legacy quants, larger row chunks for two-thread jobs (fewer task dispatch
  overheads), pinning workers to performance cores on big.LITTLE (eliminated
  30 ↔ 65 tok/s run-to-run placement variance), hardware `FCVTL` for F16
  scales/KV dequantization, and fused `fma` accumulation.
- Follow-up wins: 2×4-token GEMM tiles for prefill (~+30% on Qwen prefill in
  comparable runs, plus much lower TTFT), radix top-p cutoff (removes ~9 ms/token
  when `top_k=0`), contiguous row chunking, calloc-style lazy preallocation
  (restores minimal peak RSS after a `resize`-based fallible allocator briefly
  faulted the whole KV cache), and vectorized Q8_0 dequantization.
- Built-in `rustllm-bench` reports minor/major page-fault deltas, VmHWM,
  KV/scratch bytes, load/engine-init latency and binary size for further tuning.

**Mobile packaging:**
- **Android NDK** (`scripts/build-android.sh`): NDK clang toolchain wiring for
  `aarch64-linux-android` (API 24), optional `--uniffi` cdylib/staticlib.
- **iOS** (`scripts/build-ios.sh`): `aarch64-apple-ios` build with Xcode SDK
  flags and Swift binding generation (requires macOS/Xcode).
- **UniFFI** (`--features uniffi`, `scripts/generate-bindings.sh`): exposes a
  thread-safe `MobileLlm` object (`new`, `generate`, `generate_streaming`,
  `generate_with_options`, `generate_streaming_with_options`, `tokenize`,
  `decode`, `apply_chat_template`, `vocab_size`, `eos_token_ids`), the
  `SamplingOptions` record, `default_sampling_options`, and the
  `TokenCallback` foreign trait. Built on-device; Kotlin + Swift bindings
  (including streaming and sampling options) are generated under `bindings/`.
  UniFFI is optional and adds `uniffi 0.33` dependencies only when the feature
  is enabled.

## Tests

```bash
cargo test --workspace --release
```

Covers: GGUF parsing/alignment/bounds/overlap/header-count/zero-copy views
(9 synthetic tests), quant dequant + SIMD-vs-scalar dot/matvec parity across
Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K plus dequant-fallback matvec for
Q2_K/Q3_K/IQ4_XS (including 4-row GEMV, 2×4-token batch GEMM for batches
1–12 and multi-threaded matmul), cache-optimal packed
Q4_K/Q5_0/Q6_K matvec parity across backends and full-model packed-vs-unpacked
decode logits, operator SIMD-vs-scalar parity (RMSNorm, SiLU/SwiGLU, RoPE
layouts, Softmax, weighted sum), ternary packing and NEON-vs-scalar GEMV,
thread-pool mixed-width stress, KV cache append/dequant for F16 and Q8_0
(incl. per-channel K outlier isolation), RoPE frequency-factor and YaRN
scaling tables, sampler behaviour (greedy/temperature/top-k/min-p/radix top-p
and history penalties), tokenizer pre-tokenizers/Unicode/round-trips + heap-BPE
equivalence, real-model tokenizer oracle tests (Qwen2.5, optional SmolLM2 /
Llama-3.2), zero-allocation decode proof (including penalized sampling),
prefill-vs-decode attention parity, offline pack-sidecar round-trip/fallback
(all five packable types incl. TQ1_0/TQ2_0), synthetic low-bit GGUF fixtures
(TQ1_0/TQ2_0/Q2_K/Q3_K/IQ4_XS views + scalar/SIMD dequant parity), tiny
ternary forward-pass parity (Auto/Scalar/F32 reference), synthetic MoE GGUF
forward parity for Qwen2-MoE shared experts, Qwen3-MoE QK-norm/top-k
renormalization and OLMoE full-projection QK-norm (Auto/Scalar/F32 reference),
group-limited routing, deterministic router-hot-cache hit/miss/eviction/
streaming/prefetch statistics, zero-allocation MoE prefill/decode/sampling in
cached and streaming modes, metadata array/gating/group-routing parsing,
memory-planner budget/layout/GPU-projection/MoE-capacity/draft-model tests,
and CLI stop-stream tests. Speculative coverage adds: KV `truncate` exactness
across F16 and Q8_0 32-token group boundaries (`kv_cache` unit test +
engine-level exact logits), synthetic dense and Qwen2-MoE-target/dense-draft
greedy parity for F16/Q8_0 KV, n-gram and draft-model greedy parity (including
history-penalized greedy), stochastic
verification chi-squared/TVD distribution test (30k trials, TVD < 0.015,
chi2 < 35), `speculative_zero_alloc` (0 allocations across draft, verify,
forced rejection, rollback and stochastic sampling), `moe_zero_alloc` with
1 and 2 threads, MoE parallel-decode parity (`parallel_decode_experts_matches_sequential_threads`),
and conditional real-model greedy parity on Qwen2.5-0.5B and transient
SmolLM2-135M. GPU coverage adds: default-build structural shader/PTX validation
for all three GPU crates (including clang NVPTX recompilation of CUDA source),
Vulkan WGSL entry-point + binding-layout validation (14 entries vs host
pipelines), CUDA PTX header/brace/entry-point validation and graceful
no-driver `CudaDevice::new` typed-error test, Metal MSL entry-point/buffer-
binding tests, and an ignored `gpu_parity` integration test in each GPU crate
(synthetic GGUF dense F32 + Q8_0 embedding + F16 KV cache + hybrid 1-of-2 GPU
layer split, asserting cosine >= 0.9999 and max_abs < 1e-4 vs CPU scalar).
Vulkan runtime/feature tests pass on lavapipe (SPIR-V + quant/vector/
FlashAttention parity; `gpu_parity` cosine **1.0000000**, max_abs **0.000002**),
while CUDA/Metal ignored parity tests compile and skip without hardware. On
this AArch64 phone **100 tests pass** in `cargo test --workspace --release`
(plus **4 Vulkan feature lib tests** + ignored `gpu_parity` on lavapipe);
clippy is clean for host, x86_64-linux-musl, aarch64-apple-darwin, and
x86_64-pc-windows-msvc cross checks and for compiled-in GPU features. Default
stripped CPU binary sizes are **743,200 bytes** (AArch64 Android/Termux) and
**586,088 bytes** (`x86_64-unknown-linux-musl` with `-Z build-std=std
-Z build-std-features=panic-unwind`), both <1,000,000 and well within target
thresholds; release/CI native sizes are **840,432/840,440 bytes** (Linux
x86_64), **791,384 bytes** (Linux arm64 release), **752,184 bytes** (Android
NDK arm64), **629,248 bytes** (Windows x86_64), and **766,720 bytes** (macOS
arm64). The `v0.2.0` GitHub Release contains all 12 archives + verified
`SHA256SUMS.txt`. Real-model speculative benchmarks and exact parity checks are
recorded in `bench/results/speculative.md` / `.json`; GPU verification details
are in `bench/results/gpu_backends.md`; CI/release workflows and their local
validation are logged in `GAPS.md`. Earlier native x86_64 Linux verification
(85 tests, 939,760-byte binary before Phase 4 additions, real OLMoE
parity/benchmark) remains under `bench/results/olmoe_*`; see `GAPS.md` for the
honest x86 runtime/benchmark status of the new raw kernels.

## Supported models / limitations

See [`GAPS.md`](GAPS.md) for the complete audit register (fixed items, evidence,
and open gaps with next steps). Highlights:

- Architectures: `llama` (Llama, Llama-3.x, SmolLM2, Mistral/Mixtral GGUF via
  `llama` prefix), `mixtral`, `qwen2` (Qwen2/2.5), `qwen3`, `qwen2moe`,
  `qwen3moe`, and `olmoe`. MoE support covers standard top-k routed experts,
  one sigmoid-gated shared expert (Qwen2-MoE), softmax/sigmoid gating, top-k
  renorm/scale metadata, DeepSeek-V3-style group-limited routing, grouped
  batched expert prefill, and QK RMSNorm (per-head for Qwen3, full-projection
  for OLMoE). Not supported: multiple shared experts (`expert_shared_count >
  1`), DeepSeek/Qwen3-Next/Llama-4 variants, Gemma/SmolLM3, and architecture-
  specific attention variants beyond GQA + RoPE. RoPE scaling: none, linear,
  YaRN (factor/orig-ctx/beta/ext/attn factors), and Llama-3 smooth scaling via
  `rope_freqs.weight`.
- Lossless speculative decoding: adaptive n-gram self-speculation is on by default in `rustllm run` (gated on measured acceptance; disable with `--no-speculate-ngram`, force with `--speculate-ngram`); n-gram self-speculation (`--speculate-ngram`,
  zero extra model RAM, pre-allocated ring/index) and draft-model speculation
  (`--draft-model`, `--draft-k auto|1..8`, requires compatible tokenizer/vocab,
  plan accounts for draft RAM). Greedy `--temp 0` output is bit-identical to
  target-only decoding; stochastic (`--temp > 0`) uses exact Leviathan/Chen
  rejection sampling. Measured on the AArch64 phone, n-gram mode speeds up
  repetitive Qwen2.5-0.5B decode ~1.9x; draft-model mode is lossless and reaches
  3.00x–6.00x target-step reduction but is wall-clock slower on ARM64 because
  K-token verification still uses per-token compute on this target (x86 zero-copy
  raw Q4_K/Q6_K/Q5_0/Q8_0 kernels add weight-stationary 4-token GEMM for x86).
  See `bench/results/speculative.md` and `GAPS.md`.
- GPU backends & hybrid offload: feature-gated `vulkan` (ash + naga WGSL ->
  SPIR-V), `cuda` (cudarc dynamic driver loading + embedded PTX), and
  `metal` (objc2-metal + MSL, unified memory) execute layers `0..gpu_layers`
  on the GPU while remaining layers run on CPU SIMD. GPU kernels natively
  cover F32, Q4_K, Q6_K, Q8_0, TQ1_0 and TQ2_0; other weight formats and
  unsupported ops fall back losslessly to the CPU path. Missing drivers/devices
  fail dynamically (no linker dependency on libcuda/libvulkan), log a single
  fallback reason, and run on CPU unless `--gpu-strict` is passed; `--gpu-layers
  off` forces pure CPU without probing. The GPU KV mirror matches F16 KV
  precision; `--kv-cache q8_0` keeps pinned-layer attention on the CPU Q8_0
  path for exact parity. Vulkan is runtime verified on lavapipe software
  Vulkan; CUDA and Metal are compile/clippy/PTX/MSL validated with
  hardware-gated `gpu_parity` tests (not executed on real NVIDIA/Apple GPUs
  here). See `bench/results/gpu_backends.md` and `GAPS.md`.
- GGUF v3 only. Runnable weight types: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, Q4_K, Q5_K, Q6_K, TQ1_0, TQ2_0, Q2_K, Q3_K, IQ4_XS, BF16, Q8_K.
  Q2_K/Q3_K/IQ4_XS/BF16/Q8_K execute through a sequential dequantize-row +
  FP32-dot fallback (correct, slower than native integer dot kernels).
  IQ2/IQ3/IQ4_NL/IQ1/IQ2_S/IQ3_S are not supported. Q4_1/Q5_1 have NEON
  dotprod dots (scalar fallback) but no 4-row GEMV/packed layout.
- Q8_0 KV cache requires `head_dim % 32 == 0` for the per-token V blocks; F16
  KV has no such restriction. With per-channel K groups + per-token V, Q8_0 KV
  logits on Qwen2.5-0.5B are 0.9993 / 0.9992 cosine vs canonical llama.cpp
  (argmax matches) at the same ~3.8× smaller size than FP32 / ~2.1× smaller
  than F16; F16 remains default.
- Default load-time weight repacking (Q4_K/Q6_K/Q5_0 on AArch64, Q4_K on
  x86_64) increases RSS (Qwen2.5 ~392→628 MiB) and load time (~+0.3–1.2 s);
  `--no-repack` disables it for strict zero-copy/lower RSS, and the offline
  `rustllm pack` sidecar (auto-mmapped, ~235 MiB on disk for Qwen2.5) delivers
  fast packed decode at ~397 MiB RSS instead. Prefill and F32-dequant still
  read original GGUF rows; sidecar mode page-faults raw/packed sets between
  prefills. x86_64 AVX2 packed Q4_K/TQ1_0/TQ2_0 kernels were executed natively
  on this x86_64 host (AVX-512 VNNI kernels remain compile-only here because
  the CPU has AVX-512F/BW but not AVX-512VNNI); Q5_0/Q6_K packed kernels are
  AArch64-only (they stay zero-copy on x86_64).
- MoE is validated on synthetic Qwen2-MoE/Qwen3-MoE/OLMoE fixtures and a real
  transient 4.21 GB OLMoE-1B-7B Q4_K_M GGUF: canonical logit parity
  (`bench/results/olmoe_parity.*`), head-to-head llama.cpp benchmark
  (`bench/results/olmoe_benchmark.*`, `olmoe_benchmark_repeat3.*`), and native
  x86_64 execution of `moe`, `moe_zero_alloc`, `lowbit`, `rustllm-kernels` and
  the full workspace suite (AVX2 active, no AVX-512 VNNI). Prefetch uses a
  background worker thread issuing `MADV_WILLNEED` on Unix (deduplicated per
  chunk), with synchronous fallback when the queue is full or on non-Unix
  targets. Qwen2-MoE shared experts >1 are rejected explicitly.
- Big.LITTLE pinning is Linux/Android-specific and disabled on homogeneous
  CPUs, other OSes, and unit tests. Default threads = performance-core count
  (2 on the test device); `-t` overrides.
- i8mm kernels (`usdot` inline asm) are compile-verified only; the test device
  (Cortex-A76/A55) lacks i8mm. Runtime dispatch requires both `i8mm` and
  `dotprod`; otherwise dotprod or scalar paths are used.
- Long-context decode still materializes F32 KV per head/layer and has no
  FlashAttention/online-softmax fused GQA kernel; decode slows noticeably at
  648+ token contexts (see GAPS.md). Default context 2048 works correctly.
- External engines (Candle, ONNX Runtime, MNN, ExecuTorch, MLC-LLM) are
  auto-detected; if not installed they are reported as skipped with setup
  instructions. They can be executed via the generic env-runner JSON protocol
  (`CANDLE_RUNNER`, `ONNX_RUNNER`, `MNN_RUNNER`, `EXECUTORCH_RUNNER`,
  `MLC_RUNNER`; see `bench/benchmark.py`). No real external engine is installed
  here; the adapter was exercised with a mock runner only.
- Sampling exposes min-p and repetition/presence/frequency penalties (distinct
  tokens once for repetition, frequency per occurrence); typical/XTC/DRY and
  grammar constraints are not implemented. Chat templates are built-in
  ChatML/Llama-3 formatting (no Jinja evaluator).
- Upgrade Phase 1 memory probes for Windows (`GlobalMemoryStatusEx`) and macOS
  (`sysctl`/`vm_stat`) are implemented behind `cfg`, compile-checked for their
  targets, and guarded by CI; only the Linux/Android `/proc/meminfo` path has
  been executed on real hardware locally. GPU layer pinning in `rustllm plan`
  is implemented with the Phase 5 backends and locally verified via lavapipe;
  real GPU hardware verification remains pending.
- `tools/llama_dump.cpp` (intermediate tensor dumper via ggml eval callback) is
  included for debugging parity layer by layer.

## License

MIT
