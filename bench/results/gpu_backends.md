# Phase 5 GPU backends & hybrid offload verification

Environment: AArch64 Android/Termux phone (MT6785V/CD, 5.6 GiB RAM, no NVIDIA GPU, no Apple/Metal device). Native CUDA/Metal execution is impossible here; Vulkan was executed on Mesa **lavapipe/llvmpipe** software Vulkan 1.4 (`VK_ICD_FILENAMES=.../lvp_icd.aarch64.json`).

## Workspace / feature gating

| Crate | Feature | Target gate | Runtime deps / loading | Local validation |
|---|---|---|---|---|
| `crates/gpu-vulkan` | `vulkan` | Linux, Android, Windows | `ash` dynamic loader + pure-Rust `naga` WGSL->SPIR-V | **Executed** on lavapipe: 14 SPIR-V entry points validate; quant GEMM (F32/Q4_K/Q6_K/Q8_0/TQ1_0/TQ2_0), RMSNorm, RoPE (adjacent+NeoX), SwiGLU, Softmax, residual/axpy/dot, online FlashAttention parity tests pass; CLI hybrid run on Qwen2.5-0.5B with 1 pinned layer matches CPU greedy output (`Paris. It is the largest city in`, 8 tokens). |
| `crates/gpu-cuda` | `cuda` | Linux, Windows (x86_64/ARM64) | `cudarc` 0.19.10 with `dynamic-loading` (driver dlopen only) + embedded PTX; 15 custom PTX kernels including Q8_0 DP4A warp GEMV | `cargo check`/`clippy -D warnings` clean for `x86_64-unknown-linux-musl` (build-std); embedded PTX structurally validated and `kernels.cu` recompiles via clang NVPTX in default tests; parity tests compile and skip without NVIDIA driver. |
| `crates/gpu-metal` | `metal` | macOS, iOS | `objc2-metal` + `MTLStorageModeShared` unified buffers; MSL shaders (WGSL-verified kernels lowered by pure-Rust naga into committed `.metal` sources + optional simdgroup_matrix micro-kernel) | `cargo check`/`clippy -D warnings` clean for `aarch64-apple-darwin` (build-std), including the full Apple workspace; parity tests compile and skip without a Metal device; MSL structural validation runs in default tests. |

Default `cargo tree -p rustllm-cli` contains none of `ash`, `naga`, `cudarc`, `objc2*`, or the GPU crates; default CPU stripped binary stays **< 1,000,000 bytes** (sizes below).

## Vulkan backend parity on lavapipe (software Vulkan)

`cargo test -p rustllm-gpu-vulkan --features vulkan` (with lavapipe ICD env) — all tests pass:

- Device: `llvmpipe (LLVM 21.1.8, 128 bits)`, 5,591 MiB reported.
- SPIR-V: all 14 compute entry points (`matmul_f32/q4_k/q6_k/q8_0/tq1_0/tq2_0`, `rmsnorm`, `rope`, `swiglu`, `softmax`, `add_residual`, `axpy`, `dot`, `flash_attn`) validate through naga and emit valid SPIR-V (`0x07230203`).
- Quantized dequant-GEMV/GEMM (batch=2, 3x256 weights, plus F32) vs **CPU scalar `Backend`** (`rustllm_kernels::matmul_multi` with `KernelBackend::Scalar`), cosine / max_abs:

| Type | Cosine | Max abs |
|---|---:|---:|
| F32 | 1.0000000 | 0.00000 |
| Q8_0 | 0.9999985 | 0.02454 |
| Q4_K | 0.9999715 | 0.25153 |
| Q6_K | 0.9999959 | 0.06989 |
| TQ1_0 | 0.9999931 | 0.00107 |
| TQ2_0 | 0.9999959 | 0.00112 |

  All exceed the required cosine >= 0.9999 gate. (Max-abs Q4_K difference comes from comparing GPU F32 dequantized weights against the CPU's Q8_K-quantized activation dot path; GPU vs pure F32 dequant reference passes max_abs <= 2e-3 for all formats.)
- Vector ops parity vs scalar reference passes: RMSNorm, SwiGLU, Softmax, add_residual, axpy, dot, RoPE adjacent & NeoX.
- Online FlashAttention GQA causal parity over a 4-token F32 GPU KV mirror (2 decode chunks) passes (`cosine >= 0.9999`, `max_abs <= 1e-4`).
- CLI hybrid (`rustllm run --gpu-layers 1 --no-repack --temp 0 -n 8`) on local Qwen2.5-0.5B Q4_K_M on lavapipe matches CPU (`--gpu-layers off`) output byte-for-byte; prefill 1767.4 ms / decode 4.5 tok/s (software Vulkan, not a hardware performance result), VmHWM 471 MiB. `rustllm plan --gpu-layers auto` reports Vulkan active and pins 24/24 layers on the 5.6 GiB lavapipe device.

## CUDA backend validation (no NVIDIA GPU locally)

- Custom kernels in `crates/gpu-cuda/cuda/kernels.cu`, compiled to `crates/gpu-cuda/cuda/kernels.ptx` with clang 21 LLVM NVPTX (`sm_70`): 15 entry points; includes 4-token weight-stationary warp reduction dequant-GEMV/GEMM for Q4_K/Q6_K/Q8_0/TQ1_0/TQ2_0/F32, a real `dp4a.s32.s32` warp-level Q8_0 GEMV with on-the-fly Q8_0 activation quantization, fused RMSNorm, RoPE, SwiGLU, Softmax, residual/axpy/dot, and online FlashAttention.
- Default tests validate PTX structure + recompile `kernels.cu` with clang NVPTX; `cuda_device_parity_against_cpu_scalar_reference` compiles for Linux/Windows and skips gracefully if no CUDA driver/device, covering all 6 GEMM types, vector ops, RoPE and FlashAttention against CPU references on real NVIDIA hardware.

## Metal backend validation (no Apple device locally)

- `crates/gpu-metal/shaders/{matmul,ops,attention}.metal` are validated MSL translations (via pure-Rust naga) of the same WGSL kernels verified on Vulkan; `simdgroup.metal` provides the 8x8 F32 `simdgroup_matrix` micro-kernel.
- Host uses `MTLStorageModeShared` unified buffers directly (CPU contents pointers are the same allocation the GPU reads/writes; no separate VRAM staging copy), plus `newBufferWithBytesNoCopy` zero-copy wrapping for page-aligned model slices; preallocates staging/KV buffers in `prepare`.
- `cargo clippy -D warnings` clean for `aarch64-apple-darwin` workspace; `metal_device_parity_against_cpu_scalar_reference` compiles and executes on macOS/iOS hardware (skips if no Metal device).

## Default CPU binary guard

- Default stripped `rustllm` CPU-only build: **899,704 bytes** (AArch64), **809,480 bytes** (x86_64-unknown-linux-musl cross build) — both strictly < 1,000,000 bytes.
- Default workspace tests: **99 passed**; Vulkan feature runtime tests: **3 passed** on lavapipe.
- Default `cargo tree -p rustllm-cli` contains no GPU backend crates or ash/naga/cudarc/objc2 dependencies.
