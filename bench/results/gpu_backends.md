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

- Current size-optimized default stripped `rustllm` CPU-only build (`opt-level = "s"`): **743,200 bytes** (AArch64 Android/Termux), **586,088 bytes** (`x86_64-unknown-linux-musl` cross build with build-std), **840,440 bytes** (native Linux x86_64 glibc, CI), **629,248 bytes** (Windows x86_64, CI), **766,720 bytes** (macOS arm64, CI), **752,184 bytes** (Android NDK arm64, CI) — all strictly < 1,000,000 bytes and within <=920 KB AArch64 / <=960 KB x86_64 targets.
- Default workspace tests: **100 passed**; Vulkan feature suite: **4 lib tests passed** on lavapipe plus ignored `gpu_parity` passed.
- Default `cargo tree -p rustllm-cli` (normal and full edges) contains no GPU backend crates or ash/naga/cudarc/objc2 dependencies; default/Vulkan binary `readelf -d` NEEDED entries are only `libdl/libm/libc` (no `libvulkan`/`libcuda` static link).

## Phase 6–7 hardening update

- **Typed GPU probing + graceful fallback:** `probe_device_memory()` returns `Result<GpuMemoryInfo, CoreError>` in all three GPU crates; CLI logs one line and falls back to CPU, `--gpu-strict` exits 2 instead, `--gpu-layers off` skips probing (0 stderr). CUDA pre-flights `cuda`/`nvcuda` driver library candidates with `libloading` before `cudarc`, avoiding its internal panic when no driver is installed. Force-missing-ICD check on lavapipe build: exit 0 + one fallback line; `--gpu-strict`: exit 2; off: 0 stderr bytes.
- **Headless validation:** Vulkan test asserts 14 compute entry points and descriptor bindings match host layout (`0,1,2,7` matmul/ops; `0,1,2,3,7` attention); CUDA test asserts PTX headers, unique 15 host entry names, balanced bodies + `ret;` and add a clean no-driver `CudaDevice::new` typed-error test; Metal test asserts host entry points + buffer bindings (`+20` for `_mslBufferSizes`), and CI compiles every `.metal` shader with `xcrun -sdk macosx metal -Wall -Werror`. `simdgroup.metal` includes `<metal_simdgroup_matrix>`.
- **Synthetic `gpu_parity` harness:** each GPU crate exposes `#[ignore] tests/gpu_parity.rs` with an in-memory 2-layer dense Llama GGUF (F32 transformer blocks, Q8_0 token embedding, F16 KV cache) run through `GpuBackend` pinned to layer 0 only (hybrid GPU/CPU split), asserting cosine >= 0.9999 and max_abs < 1e-4 vs CPU scalar. Vulkan executed on lavapipe (release): **cosine 1.0000000, max_abs 0.000002**. CUDA/Metal tests compile and skip without hardware (pending real silicon).
- **KV precision & layout:** GPU KV mirrors now round K/V through F16 to match the engine's default F16 KV cache precision, fixing the previous 1.5e-3 synthetic max_abs gap. Vulkan uses `[layer][kv_head][pos][dim]` to match `attention.wgsl`; Metal `copy_kv` was fixed to the same `[layer][kv_head][pos][dim]` layout to match the naga-generated `attention.metal` for GQA `n_head_kv > 1`, while CUDA uses `[layer][pos][kv_head][dim]` matching `flash_attn_kernel`. `--kv-cache q8_0` skips the GPU mirror and routes pinned-layer attention to the CPU Q8_0 path for exact per-channel K reconstruction while matmuls stay on GPU. Qwen2.5-0.5B Q4_K_M 8-token greedy output with `--gpu-layers 1 --gpu-strict --no-repack --temp 0` is byte-identical CPU vs GPU for both F16 and Q8_0 KV on lavapipe.
- **Cross-target verification:** clippy clean for host default, `--features vulkan`, `x86_64-unknown-linux-musl --features cuda`, `aarch64-apple-darwin` workspace default and `--features metal`; `cargo check` clean for `x86_64-pc-windows-msvc` workspace/all-targets plus CUDA and Vulkan feature builds (build-std). `.cargo/config.toml` Windows fix: removed invalid `force-unwind-tables=no` (Windows requires unwind tables), kept MSVC `/OPT:REF` + `/OPT:ICF`.
- **CI/release execution:** `.github/workflows/ci.yml` (4 jobs) and `.github/workflows/release.yml` (12 artifacts + `SHA256SUMS.txt` + generated size/usage body via `softprops/action-gh-release@v2`) are authored, YAML-validated, bash-syntax-checked, and release-body dry-run tested with 12 mock archives. Real CI runs caught and fixed: Intel/AMD AVX-512 Q5_0 missing −16 bias (native Linux/Windows tests failed; fixed in `3be6542`, plus explicit `--backend scalar` no longer routes through x86 raw kernels); Metal `rmsnorm` failure on GitHub's Apple Paravirtual GPU (`max_abs 278.6`) because naga lowers WGSL workgroup vars to `threadgroup` entry-point parameters requiring `setThreadgroupMemoryLength_atIndex:` (fixed for rmsnorm/softmax/dot/flash_attn); macOS `xcrun metal` needs `-std=macos-metal2.0`/`macos-metal2.3`; native Linux x86_64 glibc was 1,036,240 bytes at `opt-level = 3` so release codegen is now `opt-level = "s"` (size-optimized; AArch64 Qwen2.5 decode sample unchanged at 17.5 tok/s). CI run `52104549530`: Linux x86_64 (840,440 B, clippy+tests+headless Vulkan/CUDA fallback incl. ignored `gpu_parity` graceful skips), Windows x86_64 (629,248 B, tests+headless GPU), Android NDK (752,184 B, CPU+Vulkan), and macOS arm64 (766,720 B, tests + Metal feature parity on Apple Paravirtual GPU + ignored `gpu_parity` **cosine 1.0000000, max_abs 0.000008**) pass; Apple's `xcrun metal -Wall -Werror` flagged naga's `array[1]` params typedef with `-Warray-bounds`, fixed with `params_t[16]` typedefs; run `52106732485` (commit `3174a26`) is green on all four jobs and compiles all four Metal shaders with zero warnings. Release tag **`v0.2.0`** published all 12 archives + verified `SHA256SUMS.txt` + generated size/usage body in release run `52108015439` (macOS job initially canceled by hosted-runner capacity, then succeeded on failed-job rerun). Release CPU sizes: Linux x86_64 840,432 B, Linux arm64 791,384 B, Windows x86_64 629,248 B, macOS arm64 766,720 B, Android arm64 752,184 B (all <1,000,000).
