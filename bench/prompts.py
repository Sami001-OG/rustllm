#!/usr/bin/env python3
"""Deterministic prompt choices and context sizing for large-model.yml.

The Qwen2.5 Instruct GGUF choices in the hosted workflow all share the same
Qwen2.5 tokenizer.  The original 21-token prompt is kept byte-for-byte for the
default case.  Longer prompts are fixed prefixes of a realistic technical
prose corpus (with a short natural-language ending for 512 tokens) whose
tokenizer lengths have been verified with both rustllm and llama-tokenize.
The workflow re-verifies the selected prompt's token count and token IDs with
the downloaded model before benchmarking.  Scalar/logit/greedy parity uses the
full selected prompt for 21, 32, 128 and 512 tokens; only the 2048-token choice
keeps an explicit 128-token parity prefix to bound hosted scalar runtime.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ORIGINAL_PROMPT = "The first 100 prime numbers are 2, 3, 5, 7,"
PROMPT_TOKENS_CHOICES = (21, 32, 128, 512, 2048)
DECODE_TOKENS_CHOICES = (16, 64, 128, 256)
DEFAULT_PROMPT_TOKENS = 21
DEFAULT_DECODE_TOKENS = 16
# Explicit limited-parity-only exceptions; all other choices use the full prompt.
PARITY_PROMPT_LIMITS = {2048: 128}
DEFAULT_CTX_SIZE = 2048
CTX_QUANTUM = 256

# Fixed prose corpus.  Do not reformat whitespace: character cuts below are
# calibrated to exact tokenized lengths (BOS included).
PROMPT_CORPUS = "Both paths use revision-pinned Qwen2.5 Instruct Q4_K_M GGUFs from bartowski. scripts/cloud_model.py checks the byte count and SHA-256 before use. Start with 1.5B (0.99 GB); 3B and 7B require 1.93 GB and 4.68 GB for the weights alone. Run the GitHub workflow from Run workflow on main. Download the report artifact from the completed run. See Phase 10 1.5B, 3B and 7B baseline results and Phase 11 optimized results. The machine is shared and heterogeneous (AMX flags vary even within one CPU model name), so compare paired samples within a run and hardware class. Open the notebook in Colab. Select an NVIDIA GPU runtime and Run all. Free GPU availability varies. The default test pins one layer. The notebook checks synthetic parity, runs the real GGUF on CPU and strict hybrid CUDA, checks decoded text bytes, and downloads a ZIP of results and logs. Inspect report.json for status, hardware, layers and timings. A skipped GPU parity test or a CPU-only run cannot pass. Unsupported operations within a hybrid layer can still run on CPU. The ZIP excludes weights. The notebook checks out a specific revision to keep its procedure stable. On a Linux NVIDIA machine with stable Rust and Python 3.10+ you can instead run the current checkout directly: Use a new output directory per run. The CLI comparison includes sampling and output, whereas the CPU matrix below times forward passes. CUDA testing compares rustllm with itself, not with llama.cpp's GPU backend. Phase 12 focuses on closing the remaining x86_64 gaps against llama.cpp: AMX prefill (x86_amx): inline asm! ldtilecfg/tileloadd/tilezero/tdpbssd/ tilestored kernels gated on CPUID leaf-7 and Linux arch_prctl tile permission, with pre-expanded int8 Q4_K/Q6_K tiles, signed-16 minima folded via vpdpwssd, mixed Q4/Q6 staging, and TMUL groups pipelined against the AVX-512 scale pass. Compact contiguous decode layouts (x86_packed): 1152-byte Q4_K blocks (18 64 aligned) with BMI2 pdep scale/mins unpack; on AMD Zen 4/5 with AVX-512 VL and VNNI, Q6_K uses a 1696-byte 32-byte-aligned layout with eight contiguous 192-byte chunks (qh/ql0/ql1) and reordered scale/d metadata so a single vpshufd per half expands scales; AVX2-only hosts use a split-half 1152-byte Q4_K layout and the compact Q6_K layout with a fused signed-16-bit bias table. General AVX-512 VNNI hosts retain the aligned 1728-byte Q6_K layout. Prefill tiles (x86_tiles): sixteen-token AVX-512 VNNI and eight-token AVX2 tiles decode each raw weight block into a small L1 byte buffer and process four output rows per tile with memory-broadcast weights, halving activation loads. Scheduling and cache hints: balanced task chunks across the thread pool for both decode and packed tile prefill, early madvise(MADV_HUGEPAGE) before first touch of packed weights, lock-free thread-pool hot path, cached RoPE tables, parallel SwiGLU, and F16C KV dequant / fused attention heads. Results are preserved in bench/results/hosted_qwen_phase12/ with raw paired samples, metadata, hardware flags, tokenizer IDs, logits and smoke logs at commit 387727b. Summary at four threads, six alternating pairs (median tokens/s;  is paired median rustllm  llama.cpp): The x86_64 release binary measured 954,408 bytes in these runs (<1,000,000 and <960 KiB), local AArch64 Termux release is 758,272 bytes, and default cargo tree -p rustllm-cli contains zero GPU crates. All 14 listed runs pass scalar logit parity (cosine 0.995 1.000, identical top token), byte-identical eight-token greedy text, tokenizer ID equality, and the non-ignored packed/prefill parity tests; zero_alloc, moe_zero_alloc, and speculative_zero_alloc remain zero-allocation. Honest scope: rustllm now beats llama.cpp in both phases on the measured EPYC 9V74, AMX Xeon 6975P, and non-AMX Xeon 8370C rows and on EPYC 9V45 1.5B/3B, with 7B EPYC 9V45 prefill tied; the legacy AVX2-only EPYC 7763 decode path is near parity but its AVX2 prefill remains 5 12% behind. These are hosted hardware-specific measurements, not a universal leadership claim; full methodology, disclosures, byte/RSS data and residual gaps are in the results README. Benchmark driver (bench/benchmark.py): Auto-detects rustllm, llama.cpp (llama-bench adapter), and probes for Candle, ONNX Runtime, MNN, ExecuTorch and MLC-LLM. Missing engines are skipped cleanly with install/export instructions in the report. Measures identical models/prompts/token counts/threads; reports TTFT, prefill tok/s, decode tok/s, decode ms/token, peak RSS, runtime footprint, minor/major page faults, SIMD level and KV cache type. Outputs bench/results/benchmark_report.md and .json. Latest measured results (2 performance cores, raw prompt 8 tokens, decode 32 tokens, ctx 2048, repeat 3, greedy; Android aarch64, 2 Cortex-A76 + 6 Cortex-A55; llama.cpp 1.2.0 via llama-bench): Ratios (rustllm/llama.cpp): SmolLM2 TTFT 0.69 , prefill 1.21 , decode 0.99 , RSS 0.96 ; Qwen2.5 TTFT 0.57 , prefill 1.47 , decode 1.17 , RSS 0.90 ; footprint 0.06 for both. Paired same-session A/B with --no-repack on Qwen2.5-0.5B measured 17.93 vs 16.35 and 19.94 vs 18.96 tok/s decode (~5 9% gain from packing), with RSS 628 vs 392 MiB and load time ~+0.3 1.2 s. SmolLM2 RSS is 178.1 MiB with packing vs ~109 MiB unpacked. Engine order alternates per model (--order auto) because the second benchmark on a hot phone runs slower; thermal throttling can swing throughput 10 40%, and earlier runs had llama.cpp decode ahead by up to ~12% (SmolLM2) and ~24% (Qwen2.5) before repacking. Treat decode ratios as thermal-sensitive; TTFT/footprint wins are robust and RSS depends on whether default weight packing is enabled. rustllm runtime footprint: 0.73 MB stripped binary (LTO, no shared libs; measured 0.72 MB in the benchmark run before the offline pack/external-runner additions); llama.cpp footprint: launcher + libllama / libllama-common / libllama-bench-impl / libggml / libggml-base + the CPU backend library actually loaded (verified via /proc/<pid>/maps) = 12.18 MB. llama.cpp TTFT is estimated from llama-bench prefill/decode throughput (prompt_tokens/prefill + 1/decode) because llama-bench emits no wall TTFT. Results are recorded in bench/results/benchmark_results.json with device, date, repeat count and raw values. Optimization loop findings: Stage profiling showed matvec/matmul projections account for >95% of decode time; attention and elementwise ops are <1 ms/token at short context. Biggest wins came from (in order): removing a 64 KB per-task dequant stack frame from the matmul worker closure (~2 3 speedup), multi-row GEMV kernels for legacy quants, larger row chunks for two-thread jobs (fewer task dispatch overheads), pinning workers to performance cores on big.LITTLE (eliminated 30  65 tok/s run-to-run placement variance), hardware FCVTL for F16 scales/KV dequantization, and fused fma accumulation. Follow-up wins: 2 4-token GEMM tiles for prefill (~+30% on Qwen prefill in comparable runs, plus much lower TTFT), radix top-p cutoff (removes ~9 ms/token when top_k=0), contiguous row chunking, calloc-style lazy preallocation (restores minimal peak RSS after a resize-based fallible allocator briefly faulted the whole KV cache), and vectorized Q8_0 dequantization. Built-in rustllm-bench reports minor/major page-fault deltas, VmHWM, KV/scratch bytes, load/engine-init latency and binary size for further tuning. Mobile packaging: Android NDK (scripts/build-android.sh): NDK clang toolchain wiring for aarch64-linux-android (API 24), optional --uniffi cdylib/staticlib. iOS (scripts/build-ios.sh): aarch64-apple-ios build with Xcode SDK flags and Swift binding generation (requires macOS/Xcode). UniFFI (--features uniffi, scripts/generate-bindings.sh): exposes a thread-safe MobileLlm object (new, generate, generate_streaming, generate_with_options, generate_streaming_with_options, tokenize, decode, apply_chat_template, vocab_size, eos_token_ids), the SamplingOptions record, default_sampling_options, and the TokenCallback foreign trait. Built on-device; Kotlin + Swift bindings (including streaming and sampling options) are generated under bindings/. UniFFI is optional and adds uniffi 0.33 dependencies only when the feature is enabled."

# Tokenizer-verified character cuts for PROMPT_CORPUS.
_CORPUS_CUTS = {
    32: 121,
    128: 415,
    2048: 7369,
}
_PROMPT_512 = PROMPT_CORPUS[:1985] + "modern vector code."


def prompt_for_tokens(tokens: int) -> str:
    """Return the deterministic prompt for a supported token count."""
    if type(tokens) is not int:
        raise ValueError(f"prompt token count must be an integer, got {tokens!r}")
    if tokens == DEFAULT_PROMPT_TOKENS:
        return ORIGINAL_PROMPT
    if tokens == 512:
        return _PROMPT_512
    if tokens in _CORPUS_CUTS:
        return PROMPT_CORPUS[:_CORPUS_CUTS[tokens]]
    raise ValueError(
        f"unsupported prompt token count {tokens}; expected one of {PROMPT_TOKENS_CHOICES}"
    )


def parity_prompt_tokens(tokens: int) -> int:
    """Prompt length used for scalar/logit parity checks.

    Full selected prompt for every supported size except 2048, which explicitly
    uses a 128-token prefix to keep hosted scalar verification bounded.
    """
    if tokens not in PROMPT_TOKENS_CHOICES:
        raise ValueError(
            f"unsupported prompt token count {tokens}; expected one of {PROMPT_TOKENS_CHOICES}"
        )
    return PARITY_PROMPT_LIMITS.get(tokens, tokens)


def parity_prompt_for_tokens(tokens: int) -> str:
    """Exact-token prompt (or explicit 2048 parity prefix) used for parity."""
    return prompt_for_tokens(parity_prompt_tokens(tokens))


def context_size(prompt_tokens: int, decode_tokens: int) -> int:
    """KV context large enough for prefill, requested decode, and rustllm -n target+1."""
    if type(prompt_tokens) is not int or prompt_tokens < 1:
        raise ValueError(f"prompt_tokens must be a positive integer, got {prompt_tokens!r}")
    if type(decode_tokens) is not int or decode_tokens < 1:
        raise ValueError(f"decode_tokens must be a positive integer, got {decode_tokens!r}")
    needed = prompt_tokens + decode_tokens + 1
    if needed <= DEFAULT_CTX_SIZE:
        return DEFAULT_CTX_SIZE
    return ((needed + CTX_QUANTUM - 1) // CTX_QUANTUM) * CTX_QUANTUM


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=PROMPT_TOKENS_CHOICES, required=True)
    parser.add_argument(
        "--decode-tokens", type=int, choices=DECODE_TOKENS_CHOICES,
        default=DEFAULT_DECODE_TOKENS,
    )
    parser.add_argument("--output", type=Path, required=True, help="write the selected prompt here")
    parser.add_argument(
        "--parity-output", type=Path, default=None,
        help="also write the parity prompt (full selected prompt except explicit 128-token 2048 prefix)",
    )
    parser.add_argument(
        "--env", action="store_true",
        help="print shell KEY=VALUE lines suitable for GITHUB_ENV",
    )
    args = parser.parse_args(argv)

    prompt = prompt_for_tokens(args.tokens)
    parity = parity_prompt_for_tokens(args.tokens)
    ctx = context_size(args.tokens, args.decode_tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(prompt, encoding="utf-8")
    if args.parity_output is not None:
        args.parity_output.parent.mkdir(parents=True, exist_ok=True)
        args.parity_output.write_text(parity, encoding="utf-8")
    if args.env:
        print(f"PROMPT_TOKENS={args.tokens}")
        print(f"DECODE_TOKENS={args.decode_tokens}")
        print(f"CTX_SIZE={ctx}")
        print(f"PARITY_PROMPT_TOKENS={parity_prompt_tokens(args.tokens)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
