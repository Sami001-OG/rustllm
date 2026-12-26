#!/usr/bin/env python3
"""Benchmark the real OLMoE-1B-7B MoE GGUF: rustllm vs llama.cpp.

Runs rustllm-bench (with and without MoE hot-expert cache) and llama-bench on
the same prompt token count, decode token count and threads. Writes
`bench/results/olmoe_benchmark.json` and `.md`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import cpu_summary, default_threads, llama_footprint_bytes, rusage_run  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "target" / "release"
RESULTS_DIR = ROOT / "bench" / "results"
MODEL_FILE = "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf"
MODEL = ROOT / "models" / MODEL_FILE
PROMPT = "The capital of France is"


def run(cmd, timeout=3600):
    e = os.environ.copy()
    e.setdefault("LLAMA_ARG_LOG_DISABLE", "1")
    return subprocess.run(cmd, cwd=str(ROOT), env=e, text=True, capture_output=True, timeout=timeout)


def prompt_tokens():
    cp = run([str(TARGET / "rustllm"), "tokenize", "-m", str(MODEL), "-p", PROMPT, "--ids-only"])
    return len(json.loads(cp.stdout.strip().splitlines()[-1]))


def bench_ours(n_tokens, threads, repeat, cache_mb, no_repack):
    cmd = [
        str(TARGET / "rustllm-bench"),
        "-m", str(MODEL),
        "-p", PROMPT,
        "-n", str(n_tokens),
        "-t", str(threads),
        "-c", "256",
        "--repeat", str(repeat),
        "--moe-cache-mb", str(cache_mb),
        "--json",
    ]
    if no_repack:
        cmd.append("--no-repack")
    cp = run(cmd)
    if cp.returncode != 0:
        raise RuntimeError(f"rustllm-bench failed: {cp.stderr[-1000:]}")
    obj = json.loads(cp.stdout.strip().splitlines()[-1])
    obj["moe_cache_mb_arg"] = cache_mb
    obj["no_repack"] = no_repack
    return obj


def bench_llama(n_tokens, threads, repeat, n_prompt):
    exe = shutil.which("llama-bench")
    if not exe:
        raise RuntimeError("llama-bench not found")
    cmd = [
        exe,
        "-m", str(MODEL),
        "-p", str(n_prompt),
        "-n", str(n_tokens),
        "-t", str(threads),
        "-r", str(repeat),
        "-b", "32",
        "-ub", "32",
        "-o", "json",
    ]
    res = rusage_run(cmd, timeout=3600)
    if res["rc"] != 0:
        raise RuntimeError(f"llama-bench failed: {res['stderr'][-1000:]}")
    text = res["stdout"]
    entries = json.loads(text[text.find("[") :])
    pp = tg = None
    for e in entries:
        if int(e.get("n_gen", 0) or 0) == 0 and int(e.get("n_prompt", 0) or 0) > 0:
            pp = e
        elif int(e.get("n_gen", 0) or 0) > 0 and tg is None:
            tg = e
    if pp is None or tg is None:
        raise RuntimeError(f"cannot parse llama-bench JSON: {json.dumps(entries)[:500]}")
    pp_ts = float(pp["avg_ts"])
    tg_ts = float(tg["avg_ts"])
    m = __import__("re").search(r"loaded CPU backend from (\S+)", res["stderr"])
    backend = m.group(1) if m else None
    return {
        "engine": "llama.cpp",
        "ttft_ms": 1000.0 * (n_prompt / pp_ts + 1.0 / tg_ts),
        "prefill_tok_s": pp_ts,
        "decode_tok_s": tg_ts,
        "decode_ms_per_tok": 1000.0 / tg_ts,
        "peak_rss_mb": res["maxrss_kb"] / 1024.0,
        "binary_size_mb": llama_footprint_bytes(backend) / 1e6,
        "cpu_backend": backend,
        "prompt_tokens": n_prompt,
        "decode_tokens": n_tokens,
        "threads": threads,
    }


def main():
    n_tokens = int(os.environ.get("OLMOE_N", "8"))
    repeat = int(os.environ.get("OLMOE_REPEAT", "1"))
    threads = int(os.environ.get("OLMOE_THREADS", str(default_threads())))
    caches = [int(x) for x in os.environ.get("OLMOE_CACHES", "0,64").split(",")]
    if not MODEL.exists():
        print(f"missing {MODEL}", file=sys.stderr)
        return 2
    ptok = prompt_tokens()
    print(f"model={MODEL_FILE} prompt_tokens={ptok} decode_tokens={n_tokens} threads={threads} repeat={repeat}", file=sys.stderr)
    results = []
    # Alternating order: llama first, then rustllm cache modes; repeat llama last
    # to bracket thermal drift.
    order = os.environ.get("OLMOE_ORDER", "llama,rust,llama")
    for phase in order.split(","):
        if phase == "llama":
            print("running llama.cpp ...", file=sys.stderr)
            t = time.time()
            r = bench_llama(n_tokens, threads, repeat, ptok)
            r["seconds"] = round(time.time() - t, 1)
            results.append(r)
            print(f"  {r}", file=sys.stderr)
        elif phase == "rust":
            for c in caches:
                print(f"running rustllm cache={c}MB ...", file=sys.stderr)
                t = time.time()
                r = bench_ours(n_tokens, threads, repeat, c, no_repack=True)
                r["seconds"] = round(time.time() - t, 1)
                r["engine"] = f"rustllm (cache {c} MiB)"
                results.append(r)
                print(
                    f"  TTFT={r['ttft_ms']:.1f}ms prefill={r['prefill_tok_s']:.2f} tok/s "
                    f"decode={r['decode_tok_s']:.2f} tok/s RSS={r['peak_rss_mb']:.1f} MiB "
                    f"cache={r.get('moe_cache_capacity')}/{r.get('moe_cache_hits')}/{r.get('moe_cache_misses')}/{r.get('moe_cache_prefetches')}",
                    file=sys.stderr,
                )
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    report = {
        "date": stamp,
        "device": cpu_summary(),
        "model": MODEL_FILE,
        "model_bytes": MODEL.stat().st_size,
        "prompt": PROMPT,
        "prompt_tokens": ptok,
        "decode_tokens": n_tokens,
        "threads": threads,
        "repeat": repeat,
        "results": results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "olmoe_benchmark.json").write_text(json.dumps(report, indent=2))
    md = ["# OLMoE-1B-7B real MoE benchmark (CPU)", ""]
    md.append(f"- Date: **{stamp}**")
    md.append(f"- Device: **{cpu_summary()}**")
    md.append(f"- Model: `{MODEL_FILE}` ({MODEL.stat().st_size} bytes, OLMoE 1B active / 7B total, 16 layers, 64 experts top-8)")
    md.append(f"- Prompt ({ptok} tokens): `{PROMPT}`; decode tokens: {n_tokens}; threads: {threads}; repeat: {repeat}")
    md.append("- rustllm run with `--no-repack` (MoE expert tensors are 3D and never packed; avoids ~hundreds of MiB of packed 2D attention buffers).")
    md.append("- Note: llama.cpp results appear twice to bracket drift; `llama-bench` uses synthetic prompt/decode token counts matching our prompt token length, so TTFT is estimated as prefill + one decode step. Peak RSS for llama.cpp uses `getrusage(RUSAGE_CHILDREN)`, rustllm uses `VmHWM`.")
    md.append("")
    md.append("| Run | Engine | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Decode (ms/tok) | Peak RSS (MiB) | MoE cache cap/hits/misses/prefetch |")
    md.append("|---|---|---:|---:|---:|---:|---:|---|")
    for i, r in enumerate(results):
        mc = ""
        if "moe_cache_capacity" in r:
            mc = f"{r['moe_cache_capacity']}/{r['moe_cache_hits']}/{r['moe_cache_misses']}/{r['moe_cache_prefetches']}"
        md.append(
            f"| {i+1} | {r['engine']} | {r['ttft_ms']:.1f} | {r['prefill_tok_s']:.2f} | {r['decode_tok_s']:.2f} | "
            f"{r['decode_ms_per_tok']:.1f} | {r['peak_rss_mb']:.1f} | {mc} |"
        )
    md.append("")
    (RESULTS_DIR / "olmoe_benchmark.md").write_text("\n".join(md).rstrip() + "\n")
    print(f"wrote {RESULTS_DIR / 'olmoe_benchmark.json'} and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
