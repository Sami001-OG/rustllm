"""Run reproducible rustllm vs llama-bench CPU comparisons. Python 3.10+."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from paired_cpu import ROOT, DEFAULT_PROMPT, positive_int
from paired_stats import summarize


def fingerprint(path):
    path = Path(path).expanduser().resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def save(path, value):
    text = value if isinstance(value, str) else json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def report(out, rows, total):
    lines = [
        "# Paired CPU throughput", "", f"Completed {len(rows)}/{total} cases.",
        "", "Rates in tokens/s. Δ is the median of within-pair differences (rustllm − llama.cpp).",
        "", "| Model | Threads | Prompt / decode tokens | Phase | rustllm | llama.cpp | Δ | 95% interval | Wins |",
        "|---|---:|---:|---|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        model = row["model"].replace("|", r"\|").replace("\n", " ")
        for phase, data in row["stats"].items():
            ci = data["ci95"]
            bounds = f"{ci[0]:+.2f} to {ci[1]:+.2f}" if ci else "n/a"
            lines.append(
                f"| [{model}]({row['raw']}) | {row['threads']} | {row['prompt']} / {row['decode']} "
                f"| {phase} | {data['rustllm_median']:.2f} | {data['llama_cpp_median']:.2f} "
                f"| {data['median_pair_delta']:+.2f} | {bounds} | {data['wins']}/{data['pairs']} |"
            )
    lines.extend([
        "", "Both engines use the same GGUF, thread count, F16 KV and token counts. "
        "llama-bench uses separate synthetic sequences with matching decode depth. "
        "rustllm uses the actual prompt and greedy generation. Warmup and batching differ.",
        "", "Intervals use the paired sign method (minimum six pairs). They assume independent "
        "pairs; thermal drift can violate that assumption. Intervals are per case, not adjusted "
        "for multiple comparisons. See [manifest](manifest.json) for inputs and CPU affinity.", "",
    ])
    rss_rows = [
        row for row in rows
        if isinstance(row.get("rss"), dict)
        and row["rss"].get("rustllm") is not None
        and row["rss"].get("llama_cpp_pair_max") is not None
    ]
    if rss_rows:
        lines.extend([
            "## Peak RSS comparison", "",
            "Median peak RSS in MiB. rustllm uses VmHWM; llama.cpp uses per-process ru_maxrss via "
            "os.wait4, with the pair value taking max(prefill, decode) because llama-bench runs those "
            "phases as separate processes. Warmups, context/KV allocation, mmap/repacking and phase "
            "scoping differ, so this is descriptive rather than a strict memory bound.", "",
            "| Model | Threads | Prompt / decode tokens | rustllm | llama.cpp prefill | llama.cpp decode | llama.cpp pair max | rustllm / llama.cpp |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in rss_rows:
            model = row["model"].replace("|", r"\|").replace("\n", " ")
            rss = row["rss"]
            ratio = rss.get("ratio_rustllm_over_llamacpp")
            ratio_text = f"{ratio:.2f}×" if isinstance(ratio, (int, float)) else "n/a"
            lines.append(
                f"| [{model}]({row['raw']}) | {row['threads']} | {row['prompt']} / {row['decode']} "
                f"| {rss['rustllm']:.1f} | {rss['llama_cpp_prefill']:.1f} | {rss['llama_cpp_decode']:.1f} "
                f"| {rss['llama_cpp_pair_max']:.1f} | {ratio_text} |"
            )
        lines.append("")
    save(out / "summary.json", {"total": total, "completed": len(rows), "results": rows})
    save(out / "report.md", "\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--models", nargs="+", required=True)
    p.add_argument("--threads", type=positive_int, nargs="+", default=[2, 4])
    p.add_argument("--decode-tokens", type=positive_int, nargs="+", default=[32])
    p.add_argument("--repeat", type=positive_int, default=10)
    p.add_argument("--prompt", action="append", help="repeat to compare multiple prompts")
    p.add_argument("--prompt-file", action="append", type=Path,
                   help="UTF-8 prompt file (repeat to compare multiple prompts)")
    p.add_argument("--expected-prompt-tokens", type=positive_int, default=None,
                   help="fail unless every prompt tokenizes to exactly this many tokens")
    p.add_argument("--ctx-size", type=positive_int, default=2048)
    p.add_argument("--timeout", type=positive_int, default=300, help="seconds per engine invocation")
    p.add_argument("--bin-dir", type=Path, default=ROOT / "target/release")
    p.add_argument("--llama-bench", default="llama-bench")
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="reuse completed cases with identical manifest")
    a = p.parse_args()
    llama = shutil.which(a.llama_bench)
    if not llama:
        p.error("llama-bench not found; install llama.cpp or pass --llama-bench PATH")
    ext = ".exe" if os.name == "nt" else ""
    tools = {"rustllm": a.bin_dir / ("rustllm" + ext),
             "rustllm-bench": a.bin_dir / ("rustllm-bench" + ext), "llama-bench": llama}
    models = [fingerprint(path) for path in a.models]
    for model in models:
        sidecar = Path(model["path"] + ".rustllm-pack")
        model["sidecar"] = fingerprint(sidecar) if sidecar.exists() else None
    prompts = list(a.prompt or [])
    for path in a.prompt_file or []:
        try:
            text = path.expanduser().read_text(encoding="utf-8")
        except OSError as exc:
            p.error(f"cannot read --prompt-file {path}: {exc}")
        if not text:
            p.error(f"--prompt-file is empty: {path}")
        prompts.append(text)
    if not prompts:
        prompts = [DEFAULT_PROMPT]
    manifest = {
        "schema": 1, "platform": platform.platform(), "machine": platform.machine(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "tools": {key: fingerprint(path) for key, path in tools.items()},
        "models": models, "threads": a.threads, "decode": a.decode_tokens,
        "prompts": prompts, "repeat": a.repeat, "ctx_size": a.ctx_size,
        "expected_prompt_tokens": a.expected_prompt_tokens,
        "scripts": {f: fingerprint(ROOT / "bench" / f)["sha256"]
                    for f in ("paired_cpu.py", "paired_stats.py", "matrix.py")},
    }
    out = a.out
    meta = out / "manifest.json"
    if a.resume:
        if json.loads(meta.read_text(encoding="utf-8")) != manifest:
            p.error("manifest mismatch; use a new output directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(meta, manifest)
    rows = []
    total = len(models) * len(prompts) * len(a.threads) * len(a.decode_tokens)
    cases = itertools.product(models, prompts, a.threads, a.decode_tokens)
    for i, (model, prompt, threads, tokens) in enumerate(cases, 1):
        path = out / f"case-{i:03}.json"
        cached = path.exists()
        print(f"{i}/{total}: {path} {'(cached)' if cached else ''}", file=sys.stderr)
        if cached:
            result = json.loads(path.read_text(encoding="utf-8"))
        else:
            cmd = [sys.executable, str(ROOT / "bench/paired_cpu.py"), "-m", model["path"],
                   "--prompt=" + prompt, "--threads", str(threads), "--decode-tokens", str(tokens),
                   "--repeat", str(a.repeat), "--ctx-size", str(a.ctx_size), "--timeout", str(a.timeout)]
            if a.expected_prompt_tokens is not None:
                cmd.extend(["--expected-prompt-tokens", str(a.expected_prompt_tokens)])
            for key, tool in manifest["tools"].items():
                cmd.extend(["--" + key, tool["path"]])
            result = json.loads(subprocess.check_output(cmd))
        w = result["workload"]
        stats = summarize(result["raw_samples"])
        expected = {"model_path": model["path"], "threads": threads, "prompt": prompt,
                    "ctx_size": a.ctx_size, "repetitions": a.repeat, "requested_decode_tokens": tokens}
        if a.expected_prompt_tokens is not None:
            expected["prompt_tokens"] = a.expected_prompt_tokens
        if (any(w[k] != v for k, v in expected.items())
                or any(s["pairs"] != a.repeat for s in stats.values())
                or w["measured_decode_tokens"] != tokens):
            raise ValueError(
                f"{path}: workload mismatch or early EOS stop (requested decode {tokens}, "
                f"measured {w.get('measured_decode_tokens')}, prompt tokens {w.get('prompt_tokens')}); "
                "try a shorter decode or a different prompt"
            )
        if not cached:
            save(path, result)
        rows.append({"raw": path.name, "model": Path(model["path"]).name, "threads": threads,
                     "prompt": w["prompt_tokens"], "decode": tokens, "stats": stats,
                     "rss": result.get("median_peak_rss_mb")})
        report(out, rows, total)
    print(out / "report.md")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"matrix: {exc}")
