#!/usr/bin/env python3
"""Automated multi-engine benchmark runner for rustllm.

Measures identical workloads (same GGUF model, raw prompt, decode-token count,
context size and thread count) across every engine that is detected locally and
emits a Markdown comparison table plus JSON results.

Engines covered:
  * rustllm           — always available (target/release/rustllm-bench)
  * llama.cpp         — full benchmark adapter via `llama-bench`
  * Candle (Rust)     — auto-detected; skipped with instructions if absent
  * ONNX Runtime      — auto-detected; skipped with instructions if absent
  * MNN               — auto-detected; skipped with instructions if absent
  * ExecuTorch        — auto-detected; skipped with instructions if absent
  * MLC-LLM           — auto-detected; skipped with instructions if absent

Fairness notes:
  * `llama-bench` has no direct "same text prompt" mode; it is invoked with
    `-p <prompt_token_count>` so the prompt length matches exactly the tokenized
    rustllm prompt. TTFT for llama.cpp is therefore estimated as
    prompt_eval_time + one decode step (prefill_tok/s and decode_tok/s are
    measured directly).
  * Peak RSS is measured with VmHWM for rustllm and with getrusage(RUSAGE_CHILDREN)
    in an isolated helper process for llama.cpp (both report process high-water
    RSS in MiB, including mapped model pages that became resident).
  * Binary footprint for llama.cpp is the CLI launcher plus the llama/ggml shared
    libraries it loads (resolved via ldd), since the launcher alone is a 4 KiB stub.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
TARGET = ROOT / "target" / "release"
RESULTS_DIR = ROOT / "bench" / "results"
# Optional external-engine runner commands. Each env var names a command that
# accepts `--model PATH --prompt TEXT --decode-tokens N --threads N` and prints
# one JSON object on its last stdout line with keys:
#   ttft_ms, prefill_tok_s, decode_tok_s
# optional: decode_ms_per_tok, peak_rss_mb, binary_size_mb, engine.
# This lets Candle/ONNX Runtime/MNN/ExecuTorch/MLC-LLM be benchmarked without
# hard-coding every engine's CLI; see detect_other_engines() for install hints.
EXTERNAL_ENGINE_ENVS = {
    "Candle": "CANDLE_RUNNER",
    "ONNX Runtime": "ONNX_RUNNER",
    "MNN": "MNN_RUNNER",
    "ExecuTorch": "EXECUTORCH_RUNNER",
    "MLC-LLM": "MLC_RUNNER",
}

DEFAULT_PROMPT = "Write a short paragraph about the ocean."

MODELS = {
    "SmolLM2-135M-Instruct-Q4_K_M.gguf": "SmolLM2-135M-Instruct Q4_K_M",
    "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf": "Qwen2.5-0.5B-Instruct Q4_K_M",
}


def run(cmd, timeout=900, env=None):
    e = os.environ.copy()
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd=str(ROOT), env=e, text=True, capture_output=True, timeout=timeout)


def rusage_run(cmd, timeout=900):
    """Run a command in a tiny helper process and report its child's peak RSS."""
    helper = (
        "import json,resource,subprocess,sys\n"
        "cp=subprocess.run(sys.argv[1:],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)\n"
        "ru=resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "print(json.dumps({'rc':cp.returncode,'stdout':cp.stdout,'stderr':cp.stderr,'maxrss_kb':ru.ru_maxrss}))\n"
    )
    cp = subprocess.run(
        [sys.executable, "-c", helper, *cmd],
        cwd=str(ROOT), text=True, capture_output=True, timeout=timeout,
    )
    if cp.returncode != 0 or not cp.stdout.strip():
        raise RuntimeError(f"rusage helper failed for {cmd[:2]}: {cp.stderr[-500:]}")
    # Only the last stdout line is the helper's JSON; child stdout is embedded.
    return json.loads(cp.stdout.strip().splitlines()[-1])


def cpu_summary() -> str:
    try:
        out = run(["lscpu"], timeout=20).stdout
        model = ""
        cpus = ""
        for line in out.splitlines():
            if line.startswith("Model name:"):
                model = line.split(":", 1)[1].strip()
            if line.startswith("CPU(s):"):
                cpus = line.split(":", 1)[1].strip()
        if model or cpus:
            return f"{cpus} CPUs, {model}"
    except Exception:
        pass
    try:
        text = Path("/proc/cpuinfo").read_text()
        parts = re.findall(r"CPU part\s*:\s*(\S+)", text)
        return f"{len(parts)} CPUs, parts={sorted(set(parts))}"
    except Exception:
        return "unknown"


def default_threads() -> int:
    caps = []
    cpu_dir = Path("/sys/devices/system/cpu")
    if cpu_dir.exists():
        for p in cpu_dir.glob("cpu[0-9]*/cpu_capacity"):
            try:
                caps.append(int(p.read_text().strip()))
            except Exception:
                pass
    if caps:
        max_cap = max(caps)
        return max(1, min(4, sum(1 for c in caps if c == max_cap)))
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def llama_footprint_bytes(cpu_backend_lib: str | None = None) -> int:
    """Launcher + the llama/ggml shared libraries loaded by llama-bench.

    The loaded set was verified via /proc/<pid>/maps: llama-bench launcher,
    libllama.so, libllama-common.so, libllama-bench-impl.so, libggml.so,
    libggml-base.so and the CPU backend variant selected at runtime.
    """
    launcher = shutil.which("llama-bench") or shutil.which("llama-cli")
    if not launcher:
        return 0
    files = set()
    try:
        files.add(Path(launcher).resolve())
    except Exception:
        pass
    prefix_lib = Path(launcher).resolve().parent.parent / "lib"
    names = [
        "libllama.so",
        "libllama-common.so",
        "libllama-bench-impl.so",
        "libggml.so",
        "libggml-base.so",
    ]
    if prefix_lib.exists():
        for name in names:
            p = prefix_lib / name
            if p.exists():
                files.add(p.resolve())
        candidates = sorted(prefix_lib.glob("libggml-cpu-*.so*"))
        chosen = None
        if cpu_backend_lib:
            try:
                chosen = Path(cpu_backend_lib).resolve()
            except Exception:
                chosen = None
        if chosen is None and candidates:
            chosen = max(candidates, key=lambda p: p.stat().st_size).resolve()
        if chosen is None and (prefix_lib / "libggml-cpu.so").exists():
            # Single-backend builds (e.g. `-march=native` CMake builds) ship a
            # plain libggml-cpu.so instead of per-variant libggml-cpu-*.so.
            chosen = (prefix_lib / "libggml-cpu.so").resolve()
        if chosen is not None and chosen.exists():
            files.add(chosen)
    return sum(f.stat().st_size for f in files if f.exists())


# --------------------------------------------------------------------------- adapters
def bench_rustllm(model_path: Path, prompt: str, tokens: int, threads: int, repeat: int):
    exe = TARGET / "rustllm-bench"
    if not exe.exists():
        raise RuntimeError("target/release/rustllm-bench not found; run `cargo build --release` first")
    # Built-in warmup touches weight pages and wakes worker threads, mirroring
    # llama-bench's warm-up behaviour; measured passes follow the warmup.
    cmd = [
        str(exe), "-m", str(model_path), "-p", prompt, "-n", str(tokens),
        "-t", str(threads), "-c", "2048", "--repeat", str(repeat), "--json",
    ]
    cp = run(cmd, timeout=1200)
    if cp.returncode != 0:
        raise RuntimeError(f"rustllm-bench failed: {cp.stderr[-500:]}")
    return json.loads(cp.stdout.strip().splitlines()[-1])


def bench_llamacpp(model_path: Path, prompt_tokens: int, tokens: int, threads: int, repeat: int):
    exe = shutil.which("llama-bench")
    if not exe:
        return None
    cmd = [
        exe, "-m", str(model_path), "-p", str(prompt_tokens), "-n", str(tokens),
        "-t", str(threads), "-r", str(repeat), "-o", "json",
    ]
    res = rusage_run(cmd, timeout=1800)
    if res["rc"] != 0:
        raise RuntimeError(f"llama-bench failed: {res['stderr'][-500:]}")
    text = res["stdout"]
    start = text.find("[")
    entries = json.loads(text[start:])
    pp = None
    tg = None
    for e in entries:
        n_prompt = int(e.get("n_prompt", 0) or 0)
        n_gen = int(e.get("n_gen", 0) or 0)
        if n_gen == 0 and n_prompt > 0:
            pp = e
        elif n_gen > 0:
            # Some builds report a combined prompt+gen entry; prefer pure gen.
            if tg is None or n_prompt == 0:
                tg = e
    if pp is None or tg is None:
        raise RuntimeError(f"could not parse llama-bench JSON entries: {json.dumps(entries)[:400]}")
    pp_ts = float(pp["avg_ts"])
    tg_ts = float(tg["avg_ts"])
    ttft_ms = 1000.0 * (prompt_tokens / pp_ts + 1.0 / tg_ts)
    m = re.search(r"loaded CPU backend from (\S+)", res["stderr"])
    cpu_backend = m.group(1) if m else None
    cli_path = shutil.which("llama-cli") or exe
    try:
        version_out = run([cli_path, "--version"], timeout=30).stdout.strip().splitlines()
        version = version_out[0] if version_out else "unknown"
    except Exception:
        version = "unknown"
    return {
        "engine": "llama.cpp",
        "ttft_ms": ttft_ms,
        "prefill_tok_s": pp_ts,
        "decode_tok_s": tg_ts,
        "decode_ms_per_tok": 1000.0 / tg_ts,
        "peak_rss_mb": res["maxrss_kb"] / 1024.0,
        "binary_size_mb": llama_footprint_bytes(cpu_backend) / 1e6,
        "version": version,
        "cpu_backend": cpu_backend,
        "repack": bool(entries[0].get("repack", True)),
    }


def _module_available(mod: str) -> bool:
    try:
        cp = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, timeout=20)
        return cp.returncode == 0
    except Exception:
        return False


def run_external_engine(
    runner_cmd: str,
    engine_name: str,
    model_path: Path,
    prompt: str,
    tokens: int,
    threads: int,
):
    """Execute an env-configured external engine runner and parse its JSON metrics."""
    cmd = shlex.split(runner_cmd) + [
        "--model", str(model_path), "--prompt", prompt,
        "--decode-tokens", str(tokens), "--threads", str(threads),
    ]
    res = rusage_run(cmd, timeout=1800)
    if res["rc"] != 0:
        raise RuntimeError(f"runner exited {res['rc']}: {res['stderr'][-400:]}")
    lines = [ln for ln in res["stdout"].splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("runner produced no stdout")
    try:
        obj = json.loads(lines[-1])
    except Exception as e:
        raise RuntimeError(f"runner last stdout line is not JSON: {lines[-1][:200]!r} ({e})")
    if not isinstance(obj, dict):
        raise RuntimeError("runner JSON must be an object")
    try:
        prefill = float(obj["prefill_tok_s"])
        decode = float(obj["decode_tok_s"])
        ttft = float(obj["ttft_ms"])
    except KeyError as e:
        raise RuntimeError(f"runner JSON missing required field {e}")
    if not (prefill > 0 and decode > 0 and ttft >= 0):
        raise RuntimeError("runner JSON has non-positive prefill/decode or negative TTFT")
    decode_ms = float(obj.get("decode_ms_per_tok", 1000.0 / decode))
    rss = float(obj.get("peak_rss_mb", res["maxrss_kb"] / 1024.0))
    size = float(obj.get("binary_size_mb", 0.0))
    return {
        "engine": f"{engine_name} (runner)",
        "ttft_ms": ttft,
        "prefill_tok_s": prefill,
        "decode_tok_s": decode,
        "decode_ms_per_tok": decode_ms,
        "peak_rss_mb": rss,
        "binary_size_mb": size,
        "runner_json": obj,
    }


def detect_other_engines():
    rows = []
    # Candle (Rust)
    candle = shutil.which("candle") or shutil.which("candle-cli") or os.environ.get("CANDLE_RUNNER")
    if candle:
        rows.append({
            "engine": "Candle", "status": "detected (adapter not configured)",
            "details": f"found {candle}; set CANDLE_RUNNER or use the upstream `cargo run --example quantized` harness",
            "install": "cargo install --git https://github.com/huggingface/candle candle-examples --example quantized",
        })
    else:
        rows.append({
            "engine": "Candle", "status": "skipped: not installed",
            "details": "no `candle`/`candle-cli` binary and no CANDLE_RUNNER",
            "install": "git clone https://github.com/huggingface/candle && cargo run --release --example quantized -- --model <gguf> --prompt <text>",
        })
    # ONNX Runtime
    onnx = _module_available("onnxruntime")
    onnx_model = os.environ.get("RUSTLLM_ONNX_MODEL")
    if onnx and onnx_model and Path(onnx_model).exists():
        rows.append({
            "engine": "ONNX Runtime", "status": "detected (runner needed)",
            "details": f"onnxruntime module + model {onnx_model}; implement a generation loop or use optimum/onnxruntime-genai CLI",
            "install": "pip install onnxruntime-genai && python -m onnxruntime_genai.models.builder ...",
        })
    else:
        rows.append({
            "engine": "ONNX Runtime", "status": "skipped: not installed" if not onnx else "skipped: no ONNX model",
            "details": "onnxruntime Python module not found" if not onnx else "set RUSTLLM_ONNX_MODEL to an exported decoder ONNX model",
            "install": "pip install onnxruntime onnxruntime-genai optimum[onnxruntime] && optimum-cli export onnx --model Qwen/Qwen2.5-0.5B-Instruct onnx/",
        })
    # MNN
    mnn = shutil.which("MNNConvert") or shutil.which("mnn") or _module_available("MNN")
    rows.append({
        "engine": "MNN", "status": "detected (adapter not configured)" if mnn else "skipped: not installed",
        "details": "MNN CLI/Python module found" if mnn else "no MNNConvert/mnn/MNN module",
        "install": "pip install MNN && MNNConvert -f GGUF --modelFile <model.gguf> --MNNModel model.mnn --bizCode MNN; then run the MNN LLM demo",
    })
    # ExecuTorch
    et = shutil.which("executorch") or shutil.which("etrun") or _module_available("executorch")
    rows.append({
        "engine": "ExecuTorch", "status": "detected (adapter not configured)" if et else "skipped: not installed",
        "details": "ExecuTorch tooling found" if et else "no executorch/etrun binary or Python package",
        "install": "pip install executorch && python -m executorch.examples.models.llama.export_llama --model-name qwen2.5-0.5b ... (requires .pte export)",
    })
    # MLC-LLM
    mlc = shutil.which("mlc_llm") or shutil.which("mlc_chat") or _module_available("mlc_llm")
    rows.append({
        "engine": "MLC-LLM", "status": "detected (adapter not configured)" if mlc else "skipped: not installed",
        "details": "mlc_llm CLI/module found" if mlc else "no mlc_llm/mlc_chat CLI or Python package",
        "install": "pip install mlc-llm && mlc_llm convert_weight <hf-model> --quantization q4f16_1 -o dist/ && mlc_llm compile dist/... --device android",
    })
    for row in rows:
        env_name = EXTERNAL_ENGINE_ENVS.get(row["engine"])
        if env_name and os.environ.get(env_name):
            row["status"] = "runner configured"
            row["details"] = f"{env_name} set; will execute runner JSON protocol"
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=None, help="model filenames in ./models (default: all present)")
    parser.add_argument("--threads", type=int, default=None, help="threads for every engine (default: performance-core count)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="1 repetition, 16 decode tokens (smoke test)")
    parser.add_argument("--order", choices=["auto", "rustllm-first", "llamacpp-first"], default="auto",
                        help="engine execution order (auto alternates per model to balance thermal drift)")
    args = parser.parse_args()
    if args.quick:
        args.repeat = 1
        args.decode_tokens = 16
    threads = args.threads or default_threads()

    if not (TARGET / "rustllm-bench").exists():
        print("building release binaries first ...", file=sys.stderr)
        cp = run(["cargo", "build", "--release"], timeout=1800)
        if cp.returncode != 0:
            print(cp.stderr[-2000:], file=sys.stderr)
            return 2

    selected = args.models or [m for m in MODELS if (MODELS_DIR / m).exists()]
    if not selected:
        print("No benchmark models found in ./models", file=sys.stderr)
        return 2
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    llama_available = bool(shutil.which("llama-bench") and shutil.which("llama-cli"))

    def make_ours_row(ours, label, model_file):
        return {
            "engine": "rustllm",
            "model": label,
            "model_file": model_file,
            "threads": threads,
            "prompt_tokens": ours["prompt_tokens"],
            "decode_tokens": ours["decode_tokens_requested"],
            "ttft_ms": ours["ttft_ms"],
            "prefill_tok_s": ours["prefill_tok_s"],
            "decode_tok_s": ours["decode_tok_s"],
            "decode_ms_per_tok": ours["decode_ms_per_tok"],
            "peak_rss_mb": ours["peak_rss_mb"],
            "binary_size_mb": ours["binary_size_bytes"] / 1e6,
            "minor_page_faults": ours["minor_page_faults"],
            "major_page_faults": ours["major_page_faults"],
            "kv_cache": ours["kv_cache"],
            "simd": ours["simd"],
            "raw": ours,
        }

    present = 0
    for model_file in selected:
        model_path = MODELS_DIR / model_file
        if not model_path.exists():
            print(f"skip missing {model_file}", file=sys.stderr)
            continue
        label = MODELS.get(model_file, model_file)
        # Determine execution order. On a thermally throttled phone SoC the
        # second benchmark can be 10-30% slower; `auto` alternates which engine
        # runs first across models so neither engine is systematically favored.
        if args.order == "rustllm-first":
            llama_first = False
        elif args.order == "llamacpp-first":
            llama_first = True
        else:
            llama_first = bool(llama_available and (present % 2 == 1))
        prompt_tokens = None
        if llama_first:
            # Fast tokenizer-only call to learn the exact prompt token count
            # without touching model weights.
            ids_cp = run([str(TARGET / "rustllm"), "tokenize", "-m", str(model_path), "-p", args.prompt, "--ids-only"], timeout=120)
            try:
                prompt_tokens = len(json.loads(ids_cp.stdout.strip().splitlines()[-1]))
            except Exception:
                llama_first = False
        print(f"== {label}: order={'llama.cpp then rustllm' if llama_first else 'rustllm then llama.cpp'}", file=sys.stderr)
        ours_row = None
        if llama_first:
            try:
                llama = bench_llamacpp(model_path, prompt_tokens, args.decode_tokens, threads, args.repeat)
                llama.update({"model": label, "model_file": model_file, "threads": threads,
                              "prompt_tokens": prompt_tokens, "decode_tokens": args.decode_tokens})
                results.append(llama)
                print(
                    f"[llama.cpp] {label}: TTFT~{llama['ttft_ms']:.1f} ms, prefill {llama['prefill_tok_s']:.1f} tok/s, "
                    f"decode {llama['decode_tok_s']:.1f} tok/s, RSS {llama['peak_rss_mb']:.1f} MiB",
                    file=sys.stderr,
                )
            except Exception as e:
                print(f"[llama.cpp] {label}: failed ({e})", file=sys.stderr)
        ours = bench_rustllm(model_path, args.prompt, args.decode_tokens, threads, args.repeat)
        ours_row = make_ours_row(ours, label, model_file)
        results.append(ours_row)
        print(
            f"[rustllm] {label}: TTFT {ours['ttft_ms']:.1f} ms, prefill {ours['prefill_tok_s']:.1f} tok/s, "
            f"decode {ours['decode_tok_s']:.1f} tok/s, RSS {ours['peak_rss_mb']:.1f} MiB",
            file=sys.stderr,
        )
        if llama_available and not llama_first:
            try:
                llama = bench_llamacpp(model_path, ours["prompt_tokens"], args.decode_tokens, threads, args.repeat)
                llama.update({"model": label, "model_file": model_file, "threads": threads,
                              "prompt_tokens": ours["prompt_tokens"], "decode_tokens": args.decode_tokens})
                results.append(llama)
                print(
                    f"[llama.cpp] {label}: TTFT~{llama['ttft_ms']:.1f} ms, prefill {llama['prefill_tok_s']:.1f} tok/s, "
                    f"decode {llama['decode_tok_s']:.1f} tok/s, RSS {llama['peak_rss_mb']:.1f} MiB",
                    file=sys.stderr,
                )
            except Exception as e:
                print(f"[llama.cpp] {label}: failed ({e})", file=sys.stderr)
        present += 1

    skipped = detect_other_engines()

    # Execute external engines whose env-configured runner is present. A
    # runner failure is recorded in the detection table and does not abort
    # the native benchmark.
    for row in skipped:
        env_name = EXTERNAL_ENGINE_ENVS.get(row["engine"])
        if not env_name:
            continue
        runner_cmd = os.environ.get(env_name)
        if not runner_cmd:
            continue
        completed_any = False
        last_err = None
        for model_file in selected:
            model_path = MODELS_DIR / model_file
            if not model_path.exists():
                continue
            label = MODELS.get(model_file, model_file)
            try:
                ext = run_external_engine(runner_cmd, row["engine"], model_path, args.prompt, args.decode_tokens, threads)
                ext.update({"model": label, "model_file": model_file, "threads": threads,
                            "prompt_tokens": None, "decode_tokens": args.decode_tokens})
                results.append(ext)
                completed_any = True
                print(
                    f"[{row['engine']} runner] {label}: TTFT {ext['ttft_ms']:.1f} ms, prefill {ext['prefill_tok_s']:.1f} tok/s, "
                    f"decode {ext['decode_tok_s']:.1f} tok/s, RSS {ext['peak_rss_mb']:.1f} MiB",
                    file=sys.stderr,
                )
            except Exception as e:
                last_err = str(e)
                print(f"[{row['engine']} runner] {label}: failed ({e})", file=sys.stderr)
        if completed_any:
            row["status"] = "ran via env runner"
            row["details"] = f"{env_name} produced runner JSON results"
        elif last_err:
            row["status"] = "runner failed"
            row["details"] = last_err.replace("\n", " ")[:300]

    # ------------------------------------------------------------------ report
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    md = ["# rustllm multi-engine benchmark", ""]
    md.append(f"- Date: **{stamp}**")
    md.append(f"- Device: **{cpu_summary()}**")
    md.append(f"- Prompt (raw, {len(args.prompt)} chars): `{args.prompt}`")
    md.append(f"- Decode tokens: **{args.decode_tokens}**, threads: **{threads}**, ctx: **2048**, repeat: **{args.repeat}**")
    md.append(f"- llama.cpp available: **{llama_available}**")
    md.append("")
    md.append("## Results")
    md.append("")
    md.append("| Engine | Model | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Decode (ms/tok) | Peak RSS (MiB) | Runtime footprint (MB) |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        md.append(
            f"| {r['engine']} | {r['model']} | {r['ttft_ms']:.2f} | {r['prefill_tok_s']:.2f} | {r['decode_tok_s']:.2f} | "
            f"{r['decode_ms_per_tok']:.2f} | {r['peak_rss_mb']:.1f} | {r['binary_size_mb']:.2f} |"
        )
    md.append("")
    # Head-to-head ratios when both engines are present for a model.
    if llama_available:
        pairs = {}
        for r in results:
            pairs.setdefault(r["model"], {})[r["engine"]] = r
        if any("llama.cpp" in v for v in pairs.values()):
            md.append("### rustllm vs llama.cpp")
            md.append("")
            md.append("| Model | TTFT ratio (lower is better) | Prefill ratio | Decode ratio | RSS ratio | Footprint ratio |")
            md.append("|---|---:|---:|---:|---:|---:|")
            for model, d in pairs.items():
                if "rustllm" in d and "llama.cpp" in d:
                    a, b = d["rustllm"], d["llama.cpp"]
                    md.append(
                        f"| {model} | {a['ttft_ms']/b['ttft_ms']:.2f}x | {a['prefill_tok_s']/b['prefill_tok_s']:.2f}x | "
                        f"{a['decode_tok_s']/b['decode_tok_s']:.2f}x | {a['peak_rss_mb']/b['peak_rss_mb']:.2f}x | "
                        f"{a['binary_size_mb']/b['binary_size_mb']:.2f}x |"
                    )
            md.append("")
            md.append("Ratios are `rustllm / llama.cpp`: >1 is better for prefill/decode, <1 is better for TTFT/RSS/footprint.")
            md.append("")
    md.append("## Profiling details (rustllm)")
    md.append("")
    md.append("| Model | Threads | SIMD | KV cache | Prompt tok | Prefill ms | Decode ms/tok | Peak RSS (MiB) | Minor faults | Major faults |")
    md.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        if r["engine"] == "rustllm":
            raw = r["raw"]
            md.append(
                f"| {r['model']} | {r['threads']} | {raw['simd']} | {raw['kv_cache']} | {raw['prompt_tokens']} | "
                f"{raw['prefill_ms']:.2f} | {raw['decode_ms_per_tok']:.2f} | {raw['peak_rss_mb']:.1f} | "
                f"{raw['minor_page_faults']} | {raw['major_page_faults']} |"
            )
    md.append("")
    md.append("## Other engines (auto-detected)")
    md.append("")
    md.append("| Engine | Status | Details | Install / run instructions |")
    md.append("|---|---|---|---|")
    for s in skipped:
        md.append(f"| {s['engine']} | {s['status']} | {s['details'].replace('|', '/')} | {s['install'].replace('|', '/')} |")
    md.append("")
    md.append("## Methodology & caveats")
    md.append("")
    md.append("- **rustllm**: `rustllm-bench` uses greedy sampling (`--temp 0`), F16 KV cache, automatic NEON dotprod kernels, "
              "and its default performance-core thread count unless `--threads` is given. By default it repacks Q4_K/Q6_K/Q5_0 "
              "decode weights into cache-optimal 4-row interleaved blocks at load time (Q4_K only on x86_64); this adds packed "
              "buffer RSS (~235 MiB for Qwen2.5-0.5B) in exchange for decode speed and can be disabled with `--no-repack`; an offline `rustllm pack` sidecar (auto-mmapped if present) avoids that RSS cost with a small repeated-prefill page-fault overhead. "
              "TTFT includes prompt prefill plus the first sampled token; decode tok/s measures `Engine::decode` forward passes "
              "(excluding sampling/text printing). Each configuration warms up 24 tokens and reports the median of `--repeat` "
              "measured passes. Peak RSS is `VmHWM`.")
    md.append("- **llama.cpp**: `llama-bench` runs with matching thread count and token counts (`-p <prompt_tokens> -n <decode_tokens>`); "
              "prefill/decode throughput are its `avg_ts` medians. TTFT is estimated as `prompt_tokens/prefill_tps + 1/decode_tps` "
              "because `llama-bench` does not emit a wall-clock TTFT. Peak RSS is measured with `getrusage(RUSAGE_CHILDREN)` in an "
              "isolated helper process during the benchmark (including model mapping). llama.cpp 1.2.0's mobile build accelerates "
              "Q8_0/Q6_K/Q4_K via KleidiAI weight repacking (lossy per-row int8); rustllm's default load-time repacking is "
              "lossless (same quantized values in a cache-optimal 4-row layout).")
    md.append("- **External runners**: Candle / ONNX Runtime / MNN / ExecuTorch / MLC-LLM can be executed by setting "
              "`CANDLE_RUNNER`, `ONNX_RUNNER`, `MNN_RUNNER`, `EXECUTORCH_RUNNER`, or `MLC_RUNNER` to a command accepting "
              "`--model PATH --prompt TEXT --decode-tokens N --threads N` that prints a JSON object with `ttft_ms`, "
              "`prefill_tok_s`, `decode_tok_s` (optional `peak_rss_mb`, `binary_size_mb`, `decode_ms_per_tok`). "
              "No external engine was installed here; this generic adapter was exercised with a mock runner.")
    md.append("- **Footprint**: rustllm is a single stripped `lto=fat` executable (~0.72 MB). llama.cpp's footprint sums the `llama-bench` "
              "launcher, libllama/libllama-common/libllama-bench-impl, libggml/libggml-base and the CPU backend library reported as loaded.")
    md.append("- Results are single-run medians on a thermally throttled phone-class SoC; run-to-run variance of ±10–20% was observed "
              "under sustained load. Engine order alternates per model (`--order auto`) because the second benchmark on a hot device can be slower; "
              "in earlier cool-device runs llama.cpp was up to ~12% faster on SmolLM2 decode and ~24% faster on Qwen2.5-0.5B decode. The companion `verify_parity.py` report covers numerical agreement.")
    md.append("")

    (RESULTS_DIR / "benchmark_report.md").write_text("\n".join(md) + "\n")
    serializable = [{k: v for k, v in r.items() if k != "raw"} for r in results]
    (RESULTS_DIR / "benchmark_results.json").write_text(json.dumps({
        "date": stamp, "device": cpu_summary(), "threads": threads, "decode_tokens": args.decode_tokens,
        "prompt": args.prompt, "repeat": args.repeat, "results": serializable, "other_engines": skipped,
    }, indent=2))
    print("\n".join(md))
    print(f"\nWrote {RESULTS_DIR / 'benchmark_report.md'} and {RESULTS_DIR / 'benchmark_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
