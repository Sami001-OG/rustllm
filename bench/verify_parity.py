#!/usr/bin/env python3
"""Numerical + tokenizer parity verification for rustllm.

Checks, for every supported GGUF model present in ./models:
  * tokenizer output matches llama.cpp's `llama-tokenize` exactly;
  * full-vocabulary logits match llama.cpp's canonical ggml path
    (cosine > 0.999, identical argmax);
  * logits against llama.cpp's default mobile backend (KleidiAI/repack) are
    reported for transparency;
  * Q8_0 KV-cache logits are checked as a secondary configuration;
  * end-to-end chat prompt produces a coherent answer.

Reference logits are produced by tools/llama_logits.cpp linked against the
system libllama (llama.cpp).  Setting LLAMA_NO_EXTRA_BUFFERS=1 disables
llama.cpp's lossy KleidiAI weight repacking so the comparison is against the
canonical ggml kernels.  On a device without llama.cpp the script still runs
tokenizer + end-to-end checks and marks logit parity as skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
TARGET = ROOT / "target" / "release"
RESULTS_DIR = ROOT / "bench" / "results"
RUSTLLM = TARGET / "rustllm"
LLAMA_LOGITS = TARGET / "llama_logits"
LLAMA_LOGITS_SRC = ROOT / "tools" / "llama_logits.cpp"

MODELS = {
    "SmolLM2-135M-Instruct-Q4_K_M.gguf": {
        "label": "SmolLM2-135M-Instruct Q4_K_M",
        "prompts": ["The capital of France is", "The quick brown fox jumps over the lazy dog."],
        "chat_prompt": "What is the capital of France? Answer in one word.",
        "chat_expect": "Paris",
    },
    "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf": {
        "label": "Qwen2.5-0.5B-Instruct Q4_K_M",
        "prompts": ["The capital of France is", "Write a short paragraph about the ocean."],
        "chat_prompt": "What is the capital of France? Answer in one word.",
        "chat_expect": "Paris",
    },
    "Llama-3.2-1B-Instruct-Q4_K_M.gguf": {
        "label": "Llama-3.2-1B-Instruct Q4_K_M (optional, >400 MB)",
        "prompts": ["The capital of France is", "Write a short paragraph about the ocean."],
        "chat_prompt": "What is the capital of France? Answer in one word.",
        "chat_expect": "Paris",
    },
}

TOKENIZER_TEXTS = [
    "Hello, world!",
    "I have 123 apples and 4567 oranges.",
    "It's 12:45, isn't it?",
    "  multiple   spaces\nand newline",
    "café naïve 🚀 日本語",
    "<|im_start|>user\nHi<|im_end|>\n",
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
]


def run(cmd: list[str], env: dict | None = None, check: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
    e = os.environ.copy()
    e.setdefault("LLAMA_ARG_LOG_DISABLE", "1")
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd=str(ROOT), env=e, text=True, capture_output=True, check=check, timeout=timeout)


def find_prefix() -> Path | None:
    for var in ("PREFIX", "TERMUX_PREFIX"):
        v = os.environ.get(var)
        if v and (Path(v) / "include" / "llama.h").exists():
            return Path(v)
    for p in ("/data/data/com.termux/files/usr", "/usr/local", "/usr", "/opt/homebrew"):
        if (Path(p) / "include" / "llama.h").exists():
            return Path(p)
    return None


def ensure_llama_logits() -> bool:
    if not LLAMA_LOGITS_SRC.exists():
        return False
    if LLAMA_LOGITS.exists() and LLAMA_LOGITS.stat().st_mtime >= LLAMA_LOGITS_SRC.stat().st_mtime:
        return True
    if not shutil.which("clang++") and not shutil.which("g++"):
        return False
    prefix = find_prefix()
    if prefix is None:
        return False
    cxx = shutil.which("clang++") or shutil.which("g++")
    TARGET.mkdir(parents=True, exist_ok=True)
    cmd = [
        cxx, "-O2", "-std=c++17", "-Wno-deprecated-declarations",
        f"-I{prefix / 'include'}", str(LLAMA_LOGITS_SRC),
        f"-L{prefix / 'lib'}", "-lllama", f"-Wl,-rpath,{prefix / 'lib'}",
        "-o", str(LLAMA_LOGITS),
    ]
    cp = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    if cp.returncode != 0:
        print("warning: failed to build llama_logits reference tool:\n" + cp.stderr[-2000:], file=sys.stderr)
        return False
    return True


def parse_ids(s: str) -> list[int]:
    s = s.strip()
    a, b = s.find("["), s.rfind("]")
    if a == -1 or b == -1:
        return []
    return [int(x.strip()) for x in s[a + 1:b].split(",") if x.strip()]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def compare(ref: np.ndarray, ours: np.ndarray) -> dict:
    top_ref = np.argsort(-ref)[:5]
    top_ours = np.argsort(-ours)[:5]
    return {
        "cosine": cosine(ref, ours),
        "max_abs": float(np.max(np.abs(ref - ours))),
        "mean_abs": float(np.mean(np.abs(ref - ours))),
        "top1_ref": int(top_ref[0]),
        "top1_ours": int(top_ours[0]),
        "top1_match": bool(top_ref[0] == top_ours[0]),
        "top5_overlap": int(len(set(top_ref.tolist()) & set(top_ours.tolist()))),
        "top5_ref": top_ref.tolist(),
        "top5_ours": top_ours.tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None, help="model filenames in ./models (default: all present)")
    ap.add_argument("--skip-e2e", action="store_true")
    args = ap.parse_args()

    if not RUSTLLM.exists():
        print("error: target/release/rustllm not found; run `cargo build --release` first", file=sys.stderr)
        return 2
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    llama_tok = shutil.which("llama-tokenize")
    ref_logits_ok = ensure_llama_logits()
    has_llama = bool(ref_logits_ok and (shutil.which("llama-cli") or shutil.which("llama-tokenize")))

    selected = args.models or [m for m in MODELS if (MODELS_DIR / m).exists()]
    if not selected:
        print("No models found in ./models. Download SmolLM2-135M-Instruct or Qwen2.5-0.5B-Instruct GGUF Q4_K_M first.")
        return 2

    report: dict = {"tokenizer": [], "logits": [], "e2e": [], "llama_reference_available": has_llama}

    # ------------------------------------------------------------------ tokenizer
    for model_file in selected:
        model_path = MODELS_DIR / model_file
        if not model_path.exists():
            print(f"skip missing model {model_file}")
            continue
        for text in TOKENIZER_TEXTS:
            ours_cp = run([str(RUSTLLM), "tokenize", "-m", str(model_path), "-p", text, "--ids-only"])
            ours_ids = parse_ids(ours_cp.stdout)
            row = {"model": model_file, "text": text, "rustllm": ours_ids, "match": None, "llama_cpp": None}
            if llama_tok:
                ref_cp = run([llama_tok, "-m", str(model_path), "-p", text, "--ids", "--no-escape", "--log-disable"])
                ref_ids = parse_ids(ref_cp.stdout)
                row["llama_cpp"] = ref_ids
                row["match"] = ours_ids == ref_ids
            report["tokenizer"].append(row)
    tok_fail = [r for r in report["tokenizer"] if r["match"] is False]

    # ------------------------------------------------------------------ logits
    with tempfile.TemporaryDirectory(prefix="rustllm_parity_") as tmpdir:
        tmp = Path(tmpdir)
        for model_file in selected:
            model_path = MODELS_DIR / model_file
            if not model_path.exists():
                continue
            spec = MODELS[model_file]
            for pi, prompt in enumerate(spec["prompts"]):
                ids = parse_ids(run([str(RUSTLLM), "tokenize", "-m", str(model_path), "-p", prompt, "--ids-only"]).stdout)
                ours_f16 = tmp / f"{model_file}_{pi}_ours_f16.bin"
                run([str(RUSTLLM), "logits", "-m", str(model_path), "-p", prompt, "-o", str(ours_f16)])
                ours_logits = np.fromfile(ours_f16, dtype=np.float32)

                # Secondary configuration: Q8_0 KV cache.
                ours_q8_path = tmp / f"{model_file}_{pi}_ours_q8kv.bin"
                run([str(RUSTLLM), "logits", "-m", str(model_path), "-p", prompt, "--kv-cache", "q8_0", "-o", str(ours_q8_path)])
                ours_q8 = np.fromfile(ours_q8_path, dtype=np.float32)

                row = {
                    "model": model_file,
                    "prompt": prompt,
                    "tokens": ids,
                    "n_tokens": len(ids),
                    "rustllm_f16": None,
                    "rustllm_q8kv": None,
                    "llamacpp_canonical": None,
                    "llamacpp_default_repack": None,
                }
                if has_llama:
                    csv = ",".join(str(i) for i in ids)
                    ref_canon_path = tmp / f"{model_file}_{pi}_ref_canon.bin"
                    run([str(LLAMA_LOGITS), str(model_path), csv, str(ref_canon_path), "2", "f16"], env={"LLAMA_NO_EXTRA_BUFFERS": "1"})
                    ref_canon = np.fromfile(ref_canon_path, dtype=np.float32)
                    row["llamacpp_canonical"] = compare(ref_canon, ours_logits)
                    row["rustllm_q8kv"] = {
                        "vs_canonical": compare(ref_canon, ours_q8),
                        "cosine_vs_f16": cosine(ours_logits, ours_q8),
                    }
                    ref_def_path = tmp / f"{model_file}_{pi}_ref_default.bin"
                    run([str(LLAMA_LOGITS), str(model_path), csv, str(ref_def_path), "2", "f16"])
                    ref_def = np.fromfile(ref_def_path, dtype=np.float32)
                    row["llamacpp_default_repack"] = compare(ref_def, ours_logits)
                    row["llamacpp_default_vs_canonical_cos"] = cosine(ref_canon, ref_def)
                    row["rustllm_f16"] = {
                        "sum": float(ours_logits.sum()),
                        "mean": float(ours_logits.mean()),
                        "std": float(ours_logits.std()),
                        "top5": np.argsort(-ours_logits)[:5].tolist(),
                        "top5_values": np.sort(ours_logits)[::-1][:5].round(4).tolist(),
                    }
                else:
                    row["rustllm_f16"] = {
                        "sum": float(ours_logits.sum()),
                        "mean": float(ours_logits.mean()),
                        "std": float(ours_logits.std()),
                        "top5": np.argsort(-ours_logits)[:5].tolist(),
                        "top5_values": np.sort(ours_logits)[::-1][:5].round(4).tolist(),
                    }
                report["logits"].append(row)

        # ------------------------------------------------------------------ e2e
        if not args.skip_e2e:
            for model_file in selected:
                model_path = MODELS_DIR / model_file
                if not model_path.exists():
                    continue
                spec = MODELS[model_file]
                cp = run(
                    [str(RUSTLLM), "run", "-m", str(model_path), "--chat", "-p", spec["chat_prompt"], "-n", "24", "--temp", "0"],
                    timeout=300,
                )
                text = cp.stdout.strip()
                report["e2e"].append({
                    "model": model_file,
                    "prompt": spec["chat_prompt"],
                    "expected_substring": spec["chat_expect"],
                    "contains_expected": spec["chat_expect"].lower() in text.lower(),
                    "output": text,
                })

    # ------------------------------------------------------------------ markdown
    md = ["# rustllm parity verification", ""]
    md.append(f"- llama.cpp reference available: **{has_llama}**")
    md.append(f"- tokenizer comparisons: **{len(report['tokenizer'])}**, failures: **{len(tok_fail)}**")
    md.append("")
    md.append("## Tokenizer parity vs `llama-tokenize`")
    md.append("")
    md.append("| Model | Prompt | Match | Token count |")
    md.append("|---|---|---:|---:|")
    for r in report["tokenizer"]:
        disp = r["text"].replace("\n", "\\n")
        md.append(f"| {r['model']} | `{disp}` | {'PASS' if r['match'] else ('SKIP' if r['match'] is None else 'FAIL')} | {len(r['rustllm'])} |")
    md.append("")
    md.append("## Full-vocabulary logits parity (FP16 KV cache)")
    md.append("")
    if has_llama:
        md.append("Reference = llama.cpp via libllama with `LLAMA_NO_EXTRA_BUFFERS=1` (canonical ggml kernels). "
                  "The default llama.cpp mobile build repacks Q8_0/Q6_K tensors through KleidiAI (lossy per-row int8), "
                  "so its logits are also shown for transparency.")
        md.append("")
        md.append("| Model | Prompt | Ref | Cosine | Max abs | Mean abs | Top-1 match | Top-5 overlap |")
        md.append("|---|---|---|---:|---:|---:|---:|---:|")
        for r in report["logits"]:
            c = r["llamacpp_canonical"]
            if c:
                md.append(
                    f"| {r['model']} | `{r['prompt']}` | llama.cpp canonical | {c['cosine']:.6f} | {c['max_abs']:.4f} | "
                    f"{c['mean_abs']:.4f} | {'YES' if c['top1_match'] else 'NO'} ({c['top1_ref']} vs {c['top1_ours']}) | {c['top5_overlap']}/5 |"
                )
            q = r["rustllm_q8kv"]
            if q:
                qc = q["vs_canonical"]
                md.append(
                    f"| {r['model']} | `{r['prompt']}` | rustllm Q8_0 KV vs canonical | {qc['cosine']:.6f} | {qc['max_abs']:.4f} | "
                    f"{qc['mean_abs']:.4f} | {'YES' if qc['top1_match'] else 'NO'} ({qc['top1_ref']} vs {qc['top1_ours']}) | {qc['top5_overlap']}/5 |"
                )
            d = r["llamacpp_default_repack"]
            if d:
                md.append(
                    f"| {r['model']} | `{r['prompt']}` | rustllm vs llama.cpp default (KleidiAI repack) | {d['cosine']:.6f} | {d['max_abs']:.4f} | "
                    f"{d['mean_abs']:.4f} | {'YES' if d['top1_match'] else 'NO'} ({d['top1_ref']} vs {d['top1_ours']}) | {d['top5_overlap']}/5 |"
                )
    else:
        md.append("llama.cpp reference tooling/header not available on this host; logits parity skipped.")
    md.append("")
    if report["e2e"]:
        md.append("## End-to-end greedy chat tests (`--chat --temp 0`)")
        md.append("")
        md.append("| Model | Prompt | Expected | Result | Output |")
        md.append("|---|---|---|---|---|")
        for r in report["e2e"]:
            out = r["output"].replace("\n", "\\n").replace("|", "\\|")
            if len(out) > 160:
                out = out[:160] + "…"
            md.append(
                f"| {r['model']} | {r['prompt']} | `{r['expected_substring']}` | {'PASS' if r['contains_expected'] else 'WARN'} | `{out}` |"
            )
        md.append("")

    (RESULTS_DIR / "parity.md").write_text("\n".join(md) + "\n")
    (RESULTS_DIR / "parity.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n".join(md))
    print(f"\nWrote {RESULTS_DIR / 'parity.md'} and {RESULTS_DIR / 'parity.json'}")

    # Exit status: fail on tokenizer mismatches or canonical cosine < 0.999 / argmax mismatch.
    errors = 0
    if tok_fail:
        errors += 1
    for r in report["logits"]:
        c = r.get("llamacpp_canonical")
        if c and (c["cosine"] <= 0.999 or not c["top1_match"]):
            errors += 1
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
