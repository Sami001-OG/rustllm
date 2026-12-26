#!/usr/bin/env python3
"""Tokenizer + full-vocabulary logit parity for the real OLMoE-1B-7B MoE GGUF.

Uses the local transient model file (not committed) and compares against
canonical llama.cpp via `llama-tokenize` and `tools/llama_logits.cpp`
(`LLAMA_NO_EXTRA_BUFFERS=1`). Writes JSON and Markdown reports under
`bench/results/`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "target" / "release"
RESULTS_DIR = ROOT / "bench" / "results"
RUSTLLM = TARGET / "rustllm"
LLAMA_LOGITS = TARGET / "llama_logits"
MODEL_FILE = "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf"
MODEL = ROOT / "models" / MODEL_FILE

TEXTS = [
    "Hello, world!",
    "I have 123 apples and 4567 oranges.",
    "It's 12:45, isn't it?",
    "  multiple   spaces\nand newline",
    "café naïve 🚀 日本語",
]
PROMPTS = [
    "The capital of France is",
    "Write a short paragraph about the ocean.",
    "1, 2, 3, 4, 5",
]


def run(cmd, env=None, timeout=1800):
    e = os.environ.copy()
    e.setdefault("LLAMA_ARG_LOG_DISABLE", "1")
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd=str(ROOT), env=e, text=True, capture_output=True, timeout=timeout)


def parse_ids(s):
    s = s.strip()
    a, b = s.find("["), s.rfind("]")
    if a == -1 or b == -1:
        return []
    return [int(x.strip()) for x in s[a + 1 : b].split(",") if x.strip()]


def cosine(a, b):
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / d) if d > 0 else 0.0


def compare(ref, ours):
    top_r = np.argsort(-ref)[:5]
    top_o = np.argsort(-ours)[:5]
    return {
        "cosine": cosine(ref, ours),
        "max_abs": float(np.max(np.abs(ref - ours))),
        "mean_abs": float(np.mean(np.abs(ref - ours))),
        "top1_ref": int(top_r[0]),
        "top1_ours": int(top_o[0]),
        "top1_match": bool(top_r[0] == top_o[0]),
        "top5_overlap": int(len(set(top_r.tolist()) & set(top_o.tolist()))),
        "top5_ref": top_r.tolist(),
        "top5_ours": top_o.tolist(),
    }


def main() -> int:
    if not MODEL.exists():
        print(f"missing {MODEL}", file=sys.stderr)
        return 2
    if not RUSTLLM.exists() or not LLAMA_LOGITS.exists():
        print("missing target/release/rustllm or llama_logits", file=sys.stderr)
        return 2
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    llama_tok = shutil.which("llama-tokenize")
    report = {
        "model": MODEL_FILE,
        "model_bytes": MODEL.stat().st_size,
        "tokenizer": [],
        "logits": [],
    }
    for text in TEXTS:
        ours = parse_ids(run([str(RUSTLLM), "tokenize", "-m", str(MODEL), "-p", text, "--ids-only"]).stdout)
        row = {"text": text, "rustllm": ours, "match": None, "llama_cpp": None}
        if llama_tok:
            ref = parse_ids(
                run([llama_tok, "-m", str(MODEL), "-p", text, "--ids", "--no-escape", "--log-disable"]).stdout
            )
            row["llama_cpp"] = ref
            row["match"] = ours == ref
        report["tokenizer"].append(row)
        print(f"tok match={row['match']} len={len(ours)} {text!r}", file=sys.stderr)

    with tempfile.TemporaryDirectory(prefix="rustllm_olmoe_parity_") as td:
        tmp = Path(td)
        for pi, prompt in enumerate(PROMPTS):
            ids = parse_ids(run([str(RUSTLLM), "tokenize", "-m", str(MODEL), "-p", prompt, "--ids-only"]).stdout)
            ours_p = tmp / f"ours_{pi}.bin"
            cp = run(
                [
                    str(RUSTLLM),
                    "logits",
                    "-m",
                    str(MODEL),
                    "-p",
                    prompt,
                    "-o",
                    str(ours_p),
                    "-c",
                    "256",
                    "--no-repack",
                    "-t",
                    "2",
                ]
            )
            if cp.returncode != 0:
                print(cp.stderr[-1000:], file=sys.stderr)
                return 3
            ours = np.fromfile(ours_p, dtype=np.float32)
            csv = ",".join(str(i) for i in ids)
            ref_p = tmp / f"ref_{pi}.bin"
            cp = run(
                [str(LLAMA_LOGITS), str(MODEL), csv, str(ref_p), "2", "f16"],
                env={"LLAMA_NO_EXTRA_BUFFERS": "1"},
            )
            if cp.returncode != 0:
                print(cp.stderr[-1000:], file=sys.stderr)
                return 4
            ref = np.fromfile(ref_p, dtype=np.float32)
            row = {
                "prompt": prompt,
                "tokens": ids,
                "n_tokens": len(ids),
                "canonical_f16": compare(ref, ours),
            }
            # Secondary: Q8_0 KV cache.
            ours_q8_p = tmp / f"ours_{pi}_q8.bin"
            cp = run(
                [
                    str(RUSTLLM),
                    "logits",
                    "-m",
                    str(MODEL),
                    "-p",
                    prompt,
                    "-o",
                    str(ours_q8_p),
                    "-c",
                    "256",
                    "--no-repack",
                    "--kv-cache",
                    "q8_0",
                    "-t",
                    "2",
                ]
            )
            if cp.returncode == 0:
                ours_q8 = np.fromfile(ours_q8_p, dtype=np.float32)
                row["q8_0_kv_vs_canonical"] = compare(ref, ours_q8)
                row["q8_0_kv_cosine_vs_f16"] = cosine(ours, ours_q8)
            else:
                row["q8_0_kv_error"] = cp.stderr[-400:]
            report["logits"].append(row)
            c = row["canonical_f16"]
            print(
                f"prompt {pi}: cosine={c['cosine']:.6f} max_abs={c['max_abs']:.4f} "
                f"mean_abs={c['mean_abs']:.4f} top1={c['top1_ours']}/{c['top1_ref']} match={c['top1_match']} "
                f"top5={c['top5_overlap']}/5",
                file=sys.stderr,
            )

    (RESULTS_DIR / "olmoe_parity.json").write_text(json.dumps(report, indent=2))
    md = ["# OLMoE-1B-7B real MoE parity report", ""]
    md.append(f"- Model: `{MODEL_FILE}` ({report['model_bytes']} bytes)")
    md.append(f"- Tokenizer: {sum(1 for r in report['tokenizer'] if r['match'])}/{len(report['tokenizer'])} exact matches vs `llama-tokenize`")
    md.append("")
    md.append("| Prompt | Tokens | Cosine | Max abs | Mean abs | Top-1 (ours/ref) | Match | Top-5 overlap |")
    md.append("|---|---:|---:|---:|---:|---|---|---:|")
    for r in report["logits"]:
        c = r["canonical_f16"]
        md.append(
            f"| {r['prompt']} | {r['n_tokens']} | {c['cosine']:.6f} | {c['max_abs']:.4f} | {c['mean_abs']:.4f} | "
            f"{c['top1_ours']} / {c['top1_ref']} | {c['top1_match']} | {c['top5_overlap']}/5 |"
        )
    md.append("")
    md.append("Q8_0 KV-cache check:")
    md.append("")
    md.append("| Prompt | Cosine vs canonical | Top-1 match | Cosine vs F16 |")
    md.append("|---|---:|---|---:|")
    for r in report["logits"]:
        if "q8_0_kv_vs_canonical" in r:
            q = r["q8_0_kv_vs_canonical"]
            md.append(
                f"| {r['prompt']} | {q['cosine']:.6f} | {q['top1_match']} | {r['q8_0_kv_cosine_vs_f16']:.6f} |"
            )
    md.append("")
    (RESULTS_DIR / "olmoe_parity.md").write_text("\n".join(md) + "\n")
    print(f"wrote {RESULTS_DIR / 'olmoe_parity.json'} and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
