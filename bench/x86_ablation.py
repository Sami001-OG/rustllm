#!/usr/bin/env python3
"""Temporary hosted x86 auto/scalar ablation on one fixed 128-token prompt."""
import json, math, os, struct, subprocess
from pathlib import Path

ROOT = Path.cwd()
BIN = ROOT / "target/release/rustllm"
MODEL = ROOT / "models/test.gguf"
PROMPT = ROOT / "logs/parity-prompt.txt"
LOGS = ROOT / "logs"
THREADS = "4"
CTX = "2048"

VARIANTS = [
    ("scalar", ["--backend", "scalar"], {}),
    ("auto_default", [], {}),
    ("auto_scalar_ops", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1"}),
    ("keep_rmsnorm", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_RMSNORM": "1"}),
    ("keep_silu", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_SILU": "1"}),
    ("keep_rope", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_ROPE": "1"}),
    ("keep_dot", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_DOT": "1"}),
    ("keep_softmax", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_SOFTMAX": "1"}),
    ("keep_wsum", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_WSUM": "1"}),
    ("keep_attention", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_ATTENTION": "1"}),
    ("keep_attn_score", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_ATTN_SCORE": "1"}),
    ("keep_attn_softmax", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_ATTN_SOFTMAX": "1"}),
    ("keep_attn_wsum", [], {"RUSTLLM_DIAG_SCALAR_OPS": "1", "RUSTLLM_DIAG_KEEP_ATTN_WSUM": "1"}),
    ("scalar_silu", [], {"RUSTLLM_DIAG_SCALAR_SILU": "1"}),
    ("scalar_rmsnorm", [], {"RUSTLLM_DIAG_SCALAR_RMSNORM": "1"}),
    ("scalar_rope", [], {"RUSTLLM_DIAG_SCALAR_ROPE": "1"}),
    ("scalar_dot", [], {"RUSTLLM_DIAG_SCALAR_DOT": "1"}),
    ("scalar_attention", [], {"RUSTLLM_DIAG_SCALAR_ATTENTION": "1"}),
    ("scalar_attn_score", [], {"RUSTLLM_DIAG_SCALAR_ATTN_SCORE": "1"}),
    ("scalar_attn_softmax", [], {"RUSTLLM_DIAG_SCALAR_ATTN_SOFTMAX": "1"}),
    ("scalar_attn_wsum", [], {"RUSTLLM_DIAG_SCALAR_ATTN_WSUM": "1"}),
]

def load(path):
    data = Path(path).read_bytes()
    return [v for v, in struct.iter_unpack("<f", data)]

def dot(a, b):
    return math.fsum(u * v for u, v in zip(a, b))

def compare(x, y):
    assert len(x) == len(y) > 0 and all(map(math.isfinite, x + y))
    denom = math.sqrt(dot(x, x) * dot(y, y))
    return {
        "cosine": dot(x, y) / denom,
        "max_abs": max(abs(a - b) for a, b in zip(x, y)),
        "top": x.index(max(x)),
        "other_top": y.index(max(y)),
    }

def common_prefix(a, b):
    n = 0
    for u, v in zip(a, b):
        if u != v:
            break
        n += 1
    return n

def run(args, env_extra, stdout_path, stderr_path):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("RUSTLLM_DIAG_"):
            env.pop(key)
    env.update(env_extra)
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        subprocess.run(args, env=env, stdout=out, stderr=err, check=True)

def main():
    tokens = subprocess.check_output(
        [str(BIN), "tokenize", "-m", str(MODEL), "--prompt-file", str(PROMPT), "--ids-only"],
        text=True,
    ).strip().splitlines()[-1]
    ids = json.loads(tokens)
    assert len(ids) == 128, f"expected 128 prompt tokens, got {len(ids)}"
    base = ["-m", str(MODEL), "--prompt-file", str(PROMPT), "-t", THREADS, "-c", CTX, "--kv-cache", "f16"]
    results = {}
    for name, extra, env_extra in VARIANTS:
        logits_path = LOGS / f"{name}.logits.bin"
        run([str(BIN), "logits", *base, *extra, "-o", str(logits_path)],
            env_extra, LOGS / f"{name}.logits.stdout", LOGS / f"{name}.logits.stderr")
        run([str(BIN), "run", *base, *extra, "-n", "8", "--temp", "0", "--stats"],
            env_extra, LOGS / f"{name}.text", LOGS / f"{name}.run.stderr")
        text = (LOGS / f"{name}.text").read_bytes()
        stderr = (LOGS / f"{name}.run.stderr").read_text(errors="replace")
        assert "generated 8 " in stderr, f"{name} did not generate 8 tokens"
        results[name] = {
            "logits": load(logits_path),
            "text_bytes_hex": text.hex(),
            "text": text.decode("utf-8", "replace"),
            "run_stderr": stderr,
        }
    scalar = results["scalar"]["logits"]
    auto = results["auto_default"]["logits"]
    lscpu = subprocess.check_output(["lscpu"], text=True)
    cpu = [line.strip() for line in lscpu.splitlines()
           if line.startswith("Model name:") or line.startswith("Flags:")]
    summary = {"prompt_tokens": len(ids), "prompt_ids": ids, "cpu": cpu, "variants": {}}
    for name, item in results.items():
        stats_lines = [line for line in item["run_stderr"].splitlines()
                       if "loaded in" in line or "generated " in line
                       or "CPU raw Q4_K/Q6_K:" in line or "packed weights:" in line]
        if name == "scalar":
            assert any("backend=Scalar" in line for line in stats_lines), stats_lines
        else:
            assert any("backend=Auto" in line for line in stats_lines), (name, stats_lines)
            assert any("AVX-512 VNNI" in line for line in stats_lines), (name, stats_lines)
            if name != "auto_norepack":
                assert any("packed weights:" in line for line in stats_lines), (name, stats_lines)
        summary["variants"][name] = {
            "vs_scalar": compare(item["logits"], scalar),
            "vs_auto_default": compare(item["logits"], auto),
            "greedy_text": item["text"],
            "greedy_hex": item["text_bytes_hex"],
            "greedy_matches_scalar": item["text_bytes_hex"] == results["scalar"]["text_bytes_hex"],
            "greedy_matches_auto_default": item["text_bytes_hex"] == results["auto_default"]["text_bytes_hex"],
            "common_prefix_vs_scalar": common_prefix(item["text_bytes_hex"], results["scalar"]["text_bytes_hex"]),
            "stats": stats_lines,
        }
    (LOGS / "ablation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "stats"}
                      for k, v in summary["variants"].items()}, indent=2))

if __name__ == "__main__":
    main()
