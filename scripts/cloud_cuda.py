"""Run a strict, interactive CUDA check and export logs, never the model."""
import argparse
import json
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess

from cloud_model import MODELS, fetch

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "The first 100 prime numbers are 2, 3, 5, 7,"


def run(log, cmd, timeout=1200):
    print("+", *cmd, flush=True)
    with log.open("wb") as output:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, timeout=timeout)
    text = log.read_text(errors="replace")
    print(text[-1500:], flush=True)
    proc.check_returncode()
    return text


def check_parity(log):
    match = re.search(r"gpu_parity: cosine ([\d.]+) max_abs ([\d.]+)", log)
    if not match or "skipping gpu_parity" in log:
        raise ValueError("CUDA parity did not execute on hardware")
    cosine, error = map(float, match.groups())
    if not (cosine >= 0.9999 and error < 1e-4):
        raise ValueError("Synthetic hybrid parity failed")
    return {"cosine": cosine, "max_abs": error}


def measure(out, model, layers, step):
    gpu = layers != "off"
    cmd = [str(ROOT / "target/release/rustllm"), "run", "-m", str(model),
           "-p", PROMPT, "-c", "256", "-n", "17", "-t", "2", "--temp", "0",
           "--kv-cache", "f16", "--stats", "--no-repack", "--gpu-layers", layers]
    if gpu:
        cmd.append("--gpu-strict")
    name = f"{'cuda' if gpu else 'cpu'}-{step}"
    print(name, flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=600)
    log = proc.stderr.decode(errors="replace")
    (out / f"{name}.log").write_text(log)
    (out / f"{name}.txt").write_bytes(proc.stdout)
    print(log, flush=True)
    proc.check_returncode()
    pinned = re.search(r"GPU: Cuda device .*?, pinned (\d+) layers", log)
    count = int(pinned[1]) if pinned else 0
    if gpu != (count > 0) or (gpu and layers != "auto" and count != int(layers)):
        raise ValueError("Unexpected CUDA layer placement")
    rates = re.search(r"prefill [\d.]+ ms \(([\d.]+) tok/s\) \| TTFT ([\d.]+) ms "
                      r"\| decode 16 tok in [\d.]+ ms \(([\d.]+) tok/s\) \| generated 17\b", log)
    if not rates or not proc.stdout.strip() or "kv=F16" not in log:
        raise ValueError("Incomplete generation or unexpected KV cache")
    return proc.stdout, dict(pinned=count, prefill=float(rates[1]), ttft_ms=float(rates[2]),
                             decode=float(rates[3]))


def experiment(args, data):
    out = args.out
    data["revision"] = run(out / "revision.log", ["git", "rev-parse", "HEAD"]).strip()
    data["hardware"] = run(out / "gpu.log", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                            "--format=csv"]).strip()
    run(out / "rust.log", ["rustc", "-Vv"])
    cargo = ["cargo", "test", "--locked", "--release", "-p", "rustllm-gpu-cuda", "--features", "cuda"]
    unit = run(out / "unit.log", cargo + ["--lib", "--", "--nocapture"])
    if "skipping CUDA runtime parity" in unit or "CUDA device:" not in unit:
        raise ValueError("CUDA kernel parity did not execute on hardware")
    parity = run(out / "parity.log", cargo + ["--test", "gpu_parity", "--", "--ignored", "--nocapture"])
    data["synthetic"] = check_parity(parity)
    run(out / "build.log", ["cargo", "build", "--release", "--locked", "-p", "rustllm-cli",
                            "--bin", "rustllm", "--features", "cuda"])
    model = fetch(args.size, ROOT / "models" / f"cloud-{args.size}.gguf")
    data["samples"] = {"cpu": [], "cuda": []}
    reference = None
    for i in range(1, args.repeat + 1):
        for mode in (("cpu", "cuda") if i % 2 else ("cuda", "cpu")):
            text, sample = measure(out, model, args.layers if mode == "cuda" else "off", i)
            data["samples"][mode].append(sample)
            if reference is None:
                reference = text
            elif text != reference:
                raise ValueError("Greedy output bytes differ; inspect the saved CPU and CUDA outputs")
    data["greedy_bytes_match"] = True
    data["medians"] = {mode: {key: statistics.median(r[key] for r in rows)
                              for key in ("prefill", "decode", "ttft_ms")}
                       for mode, rows in data["samples"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=MODELS, default="1.5B")
    parser.add_argument("--layers", default="1", help="positive integer or auto")
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.layers != "auto" and not re.fullmatch("[1-9][0-9]*", args.layers):
        parser.error("--layers must be a positive integer or auto")
    args.out.mkdir(parents=True, exist_ok=False)
    data = dict(status="incomplete", platform=platform.platform(), size=args.size,
                sha256=MODELS[args.size][2], layers=args.layers, repeat=args.repeat, prompt=PROMPT)
    try:
        experiment(args, data)
        data["status"] = "passed"
        print(data["medians"])
    except Exception as exc:
        data.update(status="failed", error=str(exc))
        raise
    finally:
        (args.out / "report.json").write_text(json.dumps(data, indent=2) + "\n")
        print(shutil.make_archive(str(args.out), "zip", root_dir=args.out))
