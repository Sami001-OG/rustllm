"""Strict, self-verifying NVIDIA CUDA check for rustllm.

Runs the real GPU parity tests, verifies CPU-vs-GPU logits and byte-identical
greedy generation across off / partial / auto layer placement, checks that all
GPU-pinned layers run without CPU packed weights, benchmarks 0.5B and 3B on the
T4, smoke-tests the latest GitHub release CUDA binary, and prints a markdown
results table. Only small verifier logs and a report are saved; models are
cached under models/ and deleted by the notebook if requested.
"""
import argparse
import json
import math
import platform
import re
import shutil
import statistics
import struct
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from cloud_model import MODELS, fetch

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "The first 100 prime numbers are 2, 3, 5, 7,"
BINARY = ROOT / "target/release/rustllm"


def run_capture(cmd, timeout=1200, cwd=ROOT):
    print("+", *cmd, flush=True)
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, timeout=timeout)
    out = proc.stdout.decode(errors="replace")
    err = proc.stderr.decode(errors="replace")
    if proc.returncode != 0:
        print(out[-2000:], flush=True)
        print(err[-2000:], flush=True)
        proc.check_returncode()
    return proc.stdout, err


def read_logits(path):
    data = Path(path).read_bytes()
    if len(data) % 4:
        raise ValueError(f"logits file size {len(data)} is not a multiple of 4")
    return struct.unpack(f"<{len(data) // 4}f", data)


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(na * nb, 1e-30)


def argmax(v):
    return max(range(len(v)), key=v.__getitem__)


def parse_plan_layers(text):
    m = re.search(r"pinned (\d+)/(\d+) layers", text)
    if not m:
        raise ValueError("could not parse planned GPU layers from plan output")
    return int(m.group(1)), int(m.group(2))


def parse_stats(label, err):
    loaded = re.search(
        r"loaded in [\d.]+ ms \| prompt_tokens=(\d+) \| threads=(\d+) "
        r"backend=([A-Za-z0-9]+) kv=([A-Za-z0-9_]+) ctx=(\d+)",
        err,
    )
    if not loaded:
        raise ValueError(f"{label}: missing loaded/stats line")
    gpu = re.search(r"GPU: Cuda device .*?, pinned (\d+) layers", err)
    rates = re.search(
        r"prefill ([\d.]+) ms \(([\d.]+) tok/s\) \| TTFT ([\d.]+) ms "
        r"\| decode (\d+) tok in [\d.]+ ms \(([\d.]+) tok/s\) \| generated (\d+)",
        err,
    )
    if not rates:
        raise ValueError(f"{label}: missing prefill/decode timing line")
    return {
        "threads": int(loaded.group(2)),
        "backend": loaded.group(3),
        "kv": loaded.group(4),
        "pinned": int(gpu.group(1)) if gpu else 0,
        "prefill_tok_s": float(rates.group(2)),
        "ttft_ms": float(rates.group(3)),
        "decode_tok_s": float(rates.group(5)),
        "generated": int(rates.group(6)),
        "packed_zero": "packed weights: 0.0 MiB" in err,
        "has_gpu_line": bool(gpu),
    }


def check_tests(out, skip):
    data = {}
    if skip:
        return data
    cargo = ["cargo", "test", "--locked", "--release", "-p", "rustllm-gpu-cuda", "--features", "cuda"]
    unit = subprocess.run(cargo + ["--lib", "--", "--nocapture"], cwd=ROOT, capture_output=True, timeout=1800)
    (out / "cuda_lib_tests.log").write_bytes(unit.stdout + unit.stderr)
    unit.check_returncode()
    unit_text = (unit.stdout + unit.stderr).decode(errors="replace")
    if "skipping CUDA runtime parity" in unit_text or "CUDA device:" not in unit_text:
        raise ValueError("CUDA kernel parity test did not execute on hardware")
    parity = subprocess.run(
        cargo + ["--test", "gpu_parity", "--", "--ignored", "--nocapture"],
        cwd=ROOT, capture_output=True, timeout=1800,
    )
    (out / "gpu_parity.log").write_bytes(parity.stdout + parity.stderr)
    parity.check_returncode()
    ptext = (parity.stdout + parity.stderr).decode(errors="replace")
    if "skipping gpu_parity" in ptext or "skipping gpu_parity_qwen2" in ptext:
        raise ValueError("GPU parity skipped (no device executed)")
    matches = re.findall(r"gpu_parity(?:|_qwen2[^\n]*): cosine ([\d.]+) max_abs ([\d.]+)", ptext)
    if len(matches) < 2:
        raise ValueError("expected Llama and Qwen2 synthetic GPU parity results")
    results = [(float(c), float(m)) for c, m in matches]
    for c, m in results:
        if c < 0.9999 or m >= 1e-3:
            raise ValueError(f"synthetic GPU parity failed: cosine={c} max_abs={m}")
    data["synthetic"] = {"cosine": results[0][0], "max_abs": results[0][1]}
    data["synthetic_qwen2"] = [
        {"cosine": c, "max_abs": m} for c, m in results[1:]
    ]
    return data


def plan_layers(model):
    out, err = run_capture([
        str(BINARY), "plan", "-m", str(model), "--gpu-layers", "auto",
    ])
    text = out + err
    (Path(tempfile.gettempdir()) / "rustllm_plan_last.txt").write_text(text)
    return parse_plan_layers(text)


def logits_check(out, model, layers, expected_total):
    gpu = layers != "off"
    dst = out / f"logits_{layers}.bin"
    cmd = [
        str(BINARY), "logits", "-m", str(model), "-p", PROMPT, "-c", "256",
        "-t", "2", "--kv-cache", "f16", "--gpu-layers", layers, "--output", str(dst),
    ]
    if gpu:
        cmd.append("--gpu-strict")
    _, err = run_capture(cmd)
    (out / f"logits_{layers}.log").write_text(err)
    gpu_line = re.search(r"GPU: Cuda device .*?, pinned (\d+) layers", err)
    pinned = int(gpu_line.group(1)) if gpu_line else 0
    if gpu:
        if not gpu_line:
            raise ValueError(f"logits {layers}: GPU did not execute")
        expect = expected_total if layers == "auto" else int(layers)
        if pinned != expect:
            raise ValueError(f"logits {layers}: pinned {pinned} != {expect}")
        if layers == "auto" and "packed weights: 0.0 MiB" not in err:
            raise ValueError("logits auto: packed CPU weights were not zero")
    return read_logits(dst), dst


def generate(out, model, layers, n_tokens, tag):
    gpu = layers != "off"
    cmd = [
        str(BINARY), "run", "-m", str(model), "-p", PROMPT, "-c", "512",
        "-n", str(n_tokens), "-t", "2", "--temp", "0", "--kv-cache", "f16",
        "--stats", "--gpu-layers", layers,
    ]
    if gpu:
        cmd.append("--gpu-strict")
    stdout, err = run_capture(cmd, timeout=1800)
    stdout_path = out / f"{tag}_{layers}.txt"
    stdout_path.write_bytes(stdout)
    (out / f"{tag}_{layers}.log").write_text(err)
    stats = parse_stats(f"{tag} {layers}", err)
    if stats["kv"] != "F16":
        raise ValueError(f"{tag} {layers}: expected kv=F16, got {stats['kv']}")
    if stats["threads"] < 2:
        raise ValueError(f"{tag} {layers}: default thread selection returned {stats['threads']}")
    if stats["backend"] == "Scalar":
        raise ValueError(f"{tag} {layers}: default CPU backend resolved to Scalar")
    if not stdout.strip():
        raise ValueError(f"{tag} {layers}: no generated text")
    if gpu:
        if not stats["has_gpu_line"]:
            raise ValueError(f"{tag} {layers}: GPU did not execute")
        expect = None
        if layers != "auto":
            expect = int(layers)
        if expect is not None and stats["pinned"] != expect:
            raise ValueError(f"{tag} {layers}: pinned {stats['pinned']} != {expect}")
        if layers == "auto" and not stats["packed_zero"]:
            raise ValueError(f"{tag} auto: expected `packed weights: 0.0 MiB` (no CPU repacking)")
    return stdout, stats


def kv_cache_check(out, model):
    _, err = run_capture([
        str(BINARY), "run", "-m", str(model), "-p", "Hi", "-n", "1", "-t", "2",
        "--temp", "0", "--gpu-layers", "off", "--kv-cache", "q8_0", "--no-repack", "--stats",
    ])
    (out / "kv_q8_cpu.log").write_text(err)
    m = re.search(r"kv=([A-Za-z0-9_]+)", err)
    if not m or m.group(1) != "Q8_0":
        raise ValueError(f"--kv-cache q8_0 was not respected on CPU run (got {m.group(1) if m else None})")
    return True


def release_smoke(out, model):
    url = "https://github.com/Sami001-OG/rustllm/releases/latest/download/rustllm-linux-x86_64-cuda.tar.gz"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tgz = Path(tmp) / "rustllm-linux-x86_64-cuda.tar.gz"
            urllib.request.urlretrieve(url, tgz)
            with tarfile.open(tgz, "r:gz") as tf:
                members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith("rustllm")]
                if not members:
                    raise ValueError("release archive has no rustllm binary")
                tf.extract(members[0], Path(tmp))
                binary = Path(tmp) / members[0].name
                binary.chmod(0o755)
            out_log, err_log = run_capture([str(binary), "--help"])
            text = out_log + err_log
            if "rustllm" not in text:
                raise ValueError("release binary --help failed")
            try:
                pout, perr = run_capture([
                    str(binary), "plan", "-m", str(model), "--gpu-layers", "auto",
                    "--gpu-strict",
                ])
                plan_text = pout + perr
                (out / "release_smoke.log").write_text(plan_text)
                if "GPU backend:" not in plan_text and "GPU:" not in plan_text:
                    raise ValueError("release binary --gpu-strict did not select GPU")
                return {"ok": True, "note": "latest release plan --gpu-strict probe succeeded"}
            except Exception as exc:
                (out / "release_smoke.log").write_text(str(exc))
                return {"ok": False, "note": f"release plan --gpu-strict probe failed: {exc}"}
    except Exception as exc:
        (out / "release_smoke.log").write_text(str(exc))
        return {"ok": False, "note": f"release download/smoke failed: {exc}"}


def experiment(args, data):
    out = args.out
    data["revision"] = run_capture(["git", "rev-parse", "HEAD"])[0].decode().strip()
    data["hardware"] = run_capture([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv",
    ])[0].decode().strip()
    (out / "rust.log").write_bytes(run_capture(["rustc", "-Vv"])[0])
    data["tests"] = check_tests(out, args.skip_tests)
    if not args.skip_build:
        (out / "build.log").write_bytes(
            run_capture(["cargo", "build", "--locked", "--release", "-p", "rustllm-cli",
                         "--bin", "rustllm", "--features", "cuda"], timeout=2400)[0]
        )

    small = fetch(args.size, ROOT / "models" / f"cloud-{args.size}.gguf")
    large = fetch(args.size_large, ROOT / "models" / f"cloud-{args.size_large}.gguf")

    small_pinned, small_total = plan_layers(small)
    if small_pinned != small_total:
        raise ValueError(f"{args.size}: planner pinned only {small_pinned}/{small_total} layers on GPU")
    large_pinned, large_total = plan_layers(large)
    if large_pinned != large_total:
        raise ValueError(f"{args.size_large}: planner pinned only {large_pinned}/{large_total} layers on GPU")
    data["small"] = {"size": args.size, "layers_total": small_total, "layers_pinned": small_pinned}
    data["large"] = {"size": args.size_large, "layers_total": large_total, "layers_pinned": large_pinned}

    # 1. Logits parity: off vs 8 vs auto (typed `--gpu-layers`).
    ref_logits, _ = logits_check(out, small, "off", small_total)
    data["logits"] = {}
    for layers in ("8", "auto"):
        got, _ = logits_check(out, small, layers, small_total)
        c = cosine(ref_logits, got)
        m = max((abs(x - y) for x, y in zip(ref_logits, got)), default=0.0)
        same_arg = argmax(ref_logits) == argmax(got)
        data["logits"][layers] = {"cosine": c, "max_abs": m, "argmax": argmax(got),
                                  "argmax_match": same_arg}
        if c < 0.9999 or not same_arg or m >= 1e-3:
            raise ValueError(f"logits {layers}: cosine {c} max_abs {m} argmax_match {same_arg}")

    # 2. Greedy generation parity: 48 tokens, off == 8 == auto byte-for-byte.
    text_off, stats_off = generate(out, small, "off", 48, "small")
    text_8, stats_8 = generate(out, small, "8", 48, "small")
    text_auto, stats_auto = generate(out, small, "auto", 48, "small")
    if not (text_off == text_8 == text_auto):
        raise ValueError("greedy 48-token text differs across off/8/auto")
    if stats_auto["generated"] < 48:
        raise ValueError("greedy auto generation stopped early")
    data["greedy"] = {"tokens": 48, "identical": True}
    data["small"].update({
        "cpu_decode_tok_s": stats_off["decode_tok_s"],
        "cpu_prefill_tok_s": stats_off["prefill_tok_s"],
        "gpu_decode_tok_s": stats_auto["decode_tok_s"],
        "gpu_prefill_tok_s": stats_auto["prefill_tok_s"],
        "hybrid_decode_tok_s": stats_8["decode_tok_s"],
        "packed_cpu_zero": stats_auto["packed_zero"],
        "kv": stats_auto["kv"],
        "threads": stats_auto["threads"],
        "backend": stats_auto["backend"],
        "speedup": stats_auto["decode_tok_s"] / max(stats_off["decode_tok_s"], 1e-9),
    })
    if stats_auto["decode_tok_s"] < 30.0:
        raise ValueError(
            f"T4 decode speed {stats_auto['decode_tok_s']:.1f} tok/s is below the 30 tok/s floor"
        )
    warnings = []
    if stats_auto["decode_tok_s"] < 80.0:
        warnings.append(
            f"{args.size} decode {stats_auto['decode_tok_s']:.1f} tok/s is below the 80 tok/s target"
        )
    data["kv_q8_cpu_respected"] = kv_cache_check(out, small)

    # 3. Larger model showcase.
    text_large, stats_large = generate(out, large, "auto", 24, "large")
    data["large"].update({
        "gpu_decode_tok_s": stats_large["decode_tok_s"],
        "gpu_prefill_tok_s": stats_large["prefill_tok_s"],
        "packed_cpu_zero": stats_large["packed_zero"],
        "kv": stats_large["kv"],
        "text_prefix": " ".join(text_large.decode(errors="replace").split())[:80],
    })
    if not stats_large["packed_zero"]:
        raise ValueError(f"{args.size_large} auto run kept CPU packed weights")
    if stats_large["decode_tok_s"] < 15.0:
        warnings.append(
            f"{args.size_large} decode {stats_large['decode_tok_s']:.1f} tok/s is below the 15 tok/s target"
        )
    data["warnings"] = warnings

    # 4. Latest GitHub release CUDA binary smoke.
    data["release_smoke"] = release_smoke(out, small)

    # 5. Verified markdown table.
    lines = [
        "| Model | GPU layers | Logits cosine | Max abs err | Greedy 48B identical | CPU decode tok/s | GPU decode tok/s | Speedup | GPU prefill tok/s | CPU packed |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
        f"| {args.size} Q4_K_M | {small_pinned}/{small_total} | "
        f"{data['logits']['auto']['cosine']:.7f} | {data['logits']['auto']['max_abs']:.6f} | "
        f"yes (off/8/auto) | {stats_off['decode_tok_s']:.2f} | "
        f"{stats_auto['decode_tok_s']:.2f} | {data['small']['speedup']:.2f}x | "
        f"{stats_auto['prefill_tok_s']:.2f} | 0.0 MiB |",
        f"| {args.size_large} Q4_K_M | {large_pinned}/{large_total} | "
        f"- | - | - | - | {stats_large['decode_tok_s']:.2f} | - | "
        f"{stats_large['prefill_tok_s']:.2f} | 0.0 MiB |",
    ]
    table = "\n".join(lines)
    data["markdown_table"] = table
    (out / "RESULTS.md").write_text(table + "\n")
    print("\n" + table + "\n", flush=True)
    for w in warnings:
        print("WARNING:", w, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=MODELS, default="0.5B")
    parser.add_argument("--size-large", choices=MODELS, default="3B")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = dict(status="incomplete", platform=platform.platform(), prompt=PROMPT,
                size=args.size, size_large=args.size_large,
                sha256=MODELS[args.size][2], sha256_large=MODELS[args.size_large][2])
    try:
        experiment(args, data)
        data["status"] = "passed"
    except Exception as exc:
        data.update(status="failed", error=str(exc))
        raise
    finally:
        (args.out / "report.json").write_text(json.dumps(data, indent=2, default=str) + "\n")
        print(shutil.make_archive(str(args.out), "zip", root_dir=args.out))
