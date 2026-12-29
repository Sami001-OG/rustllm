#!/usr/bin/env python3
"""Paired CPU benchmark: rustllm-bench vs installed llama-bench (JSON only).

Measures one GGUF with the same thread count and measured prompt/decode token
counts on both engines, using the same number of measured repetitions.  It
prints one JSON document containing the raw per-repetition samples, the
per-engine medians and the ratios of those medians.

Matching rules:
  * Prompt tokens come from `rustllm tokenize --ids-only` (the same tokenizer
    rustllm-bench uses) and are passed to llama-bench as `-p`.
  * --decode-tokens is the target number of *measured* decode forward passes.
    rustllm-bench is invoked with `--repeat 1 -n <target + 1>` per sample
    because its `-n` counts generated tokens and its measured decode count is
    normally one less (or even smaller if it stops on EOS).  Its reported
    `decode_tokens_measured` is then passed to llama-bench as `-n`, so the
    measured decode counts agree.  Zero measured decode tokens is an error.
  * Each pair alternates engine order. Separate llama-bench prefill and
    decode invocations allow decode to start at the prompt's KV depth.
  * Prompt text may be given directly or via --prompt-file; when
    --expected-prompt-tokens is set, the tokenized prompt length must match.
  * llama-bench child peak RSS is measured per invocation with wait4/ru_maxrss
    where available and compared descriptively with rustllm-bench VmHWM.
  * Any missing/incorrect token count, thread count, repetition count, or
    sample array is a hard error, as is a missing model or executable.

This script never downloads, builds, or modifies the model.  It writes only to
stdout unless --output is given, and it stops on the first failure.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT = "Write a short paragraph about the ocean."
DEFAULT_CTX = 2048
DEFAULT_REPEAT = 3
DEFAULT_DECODE_TOKENS = 32
DEFAULT_TIMEOUT = 1800


class BenchError(RuntimeError):
    pass


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return value


def tail(text: str, limit: int = 1200) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[-limit:]


def run_cmd(cmd: list[str], timeout: int, what: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd, cwd=str(ROOT), env=os.environ.copy(), text=True,
            capture_output=True, timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise BenchError(f"{what}: executable not found: {cmd[0]} ({exc})") from exc
    except PermissionError as exc:
        raise BenchError(f"{what}: cannot execute {cmd[0]} ({exc})") from exc
    except subprocess.TimeoutExpired as exc:
        raise BenchError(f"{what}: timed out after {timeout}s") from exc
    except OSError as exc:
        raise BenchError(f"{what}: failed to run {cmd[0]} ({exc})") from exc


def peak_rss_mb_from_rusage(ru) -> float | None:
    """Convert wait4 ru_maxrss to MiB (Linux/Android KiB, macOS bytes)."""
    try:
        raw = float(ru.ru_maxrss)
    except (AttributeError, TypeError, ValueError):
        return None
    if not math.isfinite(raw) or raw <= 0.0:
        return None
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def run_cmd_rss(
    cmd: list[str], timeout: int, what: str
) -> tuple[subprocess.CompletedProcess[str], float | None]:
    """Run cmd and, where wait4 exists, return that child's peak RSS in MiB.

    Using a temporary-file sink for stdout/stderr keeps os.wait4 as the only
    waiter, so the rusage belongs to exactly this invocation (unlike
    RUSAGE_CHILDREN, which is a running maximum over all children).
    """
    if not hasattr(os, "wait4"):
        return run_cmd(cmd, timeout, what), None
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(ROOT), env=os.environ.copy(),
                stdout=out_f, stderr=err_f,
            )
        except FileNotFoundError as exc:
            raise BenchError(f"{what}: executable not found: {cmd[0]} ({exc})") from exc
        except PermissionError as exc:
            raise BenchError(f"{what}: cannot execute {cmd[0]} ({exc})") from exc
        except OSError as exc:
            raise BenchError(f"{what}: failed to run {cmd[0]} ({exc})") from exc
        deadline = time.monotonic() + timeout
        while True:
            try:
                pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            except ChildProcessError as exc:
                raise BenchError(f"{what}: child process disappeared ({exc})") from exc
            if pid:
                break
            if time.monotonic() >= deadline:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    _, status, _ = os.wait4(proc.pid, 0)
                    proc.returncode = os.waitstatus_to_exitcode(status)
                except ChildProcessError:
                    proc.returncode = -9
                raise BenchError(f"{what}: timed out after {timeout}s")
            time.sleep(0.02)
        proc.returncode = os.waitstatus_to_exitcode(status)
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")
        cp = subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
        return cp, peak_rss_mb_from_rusage(ru)


def default_threads() -> int:
    """Performance-core count, matching bench/benchmark.py's default."""
    caps = []
    cpu_dir = Path("/sys/devices/system/cpu")
    if cpu_dir.exists():
        for path in cpu_dir.glob("cpu[0-9]*/cpu_capacity"):
            try:
                caps.append(int(path.read_text().strip()))
            except Exception:
                pass
    if caps:
        max_cap = max(caps)
        return max(1, min(4, sum(1 for c in caps if c == max_cap)))
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def cpu_summary() -> str:
    try:
        cp = subprocess.run(["lscpu"], text=True, capture_output=True, timeout=20)
        model = ""
        cpus = ""
        for line in cp.stdout.splitlines():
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


def is_termux() -> bool:
    return bool(os.environ.get("TERMUX_VERSION")) or "com.termux" in sys.prefix or Path(
        "/data/data/com.termux/files/usr"
    ).exists()


def resolve_tool(explicit: str | None, default: str | Path | None, label: str, hint: str) -> Path:
    if explicit is not None:
        candidate = Path(explicit).expanduser()
        found = str(candidate) if candidate.exists() else shutil.which(explicit)
        if not found:
            raise BenchError(f"{label} not found: {explicit!r}. {hint}")
    else:
        if not default:
            raise BenchError(f"{label} not found. {hint}")
        found = str(default)
    path = Path(found)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise BenchError(f"{label} is not an executable file: {path}. {hint}")
    return path.resolve()


def parse_last_json_line(stdout: str, what: str, stderr: str = ""):
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        detail = tail(stderr)
        raise BenchError(f"{what} produced no stdout" + (f": {detail}" if detail else ""))
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise BenchError(f"{what} last stdout line is not valid JSON ({exc}): {lines[-1][:300]!r}") from exc


def parse_llama_entries(stdout: str, stderr: str) -> list[dict]:
    start = stdout.find("[")
    if start < 0:
        detail = tail(stderr or stdout)
        raise BenchError("llama-bench -o json did not output a JSON array" + (f": {detail}" if detail else ""))
    try:
        entries, _end = json.JSONDecoder().raw_decode(stdout[start:])
    except json.JSONDecodeError as exc:
        raise BenchError(f"could not parse llama-bench JSON ({exc}): {stdout[start:start + 300]!r}") from exc
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise BenchError("llama-bench JSON is not an array of objects")
    return entries


def as_int(obj: dict, key: str, what: str) -> int:
    if key not in obj:
        raise BenchError(f"{what}: missing JSON field {key!r}")
    value = obj[key]
    if type(value) is not int:
        raise BenchError(f"{what}: JSON field {key!r} is not an integer: {value!r}")
    return value


def as_positive_float(obj: dict, key: str, what: str) -> float:
    if key not in obj:
        raise BenchError(f"{what}: missing JSON field {key!r}")
    try:
        value = float(obj[key])
    except (TypeError, ValueError) as exc:
        raise BenchError(f"{what}: JSON field {key!r} is not a number: {obj[key]!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise BenchError(f"{what}: JSON field {key!r} must be finite and > 0, got {value!r}")
    return value


def as_nonnegative_float(obj: dict, key: str, what: str) -> float:
    if key not in obj:
        raise BenchError(f"{what}: missing JSON field {key!r}")
    try:
        value = float(obj[key])
    except (TypeError, ValueError) as exc:
        raise BenchError(f"{what}: JSON field {key!r} is not a number: {obj[key]!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise BenchError(f"{what}: JSON field {key!r} must be finite and >= 0, got {value!r}")
    return value


def require_field(obj: dict, key: str, expected, what: str) -> None:
    if key not in obj:
        raise BenchError(f"{what}: missing JSON field {key!r}")
    value = obj[key]
    if type(value) is not type(expected) or value != expected:
        raise BenchError(f"{what}: {key}={value!r}, expected {expected!r}")


def positive_sample_array(entry: dict, key: str, repeat: int, what: str) -> list[float]:
    values = entry.get(key)
    if not isinstance(values, list):
        raise BenchError(
            f"{what}: llama-bench JSON has no {key!r} array, so raw per-repetition samples cannot be reported"
        )
    if len(values) != repeat:
        raise BenchError(f"{what}: {key!r} has {len(values)} samples, expected {repeat}")
    result = []
    for i, value in enumerate(values):
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise BenchError(f"{what}: {key}[{i}] is not a number: {value!r}") from exc
        if not math.isfinite(number) or number <= 0.0:
            raise BenchError(f"{what}: {key}[{i}] must be finite and > 0, got {number!r}")
        result.append(number)
    return result


def optional_ns_array(entry: dict, key: str, repeat: int) -> list[float] | None:
    values = entry.get(key)
    if not isinstance(values, list) or len(values) != repeat:
        return None
    result = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number) or number < 0.0:
            return None
        result.append(number)
    return result


def probe_llama_version(exe: Path) -> tuple[str, str | None]:
    try:
        cp = subprocess.run(
            [str(exe), "--version"], cwd=str(ROOT), env=os.environ.copy(),
            text=True, capture_output=True, timeout=60,
        )
    except Exception:
        return "unknown", None
    version = "unknown"
    # Termux llama-bench prints its version and CPU loader diagnostics to stderr.
    for line in (cp.stdout + "\n" + cp.stderr).splitlines():
        if line.strip().lower().startswith("version:"):
            version = line.strip()
            break
    match = re.search(r"loaded CPU backend from (\S+)", (cp.stderr or "") + "\n" + (cp.stdout or ""))
    backend = match.group(1) if match else None
    return version, backend


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-m", "--model", required=True, help="path to the GGUF model (used by both engines)")
    parser.add_argument("--prompt", default=None, help=f"prompt text (default: {DEFAULT_PROMPT!r})")
    parser.add_argument("--prompt-file", type=Path, default=None, help="read prompt text from this UTF-8 file instead of --prompt")
    parser.add_argument(
        "--expected-prompt-tokens", type=positive_int, default=None,
        help="fail unless the prompt tokenizes to exactly this many tokens",
    )
    parser.add_argument(
        "--decode-tokens", type=positive_int, default=DEFAULT_DECODE_TOKENS,
        help="target measured decode forward passes (default: 32); rustllm-bench uses -n target+1",
    )
    parser.add_argument(
        "--threads", type=positive_int, default=None,
        help="CPU threads for both engines (default: performance-core count, like bench/benchmark.py)",
    )
    parser.add_argument("--repeat", type=positive_int, default=DEFAULT_REPEAT, help="measured repetitions per engine (default: 3)")
    parser.add_argument("--ctx-size", type=positive_int, default=DEFAULT_CTX, help=f"rustllm KV context size (default: {DEFAULT_CTX})")
    parser.add_argument("--timeout", type=positive_int, default=DEFAULT_TIMEOUT, help=f"per-command timeout in seconds (default: {DEFAULT_TIMEOUT})")
    parser.add_argument("--rustllm-bench", default=None, help="path to rustllm-bench (default: target/release/rustllm-bench)")
    parser.add_argument("--rustllm", default=None, help="path to rustllm tokenizer CLI (default: target/release/rustllm)")
    parser.add_argument("--llama-bench", default=None, help="path to llama-bench (default: search PATH)")
    parser.add_argument("-o", "--output", default=None, help="also write the JSON result to this file (default: stdout only)")
    args = parser.parse_args(argv)

    try:
        if args.prompt is not None and args.prompt_file is not None:
            raise BenchError("--prompt and --prompt-file are mutually exclusive")
        if args.prompt_file is not None:
            try:
                prompt_text = args.prompt_file.expanduser().read_text(encoding="utf-8")
            except OSError as exc:
                raise BenchError(f"failed to read --prompt-file {args.prompt_file}: {exc}") from exc
            prompt_file_path = args.prompt_file.expanduser().resolve()
        else:
            prompt_text = args.prompt if args.prompt is not None else DEFAULT_PROMPT
            prompt_file_path = None
        if not prompt_text:
            raise BenchError("--prompt must not be empty")

        model = Path(args.model).expanduser()
        if not model.exists():
            raise BenchError(f"model GGUF not found: {model}")
        if not model.is_file():
            raise BenchError(f"model path is not a regular file: {model}")
        if not os.access(model, os.R_OK):
            raise BenchError(f"model file is not readable: {model}")
        if model.stat().st_size == 0:
            raise BenchError(f"model file is empty: {model}")
        model = model.resolve()

        rustllm_bench = resolve_tool(
            args.rustllm_bench, ROOT / "target" / "release" / "rustllm-bench", "rustllm-bench",
            "Build release binaries first (cargo build --release) or pass --rustllm-bench PATH; this script does not build.",
        )
        rustllm_cli = resolve_tool(
            args.rustllm, ROOT / "target" / "release" / "rustllm", "rustllm CLI",
            "Build release binaries first (cargo build --release) or pass --rustllm PATH; this script does not build.",
        )
        llama_bench = resolve_tool(
            args.llama_bench, shutil.which("llama-bench"), "llama-bench",
            "Install llama.cpp/llama-bench or pass --llama-bench PATH; this script does not download or build tools.",
        )

        output_path = None
        if args.output is not None:
            output_path = Path(args.output).expanduser()
            if output_path.exists() and any(output_path.samefile(p) for p in
                                            (model, rustllm_cli, rustllm_bench, llama_bench)):
                raise BenchError("--output would overwrite a model or executable")
            if output_path.exists() and output_path.is_dir():
                raise BenchError(f"--output is a directory: {output_path}")
            if not output_path.parent.exists():
                raise BenchError(f"--output directory does not exist: {output_path.parent}")

        threads = args.threads if args.threads is not None else default_threads()
        target_decode = args.decode_tokens
        rust_n_predict = target_decode + 1
        ctx_size = args.ctx_size
        repeat = args.repeat
        timeout = args.timeout

        # 1. Prompt token count from rustllm's tokenizer (BOS included, same as rustllm-bench).
        tokenize_cmd = [str(rustllm_cli), "tokenize", "-m", str(model)]
        if prompt_file_path is not None:
            tokenize_cmd.extend(["--prompt-file", str(prompt_file_path)])
        else:
            tokenize_cmd.extend(["-p", prompt_text])
        tokenize_cmd.append("--ids-only")
        print("[paired_cpu] measuring prompt token count with rustllm tokenize ...", file=sys.stderr)
        cp = run_cmd(tokenize_cmd, timeout, "rustllm tokenize")
        if cp.returncode != 0:
            raise BenchError(
                f"rustllm tokenize failed (exit {cp.returncode}): "
                f"{tail(cp.stderr) or tail(cp.stdout) or 'no output'}"
            )
        ids = parse_last_json_line(cp.stdout, "rustllm tokenize", cp.stderr)
        if not isinstance(ids, list) or not ids or not all(
            isinstance(token, int) and not isinstance(token, bool) for token in ids
        ):
            raise BenchError(f"rustllm tokenize did not return a non-empty JSON array of token ids: {ids!r}")
        prompt_tokens = len(ids)
        if args.expected_prompt_tokens is not None and prompt_tokens != args.expected_prompt_tokens:
            raise BenchError(
                f"prompt tokenized to {prompt_tokens} tokens, expected {args.expected_prompt_tokens} "
                "(--expected-prompt-tokens); refusing to benchmark a different prompt length"
            )
        if prompt_tokens + rust_n_predict > ctx_size:
            raise BenchError(
                f"prompt ({prompt_tokens} tokens) + rustllm-bench -n {rust_n_predict} exceeds ctx {ctx_size}; "
                "raise --ctx-size or lower --decode-tokens"
            )

        llama_version, llama_backend = probe_llama_version(llama_bench)

        # 2. rustllm-bench: one measured pass per invocation, so each repetition is visible.
        rust_cmd = [
            str(rustllm_bench), "-m", str(model), "-p", prompt_text, "-n", str(rust_n_predict),
            "-t", str(threads), "-c", str(ctx_size), "--repeat", "1", "--json",
        ]
        rust_records: list[dict] = []
        measured_decode: int | None = None
        def sample_rust(rep):
            nonlocal measured_decode
            what = f"rustllm-bench repetition {rep}/{repeat}"
            print(f"[paired_cpu] {what} ...", file=sys.stderr)
            cp = run_cmd(rust_cmd, timeout, what)
            if cp.returncode != 0:
                raise BenchError(
                    f"{what} failed (exit {cp.returncode}): "
                    f"{tail(cp.stderr) or tail(cp.stdout) or 'no output'}"
                )
            obj = parse_last_json_line(cp.stdout, what, cp.stderr)
            if not isinstance(obj, dict):
                raise BenchError(f"{what}: expected one JSON object, got {type(obj).__name__}")
            require_field(obj, "engine", "rustllm", what)
            require_field(obj, "kv_cache", "F16", what)
            require_field(obj, "model_size_bytes", model.stat().st_size, what)
            require_field(obj, "prompt_tokens", prompt_tokens, what)
            require_field(obj, "decode_tokens_requested", rust_n_predict, what)
            require_field(obj, "threads", threads, what)
            require_field(obj, "ctx_size", ctx_size, what)
            require_field(obj, "repeat", 1, what)
            measured = as_int(obj, "decode_tokens_measured", what)
            if not 0 < measured <= target_decode:
                raise BenchError(
                    f"{what}: measured {measured} decode tokens (requested -n {rust_n_predict}); "
                    "cannot compare decode throughput. Use a different prompt or a larger --decode-tokens."
                )
            if measured_decode is None:
                measured_decode = measured
            elif measured != measured_decode:
                raise BenchError(
                    f"{what}: decode_tokens_measured={measured} differs from earlier repetitions ({measured_decode}); "
                    "cannot match a single llama-bench -n count"
                )
            record = {
                "prefill_tok_s": as_positive_float(obj, "prefill_tok_s", what),
                "decode_tok_s": as_positive_float(obj, "decode_tok_s", what),
                "prefill_ms": as_positive_float(obj, "prefill_ms", what),
                "ttft_ms": as_positive_float(obj, "ttft_ms", what),
                "decode_ms_per_tok": as_positive_float(obj, "decode_ms_per_tok", what),
                "peak_rss_mb": as_nonnegative_float(obj, "peak_rss_mb", what),
                "prompt_tokens": prompt_tokens,
                "decode_tokens_requested": rust_n_predict,
                "decode_tokens_measured": measured,
                "generated_tokens": as_int(obj, "generated_tokens", what),
            }
            rust_records.append(record)
        llama_cmd = {}
        llama_samples = {f"{phase}_{unit}": [] for phase in ("prefill", "decode")
                         for unit in ("tok_s", "ns", "peak_rss_mb")}

        def sample_llama(rep):
            for phase, p, n, depth in (("prefill", prompt_tokens, 0, 0),
                                       ("decode", 0, measured_decode, prompt_tokens)):
                what = f"llama-bench {phase} {rep}/{repeat}"
                print(f"[paired_cpu] {what} ...", file=sys.stderr)
                cmd = [str(llama_bench), "-m", str(model), "-p", str(p), "-n", str(n),
                       "-d", str(depth), "-t", str(threads), "-r", "1", "-ngl", "0", "-o", "json"]
                llama_cmd[phase] = cmd
                cp, rss_mb = run_cmd_rss(cmd, timeout, what)
                if cp.returncode:
                    raise BenchError(f"{what} failed (exit {cp.returncode}): {tail(cp.stderr)}")
                entries = parse_llama_entries(cp.stdout, cp.stderr)
                if len(entries) != 1:
                    raise BenchError(f"{what}: expected one result, got {len(entries)}")
                entry = entries[0]
                for key, expected in {"n_prompt": p, "n_gen": n, "n_depth": depth,
                                      "n_threads": threads, "n_gpu_layers": 0,
                                      "type_k": "f16", "type_v": "f16"}.items():
                    require_field(entry, key, expected, what)
                llama_samples[phase + "_tok_s"].extend(positive_sample_array(entry, "samples_ts", 1, what))
                llama_samples[phase + "_ns"].extend(optional_ns_array(entry, "samples_ns", 1) or [None])
                llama_samples[phase + "_peak_rss_mb"].append(rss_mb if rss_mb and rss_mb > 0 else None)

        # The first Rust sample establishes the measured count even on early EOS.
        for rep in range(1, repeat + 1):
            for sample in ((sample_rust, sample_llama) if rep % 2 else (sample_llama, sample_rust)):
                sample(rep)
        llama_prefill = llama_samples["prefill_tok_s"]
        llama_decode = llama_samples["decode_tok_s"]

        rust_prefill = [r["prefill_tok_s"] for r in rust_records]
        rust_decode = [r["decode_tok_s"] for r in rust_records]

        rust_prefill_median = statistics.median(rust_prefill)
        rust_decode_median = statistics.median(rust_decode)
        llama_prefill_median = statistics.median(llama_prefill)
        llama_decode_median = statistics.median(llama_decode)

        def positive_median(values):
            if not values:
                return None
            result = []
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return None
                number = float(value)
                if not math.isfinite(number) or number <= 0.0:
                    return None
                result.append(number)
            return statistics.median(result)

        llama_pair_max_rss = [
            max(a, b) if (a is not None and b is not None and a > 0 and b > 0) else None
            for a, b in zip(llama_samples["prefill_peak_rss_mb"],
                            llama_samples["decode_peak_rss_mb"])
        ]
        rss_summary = {
            "rustllm": positive_median([r["peak_rss_mb"] for r in rust_records]),
            "llama_cpp_prefill": positive_median(llama_samples["prefill_peak_rss_mb"]),
            "llama_cpp_decode": positive_median(llama_samples["decode_peak_rss_mb"]),
            "llama_cpp_pair_max": positive_median(llama_pair_max_rss),
            "method": (
                "rustllm: median VmHWM reported by rustllm-bench per invocation; "
                "llama.cpp: median of per-invocation child peak RSS from os.wait4/ru_maxrss, "
                "with the comparison value taking max(prefill_peak, decode_peak) per pair because "
                "prefill and decode run in separate llama-bench processes; unavailable values are null."
            ),
        }
        rss_summary["ratio_rustllm_over_llamacpp"] = (
            rss_summary["rustllm"] / rss_summary["llama_cpp_pair_max"]
            if rss_summary["rustllm"] is not None and rss_summary["llama_cpp_pair_max"] is not None
            else None
        )

        disclosures = [
            "Not identical workloads: llama-bench has no exact-text prompt mode. It is run with "
            f"-p {prompt_tokens} and -n {measured_decode}, so both engines measure the same numbers of "
            "prompt/decode tokens, but llama-bench uses its own synthetic token sequences instead of the "
            "actual prompt text and generated tokens.",
            "llama-bench measures prefill (-p P -n 0) and decode (-p 0 -n M) as separate synthetic "
            "workloads; rustllm-bench prefills the real tokenized prompt and decodes from that prompt's "
            "KV cache, so prompt/cache state and sampled token IDs differ even though token counts match.",
            f"Raw rustllm samples are {repeat} separate rustllm-bench --repeat 1 invocations (each reloads "
            "the model and performs its own default warmup), because rustllm-bench JSON reports only a "
            "median per invocation. Each llama-bench phase runs in a fresh process per pair. "
            "Decode starts at the prompt depth (-d); warmup procedures differ.",
            f"CLI token semantics: rustllm-bench --repeat 1 was called with -n {rust_n_predict} "
            f"(-n target+1 for --decode-tokens {target_decode}); its measured decode count M={measured_decode} "
            f"was then passed as llama-bench -n {measured_decode}. Thus the matched measured decode count is "
            f"M={measured_decode}, not necessarily the requested target {target_decode}.",
            "Engine options are not fully identical: rustllm-bench uses its defaults (F16 KV cache, greedy "
            "sampling, default warmup, load-time weight repacking and prefill batch size) with only -t, -c, "
            "and -n set; llama-bench uses -ngl 0 (no GPU offload) and its own defaults for warmup, batch/"
            "ubatch size, flash-attention, KV cache type and weight repacking. Any of those defaults can "
            "differ between llama.cpp builds.",
            "Median tok/s ratios are ratios of independent medians from the raw samples "
            "(median rustllm / median llama.cpp), not paired per-repetition speedups; a ratio > 1 means "
            "rustllm is faster. Median ratios do not describe variance or statistical significance.",
            "Odd pairs run rustllm first, even pairs run llama-bench first. No CPU affinity/frequency "
            "locking or thermal control is applied. On Android/Termux phones, "
            "thermal throttling or background load can bias results by tens of percent.",
            "Peak RSS: rustllm-bench reports its own VmHWM per invocation; llama-bench child "
            "processes are measured by the parent with os.wait4/ru_maxrss (Linux/Android KiB, macOS "
            "bytes; null where wait4 is unavailable). Since llama-bench runs prefill and decode in "
            "separate processes, the comparison uses the per-pair maximum of the two phase peaks. Peak "
            "process RSS definitions match, but workload phases, warmup, KV/context allocation, "
            "mmap/repacking, allocator and thread-pool details differ, so RSS is descriptive rather "
            "than a strict apples-to-apples memory bound. TTFT is recorded for rustllm only and is "
            "outside the tok/s ratios. No download, build, or model mutation is performed by this script.",
        ]
        if rss_summary["rustllm"] is None or rss_summary["llama_cpp_pair_max"] is None:
            disclosures.append(
                "Paired RSS comparison is unavailable in this run because at least one peak_rss_mb "
                "measurement was missing or zero."
            )
        if measured_decode != target_decode:
            disclosures.append(
                f"rustllm-bench stopped with M={measured_decode} measured decode passes instead of the "
                f"target {target_decode} (e.g. EOS/stop token); llama-bench was shortened to -n {measured_decode} "
                "so the measured decode counts still agree. Callers that require the requested target, "
                "including bench/matrix.py and large-model.yml, reject this mismatch rather than "
                "reporting throughput for the requested target."
            )

        result = {
            "schema_version": 1,
            "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "environment": {
                "system": platform.system(),
                "machine": platform.machine(),
                "release": platform.release(),
                "termux": is_termux(),
                "python": sys.version.split()[0],
            },
            "device": cpu_summary(),
            "tools": {
                "rustllm_bench": {"path": str(rustllm_bench)},
                "rustllm": {"path": str(rustllm_cli)},
                "llama_bench": {
                    "path": str(llama_bench),
                    "version": llama_version,
                    "cpu_backend": llama_backend,
                },
            },
            "workload": {
                "model_path": str(model),
                "model_size_bytes": model.stat().st_size,
                "prompt": prompt_text,
                "prompt_source": str(prompt_file_path) if prompt_file_path is not None else None,
                "expected_prompt_tokens": args.expected_prompt_tokens,
                "prompt_tokens": prompt_tokens,
                "requested_decode_tokens": target_decode,
                "measured_decode_tokens": measured_decode,
                "rustllm_n_predict": rust_n_predict,
                "llama_bench_n_prompt": prompt_tokens,
                "llama_bench_n_gen": measured_decode,
                "threads": threads,
                "llama_bench_decode_depth": prompt_tokens,
                "ctx_size": ctx_size,
                "repetitions": repeat,
                "llama_bench_ngl": 0,
            },
            "commands": {
                "tokenize": tokenize_cmd,
                "rustllm_bench_each_repetition": rust_cmd,
                "llama_bench": llama_cmd,
            },
            "raw_samples": {
                "rustllm": {
                    "prefill_tok_s": rust_prefill,
                    "decode_tok_s": rust_decode,
                    "prefill_ms": [r["prefill_ms"] for r in rust_records],
                    "ttft_ms": [r["ttft_ms"] for r in rust_records],
                    "decode_ms_per_tok": [r["decode_ms_per_tok"] for r in rust_records],
                    "peak_rss_mb": [r["peak_rss_mb"] for r in rust_records],
                    "prompt_tokens": [r["prompt_tokens"] for r in rust_records],
                    "decode_tokens_requested": [r["decode_tokens_requested"] for r in rust_records],
                    "decode_tokens_measured": [r["decode_tokens_measured"] for r in rust_records],
                    "generated_tokens": [r["generated_tokens"] for r in rust_records],
                },
                "llama_cpp": llama_samples,
            },
            "median_tok_s": {
                "rustllm": {
                    "prefill": rust_prefill_median,
                    "decode": rust_decode_median,
                },
                "llama_cpp": {
                    "prefill": llama_prefill_median,
                    "decode": llama_decode_median,
                },
            },
            "median_tok_s_ratios": {
                "definition": "median(raw rustllm tok/s) / median(raw llama.cpp tok/s); >1 means rustllm is faster",
                "rustllm_over_llamacpp": {
                    "prefill": rust_prefill_median / llama_prefill_median,
                    "decode": rust_decode_median / llama_decode_median,
                },
            },
            "median_tok_s_difference_rustllm_minus_llamacpp": {
                "prefill": rust_prefill_median - llama_prefill_median,
                "decode": rust_decode_median - llama_decode_median,
            },
            "median_peak_rss_mb": rss_summary,
            "median_peak_rss_ratio_rustllm_over_llamacpp": rss_summary["ratio_rustllm_over_llamacpp"],
            "rustllm_faster_pairs": {
                "prefill": sum(a > b for a, b in zip(rust_prefill, llama_prefill)),
                "decode": sum(a > b for a, b in zip(rust_decode, llama_decode)),
            },
            "verification": {
                "same_model_path": True,
                "same_threads_passed": True,
                "llama_bench_reported_threads_match": True,
                "rustllm_prompt_tokens_match_expected": (
                    args.expected_prompt_tokens is None or prompt_tokens == args.expected_prompt_tokens
                ),
                "rustllm_prompt_tokens_match_llama_bench_n_prompt": True,
                "rustllm_measured_decode_tokens_match_llama_bench_n_gen": True,
                "rustllm_samples": len(rust_prefill),
                "llama_bench_prefill_samples": len(llama_prefill),
                "llama_bench_decode_samples": len(llama_decode),
                "all_rustllm_decode_counts_identical": True,
            },
            "disclosures": disclosures,
        }

        text = json.dumps(result, indent=2) + "\n"
        if output_path is not None:
            try:
                output_path.write_text(text)
            except OSError as exc:
                raise BenchError(f"failed to write --output {output_path}: {exc}") from exc
            print(f"[paired_cpu] wrote {output_path}", file=sys.stderr)
        sys.stdout.write(text)
        return 0
    except BenchError as exc:
        print(f"paired_cpu: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
