#!/usr/bin/env python3
"""Diagnostic-only incremental Engine replay for auto/scalar text mismatches.

Invoked by large-model.yml only after the strict byte-identical greedy-text
gate has already failed.  A small Rust example (`parity_diag`) mirrors the
default `rustllm run` engine/sampling path: original prompt IDs, one prefill,
then up to 8 greedy decode steps with true generated token IDs and per-step
top-5/margin.  Raw per-step logits go only into a TemporaryDirectory; this
script reads the divergence step for cosine/max_abs and the directory is
deleted.  Only concise diagnostics are written to logs/; no logits are
uploaded.  The caller's strict failure gate is never weakened or suppressed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class DiagError(RuntimeError):
    pass


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return value


def strip_cli_newline(text: str) -> str:
    """Remove the single newline appended by `rustllm run`."""
    return text[:-1] if text.endswith("\n") else text


def first_difference(a: list[int], b: list[int]) -> int | None:
    if a == b:
        return None
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def top5_and_margin(logits: list[float]) -> tuple[list[list[float | int]], float | None]:
    if len(logits) < 2:
        raise DiagError("logits vector is too short for top-5/margin")
    if not all(math.isfinite(v) for v in logits):
        raise DiagError("logits contain non-finite values")
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:5]
    top5: list[list[float | int]] = [[i, float(logits[i])] for i in order]
    margin = float(logits[order[0]] - logits[order[1]])
    return top5, margin


def logit_similarity(x: list[float], y: list[float]) -> tuple[float, float]:
    if not x or len(x) != len(y):
        raise DiagError(f"logits length mismatch: {len(x)} vs {len(y)}")
    if not all(math.isfinite(v) for v in x) or not all(math.isfinite(v) for v in y):
        raise DiagError("logits contain non-finite values")

    def dot(a: list[float], b: list[float]) -> float:
        return math.fsum(u * v for u, v in zip(a, b))

    denom = math.sqrt(dot(x, x) * dot(y, y))
    if denom <= 0.0:
        raise DiagError("logits vectors have zero norm")
    cosine = dot(x, y) / denom
    if not math.isfinite(cosine):
        raise DiagError("logits cosine is non-finite")
    return cosine, max(abs(a - b) for a, b in zip(x, y))


def read_logits_bin(path: Path) -> list[float]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DiagError(f"failed to read divergence logits {path}: {exc}") from exc
    if not data or len(data) % 4 != 0:
        raise DiagError(f"invalid divergence logits binary {path} ({len(data)} bytes)")
    values = [value for value, in struct.iter_unpack("<f", data)]
    if not all(math.isfinite(value) for value in values):
        raise DiagError(f"non-finite logits in {path}")
    return values


def run_engine_diag(
    diag_bin: Path,
    model: Path,
    prompt_file: Path,
    backend: str,
    threads: int,
    ctx_size: int,
    steps: int,
    timeout: int,
    logits_dir: Path,
) -> tuple[dict, list[str]]:
    logits_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(diag_bin), "--model", str(model), "--prompt-file", str(prompt_file),
        "--backend", backend, "--threads", str(threads), "--ctx-size", str(ctx_size),
        "--steps", str(steps), "--logits-dir", str(logits_dir),
    ]
    try:
        cp = subprocess.run(
            cmd, cwd=str(ROOT), env=os.environ.copy(), text=True,
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise DiagError(f"parity_diag {backend} timed out after {timeout}s") from exc
    except OSError as exc:
        raise DiagError(f"parity_diag {backend} failed to run: {exc}") from exc
    if cp.returncode != 0:
        detail = (cp.stderr or cp.stdout or "").strip()
        raise DiagError(f"parity_diag {backend} failed (exit {cp.returncode}): {detail[-800:]}")
    try:
        payload = json.loads(cp.stdout)
    except json.JSONDecodeError as exc:
        raise DiagError(
            f"parity_diag {backend} did not output one JSON document: {cp.stdout[:300]!r}"
        ) from exc
    if not isinstance(payload, dict) or payload.get("backend") != backend:
        raise DiagError(f"parity_diag {backend} returned unexpected backend metadata")
    for key in ("prompt_ids", "generated_ids", "generated_text", "steps"):
        if key not in payload:
            raise DiagError(f"parity_diag {backend} JSON missing {key!r}")
    if not isinstance(payload["prompt_ids"], list) or not payload["prompt_ids"]:
        raise DiagError(f"parity_diag {backend} returned empty/invalid prompt_ids")
    if not isinstance(payload["generated_ids"], list) or not all(
        type(token) is int and token >= 0 for token in payload["generated_ids"]
    ):
        raise DiagError(f"parity_diag {backend} returned invalid generated_ids")
    if not isinstance(payload["steps"], list):
        raise DiagError(f"parity_diag {backend} returned invalid steps")
    if len(payload["steps"]) != len(payload["generated_ids"]):
        raise DiagError(f"parity_diag {backend} step/token count mismatch")
    for index, (step, token) in enumerate(zip(payload["steps"], payload["generated_ids"])):
        if not isinstance(step, dict) or step.get("step") != index or step.get("token") != token:
            raise DiagError(f"parity_diag {backend} step {index} disagrees with generated_ids")
        top5 = step.get("top5")
        if not isinstance(top5, list) or len(top5) != 5:
            raise DiagError(f"parity_diag {backend} step {index} has invalid top5")
        margin = step.get("margin")
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(float(margin)):
            raise DiagError(f"parity_diag {backend} step {index} has invalid margin")
    if not isinstance(payload["generated_text"], str):
        raise DiagError(f"parity_diag {backend} returned invalid generated_text")
    return payload, cmd


def diagnose(
    diag_bin: Path,
    model: Path,
    prompt_file: Path,
    auto_text_raw: str,
    scalar_text_raw: str,
    threads: int,
    ctx_size: int,
    steps: int,
    timeout: int,
) -> tuple[dict, str]:
    auto_actual = strip_cli_newline(auto_text_raw)
    scalar_actual = strip_cli_newline(scalar_text_raw)
    if auto_actual == scalar_actual:
        raise DiagError("called on matching texts; no mismatch to diagnose")

    with tempfile.TemporaryDirectory(prefix="rustllm-parity-diag-") as tmp:
        tmp_dir = Path(tmp)
        auto_out, auto_cmd = run_engine_diag(
            diag_bin, model, prompt_file, "auto", threads, ctx_size, steps, timeout,
            tmp_dir / "auto",
        )
        scalar_out, scalar_cmd = run_engine_diag(
            diag_bin, model, prompt_file, "scalar", threads, ctx_size, steps, timeout,
            tmp_dir / "scalar",
        )

        auto_ids = [int(v) for v in auto_out["generated_ids"]]
        scalar_ids = [int(v) for v in scalar_out["generated_ids"]]
        prompt_ids = [int(v) for v in auto_out["prompt_ids"]]
        prompt_ids_equal = prompt_ids == [int(v) for v in scalar_out["prompt_ids"]]
        auto_text_matches_actual = auto_out["generated_text"] == auto_actual
        scalar_text_matches_actual = scalar_out["generated_text"] == scalar_actual
        diff_index = first_difference(auto_ids, scalar_ids)

        issues: list[str] = []
        if not prompt_ids_equal:
            issues.append("diagnostic prompt token IDs differ between backends")
        if not auto_text_matches_actual:
            issues.append("auto diagnostic generated text differs from actual auto output")
        if not scalar_text_matches_actual:
            issues.append("scalar diagnostic generated text differs from actual scalar output")
        if diff_index is None:
            issues.append("diagnostic replay generated identical token IDs on both backends")
        divergence_reproduced = not issues

        auto_token = auto_ids[diff_index] if diff_index is not None and diff_index < len(auto_ids) else None
        scalar_token = scalar_ids[diff_index] if diff_index is not None and diff_index < len(scalar_ids) else None

        divergence = None
        if diff_index is not None:
            divergence = {
                "step": diff_index,
                "auto_token": auto_token,
                "scalar_token": scalar_token,
                "top5": {"auto": None, "scalar": None},
                "margin": {"auto": None, "scalar": None},
                "cosine": None,
                "max_abs": None,
                "top1_match": None,
                "next_token_matches_top1": {"auto": None, "scalar": None},
                "margin_definition": "top1_logit_minus_top2_logit",
                "raw_logits_uploaded": False,
            }
            if diff_index < len(auto_ids) and diff_index < len(scalar_ids):
                auto_logits = read_logits_bin(
                    tmp_dir / "auto" / f"step-{diff_index:03d}.bin"
                )
                scalar_logits = read_logits_bin(
                    tmp_dir / "scalar" / f"step-{diff_index:03d}.bin"
                )
                auto_top5, auto_margin = top5_and_margin(auto_logits)
                scalar_top5, scalar_margin = top5_and_margin(scalar_logits)
                cosine, max_abs = logit_similarity(auto_logits, scalar_logits)
                auto_top = int(auto_top5[0][0])
                scalar_top = int(scalar_top5[0][0])
                divergence.update({
                    "top5": {"auto": auto_top5, "scalar": scalar_top5},
                    "margin": {"auto": auto_margin, "scalar": scalar_margin},
                    "cosine": cosine,
                    "max_abs": max_abs,
                    "top1_match": auto_top == scalar_top,
                    "next_token_matches_top1": {
                        "auto": (auto_token == auto_top) if auto_token is not None else None,
                        "scalar": (scalar_token == scalar_top) if scalar_token is not None else None,
                    },
                    "logits_source": "incremental Engine prefill+decode step logits from parity_diag",
                })
            else:
                divergence["reason"] = (
                    "one backend ended at the divergence step; no paired logits to compare"
                )

        result = {
            "schema": 1,
            "diagnostic_only": True,
            "mismatch": {
                "auto_text": auto_actual,
                "scalar_text": scalar_actual,
                "auto_text_chars": len(auto_actual),
                "scalar_text_chars": len(scalar_actual),
                "prompt_tokens": len(prompt_ids),
                "prompt_ids_equal": prompt_ids_equal,
                "generated_ids": {"auto": auto_ids, "scalar": scalar_ids},
                "first_differing_generated_token_index": diff_index,
                "auto_token": auto_token,
                "scalar_token": scalar_token,
            },
            "reproduction": {
                "diagnostic_generated_text": {
                    "auto": auto_out["generated_text"],
                    "scalar": scalar_out["generated_text"],
                },
                "auto_text_matches_actual": auto_text_matches_actual,
                "scalar_text_matches_actual": scalar_text_matches_actual,
                "divergence_reproduced": divergence_reproduced,
                "issues": issues,
            },
            "engine_outputs": {
                "schema": 1,
                "prompt_tokens": len(prompt_ids),
                "prompt_ids": prompt_ids,
                "auto": {
                    "backend": auto_out["backend"],
                    "generated_ids": auto_ids,
                    "generated_text": auto_out["generated_text"],
                    "steps": auto_out["steps"],
                },
                "scalar": {
                    "backend": scalar_out["backend"],
                    "generated_ids": scalar_ids,
                    "generated_text": scalar_out["generated_text"],
                    "steps": scalar_out["steps"],
                },
            },
            "divergence": divergence,
            "commands": {"auto": auto_cmd, "scalar": scalar_cmd},
        }

    log_lines = [
        "Auto/scalar greedy parity mismatch diagnostic (diagnostic only; strict gate still failed)",
        f"divergence_reproduced={divergence_reproduced}",
        f"auto_text_matches_actual={auto_text_matches_actual} "
        f"scalar_text_matches_actual={scalar_text_matches_actual} "
        f"prompt_ids_equal={prompt_ids_equal}",
        f"prompt_tokens={len(prompt_ids)} auto_generated_ids={auto_ids} "
        f"scalar_generated_ids={scalar_ids}",
    ]
    if issues:
        log_lines.append("REPRODUCTION WARNING: " + "; ".join(issues))
    if diff_index is not None:
        log_lines.append(
            f"first_differing_generated_token_index={diff_index} "
            f"auto_token={auto_token} scalar_token={scalar_token}"
        )
    if divergence is not None and divergence.get("top5", {}).get("auto") is not None:
        log_lines.extend([
            f"auto_top5={json.dumps(divergence['top5']['auto'])} "
            f"auto_margin={divergence['margin']['auto']}",
            f"scalar_top5={json.dumps(divergence['top5']['scalar'])} "
            f"scalar_margin={divergence['margin']['scalar']}",
            f"logits_cosine={divergence['cosine']} logits_max_abs={divergence['max_abs']} "
            f"top1_match={divergence['top1_match']}",
        ])
    elif divergence is not None:
        log_lines.append(f"divergence_logits_unavailable: {divergence.get('reason')}")
    log_lines.append(
        "Raw per-step logits were written only to a temporary directory and deleted; not uploaded."
    )
    return result, "\n".join(log_lines) + "\n"


def resolve_executable(value: str, label: str) -> Path:
    path = Path(value).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates.append(ROOT / path)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    found = shutil.which(value)
    if found:
        return Path(found).resolve()
    raise DiagError(f"{label} is not an executable file: {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--diag-bin", default=str(ROOT / "target" / "release" / "examples" / "parity_diag"),
        help="diagnostic-only Rust example binary built from crates/cli/examples/parity_diag.rs",
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument("--auto-text", required=True, type=Path)
    parser.add_argument("--scalar-text", required=True, type=Path)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--ctx-size", type=positive_int, default=2048)
    parser.add_argument("--steps", type=positive_int, default=8)
    parser.add_argument("--timeout", type=positive_int, default=1800)
    parser.add_argument("--output", type=Path, default=Path("logs/parity-mismatch.json"))
    parser.add_argument("--log", type=Path, default=Path("logs/parity-mismatch.log"))
    args = parser.parse_args(argv)

    try:
        diag_bin = resolve_executable(args.diag_bin, "parity_diag example binary")
        model = args.model.expanduser()
        if not model.is_file():
            raise DiagError(f"model GGUF not found: {model}")
        model = model.resolve()
        prompt_file = args.prompt_file.expanduser()
        if not prompt_file.is_file():
            raise DiagError(f"prompt file not found: {prompt_file}")
        prompt_file = prompt_file.resolve()
        auto_text_raw = args.auto_text.expanduser().read_text(encoding="utf-8")
        scalar_text_raw = args.scalar_text.expanduser().read_text(encoding="utf-8")
        result, log_text = diagnose(
            diag_bin, model, prompt_file, auto_text_raw, scalar_text_raw,
            args.threads, args.ctx_size, args.steps, args.timeout,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(log_text, encoding="utf-8")
        sys.stdout.write(log_text)
        return 0
    except Exception as exc:
        message = f"parity mismatch diagnostic failed: {exc}"
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps({"schema": 1, "diagnostic_only": True, "error": str(exc)}, indent=2) + "\n",
                encoding="utf-8",
            )
            args.log.parent.mkdir(parents=True, exist_ok=True)
            args.log.write_text(message + "\n", encoding="utf-8")
        except OSError:
            pass
        print(message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
