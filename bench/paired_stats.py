"""Paired statistics for bench/paired_cpu.py raw_samples (tok/s).

For prefill and decode, compares rustllm_*_tok_s to llama_cpp_*_tok_s by
pair index. medians are per-engine; median_pair_delta is the median of paired
deltas (rustllm - llama); wins/ties count delta > 0 / delta == 0; ci95 is the
exact distribution-free two-sided 95% sign/order-statistic CI for the median
paired difference, [d_(k), d_(n-k+1)], where k is the largest integer with
2 * P(Bin(n, 0.5) <= k - 1) <= 0.05. It is None for n < 6.

Limitations: small samples give very wide intervals (n = 6 spans the full
range); ties make the nominal 95% coverage conservative; i.i.d. continuous
paired differences are assumed; alternating engine order mitigates but does
not remove drift or pairing bias; these are throughput descriptive statistics,
not proof of statistical or practical significance.
"""
from __future__ import annotations

import math
import statistics


def _samples(raw_samples: dict, phase: str, engine: str) -> list[float]:
    try:
        values = raw_samples[engine][f"{phase}_tok_s"]
    except (TypeError, KeyError) as exc:
        raise ValueError(f"missing raw_samples[{engine!r}][{phase + '_tok_s'!r}]") from exc
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{engine} {phase} samples must be a nonempty array")
    out = []
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{engine} {phase}[{i}] is not a number: {value!r}")
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"{engine} {phase}[{i}] must be finite and > 0, got {number!r}")
        out.append(number)
    return out


def _ci95(diffs: list[float]) -> list[float] | None:
    n = len(diffs)
    if n < 6:
        return None
    ordered = sorted(diffs)
    total = 1 << n
    cumulative = 0
    k = 0
    for i in range(n // 2 + 1):
        cumulative += math.comb(n, i)
        if 40 * cumulative <= total:  # 2 * cumulative / 2^n <= 0.05
            k = i + 1
        else:
            break
    if k == 0:
        return None
    return [ordered[k - 1], ordered[n - k]]


def summarize(raw_samples: dict) -> dict:
    """Return paired tok/s summaries keyed by 'prefill' and 'decode'."""
    if not isinstance(raw_samples, dict):
        raise ValueError("raw_samples must be a dict")
    result = {}
    for phase in ("prefill", "decode"):
        rust = _samples(raw_samples, phase, "rustllm")
        llama = _samples(raw_samples, phase, "llama_cpp")
        if len(rust) != len(llama):
            raise ValueError(f"{phase}: unequal sample counts ({len(rust)} vs {len(llama)})")
        diffs = [a - b for a, b in zip(rust, llama)]
        result[phase] = {
            "rustllm_median": statistics.median(rust),
            "llama_cpp_median": statistics.median(llama),
            "median_pair_delta": statistics.median(diffs),
            "wins": sum(d > 0 for d in diffs),
            "ties": sum(d == 0 for d in diffs),
            "pairs": len(diffs),
            "ci95": _ci95(diffs),
        }
    return result
