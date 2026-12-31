#!/usr/bin/env python3
"""Opt-in cold cgroup v2 memory benchmark for Qwen2.5-7B and OLMoE gates.

The default `--profile qwen` runs every engine invocation (`rustllm
run/logits/bench`, optional matched `llama-run`, and optional `llama-bench`)
in its own freshly created cgroup v2 with a hard 4 GiB `memory.max`,
`memory.high` 128 MiB below it, and `memory.swap.max=0`.  `--profile olmoe`
applies the same enforcement with a hard 2 GiB cap and `--profile olmoe-1gib`
with a hard 1 GiB cap (`memory.high` 896 MiB); both OLMoE profiles default to
the verified 5-token prompt / 8 decode tokens / context 256 / 4 threads
workload.  Every profile includes a fourth cold capped CLI run with
`--stream-weights --max-ram <budget>` (4096 MiB for Qwen, 2048/1024 MiB for
the OLMoE gates) alongside the no-repack baseline, unbudgeted streaming,
bench, logits and optional llama.cpp runs; OLMoE profiles additionally
require their zero-heap-cache invariant on all three CLI runs and bench.
The model file is explicitly evicted with POSIX_FADV_DONTNEED and verified
non-resident via mincore immediately before each run, so peak memory, OOM
events, swap and block-device read bytes are unambiguous.  The kernel's
file-cache and OOM enforcement are probed in small fresh cgroups before any
model execution.

`--llama-run` supplies the matched CPU `tools/llama_run.cpp` helper.  It
consumes the exact prompt token IDs from `rustllm tokenize --ids-only`, uses
the profile decode/threads/context values, and is validated for metadata,
prompt IDs, generated count/EOG semantics, and byte parity against `rustllm
run` stdout (stripping at most one trailing CLI newline).  The helper case is
optional: a helper failure or OOM under the cap is recorded honestly without
failing the benchmark by itself, while malformed or mismatched output fails
the run.  `--llama-bench` remains available as an optional synthetic
llama.cpp comparison for callers that still pass it; the memory-limit
workflow uses `--llama-run` instead.

Failures are closed: missing cgroup v2 memory/io accounting, inability to
create/enforce a fresh cgroup, missing `--stream-weights` CLI support, or a
model file that cannot be made cold abort with exit status 2.  Requirement
mismatches (engine failure/OOM, cold stats missing, parity failure) still
write the report and exit 1.

The script never downloads, builds, uploads, or mutates the model.  It writes
only below --out (plus a short-lived probe file next to the model).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CGROUP_ROOT = Path("/sys/fs/cgroup")
MEMORY_LIMIT_BYTES = 4 * 1024 ** 3
BUDGET_MAX_RAM_MB = 4096
MEMORY_HIGH_HEADROOM_BYTES = 128 * 1024 ** 2
LOGIT_COSINE_MIN = 0.99
DEFAULT_TIMEOUT = 1800

# Profiles keep the historical Qwen defaults intact and add the pinned OLMoE
# hosted 2 GiB gate without changing the existing command line.
PROFILES = {
    "qwen": {
        "label": "Qwen2.5-7B",
        "memory_limit_bytes": MEMORY_LIMIT_BYTES,
        "budget_max_ram_mb": BUDGET_MAX_RAM_MB,
        "default_prompt_tokens": 21,
        "default_decode_tokens": 16,
        "default_ctx_size": 2048,
        "default_threads": 4,
        "include_max_ram_run": True,
        "expected_prompt_ids": None,
        "moe_cache_mb": None,
        "require_zero_moe_cache": False,
    },
    "olmoe": {
        "label": "OLMoE-1B-7B gate",
        "memory_limit_bytes": 2 * 1024 ** 3,
        "budget_max_ram_mb": 2048,
        "default_prompt_tokens": 5,
        "default_decode_tokens": 8,
        "default_ctx_size": 256,
        "default_threads": 4,
        "include_max_ram_run": True,
        "expected_prompt_ids": (510, 5347, 273, 6181, 310),
        "moe_cache_mb": 0,
        "require_zero_moe_cache": True,
    },
    "olmoe-1gib": {
        "label": "OLMoE-1B-7B 1 GiB gate",
        "memory_limit_bytes": 1024 * 1024 ** 2,
        "budget_max_ram_mb": 1024,
        "default_prompt_tokens": 5,
        "default_decode_tokens": 8,
        "default_ctx_size": 256,
        "default_threads": 4,
        "include_max_ram_run": True,
        "expected_prompt_ids": (510, 5347, 273, 6181, 310),
        "moe_cache_mb": 0,
        "require_zero_moe_cache": True,
    },
}
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
CGROUP2_SUPER_MAGIC = 0x63677270

WAIT_EXEC = (
    "import os, sys\n"
    "sys.stdin.buffer.read(1)\n"
    "os.execvp(sys.argv[1], sys.argv[1:])\n"
)


class MemoryBenchError(RuntimeError):
    pass


class UnsupportedError(MemoryBenchError):
    """Environment or CLI feature cannot provide a verified hard-limited run."""


def tail(text: str | bytes | None, limit: int = 1200) -> str:
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = (text or "").strip()
    return text if len(text) <= limit else text[-limit:]


def parse_kv(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            out[parts[0]] = int(parts[1])
        except ValueError:
            continue
    return out


def parse_io_stat(text: str) -> dict:
    """Preserve raw per-device io.stat counters; stacked devices must not be summed."""
    devices: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or ":" not in parts[0]:
            continue
        device = parts[0]
        entry = {"rbytes": 0, "wbytes": 0, "rios": 0, "wios": 0, "dbytes": 0, "dios": 0}
        for item in parts[1:]:
            key, _, value = item.partition("=")
            if key in entry:
                try:
                    entry[key] = int(value)
                except ValueError:
                    pass
        devices[device] = entry
    return {"devices": devices, "device_count": len(devices), "raw": text}


def _unescape_mount_path(path: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), path)


def filesystem_device_candidates(path: Path) -> list[str]:
    """Candidate backing devices for path: st_dev first, then mountinfo superblock devs."""
    candidates: list[str] = []
    try:
        st = os.stat(path)
        candidates.append(f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
    except OSError:
        pass
    try:
        resolved = str(Path(path).resolve())
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
        resolved = ""
    mounts = []
    for line in lines:
        before, sep, _after = line.partition(" - ")
        if not sep:
            continue
        fields = before.split()
        if len(fields) >= 5 and ":" in fields[2]:
            mountpoint = _unescape_mount_path(fields[4])
            if resolved == mountpoint or resolved.startswith(mountpoint.rstrip("/") + "/"):
                mounts.append((len(mountpoint), fields[2]))
    for _, device in sorted(mounts, reverse=True):
        if device not in candidates:
            candidates.append(device)
    return candidates


def select_storage_read(io_parsed: dict, backing_devices: list[str] | tuple[str, ...] = ()) -> dict:
    """Choose the backing filesystem device; never sum stacked devices.

    A fallback device selection is explicitly labeled when the filesystem's
    major:minor is not present in io.stat.
    """
    devices = io_parsed.get("devices", {})
    chosen = None
    source = "none"
    for candidate in backing_devices:
        if candidate in devices:
            chosen = candidate
            source = f"backing_device:{candidate}"
            break
    if chosen is None and len(devices) == 1:
        chosen = next(iter(devices))
        source = "single_device_fallback"
    elif chosen is None and devices:
        chosen = max(devices, key=lambda dev: devices[dev].get("rbytes", 0))
        source = f"fallback_max_rbytes_device:{chosen}"
    entry = devices.get(chosen, {}) if chosen else {}
    return {
        "storage_read_bytes": entry.get("rbytes", 0),
        "storage_write_bytes": entry.get("wbytes", 0),
        "storage_read_device": chosen,
        "storage_read_source": source,
        "storage_read_backing_devices": list(backing_devices),
        "storage_read_uses_backing_device": source.startswith("backing_device:"),
        "storage_read_is_fallback": chosen is not None and not source.startswith("backing_device:"),
    }


def detect_cgroup2_mounts(mountinfo: str) -> list[str]:
    mounts = []
    for line in mountinfo.splitlines():
        before, sep, after = line.partition(" - ")
        if not sep:
            continue
        fields = before.split()
        post = after.split()
        if len(fields) >= 5 and post and post[0] == "cgroup2":
            mounts.append(fields[4])
    return mounts


def read_required_int(path: Path, what: str) -> int:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise UnsupportedError(f"cannot read {what} ({path}): {exc}") from exc
    try:
        return int(raw)
    except ValueError as exc:
        raise UnsupportedError(f"{what} ({path}) is not an integer: {raw!r}") from exc


def read_enforcement(cg_dir: Path, expected_limit_bytes: int) -> dict:
    """Read and verify the kernel-enforced cgroup v2 limits."""
    cg_dir = Path(cg_dir)
    try:
        max_raw = (cg_dir / "memory.max").read_text(encoding="utf-8").strip()
        swap_max_raw = (cg_dir / "memory.swap.max").read_text(encoding="utf-8").strip()
        controllers = (cg_dir / "cgroup.controllers").read_text(encoding="utf-8").split()
    except OSError as exc:
        raise UnsupportedError(f"cgroup v2 memory files unavailable in {cg_dir}: {exc}") from exc
    if max_raw != str(expected_limit_bytes):
        raise UnsupportedError(
            f"memory.max readback mismatch in {cg_dir}: got {max_raw!r}, expected {expected_limit_bytes}"
        )
    if swap_max_raw != "0":
        raise UnsupportedError(
            f"memory.swap.max readback mismatch in {cg_dir}: got {swap_max_raw!r}, expected '0'"
        )
    if "memory" not in controllers:
        raise UnsupportedError(
            f"memory controller is not enabled in fresh cgroup {cg_dir} (controllers={controllers})"
        )
    for needed in ("memory.peak", "memory.current", "memory.events", "memory.stat", "cgroup.procs"):
        if not (cg_dir / needed).exists():
            raise UnsupportedError(f"kernel is missing {needed} in cgroup v2 {cg_dir}")
    return {
        "cgroup_version": 2,
        "cgroup_path": str(cg_dir),
        "cgroup_name": cg_dir.name,
        "fresh_cgroup": True,
        "memory_max_bytes": expected_limit_bytes,
        "memory_max_raw": max_raw,
        "memory_swap_max_bytes": 0,
        "memory_swap_max_raw": swap_max_raw,
        "memory_controller_enabled": True,
        "controllers": controllers,
    }


def read_cgroup_metrics(
    cg_dir: Path, expected_limit_bytes: int, backing_devices: list[str] | tuple[str, ...] = (),
) -> dict:
    """Collect post-run kernel accounting while the fresh cgroup still exists."""
    cg_dir = Path(cg_dir)
    enforcement = read_enforcement(cg_dir, expected_limit_bytes)
    high_path = cg_dir / "memory.high"
    if high_path.exists():
        try:
            high_raw = high_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise UnsupportedError(f"cannot read memory.high ({high_path}): {exc}") from exc
        enforcement["memory_high_raw"] = high_raw
        if high_raw != "max":
            try:
                enforcement["memory_high_bytes"] = int(high_raw)
            except ValueError as exc:
                raise UnsupportedError(
                    f"memory.high ({high_path}) is not an integer or max: {high_raw!r}"
                ) from exc
    peak = read_required_int(cg_dir / "memory.peak", "memory.peak")
    current = read_required_int(cg_dir / "memory.current", "memory.current")
    try:
        events = parse_kv((cg_dir / "memory.events").read_text(encoding="utf-8"))
        stat = parse_kv((cg_dir / "memory.stat").read_text(encoding="utf-8"))
    except OSError as exc:
        raise UnsupportedError(f"cannot read cgroup v2 accounting in {cg_dir}: {exc}") from exc
    swap_current = read_required_int(cg_dir / "memory.swap.current", "memory.swap.current")
    swap_peak = None
    if (cg_dir / "memory.swap.peak").exists():
        swap_peak = read_required_int(cg_dir / "memory.swap.peak", "memory.swap.peak")
    swap_events = {}
    if (cg_dir / "memory.swap.events").exists():
        try:
            swap_events = parse_kv((cg_dir / "memory.swap.events").read_text(encoding="utf-8"))
        except OSError:
            swap_events = {}
    if not (cg_dir / "io.stat").exists():
        raise UnsupportedError(f"io.stat unavailable in cgroup v2 {cg_dir}; cannot record storage read_bytes")
    try:
        io_text = (cg_dir / "io.stat").read_text(encoding="utf-8")
    except OSError as exc:
        raise UnsupportedError(f"cannot read io.stat in {cg_dir}: {exc}") from exc
    io = parse_io_stat(io_text)
    selected = select_storage_read(io, backing_devices)
    oom_kill = events.get("oom_kill", 0)
    oom_group_kill = events.get("oom_group_kill", 0)
    peak_over = max(0, peak - expected_limit_bytes)
    return {
        "enforcement": enforcement,
        "configured_memory_max_bytes": expected_limit_bytes,
        "peak_memory_bytes": peak,
        "peak_memory_mib": round(peak / (1024.0 * 1024.0), 3),
        "peak_at_or_below_limit": peak <= expected_limit_bytes,
        "peak_within_configured_max": peak <= expected_limit_bytes,
        "peak_over_configured_max_bytes": peak_over,
        "peak_minus_configured_max_bytes": peak - expected_limit_bytes,
        "memory_current_bytes": current,
        "memory_events": events,
        "memory_stat": stat,
        "oom": events.get("oom", 0) > 0,
        "oom_kill": oom_kill,
        "oom_group_kill": oom_group_kill,
        "oom_killed": oom_kill > 0 or oom_group_kill > 0,
        "swap_max_bytes": 0,
        "swap_current_bytes": swap_current,
        "swap_peak_bytes": swap_peak,
        "swap_events": swap_events,
        "storage_read_bytes": selected["storage_read_bytes"],
        "storage_write_bytes": selected["storage_write_bytes"],
        "storage_read_mib": round(selected["storage_read_bytes"] / (1024.0 * 1024.0), 3),
        "storage_read_gib": round(selected["storage_read_bytes"] / (1024.0 ** 3), 3),
        "storage_read_device": selected["storage_read_device"],
        "storage_read_source": selected["storage_read_source"],
        "storage_read_backing_devices": selected["storage_read_backing_devices"],
        "storage_read_uses_backing_device": selected["storage_read_uses_backing_device"],
        "storage_read_is_fallback": selected["storage_read_is_fallback"],
        "io_stat": io,
    }


def parse_rustllm_run_stats(stderr: str) -> dict:
    text = stderr or ""
    match = re.search(
        r"prefill\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)\s*\|\s*"
        r"TTFT\s+([0-9.]+)\s+ms\s*\|\s*decode\s+(\d+)\s+tok\s+in\s+([0-9.]+)\s+ms\s+"
        r"\(([0-9.]+)\s+tok/s\)\s*\|\s*generated\s+(\d+)\s*\|\s*VmHWM\s+"
        r"(?:n/a|([0-9.]+)\s+MiB)",
        text,
    )
    if not match:
        raise MemoryBenchError(f"rustllm --stats line missing or malformed: {tail(text)}")
    loaded = re.search(
        r"prompt_tokens=(\d+)\s*\|\s*threads=(\d+)\s+backend=(\S+)\s+kv=(\S+)\s+ctx=(\d+)",
        text,
    )
    loaded_ms_match = re.search(r"loaded in\s+([0-9.]+)\s+ms", text)
    first_token_match = re.search(
        r"first_token:\s+post_load_ttft\s+([0-9.]+)\s+ms\s*\|\s*"
        r"load_inclusive\s+([0-9.]+)\s+ms",
        text,
    )
    post_load_ttft_ms = float(match.group(3))
    load_ms = float(loaded_ms_match.group(1)) if loaded_ms_match else None
    if first_token_match:
        post_load_ttft_ms = float(first_token_match.group(1))
        load_inclusive_ttft_ms = float(first_token_match.group(2))
        ttft_source = "explicit_cli_stats"
    elif load_ms is not None:
        load_inclusive_ttft_ms = load_ms + post_load_ttft_ms
        ttft_source = "load_ms_plus_post_load_ttft"
    else:
        load_inclusive_ttft_ms = None
        ttft_source = "unavailable"
    stats = {
        "prefill_ms": float(match.group(1)),
        "prefill_tok_s": float(match.group(2)),
        "ttft_ms": post_load_ttft_ms,
        "post_load_ttft_ms": post_load_ttft_ms,
        "load_inclusive_ttft_ms": load_inclusive_ttft_ms,
        "ttft_source": ttft_source,
        "load_ms": load_ms,
        "decode_tokens": int(match.group(4)),
        "decode_ms": float(match.group(5)),
        "decode_tok_s": float(match.group(6)),
        "generated": int(match.group(7)),
        "vm_hwm_mib": float(match.group(8)) if match.group(8) else None,
        "prompt_tokens": None,
        "threads": None,
        "backend": None,
        "kv": None,
        "ctx": None,
    }
    if loaded:
        stats.update({
            "prompt_tokens": int(loaded.group(1)),
            "threads": int(loaded.group(2)),
            "backend": loaded.group(3),
            "kv": loaded.group(4),
            "ctx": int(loaded.group(5)),
            "loaded_line": [line for line in text.splitlines() if "prompt_tokens=" in line][-1],
        })
    moe = re.search(
        r"moe cache:\s+capacity\s+(\d+)\s+experts\s+\(([0-9.]+)\s+MiB\)\s*\|\s*"
        r"hits\s+(\d+)\s+misses\s+(\d+)\s+evictions\s+(\d+)\s+prefetches\s+(\d+)",
        text,
    )
    if moe:
        stats.update({
            "moe_cache_capacity": int(moe.group(1)),
            "moe_cache_bytes_mib": float(moe.group(2)),
            "moe_cache_hits": int(moe.group(3)),
            "moe_cache_misses": int(moe.group(4)),
            "moe_cache_evictions": int(moe.group(5)),
            "moe_cache_prefetches": int(moe.group(6)),
        })
    return stats


def load_logits(path: Path) -> list[float]:
    data = Path(path).read_bytes()
    if not data or len(data) % 4:
        raise MemoryBenchError(f"invalid f32 logits file {path}: {len(data)} bytes")
    values = [value for value, in struct.iter_unpack("<f", data)]
    if not all(math.isfinite(v) for v in values):
        raise MemoryBenchError(f"non-finite logits in {path}")
    return values


def compare_logits(baseline_path: Path, stream_path: Path) -> dict:
    x = load_logits(baseline_path)
    y = load_logits(stream_path)
    if len(x) != len(y):
        raise MemoryBenchError(f"logits length mismatch: baseline={len(x)} stream={len(y)}")
    def dot(a, b):
        return math.fsum(u * v for u, v in zip(a, b))
    xx, yy = dot(x, x), dot(y, y)
    if xx <= 0.0 or yy <= 0.0:
        raise MemoryBenchError("zero-norm logits; cannot compute cosine parity")
    cosine = dot(x, y) / math.sqrt(xx * yy)
    top_x, top_y = x.index(max(x)), y.index(max(y))
    return {
        "logits": len(x),
        "cosine": cosine,
        "max_abs": max(abs(a - b) for a, b in zip(x, y)),
        "baseline_top": top_x,
        "stream_top": top_y,
        "top_match": top_x == top_y,
        "threshold_cosine": LOGIT_COSINE_MIN,
        "passed": cosine >= LOGIT_COSINE_MIN and top_x == top_y and x == y,
    }


def compare_text(baseline_text: str, stream_text: str) -> dict:
    return {
        "baseline_bytes": len(baseline_text.encode("utf-8")),
        "stream_bytes": len(stream_text.encode("utf-8")),
        "baseline_sha256": hashlib.sha256(baseline_text.encode("utf-8")).hexdigest(),
        "stream_sha256": hashlib.sha256(stream_text.encode("utf-8")).hexdigest(),
        "baseline_preview": baseline_text[:200],
        "stream_preview": stream_text[:200],
        "exact_match": baseline_text == stream_text and bool(baseline_text),
    }


def _libc():
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_long,
        ]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    except (OSError, AttributeError) as exc:
        raise UnsupportedError(f"mincore/libc unavailable: {exc}") from exc
    return libc


def file_residency(path: Path) -> dict:
    """Count resident file-cache pages using mmap+mincore without reading data."""
    path = Path(path)
    if sys.platform not in ("linux", "android"):
        raise UnsupportedError("mincore cold verification requires Linux")
    size = path.stat().st_size
    total_pages = (size + PAGE_SIZE - 1) // PAGE_SIZE
    if size == 0:
        return {
            "path": str(path), "size_bytes": 0, "page_size": PAGE_SIZE,
            "total_pages": 0, "resident_pages": 0, "resident_bytes": 0,
            "resident_ratio": 0.0,
        }
    libc = _libc()
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if addr in (None, ctypes.c_void_p(-1).value, -1):
            err = ctypes.get_errno()
            raise UnsupportedError(f"mmap failed for {path}: {os.strerror(err)}")
        try:
            vec = (ctypes.c_ubyte * total_pages)()
            rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec)
            if rc != 0:
                err = ctypes.get_errno()
                raise UnsupportedError(f"mincore failed for {path}: {os.strerror(err)}")
            resident_pages = sum(1 for b in vec if b & 1)
        finally:
            libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
    finally:
        os.close(fd)
    resident_bytes = min(size, resident_pages * PAGE_SIZE)
    return {
        "path": str(path),
        "size_bytes": size,
        "page_size": PAGE_SIZE,
        "total_pages": total_pages,
        "resident_pages": resident_pages,
        "resident_bytes": resident_bytes,
        "resident_ratio": resident_pages / max(1, total_pages),
    }


def evict_file_cold(path: Path, max_attempts: int = 3) -> dict:
    """Targeted clean-page eviction of one file, verified with mincore."""
    path = Path(path)
    if not path.is_file():
        raise MemoryBenchError(f"cold-eviction target is not a file: {path}")
    if not hasattr(os, "posix_fadvise"):
        raise UnsupportedError("POSIX_FADV_DONTNEED is unavailable on this platform")
    last = None
    for attempt in range(1, max_attempts + 1):
        fd = os.open(path, os.O_RDONLY)
        try:
            try:
                os.fsync(fd)
            except OSError:
                # Linux allows fsync on O_RDONLY; some filesystems return
                # EINVAL/EBADF.  The mincore check below still fails closed if
                # dirty pages cannot be evicted.
                pass
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            raise UnsupportedError(f"fadvise failed for {path}: {exc}") from exc
        finally:
            os.close(fd)
        last = file_residency(path)
        last["method"] = "posix_fadvise(POSIX_FADV_DONTNEED)+mincore"
        last["attempts"] = attempt
        if last["resident_pages"] == 0:
            return last
        if attempt < max_attempts:
            time.sleep(0.05 * attempt)
    raise UnsupportedError(
        f"file cache is not cold after targeted eviction: "
        f"{last['resident_pages']}/{last['total_pages']} pages resident in {path}"
    )


def _privileged_prefix() -> list[str]:
    if os.geteuid() == 0:
        return []
    sudo = shutil.which("sudo")
    if not sudo:
        raise UnsupportedError("creating a cgroup v2 benchmark needs root or passwordless sudo")
    return [sudo, "-n"]


def _run_privileged(args: list[str], input_text: str | None = None, timeout: int = 30) -> subprocess.CompletedProcess:
    cmd = _privileged_prefix() + args
    try:
        cp = subprocess.run(
            cmd, input=input_text, text=True, capture_output=True, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UnsupportedError(f"privileged cgroup operation failed ({args}): {exc}") from exc
    if cp.returncode != 0:
        raise UnsupportedError(
            f"privileged cgroup operation failed ({args}, rc={cp.returncode}): {tail(cp.stderr)}"
        )
    return cp


def privileged_mkdir(path: Path) -> None:
    _run_privileged(["mkdir", "--", str(path)])


def privileged_rmdir(path: Path) -> None:
    _run_privileged(["rmdir", "--", str(path)])


def privileged_write(path: Path, text: str) -> None:
    _run_privileged(["tee", "--", str(path)], input_text=text)


class CgroupManager:
    """Create fresh, uniquely named cgroup v2 children under a fixed mount."""

    def __init__(self, root: Path = CGROUP_ROOT, limit_bytes: int = MEMORY_LIMIT_BYTES):
        self.root = Path(root)
        self.limit_bytes = limit_bytes
        self.root_info: dict = {}

    def prepare_root(self) -> dict:
        if sys.platform != "linux":
            raise UnsupportedError("cgroup v2 benchmark requires Linux")
        try:
            mountinfo = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
        except OSError as exc:
            raise UnsupportedError(f"cannot read /proc/self/mountinfo: {exc}") from exc
        mounts = detect_cgroup2_mounts(mountinfo)
        try:
            resolved = str(self.root.resolve())
        except OSError as exc:
            raise UnsupportedError(f"cannot resolve cgroup root {self.root}: {exc}") from exc
        if resolved not in mounts:
            raise UnsupportedError(
                f"{resolved} is not a cgroup2 mount (found cgroup2 mounts: {mounts or 'none'})"
            )
        try:
            controllers = (self.root / "cgroup.controllers").read_text(encoding="utf-8").split()
        except OSError as exc:
            raise UnsupportedError(f"cannot read cgroup v2 controllers in {self.root}: {exc}") from exc
        if "memory" not in controllers:
            raise UnsupportedError(f"cgroup v2 memory controller unavailable (controllers={controllers})")
        if "io" not in controllers:
            raise UnsupportedError(
                f"cgroup v2 io controller unavailable; cannot account storage read_bytes (controllers={controllers})"
            )
        # Never write the parent's subtree_control: require the runner to have
        # already delegated memory and io, otherwise fail closed as unsupported.
        enabled = set()
        try:
            enabled = set((self.root / "cgroup.subtree_control").read_text(encoding="utf-8").split())
        except OSError as exc:
            raise UnsupportedError(f"cannot read cgroup.subtree_control in {self.root}: {exc}") from exc
        missing = [c for c in ("memory", "io") if c not in enabled]
        if missing:
            raise UnsupportedError(
                f"parent cgroup.subtree_control in {self.root} is missing {missing}; "
                f"refusing to modify parent controllers (enabled={sorted(enabled)})"
            )
        self.root_info = {
            "cgroup_version": 2,
            "mount": resolved,
            "kernel_release": platform.release(),
            "controllers": controllers,
            "subtree_control": sorted(enabled),
        }
        return self.root_info

    def create(self, limit_bytes: int | None = None, prefix: str = "rustllm-mem") -> tuple[Path, dict]:
        limit = self.limit_bytes if limit_bytes is None else limit_bytes
        name = f"{prefix}-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        path = self.root / name
        if path.exists():
            raise UnsupportedError(f"fresh cgroup path already exists: {path}")
        privileged_mkdir(path)
        try:
            privileged_write(path / "memory.swap.max", "0\n")
            privileged_write(path / "memory.max", f"{limit}\n")
            high = limit - MEMORY_HIGH_HEADROOM_BYTES
            if limit == self.limit_bytes and high > 0:
                # Start reclaim 128 MiB before the profile's hard cap to leave
                # headroom for transient page faults. Apply to both engines.
                privileged_write(path / "memory.high", f"{high}\n")
                if read_required_int(path / "memory.high", "memory.high") != high:
                    raise UnsupportedError("memory.high readback mismatch")
            enforcement = read_enforcement(path, limit)
            if limit == self.limit_bytes and high > 0:
                enforcement["memory_high_bytes"] = high
                enforcement["memory_high_raw"] = str(high)
        except Exception:
            try:
                privileged_rmdir(path)
            except Exception:
                pass
            raise
        return path, enforcement

    def remove(self, path: Path) -> dict:
        cleaned = False
        error = None
        for _ in range(5):
            try:
                privileged_rmdir(path)
                cleaned = True
                break
            except UnsupportedError as exc:
                error = str(exc)
                time.sleep(0.1)
        if not cleaned:
            raise UnsupportedError(f"failed to remove fresh cgroup {path}: {error}")
        return {"removed": True, "path": str(path)}


def run_in_cgroup(
    manager: CgroupManager,
    name: str,
    cmd: list[str],
    *,
    timeout: int,
    cold_files: tuple[Path, ...] = (),
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    limit_bytes: int | None = None,
    check_cold: bool = True,
    backing_devices: list[str] | tuple[str, ...] = (),
) -> dict:
    """Evict target files, create a fresh capped cgroup, run cmd, collect metrics."""
    limit = manager.limit_bytes if limit_bytes is None else limit_bytes
    evictions = []
    if check_cold:
        for path in cold_files:
            evictions.append(evict_file_cold(path))
    cg_path, enforcement = manager.create(limit_bytes=limit)
    start = time.monotonic()
    timed_out = False
    launch_error = None
    proc = None
    stdout = b""
    stderr = b""
    try:
        wrapper = [sys.executable, "-c", WAIT_EXEC, *cmd]
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        try:
            proc = subprocess.Popen(
                wrapper,
                cwd=str(cwd),
                env=run_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            launch_error = f"failed to start {cmd[0]}: {exc}"
        if proc is not None:
            try:
                privileged_write(cg_path / "cgroup.procs", f"{proc.pid}\n")
                procs = (cg_path / "cgroup.procs").read_text(encoding="utf-8").split()
                if str(proc.pid) not in procs:
                    raise UnsupportedError(
                        f"child pid {proc.pid} was not placed in fresh cgroup {cg_path}"
                    )
                if proc.stdin is not None:
                    proc.stdin.write(b"x")
                    proc.stdin.flush()
                    proc.stdin.close()
                    proc.stdin = None
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    proc.communicate(timeout=5)
                except Exception:
                    pass
                raise
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                stdout, stderr = proc.communicate()
        duration = time.monotonic() - start
        rc = None if proc is None else proc.returncode
        metrics = read_cgroup_metrics(cg_path, limit, backing_devices)
        procs_after = (cg_path / "cgroup.procs").read_text(encoding="utf-8").split()
    finally:
        cleanup = manager.remove(cg_path)
    signal_num = -rc if isinstance(rc, int) and rc < 0 else None
    return {
        "name": name,
        "command": cmd,
        "exit_status": rc,
        "exit_code": rc,
        "signal": signal_num,
        "timed_out": timed_out,
        "launch_error": launch_error,
        "duration_s": round(duration, 3),
        "stdout": stdout.decode("utf-8", errors="replace"),
        "stderr": stderr.decode("utf-8", errors="replace"),
        "cold_eviction": evictions,
        "procs_remaining": procs_after,
        "cleanup": cleanup,
        **metrics,
    }


def run_quiet(cmd: list[str], timeout: int = 30) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, cwd=str(ROOT), text=True, capture_output=True, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UnsupportedError(f"failed to run {' '.join(cmd)}: {exc}") from exc


def tokenize_prompt_ids(rustllm: Path, model: Path, prompt_file: Path) -> list[int]:
    """Confirm the prompt token IDs with the real CLI tokenizer."""
    cp = run_quiet(
        [str(rustllm), "tokenize", "-m", str(model), "--prompt-file", str(prompt_file), "--ids-only"],
        timeout=120,
    )
    if cp.returncode != 0:
        raise MemoryBenchError(
            f"rustllm tokenize failed (rc={cp.returncode}): {tail(cp.stderr)}"
        )
    lines = [line.strip() for line in (cp.stdout or "").splitlines() if line.strip()]
    if not lines:
        raise MemoryBenchError("rustllm tokenize produced no token ID list")
    try:
        ids = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise MemoryBenchError(f"rustllm tokenize output is not a token ID list: {tail(lines[-1])}") from exc
    if not isinstance(ids, list) or not all(type(i) is int and i >= 0 for i in ids):
        raise MemoryBenchError(f"invalid rustllm tokenize IDs: {tail(lines[-1])}")
    return ids


def probe_cli_stream_weights(
    executable: Path, label: str, subcommand: str | None = None,
    required_flags: tuple[str, ...] = ("--stream-weights",),
) -> str:
    prefix = [str(executable)] + ([subcommand] if subcommand else [])
    cp = run_quiet(prefix + ["--help"])
    text = (cp.stdout or "") + (cp.stderr or "")
    if cp.returncode == 0 and all(flag in text for flag in required_flags):
        return text
    # Verify flag acceptance even if a help screen omits an option: a
    # successful --help parse after the flags proves acceptance without a model.
    cp2 = run_quiet(prefix + list(required_flags) + ["--help"])
    text2 = (cp2.stdout or "") + (cp2.stderr or "")
    if cp2.returncode == 0 and "USAGE" in text2.upper():
        return text2
    raise UnsupportedError(
        f"{label} does not accept required flags {list(required_flags)} "
        f"(help rc={cp.returncode}, probe rc={cp2.returncode}): {tail(text or text2)}"
    )


def resolve_rustllm_bench(rustllm: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
    else:
        suffix = ".exe" if os.name == "nt" else ""
        path = rustllm.with_name("rustllm-bench" + suffix)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise UnsupportedError(
            f"rustllm-bench executable not found or not executable: {path} "
            "(build --bin rustllm-bench or pass --rustllm-bench)"
        )
    return path


def verify_kernel_enforcement(manager: CgroupManager, probe_dir: Path) -> dict:
    """Prove memory.max+swap.max=0 are enforced and file cache is charged."""
    probe_dir = Path(probe_dir)
    probe_limit = 128 * 1024 * 1024
    probe_file_bytes = 64 * 1024 * 1024
    path = probe_dir / f".rustllm-mem-probe-{os.getpid()}-{uuid.uuid4().hex[:8]}.bin"
    try:
        chunk = b"\0" * (1024 * 1024)
        with path.open("wb") as dst:
            for _ in range(probe_file_bytes // len(chunk)):
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        # File cache is charged to the reading child cgroup.
        reader = (
            "import sys\n"
            f"with open({str(path)!r}, 'rb') as f:\n"
            "    while f.read(1 << 20):\n"
            "        pass\n"
        )
        file_run = run_in_cgroup(
            manager, "kernel-probe-file-cache", [sys.executable, "-S", "-c", reader],
            timeout=120, cold_files=(path,), limit_bytes=probe_limit,
            backing_devices=filesystem_device_candidates(path),
        )
        charged_file = file_run["memory_stat"].get("file", 0)
        file_ok = (
            file_run["exit_status"] == 0
            and charged_file >= probe_file_bytes // 2
            and file_run["peak_memory_bytes"] >= probe_file_bytes // 2
        )
        if not file_ok:
            raise UnsupportedError(
                "kernel file-cache enforcement probe failed: "
                f"rc={file_run['exit_status']} peak={file_run['peak_memory_bytes']} "
                f"file_stat={charged_file} expected>={probe_file_bytes // 2}"
            )
        # Tiny bounded OOM probe: 32 MiB cgroup cap, but if the kernel did not
        # enforce it the child stops after touching 40 MiB (never allocates a
        # large unbounded buffer) and exits non-zero without oom_kill.
        oom_limit = 32 * 1024 * 1024
        oom_guard = 40 * 1024 * 1024
        oom_script = (
            "import sys\n"
            "chunks = []\n"
            "size = 0\n"
            f"while size < {oom_guard}:\n"
            "    b = bytearray(1024 * 1024)\n"
            "    for i in range(0, len(b), 4096):\n"
            "        b[i] = 1\n"
            "    chunks.append(b)\n"
            "    size += len(b)\n"
            "print('allocation unexpectedly survived', size)\n"
            "sys.exit(3)\n"
        )
        oom_run = run_in_cgroup(
            manager, "kernel-probe-oom", [sys.executable, "-S", "-c", oom_script],
            timeout=120, limit_bytes=oom_limit,
        )
        oom_ok = (
            oom_run["exit_status"] != 0
            and oom_run["oom_killed"]
            and oom_run["swap_current_bytes"] == 0
            and oom_run["swap_max_bytes"] == 0
        )
        if not oom_ok:
            raise UnsupportedError(
                "kernel OOM/swap enforcement probe failed: "
                f"rc={oom_run['exit_status']} oom_killed={oom_run['oom_killed']} "
                f"peak={oom_run['peak_memory_bytes']} limit={oom_limit} "
                f"swap_current={oom_run['swap_current_bytes']}"
            )
        return {
            "passed": True,
            "limit_bytes": probe_limit,
            "file_cache_probe": {
                "exit_status": file_run["exit_status"],
                "peak_memory_bytes": file_run["peak_memory_bytes"],
                "peak_over_configured_max_bytes": file_run["peak_over_configured_max_bytes"],
                "file_stat_bytes": charged_file,
                "probe_file_bytes": probe_file_bytes,
                "cold_file_resident_pages": file_run["cold_eviction"][0]["resident_pages"],
            },
            "oom_probe": {
                "configured_memory_max_bytes": oom_limit,
                "bounded_touch_guard_bytes": oom_guard,
                "exit_status": oom_run["exit_status"],
                "oom": oom_run["oom"],
                "oom_kill": oom_run["oom_kill"],
                "oom_killed": oom_run["oom_killed"],
                "peak_memory_bytes": oom_run["peak_memory_bytes"],
                "peak_at_or_below_limit": oom_run["peak_at_or_below_limit"],
                "peak_over_configured_max_bytes": oom_run["peak_over_configured_max_bytes"],
                "swap_current_bytes": oom_run["swap_current_bytes"],
                "swap_max_bytes": oom_run["swap_max_bytes"],
            },
        }
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def build_run_cmd(
    rustllm: Path, model: Path, prompt_file: Path, decode_tokens: int,
    threads: int, ctx_size: int, *, stream: bool, max_ram_mb: int | None = None,
    moe_cache_mb: int | None = None, token_trace: Path | None = None,
) -> list[str]:
    cmd = [
        str(rustllm), "run", "-m", str(model), "--prompt-file", str(prompt_file),
        "-n", str(decode_tokens), "-t", str(threads), "-c", str(ctx_size),
        "--kv-cache", "f16", "--temp", "0", "--stats",
    ]
    if max_ram_mb is not None:
        cmd.extend(["--max-ram", str(max_ram_mb)])
    if moe_cache_mb is not None:
        cmd.extend(["--moe-cache-mb", str(moe_cache_mb)])
    if token_trace is not None:
        cmd.extend(["--token-trace", str(token_trace)])
    cmd.append("--stream-weights" if stream else "--no-repack")
    return cmd


def build_logits_cmd(
    rustllm: Path, model: Path, prompt_file: Path, threads: int, ctx_size: int,
    output: Path, *, stream: bool, token_ids: list[int] | None = None,
    moe_cache_mb: int | None = None,
) -> list[str]:
    cmd = [
        str(rustllm), "logits", "-m", str(model),
        "-t", str(threads), "-c", str(ctx_size), "--kv-cache", "f16", "-o", str(output),
    ]
    if token_ids is None:
        cmd.extend(["--prompt-file", str(prompt_file)])
    else:
        cmd.extend(["--tokens", ",".join(str(i) for i in token_ids)])
    if moe_cache_mb is not None:
        cmd.extend(["--moe-cache-mb", str(moe_cache_mb)])
    cmd.append("--stream-weights" if stream else "--no-repack")
    return cmd


def build_bench_cmd(
    rustllm_bench: Path, model: Path, prompt_file: Path, prompt_text: str,
    decode_tokens: int, threads: int, ctx_size: int, bench_help: str,
) -> list[str]:
    # Invoke the real rustllm-bench binary directly (rustllm bench only
    # delegates). -n counts generated tokens, so request decode+1 to measure
    # exactly decode_tokens forward passes.
    cmd = [str(rustllm_bench), "-m", str(model)]
    if "--prompt-file" in bench_help:
        cmd.extend(["--prompt-file", str(prompt_file)])
    else:
        cmd.extend(["-p", prompt_text])
    cmd.extend([
        "-n", str(decode_tokens + 1), "-t", str(threads), "-c", str(ctx_size),
        "--kv-cache", "f16", "--temp", "0", "--stream-weights",
    ])
    if "--no-warmup" in bench_help:
        cmd.append("--no-warmup")
    elif "--warmup" in bench_help:
        cmd.extend(["--warmup", "0"])
    if "--repeat" in bench_help:
        cmd.extend(["--repeat", "1"])
    if "--json" in bench_help:
        cmd.append("--json")
    return cmd


def build_llama_bench_cmd(
    llama_bench: Path, model: Path, prompt_tokens: int, decode_tokens: int, threads: int,
) -> list[str]:
    return [
        str(llama_bench), "-m", str(model), "-p", str(prompt_tokens),
        "-n", str(decode_tokens), "-t", str(threads), "-r", "1",
        "-ngl", "0", "-o", "json",
    ]


def build_llama_run_cmd(
    llama_run: Path, model: Path, prompt_token_ids: list[int],
    decode_tokens: int, threads: int, ctx_size: int,
) -> list[str]:
    if not prompt_token_ids:
        raise MemoryBenchError("llama-run requires prompt token IDs from rustllm tokenize")
    return [
        str(llama_run),
        "--model", str(model),
        "--tokens", ",".join(str(token_id) for token_id in prompt_token_ids),
        "--n-gen", str(decode_tokens),
        "--threads", str(threads),
        "--ctx", str(ctx_size),
    ]


def parse_llama_run_json(stdout: str) -> dict:
    text = stdout or ""
    if not text.strip():
        raise MemoryBenchError("llama-run produced no JSON output")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MemoryBenchError(f"llama-run stdout is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MemoryBenchError("llama-run JSON stdout must be one object")
    return parsed


_HEX_RE = re.compile(r"^[0-9a-f]*$")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_llama_run_json(
    parsed: dict, *, expected_model: Path, expected_model_bytes: int,
    expected_prompt_token_ids: list[int], expected_decode_tokens: int,
    expected_threads: int, expected_ctx_size: int,
) -> dict:
    """Validate the helper's JSON metadata, token counts, EOG semantics and bytes."""
    if not isinstance(parsed, dict):
        raise MemoryBenchError("llama-run JSON output must be an object")
    mismatches: list[str] = []

    def mismatch(name: str, actual, expected) -> None:
        mismatches.append(f"{name}={actual!r} (expected {expected!r})")

    integer_exact = {
        "schema": 1,
        "model_file_bytes": expected_model_bytes,
        "prompt_tokens": len(expected_prompt_token_ids),
        "n_gen_requested": expected_decode_tokens,
        "threads": expected_threads,
        "threads_batch": expected_threads,
        "ctx_size_requested": expected_ctx_size,
        "ctx_size": expected_ctx_size,
        "gpu_layers": 0,
    }
    for name, expected in integer_exact.items():
        actual = parsed.get(name)
        if not _is_int(actual) or actual != expected:
            mismatch(name, actual, expected)
    string_exact = {
        "engine": "llama.cpp",
        "model": str(expected_model),
        "kv_cache": "f16",
        "devices": "cpu",
        "load_mode": "mmap",
        "lazy_mode": "off",
        "eog_source": "llama_vocab_is_eog",
    }
    for name, expected in string_exact.items():
        actual = parsed.get(name)
        if not isinstance(actual, str) or actual != expected:
            mismatch(name, actual, expected)
    for name, expected in (("use_extra_bufts", False), ("warmup", False), ("greedy", True)):
        if parsed.get(name) is not expected:
            mismatch(name, parsed.get(name), expected)
    for name in ("llama_version", "llama_commit", "model_desc"):
        value = parsed.get(name)
        if not isinstance(value, str) or not value.strip():
            mismatches.append(f"{name}={value!r} (expected non-empty string)")
    for name in ("model_tensor_bytes", "model_params"):
        value = parsed.get(name)
        if not _is_int(value) or value < 0:
            mismatches.append(f"{name}={value!r} (expected non-negative int)")
    for name in ("batch_size_requested", "batch_size", "ubatch_size_requested", "ubatch_size"):
        value = parsed.get(name)
        if not _is_int(value) or value < 1:
            mismatches.append(f"{name}={value!r} (expected positive int)")

    prompt_ids = parsed.get("prompt_token_ids")
    if (
        not isinstance(prompt_ids, list)
        or not all(_is_int(token_id) and token_id >= 0 for token_id in prompt_ids)
        or prompt_ids != list(expected_prompt_token_ids)
    ):
        mismatch("prompt_token_ids", prompt_ids, list(expected_prompt_token_ids))

    generated_ids = parsed.get("generated_token_ids")
    if not isinstance(generated_ids, list) or not all(
        _is_int(token_id) and token_id >= 0 for token_id in generated_ids
    ):
        mismatches.append("generated_token_ids is not a list of non-negative token IDs")
        generated_ids = None
    generated_tokens = parsed.get("generated_tokens")
    if (
        not _is_int(generated_tokens)
        or generated_tokens < 0
        or generated_tokens > expected_decode_tokens
    ):
        mismatch("generated_tokens", generated_tokens, f"0..{expected_decode_tokens}")
    elif generated_ids is not None and len(generated_ids) != generated_tokens:
        mismatch("len(generated_token_ids)", len(generated_ids), generated_tokens)

    hex_text = parsed.get("generated_bytes_hex")
    generated_bytes = None
    if (
        not isinstance(hex_text, str)
        or len(hex_text) % 2 != 0
        or not _HEX_RE.fullmatch(hex_text)
    ):
        mismatches.append(f"generated_bytes_hex={hex_text!r} (expected lowercase hex)")
    else:
        generated_bytes = bytes.fromhex(hex_text)
        byte_len = parsed.get("generated_bytes_len")
        if not _is_int(byte_len) or byte_len != len(generated_bytes):
            mismatch("generated_bytes_len", byte_len, len(generated_bytes))

    stopped = parsed.get("stopped_on_eog")
    if not isinstance(stopped, bool):
        mismatches.append(f"stopped_on_eog={stopped!r} (expected bool)")
    else:
        stop_reason = parsed.get("stop_reason")
        expected_reason = "eog" if stopped else "max_tokens"
        if not isinstance(stop_reason, str) or stop_reason != expected_reason:
            mismatch("stop_reason", stop_reason, expected_reason)
        eog_token = parsed.get("eog_token")
        if stopped:
            if not _is_int(eog_token) or eog_token < 0:
                mismatch("eog_token", eog_token, "non-negative int")
            elif generated_ids is not None and eog_token in generated_ids:
                mismatches.append("eog_token appears in generated_token_ids")
            if _is_int(generated_tokens) and generated_tokens >= expected_decode_tokens:
                mismatches.append(
                    f"generated_tokens={generated_tokens} "
                    f"(expected < {expected_decode_tokens} when stopped_on_eog)"
                )
        else:
            if eog_token is not None:
                mismatch("eog_token", eog_token, None)
            if _is_int(generated_tokens) and generated_tokens != expected_decode_tokens:
                mismatch("generated_tokens", generated_tokens, expected_decode_tokens)
        decode_calls = parsed.get("decode_calls")
        if _is_int(generated_tokens) and generated_tokens >= 0:
            expected_decode_calls = (
                generated_tokens if stopped else max(0, generated_tokens - 1)
            )
            if not _is_int(decode_calls) or decode_calls != expected_decode_calls:
                mismatch("decode_calls", decode_calls, expected_decode_calls)
            expected_measured = max(0, generated_tokens - 1)
            measured = parsed.get("decode_tokens_measured")
            if not _is_int(measured) or measured != expected_measured:
                mismatch("decode_tokens_measured", measured, expected_measured)

    for name in (
        "load_ms", "context_init_ms", "prefill_ms", "first_sample_ms", "ttft_ms",
        "post_load_ttft_ms", "load_inclusive_ttft_ms",
        "decode_ms", "total_ms", "prefill_tok_s", "decode_tok_s", "decode_ms_per_tok",
    ):
        value = parsed.get(name)
        if not _is_number(value) or value < 0:
            mismatches.append(f"{name}={value!r} (expected finite non-negative number)")

    if mismatches:
        raise MemoryBenchError("llama-run JSON mismatch: " + ", ".join(mismatches))

    llama_stats = {
        "prompt_tokens": parsed["prompt_tokens"],
        "threads": parsed["threads"],
        "ctx": parsed["ctx_size"],
        "n_gen_requested": parsed["n_gen_requested"],
        "generated": parsed["generated_tokens"],
        "generated_tokens": parsed["generated_tokens"],
        "decode_tokens": parsed["decode_tokens_measured"],
        "decode_calls": parsed["decode_calls"],
        "stopped_on_eog": parsed["stopped_on_eog"],
        "eog_token": parsed["eog_token"],
        "stop_reason": parsed["stop_reason"],
        "prefill_ms": parsed["prefill_ms"],
        "prefill_tok_s": parsed["prefill_tok_s"],
        "ttft_ms": parsed["ttft_ms"],
        "post_load_ttft_ms": parsed["post_load_ttft_ms"],
        "load_inclusive_ttft_ms": parsed["load_inclusive_ttft_ms"],
        "decode_ms": parsed["decode_ms"],
        "decode_tok_s": parsed["decode_tok_s"],
        "load_ms": parsed["load_ms"],
        "context_init_ms": parsed["context_init_ms"],
        "total_ms": parsed["total_ms"],
        "generated_bytes_len": parsed["generated_bytes_len"],
        "llama_version": parsed["llama_version"],
        "llama_commit": parsed["llama_commit"],
        "model_desc": parsed["model_desc"],
    }
    return {"generated_bytes": generated_bytes, "llama_stats": llama_stats}


def compare_llama_run_text(generated_bytes: bytes, rustllm_stdout: str) -> dict:
    """Compare helper generated bytes with rustllm run stdout.

    `rustllm run` always writes one newline after the generated text; strip at
    most that single trailing newline and nothing else.
    """
    raw = (rustllm_stdout or "").encode("utf-8")
    stripped_newline = raw.endswith(b"\n")
    cli_bytes = raw[:-1] if stripped_newline else raw

    def preview(data: bytes) -> str:
        return data[:200].decode("utf-8", errors="replace")

    return {
        "exact_match": generated_bytes == cli_bytes,
        "llama_bytes_len": len(generated_bytes),
        "rustllm_raw_bytes_len": len(raw),
        "rustllm_bytes_len": len(cli_bytes),
        "rustllm_trailing_newline_stripped": stripped_newline,
        "llama_sha256": hashlib.sha256(generated_bytes).hexdigest(),
        "rustllm_sha256": hashlib.sha256(cli_bytes).hexdigest(),
        "llama_hex": generated_bytes.hex(),
        "rustllm_hex": cli_bytes.hex(),
        "llama_preview": preview(generated_bytes),
        "rustllm_preview": preview(cli_bytes),
    }


def load_rustllm_token_trace(path: Path) -> dict:
    """Read the opt-in CLI sampled-token trace JSON (not re-tokenized text)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise MemoryBenchError(f"cannot read rustllm token trace {path}: {exc}") from exc
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MemoryBenchError(f"rustllm token trace {path} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MemoryBenchError(f"rustllm token trace {path} must be a JSON object")
    return parsed


def validate_rustllm_token_trace(
    parsed: dict, *, expected_prompt_token_ids: list[int], expected_decode_tokens: int,
) -> dict:
    """Validate actual sampled rustllm IDs, prompt IDs, lengths and EOG fields."""
    if not isinstance(parsed, dict):
        raise MemoryBenchError("rustllm token trace must be an object")
    mismatches: list[str] = []

    def mismatch(name: str, actual, expected) -> None:
        mismatches.append(f"{name}={actual!r} (expected {expected!r})")

    if parsed.get("schema") != 1 or not _is_int(parsed.get("schema")):
        mismatch("schema", parsed.get("schema"), 1)
    if parsed.get("engine") != "rustllm":
        mismatch("engine", parsed.get("engine"), "rustllm")
    prompt_ids = parsed.get("prompt_token_ids")
    if (
        not isinstance(prompt_ids, list)
        or not all(_is_int(token_id) and token_id >= 0 for token_id in prompt_ids)
        or prompt_ids != list(expected_prompt_token_ids)
    ):
        mismatch("prompt_token_ids", prompt_ids, list(expected_prompt_token_ids))
    prompt_tokens = parsed.get("prompt_tokens")
    if not _is_int(prompt_tokens) or (
        isinstance(prompt_ids, list) and prompt_tokens != len(prompt_ids)
    ) or prompt_tokens != len(expected_prompt_token_ids):
        mismatch("prompt_tokens", prompt_tokens, len(expected_prompt_token_ids))

    generated_ids = parsed.get("generated_token_ids")
    if not isinstance(generated_ids, list) or not all(
        _is_int(token_id) and token_id >= 0 for token_id in generated_ids
    ):
        mismatches.append("generated_token_ids is not a list of non-negative token IDs")
        generated_ids = None
    generated_tokens = parsed.get("generated_tokens")
    if not _is_int(generated_tokens) or generated_tokens < 0:
        mismatch("generated_tokens", generated_tokens, "non-negative int")
    elif generated_ids is not None and generated_tokens != len(generated_ids):
        mismatch("generated_tokens", generated_tokens, len(generated_ids))
    elif generated_tokens > expected_decode_tokens:
        mismatch("generated_tokens", generated_tokens, f"<= {expected_decode_tokens}")

    stopped = parsed.get("stopped_on_eog")
    stop_reason = parsed.get("stop_reason")
    eog_token = parsed.get("eog_token")
    valid_reasons = ("eog", "max_tokens", "stop_sequence", "context_limit")
    if stop_reason not in valid_reasons:
        mismatch("stop_reason", stop_reason, valid_reasons)
    if not isinstance(stopped, bool):
        mismatch("stopped_on_eog", stopped, "bool")
    elif stopped:
        if not _is_int(eog_token) or eog_token < 0:
            mismatch("eog_token", eog_token, "non-negative int when stopped_on_eog")
        elif generated_ids is not None and eog_token in generated_ids:
            mismatches.append("eog_token appears in generated_token_ids")
        if stop_reason != "eog":
            mismatch("stop_reason", stop_reason, "eog")
        if _is_int(generated_tokens) and generated_tokens >= expected_decode_tokens:
            mismatches.append(
                f"generated_tokens={generated_tokens} "
                f"(expected < {expected_decode_tokens} when stopped_on_eog)"
            )
    else:
        if eog_token is not None:
            mismatch("eog_token", eog_token, None)
        if stop_reason == "eog":
            mismatch("stop_reason", stop_reason, "non-eog when stopped_on_eog is false")
        if stop_reason == "max_tokens" and _is_int(generated_tokens):
            if generated_tokens != expected_decode_tokens:
                mismatch("generated_tokens", generated_tokens, expected_decode_tokens)
        elif _is_int(generated_tokens) and generated_tokens > expected_decode_tokens:
            mismatch("generated_tokens", generated_tokens, f"<= {expected_decode_tokens}")

    if mismatches:
        raise MemoryBenchError("rustllm token trace mismatch: " + ", ".join(mismatches))
    return {
        "schema": 1,
        "engine": "rustllm",
        "prompt_token_ids": list(prompt_ids),
        "prompt_tokens": prompt_tokens,
        "generated_token_ids": list(generated_ids),
        "generated_tokens": generated_tokens,
        "stopped_on_eog": stopped,
        "eog_token": eog_token,
        "stop_reason": stop_reason,
    }


def compare_trace_fields(a: dict | None, b: dict | None) -> dict:
    """Compare prompt IDs, generated IDs, lengths, EOG and stop reason separately."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return {
            "available": False,
            "prompt_token_ids_match": False,
            "prompt_lengths_match": False,
            "generated_token_ids_match": False,
            "generated_lengths_match": False,
            "eog_match": False,
            "stop_reason_match": False,
            "exact_ids_match": False,
            "exact_match": False,
        }
    pa, pb = a.get("prompt_token_ids"), b.get("prompt_token_ids")
    ga, gb = a.get("generated_token_ids"), b.get("generated_token_ids")
    pa_ok = isinstance(pa, list)
    pb_ok = isinstance(pb, list)
    ga_ok = isinstance(ga, list)
    gb_ok = isinstance(gb, list)
    prompt_ids_match = pa_ok and pb_ok and pa == pb
    prompt_lengths_match = pa_ok and pb_ok and len(pa) == len(pb)
    generated_ids_match = ga_ok and gb_ok and ga == gb
    generated_lengths_match = ga_ok and gb_ok and len(ga) == len(gb)
    eog_match = (
        a.get("stopped_on_eog") is b.get("stopped_on_eog")
        and a.get("eog_token") == b.get("eog_token")
    )
    stop_reason_match = a.get("stop_reason") == b.get("stop_reason")
    exact_ids_match = (
        prompt_ids_match and prompt_lengths_match
        and generated_ids_match and generated_lengths_match
    )
    return {
        "available": True,
        "prompt_token_ids_match": prompt_ids_match,
        "prompt_lengths_match": prompt_lengths_match,
        "generated_token_ids_match": generated_ids_match,
        "generated_lengths_match": generated_lengths_match,
        "eog_match": eog_match,
        "stop_reason_match": stop_reason_match,
        "exact_ids_match": exact_ids_match,
        "exact_match": exact_ids_match and eog_match and stop_reason_match,
    }


def capture_plan_logs(
    rustllm: Path, model: Path, out: Path, *, budget_max_ram_mb: int,
    include_budget_run: bool, moe_cache_mb: int | None,
) -> list[dict]:
    """Run `rustllm plan` outside the measured cgroup, before cold eviction."""
    jobs = [("plan-baseline.txt", ["plan", "-m", str(model), "--no-repack"])]
    if include_budget_run:
        jobs.append((
            "plan-stream-max-ram.txt",
            [
                "plan", "-m", str(model), "--stream-weights",
                "--max-ram", str(budget_max_ram_mb),
            ],
        ))
    logs = []
    for filename, tail_args in jobs:
        cmd = [str(rustllm), *tail_args]
        if moe_cache_mb is not None:
            cmd.extend(["--moe-cache-mb", str(moe_cache_mb)])
        try:
            cp = subprocess.run(
                cmd, cwd=str(ROOT), text=True, capture_output=True, timeout=120,
            )
            stdout, stderr, rc = cp.stdout or "", cp.stderr or "", cp.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise MemoryBenchError(f"failed to log rustllm plan ({cmd}): {exc}") from exc
        path = out / filename
        path.write_text(
            f"$ {' '.join(cmd)}\n[exit {rc}]\n--- stdout ---\n{stdout}"
            f"--- stderr ---\n{stderr}",
            encoding="utf-8",
        )
        logs.append({
            "path": filename,
            "command": cmd,
            "exit_status": rc,
            "stdout_bytes": len(stdout.encode("utf-8")),
            "stderr_bytes": len(stderr.encode("utf-8")),
            "measured_cgroup": False,
            "before_cold_eviction": True,
        })
    return logs


def parse_llama_bench(stdout: str) -> dict:
    start = stdout.find("[")
    if start < 0:
        raise MemoryBenchError(f"llama-bench output has no JSON array: {tail(stdout)}")
    entries, _ = json.JSONDecoder().raw_decode(stdout[start:])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise MemoryBenchError("llama-bench JSON is not an array of objects")
    tests = []
    for entry in entries:
        tests.append({
            "test": entry.get("test"),
            "n_prompt": entry.get("n_prompt"),
            "n_gen": entry.get("n_gen"),
            "avg_ts": entry.get("avg_ts"),
            "samples_ts": entry.get("samples_ts"),
            "stddev_ts": entry.get("stddev_ts"),
            "threads": entry.get("n_threads"),
            "model_type": entry.get("model_type"),
        })
    return {"tests": tests}


def run_execution_eligible_for_text_parity(case: dict, expected_decode_tokens: int) -> bool:
    """Text parity needs successful execution + valid generated counts only.

    Auxiliary stats validation (for example zero-cache / prompt-count checks)
    may fail and still mark the overall gate failed; it must not hide an
    otherwise valid byte-identical greedy text comparison.
    """
    if not isinstance(case, dict):
        return False
    if case.get("launch_error") is not None:
        return False
    if case.get("exit_status") != 0 or case.get("timed_out") or case.get("oom_killed"):
        return False
    if case.get("procs_remaining"):
        return False
    stats = case.get("run_stats")
    if not isinstance(stats, dict):
        return False
    return (
        stats.get("generated") == expected_decode_tokens
        and stats.get("decode_tokens") == max(0, expected_decode_tokens - 1)
    )


def compare_run_text_parity(
    baseline: dict, stream_case: dict, expected_decode_tokens: int,
) -> dict | None:
    if not (
        run_execution_eligible_for_text_parity(baseline, expected_decode_tokens)
        and run_execution_eligible_for_text_parity(stream_case, expected_decode_tokens)
    ):
        return None
    return compare_text(baseline.get("stdout", ""), stream_case.get("stdout", ""))


def validate_run_stats(
    stats: dict, *, expected_prompt_tokens: int, decode_tokens: int, threads: int,
    require_zero_moe_cache: bool = False, token_trace: dict | None = None,
) -> None:
    expected_generated = decode_tokens
    expected_decode_measured = max(0, decode_tokens - 1)
    if token_trace is not None and token_trace.get("stopped_on_eog") is True:
        expected_generated = len(token_trace.get("generated_token_ids", []))
        expected_decode_measured = max(0, expected_generated - 1)
    checks = [
        ("prompt_tokens", stats.get("prompt_tokens"), expected_prompt_tokens),
        ("threads", stats.get("threads"), threads),
        ("generated", stats.get("generated"), expected_generated),
        ("decode_tokens", stats.get("decode_tokens"), expected_decode_measured),
    ]
    if token_trace is not None and stats.get("generated") != len(
        token_trace.get("generated_token_ids", [])
    ):
        mismatches_extra = [
            f"generated={stats.get('generated')!r} (trace generated_token_ids="
            f"{len(token_trace.get('generated_token_ids', []))})"
        ]
    else:
        mismatches_extra = []
    mismatches = mismatches_extra + [
        f"{name}={actual!r} (expected {expected!r})"
        for name, actual, expected in checks if actual != expected
    ]
    if require_zero_moe_cache:
        if stats.get("moe_cache_capacity") != 0:
            mismatches.append(
                f"moe_cache_capacity={stats.get('moe_cache_capacity')!r} (expected 0)"
            )
        if stats.get("moe_cache_bytes_mib") != 0.0:
            mismatches.append(
                f"moe_cache_bytes_mib={stats.get('moe_cache_bytes_mib')!r} (expected 0.0)"
            )
    if mismatches:
        raise MemoryBenchError("rustllm run stats mismatch: " + ", ".join(mismatches))


def parse_bench_json_required(stdout: str) -> dict:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise MemoryBenchError("rustllm-bench produced no JSON output")
    try:
        value = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise MemoryBenchError(f"rustllm-bench JSON required but last line is invalid: {exc}") from exc
    if not isinstance(value, dict):
        raise MemoryBenchError("rustllm-bench JSON output must be an object")
    return value


def validate_bench_json(
    parsed: dict, *, expected_prompt_tokens: int, decode_tokens: int,
    threads: int, ctx_size: int, require_zero_moe_cache: bool = False,
) -> None:
    checks = [
        ("prompt_tokens", parsed.get("prompt_tokens"), expected_prompt_tokens),
        ("threads", parsed.get("threads"), threads),
        ("ctx_size", parsed.get("ctx_size"), ctx_size),
        ("decode_tokens_requested", parsed.get("decode_tokens_requested"), decode_tokens + 1),
        ("decode_tokens_measured", parsed.get("decode_tokens_measured"), decode_tokens),
        ("generated_tokens", parsed.get("generated_tokens"), decode_tokens + 1),
    ]
    mismatches = [
        f"{name}={actual!r} (expected {expected!r})"
        for name, actual, expected in checks if actual != expected
    ]
    if parsed.get("stream_weights") is not True:
        mismatches.append(f"stream_weights={parsed.get('stream_weights')!r} (expected True)")
    if require_zero_moe_cache:
        if parsed.get("moe_cache_capacity") != 0:
            mismatches.append(
                f"moe_cache_capacity={parsed.get('moe_cache_capacity')!r} (expected 0)"
            )
        if parsed.get("moe_cache_bytes") != 0:
            mismatches.append(
                f"moe_cache_bytes={parsed.get('moe_cache_bytes')!r} (expected 0)"
            )
    if mismatches:
        raise MemoryBenchError("rustllm-bench JSON mismatch: " + ", ".join(mismatches))


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_report(out: Path, summary: dict) -> None:
    manifest = summary.get("manifest", {})
    kernel = summary.get("kernel_probe", {})
    profile_name = manifest.get("profile", "qwen")
    profile = PROFILES.get(profile_name, PROFILES["qwen"])
    limit_bytes = manifest.get("memory_limit_bytes", profile["memory_limit_bytes"])
    high_bytes = manifest.get(
        "memory_high_bytes", max(0, limit_bytes - MEMORY_HIGH_HEADROOM_BYTES)
    )
    cap_gib = limit_bytes / (1024.0 ** 3)
    high_mib = high_bytes // (1024 ** 2)
    budget_max_ram_mb = (manifest.get("workload") or {}).get(
        "budget_run_max_ram_mb", profile["budget_max_ram_mb"]
    )
    lines = [
        f"# {cap_gib:g} GiB cgroup v2 memory benchmark ({profile['label']})",
        "",
        f"- Status: **{summary.get('status')}** (exit {summary.get('exit_code')})",
        f"- Model: `{manifest.get('model', {}).get('path')}` — "
        f"{manifest.get('model', {}).get('bytes')} bytes",
        f"- Kernel: `{manifest.get('kernel', {}).get('kernel_release')}`; "
        f"cgroup v2 mount `{manifest.get('kernel', {}).get('mount')}`",
        f"- Enforcement: configured `memory.max={limit_bytes}` bytes ({cap_gib:g} GiB), "
        f"`memory.high={high_mib} MiB`, `memory.swap.max=0`; parent subtree_control reused read-only; "
        f"fresh cgroup per run; targeted fadvise+mincore cold check before each run",
        "- Peak accounting: `memory.peak` is reported exactly. `Peak<=cap` is a strict "
        "byte comparison against configured `memory.max`; any transient overshoot is "
        "reported in `Over cap B` and never relabeled as below the cap.",
        f"- Kernel probe: file-cache charged={kernel.get('file_cache_probe', {}).get('file_stat_bytes')} bytes, "
        f"OOM kill={kernel.get('oom_probe', {}).get('oom_killed')} "
        f"(cap={kernel.get('oom_probe', {}).get('configured_memory_max_bytes')} B, "
        f"peak={kernel.get('oom_probe', {}).get('peak_memory_bytes')} B, "
        f"over={kernel.get('oom_probe', {}).get('peak_over_configured_max_bytes')} B, "
        f"bounded_guard={kernel.get('oom_probe', {}).get('bounded_touch_guard_bytes')} B), "
        f"swap={kernel.get('oom_probe', {}).get('swap_current_bytes')} bytes",
    ]
    plan_logs = manifest.get("plan_logs") or []
    if plan_logs:
        lines.append(
            "- `rustllm plan` logs (run outside the measured cgroup, before cold eviction): "
            + ", ".join(
                f"`{entry.get('path')}` (exit {entry.get('exit_status')})" for entry in plan_logs
            )
        )
    lines.extend([
        "",
        "## Runs",
        "",
        "| Run | Exit | OOM | VmHWM MiB | Peak MiB | Cap MiB | Peak<=cap | Over cap B | Swap B | Read MiB | Read GiB | Read device | Read source | Wall s | Prefill tok/s | Post-load TTFT ms | Load-incl first token ms | Decode tok/s | Generated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    cap_mib = limit_bytes / (1024.0 * 1024.0)
    for case in summary.get("cases", []):
        stats = case.get("run_stats") or case.get("llama_stats") or {}
        vm_hwm = stats.get("vm_hwm_mib")
        vm_hwm_text = "n/a" if vm_hwm is None else vm_hwm
        if vm_hwm is None and str(case.get("name", "")).endswith("-bench"):
            bench_parsed = case.get("parsed") or case.get("bench_stats") or {}
            bench_peak = bench_parsed.get("peak_rss_mb")
            if bench_peak is not None:
                vm_hwm_text = f"{bench_peak} (bench peak_rss_mb surrogate)"
        post_ttft = stats.get("post_load_ttft_ms", stats.get("ttft_ms", "n/a"))
        load_inclusive_ttft = stats.get("load_inclusive_ttft_ms", "n/a")
        lines.append(
            f"| {case.get('name')} | {case.get('exit_status')} | {case.get('oom_killed')} "
            f"| {vm_hwm_text} | {case.get('peak_memory_mib')} | {cap_mib:.1f} "
            f"| {case.get('peak_at_or_below_limit')} | {case.get('peak_over_configured_max_bytes')} "
            f"| {case.get('swap_current_bytes')} | {case.get('storage_read_mib')} "
            f"| {case.get('storage_read_gib')} | {case.get('storage_read_device')} "
            f"| {case.get('storage_read_source')} | {case.get('duration_s')} "
            f"| {stats.get('prefill_tok_s', 'n/a')} | {post_ttft} "
            f"| {load_inclusive_ttft} "
            f"| {stats.get('decode_tok_s', 'n/a')} | {stats.get('generated', 'n/a')} |"
        )
    parity = summary.get("parity", {})
    text_parity = parity.get("text") or {}
    text_budget = parity.get("text_budget") or {}
    logits_parity = parity.get("logits") or {}
    parity_lines = [
        "",
        "## Parity vs --no-repack baseline",
        "",
        f"- Greedy text exact match: **{text_parity.get('exact_match')}** "
        f"(baseline {text_parity.get('baseline_bytes')} B, stream {text_parity.get('stream_bytes')} B)",
    ]
    if budget_max_ram_mb is not None:
        parity_lines.extend([
            f"- Greedy text exact match (baseline vs --stream-weights --max-ram {budget_max_ram_mb}): "
            f"**{text_budget.get('exact_match')}** "
            f"(baseline {text_budget.get('baseline_bytes')} B, budget {text_budget.get('stream_bytes')} B)",
        ])
    else:
        parity_lines.append(
            "- Greedy text exact match (baseline vs --stream-weights --max-ram): "
            "omitted for this profile (redundant MoE gate run)"
        )
    token_trace = parity.get("token_trace") or {}
    for label, key in (("stream", "baseline_vs_stream"), ("budget", "baseline_vs_budget")):
        trace_cmp = token_trace.get(key)
        if trace_cmp is not None:
            parity_lines.append(
                f"- Token trace (baseline vs {label}): prompt IDs **{trace_cmp.get('prompt_token_ids_match')}**, "
                f"prompt lengths **{trace_cmp.get('prompt_lengths_match')}**, "
                f"generated IDs **{trace_cmp.get('generated_token_ids_match')}**, "
                f"generated lengths **{trace_cmp.get('generated_lengths_match')}**, "
                f"EOG **{trace_cmp.get('eog_match')}**, "
                f"stop reason **{trace_cmp.get('stop_reason_match')}**"
            )
    parity_lines.extend([
        f"- Logits: cosine **{logits_parity.get('cosine')}**, max_abs "
        f"**{logits_parity.get('max_abs')}**, top token "
        f"{logits_parity.get('baseline_top')} vs {logits_parity.get('stream_top')}, "
        f"passed **{logits_parity.get('passed')}**",
    ])
    if budget_max_ram_mb is not None:
        parity_lines.append(
            f"- Generated counts: baseline `{parity.get('generated', {}).get('baseline')}`, "
            f"stream `{parity.get('generated', {}).get('stream')}`, "
            f"budget `{parity.get('generated', {}).get('budget')}`, requested "
            f"`{parity.get('generated', {}).get('requested')}`"
        )
    else:
        parity_lines.append(
            f"- Generated counts: baseline `{parity.get('generated', {}).get('baseline')}`, "
            f"stream `{parity.get('generated', {}).get('stream')}`, requested "
            f"`{parity.get('generated', {}).get('requested')}`"
        )
    if profile.get("require_zero_moe_cache") and budget_max_ram_mb is not None:
        by_name = {c.get("name"): c for c in summary.get("cases", [])}
        budget_case = by_name.get(f"stream-weights-max-ram-{budget_max_ram_mb}-run")
        if budget_case is not None:
            cold = budget_case.get("cold_eviction") or [{}]
            cold_pages = cold[0].get("resident_pages", "n/a")
            parity_lines.append(
                f"- Budget run cgroup parity: exit `{budget_case.get('exit_status')}`, "
                f"OOM event `{budget_case.get('oom')}`, "
                f"OOM kill `{budget_case.get('oom_killed')}`, "
                f"peak `{budget_case.get('peak_memory_mib')}` MiB "
                f"(Peak<=cap `{budget_case.get('peak_at_or_below_limit')}`, "
                f"over `{budget_case.get('peak_over_configured_max_bytes')}` B), "
                f"swap `{budget_case.get('swap_current_bytes')}` B, "
                f"cold resident pages `{cold_pages}`, "
                f"read `{budget_case.get('storage_read_mib')}` MiB / "
                f"`{budget_case.get('storage_read_gib')}` GiB "
                f"({budget_case.get('storage_read_device')} / "
                f"{budget_case.get('storage_read_source')}), "
                f"wall `{budget_case.get('duration_s')}` s"
            )
            cache_parts = []
            for label, case_name in (
                ("baseline", "baseline-run-no-repack"),
                ("stream", "stream-weights-run"),
                ("budget", f"stream-weights-max-ram-{budget_max_ram_mb}-run"),
            ):
                stats = (by_name.get(case_name) or {}).get("run_stats") or {}
                cache_parts.append(
                    f"{label} `capacity {stats.get('moe_cache_capacity', 'n/a')} experts "
                    f"({stats.get('moe_cache_bytes_mib', 'n/a')} MiB)`"
                )
            parity_lines.append(
                "- Zero MoE heap cache: " + ", ".join(cache_parts)
            )
    lines.extend(parity_lines + [
        "",
        f"## llama.cpp CPU matched real prompt (same {cap_gib:g} GiB cap, cold file)",
        "",
    ])
    llama_run = summary.get("llama_run") or {}
    if llama_run.get("skipped") or not llama_run:
        lines.append("- Skipped (no llama-run supplied).")
    else:
        lines.append(f"- Status: **{llama_run.get('status', 'unknown')}**")
        lines.append(
            f"- Exit {llama_run.get('exit_status')}, OOM {llama_run.get('oom_killed')}, "
            f"peak {llama_run.get('peak_memory_mib')} MiB (strict Peak<=cap "
            f"{llama_run.get('peak_at_or_below_limit')}, over {llama_run.get('peak_over_configured_max_bytes')} B), "
            f"swap {llama_run.get('swap_current_bytes')} B, "
            f"storage read {llama_run.get('storage_read_mib')} MiB / {llama_run.get('storage_read_gib')} GiB "
            f"({llama_run.get('storage_read_device')} / {llama_run.get('storage_read_source')}), "
            f"wall {llama_run.get('duration_s')} s"
        )
        llama_stats = llama_run.get("llama_stats") or {}
        if llama_stats:
            lines.append(
                f"- Throughput: prefill {llama_stats.get('prefill_tok_s')} tok/s, "
                f"post-load TTFT {llama_stats.get('post_load_ttft_ms', llama_stats.get('ttft_ms'))} ms, "
                f"load-inclusive first token {llama_stats.get('load_inclusive_ttft_ms')} ms, "
                f"decode {llama_stats.get('decode_tok_s')} tok/s; "
                f"generated {llama_stats.get('generated')}/{llama_stats.get('n_gen_requested')} tokens "
                f"(decode_tokens_measured={llama_stats.get('decode_tokens')}, "
                f"decode_calls={llama_stats.get('decode_calls')}, "
                f"stopped_on_eog={llama_stats.get('stopped_on_eog')}, "
                f"eog_token={llama_stats.get('eog_token')}, "
                f"stop_reason={llama_stats.get('stop_reason')}); "
                f"threads {llama_stats.get('threads')}, ctx {llama_stats.get('ctx')}, "
                f"llama.cpp {llama_stats.get('llama_version')} commit {llama_stats.get('llama_commit')}"
            )
        llama_parity = llama_run.get("text_parity") or {}
        if llama_parity:
            lines.append(
                f"- Byte parity vs rustllm run stdout: **{llama_parity.get('exact_match')}** "
                f"(llama.cpp {llama_parity.get('llama_bytes_len')} B, rustllm "
                f"{llama_parity.get('rustllm_bytes_len')} B after "
                f"single-trailing-newline strip={llama_parity.get('rustllm_trailing_newline_stripped')}; "
                f"rustllm raw {llama_parity.get('rustllm_raw_bytes_len')} B)"
            )
        llama_trace = llama_run.get("token_trace_parity") or {}
        if llama_trace:
            lines.append(
                f"- Token trace vs rustllm: prompt IDs **{llama_trace.get('prompt_token_ids_match')}**, "
                f"prompt lengths **{llama_trace.get('prompt_lengths_match')}**, "
                f"generated IDs **{llama_trace.get('generated_token_ids_match')}**, "
                f"generated lengths **{llama_trace.get('generated_lengths_match')}**, "
                f"EOG **{llama_trace.get('eog_match')}**, "
                f"stop reason **{llama_trace.get('stop_reason_match')}**"
            )
        if llama_run.get("validation_error"):
            lines.append(f"- Validation/failure detail: {llama_run.get('validation_error')}")
    lines.extend([
        "",
        f"## llama.cpp CPU llama-bench (same {cap_gib:g} GiB cap, cold file)",
        "",
    ])
    llama = summary.get("llama_bench") or {}
    if llama.get("skipped"):
        lines.append("- Skipped (no llama-bench supplied).")
    else:
        lines.append(
            f"- Exit {llama.get('exit_status')}, OOM {llama.get('oom_killed')}, "
            f"peak {llama.get('peak_memory_mib')} MiB (strict Peak<=cap "
            f"{llama.get('peak_at_or_below_limit')}, over {llama.get('peak_over_configured_max_bytes')} B), "
            f"storage read {llama.get('storage_read_mib')} MiB / {llama.get('storage_read_gib')} GiB "
            f"({llama.get('storage_read_device')} / {llama.get('storage_read_source')})"
        )
        tests = (llama.get("parsed") or {}).get("tests") or []
        for test in tests:
            lines.append(
                f"- {test.get('test')}: avg {test.get('avg_ts')} tok/s "
                f"(n_prompt={test.get('n_prompt')}, n_gen={test.get('n_gen')}, "
                f"samples_ts={test.get('samples_ts')})"
            )
    if summary.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {w}" for w in summary["warnings"])
    if summary.get("errors"):
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {err}" for err in summary["errors"])
    lines.extend([
        "",
        "Models are never uploaded. Artifacts contain only reports and logs.",
        "",
    ])
    text = "\n".join(lines)
    (out / "report.md").write_text(text, encoding="utf-8")


def run_benchmark(args) -> int:
    profile_name = getattr(args, "profile", "qwen")
    profile = PROFILES[profile_name]
    limit_bytes = profile["memory_limit_bytes"]
    expected_high_bytes = limit_bytes - MEMORY_HIGH_HEADROOM_BYTES
    budget_max_ram_mb = profile["budget_max_ram_mb"]
    include_budget_run = profile["include_max_ram_run"]
    moe_cache_mb = profile.get("moe_cache_mb")
    require_zero_moe_cache = bool(profile.get("require_zero_moe_cache"))
    rustllm = Path(args.rustllm).expanduser().resolve()
    if not rustllm.is_file() or not os.access(rustllm, os.X_OK):
        raise UnsupportedError(f"rustllm executable not found or not executable: {rustllm}")
    rustllm_bench = resolve_rustllm_bench(rustllm, args.rustllm_bench)
    model = Path(args.model).expanduser().resolve(strict=True)
    prompt_file = Path(args.prompt_file).expanduser().resolve(strict=True)
    parity_prompt = Path(args.parity_prompt_file).expanduser().resolve(strict=True)
    prompt_text = prompt_file.read_text(encoding="utf-8")
    if not prompt_text:
        raise MemoryBenchError(f"prompt file is empty: {prompt_file}")
    expected_prompt_tokens = args.prompt_tokens
    if expected_prompt_tokens is None or expected_prompt_tokens < 1:
        raise MemoryBenchError("--prompt-tokens must be a positive expected prompt token count")
    llama_bench = None
    if args.llama_bench:
        llama_bench = Path(args.llama_bench).expanduser().resolve()
        if not llama_bench.is_file() or not os.access(llama_bench, os.X_OK):
            raise UnsupportedError(f"llama-bench not found or not executable: {llama_bench}")
    llama_run = None
    if getattr(args, "llama_run", None):
        llama_run = Path(args.llama_run).expanduser().resolve()
        if not llama_run.is_file() or not os.access(llama_run, os.X_OK):
            raise UnsupportedError(f"llama-run not found or not executable: {llama_run}")
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    model_backing_devices = filesystem_device_candidates(model)

    manifest = {
        "schema": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "profile": profile_name,
        "model": {
            "path": str(model), "bytes": model.stat().st_size,
            "backing_device_candidates": model_backing_devices,
        },
        "prompts": {
            "prompt": str(prompt_file),
            "parity_prompt": str(parity_prompt),
            "prompt_sha256": hashlib.sha256(prompt_file.read_bytes()).hexdigest(),
            "parity_prompt_sha256": hashlib.sha256(parity_prompt.read_bytes()).hexdigest(),
        },
        "workload": {
            "threads": args.threads,
            "decode_tokens": args.decode_tokens,
            "ctx_size": args.ctx_size,
            "prompt_tokens_for_llama_bench": args.prompt_tokens,
            "llama_run_n_gen": args.decode_tokens if llama_run else None,
            "llama_run_threads": args.threads if llama_run else None,
            "llama_run_ctx_size": args.ctx_size if llama_run else None,
            "budget_run_max_ram_mb": budget_max_ram_mb,
            "timeout_s": args.timeout,
        },
        "memory_limit_bytes": limit_bytes,
        "memory_high_bytes": expected_high_bytes,
        "memory_swap_max_bytes": 0,
        "tools": {
            "rustllm": str(rustllm),
            "rustllm_bench": str(rustllm_bench),
            "llama_bench": str(llama_bench) if llama_bench else None,
            "llama_run": str(llama_run) if llama_run else None,
        },
    }
    help_texts = {}
    manager = CgroupManager(limit_bytes=limit_bytes)
    cases: list[dict] = []
    errors: list[str] = []
    warnings: list[str] = []
    llama_case = None
    llama_run_case = None
    parity = {"text": None, "logits": None, "generated": {}, "llama_run": None}
    kernel_probe = {}
    root_info = {}

    try:
        help_texts["run"] = probe_cli_stream_weights(
            rustllm, "rustllm run", "run", ("--stream-weights", "--token-trace"),
        )
        help_texts["logits"] = probe_cli_stream_weights(rustllm, "rustllm logits", "logits")
        help_texts["bench"] = probe_cli_stream_weights(
            rustllm_bench, "rustllm-bench", None, ("--stream-weights", "--json"),
        )
        logit_token_ids = None
        expected_prompt_ids = profile["expected_prompt_ids"]
        prompt_token_ids = tokenize_prompt_ids(rustllm, model, prompt_file)
        manifest["prompts"]["prompt_token_ids"] = prompt_token_ids
        if expected_prompt_ids is not None:
            manifest["prompts"]["expected_prompt_token_ids"] = list(expected_prompt_ids)
            if prompt_token_ids != list(expected_prompt_ids):
                save_json(out / "manifest.json", manifest)
                raise MemoryBenchError(
                    f"OLMoE prompt token IDs mismatch: CLI tokenize returned "
                    f"{prompt_token_ids}, expected {list(expected_prompt_ids)}"
                )
            if parity_prompt == prompt_file:
                logit_token_ids = prompt_token_ids
            else:
                logit_token_ids = tokenize_prompt_ids(rustllm, model, parity_prompt)
            manifest["prompts"]["logit_token_ids"] = logit_token_ids
        if llama_run is not None:
            manifest["prompts"]["llama_run_token_ids"] = prompt_token_ids
        plan_logs = capture_plan_logs(
            rustllm, model, out,
            budget_max_ram_mb=budget_max_ram_mb,
            include_budget_run=include_budget_run,
            moe_cache_mb=moe_cache_mb,
        )
        manifest["plan_logs"] = plan_logs
        root_info = manager.prepare_root()
        manifest["kernel"] = root_info
        save_json(out / "manifest.json", manifest)
        kernel_probe = verify_kernel_enforcement(manager, model.parent)
        save_json(out / "kernel-probe.json", kernel_probe)

        def execute(name: str, cmd: list[str], *, required: bool = True, cold_targets=(model,)) -> dict:
            print(f"==> {name}: {' '.join(cmd)}", file=sys.stderr, flush=True)
            result = run_in_cgroup(
                manager, name, cmd, timeout=args.timeout, cold_files=tuple(cold_targets),
                backing_devices=model_backing_devices,
            )
            result["required"] = required
            result["ok"] = (
                result["exit_status"] == 0 and not result["timed_out"]
                and not result["oom_killed"] and result["swap_current_bytes"] == 0
                and result["launch_error"] is None
                and not result["procs_remaining"]
            )
            print(
                f"<== {name}: rc={result['exit_status']} peak={result['peak_memory_mib']} MiB "
                f"(<=cap={result['peak_at_or_below_limit']}, over={result['peak_over_configured_max_bytes']} B) "
                f"oom_killed={result['oom_killed']} swap={result['swap_current_bytes']} B "
                f"read={result['storage_read_mib']} MiB ({result['storage_read_gib']} GiB) "
                f"[{result['storage_read_device']} "
                f"{result['storage_read_source']}] wall={result['duration_s']} s",
                file=sys.stderr, flush=True,
            )
            return result

        def store(case: dict) -> dict:
            cases.append(case)
            save_json(out / f"{case['name']}.json", case)
            if case.get("required"):
                if case.get("oom_killed"):
                    errors.append(f"{case['name']}: required run OOM-killed")
                if case.get("oom"):
                    errors.append(f"{case['name']}: required run recorded OOM event")
                if case.get("swap_current_bytes", 0) != 0:
                    errors.append(
                        f"{case['name']}: required run used nonzero swap "
                        f"({case.get('swap_current_bytes')} bytes)"
                    )
                if not case.get("ok"):
                    errors.append(
                        f"{case['name']}: rc={case['exit_status']} timed_out={case['timed_out']} "
                        f"oom_killed={case['oom_killed']} swap={case.get('swap_current_bytes')} "
                        f"launch_error={case['launch_error']}"
                    )
            if case.get("storage_read_is_fallback"):
                warnings.append(
                    f"{case['name']}: storage read_bytes uses labeled fallback "
                    f"{case['storage_read_source']}"
                )
            return case

        baseline_trace_path = out / "baseline-run-no-repack.trace.json"
        stream_trace_path = out / "stream-weights-run.trace.json"
        budget_trace_path = out / f"stream-weights-max-ram-{budget_max_ram_mb}-run.trace.json"
        baseline = store(execute(
            "baseline-run-no-repack",
            build_run_cmd(
                rustllm, model, prompt_file, args.decode_tokens,
                args.threads, args.ctx_size, stream=False,
                moe_cache_mb=moe_cache_mb, token_trace=baseline_trace_path,
            ),
        ))
        stream_run = store(execute(
            "stream-weights-run",
            build_run_cmd(
                rustllm, model, prompt_file, args.decode_tokens,
                args.threads, args.ctx_size, stream=True,
                moe_cache_mb=moe_cache_mb, token_trace=stream_trace_path,
            ),
        ))
        budget_run = None
        if include_budget_run:
            budget_run = store(execute(
                f"stream-weights-max-ram-{budget_max_ram_mb}-run",
                build_run_cmd(
                    rustllm, model, prompt_file, args.decode_tokens,
                    args.threads, args.ctx_size, stream=True,
                    max_ram_mb=budget_max_ram_mb,
                    moe_cache_mb=moe_cache_mb, token_trace=budget_trace_path,
                ),
            ))
        bench_case = store(execute(
            "stream-weights-bench",
            build_bench_cmd(
                rustllm_bench, model, prompt_file, prompt_text, args.decode_tokens,
                args.threads, args.ctx_size, help_texts["bench"],
            ),
        ))
        bench_case["parsed"] = None
        if bench_case.get("ok"):
            try:
                bench_json = parse_bench_json_required(bench_case.get("stdout", ""))
                validate_bench_json(
                    bench_json, expected_prompt_tokens=expected_prompt_tokens,
                    decode_tokens=args.decode_tokens, threads=args.threads,
                    ctx_size=args.ctx_size,
                    require_zero_moe_cache=require_zero_moe_cache,
                )
                bench_case["parsed"] = bench_json
                bench_case["bench_stats"] = {
                    key: bench_json.get(key)
                    for key in (
                        "prompt_tokens", "generated_tokens", "decode_tokens_measured",
                        "decode_tokens_requested", "ttft_ms", "prefill_ms", "prefill_tok_s",
                        "decode_tok_s", "peak_rss_mb", "stream_weights", "repack",
                        "moe_cache_capacity", "moe_cache_bytes",
                    )
                }
            except MemoryBenchError as exc:
                bench_case["ok"] = False
                bench_case["validation_error"] = str(exc)
                errors.append(f"{bench_case['name']}: {exc}")
        save_json(out / f"{bench_case['name']}.json", bench_case)

        baseline_logits_path = out / "baseline-logits.bin"
        stream_logits_path = out / "stream-logits.bin"
        baseline_logits = store(execute(
            "baseline-logits-no-repack",
            build_logits_cmd(
                rustllm, model, parity_prompt, args.threads, args.ctx_size,
                baseline_logits_path, stream=False, token_ids=logit_token_ids,
                moe_cache_mb=moe_cache_mb,
            ),
        ))
        stream_logits = store(execute(
            "stream-weights-logits",
            build_logits_cmd(
                rustllm, model, parity_prompt, args.threads, args.ctx_size,
                stream_logits_path, stream=True, token_ids=logit_token_ids,
                moe_cache_mb=moe_cache_mb,
            ),
        ))

        run_cases = [baseline, stream_run] + ([budget_run] if budget_run is not None else [])
        run_trace_paths = {
            baseline["name"]: baseline_trace_path,
            stream_run["name"]: stream_trace_path,
        }
        if budget_run is not None:
            run_trace_paths[budget_run["name"]] = budget_trace_path
        for case in run_cases:
            case["run_stats"] = None
            case["token_trace"] = None
            if case.get("ok"):
                try:
                    parsed_trace = load_rustllm_token_trace(run_trace_paths[case["name"]])
                    trace = validate_rustllm_token_trace(
                        parsed_trace,
                        expected_prompt_token_ids=prompt_token_ids,
                        expected_decode_tokens=args.decode_tokens,
                    )
                    case["token_trace"] = trace
                    stats = parse_rustllm_run_stats(case.get("stderr", ""))
                    case["run_stats"] = stats
                    validate_run_stats(
                        stats, expected_prompt_tokens=expected_prompt_tokens,
                        decode_tokens=args.decode_tokens, threads=args.threads,
                        require_zero_moe_cache=require_zero_moe_cache,
                        token_trace=trace,
                    )
                except MemoryBenchError as exc:
                    case["ok"] = False
                    case["validation_error"] = str(exc)
                    errors.append(f"{case['name']}: {exc}")
            save_json(out / f"{case['name']}.json", case)

        base_stats = baseline.get("run_stats") or {}
        stream_stats = stream_run.get("run_stats") or {}
        budget_stats = (budget_run.get("run_stats") or {}) if budget_run is not None else {}
        generated_counts = [
            base_stats.get("generated"),
            stream_stats.get("generated"),
        ] + ([budget_stats.get("generated")] if budget_run is not None else [])
        parity["generated"] = {
            "baseline": generated_counts[0],
            "stream": generated_counts[1],
            "budget": budget_stats.get("generated"),
            "requested": args.decode_tokens,
            "match": (
                all(count is not None for count in generated_counts)
                and len(set(generated_counts)) == 1
                and generated_counts[0] == args.decode_tokens
            ),
        }
        parity["text"] = compare_run_text_parity(
            baseline, stream_run, args.decode_tokens,
        )
        if budget_run is not None:
            parity["text_budget"] = compare_run_text_parity(
                baseline, budget_run, args.decode_tokens,
            )
        trace_bs = compare_trace_fields(
            baseline.get("token_trace"), stream_run.get("token_trace"),
        )
        trace_bb = (
            compare_trace_fields(baseline.get("token_trace"), budget_run.get("token_trace"))
            if budget_run is not None else None
        )
        parity["token_trace"] = {
            "baseline_vs_stream": trace_bs,
            "baseline_vs_budget": trace_bb,
        }
        if baseline_logits.get("ok") and stream_logits.get("ok"):
            if baseline_logits_path.is_file() and stream_logits_path.is_file():
                try:
                    parity["logits"] = compare_logits(baseline_logits_path, stream_logits_path)
                except MemoryBenchError as exc:
                    errors.append(f"logits parity: {exc}")
            else:
                errors.append("logits parity: output logits file missing")
        for p in (baseline_logits_path, stream_logits_path):
            try:
                p.unlink()
            except FileNotFoundError:
                pass

        if llama_run is not None:
            if prompt_token_ids is None:
                raise MemoryBenchError("llama-run requires prompt token IDs from rustllm tokenize")
            llama_run_case = store(execute(
                "llama-run-cpu",
                build_llama_run_cmd(
                    llama_run, model, prompt_token_ids,
                    args.decode_tokens, args.threads, args.ctx_size,
                ),
                required=False,
            ))
            llama_run_case["process_ok"] = bool(llama_run_case.get("ok"))
            llama_run_case["parsed"] = None
            llama_run_case["llama_stats"] = None
            llama_run_case["text_parity"] = None
            llama_run_case["validation_passed"] = False
            if llama_run_case["process_ok"]:
                try:
                    parsed = parse_llama_run_json(llama_run_case.get("stdout", ""))
                    derived = validate_llama_run_json(
                        parsed,
                        expected_model=model,
                        expected_model_bytes=model.stat().st_size,
                        expected_prompt_token_ids=prompt_token_ids,
                        expected_decode_tokens=args.decode_tokens,
                        expected_threads=args.threads,
                        expected_ctx_size=args.ctx_size,
                    )
                    llama_run_case["parsed"] = parsed
                    llama_run_case["llama_stats"] = derived["llama_stats"]
                    if not run_execution_eligible_for_text_parity(
                        baseline, args.decode_tokens,
                    ):
                        raise MemoryBenchError(
                            "baseline rustllm run output unavailable for llama-run byte parity"
                        )
                    text_parity = compare_llama_run_text(
                        derived["generated_bytes"], baseline.get("stdout", ""),
                    )
                    llama_run_case["text_parity"] = text_parity
                    parity["llama_run"] = text_parity
                    if not text_parity.get("exact_match"):
                        raise MemoryBenchError(
                            "llama-run generated bytes do not match rustllm run stdout: "
                            f"llama={text_parity.get('llama_bytes_len')} B "
                            f"rustllm={text_parity.get('rustllm_bytes_len')} B"
                        )
                    llama_trace = {
                        "prompt_token_ids": parsed["prompt_token_ids"],
                        "generated_token_ids": parsed["generated_token_ids"],
                        "stopped_on_eog": parsed["stopped_on_eog"],
                        "eog_token": parsed["eog_token"],
                        "stop_reason": parsed["stop_reason"],
                    }
                    trace_parity = compare_trace_fields(
                        baseline.get("token_trace"), llama_trace,
                    )
                    llama_run_case["token_trace_parity"] = trace_parity
                    parity["llama_run_trace"] = trace_parity
                    if not trace_parity.get("exact_match"):
                        raise MemoryBenchError(
                            "llama-run token trace mismatch "
                            "(prompt IDs/generated IDs/lengths/EOG): "
                            + json.dumps(trace_parity, sort_keys=True)
                        )
                    llama_run_case["validation_passed"] = True
                    llama_run_case["status"] = "passed"
                except MemoryBenchError as exc:
                    llama_run_case["ok"] = False
                    llama_run_case["validation_error"] = str(exc)
                    llama_run_case["status"] = "invalid"
                    errors.append(f"{llama_run_case['name']}: {exc}")
            else:
                llama_run_case["status"] = (
                    "oom_killed" if llama_run_case.get("oom_killed")
                    else "timed_out" if llama_run_case.get("timed_out")
                    else "failed"
                )
                llama_run_case["failure_reason"] = (
                    f"rc={llama_run_case.get('exit_status')} "
                    f"oom_killed={llama_run_case.get('oom_killed')} "
                    f"timed_out={llama_run_case.get('timed_out')} "
                    f"swap_current_bytes={llama_run_case.get('swap_current_bytes')} "
                    f"launch_error={llama_run_case.get('launch_error')}"
                )
                warnings.append(
                    f"{llama_run_case['name']}: llama.cpp helper {llama_run_case['status']} "
                    f"under cap (peak {llama_run_case.get('peak_memory_mib')} MiB, "
                    f"over {llama_run_case.get('peak_over_configured_max_bytes')} B, "
                    f"swap {llama_run_case.get('swap_current_bytes')} B, "
                    f"wall {llama_run_case.get('duration_s')} s); recorded honestly, not failing overall"
                )
            save_json(out / f"{llama_run_case['name']}.json", llama_run_case)

        if llama_bench is not None:
            llama_case = store(execute(
                "llama-bench-cpu",
                build_llama_bench_cmd(
                    llama_bench, model, expected_prompt_tokens,
                    args.decode_tokens, args.threads,
                ),
                required=False,
            ))
            if llama_case.get("ok"):
                try:
                    llama_case["parsed"] = parse_llama_bench(llama_case.get("stdout", ""))
                except MemoryBenchError as exc:
                    llama_case["parse_error"] = str(exc)
            else:
                llama_case["parsed"] = None
            save_json(out / f"{llama_case['name']}.json", llama_case)

        required_cases = [
            baseline, stream_run, bench_case, baseline_logits, stream_logits,
        ] + ([budget_run] if budget_run is not None else [])
        enforcement_ok = all(
            c.get("swap_current_bytes") == 0
            and c.get("oom") is False
            and c.get("oom_killed") is False
            and isinstance(c.get("duration_s"), (int, float))
            and not isinstance(c.get("duration_s"), bool)
            and math.isfinite(c.get("duration_s", -1))
            and c.get("duration_s") > 0
            and c.get("enforcement", {}).get("memory_max_bytes") == limit_bytes
            and c.get("enforcement", {}).get("memory_high_bytes") == expected_high_bytes
            and c.get("enforcement", {}).get("memory_swap_max_bytes") == 0
            and c.get("enforcement", {}).get("fresh_cgroup") is True
            and len(c.get("cold_eviction", [])) == 1
            and c["cold_eviction"][0].get("resident_pages") == 0
            and c.get("storage_read_bytes", 0) > 0
            for c in required_cases
        )
        all_peaks_within_cap = all(
            c.get("peak_at_or_below_limit") is True for c in required_cases
        )
        if not all_peaks_within_cap:
            overshoots = {
                c["name"]: {
                    "peak_memory_bytes": c.get("peak_memory_bytes"),
                    "configured_memory_max_bytes": c.get("configured_memory_max_bytes"),
                    "peak_over_configured_max_bytes": c.get("peak_over_configured_max_bytes"),
                }
                for c in required_cases if c.get("peak_at_or_below_limit") is not True
            }
            warnings.append(
                "strict memory.peak exceeded configured memory.max for: "
                + json.dumps(overshoots, sort_keys=True)
            )
        token_trace_ok = bool(
            trace_bs.get("exact_match")
            and (budget_run is None or (trace_bb is not None and trace_bb.get("exact_match")))
        )
        stream_parity_ok = bool(
            parity["text"] and parity["text"].get("exact_match")
            and (
                budget_run is None
                or (parity.get("text_budget") and parity["text_budget"].get("exact_match"))
            )
            and parity["logits"] and parity["logits"].get("passed")
            and parity["generated"].get("match")
            and token_trace_ok
        )
        llama_run_parity_ok = bool(
            llama_run_case is None
            or not llama_run_case.get("process_ok")
            or (
                llama_run_case.get("validation_passed") is True
                and parity.get("llama_run") is not None
                and parity["llama_run"].get("exact_match") is True
                and llama_run_case.get("token_trace_parity", {}).get("exact_match") is True
            )
        )
        parity_ok = stream_parity_ok and llama_run_parity_ok
        if not enforcement_ok:
            errors.append("cgroup enforcement/cold-eviction verification failed for at least one run")
        if not stream_parity_ok and not any("parity" in e for e in errors):
            errors.append("stream-weights parity vs --no-repack baseline failed or unavailable")
        passed = (
            all(c.get("ok") for c in required_cases)
            and enforcement_ok
            and all_peaks_within_cap
            and parity_ok
            and not errors
        )
        summary = {
            "schema": 1,
            "profile": profile_name,
            "memory_limit_bytes": limit_bytes,
            "status": "passed" if passed else "failed",
            "exit_code": 0 if passed else 1,
            "manifest": manifest,
            "kernel_probe": kernel_probe,
            "cases": cases,
            "parity": parity,
            "llama_run": llama_run_case or {"skipped": True},
            "llama_bench": llama_case or {"skipped": True},
            "all_required_peaks_at_or_below_limit": all_peaks_within_cap,
            "warnings": warnings,
            "errors": errors,
        }
        save_json(out / "summary.json", summary)
        write_report(out, summary)
        return summary["exit_code"]
    except UnsupportedError as exc:
        failure = {
            "schema": 1,
            "profile": profile_name,
            "memory_limit_bytes": limit_bytes,
            "status": "unsupported",
            "exit_code": 2,
            "manifest": manifest,
            "kernel_probe": kernel_probe,
            "cases": cases,
            "parity": parity,
            "llama_run": llama_run_case or {"skipped": True},
            "llama_bench": llama_case or {"skipped": True},
            "warnings": warnings,
            "errors": errors + [str(exc)],
        }
        try:
            save_json(out / "summary.json", failure)
            write_report(out, failure)
        except OSError:
            pass
        raise
    except MemoryBenchError as exc:
        failure = {
            "schema": 1,
            "profile": profile_name,
            "memory_limit_bytes": limit_bytes,
            "status": "failed",
            "exit_code": 1,
            "manifest": manifest,
            "kernel_probe": kernel_probe,
            "cases": cases,
            "parity": parity,
            "llama_run": llama_run_case or {"skipped": True},
            "llama_bench": llama_case or {"skipped": True},
            "warnings": warnings,
            "errors": errors + [str(exc)],
        }
        try:
            save_json(out / "summary.json", failure)
            write_report(out, failure)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="qwen")
    parser.add_argument("-m", "--model", required=True, type=Path)
    parser.add_argument("--rustllm", default=str(ROOT / "target/release/rustllm"))
    parser.add_argument("--rustllm-bench", type=Path, default=None)
    parser.add_argument("--llama-bench", default=None)
    parser.add_argument("--llama-run", default=None)
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument("--parity-prompt-file", type=Path, default=None)
    parser.add_argument("--prompt-tokens", type=int, default=None)
    parser.add_argument("--decode-tokens", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--ctx-size", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("-o", "--out", required=True, type=Path)
    args = parser.parse_args(argv)
    profile = PROFILES[args.profile]
    if args.prompt_tokens is None:
        if args.profile == "qwen":
            parser.error("the following arguments are required: --prompt-tokens")
        args.prompt_tokens = profile["default_prompt_tokens"]
    if args.decode_tokens is None:
        args.decode_tokens = profile["default_decode_tokens"]
    if args.threads is None:
        args.threads = profile["default_threads"]
    if args.ctx_size is None:
        args.ctx_size = profile["default_ctx_size"]
    if args.parity_prompt_file is None:
        args.parity_prompt_file = args.prompt_file
    for name in ("decode_tokens", "threads", "ctx_size", "timeout"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.prompt_tokens < 1:
        parser.error("--prompt-tokens must be positive")
    try:
        return run_benchmark(args)
    except UnsupportedError as exc:
        print(f"memory-limit: unsupported: {exc}", file=sys.stderr)
        return 2
    except MemoryBenchError as exc:
        print(f"memory-limit: failed: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"memory-limit: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
