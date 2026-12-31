#!/usr/bin/env python3
"""Bounded, metadata-only safetensors header inspector (D01).

Fetches only the 8-byte header length and JSON tensor table of each shard,
never tensor payload bytes. Remote reads use HTTP Range requests through the
shared exact-206 reader from gguf_inspect and are capped by one aggregate byte
budget (default 32 MiB).

Usage:
  python3 scripts/safetensors_inspect.py manifest \
      --manifest docs/deepseek/manifest.json --out docs/deepseek/inventory.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from collections import Counter
from pathlib import Path

from gguf_inspect import (
    ByteBudget,
    HttpRangeSource,
    InspectError,
    LocalSource,
    ProtocolError,
)

DEFAULT_MAX_HEADER_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_RESPONSE_BYTES = 32 * 1024 * 1024
DEFAULT_TIMEOUT = 60

# safetensors element byte widths observed in / accepted by this inspector.
DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "F4": 1,  # not present in the pinned checkpoint; shape/offset validation still applies if used
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


class SafetensorsError(InspectError):
    """Invalid safetensors header or manifest."""


def _no_duplicate_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise SafetensorsError(f"duplicate JSON key in header: {key!r}")
        out[key] = value
    return out


def _shape_elements(shape, name: str) -> int:
    if not isinstance(shape, list):
        raise SafetensorsError(f"{name}: shape must be a list")
    total = 1
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            raise SafetensorsError(f"{name}: invalid shape dimension {dim!r}")
        total *= dim
    return total


def parse_header_bytes(header_bytes: bytes, payload_size: int) -> dict:
    """Parse and validate one safetensors JSON header against payload size."""
    if payload_size < 0:
        raise SafetensorsError("negative payload size")
    try:
        obj = json.loads(
            header_bytes.decode("utf-8"), object_pairs_hook=_no_duplicate_pairs
        )
    except SafetensorsError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"invalid safetensors header JSON: {exc}") from None
    if not isinstance(obj, dict):
        raise SafetensorsError("safetensors header must be a JSON object")

    metadata = obj.pop("__metadata__", None)
    if metadata is not None and not isinstance(metadata, dict):
        raise SafetensorsError("__metadata__ must be an object when present")

    intervals = []
    dtype_counts = Counter()
    dtype_bytes = Counter()
    total_elements = 0
    for name, info in obj.items():
        if not isinstance(info, dict):
            raise SafetensorsError(f"{name}: tensor entry must be an object")
        dtype = info.get("dtype")
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
            raise SafetensorsError(f"{name}: unsupported enum dtype {dtype!r}")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise SafetensorsError(f"{name}: data_offsets must be [start, end]")
        start, end = offsets
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
        ):
            raise SafetensorsError(f"{name}: non-integer data_offsets")
        if start < 0 or end < start or end > payload_size:
            raise SafetensorsError(
                f"{name}: data_offsets [{start}, {end}] outside payload size {payload_size}"
            )
        elements = _shape_elements(shape, name)
        expected = elements * DTYPE_BYTES[dtype]
        if end - start != expected:
            raise SafetensorsError(
                f"{name}: dtype {dtype} shape {shape} expects {expected} bytes, "
                f"offsets give {end - start}"
            )
        intervals.append((start, end, name))
        size = end - start
        dtype_counts[dtype] += 1
        dtype_bytes[dtype] += size
        total_elements += elements

    intervals.sort()
    cursor = 0
    for start, end, name in intervals:
        if start != cursor:
            kind = "overlap" if start < cursor else "gap"
            raise SafetensorsError(
                f"{kind} at byte {min(start, cursor)}: tensor {name} starts at {start}, expected {cursor}"
            )
        cursor = end
    if cursor != payload_size:
        raise SafetensorsError(
            f"payload coverage mismatch: tensors cover {cursor} bytes, file has {payload_size}"
        )

    return {
        "tensor_count": len(obj),
        "payload_bytes": payload_size,
        "declared_payload_bytes": cursor,
        "total_elements": total_elements,
        "element_bytes_sum": sum(dtype_bytes.values()),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "dtype_bytes": dict(sorted(dtype_bytes.items())),
        "metadata_keys": sorted(metadata.keys()) if metadata else [],
        "tensors": obj,
    }


def _classify_group(name: str) -> str:
    parts = name.split(".")
    if parts[0] == "layers" and len(parts) >= 3:
        if parts[2] in ("ffn", "engram") and len(parts) >= 4:
            if parts[2] == "ffn" and parts[3] in ("experts", "shared_experts", "gate"):
                return f"layers.ffn.{parts[3]}"
            if parts[2] == "engram":
                return "layers.engram"
        return f"layers.{parts[2]}"
    return parts[0]


def inspect_header_from_source(source, *, max_header_bytes: int) -> dict:
    if source.size < 8:
        raise SafetensorsError(f"file too small for header length: {source.size} bytes")
    raw_len = source.read_at(0, 8)
    if len(raw_len) != 8:
        raise SafetensorsError("short read of header length")
    (header_len,) = struct.unpack("<Q", raw_len)
    if header_len == 0:
        raise SafetensorsError("zero-length header")
    if header_len > max_header_bytes:
        raise SafetensorsError(
            f"header length {header_len} exceeds cap {max_header_bytes}"
        )
    if 8 + header_len > source.size:
        raise SafetensorsError(
            f"header length {header_len} extends past file size {source.size}"
        )
    header_bytes = source.read_at(8, header_len)
    if len(header_bytes) != header_len:
        raise SafetensorsError("short read of header JSON")
    payload_size = source.size - 8 - header_len
    parsed = parse_header_bytes(header_bytes, payload_size)
    tensors = parsed.pop("tensors")
    groups = Counter()
    group_bytes = Counter()
    largest = []
    for name, info in tensors.items():
        start, end = info["data_offsets"]
        size = end - start
        group = _classify_group(name)
        groups[group] += 1
        group_bytes[group] += size
        largest.append((size, name, info["dtype"], info["shape"]))
    largest.sort(reverse=True)
    parsed["header_json_bytes"] = header_len
    parsed["header_file_bytes"] = 8 + header_len
    parsed["group_counts"] = dict(sorted(groups.items()))
    parsed["group_bytes"] = dict(sorted(group_bytes.items()))
    parsed["largest_tensors"] = [
        {"name": name, "dtype": dtype, "shape": shape, "bytes": size}
        for size, name, dtype, shape in largest[:10]
    ]
    return parsed


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    shards = data.get("shards")
    if not isinstance(shards, list) or not shards:
        raise SafetensorsError("manifest missing non-empty shards list")
    for shard in shards:
        for key in ("path", "bytes", "url"):
            if key not in shard:
                raise SafetensorsError(f"manifest shard missing {key}")
        if not isinstance(shard["bytes"], int) or shard["bytes"] < 16:
            raise SafetensorsError(f"invalid bytes for {shard.get('path')}")
    return data


def inspect_manifest(
    manifest_path: Path,
    *,
    out_path: Path | None = None,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    source_factory=None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    shards = manifest["shards"]
    declared_total = manifest.get("official_source", {}).get("safetensors_bytes")
    if declared_total is not None and sum(s["bytes"] for s in shards) != declared_total:
        raise SafetensorsError(
            "manifest shard bytes do not sum to official_source.safetensors_bytes"
        )
    budget = ByteBudget(max_response_bytes)
    if source_factory is None:
        def source_factory(shard, budget, expected_size):
            return HttpRangeSource(
                shard["url"],
                budget,
                expected_size=expected_size,
                timeout=timeout,
            )

    totals = {
        "shard_count": len(shards),
        "file_bytes": 0,
        "header_file_bytes": 0,
        "header_json_bytes": 0,
        "tensor_count": 0,
        "payload_bytes": 0,
        "dtype_counts": Counter(),
        "dtype_bytes": Counter(),
        "group_counts": Counter(),
        "group_bytes": Counter(),
        "largest_tensors": [],
    }
    per_shard = []
    total_requests = 0
    for shard in shards:
        src = source_factory(shard, budget, shard["bytes"])
        try:
            info = inspect_header_from_source(src, max_header_bytes=max_header_bytes)
            shard_requests = getattr(src, "requests", 0)
        finally:
            src.close()
        total_requests += shard_requests
        header_file_bytes = info["header_file_bytes"]
        header_json_bytes = info["header_json_bytes"]
        payload_bytes = info["payload_bytes"]
        if header_file_bytes + payload_bytes != shard["bytes"]:
            raise SafetensorsError(
                f"{shard['path']}: header+payload {header_file_bytes + payload_bytes} "
                f"!= manifest bytes {shard['bytes']}"
            )
        per_shard.append({
            "path": shard["path"],
            "file_bytes": shard["bytes"],
            "requests": shard_requests,
            "header_json_bytes": header_json_bytes,
            "tensor_count": info["tensor_count"],
            "payload_bytes": payload_bytes,
            "dtype_counts": info["dtype_counts"],
            "dtype_bytes": info["dtype_bytes"],
        })
        totals["file_bytes"] += shard["bytes"]
        totals["header_file_bytes"] += header_file_bytes
        totals["header_json_bytes"] += header_json_bytes
        totals["tensor_count"] += info["tensor_count"]
        totals["payload_bytes"] += payload_bytes
        totals["dtype_counts"].update(info["dtype_counts"])
        totals["dtype_bytes"].update(info["dtype_bytes"])
        totals["group_counts"].update(info["group_counts"])
        totals["group_bytes"].update(info["group_bytes"])
        for item in info["largest_tensors"]:
            totals["largest_tensors"].append(item)
    totals["largest_tensors"].sort(key=lambda x: x["bytes"], reverse=True)
    totals["largest_tensors"] = totals["largest_tensors"][:20]

    source = manifest.get("official_source", {})
    checks = {
        "all_shards_parsed": len(per_shard) == len(shards),
        "shard_bytes_match_manifest": totals["file_bytes"] == sum(s["bytes"] for s in shards),
        "header_plus_payload_equals_file_bytes": (
            totals["header_file_bytes"] + totals["payload_bytes"] == totals["file_bytes"]
        ),
        "dtype_bytes_sum_equals_payload": sum(totals["dtype_bytes"].values()) == totals["payload_bytes"],
    }
    if declared_total is not None:
        checks["file_bytes_match_declared_safetensors_bytes"] = (
            totals["file_bytes"] == declared_total
        )
    index_total = source.get("index_metadata_total_size")
    if index_total is not None:
        checks["payload_bytes_match_index_metadata_total_size"] = (
            totals["payload_bytes"] == index_total
        )
    checks["all_checks_passed"] = all(checks.values())
    if not checks["all_checks_passed"]:
        failed = [k for k, v in checks.items() if not v and k != "all_checks_passed"]
        raise SafetensorsError(f"consistency checks failed: {failed}")

    report = {
        "schema_version": 1,
        "task": manifest.get("task", "D01"),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256_file(manifest_path),
        "source": {
            "repo": source.get("repo"),
            "revision": source.get("revision"),
        },
        "summary": {
            "shard_count": totals["shard_count"],
            "file_bytes": totals["file_bytes"],
            "file_gib": round(totals["file_bytes"] / 1024**3, 3),
            "header_file_bytes": totals["header_file_bytes"],
            "header_json_bytes": totals["header_json_bytes"],
            "tensor_count": totals["tensor_count"],
            "payload_bytes": totals["payload_bytes"],
            "payload_gib": round(totals["payload_bytes"] / 1024**3, 3),
            "dtype_counts": dict(sorted(totals["dtype_counts"].items())),
            "dtype_bytes": dict(sorted(totals["dtype_bytes"].items())),
            "group_counts": dict(sorted(totals["group_counts"].items())),
            "group_bytes": dict(sorted(totals["group_bytes"].items())),
            "largest_tensors": totals["largest_tensors"],
        },
        "checks": checks,
        "requests": {
            "range_requests": total_requests,
            "response_bytes_inspected": budget.used,
            "response_budget_limit": budget.limit,
        },
        "shards": per_shard,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def inspect_local_file(path: Path, *, max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES) -> dict:
    budget = ByteBudget(DEFAULT_MAX_RESPONSE_BYTES)
    src = LocalSource(path, budget)
    try:
        return inspect_header_from_source(src, max_header_bytes=max_header_bytes)
    finally:
        src.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    mp = sub.add_parser("manifest", help="inspect remote/local shards listed in a manifest")
    mp.add_argument("--manifest", type=Path, required=True)
    mp.add_argument("--out", type=Path, required=True)
    mp.add_argument("--max-header-bytes", type=int, default=DEFAULT_MAX_HEADER_BYTES)
    mp.add_argument("--max-response-bytes", type=int, default=DEFAULT_MAX_RESPONSE_BYTES)
    lp = sub.add_parser("file", help="inspect one local safetensors header")
    lp.add_argument("path", type=Path)
    args = ap.parse_args(argv)
    try:
        if args.command == "manifest":
            report = inspect_manifest(
                args.manifest,
                out_path=args.out,
                max_header_bytes=args.max_header_bytes,
                max_response_bytes=args.max_response_bytes,
            )
            summary = {
                "out": str(args.out),
                "shards": report["summary"]["shard_count"],
                "tensors": report["summary"]["tensor_count"],
                "file_gib": report["summary"]["file_gib"],
                "payload_gib": report["summary"]["payload_gib"],
                "dtype_counts": report["summary"]["dtype_counts"],
                "response_bytes_inspected": report["requests"]["response_bytes_inspected"],
                "all_checks_passed": report["checks"]["all_checks_passed"],
            }
        else:
            info = inspect_local_file(args.path, max_header_bytes=args.max_header_bytes)
            summary = {
                "tensor_count": info["tensor_count"],
                "payload_bytes": info["payload_bytes"],
                "header_json_bytes": info["header_json_bytes"],
                "dtype_counts": info["dtype_counts"],
            }
        print(json.dumps(summary, indent=2))
    except (OSError, ValueError, InspectError, json.JSONDecodeError) as exc:
        print(f"safetensors inspect error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
