#!/usr/bin/env python3
"""I02 hosted feasibility preflight for the pinned Qwen4 Q4_K_M artifact.

Checks local/hosted disk and RAM, optional remote HEAD access, and (with
--fetch --allow-fetch) downloads shards directly to their final paths with
size + SHA-256 verification. Never uploads weights or credentials and never
stores a second full copy of the model.

Exit codes:
  0 preflight ran (report status may be "blocked" with blockers listed)
  2 invalid manifest/arguments
  3 --fetch requested while preflight is blocked or verification failed
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "docs/qwen4/manifest.json"
DEFAULT_OUT = ROOT / "reports/qwen4-hosted/preflight.json"
GIB = 1024 ** 3
DEFAULT_MIN_RAM_BYTES = 8 * GIB
DEFAULT_MIN_FREE_BYTES = 40 * GIB


def load_manifest(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    selected = data.get("selected_release")
    if not isinstance(selected, dict):
        raise ValueError("manifest missing selected_release")
    shards = selected.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("manifest selected_release.shards is empty")
    for shard in shards:
        for key in ("filename", "bytes", "lfs_sha256", "url", "index"):
            if key not in shard:
                raise ValueError(f"manifest shard missing {key}")
        if not isinstance(shard["bytes"], int) or shard["bytes"] <= 0:
            raise ValueError(f"invalid shard bytes for {shard['filename']}")
        if len(str(shard["lfs_sha256"])) != 64:
            raise ValueError(f"invalid lfs_sha256 for {shard['filename']}")
    return data


def disk_check(target: Path, required_free_bytes: int) -> dict:
    target = Path(target)
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return {
        "target": str(target),
        "probe": str(probe),
        "total_bytes": usage.total,
        "free_bytes": usage.free,
        "required_free_bytes": required_free_bytes,
        "sufficient": usage.free >= required_free_bytes,
        "free_gib": round(usage.free / GIB, 3),
        "required_free_gib": round(required_free_bytes / GIB, 3),
    }


def memory_check(min_ram_bytes: int) -> dict:
    total = available = None
    source = "unavailable"
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            values = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts:
                    try:
                        values[key.strip()] = int(parts[0]) * 1024
                    except ValueError:
                        pass
            total = values.get("MemTotal")
            available = values.get("MemAvailable")
            source = "/proc/meminfo"
        except OSError:
            pass
    return {
        "source": source,
        "total_bytes": total,
        "available_bytes": available,
        "min_required_available_bytes": min_ram_bytes,
        "sufficient": (available is not None and available >= min_ram_bytes),
        "total_gib": round((total or 0) / GIB, 3),
        "available_gib": round((available or 0) / GIB, 3),
        "min_required_available_gib": round(min_ram_bytes / GIB, 3),
    }


def remote_head(url: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "rustllm-qwen4-preflight"})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = resp.headers
            return {
                "url": url,
                "ok": 200 <= resp.status < 400,
                "status": resp.status,
                "final_url": resp.geturl(),
                "content_length": headers.get("Content-Length"),
                "accept_ranges": headers.get("Accept-Ranges"),
                "etag": headers.get("ETag"),
                "elapsed_s": round(time.monotonic() - started, 3),
                "error": None,
            }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "url": url,
            "ok": False,
            "status": None,
            "final_url": None,
            "content_length": None,
            "accept_ranges": None,
            "etag": None,
            "elapsed_s": round(time.monotonic() - started, 3),
            "error": str(exc),
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_existing_shard(path: Path, shard: dict) -> dict:
    path = Path(path)
    result = {
        "filename": shard["filename"],
        "path": str(path),
        "expected_bytes": shard["bytes"],
        "expected_sha256": shard["lfs_sha256"],
        "exists": path.is_file(),
        "actual_bytes": None,
        "actual_sha256": None,
        "valid": False,
    }
    if not path.is_file():
        return result
    result["actual_bytes"] = path.stat().st_size
    if result["actual_bytes"] != shard["bytes"]:
        return result
    result["actual_sha256"] = sha256_file(path)
    result["valid"] = result["actual_sha256"] == shard["lfs_sha256"]
    return result


def fetch_shard(shard: dict, target_dir: Path, chunk_size: int = 8 * 1024 * 1024) -> dict:
    """Download directly to final path (no full duplicate copy), verify size+SHA."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / shard["filename"]
    existing = verify_existing_shard(path, shard)
    if existing["valid"]:
        existing["downloaded"] = False
        existing["verified"] = True
        return existing
    if path.exists():
        path.unlink()
    h = hashlib.sha256()
    written = 0
    started = time.monotonic()
    try:
        req = urllib.request.Request(shard["url"], headers={"User-Agent": "rustllm-qwen4-preflight"})
        with urllib.request.urlopen(req, timeout=120) as resp, path.open("wb") as dst:
            while True:
                block = resp.read(chunk_size)
                if not block:
                    break
                dst.write(block)
                h.update(block)
                written += len(block)
                if written > shard["bytes"]:
                    raise ValueError(f"{shard['filename']} exceeded expected byte size")
            dst.flush()
            os.fsync(dst.fileno())
    except Exception:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise
    actual_sha = h.hexdigest()
    valid = written == shard["bytes"] and actual_sha == shard["lfs_sha256"]
    if not valid:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    return {
        "filename": shard["filename"],
        "path": str(path),
        "expected_bytes": shard["bytes"],
        "expected_sha256": shard["lfs_sha256"],
        "exists": path.is_file(),
        "actual_bytes": written,
        "actual_sha256": actual_sha,
        "valid": valid,
        "downloaded": True,
        "verified": valid,
        "elapsed_s": round(time.monotonic() - started, 3),
    }


def preflight(
    manifest_path: Path,
    *,
    target_dir: Path,
    out_path: Path | None = None,
    min_free_bytes: int | None = None,
    min_ram_bytes: int = DEFAULT_MIN_RAM_BYTES,
    check_remote: bool = False,
    remote_probe=remote_head,
) -> dict:
    manifest = load_manifest(manifest_path)
    selected = manifest["selected_release"]
    storage = manifest.get("storage") or {}
    shards = selected["shards"]
    artifact_bytes = sum(s["bytes"] for s in shards)
    if artifact_bytes != selected.get("total_bytes"):
        raise ValueError("manifest shard bytes do not sum to selected_release.total_bytes")
    required_free = (
        min_free_bytes
        if min_free_bytes is not None
        else max(int(storage.get("recommended_free_bytes_for_artifact_plus_workspace", DEFAULT_MIN_FREE_BYTES)), artifact_bytes)
    )
    disk = disk_check(target_dir, required_free)
    memory = memory_check(min_ram_bytes)
    blockers = []
    if not disk["sufficient"]:
        blockers.append(
            f"disk free {disk['free_gib']} GiB < required {disk['required_free_gib']} GiB at {disk['probe']}"
        )
    if not memory["sufficient"]:
        blockers.append(
            f"available RAM {memory['available_gib']} GiB < required "
            f"{memory['min_required_available_gib']} GiB"
        )
    remote = []
    if check_remote:
        for shard in shards:
            probe = remote_probe(shard["url"])
            remote.append({"shard": shard["filename"], "expected_bytes": shard["bytes"], **probe})
            if not probe.get("ok"):
                blockers.append(f"remote HEAD failed for {shard['filename']}: {probe.get('error')}")
            elif probe.get("content_length") is not None and str(probe["content_length"]) != str(shard["bytes"]):
                # HEAD may report compressed/redirected size; flag for manual review only.
                remote[-1]["content_length_mismatch"] = True
    existing = [verify_existing_shard(Path(target_dir) / s["filename"], s) for s in shards]
    report = {
        "schema": 1,
        "task": "I02",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest": str(Path(manifest_path).resolve()),
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "platform": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "artifact": {
            "name": selected.get("name"),
            "shards": len(shards),
            "bytes": artifact_bytes,
            "gib": round(artifact_bytes / GIB, 3),
            "source_safetensors_bytes": (manifest.get("official_source") or {}).get("source_safetensors_bytes"),
        },
        "requirements": {
            "free_bytes": required_free,
            "free_gib": round(required_free / GIB, 3),
            "min_available_ram_bytes": min_ram_bytes,
            "min_available_ram_gib": round(min_ram_bytes / GIB, 3),
            "no_duplicate_full_copy": True,
            "free_hosted_only": True,
        },
        "disk": disk,
        "memory": memory,
        "remote_head": remote,
        "existing_shards": existing,
        "blockers": blockers,
        "status": "feasible" if not blockers else "blocked",
        "notes": [
            "Preflight does not download payloads unless --fetch --allow-fetch is supplied.",
            "Fetch writes directly to final shard paths and verifies exact byte size and SHA-256; reports never include weights or credentials.",
            "Pinned Transformers reference on the full BF16 source (source_safetensors_bytes) needs far more RAM/disk than the GGUF artifact; a free host must be verified for both.",
        ],
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--target-dir", type=Path, default=ROOT / "models/qwen4")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--min-free-gb", type=float, default=None)
    ap.add_argument("--min-ram-gb", type=float, default=DEFAULT_MIN_RAM_BYTES / GIB)
    ap.add_argument("--check-remote", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--allow-fetch", action="store_true")
    args = ap.parse_args(argv)
    try:
        report = preflight(
            args.manifest,
            target_dir=args.target_dir,
            out_path=args.out,
            min_free_bytes=(int(args.min_free_gb * GIB) if args.min_free_gb is not None else None),
            min_ram_bytes=int(args.min_ram_gb * GIB),
            check_remote=args.check_remote,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"preflight error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": report["status"],
        "disk": report["disk"],
        "memory": report["memory"],
        "blockers": report["blockers"],
        "out": str(args.out),
    }, indent=2))
    if args.fetch:
        if not args.allow_fetch:
            print("error: --fetch requires --allow-fetch", file=sys.stderr)
            return 2
        if report["status"] != "feasible":
            print("error: fetch refused because preflight is blocked", file=sys.stderr)
            return 3
        manifest = load_manifest(args.manifest)
        results = []
        for shard in manifest["selected_release"]["shards"]:
            try:
                results.append(fetch_shard(shard, args.target_dir))
            except Exception as exc:
                results.append({"filename": shard["filename"], "valid": False, "error": str(exc)})
        report["fetch"] = results
        report["fetch_ok"] = bool(results) and all(r.get("valid") for r in results)
        report["status"] = "fetched_verified" if report["fetch_ok"] else "fetch_failed"
        if args.out:
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "fetch_ok": report["fetch_ok"]}, indent=2))
        return 0 if report["fetch_ok"] else 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
