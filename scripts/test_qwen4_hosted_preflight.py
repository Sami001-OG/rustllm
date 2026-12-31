#!/usr/bin/env python3
"""Tests for I02 hosted feasibility preflight (no real weights downloaded)."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import qwen4_hosted_preflight as q


def make_manifest(tmp: Path, payloads: dict[str, bytes]) -> Path:
    shards = []
    total = 0
    for i, (name, data) in enumerate(payloads.items(), 1):
        shards.append({
            "index": i,
            "of": len(payloads),
            "filename": name,
            "bytes": len(data),
            "lfs_sha256": hashlib.sha256(data).hexdigest(),
            "url": f"https://example.invalid/{name}",
        })
        total += len(data)
    manifest = {
        "selected_release": {"name": "TEST", "total_bytes": total, "shards": shards},
        "storage": {"recommended_free_bytes_for_artifact_plus_workspace": 40 * q.GIB},
        "official_source": {"source_safetensors_bytes": 999},
    }
    path = tmp / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


class HostedPreflightTests(unittest.TestCase):
    def test_real_manifest_shape_and_local_blocked_or_feasible(self):
        manifest = q.load_manifest(q.DEFAULT_MANIFEST)
        s = manifest["selected_release"]
        self.assertEqual(s["total_bytes"], 32897838496)
        self.assertEqual(len(s["shards"]), 3)
        self.assertEqual(sum(x["bytes"] for x in s["shards"]), s["total_bytes"])
        with tempfile.TemporaryDirectory() as td:
            report = q.preflight(
                q.DEFAULT_MANIFEST,
                target_dir=Path(td) / "qwen4",
                min_free_bytes=40 * q.GIB,
                min_ram_bytes=8 * q.GIB,
            )
            self.assertEqual(report["artifact"]["bytes"], 32897838496)
            self.assertEqual(report["artifact"]["shards"], 3)
            self.assertIn(report["status"], ("feasible", "blocked"))
            # Local Termux environment has far less than 40 GiB free; require
            # the blocker to be explicit if disk is insufficient.
            if report["disk"]["free_bytes"] < 40 * q.GIB:
                self.assertEqual(report["status"], "blocked")
                self.assertTrue(any("disk free" in b for b in report["blockers"]))

    def test_disk_insufficient_and_sufficient_with_mocked_memory(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manifest = make_manifest(tmp, {"a.gguf": b"abc"})
            low_disk = {"target": "x", "probe": "x", "total_bytes": 100, "free_bytes": 10,
                        "required_free_bytes": 50, "sufficient": False, "free_gib": 0.0,
                        "required_free_gib": 0.0}
            enough_mem = {"source": "test", "total_bytes": 16 * q.GIB, "available_bytes": 12 * q.GIB,
                          "min_required_available_bytes": 8 * q.GIB, "sufficient": True,
                          "total_gib": 16.0, "available_gib": 12.0, "min_required_available_gib": 8.0}
            with mock.patch.object(q, "disk_check", return_value=low_disk), \
                    mock.patch.object(q, "memory_check", return_value=enough_mem):
                report = q.preflight(manifest, target_dir=tmp / "out", min_free_bytes=50)
            self.assertEqual(report["status"], "blocked")
            self.assertTrue(any("disk free" in b for b in report["blockers"]))
            high_disk = {**low_disk, "free_bytes": 100, "sufficient": True}
            with mock.patch.object(q, "disk_check", return_value=high_disk), \
                    mock.patch.object(q, "memory_check", return_value=enough_mem):
                report = q.preflight(manifest, target_dir=tmp / "out", min_free_bytes=50)
            self.assertEqual(report["status"], "feasible")
            self.assertEqual(report["blockers"], [])

    def test_remote_probe_failure_blocks_and_success_records(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manifest = make_manifest(tmp, {"a.gguf": b"abc"})
            ok_disk = {"target": "x", "probe": "x", "total_bytes": 100, "free_bytes": 100,
                       "required_free_bytes": 50, "sufficient": True, "free_gib": 0.0,
                       "required_free_gib": 0.0}
            ok_mem = {"source": "test", "total_bytes": 16 * q.GIB, "available_bytes": 12 * q.GIB,
                      "min_required_available_bytes": 8 * q.GIB, "sufficient": True,
                      "total_gib": 16.0, "available_gib": 12.0, "min_required_available_gib": 8.0}
            with mock.patch.object(q, "disk_check", return_value=ok_disk), \
                    mock.patch.object(q, "memory_check", return_value=ok_mem):
                bad = q.preflight(
                    manifest, target_dir=tmp, min_free_bytes=50, check_remote=True,
                    remote_probe=lambda url: {"ok": False, "status": None, "error": "offline"},
                )
                self.assertEqual(bad["status"], "blocked")
                self.assertTrue(any("remote HEAD failed" in b for b in bad["blockers"]))
                good = q.preflight(
                    manifest, target_dir=tmp, min_free_bytes=50, check_remote=True,
                    remote_probe=lambda url: {"ok": True, "status": 200, "content_length": "3",
                                              "accept_ranges": "bytes", "error": None},
                )
                self.assertEqual(good["status"], "feasible")
                self.assertEqual(good["remote_head"][0]["status"], 200)

    def test_existing_shard_and_fetch_verify_direct_final_path(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data = b"hello shard"
            manifest = make_manifest(tmp, {"a.gguf": data})
            shard = q.load_manifest(manifest)["selected_release"]["shards"][0]
            target = tmp / "model"
            target.mkdir()
            self.assertFalse(q.verify_existing_shard(target / "a.gguf", shard)["valid"])
            # Existing wrong-size file is invalid and fetch removes/re-writes it.
            (target / "a.gguf").write_bytes(b"x")
            class FakeResp:
                def __init__(self, payload): self.payload = payload; self.pos = 0
                def read(self, n=-1):
                    if self.pos >= len(self.payload): return b""
                    end = len(self.payload) if n < 0 else self.pos + n
                    out = self.payload[self.pos:end]; self.pos = end; return out
                def __enter__(self): return self
                def __exit__(self, *a): return False
            with mock.patch.object(q.urllib.request, "urlopen", return_value=FakeResp(data)):
                result = q.fetch_shard(shard, target, chunk_size=4)
            self.assertTrue(result["valid"])
            self.assertTrue(result["verified"])
            self.assertEqual((target / "a.gguf").read_bytes(), data)
            self.assertEqual(result["actual_sha256"], shard["lfs_sha256"])
            # Re-fetch of a valid existing shard does not call network again.
            with mock.patch.object(q.urllib.request, "urlopen", side_effect=AssertionError("network used")):
                again = q.fetch_shard(shard, target)
            self.assertFalse(again["downloaded"])
            self.assertTrue(again["valid"])
            # Bad digest removes the partial file and marks invalid.
            bad_shard = {**shard, "lfs_sha256": "0" * 64}
            with mock.patch.object(q.urllib.request, "urlopen", return_value=FakeResp(data)):
                bad = q.fetch_shard(bad_shard, target)
            self.assertFalse(bad["valid"])
            self.assertFalse((target / "a.gguf").exists())

    def test_cli_requires_allow_fetch_and_refuses_blocked_fetch(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manifest = make_manifest(tmp, {"a.gguf": b"abc"})
            out = tmp / "report.json"
            with mock.patch.object(q, "disk_check", return_value={
                "target": "x", "probe": "x", "total_bytes": 100, "free_bytes": 0,
                "required_free_bytes": 50, "sufficient": False, "free_gib": 0.0,
                "required_free_gib": 0.0,
            }), mock.patch.object(q, "memory_check", return_value={
                "source": "test", "total_bytes": 16 * q.GIB, "available_bytes": 12 * q.GIB,
                "min_required_available_bytes": 8 * q.GIB, "sufficient": True,
                "total_gib": 16.0, "available_gib": 12.0, "min_required_available_gib": 8.0,
            }):
                rc = q.main(["--manifest", str(manifest), "--target-dir", str(tmp / "model"),
                             "--out", str(out), "--min-free-gb", "0.0000001"])
                self.assertEqual(rc, 0)  # blocked preflight still writes report
                report = json.loads(out.read_text())
                self.assertEqual(report["status"], "blocked")
                rc = q.main(["--manifest", str(manifest), "--target-dir", str(tmp / "model"),
                             "--out", str(out), "--min-free-gb", "0.0000001", "--fetch"])
                self.assertEqual(rc, 2)  # missing allow-fetch
                rc = q.main(["--manifest", str(manifest), "--target-dir", str(tmp / "model"),
                             "--out", str(out), "--min-free-gb", "0.0000001", "--fetch", "--allow-fetch"])
                self.assertEqual(rc, 3)  # blocked fetch refused


if __name__ == "__main__":
    unittest.main()
