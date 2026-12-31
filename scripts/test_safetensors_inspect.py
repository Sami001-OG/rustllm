#!/usr/bin/env python3
"""Synthetic, offline tests for scripts/safetensors_inspect.py (D01)."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import gguf_inspect as gi
import safetensors_inspect as si


def build_safetensors(tensors: list[tuple[str, dict, bytes]], metadata: dict | None = None) -> bytes:
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    payload = bytearray()
    for name, meta, data in tensors:
        header[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [offset, offset + len(data)],
        }
        payload += data
        offset += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + bytes(payload)


def tensor(dtype: str, shape: list[int], size: int) -> tuple[dict, bytes]:
    return {"dtype": dtype, "shape": shape}, b"\0" * size


class SafetensorsInspectTests(unittest.TestCase):
    def test_parse_valid_mixed_dtypes(self):
        items = [
            ("vision.w", *tensor("BF16", [2, 3], 12)),
            ("layers.0.ffn.experts.0.w1.weight", *tensor("I8", [2, 4], 8)),
            ("layers.0.ffn.experts.0.w1.scale", *tensor("F8_E8M0", [2, 2], 4)),
            ("layers.1.engram.embed.weight", *tensor("F8_E4M3", [4], 4)),
            ("layers.0.hc_attn_base", *tensor("F32", [2], 8)),
            ("scalar", *tensor("U8", [], 1)),
        ]
        raw = build_safetensors(items, metadata={"format": "pt"})
        header_len = struct.unpack("<Q", raw[:8])[0]
        parsed = si.parse_header_bytes(raw[8 : 8 + header_len], len(raw) - 8 - header_len)
        self.assertEqual(parsed["tensor_count"], 6)
        self.assertEqual(parsed["payload_bytes"], 37)
        self.assertEqual(parsed["dtype_counts"]["BF16"], 1)
        self.assertEqual(parsed["dtype_bytes"]["I8"], 8)
        self.assertEqual(parsed["metadata_keys"], ["format"])

    def test_parse_rejects_duplicate_key(self):
        header = b'{"a":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},' \
                 b'"a":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}'
        with self.assertRaises(si.SafetensorsError):
            si.parse_header_bytes(header, 1)

    def test_parse_rejects_shape_dtype_mismatch(self):
        # F32 shape [2] requires 8 bytes, but the tensor declares only 4 bytes
        # while covering the 4-byte payload; this must fail on dtype/shape math.
        bad = build_safetensors([("a", *tensor("F32", [2], 4))])
        n = struct.unpack("<Q", bad[:8])[0]
        hb = bad[8 : 8 + n]
        with self.assertRaises(si.SafetensorsError):
            si.parse_header_bytes(hb, 4)
        # Invalid JSON header is also rejected.
        with self.assertRaises(si.SafetensorsError):
            si.parse_header_bytes(b"{not json", 4)

    def test_parse_rejects_gap_overlap_and_truncation(self):
        raw = build_safetensors([
            ("a", *tensor("I8", [2], 2)),
            ("b", *tensor("I8", [2], 2)),
        ])
        n = struct.unpack("<Q", raw[:8])[0]
        obj = json.loads(raw[8 : 8 + n])
        # Gap between a and b.
        gap = json.loads(json.dumps(obj))
        gap["b"]["data_offsets"] = [3, 5]
        with self.assertRaises(si.SafetensorsError):
            si.parse_header_bytes(json.dumps(gap).encode(), 5)
        # Overlap.
        overlap = json.loads(json.dumps(obj))
        overlap["b"]["data_offsets"] = [1, 3]
        with self.assertRaises(si.SafetensorsError):
            si.parse_header_bytes(json.dumps(overlap).encode(), 3)
        # Out of bounds/truncated payload.
        with self.assertRaises(si.SafetensorsError):
            si.parse_header_bytes(json.dumps(obj).encode(), 3)
        # Unsupported dtype.
        bad_dtype = json.loads(json.dumps(obj))
        bad_dtype["a"]["dtype"] = "FP4_MAGIC"
        with self.assertRaises(si.SafetensorsError):
            si.parse_header_bytes(json.dumps(bad_dtype).encode(), 4)

    def test_local_file_inspect_and_header_cap(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.safetensors"
            raw = build_safetensors([
                ("layers.0.attention.w", *tensor("BF16", [4], 8)),
                ("layers.0.ffn.experts.0.w1.weight", *tensor("I8", [8], 8)),
            ])
            p.write_bytes(raw)
            info = si.inspect_local_file(p)
            self.assertEqual(info["tensor_count"], 2)
            self.assertEqual(info["payload_bytes"], 16)
            self.assertEqual(info["header_file_bytes"] + info["payload_bytes"], len(raw))
            self.assertIn("layers.ffn.experts", info["group_counts"])
            with self.assertRaises(si.SafetensorsError):
                si.inspect_local_file(p, max_header_bytes=16)

    def test_manifest_inspection_local_sources(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            blobs = []
            shards = []
            for i in range(2):
                items = [
                    (f"layers.{i}.ffn.experts.0.w1.weight", *tensor("I8", [4], 4)),
                    (f"layers.{i}.ffn.experts.0.w1.scale", *tensor("F8_E8M0", [4], 4)),
                ]
                raw = build_safetensors(items)
                path = tmp / f"model-{i:05d}.safetensors"
                path.write_bytes(raw)
                blobs.append((path, raw))
                shards.append({
                    "path": path.name,
                    "bytes": len(raw),
                    "url": f"https://example.invalid/{path.name}",
                })
            payload_total = sum(len(raw) - 8 - struct.unpack("<Q", raw[:8])[0] for _, raw in blobs)
            manifest = {
                "task": "D01",
                "official_source": {
                    "repo": "test/model",
                    "revision": "abc",
                    "safetensors_bytes": sum(len(raw) for _, raw in blobs),
                    "index_metadata_total_size": payload_total,
                },
                "shards": shards,
            }
            mpath = tmp / "manifest.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            out = tmp / "inventory.json"
            by_name = {path.name: path for path, _ in blobs}

            def factory(shard, budget, expected_size):
                return gi.LocalSource(by_name[shard["path"]], budget, expected_size=expected_size)

            report = si.inspect_manifest(mpath, out_path=out, source_factory=factory)
            self.assertEqual(report["summary"]["shard_count"], 2)
            self.assertEqual(report["summary"]["tensor_count"], 4)
            self.assertEqual(report["summary"]["dtype_counts"], {"F8_E8M0": 2, "I8": 2})
            self.assertEqual(report["summary"]["payload_bytes"], payload_total)
            self.assertTrue(report["checks"]["all_checks_passed"])
            self.assertTrue(out.is_file())
            saved = json.loads(out.read_text())
            self.assertEqual(saved["checks"], report["checks"])

    def test_manifest_rejects_bad_total_and_remote_size(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            raw = build_safetensors([("a", *tensor("I8", [1], 1))])
            p = tmp / "a.safetensors"
            p.write_bytes(raw)
            bad = {
                "official_source": {"safetensors_bytes": len(raw) + 1},
                "shards": [{"path": "a.safetensors", "bytes": len(raw), "url": "x"}],
            }
            mpath = tmp / "manifest.json"
            mpath.write_text(json.dumps(bad))
            with self.assertRaises(si.SafetensorsError):
                si.inspect_manifest(mpath, source_factory=lambda *a: None)
            # Wrong expected size raises from LocalSource before parsing.
            good = {
                "official_source": {"safetensors_bytes": len(raw)},
                "shards": [{"path": "a.safetensors", "bytes": len(raw) + 1, "url": "x"}],
            }
            mpath.write_text(json.dumps(good))
            with self.assertRaises(gi.InspectError):
                si.inspect_manifest(
                    mpath,
                    source_factory=lambda shard, budget, expected_size: gi.LocalSource(
                        p, budget, expected_size=expected_size
                    ),
                )


if __name__ == "__main__":
    unittest.main()
