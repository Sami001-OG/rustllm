#!/usr/bin/env python3
"""Synthetic, offline tests for scripts/gguf_inspect.py (Q02)."""
from __future__ import annotations

import http.server
import json
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import gguf_inspect as gi

ALIGN = 32


def p_str(buf: bytearray, s: str) -> None:
    raw = s.encode("utf-8")
    buf += struct.pack("<Q", len(raw))
    buf += raw


def kv(buf: bytearray, key: str, ty: int, payload: bytes) -> None:
    p_str(buf, key)
    buf += struct.pack("<I", ty)
    buf += payload


def kv_u16(buf, key, v):
    kv(buf, key, 2, struct.pack("<H", v))


def kv_i32(buf, key, v):
    kv(buf, key, 5, struct.pack("<i", v))


def kv_u32(buf, key, v):
    kv(buf, key, 4, struct.pack("<I", v))


def kv_f64(buf, key, v):
    kv(buf, key, 12, struct.pack("<d", v))


def kv_bool(buf, key, v):
    kv(buf, key, 7, struct.pack("<B", 1 if v else 0))


def kv_str(buf, key, v):
    payload = bytearray()
    p_str(payload, v)
    kv(buf, key, 8, bytes(payload))


def kv_array_fixed(buf, key, elem_ty, fmt, values):
    payload = struct.pack("<IQ", elem_ty, len(values))
    payload += b"".join(struct.pack(fmt, v) for v in values)
    kv(buf, key, 9, payload)


def kv_array_str(buf, key, values):
    payload = bytearray(struct.pack("<IQ", 8, len(values)))
    for v in values:
        p_str(payload, v)
    kv(buf, key, 9, bytes(payload))


def align_up(v, a=ALIGN):
    return (v + a - 1) // a * a


def build_gguf(
    metadata: list,
    tensors: list,
    *,
    alignment: int = ALIGN,
    trailing: int = 0,
) -> bytes:
    """Build a tiny valid GGUF v3 file.

    metadata: list of (key, type_id, payload_bytes)
    tensors: list of (name, dims, type_id, data_bytes, explicit_rel_offset|None)
    """
    offsets = []
    cursor = 0
    for item in tensors:
        name, dims, ty, data = item[:4]
        explicit = item[4] if len(item) > 4 else None
        if explicit is not None:
            cursor = explicit
        else:
            cursor = align_up(cursor, alignment)
        offsets.append((cursor, data))
        cursor += len(data)
    infos = bytearray()
    for (name, dims, ty, _data, *rest), (off, _) in zip(tensors, offsets):
        p_str(infos, name)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", ty, off)
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(metadata))
    for key, ty, payload in metadata:
        kv(out, key, ty, payload)
    out += infos
    data_offset = align_up(len(out), alignment)
    out += b"\0" * (data_offset - len(out))
    for off, data in offsets:
        target = data_offset + off
        if len(out) < target:
            out += b"\0" * (target - len(out))
        out += data
    out += b"\0" * trailing
    return bytes(out)


def qwen_like_metadata(split_no, split_count, tensor_count, *, tokenizer=True):
    md = []
    if tokenizer:
        md += [
            ("general.architecture", 8, kv_str_payload("qwen4exp")),
            ("general.file_type", 4, struct.pack("<I", 15)),
            ("qwen4exp.block_count", 4, struct.pack("<I", 2)),
            ("qwen4exp.ple.layer_multipliers", 9, struct.pack("<IQQQQ", 10, 3, 23703573157769, 20109073645365, 8052911324071)),
            ("tokenizer.ggml.model", 8, kv_str_payload("gpt2")),
            ("tokenizer.ggml.pre", 8, kv_str_payload("qwen4")),
            ("tokenizer.ggml.tokens", 9, kv_array_str_payload(["!", "hi", "<|im_end|>"])),
            ("tokenizer.ggml.token_type", 9, struct.pack("<IQ3i", 5, 3, 1, 1, 3)),
            ("tokenizer.ggml.merges", 9, kv_array_str_payload(["a b"])),
            ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
            ("tokenizer.ggml.padding_token_id", 4, struct.pack("<I", 0)),
            ("tokenizer.ggml.add_bos_token", 7, struct.pack("<B", 0)),
            ("tokenizer.chat_template", 8, kv_str_payload("x" * 250)),
            ("my.float64", 12, struct.pack("<d", 1.25)),
            ("my.bool", 7, struct.pack("<B", 1)),
        ]
    md += [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        ("split.no", 2, struct.pack("<H", split_no)),
        ("split.count", 2, struct.pack("<H", split_count)),
        ("split.tensors.count", 5, struct.pack("<i", tensor_count)),
    ]
    return md


def kv_str_payload(s):
    b = bytearray()
    p_str(b, s)
    return bytes(b)


def kv_array_str_payload(vals):
    b = bytearray(struct.pack("<IQ", 8, len(vals)))
    for v in vals:
        p_str(b, v)
    return bytes(b)


def make_split_fixture(tmp: Path):
    """Two shards: metadata-only shard 0 and five-tensor shard 1."""
    shard0 = build_gguf(
        qwen_like_metadata(0, 2, 5),
        [],
    )
    tensors = [
        ("token_embd.weight", [4, 2], 0, b"\0" * 32),                 # F32 8*4
        ("per_layer_token_embd.weight", [32, 3], 20, b"\0" * 54),      # IQ4_NL 3 rows*18
        ("blk.0.ffn_gate_exps.weight", [256, 2, 2], 12, b"\0" * 576), # Q4_K 4 rows*144
        ("blk.0.attn_q.weight", [64, 2], 8, b"\0" * 136),              # Q8_0 2 rows*68
        ("blk.0.hc_ffn_up.weight", [4, 8], 30, b"\0" * 64),            # BF16 8*8
    ]
    shard1 = build_gguf(
        qwen_like_metadata(1, 2, 5, tokenizer=False),
        tensors,
        trailing=32,
    )
    p0 = tmp / "qwen4-synthetic-00001-of-00002.gguf"
    p1 = tmp / "qwen4-synthetic-00002-of-00002.gguf"
    p0.write_bytes(shard0)
    p1.write_bytes(shard1)
    return p0, p1


class RangeHandler(http.server.BaseHTTPRequestHandler):
    """Tiny local HTTP server that serves one directory with exact Range support."""

    directory = None
    requests_log = None
    ignore_range = False

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/200":
            body = b"X" * 4096
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            # The inspector must abort before reading this body. Writing it is
            # harmless; the client-side no-read test covers the strict case.
            self.wfile.write(body)
            return
        name = self.path.rsplit("/", 1)[-1]
        path = Path(self.directory) / name
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        rng = self.headers.get("Range")
        if not rng or not rng.startswith("bytes=") or "-" not in rng:
            self.send_error(400)
            return
        start_s, end_s = rng[6:].split("-", 1)
        start, end = int(start_s), int(end_s)
        if self.requests_log is not None:
            self.requests_log.append((name, start, end))
        if start < 0 or end < start or end >= len(data):
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(data)}")
            self.end_headers()
            return
        chunk = data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(chunk)


def start_server(directory: Path):
    handler = type("BoundRangeHandler", (RangeHandler,), {})
    handler.directory = str(directory)
    handler.requests_log = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, handler.requests_log


class FakeResponse:
    def __init__(self, status, headers, read_calls=None, body=b""):
        self.status = status
        self.headers = headers
        self._body = body
        self.read_calls = read_calls if read_calls is not None else []

    def read(self, n=-1):
        self.read_calls.append(n)
        raise AssertionError("inspector must not read a rejected HTTP body")

    def close(self):
        pass

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeOpener:
    def __init__(self, response):
        self.response = response

    def open(self, req, timeout=None):
        return self.response


class InspectTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_local_split_fixture(self):
        p0, p1 = make_split_fixture(self.tmp)
        inv = gi.inspect_files([p0, p1], chunk_bytes=64)
        s = inv["summary"]
        self.assertTrue(s["all_checks_passed"], s["problems"])
        self.assertEqual(s["general_architecture"], "qwen4exp")
        self.assertEqual(s["shard_count"], 2)
        self.assertEqual(s["tensor_count"], 5)
        self.assertEqual(s["declared_split_tensors_count"], 5)
        self.assertEqual(s["split"]["nos"], [0, 1])
        self.assertEqual(s["split"]["counts"], [2, 2])
        self.assertEqual(s["split"]["tensors_counts"], [5, 5])
        self.assertEqual(s["total_shard_bytes"], p0.stat().st_size + p1.stat().st_size)
        self.assertEqual(s["trailing_bytes"], 32)
        self.assertEqual(
            {k: v["count"] for k, v in s["tensor_type_counts"].items()},
            {"F32": 1, "IQ4_NL": 1, "Q4_K": 1, "Q8_0": 1, "BF16": 1},
        )
        by_name = {t["name"]: t for t in inv["tensors"]}
        self.assertEqual(by_name["token_embd.weight"]["shard"], 1)
        self.assertEqual(by_name["token_embd.weight"]["byte_len"], 32)
        self.assertEqual(by_name["per_layer_token_embd.weight"]["byte_len"], 54)
        self.assertEqual(by_name["per_layer_token_embd.weight"]["type"], "IQ4_NL")
        self.assertEqual(by_name["blk.0.ffn_gate_exps.weight"]["byte_len"], 576)
        self.assertEqual(by_name["blk.0.hc_ffn_up.weight"]["layer"], 0)
        # Shard 0 has zero tensors and therefore zero data extent.
        self.assertEqual(inv["shards"][0]["tensor_count"], 0)
        self.assertEqual(inv["shards"][0]["data_extent_end"], inv["shards"][0]["data_offset"])
        tok = inv["tokenizer"]
        self.assertEqual(tok["model"], "gpt2")
        self.assertEqual(tok["pre"], "qwen4")
        self.assertEqual(tok["token_count"], 3)
        self.assertEqual(tok["token_type_count"], 3)
        self.assertEqual(tok["merge_count"], 1)
        self.assertEqual(tok["eos_token_id"], 2)
        self.assertEqual(tok["padding_token_id"], 0)
        self.assertTrue(tok["chat_template_present"])
        self.assertEqual(tok["chat_template"]["char_length"], 250)
        self.assertNotIn("value", tok["chat_template"])
        # Types and selected values must be present in the metadata inventory.
        fields = {m["key"]: m for m in inv["metadata_fields"]}
        self.assertEqual(fields["qwen4exp.ple.layer_multipliers"]["types_seen"], ["array"])
        self.assertEqual(fields["my.float64"]["types_seen"], ["float64"])
        self.assertIsNone(fields["split.no"]["consistent_across_shards"])
        self.assertTrue(fields["split.count"]["consistent_across_shards"])
        self.assertEqual(len(inv["families"]), 5)
        fams = {f["gguf_family"]: f for f in inv["families"]}
        self.assertEqual(fams["per_layer_token_embd.weight"]["shards"], [1])
        self.assertIn("model.language_model.embed_tokens.weight", fams["token_embd.weight"]["hf_family"])
        self.assertTrue(fams["token_embd.weight"]["consumer"])
        self.assertTrue(fams["token_embd.weight"]["support"])
        self.assertTrue(fams["token_embd.weight"]["task"])

    def test_http_manifest_matches_local_and_uses_ranges(self):
        p0, p1 = make_split_fixture(self.tmp)
        server, log = start_server(self.tmp)
        try:
            port = server.server_address[1]
            manifest = {
                "gguf_repository": {"revision": "0" * 40},
                "selected_release": {
                    "split_count": 2,
                    "tensor_count": 5,
                    "total_bytes": p0.stat().st_size + p1.stat().st_size,
                    "tensor_types_from_conversion_log": {
                        "f32": 1, "iq4_nl": 1, "q4_K": 1, "q8_0": 1, "bf16": 1
                    },
                    "shards": [
                        {
                            "index": 1,
                            "filename": p0.name,
                            "url": f"http://127.0.0.1:{port}/{p0.name}",
                            "bytes": p0.stat().st_size,
                            "revision": "0" * 40,
                            "lfs_sha256": "a" * 64,
                            "required_for_text": True,
                        },
                        {
                            "index": 2,
                            "filename": p1.name,
                            "url": f"http://127.0.0.1:{port}/{p1.name}",
                            "bytes": p1.stat().st_size,
                            "revision": "0" * 40,
                            "lfs_sha256": "b" * 64,
                            "required_for_text": True,
                        },
                    ],
                },
            }
            mp = self.tmp / "manifest.json"
            mp.write_text(json.dumps(manifest))
            local = gi.inspect_files([p0, p1], chunk_bytes=64)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            inv = gi.inspect_manifest(mp, chunk_bytes=64, max_bytes=2 * 1024 * 1024, opener=opener)
            s = inv["summary"]
            self.assertTrue(s["all_checks_passed"], s["problems"])
            self.assertTrue(s["tensor_types_match_conversion_log"])
            self.assertEqual(s["tensor_count"], local["summary"]["tensor_count"])
            self.assertEqual(s["total_shard_bytes"], local["summary"]["total_shard_bytes"])
            self.assertEqual(
                [(t["name"], t["shard"], t["rel_offset"], t["byte_len"]) for t in inv["tensors"]],
                [(t["name"], t["shard"], t["rel_offset"], t["byte_len"]) for t in local["tensors"]],
            )
            self.assertGreater(s["total_range_requests"], 0)
            self.assertGreater(len(log), 0)
            # Every server request must be an exact partial range request; the
            # client validates the 206/Content-Range pair on every response.
            for name, start, end in log:
                self.assertIn(name, (p0.name, p1.name))
                self.assertGreaterEqual(start, 0)
                self.assertGreaterEqual(end, start)
                self.assertLessEqual(end - start + 1, 1024)
            # The probe + chunked reads must stay well below the file sizes.
            self.assertLess(s["total_response_bytes"], p0.stat().st_size + p1.stat().st_size)
        finally:
            server.shutdown()
            server.server_close()

    def test_http_rejects_200_without_reading_body(self):
        calls = []
        resp = FakeResponse(200, {"Content-Length": "4096"}, read_calls=calls)
        with self.assertRaises(gi.ProtocolError) as ctx:
            gi.HttpRangeSource(
                "http://example.invalid/model.gguf",
                gi.ByteBudget(1024),
                opener=FakeOpener(resp),
            )
        self.assertIn("HTTP 200", str(ctx.exception))
        self.assertEqual(calls, [], "a 200 response body must not be read")

    def test_http_rejects_wrong_content_range_without_reading_body(self):
        calls = []
        resp = FakeResponse(
            206,
            {"Content-Range": "bytes 1-1/10", "Content-Length": "1"},
            read_calls=calls,
        )
        with self.assertRaises(gi.ProtocolError):
            gi.HttpRangeSource(
                "http://example.invalid/model.gguf",
                gi.ByteBudget(1024),
                opener=FakeOpener(resp),
            )
        self.assertEqual(calls, [], "a mismatched Content-Range body must not be read")

    def test_http_probe_and_byte_budget(self):
        p0, _ = make_split_fixture(self.tmp)
        server, log = start_server(self.tmp)
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/{p0.name}"
            budget = gi.ByteBudget(4)
            src = gi.HttpRangeSource(url, budget, expected_size=p0.stat().st_size)
            self.assertEqual(budget.used, 1)  # bytes=0-0 probe
            self.assertEqual(len(log), 1)
            self.assertEqual(src.read_at(0, 3), p0.read_bytes()[:3])
            self.assertEqual(budget.used, 4)
            before = len(log)
            with self.assertRaises(gi.BudgetExceeded):
                src.read_at(1, 1)
            self.assertEqual(len(log), before, "budget failure must happen before a request")
        finally:
            server.shutdown()
            server.server_close()

    def test_local_header_cap(self):
        p0, p1 = make_split_fixture(self.tmp)
        with self.assertRaises(gi.BudgetExceeded):
            gi.inspect_files([p0, p1], chunk_bytes=16, max_bytes=100)

    def test_bad_magic_and_truncated(self):
        bad = self.tmp / "bad.gguf"
        bad.write_bytes(b"NOPE" + b"\0" * 64)
        with self.assertRaises(gi.GGUFError):
            gi.inspect_files([bad])
        p0, _ = make_split_fixture(self.tmp)
        trunc = self.tmp / "trunc.gguf"
        trunc.write_bytes(p0.read_bytes()[:40])
        with self.assertRaises(gi.GGUFError):
            gi.inspect_files([trunc])

    def test_overlap_rejected(self):
        md = qwen_like_metadata(0, 1, 2)
        # Both 1-D F32 tensors start at offset 0 and overlap.
        tensors = [
            ("token_embd.weight", [4], 0, b"\0" * 16, 0),
            ("output.weight", [4], 0, b"\0" * 16, 0),
        ]
        bad = build_gguf(md, tensors)
        p = self.tmp / "overlap.gguf"
        p.write_bytes(bad)
        with self.assertRaises(gi.GGUFError):
            gi.inspect_files([p])

    def test_unknown_quant_type_is_a_ticket_not_a_crash(self):
        md = qwen_like_metadata(0, 1, 1)
        p = self.tmp / "unknown-type.gguf"
        # No known-size tensor; append no payload. Offset 0 with unknown type.
        p.write_bytes(build_gguf(md, [("blk.0.attn_q.weight", [4, 2], 99, b"")]))
        inv = gi.inspect_files([p])
        self.assertFalse(inv["summary"]["all_checks_passed"])
        self.assertIn("UNKNOWN_99", inv["summary"]["tensor_type_counts"])
        self.assertTrue(
            any(t["id"] == "Q02-UNKNOWN-QUANT" for t in inv["prerequisite_tickets"]),
            inv["prerequisite_tickets"],
        )

    def test_expected_type_mismatch_reports_problem(self):
        p0, p1 = make_split_fixture(self.tmp)
        with self.assertRaises(gi.BudgetExceeded):
            gi.inspect_files([p0, p1], chunk_bytes=16, max_bytes=100)
        # Build directly to exercise expected counts through merge_inventory.
        budget = gi.ByteBudget(1024 * 1024)
        results = []
        for i, p in enumerate((p0, p1)):
            src = gi.LocalSource(p, budget)
            try:
                results.append(gi.parse_gguf(src, p.name, i, chunk_bytes=64))
            finally:
                src.close()
        inv = gi.merge_inventory(
            results,
            expected_shard_count=2,
            expected_tensor_count=5,
            expected_total_bytes=p0.stat().st_size + p1.stat().st_size,
            expected_type_counts={"f32": 999},
        )
        self.assertFalse(inv["summary"]["all_checks_passed"])
        self.assertFalse(inv["summary"]["tensor_types_match_conversion_log"])

    def test_independent_llama_gguf_tool(self):
        tool = shutil.which("llama-gguf")
        if tool is None:
            self.skipTest("llama-gguf not installed on this host")
        p0, p1 = make_split_fixture(self.tmp)
        inv = gi.inspect_files([p0, p1], chunk_bytes=64)
        out = subprocess.run(
            [tool, str(p1), "r", "n"], capture_output=True, text=True, timeout=30
        )
        if out.returncode != 0:
            self.skipTest(f"llama-gguf failed on synthetic fixture: {out.stderr[:200]}")
        refs = {}
        for m in re.finditer(
            r"tensor\[\d+\]: name = ([^,]+), size = (\d+), offset = (\d+)",
            out.stdout + out.stderr,
        ):
            name, size, offset = m.group(1), int(m.group(2)), int(m.group(3))
            refs[name] = (size, offset)
        ours = {
            t["name"]: (t["byte_len"], t["rel_offset"])
            for t in inv["tensors"]
            if t["shard"] == 1
        }
        self.assertTrue(refs, "independent tool emitted no tensor lines")
        self.assertEqual(ours, refs)


if __name__ == "__main__":
    unittest.main()
