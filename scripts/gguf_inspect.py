#!/usr/bin/env python3
"""Bounded, metadata-only GGUF inspector (Q02).

Only the GGUF header, metadata and tensor-info records are fetched. Tensor
payload bytes are never requested or written to disk. Remote reads use HTTP
Range requests and reject any response that is not an exact 206 Content-Range
reply. A shared byte budget (default 32 MiB) caps all response bodies.

Usage:
  python3 scripts/gguf_inspect.py manifest \
      --manifest docs/qwen4/manifest.json --out docs/qwen4/inventory.json
  python3 scripts/gguf_inspect.py files shard-00001.gguf shard-00002.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

GGUF_MAGIC = b"GGUF"
DEFAULT_MAX_BYTES = 32 * 1024 * 1024
DEFAULT_CHUNK_BYTES = 64 * 1024
DEFAULT_TIMEOUT = 60
MAX_STRING_BYTES = 16 * 1024 * 1024
MAX_KEY_BYTES = 4096
MAX_TENSOR_NAME_BYTES = 1024
MAX_COUNT = 1_000_000_000


class InspectError(Exception):
    """Base class for inspector failures."""


class BudgetExceeded(InspectError):
    """The aggregate response/read cap would be exceeded."""


class ProtocolError(InspectError):
    """The remote server did not return the exact requested byte range."""


class GGUFError(InspectError):
    """The file is not a valid/supported bounded GGUF header."""


# GGUF metadata value types (ids are part of the file format).
VALUE_TYPES = {
    0: ("uint8", "<B", 1),
    1: ("int8", "<b", 1),
    2: ("uint16", "<H", 2),
    3: ("int16", "<h", 2),
    4: ("uint32", "<I", 4),
    5: ("int32", "<i", 4),
    6: ("float32", "<f", 4),
    7: ("bool", "<B", 1),
    8: ("string", None, None),
    9: ("array", None, None),
    10: ("uint64", "<Q", 8),
    11: ("int64", "<q", 8),
    12: ("float64", "<d", 8),
}

# GGML tensor types: id -> (canonical name, block elements, block bytes).
TENSOR_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}


def _sha256(data) -> str:
    return hashlib.sha256(data).hexdigest()


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _json_safe_float(value: float):
    if math.isnan(value) or math.isinf(value):
        return str(value)
    return value


class ByteBudget:
    """Aggregate cap across every successful read for one inspection run."""

    def __init__(self, limit: int):
        if limit <= 0:
            raise ValueError("byte cap must be positive")
        self.limit = int(limit)
        self.used = 0

    def check(self, n: int) -> None:
        if n < 0:
            raise ValueError("negative read length")
        if self.used + n > self.limit:
            raise BudgetExceeded(
                f"response cap exceeded: {self.used}+{n} > {self.limit} bytes"
            )

    def consume(self, n: int) -> None:
        self.check(n)
        self.used += n


class LocalSource:
    """Bounded random-access reader for a local GGUF file."""

    kind = "file"

    def __init__(self, path, budget: ByteBudget, expected_size=None):
        self.path = Path(path)
        self.budget = budget
        self.requests = 0
        self.response_bytes = 0
        self._f = self.path.open("rb")
        self.size = os.fstat(self._f.fileno()).st_size
        if expected_size is not None and self.size != expected_size:
            self.close()
            raise InspectError(
                f"{self.path}: size {self.size} does not match expected {expected_size}"
            )

    def read_at(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.size:
            raise InspectError(
                f"local read out of bounds: offset={offset} length={length} size={self.size}"
            )
        if length == 0:
            return b""
        self.budget.check(length)
        self._f.seek(offset)
        data = self._f.read(length)
        if len(data) != length:
            raise InspectError(
                f"short local read at {offset}: wanted {length}, got {len(data)}"
            )
        self.budget.consume(length)
        self.requests += 1
        self.response_bytes += length
        return data

    def info(self) -> dict:
        return {
            "kind": "file",
            "path": str(self.path),
            "size": self.size,
            "range_requests": self.requests,
            "response_bytes": self.response_bytes,
        }

    def close(self) -> None:
        try:
            self._f.close()
        except OSError:
            pass


class HttpRangeSource:
    """HTTP byte-range reader that requires exact 206 Content-Range replies.

    A tiny bytes=0-0 probe discovers the remote length before any larger range
    request. If the server ignores Range and replies 200, the body is never
    read: the response is closed immediately and ProtocolError is raised.
    """

    kind = "http"

    def __init__(
        self,
        url: str,
        budget: ByteBudget,
        expected_size=None,
        timeout: float = DEFAULT_TIMEOUT,
        opener=None,
    ):
        self.url = url
        self.budget = budget
        self.timeout = timeout
        self.opener = opener or urllib.request.build_opener()
        self.requests = 0
        self.response_bytes = 0
        body, total = self._get_range(0, 1)
        if len(body) != 1:
            raise ProtocolError(f"{url}: probe returned {len(body)} bytes, expected 1")
        self.size = total
        if expected_size is not None and self.size != expected_size:
            raise InspectError(
                f"{url}: Content-Range total {self.size} != expected {expected_size}"
            )

    def _get_range(self, start: int, length: int):
        if length <= 0:
            raise ValueError("HTTP range length must be positive")
        if start < 0:
            raise ValueError("negative HTTP range start")
        end = start + length - 1
        self.budget.check(length)
        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
                "User-Agent": "rustllm-gguf-inspect/1",
            },
        )
        try:
            resp = self.opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                exc.close()
            except Exception:
                pass
            raise ProtocolError(
                f"{self.url}: HTTP {status} for Range bytes={start}-{end}"
            ) from None
        except (urllib.error.URLError, OSError) as exc:
            raise ProtocolError(f"{self.url}: request failed: {exc}") from None

        with resp:
            status = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()
            if status == 200:
                # Do not call read() here: a 200 response is a full body.
                raise ProtocolError(
                    f"{self.url}: server ignored Range and returned HTTP 200; "
                    "aborting before reading the response body"
                )
            if status != 206:
                raise ProtocolError(
                    f"{self.url}: expected HTTP 206, got {status} for bytes={start}-{end}"
                )
            content_range = resp.headers.get("Content-Range")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range or "")
            if not match:
                raise ProtocolError(
                    f"{self.url}: missing/invalid Content-Range: {content_range!r}"
                )
            got_start, got_end, total = (int(x) for x in match.groups())
            if got_start != start or got_end != end:
                raise ProtocolError(
                    f"{self.url}: asked for {start}-{end}, got {got_start}-{got_end}"
                )
            content_length = resp.headers.get("Content-Length")
            if content_length is not None and int(content_length) != length:
                raise ProtocolError(
                    f"{self.url}: Content-Length {content_length} != requested {length}"
                )
            body = resp.read(length + 1)
            if len(body) != length:
                raise ProtocolError(
                    f"{self.url}: body length {len(body)} != requested {length} "
                    f"for bytes={start}-{end}"
                )
        self.budget.consume(length)
        self.requests += 1
        self.response_bytes += length
        return body, total

    def read_at(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.size:
            raise InspectError(
                f"HTTP read out of bounds: offset={offset} length={length} size={self.size}"
            )
        if length == 0:
            return b""
        body, total = self._get_range(offset, length)
        if total != self.size:
            raise ProtocolError(
                f"{self.url}: remote total changed from {self.size} to {total}"
            )
        return body

    def info(self) -> dict:
        return {
            "kind": "http",
            "url": self.url,
            "size": self.size,
            "range_requests": self.requests,
            "response_bytes": self.response_bytes,
        }

    def close(self) -> None:
        pass


class HeaderParser:
    """Sequential parser backed by a bounded random-access source."""

    def __init__(self, source, chunk_bytes: int = DEFAULT_CHUNK_BYTES):
        self.source = source
        self.chunk_bytes = max(1, int(chunk_bytes))
        self.buf = bytearray()
        self.pos = 0

    def need(self, n: int) -> None:
        if n < 0:
            raise GGUFError("negative parser request")
        end = self.pos + n
        if end > self.source.size:
            raise GGUFError(
                f"truncated GGUF header: need byte {end}, file size is {self.source.size}"
            )
        while len(self.buf) < end:
            remaining = self.source.size - len(self.buf)
            want = min(max(self.chunk_bytes, len(self.buf)), remaining)
            if want <= 0:
                raise GGUFError("truncated GGUF header before requested bytes")
            chunk = self.source.read_at(len(self.buf), want)
            if not chunk:
                raise GGUFError("empty read while loading GGUF header")
            self.buf.extend(chunk)

    def take(self, n: int) -> bytes:
        self.need(n)
        out = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def u8(self) -> int:
        return struct.unpack("<B", self.take(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def read_string(self, max_bytes: int, what: str = "string") -> str:
        length = self.u64()
        if length > max_bytes:
            raise GGUFError(
                f"{what} length {length} exceeds limit {max_bytes} at offset {self.pos}"
            )
        raw = self.take(length)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError(f"invalid UTF-8 in {what}: {exc}") from None


def _read_scalar(parser: HeaderParser, ty: int):
    name, fmt, size = VALUE_TYPES[ty]
    raw = parser.take(size)
    value = struct.unpack(fmt, raw)[0]
    if name == "bool":
        return bool(value)
    if name in ("float32", "float64"):
        return _json_safe_float(value)
    return value


def _array_summary(parser: HeaderParser, key: str):
    element_ty = parser.u32()
    if element_ty not in VALUE_TYPES:
        raise GGUFError(
            f"metadata {key!r}: unknown array element type {element_ty}"
        )
    if element_ty == 9:
        raise GGUFError(f"metadata {key!r}: nested arrays are not supported")
    count = parser.u64()
    if count > MAX_COUNT:
        raise GGUFError(f"metadata {key!r}: array count {count} exceeds cap")
    et_name, et_fmt, et_size = VALUE_TYPES[element_ty]
    summary = {"type": "array", "element_type": et_name, "count": count}
    start = parser.pos
    if et_size is not None:
        total = count * et_size
        parser.need(total)
        end = parser.pos + total
        raw = memoryview(parser.buf)[parser.pos : end]
        summary["byte_length"] = total
        summary["sha256"] = _sha256(raw)
        def elem(i):
            off = parser.pos + i * et_size
            v = struct.unpack_from(et_fmt, parser.buf, off)[0]
            if et_name == "bool":
                return bool(v)
            if et_name in ("float32", "float64"):
                return _json_safe_float(v)
            return v
        if count <= 64:
            summary["values"] = [elem(i) for i in range(count)]
        else:
            summary["first_values"] = [elem(i) for i in range(min(8, count))]
            summary["last_values"] = [elem(count - 4 + i) for i in range(min(4, count))]
        parser.pos = end
        return summary

    # Array of strings.
    previews = []
    last_previews = []
    for i in range(count):
        s = parser.read_string(MAX_STRING_BYTES, f"metadata {key!r} item {i}")
        preview = s[:64]
        if i < 4:
            previews.append(preview)
        if i >= max(0, count - 2):
            last_previews.append(preview)
    end = parser.pos
    raw = memoryview(parser.buf)[start:end]
    summary["byte_length"] = end - start
    summary["sha256"] = _sha256(raw)
    if count <= 8 and all(len(p) <= 64 for p in previews) and count <= 8:
        # Small string arrays are safe to include in full only when short.
        # (We only retained previews; return previews for consistency.)
        summary["preview"] = previews
    else:
        summary["preview_first"] = previews
        summary["preview_last"] = last_previews
    return summary


def _read_metadata_value(parser: HeaderParser, ty: int, key: str):
    if ty not in VALUE_TYPES:
        raise GGUFError(f"metadata {key!r}: unknown value type {ty}")
    t_name = VALUE_TYPES[ty][0]
    if ty == 9:
        return _array_summary(parser, key)
    if ty == 8:
        s = parser.read_string(MAX_STRING_BYTES, f"metadata {key!r}")
        entry = {"type": "string", "char_length": len(s)}
        if len(s) <= 200:
            entry["value"] = s
        else:
            entry["preview"] = s[:80]
            entry["sha256"] = _sha256(s.encode("utf-8"))
        return entry
    return {"type": t_name, "value": _read_scalar(parser, ty)}


def _meta_value(meta_by_key: dict, key: str):
    entry = meta_by_key.get(key)
    if entry is None:
        return None
    return entry.get("value")


def _meta_count(meta_by_key: dict, key: str):
    entry = meta_by_key.get(key)
    if entry is None or entry.get("type") != "array":
        return None
    return entry.get("count")


def _tensor_type_info(type_id: int):
    return TENSOR_TYPES.get(type_id)


def parse_gguf(source, label: str, shard_index: int, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> dict:
    """Parse one GGUF shard header, metadata and tensor-info table."""
    parser = HeaderParser(source, chunk_bytes=chunk_bytes)
    magic = parser.take(4)
    if magic != GGUF_MAGIC:
        raise GGUFError(f"{label}: bad GGUF magic {magic!r}")
    version = parser.u32()
    if version not in (2, 3):
        raise GGUFError(f"{label}: unsupported GGUF version {version} (expected 2 or 3)")
    tensor_count = parser.u64()
    kv_count = parser.u64()
    if tensor_count > MAX_COUNT or kv_count > MAX_COUNT:
        raise GGUFError(
            f"{label}: implausible counts tensor_count={tensor_count} kv_count={kv_count}"
        )
    # Every metadata entry needs at least key-length + type + value; use a
    # loose sanity bound to reject malicious counts before looping.
    if kv_count > source.size // 8 + 1 or tensor_count > source.size // 8 + 1:
        raise GGUFError(f"{label}: header counts cannot fit in file size {source.size}")

    metadata = []
    meta_by_key = {}
    for i in range(kv_count):
        key = parser.read_string(MAX_KEY_BYTES, f"metadata key {i}")
        if not key:
            raise GGUFError(f"{label}: empty metadata key at index {i}")
        if key in meta_by_key:
            raise GGUFError(f"{label}: duplicate metadata key {key!r}")
        ty = parser.u32()
        try:
            entry = _read_metadata_value(parser, ty, key)
        except InspectError:
            raise
        except Exception as exc:
            raise GGUFError(
                f"{label}: failed reading metadata {key!r} at offset {parser.pos}: {exc}"
            ) from None
        entry = {"key": key, **entry}
        metadata.append(entry)
        meta_by_key[key] = entry

    metadata_end = parser.pos
    alignment = _meta_value(meta_by_key, "general.alignment")
    if alignment is None:
        alignment = 32
    if not isinstance(alignment, int) or alignment < 1 or alignment > (1 << 20):
        raise GGUFError(f"{label}: invalid general.alignment {alignment!r}")
    if alignment & (alignment - 1):
        raise GGUFError(f"{label}: general.alignment {alignment} is not a power of two")

    tensors = []
    tensor_names = set()
    for i in range(tensor_count):
        name = parser.read_string(MAX_TENSOR_NAME_BYTES, f"tensor {i} name")
        if not name:
            raise GGUFError(f"{label}: empty tensor name at index {i}")
        if name in tensor_names:
            raise GGUFError(f"{label}: duplicate tensor name {name!r}")
        tensor_names.add(name)
        n_dims = parser.u32()
        if n_dims == 0 or n_dims > 8:
            raise GGUFError(f"{label}: tensor {name!r} has invalid n_dims={n_dims}")
        dims = [parser.u64() for _ in range(n_dims)]
        if any(d == 0 for d in dims):
            raise GGUFError(f"{label}: tensor {name!r} has zero dimension {dims}")
        type_id = parser.u32()
        rel_offset = parser.u64()
        n_elements = math.prod(dims)
        if n_elements <= 0 or n_elements > (1 << 62):
            raise GGUFError(f"{label}: tensor {name!r} has implausible element count {n_elements}")
        info = _tensor_type_info(type_id)
        if info is None:
            t_name, byte_len = f"UNKNOWN_{type_id}", None
        else:
            t_name, block_elems, block_bytes = info
            if dims[0] % block_elems != 0:
                raise GGUFError(
                    f"{label}: tensor {name!r} dims[0]={dims[0]} not divisible by "
                    f"block size {block_elems} for {t_name}"
                )
            rows = math.prod(dims[1:]) if len(dims) > 1 else 1
            row_bytes = (dims[0] // block_elems) * block_bytes
            byte_len = row_bytes * rows
        tensors.append(
            {
                "name": name,
                "dims": dims,
                "type_id": type_id,
                "type": t_name,
                "rel_offset": rel_offset,
                "n_elements": n_elements,
                "byte_len": byte_len,
            }
        )

    tensor_info_end = parser.pos
    data_offset = _align_up(tensor_info_end, alignment)
    file_size = source.size
    if data_offset > file_size:
        raise GGUFError(
            f"{label}: aligned data offset {data_offset} exceeds file size {file_size}"
        )

    known = [t for t in tensors if t["byte_len"] is not None]
    for t in tensors:
        if t["rel_offset"] % alignment != 0:
            raise GGUFError(
                f"{label}: tensor {t['name']!r} offset {t['rel_offset']} is not "
                f"aligned to {alignment}"
            )
        t["abs_offset"] = data_offset + t["rel_offset"]
        if t["byte_len"] is not None:
            end = t["abs_offset"] + t["byte_len"]
            if end > file_size:
                raise GGUFError(
                    f"{label}: tensor {t['name']!r} ends at {end}, past file size {file_size}"
                )
    ordered = sorted(known, key=lambda t: t["rel_offset"])
    for prev, cur in zip(ordered, ordered[1:]):
        prev_end = prev["rel_offset"] + prev["byte_len"]
        if cur["rel_offset"] < prev_end:
            raise GGUFError(
                f"{label}: tensor {cur['name']!r} at {cur['rel_offset']} overlaps "
                f"{prev['name']!r} ending at {prev_end}"
            )
    max_rel_end = 0
    for t in known:
        max_rel_end = max(max_rel_end, t["rel_offset"] + t["byte_len"])
    data_extent_end = data_offset + max_rel_end
    if data_extent_end > file_size:
        raise GGUFError(
            f"{label}: tensor data extent {data_extent_end} exceeds file size {file_size}"
        )

    for t in tensors:
        t["shard_index"] = shard_index
    metadata_types = {m["key"]: m["type"] for m in metadata}
    return {
        "label": label,
        "index": shard_index,
        "source": source.info(),
        "magic": magic.decode("ascii"),
        "version": version,
        "alignment": alignment,
        "declared_tensor_count": tensor_count,
        "declared_kv_count": kv_count,
        "metadata_count": len(metadata),
        "metadata_end": metadata_end,
        "tensor_info_end": tensor_info_end,
        "data_offset": data_offset,
        "file_size": file_size,
        "metadata": metadata,
        "metadata_types": metadata_types,
        "tensors": tensors,
        "tensor_count": len(tensors),
        "tensor_data_bytes_sum": sum(t["byte_len"] for t in known),
        "data_extent_end": data_extent_end,
        "trailing_bytes": file_size - data_extent_end,
        "split_no": _meta_value(meta_by_key, "split.no"),
        "split_count": _meta_value(meta_by_key, "split.count"),
        "split_tensors_count": _meta_value(meta_by_key, "split.tensors.count"),
        "meta_by_key": meta_by_key,
    }


# Family metadata: GGUF family -> HF family names, consumer and support status.
# Keep HF names and GGUF names distinct; this table is the mapping between them.
FAMILY_META = {
    "token_embd.weight": {
        "hf_family": ["model.language_model.embed_tokens.weight"],
        "consumer": "input token embedding lookup",
        "support": "existing core embedding path; config/loader integration pending",
        "task": "Q05/Q11",
        "note": "GGUF token embedding; untied from output.weight.",
    },
    "output.weight": {
        "hf_family": ["lm_head.weight"],
        "consumer": "LM output projection",
        "support": "existing untied output head path; config/loader integration pending",
        "task": "Q05/I01",
        "note": "Untied embedding (tie_word_embeddings=false).",
    },
    "output_hc_norm.weight": {
        "hf_family": ["model.language_model.hyper_connection_mixer.hc_norm.weight"],
        "consumer": "final hyper-connection mixer norm",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Final output HC mixer.",
    },
    "output_hc_down.weight": {
        "hf_family": ["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"],
        "consumer": "final hyper-connection mixer down projection",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Final output HC mixer.",
    },
    "output_hc_up.weight": {
        "hf_family": ["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"],
        "consumer": "final hyper-connection mixer up projection",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Final output HC mixer.",
    },
    "per_layer_token_embd.weight": {
        "hf_family": [
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight .. shard_127.weight"
        ],
        "consumer": "PLE n-gram embedding table lookup at layer 2 (GGUF layer index 1)",
        "support": "MISSING storage-backed PLE/hash lookup; IQ4_NL scalar dequant exists",
        "task": "Q09",
        "note": "Concatenation of 128 HF n-gram embedding shards; IQ4_NL; ~10.73 GiB; must not be dropped.",
    },
    "hc_attn_norm.weight": {
        "hf_family": ["model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight"],
        "consumer": "attention hyper-connection stream norm",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Per-layer HC attention branch.",
    },
    "hc_attn_down_inject.weight": {
        "hf_family": [
            "model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight",
        ],
        "consumer": "attention HC down projection merged with block injection",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Converter merges down+inject into one tensor.",
    },
    "hc_attn_up.weight": {
        "hf_family": ["model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight"],
        "consumer": "attention HC up projection",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Per-layer HC attention branch.",
    },
    "hc_ffn_norm.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight"],
        "consumer": "FFN hyper-connection stream norm",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Per-layer HC FFN branch.",
    },
    "hc_ffn_down_inject.weight": {
        "hf_family": [
            "model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight",
        ],
        "consumer": "FFN HC down projection merged with block injection",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Converter merges down+inject into one tensor.",
    },
    "hc_ffn_up.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight"],
        "consumer": "FFN HC up projection",
        "support": "MISSING (hyper-connections)",
        "task": "Q08",
        "note": "Per-layer HC FFN branch.",
    },
    "attn_qkv_gate.weight": {
        "hf_family": [
            "model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.{L}.linear_attn.in_proj_z.weight",
        ],
        "consumer": "Gated DeltaNet QKV projection merged with output gate",
        "support": "MISSING (GDN production path); reference prototype only",
        "task": "Q06",
        "note": "Converter merges qkv+gate for linear_attention layers.",
    },
    "ssm_conv1d.weight": {
        "hf_family": ["model.language_model.layers.{L}.linear_attn.conv1d.weight"],
        "consumer": "Gated DeltaNet causal depthwise convolution (kernel 4)",
        "support": "MISSING (GDN convolution/state)",
        "task": "Q06",
        "note": "BF16 in Q4_K_M; per-sequence convolution history needed.",
    },
    "ssm_beta_alpha.weight": {
        "hf_family": [
            "model.language_model.layers.{L}.linear_attn.in_proj_b.weight",
            "model.language_model.layers.{L}.linear_attn.in_proj_a.weight",
        ],
        "consumer": "Gated DeltaNet beta/decay gates (merged)",
        "support": "MISSING (GDN production path); reference prototype only",
        "task": "Q06",
        "note": "Converter merges beta+alpha; BF16.",
    },
    "ssm_a": {
        "hf_family": ["model.language_model.layers.{L}.linear_attn.A_log"],
        "consumer": "Gated DeltaNet decay A parameter",
        "support": "MISSING (GDN state/decay)",
        "task": "Q06",
        "note": "1-D parameter, no .weight suffix.",
    },
    "ssm_dt.bias": {
        "hf_family": ["model.language_model.layers.{L}.linear_attn.dt_bias"],
        "consumer": "Gated DeltaNet time-step bias",
        "support": "MISSING (GDN state/decay)",
        "task": "Q06",
        "note": "1-D bias parameter.",
    },
    "ssm_norm.weight": {
        "hf_family": ["model.language_model.layers.{L}.linear_attn.norm.weight"],
        "consumer": "Gated DeltaNet gated RMS norm",
        "support": "MISSING (GDN gated norm)",
        "task": "Q06",
        "note": "Head-dimension norm.",
    },
    "ssm_out.weight": {
        "hf_family": ["model.language_model.layers.{L}.linear_attn.out_proj.weight"],
        "consumer": "Gated DeltaNet output projection",
        "support": "MISSING (GDN production path)",
        "task": "Q06",
        "note": "Linear attention output projection.",
    },
    "attn_q.weight": {
        "hf_family": ["model.language_model.layers.{L}.self_attn.q_proj.weight"],
        "consumer": "QSA query projection (full attention layers)",
        "support": "existing projection primitive; QSA block MISSING",
        "task": "Q07",
        "note": "16 query heads x 256; full_attention layers only.",
    },
    "attn_k.weight": {
        "hf_family": ["model.language_model.layers.{L}.self_attn.k_proj.weight"],
        "consumer": "QSA key projection (full attention layers)",
        "support": "existing projection primitive; QSA block MISSING",
        "task": "Q07",
        "note": "2 KV heads x 256; full_attention layers only.",
    },
    "attn_v.weight": {
        "hf_family": ["model.language_model.layers.{L}.self_attn.v_proj.weight"],
        "consumer": "QSA value projection (full attention layers)",
        "support": "existing projection primitive; QSA block MISSING",
        "task": "Q07",
        "note": "2 KV heads x 256; full_attention layers only.",
    },
    "attn_output.weight": {
        "hf_family": ["model.language_model.layers.{L}.self_attn.o_proj.weight"],
        "consumer": "QSA output projection",
        "support": "existing projection primitive; QSA block MISSING",
        "task": "Q07",
        "note": "Full attention output; gated by QSA output gate.",
    },
    "attn_q_norm.weight": {
        "hf_family": ["model.language_model.layers.{L}.self_attn.q_norm.weight"],
        "consumer": "QSA per-head query RMS norm",
        "support": "existing RMS norm primitive; QSA block MISSING",
        "task": "Q07",
        "note": "Full attention layer norm.",
    },
    "attn_k_norm.weight": {
        "hf_family": ["model.language_model.layers.{L}.self_attn.k_norm.weight"],
        "consumer": "QSA per-head key RMS norm",
        "support": "existing RMS norm primitive; QSA block MISSING",
        "task": "Q07",
        "note": "Full attention layer norm.",
    },
    "indexer.q_proj.weight": {
        "hf_family": [
            "model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight (first 512 rows)"
        ],
        "consumer": "QSA indexer query projection",
        "support": "MISSING cached indexer state/gather; cache-free reference prototype only",
        "task": "Q07",
        "note": "Converter splits fused index_qk_proj into q_proj and k_proj.",
    },
    "indexer.k_proj.weight": {
        "hf_family": [
            "model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight (last 128 rows)"
        ],
        "consumer": "QSA shared indexer key projection",
        "support": "MISSING cached indexer state/gather; cache-free reference prototype only",
        "task": "Q07",
        "note": "One shared index key head.",
    },
    "indexer.q_norm.weight": {
        "hf_family": ["model.language_model.layers.{L}.self_attn.indexer.q_layernorm.weight"],
        "consumer": "QSA indexer query norm",
        "support": "MISSING (QSA indexer)",
        "task": "Q07",
        "note": "Converter adds +1 to zero-centred gamma.",
    },
    "indexer.k_norm.weight": {
        "hf_family": ["model.language_model.layers.{L}.self_attn.indexer.k_layernorm.weight"],
        "consumer": "QSA indexer key norm",
        "support": "MISSING (QSA indexer)",
        "task": "Q07",
        "note": "Converter adds +1 to zero-centred gamma.",
    },
    "ffn_gate_inp.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp.gate.weight"],
        "consumer": "MoE router gate logits (256 experts, top-8)",
        "support": "existing MoE router reusable; Qwen4 routing semantics and loader integration pending",
        "task": "Q10/I01",
        "note": "Never load all expert weights just to route.",
    },
    "ffn_gate_inp_shexp.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp.shared_expert_gate.weight"],
        "consumer": "shared-expert gate",
        "support": "existing single shared-expert gate concept; exact Qwen4 semantics need verification",
        "task": "Q10",
        "note": "Per-layer shared expert gate.",
    },
    "ffn_gate_exps.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp.experts.gate_up_proj (gate half)"],
        "consumer": "routed expert up/gate projection (expert FFN)",
        "support": "existing stacked MoE/projection primitive; Qwen4 layout, top-k and streaming integration pending",
        "task": "Q10/Q05/I01",
        "note": "One of 120 Q4_K expert tensors; converter splits HF fused gate_up_proj.",
    },
    "ffn_up_exps.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp.experts.gate_up_proj (up half)"],
        "consumer": "routed expert up projection (expert FFN)",
        "support": "existing stacked MoE/projection primitive; Qwen4 layout, top-k and streaming integration pending",
        "task": "Q10/Q05/I01",
        "note": "One of 120 Q4_K expert tensors.",
    },
    "ffn_down_exps.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp.experts.down_proj"],
        "consumer": "routed expert down projection (expert FFN)",
        "support": "existing stacked MoE/projection primitive; Qwen4 layout, top-k and streaming integration pending",
        "task": "Q10/Q05/I01",
        "note": "One of 120 Q4_K expert tensors.",
    },
    "ffn_gate_shexp.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight"],
        "consumer": "shared expert gate projection",
        "support": "existing single shared expert path reusable; integration pending",
        "task": "Q10",
        "note": "Shared expert, not routed.",
    },
    "ffn_up_shexp.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight"],
        "consumer": "shared expert up projection",
        "support": "existing single shared expert path reusable; integration pending",
        "task": "Q10",
        "note": "Shared expert, not routed.",
    },
    "ffn_down_shexp.weight": {
        "hf_family": ["model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight"],
        "consumer": "shared expert down projection",
        "support": "existing single shared expert path reusable; integration pending",
        "task": "Q10",
        "note": "Shared expert, not routed.",
    },
    "ple_key.weight": {
        "hf_family": ["model.language_model.layers.1.ple.key_proj.weight"],
        "consumer": "PLE key projection",
        "support": "MISSING (PLE pipeline)",
        "task": "Q09",
        "note": "PLE layer 2 (GGUF block 1).",
    },
    "ple_value.weight": {
        "hf_family": ["model.language_model.layers.1.ple.value_proj.weight"],
        "consumer": "PLE value projection",
        "support": "MISSING (PLE pipeline)",
        "task": "Q09",
        "note": "PLE layer 2 (GGUF block 1).",
    },
    "ple_conv1d.weight": {
        "hf_family": ["model.language_model.layers.1.ple.conv1d.weight"],
        "consumer": "PLE causal convolution (kernel 4)",
        "support": "MISSING (PLE convolution/history)",
        "task": "Q09",
        "note": "BF16 kept unquantized.",
    },
    "ple_norm_conv.weight": {
        "hf_family": ["model.language_model.layers.1.ple.norm_conv.weight"],
        "consumer": "PLE convolution norm",
        "support": "MISSING (PLE pipeline)",
        "task": "Q09",
        "note": "F32 norm weight.",
    },
    "ple_norm_key.weight": {
        "hf_family": ["model.language_model.layers.1.ple.norm_key.weight"],
        "consumer": "PLE key norm",
        "support": "MISSING (PLE pipeline)",
        "task": "Q09",
        "note": "F32 norm weight.",
    },
    "ple_norm_query.weight": {
        "hf_family": ["model.language_model.layers.1.ple.norm_query.weight"],
        "consumer": "PLE query norm",
        "support": "MISSING (PLE pipeline)",
        "task": "Q09",
        "note": "F32 norm weight.",
    },
}


def _classify_family(name: str) -> str:
    if name.startswith("blk."):
        parts = name.split(".", 2)
        if len(parts) == 3:
            return parts[2]
    return name


def _layer_index(name: str):
    if name.startswith("blk."):
        parts = name.split(".", 2)
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
    return None


def _shape_str(dims) -> str:
    return "[" + ",".join(str(d) for d in dims) + "]"


def _compress_layers(layers):
    layers = sorted(set(layers))
    if not layers:
        return []
    ranges = []
    start = prev = layers[0]
    for x in layers[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = x
    ranges.append(str(start) if start == prev else f"{start}-{prev}")
    return ranges


def merge_inventory(
    results: list,
    *,
    source_manifest: str | None = None,
    limits: dict | None = None,
    expected_total_bytes: int | None = None,
    expected_shard_count: int | None = None,
    expected_tensor_count: int | None = None,
    expected_type_counts: dict | None = None,
    expected_revision: str | None = None,
) -> dict:
    """Validate split metadata, reconcile totals, and build the compact inventory."""
    problems = []
    shard_results = sorted(results, key=lambda r: r["index"])
    for pos, r in enumerate(shard_results):
        if r["index"] != pos:
            problems.append(f"shard order mismatch at position {pos}: index {r['index']}")
    n_shards = len(shard_results)
    if expected_shard_count is not None and n_shards != expected_shard_count:
        problems.append(
            f"inspected {n_shards} shards but expected {expected_shard_count}"
        )

    # Split metadata checks.
    split_nos = [r["split_no"] for r in shard_results]
    split_counts = [r["split_count"] for r in shard_results]
    split_tensor_counts = [r["split_tensors_count"] for r in shard_results]
    all_split_keys_present = all(x is not None for x in split_nos + split_counts + split_tensor_counts)
    if not all_split_keys_present:
        if n_shards > 1:
            problems.append("split.no/split.count/split.tensors.count missing in one or more shards")
    else:
        if len(set(split_counts)) != 1:
            problems.append(f"inconsistent split.count values: {split_counts}")
        if sorted(split_nos) != list(range(n_shards)) or split_counts[0] != n_shards:
            problems.append(
                f"split numbers/count do not cover 0..{n_shards - 1}: "
                f"nos={split_nos} counts={split_counts}"
            )
        if len(set(split_tensor_counts)) != 1:
            problems.append(
                f"inconsistent split.tensors.count values: {split_tensor_counts}"
            )

    # Architecture consistency across shards.
    arch_values = []
    for r in shard_results:
        v = _meta_value(r["meta_by_key"], "general.architecture")
        if v is not None:
            arch_values.append(v)
    arch_unique = sorted(set(arch_values))
    if len(arch_unique) != 1:
        problems.append(f"missing/inconsistent general.architecture: {arch_unique}")
    architecture = arch_unique[0] if len(arch_unique) == 1 else None
    if architecture is None:
        problems.append("general.architecture is absent")

    # Merge tensors and check ownership/uniqueness.
    tensors = []
    seen_names = {}
    for r in shard_results:
        for t in r["tensors"]:
            if t["name"] in seen_names:
                problems.append(
                    f"duplicate tensor name across shards: {t['name']!r} "
                    f"(shard {seen_names[t['name']]} and {r['index']})"
                )
            seen_names[t["name"]] = r["index"]
            t = dict(t)
            t["shard"] = r["index"]
            t["shard_filename"] = r["label"]
            t["family"] = _classify_family(t["name"])
            t["layer"] = _layer_index(t["name"])
            tensors.append(t)
    total_tensors = len(tensors)
    if expected_tensor_count is not None and total_tensors != expected_tensor_count:
        problems.append(
            f"inspected {total_tensors} tensors but expected {expected_tensor_count}"
        )
    declared_tensors = next((x for x in split_tensor_counts if x is not None), None)
    if declared_tensors is None:
        declared_tensors = total_tensors
    if declared_tensors != total_tensors:
        problems.append(
            f"split.tensors.count={declared_tensors} != inspected {total_tensors}"
        )

    # Shard byte reconciliation.
    total_shard_bytes = sum(r["file_size"] for r in shard_results)
    if expected_total_bytes is not None and total_shard_bytes != expected_total_bytes:
        problems.append(
            f"sum of shard sizes {total_shard_bytes} != expected {expected_total_bytes}"
        )
    tensor_bytes_sum = sum(t["byte_len"] for t in tensors if t["byte_len"] is not None)
    data_extent_end_sum = sum(r["data_extent_end"] for r in shard_results)
    trailing_bytes_sum = sum(r["trailing_bytes"] for r in shard_results)
    if any(r["trailing_bytes"] < 0 for r in shard_results):
        problems.append("negative trailing byte count")

    # Type counts / unknown types.
    type_counts = {}
    for t in tensors:
        rec = type_counts.setdefault(t["type"], {"count": 0, "bytes": 0})
        rec["count"] += 1
        if t["byte_len"] is not None:
            rec["bytes"] += t["byte_len"]
    unknown_types = sorted(k for k in type_counts if k.startswith("UNKNOWN_"))
    if unknown_types:
        problems.append(f"unknown tensor quant type ids present: {unknown_types}")
    types_match_log = None
    if expected_type_counts is not None:
        # convert.log uses lower-case names (q4_K, q8_0) while the inspector
        # reports canonical GGUF names (Q4_K, Q8_0); compare case-insensitively.
        actual_counts = {k.lower(): v["count"] for k, v in type_counts.items()}
        expected_counts = {k.lower(): v for k, v in expected_type_counts.items()}
        types_match_log = actual_counts == expected_counts
        if not types_match_log:
            problems.append(
                f"tensor type counts {actual_counts} != manifest conversion log {expected_counts}"
            )

    # Metadata key/type summary across shards.
    all_keys = []
    seen_keys = set()
    for r in shard_results:
        for key in r["meta_by_key"]:
            if key not in seen_keys:
                seen_keys.add(key)
                all_keys.append(key)
    metadata_fields = []
    for key in all_keys:
        types_seen = []
        present = []
        consistency_values = []
        for r in shard_results:
            entry = r["meta_by_key"].get(key)
            if entry is None:
                continue
            if entry["type"] not in types_seen:
                types_seen.append(entry["type"])
            present.append(r["index"])
            # Compare compact scalar/array signatures when both shards carry
            # value-bearing data; sha256 covers large arrays/strings.
            signature = {
                k: entry[k]
                for k in ("value", "values", "count", "element_type", "sha256")
                if k in entry
            }
            if signature:
                consistency_values.append(json.dumps(signature, sort_keys=True))
        # split.no is intentionally different in every shard (0..N-1); all
        # other present metadata values must agree across shards.
        if key == "split.no":
            consistent = None
        else:
            consistent = len(set(consistency_values)) <= 1 if consistency_values else True
            if not consistent:
                problems.append(f"metadata {key!r} differs across shards")
        metadata_fields.append(
            {
                "key": key,
                "types_seen": types_seen,
                "present_in_shards": present,
                "consistent_across_shards": consistent,
            }
        )

    # Tokenizer summary from whichever shard carries it.
    tokenizer = {}
    tok_shard = next(
        (r for r in shard_results if "tokenizer.ggml.model" in r["meta_by_key"]),
        None,
    )
    if tok_shard is not None:
        mm = tok_shard["meta_by_key"]
        tokenizer = {
            "shard_index": tok_shard["index"],
            "model": _meta_value(mm, "tokenizer.ggml.model"),
            "pre": _meta_value(mm, "tokenizer.ggml.pre"),
            "token_count": _meta_count(mm, "tokenizer.ggml.tokens"),
            "token_type_count": _meta_count(mm, "tokenizer.ggml.token_type"),
            "scores_count": _meta_count(mm, "tokenizer.ggml.scores"),
            "merge_count": _meta_count(mm, "tokenizer.ggml.merges"),
            "eos_token_id": _meta_value(mm, "tokenizer.ggml.eos_token_id"),
            "padding_token_id": _meta_value(mm, "tokenizer.ggml.padding_token_id"),
            "bos_token_id": _meta_value(mm, "tokenizer.ggml.bos_token_id"),
            "unk_token_id": _meta_value(mm, "tokenizer.ggml.unknown_token_id"),
            "add_bos_token": _meta_value(mm, "tokenizer.ggml.add_bos_token"),
            "add_eos_token": _meta_value(mm, "tokenizer.ggml.add_eos_token"),
            "chat_template_present": "tokenizer.chat_template" in mm,
            "chat_template": mm.get("tokenizer.chat_template"),
        }
        for k in ("tokens", "merges", "scores", "token_type"):
            if f"tokenizer.ggml.{k}" in mm:
                tokenizer[f"{k}_array"] = {
                    kk: mm[f"tokenizer.ggml.{k}"].get(kk)
                    for kk in ("count", "element_type", "preview", "preview_first", "preview_last", "sha256")
                    if kk in mm[f"tokenizer.ggml.{k}"]
                }

    # Family aggregation.
    by_family = {}
    for t in tensors:
        fam = t["family"]
        rec = by_family.setdefault(
            fam,
            {
                "gguf_family": fam,
                "tensor_count": 0,
                "layers": [],
                "shapes": set(),
                "types": set(),
                "bytes": 0,
                "shards": set(),
            },
        )
        rec["tensor_count"] += 1
        if t["layer"] is not None:
            rec["layers"].append(t["layer"])
        rec["shapes"].add(_shape_str(t["dims"]))
        rec["types"].add(t["type"])
        if t["byte_len"] is not None:
            rec["bytes"] += t["byte_len"]
        rec["shards"].add(t["shard"])
    families = []
    prerequisite_tickets = []
    for fam in sorted(by_family):
        rec = by_family[fam]
        meta = FAMILY_META.get(fam)
        if meta is None:
            problems.append(f"unmapped GGUF tensor family: {fam}")
            prerequisite_tickets.append(
                {
                    "id": f"Q02-UNMAPPED-{fam}",
                    "reason": f"tensor family {fam!r} has no HF/consumer mapping",
                }
            )
            meta = {
                "hf_family": [],
                "consumer": "UNMAPPED — investigate converter and reference",
                "support": "UNKNOWN",
                "task": "Q02 follow-up",
                "note": "",
            }
        families.append(
            {
                "gguf_family": fam,
                "hf_family": meta["hf_family"],
                "tensor_count": rec["tensor_count"],
                "layers": _compress_layers(rec["layers"]),
                "shapes": sorted(rec["shapes"]),
                "types": sorted(rec["types"]),
                "bytes": rec["bytes"],
                "shards": sorted(rec["shards"]),
                "consumer": meta["consumer"],
                "support": meta["support"],
                "task": meta["task"],
                "note": meta["note"],
            }
        )
    if unknown_types:
        prerequisite_tickets.append(
            {
                "id": "Q02-UNKNOWN-QUANT",
                "reason": f"unknown quant types: {unknown_types}",
            }
        )
    if not all_split_keys_present and n_shards > 1:
        prerequisite_tickets.append(
            {
                "id": "Q02-SPLIT-METADATA",
                "reason": "split metadata missing in one or more shards",
            }
        )

    # Per-shard compact summaries (keep full metadata lists, drop internal maps).
    shards_out = []
    for r in shard_results:
        meta = dict(r)
        meta.pop("meta_by_key", None)
        meta["split"] = {
            "no": r["split_no"],
            "count": r["split_count"],
            "tensors_count": r["split_tensors_count"],
        }
        meta["tensor_type_counts"] = {}
        for t in r["tensors"]:
            meta["tensor_type_counts"][t["type"]] = (
                meta["tensor_type_counts"].get(t["type"], 0) + 1
            )
        shards_out.append(meta)

    total_response_bytes = sum(r["source"].get("response_bytes", 0) for r in shard_results)
    total_range_requests = sum(r["source"].get("range_requests", 0) for r in shard_results)
    summary = {
        "general_architecture": architecture,
        "shard_count": n_shards,
        "tensor_count": total_tensors,
        "declared_split_tensors_count": declared_tensors,
        "tensor_type_counts": type_counts,
        "tensor_types_match_conversion_log": types_match_log,
        "total_shard_bytes": total_shard_bytes,
        "tensor_data_bytes_sum": tensor_bytes_sum,
        "data_extent_end_sum": data_extent_end_sum,
        "trailing_bytes": trailing_bytes_sum,
        "split": {
            "keys_present": all_split_keys_present,
            "nos": split_nos,
            "counts": split_counts,
            "tensors_counts": split_tensor_counts,
        },
        "total_range_requests": total_range_requests,
        "total_response_bytes": total_response_bytes,
        "all_checks_passed": not problems,
        "problems": problems,
    }
    return {
        "schema_version": 1,
        "task": "Q02",
        "source_manifest": source_manifest,
        "limits": limits or {},
        "expected_revision": expected_revision,
        "summary": summary,
        "tokenizer": tokenizer,
        "metadata_fields": metadata_fields,
        "families": families,
        "shards": shards_out,
        "tensors": tensors,
        "prerequisite_tickets": prerequisite_tickets,
    }


def inspect_manifest(
    manifest_path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    timeout: float = DEFAULT_TIMEOUT,
    opener=None,
    progress=None,
) -> dict:
    manifest = json.loads(Path(manifest_path).read_text())
    sel = manifest["selected_release"]
    shards = sel["shards"]
    revision = manifest["gguf_repository"]["revision"]
    budget = ByteBudget(max_bytes)
    results = []
    for shard in shards:
        if progress:
            progress(f"inspecting shard {shard['index']}/{len(shards)} {shard['filename']}")
        src = HttpRangeSource(
            shard["url"],
            budget,
            expected_size=shard["bytes"],
            timeout=timeout,
            opener=opener,
        )
        try:
            r = parse_gguf(
                src,
                shard["filename"],
                shard["index"] - 1,
                chunk_bytes=chunk_bytes,
            )
        finally:
            src.close()
        r["expected_sha256"] = shard.get("lfs_sha256")
        r["revision"] = shard.get("revision")
        results.append(r)
    return merge_inventory(
        results,
        source_manifest=str(manifest_path),
        limits={
            "max_response_bytes": max_bytes,
            "chunk_bytes": chunk_bytes,
            "mode": "http-range",
        },
        expected_total_bytes=sel["total_bytes"],
        expected_shard_count=sel["split_count"],
        expected_tensor_count=sel["tensor_count"],
        expected_type_counts=sel.get("tensor_types_from_conversion_log"),
        expected_revision=revision,
    )


def inspect_files(
    paths,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    progress=None,
) -> dict:
    budget = ByteBudget(max_bytes)
    results = []
    for i, p in enumerate(paths):
        if progress:
            progress(f"inspecting local shard {i + 1}/{len(paths)} {p}")
        src = LocalSource(p, budget)
        try:
            r = parse_gguf(src, Path(p).name, i, chunk_bytes=chunk_bytes)
        finally:
            src.close()
        results.append(r)
    return merge_inventory(
        results,
        limits={
            "max_response_bytes": max_bytes,
            "chunk_bytes": chunk_bytes,
            "mode": "local-file",
        },
    )


def _print_summary(inv: dict, out_path) -> None:
    s = inv["summary"]
    print(f"wrote {out_path}")
    print(f"architecture={s['general_architecture']} shards={s['shard_count']} "
          f"tensors={s['tensor_count']} all_checks_passed={s['all_checks_passed']}")
    print(f"shard_bytes={s['total_shard_bytes']} tensor_bytes_sum={s['tensor_data_bytes_sum']} "
          f"trailing_bytes={s['trailing_bytes']} response_bytes={s['total_response_bytes']} "
          f"range_requests={s['total_range_requests']}")
    print(f"types={ {k: v['count'] for k, v in s['tensor_type_counts'].items()} }")
    for problem in s["problems"]:
        print(f"PROBLEM: {problem}", file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("manifest", "files"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, help="compact inventory JSON output")
        p.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
        p.add_argument("--chunk-bytes", type=int, default=DEFAULT_CHUNK_BYTES)
    sub.choices["manifest"].add_argument("--manifest", required=True)
    sub.choices["manifest"].add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    sub.choices["files"].add_argument("files", nargs="+")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "manifest":
            inv = inspect_manifest(
                args.manifest,
                max_bytes=args.max_bytes,
                chunk_bytes=args.chunk_bytes,
                timeout=args.timeout,
                progress=lambda s: print(s, file=sys.stderr, flush=True),
            )
        else:
            inv = inspect_files(
                args.files,
                max_bytes=args.max_bytes,
                chunk_bytes=args.chunk_bytes,
                progress=lambda s: print(s, file=sys.stderr, flush=True),
            )
    except InspectError as exc:
        print(f"gguf_inspect: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(inv, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    _print_summary(inv, out)
    return 0 if inv["summary"]["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
