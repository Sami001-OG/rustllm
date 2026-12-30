#!/usr/bin/env python3
"""Independent pure-Python Qwen4 tokenizer reference for Q05 fixtures.

Uses the pinned official tokenizer-compat/tokenizer.json (BPE vocab + merges +
special tokens) and implements the Qwen4 pretokenizer regex with Python's
unicodedata. No Rust code, tiktoken or transformers installation is required.

Fetch the pinned reference first:
  curl -fsSL https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json -o tokenizer.json
Expected sha256: acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e

Usage:
  python3 scripts/qwen4_tokenizer_reference.py --tokenizer-json tokenizer.json \
      --out-json docs/qwen4/fixtures/tokenizer_cases.json \
      --out-tsv docs/qwen4/fixtures/tokenizer_cases.tsv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class ReferenceTokenizer:
    def __init__(self, path: Path):
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != TOKENIZER_SHA256:
            raise ValueError(f"tokenizer.json sha256 {sha} != pinned {TOKENIZER_SHA256}")
        data = json.loads(raw)
        self.vocab = data["model"]["vocab"]  # encoded token string -> id
        self.ranks = {}
        for rank, merge in enumerate(data["model"]["merges"]):
            left, right = merge.split(" ")
            self.ranks[(left, right)] = rank
        self.ignore_merges = bool(data["model"].get("ignore_merges", False))
        self.specials = sorted(
            [(t["content"], int(t["id"])) for t in data["added_tokens"]],
            key=lambda kv: (-len(kv[0]), kv[1]),
        )
        self.byte_encoder = bytes_to_unicode()

    @staticmethod
    def _is_lm(c):
        cat = unicodedata.category(c)
        return cat[0] in ("L", "M")

    @staticmethod
    def _is_number(c):
        return unicodedata.category(c)[0] == "N"

    @staticmethod
    def _is_space(c):
        return c.isspace()

    def pretokenize(self, text):
        # Direct implementation of the pinned Qwen4 pat_str.
        out = []
        n = len(text)
        pos = 0
        prev = 0
        work = text
        while pos < n:
            c = work[pos]
            # (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if c == "'" and pos + 1 < n:
                low = work[pos + 1 : pos + 3].lower()
                if low[:1] in ("s", "t", "m", "d"):
                    pos += 2
                    out.append(work[prev:pos]); prev = pos
                    continue
                if low in ("re", "ve", "ll"):
                    pos += 3
                    out.append(work[prev:pos]); prev = pos
                    continue
            # [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if self._is_lm(c):
                while pos < n and self._is_lm(work[pos]):
                    pos += 1
                out.append(work[prev:pos]); prev = pos
                continue
            if c not in "\r\n" and not self._is_number(c) and pos + 1 < n and self._is_lm(work[pos + 1]):
                pos += 1
                while pos < n and self._is_lm(work[pos]):
                    pos += 1
                out.append(work[prev:pos]); prev = pos
                continue
            # \p{N}
            if self._is_number(c):
                pos += 1
                out.append(work[prev:pos]); prev = pos
                continue
            # " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
            def other(p):
                if p >= n:
                    return False
                ch = work[p]
                return not self._is_space(ch) and not self._is_lm(ch) and not self._is_number(ch)
            if c == " " and other(pos + 1):
                pos += 1
                while pos < n and other(pos):
                    pos += 1
                while pos < n and work[pos] in "\r\n":
                    pos += 1
                out.append(work[prev:pos]); prev = pos
                continue
            if other(pos):
                while pos < n and other(pos):
                    pos += 1
                while pos < n and work[pos] in "\r\n":
                    pos += 1
                out.append(work[prev:pos]); prev = pos
                continue
            # whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
            j = pos
            last_rn = 0
            while j < n and self._is_space(work[j]):
                if work[j] in "\r\n":
                    last_rn = j + 1
                j += 1
            if last_rn > 0:
                pos = last_rn
                out.append(work[prev:pos]); prev = pos
                continue
            nws = j - pos
            if nws > 1 and j < n:
                pos = j - 1
                out.append(work[prev:pos]); prev = pos
                continue
            if nws > 0:
                pos = j
                out.append(work[prev:pos]); prev = pos
                continue
            pos += 1
            out.append(work[prev:pos]); prev = pos
        if prev < n:
            out.append(work[prev:])
        return out

    def _encode_ordinary(self, text):
        ids = []
        for piece in self.pretokenize(text):
            if not piece:
                continue
            encoded = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            if self.ignore_merges and encoded in self.vocab:
                ids.append(self.vocab[encoded])
                continue
            symbols = list(encoded)
            while len(symbols) > 1:
                best = None
                best_i = -1
                for i in range(len(symbols) - 1):
                    r = self.ranks.get((symbols[i], symbols[i + 1]))
                    if r is not None and (best is None or r < best):
                        best = r
                        best_i = i
                if best is None:
                    break
                symbols[best_i : best_i + 2] = [symbols[best_i] + symbols[best_i + 1]]
            for s in symbols:
                ids.append(self.vocab[s])
        return ids

    def encode(self, text, parse_special=True):
        if not parse_special:
            return self._encode_ordinary(text)
        ids = []
        i = 0
        start = 0
        n = len(text)
        while i < n:
            matched = None
            for content, sid in self.specials:
                if content and text.startswith(content, i):
                    matched = (content, sid)
                    break
            if matched is not None:
                if i > start:
                    ids.extend(self._encode_ordinary(text[start:i]))
                ids.append(matched[1])
                i += len(matched[0])
                start = i
            else:
                i += 1
        if start < n:
            ids.extend(self._encode_ordinary(text[start:]))
        return ids


CASES = [
    ("plain", False, "The capital of France is Paris."),
    ("whitespace", False, "  Hello,   world!\n\tTabbed line\r\nNext  line. It's 2026."),
    ("unicode", False, "café naïve 日本語 🚀 — combining e\u0301 and ∑∫≈"),
    ("special_tokens", True, "<|im_start|>user\nHi<|im_end|>\n<|endoftext|>"),
    ("special_disabled", False, "<|im_start|>user\nHi<|im_end|>\n"),
    ("chat_example", True, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Python function to merge two sorted linked lists.  thinking<|im_end|>\n<|im_start|>assistant\n"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-tsv", type=Path, required=True)
    args = ap.parse_args()
    tok = ReferenceTokenizer(args.tokenizer_json)
    cases = []
    for name, parse_special, text in CASES:
        ids = tok.encode(text, parse_special=parse_special)
        cases.append({"name": name, "parse_special": parse_special, "text": text, "ids": ids})
    meta = {
        "schema": 1,
        "fixture": "tokenizer_cases",
        "reference": {
            "tokenizer_json_url": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json",
            "tokenizer_json_sha256": TOKENIZER_SHA256,
            "script": "scripts/qwen4_tokenizer_reference.py",
            "note": "Independent pure-Python BPE reference over official tokenizer-compat assets (Qwen4 regex, ignore_merges=True, special-token scanning). Official tiktoken Qwen4Tokenizer was not installed locally; tokenizer-compat IDs may differ from the custom tiktoken tokenizer in control-token cases (official docs warn).",
        },
        "cases": cases,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    # TSV for std-only Rust integration test: parse_special\t0/1\ttext-hex\tids-comma
    lines = ["# name\tparse_special\ttext_utf8_hex\tids"]
    for c in cases:
        lines.append(f"{c['name']}\t{1 if c['parse_special'] else 0}\t{c['text'].encode('utf-8').hex()}\t{','.join(str(x) for x in c['ids'])}")
    args.out_tsv.write_text("\n".join(lines) + "\n")
    for c in cases:
        print(c["name"], len(c["ids"]), c["ids"][:20])


if __name__ == "__main__":
    main()
