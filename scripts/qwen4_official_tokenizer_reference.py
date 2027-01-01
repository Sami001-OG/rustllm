#!/usr/bin/env python3
"""Independent reference for the official Qwen4 tiktoken tokenizer.

Loads only the official small tokenizer assets from a pinned Qwen/Qwen4-35B-A3B
revision (tiktoken.model, tokenizer_config.json, encoding_qwen4.py) and
re-implements the tiktoken byte-pair encoder in pure Python (no tiktoken or
transformers installation required). Uses the official pure-Python
Qwen4ChatEncoder from encoding_qwen4.py for chat-segment rendering.

The generated fixture covers raw text/special-token encoding and per-segment
chat protocol tokenization; it is NOT a real Qwen4 model execution and does not
download model weights.

Run (after fetching the pinned assets into OFFICIAL_DIR):
  python3 scripts/qwen4_official_tokenizer_reference.py --official-dir OFFICIAL_DIR \
      --out-json docs/qwen4/fixtures/tokenizer_official_cases.json \
      --out-tsv docs/qwen4/fixtures/tokenizer_official_cases.tsv
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_tokenizer_reference as compat

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
KNOWN_ASSETS = {
    "tiktoken.model": 4827458,
    "tokenizer_config.json": 7334,
    "encoding_qwen4.py": 32745,
}

RAW_CASES = [
    ("plain", False, "The capital of France is Paris."),
    ("whitespace", False, "  Hello,   world!\n\tTabbed line\r\nNext  line. It's 2026."),
    ("unicode", False, "café naïve 日本語 🚀 — combining e\u0301 and ∑∫≈"),
    ("special_tokens", True, "<|im_start|>user\nHi<|im_end|>\n<|endoftext|>"),
    ("special_disabled", False, "<|im_start|>user\nHi<|im_end|>\n"),
    ("crlf_tabs", False, "line1\r\n\tline2  \r\n\r\nend"),
    ("chat_example_raw", True, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Python function to merge two sorted linked lists. <think" + "><|im_end|>\n<|im_start|>assistant\n<think" + ">"),
    ("reserved_special", True, "<|reserved_token_249000|> and <|im_start|>"),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OfficialReferenceTokenizer(compat.ReferenceTokenizer):
    """Pure-Python tiktoken-compatible encoder over tiktoken.model."""

    def __init__(self, official_dir: Path):
        cfg = json.loads((official_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.ranks: dict[bytes, int] = {}
        self.rank_to_bytes: dict[int, bytes] = {}
        for line in (official_dir / "tiktoken.model").read_text(encoding="utf-8").splitlines():
            b64, rank = line.rsplit(" ", 1)
            raw = base64.b64decode(b64)
            rid = int(rank)
            self.ranks[raw] = rid
            self.rank_to_bytes[rid] = raw
        known = {
            int(k): v["content"] for k, v in cfg.get("added_tokens_decoder", {}).items()
        }
        first_special = len(self.ranks)
        vocab_size = first_special + 276
        if vocab_size != 248320:
            raise ValueError(f"unexpected Qwen4 vocab size {vocab_size}")
        special_to_id: dict[str, int] = {}
        for token_id in range(first_special, vocab_size):
            special_to_id[known.get(token_id, f"<|reserved_token_{token_id}|>")] = token_id
        self.special_to_id = special_to_id
        self.specials = sorted(special_to_id.items(), key=lambda kv: (-len(kv[0]), kv[1]))
        self.byte_encoder = compat.bytes_to_unicode()

    def _bpe_piece(self, piece: str) -> list[int]:
        symbols = [bytes([b]) for b in piece.encode("utf-8")]
        while len(symbols) > 1:
            best = None
            best_i = -1
            for i in range(len(symbols) - 1):
                rank = self.ranks.get(symbols[i] + symbols[i + 1])
                if rank is not None and (best is None or rank < best):
                    best = rank
                    best_i = i
            if best is None:
                break
            symbols[best_i : best_i + 2] = [symbols[best_i] + symbols[best_i + 1]]
        try:
            return [self.ranks[s] for s in symbols]
        except KeyError as exc:
            raise ValueError(f"byte piece not in tiktoken.model: {exc}") from exc

    def _ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self.pretokenize(text):
            if piece:
                ids.extend(self._bpe_piece(piece))
        return ids

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not allow_special:
            return self._ordinary(text)
        out: list[int] = []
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
                    out.extend(self._ordinary(text[start:i]))
                out.append(matched[1])
                i += len(matched[0])
                start = i
            else:
                i += 1
        if start < n:
            out.extend(self._ordinary(text[start:]))
        return out

    def decode(self, token_ids, **kwargs) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        raw = b"".join(self.rank_to_bytes.get(int(i), b"") for i in token_ids)
        return raw.decode("utf-8", "replace")


def _load_chat_encoder(official_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "encoding_qwen4", official_dir / "encoding_qwen4.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def build_cases(official_dir: Path) -> dict:
    tok = OfficialReferenceTokenizer(official_dir)
    enc_mod = _load_chat_encoder(official_dir)
    raw_cases = []
    for name, parse_special, text in RAW_CASES:
        ids = tok.tokenize_segment(text, allow_special=parse_special)
        raw_cases.append(
            {"name": name, "parse_special": parse_special, "text": text, "ids": ids}
        )
    # Official README-tokenizer.md independent expected prefix example.
    readme_content = (
        "Write a Python function to merge two sorted linked lists. " + "<think" + ">"
    )
    readme_messages = [{"role": "user", "content": readme_content}]
    readme_expected = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
        11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    ]
    chat_specs = [
        (
            "readme_example",
            readme_messages,
            {"add_generation_prompt": True, "reasoning_effort": "high", "preserve_thinking": True},
            readme_expected,
        ),
        (
            "simple_user_high",
            [{"role": "user", "content": "The capital of France is"}],
            {"add_generation_prompt": True},
            None,
        ),
        (
            "system_user_off",
            [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Say hi."},
            ],
            {"add_generation_prompt": True, "reasoning_effort": "off"},
            None,
        ),
        (
            "special_in_data",
            [{"role": "user", "content": "literal <|im_start|> and <|im_end|> tokens"}],
            {"add_generation_prompt": True, "reasoning_effort": "high"},
            None,
        ),
    ]
    chat_cases = []
    for name, messages, kwargs, expected in chat_specs:
        encoder = enc_mod.Qwen4ChatEncoder(tok)
        segments = encoder.encode(messages, tools=[], **kwargs)
        ids = encoder.to_tokens(segments)
        if name == "readme_example":
            if ids != expected:
                raise AssertionError(f"README example mismatch: {ids} != {expected}")
        chat_cases.append(
            {
                "name": name,
                "messages": messages,
                "kwargs": kwargs,
                "segments": [
                    {
                        "text": s.text,
                        "allow_special": s.allow_special,
                        "trainable": s.trainable,
                        "tag": s.tag,
                        "ids": tok.tokenize_segment(s.text, allow_special=s.allow_special),
                    }
                    for s in segments
                ],
                "rendered": "".join(s.text for s in segments),
                "ids": ids,
            }
        )
    return {
        "schema": 1,
        "fixture": "tokenizer_official_cases",
        "reference": {
            "revision": REVISION,
            "assets": {
                "tiktoken.model": {
                    "url": f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/tiktoken.model",
                    "sha256": _sha256(official_dir / "tiktoken.model"),
                },
                "tokenizer_config.json": {
                    "url": f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/tokenizer_config.json",
                    "sha256": _sha256(official_dir / "tokenizer_config.json"),
                },
                "encoding_qwen4.py": {
                    "url": f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/encoding_qwen4.py",
                    "sha256": _sha256(official_dir / "encoding_qwen4.py"),
                },
            },
            "note": "Pure-Python tiktoken.model BPE + official Qwen4ChatEncoder segments; no tiktoken/transformers package installed locally. README-tokenizer.md example prefix reproduced exactly; no model weights executed.",
        },
        "raw_cases": raw_cases,
        "chat_cases": chat_cases,
    }


def write_tsv(cases: dict, path: Path) -> None:
    lines = [
        "# kind\tcase\tparse_or_allow_special\thex_text\tids",
    ]
    for case in cases["raw_cases"]:
        lines.append(
            "raw\t{}\t{}\t{}\t{}".format(
                case["name"],
                int(case["parse_special"]),
                case["text"].encode("utf-8").hex(),
                ",".join(map(str, case["ids"])),
            )
        )
    for chat in cases["chat_cases"]:
        for idx, seg in enumerate(chat["segments"]):
            lines.append(
                "segment\t{}_{}\t{}\t{}\t{}".format(
                    chat["name"],
                    idx,
                    int(seg["allow_special"]),
                    seg["text"].encode("utf-8").hex(),
                    ",".join(map(str, seg["ids"])),
                )
            )
        system = next(
            (m["content"] for m in chat["messages"] if m.get("role") == "system"), None
        )
        prompt = next(m["content"] for m in chat["messages"] if m.get("role") == "user")
        effort = chat["kwargs"].get("reasoning_effort") or "high"
        lines.append(
            "chat\t{}\t{}\t{}\t{}\t{}".format(
                chat["name"],
                effort,
                "" if system is None else system.encode("utf-8").hex(),
                prompt.encode("utf-8").hex(),
                ",".join(map(str, chat["ids"])),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-tsv", type=Path, required=True)
    args = ap.parse_args()
    for name, expected_size in KNOWN_ASSETS.items():
        path = args.official_dir / name
        if not path.is_file():
            raise SystemExit(f"missing official asset {path}")
        if path.stat().st_size != expected_size:
            raise SystemExit(
                f"{name} size {path.stat().st_size} != pinned {expected_size}"
            )
    cases = build_cases(args.official_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_tsv(cases, args.out_tsv)
    print(f"wrote {args.out_json} and {args.out_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
