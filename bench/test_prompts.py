import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from prompts import (
    DECODE_TOKENS_CHOICES,
    DEFAULT_DECODE_TOKENS,
    DEFAULT_PROMPT_TOKENS,
    ORIGINAL_PROMPT,
    PROMPT_CORPUS,
    PROMPT_TOKENS_CHOICES,
    context_size,
    main,
    parity_prompt_for_tokens,
    parity_prompt_tokens,
    prompt_for_tokens,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
RUSTLLM = ROOT / "target" / "release" / "rustllm"


class PromptSuiteTest(unittest.TestCase):
    def test_default_is_original_prompt(self):
        self.assertEqual(DEFAULT_PROMPT_TOKENS, 21)
        self.assertEqual(prompt_for_tokens(DEFAULT_PROMPT_TOKENS), ORIGINAL_PROMPT)

    def test_supported_prompts_are_deterministic_and_nonempty(self):
        for tokens in PROMPT_TOKENS_CHOICES:
            prompt = prompt_for_tokens(tokens)
            self.assertTrue(prompt)
            self.assertEqual(prompt, prompt_for_tokens(tokens))
            self.assertEqual(len(prompt_for_tokens(tokens)), len(prompt))
            self.assertGreaterEqual(len(prompt), tokens)
        with self.assertRaises(ValueError):
            prompt_for_tokens(64)
        with self.assertRaises(ValueError):
            prompt_for_tokens(True)

    def test_parity_prompt_full_512_and_limited_only_2048(self):
        expected = {21: 21, 32: 32, 128: 128, 512: 512, 2048: 128}
        for tokens, parity_tokens in expected.items():
            self.assertEqual(parity_prompt_tokens(tokens), parity_tokens)
            parity = parity_prompt_for_tokens(tokens)
            self.assertTrue(prompt_for_tokens(tokens).startswith(parity))
        self.assertEqual(parity_prompt_for_tokens(21), ORIGINAL_PROMPT)
        self.assertEqual(parity_prompt_for_tokens(512), prompt_for_tokens(512))

    def test_128_prefix_parity_regression_and_2048_limit(self):
        # prompt_tokens=128 keeps the exact historical 128-token prefix prompt.
        prefix_128 = PROMPT_CORPUS[:415]
        self.assertEqual(parity_prompt_tokens(128), 128)
        self.assertEqual(parity_prompt_for_tokens(128), prefix_128)
        self.assertEqual(parity_prompt_for_tokens(128), prompt_for_tokens(128))
        self.assertEqual(len(prefix_128), 415)
        # 2048 is the only explicit limited-parity choice and keeps that same prefix.
        self.assertEqual(parity_prompt_tokens(2048), 128)
        self.assertEqual(parity_prompt_for_tokens(2048), prefix_128)
        self.assertTrue(prompt_for_tokens(2048).startswith(prefix_128))

    def test_context_size_covers_decode_and_cli_smoke(self):
        self.assertEqual(context_size(21, 16), 2048)
        self.assertEqual(context_size(512, 256), 2048)
        self.assertEqual(context_size(2048, 16), 2304)
        self.assertEqual(context_size(2048, 256), 2560)
        for p in PROMPT_TOKENS_CHOICES:
            for d in DECODE_TOKENS_CHOICES:
                ctx = context_size(p, d)
                # rustllm-bench uses -n target+1 and CLI smoke uses -n 8.
                self.assertGreaterEqual(ctx, p + d + 1)
                self.assertGreaterEqual(ctx, p + 8)
        with self.assertRaises(ValueError):
            context_size(0, 16)
        with self.assertRaises(ValueError):
            context_size(21, 0)

    def test_cli_writes_prompt_parity_and_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = base / "prompt.txt"
            parity = base / "parity.txt"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([
                    "--tokens", "512", "--decode-tokens", "128",
                    "--output", str(out), "--parity-output", str(parity), "--env",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(out.read_text(encoding="utf-8"), prompt_for_tokens(512))
            self.assertEqual(parity.read_text(encoding="utf-8"), prompt_for_tokens(512))
            self.assertEqual(parity.read_text(encoding="utf-8"), out.read_text(encoding="utf-8"))
            self.assertIn("CTX_SIZE=2048", buf.getvalue().splitlines())
            self.assertIn("PARITY_PROMPT_TOKENS=512", buf.getvalue().splitlines())
            # main prints env lines only for the workflow; make sure the defaults are valid.
            self.assertEqual(DEFAULT_DECODE_TOKENS, 16)

    def test_cli_env_reports_explicit_2048_parity_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = base / "prompt.txt"
            parity = base / "parity.txt"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([
                    "--tokens", "2048", "--decode-tokens", "64",
                    "--output", str(out), "--parity-output", str(parity), "--env",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(out.read_text(encoding="utf-8"), prompt_for_tokens(2048))
            self.assertEqual(parity.read_text(encoding="utf-8"), parity_prompt_for_tokens(2048))
            self.assertIn("CTX_SIZE=2304", buf.getvalue().splitlines())
            self.assertIn("PARITY_PROMPT_TOKENS=128", buf.getvalue().splitlines())

    @unittest.skipUnless(
        MODEL.is_file() and RUSTLLM.is_file() and shutil.which("llama-tokenize"),
        "local Qwen2.5 GGUF and tokenizer binaries are unavailable",
    )
    def test_local_tokenizers_match_verified_lengths(self):
        def rust_ids(path):
            cp = subprocess.run(
                [str(RUSTLLM), "tokenize", "-m", str(MODEL),
                 "--prompt-file", str(path), "--ids-only"],
                check=True, text=True, capture_output=True,
            )
            return json.loads(cp.stdout.strip().splitlines()[-1])

        def llama_ids(path):
            cp = subprocess.run(
                ["llama-tokenize", "-m", str(MODEL), "-f", str(path),
                 "--ids", "--no-escape", "--log-disable"],
                check=True, text=True, capture_output=True,
            )
            match = re.search(r"\[[^\]]*\]", cp.stdout, re.S)
            self.assertIsNotNone(match)
            return json.loads(match.group(0))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for tokens in PROMPT_TOKENS_CHOICES:
                for label, text, expected in (
                    ("selected", prompt_for_tokens(tokens), tokens),
                    ("parity", parity_prompt_for_tokens(tokens), parity_prompt_tokens(tokens)),
                ):
                    path = base / f"{label}-{tokens}.txt"
                    path.write_text(text, encoding="utf-8")
                    ours = rust_ids(path)
                    theirs = llama_ids(path)
                    self.assertEqual(len(ours), expected, f"{label} {tokens}")
                    self.assertEqual(ours, theirs, f"{label} {tokens}")


if __name__ == "__main__":
    unittest.main()
