import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from diagnose_parity import (
    DiagError,
    first_difference,
    logit_similarity,
    main,
    strip_cli_newline,
    top5_and_margin,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
DIAG_BIN = ROOT / "target" / "release" / "examples" / "parity_diag"


class DiagnoseParityUnitTest(unittest.TestCase):
    def test_strip_cli_newline_only_one(self):
        self.assertEqual(strip_cli_newline("text\n"), "text")
        self.assertEqual(strip_cli_newline("text\n\n"), "text\n")
        self.assertEqual(strip_cli_newline("text"), "text")

    def test_first_difference_token_and_length_cases(self):
        self.assertIsNone(first_difference([1, 2, 3], [1, 2, 3]))
        self.assertEqual(first_difference([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(first_difference([1, 2], [1, 2, 3]), 2)
        self.assertEqual(first_difference([1], [2]), 0)

    def test_top5_and_margin(self):
        logits = [0.1, 4.0, 4.0, -1.0, 2.0, 3.0]
        top5, margin = top5_and_margin(logits)
        self.assertEqual([item[0] for item in top5], [1, 2, 5, 4, 0])
        self.assertAlmostEqual(margin, 0.0)
        top5, margin = top5_and_margin([1.0, 5.0, 3.5, 2.0])
        self.assertEqual([item[0] for item in top5], [1, 2, 3, 0])
        self.assertAlmostEqual(margin, 1.5)
        with self.assertRaises(DiagError):
            top5_and_margin([1.0])
        with self.assertRaises(DiagError):
            top5_and_margin([1.0, float("nan")])

    def test_logit_similarity(self):
        cosine, max_abs = logit_similarity([1.0, 2.0], [1.0, 2.0])
        self.assertAlmostEqual(cosine, 1.0)
        self.assertAlmostEqual(max_abs, 0.0)
        cosine, max_abs = logit_similarity([1.0, 0.0], [0.0, 1.0])
        self.assertAlmostEqual(cosine, 0.0)
        self.assertAlmostEqual(max_abs, 1.0)
        with self.assertRaises(DiagError):
            logit_similarity([1.0], [1.0, 2.0])

    def test_parity_diag_example_cli_flags(self):
        if not DIAG_BIN.is_file():
            self.skipTest("parity_diag example binary is unavailable")
        cp = subprocess.run(
            [str(DIAG_BIN), "--help"], check=True, text=True, capture_output=True
        )
        for flag in ("--model", "--prompt-file", "--backend", "--threads",
                     "--ctx-size", "--steps", "--logits-dir"):
            self.assertIn(flag, cp.stdout)

    def test_matching_texts_error_is_recorded_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prompt = base / "prompt.txt"
            auto_text = base / "auto.txt"
            scalar_text = base / "scalar.txt"
            model = base / "model.gguf"
            out = base / "mismatch.json"
            log = base / "mismatch.log"
            prompt.write_text("prompt", encoding="utf-8")
            auto_text.write_text("same\n", encoding="utf-8")
            scalar_text.write_text("same\n", encoding="utf-8")
            model.write_bytes(b"not needed: matching check happens before replay")
            rc = main([
                "--diag-bin", str(DIAG_BIN) if DIAG_BIN.is_file() else shutil.which("python3"),
                "--model", str(model),
                "--prompt-file", str(prompt),
                "--auto-text", str(auto_text),
                "--scalar-text", str(scalar_text),
                "--output", str(out),
                "--log", str(log),
            ])
            self.assertEqual(rc, 1)
            self.assertIn("error", json.loads(out.read_text(encoding="utf-8")))
            self.assertIn("diagnostic failed", log.read_text(encoding="utf-8"))

    def test_fake_engine_replay_exercises_divergence_logits_and_reproduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prompt = base / "prompt.txt"
            auto_text = base / "auto.txt"
            scalar_text = base / "scalar.txt"
            out = base / "mismatch.json"
            log = base / "mismatch.log"
            fake = base / "fake_parity_diag"
            prompt.write_text("prompt", encoding="utf-8")
            auto_text.write_text("abC\n", encoding="utf-8")
            scalar_text.write_text("abD\n", encoding="utf-8")
            fake.write_text(
                f"""#!{sys.executable}
import argparse, json, struct
from pathlib import Path
p = argparse.ArgumentParser()
for name in ("--model", "--prompt-file", "--backend", "--threads", "--ctx-size", "--steps", "--logits-dir"):
    p.add_argument(name)
a = p.parse_args()
ids = [10, 11, 20] if a.backend == "auto" else [10, 11, 21]
text = "abC" if a.backend == "auto" else "abD"
d = Path(a.logits_dir); d.mkdir(parents=True, exist_ok=True)
steps = []
for step, tok in enumerate(ids):
    logits = [0.0] * 32
    if step < 2:
        logits[tok] = 3.0
        logits[0] = 1.0
    else:
        logits[20 if a.backend == "auto" else 21] = 4.0 if a.backend == "auto" else 4.1
        logits[21 if a.backend == "auto" else 20] = 3.9
    (d / f"step-{{step:03d}}.bin").write_bytes(b"".join(struct.pack("<f", v) for v in logits))
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:5]
    steps.append({{"step": step, "token": tok, "top5": [[i, logits[i]] for i in order],
                   "margin": logits[order[0]] - logits[order[1]]}})
print(json.dumps({{"schema": 1, "diagnostic_only": True, "backend": a.backend,
                   "threads": 2, "ctx_size": 128, "steps_requested": 8,
                   "prompt_tokens": 1, "prompt_ids": [1], "generated_ids": ids,
                   "generated_text": text, "steps": steps,
                   "logits_dir": a.logits_dir, "logits_written": True}}))
""",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            model = base / "model.gguf"
            model.write_bytes(b"not loaded by fake")
            rc = main([
                "--diag-bin", str(fake), "--model", str(model),
                "--prompt-file", str(prompt),
                "--auto-text", str(auto_text),
                "--scalar-text", str(scalar_text),
                "--threads", "2", "--ctx-size", "128", "--steps", "3", "--timeout", "30",
                "--output", str(out), "--log", str(log),
            ])
            self.assertEqual(rc, 0)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(result["reproduction"]["divergence_reproduced"])
            self.assertTrue(result["reproduction"]["auto_text_matches_actual"])
            self.assertTrue(result["reproduction"]["scalar_text_matches_actual"])
            self.assertEqual(result["mismatch"]["first_differing_generated_token_index"], 2)
            divergence = result["divergence"]
            self.assertEqual(divergence["step"], 2)
            self.assertEqual(divergence["top5"]["auto"][0][0], 20)
            self.assertEqual(divergence["top5"]["scalar"][0][0], 21)
            self.assertAlmostEqual(divergence["margin"]["auto"], 0.1, places=5)
            self.assertAlmostEqual(divergence["margin"]["scalar"], 0.2, places=5)
            self.assertAlmostEqual(divergence["max_abs"], 0.2, places=5)
            self.assertGreater(divergence["cosine"], 0.999)
            self.assertFalse(divergence["top1_match"])
            self.assertFalse(divergence["raw_logits_uploaded"])
            self.assertNotIn("REPRODUCTION WARNING", log.read_text(encoding="utf-8"))
            self.assertNotIn("step-002.bin", [path.name for path in base.iterdir()])

    @unittest.skipUnless(
        MODEL.is_file() and DIAG_BIN.is_file(),
        "local Qwen2.5 GGUF and parity_diag example binary are unavailable",
    )
    def test_local_replay_reports_non_reproduction_against_other_actual_texts(self):
        # The diagnostic uses true incremental Engine IDs/text.  If the captured
        # actual texts differ from what the local model actually generates, it
        # must clearly report that the divergence was not reproduced.
        prompt_text = "The first 100 prime numbers are 2, 3, 5, 7,"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prompt = base / "prompt.txt"
            auto_text = base / "auto.txt"
            scalar_text = base / "scalar.txt"
            out = base / "mismatch.json"
            log = base / "mismatch.log"
            prompt.write_text(prompt_text, encoding="utf-8")
            auto_text.write_text(" The optimized results are 1.5\n", encoding="utf-8")
            scalar_text.write_text(" The optimized results are the best results for\n", encoding="utf-8")
            rc = main([
                "--diag-bin", str(DIAG_BIN), "--model", str(MODEL),
                "--prompt-file", str(prompt),
                "--auto-text", str(auto_text),
                "--scalar-text", str(scalar_text),
                "--threads", "2", "--ctx-size", "2048", "--steps", "8", "--timeout", "120",
                "--output", str(out), "--log", str(log),
            ])
            self.assertEqual(rc, 0)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(result["diagnostic_only"])
            self.assertEqual(result["mismatch"]["prompt_tokens"], 21)
            self.assertEqual(
                result["engine_outputs"]["auto"]["generated_ids"],
                [220, 16, 16, 11, 220, 16, 18, 11],
            )
            self.assertEqual(result["engine_outputs"]["auto"]["generated_text"], " 11, 13,")
            self.assertFalse(result["reproduction"]["auto_text_matches_actual"])
            self.assertFalse(result["reproduction"]["scalar_text_matches_actual"])
            self.assertFalse(result["reproduction"]["divergence_reproduced"])
            self.assertTrue(result["reproduction"]["issues"])
            for key in ("auto", "scalar"):
                self.assertEqual(len(result["engine_outputs"][key]["steps"]), 8)
                for step in result["engine_outputs"][key]["steps"]:
                    self.assertEqual(len(step["top5"]), 5)
                    self.assertTrue(math.isfinite(step["margin"]))
            if result["divergence"] is not None:
                self.assertFalse(result["divergence"]["raw_logits_uploaded"])
            log_text = log.read_text(encoding="utf-8")
            self.assertIn("divergence_reproduced=False", log_text)
            self.assertIn("REPRODUCTION WARNING", log_text)
            self.assertEqual(
                sorted(path.name for path in base.iterdir()),
                ["auto.txt", "mismatch.json", "mismatch.log", "prompt.txt", "scalar.txt"],
            )


if __name__ == "__main__":
    unittest.main()
