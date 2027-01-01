import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "docs/qwen4/fixtures/tokenizer_official_cases.json"
TSV = ROOT / "docs/qwen4/fixtures/tokenizer_official_cases.tsv"
EXPECTED_README_EXAMPLE = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
    248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
    11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
]


class Qwen4OfficialTokenizerCasesTest(unittest.TestCase):
    def test_fixture_structure_readme_example_and_tsv_consistency(self):
        data = json.loads(FIX.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], 1)
        self.assertEqual(data["reference"]["revision"], "c93e56b88723044caa5fb44d752795e41f7a0cc8")
        self.assertEqual(len(data["raw_cases"]), 8)
        self.assertEqual(len(data["chat_cases"]), 4)
        readme = next(c for c in data["chat_cases"] if c["name"] == "readme_example")
        self.assertEqual(readme["ids"], EXPECTED_README_EXAMPLE)
        self.assertEqual(len(readme["segments"]), 8)
        self.assertEqual(sum(len(s["ids"]) for s in readme["segments"]), len(readme["ids"]))
        rows = [l for l in TSV.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
        self.assertEqual(sum(1 for r in rows if r.startswith("raw\t")), 8)
        self.assertEqual(sum(1 for r in rows if r.startswith("segment\t")), 36)
        self.assertEqual(sum(1 for r in rows if r.startswith("chat\t")), 4)
        # Verify TSV hex text and ids match the JSON fixture.
        expected = {}
        for c in data["raw_cases"]:
            expected[("raw", c["name"])] = (c["text"].encode().hex(), c["ids"])
        for c in data["chat_cases"]:
            for i, s in enumerate(c["segments"]):
                expected[("segment", f"{c['name']}_{i}")] = (s["text"].encode().hex(), s["ids"])
        for row in rows:
            cols = row.split("\t")
            if cols[0] == "chat":
                self.assertEqual(len(cols), 6)
                continue
            kind, name, _allow, hex_text, ids = cols
            self.assertEqual((hex_text, [int(x) for x in ids.split(",")]), expected[(kind, name)])


if __name__ == "__main__":
    unittest.main()
