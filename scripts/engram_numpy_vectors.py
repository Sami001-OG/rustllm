#!/usr/bin/env python3
"""Generate NumPy golden vectors for DeepSeek Engram hash multipliers.

Mirrors the pinned `inference/engram.py` compute_hash_multipliers
(deepseek-ai/DeepSeek-V4.1-Flash-1214 revision
1589ebaad349c28fa53ee02584ff0b48c1728522, engram.py sha256
11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897):

    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=multiplier_bound,
                                    size=(max_ngram_size,), dtype=np.int64)
        row = values * 2 + 1

Output: docs/deepseek/fixtures/engram_numpy_vectors.json

Run: python3 scripts/engram_numpy_vectors.py
"""

import json
from pathlib import Path

import numpy as np

MAX_LONG = int(np.iinfo(np.int64).max)

CASES = [
    # tiny fixture config (engram layer 1, n-gram 3, compressed vocab 40)
    {"name": "tiny_fixture", "layer_ids": [1], "max_ngram_size": 3, "compressed_vocab_size": 40},
    # real config shape (engram layers 1 and 14, n-gram 4, 16M vocab)
    {"name": "real_shape", "layer_ids": [1, 14], "max_ngram_size": 4, "compressed_vocab_size": 16_000_000},
    # 32-bit Lemire path near the rng == 0xFFFFFFFE boundary
    {"name": "vocab_1g_32bit_path", "layer_ids": [2], "max_ngram_size": 4, "compressed_vocab_size": 1_073_741_824},
    # 32-bit Lemire path, several layers
    {"name": "vocab_2g_32bit_path", "layer_ids": [0, 7, 33], "max_ngram_size": 3, "compressed_vocab_size": 2_000_000_000},
    # 64-bit Lemire path, 5-gram layers
    {"name": "vocab_123m_64bit_path", "layer_ids": [3, 40], "max_ngram_size": 5, "compressed_vocab_size": 123_456_789},
    # bound clamps to 1 -> high == 1 -> rng == 0 (all values zero)
    {"name": "rng_zero_bound_one", "layer_ids": [5], "max_ngram_size": 2, "compressed_vocab_size": 4_000_000_000_000_000_000},
    # vocab 1 -> largest possible bound
    {"name": "vocab_one_max_bound", "layer_ids": [9], "max_ngram_size": 4, "compressed_vocab_size": 1},
    # seed 10007 * 1_000_000 > 2^32 (multi-word SeedSequence entropy)
    {"name": "multiword_seed", "layer_ids": [1_000_000], "max_ngram_size": 2, "compressed_vocab_size": 16_000_000},
]


def compute(case):
    bound = max(1, (MAX_LONG // case["compressed_vocab_size"]) // 2)
    values = []
    multipliers = []
    for layer_id in case["layer_ids"]:
        gen = np.random.default_rng(10007 * layer_id)
        vals = gen.integers(
            low=0, high=bound, size=(case["max_ngram_size"],), dtype=np.int64
        )
        values.extend(int(v) for v in vals)
        multipliers.extend(int(v) * 2 + 1 for v in vals)
    return bound, values, multipliers


def main():
    out = {
        "description": "NumPy PCG64 golden vectors for DeepSeek Engram hash multipliers (pinned engram.py compute_hash_multipliers)",
        "engram_py_sha256": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
        "numpy_version": np.__version__,
        "formula": "bound = max(1, (i64::MAX // compressed_vocab_size) // 2); np.random.default_rng(10007 * layer).integers(0, bound, (max_ngram_size,), dtype=np.int64) * 2 + 1",
        "cases": [],
    }
    for case in CASES:
        bound, values, multipliers = compute(case)
        out["cases"].append({
            **case,
            "bound": bound,
            "values": values,
            "multipliers": multipliers,
        })
    dest = Path(__file__).resolve().parent.parent / "docs" / "deepseek" / "fixtures" / "engram_numpy_vectors.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {dest} ({len(out['cases'])} cases, numpy {np.__version__})")


if __name__ == "__main__":
    main()
