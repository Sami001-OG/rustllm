#!/usr/bin/env python3
"""Tests for the independent Qwen4 reference fixture generator (Q03)."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import qwen4_reference_fixtures as q

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "docs/qwen4/fixtures"
NAMES = ("gdn", "qsa", "gated_residual", "ple", "moe", "model")


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def assert_allclose(test, a, b, atol=1e-4, msg=""):
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    test.assertEqual(aa.shape, bb.shape, msg)
    diff = float(np.max(np.abs(aa - bb))) if aa.size else 0.0
    test.assertLessEqual(diff, atol, f"{msg}: max_abs={diff}")


class ReferenceFixtureTests(unittest.TestCase):
    def test_generator_reproduces_committed_fixtures_exactly(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            info = q.generate_all(out)
            for name in NAMES:
                self.assertIn(name, info)
                generated = (out / f"{name}.json").read_bytes()
                committed = (FIXTURES / f"{name}.json").read_bytes()
                self.assertEqual(generated, committed, f"{name} differs from committed fixture")

    def test_provenance_seed_shapes_and_tolerance(self):
        manifest = json.loads((ROOT / "docs/qwen4/manifest.json").read_text())
        self.assertEqual(
            q.TRANSFORMERS_REVISION,
            manifest["references"]["transformers"]["revision"],
        )
        self.assertEqual(
            q.MODELING_SHA256,
            manifest["references"]["transformers"]["modeling_sha256"],
        )
        self.assertEqual(
            q.CONFIGURATION_SHA256,
            manifest["references"]["transformers"]["configuration_sha256"],
        )
        for name in NAMES:
            d = load(name)
            self.assertEqual(d["fixture"], name)
            self.assertEqual(d["source"]["revision"], q.TRANSFORMERS_REVISION)
            self.assertEqual(
                d["source"]["files"]["src/transformers/models/qwen4_moe/modeling_qwen4_moe.py"],
                q.MODELING_SHA256,
            )
            self.assertEqual(
                d["source"]["files"]["src/transformers/masking_utils.py"],
                q.MASKING_SHA256,
            )
            self.assertIn("seed", d["generator"])
            self.assertIsInstance(d["generator"]["seed"], int)
            self.assertEqual(d["tolerance"]["reference_dtype"], "float32")
            self.assertEqual(d["tolerance"]["fp32_max_abs"], 1e-4)
            self.assertEqual(d["tolerance"]["fp32_cosine_min"], 0.9999)
            self.assertIn("BF16", d["tolerance"]["note"])
            self.assertIn("quantized", d["tolerance"]["note"])
            self.assertTrue(d["shapes"])
            self.assertTrue(d["config"])

    def test_all_floats_are_finite(self):
        def walk(x):
            if isinstance(x, float):
                self.assertTrue(math.isfinite(x), "non-finite float in fixture")
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
        for name in NAMES:
            walk(load(name))

    def test_gdn_prefix_continuation_reset_and_chunk_crosscheck(self):
        d = load("gdn")
        chk = d["checks"]
        self.assertLess(chk["prefix_continuation_output_max_abs"], 1e-4)
        self.assertLess(chk["prefix_continuation_state_max_abs"], 1e-4)
        self.assertLess(chk["chunk_vs_recurrent_output_max_abs"], 2e-4)
        self.assertLess(chk["chunk_vs_recurrent_state_max_abs"], 2e-4)
        self.assertEqual(chk["reset_matches_fresh_output"], 0.0)
        self.assertTrue(chk["reset_state_is_independent_of_prefix"])
        exp = d["expected"]
        for key in ("prefix", "continuation", "reset_single_token"):
            for field in (
                "conv_output", "beta", "g", "query", "key", "value",
                "core_attn_output", "normed_output", "output",
                "recurrent_state", "conv_state",
            ):
                self.assertIn(field, exp[key], f"{key}.{field}")
        # Reset output is deterministic fresh single-token output; continuation differs.
        reset_out = np.asarray(exp["reset_single_token"]["output"])
        cont_out = np.asarray(exp["continuation"]["output"])
        self.assertGreater(float(np.max(np.abs(reset_out - cont_out))), 1e-4)
        # Full concatenation last row matches the independent continuation.
        full_out = np.asarray(exp["full_prefix_plus_continuation"]["output"])
        assert_allclose(self, full_out[:, -1:, :], cont_out, 1e-4, "gdn full vs continuation")
        self.assertEqual(
            np.asarray(exp["prefix"]["conv_state"]).shape, (1, 3, 32)
        )
        self.assertEqual(
            np.asarray(exp["prefix"]["recurrent_state"]).shape, (1, 4, 4, 4)
        )

    def test_qsa_compression_boundary_and_continuation(self):
        d = load("qsa")
        chk = d["checks"]
        self.assertEqual(chk["compression_group_size"], 4)
        self.assertEqual(chk["token_budget"], 4)
        self.assertLess(chk["max_row_diff_prefix_limited_vs_full"], 1e-4)
        self.assertGreater(chk["min_positive_group_score_gap"], 1e-5)
        self.assertTrue(chk["selected_indices_in_causal_range"])
        self.assertTrue(chk["every_query_selects_itself"])
        full = d["expected"]["full"]
        sel = np.asarray(full["selected_indices"])[0]
        T = sel.shape[0]
        self.assertEqual(sel.shape[1], 7)  # budget 4 + tail 3
        for t in range(T):
            valid = [int(x) for x in sel[t] if x >= 0]
            self.assertIn(t, valid)
            self.assertTrue(all(x <= t for x in valid))
        # Structural boundary expectations from the pinned algorithm:
        # token 3 ends the first complete group and selects exactly tokens 0..3;
        # token 7 ends the second complete group and selects exactly 4..7;
        # token 11 ends the third complete group and selects exactly 8..11.
        for t, expected in [(3, [0, 1, 2, 3]), (7, [4, 5, 6, 7]), (11, [8, 9, 10, 11])]:
            valid = sorted(int(x) for x in sel[t] if x >= 0)
            self.assertEqual(valid, expected, f"position {t}")
        # Boundary/continuation keys exist before and after a group boundary.
        bounds = d["expected"]["group_boundaries"]
        for pos in ("3", "4", "7", "8", "11", "12"):
            self.assertIn(pos, bounds)
            self.assertTrue(bounds[pos]["selected_indices"])
        cont = d["expected"]["continuation"]
        for key in (
            "prefix_len_10_plus_token_10",
            "prefix_len_11_plus_token_11",
            "prefix_len_12_plus_token_12",
        ):
            self.assertIn(key, cont)
            self.assertTrue(cont[key]["selected_indices"])
        # A tail token beyond a group boundary has more selected positions than a full-group boundary.
        full_group_count = sum(1 for x in sel[11] if x >= 0)
        tail_count = sum(1 for x in sel[12] if x >= 0)
        self.assertEqual(full_group_count, 4)
        self.assertGreater(tail_count, full_group_count)
        # Generated K/V q shapes and exact-no-future placement.
        self.assertEqual(np.asarray(full["query_rope"]).shape, (1, 2, 13, 8))
        self.assertEqual(np.asarray(full["key_rope"]).shape, (1, 1, 13, 8))
        self.assertEqual(np.asarray(full["block_output"]).shape, (1, 13, 8))


    def test_qwen4_model_composite_fixture(self):
        d = load("model")
        cfg = d["config"]
        self.assertEqual(cfg["n_layers"], 2)
        self.assertEqual(cfg["recurrent_layers"], [True, False])
        self.assertEqual(cfg["ple_layers"], [1])
        self.assertEqual(cfg["hc_count"] * cfg["n_embd"], cfg["hc_dim"])
        self.assertEqual(len(cfg["ple_multipliers"]), cfg["ngram_size"])
        chk = d["checks"]
        self.assertLess(chk["prefix_vs_full_layer_outputs_max_abs"], 1e-4)
        self.assertLess(chk["prefix_vs_full_final_hidden_max_abs"], 1e-4)
        self.assertLess(chk["prefix_vs_full_logits_max_abs"], 1e-4)
        self.assertTrue(chk["prefix_greedy_matches_full"])
        self.assertGreater(chk["router_min_positive_probability_gap"], 1e-5)
        for branch in ("full", "prefix"):
            exp = d["expected"][branch]
            T = np.asarray(exp["logits"]).shape[1]
            self.assertEqual(np.asarray(exp["logits"]).shape, (1, T, cfg["n_vocab"]))
            self.assertEqual(np.asarray(exp["layer_outputs"]).shape, (2, 1, T, cfg["hc_dim"]))
            greedy = np.asarray(exp["greedy_tokens"])
            self.assertTrue(np.array_equal(greedy, np.argmax(np.asarray(exp["logits"]), axis=-1)))
        tokens = np.asarray(d["inputs"]["tokens_full"])[0].tolist()
        self.assertIn(cfg["ple_eos_token_id"], tokens)
        self.assertEqual(d["inputs"]["prefix_length"], 5)
        self.assertEqual(tokens, d["inputs"]["tokens_prefix"][0] + [x[0] for x in d["inputs"]["continuation_tokens"]])

    def test_gated_residual_two_block_joins(self):
        d = load("gated_residual")
        exp = d["expected"]
        hc = d["config"]["hc_count"]
        H = d["config"]["hidden_size"]
        hyper0 = np.asarray(d["inputs"]["hyper_input"], dtype=np.float64)
        self.assertEqual(hyper0.shape[-1], hc * H)
        # Recompute both joins directly from stored expected fields.
        for blk, hyper_in, hyper_out in [
            ("attn", hyper0, "hyper_after_attn_join"),
            ("mlp", np.asarray(exp["hyper_after_attn_join"], dtype=np.float64), "hyper_after_mlp_join"),
        ]:
            block_out = np.asarray(exp[f"{blk}_block_output"], dtype=np.float64)
            inj = np.asarray(exp[f"{blk}_hyper_connection"]["injection_weights"], dtype=np.float64)
            rhs = hyper_in + (block_out[:, :, None, :] * inj[:, :, :, None]).reshape(block_out.shape[0], block_out.shape[1], hc * H)
            assert_allclose(self, exp[hyper_out], rhs, 1e-5, f"HC {blk} join")
        final = np.asarray(exp["final_output"], dtype=np.float64)
        assert_allclose(self, final, exp["final_mixer"]["mixed_input"], 1e-6, "final mixer output")
        self.assertIsNone(exp["final_mixer"]["injection_weights"])
        self.assertEqual(final.shape, (1, 3, H))

    def test_ple_ngram_ids_match_literal_hash_and_reset(self):
        d = load("ple")
        cfg = d["config"]
        eos = cfg["eos_token_id"]
        mult = cfg["layer_multipliers"]
        sizes = cfg["head_vocab_sizes"]
        offsets = cfg["head_offsets"]
        hpng = cfg["heads_per_ngram"]
        tokens = d["inputs"]["prefix_tokens"][0]
        hist = [eos, eos] + list(tokens)
        got = d["expected"]["prefix"]["ngram_ids"][0]

        def shifted_at(pos, shift):
            if shift == 0:
                return hist[pos]
            prev_eos = max([p for p in range(pos) if hist[p] == eos], default=-1)
            if pos - (prev_eos + 1) < shift:
                return eos
            return hist[pos - shift]

        for idx, tok in enumerate(tokens):
            pos = 2 + idx
            shifted = [shifted_at(pos, s) for s in range(cfg["ngram_size"])]
            row = []
            for n in range(2, cfg["ngram_size"] + 1):
                mix = shifted[0] * mult[0]
                for p in range(1, n):
                    mix ^= shifted[p] * mult[p]
                for h in range((n - 2) * hpng, (n - 1) * hpng):
                    row.append(mix % sizes[h] + offsets[h])
            self.assertEqual(got[idx], row, f"PLE token {idx} ngram ids")
        # EOS at prefix index 2 resets following context; index 3 (history pos 5) is [7, EOS, EOS].
        stored_shifted = d["expected"]["prefix"]["shifted_tokens"]
        self.assertEqual([stored_shifted[s][0][5] for s in range(3)], [7, eos, eos])
        chk = d["checks"]
        self.assertLess(chk["prefix_continuation_output_max_abs"], 1e-4)
        self.assertTrue(chk["prefix_continuation_ngram_ids_equal"])
        self.assertEqual(chk["short_conv_dilation"], cfg["ngram_size"])
        self.assertEqual(chk["short_conv_state_len"], (cfg["ple_conv_kernel_size"] - 1) * cfg["ngram_size"])
        self.assertGreater(chk["reset_output_differs_from_continuation"], 1e-4)
        self.assertEqual(
            np.asarray(d["table"]).shape,
            (cfg["padded_ngram_vocab_size"], cfg["head_dim_per_ngram"]),
        )
        # Continuation uses the last context tokens; reset uses EOS context.
        self.assertEqual(d["expected"]["continuation"]["token_history"][0], [8, 9, 10])
        self.assertEqual(d["expected"]["reset_single_token"]["token_history"][0], [eos, eos, 10])

    def test_causal_conv_stream_matches_direct_definition(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((2, 5, 3)).astype(np.float32)
        w = rng.standard_normal((3, 4)).astype(np.float32)
        for d in (1, 3):
            # Full sequence from zero state.
            got, state = q._causal_conv_stream(x, w, dilation=d, activation="silu")
            direct = np.zeros_like(x)
            for b in range(2):
                for t in range(5):
                    for c in range(3):
                        acc = np.float32(0.0)
                        for j in range(4):
                            idx = t - (4 - 1 - j) * d
                            if idx >= 0:
                                acc += w[c, j] * x[b, idx, c]
                        direct[b, t, c] = np.float32(acc / (np.float32(1.0) + np.exp(-acc)))
            assert_allclose(self, got, direct, 1e-6, f"conv full d={d}")
            # State after first 4 tokens + a single-token continuation equals the full run.
            pref, pref_state = q._causal_conv_stream(x[:, :4, :], w, dilation=d, activation="silu")
            last, _ = q._causal_conv_stream(
                x[:, 4:5, :], w, dilation=d, activation="silu", initial_state=pref_state
            )
            assert_allclose(self, last, got[:, 4:5, :], 1e-6, f"conv continuation d={d}")

    def test_rms_norm_zero_centered_and_grouped_definition(self):
        x = np.array([[1.0, -2.0, 3.0, -4.0, 0.5, 2.5]], dtype=np.float32)
        w = np.array([0.1, -0.2, 0.3, -0.1, 0.2, 0.05], dtype=np.float32)
        y = q._rms_norm(x, w, eps=1e-6, group_size=3)
        groups = x.reshape(1, 2, 3)
        var = np.mean(groups * groups, axis=-1, keepdims=True, dtype=np.float32)
        expected = (groups / np.sqrt(var + np.float32(1e-6))).reshape(x.shape) * (np.float32(1.0) + w)
        assert_allclose(self, y, expected, 1e-6, "grouped zero-centered RMSNorm")

    def test_moe_outputs_router_and_shared_gate(self):
        d = load("moe")
        exp = d["expected"]
        chk = d["checks"]
        self.assertGreater(chk["min_positive_router_probability_gap"], 1e-5)
        sel = np.asarray(exp["selected_experts"])
        weights = np.asarray(exp["routing_weights"], dtype=np.float64)
        self.assertEqual(sel.shape, (3, 2))
        self.assertTrue(np.all(np.diff(np.sort(sel, axis=1), axis=1) > 0), "duplicate expert in one token")
        assert_allclose(self, weights.sum(axis=1), [1.0, 1.0, 1.0], 1e-6, "topk renormalization")
        out = np.asarray(exp["output"], dtype=np.float64)
        rhs = np.asarray(exp["expert_output"], dtype=np.float64) + np.asarray(exp["shared_gated_output"], dtype=np.float64)
        assert_allclose(self, out.reshape(3, 8), rhs, 1e-6, "MoE output sum")
        gate = np.asarray(exp["shared_gate"], dtype=np.float64)
        self.assertTrue(np.all(gate > 0) and np.all(gate < 1))
        assert_allclose(self, exp["shared_gated_output"], gate * np.asarray(exp["shared_output"]), 1e-6, "shared gate")


if __name__ == "__main__":
    unittest.main()
