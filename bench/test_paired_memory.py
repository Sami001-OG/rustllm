import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import memory_limit as ml
import paired_memory as pm
from test_memory_limit import make_llama_run_payload


class PolicyStatsAndMathTest(unittest.TestCase):
    def test_parse_policy_stats_line(self):
        line = (
            "moe page policy: enabled=true budget_bytes=1048576 accesses=12 releases=3 "
            "retained_experts=5 evicted_experts=4 discard_ranges=7 discard_bytes=28672 "
            "shared_edge_pages=2 shared_edge_bytes=8192\n"
        )
        parsed = pm.parse_policy_stats(line)
        self.assertEqual(parsed["enabled"], True)
        self.assertEqual(parsed["budget_bytes"], 1048576)
        self.assertEqual(parsed["accesses"], 12)
        self.assertEqual(parsed["discard_bytes"], 28672)
        self.assertEqual(parsed["shared_edge_pages"], 2)
        self.assertIsNone(pm.parse_policy_stats("no policy stats here\n"))

    def test_command_builders_only_add_policy_flag_to_policy_runs(self):
        root = Path("/tmp/example")
        old = pm.build_paired_run_cmd(
            root / "rustllm", root / "m.gguf", root / "p.txt", 8, 4, 256,
            policy_hot_mb=None, moe_cache_mb=0, token_trace=root / "old.trace.json",
        )
        new = pm.build_paired_run_cmd(
            root / "rustllm", root / "m.gguf", root / "p.txt", 8, 4, 256,
            policy_hot_mb=3, moe_cache_mb=0, token_trace=root / "new.trace.json",
        )
        self.assertNotIn("--moe-page-policy-hot-mb", old)
        self.assertEqual(
            new[new.index("--moe-page-policy-hot-mb") + 1], "3"
        )
        self.assertIn("--token-trace", old)
        self.assertIn("--stream-weights", old)
        self.assertIn("--stream-weights", new)
        old_logits = pm.build_paired_logits_cmd(
            root / "rustllm", root / "m.gguf", root / "p.txt", 4, 256,
            root / "old.bin", token_ids=[1, 2], policy_hot_mb=None, moe_cache_mb=0,
        )
        new_logits = pm.build_paired_logits_cmd(
            root / "rustllm", root / "m.gguf", root / "p.txt", 4, 256,
            root / "new.bin", token_ids=[1, 2], policy_hot_mb=3, moe_cache_mb=0,
        )
        self.assertNotIn("--moe-page-policy-hot-mb", old_logits)
        self.assertEqual(
            new_logits[new_logits.index("--moe-page-policy-hot-mb") + 1], "3"
        )

    def test_bootstrap_median_ci_is_deterministic_and_bracketed(self):
        diffs = [-3.0, -2.0, -1.0, -0.5, -2.5, 0.5]
        ci = pm.bootstrap_median_ci(diffs)
        self.assertEqual(ci, pm.bootstrap_median_ci(diffs))
        self.assertEqual(len(ci), 2)
        self.assertLessEqual(ci[0], ci[1])
        self.assertGreaterEqual(ci[0], min(diffs))
        self.assertLessEqual(ci[1], max(diffs))
        self.assertIsNone(pm.bootstrap_median_ci([]))


class PairedFlowTest(unittest.TestCase):
    LIMIT = 1024 * 1024 ** 2
    BUDGET = 1024
    PROMPT_IDS = [510, 5347, 273, 6181, 310]
    TEXT = "Paris.\n"

    def _result(self, name, cmd, *, limit=None, **overrides):
        limit = self.LIMIT if limit is None else limit
        peak = limit - 1024 * 1024
        result = {
            "name": name,
            "command": cmd,
            "exit_status": 0,
            "exit_code": 0,
            "signal": None,
            "timed_out": False,
            "launch_error": None,
            "duration_s": 1.25,
            "stdout": "",
            "stderr": "",
            "cold_eviction": [{"resident_pages": 0}],
            "procs_remaining": [],
            "cleanup": {"removed": True},
            "enforcement": {
                "memory_max_bytes": limit,
                "memory_high_bytes": limit - ml.MEMORY_HIGH_HEADROOM_BYTES,
                "memory_swap_max_bytes": 0,
                "fresh_cgroup": True,
            },
            "swap_current_bytes": 0,
            "peak_memory_bytes": peak,
            "peak_memory_mib": round(peak / (1024.0 * 1024.0), 3),
            "peak_at_or_below_limit": True,
            "peak_over_configured_max_bytes": 0,
            "peak_minus_configured_max_bytes": peak - limit,
            "configured_memory_max_bytes": limit,
            "storage_read_bytes": 4_000_000,
            "storage_read_mib": 3.8147,
            "storage_read_gib": 0.003725,
            "storage_read_device": "252:0",
            "storage_read_source": "backing_device:252:0",
            "storage_read_is_fallback": False,
            "oom": False,
            "oom_killed": False,
            "oom_kill": 0,
        }
        result.update(overrides)
        return result

    def _run_scenario(self, scenario="success"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_bytes(b"0123456789")
            prompt = root / "prompt.txt"
            prompt.write_text("The capital of France is", encoding="utf-8")
            rustllm = root / "rustllm"
            rustllm.write_text("#!/bin/sh\nexit 0\n")
            rustllm.chmod(0o755)
            llama_run = root / "llama-run"
            llama_run.write_text("#!/bin/sh\nexit 0\n")
            llama_run.chmod(0o755)
            out = root / "out"
            calls = []
            limit = self.LIMIT
            trace_ids = [1, 2, 3, 4, 5, 6, 7, 8]

            def fake_run(manager, name, cmd, *, timeout, cold_files=(), backing_devices=(), **kwargs):
                calls.append((name, list(cmd)))
                result = self._result(name, list(cmd), limit=limit)
                if cmd[1] == "run":
                    pair_index = int(name.split("-")[1])
                    is_new = "--moe-page-policy-hot-mb" in cmd
                    hot_mb = int(cmd[cmd.index("--moe-page-policy-hot-mb") + 1]) if is_new else None
                    # Deterministic per-pair performance samples (new slightly better).
                    result["duration_s"] = (1.0 if not is_new else 0.85) + pair_index * 0.01
                    peak_delta = (4 if not is_new else 8) * 1024 * 1024
                    result["peak_memory_bytes"] = limit - peak_delta - pair_index * 1024
                    result["peak_memory_mib"] = round(result["peak_memory_bytes"] / (1024.0 * 1024.0), 3)
                    result["storage_read_bytes"] = (
                        (5_000_000 if not is_new else 4_000_000) + pair_index * (1000 if not is_new else 3000)
                    )
                    result["storage_read_gib"] = round(result["storage_read_bytes"] / (1024.0 ** 3), 6)
                    result["stdout"] = self.TEXT
                    decode_tps = (2.0 if not is_new else 2.5) + pair_index * 0.1
                    result["stderr"] = (
                        "loaded in 1.0 ms | prompt_tokens=5 | threads=4 backend=Auto kv=F16 ctx=256\n"
                        f"prefill 1.0 ms (5.0 tok/s) | TTFT 1.0 ms | decode 7 tok in 7.0 ms "
                        f"({decode_tps} tok/s) | generated 8 | VmHWM n/a\n"
                        "moe cache: capacity 0 experts (0.0 MiB) | hits 0 misses 128 evictions 0 "
                        "prefetches 128\n"
                    )
                    if is_new:
                        if scenario != "missing_policy_stats":
                            result["stderr"] += (
                                f"moe page policy: enabled=true budget_bytes={hot_mb * 1024 * 1024} "
                                f"accesses=120 releases=40 retained_experts=20 evicted_experts=20 "
                                f"discard_ranges=80 discard_bytes=327680 shared_edge_pages=12 "
                                f"shared_edge_bytes=49152\n"
                            )
                    if scenario == "text_mismatch" and is_new and pair_index == 2:
                        result["stdout"] = "Lyon.\n"
                    trace_path = Path(cmd[cmd.index("--token-trace") + 1])
                    ids = list(trace_ids)
                    if scenario == "trace_mismatch" and is_new and pair_index == 3:
                        ids[-1] = 99
                    trace_path.write_text(json.dumps({
                        "schema": 1,
                        "engine": "rustllm",
                        "prompt_token_ids": list(self.PROMPT_IDS),
                        "prompt_tokens": len(self.PROMPT_IDS),
                        "generated_token_ids": ids,
                        "generated_tokens": len(ids),
                        "stopped_on_eog": False,
                        "eog_token": None,
                        "stop_reason": "max_tokens",
                    }) + "\n", encoding="utf-8")
                elif cmd[1] == "logits":
                    out_path = Path(cmd[cmd.index("-o") + 1])
                    out_path.write_bytes(struct.pack("<4f", 0.1, 2.0, -1.0, 0.5))
                    if "--moe-page-policy-hot-mb" in cmd:
                        hot_mb = int(cmd[cmd.index("--moe-page-policy-hot-mb") + 1])
                        result["stderr"] = (
                            f"moe page policy: enabled=true budget_bytes={hot_mb * 1024 * 1024} "
                            "accesses=8 releases=2 retained_experts=2 evicted_experts=0 "
                            "discard_ranges=0 discard_bytes=0 shared_edge_pages=4 "
                            "shared_edge_bytes=16384\n"
                        )
                        if scenario == "logits_missing_policy":
                            result["stderr"] = ""
                elif cmd[0].endswith("llama-run"):
                    payload = make_llama_run_payload(
                        model=str(model.resolve()),
                        model_file_bytes=model.stat().st_size,
                        prompt_token_ids=self.PROMPT_IDS,
                        n_gen=8,
                        threads=4,
                        ctx=256,
                        generated_token_ids=list(trace_ids),
                        generated_bytes=b"Paris.",
                    )
                    result["stdout"] = json.dumps(payload) + "\n"
                    if scenario == "llama_oom" and name.startswith("pair-02-"):
                        result.update({
                            "exit_status": -9, "exit_code": -9, "signal": 9,
                            "oom": True, "oom_killed": True, "oom_kill": 1,
                            "stdout": "", "stderr": "killed",
                        })
                return result

            args = SimpleNamespace(
                profile="olmoe-1gib",
                model=model,
                rustllm=str(rustllm),
                llama_run=str(llama_run),
                prompt_file=prompt,
                parity_prompt_file=prompt,
                prompt_tokens=5,
                decode_tokens=8,
                threads=4,
                ctx_size=256,
                timeout=60,
                pairs=6,
                policy_hot_mb=1,
                out=out,
            )
            kernel_info = {
                "cgroup_version": 2,
                "mount": "/sys/fs/cgroup",
                "kernel_release": "test",
            }
            with mock.patch.object(ml, "probe_cli_stream_weights", return_value="usage"), \
                    mock.patch.object(ml, "tokenize_prompt_ids", return_value=list(self.PROMPT_IDS)), \
                    mock.patch.object(ml.CgroupManager, "prepare_root", return_value=kernel_info), \
                    mock.patch.object(ml, "verify_kernel_enforcement", return_value={"passed": True}), \
                    mock.patch.object(ml, "filesystem_device_candidates", return_value=["252:0"]), \
                    mock.patch.object(ml, "run_in_cgroup", side_effect=fake_run):
                rc = pm.run_paired_benchmark(args)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            report = (out / "report.md").read_text(encoding="utf-8")
            return rc, summary, calls, report, out

    def test_six_alternating_pairs_reports_samples_medians_uncertainty_and_parity(self):
        rc, summary, calls, report, out = self._run_scenario("success")
        self.assertEqual(rc, 0)
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["pairs"], 6)
        self.assertEqual(summary["policy_hot_bytes"], 1024 * 1024)
        self.assertEqual(summary["errors"], [])
        # Order is pair, old/new alternating, then llama per pair; logits last.
        self.assertEqual(
            [p["order"] for p in summary["pairs_detail"]],
            [["old", "new"], ["new", "old"]] * 3,
        )
        names = [name for name, _ in calls]
        self.assertEqual(names[0], "pair-01-old-stream")
        self.assertEqual(names[1], "pair-01-new-policy")
        self.assertEqual(names[2], "pair-01-llama-run")
        self.assertEqual(names[3], "pair-02-new-policy")
        self.assertEqual(names[4], "pair-02-old-stream")
        self.assertEqual(names[5], "pair-02-llama-run")
        self.assertEqual(names[-2:], ["logits-old-stream", "logits-new-policy"])
        for pair in summary["pairs_detail"]:
            self.assertTrue(pair["quality_parity"]["passed"])
            self.assertEqual(pair["llama_cpp"]["status"], "passed")
            self.assertTrue(pair["llama_cpp"]["text_parity"]["exact_match"])
            self.assertTrue(pair["llama_cpp"]["token_trace_parity"]["exact_match"])
            self.assertTrue(pair["new"]["policy_stats"]["enabled"])
            self.assertEqual(pair["new"]["policy_stats"]["budget_bytes"], 1024 * 1024)
            self.assertEqual(pair["new"]["run_stats"]["prompt_tokens"], 5)
        # New runs carry the policy flag; old runs and llama do not.
        policies = [
            ("--moe-page-policy-hot-mb" in cmd)
            for name, cmd in calls
            if name.startswith("pair-") and name.endswith(("-old-stream", "-new-policy"))
        ]
        self.assertEqual(policies, [False, True, True, False] * 3)
        # Paired medians and deterministic bootstrap CI present for reported metrics.
        metrics = summary["paired_stats"]["metrics"]
        self.assertEqual(metrics["storage_read_bytes"]["pairs_used"], 6)
        self.assertTrue(metrics["storage_read_bytes"]["available"])
        self.assertEqual(metrics["storage_read_bytes"]["pairs_new_better"], 6)
        self.assertLess(metrics["storage_read_bytes"]["paired_diff_median"], 0)
        self.assertEqual(len(metrics["storage_read_bytes"]["paired_diff_ci95"]), 2)
        self.assertEqual(metrics["decode_tok_s"]["pairs_new_better"], 6)
        self.assertEqual(metrics["peak_memory_bytes"]["pairs_new_better"], 6)
        self.assertTrue(summary["parity"]["logits"]["passed"])
        self.assertTrue(summary["parity"]["cross_pair_trace"]["all_equal"])
        # Reports include sample table, paired medians/CI, quality, llama columns.
        self.assertIn("## Samples", report)
        self.assertIn("## Paired medians and uncertainty (new − old)", report)
        self.assertIn("Bootstrap 95% CI", report)
        self.assertIn("fixed seed 20261231", report)
        self.assertIn("Pair 1", report)
        self.assertIn("Llama status", report)

    def test_missing_policy_stats_fails_evidence(self):
        rc, summary, _calls, report, _out = self._run_scenario("missing_policy_stats")
        self.assertEqual(rc, 1)
        self.assertEqual(summary["status"], "failed")
        self.assertTrue(any("missing `moe page policy:` stats line" in e for e in summary["errors"]))
        self.assertFalse(all(p["new"]["ok"] for p in summary["pairs_detail"]))
        self.assertIn("Status: **failed**", report)

    def test_old_vs_new_text_or_trace_mismatch_fails_quality(self):
        for scenario, needle in (
            ("text_mismatch", "old vs new parity failed"),
            ("trace_mismatch", "token trace differs from pair 1"),
        ):
            rc, summary, _calls, report, _out = self._run_scenario(scenario)
            self.assertEqual(rc, 1, scenario)
            self.assertEqual(summary["status"], "failed", scenario)
            self.assertTrue(any(needle in e for e in summary["errors"]), summary["errors"])
            self.assertTrue(summary["quality_errors"], scenario)
            self.assertIn("FAILED", report)

    def test_logits_policy_missing_fails(self):
        rc, summary, _calls, _report, _out = self._run_scenario("logits_missing_policy")
        self.assertEqual(rc, 1)
        self.assertEqual(summary["status"], "failed")
        self.assertTrue(any("missing/invalid policy stats" in e for e in summary["errors"]))

    def test_llama_oom_is_recorded_honestly_without_failing_overall(self):
        rc, summary, _calls, report, _out = self._run_scenario("llama_oom")
        self.assertEqual(rc, 0)
        self.assertEqual(summary["status"], "passed")
        pair2 = next(p for p in summary["pairs_detail"] if p["pair"] == 2)
        self.assertEqual(pair2["llama_cpp"]["status"], "oom_killed")
        self.assertFalse(pair2["llama_cpp"]["process_ok"])
        self.assertTrue(any("recorded honestly" in w for w in summary["warnings"]))
        self.assertIn("oom_killed", report)

    def test_pairs_below_six_rejected(self):
        with self.assertRaises(SystemExit):
            with mock.patch("sys.stderr"):
                pm.main([
                    "--profile", "olmoe-1gib", "-m", "/nonexistent/model.gguf",
                    "--llama-run", "/nonexistent/llama-run",
                    "--prompt-file", "/nonexistent/prompt.txt",
                    "--pairs", "5", "--policy-hot-mb", "1", "-o", "/tmp/out",
                ])


if __name__ == "__main__":
    unittest.main()
