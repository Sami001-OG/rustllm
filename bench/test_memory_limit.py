import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import memory_limit as ml


class CgroupParsingTest(unittest.TestCase):
    def test_parse_io_stat_preserves_raw_per_device_counters(self):
        text = (
            "259:1 rbytes=4194304 wbytes=200 rios=1 wios=2 dbytes=3 dios=4\n"
            "252:0 rbytes=4243456 wbytes=25 rios=3 wios=4 dbytes=0 dios=0\n"
            "malformed line\n"
        )
        parsed = ml.parse_io_stat(text)
        self.assertEqual(parsed["device_count"], 2)
        self.assertEqual(parsed["devices"]["259:1"]["rbytes"], 4194304)
        self.assertEqual(parsed["devices"]["252:0"]["rbytes"], 4243456)
        self.assertEqual(parsed["raw"], text)
        # Never sum stacked devices: select the backing filesystem device.
        selected = ml.select_storage_read(parsed, ["252:0", "259:1"])
        self.assertEqual(selected["storage_read_bytes"], 4243456)
        self.assertEqual(selected["storage_read_device"], "252:0")
        self.assertEqual(selected["storage_read_source"], "backing_device:252:0")
        self.assertTrue(selected["storage_read_uses_backing_device"])
        self.assertFalse(selected["storage_read_is_fallback"])
        # Explicitly labeled fallback when backing major:minor is absent.
        fallback = ml.select_storage_read(parsed, ["0:99"])
        self.assertEqual(fallback["storage_read_bytes"], 4243456)
        self.assertEqual(fallback["storage_read_device"], "252:0")
        self.assertTrue(fallback["storage_read_is_fallback"])
        self.assertIn("fallback", fallback["storage_read_source"])
        # Single device fallback remains distinct and never summed.
        one = ml.parse_io_stat("8:0 rbytes=99 wbytes=1\n")
        single = ml.select_storage_read(one, ["0:1"])
        self.assertEqual(single["storage_read_bytes"], 99)
        self.assertEqual(single["storage_read_source"], "single_device_fallback")
        self.assertTrue(single["storage_read_is_fallback"])

    def test_filesystem_device_candidates_starts_with_st_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.bin"
            path.write_bytes(b"x")
            st = os.stat(path)
            expected = f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
            candidates = ml.filesystem_device_candidates(path)
            self.assertEqual(candidates[0], expected)
            self.assertEqual(len(candidates), len(set(candidates)))

    def test_detect_cgroup2_mounts(self):
        mountinfo = (
            "29 23 0:26 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw,nsdelegate\n"
            "30 23 8:1 / / rw - ext4 /dev/sda1 rw\n"
            "31 23 0:27 / /tmp/other rw - tmpfs tmpfs rw\n"
        )
        self.assertEqual(ml.detect_cgroup2_mounts(mountinfo), ["/sys/fs/cgroup"])

    def test_read_enforcement_verifies_hard_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "memory.max").write_text(f"{ml.MEMORY_LIMIT_BYTES}\n")
            (root / "memory.swap.max").write_text("0\n")
            (root / "cgroup.controllers").write_text("memory io\n")
            for name in ("memory.peak", "memory.current", "memory.events", "memory.stat", "cgroup.procs"):
                (root / name).write_text("0\n")
            result = ml.read_enforcement(root, ml.MEMORY_LIMIT_BYTES)
            self.assertEqual(result["memory_max_bytes"], ml.MEMORY_LIMIT_BYTES)
            self.assertEqual(result["memory_swap_max_bytes"], 0)
            self.assertTrue(result["fresh_cgroup"])

            (root / "memory.swap.max").write_text("max\n")
            with self.assertRaises(ml.UnsupportedError):
                ml.read_enforcement(root, ml.MEMORY_LIMIT_BYTES)

            (root / "memory.swap.max").write_text("0\n")
            (root / "memory.max").write_text(str(ml.MEMORY_LIMIT_BYTES - 1) + "\n")
            with self.assertRaises(ml.UnsupportedError):
                ml.read_enforcement(root, ml.MEMORY_LIMIT_BYTES)

    def test_read_metrics_reports_peak_oom_swap_and_read_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "memory.max").write_text(f"{ml.MEMORY_LIMIT_BYTES}\n")
            (root / "memory.swap.max").write_text("0\n")
            (root / "cgroup.controllers").write_text("memory io\n")
            (root / "memory.peak").write_text(str(3 * 1024 ** 3) + "\n")
            (root / "memory.current").write_text("0\n")
            (root / "memory.events").write_text("low 0\nhigh 0\nmax 7\noom 1\noom_kill 1\noom_group_kill 0\n")
            (root / "memory.stat").write_text("anon 10\nfile 20\n")
            (root / "memory.swap.current").write_text("0\n")
            (root / "memory.swap.peak").write_text("0\n")
            (root / "memory.swap.events").write_text("high 0\nmax 0\nfail 0\n")
            (root / "io.stat").write_text(
                "259:1 rbytes=100 wbytes=1 rios=1 wios=1\n"
                "252:0 rbytes=1048576 wbytes=4 rios=3 wios=1\n"
            )
            (root / "cgroup.procs").write_text("")
            metrics = ml.read_cgroup_metrics(root, ml.MEMORY_LIMIT_BYTES, ["252:0"])
            self.assertEqual(metrics["peak_memory_bytes"], 3 * 1024 ** 3)
            self.assertTrue(metrics["peak_at_or_below_limit"])
            self.assertEqual(metrics["peak_over_configured_max_bytes"], 0)
            self.assertEqual(metrics["configured_memory_max_bytes"], ml.MEMORY_LIMIT_BYTES)
            self.assertTrue(metrics["oom"])
            self.assertTrue(metrics["oom_killed"])
            self.assertEqual(metrics["oom_kill"], 1)
            self.assertEqual(metrics["swap_current_bytes"], 0)
            self.assertEqual(metrics["storage_read_bytes"], 1048576)
            self.assertEqual(metrics["storage_read_mib"], 1.0)
            self.assertEqual(metrics["storage_read_gib"], 0.001)
            self.assertEqual(metrics["storage_read_device"], "252:0")
            self.assertEqual(metrics["storage_read_source"], "backing_device:252:0")
            self.assertEqual(metrics["io_stat"]["devices"]["259:1"]["rbytes"], 100)
            self.assertEqual(metrics["memory_events"]["max"], 7)

    def test_read_metrics_reports_exact_peak_overshoot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "memory.max").write_text(f"{ml.MEMORY_LIMIT_BYTES}\n")
            (root / "memory.swap.max").write_text("0\n")
            (root / "cgroup.controllers").write_text("memory io\n")
            (root / "memory.peak").write_text(str(ml.MEMORY_LIMIT_BYTES + 4096) + "\n")
            (root / "memory.current").write_text("0\n")
            (root / "memory.events").write_text("oom 0\noom_kill 0\n")
            (root / "memory.stat").write_text("file 10\n")
            (root / "memory.swap.current").write_text("0\n")
            (root / "io.stat").write_text("252:0 rbytes=99 wbytes=0\n")
            (root / "cgroup.procs").write_text("")
            metrics = ml.read_cgroup_metrics(root, ml.MEMORY_LIMIT_BYTES, ["252:0"])
            self.assertEqual(metrics["peak_memory_bytes"], ml.MEMORY_LIMIT_BYTES + 4096)
            self.assertFalse(metrics["peak_at_or_below_limit"])
            self.assertFalse(metrics["peak_within_configured_max"])
            self.assertEqual(metrics["peak_over_configured_max_bytes"], 4096)
            self.assertEqual(metrics["peak_minus_configured_max_bytes"], 4096)
            self.assertEqual(metrics["configured_memory_max_bytes"], ml.MEMORY_LIMIT_BYTES)

    def test_read_metrics_requires_memory_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "memory.max").write_text(f"{ml.MEMORY_LIMIT_BYTES}\n")
            (root / "memory.swap.max").write_text("0\n")
            (root / "cgroup.controllers").write_text("memory\n")
            for name in ("memory.current", "memory.events", "memory.stat", "cgroup.procs"):
                (root / name).write_text("0\n")
            with self.assertRaises(ml.UnsupportedError):
                ml.read_cgroup_metrics(root, ml.MEMORY_LIMIT_BYTES)

    def test_prepare_root_fails_closed_without_cgroup2_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ml.sys, "platform", "linux"):
                maybe = ml.CgroupManager(root=Path(tmp))
                if sys.platform == "linux":
                    with self.assertRaises(ml.UnsupportedError):
                        maybe.prepare_root()

    def test_prepare_root_never_writes_parent_subtree_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cgroup.controllers").write_text("memory io\n")
            (root / "cgroup.subtree_control").write_text("memory\n")
            with mock.patch.object(ml.sys, "platform", "linux"), \
                    mock.patch.object(ml, "detect_cgroup2_mounts", return_value=[str(root.resolve())]), \
                    mock.patch.object(ml, "privileged_write") as write:
                with self.assertRaisesRegex(ml.UnsupportedError, "missing \\['io'\\]"):
                    ml.CgroupManager(root=root).prepare_root()
                write.assert_not_called()

    def test_prepare_root_accepts_preenabled_controllers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cgroup.controllers").write_text("memory io\n")
            (root / "cgroup.subtree_control").write_text("memory io\n")
            with mock.patch.object(ml.sys, "platform", "linux"), \
                    mock.patch.object(ml, "detect_cgroup2_mounts", return_value=[str(root.resolve())]), \
                    mock.patch.object(ml, "privileged_write") as write:
                info = ml.CgroupManager(root=root).prepare_root()
                write.assert_not_called()
                self.assertIn("memory", info["subtree_control"])
                self.assertIn("io", info["subtree_control"])


class StatsAndParityTest(unittest.TestCase):
    def test_parse_run_stats_including_ttft_generated_and_vmhwm(self):
        stderr = (
            "loaded in 12.3 ms | prompt_tokens=21 | threads=4 backend=Auto kv=F16 ctx=2048\n"
            "prefill 100.0 ms (210.0 tok/s) | TTFT 150.5 ms | decode 15 tok in 3000.0 ms "
            "(5.0 tok/s) | generated 16 | VmHWM 512.5 MiB\n"
        )
        parsed = ml.parse_rustllm_run_stats(stderr)
        self.assertEqual(parsed["prompt_tokens"], 21)
        self.assertEqual(parsed["threads"], 4)
        self.assertEqual(parsed["ctx"], 2048)
        self.assertAlmostEqual(parsed["prefill_ms"], 100.0)
        self.assertAlmostEqual(parsed["prefill_tok_s"], 210.0)
        self.assertAlmostEqual(parsed["ttft_ms"], 150.5)
        self.assertEqual(parsed["decode_tokens"], 15)
        self.assertAlmostEqual(parsed["decode_tok_s"], 5.0)
        self.assertEqual(parsed["generated"], 16)
        self.assertAlmostEqual(parsed["vm_hwm_mib"], 512.5)

    def test_parse_run_stats_accepts_unavailable_vmhwm(self):
        stderr = (
            "prefill 1.0 ms (2.0 tok/s) | TTFT 3.0 ms | decode 0 tok in 1.0 ms "
            "(0.0 tok/s) | generated 1 | VmHWM n/a\n"
        )
        parsed = ml.parse_rustllm_run_stats(stderr)
        self.assertIsNone(parsed["vm_hwm_mib"])
        self.assertEqual(parsed["generated"], 1)

    def test_parse_run_stats_fails_closed_when_missing(self):
        with self.assertRaises(ml.MemoryBenchError):
            ml.parse_rustllm_run_stats("loaded in 1 ms | prompt_tokens=21")

    def test_compare_logits_and_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.bin"
            b = root / "b.bin"
            c = root / "c.bin"
            values = [0.1, 2.0, -1.0, 0.5]
            a.write_bytes(struct.pack("<4f", *values))
            b.write_bytes(struct.pack("<4f", *values))
            c.write_bytes(struct.pack("<4f", 0.1, 0.5, 2.0, -1.0))
            result = ml.compare_logits(a, b)
            self.assertTrue(result["passed"])
            self.assertAlmostEqual(result["cosine"], 1.0, places=6)
            self.assertEqual(result["max_abs"], 0.0)
            mismatch = ml.compare_logits(a, c)
            self.assertFalse(mismatch["passed"])
            self.assertFalse(mismatch["top_match"])
            bad = root / "bad.bin"
            bad.write_bytes(struct.pack("<f", math.nan))
            with self.assertRaises(ml.MemoryBenchError):
                ml.load_logits(bad)
            text = ml.compare_text("hello\n", "hello\n")
            self.assertTrue(text["exact_match"])
            self.assertFalse(ml.compare_text("hello\n", "other\n")["exact_match"])
            self.assertFalse(ml.compare_text("", "")["exact_match"])

    def test_command_builders_make_baseline_and_stream_comparable(self):
        rustllm = Path("/bin/rustllm")
        model = Path("/models/m.gguf")
        prompt = Path("/prompts/p.txt")
        base = ml.build_run_cmd(rustllm, model, prompt, 16, 4, 2048, stream=False)
        stream = ml.build_run_cmd(rustllm, model, prompt, 16, 4, 2048, stream=True)
        self.assertIn("--no-repack", base)
        self.assertNotIn("--stream-weights", base)
        self.assertIn("--stream-weights", stream)
        self.assertNotIn("--no-repack", stream)
        self.assertEqual([x for x in base if x != "--no-repack"], [x for x in stream if x != "--stream-weights"])
        self.assertIn("--stats", base)
        self.assertIn("--temp", base)

        budget = ml.build_run_cmd(
            rustllm, model, prompt, 16, 4, 2048, stream=True, max_ram_mb=4096,
        )
        self.assertIn("--stream-weights", budget)
        self.assertEqual(budget.count("--max-ram"), 1)
        idx = budget.index("--max-ram")
        self.assertEqual(budget[idx + 1], "4096")
        self.assertEqual(budget[:idx] + budget[idx + 2:], stream)

        base_logits = ml.build_logits_cmd(rustllm, model, prompt, 4, 2048, Path("/out/a.bin"), stream=False)
        stream_logits = ml.build_logits_cmd(rustllm, model, prompt, 4, 2048, Path("/out/b.bin"), stream=True)
        self.assertIn("--no-repack", base_logits)
        self.assertIn("--stream-weights", stream_logits)
        self.assertIn("-o", base_logits)

        bench = ml.build_bench_cmd(
            Path("/bin/rustllm-bench"), model, prompt, "hello prompt", 16, 4, 2048,
            "usage: --stream-weights --no-warmup --repeat N --json",
        )
        self.assertEqual(bench[0], "/bin/rustllm-bench")
        self.assertEqual(bench[1], "-m")
        self.assertEqual(bench[2], str(model))
        self.assertIn("--stream-weights", bench)
        self.assertIn("--no-warmup", bench)
        self.assertIn("--repeat", bench)
        self.assertIn("--json", bench)
        self.assertEqual(bench[bench.index("-n") + 1], "17")
        self.assertEqual(bench[bench.index("-p") + 1], "hello prompt")
        minimal_bench = ml.build_bench_cmd(
            Path("/bin/rustllm-bench"), model, prompt, "hello prompt", 16, 4, 2048,
            "--stream-weights",
        )
        self.assertNotIn("--json", minimal_bench)
        self.assertEqual(minimal_bench[minimal_bench.index("-n") + 1], "17")
        file_bench = ml.build_bench_cmd(
            Path("/bin/rustllm-bench"), model, prompt, "hello prompt", 16, 4, 2048,
            "--stream-weights --prompt-file FILE",
        )
        self.assertIn("--prompt-file", file_bench)

        llama = ml.build_llama_bench_cmd(Path("/bin/llama-bench"), model, 21, 16, 4)
        self.assertEqual(llama[0], "/bin/llama-bench")
        self.assertIn("-p", llama)
        self.assertIn("21", llama)
        self.assertIn("-o", llama)
        self.assertEqual(llama[llama.index("-o") + 1], "json")
        self.assertEqual(llama[llama.index("-ngl") + 1], "0")

    def test_report_exposes_vmhwm_wall_read_gib_and_budget_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = {
                "status": "passed",
                "exit_code": 0,
                "manifest": {
                    "model": {"path": "/tmp/model.gguf", "bytes": 123},
                    "kernel": {"kernel_release": "test", "mount": "/sys/fs/cgroup"},
                },
                "kernel_probe": {},
                "cases": [{
                    "name": "stream-weights-max-ram-4096-run",
                    "exit_status": 0, "oom_killed": False,
                    "peak_memory_mib": 3968.9, "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "storage_read_mib": 63663.957, "storage_read_gib": 62.172,
                    "storage_read_device": "259:0",
                    "storage_read_source": "single_device_fallback",
                    "duration_s": 161.43,
                    "run_stats": {
                        "vm_hwm_mib": 590.3, "prefill_tok_s": 2.0,
                        "ttft_ms": 10299.0, "decode_tok_s": 0.1, "generated": 16,
                    },
                }],
                "parity": {
                    "text": {"exact_match": True, "baseline_bytes": 17, "stream_bytes": 17},
                    "text_budget": {"exact_match": True, "baseline_bytes": 17, "stream_bytes": 17},
                    "logits": {"passed": True, "cosine": 1.0, "max_abs": 0.0,
                               "baseline_top": 220, "stream_top": 220},
                    "generated": {"baseline": 16, "stream": 16, "budget": 16, "requested": 16},
                },
                "llama_bench": {"skipped": True},
                "warnings": [], "errors": [],
            }
            out = Path(tmp)
            ml.write_report(out, summary)
            report = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("VmHWM MiB", report)
            self.assertIn("Read GiB", report)
            self.assertIn("Wall s", report)
            self.assertIn("62.172", report)
            self.assertIn("--max-ram 4096", report)
            self.assertIn("budget `16`", report)

    def test_validate_run_stats_enforces_prompt_and_generated_counts(self):
        stats = {
            "prompt_tokens": 21, "threads": 4, "generated": 16,
            "decode_tokens": 15, "ctx": 2048,
        }
        ml.validate_run_stats(
            stats, expected_prompt_tokens=21, decode_tokens=16, threads=4,
        )
        with self.assertRaises(ml.MemoryBenchError):
            ml.validate_run_stats(
                stats, expected_prompt_tokens=22, decode_tokens=16, threads=4,
            )
        with self.assertRaises(ml.MemoryBenchError):
            ml.validate_run_stats(
                {**stats, "generated": 15, "decode_tokens": 14},
                expected_prompt_tokens=21, decode_tokens=16, threads=4,
            )

    def test_parse_and_validate_bench_json_required(self):
        valid = {
            "prompt_tokens": 21, "threads": 4, "ctx_size": 2048,
            "decode_tokens_requested": 17, "decode_tokens_measured": 16,
            "generated_tokens": 17, "stream_weights": True,
        }
        stdout = "log line\n" + __import__("json").dumps(valid) + "\n"
        parsed = ml.parse_bench_json_required(stdout)
        ml.validate_bench_json(
            parsed, expected_prompt_tokens=21, decode_tokens=16, threads=4, ctx_size=2048,
        )
        with self.assertRaises(ml.MemoryBenchError):
            ml.parse_bench_json_required("not json\n")
        with self.assertRaises(ml.MemoryBenchError):
            ml.parse_bench_json_required("[1]\n")
        with self.assertRaises(ml.MemoryBenchError):
            ml.validate_bench_json(
                {**valid, "decode_tokens_measured": 15},
                expected_prompt_tokens=21, decode_tokens=16, threads=4, ctx_size=2048,
            )
        with self.assertRaises(ml.MemoryBenchError):
            ml.validate_bench_json(
                {**valid, "prompt_tokens": 20},
                expected_prompt_tokens=21, decode_tokens=16, threads=4, ctx_size=2048,
            )
        with self.assertRaises(ml.MemoryBenchError):
            ml.validate_bench_json(
                {**valid, "stream_weights": False},
                expected_prompt_tokens=21, decode_tokens=16, threads=4, ctx_size=2048,
            )
        with self.assertRaises(ml.MemoryBenchError):
            ml.validate_bench_json(
                {**valid, "generated_tokens": 16},
                expected_prompt_tokens=21, decode_tokens=16, threads=4, ctx_size=2048,
            )


class CliSupportTest(unittest.TestCase):
    def test_probe_requires_stream_weights_in_help(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good-rustllm"
            good.write_text("#!/bin/sh\necho 'COMMON OPTIONS: --stream-weights'\n")
            good.chmod(0o755)
            self.assertIn("--stream-weights", ml.probe_cli_stream_weights(good, "rustllm run", "run"))
            bad = Path(tmp) / "bad-rustllm"
            bad.write_text("#!/bin/sh\necho 'COMMON OPTIONS: --no-repack'\n")
            bad.chmod(0o755)
            with self.assertRaises(ml.UnsupportedError):
                ml.probe_cli_stream_weights(bad, "rustllm run", "run")
            missing = Path(tmp) / "missing-rustllm"
            missing.write_text("#!/bin/sh\nexit 2\n")
            missing.chmod(0o755)
            with self.assertRaises(ml.UnsupportedError):
                ml.probe_cli_stream_weights(missing, "rustllm-bench", None)
            accepts = Path(tmp) / "accepts-rustllm"
            accepts.write_text(
                "#!/bin/sh\n"
                "case \"$*\" in\n"
                "  *--stream-weights*) echo 'USAGE: bench'; exit 0 ;;\n"
                "  *) echo 'error: unknown option --stream-weights'; exit 2 ;;\n"
                "esac\n"
            )
            accepts.chmod(0o755)
            self.assertIn("USAGE", ml.probe_cli_stream_weights(accepts, "rustllm-bench", None))
            # Bench preflight requires JSON as well as stream weights.
            no_json = Path(tmp) / "no-json-rustllm"
            no_json.write_text(
                "#!/bin/sh\n"
                "case \"$*\" in\n"
                "  *--json*) echo 'error: unknown option --json'; exit 2 ;;\n"
                "  *--stream-weights*) echo 'USAGE: --stream-weights'; exit 0 ;;\n"
                "  *) echo 'USAGE: --stream-weights'; exit 0 ;;\n"
                "esac\n"
            )
            no_json.chmod(0o755)
            with self.assertRaises(ml.UnsupportedError):
                ml.probe_cli_stream_weights(no_json, "rustllm-bench", None, ("--stream-weights", "--json"))


@unittest.skipUnless(
    sys.platform in ("linux", "android") and hasattr(os, "posix_fadvise"),
    "targeted fadvise+mincore requires Linux",
)
class ColdEvictionTest(unittest.TestCase):
    def test_fadvise_evicts_file_cache_and_mincore_verifies_cold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cold.bin"
            path.write_bytes(b"x" * (2 * 1024 * 1024))
            # Read the file so its pages are resident in the page cache.
            with path.open("rb") as src:
                while src.read(1024 * 1024):
                    pass
            before = ml.file_residency(path)
            self.assertGreaterEqual(before["resident_pages"], 0)
            cold = ml.evict_file_cold(path)
            self.assertEqual(cold["resident_pages"], 0)
            self.assertEqual(cold["method"], "posix_fadvise(POSIX_FADV_DONTNEED)+mincore")
            self.assertEqual(ml.file_residency(path)["resident_pages"], 0)

    def test_evict_missing_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ml.MemoryBenchError):
                ml.evict_file_cold(Path(tmp) / "missing.bin")


if __name__ == "__main__":
    unittest.main()
