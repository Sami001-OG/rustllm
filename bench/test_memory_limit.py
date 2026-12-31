import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import memory_limit as ml


def make_llama_run_payload(**overrides):
    prompt_ids = list(overrides.pop("prompt_token_ids", [510, 5347, 273, 6181, 310]))
    n_gen = overrides.pop("n_gen", 8)
    threads = overrides.pop("threads", 4)
    ctx = overrides.pop("ctx", 256)
    model = overrides.pop("model", "/models/m.gguf")
    model_file_bytes = overrides.pop("model_file_bytes", 12345)
    generated_ids = list(
        overrides.pop("generated_token_ids", [1, 2, 3, 4, 5, 6, 7, 8])
    )
    generated_bytes = overrides.pop("generated_bytes", b"Paris.")
    stopped = overrides.pop("stopped_on_eog", len(generated_ids) < n_gen)
    missing = object()
    eog_token = overrides.pop("eog_token", missing)
    if eog_token is missing:
        eog_token = 999 if stopped else None
    payload = {
        "schema": 1,
        "engine": "llama.cpp",
        "llama_version": "b1234",
        "llama_commit": "fd36a77cf9f29abaabf0ab43dbd0667110077e15",
        "model": model,
        "model_desc": "test model",
        "model_file_bytes": model_file_bytes,
        "model_tensor_bytes": 10000,
        "model_params": 1000,
        "prompt_token_ids": prompt_ids,
        "prompt_tokens": len(prompt_ids),
        "n_gen_requested": n_gen,
        "generated_token_ids": generated_ids,
        "generated_tokens": len(generated_ids),
        "generated_bytes_hex": generated_bytes.hex(),
        "generated_bytes_len": len(generated_bytes),
        "stopped_on_eog": stopped,
        "eog_token": eog_token,
        "stop_reason": "eog" if stopped else "max_tokens",
        "eog_source": "llama_vocab_is_eog",
        "decode_calls": len(generated_ids) if stopped else max(0, len(generated_ids) - 1),
        "decode_tokens_measured": max(0, len(generated_ids) - 1),
        "ctx_size_requested": ctx,
        "ctx_size": ctx,
        "batch_size_requested": min(ctx, 2048),
        "batch_size": min(ctx, 2048),
        "ubatch_size_requested": min(min(ctx, 2048), 512),
        "ubatch_size": min(min(ctx, 2048), 512),
        "threads": threads,
        "threads_batch": threads,
        "kv_cache": "f16",
        "gpu_layers": 0,
        "devices": "cpu",
        "load_mode": "mmap",
        "lazy_mode": "off",
        "use_extra_bufts": False,
        "warmup": False,
        "greedy": True,
        "load_ms": 1.0,
        "context_init_ms": 1.0,
        "prefill_ms": 2.0,
        "first_sample_ms": 0.1,
        "ttft_ms": 2.1,
        "post_load_ttft_ms": 2.1,
        "load_inclusive_ttft_ms": 4.1,
        "decode_ms": 3.0,
        "total_ms": 5.1,
        "prefill_tok_s": 2.5,
        "decode_tok_s": 2.0,
        "decode_ms_per_tok": 0.5,
    }
    payload.update(overrides)
    return payload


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
            high = ml.MEMORY_LIMIT_BYTES - 128 * 1024 ** 2
            (root / "memory.high").write_text(f"{high}\n")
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
            self.assertEqual(metrics["enforcement"]["memory_high_bytes"], high)
            self.assertEqual(metrics["enforcement"]["memory_high_raw"], str(high))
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

    def test_read_metrics_rejects_non_integer_memory_high(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "memory.max").write_text(f"{ml.MEMORY_LIMIT_BYTES}\n")
            (root / "memory.high").write_text("not-a-number\n")
            (root / "memory.swap.max").write_text("0\n")
            (root / "cgroup.controllers").write_text("memory io\n")
            for name in ("memory.peak", "memory.current", "memory.events", "memory.stat", "io.stat", "cgroup.procs"):
                (root / name).write_text("0\n")
            with self.assertRaisesRegex(ml.UnsupportedError, "memory.high"):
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

    def test_create_writes_profile_high_128_mib_below_2_gib_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            limit = 2 * 1024 ** 3
            writes = {}

            def fake_mkdir(path):
                Path(path).mkdir()

            def fake_write(path, text):
                Path(path).write_text(text, encoding="utf-8")
                writes[Path(path).name] = text.strip()

            def fake_rmdir(path):
                Path(path).rmdir()

            manager = ml.CgroupManager(root=root, limit_bytes=limit)
            enforcement = {
                "memory_max_bytes": limit,
                "memory_swap_max_bytes": 0,
                "fresh_cgroup": True,
            }
            with mock.patch.object(ml, "privileged_mkdir", side_effect=fake_mkdir), \
                    mock.patch.object(ml, "privileged_write", side_effect=fake_write), \
                    mock.patch.object(ml, "privileged_rmdir", side_effect=fake_rmdir), \
                    mock.patch.object(ml, "read_enforcement", return_value=enforcement):
                _, result = manager.create()
            self.assertEqual(writes["memory.max"], str(limit))
            self.assertEqual(writes["memory.high"], str(limit - 128 * 1024 ** 2))
            self.assertEqual(writes["memory.swap.max"], "0")
            self.assertEqual(result["memory_high_bytes"], limit - 128 * 1024 ** 2)
            self.assertEqual(result["memory_max_bytes"], limit)

    def test_create_writes_profile_high_128_mib_below_1_gib_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            limit = 1024 * 1024 ** 2
            high = 896 * 1024 ** 2
            writes = {}

            def fake_mkdir(path):
                Path(path).mkdir()

            def fake_write(path, text):
                Path(path).write_text(text, encoding="utf-8")
                writes[Path(path).name] = text.strip()

            def fake_rmdir(path):
                Path(path).rmdir()

            manager = ml.CgroupManager(root=root, limit_bytes=limit)
            enforcement = {
                "memory_max_bytes": limit,
                "memory_swap_max_bytes": 0,
                "fresh_cgroup": True,
            }
            with mock.patch.object(ml, "privileged_mkdir", side_effect=fake_mkdir), \
                    mock.patch.object(ml, "privileged_write", side_effect=fake_write), \
                    mock.patch.object(ml, "privileged_rmdir", side_effect=fake_rmdir), \
                    mock.patch.object(ml, "read_enforcement", return_value=enforcement):
                _, result = manager.create()
            self.assertEqual(writes["memory.max"], str(limit))
            self.assertEqual(writes["memory.high"], str(high))
            self.assertEqual(writes["memory.swap.max"], "0")
            self.assertEqual(result["memory_high_bytes"], high)
            self.assertEqual(result["memory_max_bytes"], limit)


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
        self.assertAlmostEqual(parsed["load_ms"], 12.3)
        self.assertAlmostEqual(parsed["post_load_ttft_ms"], 150.5)
        self.assertAlmostEqual(parsed["load_inclusive_ttft_ms"], 162.8)
        self.assertEqual(parsed["ttft_source"], "load_ms_plus_post_load_ttft")

    def test_parse_run_stats_explicit_load_inclusive_first_token(self):
        stderr = (
            "loaded in 12.3 ms | prompt_tokens=5 | threads=4 backend=Auto kv=F16 ctx=256\n"
            "prefill 1.0 ms (5.0 tok/s) | TTFT 1.0 ms | decode 7 tok in 7.0 ms "
            "(1.0 tok/s) | generated 8 | VmHWM n/a\n"
            "first_token: post_load_ttft 2.5 ms | load_inclusive 99.5 ms\n"
        )
        parsed = ml.parse_rustllm_run_stats(stderr)
        self.assertAlmostEqual(parsed["post_load_ttft_ms"], 2.5)
        self.assertAlmostEqual(parsed["load_inclusive_ttft_ms"], 99.5)
        self.assertEqual(parsed["ttft_source"], "explicit_cli_stats")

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

    def test_rustllm_token_trace_validation_and_same_bytes_different_ids(self):
        prompt_ids = [510, 5347, 273, 6181, 310]
        trace = {
            "schema": 1,
            "engine": "rustllm",
            "prompt_token_ids": prompt_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_token_ids": [10, 11, 12],
            "generated_tokens": 3,
            "stopped_on_eog": False,
            "eog_token": None,
            "stop_reason": "max_tokens",
        }
        parsed = ml.validate_rustllm_token_trace(
            trace, expected_prompt_token_ids=prompt_ids, expected_decode_tokens=3,
        )
        self.assertEqual(parsed["generated_token_ids"], [10, 11, 12])
        eog = {
            **trace,
            "generated_token_ids": [10],
            "generated_tokens": 1,
            "stopped_on_eog": True,
            "eog_token": 2,
            "stop_reason": "eog",
        }
        ml.validate_rustllm_token_trace(
            eog, expected_prompt_token_ids=prompt_ids, expected_decode_tokens=3,
        )
        for patch in (
            {"prompt_token_ids": [1, 2]},
            {"generated_tokens": 4},
            {"stop_reason": "eog"},
            {"stopped_on_eog": True, "stop_reason": "eog"},
        ):
            with self.assertRaises(ml.MemoryBenchError):
                ml.validate_rustllm_token_trace(
                    {**trace, **patch},
                    expected_prompt_token_ids=prompt_ids,
                    expected_decode_tokens=3,
                )
        # Two different ID sequences can decode to identical output bytes.
        other = {**trace, "generated_token_ids": [10, 13, 12]}
        bytes_parity = ml.compare_llama_run_text(b"Paris.", "Paris.\n")
        trace_parity = ml.compare_trace_fields(trace, other)
        self.assertTrue(bytes_parity["exact_match"])
        self.assertFalse(trace_parity["exact_match"])
        self.assertFalse(trace_parity["generated_token_ids_match"])
        self.assertTrue(trace_parity["generated_lengths_match"])
        self.assertTrue(trace_parity["prompt_token_ids_match"])
        self.assertEqual(trace_parity["eog_match"], True)
        same = ml.compare_trace_fields(trace, trace)
        self.assertTrue(same["exact_match"])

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
        traced = ml.build_run_cmd(
            rustllm, model, prompt, 16, 4, 2048, stream=False,
            token_trace=Path("/out/base.trace.json"),
        )
        self.assertEqual(traced[traced.index("--token-trace") + 1], "/out/base.trace.json")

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

        llama_run = ml.build_llama_run_cmd(
            Path("/bin/llama-run"), model, [510, 5347, 273, 6181, 310], 8, 4, 256,
        )
        self.assertEqual(llama_run, [
            "/bin/llama-run",
            "--model", str(model),
            "--tokens", "510,5347,273,6181,310",
            "--n-gen", "8",
            "--threads", "4",
            "--ctx", "256",
        ])
        qwen_run = ml.build_llama_run_cmd(
            Path("/bin/llama-run"), model, [1, 2, 3], 16, 4, 2048,
        )
        self.assertEqual(qwen_run[qwen_run.index("--n-gen") + 1], "16")
        self.assertEqual(qwen_run[qwen_run.index("--threads") + 1], "4")
        self.assertEqual(qwen_run[qwen_run.index("--ctx") + 1], "2048")
        self.assertNotIn("--eog-ids", qwen_run)
        with self.assertRaises(ml.MemoryBenchError):
            ml.build_llama_run_cmd(Path("/bin/llama-run"), model, [], 8, 4, 256)

        olmoe_logits = ml.build_logits_cmd(
            rustllm, model, prompt, 4, 256, Path("/out/c.bin"), stream=True,
            token_ids=[510, 5347, 273, 6181, 310],
        )
        self.assertIn("--tokens", olmoe_logits)
        self.assertEqual(
            olmoe_logits[olmoe_logits.index("--tokens") + 1],
            "510,5347,273,6181,310",
        )
        self.assertNotIn("--prompt-file", olmoe_logits)

        # Qwen default commands are unchanged (no cache override); OLMoE profile
        # explicitly disables the heap MoE cache for baseline and stream runs/logits.
        self.assertIsNone(ml.PROFILES["qwen"].get("moe_cache_mb"))
        self.assertEqual(ml.PROFILES["qwen"]["budget_max_ram_mb"], 4096)
        self.assertIs(ml.PROFILES["qwen"]["include_max_ram_run"], True)
        self.assertFalse(ml.PROFILES["qwen"]["require_zero_moe_cache"])
        self.assertEqual(ml.PROFILES["olmoe"].get("moe_cache_mb"), 0)
        self.assertEqual(ml.PROFILES["olmoe"]["budget_max_ram_mb"], 2048)
        self.assertEqual(ml.PROFILES["olmoe"]["memory_limit_bytes"], 2 * 1024 ** 3)
        self.assertIs(ml.PROFILES["olmoe"]["include_max_ram_run"], True)
        self.assertTrue(ml.PROFILES["olmoe"]["require_zero_moe_cache"])
        self.assertEqual(ml.PROFILES["olmoe-1gib"].get("moe_cache_mb"), 0)
        self.assertEqual(ml.PROFILES["olmoe-1gib"]["budget_max_ram_mb"], 1024)
        self.assertEqual(ml.PROFILES["olmoe-1gib"]["memory_limit_bytes"], 1024 * 1024 ** 2)
        self.assertEqual(
            ml.PROFILES["olmoe-1gib"]["memory_limit_bytes"] - ml.MEMORY_HIGH_HEADROOM_BYTES,
            896 * 1024 ** 2,
        )
        self.assertIs(ml.PROFILES["olmoe-1gib"]["include_max_ram_run"], True)
        self.assertTrue(ml.PROFILES["olmoe-1gib"]["require_zero_moe_cache"])
        for key in (
            "default_prompt_tokens", "default_decode_tokens", "default_ctx_size",
            "default_threads", "expected_prompt_ids",
        ):
            self.assertEqual(
                ml.PROFILES["olmoe-1gib"][key], ml.PROFILES["olmoe"][key], key,
            )
        self.assertNotIn("--moe-cache-mb", base)
        self.assertNotIn("--moe-cache-mb", base_logits)
        olmoe_base = ml.build_run_cmd(
            rustllm, model, prompt, 8, 4, 256, stream=False, moe_cache_mb=0,
        )
        olmoe_stream = ml.build_run_cmd(
            rustllm, model, prompt, 8, 4, 256, stream=True, moe_cache_mb=0,
        )
        olmoe_budget = ml.build_run_cmd(
            rustllm, model, prompt, 8, 4, 256, stream=True,
            max_ram_mb=ml.PROFILES["olmoe"]["budget_max_ram_mb"], moe_cache_mb=0,
        )
        for cmd in (olmoe_base, olmoe_stream, olmoe_budget):
            self.assertEqual(cmd.count("--moe-cache-mb"), 1)
            self.assertEqual(cmd[cmd.index("--moe-cache-mb") + 1], "0")
        self.assertIn("--stream-weights", olmoe_budget)
        self.assertEqual(olmoe_budget.count("--max-ram"), 1)
        budget_idx = olmoe_budget.index("--max-ram")
        self.assertEqual(olmoe_budget[budget_idx + 1], "2048")
        self.assertEqual(
            olmoe_budget[:budget_idx] + olmoe_budget[budget_idx + 2:],
            olmoe_stream,
        )
        olmoe_base_logits = ml.build_logits_cmd(
            rustllm, model, prompt, 4, 256, Path("/out/c.bin"), stream=False,
            token_ids=[510, 5347, 273, 6181, 310], moe_cache_mb=0,
        )
        olmoe_stream_logits = ml.build_logits_cmd(
            rustllm, model, prompt, 4, 256, Path("/out/d.bin"), stream=True,
            token_ids=[510, 5347, 273, 6181, 310], moe_cache_mb=0,
        )
        for cmd in (olmoe_base_logits, olmoe_stream_logits):
            self.assertEqual(cmd.count("--moe-cache-mb"), 1)
            self.assertEqual(cmd[cmd.index("--moe-cache-mb") + 1], "0")

        # The 1 GiB OLMoE profile reuses the same workload/cache override and
        # caps its budgeted CLI run at 1024 MiB.
        olmoe_1gib_base = ml.build_run_cmd(
            rustllm, model, prompt, 8, 4, 256, stream=False, moe_cache_mb=0,
        )
        olmoe_1gib_stream = ml.build_run_cmd(
            rustllm, model, prompt, 8, 4, 256, stream=True, moe_cache_mb=0,
        )
        olmoe_1gib_budget = ml.build_run_cmd(
            rustllm, model, prompt, 8, 4, 256, stream=True,
            max_ram_mb=ml.PROFILES["olmoe-1gib"]["budget_max_ram_mb"], moe_cache_mb=0,
        )
        self.assertEqual(olmoe_1gib_base, olmoe_base)
        self.assertEqual(olmoe_1gib_stream, olmoe_stream)
        self.assertNotIn("--max-ram", olmoe_1gib_base)
        self.assertNotIn("--max-ram", olmoe_1gib_stream)
        self.assertIn("--no-repack", olmoe_1gib_base)
        self.assertIn("--stream-weights", olmoe_1gib_stream)
        self.assertIn("--stream-weights", olmoe_1gib_budget)
        self.assertEqual(olmoe_1gib_budget.count("--max-ram"), 1)
        idx_1gib = olmoe_1gib_budget.index("--max-ram")
        self.assertEqual(olmoe_1gib_budget[idx_1gib + 1], "1024")
        self.assertEqual(
            olmoe_1gib_budget[:idx_1gib] + olmoe_1gib_budget[idx_1gib + 2:],
            olmoe_1gib_stream,
        )
        for cmd in (olmoe_1gib_base, olmoe_1gib_stream, olmoe_1gib_budget):
            self.assertEqual(cmd.count("--moe-cache-mb"), 1)
            self.assertEqual(cmd[cmd.index("--moe-cache-mb") + 1], "0")
        olmoe_1gib_base_logits = ml.build_logits_cmd(
            rustllm, model, prompt, 4, 256, Path("/out/e.bin"), stream=False,
            token_ids=[510, 5347, 273, 6181, 310], moe_cache_mb=0,
        )
        olmoe_1gib_stream_logits = ml.build_logits_cmd(
            rustllm, model, prompt, 4, 256, Path("/out/f.bin"), stream=True,
            token_ids=[510, 5347, 273, 6181, 310], moe_cache_mb=0,
        )
        for cmd in (olmoe_1gib_base_logits, olmoe_1gib_stream_logits):
            self.assertEqual(cmd.count("--moe-cache-mb"), 1)
            self.assertEqual(cmd[cmd.index("--moe-cache-mb") + 1], "0")

    def test_tokenize_prompt_ids_uses_cli_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok = Path(tmp) / "fake-rustllm"
            tok.write_text("#!/bin/sh\nprintf '[510, 5347, 273, 6181, 310]\\n'\n")
            tok.chmod(0o755)
            self.assertEqual(
                ml.tokenize_prompt_ids(tok, Path("/models/m.gguf"), Path("/prompts/p.txt")),
                [510, 5347, 273, 6181, 310],
            )
            bad = Path(tmp) / "bad-rustllm"
            bad.write_text("#!/bin/sh\nprintf 'not-ids\\n'\n")
            bad.chmod(0o755)
            with self.assertRaises(ml.MemoryBenchError):
                ml.tokenize_prompt_ids(bad, Path("/models/m.gguf"), Path("/prompts/p.txt"))

    def test_validate_zero_heap_moe_cache_for_run_and_bench(self):
        stderr = (
            "loaded in 1 ms | prompt_tokens=5 | threads=4 backend=Auto kv=F16 ctx=256\n"
            "prefill 1.0 ms (5.0 tok/s) | TTFT 1.0 ms | decode 7 tok in 1.0 ms "
            "(7.0 tok/s) | generated 8 | VmHWM n/a\n"
            "moe cache: capacity 0 experts (0.0 MiB) | hits 0 misses 128 evictions 0 prefetches 128\n"
        )
        stats = ml.parse_rustllm_run_stats(stderr)
        self.assertEqual(stats["moe_cache_capacity"], 0)
        self.assertEqual(stats["moe_cache_bytes_mib"], 0.0)
        ml.validate_run_stats(
            stats, expected_prompt_tokens=5, decode_tokens=8, threads=4,
            require_zero_moe_cache=True,
        )
        with self.assertRaises(ml.MemoryBenchError):
            ml.validate_run_stats(
                {**stats, "moe_cache_capacity": 1},
                expected_prompt_tokens=5, decode_tokens=8, threads=4,
                require_zero_moe_cache=True,
            )
        with self.assertRaises(ml.MemoryBenchError):
            ml.validate_run_stats(
                {**stats, "moe_cache_bytes_mib": 0.5},
                expected_prompt_tokens=5, decode_tokens=8, threads=4,
                require_zero_moe_cache=True,
            )

        valid = {
            "prompt_tokens": 5, "threads": 4, "ctx_size": 256,
            "decode_tokens_requested": 9, "decode_tokens_measured": 8,
            "generated_tokens": 9, "stream_weights": True,
            "moe_cache_capacity": 0, "moe_cache_bytes": 0,
        }
        ml.validate_bench_json(
            valid, expected_prompt_tokens=5, decode_tokens=8, threads=4, ctx_size=256,
            require_zero_moe_cache=True,
        )
        for patch in ({"moe_cache_capacity": 1}, {"moe_cache_bytes": 64}):
            with self.assertRaises(ml.MemoryBenchError):
                ml.validate_bench_json(
                    {**valid, **patch},
                    expected_prompt_tokens=5, decode_tokens=8, threads=4, ctx_size=256,
                    require_zero_moe_cache=True,
                )

    def test_text_parity_ignores_auxiliary_validation_failure_but_not_bad_run(self):
        stats = {"generated": 8, "decode_tokens": 7}
        baseline = {
            "exit_status": 0, "launch_error": None, "timed_out": False,
            "oom_killed": False, "procs_remaining": [], "stdout": "same\n",
            "run_stats": stats, "ok": False,
            "validation_error": "moe_cache_capacity=16 (expected 0)",
        }
        stream = {
            **baseline, "ok": True, "validation_error": None,
        }
        self.assertTrue(ml.run_execution_eligible_for_text_parity(baseline, 8))
        parity = ml.compare_run_text_parity(baseline, stream, 8)
        self.assertIsNotNone(parity)
        self.assertTrue(parity["exact_match"])
        # Auxiliary validation failure remains visible/failing on the case.
        self.assertFalse(baseline["ok"])
        for patch in (
            {"exit_status": -9},
            {"timed_out": True},
            {"oom_killed": True},
            {"launch_error": "failed to start"},
            {"procs_remaining": ["123"]},
            {"run_stats": None},
            {"run_stats": {"generated": 7, "decode_tokens": 7}},
            {"run_stats": {"generated": 8, "decode_tokens": 6}},
        ):
            bad = {**baseline, **patch}
            self.assertFalse(ml.run_execution_eligible_for_text_parity(bad, 8), patch)
            self.assertIsNone(ml.compare_run_text_parity(bad, stream, 8), patch)
            self.assertIsNone(ml.compare_run_text_parity(stream, bad, 8), patch)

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
                }, {
                    "name": "stream-weights-bench",
                    "exit_status": 0, "oom_killed": False,
                    "peak_memory_mib": 3968.96, "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "storage_read_mib": 67751.6, "storage_read_gib": 66.164,
                    "storage_read_device": "259:0",
                    "storage_read_source": "single_device_fallback",
                    "duration_s": 150.2,
                    "parsed": {"peak_rss_mb": 595.77},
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
            self.assertIn("595.77 (bench peak_rss_mb surrogate)", report)

    def test_report_describes_olmoe_2gib_gate_with_budget_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            limit = 2 * 1024 ** 3
            summary = {
                "status": "passed",
                "exit_code": 0,
                "manifest": {
                    "profile": "olmoe",
                    "memory_limit_bytes": limit,
                    "memory_high_bytes": limit - 128 * 1024 ** 2,
                    "model": {"path": "/tmp/olmoe.gguf", "bytes": 4213512672},
                    "kernel": {"kernel_release": "test", "mount": "/sys/fs/cgroup"},
                    "workload": {"budget_run_max_ram_mb": 2048},
                },
                "kernel_probe": {},
                "cases": [{
                    "name": "stream-weights-run",
                    "exit_status": 0, "oom_killed": False,
                    "peak_memory_mib": 2048.0, "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "storage_read_mib": 100.0, "storage_read_gib": 0.1,
                    "storage_read_device": "259:0",
                    "storage_read_source": "backing_device:259:0",
                    "duration_s": 10.0,
                    "run_stats": {
                        "vm_hwm_mib": 700.0, "prefill_tok_s": 2.0,
                        "ttft_ms": 2500.0, "decode_tok_s": 1.5, "generated": 8,
                        "moe_cache_capacity": 0, "moe_cache_bytes_mib": 0.0,
                    },
                }, {
                    "name": "baseline-run-no-repack",
                    "exit_status": 0, "oom_killed": False,
                    "peak_memory_mib": 2048.0, "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "storage_read_mib": 100.0, "storage_read_gib": 0.1,
                    "storage_read_device": "259:0",
                    "storage_read_source": "backing_device:259:0",
                    "duration_s": 10.0,
                    "run_stats": {
                        "vm_hwm_mib": 1871.2, "prefill_tok_s": 1.0,
                        "ttft_ms": 4800.0, "decode_tok_s": 2.3, "generated": 8,
                        "moe_cache_capacity": 0, "moe_cache_bytes_mib": 0.0,
                    },
                }, {
                    "name": "stream-weights-max-ram-2048-run",
                    "exit_status": 0, "oom": False, "oom_killed": False,
                    "peak_memory_mib": 1920.5, "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "cold_eviction": [{"resident_pages": 0}],
                    "storage_read_mib": 2100.25, "storage_read_gib": 2.051,
                    "storage_read_device": "259:0",
                    "storage_read_source": "backing_device:259:0",
                    "duration_s": 6.75,
                    "run_stats": {
                        "vm_hwm_mib": 143.0, "prefill_tok_s": 1.2,
                        "ttft_ms": 4100.0, "decode_tok_s": 2.5, "generated": 8,
                        "moe_cache_capacity": 0, "moe_cache_bytes_mib": 0.0,
                    },
                }],
                "parity": {
                    "text": {"exact_match": True, "baseline_bytes": 17, "stream_bytes": 17},
                    "text_budget": {"exact_match": True, "baseline_bytes": 17, "stream_bytes": 17},
                    "logits": {"passed": True, "cosine": 1.0, "max_abs": 0.0,
                               "baseline_top": 7785, "stream_top": 7785},
                    "generated": {"baseline": 8, "stream": 8, "budget": 8, "requested": 8},
                },
                "llama_bench": {"skipped": True},
                "warnings": [], "errors": [],
            }
            out = Path(tmp)
            ml.write_report(out, summary)
            report = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("# 2 GiB cgroup v2 memory benchmark (OLMoE-1B-7B gate)", report)
            self.assertIn(f"`memory.max={limit}` bytes (2 GiB)", report)
            self.assertIn("`memory.high=1920 MiB`", report)
            self.assertNotIn("omitted for this profile", report)
            self.assertIn("baseline `8`, stream `8`, budget `8`", report)
            self.assertIn("--stream-weights --max-ram 2048", report)
            self.assertIn("stream-weights-max-ram-2048-run", report)
            self.assertIn(
                "Budget run cgroup parity: exit `0`, OOM event `False`, OOM kill `False`, "
                "peak `1920.5` MiB (Peak<=cap `True`, over `0` B), swap `0` B, "
                "cold resident pages `0`, read `2100.25` MiB / `2.051` GiB "
                "(259:0 / backing_device:259:0), wall `6.75` s",
                report,
            )
            self.assertIn(
                "Zero MoE heap cache: baseline `capacity 0 experts (0.0 MiB)`, "
                "stream `capacity 0 experts (0.0 MiB)`, "
                "budget `capacity 0 experts (0.0 MiB)`",
                report,
            )

    def test_report_describes_olmoe_1gib_gate_with_budget_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            limit = 1024 * 1024 ** 2
            summary = {
                "status": "passed",
                "exit_code": 0,
                "manifest": {
                    "profile": "olmoe-1gib",
                    "memory_limit_bytes": limit,
                    "memory_high_bytes": limit - 128 * 1024 ** 2,
                    "model": {"path": "/tmp/olmoe.gguf", "bytes": 4213512672},
                    "kernel": {"kernel_release": "test", "mount": "/sys/fs/cgroup"},
                    "workload": {"budget_run_max_ram_mb": 1024},
                },
                "kernel_probe": {},
                "cases": [{
                    "name": "baseline-run-no-repack",
                    "exit_status": 0, "oom_killed": False,
                    "peak_memory_mib": 1024.0, "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "storage_read_mib": 100.0, "storage_read_gib": 0.1,
                    "storage_read_device": "259:0",
                    "storage_read_source": "backing_device:259:0",
                    "duration_s": 10.0,
                    "run_stats": {
                        "vm_hwm_mib": 900.0, "prefill_tok_s": 1.0,
                        "ttft_ms": 4800.0, "decode_tok_s": 2.3, "generated": 8,
                        "moe_cache_capacity": 0, "moe_cache_bytes_mib": 0.0,
                    },
                }, {
                    "name": "stream-weights-run",
                    "exit_status": 0, "oom_killed": False,
                    "peak_memory_mib": 1024.0, "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "storage_read_mib": 100.0, "storage_read_gib": 0.1,
                    "storage_read_device": "259:0",
                    "storage_read_source": "backing_device:259:0",
                    "duration_s": 10.0,
                    "run_stats": {
                        "vm_hwm_mib": 143.0, "prefill_tok_s": 1.0,
                        "ttft_ms": 4700.0, "decode_tok_s": 2.4, "generated": 8,
                        "moe_cache_capacity": 0, "moe_cache_bytes_mib": 0.0,
                    },
                }, {
                    "name": "stream-weights-max-ram-1024-run",
                    "exit_status": 0, "oom": False, "oom_killed": False,
                    "peak_memory_mib": 896.5, "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "cold_eviction": [{"resident_pages": 0}],
                    "storage_read_mib": 1500.25, "storage_read_gib": 1.465,
                    "storage_read_device": "259:0",
                    "storage_read_source": "backing_device:259:0",
                    "duration_s": 15.5,
                    "run_stats": {
                        "vm_hwm_mib": 143.0, "prefill_tok_s": 0.6,
                        "ttft_ms": 8200.0, "decode_tok_s": 0.5, "generated": 8,
                        "moe_cache_capacity": 0, "moe_cache_bytes_mib": 0.0,
                    },
                }],
                "parity": {
                    "text": {"exact_match": True, "baseline_bytes": 17, "stream_bytes": 17},
                    "text_budget": {"exact_match": True, "baseline_bytes": 17, "stream_bytes": 17},
                    "logits": {"passed": True, "cosine": 1.0, "max_abs": 0.0,
                               "baseline_top": 7785, "stream_top": 7785},
                    "generated": {"baseline": 8, "stream": 8, "budget": 8, "requested": 8},
                },
                "llama_bench": {"skipped": True},
                "warnings": [], "errors": [],
            }
            out = Path(tmp)
            ml.write_report(out, summary)
            report = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("# 1 GiB cgroup v2 memory benchmark (OLMoE-1B-7B 1 GiB gate)", report)
            self.assertIn(f"`memory.max={limit}` bytes (1 GiB)", report)
            self.assertIn("`memory.high=896 MiB`", report)
            self.assertIn("--stream-weights --max-ram 1024", report)
            self.assertIn("stream-weights-max-ram-1024-run", report)
            self.assertIn("baseline `8`, stream `8`, budget `8`", report)
            self.assertIn("Budget run cgroup parity", report)
            self.assertIn(
                "Zero MoE heap cache: baseline `capacity 0 experts (0.0 MiB)`, "
                "stream `capacity 0 experts (0.0 MiB)`, "
                "budget `capacity 0 experts (0.0 MiB)`",
                report,
            )

    def test_olmoe_profile_cli_defaults_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with mock.patch.object(ml, "run_benchmark", return_value=0) as run:
                rc = ml.main([
                    "--profile", "olmoe", "-m", "m.gguf",
                    "--prompt-file", "p.txt", "-o", str(out),
                ])
            self.assertEqual(rc, 0)
            args = run.call_args.args[0]
            self.assertEqual(args.profile, "olmoe")
            self.assertEqual(args.prompt_tokens, 5)
            self.assertEqual(args.decode_tokens, 8)
            self.assertEqual(args.ctx_size, 256)
            self.assertEqual(args.threads, 4)

            with mock.patch.object(ml, "run_benchmark", return_value=0) as run:
                ml.main([
                    "--profile", "olmoe", "--prompt-tokens", "6",
                    "--decode-tokens", "4", "--ctx-size", "128", "--threads", "2",
                    "-m", "m.gguf", "--prompt-file", "p.txt", "-o", str(out),
                ])
            args = run.call_args.args[0]
            self.assertEqual(
                (args.prompt_tokens, args.decode_tokens, args.ctx_size, args.threads),
                (6, 4, 128, 2),
            )

            with mock.patch.object(ml, "run_benchmark", return_value=0) as run:
                ml.main([
                    "--profile", "olmoe-1gib", "-m", "m.gguf",
                    "--prompt-file", "p.txt", "-o", str(out),
                ])
            self.assertEqual(run.call_args.args[0].profile, "olmoe-1gib")
            args = run.call_args.args[0]
            self.assertEqual(
                (args.prompt_tokens, args.decode_tokens, args.ctx_size, args.threads),
                (5, 8, 256, 4),
            )

            with mock.patch.object(ml, "run_benchmark", return_value=0) as run:
                ml.main([
                    "--profile", "olmoe-1gib", "--prompt-tokens", "6",
                    "--decode-tokens", "4", "--ctx-size", "128", "--threads", "2",
                    "-m", "m.gguf", "--prompt-file", "p.txt", "-o", str(out),
                ])
            args = run.call_args.args[0]
            self.assertEqual(args.profile, "olmoe-1gib")
            self.assertEqual(
                (args.prompt_tokens, args.decode_tokens, args.ctx_size, args.threads),
                (6, 4, 128, 2),
            )

            with mock.patch.object(ml, "run_benchmark", return_value=0) as run:
                ml.main([
                    "--profile", "qwen", "--prompt-tokens", "21",
                    "-m", "m.gguf", "--prompt-file", "p.txt", "-o", str(out),
                ])
            args = run.call_args.args[0]
            self.assertEqual(args.profile, "qwen")
            self.assertEqual(
                (args.prompt_tokens, args.decode_tokens, args.ctx_size, args.threads),
                (21, 16, 2048, 4),
            )

            with mock.patch.object(ml, "run_benchmark", return_value=0), \
                    mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as raised:
                    ml.main([
                        "--profile", "qwen", "-m", "m.gguf",
                        "--prompt-file", "p.txt", "-o", str(out),
                    ])
            self.assertEqual(raised.exception.code, 2)

            with mock.patch.object(ml, "run_benchmark", return_value=0) as run:
                ml.main([
                    "--profile", "olmoe", "--llama-run", "/bin/llama-run",
                    "-m", "m.gguf", "--prompt-file", "p.txt", "-o", str(out),
                ])
            self.assertEqual(run.call_args.args[0].llama_run, "/bin/llama-run")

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


class LlamaRunValidationTest(unittest.TestCase):
    def _validate(self, payload):
        return ml.validate_llama_run_json(
            payload,
            expected_model=Path("/models/m.gguf"),
            expected_model_bytes=12345,
            expected_prompt_token_ids=[510, 5347, 273, 6181, 310],
            expected_decode_tokens=8,
            expected_threads=4,
            expected_ctx_size=256,
        )

    def test_parse_and_validate_successful_llama_run(self):
        payload = make_llama_run_payload()
        parsed = ml.parse_llama_run_json(json.dumps(payload) + "\n")
        derived = self._validate(parsed)
        self.assertEqual(derived["generated_bytes"], b"Paris.")
        stats = derived["llama_stats"]
        self.assertEqual(stats["prompt_tokens"], 5)
        self.assertEqual(stats["threads"], 4)
        self.assertEqual(stats["ctx"], 256)
        self.assertEqual(stats["generated"], 8)
        self.assertEqual(stats["n_gen_requested"], 8)
        self.assertEqual(stats["decode_tokens"], 7)
        self.assertEqual(stats["decode_calls"], 7)
        self.assertFalse(stats["stopped_on_eog"])
        self.assertEqual(stats["stop_reason"], "max_tokens")
        for bad in ("", "not json\n", "[1]\n", "{}\n trailing\n"):
            with self.subTest(bad=bad):
                with self.assertRaises(ml.MemoryBenchError):
                    ml.parse_llama_run_json(bad)

    def test_validate_llama_run_rejects_exact_constraint_mismatches(self):
        invalid_patches = {
            "schema": {"schema": 2},
            "bool schema": {"schema": True},
            "engine": {"engine": "rustllm"},
            "empty llama_version": {"llama_version": ""},
            "empty llama_commit": {"llama_commit": " "},
            "wrong model": {"model": "/models/other.gguf"},
            "wrong model bytes": {"model_file_bytes": 12346},
            "negative tensor bytes": {"model_tensor_bytes": -1},
            "negative params": {"model_params": -1},
            "wrong prompt ids": {"prompt_token_ids": [510, 5347, 273, 6181, 311]},
            "wrong prompt count": {"prompt_tokens": 6},
            "wrong n_gen": {"n_gen_requested": 16},
            "wrong threads": {"threads": 2},
            "wrong threads_batch": {"threads_batch": 2},
            "wrong ctx requested": {"ctx_size_requested": 2048},
            "wrong ctx actual": {"ctx_size": 2048},
            "wrong kv": {"kv_cache": "q8_0"},
            "wrong gpu layers": {"gpu_layers": 1},
            "wrong devices": {"devices": "gpu"},
            "wrong load mode": {"load_mode": "ram"},
            "wrong lazy mode": {"lazy_mode": "on"},
            "extra bufts": {"use_extra_bufts": True},
            "warmup": {"warmup": True},
            "not greedy": {"greedy": False},
            "explicit eog source": {"eog_source": "explicit"},
            "zero batch": {"batch_size": 0},
            "zero ubatch": {"ubatch_size": 0},
            "negative timing": {"decode_ms": -1.0},
            "shorter generated ids": {"generated_token_ids": [1, 2]},
            "generated count": {"generated_tokens": 7},
            "generated over n_gen": {"generated_tokens": 9},
            "bad hex": {"generated_bytes_hex": "zz"},
            "odd hex": {"generated_bytes_hex": "abc"},
            "uppercase hex": {"generated_bytes_hex": "AA"},
            "byte length mismatch": {"generated_bytes_len": 1},
            "stop reason inconsistent": {"stop_reason": "eog"},
            "eog token without stop": {"eog_token": 5},
            "wrong decode calls": {"decode_calls": 8},
            "wrong measured": {"decode_tokens_measured": 8},
        }
        for label, patch in invalid_patches.items():
            with self.subTest(label=label):
                payload = make_llama_run_payload()
                payload.update(patch)
                with self.assertRaises(ml.MemoryBenchError):
                    self._validate(payload)

    def test_validate_llama_run_eog_semantics(self):
        payload = make_llama_run_payload(
            generated_token_ids=[1, 2, 3],
            generated_bytes=b"abc",
            stopped_on_eog=True,
            eog_token=999,
        )
        derived = self._validate(payload)
        self.assertEqual(derived["generated_bytes"], b"abc")
        self.assertTrue(derived["llama_stats"]["stopped_on_eog"])
        self.assertEqual(derived["llama_stats"]["generated"], 3)
        self.assertEqual(derived["llama_stats"]["decode_calls"], 3)
        self.assertEqual(derived["llama_stats"]["decode_tokens"], 2)
        self.assertEqual(derived["llama_stats"]["eog_token"], 999)
        immediate = make_llama_run_payload(
            generated_token_ids=[],
            generated_bytes=b"",
            stopped_on_eog=True,
            eog_token=999,
        )
        derived_immediate = self._validate(immediate)
        self.assertEqual(derived_immediate["generated_bytes"], b"")
        self.assertEqual(derived_immediate["llama_stats"]["generated"], 0)
        self.assertEqual(derived_immediate["llama_stats"]["decode_calls"], 0)
        self.assertEqual(derived_immediate["llama_stats"]["decode_tokens"], 0)

        eog_base = make_llama_run_payload(
            generated_token_ids=[1, 2, 3],
            generated_bytes=b"abc",
            stopped_on_eog=True,
            eog_token=999,
        )
        invalid_eog = {
            "wrong reason": {"stop_reason": "max_tokens"},
            "missing eog token": {"eog_token": None},
            "eog token emitted": {"eog_token": 2},
            "eog at n_gen": {
                "generated_token_ids": list(range(1, 9)),
                "generated_tokens": 8,
                "decode_calls": 8,
                "decode_tokens_measured": 7,
            },
            "wrong decode calls": {"decode_calls": 2},
            "wrong measured": {"decode_tokens_measured": 3},
            "not bool": {"stopped_on_eog": "yes"},
        }
        for label, patch in invalid_eog.items():
            with self.subTest(label=label):
                payload = {**eog_base, **patch}
                with self.assertRaises(ml.MemoryBenchError):
                    self._validate(payload)

    def test_compare_llama_run_text_strips_only_single_cli_newline(self):
        matched = ml.compare_llama_run_text(b"Paris.", "Paris.\n")
        self.assertTrue(matched["exact_match"])
        self.assertTrue(matched["rustllm_trailing_newline_stripped"])
        self.assertEqual(matched["llama_bytes_len"], 6)
        self.assertEqual(matched["rustllm_bytes_len"], 6)
        self.assertEqual(matched["rustllm_raw_bytes_len"], 7)
        no_newline = ml.compare_llama_run_text(b"Paris.", "Paris.")
        self.assertTrue(no_newline["exact_match"])
        self.assertFalse(no_newline["rustllm_trailing_newline_stripped"])
        extra_newline = ml.compare_llama_run_text(b"Paris.", "Paris.\n\n")
        self.assertFalse(extra_newline["exact_match"])
        self.assertEqual(extra_newline["rustllm_bytes_len"], 7)
        generated_newline = ml.compare_llama_run_text(b"Paris.\n", "Paris.\n\n")
        self.assertTrue(generated_newline["exact_match"])
        self.assertEqual(generated_newline["llama_bytes_len"], 7)
        crlf = ml.compare_llama_run_text(b"Paris.", "Paris.\r\n")
        self.assertFalse(crlf["exact_match"])
        self.assertEqual(crlf["rustllm_bytes_len"], 7)
        mismatch = ml.compare_llama_run_text(b"Paris.", "London.\n")
        self.assertFalse(mismatch["exact_match"])
        empty = ml.compare_llama_run_text(b"", "\n")
        self.assertTrue(empty["exact_match"])
        self.assertEqual(empty["rustllm_bytes_len"], 0)

    def test_report_reports_llama_run_peak_read_wall_throughput_and_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            limit = 2 * 1024 ** 3
            llama_payload = make_llama_run_payload()
            summary = {
                "status": "passed",
                "exit_code": 0,
                "manifest": {
                    "profile": "olmoe",
                    "memory_limit_bytes": limit,
                    "memory_high_bytes": limit - 128 * 1024 ** 2,
                    "model": {"path": "/tmp/olmoe.gguf", "bytes": 123},
                    "kernel": {"kernel_release": "test", "mount": "/sys/fs/cgroup"},
                    "workload": {"budget_run_max_ram_mb": None},
                },
                "kernel_probe": {},
                "cases": [],
                "parity": {
                    "text": {"exact_match": True, "baseline_bytes": 7, "stream_bytes": 7},
                    "logits": {"passed": True, "cosine": 1.0, "max_abs": 0.0,
                               "baseline_top": 1, "stream_top": 1},
                    "generated": {"baseline": 8, "stream": 8, "budget": None, "requested": 8},
                },
                "llama_run": {
                    "name": "llama-run-cpu",
                    "status": "passed",
                    "exit_status": 0,
                    "oom_killed": False,
                    "peak_memory_mib": 1500.5,
                    "peak_at_or_below_limit": True,
                    "peak_over_configured_max_bytes": 0,
                    "swap_current_bytes": 0,
                    "storage_read_mib": 4213.5,
                    "storage_read_gib": 4.115,
                    "storage_read_device": "252:0",
                    "storage_read_source": "backing_device:252:0",
                    "duration_s": 12.5,
                    "llama_stats": ml.validate_llama_run_json(
                        llama_payload,
                        expected_model=Path("/models/m.gguf"),
                        expected_model_bytes=12345,
                        expected_prompt_token_ids=[510, 5347, 273, 6181, 310],
                        expected_decode_tokens=8,
                        expected_threads=4,
                        expected_ctx_size=256,
                    )["llama_stats"],
                    "text_parity": ml.compare_llama_run_text(b"Paris.", "Paris.\n"),
                },
                "llama_bench": {"skipped": True},
                "warnings": [],
                "errors": [],
            }
            out = Path(tmp)
            ml.write_report(out, summary)
            report = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("## llama.cpp CPU matched real prompt", report)
            self.assertIn("Status: **passed**", report)
            self.assertIn("1500.5", report)
            self.assertIn("4213.5", report)
            self.assertIn("wall 12.5 s", report)
            self.assertIn("prefill 2.5 tok/s", report)
            self.assertIn("decode 2.0 tok/s", report)
            self.assertIn("Byte parity vs rustllm run stdout: **True**", report)


class LlamaRunFlowTest(unittest.TestCase):
    LIMIT = 2 * 1024 ** 3
    PROFILE_SPECS = {
        "olmoe": (2 * 1024 ** 3, 2048),
        "olmoe-1gib": (1024 * 1024 ** 2, 1024),
    }
    PROMPT_IDS = [510, 5347, 273, 6181, 310]
    BASELINE_TEXT = "Paris.\n"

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
                "memory_high_bytes": limit - 128 * 1024 ** 2,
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
            "storage_read_bytes": 4096,
            "storage_read_mib": 0.004,
            "storage_read_gib": 0.0,
            "storage_read_device": "252:0",
            "storage_read_source": "backing_device:252:0",
            "storage_read_is_fallback": False,
            "oom": False,
            "oom_killed": False,
            "oom_kill": 0,
        }
        result.update(overrides)
        return result

    def _run_scenario(self, scenario, profile="olmoe"):
        limit, budget = self.PROFILE_SPECS[profile]
        budget_case_name = f"stream-weights-max-ram-{budget}-run"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_bytes(b"0123456789")
            prompt = root / "prompt.txt"
            prompt.write_text("The capital of France is", encoding="utf-8")
            rustllm = root / "rustllm"
            rustllm.write_text("#!/bin/sh\nexit 0\n")
            rustllm.chmod(0o755)
            rustllm_bench = root / "rustllm-bench"
            rustllm_bench.write_text("#!/bin/sh\nexit 0\n")
            rustllm_bench.chmod(0o755)
            llama_run = root / "llama-run"
            llama_run.write_text("#!/bin/sh\nexit 0\n")
            llama_run.chmod(0o755)
            out = root / "out"
            run_stderr = (
                "loaded in 1.0 ms | prompt_tokens=5 | threads=4 backend=Auto kv=F16 ctx=256\n"
                "prefill 1.0 ms (5.0 tok/s) | TTFT 1.0 ms | decode 7 tok in 7.0 ms "
                "(1.0 tok/s) | generated 8 | VmHWM n/a\n"
                "moe cache: capacity 0 experts (0.0 MiB) | hits 0 misses 128 evictions 0 "
                "prefetches 128\n"
            )
            bench_json = {
                "prompt_tokens": 5, "threads": 4, "ctx_size": 256,
                "decode_tokens_requested": 9, "decode_tokens_measured": 8,
                "generated_tokens": 9, "stream_weights": True,
                "moe_cache_capacity": 0, "moe_cache_bytes": 0,
            }
            calls = []

            def fake_run(manager, name, cmd, *, timeout, cold_files=(), backing_devices=(), **kwargs):
                calls.append((name, list(cmd)))
                result = self._result(name, list(cmd), limit=limit)
                if name in (
                    "baseline-run-no-repack", "stream-weights-run",
                    budget_case_name,
                ):
                    result["stdout"] = self.BASELINE_TEXT
                    result["stderr"] = run_stderr
                    if "--token-trace" in cmd:
                        trace_path = Path(cmd[cmd.index("--token-trace") + 1])
                        trace_path.write_text(json.dumps({
                            "schema": 1,
                            "engine": "rustllm",
                            "prompt_token_ids": list(self.PROMPT_IDS),
                            "prompt_tokens": len(self.PROMPT_IDS),
                            "generated_token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
                            "generated_tokens": 8,
                            "stopped_on_eog": False,
                            "eog_token": None,
                            "stop_reason": "max_tokens",
                        }) + "\n", encoding="utf-8")
                    if name == "baseline-run-no-repack" and scenario == "baseline_aux_fail":
                        result["stderr"] = run_stderr.replace(
                            "capacity 0 experts (0.0 MiB)",
                            "capacity 16 experts (2.0 MiB)",
                        )
                    if name == budget_case_name:
                        if scenario == "budget_bad_cache":
                            result["stderr"] = run_stderr.replace(
                                "capacity 0 experts (0.0 MiB)",
                                "capacity 16 experts (2.0 MiB)",
                            )
                        elif scenario == "budget_text_mismatch":
                            result["stdout"] = "London.\n"
                        elif scenario == "budget_count_mismatch":
                            result["stderr"] = run_stderr.replace(
                                "decode 7 tok in 7.0 ms (1.0 tok/s) | generated 8",
                                "decode 6 tok in 7.0 ms (1.0 tok/s) | generated 7",
                            )
                        elif scenario == "budget_oom":
                            result.update({
                                "exit_status": -9, "exit_code": -9, "signal": 9,
                                "oom": True, "oom_killed": True, "oom_kill": 1,
                                "stdout": "", "stderr": "killed",
                            })
                        elif scenario == "budget_planner_reject":
                            result.update({
                                "exit_status": 2, "exit_code": 2,
                                "stdout": "", "stderr": "model does not fit the CPU memory budget",
                            })
                        elif scenario == "budget_swap":
                            result.update({
                                "swap_current_bytes": 4096,
                                "exit_status": 1, "exit_code": 1,
                            })
                        elif scenario == "budget_cold":
                            result["cold_eviction"] = [{"resident_pages": 1}]
                        elif scenario == "budget_read_zero":
                            result.update({
                                "storage_read_bytes": 0,
                                "storage_read_mib": 0.0, "storage_read_gib": 0.0,
                            })
                        elif scenario == "budget_peak_over":
                            over_peak = limit + 1024 * 1024
                            result.update({
                                "peak_memory_bytes": over_peak,
                                "peak_memory_mib": round(over_peak / (1024.0 * 1024.0), 3),
                                "peak_at_or_below_limit": False,
                                "peak_over_configured_max_bytes": 1024 * 1024,
                                "peak_minus_configured_max_bytes": 1024 * 1024,
                            })
                        elif scenario == "budget_wall_zero":
                            result["duration_s"] = 0.0
                elif name == "stream-weights-bench":
                    result["stdout"] = json.dumps(bench_json) + "\n"
                elif "logits" in name:
                    out_path = Path(cmd[cmd.index("-o") + 1])
                    out_path.write_bytes(struct.pack("<4f", 0.1, 2.0, -1.0, 0.5))
                elif name == "llama-run-cpu":
                    if scenario in ("success", "baseline_aux_fail", "same_bytes_different_ids"):
                        payload = make_llama_run_payload(
                            model=str(model.resolve()),
                            model_file_bytes=model.stat().st_size,
                            prompt_token_ids=self.PROMPT_IDS,
                            n_gen=8,
                            threads=4,
                            ctx=256,
                            generated_token_ids=(
                                [1, 2, 3, 4, 5, 6, 7, 9]
                                if scenario == "same_bytes_different_ids"
                                else [1, 2, 3, 4, 5, 6, 7, 8]
                            ),
                            generated_bytes=b"Paris.",
                        )
                        result["stdout"] = json.dumps(payload) + "\n"
                    elif scenario == "oom":
                        result.update({
                            "exit_status": -9, "exit_code": -9, "signal": 9,
                            "oom": True, "oom_killed": True, "oom_kill": 1,
                            "stdout": "", "stderr": "killed",
                        })
                    elif scenario == "llama_failed":
                        result.update({
                            "exit_status": 1, "exit_code": 1,
                            "stdout": "", "stderr": "llama-run failed",
                        })
                    elif scenario == "malformed":
                        result["stdout"] = "not json\n"
                    elif scenario == "mismatch":
                        payload = make_llama_run_payload(
                            model=str(model.resolve()),
                            model_file_bytes=model.stat().st_size,
                            prompt_token_ids=self.PROMPT_IDS,
                            n_gen=8,
                            threads=4,
                            ctx=256,
                            generated_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
                            generated_bytes=b"Other.",
                        )
                        result["stdout"] = json.dumps(payload) + "\n"
                return result

            args = SimpleNamespace(
                profile=profile,
                model=model,
                rustllm=str(rustllm),
                rustllm_bench=rustllm_bench,
                llama_bench=None,
                llama_run=str(llama_run),
                prompt_file=prompt,
                parity_prompt_file=prompt,
                prompt_tokens=5,
                decode_tokens=8,
                threads=4,
                ctx_size=256,
                timeout=60,
                out=out,
            )
            kernel_info = {
                "cgroup_version": 2,
                "mount": "/sys/fs/cgroup",
                "kernel_release": "test",
            }
            with mock.patch.object(ml, "probe_cli_stream_weights", return_value="usage"), \
                    mock.patch.object(
                        ml, "tokenize_prompt_ids", return_value=list(self.PROMPT_IDS),
                    ), \
                    mock.patch.object(
                        ml.CgroupManager, "prepare_root", return_value=kernel_info,
                    ), \
                    mock.patch.object(
                        ml, "verify_kernel_enforcement", return_value={"passed": True},
                    ), \
                    mock.patch.object(
                        ml, "filesystem_device_candidates", return_value=["252:0"],
                    ), \
                    mock.patch.object(ml, "run_in_cgroup", side_effect=fake_run):
                rc = ml.run_benchmark(args)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            report = (out / "report.md").read_text(encoding="utf-8")
            case_file_exists = (out / "llama-run-cpu.json").is_file()
            return rc, summary, calls, llama_run, model, report, case_file_exists

    def test_llama_run_success_records_validation_and_byte_parity(self):
        rc, summary, calls, llama_run, model, report, case_file_exists = self._run_scenario("success")
        self.assertEqual(rc, 0)
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["errors"], [])
        self.assertEqual(
            [name for name, _ in calls],
            [
                "baseline-run-no-repack",
                "stream-weights-run",
                "stream-weights-max-ram-2048-run",
                "stream-weights-bench",
                "baseline-logits-no-repack",
                "stream-weights-logits",
                "llama-run-cpu",
            ],
        )
        self.assertEqual(summary["manifest"]["workload"]["budget_run_max_ram_mb"], 2048)
        self.assertEqual(summary["parity"]["generated"]["budget"], 8)
        self.assertTrue(summary["parity"]["generated"]["match"])
        self.assertTrue(summary["parity"]["text_budget"]["exact_match"])
        budget_case = next(
            c for c in summary["cases"]
            if c["name"] == "stream-weights-max-ram-2048-run"
        )
        self.assertTrue(budget_case["required"])
        self.assertTrue(budget_case["ok"])
        self.assertFalse(budget_case["oom_killed"])
        self.assertEqual(budget_case["swap_current_bytes"], 0)
        self.assertEqual(budget_case["peak_over_configured_max_bytes"], 0)
        self.assertEqual(budget_case["cold_eviction"][0]["resident_pages"], 0)
        self.assertGreater(budget_case["storage_read_bytes"], 0)
        self.assertGreater(budget_case["duration_s"], 0)
        self.assertEqual(budget_case["run_stats"]["moe_cache_capacity"], 0)
        self.assertEqual(budget_case["run_stats"]["moe_cache_bytes_mib"], 0.0)
        budget_call = next(
            cmd for name, cmd in calls if name == "stream-weights-max-ram-2048-run"
        )
        trace_path = Path(budget_call[budget_call.index("--token-trace") + 1])
        self.assertTrue(str(trace_path).endswith("stream-weights-max-ram-2048-run.trace.json"))
        expected_budget = ml.build_run_cmd(
            Path(summary["manifest"]["tools"]["rustllm"]), model.resolve(),
            Path(summary["manifest"]["prompts"]["prompt"]),
            8, 4, 256, stream=True, max_ram_mb=2048, moe_cache_mb=0,
            token_trace=trace_path,
        )
        self.assertEqual(budget_call, expected_budget)
        self.assertEqual(budget_case["token_trace"]["generated_token_ids"], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertTrue(summary["parity"]["token_trace"]["baseline_vs_stream"]["exact_match"])
        self.assertTrue(summary["parity"]["token_trace"]["baseline_vs_budget"]["exact_match"])
        self.assertTrue(summary["parity"]["llama_run_trace"]["exact_match"])
        plan_logs = summary["manifest"]["plan_logs"]
        self.assertEqual(
            [entry["path"] for entry in plan_logs],
            ["plan-baseline.txt", "plan-stream-max-ram.txt"],
        )
        self.assertTrue(all(entry["measured_cgroup"] is False for entry in plan_logs))
        self.assertTrue(all(entry["before_cold_eviction"] is True for entry in plan_logs))
        self.assertIn("plan-baseline.txt", report)
        self.assertIn("plan-stream-max-ram.txt", report)
        self.assertIn("--stream-weights", budget_call)
        self.assertEqual(budget_call[budget_call.index("--max-ram") + 1], "2048")
        self.assertEqual(budget_call[budget_call.index("--moe-cache-mb") + 1], "0")
        self.assertIn("--stream-weights --max-ram 2048", report)
        self.assertIn("baseline `8`, stream `8`, budget `8`", report)
        self.assertIn("Budget run cgroup parity", report)
        case = summary["llama_run"]
        self.assertEqual(case["status"], "passed")
        self.assertFalse(case["required"])
        self.assertTrue(case["process_ok"])
        self.assertTrue(case["validation_passed"])
        self.assertEqual(case["llama_stats"]["generated"], 8)
        self.assertTrue(case["text_parity"]["exact_match"])
        expected_cmd = ml.build_llama_run_cmd(
            llama_run, model.resolve(), self.PROMPT_IDS, 8, 4, 256,
        )
        llama_calls = [cmd for name, cmd in calls if name == "llama-run-cpu"]
        self.assertEqual(llama_calls, [expected_cmd])
        self.assertIn("--tokens", expected_cmd)
        self.assertEqual(
            expected_cmd[expected_cmd.index("--tokens") + 1],
            ",".join(str(i) for i in self.PROMPT_IDS),
        )
        self.assertEqual(expected_cmd[expected_cmd.index("--n-gen") + 1], "8")
        self.assertEqual(expected_cmd[expected_cmd.index("--threads") + 1], "4")
        self.assertEqual(expected_cmd[expected_cmd.index("--ctx") + 1], "256")
        self.assertEqual(
            summary["manifest"]["prompts"]["prompt_token_ids"], self.PROMPT_IDS,
        )
        self.assertEqual(
            summary["manifest"]["prompts"]["llama_run_token_ids"], self.PROMPT_IDS,
        )
        self.assertTrue(case_file_exists)
        self.assertIn("Byte parity vs rustllm run stdout: **True**", report)

    def test_llama_run_oom_under_cap_is_recorded_without_failing_overall(self):
        rc, summary, calls, llama_run, model, report, case_file_exists = self._run_scenario("oom")
        self.assertEqual(rc, 0)
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["errors"], [])
        case = summary["llama_run"]
        self.assertFalse(case["required"])
        self.assertFalse(case["process_ok"])
        self.assertTrue(case["oom_killed"])
        self.assertEqual(case["status"], "oom_killed")
        self.assertTrue(case["peak_at_or_below_limit"])
        self.assertTrue(any("llama-run-cpu" in w for w in summary["warnings"]))
        self.assertTrue(any("recorded honestly" in w for w in summary["warnings"]))
        self.assertIn("Status: **oom_killed**", report)
        self.assertIn("llama-run-cpu: llama.cpp helper oom_killed", report)
        self.assertTrue(case_file_exists)

    def test_llama_run_malformed_output_fails_overall(self):
        rc, summary, calls, llama_run, model, report, case_file_exists = self._run_scenario("malformed")
        self.assertEqual(rc, 1)
        self.assertEqual(summary["status"], "failed")
        case = summary["llama_run"]
        self.assertTrue(case["process_ok"])
        self.assertFalse(case["validation_passed"])
        self.assertEqual(case["status"], "invalid")
        self.assertFalse(case["ok"])
        self.assertTrue(any("llama-run-cpu" in e for e in summary["errors"]))
        self.assertIn("JSON", case["validation_error"])

    def test_llama_run_byte_mismatch_fails_overall(self):
        rc, summary, calls, llama_run, model, report, case_file_exists = self._run_scenario("mismatch")
        self.assertEqual(rc, 1)
        self.assertEqual(summary["status"], "failed")
        case = summary["llama_run"]
        self.assertTrue(case["process_ok"])
        self.assertFalse(case["validation_passed"])
        self.assertEqual(case["status"], "invalid")
        self.assertFalse(case["text_parity"]["exact_match"])
        self.assertTrue(any("llama-run-cpu" in e for e in summary["errors"]))

    def test_llama_run_same_bytes_different_ids_is_flagged(self):
        rc, summary, _calls, _llama_run, _model, report, _exists = self._run_scenario(
            "same_bytes_different_ids",
        )
        self.assertEqual(rc, 1)
        self.assertEqual(summary["status"], "failed")
        self.assertTrue(summary["parity"]["llama_run"]["exact_match"])
        self.assertFalse(summary["parity"]["llama_run_trace"]["exact_match"])
        self.assertFalse(summary["parity"]["llama_run_trace"]["generated_token_ids_match"])
        self.assertTrue(summary["llama_run"]["token_trace_parity"]["generated_lengths_match"])
        self.assertTrue(any("token trace mismatch" in e for e in summary["errors"]))
        self.assertIn("Token trace vs rustllm", report)

    def test_llama_run_parity_survives_auxiliary_baseline_validation_failure(self):
        rc, summary, calls, llama_run, model, report, case_file_exists = self._run_scenario(
            "baseline_aux_fail",
        )
        self.assertEqual(rc, 1)
        self.assertEqual(summary["status"], "failed")
        baseline = next(c for c in summary["cases"] if c["name"] == "baseline-run-no-repack")
        self.assertFalse(baseline["ok"])
        self.assertIn("moe_cache_capacity", baseline["validation_error"])
        self.assertTrue(summary["parity"]["text"]["exact_match"])
        case = summary["llama_run"]
        self.assertEqual(case["status"], "passed")
        self.assertTrue(case["validation_passed"])
        self.assertTrue(case["text_parity"]["exact_match"])
        self.assertFalse(any("llama-run-cpu" in e for e in summary["errors"]))


    def test_olmoe_1gib_profile_runs_all_cases_with_strict_budget_gate(self):
        rc, summary, calls, llama_run, model, report, case_file_exists = \
            self._run_scenario("success", profile="olmoe-1gib")
        self.assertEqual(rc, 0)
        self.assertEqual(summary["profile"], "olmoe-1gib")
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["errors"], [])
        answer_names = [name for name, _ in calls]
        self.assertEqual(answer_names, [
            "baseline-run-no-repack",
            "stream-weights-run",
            "stream-weights-max-ram-1024-run",
            "stream-weights-bench",
            "baseline-logits-no-repack",
            "stream-weights-logits",
            "llama-run-cpu",
        ])
        self.assertIn("stream-weights-max-ram-1024-run", answer_names)
        self.assertEqual(
            summary["manifest"]["memory_limit_bytes"], 1024 * 1024 ** 2,
        )
        self.assertEqual(
            summary["manifest"]["memory_high_bytes"], 896 * 1024 ** 2,
        )
        self.assertEqual(
            summary["manifest"]["workload"]["budget_run_max_ram_mb"], 1024,
        )
        self.assertEqual(summary["parity"]["generated"]["budget"], 8)
        self.assertTrue(summary["parity"]["generated"]["match"])
        self.assertTrue(summary["parity"]["text_budget"]["exact_match"])
        self.assertTrue(summary["parity"]["logits"]["passed"])

        budget_case = next(
            c for c in summary["cases"]
            if c["name"] == "stream-weights-max-ram-1024-run"
        )
        self.assertTrue(budget_case["required"])
        self.assertTrue(budget_case["ok"])
        self.assertFalse(budget_case["oom"])
        self.assertFalse(budget_case["oom_killed"])
        self.assertEqual(budget_case["swap_current_bytes"], 0)
        self.assertEqual(budget_case["peak_over_configured_max_bytes"], 0)
        self.assertEqual(budget_case["enforcement"]["memory_max_bytes"], 1024 * 1024 ** 2)
        self.assertEqual(budget_case["enforcement"]["memory_high_bytes"], 896 * 1024 ** 2)
        self.assertEqual(budget_case["enforcement"]["memory_swap_max_bytes"], 0)
        self.assertEqual(budget_case["cold_eviction"][0]["resident_pages"], 0)
        self.assertGreater(budget_case["storage_read_bytes"], 0)
        self.assertGreater(budget_case["duration_s"], 0)
        self.assertEqual(budget_case["run_stats"]["moe_cache_capacity"], 0)
        self.assertEqual(budget_case["run_stats"]["moe_cache_bytes_mib"], 0.0)

        by_name = dict(calls)
        base_cmd = by_name["baseline-run-no-repack"]
        stream_cmd = by_name["stream-weights-run"]
        budget_cmd = by_name["stream-weights-max-ram-1024-run"]
        expected_base = ml.build_run_cmd(
            Path(summary["manifest"]["tools"]["rustllm"]), model.resolve(),
            Path(summary["manifest"]["prompts"]["prompt"]),
            8, 4, 256, stream=False, moe_cache_mb=0,
            token_trace=Path(base_cmd[base_cmd.index("--token-trace") + 1]),
        )
        expected_stream = ml.build_run_cmd(
            Path(summary["manifest"]["tools"]["rustllm"]), model.resolve(),
            Path(summary["manifest"]["prompts"]["prompt"]),
            8, 4, 256, stream=True, moe_cache_mb=0,
            token_trace=Path(stream_cmd[stream_cmd.index("--token-trace") + 1]),
        )
        expected_budget = ml.build_run_cmd(
            Path(summary["manifest"]["tools"]["rustllm"]), model.resolve(),
            Path(summary["manifest"]["prompts"]["prompt"]),
            8, 4, 256, stream=True, max_ram_mb=1024, moe_cache_mb=0,
            token_trace=Path(budget_cmd[budget_cmd.index("--token-trace") + 1]),
        )
        self.assertEqual(by_name["baseline-run-no-repack"], expected_base)
        self.assertEqual(by_name["stream-weights-run"], expected_stream)
        self.assertEqual(by_name["stream-weights-max-ram-1024-run"], expected_budget)
        self.assertIn("--no-repack", expected_base)
        self.assertIn("--stream-weights", expected_budget)
        self.assertEqual(expected_budget[expected_budget.index("--max-ram") + 1], "1024")
        self.assertEqual(expected_budget[expected_budget.index("--moe-cache-mb") + 1], "0")
        self.assertIn(
            "# 1 GiB cgroup v2 memory benchmark (OLMoE-1B-7B 1 GiB gate)", report,
        )
        self.assertIn(f"`memory.max={1024 * 1024 ** 2}` bytes (1 GiB)", report)
        self.assertIn("`memory.high=896 MiB`", report)
        self.assertIn("--stream-weights --max-ram 1024", report)
        self.assertIn("baseline `8`, stream `8`, budget `8`", report)
        self.assertIn("Zero MoE heap cache:", report)
        self.assertIn("Budget run cgroup parity", report)

        case = summary["llama_run"]
        self.assertEqual(case["status"], "passed")
        self.assertFalse(case["required"])
        self.assertTrue(case["validation_passed"])
        self.assertTrue(case["text_parity"]["exact_match"])
        self.assertTrue(case_file_exists)

    def test_olmoe_1gib_llama_run_failure_or_oom_is_not_gate_failure(self):
        for scenario, expected_status in (
            ("oom", "oom_killed"),
            ("llama_failed", "failed"),
        ):
            with self.subTest(scenario=scenario):
                rc, summary, calls, llama_run, model, report, case_file_exists = \
                    self._run_scenario(scenario, profile="olmoe-1gib")
                self.assertEqual(rc, 0)
                self.assertEqual(summary["status"], "passed")
                self.assertEqual(summary["errors"], [])
                case = summary["llama_run"]
                self.assertFalse(case["required"])
                self.assertFalse(case["process_ok"])
                self.assertEqual(case["status"], expected_status)
                self.assertTrue(any("llama-run-cpu" in w for w in summary["warnings"]))
                self.assertTrue(any("recorded honestly" in w for w in summary["warnings"]))
                budget_case = next(
                    c for c in summary["cases"]
                    if c["name"] == "stream-weights-max-ram-1024-run"
                )
                self.assertTrue(budget_case["required"])
                self.assertTrue(budget_case["ok"])
                self.assertTrue(case_file_exists)

    def test_olmoe_budget_run_gate_failures_are_enforced(self):
        scenarios = {
            "budget_bad_cache": "moe_cache_capacity",
            "budget_text_mismatch": "parity",
            "budget_count_mismatch": "stats mismatch",
            "budget_oom": "OOM",
            "budget_planner_reject": "rc=2",
            "budget_swap": "swap",
            "budget_cold": "cold-eviction",
            "budget_read_zero": "cold-eviction",
            "budget_peak_over": "memory.peak",
            "budget_wall_zero": "cold-eviction",
        }
        for profile, (_limit, budget) in self.PROFILE_SPECS.items():
            budget_case_name = f"stream-weights-max-ram-{budget}-run"
            for scenario, expected_error in scenarios.items():
                with self.subTest(profile=profile, scenario=scenario):
                    rc, summary, calls, llama_run, model, report, case_file_exists = \
                        self._run_scenario(scenario, profile=profile)
                    self.assertEqual(rc, 1)
                    self.assertEqual(summary["status"], "failed")
                    self.assertTrue(
                        any(
                            expected_error in msg
                            for msg in summary["errors"] + summary["warnings"]
                        ),
                        (profile, scenario, summary["errors"], summary["warnings"]),
                    )
                    if scenario == "budget_text_mismatch":
                        self.assertFalse(summary["parity"]["text_budget"]["exact_match"])
                    if scenario == "budget_count_mismatch":
                        self.assertFalse(summary["parity"]["generated"]["match"])
                        budget_case = next(
                            c for c in summary["cases"]
                            if c["name"] == budget_case_name
                        )
                        self.assertFalse(budget_case["ok"])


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


class WorkflowConfigTest(unittest.TestCase):
    ROOT = Path(__file__).resolve().parent.parent
    WORKFLOW = ROOT / ".github/workflows/large-model.yml"
    CLOUD_MODEL = ROOT / "scripts/cloud_model.py"

    def test_memory_benchmark_choice_reuses_pinned_olmoe_fetch(self):
        text = self.WORKFLOW.read_text(encoding="utf-8")
        options_block = re.search(
            r"memory_benchmark:\n((?:.*\n)*?)permissions:", text,
        )
        self.assertIsNotNone(options_block)
        for choice in (
            '"off"', '"qwen2.5-7b-4gib"', '"olmoe-2gib"', '"olmoe-1gib"',
        ):
            self.assertIn(choice, options_block.group(1))
        self.assertIn("olmoe-2gib|olmoe-1gib)", text)
        # The 1 GiB profile reuses the existing pinned fetch key and exact
        # prompt/decode/context workload.
        self.assertIn('echo "MODEL_PROFILE=olmoe-2gib" >> "$GITHUB_ENV"', text)
        self.assertNotIn('echo "MODEL_PROFILE=olmoe-1gib"', text)
        self.assertIn('printf \'%s\' \'The capital of France is\'', text)
        self.assertIn('echo "PROMPT_TOKENS=5"', text)
        self.assertIn('echo "DECODE_TOKENS=8"', text)
        self.assertIn('echo "CTX_SIZE=256"', text)
        self.assertIn("bench_args+=(--profile olmoe-1gib)", text)
        self.assertIn("bench_args+=(--profile olmoe)", text)
        cloud = self.CLOUD_MODEL.read_text(encoding="utf-8")
        self.assertIn('"olmoe-2gib": (', cloud)
        self.assertIn("4213512672", cloud)
        self.assertIn(
            "8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f",
            cloud,
        )

    def test_workflow_yaml_parses_and_memory_job_shell_syntax_is_valid(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML unavailable for workflow YAML parsing")
        workflow = yaml.safe_load(self.WORKFLOW.read_text(encoding="utf-8"))
        inputs = workflow[True]["workflow_dispatch"]["inputs"]["memory_benchmark"]
        self.assertEqual(
            inputs["options"],
            ["off", "qwen2.5-7b-4gib", "olmoe-2gib", "olmoe-1gib"],
        )
        steps = workflow["jobs"]["memory-limit"]["steps"]
        prompt_step = next(
            step for step in steps
            if step.get("name") == "Prepare fixed memory-benchmark prompt"
        )
        self.assertIn("olmoe-2gib|olmoe-1gib)", prompt_step["run"])
        self.assertIn('MODEL_PROFILE=olmoe-2gib', prompt_step["run"])
        run_step = next(
            step for step in steps
            if step.get("name") == "Run cold cgroup v2 memory benchmark"
        )
        self.assertIn("bench_args+=(--profile olmoe)", run_step["run"])
        self.assertIn("bench_args+=(--profile olmoe-1gib)", run_step["run"])
        with tempfile.TemporaryDirectory() as tmp:
            for index, step in enumerate(steps):
                script = step.get("run")
                if not isinstance(script, str):
                    continue
                path = Path(tmp) / f"step-{index}.sh"
                path.write_text(script, encoding="utf-8")
                cp = subprocess.run(
                    ["bash", "-n", str(path)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(
                    cp.returncode, 0,
                    f"bash -n failed for workflow step {step.get('name')}: {cp.stderr}",
                )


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
