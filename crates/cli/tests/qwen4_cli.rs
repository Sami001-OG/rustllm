#![cfg(all(feature = "qwen4", feature = "bench-trace"))]
//! End-to-end opt-in Qwen4 CLI plumbing test on a generated synthetic split
//! GGUF (no real Qwen4 weights/tokenizer; tokenizer metadata is a minimal
//! GPT-2 byte subset for prompt/plumbing checks only).
//!
//! Run with:
//!   cargo test --locked -p rustllm-cli --release --features qwen4,bench-trace --test qwen4_cli

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn tmp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustllm_qwen4_cli_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn json_u32_array(text: &str, key: &str) -> Vec<u32> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle).unwrap_or_else(|| panic!("missing {key}")) + needle.len();
    let rest = &text[start..];
    let open = rest.find('[').unwrap();
    let close = rest[open + 1..].find(']').unwrap() + open + 1;
    let inner = &rest[open + 1..close];
    if inner.trim().is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(|v| v.trim().parse::<u32>().unwrap())
        .collect()
}

fn json_u64(text: &str, key: &str) -> u64 {
    let needle = format!("\"{key}\":");
    let start = text.find(&needle).unwrap_or_else(|| panic!("missing {key}")) + needle.len();
    let rest = text[start..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().unwrap()
}

fn json_str(text: &str, key: &str) -> String {
    let needle = format!("\"{key}\":");
    let start = text.find(&needle).unwrap_or_else(|| panic!("missing {key}")) + needle.len();
    let rest = text[start..].trim_start();
    let rest = rest.strip_prefix('"').unwrap();
    rest[..rest.find('"').unwrap()].to_string()
}

fn top5_first_token(stdout: &str) -> u32 {
    let top = stdout
        .split("top5=[(")
        .nth(1)
        .unwrap_or_else(|| panic!("missing top5 in: {stdout}"));
    top.split(',').next().unwrap().trim().parse().unwrap()
}

fn run(bin: &Path, args: &[&str]) -> std::process::Output {
    Command::new(bin).args(args).output().unwrap()
}

#[test]
fn qwen4_cli_synthetic_split_run_logits_trace_and_errors() {
    let root = repo_root();
    let script = root.join("scripts/qwen4_synthetic_cli_fixture.py");
    let dir = tmp_dir("split");
    let status = Command::new("python3")
        .arg(&script)
        .arg(&dir)
        .status()
        .expect("python3 is required to generate the synthetic CLI fixture");
    assert!(status.success(), "fixture generator failed");
    let shard0 = dir.join("fixture-00001-of-00002.gguf");
    let _shard1 = dir.join("fixture-00002-of-00002.gguf");
    assert!(shard0.is_file());
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_rustllm"));

    // Tokenizer shard 0 recognizes the minimal synthetic prompt tokenization.
    let out = run(&bin, &["tokenize", "-m", shard0.to_str().unwrap(), "-p", "hi", "--ids-only"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "[104, 105]");

    // One-token greedy run provides the first generated token for logits parity.
    let trace1 = dir.join("trace1.json");
    let out = run(
        &bin,
        &[
            "run",
            "-m",
            shard0.to_str().unwrap(),
            "-p",
            "hi",
            "-n",
            "1",
            "--temp",
            "0",
            "--ctx-size",
            "32",
            "--token-trace",
            trace1.to_str().unwrap(),
        ],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let trace1_text = fs::read_to_string(&trace1).unwrap();
    assert_eq!(json_u32_array(&trace1_text, "prompt_token_ids"), vec![104, 105]);
    assert_eq!(json_u64(&trace1_text, "prompt_tokens"), 2);
    assert_eq!(json_u32_array(&trace1_text, "generated_token_ids").len(), 1);
    let first_token = json_u32_array(&trace1_text, "generated_token_ids")[0];

    // Longer greedy run: stats, trace, determinism and option compatibility.
    let run_once = |trace: &Path| -> (Vec<u8>, String, String) {
        let out = run(
            &bin,
            &[
                "run",
                "-m",
                shard0.to_str().unwrap(),
                "-p",
                "hi",
                "-n",
                "5",
                "--temp",
                "0",
                "--ctx-size",
                "32",
                "--stats",
                "--token-trace",
                trace.to_str().unwrap(),
            ],
        );
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        (
            out.stdout,
            String::from_utf8_lossy(&out.stderr).into_owned(),
            fs::read_to_string(trace).unwrap(),
        )
    };
    let trace5a = dir.join("trace5a.json");
    let trace5b = dir.join("trace5b.json");
    let (stdout_a, stderr_a, trace_a) = run_once(&trace5a);
    let (stdout_b, stderr_b, trace_b) = run_once(&trace5b);
    assert_eq!(stdout_a, stdout_b, "greedy stdout must be deterministic");
    assert_eq!(trace_a, trace_b, "greedy token trace must be deterministic");
    assert!(stderr_b.contains("generated 5"));
    assert!(stderr_a.contains("loaded in "));
    assert!(stderr_a.contains("prompt_tokens=2"));
    assert!(stderr_a.contains("threads=1 backend=Qwen4CPU kv=FP32 ctx=32"));
    assert!(stderr_a.contains("generated 5"));
    assert!(!stdout_a.is_empty() && stdout_a.ends_with(b"\n"));
    let ids_a = json_u32_array(&trace_a, "generated_token_ids");
    assert_eq!(ids_a.len(), 5);
    assert_eq!(ids_a[0], first_token);
    assert_eq!(json_u64(&trace_a, "generated_tokens"), 5);
    assert_eq!(json_str(&trace_a, "stop_reason"), "max_tokens");

    // Token-ID logits must match prompt-tokenized logits and the first greedy token.
    let logits_ids = dir.join("logits_ids.bin");
    let out = run(
        &bin,
        &[
            "logits",
            "-m",
            shard0.to_str().unwrap(),
            "--tokens",
            "104,105",
            "-o",
            logits_ids.to_str().unwrap(),
        ],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let logits_ids_stdout = String::from_utf8_lossy(&out.stdout);
    assert!(logits_ids_stdout.contains("tokens=2 ids=[104, 105]"));
    assert_eq!(top5_first_token(&logits_ids_stdout), first_token);
    let logits_prompt = dir.join("logits_prompt.bin");
    let out = run(
        &bin,
        &[
            "logits",
            "-m",
            shard0.to_str().unwrap(),
            "-p",
            "hi",
            "-o",
            logits_prompt.to_str().unwrap(),
        ],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("tokens=2 ids=[104, 105]"));
    let bytes_ids = fs::read(&logits_ids).unwrap();
    let bytes_prompt = fs::read(&logits_prompt).unwrap();
    assert_eq!(bytes_ids.len(), 128 * 4);
    assert_eq!(bytes_ids, bytes_prompt);
    for chunk in bytes_ids.as_chunks::<4>().0 {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        assert!(v.is_finite(), "non-finite logit");
    }

    // Unsupported Qwen4 CLI paths fail explicitly with exit code 2.
    for (args, needle) in [
        (vec!["run", "-m", shard0.to_str().unwrap(), "-p", "hi", "--stream-weights"], "--stream-weights is not supported"),
        (vec!["run", "-m", shard0.to_str().unwrap(), "-p", "hi", "--kv-cache", "q8_0"], "unsupported"),
        (vec!["run", "-m", shard0.to_str().unwrap(), "-p", "hi", "--ctx-size", "128"], "exceeds Qwen4 training context"),
        (vec!["run", "-m", shard0.to_str().unwrap(), "-p", "hi", "--speculate-ngram"], "speculative decoding"),
        (vec!["run", "-m", shard0.to_str().unwrap(), "-p", "hi", "--gpu-strict"], "GPU execution is not implemented"),
    ] {
        let out = run(&bin, &args);
        assert_eq!(out.status.code(), Some(2), "args {args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(needle), "args {args:?} stderr: {stderr}");
    }
    let _ = fs::remove_dir_all(&dir);
}
