//! Optional localhost-only OpenAI-compatible API server binary.

use rustllm_core::{AlignmentPolicy, EngineConfig, KvCacheDtype, Model, RepackMode};
use rustllm_kernels::KernelBackend;
use rustllm_server::{bind_loopback, create_real_workers, serve_workers, ServerConfig};
use rustllm_tokenizer::Tokenizer;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const HELP: &str = "\
rustllm-server — optional localhost OpenAI-compatible API for rustllm

USAGE:
    rustllm-server --model <MODEL.gguf> [OPTIONS]

REQUIRED:
    --model <PATH>           GGUF model to serve

OPTIONS:
    --host <HOST>            Loopback host to bind (default: 127.0.0.1; localhost only)
    --port <PORT>            TCP port, 0 selects an ephemeral port (default: 8080)
    --model-id <ID>          API model id (default: GGUF general.name or file stem)
    --max-sessions <N>       Worker sessions, each with its own KV/scratch (default: 1)
    --max-queue <N>          Waiting request queue capacity (default: 8)
    --ctx-size <N>           Context length per session (default: min(2048, model context))
    --max-tokens <N>         Per-request max_tokens cap (default: 256)
    --threads <N>            Engine threads per session (default: 1)
    --prefill-batch <N>      Prefill batch per session, 1..=128 (default: 32)
    --moe-cache-mb <N>       Per-session MoE hot-cache budget in MiB (default: 0)
    --max-body-bytes <N>     Maximum HTTP request body (default: 1048576)
    --continuous-batching    Step active sessions round-robin in one scheduler
                             thread (begin/step) instead of one thread per
                             session; queued jobs are admitted between steps
    -h, --help               Show this help

ENDPOINTS:
    GET  /health
    GET  /v1/models
    GET  /v1/status
    POST /v1/chat/completions
    POST /v1/requests/{request_id}/cancel

The server refuses non-loopback bind addresses. It is a separate crate/binary;
the default rustllm CPU CLI has no dependency on this server or serde_json.
";

#[derive(Debug)]
struct Args {
    model: PathBuf,
    host: String,
    port: u16,
    model_id: Option<String>,
    max_sessions: usize,
    max_queue: usize,
    ctx_size: Option<usize>,
    max_tokens: usize,
    threads: usize,
    prefill_batch: usize,
    moe_cache_mb: usize,
    max_body_bytes: usize,
    continuous_batching: bool,
}

fn positive(text: &str, what: &str) -> Result<usize, String> {
    let value: usize = text
        .parse()
        .map_err(|_| format!("{what} expects a positive integer, got `{text}`"))?;
    if value == 0 {
        return Err(format!("{what} must be positive"));
    }
    Ok(value)
}

fn parse_args(raw: &[String]) -> Result<Option<Args>, String> {
    let mut model = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model_id = None;
    let mut max_sessions = 1usize;
    let mut max_queue = 8usize;
    let mut ctx_size = None;
    let mut max_tokens = 256usize;
    let mut threads = 1usize;
    let mut prefill_batch = 32usize;
    let mut moe_cache_mb = 0usize;
    let mut max_body_bytes = 1024 * 1024usize;
    let mut continuous_batching = false;
    let mut i = 0usize;
    while i < raw.len() {
        let flag = raw[i].as_str();
        if flag == "-h" || flag == "--help" {
            print!("{HELP}");
            return Ok(None);
        }
        let mut next = || -> Result<String, String> {
            i += 1;
            raw.get(i)
                .cloned()
                .ok_or_else(|| format!("option {flag} requires a value"))
        };
        match flag {
            "--model" => model = Some(PathBuf::from(next()?)),
            "--host" => host = next()?,
            "--port" => {
                port = next()?
                    .parse()
                    .map_err(|_| "bad --port (expected 0..=65535)".to_string())?
            }
            "--model-id" => model_id = Some(next()?),
            "--max-sessions" => max_sessions = positive(&next()?, "--max-sessions")?,
            "--max-queue" => {
                max_queue = next()?
                    .parse()
                    .map_err(|_| "bad --max-queue (expected non-negative integer)".to_string())?
            }
            "--ctx-size" => ctx_size = Some(positive(&next()?, "--ctx-size")?),
            "--max-tokens" => max_tokens = positive(&next()?, "--max-tokens")?,
            "--threads" => threads = positive(&next()?, "--threads")?,
            "--prefill-batch" => {
                prefill_batch = positive(&next()?, "--prefill-batch")?;
                if prefill_batch > 128 {
                    return Err("--prefill-batch must be in 1..=128".into());
                }
            }
            "--moe-cache-mb" => {
                moe_cache_mb = next()?
                    .parse()
                    .map_err(|_| "bad --moe-cache-mb (expected non-negative integer)".to_string())?
            }
            "--max-body-bytes" => max_body_bytes = positive(&next()?, "--max-body-bytes")?,
            "--continuous-batching" => continuous_batching = true,
            other => return Err(format!("unknown option `{other}` (try --help)")),
        }
        i += 1;
    }
    let model = model.ok_or_else(|| "--model is required (try --help)".to_string())?;
    Ok(Some(Args {
        model,
        host,
        port,
        model_id,
        max_sessions,
        max_queue,
        ctx_size,
        max_tokens,
        threads,
        prefill_batch,
        moe_cache_mb,
        max_body_bytes,
        continuous_batching,
    }))
}

fn run(args: Args) -> Result<(), String> {
    let model_path = args
        .model
        .canonicalize()
        .map_err(|e| format!("model path {}: {e}", args.model.display()))?;
    let model_bytes = fs::metadata(&model_path)
        .map_err(|e| format!("stat model {}: {e}", model_path.display()))?
        .len();
    let model = Model::load_with_repack(&model_path, AlignmentPolicy::Gguf, RepackMode::Off)
        .map_err(|e| format!("load model: {e}"))?;
    let tokenizer = Tokenizer::from_gguf(model.gguf()).map_err(|e| format!("tokenizer: {e}"))?;
    let n_ctx_train = model.config().n_ctx_train;
    let ctx_size = args
        .ctx_size
        .unwrap_or_else(|| 2048usize.min(n_ctx_train.max(1)));
    if ctx_size == 0 || ctx_size > n_ctx_train {
        return Err(format!(
            "--ctx-size {ctx_size} is outside model context 1..={n_ctx_train}"
        ));
    }
    if args.max_tokens > ctx_size {
        return Err(format!(
            "--max-tokens {} exceeds --ctx-size {ctx_size}",
            args.max_tokens
        ));
    }
    let gguf_name = model.gguf().get_str_opt("general.name").unwrap_or("");
    let model_name = if gguf_name.is_empty() {
        model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string()
    } else {
        gguf_name.to_string()
    };
    let model_id = args.model_id.unwrap_or_else(|| model_name.clone());
    if model_id.is_empty() || model_id.len() > 128 {
        return Err("--model-id must be 1..=128 bytes".into());
    }
    let (addr, listener) = bind_loopback(&args.host, args.port)?;
    let engine_config = EngineConfig {
        max_seq: ctx_size,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: args.threads,
        prefill_batch: args.prefill_batch,
        rope_layout_override: None,
        moe_cache_bytes: args.moe_cache_mb.saturating_mul(1024 * 1024),
    };
    let workers = create_real_workers(
        &model,
        &tokenizer,
        &model_name,
        &engine_config,
        args.max_sessions,
        ctx_size,
        args.max_tokens,
    )?;
    let session_bytes: usize = workers.iter().map(|w| w.memory_bytes()).sum();
    let mut config = ServerConfig::new(&model_id, args.max_sessions, ctx_size);
    config.max_queue = args.max_queue;
    config.max_tokens_limit = args.max_tokens;
    config.max_body_bytes = args.max_body_bytes;
    config.model_bytes = model_bytes;
    config.continuous_batching = args.continuous_batching;
    eprintln!(
        "rustllm-server listening on http://{addr} | model_id={model_id} | sessions={} queue={} ctx={ctx_size} max_tokens={} threads/session={} continuous_batching={} model_bytes={model_bytes} session_memory_total_bytes={session_bytes}",
        args.max_sessions, args.max_queue, args.max_tokens, args.threads, args.continuous_batching
    );
    let shutdown = Arc::new(AtomicBool::new(false));
    serve_workers(listener, config, workers, shutdown).map_err(|e| format!("server error: {e}"))
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&raw) {
        Ok(Some(args)) => {
            if let Err(err) = run(args) {
                eprintln!("rustllm-server: {err}");
                std::process::exit(1);
            }
        }
        Ok(None) => {}
        Err(err) => {
            eprintln!("rustllm-server: {err}");
            std::process::exit(2);
        }
    }
}
