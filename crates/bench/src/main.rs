//! `rustllm-bench`: profiling and benchmark harness for the rustllm engine.
//!
//! Measures cold model load, TTFT, prefill throughput, decode throughput,
//! peak RSS (VmHWM), minor/major page faults, KV/scratch memory, and binary
//! size. Emits a human summary or machine-readable JSON for the multi-engine
//! benchmark driver.

use rustllm_core::{
    sample_token, AlignmentPolicy, BudgetConfig, Engine, EngineConfig, KvCacheDtype, Model,
    PlannedRepack, RepackMode, Rng, SampleParams, SamplingScratch, DEFAULT_MOE_CACHE_BYTES,
};
use rustllm_kernels::KernelBackend;
use rustllm_tokenizer::Tokenizer;
use std::time::Instant;

#[derive(Clone)]
struct Args {
    model: Option<String>,
    prompt: Option<String>,
    n_predict: usize,
    ctx_size: usize,
    threads: usize,
    kv_cache: KvCacheDtype,
    backend: KernelBackend,
    prefill_batch: usize,
    no_repack: bool,
    stream_weights: bool,
    max_ram_mb: Option<u64>,
    warmup: usize,
    repeat: usize,
    no_warmup: bool,
    chat: bool,
    json: bool,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    output: Option<String>,
    moe_cache_mb: Option<u64>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model: None,
            prompt: None,
            n_predict: 64,
            ctx_size: 2048,
            threads: rustllm_core::default_threads(),
            kv_cache: KvCacheDtype::F16,
            backend: KernelBackend::Auto,
            prefill_batch: 32,
            no_repack: false,
            stream_weights: false,
            max_ram_mb: None,
            warmup: 24,
            repeat: 3,
            no_warmup: false,
            chat: false,
            json: false,
            temp: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
            output: None,
            moe_cache_mb: None,
        }
    }
}

fn parse_backend(s: &str) -> Result<KernelBackend, String> {
    match s.to_ascii_lowercase().replace('_', "-").as_str() {
        "auto" => Ok(KernelBackend::Auto),
        "scalar" => Ok(KernelBackend::Scalar),
        "neon" => Ok(KernelBackend::Neon),
        "neon-base" | "neonbase" => Ok(KernelBackend::NeonBase),
        "f32" | "f32-dequant" => Ok(KernelBackend::F32Dequant),
        other => Err(format!("unknown backend `{other}`")),
    }
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args::default();
    let mut i = 0usize;
    let next = |raw: &[String], i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        raw.get(*i).cloned().ok_or_else(|| format!("option {flag} requires a value"))
    };
    while i < raw.len() {
        let cur = raw[i].clone();
        match cur.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return Err(String::new());
            }
            "-m" | "--model" => a.model = Some(next(&raw, &mut i, &cur)?),
            "-p" | "--prompt" => a.prompt = Some(next(&raw, &mut i, &cur)?),
            "--prompt-file" => {
                let path = next(&raw, &mut i, &cur)?;
                a.prompt = Some(
                    std::fs::read_to_string(&path)
                        .map_err(|e| format!("failed to read prompt file `{path}`: {e}"))?,
                );
            }
            "-n" | "--tokens" | "--n-predict" => {
                a.n_predict = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --tokens".to_string())?
            }
            "-c" | "--ctx-size" => {
                a.ctx_size = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --ctx-size".to_string())?
            }
            "-t" | "--threads" => {
                a.threads = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --threads".to_string())?
            }
            "--kv-cache" => a.kv_cache = next(&raw, &mut i, &cur)?.parse()?,
            "--backend" => a.backend = parse_backend(&next(&raw, &mut i, &cur)?)?,
            "--prefill-batch" => {
                a.prefill_batch = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --prefill-batch".to_string())?
            }
            "--warmup" => a.warmup = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --warmup".to_string())?,
            "--repeat" => a.repeat = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --repeat".to_string())?,
            "--no-warmup" => a.no_warmup = true,
            "--no-repack" => a.no_repack = true,
            "--stream-weights" => a.stream_weights = true,
            "--max-ram" => {
                let mb: u64 = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "bad --max-ram".to_string())?;
                if mb == 0 {
                    return Err("--max-ram must be greater than zero".into());
                }
                a.max_ram_mb = Some(mb);
            }
            "--moe-cache-mb" => {
                a.moe_cache_mb = Some(
                    next(&raw, &mut i, &cur)?
                        .parse()
                        .map_err(|_| "bad --moe-cache-mb".to_string())?,
                )
            }
            "--chat" => a.chat = true,
            "--json" => a.json = true,
            "--temp" => a.temp = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --temp".to_string())?,
            "--top-k" => a.top_k = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --top-k".to_string())?,
            "--top-p" => a.top_p = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --top-p".to_string())?,
            "--seed" => a.seed = next(&raw, &mut i, &cur)?.parse().map_err(|_| "bad --seed".to_string())?,
            "-o" | "--output" => a.output = Some(next(&raw, &mut i, &cur)?),
            other => return Err(format!("unknown option `{other}`")),
        }
        i += 1;
    }
    Ok(a)
}

const USAGE: &str = r#"rustllm-bench — TTFT / decode throughput / RSS profiler

USAGE: rustllm-bench -m MODEL -p PROMPT [options]

OPTIONS:
  -m, --model PATH        GGUF model (required)
  -p, --prompt TEXT       Prompt (required unless --prompt-file)
      --prompt-file PATH  Read prompt from file
  -n, --tokens N          Tokens to generate / decode (default 64)
  -c, --ctx-size N        KV cache capacity (default 2048)
  -t, --threads N         Threads including caller (default: big-core count)
      --kv-cache TYPE     f16 (default) or q8_0
      --backend TYPE      auto (default), neon, neon-base, scalar, f32
      --prefill-batch N   Max tokens per batched prefill chunk (default 32)
      --no-repack         Keep Q4_K weights zero-copy (disable load-time repacking)
      --stream-weights    CPU streamed weights: file-backed mmap with per-layer
                          MADV_DONTNEED (advisory residency; cgroup for hard cap)
      --max-ram MB        Cap usable CPU memory budget (MiB); plans/validates layout
      --moe-cache-mb MB   MoE hot-expert cache budget (default 64; 0 = stream)
      --warmup N          Warmup decode tokens per warmup pass (default 24)
      --no-warmup         Skip warmup (reports cold TTFT on the first pass)
      --repeat N          Measured repetitions; medians are reported (default 3)
      --chat              Apply ChatML/Llama-3 chat template
      --temp F            Sampling temperature (default 0 = greedy)
      --top-k N           Top-k (default 40)
      --top-p F           Top-p (default 0.95)
      --seed N            PRNG seed (default 42)
      --json              Print one JSON object (for benchmark scripts)
  -o, --output FILE       Also write the JSON result to FILE
"#;

#[derive(Clone, Copy, Default)]
struct ProcStats {
    minflt: u64,
    majflt: u64,
}

fn proc_faults() -> ProcStats {
    let Ok(s) = std::fs::read_to_string("/proc/self/stat") else {
        return ProcStats::default();
    };
    let Some(end) = s.rfind(')') else {
        return ProcStats::default();
    };
    let rest: Vec<&str> = s[end + 2..].split_whitespace().collect();
    // Field 3 (state) is rest[0]; minflt is field 10 -> rest[7], majflt -> rest[9].
    ProcStats {
        minflt: rest.get(7).and_then(|v| v.parse().ok()).unwrap_or(0),
        majflt: rest.get(9).and_then(|v| v.parse().ok()).unwrap_or(0),
    }
}

fn vm_hwm_kb() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(tok) = rest.split_whitespace().next() {
                return tok.parse().unwrap_or(0);
            }
        }
    }
    0
}

fn vm_rss_kb() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                return tok.parse().unwrap_or(0);
            }
        }
    }
    0
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if v.is_empty() {
        0.0
    } else {
        let m = v.len() / 2;
        if v.len() % 2 == 1 {
            v[m]
        } else {
            (v[m - 1] + v[m]) / 2.0
        }
    }
}

fn format_chat(tok: &Tokenizer, model_name: &str, prompt: &str) -> String {
    let specials: Vec<&str> = tok.special_tokens().map(|(s, _)| s).collect();
    if specials.contains(&"<|im_start|>") {
        let lower = model_name.to_ascii_lowercase();
        let default_sys = if lower.contains("qwen") {
            Some("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
        } else if lower.contains("smol") {
            Some("You are a helpful AI assistant named SmolLM, trained by Hugging Face")
        } else {
            None
        };
        let mut s = String::new();
        if let Some(sys) = default_sys {
            s.push_str("<|im_start|>system\n");
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>user\n");
        s.push_str(prompt);
        s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        s
    } else if specials.contains(&"<|start_header_id|>") {
        let bos = if tok.add_bos() { "" } else { "<|begin_of_text|>" };
        format!(
            "{bos}<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    } else {
        prompt.to_string()
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("error: {msg}");
                std::process::exit(2);
            }
            return;
        }
    };
    if let Err(e) = run(args) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}

fn run(args: Args) -> Result<(), String> {
    let model_path = args.model.as_deref().ok_or("option -m/--model is required")?;
    let prompt_text = args.prompt.as_deref().ok_or("option -p/--prompt is required")?;
    let model_size = std::fs::metadata(model_path)
        .map_err(|e| format!("cannot stat model: {e}"))?
        .len();
    let bin_size = std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0);
    let faults0 = proc_faults();
    let rss0 = vm_rss_kb();

    let plan = if args.stream_weights || args.max_ram_mb.is_some() {
        let budget = BudgetConfig {
            requested_ctx: args.ctx_size,
            prefill_batch: args.prefill_batch,
            max_ram_bytes: args.max_ram_mb.map(|m| m.saturating_mul(1024 * 1024)),
            repack_allowed: !args.no_repack,
            stream_weights: args.stream_weights,
            ..Default::default()
        };
        let p = rustllm_core::plan_model_path(model_path, AlignmentPolicy::Gguf, &budget)
            .map_err(|e| e.to_string())?;
        if !p.fits_cpu {
            return Err(format!(
                "model does not fit the CPU memory budget (planned {:.1} MiB > usable {:.1} MiB)",
                p.planned_cpu_bytes as f64 / (1024.0 * 1024.0),
                p.usable_cpu_budget_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
        Some(p)
    } else {
        None
    };
    let engine_ctx = plan
        .as_ref()
        .map(|p| p.planned_ctx.max(1))
        .unwrap_or(args.ctx_size);
    let engine_kv = plan
        .as_ref()
        .map(|p| p.kv_dtype)
        .unwrap_or(args.kv_cache);

    let t_load = Instant::now();
    let repack = if args.stream_weights {
        RepackMode::Stream
    } else if let Some(p) = &plan {
        match p.repack {
            PlannedRepack::Off => RepackMode::Off,
            PlannedRepack::Sidecar | PlannedRepack::InMemory => RepackMode::Auto,
            PlannedRepack::Stream => RepackMode::Stream,
        }
    } else if args.no_repack {
        RepackMode::Off
    } else {
        RepackMode::Auto
    };
    let model =
        Model::load_with_repack(model_path, AlignmentPolicy::Gguf, repack).map_err(|e| e.to_string())?;
    let tokenizer = Tokenizer::from_gguf(model.gguf()).map_err(|e| e.to_string())?;
    let cfg = model.config().clone();
    let model_name = model.gguf().get_str_opt("general.name").unwrap_or("").to_string();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let prompt = if args.chat {
        format_chat(&tokenizer, &model_name, prompt_text)
    } else {
        prompt_text.to_string()
    };
    let prompt_ids = tokenizer.encode_ex(&prompt, true);
    if prompt_ids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    if prompt_ids.len() + args.n_predict > engine_ctx {
        return Err(format!(
            "prompt ({} tokens) + decode ({} tokens) exceeds ctx {}",
            prompt_ids.len(),
            args.n_predict,
            engine_ctx
        ));
    }

    let t_engine = Instant::now();
    let mut engine = Engine::new(
        &model,
        EngineConfig {
            max_seq: engine_ctx,
            kv_dtype: engine_kv,
            backend: args.backend,
            threads: args.threads.max(1),
            prefill_batch: args.prefill_batch,
            rope_layout_override: None,
            moe_cache_bytes: if plan.as_ref().is_some_and(|p| p.repack == PlannedRepack::Stream) {
                0
            } else {
                args.moe_cache_mb
                    .map(|m| usize::try_from(m.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX))
                    .unwrap_or(DEFAULT_MOE_CACHE_BYTES)
            },
        },
    )
    .map_err(|e| e.to_string())?;
    if args.stream_weights && args.max_ram_mb.is_some() {
        if let Some(p) = &plan {
            engine
                .configure_stream_file_cache_budget(p.stream_cache_bytes)
                .map_err(|e| e.to_string())?;
        }
    }
    let engine_init_ms = t_engine.elapsed().as_secs_f64() * 1000.0;

    let vocab = tokenizer.vocab_size();
    let mut logits = vec![0.0f32; vocab];
    let mut sample_scratch = SamplingScratch::try_new(vocab).map_err(|e| e.to_string())?;
    let params = SampleParams {
        temperature: args.temp,
        top_k: args.top_k,
        top_p: args.top_p,
        seed: args.seed,
        ..Default::default()
    };
    let mut stop_tokens: Vec<u32> = tokenizer.eos_token_ids().to_vec();
    stop_tokens.extend_from_slice(&[128001, 128008, 128009]); // Llama-3 end ids when present

    // A pass produces timings and returns the generated token ids.
    struct Pass {
        prefill_s: f64,
        ttft_s: f64,
        decode_s: f64,
        decode_tokens: usize,
        generated: usize,
        text: String,
    }
    let do_pass = |engine: &mut Engine<'_>, logits: &mut [f32], rng: &mut Rng, scratch: &mut SamplingScratch| -> Result<Pass, String> {
        engine.reset();
        let t0 = Instant::now();
        engine.prefill(&prompt_ids, logits).map_err(|e| e.to_string())?;
        let t_prefill = Instant::now();
        let mut token = sample_token(logits, &params, scratch, rng);
        let t_first = Instant::now();
        let mut ids = Vec::with_capacity(args.n_predict);
        let mut decode_s = 0.0f64;
        let mut decode_tokens = 0usize;
        for step in 0..args.n_predict {
            if stop_tokens.contains(&token) {
                break;
            }
            ids.push(token);
            if step + 1 == args.n_predict || engine.pos() >= engine.max_seq() {
                break;
            }
            let td = Instant::now();
            engine.decode(token, logits).map_err(|e| e.to_string())?;
            decode_s += td.elapsed().as_secs_f64();
            decode_tokens += 1;
            token = sample_token(logits, &params, scratch, rng);
        }
        let text = tokenizer.decode(&ids);
        Ok(Pass {
            prefill_s: (t_prefill - t0).as_secs_f64(),
            ttft_s: (t_first - t0).as_secs_f64(),
            decode_s,
            decode_tokens,
            generated: ids.len(),
            text,
        })
    };

    // Warmup: touch all weight pages and thread pools before measuring.
    let mut warmup_info = String::new();
    if !args.no_warmup && args.warmup > 0 {
        // Warmup uses a copy of the prompt for up to `warmup` decoded tokens.
        let saved_n = args.n_predict;
        let _ = saved_n;
        let mut warm_rng = Rng::new(args.seed.wrapping_add(1));
        let warm_target = args.warmup.min(args.n_predict.max(1));
        // Inline warmup pass with a token budget of warm_target.
        engine.reset();
        let mut logits_tmp = logits.clone();
        engine.prefill(&prompt_ids, &mut logits_tmp).map_err(|e| e.to_string())?;
        let mut tok = sample_token(&logits_tmp, &params, &mut sample_scratch, &mut warm_rng);
        for step in 0..warm_target {
            if stop_tokens.contains(&tok) || step + 1 == warm_target || engine.pos() >= engine.max_seq() {
                break;
            }
            engine.decode(tok, &mut logits_tmp).map_err(|e| e.to_string())?;
            tok = sample_token(&logits_tmp, &params, &mut sample_scratch, &mut warm_rng);
        }
        warmup_info = format!("warmup={warm_target}tok");
    }

    let mut passes: Vec<Pass> = Vec::new();
    let reps = args.repeat.max(1);
    for _ in 0..reps {
        // Each measured pass resets RNG so sampling is identical across reps.
        let mut rng = Rng::new(args.seed);
        passes.push(do_pass(&mut engine, &mut logits, &mut rng, &mut sample_scratch)?);
    }

    let faults1 = proc_faults();
    let rss_after = vm_rss_kb();
    let hwm_kb = vm_hwm_kb();
    let moe_stats = engine.moe_cache_stats();
    let moe_cache_bytes = engine.moe_cache_bytes();
    let (moe_cap, moe_hits, moe_misses, moe_evictions, moe_prefetches) = moe_stats
        .map(|st| (st.capacity, st.hits, st.misses, st.evictions, st.prefetches))
        .unwrap_or((0, 0, 0, 0, 0));

    let ttft_med = median(passes.iter().map(|p| p.ttft_s * 1000.0).collect());
    let prefill_med_s = median(passes.iter().map(|p| p.prefill_s).collect());
    let decode_rate_med = median(
        passes
            .iter()
            .filter(|p| p.decode_s > 0.0)
            .map(|p| p.decode_tokens as f64 / p.decode_s)
            .collect(),
    );
    let decode_ms_per_tok = if decode_rate_med > 0.0 { 1000.0 / decode_rate_med } else { 0.0 };
    let prefill_tok_s = if prefill_med_s > 0.0 { prompt_ids.len() as f64 / prefill_med_s } else { 0.0 };
    let generated = passes.first().map(|p| p.generated).unwrap_or(0);
    let decoded = passes.first().map(|p| p.decode_tokens).unwrap_or(0);

    // Optional output text preview (first 120 chars) for sanity checking.
    let n_params: usize = model.gguf().tensors().map(|t| t.n_elements()).sum();
    let preview: String = passes
        .first()
        .map(|p| p.text.chars().take(120).collect())
        .unwrap_or_default();

    if args.json {
        let plan_json = match &plan {
            Some(p) => format!(
                ",\"stream_weights\":{},\"repack\":\"{}\",\"stream_file_bytes\":{},\"stream_working_bytes\":{},\"planned_cpu_bytes\":{},\"usable_cpu_bytes\":{}",
                p.repack == PlannedRepack::Stream,
                p.repack,
                p.model_tensor_bytes,
                p.weights_peak_bytes,
                p.planned_cpu_bytes,
                p.usable_cpu_budget_bytes
            ),
            None => String::new(),
        };
        let json = format!(
            concat!(
                "{{",
                "\"engine\":\"rustllm\",",
                "\"model\":\"{}\",",
                "\"model_size_bytes\":{},",
                "\"binary_size_bytes\":{},",
                "\"architecture\":\"{}\",",
                "\"params_millions\":{:.3},",
                "\"quant_bytes\":{},",
                "\"prompt\":\"{}\",",
                "\"prompt_tokens\":{},",
                "\"decode_tokens_requested\":{},",
                "\"decode_tokens_measured\":{},",
                "\"generated_tokens\":{},",
                "\"ctx_size\":{},",
                "\"threads\":{},",
                "\"simd\":\"{:?}\",",
                "\"backend\":\"{:?}\",",
                "\"kv_cache\":\"{:?}\",",
                "\"kv_cache_bytes\":{},",
                "\"scratch_bytes\":{},",
                "\"moe_cache_capacity\":{},",
                "\"moe_cache_bytes\":{},",
                "\"moe_cache_hits\":{},",
                "\"moe_cache_misses\":{},",
                "\"moe_cache_evictions\":{},",
                "\"moe_cache_prefetches\":{},",
                "\"load_ms\":{:.3},",
                "\"engine_init_ms\":{:.3},",
                "\"ttft_ms\":{:.3},",
                "\"prefill_ms\":{:.3},",
                "\"prefill_tok_s\":{:.3},",
                "\"decode_tok_s\":{:.3},",
                "\"decode_ms_per_tok\":{:.3},",
                "\"peak_rss_mb\":{:.2},",
                "\"rss_after_mb\":{:.2},",
                "\"rss_before_mb\":{:.2},",
                "\"minor_page_faults\":{},",
                "\"major_page_faults\":{},",
                "\"repeat\":{},",
                "\"warmup\":\"{}\",",
                "\"preview\":\"{}\"{}",
                "}}"
            ),
            json_escape(&model_name),
            model_size,
            bin_size,
            cfg.arch.name(),
            n_params as f64 / 1e6,
            model.gguf().bytes().len(),
            json_escape(prompt_text),
            prompt_ids.len(),
            args.n_predict,
            decoded,
            generated,
            engine_ctx,
            engine.threads(),
            engine.resolved().simd,
            engine.backend(),
            engine.kv_dtype(),
            engine.kv_cache_bytes(),
            engine.scratch_bytes(),
            moe_cap,
            moe_cache_bytes,
            moe_hits,
            moe_misses,
            moe_evictions,
            moe_prefetches,
            load_ms,
            engine_init_ms,
            ttft_med,
            prefill_med_s * 1000.0,
            prefill_tok_s,
            decode_rate_med,
            decode_ms_per_tok,
            hwm_kb as f64 / 1024.0,
            rss_after as f64 / 1024.0,
            rss0 as f64 / 1024.0,
            faults1.minflt.saturating_sub(faults0.minflt),
            faults1.majflt.saturating_sub(faults0.majflt),
            reps,
            warmup_info,
            json_escape(&preview),
            plan_json,
        );
        println!("{json}");
        if let Some(path) = &args.output {
            std::fs::write(path, &json).map_err(|e| format!("failed to write {path}: {e}"))?;
        }
    } else {
        println!("rustllm-bench | {} ({})", model_name, cfg.arch.name());
        println!("  model:         {} ({:.2} MiB)", model_path, model_size as f64 / 1048576.0);
        println!("  engine binary: {:.1} KiB", bin_size as f64 / 1024.0);
        println!("  backend:       {:?} / simd {:?}, threads={}", engine.backend(), engine.resolved().simd, engine.threads());
        println!("  kv cache:      {:?} ({:.2} MiB), scratch {:.2} MiB", engine.kv_dtype(), engine.kv_cache_bytes() as f64 / 1048576.0, engine.scratch_bytes() as f64 / 1048576.0);
        if let Some(p) = &plan {
            println!(
                "  memory budget: {} (planned {:.1} MiB / usable {:.1} MiB; stream working {:.1} MiB, file-backed {:.1} MiB; advisory, cgroup for hard cap)",
                p.repack,
                p.planned_cpu_bytes as f64 / 1048576.0,
                p.usable_cpu_budget_bytes as f64 / 1048576.0,
                p.weights_peak_bytes as f64 / 1048576.0,
                p.model_tensor_bytes as f64 / 1048576.0
            );
        }
        println!("  load:          {:.1} ms (engine init {:.1} ms)", load_ms, engine_init_ms);
        println!("  prompt:        {} tokens, generate {} tokens (measured decode {}), {} passes {}", prompt_ids.len(), generated, decoded, reps, warmup_info);
        println!("  TTFT:          {:.2} ms", ttft_med);
        println!("  prefill:       {:.2} tok/s ({:.2} ms)", prefill_tok_s, prefill_med_s * 1000.0);
        println!("  decode:        {:.2} tok/s ({:.3} ms/token)", decode_rate_med, decode_ms_per_tok);
        println!("  peak RSS:      {:.1} MiB (VmHWM; before load {:.1} MiB)", hwm_kb as f64 / 1024.0, rss0 as f64 / 1024.0);
        println!("  page faults:   {} minor, {} major (minflt/majflt delta)", faults1.minflt.saturating_sub(faults0.minflt), faults1.majflt.saturating_sub(faults0.majflt));
        if let Some(st) = moe_stats {
            println!(
                "  moe cache:     capacity {} experts ({:.1} MiB), hits {}, misses {}, evictions {}, prefetches {}",
                st.capacity,
                moe_cache_bytes as f64 / 1048576.0,
                st.hits,
                st.misses,
                st.evictions,
                st.prefetches
            );
        }
        if !preview.is_empty() {
            println!("  preview:       {}", preview.replace('\n', "\\n"));
        }
    }
    let _ = &mut stop_tokens;
    Ok(())
}
