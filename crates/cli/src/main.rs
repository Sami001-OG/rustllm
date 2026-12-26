//! `rustllm` streaming CLI: run, inspect, plan, tokenize, logits, pack.

mod stream;

use rustllm_core::{
    budget::{BudgetConfig, GpuLayersMode, MemoryPlan, PlannedRepack},
    plan_model_path, sample_token_with_history, default_threads, AlignmentPolicy, Engine,
    EngineConfig, GgufFile, KvCacheDtype, Model, RepackMode, Rng, SampleParams, SamplingScratch,
    DEFAULT_MOE_CACHE_BYTES,
};
use rustllm_kernels::{KernelBackend, RopeLayout};
use rustllm_tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use stream::StopStream;

const USAGE: &str = r#"rustllm — ultra-lightweight ARM64 LLM inference engine

USAGE:
  rustllm run       -m MODEL [-p PROMPT] [options]
  rustllm inspect   -m MODEL [--tensors] [--strict-align]
  rustllm tokenize  -m MODEL [-p PROMPT] [--ids-only] [--no-special]
  rustllm logits    -m MODEL (-p PROMPT | --tokens 1,2,3) -o FILE [options]
  rustllm pack      -m MODEL [-o SIDECAR]  Build offline packed-weight sidecar
  rustllm plan      -m MODEL [-c N] [--max-ram MB] [--max-vram MB] [--gpu-layers auto|N]

COMMON OPTIONS:
  -m, --model PATH        GGUF v3 model path (required)
  -p, --prompt TEXT       Prompt text
      --prompt-file PATH  Read prompt from file
  -c, --ctx-size N        Context capacity (default 2048)
  -t, --threads N         Worker threads including caller (default auto)
      --kv-cache TYPE     f16 (default) or q8_0
      --backend TYPE      auto (default), neon, neon-base, scalar, f32
      --prefill-batch N   Max tokens per prefill chunk (default 32)
      --strict-align      Require 64-byte alignment of data section + tensors
      --no-repack         Keep Q4_K weights zero-copy (disable load-time repacking)
      --max-ram MB        Cap usable CPU memory budget (MiB); run/plan auto-layout
      --max-vram MB       Cap/assume usable GPU VRAM budget (MiB; planning or GPU backend)
      --gpu-layers MODE   auto (default), off, or N leading layers to pin on GPU
      --moe-cache-mb MB   MoE hot-expert cache budget (default 64 MiB; 0 = stream)
      --chat              Wrap prompt in the model's chat template (ChatML/Llama-3)
      --system TEXT       System prompt for --chat
      --no-special        Do not parse special tokens in the prompt
  -h, --help              Show this help

RUN OPTIONS:
  -n, --n-predict N       Max new tokens (default 128)
      --temp F            Sampling temperature; 0 = greedy (default 0)
      --top-k N           Top-k filter, 0 disables (default 40)
      --top-p F           Nucleus threshold, 1.0 disables (default 0.95)
      --min-p F           Min-p threshold relative to max prob, 0 disables (default 0)
      --repeat-penalty F  Repetition penalty, 1.0 disables (default 1.0)
      --repeat-last-n N   History window for repetition penalties, 0 disables (default 64)
      --presence-penalty F  Additive penalty per distinct history token (default 0)
      --frequency-penalty F Additive penalty per history occurrence (default 0)
      --seed N            PRNG seed (default 42)
      --stop TEXT         Stop sequence (repeatable; supports \n \t \\ escapes)
      --stop-token ID     Additional stop token id (repeatable)
      --stats             Print timing/RSS stats to stderr

TOKENIZE OPTIONS:
      --ids-only          Print a Python-style list of token ids only

LOGITS OPTIONS:
      --tokens A,B,C      Use explicit token ids instead of tokenizing a prompt
  -o, --output FILE       Output raw little-endian f32 logits

PACK OPTIONS:
  -o, --output FILE       Sidecar output path (default: <MODEL>.rustllm-pack)
                          Model loading auto-mmaps a valid sidecar and avoids
                          resident duplicate packed weights
"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cmd {
    Run,
    Inspect,
    Tokenize,
    Logits,
    Pack,
    Plan,
}

#[derive(Clone, Debug)]
struct Args {
    cmd: Cmd,
    model: Option<String>,
    prompt: Option<String>,
    prompt_file: Option<String>,
    tokens: Option<String>,
    output: Option<String>,
    n_predict: usize,
    ctx_size: usize,
    threads: usize,
    kv_cache: KvCacheDtype,
    backend: KernelBackend,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    repeat_last_n: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    seed: u64,
    prefill_batch: usize,
    chat: bool,
    system: Option<String>,
    parse_special: bool,
    stops: Vec<String>,
    stop_tokens: Vec<u32>,
    stats: bool,
    tensors: bool,
    ids_only: bool,
    strict_align: bool,
    no_repack: bool,
    max_ram_mb: Option<u64>,
    max_vram_mb: Option<u64>,
    gpu_layers: GpuLayersMode,
    auto_memory: bool,
    rope_layout: Option<RopeLayout>,
    moe_cache_mb: Option<u64>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            cmd: Cmd::Run,
            model: None,
            prompt: None,
            prompt_file: None,
            tokens: None,
            output: None,
            n_predict: 128,
            ctx_size: 2048,
            threads: default_threads(),
            kv_cache: KvCacheDtype::F16,
            backend: KernelBackend::Auto,
            temp: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
            prefill_batch: 32,
            chat: false,
            system: None,
            parse_special: true,
            stops: Vec::new(),
            stop_tokens: Vec::new(),
            stats: false,
            tensors: false,
            ids_only: false,
            strict_align: false,
            no_repack: false,
            max_ram_mb: None,
            max_vram_mb: None,
            gpu_layers: GpuLayersMode::Auto,
            auto_memory: false,
            rope_layout: None,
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
        "f32" | "f32-dequant" | "dequant" => Ok(KernelBackend::F32Dequant),
        other => Err(format!("unknown backend `{other}`")),
    }
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('0') => out.push('\0'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() {
        return Err("no arguments (try --help)".into());
    }
    let cmd = match raw[0].as_str() {
        "run" => {
            raw.remove(0);
            Cmd::Run
        }
        "inspect" => {
            raw.remove(0);
            Cmd::Inspect
        }
        "tokenize" => {
            raw.remove(0);
            Cmd::Tokenize
        }
        "logits" => {
            raw.remove(0);
            Cmd::Logits
        }
        "pack" => {
            raw.remove(0);
            Cmd::Pack
        }
        "plan" => {
            raw.remove(0);
            Cmd::Plan
        }
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            return Ok(None);
        }
        _ => {
            if raw[0].starts_with('-') {
                Cmd::Run
            } else {
                return Err(format!("unknown command `{}`", raw[0]));
            }
        }
    };
    let mut a = Args {
        cmd,
        ..Default::default()
    };
    let mut i = 0usize;
    let next = |raw: &[String], i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        raw.get(*i)
            .cloned()
            .ok_or_else(|| format!("option {flag} requires a value"))
    };
    while i < raw.len() {
        let cur = raw[i].clone();
        match cur.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(None);
            }
            "-m" | "--model" => a.model = Some(next(&raw, &mut i, &cur)?),
            "-p" | "--prompt" => a.prompt = Some(next(&raw, &mut i, &cur)?),
            "--prompt-file" => a.prompt_file = Some(next(&raw, &mut i, &cur)?),
            "--tokens" => a.tokens = Some(next(&raw, &mut i, &cur)?),
            "-o" | "--output" | "--logits-out" => a.output = Some(next(&raw, &mut i, &cur)?),
            "-n" | "--n-predict" | "--predict" => {
                a.n_predict = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --n-predict value".to_string())?;
            }
            "-c" | "--ctx-size" => {
                a.ctx_size = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --ctx-size value".to_string())?;
            }
            "-t" | "--threads" => {
                a.threads = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --threads value".to_string())?;
            }
            "--kv-cache" => {
                a.kv_cache = next(&raw, &mut i, &cur)?.parse()?;
            }
            "--backend" => a.backend = parse_backend(&next(&raw, &mut i, &cur)?)?,
            "--temp" | "--temperature" => {
                a.temp = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --temp value".to_string())?;
            }
            "--top-k" => {
                a.top_k = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --top-k value".to_string())?;
            }
            "--top-p" => {
                a.top_p = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --top-p value".to_string())?;
            }
            "--min-p" => {
                a.min_p = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --min-p value".to_string())?;
            }
            "--repeat-penalty" => {
                a.repeat_penalty = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --repeat-penalty value".to_string())?;
            }
            "--repeat-last-n" => {
                a.repeat_last_n = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --repeat-last-n value".to_string())?;
            }
            "--presence-penalty" => {
                a.presence_penalty = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --presence-penalty value".to_string())?;
            }
            "--frequency-penalty" => {
                a.frequency_penalty = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --frequency-penalty value".to_string())?;
            }
            "--seed" => {
                a.seed = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --seed value".to_string())?;
            }
            "--prefill-batch" => {
                a.prefill_batch = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --prefill-batch value".to_string())?;
            }
            "--chat" => a.chat = true,
            "--raw" => a.chat = false,
            "--system" => a.system = Some(next(&raw, &mut i, &cur)?),
            "--no-special" => a.parse_special = false,
            "--stop" => a.stops.push(unescape(&next(&raw, &mut i, &cur)?)),
            "--stop-token" => {
                let v: u32 = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --stop-token value".to_string())?;
                a.stop_tokens.push(v);
            }
            "--stats" => a.stats = true,
            "--tensors" => a.tensors = true,
            "--ids-only" => a.ids_only = true,
            "--strict-align" | "--require-64" => a.strict_align = true,
            "--no-repack" => a.no_repack = true,
            "--max-ram" => {
                let mb: u64 = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --max-ram value (MiB)".to_string())?;
                if mb == 0 {
                    return Err("--max-ram must be greater than zero".into());
                }
                a.max_ram_mb = Some(mb);
                a.auto_memory = true;
            }
            "--max-vram" => {
                let mb: u64 = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --max-vram value (MiB)".to_string())?;
                if mb == 0 {
                    return Err("--max-vram must be greater than zero".into());
                }
                a.max_vram_mb = Some(mb);
                a.auto_memory = true;
            }
            "--gpu-layers" => {
                a.gpu_layers = next(&raw, &mut i, &cur)?.parse()?;
                a.auto_memory = true;
            }
            "--moe-cache-mb" => {
                let mb: u64 = next(&raw, &mut i, &cur)?
                    .parse()
                    .map_err(|_| "invalid --moe-cache-mb value (MiB)".to_string())?;
                a.moe_cache_mb = Some(mb);
            }
            "--rope-layout" => {
                a.rope_layout = match next(&raw, &mut i, &cur)?.as_str() {
                    "auto" => None,
                    "adjacent" | "norm" => Some(RopeLayout::Adjacent),
                    "neox" | "neo-x" => Some(RopeLayout::NeoX),
                    other => return Err(format!("unknown rope layout `{other}`")),
                };
            }
            other => {
                if other.starts_with('-') {
                    return Err(format!("unknown option `{other}`"));
                }
                if a.prompt.is_none() {
                    a.prompt = Some(other.to_string());
                } else {
                    return Err(format!("unexpected positional argument `{other}`"));
                }
            }
        }
        i += 1;
    }
    Ok(Some(a))
}

impl Args {
    fn model(&self) -> Result<&str, String> {
        self.model.as_deref().ok_or_else(|| "option -m/--model is required".to_string())
    }

    fn alignment(&self) -> AlignmentPolicy {
        if self.strict_align {
            AlignmentPolicy::Require64
        } else {
            AlignmentPolicy::Gguf
        }
    }

    fn prompt_text(&self) -> Result<String, String> {
        if let Some(p) = &self.prompt {
            return Ok(p.clone());
        }
        if let Some(path) = &self.prompt_file {
            let mut s = String::new();
            File::open(path)
                .and_then(|mut f| f.read_to_string(&mut s))
                .map_err(|e| format!("failed to read prompt file `{path}`: {e}"))?;
            return Ok(s);
        }
        Err("option -p/--prompt or --prompt-file is required".into())
    }

    fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            max_seq: self.ctx_size,
            kv_dtype: self.kv_cache,
            backend: self.backend,
            threads: self.threads,
            prefill_batch: self.prefill_batch,
            rope_layout_override: self.rope_layout,
            moe_cache_bytes: self
                .moe_cache_mb
                .map(|m| usize::try_from(m.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX))
                .unwrap_or(DEFAULT_MOE_CACHE_BYTES),
        }
    }

    fn memory_budget(&self) -> BudgetConfig {
        BudgetConfig {
            requested_ctx: self.ctx_size,
            prefill_batch: self.prefill_batch,
            max_ram_bytes: self.max_ram_mb.map(|m| m.saturating_mul(1024 * 1024)),
            max_vram_bytes: self.max_vram_mb.map(|m| m.saturating_mul(1024 * 1024)),
            gpu_layers: self.gpu_layers,
            repack_allowed: !self.no_repack,
            ..Default::default()
        }
    }
}

fn format_chat_prompt(tok: &Tokenizer, model_name: &str, prompt: &str, system: Option<&str>) -> String {
    let specials: Vec<&str> = tok.special_tokens().map(|(s, _)| s).collect();
    if specials.iter().any(|&s| s == "<|im_start|>") {
        // ChatML (Qwen2.5, SmolLM2, etc.)
        let default_sys = if model_name.to_ascii_lowercase().contains("qwen") {
            Some("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
        } else if model_name.to_ascii_lowercase().contains("smol") {
            Some("You are a helpful AI assistant named SmolLM, trained by Hugging Face")
        } else {
            None
        };
        let sys = system.or(default_sys);
        let mut s = String::new();
        if let Some(sys) = sys {
            s.push_str("<|im_start|>system\n");
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>user\n");
        s.push_str(prompt);
        s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        s
    } else if specials.iter().any(|&s| s == "<|start_header_id|>") {
        // Llama-3 style. The tokenizer adds BOS by default for llama-bpe
        // (unless metadata disables it); only embed the explicit token if the
        // tokenizer will not add it itself.
        let mut s = String::new();
        if !tok.add_bos() {
            s.push_str("<|begin_of_text|>");
        }
        if let Some(sys) = system {
            s.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
            s.push_str(sys);
            s.push_str("<|eot_id|>");
        }
        s.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
        s.push_str(prompt);
        s.push_str("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
        s
    } else {
        prompt.to_string()
    }
}

fn rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

fn cmd_tokenize(a: &Args) -> Result<(), String> {
    let gguf = GgufFile::open(a.model()?, a.alignment()).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| e.to_string())?;
    let prompt = a.prompt_text()?;
    let ids = tok.encode_ex(&prompt, a.parse_special);
    if a.ids_only {
        println!("{ids:?}");
    } else {
        for &id in &ids {
            let piece = tok.token_text(id).unwrap_or_default();
            println!("{id}\t{}", piece.escape_debug());
        }
    }
    Ok(())
}

fn cmd_inspect(a: &Args) -> Result<(), String> {
    let policy = a.alignment();
    let gguf = GgufFile::open(a.model()?, policy).map_err(|e| e.to_string())?;
    println!("GGUF version:      {}", gguf.version());
    println!("File size:         {} bytes ({:.2} MiB)", gguf.bytes().len(), gguf.bytes().len() as f64 / 1048576.0);
    println!("Tensors:           {}", gguf.tensor_infos().len());
    println!("Declared alignment:{} bytes", gguf.alignment());
    println!(
        "Data section:      file offset {} (mod 64 = {})",
        gguf.data_offset(),
        gguf.data_offset() % 64
    );
    println!(
        "Cache-line (64B):  {}",
        if gguf.is_cacheline_aligned() { "aligned" } else { "not fully aligned (GGUF 32B layout)" }
    );
    let mut counts: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut total = 0usize;
    for t in gguf.tensors() {
        let e = counts.entry(t.ty().name()).or_default();
        e.0 += 1;
        e.1 += t.byte_len();
        total += t.byte_len();
    }
    println!("Weight data:       {total} bytes ({:.2} MiB)", total as f64 / 1048576.0);
    for (name, (n, bytes)) in &counts {
        println!("  {name:<8} {n:>4} tensors  {:>10} bytes", bytes);
    }
    for key in [
        "general.architecture",
        "general.name",
        "general.file_type",
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
    ] {
        if let Some(v) = gguf.get_str_opt(key) {
            println!("{key}: {v}");
        }
    }
    match Model::load_with_repack(a.model()?, policy, RepackMode::Off) {
        Ok(model) => {
            let c = model.config();
            println!(
                "Config:            arch={} layers={} embd={} ffn={} heads={} kv_heads={} head_dim={} rope_dim={} theta={} eps={:e} rope_layout={:?} vocab={} ctx_train={}",
                c.arch.name(), c.n_layers, c.n_embd, c.n_ffn, c.n_head, c.n_head_kv, c.head_dim,
                c.rope_dim, c.rope_theta, c.rms_eps, c.rope_layout, c.n_vocab, c.n_ctx_train
            );
            println!("KV bytes/token (FP32 equiv): {}", c.kv_bytes_per_token_f32());
            match &c.rope_freqs {
                Some(f) => println!("RoPE frequency factors: {} entries (rope_freqs.weight)", f.len()),
                None => println!("RoPE frequency factors: none"),
            }
            match &c.rope_yarn {
                Some(y) => println!(
                    "RoPE scaling: yarn factor={} orig_ctx={} beta_fast={} beta_slow={} ext_factor={} attn_factor={}",
                    y.factor, y.orig_ctx, y.beta_fast, y.beta_slow, y.ext_factor, c.rope_attn_factor
                ),
                None => println!("RoPE scaling: attn_factor={}", c.rope_attn_factor),
            }
        }
        Err(e) => println!("Config:            not supported ({e})"),
    }
    if a.tensors {
        println!("\nTensors:");
        for t in gguf.tensors() {
            println!(
                "  {:<40} {:<6} dims={:?} offset={} bytes={} mod64={}",
                t.name(),
                t.ty().name(),
                t.dims(),
                t.info().rel_offset,
                t.byte_len(),
                t.address_mod64()
            );
        }
    }
    Ok(())
}

fn cmd_logits(a: &Args) -> Result<(), String> {
    let repack = if a.no_repack { RepackMode::Off } else { RepackMode::Auto };
    let model = Model::load_with_repack(a.model()?, a.alignment(), repack).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_gguf(model.gguf()).map_err(|e| e.to_string())?;
    let model_name = model.gguf().get_str_opt("general.name").unwrap_or("").to_string();
    let ids: Vec<u32> = if let Some(list) = &a.tokens {
        let mut v = Vec::new();
        for part in list.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            v.push(p.parse::<u32>().map_err(|_| format!("invalid token id `{p}`"))?);
        }
        v
    } else {
        let mut prompt = a.prompt_text()?;
        if a.chat {
            prompt = format_chat_prompt(&tok, &model_name, &prompt, a.system.as_deref());
        }
        tok.encode_ex(&prompt, a.parse_special)
    };
    if ids.is_empty() {
        return Err("empty token sequence".into());
    }
    let mut engine = Engine::new(&model, a.engine_config()).map_err(|e| e.to_string())?;
    let mut logits = vec![0.0f32; tok.vocab_size()];
    engine.prefill(&ids, &mut logits).map_err(|e| e.to_string())?;

    // Top-5 summary.
    let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    top.truncate(5);
    println!("tokens={} ids={ids:?}", ids.len());
    println!("top5={top:?}");

    let out_path = a.output.clone().unwrap_or_else(|| "logits.bin".to_string());
    let mut f = File::create(&out_path).map_err(|e| format!("failed to create `{out_path}`: {e}"))?;
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for v in &logits {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)
        .map_err(|e| format!("failed to write `{out_path}`: {e}"))?;
    eprintln!("wrote {} f32 logits to {}", logits.len(), out_path);
    Ok(())
}

fn cmd_run(a: &Args) -> Result<(), String> {
    let plan = if a.auto_memory {
        let p = plan_model_path(a.model()?, a.alignment(), &a.memory_budget())
            .map_err(|e| e.to_string())?;
        if a.stats {
            print_memory_plan(&p, a.model()?);
        }
        if !p.fits_cpu {
            return Err(format!(
                "model does not fit the CPU memory budget (planned {:.1} MiB > usable {:.1} MiB); run `rustllm plan` for details",
                p.planned_cpu_bytes as f64 / (1024.0 * 1024.0),
                p.usable_cpu_budget_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
        Some(p)
    } else {
        None
    };
    let repack = if a.no_repack {
        RepackMode::Off
    } else if let Some(p) = &plan {
        match p.repack {
            PlannedRepack::Off => RepackMode::Off,
            PlannedRepack::Sidecar | PlannedRepack::InMemory => RepackMode::Auto,
        }
    } else {
        RepackMode::Auto
    };
    let load_start = Instant::now();
    let model = Model::load_with_repack(a.model()?, a.alignment(), repack).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_gguf(model.gguf()).map_err(|e| e.to_string())?;
    let model_name = model.gguf().get_str_opt("general.name").unwrap_or("").to_string();
    let mut prompt = a.prompt_text()?;
    if a.chat {
        prompt = format_chat_prompt(&tok, &model_name, &prompt, a.system.as_deref());
    }
    let prompt_ids = tok.encode_ex(&prompt, a.parse_special);
    if prompt_ids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    let load_elapsed = load_start.elapsed();

    let mut engine_cfg = a.engine_config();
    if let Some(p) = &plan {
        engine_cfg.max_seq = p.planned_ctx.max(1);
        engine_cfg.kv_dtype = p.kv_dtype;
        if a.moe_cache_mb.is_none() {
            if let Some(m) = &p.moe {
                engine_cfg.moe_cache_bytes = usize::try_from(m.hot_cache_bytes).unwrap_or(usize::MAX);
            }
        }
    }
    let mut engine = Engine::new(&model, engine_cfg).map_err(|e| e.to_string())?;
    let vocab = tok.vocab_size();
    let mut logits = vec![0.0f32; vocab];
    let mut sample_scratch = SamplingScratch::try_new(vocab).map_err(|e| e.to_string())?;
    let mut rng = Rng::new(a.seed);
    let params = SampleParams {
        temperature: a.temp,
        top_k: a.top_k,
        top_p: a.top_p,
        min_p: a.min_p,
        repeat_penalty: a.repeat_penalty,
        repeat_last_n: a.repeat_last_n,
        presence_penalty: a.presence_penalty,
        frequency_penalty: a.frequency_penalty,
        seed: a.seed,
    };
    let mut history: Vec<u32> = prompt_ids.clone();

    let mut stops: Vec<String> = a.stops.clone();
    let specials: Vec<String> = tok.special_tokens().map(|(s, _)| s.to_string()).collect();
    if a.chat {
        for s in ["<|im_end|>", "<|eot_id|>"] {
            if specials.iter().any(|x| x == s) && !stops.iter().any(|x| x == s) {
                stops.push(s.to_string());
            }
        }
    }
    let mut stream = StopStream::new(stops.iter().map(|s| s.as_bytes()));
    let mut stop_tokens: Vec<u32> = tok.eos_token_ids().to_vec();
    stop_tokens.extend_from_slice(&a.stop_tokens);

    if a.stats {
        eprintln!(
            "loaded in {:.1} ms | prompt_tokens={} | threads={} backend={:?} kv={:?} ctx={}",
            load_elapsed.as_secs_f64() * 1000.0,
            prompt_ids.len(),
            engine.threads(),
            engine.resolved().simd,
            engine.kv_dtype(),
            engine.max_seq()
        );
        if model.repacked_bytes() > 0 {
            if model.using_pack_sidecar() {
                eprintln!(
                    "packed weights: {:.1} MiB (mmap sidecar, 4-row interleaved blocks)",
                    model.repacked_bytes() as f64 / (1024.0 * 1024.0)
                );
            } else {
                eprintln!(
                    "packed weights: {:.1} MiB in memory (4-row interleaved blocks: Q4_K/Q6_K/Q5_0; run `rustllm pack` for an mmap sidecar)",
                    model.repacked_bytes() as f64 / (1024.0 * 1024.0)
                );
            }
        }
    }

    let t_start = Instant::now();
    engine.prefill(&prompt_ids, &mut logits).map_err(|e| e.to_string())?;
    let prefill_done = Instant::now();
    if a.n_predict == 0 {
        return Ok(());
    }
    let mut token = sample_token_with_history(
        &logits,
        &history,
        &params,
        &mut sample_scratch,
        &mut rng,
    );
    let t_first = Instant::now();

    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let mut generated = 0usize;
    for step in 0..a.n_predict {
        if stop_tokens.contains(&token) {
            break;
        }
        generated += 1;
        if tok.is_special(token) {
            // Non-stop control tokens are not part of user-visible text.
        } else if let Some(bytes) = tok.token_bytes(token) {
            let (text, hit) = stream.feed(bytes);
            if !text.is_empty() {
                out.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            if hit {
                break;
            }
        }
        if step + 1 == a.n_predict {
            break;
        }
        if engine.pos() >= engine.max_seq() {
            break;
        }
        history.push(token);
        engine.decode(token, &mut logits).map_err(|e| e.to_string())?;
        token = sample_token_with_history(
            &logits,
            &history,
            &params,
            &mut sample_scratch,
            &mut rng,
        );
    }
    let tail = stream.finish();
    if !tail.is_empty() {
        out.write_all(tail.as_bytes()).map_err(|e| e.to_string())?;
    }
    out.write_all(b"\n").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    let t_end = Instant::now();

    if a.stats {
        let prefill_s = (prefill_done - t_start).as_secs_f64().max(1e-9);
        let ttft_ms = (t_first - t_start).as_secs_f64() * 1000.0;
        let decode_s = (t_end - t_first).as_secs_f64().max(1e-9);
        let decode_n = generated.saturating_sub(1);
        eprintln!(
            "prefill {:.1} ms ({:.1} tok/s) | TTFT {:.1} ms | decode {} tok in {:.1} ms ({:.1} tok/s) | generated {} | VmHWM {}",
            prefill_s * 1000.0,
            prompt_ids.len() as f64 / prefill_s,
            ttft_ms,
            decode_n,
            decode_s * 1000.0,
            if decode_n > 0 { decode_n as f64 / decode_s } else { 0.0 },
            generated,
            rss_kb().map(|k| format!("{:.1} MiB", k as f64 / 1024.0)).unwrap_or_else(|| "n/a".into())
        );
        if let Some(st) = engine.moe_cache_stats() {
            eprintln!(
                "moe cache: capacity {} experts ({:.1} MiB) | hits {} misses {} evictions {} prefetches {}",
                st.capacity,
                engine.moe_cache_bytes() as f64 / (1024.0 * 1024.0),
                st.hits,
                st.misses,
                st.evictions,
                st.prefetches
            );
        }
    }
    Ok(())
}

fn print_memory_plan(p: &MemoryPlan, model_path: &str) {
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    println!("Memory plan for {model_path}");
    println!(
        "  system RAM:       {:.1} MiB total, {:.1} MiB available ({})",
        mib(p.system_ram_total_bytes),
        mib(p.system_ram_available_bytes),
        p.memory_source
    );
    println!(
        "  safety reserve:   {:.1} MiB; usable CPU budget {:.1} MiB",
        mib(p.safety_reserve_bytes),
        mib(p.usable_cpu_budget_bytes)
    );
    println!(
        "  model tensors:    {:.1} MiB ({} packable tensors: raw {:.1} MiB, packed {:.1} MiB)",
        mib(p.model_tensor_bytes),
        p.packed_tensors,
        mib(p.packed_raw_bytes),
        mib(p.packed_bytes)
    );
    println!(
        "  weight layout:    {} (offline sidecar: {}{})",
        p.repack,
        if p.sidecar_valid { "valid" } else { "not found" },
        if p.sidecar_valid {
            format!(", {:.1} MiB file", mib(p.sidecar_file_bytes))
        } else {
            String::new()
        }
    );
    println!(
        "    peak resident weights: {:.1} MiB",
        mib(p.weights_peak_bytes)
    );
    println!(
        "  KV cache:         {:?} x {} ctx = {:.1} MiB ({} bytes/token; requested {}{})",
        p.kv_dtype,
        p.planned_ctx,
        mib(p.kv_cache_bytes),
        p.kv_bytes_per_token,
        p.requested_ctx,
        if p.ctx_reduced { ", reduced" } else { "" }
    );
    println!(
        "  scratch:          {:.1} MiB; runtime overhead {:.1} MiB",
        mib(p.scratch_bytes),
        mib(p.runtime_overhead_bytes)
    );
    println!(
        "  planned CPU peak: {:.1} MiB / {:.1} MiB usable -> {}",
        mib(p.planned_cpu_bytes),
        mib(p.usable_cpu_budget_bytes),
        if p.fits_cpu { "FITS" } else { "DOES NOT FIT" }
    );
    if p.gpu_planned {
        println!(
            "  GPU:              {} (requested {}); usable VRAM {:.1} MiB; pinned {}/{} layers = weights {:.1} MiB + KV {:.1} MiB = {:.1} MiB",
            if p.gpu_backend_active { "active" } else { "planning projection (no GPU backend compiled)" },
            p.gpu_layers_requested,
            mib(p.gpu_usable_vram_bytes),
            p.gpu_layers_pinned,
            p.gpu_layers_total,
            mib(p.gpu_weights_bytes),
            mib(p.gpu_kv_bytes),
            mib(p.gpu_layer_bytes_total)
        );
    } else {
        println!(
            "  GPU:              no active GPU backend / VRAM budget; pinned 0/{} layers (CPU-only build)",
            p.gpu_layers_total
        );
    }
    if let Some(m) = &p.moe {
        println!(
            "  MoE hot cache:    {} experts/layer, {} used/token, {} total expert slots, {:.2} MiB/expert -> {} hot slots ({:.1} MiB)",
            m.experts_per_layer,
            m.experts_used_per_token,
            m.expert_instances_total,
            mib(m.bytes_per_expert),
            m.hot_cache_experts,
            mib(m.hot_cache_bytes)
        );
    } else {
        println!("  MoE hot cache:    dense model (none)");
    }
    for w in &p.warnings {
        println!("  warning: {w}");
    }
}

fn cmd_plan(a: &Args) -> Result<(), String> {
    let model = a.model()?;
    let plan = plan_model_path(model, a.alignment(), &a.memory_budget()).map_err(|e| e.to_string())?;
    print_memory_plan(&plan, model);
    Ok(())
}

fn cmd_pack(a: &Args) -> Result<(), String> {
    let model = a.model()?;
    let out = match &a.output {
        Some(p) => PathBuf::from(p),
        None => rustllm_core::default_pack_path(Path::new(model)),
    };
    let stats = rustllm_core::write_pack_file(model, &out).map_err(|e| e.to_string())?;
    println!(
        "packed {} tensors ({:.1} MiB) from {} -> {}",
        stats.tensors,
        stats.packed_bytes as f64 / (1024.0 * 1024.0),
        model,
        out.display()
    );
    println!(
        "sidecar size: {:.1} MiB (source {:.1} MiB); subsequent loads auto-mmap it",
        stats.output_bytes as f64 / (1024.0 * 1024.0),
        stats.source_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn real_main() -> Result<(), String> {
    let Some(a) = parse_args()? else {
        return Ok(());
    };
    match a.cmd {
        Cmd::Run => cmd_run(&a),
        Cmd::Inspect => cmd_inspect(&a),
        Cmd::Tokenize => cmd_tokenize(&a),
        Cmd::Logits => cmd_logits(&a),
        Cmd::Pack => cmd_pack(&a),
        Cmd::Plan => cmd_plan(&a),
    }
}

fn main() {
    // Restore the default SIGPIPE disposition so piping output to `head`/`less`
    // terminates quietly instead of panicking on a broken stdout pipe.
    #[cfg(unix)]
    unsafe {
        extern "C" {
            fn signal(signum: i32, handler: usize) -> usize;
        }
        signal(13, 0); // SIGPIPE, SIG_DFL
    }
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}

