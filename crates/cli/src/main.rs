#![allow(
    clippy::needless_range_loop,
    clippy::field_reassign_with_default,
    clippy::vec_init_then_push,
    clippy::manual_clamp,
    clippy::len_without_is_empty,
    clippy::manual_checked_ops,
    clippy::manual_memcpy,
    clippy::large_enum_variant,
    clippy::chunks_exact_to_as_chunks,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::if_same_then_else,
    clippy::too_many_arguments,
    clippy::unnecessary_cast
)]
//! `rustllm` streaming CLI: run, inspect, plan, tokenize, logits, pack.

mod gpu;
mod stream;

use rustllm_core::{
    budget::{BudgetConfig, GpuLayersMode, MemoryPlan, PlannedRepack},
    argmax_logits, fill_sampling_distribution, plan_model_path, plan_model_path_with_draft,
    sample_from_distribution,
    sample_token_with_history, verify_draft_stochastic_step, verify_greedy_penalized_step,
    verify_ngram_stochastic_step, default_threads, AlignmentPolicy, Engine, EngineConfig,
    GgufFile, KvCacheDtype, Model, NgramIndex, RepackMode, Rng, SampleParams, SamplingScratch,
    SpeculativeStats, DEFAULT_MOE_CACHE_BYTES,
};
use rustllm_kernels::{KernelBackend, RopeLayout};
use rustllm_tokenizer::Tokenizer;
#[cfg(feature = "qwen4")]
use rustllm_core::{
    validate_qwen4_execution_path, Qwen4Config, Qwen4Model, Qwen4RuntimeState,
    Qwen4SplitWeights, SplitGguf,
};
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
      --stream-weights    CPU file-backed mmap weight streaming (advisory; cgroup for hard cap)
      --max-ram MB        Cap usable CPU memory budget (MiB); run/plan auto-layout
      --max-vram MB       Cap/assume usable GPU VRAM budget (MiB; planning or GPU backend)
      --gpu-layers MODE   auto (default), off, or N leading layers to pin on GPU
                          (requires a build with --features vulkan|cuda|metal)
      --gpu-strict        Require a GPU backend; fail instead of CPU fallback
      --moe-cache-mb MB   MoE hot-expert cache budget (default 64 MiB; 0 = stream)
      --draft-model PATH  Draft model for lossless speculative decoding
      --draft-k MODE      Draft tokens per step: auto (default) or 1..8
      --speculate-ngram   Force zero-RAM n-gram self-speculation (default:
                          adaptive n-gram speculation gated on measured
                          acceptance; use --no-speculate-ngram to disable)
      --no-speculate-ngram Disable the default adaptive n-gram speculation
      --ngram-size N      N-gram length for self-speculation (default 3)
      --ngram-max-draft N Max n-gram draft tokens per step (default 5, 1..8)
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

#[cfg(feature = "bench-trace")]
const BENCH_TRACE_USAGE: &str =
    "      --token-trace PATH  Write opt-in benchmark sampled token-ID trace JSON\n";

#[cfg(feature = "qwen4")]
const QWEN4_USAGE: &str =
    "      --reasoning-effort MODE  Qwen4 chat reasoning effort: xhigh, high (default), low, off\n";

#[cfg(feature = "moe-page-policy")]
const MOE_PAGE_POLICY_USAGE: &str =
    "      --moe-page-policy-hot-mb MB  Experimental MoE expert page retention (per-layer owned-page budget; requires --stream-weights)\n";

#[cfg(feature = "moe-page-policy")]
fn print_moe_page_policy_stats(st: rustllm_core::MoeExpertPolicyStats) {
    eprintln!(
        "moe page policy: enabled={} budget_bytes={} accesses={} releases={} retained_experts={} evicted_experts={} discard_ranges={} discard_bytes={} shared_edge_pages={} shared_edge_bytes={}",
        st.enabled,
        st.budget_bytes,
        st.accesses,
        st.releases,
        st.retained_experts,
        st.evicted_experts,
        st.discard_ranges,
        st.discard_bytes,
        st.shared_edge_pages_accounted,
        st.shared_edge_bytes_accounted
    );
}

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
    stream_weights: bool,
    max_ram_mb: Option<u64>,
    max_vram_mb: Option<u64>,
    gpu_layers: GpuLayersMode,
    gpu_strict: bool,
    auto_memory: bool,
    rope_layout: Option<RopeLayout>,
    moe_cache_mb: Option<u64>,
    draft_model: Option<String>,
    draft_k: Option<usize>,
    speculate_ngram: bool,
    no_speculate_ngram: bool,
    ngram_size: usize,
    ngram_max_draft: usize,
    #[cfg(feature = "bench-trace")]
    token_trace: Option<String>,
    #[cfg(feature = "moe-page-policy")]
    moe_page_policy_hot_mb: Option<u64>,
    #[cfg(feature = "qwen4")]
    reasoning_effort: Option<String>,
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
            stream_weights: false,
            max_ram_mb: None,
            max_vram_mb: None,
            gpu_layers: GpuLayersMode::Auto,
            gpu_strict: false,
            auto_memory: false,
            rope_layout: None,
            moe_cache_mb: None,
            draft_model: None,
            draft_k: None,
            speculate_ngram: false,
            no_speculate_ngram: false,
            ngram_size: 3,
            ngram_max_draft: 5,
            #[cfg(feature = "bench-trace")]
            token_trace: None,
            #[cfg(feature = "moe-page-policy")]
            moe_page_policy_hot_mb: None,
            #[cfg(feature = "qwen4")]
            reasoning_effort: None,
        }
    }
}

#[inline(never)]
fn err_string<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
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

#[inline(never)]
fn next_arg(raw: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    raw.get(*i)
        .cloned()
        .ok_or_else(|| format!("option {flag} requires a value"))
}

#[inline(never)]
fn parse_arg_val<T: std::str::FromStr>(s: &str, msg: &str) -> Result<T, String> {
    s.parse::<T>().map_err(|_| msg.to_string())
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
            #[cfg(feature = "bench-trace")]
            print!("{BENCH_TRACE_USAGE}");
            #[cfg(feature = "moe-page-policy")]
            print!("{MOE_PAGE_POLICY_USAGE}");
            #[cfg(feature = "qwen4")]
            print!("{QWEN4_USAGE}");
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
    while i < raw.len() {
        let cur = raw[i].clone();
        match cur.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                #[cfg(feature = "bench-trace")]
                print!("{BENCH_TRACE_USAGE}");
                #[cfg(feature = "moe-page-policy")]
                print!("{MOE_PAGE_POLICY_USAGE}");
                #[cfg(feature = "qwen4")]
                print!("{QWEN4_USAGE}");
                return Ok(None);
            }
            "-m" | "--model" => a.model = Some(next_arg(&raw, &mut i, &cur)?),
            "-p" | "--prompt" => a.prompt = Some(next_arg(&raw, &mut i, &cur)?),
            "--prompt-file" => a.prompt_file = Some(next_arg(&raw, &mut i, &cur)?),
            "--tokens" => a.tokens = Some(next_arg(&raw, &mut i, &cur)?),
            "-o" | "--output" | "--logits-out" => a.output = Some(next_arg(&raw, &mut i, &cur)?),
            "-n" | "--n-predict" | "--predict" => {
                a.n_predict = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --n-predict value")?;
            }
            "-c" | "--ctx-size" => {
                a.ctx_size = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --ctx-size value")?;
            }
            "-t" | "--threads" => {
                a.threads = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --threads value")?;
            }
            "--kv-cache" => {
                a.kv_cache = next_arg(&raw, &mut i, &cur)?.parse()?;
            }
            "--backend" => a.backend = parse_backend(&next_arg(&raw, &mut i, &cur)?)?,
            "--temp" | "--temperature" => {
                a.temp = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --temp value")?;
            }
            "--top-k" => {
                a.top_k = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --top-k value")?;
            }
            "--top-p" => {
                a.top_p = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --top-p value")?;
            }
            "--min-p" => {
                a.min_p = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --min-p value")?;
            }
            "--repeat-penalty" => {
                a.repeat_penalty = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --repeat-penalty value")?;
            }
            "--repeat-last-n" => {
                a.repeat_last_n = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --repeat-last-n value")?;
            }
            "--presence-penalty" => {
                a.presence_penalty = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --presence-penalty value")?;
            }
            "--frequency-penalty" => {
                a.frequency_penalty = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --frequency-penalty value")?;
            }
            "--seed" => {
                a.seed = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --seed value")?;
            }
            "--prefill-batch" => {
                a.prefill_batch = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --prefill-batch value")?;
            }
            "--chat" => a.chat = true,
            "--raw" => a.chat = false,
            "--system" => a.system = Some(next_arg(&raw, &mut i, &cur)?),
            "--no-special" => a.parse_special = false,
            "--stop" => a.stops.push(unescape(&next_arg(&raw, &mut i, &cur)?)),
            "--stop-token" => {
                let v: u32 = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --stop-token value")?;
                a.stop_tokens.push(v);
            }
            "--stats" => a.stats = true,
            "--tensors" => a.tensors = true,
            "--ids-only" => a.ids_only = true,
            "--strict-align" | "--require-64" => a.strict_align = true,
            "--no-repack" => a.no_repack = true,
            "--stream-weights" => a.stream_weights = true,
            "--max-ram" => {
                let mb: u64 = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --max-ram value (MiB)")?;
                if mb == 0 {
                    return Err("--max-ram must be greater than zero".into());
                }
                a.max_ram_mb = Some(mb);
                a.auto_memory = true;
            }
            "--max-vram" => {
                let mb: u64 = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --max-vram value (MiB)")?;
                if mb == 0 {
                    return Err("--max-vram must be greater than zero".into());
                }
                a.max_vram_mb = Some(mb);
                a.auto_memory = true;
            }
            "--gpu-layers" => {
                a.gpu_layers = next_arg(&raw, &mut i, &cur)?.parse()?;
                a.auto_memory = true;
            }
            "--gpu-strict" => {
                a.gpu_strict = true;
                a.auto_memory = true;
            }
            "--moe-cache-mb" => {
                let mb: u64 = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --moe-cache-mb value (MiB)")?;
                a.moe_cache_mb = Some(mb);
            }
            #[cfg(feature = "moe-page-policy")]
            "--moe-page-policy-hot-mb" => {
                let mb: u64 = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --moe-page-policy-hot-mb value (MiB)")?;
                a.moe_page_policy_hot_mb = Some(mb);
            }
            #[cfg(feature = "qwen4")]
            "--reasoning-effort" => {
                let mode = next_arg(&raw, &mut i, &cur)?;
                if !matches!(mode.as_str(), "xhigh" | "high" | "low" | "off") {
                    return Err("--reasoning-effort must be xhigh, high, low, or off".into());
                }
                a.reasoning_effort = Some(mode);
            }
            "--draft-model" => {
                a.draft_model = Some(next_arg(&raw, &mut i, &cur)?);
            }
            "--draft-k" => {
                let v = next_arg(&raw, &mut i, &cur)?;
                if v == "auto" {
                    a.draft_k = None;
                } else {
                    let k: usize = parse_arg_val(&v, "invalid --draft-k value (auto or 1..8)")?;
                    if !(1..=8).contains(&k) {
                        return Err("--draft-k must be 1..8 or auto".into());
                    }
                    a.draft_k = Some(k);
                }
            }
            "--speculate-ngram" => {
                a.speculate_ngram = true;
            }
            "--no-speculate-ngram" => {
                a.no_speculate_ngram = true;
            }
            "--ngram-size" => {
                let n: usize = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --ngram-size value")?;
                if n == 0 {
                    return Err("--ngram-size must be >= 1".into());
                }
                a.ngram_size = n;
            }
            "--ngram-max-draft" => {
                let n: usize = parse_arg_val(&next_arg(&raw, &mut i, &cur)?, "invalid --ngram-max-draft value")?;
                if !(1..=8).contains(&n) {
                    return Err("--ngram-max-draft must be 1..8".into());
                }
                a.ngram_max_draft = n;
            }
            #[cfg(feature = "bench-trace")]
            "--token-trace" => {
                a.token_trace = Some(next_arg(&raw, &mut i, &cur)?);
            }
            "--rope-layout" => {
                a.rope_layout = match next_arg(&raw, &mut i, &cur)?.as_str() {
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
    if a.gpu_strict && a.gpu_layers == GpuLayersMode::Off {
        return Err("--gpu-strict conflicts with --gpu-layers off".into());
    }
    if a.draft_model.is_some() && a.speculate_ngram {
        return Err("--draft-model and --speculate-ngram are mutually exclusive".into());
    }
    if a.speculate_ngram && a.no_speculate_ngram {
        return Err("--speculate-ngram and --no-speculate-ngram are mutually exclusive".into());
    }
    if a.no_speculate_ngram && a.cmd != Cmd::Run {
        return Err("--no-speculate-ngram is only supported by the run subcommand".into());
    }
    if a.draft_model.is_some() && !matches!(a.cmd, Cmd::Run | Cmd::Plan) {
        return Err("--draft-model is only supported by the run/plan subcommands".into());
    }
    if a.speculate_ngram && a.cmd != Cmd::Run {
        return Err("--speculate-ngram is only supported by the run subcommand".into());
    }
    #[cfg(feature = "bench-trace")]
    {
        if a.token_trace.is_some() && a.cmd != Cmd::Run {
            return Err("--token-trace is only supported by the run subcommand".into());
        }
        if a.token_trace.is_some() && (a.draft_model.is_some() || a.speculate_ngram) {
            return Err("--token-trace is not supported with speculative decoding".into());
        }
    }
    if a.stream_weights {
        if a.cmd == Cmd::Logits && a.max_ram_mb.is_some() {
            return Err("--stream-weights with --max-ram is not supported by logits".into());
        }
        if a.gpu_strict || matches!(a.gpu_layers, GpuLayersMode::Fixed(n) if n > 0) {
            return Err(
                "--stream-weights is CPU-only and conflicts with --gpu-strict/--gpu-layers".into(),
            );
        }
    }
    #[cfg(feature = "moe-page-policy")]
    if a.moe_page_policy_hot_mb.is_some() {
        if !a.stream_weights {
            return Err("--moe-page-policy-hot-mb requires --stream-weights".into());
        }
        if !matches!(a.cmd, Cmd::Run | Cmd::Logits) {
            return Err("--moe-page-policy-hot-mb is only supported by run/logits".into());
        }
        if a.draft_model.is_some() || a.speculate_ngram {
            return Err("--moe-page-policy-hot-mb is not supported with speculative decoding".into());
        }
    }
    #[cfg(feature = "qwen4")]
    if a.reasoning_effort.is_some() {
        if !a.chat {
            return Err("--reasoning-effort requires --chat".into());
        }
        if !matches!(a.cmd, Cmd::Run | Cmd::Logits) {
            return Err("--reasoning-effort is only supported by run/logits".into());
        }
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

    #[cfg(feature = "moe-page-policy")]
    fn moe_page_policy_hot_bytes(&self) -> Option<u64> {
        self.moe_page_policy_hot_mb
            .map(|m| m.saturating_mul(1024 * 1024))
    }

    fn memory_budget(&self) -> BudgetConfig {
        BudgetConfig {
            requested_ctx: self.ctx_size,
            requested_kv_dtype: Some(self.kv_cache),
            prefill_batch: self.prefill_batch,
            max_ram_bytes: self.max_ram_mb.map(|m| m.saturating_mul(1024 * 1024)),
            max_vram_bytes: self.max_vram_mb.map(|m| m.saturating_mul(1024 * 1024)),
            gpu_layers: self.gpu_layers,
            repack_allowed: !self.no_repack,
            stream_weights: self.stream_weights,
            ..Default::default()
        }
    }
}

fn format_chat_prompt(tok: &Tokenizer, model_name: &str, prompt: &str, system: Option<&str>) -> String {
    if tok.special_tokens().any(|(s, _)| s == "<|im_start|>") {
        // ChatML (Qwen2.5, SmolLM2, etc.)
        let name = model_name.as_bytes();
        let has = |needle: &[u8]| {
            name.windows(needle.len()).any(|w| w.eq_ignore_ascii_case(needle))
        };
        let default_sys = if has(b"qwen") {
            Some("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
        } else if has(b"smol") {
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
    } else if tok.special_tokens().any(|(s, _)| s == "<|start_header_id|>") {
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

#[inline(never)]
fn cmd_tokenize(a: &Args) -> Result<(), String> {
    let gguf = GgufFile::open(a.model()?, a.alignment()).map_err(err_string)?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(err_string)?;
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

#[inline(never)]
fn cmd_inspect(a: &Args) -> Result<(), String> {
    let policy = a.alignment();
    let gguf = GgufFile::open(a.model()?, policy).map_err(err_string)?;
    println!(
        "GGUF version:      {}\nFile size:         {} bytes ({:.2} MiB)\nTensors:           {}\nDeclared alignment:{} bytes\nData section:      file offset {} (mod 64 = {})\nCache-line (64B):  {}",
        gguf.version(),
        gguf.bytes().len(),
        gguf.bytes().len() as f64 / 1048576.0,
        gguf.tensor_infos().len(),
        gguf.alignment(),
        gguf.data_offset(),
        gguf.data_offset() % 64,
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
                "Config:            arch={} layers={} embd={} ffn={} heads={} kv_heads={} head_dim={} rope_dim={} theta={} eps={:e} rope_layout={:?} vocab={} ctx_train={}\nKV bytes/token (FP32 equiv): {}",
                c.arch.name(), c.n_layers, c.n_embd, c.n_ffn, c.n_head, c.n_head_kv, c.head_dim,
                c.rope_dim, c.rope_theta, c.rms_eps, c.rope_layout, c.n_vocab, c.n_ctx_train,
                c.kv_bytes_per_token_f32()
            );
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

#[inline(never)]
fn cmd_logits(a: &Args) -> Result<(), String> {
    #[cfg(feature = "qwen4")]
    if qwen4_path_requested(a)? {
        return cmd_logits_qwen4(a);
    }
    #[cfg(feature = "qwen4")]
    if a.reasoning_effort.is_some() {
        return Err("--reasoning-effort is only supported by the experimental Qwen4 chat path".into());
    }
    let gpu_state = resolve_cli_gpu(a)?;
    let repack = repack_mode_for(a, gpu_state.plan.as_ref());
    let (skip_layers, skip_output) = gpu_repack_skip(
        repack,
        gpu_state.plan.as_ref(),
        gpu_state.active_gpu,
        gpu_state.pinned_layers,
    );
    let model = Model::load_with_repack_skip(
        a.model()?,
        a.alignment(),
        repack,
        skip_layers,
        skip_output,
    )
    .map_err(err_string)?;
    let tok = Tokenizer::from_gguf(model.gguf()).map_err(err_string)?;
    let model_name = model.gguf().get_str_opt("general.name").unwrap_or("");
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
            prompt = format_chat_prompt(&tok, model_name, &prompt, a.system.as_deref());
        }
        tok.encode_ex(&prompt, a.parse_special)
    };
    if ids.is_empty() {
        return Err("empty token sequence".into());
    }
    if let Some(p) = &gpu_state.plan {
        if !p.fits_cpu {
            return Err(format!(
                "model does not fit the CPU memory budget (planned {:.1} MiB > usable {:.1} MiB); run `rustllm plan` for details",
                p.planned_cpu_bytes as f64 / (1024.0 * 1024.0),
                p.usable_cpu_budget_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
    }
    let mut engine_cfg = a.engine_config();
    if let Some(p) = &gpu_state.plan {
        engine_cfg.max_seq = p.planned_ctx.max(1);
        engine_cfg.kv_dtype = p.kv_dtype;
    }
    warn_q8_gpu(engine_cfg.kv_dtype, gpu_state.active_gpu);
    let threads = engine_cfg.threads;
    let mut engine = gpu::build_engine(
        &model,
        engine_cfg.clone(),
        gpu_state.active_gpu,
        gpu_state.pinned_layers,
        threads,
        a.gpu_strict,
    )?;
    if let (Some(kind), Some(probe)) = (gpu_state.active_gpu, gpu_state.probe) {
        eprintln!(
            "GPU: {:?} device {:.1} MiB, pinned {} layers (hybrid GPU/CPU)",
            kind,
            probe.memory.total_bytes as f64 / (1024.0 * 1024.0),
            gpu_state.pinned_layers
        );
    }
    if model.repacked_bytes() > 0 {
        eprintln!(
            "packed weights: {:.1} MiB in memory",
            model.repacked_bytes() as f64 / (1024.0 * 1024.0)
        );
    } else if gpu_state.active_gpu.is_some() {
        eprintln!("packed weights: 0.0 MiB in memory (GPU-pinned layers use VRAM weights)");
    }
    #[cfg(feature = "moe-page-policy")]
    if let Some(hot) = a.moe_page_policy_hot_bytes() {
        engine
            .configure_moe_expert_page_policy(true, hot)
            .map_err(err_string)?;
    }
    let mut logits = vec![0.0f32; tok.vocab_size()];
    engine.prefill(&ids, &mut logits).map_err(err_string)?;
    #[cfg(feature = "moe-page-policy")]
    if a.moe_page_policy_hot_mb.is_some() {
        if let Some(st) = engine.moe_expert_page_policy_stats() {
            print_moe_page_policy_stats(st);
        }
    }

    // Top-5 summary (linear fixed-size scan avoids monomorphizing a full sort).
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(5);
    for (idx, &val) in logits.iter().enumerate() {
        let pos = top
            .iter()
            .position(|&(_, cur)| val > cur)
            .unwrap_or(top.len());
        if pos < 5 {
            if top.len() == 5 {
                top.pop();
            }
            top.insert(pos, (idx, val));
        }
    }
    println!("tokens={} ids={ids:?}\ntop5={top:?}", ids.len());

    let out_path = a.output.as_deref().unwrap_or("logits.bin");
    let mut f = File::create(out_path).map_err(|e| format!("failed to create `{out_path}`: {e}"))?;
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for v in &logits {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)
        .map_err(|e| format!("failed to write `{out_path}`: {e}"))?;
    eprintln!("wrote {} f32 logits to {}", logits.len(), out_path);
    Ok(())
}

struct SpecRunResult {
    generated: usize,
    stats: SpeculativeStats,
    first_token_at: Instant,
}

#[inline]
fn valid_stop(stop_tokens: &[u32], token: u32) -> bool {
    stop_tokens.contains(&token)
}

/// Emit one token through the streaming stop handler. Returns
/// `(emitted_any, done)` where `done` means generation should stop.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stream_spec_token<W: Write>(
    tok: &Tokenizer,
    token: u32,
    stop_tokens: &[u32],
    stream: &mut StopStream,
    out: &mut W,
    generated: &mut usize,
    n_predict: usize,
) -> Result<(bool, bool), String> {
    if valid_stop(stop_tokens, token) {
        return Ok((false, true));
    }
    if *generated >= n_predict {
        return Ok((false, true));
    }
    *generated += 1;
    let mut stop_hit = false;
    if !tok.is_special(token) {
        if let Some(bytes) = tok.token_bytes(token) {
            let (text, hit) = stream.feed(bytes);
            if !text.is_empty() {
                out.write_all(text.as_bytes()).map_err(err_string)?;
                out.flush().map_err(err_string)?;
            }
            if hit {
                stop_hit = true;
            }
        }
    }
    Ok((true, stop_hit || *generated >= n_predict))
}

/// Adaptive gating for default n-gram self-speculation.
///
/// The controller starts with a moderate draft cap, lowers the cap while
/// acceptance is middling, and disables proposals for a cooldown window of
/// plain decode steps when the measured acceptance EMA drops below the
/// threshold. After the cooldown a probe proposal re-enables speculation.
struct AdaptiveNgram {
    ema: f32,
    cooldown: usize,
    max_draft: usize,
}

impl AdaptiveNgram {
    const ACCEPT_THRESHOLD: f32 = 0.4;
    const COOLDOWN_STEPS: usize = 12;
    const INITIAL_EMA: f32 = 0.8;

    fn new(max_draft: usize) -> Self {
        Self {
            ema: Self::INITIAL_EMA,
            cooldown: 0,
            max_draft: max_draft.max(1),
        }
    }

    fn allowing(&self) -> bool {
        self.cooldown == 0
    }

    /// Draft-token cap derived from the measured acceptance EMA.
    fn draft_limit(&self) -> usize {
        let lo = 2.min(self.max_draft);
        ((self.ema * self.max_draft as f32).round() as usize).clamp(lo, self.max_draft)
    }

    fn on_plain_step(&mut self) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            if self.cooldown == 0 {
                self.ema = Self::INITIAL_EMA;
            }
        }
    }

    fn on_verify(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let ratio = accepted as f32 / drafted as f32;
        self.ema = 0.7 * self.ema + 0.3 * ratio;
        if self.ema < Self::ACCEPT_THRESHOLD {
            self.cooldown = Self::COOLDOWN_STEPS;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_spec_ngram<W: Write>(
    a: &Args,
    tok: &Tokenizer,
    engine: &mut Engine<'_, gpu::CliBackend>,
    adaptive: bool,
    prompt_ids: &[u32],
    logits: &mut [f32],
    params: &SampleParams,
    sample_scratch: &mut SamplingScratch,
    rng: &mut Rng,
    history: &mut Vec<u32>,
    stop_tokens: &[u32],
    stream: &mut StopStream,
    out: &mut W,
) -> Result<SpecRunResult, String> {
    let vocab = logits.len();
    let max_draft = a.draft_k.unwrap_or(a.ngram_max_draft).clamp(1, 8);
    let capacity = (engine.max_seq() + 1).max(a.ngram_size + 2);
    let mut index = NgramIndex::try_new(capacity, a.ngram_size).map_err(err_string)?;
    for &t in prompt_ids {
        index.push(t);
    }
    let mut draft = [0u32; 8];
    let mut emitted = [0u32; 9];
    let mut verify_logits = vec![0.0f32; max_draft * vocab];
    let stochastic = params.temperature > 0.0;
    let mut p_buf = vec![0.0f32; vocab];
    let mut stats = SpeculativeStats::default();
    let mut generated = 0usize;
    let mut first_token_at: Option<Instant> = None;
    let mut gate = AdaptiveNgram::new(max_draft);

    while generated < a.n_predict {
        let remaining_predict = a.n_predict - generated;
        if remaining_predict == 0 {
            break;
        }
        let ctx_left = engine.max_seq().saturating_sub(engine.pos());
        if ctx_left == 0 {
            if generated == 0 {
                let token = sample_token_with_history(logits, history, params, sample_scratch, rng);
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                let (was_emitted, done) = stream_spec_token(
                    tok, token, stop_tokens, stream, out, &mut generated, a.n_predict,
                )?;
                if was_emitted {
                    stats.emitted += 1;
                }
                let _ = done;
            }
            break;
        }
        let mut k = if adaptive && !gate.allowing() {
            0
        } else {
            index.propose(&mut draft)
        };
        k = k.min(max_draft).min(remaining_predict);
        if adaptive && k > 0 {
            k = k.min(gate.draft_limit());
        }
        if ctx_left >= 2 {
            k = k.min(ctx_left - 1);
        } else {
            k = 0;
        }
        if k == 0 {
            // No usable proposal / no room for batched verification:
            // single-token baseline step.
            stats.steps += 1;
            if adaptive {
                gate.on_plain_step();
            }
            let token = sample_token_with_history(logits, history, params, sample_scratch, rng);
            if first_token_at.is_none() {
                first_token_at = Some(Instant::now());
            }
            let (was_emitted, done) = stream_spec_token(
                tok, token, stop_tokens, stream, out, &mut generated, a.n_predict,
            )?;
            if was_emitted {
                stats.emitted += 1;
            }
            if done {
                break;
            }
            history.push(token);
            index.push(token);
            engine.decode(token, logits).map_err(err_string)?;
            continue;
        }
        stats.drafted += k as u64;
        stats.steps += 1;
        let start_pos = engine.pos();
        engine
            .verify_tokens(&draft[..k], &mut verify_logits[..k * vocab])
            .map_err(err_string)?;
        let result = if !stochastic {
            verify_greedy_penalized_step(
                logits,
                &draft[..k],
                &verify_logits[..k * vocab],
                params,
                sample_scratch,
                history,
                &mut p_buf,
                &mut emitted,
            )
            .map_err(err_string)?
        } else {
            verify_ngram_stochastic_step(
                logits,
                &draft[..k],
                &verify_logits[..k * vocab],
                params,
                sample_scratch,
                history,
                rng,
                &mut p_buf,
                &mut emitted,
            )
            .map_err(err_string)?
        };
        stats.accepted += result.accepted as u64;
        if adaptive {
            gate.on_verify(k, result.accepted);
        }
        let mut done_flag = false;
        for idx in 0..result.emitted {
            let token = emitted[idx];
            if first_token_at.is_none() {
                first_token_at = Some(Instant::now());
            }
            let (was_emitted, done) = stream_spec_token(
                tok, token, stop_tokens, stream, out, &mut generated, a.n_predict,
            )?;
            if was_emitted {
                stats.emitted += 1;
            }
            if done {
                done_flag = true;
                break;
            }
            index.push(token);
        }
        if done_flag {
            break;
        }
        let y = emitted[result.accepted];
        engine
            .truncate(start_pos + result.accepted)
            .map_err(err_string)?;
        engine.decode(y, logits).map_err(err_string)?;
    }
    Ok(SpecRunResult {
        generated,
        stats,
        first_token_at: first_token_at.unwrap_or_else(Instant::now),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_spec_draft<W: Write>(
    a: &Args,
    tok: &Tokenizer,
    target: &mut Engine<'_, gpu::CliBackend>,
    draft_engine: &mut Engine<'_, gpu::CliBackend>,
    target_logits: &mut [f32],
    draft_logits: &mut [f32],
    draft_tmp: &mut [f32],
    params: &SampleParams,
    sample_scratch: &mut SamplingScratch,
    target_rng: &mut Rng,
    draft_rng: &mut Rng,
    history: &mut Vec<u32>,
    stop_tokens: &[u32],
    stream: &mut StopStream,
    out: &mut W,
) -> Result<SpecRunResult, String> {
    let vocab = target_logits.len();
    let max_k = 8usize;
    let stochastic = params.temperature > 0.0;
    let mut draft_buf = [0u32; 8];
    let mut emitted = [0u32; 9];
    let mut verify_logits = vec![0.0f32; max_k * vocab];
    let mut q_all = if stochastic { vec![0.0f32; max_k * vocab] } else { Vec::new() };
    let mut p_buf = vec![0.0f32; vocab];
    let mut res_buf = if stochastic { vec![0.0f32; vocab] } else { Vec::new() };
    let mut stats = SpeculativeStats::default();
    let mut generated = 0usize;
    let mut first_token_at: Option<Instant> = None;
    let mut ema_accept = 0.5f32;

    while generated < a.n_predict {
        let remaining_predict = a.n_predict - generated;
        if remaining_predict == 0 {
            break;
        }
        let ctx_left = target.max_seq().saturating_sub(target.pos());
        if ctx_left == 0 {
            if generated == 0 {
                let token =
                    sample_token_with_history(target_logits, history, params, sample_scratch, target_rng);
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                let (was_emitted, _done) = stream_spec_token(
                    tok, token, stop_tokens, stream, out, &mut generated, a.n_predict,
                )?;
                if was_emitted {
                    stats.emitted += 1;
                }
            }
            break;
        }
        let mut k = match a.draft_k {
            Some(f) => f,
            None => (ema_accept * 8.0).round() as usize,
        }
        .clamp(1, 8);
        k = k.min(remaining_predict);
        if ctx_left >= 2 {
            k = k.min(ctx_left - 1);
        } else {
            k = 0;
        }
        if k == 0 {
            stats.steps += 1;
            let token =
                sample_token_with_history(target_logits, history, params, sample_scratch, target_rng);
            if first_token_at.is_none() {
                first_token_at = Some(Instant::now());
            }
            let (was_emitted, done) = stream_spec_token(
                tok, token, stop_tokens, stream, out, &mut generated, a.n_predict,
            )?;
            if was_emitted {
                stats.emitted += 1;
            }
            if done {
                break;
            }
            history.push(token);
            target.decode(token, target_logits).map_err(err_string)?;
            draft_engine.decode(token, draft_logits).map_err(err_string)?;
            continue;
        }
        let start_pos = target.pos();
        if draft_engine.pos() != start_pos {
            return Err(format!(
                "draft/target KV position desync: draft={} target={}",
                draft_engine.pos(),
                start_pos
            ));
        }
        let committed_len = history.len();
        stats.drafted += k as u64;
        stats.steps += 1;
        // a. Draft k tokens autoregressively with the draft model.
        for i in 0..k {
            let token = if stochastic {
                let q_row = &mut q_all[i * vocab..(i + 1) * vocab];
                let _ = fill_sampling_distribution(
                    draft_logits,
                    Some(history),
                    params,
                    sample_scratch,
                    q_row,
                );
                sample_from_distribution(q_row, draft_rng)
            } else {
                let fb = fill_sampling_distribution(
                    draft_logits,
                    Some(history),
                    params,
                    sample_scratch,
                    &mut p_buf,
                );
                if fb != u32::MAX {
                    fb
                } else {
                    argmax_logits(draft_logits)
                }
            };
            draft_buf[i] = token;
            history.push(token);
            if i + 1 < k {
                draft_engine.decode(token, draft_logits).map_err(err_string)?;
            }
        }
        history.truncate(committed_len);
        // b. Single batched target forward over all k draft tokens.
        target
            .verify_tokens(&draft_buf[..k], &mut verify_logits[..k * vocab])
            .map_err(err_string)?;
        // c. Exact rejection sampling.
        let result = if !stochastic {
            verify_greedy_penalized_step(
                target_logits,
                &draft_buf[..k],
                &verify_logits[..k * vocab],
                params,
                sample_scratch,
                history,
                &mut p_buf,
                &mut emitted,
            )
            .map_err(err_string)?
        } else {
            verify_draft_stochastic_step(
                target_logits,
                &draft_buf[..k],
                &q_all[..k * vocab],
                &verify_logits[..k * vocab],
                params,
                sample_scratch,
                history,
                target_rng,
                &mut p_buf,
                &mut res_buf,
                &mut emitted,
            )
            .map_err(err_string)?
        };
        stats.accepted += result.accepted as u64;
        let mut done_flag = false;
        for idx in 0..result.emitted {
            let token = emitted[idx];
            if first_token_at.is_none() {
                first_token_at = Some(Instant::now());
            }
            let (was_emitted, done) = stream_spec_token(
                tok, token, stop_tokens, stream, out, &mut generated, a.n_predict,
            )?;
            if was_emitted {
                stats.emitted += 1;
            }
            if done {
                done_flag = true;
                break;
            }
        }
        if done_flag {
            break;
        }
        // d. Roll back / advance both KV caches synchronously.
        let accepted = result.accepted;
        let y = emitted[accepted];
        target
            .truncate(start_pos + accepted)
            .map_err(err_string)?;
        target.decode(y, target_logits).map_err(err_string)?;
        let already_in_draft = if accepted == k {
            k.saturating_sub(1)
        } else {
            accepted
        };
        draft_engine
            .truncate(start_pos + already_in_draft)
            .map_err(err_string)?;
        if accepted < k {
            draft_engine
                .decode(y, draft_logits)
                .map_err(err_string)?;
        } else {
            if k >= 1 {
                draft_engine
                    .decode(draft_buf[k - 1], draft_tmp)
                    .map_err(err_string)?;
            }
            draft_engine
                .decode(y, draft_logits)
                .map_err(err_string)?;
        }
        let ratio = accepted as f32 / k as f32;
        ema_accept = 0.8 * ema_accept + 0.2 * ratio;
    }
    Ok(SpecRunResult {
        generated,
        stats,
        first_token_at: first_token_at.unwrap_or_else(Instant::now),
    })
}

#[inline(never)]
fn probe_cli_gpu(a: &Args) -> Result<Option<gpu::GpuProbe>, String> {
    let probe_res = if a.stream_weights || a.gpu_layers == GpuLayersMode::Off {
        Ok(None)
    } else {
        gpu::probe_gpu()
    };
    let gpu_probe = match probe_res {
        Ok(p) => p,
        Err(reason) => {
            if a.gpu_strict {
                return Err(format!("--gpu-strict: no usable GPU backend ({reason})"));
            }
            eprintln!("GPU backend unavailable: {reason}; falling back to CPU backend");
            None
        }
    };
    if a.gpu_strict && gpu_probe.is_none() {
        return Err(if gpu::gpu_feature_compiled() {
            "--gpu-strict: no compatible GPU device/driver detected".into()
        } else {
            "--gpu-strict requires a binary built with --features cuda|metal|vulkan".into()
        });
    }
    Ok(gpu_probe)
}

#[inline(never)]
fn build_memory_plan(
    a: &Args,
    model: &str,
    gpu_probe: Option<&gpu::GpuProbe>,
) -> Result<MemoryPlan, String> {
    let mut budget = a.memory_budget();
    if let Some(probe) = gpu_probe {
        budget.gpu_backend_active = true;
        budget.gpu_free_vram_bytes = Some(probe.memory.free_bytes);
    }
    if let Some(draft) = a.draft_model.as_deref() {
        plan_model_path_with_draft(Path::new(model), Path::new(draft), a.alignment(), &budget)
            .map_err(err_string)
    } else {
        plan_model_path(model, a.alignment(), &budget).map_err(err_string)
    }
}

struct CliGpuPlan {
    probe: Option<gpu::GpuProbe>,
    plan: Option<MemoryPlan>,
    active_gpu: Option<gpu::GpuKind>,
    pinned_layers: usize,
}

#[inline(never)]
fn resolve_cli_gpu(a: &Args) -> Result<CliGpuPlan, String> {
    let gpu_probe = probe_cli_gpu(a)?;
    let want_gpu = gpu_probe.is_some();
    let plan = if a.auto_memory || want_gpu {
        Some(build_memory_plan(a, a.model()?, gpu_probe.as_ref())?)
    } else {
        None
    };
    let pinned_layers = if want_gpu {
        plan.as_ref()
            .filter(|p| p.gpu_backend_active)
            .map(|p| p.gpu_layers_pinned)
            .unwrap_or(0)
    } else {
        0
    };
    let active_gpu = if pinned_layers > 0 {
        gpu_probe.map(|p| p.kind)
    } else {
        None
    };
    if a.gpu_strict && active_gpu.is_none() {
        return Err(
            "--gpu-strict: planner could not pin any GPU layer (insufficient VRAM or 0 layers requested)"
                .into(),
        );
    }
    if gpu_probe.is_some() && want_gpu && active_gpu.is_none() {
        eprintln!(
            "GPU backend detected but no layers fit the planned VRAM budget; falling back to CPU backend"
        );
    }
    Ok(CliGpuPlan {
        probe: gpu_probe,
        plan,
        active_gpu,
        pinned_layers,
    })
}

fn repack_mode_for(a: &Args, plan: Option<&MemoryPlan>) -> RepackMode {
    if a.stream_weights {
        RepackMode::Stream
    } else if a.no_repack {
        RepackMode::Off
    } else if let Some(p) = plan {
        match p.repack {
            PlannedRepack::Off => RepackMode::Off,
            PlannedRepack::Sidecar | PlannedRepack::InMemory => RepackMode::Auto,
            PlannedRepack::Stream => RepackMode::Stream,
        }
    } else {
        RepackMode::Auto
    }
}

fn gpu_repack_skip(
    repack: RepackMode,
    plan: Option<&MemoryPlan>,
    active_gpu: Option<gpu::GpuKind>,
    pinned_layers: usize,
) -> (usize, bool) {
    if repack != RepackMode::Auto || active_gpu.is_none() || pinned_layers == 0 {
        return (0, false);
    }
    let total = plan.map(|p| p.gpu_layers_total).unwrap_or(0);
    (pinned_layers, total > 0 && pinned_layers >= total)
}

fn warn_q8_gpu(kv_dtype: KvCacheDtype, active_gpu: Option<gpu::GpuKind>) {
    if kv_dtype == KvCacheDtype::Q8_0 && active_gpu.is_some() {
        eprintln!(
            "warning: --kv-cache q8_0 with GPU-pinned layers executes Q8_0 KV attention on the CPU (GPU matmuls remain on device; F16 KV is fully GPU-resident)"
        );
    }
}

#[cfg(feature = "bench-trace")]
struct BenchmarkTokenTrace {
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    stopped_on_eog: bool,
    eog_token: Option<u32>,
    stop_reason: &'static str,
}

#[cfg(feature = "bench-trace")]
impl BenchmarkTokenTrace {
    fn new(prompt_ids: &[u32]) -> Self {
        Self {
            prompt_ids: prompt_ids.to_vec(),
            generated_ids: Vec::new(),
            stopped_on_eog: false,
            eog_token: None,
            stop_reason: "max_tokens",
        }
    }

    fn write_json(&self, path: &str) -> Result<(), String> {
        let ids = |ids: &[u32]| {
            let mut s = String::from("[");
            for (i, id) in ids.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                s.push_str(&id.to_string());
            }
            s.push(']');
            s
        };
        let eog = self
            .eog_token
            .map(|t| t.to_string())
            .unwrap_or_else(|| "null".to_string());
        let text = format!(
            "{{\n  \"schema\": 1,\n  \"engine\": \"rustllm\",\n  \"prompt_token_ids\": {},\n  \"prompt_tokens\": {},\n  \"generated_token_ids\": {},\n  \"generated_tokens\": {},\n  \"stopped_on_eog\": {},\n  \"eog_token\": {},\n  \"stop_reason\": \"{}\"\n}}\n",
            ids(&self.prompt_ids),
            self.prompt_ids.len(),
            ids(&self.generated_ids),
            self.generated_ids.len(),
            if self.stopped_on_eog { "true" } else { "false" },
            eog,
            self.stop_reason,
        );
        std::fs::write(path, text)
            .map_err(|e| format!("failed to write benchmark token trace `{path}`: {e}"))
    }
}

#[cfg(feature = "qwen4")]
fn qwen4_path_requested(a: &Args) -> Result<bool, String> {
    let gguf = GgufFile::open(a.model()?, a.alignment()).map_err(err_string)?;
    Ok(gguf.get_str_opt("general.architecture") == Some("qwen4exp"))
}

#[cfg(feature = "qwen4")]
fn validate_qwen4_cli_flags(a: &Args) -> Result<(), String> {
    if a.stream_weights {
        return Err("qwen4: --stream-weights is not supported by the experimental Qwen4 split path".into());
    }
    if a.max_ram_mb.is_some() || a.max_vram_mb.is_some() {
        return Err("qwen4: generic --max-ram/--max-vram planning is not supported; use cgroup limits for memory tests".into());
    }
    if a.draft_model.is_some() || a.speculate_ngram {
        return Err("qwen4: speculative decoding and draft models are not supported".into());
    }
    if a.moe_cache_mb.is_some() {
        return Err("qwen4: --moe-cache-mb is not applicable".into());
    }
    if a.kv_cache != KvCacheDtype::F16 {
        return Err("qwen4: hybrid state/KV memory is fixed FP32/F16; other --kv-cache modes are unsupported".into());
    }
    if a.gpu_strict {
        return Err("qwen4: GPU execution is not implemented; use the CPU-only path with --gpu-layers off".into());
    }
    let gpu_probe = probe_cli_gpu(a)?;
    validate_qwen4_execution_path(
        gpu_probe.is_some(),
        a.gpu_layers,
        a.draft_model.is_some() || a.speculate_ngram,
    )
    .map_err(err_string)?;
    Ok(())
}

#[cfg(feature = "qwen4")]
fn qwen4_prompt_ids(a: &Args, tok: &Tokenizer, _model_name: &str) -> Result<Vec<u32>, String> {
    let prompt = a.prompt_text()?;
    let ids = if a.chat {
        let effort = a.reasoning_effort.as_deref().unwrap_or("high");
        tok.encode_qwen4_chat_prompt(&prompt, a.system.as_deref(), effort)
            .map_err(|e| format!("qwen4 chat tokenization: {e}"))?
    } else {
        tok.encode_ex(&prompt, a.parse_special)
    };
    if ids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    Ok(ids)
}

#[cfg(feature = "qwen4")]
#[allow(clippy::too_many_arguments)]
fn qwen4_prefill(
    model: &Qwen4Model<'_>,
    runtime: &mut Qwen4RuntimeState,
    prompt_ids: &[u32],
    chunk: usize,
    logits: &mut [f32],
    vocab: usize,
) -> Result<(), String> {
    let chunk = chunk.max(1);
    let mut pos = 0usize;
    let mut last_offset = 0usize;
    while pos < prompt_ids.len() {
        let n = (prompt_ids.len() - pos).min(chunk);
        let end = pos + n;
        model
            .forward_chunk(
                runtime,
                &prompt_ids[pos..end],
                &mut logits[..n * vocab],
                None,
            )
            .map_err(err_string)?;
        last_offset = (n - 1) * vocab;
        pos = end;
    }
    logits.copy_within(last_offset..last_offset + vocab, 0);
    Ok(())
}

#[cfg(feature = "qwen4")]
fn cmd_run_qwen4(a: &Args) -> Result<(), String> {
    validate_qwen4_cli_flags(a)?;
    let command_start = Instant::now();
    let load_start = Instant::now();
    let split = SplitGguf::open_first(a.model()?, a.alignment()).map_err(err_string)?;
    let cfg = Qwen4Config::from_shards(&split).map_err(err_string)?;
    let bound = Qwen4SplitWeights::from_split(&cfg, &split).map_err(err_string)?;
    let tok = Tokenizer::from_gguf(split.primary()).map_err(err_string)?;
    let model_name = split.primary().get_str_opt("general.name").unwrap_or("");
    if a.ctx_size == 0 {
        return Err("--ctx-size must be positive".into());
    }
    if a.ctx_size > cfg.n_ctx_train {
        return Err(format!(
            "--ctx-size {} exceeds Qwen4 training context {}",
            a.ctx_size, cfg.n_ctx_train
        ));
    }
    let max_seq = a.ctx_size;
    let prompt_ids = qwen4_prompt_ids(a, &tok, model_name)?;
    if prompt_ids.len() > max_seq {
        return Err(format!(
            "prompt tokens {} exceed context capacity {}",
            prompt_ids.len(),
            max_seq
        ));
    }
    let load_elapsed = load_start.elapsed();
    let vocab = cfg.n_vocab;
    let mut stops = a.stops.clone();
    let specials: Vec<String> = tok.special_tokens().map(|(s, _)| s.to_string()).collect();
    if a.chat {
        for s in ["<|im_end|>", "<|eot_id|>"] {
            if specials.iter().any(|x| x == s) && !stops.iter().any(|x| x == s) {
                stops.push(s.to_string());
            }
        }
    }
    let mut stop_tokens: Vec<u32> = tok.eos_token_ids().to_vec();
    stop_tokens.extend_from_slice(&a.stop_tokens);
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
    let mut runtime =
        Qwen4RuntimeState::new(&cfg, max_seq, a.prefill_batch).map_err(err_string)?;
    let chunk = runtime.max_batch().min(32).max(1);
    let mut logits = Vec::new();
    logits
        .try_reserve_exact(chunk * vocab)
        .map_err(|_| format!("failed to allocate {} logits floats", chunk * vocab))?;
    logits.resize(chunk * vocab, 0.0);
    let mut sampling = SamplingScratch::try_new(vocab).map_err(err_string)?;
    let mut rng = Rng::new(a.seed);
    let mut history = prompt_ids.clone();
    history
        .try_reserve(a.n_predict.saturating_add(16))
        .map_err(|_| "failed to reserve generation history".to_string())?;

    if a.stats {
        eprintln!(
            "loaded in {:.1} ms | prompt_tokens={} | threads=1 backend=Qwen4CPU kv=FP32 ctx={}",
            load_elapsed.as_secs_f64() * 1000.0,
            prompt_ids.len(),
            max_seq
        );
    }
    bound
        .with_model(&cfg, |model| -> Result<(), String> {
            let t_start = Instant::now();
            qwen4_prefill(
                model,
                &mut runtime,
                &prompt_ids,
                chunk,
                &mut logits,
                vocab,
            )?;
            let prefill_done = Instant::now();
            #[cfg(feature = "bench-trace")]
            let mut token_trace = a
                .token_trace
                .as_deref()
                .map(|_| BenchmarkTokenTrace::new(&prompt_ids));
            if a.n_predict == 0 {
                #[cfg(feature = "bench-trace")]
                if let (Some(path), Some(trace)) = (a.token_trace.as_deref(), token_trace.as_ref()) {
                    trace.write_json(path)?;
                }
                return Ok(());
            }
            let stdout = std::io::stdout();
            let mut out = std::io::BufWriter::new(stdout.lock());
            let mut stream = StopStream::new(stops.iter().map(|s| s.as_bytes()));
            let mut token = sample_token_with_history(
                &logits[..vocab],
                &history,
                &params,
                &mut sampling,
                &mut rng,
            );
            let t_first = Instant::now();
            let mut generated = 0usize;
            for step in 0..a.n_predict {
                if stop_tokens.contains(&token) {
                    #[cfg(feature = "bench-trace")]
                    if let Some(trace) = token_trace.as_mut() {
                        trace.stopped_on_eog = true;
                        trace.eog_token = Some(token);
                        trace.stop_reason = "eog";
                    }
                    break;
                }
                generated += 1;
                #[cfg(feature = "bench-trace")]
                if let Some(trace) = token_trace.as_mut() {
                    trace.generated_ids.push(token);
                }
                if tok.is_special(token) {
                    // Non-stop control tokens are not part of user-visible text.
                } else if let Some(bytes) = tok.token_bytes(token) {
                    let (text, hit) = stream.feed(bytes);
                    if !text.is_empty() {
                        out.write_all(text.as_bytes()).map_err(err_string)?;
                        out.flush().map_err(err_string)?;
                    }
                    if hit {
                        #[cfg(feature = "bench-trace")]
                        if let Some(trace) = token_trace.as_mut() {
                            trace.stop_reason = "stop_sequence";
                        }
                        break;
                    }
                }
                if step + 1 == a.n_predict {
                    break;
                }
                if runtime.position() >= max_seq {
                    #[cfg(feature = "bench-trace")]
                    if let Some(trace) = token_trace.as_mut() {
                        trace.stop_reason = "context_limit";
                    }
                    break;
                }
                history.push(token);
                model
                    .forward_chunk(&mut runtime, &[token], &mut logits[..vocab], None)
                    .map_err(err_string)?;
                token = sample_token_with_history(
                    &logits[..vocab],
                    &history,
                    &params,
                    &mut sampling,
                    &mut rng,
                );
            }
            let tail = stream.finish();
            if !tail.is_empty() {
                out.write_all(tail.as_bytes()).map_err(err_string)?;
            }
            out.write_all(b"\n").map_err(err_string)?;
            out.flush().map_err(err_string)?;
            let t_end = Instant::now();
            #[cfg(feature = "bench-trace")]
            if let (Some(path), Some(trace)) = (a.token_trace.as_deref(), token_trace.as_ref()) {
                trace.write_json(path)?;
            }
            if a.stats {
                let prefill_s = (prefill_done - t_start).as_secs_f64().max(1e-9);
                let ttft_ms = (t_first - t_start).as_secs_f64() * 1000.0;
                let load_inclusive_first_token_ms =
                    (t_first - command_start).as_secs_f64() * 1000.0;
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
                eprintln!(
                    "first_token: post_load_ttft {:.1} ms | load_inclusive {:.1} ms",
                    ttft_ms,
                    load_inclusive_first_token_ms
                );
            }
            Ok(())
        })
        .map_err(err_string)??;
    Ok(())
}

#[cfg(feature = "qwen4")]
fn cmd_logits_qwen4(a: &Args) -> Result<(), String> {
    validate_qwen4_cli_flags(a)?;
    let split = SplitGguf::open_first(a.model()?, a.alignment()).map_err(err_string)?;
    let cfg = Qwen4Config::from_shards(&split).map_err(err_string)?;
    let bound = Qwen4SplitWeights::from_split(&cfg, &split).map_err(err_string)?;
    let tok = Tokenizer::from_gguf(split.primary()).map_err(err_string)?;
    let model_name = split.primary().get_str_opt("general.name").unwrap_or("");
    let ids: Vec<u32> = if let Some(list) = &a.tokens {
        let mut v = Vec::new();
        for part in list.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            v.push(
                p.parse::<u32>()
                    .map_err(|_| format!("invalid token id `{p}`"))?,
            );
        }
        v
    } else {
        qwen4_prompt_ids(a, &tok, model_name)?
    };
    if ids.is_empty() {
        return Err("empty token sequence".into());
    }
    if ids.len() > cfg.n_ctx_train {
        return Err(format!(
            "token sequence {} exceeds Qwen4 training context {}",
            ids.len(),
            cfg.n_ctx_train
        ));
    }
    let max_seq = ids.len().max(1);
    let mut runtime = Qwen4RuntimeState::new(&cfg, max_seq, 1).map_err(err_string)?;
    let mut logits = vec![0.0f32; cfg.n_vocab];
    bound
        .with_model(&cfg, |model| -> Result<(), String> {
            for &id in &ids {
                if id as usize >= cfg.n_vocab {
                    return Err(format!(
                        "token id {id} out of range for vocabulary {}",
                        cfg.n_vocab
                    ));
                }
                model
                    .forward_chunk(&mut runtime, &[id], &mut logits, None)
                    .map_err(err_string)?;
            }
            Ok(())
        })
        .map_err(err_string)??;
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(5);
    for (idx, &val) in logits.iter().enumerate() {
        let pos = top
            .iter()
            .position(|&(_, cur)| val > cur)
            .unwrap_or(top.len());
        if pos < 5 {
            if top.len() == 5 {
                top.pop();
            }
            top.insert(pos, (idx, val));
        }
    }
    println!("tokens={} ids={ids:?}\ntop5={top:?}", ids.len());
    let out_path = a.output.as_deref().unwrap_or("logits.bin");
    let mut f = File::create(out_path).map_err(|e| format!("failed to create `{out_path}`: {e}"))?;
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for v in &logits {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)
        .map_err(|e| format!("failed to write `{out_path}`: {e}"))?;
    eprintln!("wrote {} f32 logits to {}", logits.len(), out_path);
    Ok(())
}

#[inline(never)]
fn cmd_run(a: &Args) -> Result<(), String> {
    #[cfg(feature = "qwen4")]
    if qwen4_path_requested(a)? {
        return cmd_run_qwen4(a);
    }
    #[cfg(feature = "qwen4")]
    if a.reasoning_effort.is_some() {
        return Err("--reasoning-effort is only supported by the experimental Qwen4 chat path".into());
    }
    let command_start = Instant::now();
    let gpu_state = resolve_cli_gpu(a)?;
    let gpu_probe = gpu_state.probe;
    let plan = gpu_state.plan;
    let pinned_layers = gpu_state.pinned_layers;
    let active_gpu = gpu_state.active_gpu;
    if let Some(p) = &plan {
        if !p.fits_cpu {
            return Err(format!(
                "model does not fit the CPU memory budget (planned {:.1} MiB > usable {:.1} MiB); run `rustllm plan` for details",
                p.planned_cpu_bytes as f64 / (1024.0 * 1024.0),
                p.usable_cpu_budget_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
    }
    let repack = repack_mode_for(a, plan.as_ref());
    let (skip_layers, skip_output) = gpu_repack_skip(
        repack,
        plan.as_ref(),
        active_gpu,
        pinned_layers,
    );
    let load_start = Instant::now();
    let model = Model::load_with_repack_skip(
        a.model()?,
        a.alignment(),
        repack,
        skip_layers,
        skip_output,
    )
    .map_err(err_string)?;
    let tok = Tokenizer::from_gguf(model.gguf()).map_err(err_string)?;
    let model_name = model.gguf().get_str_opt("general.name").unwrap_or("");
    let mut prompt = a.prompt_text()?;
    if a.chat {
        prompt = format_chat_prompt(&tok, model_name, &prompt, a.system.as_deref());
    }
    let prompt_ids = tok.encode_ex(&prompt, a.parse_special);
    if prompt_ids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    let draft_model = if let Some(path) = a.draft_model.as_deref() {
        Some(Model::load_with_repack(path, a.alignment(), repack).map_err(|e| {
            format!("failed to load draft model `{path}`: {e}")
        })?)
    } else {
        None
    };
    let draft_tok = if let Some(dm) = &draft_model {
        Some(Tokenizer::from_gguf(dm.gguf()).map_err(|e| format!("draft tokenizer: {e}"))?)
    } else {
        None
    };
    if let (Some(dm), Some(dt)) = (&draft_model, &draft_tok) {
        if dt.vocab_size() != tok.vocab_size()
            || dm.config().n_vocab != model.config().n_vocab
            || !tok.compatible_with(dt)
        {
            return Err(
                "draft and target models have incompatible tokenizers/vocabularies".into(),
            );
        }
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
    warn_q8_gpu(engine_cfg.kv_dtype, active_gpu);
    let threads = engine_cfg.threads;
    let mut engine = gpu::build_engine(
        &model,
        engine_cfg.clone(),
        active_gpu,
        pinned_layers,
        threads,
        a.gpu_strict,
    )?;
    if a.stream_weights && a.max_ram_mb.is_some() {
        if let Some(p) = &plan {
            engine
                .configure_stream_file_cache_budget(p.stream_cache_bytes)
                .map_err(err_string)?;
        }
    }
    #[cfg(feature = "moe-page-policy")]
    if let Some(hot) = a.moe_page_policy_hot_bytes() {
        engine
            .configure_moe_expert_page_policy(true, hot)
            .map_err(err_string)?;
    }
    let mut draft_engine = if let Some(dm) = &draft_model {
        let mut draft =
            gpu::build_engine(dm, engine_cfg.clone(), None, 0, threads, false)
                .map_err(|e| format!("draft engine: {e}"))?;
        if a.stream_weights && a.max_ram_mb.is_some() {
            draft
                .configure_stream_file_cache_budget(0)
                .map_err(err_string)?;
        }
        Some(draft)
    } else {
        None
    };
    let vocab = tok.vocab_size();
    let mut logits = vec![0.0f32; vocab];
    let mut draft_logits = if draft_model.is_some() { vec![0.0f32; vocab] } else { Vec::new() };
    let mut draft_tmp = if draft_model.is_some() { vec![0.0f32; vocab] } else { Vec::new() };
    let mut sample_scratch = SamplingScratch::try_new(vocab).map_err(err_string)?;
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
    history.reserve(a.n_predict.saturating_add(16));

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
            engine.backend(),
            engine.kv_dtype(),
            engine.max_seq()
        );
        #[cfg(target_arch = "x86_64")]
        if engine.backend() == KernelBackend::Auto && rustllm_kernels::raw_k_vnni_available() {
            eprintln!("CPU raw Q4_K/Q6_K: AVX-512 VNNI");
        }
        #[cfg(target_arch = "aarch64")]
        eprintln!("CPU SIMD: {:?}", engine.resolved().simd);
        if let (Some(kind), Some(probe)) = (active_gpu, gpu_probe) {
            eprintln!(
                "GPU: {:?} device {:.1} MiB, pinned {} layers (hybrid GPU/CPU)",
                kind,
                probe.memory.total_bytes as f64 / (1024.0 * 1024.0),
                pinned_layers
            );
        }
        if model.repacked_bytes() > 0 {
            if model.using_pack_sidecar() {
                eprintln!(
                    "packed weights: {:.1} MiB (mmap sidecar, 4-row interleaved blocks)",
                    model.repacked_bytes() as f64 / (1024.0 * 1024.0)
                );
            } else {
                eprintln!(
                    "packed weights: {:.1} MiB in memory (packed row blocks: Q4_K/Q6_K/Q5_0; run `rustllm pack` for an mmap sidecar)",
                    model.repacked_bytes() as f64 / (1024.0 * 1024.0)
                );
            }
        } else if active_gpu.is_some() && pinned_layers > 0 {
            eprintln!("packed weights: 0.0 MiB in memory (GPU-pinned layers use VRAM weights)");
        }
    }

    let t_start = Instant::now();
    if let Some(de) = draft_engine.as_mut() {
        de.prefill(&prompt_ids, &mut draft_logits)
            .map_err(|e| format!("draft prefill: {e}"))?;
    }
    engine.prefill(&prompt_ids, &mut logits).map_err(err_string)?;
    let prefill_done = Instant::now();
    #[cfg(feature = "bench-trace")]
    let mut token_trace = a
        .token_trace
        .as_deref()
        .map(|_| BenchmarkTokenTrace::new(&prompt_ids));
    if a.n_predict == 0 {
        #[cfg(feature = "bench-trace")]
        if let (Some(path), Some(trace)) = (a.token_trace.as_deref(), token_trace.as_ref()) {
            trace.write_json(path)?;
        }
        return Ok(());
    }

    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let mut generated = 0usize;
    let t_first: Instant;
    let mut spec_stats: Option<SpeculativeStats> = None;
    let mut spec_mode = "";
    #[cfg(feature = "bench-trace")]
    let trace_blocks_spec = a.token_trace.is_some();
    #[cfg(not(feature = "bench-trace"))]
    let trace_blocks_spec = false;
    #[cfg(feature = "moe-page-policy")]
    let page_policy_blocks_spec = a.moe_page_policy_hot_mb.is_some();
    #[cfg(not(feature = "moe-page-policy"))]
    let page_policy_blocks_spec = false;
    // Default: adaptive n-gram self-speculation whenever it is compatible
    // with the selected mode (explicit --speculate-ngram forces it on).
    let adaptive_ngram = !a.speculate_ngram
        && !a.no_speculate_ngram
        && draft_engine.is_none()
        && !trace_blocks_spec
        && !page_policy_blocks_spec;
    if a.speculate_ngram || adaptive_ngram {
        let res = run_spec_ngram(
            a,
            &tok,
            &mut engine,
            adaptive_ngram,
            &prompt_ids,
            &mut logits,
            &params,
            &mut sample_scratch,
            &mut rng,
            &mut history,
            &stop_tokens,
            &mut stream,
            &mut out,
        )?;
        generated = res.generated;
        spec_stats = if adaptive_ngram && res.stats.drafted == 0 {
            None
        } else {
            Some(res.stats)
        };
        spec_mode = if adaptive_ngram { "ngram-adaptive" } else { "ngram" };
        t_first = res.first_token_at;
    } else if draft_engine.is_some() {
        let mut draft_rng = Rng::new(a.seed ^ 0x9e37_79b9_7f4a_7c15);
        let de = draft_engine.as_mut().unwrap();
        let res = run_spec_draft(
            a,
            &tok,
            &mut engine,
            de,
            &mut logits,
            &mut draft_logits,
            &mut draft_tmp,
            &params,
            &mut sample_scratch,
            &mut rng,
            &mut draft_rng,
            &mut history,
            &stop_tokens,
            &mut stream,
            &mut out,
        )?;
        generated = res.generated;
        spec_stats = Some(res.stats);
        spec_mode = "draft";
        t_first = res.first_token_at;
    } else {
        let mut token = sample_token_with_history(
            &logits,
            &history,
            &params,
            &mut sample_scratch,
            &mut rng,
        );
        t_first = Instant::now();
        for step in 0..a.n_predict {
            if stop_tokens.contains(&token) {
                #[cfg(feature = "bench-trace")]
                if let Some(trace) = token_trace.as_mut() {
                    trace.stopped_on_eog = true;
                    trace.eog_token = Some(token);
                    trace.stop_reason = "eog";
                }
                break;
            }
            generated += 1;
            #[cfg(feature = "bench-trace")]
            if let Some(trace) = token_trace.as_mut() {
                trace.generated_ids.push(token);
            }
            if tok.is_special(token) {
                // Non-stop control tokens are not part of user-visible text.
            } else if let Some(bytes) = tok.token_bytes(token) {
                let (text, hit) = stream.feed(bytes);
                if !text.is_empty() {
                    out.write_all(text.as_bytes()).map_err(err_string)?;
                    out.flush().map_err(err_string)?;
                }
                if hit {
                    #[cfg(feature = "bench-trace")]
                    if let Some(trace) = token_trace.as_mut() {
                        trace.stop_reason = "stop_sequence";
                    }
                    break;
                }
            }
            if step + 1 == a.n_predict {
                break;
            }
            if engine.pos() >= engine.max_seq() {
                #[cfg(feature = "bench-trace")]
                if let Some(trace) = token_trace.as_mut() {
                    trace.stop_reason = "context_limit";
                }
                break;
            }
            history.push(token);
            engine.decode(token, &mut logits).map_err(err_string)?;
            token = sample_token_with_history(
                &logits,
                &history,
                &params,
                &mut sample_scratch,
                &mut rng,
            );
        }
    }
    let tail = stream.finish();
    if !tail.is_empty() {
        out.write_all(tail.as_bytes()).map_err(err_string)?;
    }
    out.write_all(b"\n").map_err(err_string)?;
    out.flush().map_err(err_string)?;
    let t_end = Instant::now();
    #[cfg(feature = "bench-trace")]
    if let (Some(path), Some(trace)) = (a.token_trace.as_deref(), token_trace.as_ref()) {
        trace.write_json(path)?;
    }

    if a.stats {
        let prefill_s = (prefill_done - t_start).as_secs_f64().max(1e-9);
        let ttft_ms = (t_first - t_start).as_secs_f64() * 1000.0;
        let load_inclusive_first_token_ms =
            (t_first - command_start).as_secs_f64() * 1000.0;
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
        eprintln!(
            "first_token: post_load_ttft {:.1} ms | load_inclusive {:.1} ms",
            ttft_ms,
            load_inclusive_first_token_ms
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
        #[cfg(feature = "moe-page-policy")]
        if let Some(st) = engine.moe_expert_page_policy_stats() {
            print_moe_page_policy_stats(st);
        }
        if let Some(st) = spec_stats {
            let eff = if st.steps > 0 {
                st.emitted as f64 / st.steps as f64
            } else {
                0.0
            };
            eprintln!(
                "speculative: mode={} drafted={} accepted={} ratio={:.3} mean_accepted_per_step={:.2} target_steps={} emitted={} target_step_speedup={:.2}x decode_tok_s={:.2}",
                spec_mode,
                st.drafted,
                st.accepted,
                st.accepted_ratio(),
                st.mean_accepted_per_step(),
                st.steps,
                st.emitted,
                eff,
                if decode_n > 0 { decode_n as f64 / decode_s } else { 0.0 }
            );
        }
    }
    Ok(())
}

fn print_memory_plan(p: &MemoryPlan, model_path: &str) {
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    println!(
        "Memory plan for {model_path}\n  system RAM:       {:.1} MiB total, {:.1} MiB available ({})\n  safety reserve:   {:.1} MiB; usable CPU budget {:.1} MiB\n  model tensors:    {:.1} MiB ({} packable tensors: raw {:.1} MiB, packed {:.1} MiB)\n  weight layout:    {} (offline sidecar: {}{})\n    peak resident weights: {:.1} MiB\n  KV cache:         {:?} x {} ctx = {:.1} MiB ({} bytes/token; requested {}{})\n  scratch:          {:.1} MiB; runtime overhead {:.1} MiB\n  planned CPU peak: {:.1} MiB / {:.1} MiB usable -> {}",
        mib(p.system_ram_total_bytes),
        mib(p.system_ram_available_bytes),
        p.memory_source,
        mib(p.safety_reserve_bytes),
        mib(p.usable_cpu_budget_bytes),
        mib(p.model_tensor_bytes),
        p.packed_tensors,
        mib(p.packed_raw_bytes),
        mib(p.packed_bytes),
        p.repack,
        if p.sidecar_valid { "valid" } else { "not found" },
        if p.sidecar_valid {
            format!(", {:.1} MiB file", mib(p.sidecar_file_bytes))
        } else {
            String::new()
        },
        mib(p.weights_peak_bytes),
        p.kv_dtype,
        p.planned_ctx,
        mib(p.kv_cache_bytes),
        p.kv_bytes_per_token,
        p.requested_ctx,
        if p.ctx_reduced { ", reduced" } else { "" },
        mib(p.scratch_bytes),
        mib(p.runtime_overhead_bytes),
        mib(p.planned_cpu_bytes),
        mib(p.usable_cpu_budget_bytes),
        if p.fits_cpu { "FITS" } else { "DOES NOT FIT" }
    );
    if p.repack == PlannedRepack::Stream
        && (p.stream_cache_bytes > 0 || p.stream_cold_layers > 0)
    {
        println!(
            "  stream file cache: {:.1} MiB hot retention; {}/{} layers cold (range fadvise DONTNEED)",
            mib(p.stream_cache_bytes),
            p.stream_cold_layers,
            p.gpu_layers_total
        );
    }
    if p.draft_model_bytes > 0 {
        println!(
            "  draft model:      {:.1} MiB included (weights + KV + scratch at ctx {})",
            mib(p.draft_model_bytes),
            p.planned_ctx
        );
    }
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

#[inline(never)]
fn cmd_plan(a: &Args) -> Result<(), String> {
    let model = a.model()?;
    let gpu_probe = probe_cli_gpu(a)?;
    let plan = build_memory_plan(a, model, gpu_probe.as_ref())?;
    if a.gpu_strict && plan.gpu_layers_pinned == 0 {
        return Err(
            "--gpu-strict: planner could not pin any GPU layer (insufficient VRAM or 0 layers requested)"
                .into(),
        );
    }
    print_memory_plan(&plan, model);
    if let Some(probe) = &gpu_probe {
        println!(
            "  GPU backend:      {:?} ({:.1} MiB reported)",
            probe.kind,
            probe.memory.total_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(())
}

#[inline(never)]
fn cmd_pack(a: &Args) -> Result<(), String> {
    let model = a.model()?;
    let out = match &a.output {
        Some(p) => PathBuf::from(p),
        None => rustllm_core::default_pack_path(Path::new(model)),
    };
    let stats = rustllm_core::write_pack_file(model, &out).map_err(err_string)?;
    println!(
        "packed {} tensors ({:.1} MiB) from {} -> {}\nsidecar size: {:.1} MiB (source {:.1} MiB); subsequent loads auto-mmap it",
        stats.tensors,
        stats.packed_bytes as f64 / (1024.0 * 1024.0),
        model,
        out.display(),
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

#[cfg(test)]
mod tests {
    use super::AdaptiveNgram;

    #[test]
    fn adaptive_gate_disables_after_poor_acceptance_and_recovers_after_cooldown() {
        let mut g = AdaptiveNgram::new(5);
        assert!(g.allowing());
        assert_eq!(g.draft_limit(), 4, "initial cap");
        // Two zero-acceptance verifications drop the EMA from 0.8 to 0.56 and
        // then 0.392, below the 0.4 threshold -> cooldown of plain steps.
        g.on_verify(5, 0);
        assert!(g.allowing());
        g.on_verify(5, 0);
        assert!(!g.allowing(), "poor acceptance must disable proposals");
        for _ in 0..AdaptiveNgram::COOLDOWN_STEPS - 1 {
            g.on_plain_step();
            assert!(!g.allowing());
        }
        g.on_plain_step();
        assert!(g.allowing(), "cooldown must re-enable a probe");
        assert_eq!(g.draft_limit(), 4, "probe starts from the initial EMA");
    }

    #[test]
    fn adaptive_gate_grows_draft_cap_with_measured_acceptance() {
        let mut g = AdaptiveNgram::new(5);
        for _ in 0..3 {
            g.on_verify(5, 5);
            assert!(g.allowing());
        }
        assert_eq!(g.draft_limit(), 5, "high acceptance raises the cap");
        assert_eq!(AdaptiveNgram::new(4).draft_limit(), 3);
        assert_eq!(AdaptiveNgram::new(1).draft_limit(), 1);
    }
}
