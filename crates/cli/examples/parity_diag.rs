//! Diagnostic-only incremental Engine replay for auto/scalar parity mismatches.
//!
//! Mirrors the non-speculative `rustllm run --prompt-file ... --temp 0 -n 8`
//! path with the CLI's default engine/sampling settings: original prompt
//! tokenization, one prefill, then up to N greedy decode steps using
//! `sample_token_with_history`.  It reports the exact generated token IDs and
//! per-step top-5/margin, and optionally writes the raw logits needed for
//! divergence comparison into a caller-chosen temporary directory.  It does
//! not change the production `rustllm` binary or its gates.

use rustllm_core::{
    sample_token_with_history, AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model,
    RepackMode, Rng, SampleParams, SamplingScratch, DEFAULT_MOE_CACHE_BYTES,
};
use rustllm_kernels::KernelBackend;
use rustllm_tokenizer::Tokenizer;
use std::fs;
use std::path::PathBuf;

struct Args {
    model: PathBuf,
    prompt_file: PathBuf,
    backend: KernelBackend,
    threads: usize,
    ctx_size: usize,
    steps: usize,
    logits_dir: Option<PathBuf>,
    output: Option<PathBuf>,
}

fn usage() -> &'static str {
    "usage: parity_diag --model GGUF --prompt-file FILE [--backend auto|scalar|...] \
     [--threads N] [--ctx-size N] [--steps N] [--logits-dir DIR] [--output FILE]"
}

fn parse_backend(value: &str) -> Result<KernelBackend, String> {
    match value.to_ascii_lowercase().replace('_', "-").as_str() {
        "auto" => Ok(KernelBackend::Auto),
        "scalar" => Ok(KernelBackend::Scalar),
        "neon" => Ok(KernelBackend::Neon),
        "neon-base" | "neonbase" => Ok(KernelBackend::NeonBase),
        "f32" | "f32-dequant" => Ok(KernelBackend::F32Dequant),
        other => Err(format!("unknown backend `{other}`")),
    }
}

fn parse_positive(value: &str, flag: &str) -> Result<usize, String> {
    let parsed: usize = value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: `{value}`"))?;
    if parsed == 0 {
        return Err(format!("{flag} must be > 0"));
    }
    Ok(parsed)
}

fn parse_args() -> Result<Option<Args>, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut model: Option<PathBuf> = None;
    let mut prompt_file: Option<PathBuf> = None;
    let mut backend = KernelBackend::Auto;
    let mut threads = rustllm_core::default_threads();
    let mut ctx_size = 2048usize;
    let mut steps = 8usize;
    let mut logits_dir: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < raw.len() {
        let cur = raw[i].as_str();
        let mut next = |flag: &str| -> Result<String, String> {
            i += 1;
            raw.get(i)
                .cloned()
                .ok_or_else(|| format!("option {flag} requires a value"))
        };
        match cur {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(None);
            }
            "--model" | "-m" => model = Some(PathBuf::from(next(cur)?)),
            "--prompt-file" => prompt_file = Some(PathBuf::from(next(cur)?)),
            "--backend" => backend = parse_backend(&next(cur)?)?,
            "--threads" => threads = parse_positive(&next(cur)?, cur)?,
            "--ctx-size" => ctx_size = parse_positive(&next(cur)?, cur)?,
            "--steps" => steps = parse_positive(&next(cur)?, cur)?,
            "--logits-dir" => logits_dir = Some(PathBuf::from(next(cur)?)),
            "--output" | "-o" => output = Some(PathBuf::from(next(cur)?)),
            other => return Err(format!("unknown option `{other}`\n{}", usage())),
        }
        i += 1;
    }
    let model = model.ok_or_else(|| "--model is required".to_string())?;
    let prompt_file = prompt_file.ok_or_else(|| "--prompt-file is required".to_string())?;
    Ok(Some(Args {
        model,
        prompt_file,
        backend,
        threads,
        ctx_size,
        steps,
        logits_dir,
        output,
    }))
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for ch in text.chars() {
        match ch {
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

fn json_f32(value: f32) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_string()
    }
}

fn json_id_array(ids: &[u32]) -> String {
    let body = ids
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("[{body}]")
}

fn top5_and_margin(logits: &[f32]) -> Result<(Vec<(usize, f32)>, f32), String> {
    if logits.len() < 2 {
        return Err("logits vector is too short for top-5/margin".into());
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err("logits contain non-finite values".into());
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .total_cmp(&logits[a])
            .then_with(|| a.cmp(&b))
    });
    order.truncate(5);
    let top5: Vec<(usize, f32)> = order.into_iter().map(|id| (id, logits[id])).collect();
    let margin = logits[top5[0].0] - logits[top5[1].0];
    Ok((top5, margin))
}

fn write_logits(path: &PathBuf, logits: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for value in logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn run(args: Args) -> Result<String, String> {
    let prompt = fs::read_to_string(&args.prompt_file)
        .map_err(|e| format!("failed to read prompt file {}: {e}", args.prompt_file.display()))?;
    let model = Model::load_with_repack(&args.model, AlignmentPolicy::Gguf, RepackMode::Auto)
        .map_err(|e| format!("failed to load model {}: {e}", args.model.display()))?;
    let tok = Tokenizer::from_gguf(model.gguf()).map_err(|e| format!("tokenizer: {e}"))?;
    let prompt_ids = tok.encode_ex(&prompt, true);
    if prompt_ids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    if prompt_ids.len() + args.steps > args.ctx_size {
        return Err(format!(
            "prompt ({} tokens) + steps ({}) exceeds ctx {}",
            prompt_ids.len(),
            args.steps,
            args.ctx_size
        ));
    }
    if let Some(dir) = &args.logits_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create logits dir {}: {e}", dir.display()))?;
    }

    // Same engine and sampling defaults as `rustllm run` for the default CPU build.
    let cfg = EngineConfig {
        max_seq: args.ctx_size,
        kv_dtype: KvCacheDtype::F16,
        backend: args.backend,
        threads: args.threads,
        prefill_batch: 32,
        rope_layout_override: None,
        moe_cache_bytes: DEFAULT_MOE_CACHE_BYTES,
    };
    let mut engine = Engine::new(&model, cfg).map_err(|e| format!("engine: {e}"))?;
    let vocab = tok.vocab_size();
    let mut logits = vec![0.0f32; vocab];
    let mut sample_scratch =
        SamplingScratch::try_new(vocab).map_err(|e| format!("sampling scratch: {e}"))?;
    let params = SampleParams::default();
    let mut rng = Rng::new(params.seed);
    let stop_tokens: Vec<u32> = tok.eos_token_ids().to_vec();
    let mut history: Vec<u32> = prompt_ids.clone();

    engine
        .prefill(&prompt_ids, &mut logits)
        .map_err(|e| format!("prefill: {e}"))?;
    let mut token = sample_token_with_history(
        &logits,
        &history,
        &params,
        &mut sample_scratch,
        &mut rng,
    );

    let mut generated_ids: Vec<u32> = Vec::new();
    let mut step_entries: Vec<String> = Vec::new();
    for step in 0..args.steps {
        if stop_tokens.contains(&token) {
            break;
        }
        let (top5, margin) = top5_and_margin(&logits)?;
        if let Some(dir) = &args.logits_dir {
            write_logits(&dir.join(format!("step-{step:03}.bin")), &logits)?;
        }
        generated_ids.push(token);
        let top5_json = top5
            .iter()
            .map(|(id, value)| format!("[{id},{}]", json_f32(*value)))
            .collect::<Vec<_>>()
            .join(",");
        step_entries.push(format!(
            "{{\"step\":{step},\"token\":{token},\"top5\":[{top5_json}],\"margin\":{}}}",
            json_f32(margin)
        ));
        if step + 1 == args.steps || engine.pos() >= engine.max_seq() {
            break;
        }
        history.push(token);
        engine
            .decode(token, &mut logits)
            .map_err(|e| format!("decode step {step}: {e}"))?;
        token = sample_token_with_history(
            &logits,
            &history,
            &params,
            &mut sample_scratch,
            &mut rng,
        );
    }

    let text_bytes = tok.decode_bytes(&generated_ids, true);
    let generated_text = String::from_utf8_lossy(&text_bytes);
    let backend_name = format!("{:?}", args.backend).to_ascii_lowercase();
    let json = format!(
        concat!(
            "{{\"schema\":1,",
            "\"diagnostic_only\":true,",
            "\"backend\":\"{}\",",
            "\"threads\":{},",
            "\"ctx_size\":{},",
            "\"steps_requested\":{},",
            "\"prompt_tokens\":{},",
            "\"prompt_ids\":{},",
            "\"generated_ids\":{},",
            "\"generated_text\":\"{}\",",
            "\"steps\":[{}],",
            "\"logits_dir\":{},",
            "\"logits_written\":{}}}"
        ),
        json_escape(&backend_name),
        args.threads,
        args.ctx_size,
        args.steps,
        prompt_ids.len(),
        json_id_array(&prompt_ids),
        json_id_array(&generated_ids),
        json_escape(&generated_text),
        step_entries.join(","),
        args.logits_dir
            .as_ref()
            .map(|p| format!("\"{}\"", json_escape(&p.display().to_string())))
            .unwrap_or_else(|| "null".to_string()),
        if args.logits_dir.is_some() { "true" } else { "false" },
    );
    Ok(json)
}

fn main() {
    let result = match parse_args() {
        Ok(Some(args)) => {
            let output_path = args.output.clone();
            match run(args) {
                Ok(json) => {
                    if let Some(path) = output_path {
                        if let Err(e) = fs::write(&path, format!("{json}\n")) {
                            eprintln!("parity_diag: failed to write {}: {e}", path.display());
                            std::process::exit(2);
                        }
                    } else {
                        println!("{json}");
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            }
        }
        Ok(None) => Ok(()),
        Err(e) => Err(e),
    };
    if let Err(e) = result {
        eprintln!("parity_diag: error: {e}");
        std::process::exit(2);
    }
}
