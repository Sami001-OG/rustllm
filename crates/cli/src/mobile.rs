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
//! Optional UniFFI mobile bindings (`--features uniffi`).
//!
//! Exposes an owned `MobileLlm` session object (model + tokenizer + engine)
//! suitable for Swift (iOS) and Kotlin (Android) bindings. The session is
//! self-referential internally (engine borrows the boxed model); `Drop` drops
//! the engine before freeing the model, and access is serialized by a mutex.
#![cfg(feature = "uniffi")]

use rustllm_core::{
    sample_token_with_history, AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model, Rng,
    SampleParams, SamplingScratch,
};
use rustllm_kernels::KernelBackend;
use rustllm_tokenizer::Tokenizer;
use std::fmt;
use std::sync::{Arc, Mutex};

uniffi::setup_scaffolding!();

#[derive(Debug, uniffi::Error)]
pub enum MobileError {
    Model { message: String },
    Runtime { message: String },
}

impl fmt::Display for MobileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model { message } => write!(f, "model error: {message}"),
            Self::Runtime { message } => write!(f, "runtime error: {message}"),
        }
    }
}
impl std::error::Error for MobileError {}

struct Session {
    /// Declared before `model_ptr`: `Drop` explicitly drops the engine first.
    engine: Option<Engine<'static>>,
    model_ptr: *mut Model,
    tokenizer: Tokenizer,
    vocab: usize,
    logits: Vec<f32>,
    sampling: SamplingScratch,
    rng: Rng,
}

// SAFETY: the raw model pointer is uniquely owned by this session, kept alive
// for the lifetime of the engine, and access is serialized by the outer Mutex.
unsafe impl Send for Session {}

impl Drop for Session {
    fn drop(&mut self) {
        // Drop the engine (and its thread pool) while the model mapping is alive.
        let _ = self.engine.take();
        if !self.model_ptr.is_null() {
            // SAFETY: pointer came from Box::into_raw in `MobileLlm::new`.
            unsafe { drop(Box::from_raw(self.model_ptr)) };
            self.model_ptr = std::ptr::null_mut();
        }
    }
}

fn format_chat(tok: &Tokenizer, model_name: &str, prompt: &str) -> String {
    let specials: Vec<&str> = tok.special_tokens().map(|(s, _)| s).collect();
    if specials.iter().any(|&s| s == "<|im_start|>") {
        let lower = model_name.to_ascii_lowercase();
        let sys = if lower.contains("qwen") {
            Some("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
        } else if lower.contains("smol") {
            Some("You are a helpful AI assistant named SmolLM, trained by Hugging Face")
        } else {
            None
        };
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
        let bos = if tok.add_bos() { "" } else { "<|begin_of_text|>" };
        format!(
            "{bos}<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    } else {
        prompt.to_string()
    }
}

/// Sampling options for [`MobileLlm::generate_with_options`] and
/// [`MobileLlm::generate_streaming_with_options`].
#[derive(Clone, Debug, uniffi::Record)]
pub struct SamplingOptions {
    /// 0 selects greedy decoding.
    pub temperature: f32,
    /// 0 disables top-k filtering.
    pub top_k: u32,
    /// Nucleus threshold; 1.0 disables top-p filtering.
    pub top_p: f32,
    /// Min-p threshold relative to the top probability; 0 disables.
    pub min_p: f32,
    /// Repetition penalty (>1.0 discourages tokens in the history window; 1.0 disables).
    pub repeat_penalty: f32,
    /// Recent-history window used by the repetition/presence/frequency penalties.
    pub repeat_last_n: u32,
    /// Additive penalty applied once per distinct token in the window.
    pub presence_penalty: f32,
    /// Additive penalty applied per occurrence in the window.
    pub frequency_penalty: f32,
    pub seed: u64,
    /// Whether to parse special-token strings embedded in the prompt.
    pub parse_special: bool,
}

/// Default sampling options matching the CLI defaults (greedy decoding,
/// top-k 40, top-p 0.95, penalties disabled).
#[uniffi::export]
pub fn default_sampling_options() -> SamplingOptions {
    SamplingOptions {
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 42,
        parse_special: true,
    }
}

/// Owned, thread-safe LLM session exposed to Swift/Kotlin through UniFFI.
#[derive(uniffi::Object)]
pub struct MobileLlm {
    session: Mutex<Session>,
}

#[uniffi::export]
impl MobileLlm {
    /// Load a GGUF model and build the inference engine.
    #[uniffi::constructor]
    pub fn new(model_path: String, max_seq: u32, threads: u32) -> Result<Arc<Self>, MobileError> {
        if max_seq == 0 {
            return Err(MobileError::Model { message: "max_seq must be > 0".into() });
        }
        let model_box = Box::new(
            Model::load(&model_path, AlignmentPolicy::Gguf)
                .map_err(|e| MobileError::Model { message: e.to_string() })?,
        );
        let model_ptr = Box::into_raw(model_box);
        // SAFETY: boxed model lives until Session::drop; engine is dropped first.
        let model_ref: &'static Model = unsafe { &*model_ptr };
        let tokenizer = match Tokenizer::from_gguf(model_ref.gguf()) {
            Ok(t) => t,
            Err(e) => {
                unsafe { drop(Box::from_raw(model_ptr)) };
                return Err(MobileError::Model { message: e.to_string() });
            }
        };
        let cfg = EngineConfig {
            max_seq: max_seq as usize,
            kv_dtype: KvCacheDtype::F16,
            backend: KernelBackend::Auto,
            threads: if threads == 0 { rustllm_core::default_threads() } else { threads as usize },
            prefill_batch: (max_seq as usize).clamp(1, 32),
            rope_layout_override: None,
            moe_cache_bytes: 0,
        };
        let engine = match Engine::new(model_ref, cfg) {
            Ok(e) => e,
            Err(e) => {
                unsafe { drop(Box::from_raw(model_ptr)) };
                return Err(MobileError::Runtime { message: e.to_string() });
            }
        };
        let vocab = tokenizer.vocab_size();
        Ok(Arc::new(Self {
            session: Mutex::new(Session {
                engine: Some(engine),
                model_ptr,
                tokenizer,
                vocab,
                logits: vec![0.0; vocab],
                sampling: match SamplingScratch::try_new(vocab) {
                    Ok(s) => s,
                    Err(e) => {
                        unsafe { drop(Box::from_raw(model_ptr)) };
                        return Err(MobileError::Runtime { message: e.to_string() });
                    }
                },
                rng: Rng::new(42),
            }),
        }))
    }

    pub fn vocab_size(&self) -> u32 {
        self.session.lock().unwrap().vocab as u32
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        self.session.lock().unwrap().tokenizer.eos_token_ids().to_vec()
    }

    pub fn tokenize(&self, text: String, parse_special: bool) -> Vec<u32> {
        self.session.lock().unwrap().tokenizer.encode_ex(&text, parse_special)
    }

    pub fn decode(&self, ids: Vec<u32>, skip_special: bool) -> String {
        let guard = self.session.lock().unwrap();
        let bytes = guard.tokenizer.decode_bytes(&ids, skip_special);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Format a user prompt using the model's chat template (ChatML / Llama-3).
    pub fn apply_chat_template(&self, prompt: String) -> String {
        let guard = self.session.lock().unwrap();
        let model_name = guard
            .engine
            .as_ref()
            .and_then(|e| e.model().gguf().get_str_opt("general.name"))
            .unwrap_or("")
            .to_string();
        format_chat(&guard.tokenizer, &model_name, &prompt)
    }

    /// Generate up to `max_tokens` tokens and return the decoded completion.
    ///
    /// `temperature <= 0` selects greedy decoding. `stop_sequences` are UTF-8
    /// strings that terminate generation (in addition to the model's EOS ids).
    /// For min-p and repetition/presence/frequency penalties use
    /// [`MobileLlm::generate_with_options`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        prompt: String,
        max_tokens: u32,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        stop_sequences: Vec<String>,
        parse_special: bool,
        seed: u64,
    ) -> Result<String, MobileError> {
        let mut guard = self.session.lock().unwrap();
        let options = SamplingOptions {
            temperature,
            top_k,
            top_p,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed,
            parse_special,
        };
        run_generate(&mut guard, prompt, max_tokens, stop_sequences, options, None)
    }

    /// Generate with full sampling options (min-p and history penalties).
    pub fn generate_with_options(
        &self,
        prompt: String,
        max_tokens: u32,
        stop_sequences: Vec<String>,
        options: SamplingOptions,
    ) -> Result<String, MobileError> {
        let mut guard = self.session.lock().unwrap();
        run_generate(&mut guard, prompt, max_tokens, stop_sequences, options, None)
    }

    /// Streaming variant of [`MobileLlm::generate`]: complete UTF-8 chunks are
    /// delivered to `callback.on_token` as they are produced, with the same
    /// stop-sequence / UTF-8 holdback logic as the CLI streamer. Returns the
    /// full completion text (before any stop sequence) as well.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming(
        &self,
        prompt: String,
        max_tokens: u32,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        stop_sequences: Vec<String>,
        parse_special: bool,
        seed: u64,
        callback: Arc<dyn TokenCallback>,
    ) -> Result<String, MobileError> {
        let mut guard = self.session.lock().unwrap();
        let options = SamplingOptions {
            temperature,
            top_k,
            top_p,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed,
            parse_special,
        };
        let mut emit = |chunk: &str| callback.on_token(chunk.to_string());
        run_generate(&mut guard, prompt, max_tokens, stop_sequences, options, Some(&mut emit))
    }

    /// Streaming variant with full sampling options.
    pub fn generate_streaming_with_options(
        &self,
        prompt: String,
        max_tokens: u32,
        stop_sequences: Vec<String>,
        options: SamplingOptions,
        callback: Arc<dyn TokenCallback>,
    ) -> Result<String, MobileError> {
        let mut guard = self.session.lock().unwrap();
        let mut emit = |chunk: &str| callback.on_token(chunk.to_string());
        run_generate(&mut guard, prompt, max_tokens, stop_sequences, options, Some(&mut emit))
    }
}

/// Callback implemented by Swift/Kotlin for token streaming.
#[uniffi::export(foreign)]
pub trait TokenCallback: Send + Sync {
    fn on_token(&self, text: String);
}

fn run_generate(
    session: &mut Session,
    prompt: String,
    max_tokens: u32,
    stop_sequences: Vec<String>,
    options: SamplingOptions,
    mut on_token: Option<&mut dyn FnMut(&str)>,
) -> Result<String, MobileError> {
    let Session {
        engine,
        tokenizer,
        logits,
        sampling,
        rng,
        ..
    } = session;
    let engine = engine
        .as_mut()
        .ok_or_else(|| MobileError::Runtime { message: "engine missing".into() })?;
    let ids = tokenizer.encode_ex(&prompt, options.parse_special);
    if ids.is_empty() {
        return Err(MobileError::Runtime { message: "prompt produced zero tokens".into() });
    }
    engine.reset();
    engine
        .prefill(&ids, logits)
        .map_err(|e| MobileError::Runtime { message: e.to_string() })?;
    *rng = Rng::new(options.seed);
    let params = SampleParams {
        temperature: options.temperature,
        top_k: options.top_k as usize,
        top_p: options.top_p,
        min_p: options.min_p,
        repeat_penalty: options.repeat_penalty,
        repeat_last_n: options.repeat_last_n as usize,
        presence_penalty: options.presence_penalty,
        frequency_penalty: options.frequency_penalty,
        seed: options.seed,
    };
    let mut history: Vec<u32> = ids.clone();
    let eos = tokenizer.eos_token_ids().to_vec();
    let stops: Vec<Vec<u8>> = stop_sequences
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let hold = stops.iter().map(|s| s.len()).max().unwrap_or(0).saturating_sub(1);

    let mut pending: Vec<u8> = Vec::new();
    let mut emitted: Vec<u8> = Vec::new();
    let mut stopped = false;
    let mut token = sample_token_with_history(logits, &history, &params, sampling, rng);
    for step in 0..max_tokens {
        if eos.contains(&token) {
            break;
        }
        if !tokenizer.is_special(token) {
            if let Some(bytes) = tokenizer.token_bytes(token) {
                pending.extend_from_slice(bytes);
            }
        }
        // Earliest stop sequence in the pending buffer (may span tokens because
        // we retain hold = max_stop_len - 1 trailing bytes).
        let mut hit: Option<usize> = None;
        for s in &stops {
            if s.len() <= pending.len() {
                if let Some(pos) = pending.windows(s.len()).position(|w| w == s.as_slice()) {
                    hit = Some(hit.map_or(pos, |h: usize| h.min(pos)));
                }
            }
        }
        if let Some(pos) = hit {
            let chunk = String::from_utf8_lossy(&pending[..pos]).into_owned();
            emitted.extend_from_slice(&pending[..pos]);
            if let Some(cb) = on_token.as_deref_mut() {
                if !chunk.is_empty() {
                    cb(&chunk);
                }
            }
            pending.clear();
            stopped = true;
            break;
        }
        if pending.len() > hold {
            let safe = pending.len() - hold;
            let cut = match std::str::from_utf8(&pending[..safe]) {
                Ok(_) => safe,
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => safe,
            };
            if cut > 0 {
                let chunk = String::from_utf8_lossy(&pending[..cut]).into_owned();
                emitted.extend_from_slice(&pending[..cut]);
                pending.drain(..cut);
                if let Some(cb) = on_token.as_deref_mut() {
                    if !chunk.is_empty() {
                        cb(&chunk);
                    }
                }
            }
        }
        if step + 1 == max_tokens || engine.pos() >= engine.max_seq() {
            break;
        }
        history.push(token);
        engine
            .decode(token, logits)
            .map_err(|e| MobileError::Runtime { message: e.to_string() })?;
        token = sample_token_with_history(logits, &history, &params, sampling, rng);
    }
    if !stopped && !pending.is_empty() {
        let chunk = String::from_utf8_lossy(&pending).into_owned();
        emitted.extend_from_slice(&pending);
        pending.clear();
        if let Some(cb) = on_token.as_deref_mut() {
            if !chunk.is_empty() {
                cb(&chunk);
            }
        }
    }
    Ok(String::from_utf8_lossy(&emitted).into_owned())
}
