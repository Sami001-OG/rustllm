//! Worker/session abstraction and the real rustllm backend.
//!
//! The HTTP server owns a fixed pool of workers (`max_sessions`). Each worker
//! owns its own engine/KV cache/scratch and processes one chat request at a
//! time. The pool resets every worker before and after each request so KV and
//! recurrent state cannot leak between sessions.

use rustllm_core::{sample_token_with_history, Engine, Rng, SampleParams, SamplingScratch};
use rustllm_tokenizer::Tokenizer;
use std::sync::atomic::{AtomicBool, Ordering};

/// One chat message in the request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Validated chat completion request passed to a worker.
#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub request_id: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
    pub stream: bool,
    /// Optional UTF-8 stop strings (already validated/capped by the server).
    pub stop: Vec<String>,
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Token usage and stop reason reported after a worker finishes a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatOutcome {
    pub finish_reason: FinishReason,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// Worker-side failures mapped to HTTP errors by the server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerError {
    /// Prompt + `max_tokens` exceeds the session context limit.
    ContextLength(String),
    /// Malformed or unsupported request for this worker.
    InvalidRequest(String),
    /// Model/runtime error.
    Runtime(String),
}

/// One inference session. Implementations must not share mutable engine/KV
/// state with another worker; the pool guarantees one request at a time.
pub trait SessionWorker: Send {
    /// Run one request. `emit` receives visible text deltas and returns false
    /// if the HTTP handler could not deliver the event (client disconnected);
    /// the worker should stop and report [`FinishReason::Cancelled`].
    fn run_chat(
        &mut self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(String) -> bool,
    ) -> Result<ChatOutcome, WorkerError>;

    /// Reset all sequence/KV/conversation state in place. Called before and
    /// after every request by the pool, including cancelled/failed requests.
    fn reset(&mut self);

    /// Fixed heap bytes held by this idle session (used for /v1/status memory
    /// accounting; defaults to 0 for test/mock workers).
    fn memory_bytes(&self) -> usize {
        0
    }
}

fn format_chat_prompt(
    tok: &Tokenizer,
    model_name: &str,
    messages: &[ChatMessage],
) -> Result<String, String> {
    if tok.special_tokens().any(|(s, _)| s == "<|im_start|>") {
        let lower = model_name.to_ascii_lowercase();
        let default_system = if lower.contains("qwen") {
            Some("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
        } else if lower.contains("smol") {
            Some("You are a helpful AI assistant named SmolLM, trained by Hugging Face")
        } else {
            None
        };
        let mut s = String::new();
        let has_system = messages.first().is_some_and(|m| m.role == "system");
        if let (false, Some(sys)) = (has_system, default_system) {
            s.push_str("<|im_start|>system\n");
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
        for m in messages {
            s.push_str("<|im_start|>");
            s.push_str(&m.role);
            s.push('\n');
            s.push_str(&m.content);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>assistant\n");
        return Ok(s);
    }
    if tok
        .special_tokens()
        .any(|(s, _)| s == "<|start_header_id|>")
    {
        let mut s = String::new();
        if tok.add_bos() {
            s.push_str("<|begin_of_text|>");
        }
        for m in messages {
            s.push_str("<|start_header_id|>");
            s.push_str(&m.role);
            s.push_str("<|end_header_id|>\n\n");
            s.push_str(&m.content);
            s.push_str("<|eot_id|>");
        }
        s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        return Ok(s);
    }
    if messages.len() == 1 && messages[0].role == "user" {
        return Ok(messages[0].content.clone());
    }
    let mut s = String::new();
    for m in messages {
        s.push_str(&m.role);
        s.push_str(": ");
        s.push_str(&m.content);
        s.push('\n');
    }
    s.push_str("assistant:");
    Ok(s)
}

/// Update `emitted_len` after `full` grew, returning `(new_text_to_emit, hit)`.
/// Holds back a trailing suffix that is a proper prefix of any stop string so
/// a stop spanning token boundaries is never partially emitted.
fn process_text_update(
    full: &str,
    emitted_len: &mut usize,
    stops: &[String],
) -> (String, bool) {
    if stops.is_empty() {
        if full.len() > *emitted_len {
            let delta = full[*emitted_len..].to_string();
            *emitted_len = full.len();
            return (delta, false);
        }
        return (String::new(), false);
    }
    let mut hit: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(rel) = full[*emitted_len..].find(stop.as_str()) {
            let pos = *emitted_len + rel;
            if hit.is_none_or(|h| pos < h) {
                hit = Some(pos);
            }
        }
    }
    if let Some(pos) = hit {
        let delta = if pos > *emitted_len {
            full[*emitted_len..pos].to_string()
        } else {
            String::new()
        };
        *emitted_len = pos;
        return (delta, true);
    }
    let mut hold = 0usize;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        let max_hold = stop.len().saturating_sub(1).min(full.len());
        for len in (1..=max_hold).rev() {
            if !full.is_char_boundary(full.len() - len) || !stop.is_char_boundary(len) {
                continue;
            }
            if full.as_bytes()[full.len() - len..] == stop.as_bytes()[..len] {
                hold = hold.max(len);
                break;
            }
        }
    }
    let safe_len = full.len() - hold;
    if safe_len > *emitted_len {
        let delta = full[*emitted_len..safe_len].to_string();
        *emitted_len = safe_len;
        return (delta, false);
    }
    (String::new(), false)
}

/// Real CPU worker owning one preallocated [`Engine`] and reusable sampling
/// buffers. Borrows the shared model and tokenizer; all mutable inference state
/// lives in the engine and buffers owned by this worker.
pub struct RealSessionWorker<'a> {
    engine: Engine<'a>,
    tokenizer: &'a Tokenizer,
    model_name: String,
    max_seq: usize,
    logits: Vec<f32>,
    sampling: SamplingScratch,
    history: Vec<u32>,
    generated_ids: Vec<u32>,
}

impl<'a> RealSessionWorker<'a> {
    pub fn new(
        engine: Engine<'a>,
        tokenizer: &'a Tokenizer,
        model_name: impl Into<String>,
        vocab: usize,
        max_seq: usize,
        max_tokens_limit: usize,
    ) -> Result<Self, String> {
        if max_seq == 0 || vocab == 0 || max_tokens_limit == 0 {
            return Err("worker limits must be positive".into());
        }
        let sampling = SamplingScratch::try_new(vocab).map_err(|e| e.to_string())?;
        let mut history = Vec::new();
        history
            .try_reserve_exact(max_seq.saturating_add(1))
            .map_err(|_| "failed to reserve worker history".to_string())?;
        let mut generated_ids = Vec::new();
        generated_ids
            .try_reserve_exact(max_tokens_limit)
            .map_err(|_| "failed to reserve worker generated ids".to_string())?;
        Ok(Self {
            engine,
            tokenizer,
            model_name: model_name.into(),
            max_seq,
            logits: vec![0.0; vocab],
            sampling,
            history,
            generated_ids,
        })
    }

    pub fn engine(&self) -> &Engine<'a> {
        &self.engine
    }
}

impl SessionWorker for RealSessionWorker<'_> {
    fn run_chat(
        &mut self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(String) -> bool,
    ) -> Result<ChatOutcome, WorkerError> {
        if request.max_tokens == 0 {
            return Err(WorkerError::InvalidRequest(
                "max_tokens must be greater than zero".into(),
            ));
        }
        let prompt = format_chat_prompt(self.tokenizer, &self.model_name, &request.messages)
            .map_err(WorkerError::InvalidRequest)?;
        let prompt_ids = self.tokenizer.encode_ex(&prompt, true);
        let prompt_tokens = prompt_ids.len();
        if prompt_tokens == 0 {
            return Err(WorkerError::InvalidRequest(
                "prompt produced zero tokens".into(),
            ));
        }
        let needed = prompt_tokens
            .checked_add(request.max_tokens)
            .ok_or_else(|| WorkerError::ContextLength("context length overflow".into()))?;
        if needed > self.max_seq {
            return Err(WorkerError::ContextLength(format!(
                "prompt_tokens {prompt_tokens} + max_tokens {} exceeds session context {}",
                request.max_tokens, self.max_seq
            )));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens,
                completion_tokens: 0,
            });
        }
        let params = SampleParams {
            temperature: request.temperature,
            top_k: request.top_k,
            top_p: request.top_p,
            min_p: request.min_p,
            repeat_penalty: request.repeat_penalty,
            repeat_last_n: request.repeat_last_n,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            seed: request.seed,
        };
        self.history.clear();
        self.history.extend_from_slice(&prompt_ids);
        self.generated_ids.clear();
        self.engine
            .prefill(&prompt_ids, &mut self.logits)
            .map_err(|e| WorkerError::Runtime(format!("prefill: {e}")))?;
        let mut rng = Rng::new(request.seed);
        let mut token = sample_token_with_history(
            &self.logits,
            &self.history,
            &params,
            &mut self.sampling,
            &mut rng,
        );
        let eos = self.tokenizer.eos_token_ids();
        let mut completion_tokens = 0usize;
        let mut emitted_len = 0usize;
        let mut full_text = String::new();
        let mut finish_reason = FinishReason::Length;
        let mut flush_tail = true;
        for step in 0..request.max_tokens {
            if cancel.load(Ordering::Relaxed) {
                finish_reason = FinishReason::Cancelled;
                flush_tail = false;
                break;
            }
            if eos.contains(&token) {
                finish_reason = FinishReason::Stop;
                break;
            }
            completion_tokens += 1;
            if !self.tokenizer.is_special(token) {
                self.generated_ids.push(token);
                let (full, _) = self.tokenizer.decode_valid_prefix(&self.generated_ids);
                full_text = full;
                let (delta, hit) = process_text_update(&full_text, &mut emitted_len, &request.stop);
                if !delta.is_empty() && !emit(delta) {
                    finish_reason = FinishReason::Cancelled;
                    flush_tail = false;
                    break;
                }
                if hit {
                    finish_reason = FinishReason::Stop;
                    flush_tail = false;
                    break;
                }
            }
            if step + 1 >= request.max_tokens {
                finish_reason = FinishReason::Length;
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                finish_reason = FinishReason::Cancelled;
                flush_tail = false;
                break;
            }
            if self.engine.pos() >= self.engine.max_seq() {
                finish_reason = FinishReason::Length;
                break;
            }
            self.history.push(token);
            self.engine
                .decode(token, &mut self.logits)
                .map_err(|e| WorkerError::Runtime(format!("decode: {e}")))?;
            token = sample_token_with_history(
                &self.logits,
                &self.history,
                &params,
                &mut self.sampling,
                &mut rng,
            );
        }
        if flush_tail && finish_reason != FinishReason::Cancelled && emitted_len < full_text.len() {
            let tail = full_text[emitted_len..].to_string();
            if !tail.is_empty() && !emit(tail) {
                finish_reason = FinishReason::Cancelled;
            }
        }
        Ok(ChatOutcome {
            finish_reason,
            prompt_tokens,
            completion_tokens,
        })
    }

    fn reset(&mut self) {
        self.engine.reset();
        self.history.clear();
        self.generated_ids.clear();
    }

    fn memory_bytes(&self) -> usize {
        self.engine.kv_cache_bytes()
            + self.engine.scratch_bytes()
            + self.logits.capacity() * core::mem::size_of::<f32>()
            + self.sampling.bytes()
            + self.history.capacity() * core::mem::size_of::<u32>()
            + self.generated_ids.capacity() * core::mem::size_of::<u32>()
    }
}


#[cfg(test)]
mod tests {
    use super::process_text_update;

    #[test]
    fn process_text_update_holds_partial_stop_prefix_and_flushes_tail() {
        let stops = vec!["\nUser:".to_string(), "STOP".to_string()];
        let mut emitted = 0usize;
        let (delta, hit) = process_text_update("Hello\nUs", &mut emitted, &stops);
        assert_eq!(delta, "Hello");
        assert!(!hit);
        assert_eq!(emitted, 5);
        let (delta, hit) = process_text_update("Hello\nUser:", &mut emitted, &stops);
        assert_eq!(delta, "");
        assert!(hit);
        let mut emitted2 = 0usize;
        let (delta, hit) = process_text_update("abcST", &mut emitted2, &stops);
        assert_eq!(delta, "abc");
        assert!(!hit);
        let (delta, hit) = process_text_update("abcSTOPtail", &mut emitted2, &stops);
        assert_eq!(delta, "");
        assert!(hit);
        let mut emitted3 = 0usize;
        let (delta, hit) = process_text_update("abc", &mut emitted3, &stops);
        assert_eq!(delta, "abc");
        assert!(!hit);
    }

    #[test]
    fn process_text_update_no_stops_and_utf8_boundaries() {
        let mut emitted = 0usize;
        let (delta, hit) = process_text_update("hé", &mut emitted, &[]);
        assert_eq!(delta, "hé");
        assert!(!hit);
        let stops = vec!["é!".to_string()];
        let mut emitted = 0usize;
        let (delta, hit) = process_text_update("café", &mut emitted, &stops);
        assert_eq!(delta, "caf");
        assert!(!hit);
        let (delta, hit) = process_text_update("café!", &mut emitted, &stops);
        assert_eq!(delta, "");
        assert!(hit);
    }
}
