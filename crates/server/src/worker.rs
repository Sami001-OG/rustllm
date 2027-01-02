//! Worker/session abstraction and the real rustllm backend.
//!
//! The HTTP server owns a fixed pool of workers (`max_sessions`). Each worker
//! owns its own engine/KV cache/scratch and processes one chat request at a
//! time. The pool resets every worker before and after each request so KV and
//! recurrent state cannot leak between sessions.

use crate::grammar::{GrammarSpec, GrammarState};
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
    /// Optional JSON grammar constraint derived from `response_format`.
    pub grammar: Option<GrammarSpec>,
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

/// Result of one [`SessionWorker::step`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepResult {
    /// The step processed one token and the request continues.
    Pending,
    /// The request finished (or was cancelled/failed to stop).
    Finished(ChatOutcome),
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
    /// The worker does not implement stepped execution (`begin`/`step`).
    Unsupported(String),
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

    /// Begin a stepped request: validate the request, prefill the prompt and
    /// sample the first token. Returns `Ok(None)` when the request is ready
    /// for [`Self::step`] calls, or `Ok(Some(outcome))` when it already
    /// finished during begin (for example, cancelled before prefill). The
    /// default implementation reports [`WorkerError::Unsupported`].
    fn begin(
        &mut self,
        request: &ChatRequest,
        cancel: &AtomicBool,
    ) -> Result<Option<ChatOutcome>, WorkerError> {
        let _ = (request, cancel);
        Err(WorkerError::Unsupported(
            "worker does not implement stepped execution (begin/step)".into(),
        ))
    }

    /// Advance a stepped request by one token, with the same `emit` contract
    /// as [`Self::run_chat`]. The default implementation reports
    /// [`WorkerError::Unsupported`].
    fn step(
        &mut self,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(String) -> bool,
    ) -> Result<StepResult, WorkerError> {
        let _ = (cancel, emit);
        Err(WorkerError::Unsupported(
            "worker does not implement stepped execution (begin/step)".into(),
        ))
    }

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
    /// Active grammar automaton for the current request (`None` without
    /// `response_format` or after a dead-end desynchronized the state).
    grammar: Option<GrammarState>,
    /// Per-token text cache used for grammar candidate testing. `None`
    /// entries are special tokens (masked except EOS).
    grammar_texts: Vec<Option<String>>,
    /// Reusable list of rejected token indices for one masking pass.
    grammar_rejected: Vec<u32>,
    /// Stepping state for the request between `begin` and the final `step`.
    active: Option<ActiveRequest>,
}

/// Per-request state carried between stepped decode calls.
struct ActiveRequest {
    params: SampleParams,
    rng: Rng,
    max_tokens: usize,
    stop: Vec<String>,
    /// Index of the token currently sampled/being processed (0-based).
    step_index: usize,
    /// The token sampled for this step (not processed/emitted yet).
    token: u32,
    prompt_tokens: usize,
    completion_tokens: usize,
    emitted_len: usize,
    full_text: String,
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
            grammar: None,
            grammar_texts: Vec::new(),
            grammar_rejected: Vec::new(),
            active: None,
        })
    }

    pub fn engine(&self) -> &Engine<'a> {
        &self.engine
    }

    /// Build the per-token grammar text cache once per worker. Special tokens
    /// are cached as `None` so they are masked (EOS is handled separately).
    fn ensure_grammar_cache(&mut self) -> Result<(), WorkerError> {
        let vocab = self.logits.len();
        if self.grammar_texts.len() == vocab {
            return Ok(());
        }
        let tok_vocab = self.tokenizer.vocab_size();
        if tok_vocab != vocab {
            return Err(WorkerError::Runtime(format!(
                "grammar decoding requires tokenizer vocab {tok_vocab} to match logits {vocab}"
            )));
        }
        let mut texts = Vec::with_capacity(vocab);
        for id in 0..vocab as u32 {
            if self.tokenizer.is_special(id) {
                texts.push(None);
            } else {
                texts.push(self.tokenizer.token_text(id));
            }
        }
        self.grammar_texts = texts;
        Ok(())
    }

    /// Mask `self.logits` for one grammar-constrained sample. No-op when no
    /// grammar is active. On the all-masked dead-end fallback the logits are
    /// left unmasked and the next fed token desynchronizes the state.
    fn apply_grammar_mask(&mut self) {
        let Some(state) = self.grammar.as_ref() else {
            return;
        };
        let eos = self.tokenizer.eos_token_ids();
        let _ = mask_logits_for_grammar(
            &mut self.logits,
            state,
            &self.grammar_texts,
            eos,
            &mut self.grammar_rejected,
        );
    }

    /// Feed committed, non-special token text into the grammar state. An
    /// unexpected character (only possible after the all-masked fallback)
    /// disables masking for the rest of the request.
    fn feed_grammar_token(&mut self, token: u32) {
        if self.grammar.is_none() {
            return;
        }
        let Some(text) = self.tokenizer.token_text(token) else {
            self.grammar = None;
            return;
        };
        let ok = self
            .grammar
            .as_mut()
            .is_some_and(|state| state.feed_str(&text));
        if !ok {
            self.grammar = None;
        }
    }

    fn grammar_cache_bytes(&self) -> usize {
        self.grammar_texts
            .iter()
            .map(|t| {
                core::mem::size_of::<Option<String>>()
                    + t.as_ref().map_or(0, |s| s.len())
            })
            .sum::<usize>()
            + self.grammar_rejected.capacity() * core::mem::size_of::<u32>()
    }

    /// Flush any withheld tail and build the final outcome for a finishing
    /// step. `flush_tail` is false for cancel/emit-failure/stop-hit paths and
    /// true for EOS/length endings, matching the original `run_chat` loop.
    fn finish_request(
        st: ActiveRequest,
        finish_reason: FinishReason,
        flush_tail: bool,
        emit: &mut dyn FnMut(String) -> bool,
    ) -> StepResult {
        let mut finish_reason = finish_reason;
        if flush_tail
            && finish_reason != FinishReason::Cancelled
            && st.emitted_len < st.full_text.len()
        {
            let tail = st.full_text[st.emitted_len..].to_string();
            if !tail.is_empty() && !emit(tail) {
                finish_reason = FinishReason::Cancelled;
            }
        }
        StepResult::Finished(ChatOutcome {
            finish_reason,
            prompt_tokens: st.prompt_tokens,
            completion_tokens: st.completion_tokens,
        })
    }
}

/// Mask `logits` for one grammar-constrained sampling step.
///
/// `token_texts[i]` is `Some(text)` for a regular token and `None` for a
/// special token. EOS ids (all listed in `eos`) are allowed only when the
/// automaton `state.is_complete()`; every other special token is masked.
/// Regular tokens whose decoded text the automaton rejects are set to
/// `-inf`. When the automaton is complete only whitespace tokens (which the
/// automaton itself accepts in its done state) and EOS remain allowed.
///
/// Returns `true` when masking was applied. Returns `false` on the
/// all-masked dead-end fallback: no token at all is accepted (for example the
/// automaton expects a character that no token text can start), so `logits`
/// are left untouched and the caller samples unconstrained; feeding the
/// chosen token's text then fails and turns the grammar off for the rest of
/// the request.
pub(crate) fn mask_logits_for_grammar(
    logits: &mut [f32],
    state: &GrammarState,
    token_texts: &[Option<String>],
    eos: &[u32],
    rejected: &mut Vec<u32>,
) -> bool {
    rejected.clear();
    let complete = state.is_complete();
    let mut allowed = 0usize;
    for i in 0..logits.len() {
        let id = i as u32;
        let ok = if eos.contains(&id) {
            complete
        } else {
            match token_texts.get(i).and_then(|t| t.as_deref()) {
                Some(text) => state.can_accept(text),
                None => false,
            }
        };
        if ok {
            allowed += 1;
        } else {
            rejected.push(id);
        }
    }
    if allowed == 0 {
        return false;
    }
    for &id in rejected.iter() {
        logits[id as usize] = f32::NEG_INFINITY;
    }
    true
}

impl SessionWorker for RealSessionWorker<'_> {
    fn run_chat(
        &mut self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(String) -> bool,
    ) -> Result<ChatOutcome, WorkerError> {
        if let Some(outcome) = self.begin(request, cancel)? {
            return Ok(outcome);
        }
        loop {
            match self.step(cancel, emit)? {
                StepResult::Pending => {}
                StepResult::Finished(outcome) => return Ok(outcome),
            }
        }
    }

    fn begin(
        &mut self,
        request: &ChatRequest,
        cancel: &AtomicBool,
    ) -> Result<Option<ChatOutcome>, WorkerError> {
        if self.active.is_some() {
            return Err(WorkerError::Runtime(
                "worker already has an active request".into(),
            ));
        }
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
            return Ok(Some(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens,
                completion_tokens: 0,
            }));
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
        self.grammar = match &request.grammar {
            Some(spec) => {
                self.ensure_grammar_cache()?;
                Some(spec.state())
            }
            None => None,
        };
        self.engine
            .prefill(&prompt_ids, &mut self.logits)
            .map_err(|e| WorkerError::Runtime(format!("prefill: {e}")))?;
        let mut rng = Rng::new(request.seed);
        self.apply_grammar_mask();
        let token = sample_token_with_history(
            &self.logits,
            &self.history,
            &params,
            &mut self.sampling,
            &mut rng,
        );
        self.active = Some(ActiveRequest {
            params,
            rng,
            max_tokens: request.max_tokens,
            stop: request.stop.clone(),
            step_index: 0,
            token,
            prompt_tokens,
            completion_tokens: 0,
            emitted_len: 0,
            full_text: String::new(),
        });
        Ok(None)
    }

    fn step(
        &mut self,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(String) -> bool,
    ) -> Result<StepResult, WorkerError> {
        let Some(mut st) = self.active.take() else {
            return Err(WorkerError::Runtime(
                "step called without an active begin()".into(),
            ));
        };
        if cancel.load(Ordering::Relaxed) {
            return Ok(Self::finish_request(st, FinishReason::Cancelled, false, emit));
        }
        if self.tokenizer.is_eos(st.token) {
            return Ok(Self::finish_request(st, FinishReason::Stop, true, emit));
        }
        st.completion_tokens += 1;
        if !self.tokenizer.is_special(st.token) {
            self.generated_ids.push(st.token);
            self.feed_grammar_token(st.token);
            let (full, _) = self.tokenizer.decode_valid_prefix(&self.generated_ids);
            st.full_text = full;
            let (delta, hit) = process_text_update(&st.full_text, &mut st.emitted_len, &st.stop);
            if !delta.is_empty() && !emit(delta) {
                return Ok(Self::finish_request(st, FinishReason::Cancelled, false, emit));
            }
            if hit {
                return Ok(Self::finish_request(st, FinishReason::Stop, false, emit));
            }
        }
        if st.step_index + 1 >= st.max_tokens {
            return Ok(Self::finish_request(st, FinishReason::Length, true, emit));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(Self::finish_request(st, FinishReason::Cancelled, false, emit));
        }
        if self.engine.pos() >= self.engine.max_seq() {
            return Ok(Self::finish_request(st, FinishReason::Length, true, emit));
        }
        self.history.push(st.token);
        self.engine
            .decode(st.token, &mut self.logits)
            .map_err(|e| WorkerError::Runtime(format!("decode: {e}")))?;
        self.apply_grammar_mask();
        st.token = sample_token_with_history(
            &self.logits,
            &self.history,
            &st.params,
            &mut self.sampling,
            &mut st.rng,
        );
        st.step_index += 1;
        self.active = Some(st);
        Ok(StepResult::Pending)
    }

    fn reset(&mut self) {
        self.engine.reset();
        self.history.clear();
        self.generated_ids.clear();
        self.grammar = None;
        self.active = None;
    }

    fn memory_bytes(&self) -> usize {
        self.engine.kv_cache_bytes()
            + self.engine.scratch_bytes()
            + self.logits.capacity() * core::mem::size_of::<f32>()
            + self.sampling.bytes()
            + self.history.capacity() * core::mem::size_of::<u32>()
            + self.generated_ids.capacity() * core::mem::size_of::<u32>()
            + self.grammar_cache_bytes()
    }
}


#[cfg(test)]
mod tests {
    use super::{mask_logits_for_grammar, process_text_update};
    use crate::grammar::{schema_from_value, GrammarSpec};
    use serde_json::json;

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

    fn text_vec(items: &[Option<&str>]) -> Vec<Option<String>> {
        items
            .iter()
            .map(|t| t.map(|s| s.to_string()))
            .collect()
    }

    #[test]
    fn grammar_mask_rejects_invalid_and_gates_eos_on_completion() {
        let schema = json!({
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["cat"]}},
            "required": ["kind"],
            "additionalProperties": false
        });
        let spec = GrammarSpec::new(schema_from_value(&schema).unwrap());
        // tokens: 0 "{", 1 "\"kind\"", 2 ":", 3 "\"cat\"", 4 "}", 5 "x", 6 " ", 7 special, 8 EOS
        let texts = text_vec(&[
            Some("{"),
            Some("\"kind\""),
            Some(":"),
            Some("\"cat\""),
            Some("}"),
            Some("x"),
            Some(" "),
            None,
            None,
        ]);
        let eos = [8u32];
        let mut rejected = Vec::new();
        let mut state = spec.state();
        let mut logits = vec![1.0f32; texts.len()];
        assert!(mask_logits_for_grammar(
            &mut logits,
            &state,
            &texts,
            &eos,
            &mut rejected
        ));
        let allowed: Vec<usize> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, _)| i)
            .collect();
        // "{" and whitespace are valid starts; required key text and others are
        // not yet valid here; EOS is masked because the grammar is incomplete.
        assert!(allowed.contains(&0));
        assert!(allowed.contains(&6));
        assert!(!allowed.contains(&8), "EOS must be masked before completion");
        assert!(!allowed.contains(&7), "special tokens are masked");
        assert!(!allowed.contains(&5), "invalid token must be masked");
        // Feed the whole document, then only whitespace and EOS are allowed.
        assert!(state.feed_str("{\"kind\":\"cat\"}"));
        assert!(state.is_complete());
        let mut logits = vec![1.0f32; texts.len()];
        assert!(mask_logits_for_grammar(
            &mut logits,
            &state,
            &texts,
            &eos,
            &mut rejected
        ));
        let allowed: Vec<usize> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(allowed, vec![6, 8], "complete grammar allows only whitespace and EOS");
    }

    #[test]
    fn grammar_mask_dead_end_fallback_leaves_logits_untouched() {
        // Const 42 starts with '4'; with only token "z" and a special token
        // (EOS, not complete) nothing is accepted.
        let spec = GrammarSpec::new(schema_from_value(&json!({"const": 42})).unwrap());
        let state = spec.state();
        let texts = text_vec(&[Some("z"), None]);
        let eos = [1u32];
        let mut rejected = Vec::new();
        let mut logits = vec![1.0f32, 2.0];
        let masked = mask_logits_for_grammar(&mut logits, &state, &texts, &eos, &mut rejected);
        assert!(!masked, "all-masked dead end must report fallback");
        assert_eq!(logits, vec![1.0, 2.0], "fallback must leave logits untouched");
        assert_eq!(rejected.len(), 2);
        // With a token that can start the literal, masking applies: only "4"
        // is accepted, the other literal digits, garbage and EOS are masked.
        let texts = text_vec(&[Some("4"), Some("2"), Some("x"), None]);
        let eos = [3u32];
        let mut logits = vec![1.0f32; 4];
        let masked = mask_logits_for_grammar(&mut logits, &state, &texts, &eos, &mut rejected);
        assert!(masked);
        assert_eq!(
            logits
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .map(|(i, _)| i)
                .collect::<Vec<_>>(),
            vec![0]
        );
        // After feeding "4" only the continuation "2" is accepted.
        let mut state = spec.state();
        assert!(state.feed_str("4"));
        let mut logits = vec![1.0f32; 4];
        assert!(mask_logits_for_grammar(&mut logits, &state, &texts, &eos, &mut rejected));
        assert!(logits[0].is_infinite());
        assert!(logits[1].is_finite());
        assert!(logits[2].is_infinite());
        assert!(logits[3].is_infinite());
    }
}
