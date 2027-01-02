//! Optional localhost OpenAI-compatible API server for rustllm.
//!
//! This crate is intentionally separate from `rustllm-cli`: the default CPU
//! CLI does not depend on the server or on `serde_json` transitively. The
//! server uses only `std` networking plus the existing rustllm core/tokenizer
//! crates.
//!
//! Endpoints:
//! * `GET /health`
//! * `GET /v1/models`
//! * `GET /v1/status` (session/queue counters and configured memory summary)
//! * `POST /v1/chat/completions` (JSON or SSE streaming)
//! * `POST /v1/requests/{request_id}/cancel`
//!
//! The pool owns exactly `max_sessions` workers, each with its own engine/KV
//! cache/scratch and a bounded waiting queue (`max_queue`). A worker is reset
//! before and after every request (including cancelled/failed requests).

mod grammar;
mod http;
mod worker;

pub use grammar::{GrammarSpec, GrammarState, Schema as JsonSchema, schema_from_value};
pub use worker::{
    ChatMessage, ChatOutcome, ChatRequest, FinishReason, RealSessionWorker, SessionWorker,
    StepResult, WorkerError,
};

use crate::http::{
    error_json, read_request, write_error_response, write_json_response, write_sse_data,
    write_sse_done, write_sse_headers, HttpError, HttpRequest,
};
use rustllm_core::{Engine, EngineConfig, Model};
use rustllm_tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

const IO_TIMEOUT: Duration = Duration::from_secs(30);
const ACCEPT_POLL: Duration = Duration::from_millis(5);
const DEFAULT_MAX_BODY_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_TOKENS: usize = 128;

/// Immutable server configuration and advertised model metadata.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_id: String,
    pub max_sessions: usize,
    pub max_queue: usize,
    pub max_seq: usize,
    pub max_tokens_limit: usize,
    pub max_body_bytes: usize,
    pub model_bytes: u64,
    pub created: u64,
    /// Use the single-threaded round-robin step scheduler (`begin`/`step`)
    /// instead of one blocking thread per worker (`run_chat`). Default false.
    pub continuous_batching: bool,
}

impl ServerConfig {
    pub fn new(model_id: impl Into<String>, max_sessions: usize, max_seq: usize) -> Self {
        Self {
            model_id: model_id.into(),
            max_sessions,
            max_queue: 8,
            max_seq,
            max_tokens_limit: DEFAULT_MAX_TOKENS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            model_bytes: 0,
            continuous_batching: false,
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.model_id.is_empty() || self.model_id.len() > 128 {
            return Err("model_id must be 1..=128 bytes".into());
        }
        if self.max_sessions == 0 || self.max_sessions > 64 {
            return Err("max_sessions must be in 1..=64".into());
        }
        if self.max_seq == 0 {
            return Err("max_seq must be positive".into());
        }
        if self.max_tokens_limit == 0 || self.max_tokens_limit > self.max_seq {
            return Err("max_tokens_limit must be in 1..=max_seq".into());
        }
        if self.max_body_bytes == 0 || self.max_body_bytes > 16 * 1024 * 1024 {
            return Err("max_body_bytes must be in 1..=16777216".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
struct MemorySummary {
    model_bytes: u64,
    sessions: usize,
    per_session_bytes: usize,
    total_session_bytes: usize,
}

#[derive(Default)]
struct Counters {
    requests_total: AtomicU64,
    completed: AtomicU64,
    cancelled: AtomicU64,
    errors: AtomicU64,
    rejected_busy: AtomicU64,
    cancel_requests: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    active_requests: AtomicU64,
}

struct Job {
    request: ChatRequest,
    cancel: Arc<AtomicBool>,
    tx: Sender<WorkerEvent>,
}

enum WorkerEvent {
    Delta(String),
    Done(ChatOutcome),
    Error(WorkerError),
}

struct QueueState {
    jobs: VecDeque<Job>,
    idle_workers: usize,
    shutdown: bool,
}

struct ServerState {
    config: ServerConfig,
    memory: MemorySummary,
    queue: Mutex<QueueState>,
    queue_cv: Condvar,
    in_flight: Mutex<HashMap<String, Arc<AtomicBool>>>,
    next_id: AtomicU64,
    counters: Counters,
}

impl ServerState {
    fn new(config: ServerConfig, memory: MemorySummary) -> Self {
        Self {
            config,
            memory,
            queue: Mutex::new(QueueState {
                jobs: VecDeque::new(),
                idle_workers: 0,
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            in_flight: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            counters: Counters::default(),
        }
    }

    fn next_request_id(&self) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("chatcmpl-{}-{n}", self.config.created)
    }

    fn enqueue(
        &self,
        request: ChatRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<Receiver<WorkerEvent>, HttpError> {
        {
            let mut in_flight = self.in_flight.lock().unwrap_or_else(|p| p.into_inner());
            if in_flight.contains_key(&request.request_id) {
                return Err(HttpError::new(
                    409,
                    "duplicate_request_id",
                    format!("request_id `{}` is already in flight", request.request_id),
                ));
            }
            in_flight.insert(request.request_id.clone(), Arc::clone(&cancel));
        }
        let (tx, rx) = mpsc::channel();
        let job = Job {
            request,
            cancel,
            tx,
        };
        let mut queue = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        let capacity = self.config.max_queue.saturating_add(queue.idle_workers);
        if queue.shutdown {
            drop(queue);
            self.in_flight
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&job.request.request_id);
            return Err(HttpError::new(
                503,
                "server_shutting_down",
                "server is shutting down",
            ));
        }
        if queue.jobs.len() >= capacity {
            drop(queue);
            self.counters.rejected_busy.fetch_add(1, Ordering::Relaxed);
            self.in_flight
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&job.request.request_id);
            return Err(HttpError::new(
                429,
                "server_busy",
                format!(
                    "all {} sessions are busy and the queue limit ({}) is reached",
                    self.config.max_sessions, self.config.max_queue
                ),
            ));
        }
        self.counters.requests_total.fetch_add(1, Ordering::Relaxed);
        queue.jobs.push_back(job);
        self.queue_cv.notify_one();
        Ok(rx)
    }

    fn pop_job(&self) -> Option<Job> {
        let mut queue = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(job) = queue.jobs.pop_front() {
                return Some(job);
            }
            if queue.shutdown {
                return None;
            }
            queue.idle_workers += 1;
            queue = self.queue_cv.wait(queue).unwrap_or_else(|p| p.into_inner());
            queue.idle_workers = queue.idle_workers.saturating_sub(1);
        }
    }

    /// Scheduler admission: pop up to `free_slots` queued jobs and publish the
    /// remaining free slots as idle so `enqueue` capacity stays
    /// `max_queue + free_slots` (identical to the thread-per-worker pool).
    fn scheduler_admit(&self, free_slots: usize) -> Vec<Job> {
        let mut queue = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        let mut admitted = Vec::new();
        while admitted.len() < free_slots {
            match queue.jobs.pop_front() {
                Some(job) => admitted.push(job),
                None => break,
            }
        }
        queue.idle_workers = free_slots.saturating_sub(admitted.len());
        admitted
    }

    /// Block the scheduler while no job is active. Returns false when it
    /// should exit (shutdown requested and the queue is drained).
    fn scheduler_wait(&self, idle_workers: usize) -> bool {
        let mut queue = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if !queue.jobs.is_empty() {
                return true;
            }
            if queue.shutdown {
                return false;
            }
            queue.idle_workers = idle_workers;
            queue = self
                .queue_cv
                .wait(queue)
                .unwrap_or_else(|p| p.into_inner());
        }
    }

    fn shutdown_workers(&self) {
        let mut queue = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        queue.shutdown = true;
        self.queue_cv.notify_all();
    }

    fn queue_status(&self) -> (usize, usize) {
        let queue = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        (queue.jobs.len(), queue.idle_workers)
    }
}

/// Shared job completion bookkeeping: active counter, in-flight cleanup,
/// token/completion counters, and the final worker event.
fn complete_job(state: &ServerState, job: Job, result: Result<ChatOutcome, WorkerError>) {
    state
        .counters
        .active_requests
        .fetch_sub(1, Ordering::Relaxed);
    state
        .in_flight
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&job.request.request_id);
    match result {
        Ok(outcome) => {
            state
                .counters
                .prompt_tokens
                .fetch_add(outcome.prompt_tokens as u64, Ordering::Relaxed);
            state
                .counters
                .completion_tokens
                .fetch_add(outcome.completion_tokens as u64, Ordering::Relaxed);
            if outcome.finish_reason == FinishReason::Cancelled {
                state.counters.cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                state.counters.completed.fetch_add(1, Ordering::Relaxed);
            }
            let _ = job.tx.send(WorkerEvent::Done(outcome));
        }
        Err(err) => {
            state.counters.errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(WorkerEvent::Error(err));
        }
    }
}

fn worker_loop(mut worker: Box<dyn SessionWorker + '_>, state: Arc<ServerState>) {
    while let Some(job) = state.pop_job() {
        state
            .counters
            .active_requests
            .fetch_add(1, Ordering::Relaxed);
        worker.reset();
        let result = worker.run_chat(&job.request, &job.cancel, &mut |delta| {
            job.tx.send(WorkerEvent::Delta(delta)).is_ok()
        });
        worker.reset();
        complete_job(&state, job, result);
    }
}

/// Single-threaded continuous-batching scheduler: owns every worker, admits
/// queued jobs into free slots between steps, and steps each active job once
/// per round-robin pass (one token per pass). Workers are reset before and
/// after every job and share the pool's counters/cancel/in-flight bookkeeping.
fn scheduler_loop<'a>(
    mut workers: Vec<Box<dyn SessionWorker + 'a>>,
    state: Arc<ServerState>,
) {
    let n = workers.len();
    let mut active: Vec<Option<Job>> = (0..n).map(|_| None).collect();
    loop {
        let free = active.iter().filter(|slot| slot.is_none()).count();
        let admitted = state.scheduler_admit(free);
        let mut admitted = admitted.into_iter();
        for i in 0..n {
            if active[i].is_some() {
                continue;
            }
            let Some(job) = admitted.next() else { break };
            state
                .counters
                .active_requests
                .fetch_add(1, Ordering::Relaxed);
            workers[i].reset();
            match workers[i].begin(&job.request, &job.cancel) {
                Ok(None) => active[i] = Some(job),
                Ok(Some(outcome)) => {
                    workers[i].reset();
                    complete_job(&state, job, Ok(outcome));
                }
                Err(WorkerError::Unsupported(_)) => {
                    // Legacy worker without begin/step: run it synchronously.
                    let result = workers[i].run_chat(&job.request, &job.cancel, &mut |delta| {
                        job.tx.send(WorkerEvent::Delta(delta)).is_ok()
                    });
                    workers[i].reset();
                    complete_job(&state, job, result);
                }
                Err(err) => {
                    workers[i].reset();
                    complete_job(&state, job, Err(err));
                }
            }
        }
        if active.iter().all(|slot| slot.is_none()) {
            if !state.scheduler_wait(n) {
                break;
            }
            continue;
        }
        // Round-robin pass: one token step per active job.
        for i in 0..n {
            let Some(job) = active[i].take() else { continue };
            let result = workers[i].step(&job.cancel, &mut |delta| {
                job.tx.send(WorkerEvent::Delta(delta)).is_ok()
            });
            match result {
                Ok(StepResult::Pending) => active[i] = Some(job),
                Ok(StepResult::Finished(outcome)) => {
                    workers[i].reset();
                    complete_job(&state, job, Ok(outcome));
                }
                Err(err) => {
                    workers[i].reset();
                    complete_job(&state, job, Err(err));
                }
            }
        }
    }
}

fn map_worker_error(err: &WorkerError) -> HttpError {
    match err {
        WorkerError::ContextLength(message) => {
            HttpError::new(400, "context_length_exceeded", message.clone())
        }
        WorkerError::InvalidRequest(message) => {
            HttpError::new(400, "invalid_request", message.clone())
        }
        WorkerError::Runtime(message) => HttpError::new(500, "inference_error", message.clone()),
        WorkerError::Unsupported(message) => HttpError::new(501, "unsupported", message.clone()),
    }
}

fn validate_request_id(id: &str) -> Result<(), HttpError> {
    if id.is_empty() || id.len() > 64 {
        return Err(HttpError::new(
            400,
            "invalid_request_id",
            "request_id must be 1..=64 characters",
        ));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
    {
        return Err(HttpError::new(
            400,
            "invalid_request_id",
            "request_id may contain only ASCII letters, digits, '-', '_', '.', ':'",
        ));
    }
    Ok(())
}

fn value_f64(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    default: f64,
) -> Result<f64, HttpError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let f = v.as_f64().ok_or_else(|| {
                HttpError::new(
                    400,
                    "invalid_request",
                    format!("`{key}` must be a finite number"),
                )
            })?;
            if !f.is_finite() {
                return Err(HttpError::new(
                    400,
                    "invalid_request",
                    format!("`{key}` must be finite"),
                ));
            }
            Ok(f)
        }
    }
}

fn value_u64(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    default: u64,
) -> Result<u64, HttpError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| {
            HttpError::new(
                400,
                "invalid_request",
                format!("`{key}` must be a non-negative integer"),
            )
        }),
    }
}

/// Parse the OpenAI `response_format` field into an optional grammar spec.
///
/// Supported: `{"type":"text"}` (no constraint), `{"type":"json_object"}`,
/// and `{"type":"json_schema","json_schema":{"schema":...}}` (the flat
/// `{"type":"json_schema","schema":...}` form is also accepted). Any other
/// type or an invalid/unsupported schema is a 400 `invalid_request`.
fn parse_response_format(value: Option<&Value>) -> Result<Option<GrammarSpec>, HttpError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let obj = value.as_object().ok_or_else(|| {
        HttpError::new(
            400,
            "invalid_request",
            "`response_format` must be a JSON object",
        )
    })?;
    let ty = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            HttpError::new(
                400,
                "invalid_request",
                "`response_format.type` must be a string",
            )
        })?;
    match ty {
        "text" => Ok(None),
        "json_object" => Ok(Some(GrammarSpec::json_object())),
        "json_schema" => {
            let schema = obj
                .get("json_schema")
                .and_then(Value::as_object)
                .and_then(|js| js.get("schema"))
                .or_else(|| obj.get("schema"))
                .ok_or_else(|| {
                    HttpError::new(
                        400,
                        "invalid_request",
                        "`response_format.json_schema.schema` is required for type json_schema",
                    )
                })?;
            let schema = schema_from_value(schema).map_err(|e| {
                HttpError::new(
                    400,
                    "invalid_request",
                    format!("unsupported response_format schema: {e}"),
                )
            })?;
            Ok(Some(GrammarSpec::new(schema)))
        }
        other => Err(HttpError::new(
            400,
            "invalid_request",
            format!(
                "unsupported `response_format.type` `{other}` (expected text, json_object, or json_schema)"
            ),
        )),
    }
}

fn parse_chat_request(
    req: &HttpRequest,
    config: &ServerConfig,
) -> Result<(ChatRequest, Option<String>), HttpError> {
    let value: Value = serde_json::from_slice(&req.body)
        .map_err(|e| HttpError::new(400, "invalid_json", format!("invalid JSON body: {e}")))?;
    let obj = value.as_object().ok_or_else(|| {
        HttpError::new(400, "invalid_request", "request body must be a JSON object")
    })?;
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| HttpError::new(400, "invalid_request", "`model` must be a string"))?;
    if model != config.model_id {
        return Err(HttpError::new(
            404,
            "model_not_found",
            format!(
                "model `{model}` is not served; available: `{}`",
                config.model_id
            ),
        ));
    }
    let messages_value = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            HttpError::new(
                400,
                "invalid_request",
                "`messages` must be a non-empty array",
            )
        })?;
    if messages_value.is_empty() || messages_value.len() > 256 {
        return Err(HttpError::new(
            400,
            "invalid_request",
            "`messages` must contain 1..=256 entries",
        ));
    }
    let mut messages = Vec::with_capacity(messages_value.len());
    for (index, message) in messages_value.iter().enumerate() {
        let msg = message.as_object().ok_or_else(|| {
            HttpError::new(
                400,
                "invalid_request",
                format!("`messages[{index}]` must be an object"),
            )
        })?;
        let role = msg.get("role").and_then(Value::as_str).ok_or_else(|| {
            HttpError::new(
                400,
                "invalid_request",
                format!("`messages[{index}].role` must be a string"),
            )
        })?;
        if !matches!(role, "system" | "user" | "assistant") {
            return Err(HttpError::new(
                400,
                "invalid_request",
                format!("`messages[{index}].role` must be system, user, or assistant"),
            ));
        }
        let content = msg.get("content").and_then(Value::as_str).ok_or_else(|| {
            HttpError::new(
                400,
                "invalid_request",
                format!("`messages[{index}].content` must be a string"),
            )
        })?;
        messages.push(ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
        });
    }
    let max_tokens_key = if obj.contains_key("max_tokens") {
        "max_tokens"
    } else {
        "max_completion_tokens"
    };
    let default_max = DEFAULT_MAX_TOKENS.min(config.max_tokens_limit);
    let max_tokens = value_u64(obj, max_tokens_key, default_max as u64)?;
    if max_tokens == 0 || max_tokens > config.max_tokens_limit as u64 {
        return Err(HttpError::new(
            400,
            "invalid_request",
            format!(
                "`{max_tokens_key}` must be in 1..={}",
                config.max_tokens_limit
            ),
        ));
    }
    let temperature = value_f64(obj, "temperature", 0.0)?;
    if temperature < 0.0 {
        return Err(HttpError::new(
            400,
            "invalid_request",
            "`temperature` must be >= 0",
        ));
    }
    let top_k = value_u64(obj, "top_k", 40)?;
    if top_k > u32::MAX as u64 {
        return Err(HttpError::new(
            400,
            "invalid_request",
            "`top_k` is too large",
        ));
    }
    let top_p = value_f64(obj, "top_p", 0.95)?;
    if !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
        return Err(HttpError::new(
            400,
            "invalid_request",
            "`top_p` must be in (0, 1]",
        ));
    }
    let min_p = value_f64(obj, "min_p", 0.0)?;
    if !(0.0..=1.0).contains(&min_p) {
        return Err(HttpError::new(
            400,
            "invalid_request",
            "`min_p` must be in [0, 1]",
        ));
    }
    let repeat_penalty = value_f64(obj, "repeat_penalty", 1.0)?;
    if repeat_penalty <= 0.0 {
        return Err(HttpError::new(
            400,
            "invalid_request",
            "`repeat_penalty` must be > 0",
        ));
    }
    let repeat_last_n = value_u64(obj, "repeat_last_n", 64)?;
    if repeat_last_n > usize::MAX as u64 {
        return Err(HttpError::new(
            400,
            "invalid_request",
            "`repeat_last_n` is too large",
        ));
    }
    let presence_penalty = value_f64(obj, "presence_penalty", 0.0)?;
    let frequency_penalty = value_f64(obj, "frequency_penalty", 0.0)?;
    let seed = value_u64(obj, "seed", 42)?;
    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(HttpError::new(
                400,
                "invalid_request",
                "`stream` must be a boolean",
            ))
        }
    };
    let body_id = match obj.get("request_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(HttpError::new(
                400,
                "invalid_request",
                "`request_id` must be a string",
            ))
        }
    };
    let header_id = req.header("x-request-id").map(|s| s.to_string());
    if let (Some(a), Some(b)) = (&body_id, &header_id) {
        if a != b {
            return Err(HttpError::new(
                400,
                "invalid_request_id",
                "body request_id and X-Request-Id header disagree",
            ));
        }
    }
    let request_id = body_id.or(header_id);
    if let Some(id) = &request_id {
        validate_request_id(id)?;
    }
    let stop = match obj.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => {
            if items.len() > 4 {
                return Err(HttpError::new(
                    400,
                    "invalid_request",
                    "`stop` may contain at most 4 strings",
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let text = item.as_str().ok_or_else(|| {
                    HttpError::new(400, "invalid_request", "`stop` entries must be strings")
                })?;
                out.push(text.to_string());
            }
            out
        }
        Some(_) => {
            return Err(HttpError::new(
                400,
                "invalid_request",
                "`stop` must be a string or array of strings",
            ))
        }
    };
    for text in &stop {
        if text.is_empty() || text.len() > 256 {
            return Err(HttpError::new(
                400,
                "invalid_request",
                "`stop` strings must be 1..=256 bytes",
            ));
        }
    }
    let grammar = parse_response_format(obj.get("response_format"))?;
    let request = ChatRequest {
        request_id: request_id.clone().unwrap_or_default(),
        messages,
        max_tokens: max_tokens as usize,
        temperature: temperature as f32,
        top_k: top_k as usize,
        top_p: top_p as f32,
        min_p: min_p as f32,
        repeat_penalty: repeat_penalty as f32,
        repeat_last_n: repeat_last_n as usize,
        presence_penalty: presence_penalty as f32,
        frequency_penalty: frequency_penalty as f32,
        seed,
        stream,
        stop,
        grammar,
    };
    Ok((request, request_id))
}

fn handle_cancel(req: &HttpRequest, stream: &mut TcpStream, state: &ServerState) {
    let Some(rest) = req.path.strip_prefix("/v1/requests/") else {
        let _ = write_error_response(
            stream,
            &HttpError::new(404, "not_found", "unknown endpoint"),
            &[],
        );
        return;
    };
    let Some(request_id) = rest.strip_suffix("/cancel") else {
        let _ = write_error_response(
            stream,
            &HttpError::new(404, "not_found", "unknown endpoint"),
            &[],
        );
        return;
    };
    if request_id.is_empty() || request_id.contains('/') {
        let _ = write_error_response(
            stream,
            &HttpError::new(404, "not_found", "unknown endpoint"),
            &[],
        );
        return;
    }
    let cancel = state
        .in_flight
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(request_id)
        .cloned();
    match cancel {
        Some(flag) => {
            flag.store(true, Ordering::SeqCst);
            state
                .counters
                .cancel_requests
                .fetch_add(1, Ordering::Relaxed);
            let _ = write_json_response(
                stream,
                200,
                &json!({"id": request_id, "cancelled": true}),
                &[("X-Request-Id", request_id)],
            );
        }
        None => {
            let _ = write_error_response(
                stream,
                &HttpError::new(
                    404,
                    "request_not_found",
                    format!("request `{request_id}` is not in flight"),
                ),
                &[],
            );
        }
    }
}

fn stream_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
    usage: Option<Value>,
) -> Value {
    let mut chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    });
    if let Some(usage) = usage {
        chunk["usage"] = usage;
    }
    chunk
}

fn usage_json(outcome: &ChatOutcome) -> Value {
    json!({
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.completion_tokens,
        "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
    })
}

fn handle_streaming(
    stream: &mut TcpStream,
    state: &ServerState,
    request: &ChatRequest,
    cancel: &Arc<AtomicBool>,
    rx: &Receiver<WorkerEvent>,
) -> io::Result<()> {
    let id = &request.request_id;
    let created = state.config.created;
    let model = &state.config.model_id;
    let first = match rx.recv() {
        Ok(event) => event,
        Err(_) => {
            return write_error_response(
                stream,
                &HttpError::new(500, "worker_disconnected", "worker ended without a result"),
                &[("X-Request-Id", id)],
            );
        }
    };
    match first {
        WorkerEvent::Error(err) => {
            return write_error_response(stream, &map_worker_error(&err), &[("X-Request-Id", id)]);
        }
        WorkerEvent::Done(outcome) => {
            write_sse_headers(stream, id)?;
            let usage = usage_json(&outcome);
            let chunk = stream_chunk(
                id,
                created,
                model,
                json!({"role": "assistant", "content": ""}),
                Some(outcome.finish_reason.as_str()),
                Some(usage),
            );
            write_sse_data(stream, &chunk)?;
            return write_sse_done(stream);
        }
        WorkerEvent::Delta(delta) => {
            write_sse_headers(stream, id)?;
            let chunk = stream_chunk(
                id,
                created,
                model,
                json!({"role": "assistant", "content": delta}),
                None,
                None,
            );
            if write_sse_data(stream, &chunk).is_err() {
                cancel.store(true, Ordering::SeqCst);
                return Ok(());
            }
        }
    }
    loop {
        match rx.recv() {
            Ok(WorkerEvent::Delta(delta)) => {
                let chunk = stream_chunk(id, created, model, json!({"content": delta}), None, None);
                if write_sse_data(stream, &chunk).is_err() {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }
            Ok(WorkerEvent::Done(outcome)) => {
                let chunk = stream_chunk(
                    id,
                    created,
                    model,
                    json!({}),
                    Some(outcome.finish_reason.as_str()),
                    Some(usage_json(&outcome)),
                );
                if write_sse_data(stream, &chunk).is_err() {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
                return write_sse_done(stream);
            }
            Ok(WorkerEvent::Error(err)) => {
                let error = map_worker_error(&err);
                let payload = json!({"error": error_json(&error)["error"]});
                let _ = write_sse_data(stream, &payload);
                let _ = write_sse_done(stream);
                return Ok(());
            }
            Err(_) => {
                let error = HttpError::new(
                    500,
                    "worker_disconnected",
                    "worker ended without sending a final event",
                );
                let payload = json!({"error": error_json(&error)["error"]});
                let _ = write_sse_data(stream, &payload);
                let _ = write_sse_done(stream);
                return Ok(());
            }
        }
    }
}

fn handle_chat_completion(req: &HttpRequest, stream: &mut TcpStream, state: &ServerState) {
    let (mut request, explicit_id) = match parse_chat_request(req, &state.config) {
        Ok(v) => v,
        Err(err) => {
            let _ = write_error_response(stream, &err, &[]);
            return;
        }
    };
    if request.request_id.is_empty() {
        request.request_id = if let Some(id) = explicit_id {
            id
        } else {
            state.next_request_id()
        };
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let rx = match state.enqueue(request.clone(), Arc::clone(&cancel)) {
        Ok(rx) => rx,
        Err(err) => {
            let _ = write_error_response(stream, &err, &[]);
            return;
        }
    };
    let request_id = request.request_id.clone();
    if request.stream {
        let _ = handle_streaming(stream, state, &request, &cancel, &rx);
        return;
    }
    let mut content = String::new();
    let outcome = loop {
        match rx.recv() {
            Ok(WorkerEvent::Delta(delta)) => content.push_str(&delta),
            Ok(WorkerEvent::Done(outcome)) => break Ok(outcome),
            Ok(WorkerEvent::Error(err)) => break Err(err),
            Err(_) => {
                break Err(WorkerError::Runtime(
                    "worker ended without a final event".into(),
                ))
            }
        }
    };
    match outcome {
        Ok(outcome) => {
            let response = json!({
                "id": request_id,
                "object": "chat.completion",
                "created": state.config.created,
                "model": state.config.model_id,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": outcome.finish_reason.as_str(),
                }],
                "usage": usage_json(&outcome),
            });
            let _ = write_json_response(stream, 200, &response, &[("X-Request-Id", &request_id)]);
        }
        Err(err) => {
            let _ = write_error_response(
                stream,
                &map_worker_error(&err),
                &[("X-Request-Id", &request_id)],
            );
        }
    }
}

fn handle_connection(mut stream: TcpStream, state: Arc<ServerState>) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_nodelay(true);
    let req = match read_request(&mut stream, state.config.max_body_bytes) {
        Ok(req) => req,
        Err(err) => {
            let _ = write_error_response(&mut stream, &err, &[]);
            return;
        }
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let _ = write_json_response(
                &mut stream,
                200,
                &json!({"status": "ok", "model": state.config.model_id}),
                &[],
            );
        }
        ("GET", "/v1/models") => {
            let body = json!({
                "object": "list",
                "data": [{
                    "id": state.config.model_id,
                    "object": "model",
                    "created": state.config.created,
                    "owned_by": "rustllm",
                    "context_length": state.config.max_seq,
                    "max_output_tokens": state.config.max_tokens_limit,
                    "max_sessions": state.config.max_sessions,
                    "max_queue": state.config.max_queue,
                }]
            });
            let _ = write_json_response(&mut stream, 200, &body, &[]);
        }
        ("GET", "/v1/status") => {
            let (queued, idle_sessions) = state.queue_status();
            let c = &state.counters;
            let body = json!({
                "status": "ok",
                "model": state.config.model_id,
                "continuous_batching": state.config.continuous_batching,
                "limits": {
                    "max_sessions": state.config.max_sessions,
                    "max_queue": state.config.max_queue,
                    "max_seq": state.config.max_seq,
                    "max_tokens_limit": state.config.max_tokens_limit,
                    "max_body_bytes": state.config.max_body_bytes,
                },
                "sessions": {
                    "total": state.memory.sessions,
                    "idle": idle_sessions,
                    "active": c.active_requests.load(Ordering::Relaxed),
                    "queued": queued,
                },
                "memory": {
                    "model_bytes": state.memory.model_bytes,
                    "session_memory_per_session_bytes": state.memory.per_session_bytes,
                    "session_memory_total_bytes": state.memory.total_session_bytes,
                    "fixed_memory_total_bytes": state.memory.model_bytes + state.memory.total_session_bytes as u64,
                },
                "counters": {
                    "requests_total": c.requests_total.load(Ordering::Relaxed),
                    "completed": c.completed.load(Ordering::Relaxed),
                    "cancelled": c.cancelled.load(Ordering::Relaxed),
                    "errors": c.errors.load(Ordering::Relaxed),
                    "rejected_busy": c.rejected_busy.load(Ordering::Relaxed),
                    "cancel_requests": c.cancel_requests.load(Ordering::Relaxed),
                    "prompt_tokens": c.prompt_tokens.load(Ordering::Relaxed),
                    "completion_tokens": c.completion_tokens.load(Ordering::Relaxed),
                }
            });
            let _ = write_json_response(&mut stream, 200, &body, &[]);
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completion(&req, &mut stream, &state);
        }
        ("POST", path) if path.starts_with("/v1/requests/") && path.ends_with("/cancel") => {
            handle_cancel(&req, &mut stream, &state);
        }
        (_, "/health" | "/v1/models" | "/v1/status" | "/v1/chat/completions") => {
            let _ = write_error_response(
                &mut stream,
                &HttpError::new(
                    405,
                    "method_not_allowed",
                    "method not allowed for this endpoint",
                ),
                &[],
            );
        }
        _ => {
            let _ = write_error_response(
                &mut stream,
                &HttpError::new(404, "not_found", "unknown endpoint"),
                &[],
            );
        }
    }
}

/// Serve requests on an already-bound localhost listener with a fixed pool of
/// workers. Blocks until `shutdown` becomes true and all scoped threads exit.
pub fn serve_workers<'a>(
    listener: TcpListener,
    config: ServerConfig,
    workers: Vec<Box<dyn SessionWorker + 'a>>,
    shutdown: Arc<AtomicBool>,
) -> io::Result<()> {
    config
        .validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    if workers.len() != config.max_sessions {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "worker count {} does not match max_sessions {}",
                workers.len(),
                config.max_sessions
            ),
        ));
    }
    let per_session_bytes = workers.iter().map(|w| w.memory_bytes()).max().unwrap_or(0);
    let total_session_bytes: usize = workers.iter().map(|w| w.memory_bytes()).sum();
    let memory = MemorySummary {
        model_bytes: config.model_bytes,
        sessions: workers.len(),
        per_session_bytes,
        total_session_bytes,
    };
    let state = Arc::new(ServerState::new(config, memory));
    listener.set_nonblocking(true)?;
    let mut accept_error = None;
    thread::scope(|scope| {
        if state.config.continuous_batching {
            let state = Arc::clone(&state);
            scope.spawn(move || scheduler_loop(workers, state));
        } else {
            for worker in workers {
                let state = Arc::clone(&state);
                scope.spawn(move || worker_loop(worker, state));
            }
        }
        while !shutdown.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let state = Arc::clone(&state);
                    scope.spawn(move || handle_connection(stream, state));
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(ACCEPT_POLL);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    accept_error = Some(e);
                    shutdown.store(true, Ordering::SeqCst);
                    break;
                }
            }
        }
        state.shutdown_workers();
    });
    match accept_error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Construct `max_sessions` real CPU workers over one shared model mapping and
/// tokenizer. Each worker gets its own [`Engine`] (KV cache + scratch).
pub fn create_real_workers<'a>(
    model: &'a Model,
    tokenizer: &'a Tokenizer,
    model_name: &str,
    engine_config: &EngineConfig,
    max_sessions: usize,
    max_seq: usize,
    max_tokens_limit: usize,
) -> Result<Vec<Box<dyn SessionWorker + 'a>>, String> {
    if max_sessions == 0 {
        return Err("max_sessions must be positive".into());
    }
    let vocab = tokenizer.vocab_size();
    let mut workers: Vec<Box<dyn SessionWorker + 'a>> = Vec::with_capacity(max_sessions);
    for _ in 0..max_sessions {
        let engine = Engine::new(model, engine_config.clone()).map_err(|e| e.to_string())?;
        let worker = RealSessionWorker::new(
            engine,
            tokenizer,
            model_name,
            vocab,
            max_seq,
            max_tokens_limit,
        )?;
        workers.push(Box::new(worker));
    }
    Ok(workers)
}

/// Check that a host string refers only to a loopback address.
pub fn parse_loopback_host(host: &str) -> Result<std::net::IpAddr, String> {
    if host.eq_ignore_ascii_case("localhost") {
        return Ok(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    }
    let ip: std::net::IpAddr = host
        .parse()
        .map_err(|_| format!("host must be localhost or a loopback IP address, got `{host}`"))?;
    if !ip.is_loopback() {
        return Err(format!(
            "refusing to bind non-loopback address `{host}`; this server is localhost-only"
        ));
    }
    Ok(ip)
}

/// Convenience helper for a model-backed localhost socket: binds `host:port`
/// and returns the address and listener after validating loopback-only bind.
pub fn bind_loopback(host: &str, port: u16) -> Result<(std::net::SocketAddr, TcpListener), String> {
    let ip = parse_loopback_host(host)?;
    let addr = std::net::SocketAddr::new(ip, port);
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?;
    Ok((local, listener))
}

#[cfg(test)]
mod tests {
    use super::parse_response_format;
    use crate::grammar::{GrammarSpec, Schema};
    use serde_json::json;

    fn parse(value: serde_json::Value) -> Result<Option<GrammarSpec>, super::HttpError> {
        parse_response_format(Some(&value))
    }

    #[test]
    fn response_format_parses_supported_forms() {
        assert!(parse_response_format(None).unwrap().is_none());
        assert!(parse_response_format(Some(&serde_json::Value::Null))
            .unwrap()
            .is_none());
        assert!(parse(json!({"type": "text"})).unwrap().is_none());

        let spec = parse(json!({"type": "json_object"})).unwrap().unwrap();
        assert!(matches!(spec.schema, Schema::Object { .. }));

        // Nested json_schema form.
        let spec = parse(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "thing",
                "schema": {
                    "type": "object",
                    "properties": {"kind": {"type": "string", "enum": ["cat", "dog"]}},
                    "required": ["kind"]
                }
            }
        }))
        .unwrap()
        .unwrap();
        assert!(matches!(spec.schema, Schema::Object { .. }));

        // Flat schema form.
        let spec = parse(json!({
            "type": "json_schema",
            "schema": {"type": "array", "items": {"type": "integer"}}
        }))
        .unwrap()
        .unwrap();
        assert!(matches!(spec.schema, Schema::Array { .. }));
    }

    #[test]
    fn response_format_rejects_invalid_and_unsupported_forms() {
        let bad = [
            json!("json_object"),
            json!({}),
            json!({"type": 1}),
            json!({"type": "xml"}),
            json!({"type": "json_schema"}),
            json!({"type": "json_schema", "json_schema": {}}),
            json!({"type": "json_schema", "json_schema": {"schema": "not-an-object"}}),
            json!({"type": "json_schema", "json_schema": {"schema": {"$ref": "#/x"}}}),
            json!({"type": "json_schema", "schema": {"anyOf": []}}),
            json!({"type": "json_schema", "schema": {"type": "widget"}}),
            json!({"type": "json_schema", "schema": {"enum": [1, 2]}}),
        ];
        for value in bad {
            let err = parse(value.clone()).expect_err(&format!("accepted bad {value}"));
            assert_eq!(err.status, 400, "{value}");
            assert_eq!(err.code, "invalid_request", "{value}");
        }
    }
}
