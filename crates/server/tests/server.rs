//! Localhost HTTP tests for the optional API server using deterministic mock
//! session workers (no model file/network required).

use rustllm_server::{
    serve_workers, ChatOutcome, ChatRequest, FinishReason, ServerConfig, SessionWorker, StepResult,
    WorkerError,
};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct Gate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: Mutex::new(false),
            cv: Condvar::new(),
        }
    }
    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }
    fn close(&self) {
        *self.open.lock().unwrap() = false;
    }
    fn wait(&self, cancel: &AtomicBool) -> bool {
        let mut open = self.open.lock().unwrap();
        loop {
            if *open {
                return true;
            }
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            let (guard, _) = self
                .cv
                .wait_timeout(open, Duration::from_millis(5))
                .unwrap();
            open = guard;
        }
    }
}

#[derive(Default)]
struct MockControl {
    resets: AtomicUsize,
    starts: AtomicUsize,
    active: AtomicUsize,
    max_active: AtomicUsize,
    cancelled_seen: AtomicUsize,
}

struct ActiveGuard<'a> {
    active: &'a AtomicUsize,
    max_active: &'a AtomicUsize,
}

impl<'a> ActiveGuard<'a> {
    fn enter(control: &'a MockControl) -> Self {
        let active = control.active.fetch_add(1, Ordering::SeqCst) + 1;
        let mut current = control.max_active.load(Ordering::SeqCst);
        while active > current {
            match control.max_active.compare_exchange(
                current,
                active,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        Self {
            active: &control.active,
            max_active: &control.max_active,
        }
    }
}

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
        let _ = self.max_active;
    }
}

struct MockWorker {
    id: usize,
    memory_bytes: usize,
    control: Arc<MockControl>,
    gate: Arc<Gate>,
    generation: usize,
}

impl SessionWorker for MockWorker {
    fn run_chat(
        &mut self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(String) -> bool,
    ) -> Result<ChatOutcome, WorkerError> {
        let _guard = ActiveGuard::enter(&self.control);
        self.control.starts.fetch_add(1, Ordering::SeqCst);
        if self.generation != 0 {
            return Err(WorkerError::Runtime(format!(
                "worker {} state leaked across requests",
                self.id
            )));
        }
        if cancel.load(Ordering::Relaxed) {
            self.control.cancelled_seen.fetch_add(1, Ordering::SeqCst);
            return Ok(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens: 3,
                completion_tokens: 0,
            });
        }
        let text = request
            .messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default();
        let text = if text == "grammar" {
            if request.grammar.is_some() {
                "grammar:set".to_string()
            } else {
                "grammar:unset".to_string()
            }
        } else {
            text
        };
        if text == "context" {
            return Err(WorkerError::ContextLength("mock context exceeded".into()));
        }
        if text == "runtime" {
            return Err(WorkerError::Runtime("mock runtime failure".into()));
        }
        if text == "empty" {
            self.generation = 1;
            return Ok(ChatOutcome {
                finish_reason: FinishReason::Stop,
                prompt_tokens: 3,
                completion_tokens: 0,
            });
        }
        if text == "block" {
            if !emit("first".into()) {
                self.control.cancelled_seen.fetch_add(1, Ordering::SeqCst);
                return Ok(ChatOutcome {
                    finish_reason: FinishReason::Cancelled,
                    prompt_tokens: 3,
                    completion_tokens: 1,
                });
            }
            if !self.gate.wait(cancel) || cancel.load(Ordering::Relaxed) {
                self.control.cancelled_seen.fetch_add(1, Ordering::SeqCst);
                return Ok(ChatOutcome {
                    finish_reason: FinishReason::Cancelled,
                    prompt_tokens: 3,
                    completion_tokens: 1,
                });
            }
            if !emit("second".into()) {
                self.control.cancelled_seen.fetch_add(1, Ordering::SeqCst);
                return Ok(ChatOutcome {
                    finish_reason: FinishReason::Cancelled,
                    prompt_tokens: 3,
                    completion_tokens: 2,
                });
            }
            self.generation = 1;
            return Ok(ChatOutcome {
                finish_reason: FinishReason::Stop,
                prompt_tokens: 3,
                completion_tokens: 2,
            });
        }
        if !emit("echo:".into()) {
            self.control.cancelled_seen.fetch_add(1, Ordering::SeqCst);
            return Ok(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens: 3,
                completion_tokens: 1,
            });
        }
        if cancel.load(Ordering::Relaxed) {
            self.control.cancelled_seen.fetch_add(1, Ordering::SeqCst);
            return Ok(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens: 3,
                completion_tokens: 1,
            });
        }
        if !emit(text) {
            self.control.cancelled_seen.fetch_add(1, Ordering::SeqCst);
            return Ok(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens: 3,
                completion_tokens: 2,
            });
        }
        self.generation = 1;
        Ok(ChatOutcome {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 3,
            completion_tokens: 2,
        })
    }

    fn reset(&mut self) {
        self.generation = 0;
        self.control.resets.fetch_add(1, Ordering::SeqCst);
    }

    fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }
}

struct TestServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<std::io::Result<()>>>,
    control: Arc<MockControl>,
    gate: Arc<Gate>,
}

impl TestServer {
    fn start(max_sessions: usize, max_queue: usize, max_tokens_limit: usize) -> Self {
        Self::start_with_mode(max_sessions, max_queue, max_tokens_limit, false)
    }

    fn start_with_mode(
        max_sessions: usize,
        max_queue: usize,
        max_tokens_limit: usize,
        continuous_batching: bool,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let control = Arc::new(MockControl::default());
        let gate = Arc::new(Gate::new());
        let workers: Vec<Box<dyn SessionWorker>> = (0..max_sessions)
            .map(|i| {
                Box::new(MockWorker {
                    id: i,
                    memory_bytes: 2048,
                    control: Arc::clone(&control),
                    gate: Arc::clone(&gate),
                    generation: 0,
                }) as Box<dyn SessionWorker>
            })
            .collect();
        let mut config = ServerConfig::new("mock-model", max_sessions, 64);
        config.max_queue = max_queue;
        config.max_tokens_limit = max_tokens_limit;
        config.max_body_bytes = 1024;
        config.model_bytes = 10_000;
        config.created = 1_700_000_000;
        config.continuous_batching = continuous_batching;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);
        let handle =
            thread::spawn(move || serve_workers(listener, config, workers, shutdown_thread));
        Self {
            addr,
            shutdown,
            handle: Some(handle),
            control,
            gate,
        }
    }

    fn stop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.shutdown.store(true, Ordering::SeqCst);
            handle.join().unwrap().unwrap();
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop();
    }
}

struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "invalid JSON response body ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
}

fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    stream.write_all(req.as_bytes()).unwrap();
    if !body.is_empty() {
        stream.write_all(body).unwrap();
    }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("response header terminator");
    let head = std::str::from_utf8(&raw[..header_end]).unwrap();
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect();
    HttpResponse {
        status,
        headers,
        body: raw[header_end + 4..].to_vec(),
    }
}

fn post_json(addr: SocketAddr, path: &str, body: &Value) -> HttpResponse {
    http_request(
        addr,
        "POST",
        path,
        &[("Content-Type", "application/json")],
        &serde_json::to_vec(body).unwrap(),
    )
}

fn get(addr: SocketAddr, path: &str) -> HttpResponse {
    http_request(addr, "GET", path, &[], &[])
}

fn chat_body(content: &str, stream: bool, max_tokens: usize) -> Value {
    json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "stream": stream,
    })
}

fn read_sse_event(reader: &mut BufReader<TcpStream>) -> Option<String> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        if n == 0 {
            return None;
        }
        let trim = line.trim_end_matches(['\r', '\n']);
        if let Some(data) = trim.strip_prefix("data: ") {
            return Some(data.to_string());
        }
    }
}

fn open_sse(addr: SocketAddr, body: &Value) -> (BufReader<TcpStream>, u16, Vec<(String, String)>) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let payload = serde_json::to_vec(body).unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.write_all(&payload).unwrap();
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).unwrap();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let trim = line.trim_end_matches(['\r', '\n']);
        if trim.is_empty() {
            break;
        }
        if let Some((k, v)) = trim.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    (reader, status, headers)
}

fn wait_until(mut predicate: impl FnMut() -> bool, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if predicate() {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
    panic!("timed out waiting for {what}");
}

#[test]
fn health_models_status_and_request_validation() {
    let mut server = TestServer::start(2, 2, 16);
    let health = get(server.addr, "/health");
    assert_eq!(health.status, 200);
    assert_eq!(health.json()["status"], "ok");
    assert_eq!(health.json()["model"], "mock-model");

    let models = get(server.addr, "/v1/models");
    assert_eq!(models.status, 200);
    let body = models.json();
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], "mock-model");
    assert_eq!(body["data"][0]["context_length"], 64);
    assert_eq!(body["data"][0]["max_output_tokens"], 16);
    assert_eq!(body["data"][0]["max_sessions"], 2);

    let status = get(server.addr, "/v1/status").json();
    assert_eq!(status["continuous_batching"], false);
    assert_eq!(status["sessions"]["total"], 2);
    assert_eq!(status["sessions"]["idle"], 2);
    assert_eq!(status["sessions"]["active"], 0);
    assert_eq!(status["memory"]["model_bytes"], 10_000);
    assert_eq!(status["memory"]["session_memory_per_session_bytes"], 2048);
    assert_eq!(status["memory"]["session_memory_total_bytes"], 4096);
    assert_eq!(status["memory"]["fixed_memory_total_bytes"], 14_096);

    // Valid non-stream request.
    let ok = post_json(
        server.addr,
        "/v1/chat/completions",
        &chat_body("hello", false, 8),
    );
    assert_eq!(ok.status, 200);
    assert_eq!(ok.header("content-type"), Some("application/json"));
    let json = ok.json();
    assert_eq!(json["object"], "chat.completion");
    assert_eq!(json["model"], "mock-model");
    assert_eq!(json["choices"][0]["message"]["role"], "assistant");
    assert_eq!(json["choices"][0]["message"]["content"], "echo:hello");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        json["usage"],
        json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
    );
    let id = json["id"].as_str().unwrap().to_string();
    assert!(id.starts_with("chatcmpl-1700000000-"));

    // Request validation errors.
    let mut wrong_model = chat_body("hi", false, 4);
    wrong_model["model"] = json!("other");
    let r = post_json(server.addr, "/v1/chat/completions", &wrong_model);
    assert_eq!(r.status, 404);
    assert_eq!(r.json()["error"]["code"], "model_not_found");

    let mut empty_messages = chat_body("hi", false, 4);
    empty_messages["messages"] = json!([]);
    let r = post_json(server.addr, "/v1/chat/completions", &empty_messages);
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["code"], "invalid_request");

    let mut bad_role = chat_body("hi", false, 4);
    bad_role["messages"][0]["role"] = json!("tool");
    let r = post_json(server.addr, "/v1/chat/completions", &bad_role);
    assert_eq!(r.status, 400);

    let mut too_many = chat_body("hi", false, 17);
    too_many["max_tokens"] = json!(17);
    let r = post_json(server.addr, "/v1/chat/completions", &too_many);
    assert_eq!(r.status, 400);

    let mut zero_tokens = chat_body("hi", false, 4);
    zero_tokens["max_tokens"] = json!(0);
    let r = post_json(server.addr, "/v1/chat/completions", &zero_tokens);
    assert_eq!(r.status, 400);

    let r = http_request(
        server.addr,
        "POST",
        "/v1/chat/completions",
        &[("Content-Type", "application/json")],
        b"{not-json",
    );
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["code"], "invalid_json");

    // Stop sequence validation and acceptance (real stop buffering is unit/live tested).
    for bad_stop in [json!(123), json!(""), json!(["a", "b", "c", "d", "e"]), json!([1])] {
        let mut bad = chat_body("hi", false, 4);
        bad["stop"] = bad_stop;
        let r = post_json(server.addr, "/v1/chat/completions", &bad);
        assert_eq!(r.status, 400, "bad stop accepted");
        assert_eq!(r.json()["error"]["code"], "invalid_request");
    }
    let mut with_stop = chat_body("hi", false, 4);
    with_stop["stop"] = json!(["STOP", "\nUser:"]);
    let r = post_json(server.addr, "/v1/chat/completions", &with_stop);
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["choices"][0]["message"]["content"], "echo:hi");

    // Body cap (1024 bytes configured in TestServer).
    let big = vec![b'x'; 2048];
    let r = http_request(server.addr, "POST", "/v1/chat/completions", &[], &big);
    assert_eq!(r.status, 413);
    assert_eq!(r.json()["error"]["code"], "payload_too_large");

    // Unknown route/method, request-id validation.
    assert_eq!(get(server.addr, "/nope").status, 404);
    assert_eq!(get(server.addr, "/v1/chat/completions").status, 405);
    let mut bad_id = chat_body("hi", false, 4);
    bad_id["request_id"] = json!("bad id!");
    let r = post_json(server.addr, "/v1/chat/completions", &bad_id);
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["code"], "invalid_request_id");

    // Mismatched body/header request ids.
    let payload = serde_json::to_vec(&{
        let mut b = chat_body("hi", false, 4);
        b["request_id"] = json!("body-id");
        b
    })
    .unwrap();
    let r = http_request(
        server.addr,
        "POST",
        "/v1/chat/completions",
        &[("X-Request-Id", "header-id")],
        &payload,
    );
    assert_eq!(r.status, 400);

    // Worker errors map to HTTP errors, including before SSE headers.
    let r = post_json(
        server.addr,
        "/v1/chat/completions",
        &chat_body("context", false, 4),
    );
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["code"], "context_length_exceeded");
    let r = post_json(
        server.addr,
        "/v1/chat/completions",
        &chat_body("runtime", false, 4),
    );
    assert_eq!(r.status, 500);
    assert_eq!(r.json()["error"]["code"], "inference_error");
    let r = post_json(
        server.addr,
        "/v1/chat/completions",
        &chat_body("context", true, 4),
    );
    assert_eq!(r.status, 400);
    assert_eq!(r.header("content-type"), Some("application/json"));

    // Empty output still completes with zero delta usage.
    let r = post_json(
        server.addr,
        "/v1/chat/completions",
        &chat_body("empty", false, 4),
    );
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["choices"][0]["message"]["content"], "");
    assert_eq!(r.json()["usage"]["completion_tokens"], 0);

    // Reset invariants: every worker resets before and after each job.
    let final_status = get(server.addr, "/v1/status").json();
    let completed = final_status["counters"]["completed"].as_u64().unwrap();
    let errors = final_status["counters"]["errors"].as_u64().unwrap();
    assert_eq!(completed, 3); // valid + with_stop + empty
    assert_eq!(errors, 3); // context, runtime, streaming context
    assert_eq!(
        server.control.resets.load(Ordering::SeqCst) as u64,
        2 * final_status["counters"]["requests_total"].as_u64().unwrap()
    );
    assert_eq!(final_status["sessions"]["active"], 0);
    assert_eq!(final_status["sessions"]["queued"], 0);
    assert_eq!(final_status["sessions"]["idle"], 2);

    // Repeated identical request gives identical content (state was reset).
    let first = post_json(
        server.addr,
        "/v1/chat/completions",
        &chat_body("repeat", false, 4),
    )
    .json()["choices"][0]["message"]["content"]
        .clone();
    let second = post_json(
        server.addr,
        "/v1/chat/completions",
        &chat_body("repeat", false, 4),
    )
    .json()["choices"][0]["message"]["content"]
        .clone();
    assert_eq!(first, second);
    server.stop();
}

#[test]
fn queue_limits_concurrency_memory_and_queued_cancel() {
    let mut server = TestServer::start(2, 1, 8);
    server.gate.close();
    let addr = server.addr;
    let mut handles = Vec::new();
    // Start two active requests first and wait until both workers are blocked
    // inside them, so the third request is deterministically the queued one.
    for (id, content) in [("req-a", "block"), ("req-b", "block")] {
        let handle = thread::spawn(move || {
            let mut body = chat_body(content, false, 4);
            body["request_id"] = json!(id);
            post_json(addr, "/v1/chat/completions", &body)
        });
        handles.push(handle);
    }
    wait_until(
        || server.control.active.load(Ordering::SeqCst) == 2,
        "two active workers",
    );
    {
        let handle = thread::spawn(move || {
            let mut body = chat_body("block", false, 4);
            body["request_id"] = json!("req-c");
            post_json(addr, "/v1/chat/completions", &body)
        });
        handles.push(handle);
    }
    wait_until(
        || get(addr, "/v1/status").json()["sessions"]["queued"] == 1,
        "one queued request",
    );
    let status = get(addr, "/v1/status").json();
    assert_eq!(status["sessions"]["active"], 2);
    assert_eq!(status["sessions"]["queued"], 1);
    assert_eq!(status["sessions"]["idle"], 0);
    assert_eq!(status["memory"]["session_memory_total_bytes"], 4096);

    // Fourth request exceeds max_sessions(2) + max_queue(1) -> 429.
    let mut busy = chat_body("hello", false, 4);
    busy["request_id"] = json!("req-busy");
    let r = post_json(addr, "/v1/chat/completions", &busy);
    assert_eq!(r.status, 429);
    assert_eq!(r.json()["error"]["code"], "server_busy");
    assert_eq!(
        get(addr, "/v1/status").json()["counters"]["rejected_busy"],
        1
    );

    // Duplicate in-flight request id -> 409.
    let mut dup = chat_body("hello", false, 4);
    dup["request_id"] = json!("req-a");
    let r = post_json(addr, "/v1/chat/completions", &dup);
    assert_eq!(r.status, 409);
    assert_eq!(r.json()["error"]["code"], "duplicate_request_id");

    // Cancel the queued request before it starts.
    let cancel = post_json(addr, "/v1/requests/req-c/cancel", &json!({}));
    assert_eq!(cancel.status, 200);
    assert_eq!(cancel.json(), json!({"id": "req-c", "cancelled": true}));

    // Release the gate; active requests finish and queued cancelled request returns.
    server.gate.release();
    let mut bodies = Vec::new();
    for handle in handles {
        let resp = handle.join().unwrap();
        assert_eq!(resp.status, 200);
        bodies.push(resp.json());
    }
    let by_id: std::collections::HashMap<&str, &Value> = bodies
        .iter()
        .map(|b| (b["id"].as_str().unwrap(), b))
        .collect();
    assert_eq!(
        by_id["req-a"]["choices"][0]["message"]["content"],
        "firstsecond"
    );
    assert_eq!(
        by_id["req-b"]["choices"][0]["message"]["content"],
        "firstsecond"
    );
    assert_eq!(by_id["req-c"]["choices"][0]["finish_reason"], "cancelled");
    assert_eq!(by_id["req-c"]["choices"][0]["message"]["content"], "");
    assert_eq!(by_id["req-c"]["usage"]["completion_tokens"], 0);

    let status = get(addr, "/v1/status").json();
    assert_eq!(status["sessions"]["active"], 0);
    assert_eq!(status["sessions"]["queued"], 0);
    assert_eq!(status["sessions"]["idle"], 2);
    assert_eq!(status["counters"]["completed"], 2);
    assert_eq!(status["counters"]["cancelled"], 1);
    assert_eq!(status["counters"]["cancel_requests"], 1);
    // Concurrency never exceeded the configured two workers.
    assert_eq!(server.control.max_active.load(Ordering::SeqCst), 2);
    // Every accepted job resets the worker before and after (3 jobs * 2).
    assert_eq!(server.control.resets.load(Ordering::SeqCst), 6);

    // Unknown/completed cancel returns 404.
    let r = post_json(addr, "/v1/requests/req-c/cancel", &json!({}));
    assert_eq!(r.status, 404);
    assert_eq!(r.json()["error"]["code"], "request_not_found");
    server.stop();
}

#[test]
fn streaming_cancellation_and_sse_protocol() {
    let mut server = TestServer::start(1, 1, 8);
    let addr = server.addr;

    // Normal SSE stream (two deltas + final chunk + [DONE]).
    let body = chat_body("world", true, 4);
    let (mut reader, status, headers) = open_sse(addr, &body);
    assert_eq!(status, 200);
    let content_type = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| v.as_str());
    assert_eq!(content_type, Some("text/event-stream; charset=utf-8"));
    let first: Value = serde_json::from_str(&read_sse_event(&mut reader).unwrap()).unwrap();
    assert_eq!(first["object"], "chat.completion.chunk");
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(first["choices"][0]["delta"]["content"], "echo:");
    let second: Value = serde_json::from_str(&read_sse_event(&mut reader).unwrap()).unwrap();
    assert_eq!(second["choices"][0]["delta"]["content"], "world");
    assert_eq!(second["choices"][0]["finish_reason"], Value::Null);
    let final_chunk: Value = serde_json::from_str(&read_sse_event(&mut reader).unwrap()).unwrap();
    assert_eq!(final_chunk["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        final_chunk["usage"],
        json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
    );
    assert_eq!(read_sse_event(&mut reader).as_deref(), Some("[DONE]"));
    assert_eq!(read_sse_event(&mut reader), None);

    // Explicit cancel of an active streaming request.
    server.gate.close();
    let mut body = chat_body("block", true, 4);
    body["request_id"] = json!("cancel-me");
    let (mut reader, status, headers) = open_sse(addr, &body);
    assert_eq!(status, 200);
    assert!(headers
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("x-request-id") && v == "cancel-me"));
    let first: Value = serde_json::from_str(&read_sse_event(&mut reader).unwrap()).unwrap();
    assert_eq!(first["choices"][0]["delta"]["content"], "first");
    wait_until(
        || server.control.active.load(Ordering::SeqCst) == 1,
        "active streaming worker",
    );
    let cancel = post_json(addr, "/v1/requests/cancel-me/cancel", &json!({}));
    assert_eq!(cancel.status, 200);
    assert_eq!(cancel.json()["cancelled"], true);
    let final_chunk: Value = serde_json::from_str(&read_sse_event(&mut reader).unwrap()).unwrap();
    assert_eq!(final_chunk["choices"][0]["finish_reason"], "cancelled");
    assert_eq!(
        final_chunk["usage"],
        json!({"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4})
    );
    assert_eq!(read_sse_event(&mut reader).as_deref(), Some("[DONE]"));
    assert_eq!(read_sse_event(&mut reader), None);

    let status = get(addr, "/v1/status").json();
    assert_eq!(status["counters"]["completed"], 1);
    assert_eq!(status["counters"]["cancelled"], 1);
    assert_eq!(status["counters"]["cancel_requests"], 1);
    assert_eq!(server.control.resets.load(Ordering::SeqCst), 4);
    assert_eq!(status["sessions"]["active"], 0);
    assert_eq!(status["sessions"]["queued"], 0);
    server.stop();
}

#[test]
fn response_format_validation_and_grammar_wiring() {
    let mut server = TestServer::start(1, 1, 8);
    let addr = server.addr;

    // Invalid or unsupported response_format values are HTTP 400.
    let bad_formats = [
        json!("json_object"),
        json!({}),
        json!({"type": 1}),
        json!({"type": "xml"}),
        json!({"type": "json_schema"}),
        json!({"type": "json_schema", "json_schema": {}}),
        json!({"type": "json_schema", "json_schema": {"schema": {"$ref": "#/x"}}}),
        json!({"type": "json_schema", "schema": {"anyOf": []}}),
    ];
    for bad in bad_formats {
        let mut body = chat_body("grammar", false, 4);
        body["response_format"] = bad.clone();
        let r = post_json(addr, "/v1/chat/completions", &body);
        assert_eq!(r.status, 400, "bad response_format accepted: {bad}");
        assert_eq!(r.json()["error"]["code"], "invalid_request");
    }

    // json_object attaches a GrammarSpec to the worker request.
    let mut body = chat_body("grammar", false, 4);
    body["response_format"] = json!({"type": "json_object"});
    let r = post_json(addr, "/v1/chat/completions", &body);
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["choices"][0]["message"]["content"], "echo:grammar:set");

    // Nested and flat json_schema forms are accepted.
    for format in [
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {"kind": {"type": "string", "enum": ["cat", "dog"]}},
                    "required": ["kind"]
                }
            }
        }),
        json!({
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {"kind": {"type": "string", "enum": ["cat", "dog"]}},
                "required": ["kind"]
            }
        }),
    ] {
        let mut body = chat_body("grammar", false, 4);
        body["response_format"] = format;
        let r = post_json(addr, "/v1/chat/completions", &body);
        assert_eq!(r.status, 200);
        assert_eq!(r.json()["choices"][0]["message"]["content"], "echo:grammar:set");
    }

    // type "text" (or an absent/null response_format) leaves generation unconstrained.
    for format in [Some(json!({"type": "text"})), None, Some(Value::Null)] {
        let mut body = chat_body("grammar", false, 4);
        if let Some(v) = format {
            body["response_format"] = v;
        }
        let r = post_json(addr, "/v1/chat/completions", &body);
        assert_eq!(r.status, 200);
        assert_eq!(
            r.json()["choices"][0]["message"]["content"],
            "echo:grammar:unset"
        );
    }
    server.stop();
}

#[test]
fn continuous_batching_falls_back_to_run_chat_for_legacy_workers() {
    let mut server = TestServer::start_with_mode(1, 1, 8, true);
    let status = get(server.addr, "/v1/status").json();
    assert_eq!(status["continuous_batching"], true);
    let r = post_json(
        server.addr,
        "/v1/chat/completions",
        &chat_body("hello", false, 4),
    );
    assert_eq!(r.status, 200);
    assert_eq!(
        r.json()["choices"][0]["message"]["content"],
        "echo:hello"
    );
    // Default begin()/step() reported Unsupported; run_chat handled the job,
    // with the usual before/after resets.
    assert_eq!(server.control.resets.load(Ordering::SeqCst), 2);
    let status = get(server.addr, "/v1/status").json();
    assert_eq!(status["counters"]["completed"], 1);
    assert_eq!(status["sessions"]["active"], 0);
    assert_eq!(status["sessions"]["idle"], 1);
    server.stop();
}

struct SteppingControl {
    log: Mutex<Vec<(String, usize)>>,
    steps: AtomicUsize,
    resets: AtomicUsize,
    cancelled: AtomicUsize,
    step_delay: Duration,
}

struct StepSession {
    tag: String,
    idx: usize,
    max_tokens: usize,
    prompt_tokens: usize,
}

struct SteppingWorker {
    control: Arc<SteppingControl>,
    generation: usize,
    session: Option<StepSession>,
}

impl SessionWorker for SteppingWorker {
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
        if self.generation != 0 {
            return Err(WorkerError::Runtime(
                "stepping worker state leaked across requests".into(),
            ));
        }
        let tag = request
            .messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default();
        if tag == "context" {
            return Err(WorkerError::ContextLength(
                "stepping mock context exceeded".into(),
            ));
        }
        if cancel.load(Ordering::Relaxed) {
            self.control.cancelled.fetch_add(1, Ordering::SeqCst);
            return Ok(Some(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens: 3,
                completion_tokens: 0,
            }));
        }
        self.generation = 1;
        self.session = Some(StepSession {
            tag,
            idx: 0,
            max_tokens: request.max_tokens,
            prompt_tokens: 3,
        });
        Ok(None)
    }

    fn step(
        &mut self,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(String) -> bool,
    ) -> Result<StepResult, WorkerError> {
        let Some(session) = self.session.as_mut() else {
            return Err(WorkerError::Runtime("step called without begin".into()));
        };
        thread::sleep(self.control.step_delay);
        let prompt_tokens = session.prompt_tokens;
        if cancel.load(Ordering::Relaxed) {
            let completion_tokens = session.idx;
            self.control.cancelled.fetch_add(1, Ordering::SeqCst);
            self.session = None;
            return Ok(StepResult::Finished(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens,
                completion_tokens,
            }));
        }
        let text = format!("{}{},", session.tag, session.idx);
        if !emit(text) {
            let completion_tokens = session.idx;
            self.control.cancelled.fetch_add(1, Ordering::SeqCst);
            self.session = None;
            return Ok(StepResult::Finished(ChatOutcome {
                finish_reason: FinishReason::Cancelled,
                prompt_tokens,
                completion_tokens,
            }));
        }
        self.control
            .log
            .lock()
            .unwrap()
            .push((session.tag.clone(), session.idx));
        self.control.steps.fetch_add(1, Ordering::SeqCst);
        session.idx += 1;
        if session.idx >= session.max_tokens {
            let completion_tokens = session.idx;
            self.session = None;
            return Ok(StepResult::Finished(ChatOutcome {
                finish_reason: FinishReason::Stop,
                prompt_tokens,
                completion_tokens,
            }));
        }
        Ok(StepResult::Pending)
    }

    fn reset(&mut self) {
        self.generation = 0;
        self.session = None;
        self.control.resets.fetch_add(1, Ordering::SeqCst);
    }

    fn memory_bytes(&self) -> usize {
        1024
    }
}

struct SteppingServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<std::io::Result<()>>>,
    control: Arc<SteppingControl>,
}

impl SteppingServer {
    fn start(
        max_sessions: usize,
        max_queue: usize,
        max_tokens_limit: usize,
        step_delay_ms: u64,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let control = Arc::new(SteppingControl {
            log: Mutex::new(Vec::new()),
            steps: AtomicUsize::new(0),
            resets: AtomicUsize::new(0),
            cancelled: AtomicUsize::new(0),
            step_delay: Duration::from_millis(step_delay_ms),
        });
        let workers: Vec<Box<dyn SessionWorker>> = (0..max_sessions)
            .map(|_| {
                Box::new(SteppingWorker {
                    control: Arc::clone(&control),
                    generation: 0,
                    session: None,
                }) as Box<dyn SessionWorker>
            })
            .collect();
        let mut config = ServerConfig::new("mock-model", max_sessions, 64);
        config.max_queue = max_queue;
        config.max_tokens_limit = max_tokens_limit;
        config.max_body_bytes = 1024;
        config.model_bytes = 10_000;
        config.created = 1_700_000_000;
        config.continuous_batching = true;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);
        let handle =
            thread::spawn(move || serve_workers(listener, config, workers, shutdown_thread));
        Self {
            addr,
            shutdown,
            handle: Some(handle),
            control,
        }
    }

    fn log_has(&self, tag: &str, idx: usize) -> bool {
        self.control
            .log
            .lock()
            .unwrap()
            .iter()
            .any(|(t, i)| t == tag && *i == idx)
    }

    fn log_snapshot(&self) -> Vec<(String, usize)> {
        self.control.log.lock().unwrap().clone()
    }

    fn stop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.shutdown.store(true, Ordering::SeqCst);
            handle.join().unwrap().unwrap();
        }
    }
}

impl Drop for SteppingServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn job_body(tag: &str, max_tokens: usize) -> Value {
    let mut body = chat_body(tag, false, max_tokens);
    body["request_id"] = json!(format!("job-{tag}"));
    body
}

#[test]
fn continuous_batching_round_robin_interleaves_active_jobs() {
    let mut server = SteppingServer::start(2, 2, 16, 40);
    let addr = server.addr;
    let status = get(addr, "/v1/status").json();
    assert_eq!(status["continuous_batching"], true);
    assert_eq!(status["sessions"]["idle"], 2);

    let a = thread::spawn(move || post_json(addr, "/v1/chat/completions", &job_body("A", 6)));
    wait_until(|| server.log_has("A", 0), "first step of job A");
    let b = thread::spawn(move || post_json(addr, "/v1/chat/completions", &job_body("B", 2)));
    let ra = a.join().unwrap();
    let rb = b.join().unwrap();
    assert_eq!(ra.status, 200);
    assert_eq!(rb.status, 200);
    let ja = ra.json();
    let jb = rb.json();
    assert_eq!(ja["choices"][0]["message"]["content"], "A0,A1,A2,A3,A4,A5,");
    assert_eq!(jb["choices"][0]["message"]["content"], "B0,B1,");
    assert_eq!(ja["usage"]["completion_tokens"], 6);
    assert_eq!(jb["usage"]["completion_tokens"], 2);

    // Interleaving: B was admitted mid-generation and stepped between A's
    // steps (never one whole request before the other).
    let log = server.log_snapshot();
    let first_b = log
        .iter()
        .position(|(t, _)| t == "B")
        .expect("job B stepped");
    let last_a = log
        .iter()
        .rposition(|(t, _)| t == "A")
        .expect("job A stepped");
    assert!(log[..first_b].iter().any(|(t, _)| t == "A"));
    assert!(
        first_b < last_a,
        "job B must step before job A finishes: {log:?}"
    );
    assert_eq!(log.len(), 8, "one step per token: {log:?}");
    assert_eq!(server.control.steps.load(Ordering::SeqCst), 8);
    // Reset before and after each of the two jobs.
    assert_eq!(server.control.resets.load(Ordering::SeqCst), 4);

    let status = get(addr, "/v1/status").json();
    assert_eq!(status["counters"]["completed"], 2);
    assert_eq!(status["counters"]["errors"], 0);
    assert_eq!(status["sessions"]["active"], 0);
    assert_eq!(status["sessions"]["queued"], 0);
    assert_eq!(status["sessions"]["idle"], 2);
    server.stop();
}

#[test]
fn continuous_batching_admits_queued_job_into_freed_slot_between_steps() {
    let mut server = SteppingServer::start(2, 1, 16, 40);
    let addr = server.addr;
    let a = thread::spawn(move || post_json(addr, "/v1/chat/completions", &job_body("A", 6)));
    wait_until(|| server.log_has("A", 0), "first step of job A");
    // One free slot, max_queue 1: one of B/C runs in the free slot, the other
    // waits queued and must be admitted between steps while A is still active.
    let b = thread::spawn(move || post_json(addr, "/v1/chat/completions", &job_body("B", 1)));
    let c = thread::spawn(move || post_json(addr, "/v1/chat/completions", &job_body("C", 1)));
    let ra = a.join().unwrap();
    let rb = b.join().unwrap();
    let rc = c.join().unwrap();
    assert_eq!(ra.status, 200);
    assert_eq!(rb.status, 200);
    assert_eq!(rc.status, 200);
    assert_eq!(ra.json()["choices"][0]["message"]["content"], "A0,A1,A2,A3,A4,A5,");
    let b_content = rb.json()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    let c_content = rc.json()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(b_content == "B0," || b_content == "C0,");
    assert_eq!(b_content.len(), 3);
    assert_eq!(c_content.len(), 3);
    assert_ne!(b_content, c_content);

    let log = server.log_snapshot();
    let first_b = log.iter().position(|(t, _)| t == "B").expect("B stepped");
    let first_c = log.iter().position(|(t, _)| t == "C").expect("C stepped");
    let last_a = log
        .iter()
        .rposition(|(t, _)| t == "A")
        .expect("job A stepped");
    assert!(
        first_b < last_a && first_c < last_a,
        "queued job must be admitted between steps while A is still active: {log:?}"
    );
    assert_eq!(server.control.resets.load(Ordering::SeqCst), 6);
    let status = get(addr, "/v1/status").json();
    assert_eq!(status["counters"]["completed"], 3);
    assert_eq!(status["sessions"]["active"], 0);
    assert_eq!(status["sessions"]["queued"], 0);
    server.stop();
}

#[test]
fn continuous_batching_cancel_queued_admission_and_inflight_cleanup() {
    let mut server = SteppingServer::start(1, 1, 16, 30);
    let addr = server.addr;
    let a = thread::spawn(move || post_json(addr, "/v1/chat/completions", &job_body("A", 12)));
    wait_until(|| server.log_has("A", 0), "first step of job A");
    let b = thread::spawn(move || post_json(addr, "/v1/chat/completions", &job_body("B", 4)));
    wait_until(
        || get(addr, "/v1/status").json()["sessions"]["queued"] == 1,
        "one queued job",
    );
    // Queue is full (max_queue 1, one active session): another job is 429.
    let busy = post_json(addr, "/v1/chat/completions", &job_body("X", 2));
    assert_eq!(busy.status, 429);
    assert_eq!(busy.json()["error"]["code"], "server_busy");
    // Duplicate in-flight id while active -> 409.
    let dup = post_json(addr, "/v1/chat/completions", &job_body("A", 2));
    assert_eq!(dup.status, 409);
    assert_eq!(dup.json()["error"]["code"], "duplicate_request_id");
    // Cancel the active job mid-generation.
    let cancel = post_json(addr, "/v1/requests/job-A/cancel", &json!({}));
    assert_eq!(cancel.status, 200);
    assert_eq!(cancel.json(), json!({"id": "job-A", "cancelled": true}));
    let ra = a.join().unwrap();
    assert_eq!(ra.status, 200);
    let ja = ra.json();
    assert_eq!(ja["choices"][0]["finish_reason"], "cancelled");
    let content = ja["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(content.starts_with("A0,"), "partial content: {content:?}");
    assert!(ja["usage"]["completion_tokens"].as_u64().unwrap() < 12);
    // The queued job was admitted into the freed slot between steps.
    let rb = b.join().unwrap();
    assert_eq!(rb.status, 200);
    assert_eq!(
        rb.json()["choices"][0]["message"]["content"],
        "B0,B1,B2,B3,"
    );
    let status = get(addr, "/v1/status").json();
    assert_eq!(status["counters"]["completed"], 1);
    assert_eq!(status["counters"]["cancelled"], 1);
    assert_eq!(status["counters"]["cancel_requests"], 1);
    assert_eq!(status["counters"]["rejected_busy"], 1);
    assert_eq!(status["sessions"]["active"], 0);
    assert_eq!(status["sessions"]["queued"], 0);
    assert_eq!(status["sessions"]["idle"], 1);
    // Finished requests are removed from in_flight: cancel now 404s.
    let again = post_json(addr, "/v1/requests/job-A/cancel", &json!({}));
    assert_eq!(again.status, 404);
    assert_eq!(again.json()["error"]["code"], "request_not_found");
    // Resets: 3 accepted jobs (A, B, X rejected before admission) -> A and B.
    assert_eq!(server.control.resets.load(Ordering::SeqCst), 4);
    server.stop();
}
