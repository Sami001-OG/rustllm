//! Localhost HTTP tests for the optional API server using deterministic mock
//! session workers (no model file/network required).

use rustllm_server::{
    serve_workers, ChatOutcome, ChatRequest, FinishReason, ServerConfig, SessionWorker, WorkerError,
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
