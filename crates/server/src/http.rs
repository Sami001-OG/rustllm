//! Minimal HTTP/1.1 request reader and JSON/SSE response writer (std only).
//! One request per connection (`Connection: close`), no chunked request bodies.

use serde_json::Value;
use std::io::{self, Read, Write};
use std::net::TcpStream;

const MAX_HEADER_BYTES: usize = 32 * 1024;

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug)]
pub struct HttpError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
}

impl HttpError {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// Read one HTTP request with bounded header/body sizes.
pub fn read_request(
    stream: &mut TcpStream,
    max_body_bytes: usize,
) -> Result<HttpRequest, HttpError> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(HttpError::new(
                431,
                "headers_too_large",
                "request headers exceed limit",
            ));
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err(HttpError::new(
                    400,
                    "incomplete_request",
                    "connection closed before request headers completed",
                ))
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                return Err(HttpError::new(
                    408,
                    "request_timeout",
                    "timed out reading request",
                ))
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(HttpError::new(
                    400,
                    "read_error",
                    format!("failed to read request: {e}"),
                ))
            }
        }
    };
    let head = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| HttpError::new(400, "invalid_http", "request headers are not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpError::new(400, "invalid_http", "missing request line"))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpError::new(400, "invalid_http", "missing method"))?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| HttpError::new(400, "invalid_http", "missing request target"))?;
    let version = parts
        .next()
        .ok_or_else(|| HttpError::new(400, "invalid_http", "missing HTTP version"))?;
    if parts.next().is_some() || !version.starts_with("HTTP/1.") {
        return Err(HttpError::new(
            400,
            "invalid_http",
            "malformed request line",
        ));
    }
    let path = target.split('?').next().unwrap_or(target).to_string();
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| HttpError::new(400, "invalid_http", "malformed header line"))?;
        headers.push((name.trim().to_string(), value.trim().to_string()));
    }
    if headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && !v.eq_ignore_ascii_case("identity")
    }) {
        return Err(HttpError::new(
            501,
            "chunked_not_supported",
            "Transfer-Encoding is not supported; send Content-Length",
        ));
    }
    let content_length = match headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
    {
        Some((_, v)) => v
            .parse::<usize>()
            .map_err(|_| HttpError::new(400, "invalid_content_length", "invalid Content-Length"))?,
        None => 0,
    };
    if content_length > max_body_bytes {
        // Drain a bounded prefix of the rejected body before closing so a
        // normal client can finish writing and read the 413 response instead
        // of seeing a TCP reset from unread socket data.
        let drain = content_length
            .min(1024 * 1024)
            .saturating_sub(buf.len().saturating_sub(header_end + 4));
        let mut left = drain;
        let mut scratch = [0u8; 1024];
        while left > 0 {
            let want = left.min(scratch.len());
            match stream.read(&mut scratch[..want]) {
                Ok(0) => break,
                Ok(n) => left -= n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        return Err(HttpError::new(
            413,
            "payload_too_large",
            format!("request body {content_length} exceeds limit {max_body_bytes}"),
        ));
    }
    let body_start = header_end + 4;
    let mut body = Vec::with_capacity(content_length);
    body.extend_from_slice(&buf[body_start..]);
    if body.len() > content_length {
        body.truncate(content_length);
    }
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let want = remaining.min(chunk.len());
        match stream.read(&mut chunk[..want]) {
            Ok(0) => {
                return Err(HttpError::new(
                    400,
                    "incomplete_body",
                    "connection closed before request body completed",
                ))
            }
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                return Err(HttpError::new(
                    408,
                    "request_timeout",
                    "timed out reading body",
                ))
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(HttpError::new(
                    400,
                    "read_error",
                    format!("failed to read body: {e}"),
                ))
            }
        }
    }
    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn status_and_len(status: u16, body: &[u8], content_type: &str, extra: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(256 + body.len());
    out.extend_from_slice(
        format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            status,
            reason_phrase(status),
            content_type,
            body.len()
        )
        .as_bytes(),
    );
    for (k, v) in extra {
        out.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    out.extend_from_slice(b"\r\n");
    out.extend_from_slice(body);
    out
}

pub fn error_json(error: &HttpError) -> Value {
    serde_json::json!({
        "error": {
            "message": error.message,
            "type": if error.status >= 500 { "server_error" } else { "invalid_request_error" },
            "code": error.code,
        }
    })
}

pub fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    value: &Value,
    extra_headers: &[(&str, &str)],
) -> io::Result<()> {
    let body =
        serde_json::to_vec(value).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let response = status_and_len(status, &body, "application/json", extra_headers);
    stream.write_all(&response)?;
    stream.flush()
}

pub fn write_error_response(
    stream: &mut TcpStream,
    error: &HttpError,
    extra_headers: &[(&str, &str)],
) -> io::Result<()> {
    write_json_response(stream, error.status, &error_json(error), extra_headers)
}

pub fn write_sse_headers(stream: &mut TcpStream, request_id: &str) -> io::Result<()> {
    let headers = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Request-Id: {request_id}\r\nX-Accel-Buffering: no\r\n\r\n"
    );
    stream.write_all(headers.as_bytes())?;
    stream.flush()
}

pub fn write_sse_data(stream: &mut TcpStream, value: &Value) -> io::Result<()> {
    let body =
        serde_json::to_string(value).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    stream.write_all(b"data: ")?;
    stream.write_all(body.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

pub fn write_sse_done(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}
