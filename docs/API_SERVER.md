# R02: Optional localhost API server

Status: **R02 complete — separate opt-in crate/binary `rustllm-server` implements a localhost-only OpenAI-compatible API with model listing, chat completions (JSON and SSE streaming), request cancellation, bounded session/queue limits, per-request state reset, and status memory accounting. The default CPU CLI has no dependency on the server crate or `serde_json`.**

This is not a production hardened public server: it binds loopback addresses only, has no authentication/TLS, and does not claim Qwen4 generation support (Qwen4 remains I02/I03 blocked; the generic CPU engine path is used for supported GGUF architectures).

## Location and dependency isolation

- Crate: `crates/server` (`rustllm-server` library and `rustllm-server` binary), workspace member.
- Runtime dependencies: `rustllm-core`, `rustllm-kernels`, `rustllm-tokenizer`, and `serde_json` (JSON parsing/serialization inside the server crate only).
- `cargo tree --locked -p rustllm-cli` shows **no** `rustllm-server` or `serde_json` dependency; the default CLI binary/size is unchanged.
- Default CLI build/size and workspace checks are recorded in `docs/PROGRESS.md`.

## Running

```sh
cargo build --locked --release -p rustllm-server --bin rustllm-server
./target/release/rustllm-server \
  --model models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  --model-id qwen2.5-0.5b \
  --host 127.0.0.1 --port 8080 \
  --max-sessions 2 --max-queue 1 \
  --ctx-size 512 --max-tokens 64 \
  --threads 1
```

Options:

| Option | Meaning |
|---|---|
| `--model <PATH>` | GGUF model to serve (required; loaded with `RepackMode::Off`, zero-copy views) |
| `--host <HOST>` | loopback host only: `localhost`, `127.0.0.1`, or another loopback IP; non-loopback addresses are refused |
| `--port <PORT>` | TCP port (`0` selects an ephemeral port; default 8080) |
| `--model-id <ID>` | API model id (default: GGUF `general.name`, else file stem; pass an explicit simple id for clients) |
| `--max-sessions <N>` | fixed worker/session pool size (default 1; each session owns its own `Engine` KV cache + scratch) |
| `--max-queue <N>` | maximum waiting requests beyond the `max_sessions` active ones (default 8) |
| `--ctx-size <N>` | per-session context length (default `min(2048, model n_ctx_train)`; must be `<= n_ctx_train`) |
| `--max-tokens <N>` | server cap on request `max_tokens` (default 256; must be `<= ctx-size`) |
| `--threads <N>` | engine threads per session (default 1; total engine threads = `max_sessions * threads`) |
| `--prefill-batch <N>` | prefill batch per session, 1..=128 (default 32) |
| `--moe-cache-mb <N>` | per-session MoE hot-cache budget in MiB (default 0) |
| `--max-body-bytes <N>` | HTTP request body cap (default 1 MiB; max 16 MiB) |
| `--continuous-batching` | enable the single-threaded round-robin step scheduler (`begin`/`step`) instead of one blocking thread per session; off by default |

## HTTP API

| Endpoint | Behavior |
|---|---|
| `GET /health` | `200 {"status":"ok","model":"<id>"}` |
| `GET /v1/models` | OpenAI-style list with `id`, `object`, `created`, `owned_by`, `context_length`, `max_output_tokens`, `max_sessions`, `max_queue` |
| `GET /v1/status` | `continuous_batching` (bool), configured limits, `sessions {total,idle,active,queued}`, configured memory summary, and request/token/cancel counters |
| `POST /v1/chat/completions` | OpenAI-style chat completion; `stream:false` returns `chat.completion` JSON, `stream:true` returns SSE `chat.completion.chunk` events ending in `data: [DONE]` |
| `POST /v1/requests/{request_id}/cancel` | marks an in-flight (active or queued) request cancelled; `200 {"id":..., "cancelled":true}` or `404 request_not_found` |

One request is handled per connection (`Connection: close`, `Content-Length` bodies only; chunked request bodies return `501`). Responses include `X-Request-Id`; streaming responses also include it in headers and each chunk.

### Chat completions request

Required/known fields (unknown fields are ignored for OpenAI client compatibility):

- `model`: must equal the served id, else `404 model_not_found`.
- `messages`: 1..=256 objects with `role` in `system|user|assistant` and string `content`.
- `max_tokens` (alias `max_completion_tokens` if `max_tokens` absent): default `min(128, max_tokens_limit)`; must be `1..=max_tokens_limit`.
- `stream`: boolean, default `false`.
- Optional sampling: `temperature` (>=0, default 0 greedy), `top_k` (default 40), `top_p` in `(0,1]` default 0.95, `min_p` in `[0,1]` default 0, `repeat_penalty` >0 default 1.0, `repeat_last_n` default 64, `presence_penalty` default 0, `frequency_penalty` default 0, `seed` default 42.
- Optional `stop`: a string or up to 4 strings (each 1..=256 bytes). Stop strings are matched across token boundaries, withheld from emitted content, and terminate generation with `finish_reason:"stop"`. `completion_tokens` counts generated tokens up to and including the token that completed the stop match.
- Optional `response_format`: `{"type":"text"}` (or null/absent, no constraint), `{"type":"json_object"}`, or `{"type":"json_schema","json_schema":{"schema":{...}}}` (the flat `{"type":"json_schema","schema":{...}}` form is also accepted). Any other type/non-object or an invalid/unsupported schema returns `400 invalid_request`. See **Structured output** below.
- Optional `request_id` (1..=64 chars from ASCII alphanumerics plus `-_.:`) or `X-Request-Id` header for cancellation addressing. If both are present they must agree. Otherwise the server generates `chatcmpl-<created>-<n>`; duplicate in-flight ids return `409 duplicate_request_id`.

Prompt formatting uses the existing ChatML (`<|im_start|>`) and Llama-3 (`<|start_header_id|>`) conventions, with the same default Qwen/SmolLM system prompt behavior as the CLI/mobile helper; other tokenizers fall back to a simple role/content transcript. Generation stops on tokenizer EOS ids or the requested `max_tokens`; special tokens are not emitted as content. Streaming text uses `Tokenizer::decode_valid_prefix` so multi-byte UTF-8 sequences are emitted only when complete. A trailing suffix that could be a prefix of a configured stop string is held back until the next token decides whether it is a stop match or normal text; a non-matching tail is flushed before the final event. Tool/function calling, vision/multi-part content, and logprobs are not implemented.

### Structured output (`response_format`)

`response_format` is parsed into a `GrammarSpec` on `ChatRequest.grammar` and enforced by the real worker from the first sampled token:

- Supported JSON-Schema subset: `type` `object|array|string|integer|number|boolean|null`, string `enum`, string/number/bool/null `const`, `properties`, `required`, `additionalProperties: false` (duplicate object keys are rejected and a comma is only accepted when another property can still legally follow), `items`; object/array inferred from `properties`/`items` when `type` is absent. `$ref`, `allOf`, `anyOf`, `oneOf`, `not` are rejected at parse time (400); other keywords (`format`, `minLength`, ...) are parsed but **not enforced** (documented subset).
- Before every sample, logits are masked to `-inf` for tokens whose cached decoded text the automaton rejects. Special tokens are masked; EOS ids stay masked until the automaton is complete, after which only whitespace tokens and EOS are allowed. Committed non-special token text is fed into the automaton state after each accepted token.
- Per-token candidate text is a lossy single-token UTF-8 decode cached once per worker (vocab-sized `Vec<Option<String>>`, accounted in `memory_bytes`). A multi-byte UTF-8 character split across byte tokens is seen as U+FFFD and rejected, so constrained output is effectively restricted to tokens whose own text is valid UTF-8.
- **All-masked dead-end fallback:** if no token at all is accepted in a state (e.g. the automaton expects a character no token text can start), the logits are left unmasked and one token is sampled unconstrained; feeding its text then fails, which turns grammar masking off for the rest of that request. The JSON guarantee therefore holds only when no dead-end occurs; the fallback is documented and unit tested (`grammar_mask_dead_end_fallback_leaves_logits_untouched`).
- Grammar probing allocates (state clones per candidate token); the server makes no zero-allocation claim for constrained decoding.

### Success response shapes

Non-streaming:

```json
{
  "id": "smoke-one",
  "object": "chat.completion",
  "created": 1700000000,
  "model": "qwen2.5-0.5b",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 36, "completion_tokens": 8, "total_tokens": 44}
}
```

`finish_reason` is `stop` (EOS), `length` (`max_tokens` or session context reached), or `cancelled` (explicit cancel or streaming write failure). A cancelled request still returns/flushes the partial content and actual completion-token count with `finish_reason:"cancelled"`.

Streaming (`text/event-stream; charset=utf-8`):

- first content event: delta `{"role":"assistant","content":"..."}`;
- subsequent content events: delta `{"content":"..."}`;
- final chunk: `delta:{}`, `finish_reason`, and top-level `usage`;
- terminator: `data: [DONE]`.

If a worker rejects a streaming request before the first event (for example `ContextLength` or invalid prompt), the server returns a normal HTTP JSON error rather than committing SSE headers. Runtime errors after streaming starts are sent as an SSE `data: {"error":...}` event followed by `[DONE]`.

Errors use `{"error":{"message":..., "type":..., "code":...}}` with statuses `400` (validation/JSON/context), `404` (model/route/request), `405` (method), `409` (duplicate id), `413` (body cap), `429` (`server_busy`), `500` (`inference_error`), `501` (chunked request bodies).

### Continuous batching (`continuous_batching` / `--continuous-batching`)

`ServerConfig.continuous_batching` (default `false`, CLI `--continuous-batching`, reported in `/v1/status`) switches the pool from one blocking thread per worker (`run_chat`) to a single-threaded scheduler that owns all workers:

- `SessionWorker` gained default `begin(request, cancel)` and `step(cancel, emit)` methods that return `WorkerError::Unsupported` (mapped to `501 unsupported`). `RealSessionWorker` implements them by splitting `run_chat` into `begin` (validation, prompt, prefill, first sample) and `step` (process the current token, then decode+sample the next one); `run_chat` now loops over them, preserving the exact previous stop-string, grammar, cancellation and usage behavior. A legacy worker without `begin`/`step` falls back to a synchronous `run_chat` call inside the scheduler.
- The scheduler admits queued jobs into free slots between steps, then runs one round-robin pass stepping each active job exactly once (one token per job per pass). Worker `reset()` is called before `begin` and after the final step/error, and the existing `active_requests`/`prompt_tokens`/`completion_tokens`/`completed`/`cancelled`/`errors` counters plus `in_flight` removal and cancel flags are shared with the thread-per-worker path (`complete_job`).
- Queue capacity is unchanged: `max_queue + free_slots`, i.e. at most `max_sessions + max_queue` accepted in-flight/queued jobs; `sessions.idle` reports free slots, `sessions.active` running jobs, `sessions.queued` waiting jobs. Cancellation of an active job is observed by the next `step`; a queued cancelled job finishes immediately when admitted (`finish_reason:"cancelled"`, zero completion tokens).
- Streaming/SSE, non-streaming responses, errors, and shutdown draining behave as in the thread-per-worker mode. Performance is not claimed: the scheduler serializes engine work on one thread (one token per job per pass) and is intended for fair interleaving, not throughput.

## Sessions, limits, cancellation, and reset

- **Bounded pool**: exactly `max_sessions` workers are constructed at startup over one shared immutable model mapping and tokenizer. Each worker owns one `Engine` (KV cache + scratch) and reusable logits/sampling/history buffers.
- **Queue**: requests are accepted only while `queued < max_queue + idle_sessions` (equivalently at most `max_sessions + max_queue` outstanding jobs). Excess requests return `429 server_busy` without blocking the connection handler.
- **Reset**: a worker calls `reset()` before and after every request, including failed, cancelled, and queued-cancelled requests. The real worker resets `Engine` KV/sequence position and clears history/generated-id buffers in place, so no context or state is shared between calls.
- **Cancellation**:
  - explicit `POST /v1/requests/{id}/cancel` sets the request's atomic cancel flag; the real worker checks it before prefill/decode/token emission and inside every decode step; queued cancelled requests return immediately with zero completion tokens when picked up;
  - a streaming client disconnect that makes an SSE write fail also sets the cancel flag and stops the worker; non-streaming disconnect is only observed at write/response time (use the explicit cancel endpoint for deterministic mid-generation cancellation);
  - cancellation endpoint semantics are idempotent while the request remains in flight; once finished it returns `404 request_not_found`.
- **Per-session limits**: `max_seq`, `max_tokens_limit`, body cap, sampling ranges, and prompt+max_tokens context checks (`prompt_tokens + max_tokens <= max_seq`, else `400 context_length_exceeded`) are enforced before/inside the worker. `max_body_bytes` limits request bodies.
- **Status/memory accounting**: `/v1/status` reports `memory.model_bytes` (GGUF file size), `session_memory_per_session_bytes` (engine `kv_cache_bytes + scratch_bytes` plus worker logits/sampling/history/generated buffers), `session_memory_total_bytes` over all configured sessions, and `fixed_memory_total_bytes = model_bytes + total_session_bytes`. These are configured/preallocated bytes at startup, not a live RSS measurement; mapped model pages are counted at file size, not resident pages.

## Verification

Commands actually run:

```sh
cargo test --locked -p rustllm-server --release
cargo clippy --locked -p rustllm-server --all-targets -- -D warnings
cargo test --locked --workspace --release
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo build --locked --release -p rustllm-cli --bin rustllm
cargo build --locked --release -p rustllm-server --bin rustllm-server
cargo tree --locked -p rustllm-cli
```

Server test suite: 12 library unit tests (6 grammar automaton incl. duplicate-key/no-dead-end-comma, 2 `response_format` parsing, 2 `process_text_update` stop holding/UTF-8, 2 grammar mask/EOS/dead-end fallback) plus 8 mock-server integration tests in `crates/server/tests/server.rs` (no model/network needed):

1. `health_models_status_and_request_validation`: health/models/status fields and configured memory summary; valid non-stream completion; wrong model, empty messages, bad role, max_tokens out of range/zero, malformed JSON, body cap `413`, unknown route `404`, wrong method `405`, bad/mismatched request ids, worker `ContextLength` -> `400 context_length_exceeded`, worker runtime failure -> `500 inference_error`, pre-SSE streaming validation error -> `400` JSON, empty output usage, reset-count invariant (`resets == 2 * requests_total`), and deterministic repeated-request content confirming state reset.
2. `queue_limits_concurrency_memory_and_queued_cancel`: two gated active workers + one queued request; `/v1/status` shows `active=2, queued=1, idle=0`; fourth request returns `429 server_busy`; duplicate in-flight id returns `409`; cancelling the queued request before release returns zero completion tokens/`finish_reason:"cancelled"`; two active requests finish with combined deltas; max observed concurrent workers is exactly 2; worker resets are exactly `2 * jobs` (6 for 3 accepted jobs); completed/cancelled counters and memory totals match; post-completion cancel returns `404`.
3. `streaming_cancellation_and_sse_protocol`: normal SSE headers/chunks/final usage/`[DONE]`; explicit cancel of an active streaming request (`request_id` header echo, first delta forwarded, cancel endpoint `200`, final chunk `finish_reason:"cancelled"` with partial completion usage, `[DONE]`); counters/resets (`4` resets for 2 jobs) and idle session state.
4. `response_format_validation_and_grammar_wiring`: invalid/unsupported `response_format` values return `400 invalid_request`; valid `json_object`, nested and flat `json_schema` forms reach the worker as `ChatRequest.grammar = Some(..)`, while `text`, null, and absent leave it unconstrained.
5. `continuous_batching_falls_back_to_run_chat_for_legacy_workers`: `continuous_batching:true` with a worker that only implements `run_chat` (default `begin`/`step` return `Unsupported`) still serves the request with before/after resets and normal counters.
6. `continuous_batching_round_robin_interleaves_active_jobs`: two gated-delay stepping workers; a slow job A starts, job B is posted mid-generation and is admitted into the free slot; step log shows B stepping before A's last step (interleaved, one token per job per pass), both contents/usage exact, `resets == 4`, `status.continuous_batching == true`, idle/active/queued return to 0/0/2.
7. `continuous_batching_admits_queued_job_into_freed_slot_between_steps`: 2 sessions, `max_queue=1`, job A active, B and C posted: one runs in the free slot, the other waits queued and is admitted between steps while A is still generating (its first step precedes A's last); all three contents and `resets == 6` checked.
8. `continuous_batching_cancel_queued_admission_and_inflight_cleanup`: 1 session, job A active, B queued, `429 server_busy` for a third, `409 duplicate_request_id` for an in-flight id, cancel A mid-generation (partial content, `finish_reason:"cancelled"`), B admitted into the freed slot and completes, counters/rejects/resets exact, in-flight id removed (post-completion cancel `404`).

Real-model end-to-end tests (`crates/server/tests/grammar_generation.rs`, skipped with a message when the local 0.5B GGUF is absent):

- `local_model_generates_schema_conforming_json`: with `response_format` schema `{kind: enum["cat","dog"], required ["kind"], additionalProperties false}` the local Qwen2.5-0.5B-Instruct Q4_K_M model emitted `"{\n  \"kind\": \"cat\"\n}"` (`finish_reason=stop`, 9 completion tokens), which parses as JSON, has the required key, and stays inside the enum; an unconstrained request on the same worker still generates plain text.
- `local_model_stop_strings_and_stepping_match_documented_behavior`: reproduces the documented stop-sequence smoke byte-for-byte (`Say hello in one short sentence.` -> `"Hello! It's a pleasure to meet you!"` stop 10 tokens; `stop:["pleasure"]` -> `"Hello! It's a "` stop 6 tokens) and drives `begin()`/`step()` manually with the same result.
- `continuous_batching_serves_real_model_requests_concurrently`: full HTTP server with `continuous_batching:true`, two real workers and two concurrent requests (plain + grammar-constrained JSON) both return `200` with the expected outputs.

Live localhost smoke on Termux with the existing local `models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (397,808,192 B, no download; `--model-id qwen2.5-0.5b --max-sessions 2 --max-queue 1 --ctx-size 512 --max-tokens 16 --threads 1`):

- `/health` and `/v1/models` returned the configured id/context/cap.
- Non-stream greedy prompt `Say hello in one short sentence.` returned `"Hello! It's a pleasure to meet"` (`finish_reason=length`, prompt 36 / completion 8 / total 44 tokens, request id `smoke-one`).
- The same prompt with `stream:true` emitted matching deltas, same usage/finish reason, `X-Request-Id: smoke-stream`, and `[DONE]`.
- Two concurrent requests across the two sessions both returned `200` and identical greedy content.
- `/v1/status` after those requests: `fixed_memory_total_bytes=421,846,728`, `model_bytes=397,808,192`, `session_memory_per_session_bytes=12,019,268`, `session_memory_total_bytes=24,038,536`, `sessions {total:2, idle:2, active:0, queued:0}`, `completed=4`, prompt/completion tokens 144/32, zero errors/cancellations.
- Live cancellation: a streaming request with `request_id=live-cancel`, `max_tokens=64` was cancelled after the first content token; cancel endpoint returned `{"cancelled":true,"id":"live-cancel"}`, stream ended with `finish_reason:"cancelled"`, usage completion 1 / prompt 38, second cancel returned `404 request_not_found`, status `cancelled=1`, `cancel_requests=1`.
- Unknown cancel id -> `404 request_not_found`; wrong model -> `404 model_not_found`.

Stop-sequence live smoke (same 0.5B local model, port 18082, `max_tokens=16`):
- baseline greedy prompt `Say hello in one short sentence.` -> `"Hello! It's a pleasure to meet you!"`, `finish_reason=stop`, prompt 36 / completion 10 tokens;
- non-stream with `stop:["pleasure"]` -> content `"Hello! It's a "` (stop text withheld), `finish_reason=stop`, completion 6 tokens;
- the same request with `stream:true` emitted identical deltas `"Hello! It's a "` with `finish_reason=stop` and the same usage;
- non-matching `stop:["zzzz-not-present"]` returned the full baseline content with normal `finish_reason=stop`/usage.

Outcomes: server unit tests 2 passed; integration tests 3 passed in debug and release; server Clippy clean with `-D warnings`; default workspace tests/Clippy and binary size checks recorded in `docs/PROGRESS.md`. `target/release/rustllm-server` was built separately at **728,640 bytes** (AArch64; optional server binary, not part of the default CLI size budget); `target/release/rustllm` remained 761,352 bytes (unchanged). x86_64 sizes not locally remeasured.

## Remaining limitations

- Loopback-only, unauthenticated, plain HTTP; one request per TCP connection; no TLS/CORS/HTTP/2.
- Streaming cancellation is explicit or detected on failed write; a disconnected non-streaming client is not cancelled mid-generation. Incomplete UTF-8 bytes at cancellation are not emitted. Tool calls/multi-part content/logprobs are not supported. Structured output enforces only the documented JSON-Schema subset, rejects tokens whose single-token text is incomplete UTF-8, and falls back to unconstrained sampling for the rest of a request after an all-masked dead end.
- Engine uses `RepackMode::Off` and F16 KV; no Qwen4 integration yet (Qwen4 CLI generation remains disabled and hosted I02/I03 remain BLOCKED: infrastructure). No concurrency performance or real-model memory-cap claim beyond the local 0.5B smoke and configured-memory accounting. Continuous batching is a fairness mechanism on one scheduler thread and makes no throughput claim.
