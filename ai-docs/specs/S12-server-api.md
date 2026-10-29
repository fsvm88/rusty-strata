# S12: HTTP server and API compatibility

Status: **drafted (master spec + sub-spec backlog)**. Endpoint inventory and cross-cutting behavior are specified; per-API wire detail (S12a-S12g) is *not yet written*. Crate target: `strata-server` (axum/hyper).

## Purpose
A Rust server that existing clients (OpenAI SDKs, Anthropic SDK, Claude Code, Codex CLI, opencode, llama.cpp-style front-ends, Prometheus) can use unchanged, in front of an `Engine` trait (no upstream engine dependency, ADR 0003). Compatibility is judged by upstream's server tests (559 test methods in `serve/test_*.py`), ported to Rust integration tests against a mock engine.

## Sources studied
`serve/server.py` (5611 lines; read: module docstring, request handler L4100-L4520, `_openai`/`_anthropic` L4690-L4960, `openai_chunks`/`openai_collect` L3732-L3840, `sampling_keys` L903, stop strings L2306, Detokenizer L2253, `slot_filename_problem`), `serve/frontend.py` (read: ChatTemplate L38-L100, openai/anthropic request normalisation L365-L430, tool-call parser L665, OutputParser head L701), `serve/responses.py` (module docstring only), file lists of `serve/mcp.py`, `serve/structured.py`, `serve/prometheus.py`, test inventory below.
Not read in detail: the rest of `server.py` (Service class: queueing, lazy load/idle unload, slots save/restore, conversation-cache hints, reasoning recovery/rescue logic, request accounting), `responses.py`, `mcp.py`, `structured.py`, `prometheus.py`, `telemetry.py`, the web UI (`serve/web/*`).

## Test inventory (the compatibility oracle; port in Stage B)
test_server 264, responses 39, slots 30, mcp 25, security 23, reasoning_rescue 22, parallel 16, reasoning_loop_recovery 16, restart_waiters 11, structured 10, monitor 10, lifecycle 9, reasoning_tools 9, runconfig 9, frontend 8, fatal_recovery 8, chunked_body 8, detok 8, request_accounting 7, vram 7, prometheus 6, quiet_cancel 5, exif 4 (vision, deferred), winjob 3 (Windows-only, dropped), control_cancel 2 = 559. Many tests need a real tokenizer pack (skipped without); the mock engine uses a 1-id-per-byte stand-in tokenizer (`ByteTokenizer`, specials >= 256) which we replicate for hermetic tests.

## Endpoints
- **S12-R001 Endpoint inventory:** the paths below are routed, except those marked not built. Status: the routed set is tested in `crates/strata-server/tests/inventory.rs`, which also checks the not-built paths answer the generic 404. Not built: `/settings` (only `/config` exists), `/v1/vram`, `/mcp`, the web UI (`/`, `/web/*`, `/fonts/*`), `/api-monitor`. `/api/requests` (S15-R007) was added beyond the original table. `GET/DELETE/POST /v1/responses/{id}` answer the Responses-style 404 by design.

| Method + path | Purpose | Notes |
| --- | --- | --- |
| POST `/v1/chat/completions` | OpenAI chat; stream (SSE) and non-stream | S12a |
| POST `/v1/messages` (+ `?beta=true`, query ignored) | Anthropic Messages; stream and non-stream | S12b |
| POST `/v1/messages/count_tokens` | Anthropic token count | S12b |
| POST `/v1/responses` | OpenAI Responses, **stateless**; `GET/DELETE/POST /v1/responses/{id}...` => 404 with Responses-style error "this server keeps no responses" | S12c |
| GET `/v1/models`, `/models` | model list; status `loaded`/`unloaded`; `meta.n_ctx`; aliases listed each with `alias_of`; empty list if engine not running and not lazy | |
| GET `/health`, `/api/health` | `{status:"ok", max_context, model, images, api_key, loaded, service:"strata"}` | unauthenticated |
| GET `/props` (`?model=`) | llama.cpp-style props: `default_generation_settings{n_ctx,params{temperature,top_p,top_k,min_p,seed,repeat_penalty,presence_penalty,frequency_penalty,repeat_last_n}, n_predict}`, `total_slots`, `model_alias`, `chat_template`, `chat_template_caps`, `modalities`, `models_autoload`, `is_sleeping`, `model_path`, `build_info`; 404 unknown model; 503 engine not running | |
| GET `/slots` | llama.cpp-style slots: `[{id,n_ctx,is_processing,n_prompt_tokens}]` | |
| POST `/slots/{id}?action=save|restore|erase` body `{filename}` | save/restore conversation to `slot_save_path`; filename rules below | S10/S12f |
| GET `/status`, `/v1/status` | busy/queued/tokens-per-s snapshot | S15 |
| GET `/metrics` | JSON snapshot (`?requests=all`); Prometheus text if `Accept` asks or `?format=` (vLLM metric names) | S15 |
| POST `/load`, `/unload`, `/v1/load`, `/v1/unload`, `/v1/vram` | lifecycle control; own-page/same-origin protected | S13 |
| GET/POST `/config`, `/settings` | run-config get/set (web app) | S13 |
| GET `/mcp` | MCP hub status | S12g |
| GET `/`, `/web/*`, `/fonts/*`, `/api-monitor`, `/api/requests` | built-in web UI and API monitor | **deferred** (UI not in scope; keep `/api/requests` JSON if cheap) |

## Cross-cutting behavior
- **S12-R010 Auth:** if an API key is configured: `Authorization: Bearer <key>` or `x-api-key: <key>`, compared in constant time; failure => `401 {"error":{"type":"authentication_error","message":"missing or wrong API key"}}`. `/health` and `/v1/models`? (`/v1/models` **is** authorized; `/health` is not.) Keys never logged.
- **S12-R011 Origin protection (no API key configured):** a request with `Origin` must name an allowed host (same host/`allowed_hosts`/`cors_origins`/trusted origins) else `403 {"error":{"type":"forbidden",...}}`; then the body must be `application/json` else `415`. No `Origin` (curl/SDKs): anything goes. Control endpoints (`/load`, `/unload`, `/slots/*`, `/v1/vram`, MCP-tool use) additionally require the server's **own page** (same-origin) — S12-R012; security tests (23) define the cases.
- **S12-R012 Own-page control endpoints:** on a keyless server, a `POST` to `/load`, `/unload`, `/v1/load`, `/v1/unload`, `/config` or `/slots/*` whose `Origin` is not `origin_allowed` (S12h-R005) answers 403 before anything is done. The server's own page (Origin equal to the Host it was reached on) passes. So do loopback origins on any port, which is looser than strict same-origin (that is the S12h-R005 rule, kept on purpose) and origins listed in `cors_origins`/`trusted_origins`. With an api key the Origin rule is not applied (the key protects instead). Status: implemented; tested in `crates/strata-server/tests/security.rs` (`control_endpoints_only_answer_their_own_page`).
- **S12-R013 CORS:** only for `/v1/*` paths and origins in `cors_origins` (`*` allowed): `Access-Control-Allow-Origin` (+`Vary: Origin`), methods `GET, POST, OPTIONS`, allow-headers echo the preflight request or `Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta`, max-age 600. `OPTIONS` => 204 with no body.
- **S12-R014 Errors:** JSON `{"error":{"type":...,"message":...}}`. 400 `invalid_request_error` for any request validation failure (body not a JSON object, bad parameters, template refusal, prompt+max_tokens over context — **never truncated**, 400); 401/403/404/415 as above; 409 `model_busy`; 502 `structured_output_failed`; 503 `server_error` for engine starting/died/stuck/GPU busy (message tells the next request restarts it). Responses API uses its own error body shape (`responses_error_body`). Errors **after streaming started** are delivered in-stream (OpenAI: a `data: {"error":...}` frame then `data: [DONE]`; Anthropic: `event: error` frame; Responses: `response.failed`).
- **S12-R015 Streaming (SSE)** (**partly implemented:** the keep-alive comment is `: keep-alive` every 15 s on all three streaming APIs (not tested: it needs a 15 s wait); `return_progress: true` on chat completions streams `prompt_progress{total,cache,processed,time_ms}` on empty-delta chunks, one per prefill chunk (64 tokens on the CPU engine), tested with the mock engine and live on Qwen3.6; not for Anthropic/Responses; known edge: a request that fails mid-prompt may emit one more progress chunk after the error event): `Content-Type: text/event-stream`; OpenAI frames `data: <json>\n\n` ending `data: [DONE]\n\n`; Anthropic/Responses frames `event: <name>\ndata: <json>\n\n`; keep-alive comment `: keep-alive\n\n` during prompt processing (engine "PP" progress lines); optional `return_progress` adds `prompt_progress` to chunks.
- **S12-R016 Client disconnect => cancel:** a closed socket (detected by polling every ≤0.5 s while the request is in flight, even if nothing is being written) cancels the generation promptly; engine STOP between windows (**S06-R007**); request recorded as `disconnected`.
- **S12-R017 One request at a time:** a FIFO in front of the engine (`parallel`/`--batch N` slots are opt-in, S09/S10 and a later milestone). Waiting requests are queued, not rejected; `/v1/load|unload` while busy => 409.
- **S12-R018 Connection handling:** upstream is HTTP/1.0-style, `Connection: close` on every response (documented .NET pooling bug). **Rust decision:** speak HTTP/1.1 with keep-alive correctly (hyper), but always send `Connection: close` on responses that end by server close or after streaming errors; tests must show a .NET-style pooled client does not see "response ended prematurely". Chunked request bodies supported with size limits and a deadline (`test_chunked_body`, 8 cases); malformed/oversized => 400/413-class `invalid_request_error` (upstream issue #893). **Status: partly implemented.** Tested on a real socket (`crates/strata-server/tests/connections.rs`): one kept-alive connection carries a streamed reply, then a plain request, then a chunked request body. Not done: `Connection: close` after streaming errors (not sent), the body read deadline, and checking that an oversized request body gets the JSON error shape (axum's own rejection is not checked, so do not assume it).
- **S12-R019 Request recording (monitor):** per request: id, path, status, outcome (`completed|disconnected|error`), timings, truncated response body (256 KiB), last 12 (or all) retained; powers `/metrics` and `/api/requests`. Bounded memory (Rust improvement: fixed ring, byte budget). **Status: partly implemented.** Done: the ring (100, count bound, see S15-R007), `disconnected` when the client leaves mid-generation (the engine is cancelled and the record says so), `completed`/`error`, timings, `/api/requests`; tested in `crates/strata-server/tests/metrics.rs`. Not done: the 256 KiB truncated response body per record (records hold no bodies) and the HTTP status field (requests refused before the worker starts are never recorded).

## Generation request pipeline (common to chat/messages/responses)
1. Shared defaults merge (`with_shared`): config `sampling{}` / shared settings fill absent client fields; **the request's own fields win**; model aliases accepted in `model`.
2. Normalise to template messages/tools/kwargs (openai_to_messages / anthropic_to_messages / responses input): developer->system, late system messages -> user (`_late_system_to_user`), tool-call argument canonicalisation, `reasoning_content` preserved, images (deferred), reasoning effort mapping `EFFORT` (none/off/minimal/disabled -> enable_thinking=false; low->low; medium->medium; high/xhigh/max/maximum->xhigh), `chat_template_kwargs.{enable_thinking,reasoning_effort}`, Anthropic `thinking`/budget; empty completed assistant turns dropped except the last (`#843`).
3. `tool_choice`: `none` => no tools; `required`/Anthropic `any`/`{type:tool,name}` => forced call (`forced_call`); bad value => 400 before anything is sent.
4. Render prompt via template (S03), tokenize (S02, with `plain` spans so quoted special tags in user text are not control tokens), check `len(prompt)+max_new <= context` (else 400), `max_tokens` `0/-1/absent` = rest of context; `max_completion_tokens` preferred over `max_tokens`.
5. Generate (S04-S06) with sampling (S05) and `stop`/`stop_sequences` (<= 4 strings, empty ignored; `StopMatcher` withholds only a possible-prefix tail and cuts at the earliest match).
6. Incremental detokenize (**S02-R013**) -> `OutputParser` splits into **reasoning** (`<think>...</think>`), **content** and **tool calls** (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`) without ever emitting a partial tag; values JSON-decoded unless the schema says string; streaming of tool-call arguments piece by piece (`tool_start`/`tool_args`/`tool_call`).
7. Finish reasons: `stop`, `length`, `tool_calls` (only when every streamed call completed and generation ended by stop), cancel -> `stop`. Usage: `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens` (conversation-cache reuse), plus llama.cpp-style `timings` when available.

## Behaviors present only as scattered fixes upstream (inventory; each needs a spec line + test, S12d)
- Reasoning rescue/loop recovery (calls found inside `<think>` are delivered if they were acts, not quotes; loop detection and recovery; `reasoning_budget_tokens`), tool-call recovery mode, parameter end detection, `RCALL_MAX = 32768`.
- Billing-stamp pinning for Claude Code system prompts (stabilises prompt cache), strata_prefix pinning, conversation checkpoints (`strata_checkpoint:false`).
- Structured output: `response_format` json_schema/json_object validated server-side after generation (502 `structured_output_failed` on failure), incompatible with tools/MCP.
- MCP tools (`strata_mcp:true`, stdio and HTTP transports).
- Slot file names: non-empty string <=200 bytes, no control chars, none of `/ \ : * ? " < > |`, no leading dot, no trailing dot/space, not a Windows device name.

## Test ledger
See [S12-test-ledger.md](S12-test-ledger.md): 23 clusters distilled from the upstream test names (bodies unread), each mapped to a sub-spec.

## Rust improvements (allowed deviations that keep wire compatibility)
Bounded memory per request and in monitoring; typed errors (engine died vs refused vs cancelled) instead of string matching; no global interpreter lock effects (true concurrency of queue/monitor/metrics); graceful shutdown; backpressure on slow SSE clients (drop connection after a deadline instead of unbounded buffering); strict UTF-8 handling; structured logging; `Engine` trait with a deterministic mock (the upstream `MockEngine`).

## Sub-spec backlog (to write; each = field-by-field wire spec + test list drawn from the upstream tests)
S12a OpenAI chat (request fields, response/stream shapes, usage, logprobs=unsupported, `n`, errors) · S12b Anthropic messages (+count_tokens, thinking blocks, event sequence) · S12c Responses API (item/event assembler, namespace/custom tools, reasoning items) · S12d output parser/tool calls/reasoning rescue/recovery · S12e structured output · S12f slots/conversation save-restore/lifecycle endpoints · S12g MCP client hub · S12h security model (auth/origin/CORS/own-page/file-name safety).

## Open questions
- **O1** Web UI and API monitor page: deferred (no desktop app; the browser chat page is part of the "server" upstream). Confirm later whether to ship a minimal page.
- **O2** Which of the `strata_*` request extension fields clients rely on (`strata_mcp`, `strata_prefix`, `strata_checkpoint`, `strata_tune`, `experimental_speed_projection`)? Keep `strata_checkpoint`, `strata_prefix`; others optional.
- **O3** Windows-specific code (winjob) is dropped; Linux is the target (macOS later via std only).
