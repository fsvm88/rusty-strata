# S12: HTTP server and API compatibility

Status: implemented in `strata-server` (axum); wire detail is in S12a-S12h.

## Purpose
A server that existing clients (OpenAI SDKs, Anthropic SDK, Claude Code, Codex CLI, opencode, llama.cpp-style front-ends, Prometheus) can use unchanged, in front of an `Engine` trait (no upstream engine dependency, ADR 0003). Compatibility is judged against upstream's server tests (`serve/test_*.py`), ported as Rust tests against `MockEngine` with a byte-per-token stand-in tokenizer. Behaviour is re-derived from upstream `serve/server.py`, `frontend.py`, `responses.py`, `mcp.py`, `structured.py`, `prometheus.py`.

## Endpoints
- **S12-R001 Endpoint inventory:** the paths below are routed, except those marked not built; `crates/strata-server/tests/inventory.rs` tests the routed set and that the not-found cases answer the generic 404. `GET/DELETE/POST /v1/responses/{id}` answer the Responses-style 404 by design. `/api-monitor` and `/api/requests` answer 404 unless `server.api_monitor` is on (S21-R005, S15-R007); `/config` answers 404 when the server was started without a config file. The web files are upstream's, embedded unchanged (S21, ADR 0017).

| Method + path | Purpose | Spec |
| --- | --- | --- |
| POST `/v1/chat/completions` | OpenAI chat; stream (SSE) and non-stream | S12a |
| POST `/v1/messages` (query ignored) | Anthropic Messages; stream and non-stream | S12b |
| POST `/v1/messages/count_tokens` | Anthropic token count | S12b |
| POST `/v1/responses` | OpenAI Responses, **stateless** | S12c |
| GET `/v1/models`, `/models` | model list; `status.value` `loaded`/`unloaded`; `meta.n_ctx`; aliases listed each as a model of its own, with `alias_of` naming the served model | |
| GET `/health`, `/api/health` | `{status:"ok", max_context, model, images:false, api_key, loaded, service:"strata", device, offload}`; `device` null while unloaded, `offload` `"matvec"` or null (S27-R009); unauthenticated | |
| GET `/props` (`?model=`) | llama.cpp-style props | S15-R020 |
| GET `/slots` | llama.cpp-style slots | S15-R021 |
| POST `/slots/{id}?action=save\|restore` | save/restore the conversation (`erase` is not built) | S12f |
| GET `/status`, `/v1/status` | busy/queued/tokens-per-s snapshot | S15 |
| GET `/metrics` | JSON snapshot; Prometheus text if asked | S15 |
| POST `/load`, `/unload`, `/v1/load`, `/v1/unload` | lifecycle control | S13 |
| POST `/v1/vram` `{reserve_mib}` | resize the expert cache; an engine without one answers 400 (Vulkan `qwen4exp` and the engines with an expert pool have one, ADR 0063) | S08-R016 |
| GET/POST `/config`, `/settings` | config view/edit; shared sampling defaults (S21-R007..R010) | S13-R004 |
| GET `/mcp` | MCP hub status | S12g-R019 |
| GET `/`, `/web/*`, `/fonts/*`, `/api-monitor`, `/api/requests` | web UI and API monitor | S21, S15-R007 |

## Cross-cutting behavior
- **S12-R010 Auth:** with an API key configured, `Authorization: Bearer <key>` or `x-api-key: <key>`, compared in constant time; failure => `401 {"error":{"type":"authentication_error","message":"missing or wrong API key"}}`, checked before any body is read. A `Bearer` header takes precedence: a wrong one is 401 even beside a right `x-api-key` (as upstream). Open without a key: `/health`, `/api/health`, `/`, `/api-monitor`, `/web/*`, `/fonts/*`. `/v1/models` needs the key. Keys are never logged.
- **S12-R011 Origin protection (no API key configured):** a `POST` to a `/v1/*` or control path with an `Origin` must pass `origin_allowed` else `403 {"error":{"type":"forbidden",...}}`; a `/v1/*` request with an `Origin` must then be `application/json` else `415`. No `Origin` (curl, SDKs): anything goes. Details: S12h-R005..R007.
- **S12-R012 Own-page control endpoints:** on a keyless server, a `POST` to `/load`, `/unload`, `/v1/load`, `/v1/unload`, `/config`, `/settings` or `/slots/*` whose `Origin` is not `origin_allowed` (S12h-R005) answers 403 before anything is done. The server's own page passes; so do loopback origins on any port (looser than same-origin, the S12h-R005 rule, on purpose) and origins listed in `cors_origins`/`trusted_origins`. With an API key the Origin rule is not applied. Tested: `tests/security.rs::control_endpoints_only_answer_their_own_page`.
- **S12-R013 CORS:** only for `/v1/*` and origins in `cors_origins` (`*` allowed): `Access-Control-Allow-Origin` + `Vary: Origin`, methods `GET, POST, OPTIONS`, allow-headers echo the preflight request or `Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta`, max-age 600. `OPTIONS` => 204.
- **S12-R014 Errors:** JSON `{"error":{"type":...,"message":...}}`. 400 `invalid_request_error` for any request validation failure (body not a JSON object, bad parameters, template refusal, prompt + max_tokens over context: **never truncated**); 401/403/404/415 as above; 409 `model_busy`; 502 `structured_output_failed`; 503 `server_error` for engine starting/died/stuck/GPU busy. The Responses API has its own error body (S12c). Errors **after streaming started** are delivered in-stream (OpenAI: a `data: {"error":...}` frame then `data: [DONE]`; Anthropic: `event: error`; Responses: `response.failed`).
- **S12-R015 Streaming (SSE):** `Content-Type: text/event-stream`; OpenAI frames `data: <json>\n\n` ending `data: [DONE]\n\n`; Anthropic/Responses frames `event: <name>\ndata: <json>\n\n`; a `: keep-alive` comment on all three streaming APIs (not tested: it needs a 15 s wait). `return_progress: true` on chat completions streams `prompt_progress{total,cache,processed,time_ms}` on empty-delta chunks, one per prefill chunk (64 tokens on the CPU engine); not for Anthropic or Responses. A request that fails mid-prompt may emit one more progress chunk after the error event.
- **S12-R016 Client disconnect => cancel:** dropping the request or the streamed response sets the cancel flag (`CancelOnDrop`), so prefill stops even before the first token; engine STOP between windows (**S06-R007**); the request is recorded as `disconnected`. The drop-the-body case is tested on all three streaming APIs.
- **S12-R017 One request at a time:** a FIFO in front of the engine; waiting requests are queued, not rejected; `/unload` while busy => 409. **Not met:** `/load` does not answer 409 while busy. `--parallel` other than 1 is refused.
- **S12-R018 Connection handling:** upstream is HTTP/1.0-style with `Connection: close` on every response (a documented .NET pooling bug). Strata speaks HTTP/1.1 with keep-alive (hyper). Chunked request bodies are accepted with size limits (S12h-R010). An inference request's body must arrive within 60 s (`ServerConfig::body_read_timeout`), else it is refused and its inference permit is freed (`tests/server_limits.rs`; control routes hold no permit and have no deadline). `tests/connections.rs` covers one kept-alive connection carrying a streamed reply, a plain request and a chunked body. **Not met:** `Connection: close` after streaming errors is not sent; that an oversized body gets the JSON error shape is not checked (only the 413 status).
- **S12-R019 Request recording (monitor):** per request: id, path, status, outcome (`completed|disconnected|error`), timings and, behind `server.api_monitor`, truncated bodies (S15-R007: ring of 100 with a byte budget). `/metrics` keeps its own history ring without bodies (S15-R022). Tests: `tests/monitor.rs`, `tests/metrics.rs`.

## Generation request pipeline (chat, messages, responses)
1. Shared defaults merge: config `sampling` / shared settings fill absent client fields; **the request's own fields win**; model aliases are accepted in `model`.
2. Normalise to template messages/tools/kwargs: developer -> system, late system messages -> user, tool-call argument normalisation, `reasoning_content` preserved, reasoning effort passed through (S12a-R010), Anthropic `thinking`/budget (S12b-R009). Upstream also drops empty completed assistant turns except the last (#843); that is not built. Images are not built.
3. `tool_choice`: `none` => no tools; `required` / Anthropic `any` / named => forced call; unknown shapes act as `auto` (S12d-R007).
4. Render the template (S03), tokenise (S02, with plain spans so quoted special tags in user text are not control tokens), check `len(prompt)+max_new <= context` (S12a-R005); `max_completion_tokens` preferred over `max_tokens`.
5. Generate (S04-S06) with sampling (S05) and stop strings (limits S12h-R009; `StopMatcher` withholds only a possible-prefix tail and cuts at the earliest match).
6. Incremental detokenise (**S02-R013**) -> reasoning (`<think>…</think>`), content and tool calls (S12d), never emitting a partial tag.
7. Finish reasons `stop`, `length`, `tool_calls`; cancel -> `stop`. Usage: `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`.

Related behaviour: reasoning rescue and tool recovery (S12d), Claude Code billing-stamp pinning (S12b-R006), prompt-cache hints `strata_checkpoint`/`strata_prefix` on all three dialects (S10-R011), structured output (S12e), MCP (`strata_mcp`, S12g), slot file names (S12f-R002). `experimental_speed_projection` is accepted and ignored (S21-R013).

## Deviations that keep wire compatibility
Bounded memory per request and in monitoring; typed errors (engine died, refused, cancelled) instead of string matching; strict UTF-8; structured logging; a deterministic mock `Engine`. Windows-specific code (winjob) is dropped; Linux is the target.
