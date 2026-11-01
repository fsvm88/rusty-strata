# S12a: OpenAI Chat Completions (`POST /v1/chat/completions`)

Status: **implemented for the text subset; reviewed**; 15/15 ids have tests. One divergence found in review and recorded rather than fixed: with `reasoning.fit_max_tokens` on (`config`), `prompt + max > context` is clamped instead of refused with 400 as R005 says, and no test covers the clamp. (`strata-server`). Since then built (this header was written before them): tools/tool-call parsing and `tool_choice` forcing (S12d), structured output (S12e), MCP (S12g), images (S18), `n`, `logprobs` (unsupported upstream too), conversation-cache hints (S10).
Sources: upstream `serve/server.py` `_openai`, `openai_chunks`, `openai_collect`, `serve/frontend.py` `openai_to_messages`, `serve/test_server.py` names (S12-test-ledger clusters 1, 2, 3, 6, 10, 19).

## Requirements
- **S12a-R001 Non-stream response:** `{id:"chatcmpl-<24 hex>", object:"chat.completion", created, model, choices:[{index:0, message:{role:"assistant", content, reasoning_content?}, finish_reason}], usage:{prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details:{cached_tokens}}}`; `content` is `null` when empty; `reasoning_content` present only when the model thought.
- **S12a-R002 Stream response (SSE):** `data: <chunk>` frames, `object:"chat.completion.chunk"`; first chunk `delta:{role:"assistant",content:""}`; then `{content}` / `{reasoning_content}` deltas; a final chunk with empty delta, `finish_reason`, and `usage`; then `data: [DONE]`. Errors after the stream started are a `data: {"error":{type,message}}` frame followed by `[DONE]`.
- **S12a-R003 Reasoning split:** when the rendered prompt ends with `<think>` the output starts as reasoning; text up to `</think>` is `reasoning_content`, the rest `content` (leading whitespace after `</think>` dropped once); a partial `</think>` tag is never emitted; with thinking disabled the output is plain content.
- **S12a-R004 Stop strings:** `stop` (string or list <= 4) cuts `content` at the earliest match; only a possible-prefix tail is held back; generation is cancelled; `finish_reason:"stop"`.
- **S12a-R005 Token budget:** `max_completion_tokens` (preferred) or `max_tokens`; absent, `0` or `-1` = the rest of the context; `prompt + max > context` -> 400 (never truncated); reaching the budget -> `finish_reason:"length"`.
- **S12a-R006 Sampling validation (400):** `temperature >= 0`, `0 < top_p <= 1`, `top_k` integer 1..64, `0 <= min_p <= 1`, `seed` positive integer, numbers must be numbers. Absent temperature = greedy.
- **S12a-R007 Messages:** `messages` must be a list of objects (a JSON string holding a list is accepted); `developer` is `system`; a system/developer message after the conversation started becomes a user message; a conversation without any user turn is a 400 (unless it contains tool results).
- **S12a-R008 Tools validation (400):** `tools` must be a list of objects with a name; `parameters`, when present, an object; `tool_choice:"none"` offers no tools.
- **S12a-R009 No forged turns:** special-token literals typed inside messages or tool schemas stay ordinary text; only the template's own literals become control tokens.
- **S12a-R010 Reasoning effort:** `reasoning_effort` / `reasoning.effort` / `chat_template_kwargs`: none|off|minimal|disabled|false -> `enable_thinking=false`; low, medium -> same; high|xhigh|max|maximum -> `xhigh`; unknown -> 400.
- **S12a-R011 Template refusal:** `raise_exception(msg)` in the template -> 400 `invalid_request_error` with `msg`.
- **S12a-R012 Concurrency:** one generation at a time; later requests wait.
- **S12a-R013 Client disconnect:** dropping the response (stream or request) cancels generation promptly.
- **S12a-R014 Auth:** with an API key, `Authorization: Bearer` or `x-api-key` must match (constant time) else 401 `authentication_error`; `/health` is open.
- **S12a-R015 Endpoints:** `GET /health` (+`/api/health`) and `GET /v1/models` (+`/models`) shapes as in S12; unknown paths -> 404 JSON error.
