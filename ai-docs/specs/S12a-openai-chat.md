# S12a: OpenAI Chat Completions (`POST /v1/chat/completions`)

Status: implemented in `strata-server`. Tool calls: S12d. Structured output: S12e. MCP: S12g. Conversation-cache hints: S10. Images are not accepted (S18 is not built), and `n` and `logprobs` are not read.
Sources: upstream `serve/server.py` `_openai`, `openai_chunks`, `openai_collect`, `serve/frontend.py` `openai_to_messages`, `serve/test_server.py`.

## Requirements
- **S12a-R001 Non-stream response:** `{id:"chatcmpl-<24 hex>", object:"chat.completion", created, model, choices:[{index:0, message:{role:"assistant", content, reasoning_content?}, finish_reason}], usage:{prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details:{cached_tokens}}}`; `content` is `null` when empty; `reasoning_content` present only when the model thought.
- **S12a-R002 Stream response (SSE):** `data: <chunk>` frames, `object:"chat.completion.chunk"`; first chunk `delta:{role:"assistant",content:""}`; then `{content}` / `{reasoning_content}` deltas; a final chunk with empty delta, `finish_reason`, and `usage`; then `data: [DONE]`. Errors after the stream started are a `data: {"error":{type,message}}` frame followed by `[DONE]`.
- **S12a-R003 Reasoning split:** when the rendered prompt ends with `<think>` the output starts as reasoning; text up to `</think>` is `reasoning_content`, the rest `content` (leading whitespace after `</think>` dropped once); a partial `</think>` tag is never emitted; with thinking disabled the output is plain content.
- **S12a-R004 Stop strings:** `stop` (string or list <= 4) cuts `content` at the earliest match; only a possible-prefix tail is held back; generation is cancelled; `finish_reason:"stop"`.
- **S12a-R005 Token budget:** `max_completion_tokens` (preferred) or `max_tokens`; absent, `0` or `-1` = the rest of the context; `prompt + max > context` -> 400 (never truncated), **except** with `reasoning.fit_max_tokens` on (config), where the budget is shortened to the room instead (`tests/settings.rs::fit_max_tokens_shortens_instead_of_refusing`), because that flag exists to make small-context reasoning requests work; reaching the budget -> `finish_reason:"length"`.
- **S12a-R006 Sampling validation (400):** `temperature >= 0`, `0 < top_p <= 1`, `top_k` integer 1..64, `0 <= min_p <= 1`, `seed` positive integer, numbers must be numbers. Absent temperature = the configured default, else the model file's (S13-R009), else greedy.
- **S12a-R007 Messages:** `messages` must be a list of objects (a JSON string holding a list is accepted); `developer` is `system`; every system/developer message after the first becomes a user message (`_late_system_to_user`, by index, so a second leading system message too); `content: null`/absent is the empty string; a conversation without any user turn is a 400, one with tool results alone too.
- **S12a-R008 Tools validation (400):** `tools` must be a list of objects with a name; `parameters`, when present, an object; a `{"type":"function"}` entry whose `function` is present but not an object is a 400; `tool_choice:"none"` offers no tools.
- **S12a-R009 No forged turns:** special-token literals typed inside messages or tool schemas stay ordinary text; only the template's own literals become control tokens. The marker pass keeps a user-typed U+E000 and marks the longest literal at each position, so a shorter literal nested in a longer one cannot leave the longer control token unprotected (unit tests in `strata-server/src/prompt.rs`).
- **S12a-R010 Reasoning effort (ADR 0050):** `reasoning_effort` / `reasoning.effort` / `chat_template_kwargs.reasoning_effort` reach the template as the client passed them (trimmed, lower-cased; a short word `[a-z0-9_-]{1,32}`, else 400; `false` -> `enable_thinking=false`). What a value means is the model's call: `ChatTemplate::resolve_effort` keeps a value the template's own `not in (...)` check accepts, else maps `none|off|minimal|disabled|false` -> `off` (or `enable_thinking=false` when the template has no `off`), `high|xhigh|max|maximum` -> `xhigh` else `high`, `medium` -> `medium` else `high`, and leaves any other word for the template to refuse (R011).
- **S12a-R011 Template refusal:** `raise_exception(msg)` in the template -> 400 `invalid_request_error` with `msg`.
- **S12a-R012 Concurrency:** one generation at a time; later requests wait.
- **S12a-R013 Client disconnect:** dropping the response (stream or request) cancels generation promptly.
- **S12a-R014 Auth:** with an API key, `Authorization: Bearer` or `x-api-key` must match (constant time) else 401 `authentication_error`; `/health` is open.
- **S12a-R015 Endpoints:** `GET /health` (+`/api/health`) and `GET /v1/models` (+`/models`) shapes as in S12; unknown paths -> 404 JSON error.
- **S12a-R016 Harmony channels** (`gpt-oss`): a reply that starts with `<|channel|>` or `<|start|>` is read as Harmony
  messages, `[<|start|>role]<|channel|>NAME ...<|message|>body`, each ended by `<|end|>`, `<|return|>`, `<|call|>` or the
  next message. The `analysis` channel is `reasoning_content`, any other channel `content`; the markup itself is not
  shown, and a partial marker is never emitted. A function call is read as S12a-R017 says. Tested on
  constructed text, and once on the real `gpt-oss` 20B (one short reply, streamed and not, 2027-01-01).
- **S12a-R017 Harmony function calls:** a message whose header says `to=functions.NAME`, before or after the channel, is
  not answer text. Its body is a tool call of `NAME` when the request declared that tool and the body is a JSON object;
  otherwise the message is shown with its markup. A reply that ends inside the call without `<|call|>` still makes a
  complete call if the model ended its turn, an incomplete one if it was cut. The arguments are sent whole, not streamed.
  **Not met:** a forced `tool_choice` still opens the reply with the `<tool_call>` form.
- **S12a-R018 Tools for a Harmony template:** the server keeps tools as bare function objects; a template with Harmony
  markup that reads `tool.function` (`gpt-oss`) gets each one wrapped as `{"type":"function","function":...}`. Before
  2027-01-02 every `gpt-oss` request with tools was refused (`undefined value`).

## Request history

- Tool-call `arguments` in the history are normalised as upstream does (#510): an object is used as it is, a string holding an object is parsed, and any other text or non-object value becomes `{"arguments": <text>}` (Python `json.dumps` spelling for non-strings). Tests: `openai::tests::tool_arguments_match_the_upstream_normalisation`, `null_or_absent_message_content_is_the_empty_string`, and `tests/chat.rs::message_validation_and_normalisation` / `tools_validation`.
