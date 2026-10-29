# S12c — OpenAI Responses API (`POST /v1/responses`)

Status: drafted from `serve/responses.py` (read in full, 690 lines) and its 39-test file's names; behaviour re-derived, not copied. Stateless, Codex-CLI-first.

Request → the same template messages/tools/kwargs as chat (S12 pipeline); output → Responses items and typed SSE events. Errors use the Responses body `{"error":{"message","type","param","code"}}`.

- **S12c-R001 Input forms:** `input` is a string (one user message) or an array of items; absent → 400 `missing_required_parameter` (param `input`). `instructions` becomes a leading system message.
- **S12c-R002 Messages:** items `message` (or any object with `role`): roles user/assistant/system/developer (`developer` → system); content string or parts `input_text|output_text|text|summary_text|reasoning_text|refusal` (→ text). `input_image` etc. → 400 `unsupported_parameter` (images deferred); unknown part type → 400 with param `input[i].content[j].type`.
- **S12c-R003 System merging:** consecutive leading system messages (instructions + developer) merge into one joined by a blank line; later system/developer messages become user messages in place.
- **S12c-R004 Reasoning items:** `reasoning` item text (`reasoning_text` content, else our own `encrypted_content` with prefix `strata.r1:` + base64 JSON `{"text":…}`) is attached as `reasoning_content` to the assistant turn that follows. Foreign `encrypted_content`/summary-only items carry nothing. Damaged own prefix → 400 `invalid_encrypted_content`.
- **S12c-R005 Function calls:** `function_call` items join the open assistant turn (or open one) as `tool_calls`; `arguments` is a JSON string → object; a non-object / unparsable string is kept as `{"arguments": raw}`; `namespace` prefixes the name `ns.name`. `custom_tool_call` → `{"input": text}`.
- **S12c-R006 Tool results:** `function_call_output` / `custom_tool_call_output` → role tool (output string, object → JSON text, parts → text). Each run of results is ordered by the call order of the assistant turn before it (by `call_id`).
- **S12c-R007 Tools:** `function` and `custom` tools, and `namespace` tools (members named `ns.name`, namespace description prefixed). Custom tools take a single string parameter `input`. Hosted/unknown tool types are skipped. `tool_choice:"none"` drops all tools. `additional_tools` input items add tools.
- **S12c-R008 Refusals:** `previous_response_id`, `conversation`, `background`, `prompt`, `item_reference` → 400 `unsupported_parameter`; `max_output_tokens` must be a positive integer; `reasoning` must be an object; `GET/DELETE /v1/responses/{id}` → 404 "this server keeps no responses".
- **S12c-R009 Reasoning effort:** `reasoning.effort` follows the S12 effort map.
- **S12c-R010 Non-stream response:** object `response`, `status` completed (or `incomplete` with `incomplete_details.reason=max_output_tokens` on length), `output` items in order: `reasoning` (content `reasoning_text`; `encrypted_content` only when `include` has `reasoning.encrypted_content`), `message` (content one `output_text`), `function_call` (`call_id`, `name`, `arguments` JSON string, `namespace`), `custom_tool_call` (`input`); `usage` {input_tokens, output_tokens, total_tokens, details}; echoes `store:false`.
- **S12c-R011 Streaming order:** `response.created`, `response.in_progress`, per item `response.output_item.added`, (message: `content_part.added`), deltas (`reasoning_text.delta`, `output_text.delta`, `function_call_arguments.delta`, `custom_tool_call_input.delta`), done events, `response.output_item.done`, finally `response.completed` / `response.incomplete`; every event carries a `sequence_number` counting from 0. Failure after start → `response.failed`.
- **S12c-R012 Text format:** `text.format` json_object/json_schema is enforced by S12e (implemented).
- **S12c-R013 Codex title turn:** deferred (thread-title and compaction special cases: ledger). **Status: not built, no test** (a test would only assert the absence of a special case).

Tests: `crates/strata-server/tests/responses.rs`.
