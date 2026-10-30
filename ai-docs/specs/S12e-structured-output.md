# S12e: Structured output (`response_format`)

Status: **implemented** in `strata-server::structured` for chat completions and Responses `text.format` (R001-R013). Tests use MockEngine; one real-model smoke run (Qwen3.6 IQ2_M, 2-field schema, thinking off) returned valid conforming JSON in 19 s. Answer quality on larger schemas and with thinking on is unmeasured. Anthropic Messages has no structured output upstream or here. Source: `serve/structured.py`, `serve/test_structured.py`, `server.py` (`_openai`, error mapping).

## Design (same method as upstream, stricter checking)
No grammar decoder: the schema is put in the prompt as a system directive, the whole answer is generated, then validated **before anything is delivered**. A failed generation is an error, never retried, never returned as a success. Upstream validates json_schema only when the optional Python `jsonschema` package is installed; here the `jsonschema` crate (pinned 0.33, no default features so no network resolver) is always present, so json_schema is always fully validated.

Dependency choice: `jsonschema` 0.33 (alternatives: `boon`, `valico`), default features off so it never resolves remote refs; chosen for draft 2020-12 coverage and maintained status.

## Requirements
- **S12e-R001 Formats:** `response_format.type` is `text` (no-op), `json_object` (schema `{"type":"object"}`), or `json_schema` (`json_schema.name` non-empty string, `json_schema.schema` object, `strict` boolean if present). Anything else ⇒ 400 `invalid_request_error`, before the model is touched.
- **S12e-R002 Object roots only:** a json_schema must accept only JSON objects at its root: `type: object`, an `anyOf`/`oneOf` whose branches all qualify, an `allOf` with a qualifying member, or a local `$ref` to one of these (cycles never qualify). Otherwise 400.
- **S12e-R003 Local refs only:** any `$ref`/`$dynamicRef` not starting with `#` ⇒ 400. The validator never fetches anything.
- **S12e-R004 Schema validity:** a schema that is not a valid JSON Schema ⇒ 400 (`invalid response_format schema: ...`).
- **S12e-R005 Directive:** the text `OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. No Markdown, headings, code fences, commentary, or text outside the JSON. Use every required field, correct types, and only allowed fields. Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n<compact JSON>` is appended to the first system message (separated by a blank line; text-part list content gets an extra text part), or inserted as a new first system message. With tools (Responses only) the suffix `\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is what you write once you are done with the tools.` is added.
- **S12e-R006 Extraction:** from the generated content (trimmed): if it starts with a code fence, take the fenced body; then take the first balanced `{...}` (string- and escape-aware); no `{` ⇒ the text as is.
- **S12e-R007 Strict parse:** duplicate keys, `NaN`/`Infinity`, numbers out of f64 range, and trailing garbage ⇒ error. The delivered content is the canonical compact re-serialisation (key order kept, non-ASCII kept).
- **S12e-R008 Completion:** `finish_reason` other than `stop` (e.g. `length`) ⇒ error `structured output was incomplete (finish_reason=length); increase the output budget`.
- **S12e-R009 Failure shape:** non-stream ⇒ HTTP 502 `{"error":{"type":"structured_output_failed","code":"structured_output_failed","message":...}}`. Stream ⇒ no content chunk is ever sent; one `data:` error event with that body, then `data: [DONE]`. Exactly one generation per request.
- **S12e-R010 Streaming success:** the stream is buffered; on success it carries role chunk, the canonical content in one chunk, the finish chunk with usage, `[DONE]`. Reasoning text is delivered as `reasoning_content` as usual.
- **S12e-R011 Incompatible features:** structured `response_format` together with `tools` ⇒ 400 (chat). A truthy `strata_mcp` also counts (S12g-R021; built): the message is `structured response_format with tools/MCP is not supported`.
- **S12e-R012 Responses API:** `text.format` `json_schema`/`json_object` maps to the same machinery (name/schema/strict at `text.format.*`); failure ⇒ `response.failed` with code `structured_output_failed`. (Second step, after chat.)
- **S12e-R013 Capability report:** `/props` advertises `structured_output: {formats: [json_object, json_schema], method: prompt_and_validate}`.

## Tests (`crates/strata-server/tests/structured.rs`, MockEngine)
Port of `test_structured.py`: success + stream with reasoning, invalid generations (502 / no delta in stream), object-mode strictness + fences + truncation, rejected schema never reaches the engine and generation runs once, invalid schema and local refs, malformed formats and tools rejected, directive present in the prompt.
