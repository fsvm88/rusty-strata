# S12d: Tool calls (output parser, OpenAI wire shape)

Status: **implemented for the basic path**. Not yet: streaming of partial arguments (`tool_start`/`tool_args`), forced `tool_choice`, reasoning rescue (calls found inside `<think>`), `tool_call_recovery` forms (JSON in wrapper, bare `<function=`), `strata_mcp`.
Sources: upstream `serve/frontend.py` `parse_tool_call` (read in full), `OutputParser` head, `openai_chunks`/`openai_collect`, test names (S12-test-ledger clusters 5 and 22). The model's format comes from its chat template: `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`.

- **S12d-R001 Parse:** a complete `<tool_call>...</tool_call>` block in the answer whose body (trimmed) starts with `<function=NAME>` is a call: each `<parameter=P>` ... `</parameter>` gives one argument; exactly one leading and one trailing `\n` of the value are removed; a parameter whose schema type is `string` stays a string, otherwise the value is JSON-decoded and falls back to the string when it is not JSON. Argument order is source order.
- **S12d-R002 Malformed is content:** a block without `<function=NAME>` (broken, drifted, empty) is **not an error**: its raw text is emitted as content.
- **S12d-R003 Streaming tolerance:** the result does not depend on how the text is chunked; a partial opener (`<tool_`) is held back and never emitted; text before a call is emitted (trailing whitespace before the call dropped), text after continues as content.
- **S12d-R004 Multiple calls:** several blocks give several calls, in order, with distinct ids `call_<24 hex>`.
- **S12d-R005 Cut call:** if generation ends inside a block, the held text is emitted as content and no call is produced; `finish_reason` stays what it was (`length`).
- **S12d-R006 OpenAI shape:** non-stream `message.tool_calls = [{id, type:"function", function:{name, arguments:<JSON string>}}]` (arguments as Python `json.dumps(ensure_ascii=False)` text), `content` null when empty; stream: one chunk per call with `delta.tool_calls=[{index, id, type, function:{name, arguments}}]`; `finish_reason:"tool_calls"` iff at least one call completed and the model stopped (not `length`).
