# strata-server: findings (read-only survey; nothing was built or run, every "BUG" is from reading the code)

Paths are under `crates/strata-server/src/`.

### S01 MCP round: a completed own call does not stop the MCP calls (BUG, BURIED)
Sites: mcp_loop.rs:194-224 (only offered calls are pushed into `calls`), mcp_loop.rs:277-285 (`own_done`, `tool_calls +=`); the real count is `own_completed` (mcp_loop.rs:113, 206)
What: `own_done` filters `calls` for names not in `offered`, so it is always 0. One generation with a complete own call and a complete MCP call runs the MCP tool and starts another round, against S12g-R017; the own call was already sent to the client but is missing from the next round's conversation (`append_round` gets only the MCP calls), and the per-round own counters reset. `totals.tool_calls` also adds 0 for every own call delivered on the MCP path. tests/mcp_loop.rs has no mixed-round case.
Helper: `fn round_decision(mcp_complete: usize, own_completed: usize, cancelled: bool, finish: &str, rounds: usize, limit: usize) -> RoundStep /* Run | Limit | Finish */` in chat_mcp.rs beside `mcp_finish`.
Tests it allows: own+MCP both complete -> Finish; cut own + complete MCP -> Run; rounds == limit -> Limit; length/cancelled -> Finish.
Behaviour change: the spec wins: mixed rounds skip the MCP calls; `tool_calls` counts own calls (`own_started`).
Hot path: no

### S02 `/v1/vram` without the governor budgets with different byte counts from a governed load (BUG?)
Sites: hip.rs:2621-2627 (fallback), hip.rs:3133-3143 and 3197-3224 (governed), vram_governor.rs:14 (`initial_expert_budget`), hip.rs:3116
What: the fallback subtracts every non-expert tensor (`expert_split_bytes`), including `per_layer_token_embd` which is streamed from the host (14.6 GB on the Qwen4 pack by the comment at hip.rs:3130), plus a flat 128 MiB and no KV estimate. The governed path uses `device_non_expert_bytes` + KV + 2,560 MiB. Trigger (arithmetic, not run): governor off, model unloaded or not placed per expert, Qwen4 on a 16 GB card: budget goes to about 0 and the next load keeps no expert on the card.
Helper: call `vram_governor::initial_expert_budget(free, reserve, fixed, None, expert)` with `fixed = device_non_expert_bytes + kv + allowance`; pure `fn fallback_fixed_bytes(set, context, kv) -> u64` in hip.rs.
Tests it allows: a file with a large `per_layer_token_embd` gives a non-zero budget; reserve > free gives 0.
Behaviour change: the governed rule wins (the allowance size is a choice to make: 128 MiB against 2,560 MiB).
Hot path: no

### S03 A cancel during prefill keeps the previous request's logits with the new history (BUG?)
Sites: device_seq.rs:562, 577, 593 (return before `set_last` at 627); gpu.rs:1055-1057 (`GpuSeq::reset` leaves `last`), gpu.rs:954-964; vulkan.rs:480-482 and hip.rs:959 (`reset` clears `last`); device_seq.rs:468, 482; save sites gpu.rs:840, vulkan.rs:248, hip.rs:2765
What: `prefill` advances the history but not `last`, and a cancelled request returns `Ok`. Stale row with new history: on wgpu after any mid-prefill cancel (reset does not clear it); on Vulkan and HIP when the live session was extended without a reset (device_seq.rs:468) and cancelled after at least one prefill piece; after a reset there they are left with an empty row. `slot_save` then writes the new ids with old or empty logits. A recurrent wgpu or Vulkan restore keeps them in `snapshots`, so a request with exactly those ids would be seeded from them (device_seq.rs:482). Confirmed by reading only; not run.
Helper: state transition: clear `last` whenever the history moves without a logits row; save side `check_slot_logits` (S05).
Tests it allows: with the device_seq `Mock`: run, then send a prompt that extends it and cancel after one piece; `last` must be empty.
Behaviour change: a save right after a cancelled prefill is refused or carries no logits.
Hot path: no

### S04 HIP slot restore is not kept as a saved session, so a recurrent model loses it (BUG?)
Sites: hip.rs:2786-2796 (no `snapshots.push`), gpu.rs:889-895 (pushes when recurrent, S19-R105), vulkan.rs:276 (always pushes); device_seq.rs:468 and 472-490
What: for HIP qwen4exp/qwen35: restore, then send the identical prompt. `req.ids.len() > common` is false, so `run_request` looks in `snapshots`, which lacks the restored session, resets and reads the whole prompt again. An extending prompt is fine (live state).
Helper: `fn keep_restored(recurrent: bool) -> bool` is too thin; better one method on `SnapshotCache`/device_seq that all three restores call (`remember_restored(&mut cache, recurrent, ids, bytes)`).
Tests it allows: restore on the Mock recurrent sequence, then an identical request reports `cached_tokens == len`.
Behaviour change: the wgpu rule wins (push when recurrent).
Hot path: no

### S05 "May this session be saved or restored" differs per engine (REPEATED, BUG?)
Sites: cpu.rs:1027-1038 (logits length == vocab, else refused); no such check at gpu.rs:883-888, vulkan.rs:269-275, hip.rs:366-435. hip.rs:2760 refuses `failed`; gpu.rs:842-861 and vulkan.rs:245 check only an empty history. gpu.rs:840 and vulkan.rs:248 save `unwrap_or_default()` logits. hip.rs:2798-2803 marks failed on a device fault at restore; vulkan.rs:272 maps every error to `Refused` and leaves the sequence usable. Vocabulary rows: cpu.rs:755, cpu.rs:1027, gpu.rs:354, hip.rs:1895.
What: a session file with a short logits row is refused only by the CPU engine (the comment there says why). The Vulkan server layer can save a sequence whose last step failed (`live.failed` is its own flag; `VkBonsai::state`, strata-vulkan/src/engine.rs:948, was not read past its start).
Helper: `fn check_slot_logits(len: usize, vocab: usize) -> Result<(), SlotFail>`, `fn can_save(history_len: usize, failed: bool) -> Result<(), SlotFail>`, `fn vocab_rows(set: &GgufSet, tok: usize) -> usize` in slots.rs.
Tests it allows: len 0 / vocab-1 / vocab; failed with history; dims[1] missing.
Behaviour change: CPU's length rule and HIP's failed rule win.
Hot path: no

### S06 A worker that dies without Done/Failed is recorded "completed" on two APIs (BUG)
Sites: chat.rs:211-215 (calls `monitor.error`); messages.rs:113-118 and responses_api.rs:209-211, the `(None, None)` arm (do not)
What: `Monitor::drop` then finishes the record as `completed` with no status. responses_api.rs:267-272 and 318-328 do record it, so the Responses handler disagrees with itself.
Helper: `fn no_result(monitor: &Monitor) -> ApiError` (records, returns) in generation.rs; the pure part is small, the value is one rule.
Tests it allows: each API with an engine that panics outside the catch: record state is `error`, status 503.
Behaviour change: chat's rule wins.
Hot path: no

### S07 Origin lists are normalised in one of three places (BUG?)
Sites: security.rs:193-196 (`own_page_origin` trims entry and trailing `/`), security.rs:158-159 (`origin_allowed` compares the entry raw), guard.rs:85-89 (`cors_listed` compares raw), security.rs:124-128 (`host_names_for` keeps the path, so `host_name` returns "")
What: `trusted_origins = ["https://a.example/"]` passes the MCP own-page rule but not the keyless POST check, and adds no host name. The same entry in `cors_origins` never gets CORS headers. No normalisation found in strata-config or serve.rs.
Helper: `fn origin_listed(origin: &str, list: &[String]) -> bool` (both sides trimmed of blanks and trailing `/`) in security.rs; `host_names_for` uses the authority only.
Tests it allows: entry with slash, with blanks, `*`, different scheme.
Behaviour change: `own_page_origin`'s rule wins; `*` stays as it is per list.
Hot path: no

### S08 KV residency architectures: wgpu takes qwen3, HIP refuses it (BUG?)
Sites: device.rs:466-470 (`Qwen3Moe|Qwen3|Qwen2Moe|Mixtral`), hip.rs:1102 (`Qwen3Moe|Qwen2Moe|Mixtral`); strata-hip/src/moe.rs:53-57 maps `Qwen3` to the same MoE engine
What: `device.kv_resident` on a dense qwen3 file is accepted by wgpu and refused by HIP with "for the attention-only engines, not qwen3". S07-R005 only says "built for the dense device engine". Not sure it is an oversight (dense qwen3 window on HIP may be untested).
Helper: `fn has_kv_window(arch: Arch) -> bool` in device.rs (or model_support.rs).
Tests it allows: table over every `Arch`.
Behaviour change: HIP would accept qwen3 (needs a device check first).
Hot path: no

### S09 Responses tool-call arguments break their own spec and differ from the other two APIs (REPEATED, BUG)
Sites: responses.rs:183-197 (`arguments_of`), openai.rs:83-94 (`tool_arguments`, also used by anthropic.rs)
What: S12c-R005 says a non-object or unparsable string is kept as `{"arguments": raw}`. `arguments_of` keeps the parsed value for a parsable non-object: `"[1, 2]"` gives `{"arguments":[1,2]}` against `{"arguments":"[1, 2]"}` in chat. A non-string, non-object value is a 400 in Responses and wrapped in chat/Anthropic.
Helper: `arguments_of` = the 400 check, then `openai::tool_arguments`.
Tests it allows: `"[1]"`, `"3"`, `"null"`, `""`, `[1]`, `{"a":1}` through both.
Behaviour change: the rendered prompt changes for parsable non-objects (to the spec's form); the 400 can stay.
Hot path: no

### S10 `tool_choice: none` is read three ways although `choice_of` reads all shapes (REPEATED)
Sites: openai.rs:269 (string only), responses.rs:543 (string only), anthropic.rs:202-207 (object only), toolcall.rs:963 (`choice_of`, both)
What: chat with `{"type":"none"}` or Anthropic with `"none"` keeps the tools offered. Those are foreign shapes per API, so impact is small.
Helper: `pub(crate) fn offers_no_tools(choice: Option<&Value>) -> bool { choice_of(choice).0 == "none" }` in toolcall.rs.
Tests it allows: string, object, null, unknown.
Behaviour change: the lenient `choice_of` rule wins.
Hot path: no

### S11 Tool declaration validation differs per API (REPEATED)
Sites: openai.rs:235-262, anthropic.rs:181-198, responses.rs:455-497
What: empty name: accepted by chat and Anthropic, 400 in Responses. `null` schema: fine in chat, 400 in Anthropic (`input_schema: null`; spec S12b-R008 says non-object is 400), replaced by an empty schema in Responses, which also silently replaces a string or array. The name requirement is written three times.
Helper: `fn tool_template(name: Option<&str>, schema: Option<&Value>) -> Result<(&str, Option<&Value>), ToolFault>` in openai.rs, each API mapping the fault to its envelope.
Tests it allows: "", missing, null/array/string schema per API.
Behaviour change: only if empty names are refused everywhere; the schema differences should be kept or decided per spec.
Hot path: no

### S12 Content parts, system turns and the user-turn rule are three parsers (REPEATED)
Sites: openai.rs:122-150, anthropic.rs:49-58 (`text_of`), responses.rs:93-139; user-turn check openai.rs:225, anthropic.rs:175-179, responses.rs:421; system openai.rs:188-195, responses.rs:403-419
What: a non-text block inside Anthropic `system` or `tool_result` content (an image) is silently dropped, while a top-level image is a 400 there and in both other APIs. Leading system/developer messages merge in Responses and become user text in chat (both as specified). The "unless it contains tool results" exception in S12a-R007 looks like a stale spec line (the comment at openai.rs:223-224 calls accepting such histories the old bug). S12b-R007 asks both for a 400 on other roles and for late system messages to become user text; `parse_messages_request` returns 400 for a `system` role (not sure which is meant).
Helper: `fn block_text(blocks) -> Result<String, BlockFault>` for Anthropic's nested content; `fn has_user_turn(&[Value]) -> bool` in openai.rs.
Tests it allows: image inside tool_result; tool-only history per API.
Behaviour change: nested image becomes a 400 (the others' rule).
Hot path: no

### S13 Reasoning effort is read by several rules; Responses reports a bad word wrongly (REPEATED, BUG?)
Sites: state.rs:115-126 (chat: any non-null `reasoning` object counts), state.rs:139-144 (Responses: only `reasoning.effort`), openai.rs:276-293 (parser reads only `reasoning.effort`), anthropic.rs:215-228, responses.rs:592-596
What: chat with `"reasoning": {}` blocks the shared default effort while the parser finds no effort; this is what S21-R010 specifies for chat, so keep it. The bug is the message: Responses rewrites every `effort_kwargs` error to "expected a string", so `"very high!"` gets the wrong message.
Helper: `fn has_effort(body: &Value, api: ApiKind) -> bool` in state.rs; `effort_kwargs(v, field_name, kwargs)`.
Tests it allows: `{}`, `{"summary":..}`, `{"effort":null}`, bad word per API.
Behaviour change: the error message only; the merge rules stay as S21-R010 has them.
Hot path: no

### S14 Sampling ranges are written three times (REPEATED)
Sites: openai.rs:342-365, config.rs:98-105, webapp.rs:102-119 (and seed: openai.rs:383-389, webapp.rs:120)
What: top_p, top_k and min_p agree today (kept in step by a comment); temperature is `>= 0` in the first two and `0..=2` in the web settings (S21-R009: upstream's set, so deliberate).
Helper: `fn top_p_ok(f64)`, `top_k_ok`, `min_p_ok`, `temperature_ok` in a `sampling_limits` module.
Tests it allows: each bound and NaN once instead of per caller.
Behaviour change: none (keep the web cap separate and named).
Hot path: no

### S15 Expert-profile option rules exist per engine (REPEATED, BURIED)
Sites: minutes to Duration device.rs:519-529, device.rs:691-701, offload_device.rs:119-128; "save_every needs save" device.rs:682, hip.rs:1684, gpu.rs:302, offload_device.rs:113; "needs a budget" device.rs:662-681, hip.rs:1698-1711, gpu.rs:291-301; segment rule device.rs:704-717, hip.rs:1691
What: the copies agree; texts differ. The whole `hip_attempt` chain (device.rs:647-752) is behind `cfg(feature = "hip")`, so the default test build cannot reach it.
Helper: `fn save_interval(Option<f64>) -> Result<Option<Duration>, Refusal>` and `fn check_profile_options(req, budgeted: bool) -> Result<(), Refusal>` in device.rs, not feature-gated.
Tests it allows: NaN, negative, 0, 1e300 minutes; each missing-dependency pair.
Behaviour change: none.
Hot path: no

### S16 HIP resize and governor arithmetic is only reachable with a card (BURIED)
Sites: hip.rs:2263-2269, 2208-2210, 2558-2567 (shrink/grow by reserve, the shrink closure twice); hip.rs:2543-2549 (`others`, `room_to_ceiling`); hip.rs:2423-2426 (count decay); hip.rs:2341 (which failed resize unloads: by `e.contains("expert segment")`); hip.rs:2359
What: all pure arithmetic between a device read and a device call; `vram_governor.rs` already holds `settle` and `Governor::observe`, these are not there.
Helper: `shrink_to(free, reserve) -> Option<(bool,u64)>`, `toward_reserve(..)`, `others_bytes(total, free, ours)`, `decay(c: u64) -> u64`, `unload_after_resize(grow, err) -> bool` in vram_governor.rs.
Tests it allows: free == reserve; ours > total - free; decay of u64::MAX; a grow error with and without the segment text.
Behaviour change: none.
Hot path: no

### S17 Pin, turn boundary and retained-size rules (REPEATED, BURIED)
Sites: prepare.rs:264 (`n >= len-1` unusable), cpu.rs:1211-1215 (`p+1 < len`, checkpoint, entries >= 3), prompt_cache.rs:230-232 (`p < n-1`), device_seq.rs:545-547 (`p < n`, `p > reused`); turn cpu.rs:1204-1207 against device_seq.rs:777 (the 256 minimum is deliberate); snapshot size cpu.rs:1045-1048 and 1191-1194
What: the device filter allows `p == n-1`, which the others refuse; only `resolve_prefix` upstream keeps it out. The CPU pin filter has no test of its own.
Helper: `fn usable_pin(pin, len, checkpoint) -> Option<usize>` and `fn retained_bytes(state, ids, logits) -> usize` in prompt_cache.rs.
Tests it allows: p = 0, len-2, len-1, len.
Behaviour change: none in practice (the stricter bound wins).
Hot path: no

### S18 MCP result shaping and tool-list paging are behind a live transport (BURIED)
Sites: mcp.rs:702-747 (error prefix, cap, truncation note), mcp.rs:844-875 (one `tools/list` page), mcp.rs:496-505 (restart backoff)
What: decisions reachable only through a server process; the hub tests cover some of them end to end.
Helper: `fn shape_result(text: String, is_error: bool, cap: usize) -> (String, usize, bool)`, `fn parse_tools_page(&Value) -> (Vec<RawTool>, Option<String>)` in mcp.rs.
Tests it allows: cap 0, exactly cap, multi-byte at the cap, empty error text; empty cursor, nameless tool.
Behaviour change: none.
Hot path: no

### S19 The capped line reader is written twice, sync and async (REPEATED)
Sites: mcp.rs:1318-1355, mcp.rs:1624-1661
What: identical rule (cap, discard to newline, EOF); neither is a reference for the other.
Helper: `fn take_line(out: &mut Vec<u8>, buf: &[u8], cap: usize, discarding: &mut bool) -> (usize /*consume*/, bool /*done*/)`.
Tests it allows: newline at cap-1/cap/cap+1, split across buffers, EOF while discarding.
Behaviour change: none.
Hot path: no

### S20 Request rates computed in several places (REPEATED)
Sites: metrics.rs:1513-1518, 1529-1533, 1561-1562 (decode), metrics.rs:1524-1527 and 1584/1601-1602 (prefill)
What: same `(tokens-1)/decode` and `computed/ttft` guards, written as `if` and as `then`; they agree.
Helper: `fn decode_rate(completion: usize, secs: f64) -> Option<f64>`, `fn prefill_rate(prompt, reused, ttft: Option<f64>) -> Option<f64>` in metrics.rs.
Tests it allows: 0/1/2 tokens, zero time, reused > prompt.
Behaviour change: none.
Hot path: no

### S21 `STRATA_QWEN35_MTP` draft depth per engine (REPEATED)
Sites: hip.rs:1228-1244, vulkan.rs:147-159
What: same parse, default 3 and `.min(7)`; HIP turns the default off above a 32768-cell context (ADR 0045, item 14), Vulkan does not (not sure whether Vulkan needs it). An unparsable value counts as unset in both.
Helper: `fn mtp_depth(env: Option<&str>, context: usize, limit: Option<usize>) -> (usize, bool /*explicit*/)` in spec_support.rs.
Tests it allows: unset at 32768/32769, "0", "9", "x".
Behaviour change: none.
Hot path: no

### S22 A streamed and a final tool parse type values by two copies of one rule (REPEATED)
Sites: toolcall.rs:617-625 (`parse_template`), toolcall.rs:1094-1100 and 1154-1158 (`Streamed`)
What: "declared string stays text, else JSON, else text". They agree; if they drift, streamed arguments differ from the final call.
Helper: `fn typed_value(raw: &str, declared_string: bool) -> Value` in toolcall.rs.
Tests it allows: "1", "01", "{", declared string "true".
Behaviour change: none.
Hot path: yes (per parameter, not per token)

### S23 Existing helpers not used (REPEATED)
Sites: metrics.rs:1826 (label escape without `\n`; `escape` is at metrics.rs:1046), device_seq.rs:426-431 (common prefix; `prompt_cache::lcp`), toolcall.rs:164 and think.rs:49 (`holdback`, identical)
What: only the first differs in behaviour: a model name with a newline breaks the `vllm:` lines.
Helper: use `escape`, `lcp`, one `holdback`.
Tests it allows: model name with a newline in the exposition.
Behaviour change: the newline is escaped.
Hot path: no (holdback: yes)

### S24 Response events: deferred reasoning is dropped on a failure in Responses only (REPEATED)
Sites: anthropic.rs:426-428 (`Failed` flushes deferred), responses.rs:1125 and 1131-1139 (`fail` does not)
What: reasoning that re-opened inside a tool argument is lost from a failed Responses stream. Cosmetic.
Helper: none needed; flush in `Out::Failed`.
Tests it allows: CallStart, reasoning piece, Failed on both encoders.
Behaviour change: Anthropic's rule wins.
Hot path: no
