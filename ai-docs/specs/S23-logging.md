# S23 Logging (step 1 of the logging and metrics plan)

Status: logging implemented (`strata_server::logging`, `[log]` in `strata-config`); step 3 (step stats and the new `strata:` series) is at the end of this file.

- **S23-R001 Config keys:** `[log]` has `level` (tracing filter, default `info`), `format` (`text` default, or `json`) and `file` (path; unset or empty = off). They are not editable in the settings view.
- **S23-R002 Validation:** `log.format` outside `text|json` and non-text values are config errors naming the key; an empty `log.file` is accepted and means no file. `log.level` is checked as a filter when the logger starts (a bad one warns and falls back to `info`), not by the config parser.
- **S23-R003 Filter precedence:** `STRATA_LOG`, when set and valid, wins over `log.level`; an invalid `STRATA_LOG` warns and falls back to `log.level`, then `info`.
- **S23-R004 Formats and file sink:** stderr gets text or JSON lines per `log.format`; `log.file` adds a non-blocking sink of JSON lines with daily rotation (`tracing-appender`; the date is appended to the file name, so `strata.log` becomes `strata.log`), written alongside stderr. Request events carry `request_id` as a JSON field. Prompts, answers and keys are never logged (S15-R006).
- **S23-R005 Never fatal:** an unwritable `log.file`, a bad level or a second initialisation warns (when a subscriber is installed) and the process continues with stderr logging.

Caveat: the file is only flushed while the `LogGuard` lives (held by `serve` for the process); a hard kill can lose the last buffered lines. No size-based rotation or retention: old dated files stay until removed.

## Step 2: events and spans

Targets: `strata::load`, `::request`, `::engine`, `::device`, `::cache`, `::http`, `::mcp` (no `::mcp` event added in step 2). Levels: info is lifecycle only (model load with arch/device/file size/seconds, device placement summary, serve start, request start/end); debug is prefill chunk timing, prefix/session decisions, out-of-memory retries, device loss and CPU replay, and one http event per request; trace is reserved for per-token events and must sit behind `tracing::enabled!` (none exist yet).

- **S23-R006 No eprintln in library paths:** the lib code of `strata-server`, `strata-gpu` and `strata-hip` (everything before the first `#[cfg(test)]`) contains no `eprintln!`; the `before_load` hook output, the serve lifecycle lines (`loading`, `serving ... on`, `device ...: summary`, `device auto: using the CPU engine`, the no-API-key warning, the `open_browser` warning) are `tracing` events. Left as printed output: non-server CLI commands (`generate`, `monitor --once`, `wrote ...`, errors on exit), config warnings and the `STRATA_*` notice (printed before the logger exists), the `launch` command's preset warning (it runs before any server process), and the MCP stdio server's `ready` line.
- **S23-R007 http event:** every request that passes the router's guard emits one `strata::http` debug event with `method`, `path`, `status` and `seconds` (to the response head; a stream continues after it). No headers, bodies or keys.
- **S23-R008 Span structure:** `load{model}` wraps each engine's model load; `request{request_id, path, model}` is created and entered on the generation worker thread for the whole generation (not inherited from the HTTP task), so the request start/end, draft and tool-call events carry it; the CPU, GPU and HIP server engines open the child spans `prefill{prompt_tokens}` and `decode{max_new}` (target `strata::engine`, debug). The CPU reference engine crate (`strata-engine`) has no events or `tracing` dependency.
- **S23-R009 Privacy at every level:** with a trace-level subscriber, a request's log text contains no prompt text, answer text, tool arguments or API key (extends S15-R006).

Not done in step 2: the `request` span is not entered on the slot-restore path or the MCP loop's own accounting beyond `spawn_generation`; no `strata::mcp` events; no per-token trace events; `strata-hip` itself has no events (its device work is logged from the server engine). Tests: `crates/strata-server/tests/logging_events.rs`, `no_eprintln.rs`.

## Step 3: step stats and `strata:` series

The engines do not touch global metrics. `strata_server::engine::StepStats` (plain, `Copy`, `Default`, additive through `merge`) travels in `GenStats.steps`; the server records it with `Metrics::steps` once per generation round. Every `Option` field stays `None` until a backend measured it, and a `None` is never rendered (no fake zeros).

- **S23-R010 StepStats:** `phase_seconds` per `Phase` (`embed`, `layers_device`, `layers_cpu`, `head`, `sample`, plus `forward` = a whole pass measured as one), `expert_cache_hits|misses|read_bytes`, `layers_on_device` (a level: the later value wins on merge), `oom_retries`, `device_lost`. `merge` sums times and counters (`None + None` stays `None`), ORs `device_lost`. `Timed` wraps any `Decoder` and adds `Instant` timing per feed call to `Phase::Forward` (or, for a decoder reporting a split through `Decoder::take_phase_secs`, to those phases with `Forward` as the unattributed rest), the sampler time via `Decoder::note_sample` to `Phase::Sample`, and counts verify windows as `spec_rounds`; `StepStats.drafter` names the drafter. It changes no result (the CPU engine's greedy-token tests run through it). The CPU engine times the prefill feeds directly. Never per layer.
- **S23-R011 Histograms** (`model_name` label): `strata:request_duration_seconds` (queue entry to end), `strata:queue_wait_seconds` (ticket to engine), `strata:prefill_seconds` (engine start to first token; requests with a first token only), `strata:prefill_tokens_per_second` (uncached prompt tokens / prefill seconds), `strata:decode_tokens_per_second` ((tokens-1) / decode seconds, two or more tokens). Seconds use vLLM's 22 buckets (`BUCKETS`, 1 ms to 2560 s); the two rate histograms use `RATE_BUCKETS` = 1,2,5,10,20,50,100,200,500,1000,2000,5000,10000,20000 tokens/s.
- **S23-R012 Step counters:** `strata:step_seconds_total{phase}`, `strata:layers_on_device`, `strata:device_lost_total` (loss events, not requests), `strata:oom_retries_total`, `strata:expert_cache_{hits,misses,read_bytes}_total`, each emitted only once a backend reported it.
- **S23-R013 Requests:** `strata:http_requests_total{api=openai|anthropic|responses|other,status=1xx..5xx}` from the router guard (every response), `strata:errors_total{kind=engine|client_disconnect}`, `strata:tool_calls_total` (same source as `totals_tool_calls_total`).
- **S23-R014 Reuse and slots:** `strata:prompt_cache_reused_tokens_total{kind=prefix|slot}` (prefix = the engine's cache report, slot = tokens of ok restores), `strata:slot_ops_total{op,result}`.
- **S23-R015 MCP:** `strata:mcp_calls_total{server,result=ok|error}` from the chat tool loop; `server` is a configured name (`unknown` for an unrouted tool), at most 32 distinct values, then `other`. Label values are escaped (`\`, `"`, newline).
- **S23-R016 Device memory:** `strata:vram_used_bytes{gpu}` and `strata:vram_free_bytes{gpu}` (total - used) from the existing hardware reading (S15-R005); absent without one.
- **S23-R017 Model:** `strata:model_info{arch,device,quant} 1` (`quant` only when known) and `strata:load_seconds` from `Engine::load_info`, once loaded.
- **S23-R018 Wired / not wired:**

| Series | State |
|---|---|
| histograms R011, `http_requests_total`, `errors_total`, `tool_calls_total`, `mcp_calls_total`, `slot_ops_total`, reused `prefix` and `slot` | wired (all backends) |
| `step_seconds_total{phase=sample}` | wired on the CPU, GPU and HIP engines: `decode` times each sampler call (`Decoder::note_sample`); the prompt-read feeds sample nothing |
| `step_seconds_total{phase=forward}` | wired on the CPU, GPU and HIP engines. On the CPU engine and HIP it is the whole feed call (prefill chunks and decode); the CPU model fuses embed, layers and head inside one batched call and splitting it would put timers in the reference engine, so it stays one phase. On the wgpu engines the prompt read is not timed, and in decode `forward` is the part of a feed call no phase accounts for (a dense engine that reports a split), or the whole call (the recurrent engines). Phases and `forward` never cover the same seconds (`Timed`) |
| `step_seconds_total{phase=embed|layers_device|layers_cpu|head}` | wired on the wgpu dense engines (`qwen3moe`, `qwen2moe`, `mixtral`) for the per-token decode path only (`HybridEngine::take_phase_secs`): `layers_device` includes the device embed and, at K = N, the device head; `embed` is the CPU lookup of a K = 0 engine. Verify windows and the prompt read are not split (their time lands in `forward`). Not wired: the CPU engine (reference engine stays untimed inside), `qwen4exp`, `qwen35moe` and HIP |
| `layers_on_device` | wired on the wgpu engines (`split_k`) and HIP (`device_layers`) |
| `device_lost_total` | wired on the wgpu engines (`device_lost`); not on HIP |
| `oom_retries_total` | wired on the wgpu engines from `Placement::retries` at load (via `Engine::load_info`, summed with any per-request value); not on the CPU and HIP engines (no such retry) |
| `expert_cache_{hits,misses,read_bytes}_total` | not wired: the engines keep routing counts per expert (for the adaptive tier), not hit/miss/bytes counters, and the HIP expert cache has no counters |
| `spec_rounds_total{drafter}` | wired on the CPU, GPU and HIP engines: verify windows (`feed_all` or traced all-row feeds) counted by `Timed`; `drafter` = `lookup` or `mtp`, present only for a request that drafted |
| `spec_accept_ratio{drafter}` | wired where the drafter counts proposals (MTP everywhere, the device lookup drafter); the CPU lookup drafter proposes no countable drafts, so it has rounds but no ratio. Without any drafter label the old unlabelled all-drafters ratio is emitted |
| `prompt_cache_reused_tokens_total{kind=checkpoint}`, `kv_bytes{place}` | not wired: the engines report one cached-token count (checkpoint and prefix hits are not told apart) and no KV byte sizes |
| `model_info` `quant` label, `load_seconds` | wired on the CPU, GPU and HIP engines (`quant` = lower-case GGML type holding most tensor bytes) |

Tests: `crates/strata-server/tests/step_metrics.rs` and the unit tests in `src/engine.rs` (exposition validity, label escaping, merge, absence, a mock engine with steps, the CPU engine on the synthetic qwen3moe file). The existing `vllm:*` series and tests are unchanged; `docs/monitoring` dashboards query only `vllm:` and the old `strata:` names.
