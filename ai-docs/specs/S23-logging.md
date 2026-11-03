# S23 Logging (steps 1-4 of the logging and metrics plan)

Status: logging implemented (`strata_server::logging`, `[log]` in `strata-config`); step 3 (step stats and the new `strata:` series) and step 4 (`[metrics] file`, the per-request records) are at the end of this file. The decision record is [ADR 0020](../decisions/0020-logging-and-metrics.md).

- **S23-R001 Config keys:** `[log]` has `level` (tracing filter, default `info`), `format` (`text` default, or `json`) and `file` (path; unset or empty = off). They are not editable in the settings view.
- **S23-R002 Validation:** `log.format` outside `text|json` and non-text values are config errors naming the key; an empty `log.file` is accepted and means no file. `log.level` is checked as a filter when the logger starts (a bad one warns and falls back to `info`), not by the config parser.
- **S23-R003 Filter precedence:** `STRATA_LOG`, when set and valid, wins over `log.level`; an invalid `STRATA_LOG` warns and falls back to `log.level`, then `info`.
- **S23-R004 Formats and file sink:** stderr gets text or JSON lines per `log.format`; `log.file` adds a non-blocking sink of JSON lines with daily rotation (`tracing-appender`; the date is appended to the file name, so `strata.log` becomes `strata.log`), written alongside stderr. Request events carry `request_id` as a JSON field. Prompts, answers and keys are never logged (S15-R006).
- **S23-R005 Never fatal:** an unwritable `log.file`, a bad level or a second initialisation warns (when a subscriber is installed) and the process continues with stderr logging.

Caveat: the file is only flushed while the `LogGuard` lives (held by `serve` for the process); a hard kill (SIGKILL, a crash) can lose the last buffered lines. `serve` ends normally on Ctrl-C and on SIGTERM (what `strata stop` sends; Unix), so the guard drops and flushes on those. No size-based rotation or retention: old dated files stay until removed.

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
- **S23-R017 Model:** `strata:model_info{arch,device,quant} 1` (`quant` only when known) and `strata:load_seconds` from `Engine::load_info`, once loaded; both are absent after an idle unload (the engines clear their load info).
- **S23-R018 Wired / not wired:**

| Series | State |
|---|---|
| histograms R011, `http_requests_total`, `errors_total`, `tool_calls_total`, `mcp_calls_total`, `slot_ops_total`, reused `prefix` and `slot` | wired (all backends) |
| `step_seconds_total{phase=sample}` | wired on the CPU, GPU and HIP engines: `decode` times each sampler call (`Decoder::note_sample`); the prompt-read feeds sample nothing |
| `step_seconds_total{phase=forward}` | wired on the CPU, GPU and HIP engines. On the CPU engine it is the whole feed call (prefill chunks and decode: only `cpu.rs` times the prefill, via `add_phase`); on HIP it is the decode feed calls only (`Timed`; the HIP prompt read is not timed); the CPU model fuses embed, layers and head inside one batched call and splitting it would put timers in the reference engine, so it stays one phase. On the wgpu engines the prompt read is not timed; in decode, `forward` is the part of a feed call that no reported phase accounts for (the device engines that report a split), or the whole call (the CPU engine, and any engine that reports no split). Phases and `forward` never cover the same seconds (`Timed`) |
| `step_seconds_total{phase=embed|layers_device|layers_cpu|head}` | wired on the per-token decode step of the wgpu engines (`qwen3moe`, `qwen2moe`, `mixtral` via `HybridEngine::take_phase_secs`; `qwen4exp` and `qwen35moe` via `Hybrid4Engine`/`Hybrid35Engine::take_phase_secs`) and of the HIP dense families (`qwen3moe`, `qwen2moe`, `mixtral` via `take_phase_secs` on `HipQwen3Moe`/`HipMoe`). Each device part ends at a readback (a sync), so the host timers see the device work. `layers_device` covers the device work up to that readback (the device embedding and layers and, at K = N on the wgpu dense engines, the device head; on HIP, the host embedding too when the table is read on the host); `embed` is the host embedding on `qwen4exp` and `qwen35moe` (and the CPU lookup of a K = 0 wgpu engine); `layers_cpu` is the CPU layers; `head` the CPU head. Not split: the prompt read (the server's decode timer discards it, so it lands in no phase) and the dense wgpu verify windows (`window_logits` runs its S19-R108 chunks untimed, so the time lands in `forward`). The HIP server runs a verify window token by token through the timed step (`feed_all` calls `seq.step` per token), so it is split; the batched chunk path (`step_rows`) is timed too, but the server reaches it only through the prompt prefill, which the decode timer discards. The recurrent engines also run their windows token by token through the timed step. Not wired: the CPU engine (the reference engine stays untimed inside, ADR 0020 decision 4), and HIP `qwen4exp` and `qwen35moe` (their steps are not instrumented yet; the HIP build and device are available here, so this is remaining work, not a measurement limit) |
| `layers_on_device` | wired on the wgpu engines (`split_k`) and HIP (`device_layers`) |
| `device_lost_total` | wired on the wgpu engines (`device_lost`); not on HIP |
| `oom_retries_total` | wired on the wgpu engines from `Placement::retries` at load (via `Engine::load_info`, which carries the engine's cumulative total over every load, summed with any per-request value; the series never decreases across an unload and reload); not on the CPU and HIP engines (no such retry) |
| `expert_cache_{hits,misses,read_bytes}_total` | not wired: the engines keep routing counts per expert (for the adaptive tier), not hit/miss/bytes counters, and the HIP expert cache has no counters |
| `spec_rounds_total{drafter}` | wired on the CPU, GPU and HIP engines: verify windows (`feed_all` or traced all-row feeds) counted by `Timed`; `drafter` = `lookup` or `mtp`, present only for a request that drafted |
| `spec_accept_ratio{drafter}` | wired where the drafter counts proposals (MTP everywhere, the device lookup drafter); the CPU lookup drafter proposes no countable drafts, so it has rounds but no ratio. Without any drafter label the old unlabelled all-drafters ratio is emitted |
| `prompt_cache_reused_tokens_total{kind=checkpoint}` | wired on the CPU engine (S23-R014): a lookup that mounts a schedule checkpoint (S10-R011) reports its tokens as `checkpoint`; a prompt-end snapshot is `prefix` (the series reports `Some(0)`). `prefix` is then the reuse minus the checkpoint part. Not wired on the wgpu, HIP and recurrent engines: they report one count (their own saved sessions, S19-R105, and the `strata_prefix` pin are `prefix`), so no `kind=checkpoint` series is emitted there |
| `kv_bytes{place=host}` | wired on the CPU engine for the families whose state splits the attention KV out (`qwen3moe`, `qwen2moe`, `mixtral`, `qwen35moe`): the attention KV bytes the request's sequence held at its end (the cells written, the `Vec` bytes, not a reserved capacity; recurrent state is not counted). The last request's value, a gauge. Not wired for `qwen4exp` (its state type does not split the KV out) and not wired on the device engines (their KV is a reserved ring; no used-byte count is kept, and a capacity figure would be a different quantity). `place=device` is not emitted anywhere |
| `model_info` `quant` label, `load_seconds` | wired on the CPU, GPU and HIP engines (`quant` = lower-case GGML type holding most tensor bytes) |

Tests: `crates/strata-server/tests/step_metrics.rs` and the unit tests in `src/engine.rs` (exposition validity, label escaping, merge, absence, a mock engine with steps, the CPU engine on the synthetic qwen3moe file). The existing `vllm:*` series and tests are unchanged; `docs/monitoring` dashboards query only `vllm:` and the old `strata:` names.

## Step 4: per-request records (`metrics.jsonl`)

Off by default. With `[metrics] file`, every finished request appends one JSON line (`strata_server::request_log`). The records are a second, separate file from the log: `log.file` keeps its daily rotation and has no size rotation or retention (the caveat above); `metrics.file` has size rotation and keeps a bounded number of copies.

- **S23-R019 Config:** `[metrics]` has `file` (path; unset or empty = off, the default), `max_size_mib` (default 100, at least 1) and `keep` (rotated copies, default 5, 0 to 1000; 0 keeps none). They are config keys, not editable in the settings view. Parent directories are created.
- **S23-R020 Record shape and timing:** one object per line with `ts` (epoch milliseconds, UTC; no RFC 3339, the server has no time crate), `request_id` (the server's request number, the `request_id` of the log events, not the `chatcmpl-` id), `api` (`openai|anthropic|responses|other`), `path`, `model`, `device` (`cpu|gpu|hip`), `layers_on_device`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `queue_seconds`, `prefill_seconds`, `decode_seconds`, `total_seconds`, `ttft_seconds`, `prefill_tok_s`, `decode_tok_s`, `draft_proposed`, `draft_accepted`, `tool_calls`, `finish_reason`, `outcome` and `step_seconds` (a map per wired phase). Seconds are rounded to microseconds. `prefill_seconds` is the same interval as the `strata:prefill_seconds` histogram; `ttft_seconds` adds the queue wait; `total_seconds` is the `strata:request_duration_seconds` interval. Fields are omitted, never zeroed, when unmeasured: `device` before a load is known, `layers_on_device` where no backend reports it, the first-token timings and `decode_tok_s` without a first token (or below two tokens), and `step_seconds` when no phase was measured. The draft and tool-call counts are 0 when the request had none.
- **S23-R021 Off the request path:** the request hands its finished record to a bounded queue (1024) with `try_send` and never waits. One writer thread serialises, appends and flushes each record; dropping the `RequestLog` (normal shutdown) closes the queue and waits up to 3 s for the writer to drain it. `RequestLog::dropped()` is still not exported to `/metrics`. A full queue drops the record and counts it (`RequestLog::dropped`); the first drop warns (`strata::request`).
- **S23-R022 Size rotation:** before a record that would take the file past `max_size_mib` is appended, the file moves to `<path>.1`, the older copies shift up, and the copy beyond `keep` is removed; `keep = 0` removes the file instead. A single record larger than the limit is still written, to a fresh file. Each rotation reopens the path, so the size is the file's own.
- **S23-R023 Never fatal:** a bad path (a parent that is a file, an unwritable directory) warns once and the server runs without records; so does a failed write, after which the next record retries the open. The router warns; nothing stops.
- **S23-R024 Every finished request:** the record is written where `Metrics::end` runs, so every path that ends a request writes one: `ok` (the generation ran to its end, including a stop string), `cancelled` (the client went away before the end) and `error` (the engine failed, panicked or went silent). The device comes from the engine's load info, read at each end, so it is known without a `/metrics` scrape. Each request starts a fresh accumulator in `begin`; `extras`, `drafts` and `steps` fill it, and the MCP loop's rounds are merged into one record (steps, draft counts and cached tokens are summed over the rounds; `prompt_tokens` and the prefill rate are the first round's, so the rate divides the first round's computed tokens by the first round's time).
- **S23-R025 Privacy:** a record holds identifiers, sizes, timings, counts and the finish and outcome names only. No prompt, answer, reasoning, tool name or argument, and no key. The model name and the path are the only strings besides the finish reason.

Tests: unit tests in `src/request_log.rs` (shape and omissions, size rotation with `keep` 2, `keep` 0, the full-queue drop count, the bad-path error) and `tests/request_records.rs` (the default-off mapping and the 100 MiB and 5 defaults; a CPU synthetic engine run through the router writing two lines that parse as JSON with the expected fields, the phases and the device; the privacy check with a prompt, an answer and a tool name; an engine panic recorded as `error`; a `cancelled` record from `Metrics::end` directly; a bad path that still answers). Not tested: the MCP loop's own record through HTTP (it shares `end`), a client disconnect through HTTP (only `Metrics::end` with `Disconnected`), and the file's behaviour under a real full disk.

## How to inspect performance

The design and the not-wired list are in [ADR 0020](../decisions/0020-logging-and-metrics.md). The GPU and HIP phase
timers have no real-hardware measurement yet, so the phase series from those engines are not performance evidence.

Config (the server's config file):

```toml
[log]
level = "info"                            # "strata::engine=debug,info" adds the prefill/decode spans
format = "json"                           # stderr as JSON lines
file = "/var/log/strata/strata.log"       # daily: strata.log.YYYY-MM-DD; no size limit or retention

[metrics]
file = "/var/log/strata/metrics.jsonl"    # one JSON line per finished request
max_size_mib = 100
keep = 5                                  # metrics.jsonl.1 .. metrics.jsonl.5
```

Mean decode speed over the current records file (lines without a decode rate are skipped; rotated copies are separate
files, so pass them too if needed):

```sh
jq -s '[.[].decode_tok_s | select(. != null)] | if length == 0 then null else add / length end' /var/log/strata/metrics.jsonl
```

This is an unweighted mean of per-request rates (`decode_tok_s` = (completion tokens - 1) / decode seconds). Per
request: `jq -c '{request_id, device, prefill_tok_s, decode_tok_s, outcome}' /var/log/strata/metrics.jsonl`.

Scraping `/metrics` (Prometheus text; the colon is part of the name):

- `strata:decode_tokens_per_second_{bucket,sum,count}` and `strata:prefill_tokens_per_second_*` (label `model_name`).
  A mean over a window: `rate(strata:decode_tokens_per_second_sum[10m]) / rate(strata:decode_tokens_per_second_count[10m])`.
  That is a mean of per-request rates, the same as the `jq` line.
- `strata:request_duration_seconds_*`, `strata:queue_wait_seconds_*`, `strata:prefill_seconds_*`.
- `strata:step_seconds_total{phase}`: seconds per phase, only for the phases a backend reports (R018).
- `strata:layers_on_device`, `strata:vram_used_bytes{gpu}`, `strata:vram_free_bytes{gpu}`, `strata:model_info{arch,device,quant}`, `strata:load_seconds`.
- `strata:spec_rounds_total{drafter}` and `strata:spec_accept_ratio{drafter}` (gauge).
- `strata:device_lost_total`, `strata:oom_retries_total`, `strata:http_requests_total{api,status}`, `strata:errors_total{kind}`,
  `strata:prompt_cache_reused_tokens_total{kind}`.

The `vllm:*` series are unchanged. Series absent from the scrape are unmeasured, not zero (R018 lists the ones never
wired).
