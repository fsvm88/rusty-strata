# S23 Logging (step 1 of the logging and metrics plan)

Status: implemented (`strata_server::logging`, `[log]` in `strata-config`). The metrics half of the plan is not part of this file yet.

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
