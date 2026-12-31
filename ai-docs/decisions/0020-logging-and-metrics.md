# ADR 0020: logging and metrics

Status: **implemented.** Requirements: [S23](../specs/S23-logging.md); the wired series are its table R018.

## Context

A performance question had no answer on disk. Constraints: the CPU reference engine stays the arithmetic reference; the
request path never waits on I/O and a failed write never stops the server; no prompt, answer, reasoning, tool argument or
key reaches any log, record or metric (S15-R006, S23-R009, S23-R025); files and a `/metrics` scrape are the only sinks.

## Decision

1. **One facade, one subscriber.** Code uses `tracing`. The subscriber is built in `strata-server/src/logging.rs`,
   installed by `serve` and `launch`; the `LogGuard` lives as long as the process.
2. **Configuration (`[log]`).** `level` is a filter (default `info`, `STRATA_LOG` wins); `format` is `text` or `json` on
   stderr; `file` adds a non-blocking JSON-lines sink with daily rotation and **no size limit or retention**. A hard kill
   can lose the last buffered lines. Logging failures warn and the process continues.
3. **Targets and levels.** `strata::{load,request,engine,device,cache,http,mcp}`; `info` is lifecycle only, `debug`
   covers prefill timing, cache decisions and one event per HTTP request (no headers or bodies). Library paths use no
   `eprintln!` (`no_eprintln.rs`).
4. **Decision 4, timing outside the engine (S23-R010).** Engines return `StepStats` with optional fields; `None` is never
   rendered as zero; timers are per pass, not per layer. One approved relaxation: the CPU engines note embed, layers and
   head seconds in a thread-local accumulator (`strata_engine::phases`) with timer reads that change no computed value;
   `speculate.rs` also times each sampler call. The Vulkan engine reports no phase split.
5. **Metrics stay hand-rendered** (`metrics.rs`): the vLLM-named series plus `strata:` histograms, counters and gauges;
   a series appears only once a backend reported it.
6. **Per-request records** (`metrics.jsonl`, off by default, `[metrics] file`): one object per finished request, sent
   through a bounded channel (1024) with `try_send` to one writer thread; a full channel drops and counts. Size rotation
   (`max_size_mib` 100, `keep` 5).
7. **Privacy** applies at every level and in every sink (`logging_events.rs` at trace level, `request_records.rs`).

## Current device figures

- Expert hit, miss and read-byte counters in `/metrics` come from the Vulkan `qwen4exp` engine; other engines report
  none.
- `strata:kv_bytes` is computed from the position (cells written), not reserved capacity. The Vulkan engine reports it as
  device or host by where the family keeps its KV.
- There is no `device_lost` replay on Vulkan: a lost device unloads the engine, which reloads on the next request.

## Alternatives

`flexi_logger` (a second facade); the `prometheus` or `metrics` crates (a second registry mirroring `Metrics`); records
as `tracing` events (the log file has no size limit); blocking record writes (a slow disk would slow generation); timers
inside the reference engine beyond the hooks above.

## Consequences and limits

- Records can be lost under pressure; the drop count is not exported to `/metrics`.
- The log file grows without bound.
- Untested: the MCP loop's record through HTTP, a client disconnect through HTTP, a full disk, the SIGTERM path.

**Invalidated if** every record must survive load (billing, audit), the metric set needs summaries or exemplars, the
reference engine needs per-layer timing, or prompt text is wanted in a log (needs a new privacy decision).
