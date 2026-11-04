# ADR 0020: logging and metrics

Status: **implemented** (steps 1 to 4 of the S23 logging and metrics plan, this record is step 5). The
requirements are in [S23](../specs/S23-logging.md) (R001..R025); the wired and not-wired series are its table R018.

## Context

 the server wrote diagnostics with `eprintln!`, `/metrics` had only request-level counters and the
vLLM-named series, and nothing recorded where the time of one request went (queue, prefill, decode, device phases,
speculation). A performance question ("why is decode slower on this card?") had no answer on disk. The constraints were:

- the engines (`strata-engine`, the reference CPU engine) must stay the arithmetic reference and carry no logging or
  timing code of their own beyond one exception: `speculate.rs` calls `Instant::now` around each sampler call in
  decode (per token, never per layer; no result changes) to feed `Phase::Sample`;
- the request path must never wait on I/O, and a failed log or metrics write must never stop the server;
- no prompt, answer, reasoning, tool argument or key may reach any log, record or metric (S15-R006, S23-R009, S23-R025);
- the project is a solo repo with no log shipper, so files on disk and a `/metrics` scrape are the only sinks.

## Decision

**1. One facade, one subscriber.** Library code uses the `tracing` macros and spans (`tracing = "0.1"` in
`strata-server`, `strata-gpu` and `strata-cli`). `strata-engine`, `strata-tok`, `strata-gguf` and `strata-hip` have no
events (`strata-hip` is logged from the server engine). The only subscriber is built in `strata-server/src/logging.rs`
(`tracing-subscriber` 0.3.23 with `env-filter` and `json`; `tracing-appender` 0.2.5), installed once by `strata serve`
and `strata launch` from the loaded config. The process keeps the returned `LogGuard` alive, because dropping it flushes
the file sink.

**2. Configuration (`[log]`, S23-R001..R005).** `level` is a `tracing` filter (default `info`); `STRATA_LOG`, when set and
valid, wins over it. `format` is `text` (default) or `json` for stderr. `file` adds a non-blocking JSON-lines sink with
**daily rotation** (the date is appended: `strata.log` becomes `strata.log`). There is **no size rotation and
no retention**: old dated files stay until someone removes them. The file is flushed only while the guard lives, so a
hard kill (SIGKILL, a crash) can lose the last buffered lines; `serve` shuts down on SIGTERM (`strata stop`) as well as Ctrl-C, so a normal stop flushes. Every logging failure (bad level, unwritable file, second initialisation)
warns and the process continues.

**3. Targets, spans and levels (S23-R006..R008).** Targets: `strata::load`, `::request`, `::engine`, `::device`,
`::cache`, `::http`, `::mcp`. Spans: `load{model}` around each engine's model load (info); `request{request_id, path,
model}` entered on the generation worker thread for the whole generation (info); `prefill{prompt_tokens}` and
`decode{max_new}` in the CPU, GPU and HIP server engines (debug, target `strata::engine`). Level policy: **info** is
lifecycle only (model load with arch, device, size and seconds; device placement summary; serve start; request start
and end); **debug** is prefill chunk timing, prefix and session decisions, out-of-memory retries, device loss and CPU
replay, and one `strata::http` event per request (method, path, status, seconds: no headers or bodies); **trace** is
reserved for per-token events behind `tracing::enabled!`, and none exist yet. The `eprintln!` calls of the library paths
were replaced by events; a test (`no_eprintln.rs`) keeps them out.

**4. Timing without touching the reference engine (S23-R010).** Engines return a plain `StepStats` (`Copy`, `Default`,
additive through `merge`) in `GenStats.steps`; the server records it once per generation round. It holds seconds per
`Phase` (`embed`, `layers_device`, `layers_cpu`, `head`, `sample`, `forward`), expert-cache counters (wired on the wgpu
expert-cache engine, see the addendum below), `layers_on_device`, `oom_retries`, `device_lost` and the drafter name. Every field is `None` until a backend
measured it, and `None` is never rendered as zero. The `Timed` wrapper adds `Instant` timing around each feed call and
the sampler call from outside the decoder; the CPU reference engine is timed only as a whole call (`forward`), because
its batched call fuses embed, layers and head and splitting it would put timers in the reference. Timers are never per
layer. `Phase` and `forward` never cover the same seconds.

**5. Metrics stay hand-rendered (S23-R011..R018).** The `/metrics` renderer in `strata-server/src/metrics.rs` keeps the
existing vLLM-named series and adds the `strata:` families (histograms with `_bucket`, `_sum`, `_count`; counters;
gauges; `model_info`). Seconds use vLLM's 22 buckets and the two rate histograms use `RATE_BUCKETS`. Label values are
escaped, MCP server names are bounded to 32 distinct values, and a series is emitted only once a backend reported it.

**6. Per-request records (`metrics.jsonl`, S23-R019..R025).** Off by default. `[metrics] file` names a JSON-lines file
with one object per finished request: `ts` (epoch milliseconds, UTC), `request_id`, `api`, `path`, `model`, `device`,
token counts, the timings (`queue`, `prefill`, `decode`, `total`, `ttft`), `prefill_tok_s`, `decode_tok_s`, the draft
and tool-call counts, `finish_reason`, `outcome` (`ok|cancelled|error`) and `step_seconds`. Absent measurements are left
out, not zeroed. The request hands its record to a bounded channel (1024) with `try_send`; one writer thread serialises,
appends and flushes it. A full channel drops the record and counts it (`RequestLog::dropped`; the first drop warns).
Size rotation: before a record that would pass `max_size_mib` (default 100), the file moves to `<path>.1`, older copies
shift up, and the copy beyond `keep` (default 5) is removed. A bad path warns once and the server runs without records.
The records hold identifiers, sizes, timings and names only.

**7. Privacy.** The rule is the same at every level and in every sink: no prompt, answer, reasoning, tool name or
argument, and no API key in a log line, a span field, a record or a metric label. The tests check it at trace level
(`logging_events.rs`) and on the records (`request_records.rs`, with a prompt, an answer and a tool name).

## Alternatives considered

- **`flexi_logger` for the file sink** (in place of `tracing-appender`): rejected. Every crate in the workspace already
  emits through `tracing`; a second facade or a second macro set would split the events. `tracing-appender` is the
  `tracing` project's own non-blocking writer.
- **The `prometheus` crate, or `metrics` with `metrics-exporter-prometheus`, instead of the hand-rendered text:**
  not adopted. The renderer already produces the vLLM-compatible names that existing dashboards query
  (`docs/monitoring`), the state it reads lives in the server's own `Metrics` struct, and its exposition is tested
  directly (valid text, label escaping, absence rules). A crate would add a second registry that has to mirror that
  state. This is a judgement about this codebase, not a measured comparison.
- **Records as `tracing` events in the log file:** rejected. `log.file` has daily rotation and no size limit by design;
  per-request records need a bounded size, and the diagnostic log should not be parsed as data. The two files are
  separate on purpose (S23-R019).
- **Blocking writes for the records:** rejected for the request path. A slow disk would then slow generation. The
  bounded queue with a counted drop is the trade: records can be lost under pressure, and the drop is visible.
- **Timing inside the CPU reference engine (per phase or per layer):** rejected. The reference engine is the arithmetic
  oracle for the device engines; timers there would change its code for a diagnostic. Only the whole call is timed.

## Consequences

- The request path does one `try_send` and the drop is the only backpressure; the record count and the file can be
  reconciled by `RequestLog::dropped()`, which is not exported to `/metrics` yet.
- Two places hold per-request timing: the `strata:` histograms (aggregates, scraped) and `metrics.jsonl` (one line per
  request, on disk). They use the same intervals (S23-R020 says which), so they agree by construction, not by a test
  that compares them across a run.
- The log file grows without a size bound (daily files, no retention). A long-running server with `log.file` set needs
  an external cleanup until that is changed.

## Evidence and limits

- Tests: `strata-config/tests/config.rs` (keys, validation), `strata-server/tests/logging_config.rs` and
  `logging_file.rs` (filter precedence, daily file name), `logging_events.rs` and `no_eprintln.rs` (events, spans,
  privacy at trace level), `step_metrics.rs` (merge and absence, the mock and CPU engines, the R018 table against what
  the CPU engine serves), `request_records.rs` and the unit tests in `request_log.rs` (shape, omissions, size rotation,
  `keep` 0 and 2, the full-queue drop count, a bad path, a panic recorded as `error`). `scripts/ci.sh` exit 0.
- **Not wired** (S23-R018, as of the addendum below): `expert_cache_*` on the CPU and HIP engines (HIP's expert
  offload has no id readback on its default path); the `embed|layers_device|layers_cpu|head` split on the CPU engine
  (not timed inside, by design) and on HIP `qwen4exp` (its layers interleave; see the addendum); `device_lost_total` on
  HIP; `oom_retries_total` on the CPU and HIP engines (no retry exists there); `kv_bytes` on `qwen4exp` and on the
  recurrent device engines (the dense device engines report it addendum).

### Addendum (the remaining R018 items)

Wired with synthetic evidence only (no real-file or real-hardware run of these counters or timers was made):

- **Expert cache counters and `strata:last_hit_rate`** on the wgpu expert-cache engine (S23-R012, S15-R002). The
  device's residency reports each token's routed experts that were resident and not; the host completes the missed ones
  and the counters record that. Tests: `crates/strata-gpu/tests/expert_cache.rs` (exact counts with no expert and with
  every expert resident; a staged engine counts every layer), `strata-server/tests/gpu_expert_counts.rs` (the server
  path: per-request counts that reset between requests; the single-layer path counts the last prompt token and the
  decode, not the chunked prompt read) and `strata-server/tests/step_metrics.rs` (the gauge).
- **`prompt_cache_reused_tokens_total{kind=checkpoint}`** on the CPU engine. A prefix-cache entry records whether it is a
  schedule checkpoint (S10-R011). The `prefix` kind now excludes checkpoint tokens, so the kinds sum to the reuse.
  Tests: `strata-server/tests/prompt_cache.rs` (a checkpoint hit against a prompt-end hit) and `step_metrics.rs`.
- **`strata:kv_bytes{place=host}`** on the CPU engine for the families whose state splits the attention KV out
  (`qwen3moe`, `qwen2moe`, `mixtral`, `qwen35moe`): the used KV cells at the request's end, not a reserved capacity.
  Not on `qwen4exp` (its state type does not split the KV out) and not on the device engines (their KV is a reserved
  ring; a capacity figure would be a different quantity). `place=device` is not emitted.
- **The per-token phase split** on the wgpu `qwen4exp` and `qwen35moe` engines (`Hybrid4Engine`, `Hybrid35Engine`), on
  the HIP `qwen3moe`, `qwen2moe`, `mixtral` and `qwen35moe` steps. Each device part ends at a readback (a sync), so the
  host timers see the device work. Tests: `crates/strata-gpu/tests/hybrid_phases.rs` (synthetic, skips without an
  adapter), `crates/strata-hip/tests/moe_phases_hip.rs`, `qwen3moe_phases_hip.rs` and `recurrent_seq_hip.rs`
  (`qwen35moe_split_step_reports...`; these skip without a HIP device; they ran on the RX 9070 XT here).

Still not wired, with the reason in each case. **Policy:** the CPU engine's embed/layers/head split (ADR decision 4
keeps the reference engine untimed inside; the server would have to replace the fused decode call, which is a change
to the reference path made for metrics; the user can override this). **Measurement:** HIP expert counters (the default
HIP decode routes on the device and reads no routed ids back; counting needs a readback per MoE layer, a sync the
decode does not do); HIP `qwen4exp` phases (its CPU layers interleave with the device layers, one readback and upload
per CPU layer, so the device work would be charged to the CPU phases unless each device layer were synced).
**Not built:** `device_lost_total` on HIP (no replay path there); `oom_retries_total` on the CPU and HIP engines (no
retry exists there). **Unmeasured:** `kv_bytes` on `qwen4exp` (its state does not split the KV out; see above) and on the
recurrent device engines (see the addendum).
- **Not in the events** (S23 step 2): no `request` span on the slot-restore path; no `strata::mcp` events beyond the
  existing ones; no per-token trace events; `strata-hip` has no events of its own.
- **Not tested** (S23-R025 notes): the MCP loop's own record through HTTP (it shares `Metrics::end`), a client
  disconnect through HTTP (only `Metrics::end` with `Disconnected` is tested), and behaviour on a real full disk.
- **GPU and HIP phase timers have no real-hardware measurement.** They are compile-checked under the `gpu` and `hip`
  features and covered only by the generic `Timed` tests with stand-in decoders. No number taken from them is a
  performance claim. The CPU engine's `forward` timing is the only one exercised by a real engine in tests.
- The file sink's caveat (the last lines can be lost on a hard kill) is not tested. The record writer's drain on drop is tested; the SIGTERM path of `serve` is not (it needs a child process).
- K = N verify windows run `HybridEngine::run` per row, so their time is in `layers_device`; batched verify windows and the prompt read are not split.

## What would invalidate this decision

- A consumer needs every request record, with no loss under load (billing, audit): the drop-on-full queue must go, and
  the write path needs a durable or blocking design.
- The metric set needs summaries, exemplars or native histograms, or the renderer grows beyond its tests: revisit the
  `prometheus` crate.
- A diagnostic needs per-layer or per-token timing on the CPU reference engine: this breaks the rule that the reference
  stays untimed inside, and the decision to measure from outside must be reopened.
- Logs must be bounded in size or retained by the process itself: the file sink needs the same rotation as the records.
- A second binary (for example a standalone device tool) needs the subscriber: the initialiser's home in
  `strata-server` would move to a shared crate.
- Prompt or answer text is wanted in a log for debugging: this contradicts S15-R006 and S23-R025 and needs a new,
  explicit decision with its own privacy rules.

### Addendum (device `kv_bytes` and the device checkpoint kind)

Decisions, with the reason for each:

1. **Device `kv_bytes` is the used-cell quantity, the CPU engine's, not a capacity.** It is computed from the position and
   the cache shapes (`Stack::kv_written`, `HybridEngine::kv_usage`, `dense_seq::kv_usage`), with no readback and no sync,
   because a dense cache appends exactly one cell per layer per token. Alternatives: the reserved capacity
   (`StackMemory.kv`, `history_bytes()`'s `Vec` capacity), rejected because it is a different quantity and would hide a
   window's saving; a readback of the ring to count cells, rejected because it would add a sync per request. Invalidated
   if a cache stops appending one cell per token, or if the HIP packed per-cell bytes stop matching the CPU store (the
   HIP test checks them against the CPU engine's `kv_bytes` in five formats).
2. **The device checkpoint kind follows the CPU's rule per saved session:** a schedule checkpoint or pin is `checkpoint`,
   a prompt-end session is `prefix`. The device engines build only pins as schedule checkpoints; a reply-end session is
   `prefix` (the CPU reuse path has no reply-end snapshot to compare with). Invalidated if the device builds the root,
   periodic, tail or turn checkpoints: those must then be tagged `checkpoint`.
3. **`place=host` on a device engine is the window history plus the CPU layers' cells,** emitted only when a window or a
   CPU layer exists. The brief said "host where a residency window exists"; a CPU layer holds host KV in the same sense
   the CPU engine counts it, so it is included. A device engine with every layer on the device and no window emits no
   host series. The value is `None` (not zero) there, because nothing is held on the host, as on the other engines.
4. **Limits.** The recurrent device engines (`qwen4exp`, `qwen35moe`) report neither place: their attention caches are not
   counted yet. On HIP, a windowed ring is f32 whatever `--kv` is set, so its device bytes are f32 bytes. The wgpu device
   value is absent after a device loss (the replay holds the state on the CPU). Every number here comes from the
   synthetic fixtures (qwen3moe, qwen35moe, qwen4exp); no real-file run was made for these series.

