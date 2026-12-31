//! Request accounting and the Prometheus/JSON renderings (spec S15).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use strata_engine::metrics::{CpuPoolCounts, DeviceCounters, HostCacheStats};

use serde_json::{Value, json};
use strata_engine::offload::{OffloadStats, StoreState};

use crate::engine::{LoadInfo, Phase, Prefill, StepStats};
use crate::request_log::{Record as RequestRecord, RequestLog};

/// How `/health` and `strata:model_info` name an offload (S27-R009).
pub(crate) const OFFLOAD_MODE: &str = "matvec";

/// vLLM's histogram buckets (seconds).
pub const BUCKETS: [f64; 22] = [
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];
/// Buckets of the `strata:*_tokens_per_second` histograms (S23-R011): tokens per second from a slow CPU decode (1) to a
/// fast batched prefill (20000).
pub const RATE_BUCKETS: [f64; 14] = [
    1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0,
];
/// Distinct MCP server names kept as a label value (S23-R015); further ones count under `other`.
const MCP_SERVERS: usize = 32;
/// Requests kept in the monitor ring (spec S15-R007: a count bound).
pub const RING: usize = 100;
/// Characters captured per request field (spec S15-R007: prompt, answer, reasoning and response capture truncate
/// at 256 Ki characters each, like upstream's `raw[:262144]`).
pub const CAPTURE_CHARS: usize = 262_144;
/// Default byte budget of the monitor ring (spec S15-R007): once the captured bodies exceed it, the oldest records
/// are dropped first. Upstream keeps a count bound only; this is this engine's added bound.
pub const MONITOR_BUDGET: usize = 64 << 20;

/// How a request ended, as the monitor records it (spec S12-R019).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The generation ran to its end (stop, length, tool call or a cancel by a stop string).
    Completed,
    /// The client went away before the generation ended; the engine was cancelled.
    Disconnected,
    /// The engine failed, went silent or panicked.
    Error,
}

impl Outcome {
    /// The name shown in `/metrics` and `/api/requests`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Disconnected => "disconnected",
            Self::Error => "error",
        }
    }
}

#[derive(Default, Clone)]
struct Histogram {
    counts: [u64; 22],
    sum: f64,
    n: u64,
}

impl Histogram {
    fn observe(&mut self, v: f64, times: u64) {
        if times == 0 || !v.is_finite() {
            return;
        }
        for (i, b) in BUCKETS.iter().enumerate() {
            if v <= *b {
                self.counts[i] += times;
            }
        }
        self.sum += v * times as f64;
        self.n += times;
    }
}

/// A histogram over a caller-chosen bucket list (the `strata:` families, S23-R011).
#[derive(Clone)]
struct Hist {
    bounds: &'static [f64],
    counts: Vec<u64>,
    sum: f64,
    n: u64,
}

impl Hist {
    fn new(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            counts: vec![0; bounds.len()],
            sum: 0.0,
            n: 0,
        }
    }

    fn observe(&mut self, v: f64) {
        if !v.is_finite() || v < 0.0 {
            return;
        }
        for (c, b) in self.counts.iter_mut().zip(self.bounds) {
            if v <= *b {
                *c += 1;
            }
        }
        self.sum += v;
        self.n += 1;
    }

    fn render(&self, out: &mut String, lab: &str, name: &str, help: &str) {
        render_histogram(
            out,
            "strata:",
            name,
            help,
            lab,
            self.bounds,
            &self.counts,
            self.sum,
            self.n,
        );
    }
}

/// Writes one Prometheus histogram family: HELP and TYPE, the finite buckets in order, the `+Inf` bucket, sum and count.
#[allow(clippy::too_many_arguments)]
fn render_histogram(
    out: &mut String,
    prefix: &str,
    name: &str,
    help: &str,
    lab: &str,
    bounds: &[f64],
    counts: &[u64],
    sum: f64,
    n: u64,
) {
    out.push_str(&format!(
        "# HELP {prefix}{name} {help}\n# TYPE {prefix}{name} histogram\n"
    ));
    for (b, c) in bounds.iter().zip(counts) {
        out.push_str(&format!("{prefix}{name}_bucket{{{lab},le=\"{b}\"}} {c}\n"));
    }
    out.push_str(&format!(
        "{prefix}{name}_bucket{{{lab},le=\"+Inf\"}} {n}\n{prefix}{name}_sum{{{lab}}} {sum:.6}\n{prefix}{name}_count{{{lab}}} {n}\n"
    ));
}

/// The `api` label of `strata:http_requests_total` for a request path (S23-R015).
fn api_of(path: &str) -> &'static str {
    match path {
        "/v1/chat/completions"
        | "/v1/completions"
        | "/v1/embeddings"
        | "/v1/models"
        | "/chat/completions"
        | "/completions" => "openai",
        "/v1/messages" | "/v1/messages/count_tokens" => "anthropic",
        "/v1/responses" => "responses",
        _ => "other",
    }
}

/// The accounting of S23 (step 3): histograms, step phases, cache, slot, HTTP, error and MCP counters. Everything here
/// is fed by the server from what the engines return ([`StepStats`], `GenStats`); an `Option` stays `None` until its
/// source reported, and a `None` is not rendered.
struct Strata {
    duration: Hist,
    queue: Hist,
    prefill: Hist,
    prefill_rate: Hist,
    decode_rate: Hist,
    phase: [Option<f64>; 6],
    /// Every prompt token the engines' prefix caches served (checkpoints included).
    reused_prefix: u64,
    /// The part of `reused_prefix` served from a schedule checkpoint; `None` until a backend reports it (S23-R014).
    reused_checkpoint: Option<u64>,
    reused_slot: u64,
    /// `[op][result]`: op save/restore, result ok/error.
    slot_ops: [[u64; 2]; 2],
    http: BTreeMap<(&'static str, &'static str), u64>,
    errors: BTreeMap<&'static str, u64>,
    mcp: BTreeMap<(String, &'static str), u64>,
    layers_on_device: Option<u64>,
    /// Attention KV bytes of the last request's sequence at its end, on the host (S23-R018 `kv_bytes{place=host}`).
    kv_host_bytes: Option<u64>,
    /// Attention KV bytes of the last request's sequence at its end, on the device (S23-R018 `kv_bytes{place=device}`).
    kv_device_bytes: Option<u64>,
    /// Recurrent state of the last request's sequence at its end (S23-R018 `recurrent_state_bytes`).
    recurrent_host_bytes: Option<u64>,
    recurrent_device_bytes: Option<u64>,
    host_cache: Option<HostCacheStats>,
    cpu_pool: Option<CpuPoolCounts>,
    device: Option<DeviceCounters>,
    oom_retries: Option<u64>,
    expert_hits: Option<u64>,
    expert_misses: Option<u64>,
    expert_read_bytes: Option<u64>,
    /// Per drafter (`lookup`, `mtp`): verify windows, draft tokens proposed and kept.
    spec: BTreeMap<&'static str, [u64; 3]>,
    /// Queue wait of the request that just started (set by the ticket, read by `end`).
    queue_s: f64,
    /// Prompt tokens the prefix cache served for the running request.
    reused_now: usize,
    load: Option<LoadInfo>,
    /// Read from the engine at the scrape.
    offload: Option<OffloadStats>,
    store: Option<StoreState>,
    /// Highest cumulative load-time OOM retry count any `LoadInfo` reported; survives an unload.
    oom_loads: Option<u64>,
}

impl Default for Strata {
    fn default() -> Self {
        Self {
            duration: Hist::new(&BUCKETS),
            queue: Hist::new(&BUCKETS),
            prefill: Hist::new(&BUCKETS),
            prefill_rate: Hist::new(&RATE_BUCKETS),
            decode_rate: Hist::new(&RATE_BUCKETS),
            phase: [None; 6],
            reused_prefix: 0,
            reused_checkpoint: None,
            reused_slot: 0,
            slot_ops: [[0; 2]; 2],
            http: BTreeMap::new(),
            errors: BTreeMap::new(),
            mcp: BTreeMap::new(),
            layers_on_device: None,
            kv_host_bytes: None,
            kv_device_bytes: None,
            recurrent_host_bytes: None,
            recurrent_device_bytes: None,
            host_cache: None,
            cpu_pool: None,
            device: None,
            oom_retries: None,
            oom_loads: None,
            expert_hits: None,
            expert_misses: None,
            expert_read_bytes: None,
            spec: BTreeMap::new(),
            queue_s: 0.0,
            reused_now: 0,
            load: None,
            offload: None,
            store: None,
        }
    }
}

#[derive(Clone)]
struct Record {
    id: u64,
    path: String,
    state: &'static str,
    prompt_tokens: usize,
    output_tokens: usize,
    finish: String,
    ttft_ms: f64,
    decode_ms: f64,
    wall_s: f64,
    finished_at: u64,
    /// (output tokens - 1) / decode seconds, once finished with two or more tokens (spec S15-R002).
    decode_tok_s: Option<f64>,
    /// Expert-cache hits / (hits + misses) of the request, once it counted a routed expert (spec S15 `last_hit_rate`).
    hit_rate: Option<f64>,
}

/// The expert-cache hit rate of a request's steps (S15 `last_hit_rate`, S23-R012): hits / (hits + misses), `None`
/// unless the request counted at least one routed expert.
fn expert_hit_rate(s: &StepStats) -> Option<f64> {
    let (hits, misses) = (s.expert_cache_hits?, s.expert_cache_misses?);
    (hits + misses > 0).then(|| hits as f64 / (hits + misses) as f64)
}

/// One request record of the monitor ring (spec S15-R007): the `/metrics` [`Record`] plus the bounded request and
/// answer bodies the monitor page shows. Only kept when `server.api_monitor` is on (upstream #332).
#[derive(Clone)]
struct MonitorRecord {
    id: u64,
    path: String,
    model: String,
    /// When the request body was read.
    started: Instant,
    /// `started` as epoch seconds, what the page renders.
    started_at: f64,
    /// `queued` | `generating` | `completed` | `error` | `disconnected` (upstream's monitor states).
    state: &'static str,
    stream: bool,
    response_format: Option<String>,
    /// Seconds from `started` to the generation start.
    queue_s: f64,
    /// Seconds the engine spent loading; this server loads lazily inside the generation, so it is not tracked yet.
    load_s: f64,
    /// Seconds from `started` to the first token.
    first_token_s: Option<f64>,
    /// Wallclock seconds, once finished.
    wallclock_s: Option<f64>,
    finished_at: Option<u64>,
    input: String,
    input_truncated: bool,
    output: String,
    output_chars: usize,
    output_truncated: bool,
    reasoning: String,
    reasoning_chars: usize,
    reasoning_truncated: bool,
    /// The non-stream JSON response body; `None` for a streamed request (upstream stores none either).
    response: Option<String>,
    response_chars: usize,
    response_truncated: bool,
    http_status: Option<u16>,
    error: Option<Value>,
    usage: Option<Value>,
    timings: Option<Value>,
}

impl MonitorRecord {
    /// The captured bytes this record holds (the byte budget counts these).
    fn bytes(&self) -> usize {
        self.input.len()
            + self.output.len()
            + self.reasoning.len()
            + self.response.as_deref().map_or(0, str::len)
    }

    /// The JSON shown by `/api/requests`: everything, or the list form without the bodies (upstream `request_records`).
    fn json(&self, full: bool) -> Value {
        let wallclock = self
            .wallclock_s
            .unwrap_or_else(|| round3(self.started.elapsed().as_secs_f64()));
        let mut v = json!({
            "id": self.id, "path": self.path, "model": self.model, "started_at": self.started_at,
            "state": self.state, "stream": self.stream, "response_format": self.response_format,
            "queue_s": round3(self.queue_s), "load_s": round3(self.load_s), "first_token_s": self.first_token_s,
            "wallclock_s": wallclock, "input_truncated": self.input_truncated,
            "output_truncated": self.output_truncated, "reasoning_truncated": self.reasoning_truncated,
        });
        for (key, value) in [
            ("http_status", self.http_status.map(Value::from)),
            ("finished_at", self.finished_at.map(Value::from)),
            ("error", self.error.clone()),
            ("usage", self.usage.clone()),
            ("timings", self.timings.clone()),
        ] {
            if let Some(value) = value {
                v[key] = value;
            }
        }
        if full {
            v["input"] = json!(self.input);
            v["output"] = json!(self.output);
            v["reasoning"] = json!(self.reasoning);
            if let Some(response) = &self.response {
                v["response"] = json!(response);
                v["response_truncated"] = json!(self.response_truncated);
            }
        }
        v
    }
}

/// Seconds with three decimals, as upstream rounds the monitor timings.
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Appends as much of `text` as fits in `cap` characters to `field`, keeping its character count and truncation
/// flag (spec S15-R007: 256 Ki characters per field, and no quadratic re-counting per streamed piece).
/// Pretty-prints `v` into at most `CAPTURE_CHARS * 4` bytes (262 Ki characters cannot need more than 1 MiB of UTF-8).
/// The second return value is true when the capture was cut. Unlike `serde_json::to_string_pretty`, this never
/// materializes a copy of a multi-megabyte body while the metrics lock is held.
fn capture_json(v: &Value) -> (String, bool) {
    struct Sink {
        buf: String,
        truncated: bool,
    }
    impl std::io::Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            let limit = CAPTURE_CHARS * 4;
            let room = limit.saturating_sub(self.buf.len());
            if b.len() > room {
                self.truncated = true;
                self.buf.push_str(&String::from_utf8_lossy(&b[..room]));
            } else {
                self.buf.push_str(&String::from_utf8_lossy(b));
            }
            // report every byte as written: a `Write` error would abort the serializer and lose the earlier capture
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut sink = Sink {
        buf: String::new(),
        truncated: false,
    };
    if serde_json::to_writer_pretty(&mut sink, v).is_err() {
        sink.truncated = true;
    }
    (sink.buf, sink.truncated)
}

fn append_capped(
    field: &mut String,
    chars: &mut usize,
    truncated: &mut bool,
    text: &str,
    cap: usize,
) {
    if *truncated {
        return;
    }
    let room = cap.saturating_sub(*chars);
    let mut taken = 0usize;
    for c in text.chars() {
        if taken == room {
            *truncated = true;
            break;
        }
        field.push(c);
        taken += 1;
    }
    *chars += taken;
}

/// What a finished request adds to the totals beyond tokens and drafts (spec S15-R023, S15-R024).
#[derive(Default, Clone, Copy, Debug)]
pub struct Extras {
    /// Prompt tokens the engine's prefix cache served (its cache report).
    pub reused: usize,
    /// The first round's share of `reused` when a request ran several rounds (the MCP loop sums `reused` over its
    /// rounds); the prefill rate divides the first round's computed tokens by the first round's time. `None` = all
    /// of `reused`.
    pub first_reused: Option<usize>,
    /// Calls delivered to the client, rescued ones included.
    pub tool_calls: usize,
    /// Calls rescued from the reasoning (S12d-R014).
    pub rescued: usize,
    /// Declared calls kept as reasoning text (S12d-R014 d).
    pub refused: usize,
    /// The request forced a call with `tool_choice`.
    pub forced: bool,
}

#[derive(Default)]
struct Totals {
    requests: u64,
    /// Requests that ran to their end (not errors or client disconnects), for `vllm:request_success_total`.
    successes: u64,
    prompt_tokens: u64,
    output_tokens: u64,
    prompt_ms: f64,
    decode_ms: f64,
    /// Draft tokens offered by the MTP drafter (S06-R016).
    draft_tokens: u64,
    /// Draft tokens kept by the decode loop.
    accepted_tokens: u64,
    /// Prompt tokens served from the prefix cache.
    reused: u64,
    /// Calls delivered to clients.
    tool_calls: u64,
    /// Calls rescued from the reasoning.
    tool_calls_from_reasoning: u64,
    /// Declared calls kept as reasoning text.
    tool_calls_refused: u64,
    /// Requests that forced a call with `tool_choice`.
    forced_tool_choice: u64,
}

#[derive(Default)]
struct Inner {
    totals: Totals,
    queued: usize,
    running: usize,
    state: &'static str,
    generated: usize,
    prompt_tokens: usize,
    started: Option<Instant>,
    first_token: Option<Instant>,
    /// When the newest token of the running request arrived: decode time ends here, not when the request closes (a device
    /// engine saves its reply-end session after the last token).
    last_token: Option<Instant>,
    last_prompt_tokens: usize,
    last_activity: Option<Instant>,
    next_id: u64,
    ring: VecDeque<Record>,
    /// The monitor ring (`/api/requests`, spec S15-R007); empty unless the monitor is on.
    monitor: VecDeque<MonitorRecord>,
    /// Captured bytes of `monitor`, kept against `monitor_budget`.
    monitor_bytes: usize,
    monitor_budget: usize,
    /// `server.api_monitor`: whether request bodies are captured at all.
    monitor_on: bool,
    next_monitor_id: u64,
    ttft: Histogram,
    itl: Histogram,
    e2e: Histogram,
    /// The running request's prompt progress, once attached (spec S15-R002 `prompt_read`).
    prefill: Option<Arc<Prefill>>,
    /// The S23 families.
    strata: Strata,
    /// What the running request has reported for its record (spec S23-R020); reset by `begin`.
    req: ReqAcc,
    /// Requests whose success the handler decides after the worker ended (structured output): the record is held
    /// (`None` when no request log is configured) until `reclassify` confirms the outcome.
    deferred: HashMap<u64, Option<RequestRecord>>,
}

/// What a request has reported so far for its record (spec S23-R020). Each field is set by one call per request
/// (`extras`, `drafts`) or summed over the generation rounds (`steps`), as the totals count them.
#[derive(Default)]
struct ReqAcc {
    path: String,
    cached: usize,
    tool_calls: usize,
    proposed: usize,
    accepted: usize,
    steps: StepStats,
}

/// A structured request whose success was deferred at the end of the generation. The handler resolves it after
/// validation; dropping it unresolved (a client disconnect, a panic) records an error so the deferred entry cannot be
/// left uncounted.
pub(crate) struct DeferredOutcome {
    metrics: Arc<Metrics>,
    id: u64,
    armed: bool,
}

impl DeferredOutcome {
    pub(crate) fn new(metrics: Arc<Metrics>, id: u64) -> Self {
        Self {
            metrics,
            id,
            armed: true,
        }
    }

    /// Confirms the request and disarms the drop guard.
    pub(crate) fn resolve(mut self, ok: bool) {
        self.armed = false;
        self.metrics.reclassify(self.id, ok);
    }
}

impl Drop for DeferredOutcome {
    fn drop(&mut self) {
        if self.armed {
            self.metrics.reclassify(self.id, false);
        }
    }
}

/// Seconds rounded to microseconds, as the records write them.
fn secs(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// Epoch milliseconds (UTC), the `ts` of a record.
fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// One decimal, as the JSON reports rates.
fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Tokens a second of a reply's `tokens` over `secs` of decoding: the first one comes out of the prompt, so it does not count, and
/// one token alone has no rate.
fn decode_rate(tokens: usize, secs: f64) -> Option<f64> {
    (tokens > 1 && secs > 0.0).then(|| (tokens - 1) as f64 / secs)
}

/// Prompt tokens a second up to the first token, of those that were computed and not reused.
fn prefill_rate(prompt: usize, reused: usize, ttft: Option<f64>) -> Option<f64> {
    let computed = prompt.saturating_sub(reused);
    ttft.filter(|t| computed > 0 && *t > 0.0)
        .map(|t| computed as f64 / t)
}

/// Epoch seconds as a float, what the monitor page renders.
fn epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Drops the oldest monitor records until the ring is within its count and byte bounds (spec S15-R007). The newest
/// record is always kept, even when it alone exceeds the budget (its capture is bounded per field anyway).
fn evict_monitor(i: &mut Inner) {
    while i.monitor.len() > RING {
        if let Some(old) = i.monitor.pop_back() {
            i.monitor_bytes = i.monitor_bytes.saturating_sub(old.bytes());
        }
    }
    while i.monitor_bytes > i.monitor_budget && i.monitor.len() > 1 {
        if let Some(old) = i.monitor.pop_back() {
            i.monitor_bytes = i.monitor_bytes.saturating_sub(old.bytes());
        }
    }
}

/// Decode rate of the running request (tokens after the first over the time since it); 0 when idle.
fn live_tok_s(i: &Inner) -> f64 {
    match (i.running > 0, i.first_token, i.generated) {
        (true, Some(f), n) if n > 1 => round1((n - 1) as f64 / f.elapsed().as_secs_f64().max(1e-9)),
        _ => 0.0,
    }
}

/// Prompt tokens over the time to the first token of the running request (an approximation of the
/// prompt-reading rate); 0 when idle; `None` while the running request has no first token yet.
fn prefill_tok_s(i: &Inner) -> Option<f64> {
    if i.running == 0 {
        return Some(0.0);
    }
    let (start, first) = (i.started?, i.first_token?);
    Some(round1(
        i.prompt_tokens as f64 / first.duration_since(start).as_secs_f64().max(1e-9),
    ))
}

/// Prompt tokens read so far by the running request (spec S15-R002 `prompt_read`): `None` unless it is reading its
/// prompt, that is, its engine has reported the prompt and no token has come yet.
fn prompt_read(i: &Inner) -> Option<usize> {
    let p = i.prefill.as_ref()?;
    let total = p.total.load(Ordering::Relaxed);
    (i.running > 0 && i.state == "reading" && total > 0)
        .then(|| p.processed.load(Ordering::Relaxed).min(total))
}

/// One `strata:` family: HELP and TYPE once, then its samples (`extra` is more labels, with the comma).
/// No finite sample, no lines at all (spec S15-R002, S15-R005).
fn family(
    out: &mut String,
    lab: &str,
    name: &str,
    help: &str,
    kind: &str,
    samples: &[(String, f64)],
) {
    let samples: Vec<_> = samples.iter().filter(|(_, v)| v.is_finite()).collect();
    if samples.is_empty() {
        return;
    }
    out.push_str(&format!(
        "# HELP strata:{name} {help}\n# TYPE strata:{name} {kind}\n"
    ));
    for (extra, v) in samples {
        out.push_str(&format!("strata:{name}{{{lab}{extra}}} {v}\n"));
    }
}

/// One sample with no extra labels, or no sample when the value is absent.
fn optional_sample(v: Option<f64>) -> Vec<(String, f64)> {
    v.map(|v| (String::new(), v)).into_iter().collect()
}

/// The host expert cache, the CPU expert pool and the engine's own counters (S23-R018); only what is reported.
fn device_families(out: &mut String, lab: &str, m: &Strata) {
    let c = m.host_cache;
    let p = m.cpu_pool;
    let d = m.device.unwrap_or_default();
    let n = |v: u64| v as f64;
    let secs = |ns: u64| ns as f64 / 1e9;
    let rows = [
        (
            "host_expert_cache_hits_total",
            "Expert lookups served from the host RAM cache, since the load.",
            "counter",
            c.map(|c| n(c.hits)),
        ),
        (
            "host_expert_cache_misses_total",
            "Expert lookups that went to the model file, since the load.",
            "counter",
            c.map(|c| n(c.misses)),
        ),
        (
            "host_expert_cache_resident_bytes",
            "Bytes of experts held in the host RAM cache.",
            "gauge",
            c.map(|c| n(c.resident_bytes)),
        ),
        (
            "host_expert_cache_soft_limit_bytes",
            "The host RAM cache's soft limit.",
            "gauge",
            c.map(|c| n(c.soft_bytes)),
        ),
        (
            "host_expert_cache_staged_bytes_total",
            "Bytes read from the model file into the host RAM cache; the load's own preload is not counted.",
            "counter",
            c.map(|c| n(c.staged_bytes)),
        ),
        (
            "host_expert_cache_staging_seconds_total",
            "Time spent reading the model file into the host RAM cache; the load's own preload is not counted.",
            "counter",
            c.map(|c| secs(c.staging_ns)),
        ),
        (
            "cpu_pool_layer_steps_total",
            "Decode layer steps with the CPU expert pool active, since the load.",
            "counter",
            p.map(|p| n(p.layers)),
        ),
        (
            "cpu_pool_routed_experts_total",
            "Routed experts in those steps.",
            "counter",
            p.map(|p| n(p.routed)),
        ),
        (
            "cpu_pool_cpu_experts_total",
            "Of those, the experts the CPU computed.",
            "counter",
            p.map(|p| n(p.taken)),
        ),
        (
            "cpu_pool_seconds_total",
            "Summed wall time of the CPU experts.",
            "counter",
            p.map(|p| secs(p.job_ns)),
        ),
        (
            "vram_governor_resizes_total",
            "VRAM governor resizes that moved experts.",
            "counter",
            d.governor_resizes.map(n),
        ),
        (
            "expert_swaps_total",
            "Experts swapped by the adaptive passes between requests.",
            "counter",
            d.expert_swaps.map(n),
        ),
        (
            "device_top_k_steps_total",
            "Decode steps that read back candidates instead of the logit row.",
            "counter",
            d.device_top_k_steps.map(n),
        ),
    ];
    for (name, help, kind, v) in rows {
        family(out, lab, name, help, kind, &optional_sample(v));
    }
}

/// The hardware gauges from the `hardware` section of the JSON (spec S15-R005); `Null` = no section.
fn hardware_families(out: &mut String, lab: &str, hw: &Value) {
    type Samples = Vec<(String, f64)>;
    let gpus = hw["gpus"].as_array().map_or(&[][..], Vec::as_slice);
    let per_gpu = |key: &str| -> Samples {
        gpus.iter()
            .enumerate()
            .filter_map(|(idx, g)| Some((format!(",gpu=\"{idx}\""), g[key].as_f64()?)))
            .collect()
    };
    let ram_used = hw["memory_total_bytes"]
        .as_f64()
        .zip(hw["memory_available_bytes"].as_f64())
        .map(|(t, a)| t - a);
    let families: [(&str, &str, Samples); 8] = [
        (
            "gpu_util",
            "GPU busy, percent (hardware.gpus[].busy_percent).",
            per_gpu("busy_percent"),
        ),
        (
            "gpu_mem_used_bytes",
            "GPU memory in use (hardware.gpus[].vram_used_bytes).",
            per_gpu("vram_used_bytes"),
        ),
        (
            "gpu_mem_total_bytes",
            "GPU memory (hardware.gpus[].vram_total_bytes).",
            per_gpu("vram_total_bytes"),
        ),
        (
            "gpu_temp_celsius",
            "GPU temperature (hardware.gpus[].temperature_c).",
            per_gpu("temperature_c"),
        ),
        (
            "gpu_power_watts",
            "GPU power draw (hardware.gpus[].power_w).",
            per_gpu("power_w"),
        ),
        (
            "cpu",
            "CPU busy, percent (hardware.cpu_percent).",
            optional_sample(hw["cpu_percent"].as_f64()),
        ),
        (
            "ram_used_bytes",
            "RAM in use (hardware.memory_total_bytes - hardware.memory_available_bytes).",
            optional_sample(ram_used),
        ),
        (
            "ram_total_bytes",
            "RAM (hardware.memory_total_bytes).",
            optional_sample(hw["memory_total_bytes"].as_f64()),
        ),
    ];
    for (name, help, samples) in families {
        family(out, lab, name, help, "gauge", &samples);
    }
}

/// The S23 families (step 3): everything the engine or the server measured, nothing it did not.
fn strata_families(out: &mut String, lab: &str, i: &Inner, hardware: &Value) {
    let m = &i.strata;
    for (name, help, h) in [
        (
            "request_duration_seconds",
            "A request from joining the queue to its end.",
            &m.duration,
        ),
        (
            "queue_wait_seconds",
            "Time a request waited for the engine.",
            &m.queue,
        ),
        (
            "prefill_seconds",
            "Time from the engine start to the first token.",
            &m.prefill,
        ),
        (
            "prefill_tokens_per_second",
            "Prompt tokens read (cached ones excluded) per prefill second, per request.",
            &m.prefill_rate,
        ),
        (
            "decode_tokens_per_second",
            "Generated tokens (after the first) per decode second, per request.",
            &m.decode_rate,
        ),
    ] {
        h.render(out, lab, name, help);
    }
    let phases: Vec<(String, f64)> = Phase::ALL
        .iter()
        .filter_map(|p| Some((format!(",phase=\"{}\"", p.name()), m.phase[*p as usize]?)))
        .collect();
    family(
        out,
        lab,
        "step_seconds_total",
        "Engine seconds per forward-pass phase; a backend reports only the phases it can split (forward = whole pass).",
        "counter",
        &phases,
    );
    family(
        out,
        lab,
        "prompt_cache_reused_tokens_total",
        "Prompt tokens served without recomputing, by source (prefix = the engine's prefix cache, checkpoint = a schedule \
         checkpoint of it, slot = restored slot files). prefix excludes the checkpoint tokens; the kinds sum to the reuse.",
        "counter",
        &[
            (
                ",kind=\"prefix\"".to_owned(),
                m.reused_prefix
                    .saturating_sub(m.reused_checkpoint.unwrap_or(0)) as f64,
            ),
            (",kind=\"slot\"".to_owned(), m.reused_slot as f64),
        ]
        .into_iter()
        .chain(
            m.reused_checkpoint
                .map(|c| (",kind=\"checkpoint\"".to_owned(), c as f64)),
        )
        .collect::<Vec<_>>(),
    );
    let ops: Vec<(String, f64)> = [("save", 0), ("restore", 1)]
        .iter()
        .flat_map(|(op, a)| {
            [("ok", 0), ("error", 1)].iter().map(move |(res, b)| {
                (
                    format!(",op=\"{op}\",result=\"{res}\""),
                    m.slot_ops[*a][*b] as f64,
                )
            })
        })
        .collect();
    family(
        out,
        lab,
        "slot_ops_total",
        "Slot save and restore calls by result.",
        "counter",
        &ops,
    );
    let rounds: Vec<(String, f64)> = m
        .spec
        .iter()
        .map(|(d, v)| (format!(",drafter=\"{d}\""), v[0] as f64))
        .collect();
    family(
        out,
        lab,
        "spec_rounds_total",
        "Speculation verify windows run, by drafter.",
        "counter",
        &rounds,
    );
    // a drafter that proposes nothing countable (the CPU lookup drafter) has no ratio
    let ratios: Vec<(String, f64)> = m
        .spec
        .iter()
        .filter(|(_, v)| v[1] > 0)
        .map(|(d, v)| (format!(",drafter=\"{d}\""), v[2] as f64 / v[1] as f64))
        .collect();
    if !ratios.is_empty() {
        family(
            out,
            lab,
            "spec_accept_ratio",
            "Accepted over offered draft tokens, by drafter.",
            "gauge",
            &ratios,
        );
    } else if m.spec.is_empty() && i.totals.draft_tokens > 0 {
        family(
            out,
            lab,
            "spec_accept_ratio",
            "Accepted over offered draft tokens, all drafters together (no drafter was reported).",
            "gauge",
            &optional_sample(Some(
                i.totals.accepted_tokens as f64 / i.totals.draft_tokens as f64,
            )),
        );
    }
    family(
        out,
        lab,
        "layers_on_device",
        "Layers the device engine keeps on the device (the split point).",
        "gauge",
        &optional_sample(m.layers_on_device.map(|v| v as f64)),
    );
    family(
        out,
        lab,
        "kv_bytes",
        "Attention KV bytes of the last request's sequence at its end, by place (host = the CPU engine's cells and a device engine's host-side cells: its window history and CPU layers; device = the device caches' written cells). Absent when the backend does not report it.",
        "gauge",
        &m.kv_host_bytes
            .map(|b| (",place=\"host\"".to_owned(), b as f64))
            .into_iter()
            .chain(
                m.kv_device_bytes
                    .map(|b| (",place=\"device\"".to_owned(), b as f64)),
            )
            .collect::<Vec<_>>(),
    );
    family(
        out,
        lab,
        "recurrent_state_bytes",
        "Recurrent state (state-space, convolution and linear layers) of the last request's sequence at its end, by place; not part of kv_bytes. Absent when the model has none or the backend does not count it.",
        "gauge",
        &m.recurrent_host_bytes
            .map(|b| (",place=\"host\"".to_owned(), b as f64))
            .into_iter()
            .chain(
                m.recurrent_device_bytes
                    .map(|b| (",place=\"device\"".to_owned(), b as f64)),
            )
            .collect::<Vec<_>>(),
    );
    device_families(out, lab, m);
    for (name, help, v) in [
        (
            "oom_retries_total",
            "Allocation retries with fewer device layers (steps plus the load-time placement).",
            match (m.oom_retries, m.oom_loads) {
                (Some(a), Some(b)) => Some(a + b),
                (a, b) => a.or(b),
            },
        ),
        (
            "expert_cache_hits_total",
            "Expert-cache hits.",
            m.expert_hits,
        ),
        (
            "expert_cache_misses_total",
            "Expert-cache misses.",
            m.expert_misses,
        ),
        (
            "expert_cache_read_bytes_total",
            "Bytes read for expert-cache misses.",
            m.expert_read_bytes,
        ),
    ] {
        family(
            out,
            lab,
            name,
            help,
            "counter",
            &optional_sample(v.map(|v| v as f64)),
        );
    }
    let http: Vec<(String, f64)> = m
        .http
        .iter()
        .map(|((api, st), n)| (format!(",api=\"{api}\",status=\"{st}\""), *n as f64))
        .collect();
    family(
        out,
        lab,
        "http_requests_total",
        "HTTP responses by API family and status class.",
        "counter",
        &http,
    );
    let errors: Vec<(String, f64)> = m
        .errors
        .iter()
        .map(|(k, n)| (format!(",kind=\"{k}\""), *n as f64))
        .collect();
    family(
        out,
        lab,
        "errors_total",
        "Requests that ended in an engine error or a client disconnect.",
        "counter",
        &errors,
    );
    family(
        out,
        lab,
        "tool_calls_total",
        "Tool calls delivered to clients.",
        "counter",
        &optional_sample(Some(i.totals.tool_calls as f64)),
    );
    let mcp: Vec<(String, f64)> = m
        .mcp
        .iter()
        .map(|((server, res), n)| {
            (
                format!(",server=\"{}\",result=\"{res}\"", escape(server)),
                *n as f64,
            )
        })
        .collect();
    family(
        out,
        lab,
        "mcp_calls_total",
        "MCP tool calls by configured server and result.",
        "counter",
        &mcp,
    );
    if let Some(l) = &m.load {
        family(
            out,
            lab,
            "model_info",
            "The loaded model (1 = loaded).",
            "gauge",
            &[(
                format!(
                    ",arch=\"{}\",device=\"{}\"{}{}",
                    escape(&l.arch),
                    l.device,
                    l.quant
                        .as_ref()
                        .map_or_else(String::new, |q| format!(",quant=\"{}\"", escape(q))),
                    m.offload
                        .map_or_else(String::new, |_| format!(",mode=\"{OFFLOAD_MODE}\""))
                ),
                1.0,
            )],
        );
        family(
            out,
            lab,
            "load_seconds",
            "Seconds the last model load took.",
            "gauge",
            &optional_sample(Some(l.seconds)),
        );
    }
    if let Some(o) = &m.offload {
        for (name, kind, help, v) in [
            (
                "offload_products_total",
                "counter",
                "Dense products the device computed for the CPU engine.",
                o.products,
            ),
            (
                "offload_failed_calls_total",
                "counter",
                "Device calls that failed (the CPU computed what they were for).",
                o.failed_calls,
            ),
            (
                "offload_experts_resident",
                "gauge",
                "Routed experts on the device.",
                o.experts_resident,
            ),
            (
                "offload_expert_hits_total",
                "counter",
                "Expert items (expert and token) the device computed.",
                o.expert_hits,
            ),
            (
                "offload_expert_misses_total",
                "counter",
                "Expert items the CPU computed beside an expert store (zero without a store).",
                o.expert_misses,
            ),
            (
                "offload_expert_admissions_total",
                "counter",
                "Experts copied to the device.",
                o.admissions,
            ),
            (
                "offload_expert_admission_bytes_total",
                "counter",
                "Device bytes of the experts copied.",
                o.admission_bytes,
            ),
        ] {
            family(out, lab, name, help, kind, &optional_sample(Some(v as f64)));
        }
    }
    if let Some(now) = m.store {
        family(
            out,
            lab,
            "offload_expert_store",
            "What became of the expert store (1 = its present state).",
            "gauge",
            &StoreState::ALL.map(|s| {
                (
                    format!(",state=\"{}\"", s.name()),
                    f64::from(u8::from(s == now)),
                )
            }),
        );
    }
    let gpus = hardware["gpus"].as_array().map_or(&[][..], Vec::as_slice);
    let vram = |f: &dyn Fn(f64, f64) -> f64| -> Vec<(String, f64)> {
        gpus.iter()
            .enumerate()
            .filter_map(|(idx, g)| {
                let (used, total) = (
                    g["vram_used_bytes"].as_f64()?,
                    g["vram_total_bytes"].as_f64()?,
                );
                Some((format!(",gpu=\"{idx}\""), f(used, total)))
            })
            .collect()
    };
    family(
        out,
        lab,
        "vram_used_bytes",
        "Device memory in use (hardware reading; absent without one).",
        "gauge",
        &vram(&|u, _| u),
    );
    family(
        out,
        lab,
        "vram_free_bytes",
        "Device memory free (total - used; absent without a hardware reading).",
        "gauge",
        &vram(&|u, t| (t - u).max(0.0)),
    );
}

fn escape(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Thread-safe request accounting.
pub struct Metrics {
    inner: Mutex<Inner>,
    created: Instant,
    model: String,
    max_context: usize,
    /// The per-request records file (spec S23-R019); set once, only with `[metrics] file`.
    request_log: OnceLock<RequestLog>,
}

impl Metrics {
    /// A new, empty recorder.
    #[must_use]
    pub fn new(model: &str, max_context: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                state: "idle",
                ..Inner::default()
            }),
            created: Instant::now(),
            model: model.to_owned(),
            max_context,
            request_log: OnceLock::new(),
        }
    }

    /// Starts writing a record per finished request to `log` (spec S23-R019); the router calls this from
    /// `[metrics] file`. A second call keeps the first writer.
    pub fn enable_request_log(&self, log: RequestLog) {
        let _ = self.request_log.set(log);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Replaces the prompt size a request reports at its end. The MCP loop runs several generations under one
    /// request; the last round's prompt is the one the client's `usage` describes, and the record must say the same.
    pub fn set_prompt_tokens(&self, n: usize) {
        let mut i = self.lock();
        i.prompt_tokens = n;
        i.last_prompt_tokens = n;
    }

    /// A request starts waiting for the FIFO.
    pub fn enqueue(&self) {
        let mut i = self.lock();
        i.queued += 1;
        i.last_activity = Some(Instant::now());
    }

    /// The request got the engine: it starts reading its prompt. Returns its id.
    pub fn begin(&self, path: &str, prompt_tokens: usize) -> u64 {
        let mut i = self.lock();
        i.queued = i.queued.saturating_sub(1);
        i.running += 1;
        i.state = "reading";
        i.last_activity = Some(Instant::now());
        i.generated = 0;
        i.prompt_tokens = prompt_tokens;
        i.last_prompt_tokens = prompt_tokens;
        i.started = Some(Instant::now());
        i.first_token = None;
        i.last_token = None;
        i.prefill = None;
        i.strata.reused_now = 0;
        i.req = ReqAcc {
            path: path.to_owned(),
            ..ReqAcc::default()
        };
        i.next_id += 1;
        let id = i.next_id;
        i.ring.push_front(Record {
            id,
            path: path.to_owned(),
            state: "running",
            prompt_tokens,
            output_tokens: 0,
            finish: String::new(),
            ttft_ms: 0.0,
            decode_ms: 0.0,
            wall_s: 0.0,
            finished_at: 0,
            decode_tok_s: None,
            hit_rate: None,
        });
        i.ring.truncate(RING);
        // ids, sizes and timings only: never prompts, answers or credentials (spec S15-R006)
        tracing::info!(target: "strata::request", request_id = id, path, prompt_tokens, "request started");
        id
    }

    /// The running request `id` reads its prompt through `prefill` (spec S15-R002): its progress becomes
    /// `live.prompt_read`, whether or not the client asked for progress. Call right after [`Metrics::begin`].
    pub fn attach_prefill(&self, id: u64, prefill: Arc<Prefill>) {
        let mut i = self.lock();
        if i.next_id == id {
            i.prefill = Some(prefill);
        }
    }

    /// A request left the queue without running (rejected after enqueueing).
    pub fn dequeue(&self) {
        let mut i = self.lock();
        i.queued = i.queued.saturating_sub(1);
    }

    /// One more token was generated; `monitor` is the request's monitor record (0 when the monitor is off).
    pub fn token(&self, monitor: u64) {
        let mut i = self.lock();
        i.generated += 1;
        let now = Instant::now();
        i.last_token = Some(now);
        if i.first_token.is_none() {
            i.first_token = Some(now);
            i.state = "generating";
        }
        if let Some(r) = i.monitor.iter_mut().find(|r| r.id == monitor)
            && r.first_token_s.is_none()
        {
            r.first_token_s = Some(round3(r.started.elapsed().as_secs_f64()));
        }
    }

    /// Draft counts of request `id` (MTP drafter, S06-R016); call before [`Metrics::end`] for that request.
    pub fn drafts(&self, id: u64, proposed: usize, accepted: usize) {
        let mut i = self.lock();
        i.req.proposed = proposed;
        i.req.accepted = accepted;
        i.totals.draft_tokens += proposed as u64;
        i.totals.accepted_tokens += accepted as u64;
        if proposed > 0 {
            tracing::info!(target: "strata::request", request_id = id, draft_proposed = proposed,
                draft_accepted = accepted, "drafts");
        }
    }

    /// Cache, tool-call and forcing counts of request `id` (spec S15-R023, S15-R024); call before [`Metrics::end`].
    pub fn extras(&self, id: u64, e: Extras) {
        let mut i = self.lock();
        i.req.cached = e.reused;
        i.req.tool_calls = e.tool_calls;
        i.strata.reused_prefix += e.reused as u64;
        i.strata.reused_now = e.first_reused.unwrap_or(e.reused);
        let t = &mut i.totals;
        t.reused += e.reused as u64;
        t.tool_calls += e.tool_calls as u64;
        t.tool_calls_from_reasoning += e.rescued as u64;
        t.tool_calls_refused += e.refused as u64;
        t.forced_tool_choice += u64::from(e.forced);
        if e.tool_calls > 0 || e.forced {
            tracing::info!(target: "strata::request", request_id = id, tool_calls = e.tool_calls,
                rescued = e.rescued, refused = e.refused, forced = e.forced, "tool calls");
        }
    }

    /// Turns the monitor ring on with a byte budget (spec S15-R007); the router calls this from
    /// `server.api_monitor`, so nothing is captured without it.
    pub fn enable_monitor(&self, budget: usize) {
        let mut i = self.lock();
        i.monitor_on = true;
        i.monitor_budget = budget;
    }

    /// Starts the monitor record of a request (spec S15-R007): the body as it arrived, `queued` until the generation
    /// starts. Returns its id, or 0 when the monitor is off (all the other calls then do nothing).
    pub fn monitor_begin(
        &self,
        path: &str,
        model: &str,
        body: &Value,
        stream: bool,
        response_format: Option<&str>,
    ) -> u64 {
        // Fast path: nothing is captured without the monitor, so a large body is not serialised at all.
        if !self.lock().monitor_on {
            return 0;
        }
        // Serialize outside the metrics lock: a 16 MiB body (and its pretty form) must not block every other request's
        // metrics accounting while this one is converted.
        let (raw, cap_truncated) = capture_json(body);
        let mut i = self.lock();
        if !i.monitor_on {
            return 0;
        }
        i.next_monitor_id += 1;
        let id = i.next_monitor_id;
        let mut input = String::new();
        let (mut input_chars, mut input_truncated) = (0, cap_truncated);
        append_capped(
            &mut input,
            &mut input_chars,
            &mut input_truncated,
            &raw,
            CAPTURE_CHARS,
        );
        let rec = MonitorRecord {
            id,
            path: path.to_owned(),
            model: model.to_owned(),
            started: Instant::now(),
            started_at: epoch(),
            state: "queued",
            stream,
            response_format: response_format.map(str::to_owned),
            queue_s: 0.0,
            load_s: 0.0,
            first_token_s: None,
            wallclock_s: None,
            finished_at: None,
            input,
            input_truncated,
            output: String::new(),
            output_chars: 0,
            output_truncated: false,
            reasoning: String::new(),
            reasoning_chars: 0,
            reasoning_truncated: false,
            response: None,
            response_chars: 0,
            response_truncated: false,
            http_status: None,
            error: None,
            usage: None,
            timings: None,
        };
        i.monitor_bytes += rec.bytes();
        i.monitor.push_front(rec);
        evict_monitor(&mut i);
        id
    }

    /// The request's generation is about to run: `queued` becomes `generating` and the queue wait is recorded.
    pub fn monitor_running(&self, id: u64) {
        if id == 0 {
            return;
        }
        let mut i = self.lock();
        if let Some(r) = i.monitor.iter_mut().find(|r| r.id == id)
            && r.state == "queued"
        {
            r.state = "generating";
            r.queue_s = r.started.elapsed().as_secs_f64();
        }
    }

    /// Appends streamed answer or reasoning text to the request's record (spec S15-R007), bounded at
    /// [`CAPTURE_CHARS`] characters.
    pub fn monitor_capture(&self, id: u64, reasoning: bool, text: &str) {
        if id == 0 || text.is_empty() {
            return;
        }
        let mut i = self.lock();
        let inner = &mut *i;
        let Some(pos) = inner.monitor.iter().position(|r| r.id == id) else {
            return;
        };
        let before = inner.monitor[pos].bytes();
        let r = &mut inner.monitor[pos];
        if reasoning {
            append_capped(
                &mut r.reasoning,
                &mut r.reasoning_chars,
                &mut r.reasoning_truncated,
                text,
                CAPTURE_CHARS,
            );
        } else {
            append_capped(
                &mut r.output,
                &mut r.output_chars,
                &mut r.output_truncated,
                text,
                CAPTURE_CHARS,
            );
        }
        inner.monitor_bytes += inner.monitor[pos].bytes().saturating_sub(before);
        evict_monitor(inner);
    }

    /// The answer's HTTP status and JSON body (spec S15-R007); `error`, `usage` and `timings` are copied from the
    /// body like upstream, and a recorded error wins the final state.
    pub fn monitor_http(&self, id: u64, status: u16, body: &Value) {
        if id == 0 {
            return;
        }
        let mut i = self.lock();
        let inner = &mut *i;
        let Some(pos) = inner.monitor.iter().position(|r| r.id == id) else {
            return;
        };
        let before = inner.monitor[pos].bytes();
        let r = &mut inner.monitor[pos];
        r.http_status = Some(status);
        let (raw, cap_truncated) = capture_json(body);
        let mut response = String::new();
        let (mut chars, mut truncated) = (0, cap_truncated);
        append_capped(
            &mut response,
            &mut chars,
            &mut truncated,
            &raw,
            CAPTURE_CHARS,
        );
        r.response = Some(response);
        r.response_chars = chars;
        r.response_truncated = truncated;
        for (key, slot) in [
            ("error", &mut r.error),
            ("usage", &mut r.usage),
            ("timings", &mut r.timings),
        ] {
            if let Some(v) = body.get(key) {
                *slot = Some(v.clone());
            }
        }
        if r.error.is_some() {
            // an error response ends the record `error`, whenever it arrived (upstream's finally)
            r.state = "error";
        }
        inner.monitor_bytes += inner.monitor[pos].bytes().saturating_sub(before);
        evict_monitor(inner);
    }

    /// The status of a streamed answer (spec S15-R007): a stream records no response body, like upstream.
    pub fn monitor_status(&self, id: u64, status: u16) {
        if id == 0 {
            return;
        }
        let mut i = self.lock();
        if let Some(r) = i.monitor.iter_mut().find(|r| r.id == id) {
            r.http_status = Some(status);
        }
    }

    /// The token counts of the finished generation, as the monitor page shows them (spec S15-R007).
    pub fn monitor_usage(&self, id: u64, prompt: usize, completion: usize, cached: usize) {
        if id == 0 {
            return;
        }
        let mut i = self.lock();
        if let Some(r) = i.monitor.iter_mut().find(|r| r.id == id) {
            r.usage = Some(crate::openai::usage(prompt, completion, cached));
        }
    }

    /// Ends the request's monitor record (idempotent, spec S15-R007); a recorded error wins over `state`.
    pub fn monitor_finish(&self, id: u64, state: &'static str) {
        if id == 0 {
            return;
        }
        let mut i = self.lock();
        if let Some(r) = i.monitor.iter_mut().find(|r| r.id == id) {
            r.state = if r.error.is_some() { "error" } else { state };
            if r.finished_at.is_none() {
                r.wallclock_s = Some(r.started.elapsed().as_secs_f64());
                r.finished_at = Some(
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs()),
                );
            }
        }
    }

    /// The monitor ring for `GET /api/requests`: the list form, newest first, without the bodies (spec S15-R007).
    #[must_use]
    pub fn monitor_records(&self) -> Vec<Value> {
        self.lock().monitor.iter().map(|r| r.json(false)).collect()
    }

    /// One monitor record in full, by id; `None` when it was never kept or has been evicted (spec S15-R007).
    #[must_use]
    pub fn monitor_record(&self, id: &str) -> Option<Value> {
        let id: u64 = id.parse().ok()?;
        self.lock()
            .monitor
            .iter()
            .find(|r| r.id == id)
            .map(|r| r.json(true))
    }

    /// The request ended.
    pub fn end(&self, id: u64, finish: &str, completion_tokens: usize, outcome: Outcome) {
        self.end_with(id, finish, completion_tokens, outcome, false);
    }

    /// The worker finished successfully, but the handler still has to validate the answer (structured output): the
    /// request is neither counted as a success nor given to the request log yet. [`Metrics::reclassify`] completes it.
    pub fn end_deferred(&self, id: u64, finish: &str, completion_tokens: usize) {
        self.end_with(id, finish, completion_tokens, Outcome::Completed, true);
    }

    /// Confirms a deferred request: `true` counts it as successful, `false` records a structured-output error (the
    /// `vllm:request_success_total` counter and the request-log `outcome` are corrected). No-op for a request that was
    /// not deferred.
    pub fn reclassify(&self, id: u64, ok: bool) {
        let record = {
            let mut i = self.lock();
            let Some(record) = i.deferred.remove(&id) else {
                return;
            };
            if ok {
                i.totals.successes += 1;
            } else {
                *i.strata.errors.entry("structured_output").or_default() += 1;
            }
            if let Some(r) = i.ring.iter_mut().find(|r| r.id == id) {
                r.state = if ok { "completed" } else { "error" };
            }
            record
        };
        if let (Some(log), Some(mut rec)) = (self.request_log.get(), record) {
            if !ok {
                rec.outcome = "error";
            }
            log.submit(rec);
        }
    }

    fn end_with(
        &self,
        id: u64,
        finish: &str,
        completion_tokens: usize,
        outcome: Outcome,
        defer: bool,
    ) {
        let mut i = self.lock();
        let now = Instant::now();
        let start = i.started.unwrap_or(now);
        let wall = now.duration_since(start).as_secs_f64();
        // a request that never produced a token has no time to first token: counting its whole wall time as TTFT
        // would make the histogram and totals disagree with the request record (S23-R011)
        let ttft = i
            .first_token
            .map(|first| first.duration_since(start).as_secs_f64());
        // first token to the last one: the time after it (a reply-end session save) is not decoding
        let decode = i.first_token.map_or(0.0, |first| {
            i.last_token
                .unwrap_or(now)
                .duration_since(first)
                .as_secs_f64()
        });
        i.running = i.running.saturating_sub(1);
        i.last_activity = Some(now);
        i.state = "idle";
        i.prefill = None;
        i.totals.requests += 1;
        i.totals.prompt_tokens += i.prompt_tokens as u64;
        i.totals.output_tokens += completion_tokens as u64;
        if let Some(ttft) = ttft {
            i.totals.prompt_ms += ttft * 1000.0;
            i.ttft.observe(ttft, 1);
        }
        i.totals.decode_ms += decode * 1000.0;
        if completion_tokens > 1 && decode > 0.0 {
            i.itl.observe(
                decode / (completion_tokens - 1) as f64,
                (completion_tokens - 1) as u64,
            );
        }
        i.e2e.observe(wall, 1);
        let queued = i.strata.queue_s;
        i.strata.duration.observe(queued + wall);
        if let Some(ttft) = ttft {
            i.strata.prefill.observe(ttft);
        }
        let prefill_rate = prefill_rate(i.prompt_tokens, i.strata.reused_now, ttft);
        if let Some(rate) = prefill_rate {
            i.strata.prefill_rate.observe(rate);
        }
        let decode_rate = decode_rate(completion_tokens, decode);
        if let Some(rate) = decode_rate {
            i.strata.decode_rate.observe(rate);
        }
        match outcome {
            Outcome::Error => *i.strata.errors.entry("engine").or_default() += 1,
            Outcome::Disconnected => *i.strata.errors.entry("client_disconnect").or_default() += 1,
            Outcome::Completed => {}
        }
        match outcome {
            Outcome::Completed if !defer => i.totals.successes += 1,
            Outcome::Completed | Outcome::Disconnected | Outcome::Error => {}
        }
        match outcome {
            Outcome::Completed => {
                tracing::info!(target: "strata::request", request_id = id, finish, completion_tokens,
                    prompt_tokens = i.prompt_tokens, ttft_ms = (ttft.unwrap_or(0.0) * 1000.0).round(), seconds = (wall * 1000.0).round() / 1000.0,
                    "request finished");
            }
            Outcome::Disconnected => {
                tracing::info!(target: "strata::request", request_id = id, finish, completion_tokens,
                    seconds = (wall * 1000.0).round() / 1000.0, "request disconnected");
            }
            Outcome::Error => {
                tracing::warn!(target: "strata::request", request_id = id, finish, seconds = (wall * 1000.0).round() / 1000.0, "request failed");
            }
        }
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let prompt = i.prompt_tokens;
        let decode_tok_s = decode_rate.map(round1);
        let hit_rate = expert_hit_rate(&i.req.steps);
        if let Some(r) = i.ring.iter_mut().find(|r| r.id == id) {
            *r = Record {
                id,
                path: r.path.clone(),
                state: outcome.as_str(),
                prompt_tokens: prompt,
                output_tokens: completion_tokens,
                finish: finish.to_owned(),
                ttft_ms: ttft.unwrap_or(0.0) * 1000.0,
                decode_ms: decode * 1000.0,
                wall_s: wall,
                finished_at: at,
                decode_tok_s,
                hit_rate,
            };
        }
        // the per-request record (spec S23-R019..R020), built here and handed to the writer after the lock is released
        let record = self.request_log.get().map(|_| {
            let r = &i.req;
            let has_token = i.first_token.is_some();
            RequestRecord {
                ts: epoch_ms(),
                request_id: id,
                api: api_of(&r.path),
                path: r.path.clone(),
                model: self.model.clone(),
                device: i.strata.load.as_ref().map(|l| l.device),
                layers_on_device: r.steps.layers_on_device,
                prompt_tokens: i.prompt_tokens,
                completion_tokens,
                cached_tokens: r.cached,
                queue_seconds: secs(queued),
                prefill_seconds: has_token.then(|| secs(ttft.unwrap_or(0.0))),
                decode_seconds: has_token.then(|| secs(decode)),
                total_seconds: secs(queued + wall),
                ttft_seconds: has_token.then(|| secs(queued + ttft.unwrap_or(0.0))),
                prefill_tok_s: prefill_rate.filter(|_| has_token).map(round1),
                decode_tok_s,
                draft_proposed: r.proposed,
                draft_accepted: r.accepted,
                tool_calls: r.tool_calls,
                finish_reason: finish.to_owned(),
                outcome: match outcome {
                    Outcome::Completed => "ok",
                    Outcome::Disconnected => "cancelled",
                    Outcome::Error => "error",
                },
                step_seconds: Phase::ALL
                    .iter()
                    .filter_map(|p| r.steps.phase(*p).map(|v| (p.name(), secs(v))))
                    .collect(),
            }
        });
        if defer {
            // the handler decides; `record` is `None` when no request log is configured, but the id must still be
            // remembered so `reclassify` can count the outcome
            i.deferred.insert(id, record);
            return;
        }
        drop(i);
        if let (Some(log), Some(rec)) = (self.request_log.get(), record) {
            log.submit(rec);
        }
    }

    /// The request that is about to run waited `seconds` for the FIFO (S23-R011).
    pub fn queue_wait(&self, seconds: f64) {
        let mut i = self.lock();
        i.strata.queue_s = seconds;
        i.strata.queue.observe(seconds);
    }

    /// Records what the engine measured for one generation (S23-R010): phase times and counters add up; an unmeasured
    /// field stays absent from the output.
    pub fn steps(&self, s: &StepStats) {
        let mut i = self.lock();
        i.req.steps.merge(s);
        let m = &mut i.strata;
        for (slot, v) in m.phase.iter_mut().zip(s.phase_seconds) {
            if let Some(v) = v {
                *slot = Some(slot.unwrap_or(0.0) + v);
            }
        }
        let add = |slot: &mut Option<u64>, v: Option<u64>| {
            if let Some(v) = v {
                *slot = Some(slot.unwrap_or(0) + v);
            }
        };
        add(&mut m.reused_checkpoint, s.reused_checkpoint);
        add(&mut m.expert_hits, s.expert_cache_hits);
        add(&mut m.expert_misses, s.expert_cache_misses);
        add(&mut m.expert_read_bytes, s.expert_cache_read_bytes);
        add(&mut m.oom_retries, s.oom_retries);
        if let Some(k) = s.layers_on_device {
            m.layers_on_device = Some(k);
        }
        if let Some(b) = s.kv_host_bytes {
            m.kv_host_bytes = Some(b);
        }
        if let Some(b) = s.kv_device_bytes {
            m.kv_device_bytes = Some(b);
        }
        if let Some(b) = s.recurrent_host_bytes {
            m.recurrent_host_bytes = Some(b);
        }
        if let Some(b) = s.recurrent_device_bytes {
            m.recurrent_device_bytes = Some(b);
        }
        if let Some(c) = s.host_cache {
            let before = m.host_cache.unwrap_or_default();
            m.host_cache = Some(HostCacheStats {
                staged_bytes: before.staged_bytes + c.staged_bytes,
                staging_ns: before.staging_ns + c.staging_ns,
                ..c
            });
        }
        if let Some(c) = s.cpu_pool {
            m.cpu_pool = Some(c);
        }
    }

    /// Speculation of one generation (S23-R012): the drafter's verify windows and its draft counts; nothing is
    /// recorded for a request that did not draft.
    pub fn spec(&self, steps: &StepStats, proposed: usize, accepted: usize) {
        let Some(d) = steps.drafter else { return };
        let mut i = self.lock();
        let e = i.strata.spec.entry(d).or_default();
        e[0] += steps.spec_rounds.unwrap_or(0);
        e[1] += proposed as u64;
        e[2] += accepted as u64;
    }

    /// One slot save or restore finished (S23-R014); `tokens` are the restored prompt tokens on success.
    pub fn slot_op(&self, save: bool, ok: bool, tokens: usize) {
        let mut i = self.lock();
        i.strata.slot_ops[usize::from(!save)][usize::from(!ok)] += 1;
        if !save && ok {
            i.strata.reused_slot += tokens as u64;
        }
    }

    /// One HTTP response (S23-R015): the `api` of the path and the status class.
    pub fn http(&self, path: &str, status: u16) {
        let class = match status / 100 {
            1 => "1xx",
            2 => "2xx",
            3 => "3xx",
            4 => "4xx",
            _ => "5xx",
        };
        let mut i = self.lock();
        *i.strata.http.entry((api_of(path), class)).or_default() += 1;
    }

    /// One MCP tool call (S23-R015); `server` is a configured server name (`unknown` for an unrouted tool).
    pub fn mcp_call(&self, server: &str, ok: bool) {
        let mut i = self.lock();
        let known = i.strata.mcp.keys().any(|(s, _)| s == server);
        let distinct = i
            .strata
            .mcp
            .keys()
            .map(|(s, _)| s.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let server = if known || distinct < MCP_SERVERS {
            server.to_owned()
        } else {
            "other".to_owned()
        };
        *i.strata
            .mcp
            .entry((server, if ok { "ok" } else { "error" }))
            .or_default() += 1;
    }

    /// The loaded engine's description (S23-R017), as `Engine::load_info` reports it.
    pub fn set_load_info(&self, info: Option<LoadInfo>) {
        let mut i = self.lock();
        if let Some(r) = info.as_ref().and_then(|l| l.oom_retries) {
            i.strata.oom_loads = Some(i.strata.oom_loads.map_or(r, |o| o.max(r)));
        }
        if info.is_none() {
            // nothing is loaded: these describe the model's own caches, which went with it
            i.strata.host_cache = None;
            i.strata.cpu_pool = None;
        }
        i.strata.load = info;
    }

    /// The counters the engine keeps between requests, as `Engine::device_counters` reports them.
    pub fn set_device_counters(&self, counters: Option<DeviceCounters>) {
        self.lock().strata.device = counters;
    }

    /// The counters of the loaded model's offload and the state of its expert store, as `Engine::offload_stats` (S27-R010)
    /// and `Engine::store_state` (S27-R025) report them.
    pub fn set_offload(&self, stats: Option<OffloadStats>, store: Option<StoreState>) {
        let mut i = self.lock();
        i.strata.offload = stats;
        i.strata.store = store;
    }

    /// Time since the last request arrived or finished (since start if none).
    #[must_use]
    pub fn idle_for(&self) -> std::time::Duration {
        let i = self.lock();
        i.last_activity.unwrap_or(self.created).elapsed()
    }

    /// Prompt length of the latest request (for `/slots`).
    #[must_use]
    pub fn last_prompt_tokens(&self) -> usize {
        self.lock().last_prompt_tokens
    }

    /// `(busy, queued)`.
    #[must_use]
    pub fn busy(&self) -> (bool, usize) {
        let i = self.lock();
        (i.running > 0, i.queued)
    }

    fn live(i: &Inner) -> Value {
        let running = i.running > 0;
        json!({"state": i.state, "running": i.running, "queued": i.queued, "waiting": 0,
               "prompt_tokens": if running { i.prompt_tokens } else { 0 },
               "generated": if running { i.generated } else { 0 },
               "prompt_read": prompt_read(i), "tok_s": live_tok_s(i), "prefill_tok_s_mean": prefill_tok_s(i),
               "slots": [{"id": 0, "state": i.state}]})
    }

    /// The JSON `/metrics` body.
    #[must_use]
    pub fn json(&self, all: bool) -> Value {
        let i = self.lock();
        let n = if all { RING } else { 12 };
        let reqs: Vec<Value> = i.ring.iter().take(n).map(|r| json!({"id": r.id, "path": r.path, "state": r.state, "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens, "finish": r.finish, "ttft_ms": r.ttft_ms.round(), "decode_ms": r.decode_ms.round(), "wallclock_s": (r.wall_s * 1000.0).round() / 1000.0, "finished_at": r.finished_at, "decode_tok_s": r.decode_tok_s, "hit_rate": r.hit_rate})).collect();
        json!({
            "engine": {"model": self.model, "max_context": self.max_context},
            "live": Self::live(&i),
            "totals": {"requests": i.totals.requests, "prompt_tokens": i.totals.prompt_tokens, "output_tokens": i.totals.output_tokens, "reused": i.totals.reused,
                       "prompt_ms": i.totals.prompt_ms.round(), "decode_ms": i.totals.decode_ms.round(), "drafts_offered": i.totals.draft_tokens, "drafts_accepted": i.totals.accepted_tokens,
                       "tool_calls": i.totals.tool_calls, "tool_calls_from_reasoning": i.totals.tool_calls_from_reasoning,
                       "tool_calls_refused": i.totals.tool_calls_refused, "forced_tool_choice": i.totals.forced_tool_choice},
            "requests": reqs,
        })
    }

    /// The `/status` body.
    #[must_use]
    pub fn status(&self) -> Value {
        let i = self.lock();
        let mut s = json!({"busy": i.running > 0, "queued": i.queued, "state": i.state,
            "prompt_tokens": i.last_prompt_tokens, "generated": i.generated,
            // upstream `/v1/status` shape; the monitor page reads `activity.in_flight` (spec S21-R012)
            "activity": {"in_flight": i.running + i.queued, "requests": i.totals.requests + i.running as u64}});
        if let Some(start) = i.started.filter(|_| i.running > 0) {
            s["elapsed_s"] = json!((start.elapsed().as_secs_f64() * 10.0).round() / 10.0);
            if let Some(f) = i.first_token.filter(|_| i.generated > 1) {
                s["tokens_per_s"] = json!(
                    ((i.generated - 1) as f64 / f.elapsed().as_secs_f64().max(1e-9) * 10.0).round()
                        / 10.0
                );
            }
        }
        s
    }

    /// Prometheus text exposition (vLLM metric names plus `strata:` families), without hardware.
    #[must_use]
    pub fn prometheus(&self) -> String {
        self.prometheus_with(&Value::Null)
    }

    /// Prometheus text exposition; `hardware` is the JSON `hardware` section, or `Null` when there is none.
    #[must_use]
    pub fn prometheus_with(&self, hardware: &Value) -> String {
        let i = self.lock();
        let model = escape(&self.model);
        let lab = format!("model_name=\"{model}\"");
        let mut out = String::new();
        let mut metric = |name: &str, kind: &str, help: &str, value: String| {
            out.push_str(&format!(
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name}{{{lab}}} {value}\n"
            ));
        };
        let busy = i.running > 0;
        let used = if busy {
            i.prompt_tokens + i.generated
        } else {
            0
        };
        let kv = if self.max_context > 0 {
            ((used as f64 / self.max_context as f64).min(1.0) * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };
        metric(
            "vllm:num_requests_running",
            "gauge",
            "Requests reading their prompt or generating.",
            i.running.to_string(),
        );
        metric(
            "vllm:num_requests_waiting",
            "gauge",
            "Requests waiting for their turn.",
            i.queued.to_string(),
        );
        metric(
            "vllm:kv_cache_usage_perc",
            "gauge",
            "The running request's share of the context (1 = full).",
            kv.to_string(),
        );
        metric(
            "vllm:prompt_tokens_total",
            "counter",
            "Prompt tokens of the finished requests.",
            i.totals.prompt_tokens.to_string(),
        );
        metric(
            "vllm:generation_tokens_total",
            "counter",
            "Generated tokens.",
            i.totals.output_tokens.to_string(),
        );
        metric(
            "vllm:request_success_total",
            "counter",
            "Finished requests.",
            i.totals.successes.to_string(),
        );
        metric(
            "vllm:prefix_cache_queries_total",
            "counter",
            "Prompt tokens looked up in the prompt cache.",
            i.totals.prompt_tokens.to_string(),
        );
        metric(
            "vllm:prefix_cache_hits_total",
            "counter",
            "Prompt tokens the prompt cache already held.",
            i.totals.reused.to_string(),
        );
        metric(
            "vllm:spec_decode_num_draft_tokens_total",
            "counter",
            "Draft tokens offered (MTP drafter; 0 without --mtp).",
            i.totals.draft_tokens.to_string(),
        );
        metric(
            "vllm:spec_decode_num_accepted_tokens_total",
            "counter",
            "Draft tokens accepted (MTP drafter; 0 without --mtp).",
            i.totals.accepted_tokens.to_string(),
        );
        metric(
            "vllm:num_preemptions_total",
            "counter",
            "Preempted requests (Strata does not preempt).",
            "0".into(),
        );
        for (name, help, h) in [
            (
                "time_to_first_token_seconds",
                "Time to the first token.",
                &i.ttft,
            ),
            (
                "inter_token_latency_seconds",
                "Time between two tokens.",
                &i.itl,
            ),
            (
                "e2e_request_latency_seconds",
                "A request from start to end.",
                &i.e2e,
            ),
        ] {
            render_histogram(
                &mut out, "vllm:", name, help, &lab, &BUCKETS, &h.counts, h.sum, h.n,
            );
        }
        out.push_str("# HELP strata:live_state 1 for what the engine is doing (live.state).\n# TYPE strata:live_state gauge\n");
        for st in ["unloaded", "idle", "reading", "generating"] {
            out.push_str(&format!(
                "strata:live_state{{{lab},state=\"{st}\"}} {}\n",
                u8::from(i.state == st)
            ));
        }
        let gauge = |out: &mut String, name: &str, help: &str, kind: &str, v: String| {
            out.push_str(&format!("# HELP strata:{name} {help}\n# TYPE strata:{name} {kind}\nstrata:{name}{{{lab}}} {v}\n"))
        };
        gauge(
            &mut out,
            "engine_max_context",
            "The engine's context (engine.max_context).",
            "gauge",
            self.max_context.to_string(),
        );
        gauge(
            &mut out,
            "totals_prompt_seconds_total",
            "Time spent reading prompts (totals.prompt_ms).",
            "counter",
            format!("{:.3}", i.totals.prompt_ms / 1000.0),
        );
        gauge(
            &mut out,
            "totals_decode_seconds_total",
            "Time spent generating (totals.decode_ms).",
            "counter",
            format!("{:.3}", i.totals.decode_ms / 1000.0),
        );
        for (name, help, v) in [
            (
                "totals_tool_calls_total",
                "Tool calls delivered to clients (totals.tool_calls).",
                i.totals.tool_calls,
            ),
            (
                "totals_tool_calls_from_reasoning_total",
                "Tool calls rescued from the reasoning (totals.tool_calls_from_reasoning).",
                i.totals.tool_calls_from_reasoning,
            ),
            (
                "totals_tool_calls_refused_total",
                "Declared calls kept as reasoning text (totals.tool_calls_refused).",
                i.totals.tool_calls_refused,
            ),
            (
                "totals_forced_tool_choice_total",
                "Requests that forced a call with tool_choice (totals.forced_tool_choice).",
                i.totals.forced_tool_choice,
            ),
        ] {
            gauge(&mut out, name, help, "counter", v.to_string());
        }
        let slots: Vec<(String, f64)> = ["idle", "reading", "generating"]
            .iter()
            .map(|st| {
                (
                    format!(",state=\"{st}\""),
                    f64::from(u8::from(i.state == *st)),
                )
            })
            .collect();
        family(
            &mut out,
            &lab,
            "live_slots",
            "The batch slots in each state (live.slots).",
            "gauge",
            &slots,
        );
        family(
            &mut out,
            &lab,
            "live_tok_s",
            "Decode rate over the last seconds (live.tok_s).",
            "gauge",
            &[(String::new(), live_tok_s(&i))],
        );
        let prefill = optional_sample(prefill_tok_s(&i));
        family(
            &mut out,
            &lab,
            "live_prefill_tok_s_mean",
            "Prompt reading rate of the running request (live.prefill_tok_s_mean).",
            "gauge",
            &prefill,
        );
        let read = optional_sample(prompt_read(&i).map(|v| v as f64));
        family(
            &mut out,
            &lab,
            "live_prompt_read",
            "Prompt tokens read so far by the running request (live.prompt_read).",
            "gauge",
            &read,
        );
        let last = optional_sample(i.ring.front().and_then(|r| r.decode_tok_s));
        family(
            &mut out,
            &lab,
            "last_decode_tok_s",
            "The last request's decode rate (requests[0].decode_tok_s).",
            "gauge",
            &last,
        );
        // the expert-cache hit rate of the last request (requests[0].hit_rate); absent when it counted no routed expert
        let last_hit = optional_sample(i.ring.front().and_then(|r| r.hit_rate));
        family(
            &mut out,
            &lab,
            "last_hit_rate",
            "The expert-cache hit rate of the last request (requests[0].hit_rate): hits / (hits + misses).",
            "gauge",
            &last_hit,
        );
        hardware_families(&mut out, &lab, hardware);
        strata_families(&mut out, &lab, &i, hardware);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_rate, family, optional_sample, prefill_rate};

    #[test]
    fn optional_sample_is_present_absent_and_family_filters_non_finite() {
        assert!(optional_sample(None).is_empty());
        assert_eq!(optional_sample(Some(1.5)), [(String::new(), 1.5)]);
        let nan = optional_sample(Some(f64::NAN));
        assert_eq!(nan.len(), 1, "the helper does not filter");
        let render = |samples: &[(String, f64)]| {
            let mut out = String::new();
            family(&mut out, "l", "x", "h", "gauge", samples);
            out
        };
        assert_eq!(render(&optional_sample(None)), "");
        assert_eq!(render(&nan), "");
        assert_eq!(
            render(&optional_sample(Some(2.0))),
            "# HELP strata:x h\n# TYPE strata:x gauge\nstrata:x{l} 2\n"
        );
    }

    // covers S23-R011
    #[test]
    fn a_rate_needs_something_to_divide() {
        assert_eq!(decode_rate(11, 2.0), Some(5.0));
        assert_eq!(decode_rate(2, 0.5), Some(2.0));
        for (tokens, secs) in [(0, 2.0), (1, 2.0), (11, 0.0), (11, -1.0), (11, f64::NAN)] {
            assert_eq!(decode_rate(tokens, secs), None, "{tokens} {secs}");
        }
        assert_eq!(prefill_rate(100, 20, Some(2.0)), Some(40.0));
        assert_eq!(prefill_rate(100, 0, Some(2.0)), Some(50.0));
        for (prompt, reused, ttft) in [
            (100, 100, Some(2.0)),
            // more reused than asked for is a count from another moment, not a negative rate
            (100, 120, Some(2.0)),
            (100, 0, Some(0.0)),
            (100, 0, None),
        ] {
            assert_eq!(
                prefill_rate(prompt, reused, ttft),
                None,
                "{prompt} {reused}"
            );
        }
    }

    // covers S23-R011
    #[test]
    fn a_histogram_renders_custom_bounds_and_exact_bytes() {
        use super::Hist;
        static BOUNDS: [f64; 2] = [0.5, 2.0];
        let mut h = Hist::new(&BOUNDS);
        h.observe(0.25);
        h.observe(1.5);
        h.observe(3.0);
        let mut out = String::new();
        h.render(
            &mut out,
            r#"model_name="m",arch="cpu""#,
            "custom_seconds",
            "Some help.",
        );
        assert_eq!(
            out,
            r#"# HELP strata:custom_seconds Some help.
# TYPE strata:custom_seconds histogram
strata:custom_seconds_bucket{model_name="m",arch="cpu",le="0.5"} 1
strata:custom_seconds_bucket{model_name="m",arch="cpu",le="2"} 2
strata:custom_seconds_bucket{model_name="m",arch="cpu",le="+Inf"} 3
strata:custom_seconds_sum{model_name="m",arch="cpu"} 4.750000
strata:custom_seconds_count{model_name="m",arch="cpu"} 3
"#
        );
        out.clear();
        let empty = Hist::new(&BOUNDS);
        empty.render(
            &mut out,
            r#"model_name="m""#,
            "empty_seconds",
            "Nothing observed.",
        );
        assert_eq!(
            out,
            r#"# HELP strata:empty_seconds Nothing observed.
# TYPE strata:empty_seconds histogram
strata:empty_seconds_bucket{model_name="m",le="0.5"} 0
strata:empty_seconds_bucket{model_name="m",le="2"} 0
strata:empty_seconds_bucket{model_name="m",le="+Inf"} 0
strata:empty_seconds_sum{model_name="m"} 0.000000
strata:empty_seconds_count{model_name="m"} 0
"#
        );
    }

    // covers S23-R011
    #[test]
    fn a_request_without_a_token_has_no_ttft() {
        use super::{Metrics, Outcome};
        use std::time::Duration;
        let m = Metrics::new("mock", 1024);
        let id = m.begin("/v1/chat/completions", 3);
        std::thread::sleep(Duration::from_millis(20));
        m.end(id, "error", 0, Outcome::Error);
        let j = m.json(false);
        assert_eq!(j["totals"]["requests"], 1);
        assert_eq!(
            j["totals"]["prompt_ms"], 0.0,
            "a failed request's wall time is not time to first token"
        );
        assert_eq!(j["totals"]["decode_ms"], 0.0);
    }

    // covers S15-R002
    #[test]
    fn the_decode_time_stops_at_the_last_token_not_at_the_end_of_the_request() {
        use super::{Metrics, Outcome};
        use std::time::Duration;
        // a device engine saves the reply-end session after the last token (a state read-back of seconds at depth); that time
        // is not decoding: counting it made the server's decode rate read 4-10% below the engine's
        let m = Metrics::new("mock", 1024);
        let id = m.begin("/v1/chat/completions", 3);
        m.token(0);
        std::thread::sleep(Duration::from_millis(40));
        m.token(0);
        std::thread::sleep(Duration::from_millis(400));
        m.end(id, "stop", 2, Outcome::Completed);
        let j = m.json(false);
        let decode_ms = j["totals"]["decode_ms"].as_f64().unwrap_or(f64::NAN);
        assert!(
            (40.0..200.0).contains(&decode_ms),
            "decode_ms {decode_ms} should be about 40 (first to last token), not 440"
        );
        let rate = j["requests"][0]["decode_tok_s"].as_f64().unwrap_or(0.0);
        assert!(
            rate > 5.0,
            "decode_tok_s {rate}: one token over about 40 ms, not 440 ms (about 2.3)"
        );
    }
}
