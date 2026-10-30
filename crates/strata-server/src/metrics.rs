//! Request accounting and the Prometheus/JSON renderings (spec S15).

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::engine::Prefill;

/// vLLM's histogram buckets (seconds).
pub const BUCKETS: [f64; 22] = [
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];
/// Requests kept in the monitor ring (spec S15-R007: a count bound; no byte budget yet, records hold no bodies).
pub const RING: usize = 100;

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
}

/// What a finished request adds to the totals beyond tokens and drafts (spec S15-R023, S15-R024).
#[derive(Default, Clone, Copy, Debug)]
pub struct Extras {
    /// Prompt tokens the engine's prefix cache served (its cache report).
    pub reused: usize,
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
    last_prompt_tokens: usize,
    last_activity: Option<Instant>,
    next_id: u64,
    ring: VecDeque<Record>,
    ttft: Histogram,
    itl: Histogram,
    e2e: Histogram,
    /// The running request's prompt progress, once attached (spec S15-R002 `prompt_read`).
    prefill: Option<Arc<Prefill>>,
}

/// One decimal, as the JSON reports rates.
fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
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
    let one = |v: Option<f64>| -> Samples { v.map(|v| (String::new(), v)).into_iter().collect() };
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
            one(hw["cpu_percent"].as_f64()),
        ),
        (
            "ram_used_bytes",
            "RAM in use (hardware.memory_total_bytes - hardware.memory_available_bytes).",
            one(ram_used),
        ),
        (
            "ram_total_bytes",
            "RAM (hardware.memory_total_bytes).",
            one(hw["memory_total_bytes"].as_f64()),
        ),
    ];
    for (name, help, samples) in families {
        family(out, lab, name, help, "gauge", &samples);
    }
}

/// Thread-safe request accounting.
pub struct Metrics {
    inner: Mutex<Inner>,
    created: Instant,
    model: String,
    max_context: usize,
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
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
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
        i.prefill = None;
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

    /// One more token was generated.
    pub fn token(&self) {
        let mut i = self.lock();
        i.generated += 1;
        if i.first_token.is_none() {
            i.first_token = Some(Instant::now());
            i.state = "generating";
        }
    }

    /// Draft counts of request `id` (MTP drafter, S06-R016); call before [`Metrics::end`] for that request.
    pub fn drafts(&self, id: u64, proposed: usize, accepted: usize) {
        let mut i = self.lock();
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

    /// The request ended.
    pub fn end(&self, id: u64, finish: &str, completion_tokens: usize, outcome: Outcome) {
        let mut i = self.lock();
        let now = Instant::now();
        let start = i.started.unwrap_or(now);
        let first = i.first_token.unwrap_or(now);
        let (ttft, decode, wall) = (
            first.duration_since(start).as_secs_f64(),
            now.duration_since(first).as_secs_f64(),
            now.duration_since(start).as_secs_f64(),
        );
        i.running = i.running.saturating_sub(1);
        i.last_activity = Some(now);
        i.state = "idle";
        i.prefill = None;
        i.totals.requests += 1;
        i.totals.prompt_tokens += i.prompt_tokens as u64;
        i.totals.output_tokens += completion_tokens as u64;
        i.totals.prompt_ms += ttft * 1000.0;
        i.totals.decode_ms += decode * 1000.0;
        i.ttft.observe(ttft, 1);
        if completion_tokens > 1 && decode > 0.0 {
            i.itl.observe(
                decode / (completion_tokens - 1) as f64,
                (completion_tokens - 1) as u64,
            );
        }
        i.e2e.observe(wall, 1);
        match outcome {
            Outcome::Completed => {
                tracing::info!(target: "strata::request", request_id = id, finish, completion_tokens,
                    prompt_tokens = i.prompt_tokens, ttft_ms = (ttft * 1000.0).round(), seconds = (wall * 1000.0).round() / 1000.0,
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
        let decode_tok_s = (completion_tokens > 1 && decode > 0.0)
            .then(|| round1((completion_tokens - 1) as f64 / decode));
        if let Some(r) = i.ring.iter_mut().find(|r| r.id == id) {
            *r = Record {
                id,
                path: r.path.clone(),
                state: outcome.as_str(),
                prompt_tokens: prompt,
                output_tokens: completion_tokens,
                finish: finish.to_owned(),
                ttft_ms: ttft * 1000.0,
                decode_ms: decode * 1000.0,
                wall_s: wall,
                finished_at: at,
                decode_tok_s,
            };
        }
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
        let reqs: Vec<Value> = i.ring.iter().take(n).map(|r| json!({"id": r.id, "path": r.path, "state": r.state, "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens, "finish": r.finish, "ttft_ms": r.ttft_ms.round(), "decode_ms": r.decode_ms.round(), "wallclock_s": (r.wall_s * 1000.0).round() / 1000.0, "finished_at": r.finished_at, "decode_tok_s": r.decode_tok_s})).collect();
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
        let mut s = json!({"busy": i.running > 0, "queued": i.queued, "state": i.state, "prompt_tokens": i.last_prompt_tokens, "generated": i.generated});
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
        let model = self.model.replace('\\', "\\\\").replace('"', "\\\"");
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
            i.totals.requests.to_string(),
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
                "vllm:time_to_first_token_seconds",
                "Time to the first token.",
                &i.ttft,
            ),
            (
                "vllm:inter_token_latency_seconds",
                "Time between two tokens.",
                &i.itl,
            ),
            (
                "vllm:e2e_request_latency_seconds",
                "A request from start to end.",
                &i.e2e,
            ),
        ] {
            out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
            for (b, c) in BUCKETS.iter().zip(h.counts) {
                out.push_str(&format!("{name}_bucket{{{lab},le=\"{b}\"}} {c}\n"));
            }
            out.push_str(&format!("{name}_bucket{{{lab},le=\"+Inf\"}} {}\n{name}_sum{{{lab}}} {:.6}\n{name}_count{{{lab}}} {}\n", h.n, h.sum, h.n));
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
        let prefill: Vec<(String, f64)> = prefill_tok_s(&i)
            .map(|v| (String::new(), v))
            .into_iter()
            .collect();
        family(
            &mut out,
            &lab,
            "live_prefill_tok_s_mean",
            "Prompt reading rate of the running request (live.prefill_tok_s_mean).",
            "gauge",
            &prefill,
        );
        let read: Vec<(String, f64)> = prompt_read(&i)
            .map(|v| (String::new(), v as f64))
            .into_iter()
            .collect();
        family(
            &mut out,
            &lab,
            "live_prompt_read",
            "Prompt tokens read so far by the running request (live.prompt_read).",
            "gauge",
            &read,
        );
        let last: Vec<(String, f64)> = i
            .ring
            .front()
            .and_then(|r| r.decode_tok_s)
            .map(|v| (String::new(), v))
            .into_iter()
            .collect();
        family(
            &mut out,
            &lab,
            "last_decode_tok_s",
            "The last request's decode rate (requests[0].decode_tok_s).",
            "gauge",
            &last,
        );
        hardware_families(&mut out, &lab, hardware);
        out
    }
}
