//! `strata bench` (spec S14-R019..R023): times the reference CPU engine in-process and reports prefill and decode
//! rates, the drafter's acceptance and the engine's own phase split. Generic over [`Engine`] so the measurement logic
//! is testable with `MockEngine` and needs no model file.

use std::fmt::Write as _;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use serde_json::{Value, json};
use strata_engine::offload::{StoreMemory, StoreState};
use strata_engine::sampler::SamplerParams;
use strata_server::engine::{Engine, Finish, GenRequest, GenStats, Phase};

/// Default prompt length in tokens (S14-R019).
pub const DEFAULT_PROMPT_TOKENS: usize = 512;
/// Default number of generated tokens (S14-R019).
pub const DEFAULT_GEN_TOKENS: usize = 128;
/// Default number of timed repetitions (S14-R019).
pub const DEFAULT_REPS: usize = 3;
/// Most repetitions allowed (S14-R019).
pub const MAX_REPS: usize = 20;
/// Largest benchmark prompt accepted: a typo (`--prompt-tokens 4000000000`) must be a usage error, not a 16 GiB id
/// vector (the model's context is the real limit below this).
pub const MAX_PROMPT_TOKENS: usize = 1 << 20;
/// Largest generation accepted (the same reasoning; a decode benchmark that large is not a benchmark).
pub const MAX_GEN_TOKENS: usize = 1 << 20;

/// The text the bench prompts are cut from. Ordinary English so that the tokenizer makes a realistic mix of words.
pub(crate) const BENCH_TEXT: &str = "Strata is a local language model engine. It reads a model file, runs every transformer \
layer on the processor, and streams the answer one token at a time. A benchmark should measure the same work on every \
run, so the prompt here is fixed text, and each repetition starts it at a different place so that no two runs share \
a cached prefix. The reader of the timing report wants two numbers: how fast the prompt is read, and how fast the \
answer is written. Both depend on the machine, the model, the quantisation and the settings, and nothing else. ";

/// What to measure (S14-R019).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Prompt length in tokens (exactly this many ids are sent).
    pub prompt_tokens: usize,
    /// Tokens to generate per repetition.
    pub gen_tokens: usize,
    /// Timed repetitions.
    pub reps: usize,
}

impl Plan {
    /// Checks the ranges of S14-R019.
    ///
    /// # Errors
    /// A sentence naming the value that is out of range.
    pub fn validate(&self) -> Result<(), String> {
        if self.prompt_tokens < 1 {
            return Err("--prompt-tokens must be at least 1".into());
        }
        if self.prompt_tokens > MAX_PROMPT_TOKENS {
            return Err(format!(
                "--prompt-tokens {} is too large (at most {MAX_PROMPT_TOKENS})",
                self.prompt_tokens
            ));
        }
        if self.gen_tokens < 2 {
            return Err(
                "--gen must be at least 2 (a decode rate needs a second token to time)".into(),
            );
        }
        if self.gen_tokens > MAX_GEN_TOKENS {
            return Err(format!(
                "--gen {} is too large (at most {MAX_GEN_TOKENS})",
                self.gen_tokens
            ));
        }
        if !(1..=MAX_REPS).contains(&self.reps) {
            return Err(format!("--reps must be between 1 and {MAX_REPS}"));
        }
        if self.prompt_tokens.checked_add(self.gen_tokens).is_none() {
            return Err("--prompt-tokens plus --gen is too large".into());
        }
        Ok(())
    }
}

/// The settings the report prints next to the numbers (they are not applied here; the caller applies them).
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The model file as given.
    pub model: String,
    /// `--threads`, or `None` for one per logical CPU.
    pub threads: Option<usize>,
    /// The prefill setting as the user wrote it (`auto` or a number).
    pub prefill: String,
    /// The KV precision name.
    pub kv: String,
    /// The draft length the engine was given (0 = no drafter).
    pub draft_len: usize,
    /// Seconds the model load took (outside the timed repetitions).
    pub load_s: f64,
    /// The engine that ran: `cpu`, `gpu`, `hip` or `vulkan`; with `--device auto` the one it chose (S14-R023).
    pub engine: String,
    /// The KV residency window the device engine ran with, in cells (S07-R005); `None` for the full cache or the CPU
    /// engine (which has no window).
    pub kv_resident: Option<usize>,
    /// One plain sentence about how the run was set up (why a device was not used, what a device engine ignores).
    pub note: Option<String>,
}

/// One timed repetition.
#[derive(Debug, Clone)]
pub struct Rep {
    /// Prompt ids sent.
    pub prompt_tokens: usize,
    /// Seconds from the request to the first generated token (the whole call when none was produced).
    pub ttft_s: f64,
    /// Seconds for the whole call.
    pub total_s: f64,
    /// What the engine reported for the request.
    pub stats: GenStats,
    /// Seconds from the request to each generated token's callback, in order (S14-R027).
    pub token_times: Vec<f64>,
}

/// Median, min and max over the repetitions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// Median (the mean of the two middle values for an even count).
    pub median: f64,
    /// Smallest value.
    pub min: f64,
    /// Largest value.
    pub max: f64,
}

/// Median, min and max of `xs`; `None` for an empty list.
#[must_use]
pub fn summarize(xs: &[f64]) -> Option<Summary> {
    if xs.is_empty() {
        return None;
    }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let median = if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    };
    Some(Summary {
        median,
        min: v[0],
        max: v[n - 1],
    })
}

/// Tokens a decode window holds (S14-R027).
pub const WINDOW_TOKENS: usize = 32;

/// The rate of each consecutive whole window of `w` tokens after the first (S14-R027): with `times[i]` the arrival of
/// token `i`, window `k` is `w / (times[w(k+1)] - times[wk])`. A partial last window is dropped, and a window whose clock
/// did not move is skipped.
#[must_use]
pub fn window_rates(times: &[f64], w: usize) -> Vec<f64> {
    if w == 0 || times.len() <= w {
        return Vec::new();
    }
    (0..(times.len() - 1) / w)
        .filter_map(|k| {
            let dt = times[w * (k + 1)] - times[w * k];
            (dt > 0.0).then(|| w as f64 / dt)
        })
        .collect()
}

/// Pooled decode windows (S14-R027).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowSummary {
    /// How many windows.
    pub count: usize,
    /// Their median (the mean of the two middle values for an even count).
    pub median: f64,
    /// Their 10th percentile, nearest rank: the `ceil(count / 10)`-th smallest.
    pub p10: f64,
}

/// Median and p10 of window rates; `None` for an empty list.
#[must_use]
pub fn window_summary(rates: &[f64]) -> Option<WindowSummary> {
    let s = summarize(rates)?;
    let mut v = rates.to_vec();
    v.sort_by(f64::total_cmp);
    let rank = v.len().div_ceil(10).max(1);
    Some(WindowSummary {
        count: v.len(),
        median: s.median,
        p10: v[rank - 1],
    })
}

/// The JSON form of [`WindowSummary`] (S14-R027): `null` without a window.
#[must_use]
pub fn windows_json(w: Option<WindowSummary>) -> Value {
    w.map_or(
        Value::Null,
        |w| json!({"tokens": WINDOW_TOKENS, "count": w.count, "median": w.median, "p10": w.p10}),
    )
}

/// One human line of a benchmark summary: the median, min and max with the unit, or `n/a` when there is no rate.
#[must_use]
pub(crate) fn summary_line(label: &str, sum: Option<Summary>, unit: &str) -> String {
    match sum {
        Some(v) => format!(
            "{label} {:.2} {unit} (min {:.2}, max {:.2})",
            v.median, v.min, v.max
        ),
        None => format!("{label} n/a"),
    }
}

/// The human line of [`WindowSummary`] (S14-R027).
#[must_use]
pub fn windows_line(w: Option<WindowSummary>) -> String {
    match w {
        Some(w) => format!(
            "windows  median {:.2} tok/s, p10 {:.2} tok/s ({} windows of {WINDOW_TOKENS} tokens)",
            w.median, w.p10, w.count
        ),
        None => format!("windows  n/a (fewer than {} tokens)", WINDOW_TOKENS + 1),
    }
}

/// Prompt tokens read per second: `read` tokens over the time to the first token (S14-R020). `None` when either is zero.
#[must_use]
pub fn prefill_tok_s(read: usize, ttft_s: f64) -> Option<f64> {
    (read > 0 && ttft_s > 0.0).then(|| read as f64 / ttft_s)
}

/// Tokens written per second after the first: `(produced - 1)` over `total - ttft` (S14-R020). `None` when fewer than
/// two tokens were produced or the clock did not move.
#[must_use]
pub fn decode_tok_s(produced: usize, ttft_s: f64, total_s: f64) -> Option<f64> {
    (produced >= 2 && total_s > ttft_s).then(|| (produced - 1) as f64 / (total_s - ttft_s))
}

/// The ids of one repetition's prompt: the bench text's ids, rotated by the repetition index so that the first id
/// differs between repetitions, then repeated or cut to exactly `n` ids.
///
/// # Errors
/// The tokenizer's error text.
pub fn prompt_ids(engine: &dyn Engine, rep: usize, n: usize) -> Result<Vec<u32>, String> {
    let body = strata_server::encode_prompt(engine.tokenizer(), BENCH_TEXT, &[])
        .map_err(|e| e.to_string())?;
    if body.is_empty() {
        return Err("the tokenizer produced no ids for the bench text".into());
    }
    let k = rep % body.len();
    Ok(body[k..]
        .iter()
        .chain(body[..k].iter())
        .copied()
        .cycle()
        .take(n)
        .collect())
}

/// What one run reports (S14-R023).
#[derive(Debug, Clone)]
pub struct Report {
    /// The settings the run used.
    pub settings: Settings,
    /// The plan that was measured.
    pub plan: Plan,
    /// Each repetition.
    pub reps: Vec<Rep>,
    /// The expert store after the last repetition and what it holds of the card (S27-R018); `None` for an engine without one.
    pub store: Option<(StoreState, Option<StoreMemory>)>,
    /// A repetition ended with that store dropped or failed; it may have come back for a later one.
    pub store_lost: Option<StoreState>,
}

impl Report {
    /// Prefill rates, one per repetition that has one, with prompt tokens read net of the engine's cache.
    #[must_use]
    pub fn prefill(&self) -> Option<Summary> {
        summarize(&self.prefill_values())
    }

    fn prefill_values(&self) -> Vec<f64> {
        self.reps
            .iter()
            .filter_map(|r| {
                let read = r.prompt_tokens.saturating_sub(r.stats.cached_tokens);
                prefill_tok_s(read, r.ttft_s)
            })
            .collect()
    }

    /// Decode rates, one per repetition that has one.
    #[must_use]
    pub fn decode(&self) -> Option<Summary> {
        summarize(&self.decode_values())
    }

    fn decode_values(&self) -> Vec<f64> {
        self.reps
            .iter()
            .filter_map(|r| decode_tok_s(r.stats.completion_tokens, r.ttft_s, r.total_s))
            .collect()
    }

    /// Decode windows pooled over the repetitions (S14-R027).
    #[must_use]
    pub fn windows(&self) -> Option<WindowSummary> {
        let rates: Vec<f64> = self
            .reps
            .iter()
            .flat_map(|r| window_rates(&r.token_times, WINDOW_TOKENS))
            .collect();
        window_summary(&rates)
    }

    /// Time to first token, seconds.
    #[must_use]
    pub fn ttft(&self) -> Option<Summary> {
        let v: Vec<f64> = self.reps.iter().map(|r| r.ttft_s).collect();
        summarize(&v)
    }

    /// The drafter's counts summed over the repetitions: `(drafter, proposed, accepted, verify windows)`.
    #[must_use]
    pub fn drafts(&self) -> (Option<&'static str>, usize, usize, Option<u64>) {
        let drafter = self.reps.iter().rev().find_map(|r| r.stats.steps.drafter);
        let proposed = self.reps.iter().map(|r| r.stats.draft_proposed).sum();
        let accepted = self.reps.iter().map(|r| r.stats.draft_accepted).sum();
        let windows = self
            .reps
            .iter()
            .filter_map(|r| r.stats.steps.spec_rounds)
            .reduce(|a, b| a + b);
        (drafter, proposed, accepted, windows)
    }

    /// Accepted over proposed; `None` when nothing was proposed (S14-R021).
    #[must_use]
    pub fn acceptance(&self) -> Option<f64> {
        let (_, proposed, accepted, _) = self.drafts();
        (proposed > 0).then(|| accepted as f64 / proposed as f64)
    }

    /// The engine's phase split, summed over the repetitions; only phases some repetition measured (S14-R022).
    #[must_use]
    pub fn phases(&self) -> Vec<(Phase, f64)> {
        Phase::ALL
            .into_iter()
            .filter_map(|p| {
                let mut sum = None;
                for r in &self.reps {
                    if let Some(s) = r.stats.steps.phase(p) {
                        sum = Some(sum.unwrap_or(0.0) + s);
                    }
                }
                sum.map(|s| (p, s))
            })
            .collect()
    }

    /// Prompt tokens the engine served from its cache, summed (S14-R020).
    #[must_use]
    pub fn cached_tokens(&self) -> usize {
        self.reps.iter().map(|r| r.stats.cached_tokens).sum()
    }

    /// The caveats that apply to this run, in plain words (S14-R020..R022).
    #[must_use]
    pub fn notes(&self) -> Vec<String> {
        let mut notes = Vec::new();
        for (i, r) in self.reps.iter().enumerate() {
            if r.stats.cached_tokens > 0 {
                notes.push(format!(
                    "repetition {}: {} prompt tokens came from the cache; prefill is over the rest",
                    i + 1,
                    r.stats.cached_tokens
                ));
            }
            if r.stats.completion_tokens < self.plan.gen_tokens {
                notes.push(format!(
                    "repetition {}: stopped after {} of {} tokens ({})",
                    i + 1,
                    r.stats.completion_tokens,
                    self.plan.gen_tokens,
                    finish_name(r.stats.finish)
                ));
            }
        }
        if self.settings.draft_len > 0 && self.acceptance().is_some() {
            notes.push(
                "draft acceptance is on the bench's own repeated text, not on a workload".into(),
            );
        }
        match (self.settings.engine.as_str(), self.settings.kv_resident) {
            ("cpu", _) => notes.push(
                "KV window: not measured (the CPU reference engine has no window; device-only, S07-R005)"
                    .into(),
            ),
            (engine, Some(n)) => notes.push(format!(
                "KV window: {n} cells on the {engine} engine; the rates are with the window on. This run has no \
                 window-off twin, so the window's own cost is not separated: run again without --kv-resident to compare"
            )),
            (engine, None) => {
                notes.push(format!("KV window: none (the {engine} engine keeps its full cache)"));
            }
        }
        if let Some(state) = self.store_lost {
            notes.push(format!(
                "expert store: {} during the runs, so some or all of these rates are without it",
                state.name()
            ));
        }
        if let Some(n) = &self.settings.note {
            notes.push(n.clone());
        }
        notes
    }

    /// The window as the JSON `kv_window` field: `{"cells": N}` for a device run with a window, else `null` (S14-R022).
    #[must_use]
    pub fn kv_window_json(&self) -> Value {
        match self.settings.kv_resident {
            Some(n) if self.settings.engine != "cpu" => json!({"cells": n}),
            _ => Value::Null,
        }
    }

    /// The expert store as the JSON `expert_store` field (S14-R023): its state after the repetitions and what it held then;
    /// `null` for an engine without one.
    #[must_use]
    pub fn expert_store_json(&self) -> Value {
        let Some((state, memory)) = self.store else {
            return Value::Null;
        };
        json!({
            "state": state.name(),
            "experts": memory.map(|m| m.experts),
            "mib": memory.map(|m| m.bytes >> 20),
            "automatic": memory.map(|m| m.auto),
        })
    }

    /// The JSON object of S14-R023.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let summary = |s: Option<Summary>| match s {
            Some(s) => json!({"median": s.median, "min": s.min, "max": s.max}),
            None => Value::Null,
        };
        let (drafter, proposed, accepted, windows) = self.drafts();
        let phases: serde_json::Map<String, Value> = self
            .phases()
            .into_iter()
            .map(|(p, s)| (p.name().to_owned(), json!(s)))
            .collect();
        json!({
            "ok": true,
            "model": self.settings.model,
            "engine": self.settings.engine,
            "prompt_tokens": self.plan.prompt_tokens,
            "gen_tokens": self.plan.gen_tokens,
            "reps": self.reps.len(),
            "load_s": self.settings.load_s,
            "threads": self.settings.threads,
            "prefill": self.settings.prefill,
            "kv": self.settings.kv,
            "prefill_tok_s": summary(self.prefill()),
            "decode_tok_s": summary(self.decode()),
            "decode_windows": windows_json(self.windows()),
            "ttft_s": summary(self.ttft()),
            "draft": {
                "drafter": drafter,
                "proposed": proposed,
                "accepted": accepted,
                "acceptance": self.acceptance(),
                "spec_rounds": windows,
            },
            "kv_window": self.kv_window_json(),
            "expert_store": self.expert_store_json(),
            "phases": phases,
            "cached_tokens": self.cached_tokens(),
            "notes": self.notes(),
            "rep_details": self.reps.iter().map(|r| json!({
                "prompt_tokens": r.prompt_tokens,
                "ttft_s": r.ttft_s,
                "total_s": r.total_s,
                "produced": r.stats.completion_tokens,
                "finish": finish_name(r.stats.finish),
            })).collect::<Vec<_>>(),
        })
    }

    /// The human report (S14-R023).
    #[must_use]
    pub fn render_human(&self) -> String {
        let mut out = String::new();
        let s = &self.settings;
        let threads = s
            .threads
            .map_or("default (one per CPU)".to_owned(), |n| n.to_string());
        let _ = writeln!(out, "strata bench: {}", s.model);
        let _ = writeln!(
            out,
            "engine {}, threads {threads}, prefill {}, kv {}, load {:.2} s",
            s.engine, s.prefill, s.kv, s.load_s
        );
        let _ = writeln!(
            out,
            "prompt {} tokens, generate {}, {} repetition(s)",
            self.plan.prompt_tokens,
            self.plan.gen_tokens,
            self.reps.len()
        );
        let _ = writeln!(out, "{}", summary_line("prefill", self.prefill(), "tok/s"));
        let _ = writeln!(out, "{}", summary_line("decode ", self.decode(), "tok/s"));
        let _ = writeln!(out, "{}", windows_line(self.windows()));
        let _ = writeln!(out, "{}", summary_line("ttft   ", self.ttft(), "s"));
        let (drafter, proposed, accepted, windows) = self.drafts();
        match (drafter, proposed) {
            (Some(name), p) if p > 0 => {
                let acc = self.acceptance().map_or(String::new(), |a| {
                    format!(" ({:.1}% acceptance)", a * 100.0)
                });
                let w = windows.map_or(String::new(), |w| format!(", {w} verify windows"));
                let _ = writeln!(
                    out,
                    "draft    {name}: proposed {p}, accepted {accepted}{acc}{w}"
                );
            }
            _ => {
                let _ = writeln!(out, "draft    none (no drafter)");
            }
        }
        let phases = self.phases();
        if !phases.is_empty() {
            let parts: Vec<String> = phases
                .iter()
                .map(|(p, secs)| format!("{} {secs:.3} s", p.name()))
                .collect();
            let _ = writeln!(out, "phases   {}", parts.join(", "));
        }
        match self.store {
            Some((_, Some(m))) => {
                let _ = writeln!(
                    out,
                    "experts  {} on the card in {} MiB{}",
                    m.experts,
                    m.bytes >> 20,
                    if m.auto { " (automatic size)" } else { "" }
                );
            }
            Some((state, None)) => {
                let _ = writeln!(out, "experts  no store on the card ({})", state.name());
            }
            None => {}
        }
        for note in self.notes() {
            let _ = writeln!(out, "note     {note}");
        }
        out
    }
}

/// The word the JSON and the notes use for a finish reason.
#[must_use]
pub fn finish_name(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "stop token",
        Finish::Length => "length",
        Finish::Cancelled => "cancelled",
    }
}

/// Runs the plan on `engine`, which must already be loaded (S14-R020). Each repetition is one `generate` call with
/// greedy sampling, the prompt cache checkpoints off, and the time to the first token measured in the callback.
///
/// # Errors
/// An invalid plan, a tokenizer failure, or the engine's own error.
pub fn run(engine: &dyn Engine, plan: &Plan, settings: Settings) -> Result<Report, String> {
    plan.validate()?;
    let mut reps = Vec::with_capacity(plan.reps);
    let mut store_lost = None;
    for rep in 0..plan.reps {
        let ids = prompt_ids(engine, rep, plan.prompt_tokens)?;
        let req = GenRequest {
            ids,
            max_new: plan.gen_tokens,
            sampling: SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
            progress: Default::default(),
            prefill: Default::default(),
            pin: None,
            checkpoint: false,
        };
        let cancel = AtomicBool::new(false);
        let start = Instant::now();
        let mut token_times = Vec::with_capacity(plan.gen_tokens);
        let stats = engine
            .generate(&req, &cancel, &mut |_| {
                token_times.push(start.elapsed().as_secs_f64());
            })
            .map_err(|e| e.to_string())?;
        let total_s = start.elapsed().as_secs_f64();
        reps.push(Rep {
            prompt_tokens: plan.prompt_tokens,
            ttft_s: token_times.first().copied().unwrap_or(total_s),
            total_s,
            stats,
            token_times,
        });
        let lost = |s: &StoreState| matches!(s, StoreState::Dropped | StoreState::Failed);
        store_lost = store_lost.or(engine.store_state().filter(lost));
    }
    Ok(Report {
        store_lost,
        settings,
        plan: plan.clone(),
        reps,
        // its memory is taken at the first token, so the size is known only now
        store: engine.store_state().map(|s| (s, engine.store_memory())),
    })
}

#[cfg(test)]
mod tests {
    use super::{summarize, summary_line};
    #[test]
    fn summary_lines_show_units_rounding_and_n_a() {
        let s = summarize(&[1.234, 0.5, 2.506]).unwrap();
        assert!(summary_line("x", Some(s), "u") == "x 1.23 u (min 0.50, max 2.51)");
        assert!(summary_line("d ", None, "u") == "d  n/a");
    }
}
