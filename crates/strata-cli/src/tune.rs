//! `strata tune` (spec S14-R024): measures a few thread and prefill settings on this machine and recommends the one with
//! the best decode rate. Each candidate is a child `strata bench` process, because the thread pool is process-global.

use std::fmt::Write as _;

use serde_json::{Value, json};

/// Default prompt length for each candidate (S14-R024).
pub const DEFAULT_PROMPT_TOKENS: usize = 256;
/// Default generated tokens for each candidate (S14-R024).
pub const DEFAULT_GEN_TOKENS: usize = 64;
/// Default repetitions for each candidate (S14-R024).
pub const DEFAULT_REPS: usize = 2;

/// One setting combination to measure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// `--threads`.
    pub threads: usize,
    /// `--prefill` as the user wrote it (`auto` or a number).
    pub prefill: String,
}

/// The default thread counts: 1, half the logical CPUs and all of them, sorted and without repeats (S14-R024).
#[must_use]
pub fn default_threads(logical: usize) -> Vec<usize> {
    let mut v = vec![1, (logical / 2).max(1), logical.max(1)];
    v.sort_unstable();
    v.dedup();
    v
}

/// Parses `--threads 1,4,8`: each value 1 to 256.
///
/// # Errors
/// A sentence naming the bad value.
pub fn parse_threads(text: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let n: usize = part
            .parse()
            .map_err(|_| format!("--threads: {part:?} is not a number of threads"))?;
        if !(1..=256).contains(&n) {
            return Err(format!("--threads: {n} is outside 1 to 256"));
        }
        out.push(n);
    }
    if out.is_empty() {
        return Err("--threads: give at least one number".into());
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Parses `--prefill auto,256`: each value is `auto` or a number of tokens of at least 1.
///
/// # Errors
/// The prefill parser's sentence.
pub fn parse_prefill_list(text: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        strata_server::cpu::parse_prefill(part).map_err(|e| format!("--prefill: {e}"))?;
        let norm = if part.eq_ignore_ascii_case("auto") {
            "auto".to_owned()
        } else {
            part.to_owned()
        };
        if !out.contains(&norm) {
            out.push(norm);
        }
    }
    if out.is_empty() {
        return Err("--prefill: give at least one value (auto or a number)".into());
    }
    Ok(out)
}

/// Every combination of `threads` and `prefill`, threads outer (S14-R024).
#[must_use]
pub fn candidates(threads: &[usize], prefill: &[String]) -> Vec<Candidate> {
    threads
        .iter()
        .flat_map(|&t| {
            prefill.iter().map(move |p| Candidate {
                threads: t,
                prefill: p.clone(),
            })
        })
        .collect()
}

/// The `strata bench` arguments that measure one candidate, as JSON output.
#[must_use]
pub fn bench_args(
    model: &str,
    c: &Candidate,
    prompt_tokens: usize,
    gen_tokens: usize,
    reps: usize,
) -> Vec<String> {
    vec![
        "bench".into(),
        "--model".into(),
        model.into(),
        "--threads".into(),
        c.threads.to_string(),
        "--prefill".into(),
        c.prefill.clone(),
        "--prompt-tokens".into(),
        prompt_tokens.to_string(),
        "--gen".into(),
        gen_tokens.to_string(),
        "--reps".into(),
        reps.to_string(),
        "--output".into(),
        "json".into(),
    ]
}

/// What one candidate measured (or why it did not).
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The candidate.
    pub candidate: Candidate,
    /// Median decode tok/s (the score), `None` when it failed or produced no decode rate.
    pub decode_tok_s: Option<f64>,
    /// Median prefill tok/s, `None` when unknown.
    pub prefill_tok_s: Option<f64>,
    /// The child's error, when it failed.
    pub error: Option<String>,
}

/// Reads a child `strata bench --output json` stdout: `(decode median, prefill median)`.
///
/// # Errors
/// Not JSON, or `ok` is not true (the child's own `error` text is returned).
pub fn parse_child(stdout: &str) -> Result<(Option<f64>, Option<f64>), String> {
    let v: Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("the bench output is not JSON ({e})"))?;
    if v.get("ok").and_then(Value::as_bool) != Some(true) {
        let why = v
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("bench did not report success");
        return Err(why.to_owned());
    }
    let median = |key: &str| {
        v.get(key)
            .and_then(|s| s.get("median"))
            .and_then(Value::as_f64)
    };
    Ok((median("decode_tok_s"), median("prefill_tok_s")))
}

/// Measures each candidate with `run_one` (the child process in the command, a fake in tests). A failure of one
/// candidate is recorded and the sweep goes on.
pub fn sweep(
    cands: &[Candidate],
    run_one: &mut dyn FnMut(&Candidate) -> Result<String, String>,
) -> Vec<Outcome> {
    cands
        .iter()
        .map(|c| match run_one(c).and_then(|out| parse_child(&out)) {
            Ok((decode, prefill)) => Outcome {
                candidate: c.clone(),
                decode_tok_s: decode,
                prefill_tok_s: prefill,
                error: None,
            },
            Err(e) => Outcome {
                candidate: c.clone(),
                decode_tok_s: None,
                prefill_tok_s: None,
                error: Some(e),
            },
        })
        .collect()
}

/// The recommended outcome: the highest decode rate, ties to the smaller thread count, then the earlier candidate.
/// `None` when no candidate has a decode rate.
#[must_use]
pub fn best(outcomes: &[Outcome]) -> Option<&Outcome> {
    let mut best: Option<&Outcome> = None;
    for o in outcomes {
        let Some(score) = o.decode_tok_s else {
            continue;
        };
        let better = match best {
            None => true,
            Some(b) => {
                let bs = b.decode_tok_s.unwrap_or(0.0);
                score > bs || (score == bs && o.candidate.threads < b.candidate.threads)
            }
        };
        if better {
            best = Some(o);
        }
    }
    best
}

/// The JSON object of the command (S14-R024).
#[must_use]
pub fn to_json(model: &str, outcomes: &[Outcome]) -> Value {
    let rec = best(outcomes);
    json!({
        "ok": rec.is_some(),
        "model": model,
        "candidates": outcomes.iter().map(|o| json!({
            "threads": o.candidate.threads,
            "prefill": o.candidate.prefill,
            "decode_tok_s": o.decode_tok_s,
            "prefill_tok_s": o.prefill_tok_s,
            "error": o.error,
        })).collect::<Vec<_>>(),
        "recommended": rec.map(|o| json!({
            "threads": o.candidate.threads,
            "prefill": o.candidate.prefill,
            "decode_tok_s": o.decode_tok_s,
        })),
        "written": false,
    })
}

/// The human table and the recommendation (S14-R024). Nothing is written to any config file.
#[must_use]
pub fn render_human(model: &str, outcomes: &[Outcome]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "strata tune: {model}");
    let _ = writeln!(out, "threads  prefill   decode tok/s  prefill tok/s  note");
    for o in outcomes {
        let fmt = |v: Option<f64>| v.map_or("-".to_owned(), |x| format!("{x:.2}"));
        let note = o.error.as_deref().unwrap_or("");
        let _ = writeln!(
            out,
            "{:<8} {:<9} {:>12}  {:>13}  {note}",
            o.candidate.threads,
            o.candidate.prefill,
            fmt(o.decode_tok_s),
            fmt(o.prefill_tok_s),
        );
    }
    match best(outcomes) {
        Some(o) => {
            let _ = writeln!(
                out,
                "recommended: --threads {} --prefill {}",
                o.candidate.threads, o.candidate.prefill
            );
            let _ = writeln!(out, "config:      model.threads = {}", o.candidate.threads);
            // the field table takes a whole number or the quoted word "auto" (strata_config::fields)
            let prefill = if o.candidate.prefill == "auto" {
                "\"auto\"".to_owned()
            } else {
                o.candidate.prefill.clone()
            };
            let _ = writeln!(out, "             model.prefill = {prefill}");
            let _ = writeln!(
                out,
                "nothing was written; put these lines in your config yourself"
            );
        }
        None => {
            let _ = writeln!(
                out,
                "no candidate produced a decode rate: nothing to recommend"
            );
        }
    }
    out
}
