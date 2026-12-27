//! `strata bench --url` (spec S14-R026): times a running server over HTTP. Each repetition sends one streamed chat
//! request and reads the server's own per-request record from `/metrics` (`requests[0]`: `ttft_ms`, `decode_ms`,
//! `prompt_tokens`, `output_tokens`), so the server's clock decides the rates. The client's time to the first text
//! delta is reported beside it. Nothing here loads a model.

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::bench::{
    BENCH_TEXT, Plan, Summary, WINDOW_TOKENS, WindowSummary, decode_tok_s, prefill_tok_s,
    summarize, summary_line, window_rates, window_summary, windows_json, windows_line,
};

/// Largest single SSE line `bench --url` accepts (a tool-call delta is far below this).
const MAX_STREAM_LINE: u64 = 4 << 20;
/// Largest whole stream `bench --url` reads (a 100k-token answer is a few MB).
const MAX_STREAM_BYTES: u64 = 256 << 20;

/// How the record of one request was matched to it (S14-R026).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attribution {
    /// The completed-request count rose by exactly one and the newest record is a chat request: it is this one.
    Ours,
    /// Other requests finished meanwhile, or the newest record is not a chat request: the server was shared.
    Contended,
    /// No new record appeared (an old server, or the monitor ring is empty): nothing to attribute.
    NoRecord,
}

/// Decides [`Attribution`] from the completed-request counts before and after the request and the newest record's path.
#[must_use]
pub fn attribution(before: u64, after: u64, newest_path: Option<&str>) -> Attribution {
    if after == before {
        Attribution::NoRecord
    } else if after == before.saturating_add(1)
        && newest_path.is_some_and(|p| p.ends_with("/chat/completions"))
    {
        Attribution::Ours
    } else {
        Attribution::Contended
    }
}

/// The text of one repetition: the bench text's words, started at a different word per repetition, about
/// `prompt_tokens` tokens long (English is about 4 tokens per 3 words; the server's own count is what is reported).
#[must_use]
pub fn prompt_text(rep: usize, prompt_tokens: usize) -> String {
    let words: Vec<&str> = BENCH_TEXT.split_whitespace().collect();
    let want = prompt_tokens.saturating_mul(3) / 4;
    let want = want.max(1);
    (0..want)
        .map(|i| words[i.wrapping_add(rep) % words.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

/// One repetition as the server and the client saw it.
#[derive(Debug, Clone)]
pub struct UrlRep {
    /// Prompt tokens the server counted for the request (cached ones included).
    pub prompt_tokens: usize,
    /// Prompt tokens the server reused from its cache for this request (the change of `totals.reused`).
    pub cached_tokens: usize,
    /// Tokens the server generated.
    pub output_tokens: usize,
    /// The server's finish reason (`stop`, `length`, ...).
    pub finish: String,
    /// The server's time to the first token, seconds (`ttft_ms`).
    pub ttft_s: f64,
    /// The server's time from the first token to the end, seconds (`decode_ms`).
    pub decode_s: f64,
    /// The client's time to the first text delta, seconds (`None` when no text arrived).
    pub client_ttft_s: Option<f64>,
    /// The client's time for the whole request, seconds.
    pub client_total_s: f64,
    /// How the server record was matched to this request.
    pub attribution: Attribution,
    /// Client seconds at each text delta, in order (S14-R027); at most `gen_tokens + 1` are kept.
    pub delta_times: Vec<f64>,
}

/// The `strata bench --url` report (S14-R026).
#[derive(Debug, Clone)]
pub struct UrlReport {
    /// The base URL as given.
    pub url: String,
    /// The model name the server reports (`/metrics` `engine.model`), empty when unknown.
    pub model: String,
    /// The plan: `prompt_tokens` is the approximate length the text was built to.
    pub plan: Plan,
    /// Each repetition.
    pub reps: Vec<UrlRep>,
}

impl UrlReport {
    fn attributed(&self) -> impl Iterator<Item = &UrlRep> {
        self.reps
            .iter()
            .filter(|r| r.attribution == Attribution::Ours)
    }

    /// Prefill rate over the attributed repetitions: the server's uncached prompt tokens over its time to the first token.
    #[must_use]
    pub fn prefill(&self) -> Option<Summary> {
        summarize(
            &self
                .attributed()
                .filter_map(|r| {
                    prefill_tok_s(r.prompt_tokens.saturating_sub(r.cached_tokens), r.ttft_s)
                })
                .collect::<Vec<_>>(),
        )
    }

    /// Decode rate over the attributed repetitions, from the server's clock (S14-R020's definition).
    #[must_use]
    pub fn decode(&self) -> Option<Summary> {
        summarize(
            &self
                .attributed()
                .filter_map(|r| decode_tok_s(r.output_tokens, r.ttft_s, r.ttft_s + r.decode_s))
                .collect::<Vec<_>>(),
        )
    }

    /// Decode windows from the client's text-delta times, pooled over the attributed repetitions whose deltas cover
    /// enough of the server's tokens ([`deltas_cover`], S14-R027).
    #[must_use]
    pub fn windows(&self) -> Option<WindowSummary> {
        let rates: Vec<f64> = self
            .attributed()
            .filter(|r| deltas_cover(r.delta_times.len(), r.output_tokens))
            .flat_map(|r| window_rates(&r.delta_times, WINDOW_TOKENS))
            .collect();
        window_summary(&rates)
    }

    /// The server's time to the first token, seconds, over the attributed repetitions.
    #[must_use]
    pub fn ttft(&self) -> Option<Summary> {
        summarize(&self.attributed().map(|r| r.ttft_s).collect::<Vec<_>>())
    }

    /// The client's time to the first text delta over every repetition that had one.
    #[must_use]
    pub fn client_ttft(&self) -> Option<Summary> {
        summarize(
            &self
                .reps
                .iter()
                .filter_map(|r| r.client_ttft_s)
                .collect::<Vec<_>>(),
        )
    }

    /// The median prompt length the server counted, over the attributed repetitions: the others have no record and hold a 0.
    fn median_counted(&self) -> Option<usize> {
        let mut counted: Vec<usize> = self.attributed().map(|r| r.prompt_tokens).collect();
        counted.sort_unstable();
        counted.get(counted.len() / 2).copied()
    }

    /// The number of repetitions whose record was attributed to them.
    #[must_use]
    pub fn attributed_count(&self) -> usize {
        self.attributed().count()
    }

    /// The caveats of this run, in plain words (S14-R026).
    #[must_use]
    pub fn notes(&self) -> Vec<String> {
        let mut notes = Vec::new();
        if let Some(mid) = self.median_counted() {
            notes.push(format!(
                "prompt length is approximate over HTTP: built to about {} tokens, the server counted a median of {mid}",
                self.plan.prompt_tokens
            ));
        }
        let contended = self
            .reps
            .iter()
            .filter(|r| r.attribution == Attribution::Contended)
            .count();
        let no_record = self
            .reps
            .iter()
            .filter(|r| r.attribution == Attribution::NoRecord)
            .count();
        if contended > 0 {
            notes.push(format!(
                "{contended} repetition(s) shared the server with other requests: their server numbers are left out"
            ));
        }
        if no_record > 0 {
            notes.push(format!(
                "{no_record} repetition(s) had no record in /metrics: their server numbers are left out"
            ));
        }
        let (mut deltas, mut tokens) = (0usize, 0usize);
        for (i, r) in self.reps.iter().enumerate() {
            if r.attribution != Attribution::Ours {
                // a foreign or missing record has no server token count to compare with
            } else if deltas_cover(r.delta_times.len(), r.output_tokens) {
                deltas += r.delta_times.len();
                tokens += r.output_tokens;
            } else {
                notes.push(format!(
                    "repetition {}: {} text deltas for {} tokens, so its decode windows are left out",
                    i + 1,
                    r.delta_times.len(),
                    r.output_tokens
                ));
            }
            if r.cached_tokens > 0 {
                notes.push(format!(
                    "repetition {}: {} prompt tokens came from the server's cache; prefill is over the rest",
                    i + 1,
                    r.cached_tokens
                ));
            }
        }
        if deltas < tokens {
            notes.push(format!(
                "decode windows count text deltas on the client clock: {deltas} of {tokens} tokens wrote one, so a window can span a few more tokens than {WINDOW_TOKENS}"
            ));
        }
        notes.push(
            "rates and ttft are the server's own clock (/metrics, whole milliseconds); client_ttft_s includes the HTTP round trip"
                .into(),
        );
        notes.push(
            "KV window: not reported over HTTP (kv_window null); the server's own settings decide it".into(),
        );
        notes.push(
            "draft acceptance is not in the server's request record, so it is not reported here"
                .into(),
        );
        notes
    }

    /// The JSON object of `--url` mode.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let summary = |s: Option<Summary>| match s {
            Some(s) => json!({"median": s.median, "min": s.min, "max": s.max}),
            None => Value::Null,
        };
        json!({
            "ok": true,
            "mode": "url",
            "url": self.url,
            "model": self.model,
            "prompt_tokens_requested": self.plan.prompt_tokens,
            "gen_tokens": self.plan.gen_tokens,
            "reps": self.reps.len(),
            "attributed_reps": self.attributed_count(),
            "prefill_tok_s": summary(self.prefill()),
            "decode_tok_s": summary(self.decode()),
            "decode_windows": windows_json(self.windows()),
            "ttft_s": summary(self.ttft()),
            "client_ttft_s": summary(self.client_ttft()),
            "kv_window": null,
            "notes": self.notes(),
            "rep_details": self.reps.iter().map(|r| json!({
                "prompt_tokens": r.prompt_tokens,
                "cached_tokens": r.cached_tokens,
                "output_tokens": r.output_tokens,
                "finish": r.finish,
                "ttft_s": r.ttft_s,
                "decode_s": r.decode_s,
                "client_ttft_s": r.client_ttft_s,
                "client_total_s": r.client_total_s,
                "attribution": match r.attribution {
                    Attribution::Ours => "ours",
                    Attribution::Contended => "contended",
                    Attribution::NoRecord => "no_record",
                },
            })).collect::<Vec<_>>(),
        })
    }

    /// The human report of `--url` mode.
    #[must_use]
    pub fn render_human(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "strata bench: {} (over HTTP)", self.url);
        let _ = writeln!(
            out,
            "model {}",
            if self.model.is_empty() {
                "(unknown)"
            } else {
                &self.model
            }
        );
        let _ = writeln!(
            out,
            "prompt about {} tokens (server-counted in the detail), generate {}, {} repetition(s), {} attributed",
            self.plan.prompt_tokens,
            self.plan.gen_tokens,
            self.reps.len(),
            self.attributed_count()
        );
        let _ = writeln!(out, "{}", summary_line("prefill", self.prefill(), "tok/s"));
        let _ = writeln!(out, "{}", summary_line("decode ", self.decode(), "tok/s"));
        let _ = writeln!(out, "{}", windows_line(self.windows()));
        let _ = writeln!(out, "{}", summary_line("ttft   ", self.ttft(), "s"));
        let _ = writeln!(
            out,
            "{}",
            summary_line("client ", self.client_ttft(), "s (first text delta)")
        );
        for note in self.notes() {
            let _ = writeln!(out, "note     {note}");
        }
        out
    }
}

/// The HTTP side: one agent, the base URL and the optional API key (`Authorization: Bearer`). Unlike the monitor's
/// client there is no short global timeout: a long streamed answer is what is being timed.
pub struct Client {
    agent: ureq::Agent,
    base: String,
    key: Option<String>,
}

/// Whether a repetition's text deltas stand in for its tokens in the decode windows (S14-R027): no more deltas than
/// tokens, and at least 95% as many (a reasoning tag or a held-back piece writes no text).
#[must_use]
pub fn deltas_cover(deltas: usize, tokens: usize) -> bool {
    deltas <= tokens && deltas.saturating_mul(20) >= tokens.saturating_mul(19)
}

/// One streamed chat request as the client saw it.
#[derive(Debug, Clone)]
pub struct Streamed {
    /// Seconds to the first text delta (`None` when none arrived).
    pub first_text_s: Option<f64>,
    /// Seconds at each text delta, in order (S14-R027); at most `gen_tokens + 1` are kept.
    pub delta_times: Vec<f64>,
    /// Seconds for the whole stream.
    pub total_s: f64,
}

impl Client {
    /// A client for `base`, sending the key when one is given.
    #[must_use]
    pub fn new(base: &str, key: Option<String>) -> Self {
        Self {
            agent: ureq::Agent::config_builder()
                .timeout_connect(Some(Duration::from_secs(30)))
                .timeout_recv_response(Some(Duration::from_secs(600)))
                .timeout_recv_body(Some(Duration::from_secs(600)))
                .build()
                .into(),
            base: base.trim_end_matches('/').to_string(),
            key,
        }
    }

    /// `GET /metrics` (the JSON body).
    ///
    /// # Errors
    /// A plain sentence: the connection failed, the status was not 2xx, or the body is not JSON.
    pub fn metrics(&self) -> Result<Value, String> {
        let url = format!("{}/metrics", self.base);
        let mut req = self.agent.get(&url);
        if let Some(key) = &self.key {
            req = req.header("authorization", format!("Bearer {key}"));
        }
        let mut body = match req.call() {
            Ok(res) => res.into_body(),
            Err(ureq::Error::StatusCode(code)) => {
                return Err(format!("GET {url} answered HTTP {code}"));
            }
            Err(e) => return Err(format!("GET {url} failed: {e}")),
        };
        let text = crate::http::read_body(&mut body, &format!("GET {url}"))?;
        serde_json::from_str(&text).map_err(|e| format!("GET {url}: unparsable JSON: {e}"))
    }

    /// One streamed `POST /v1/chat/completions` at temperature 0 with `max_tokens = gen`, read to `[DONE]`.
    ///
    /// # Errors
    /// A plain sentence: the connection failed, the status was not 2xx, or the stream carried an error.
    pub fn chat(&self, model: &str, text: &str, gen_tokens: usize) -> Result<Streamed, String> {
        let url = format!("{}/v1/chat/completions", self.base);
        let body = json!({
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": gen_tokens,
            "temperature": 0,
            "stream": true,
        });
        let mut req = self
            .agent
            .post(&url)
            .header("content-type", "application/json");
        if let Some(key) = &self.key {
            req = req.header("authorization", format!("Bearer {key}"));
        }
        let start = Instant::now();
        let res = req.send(body.to_string()).map_err(|e| match e {
            ureq::Error::StatusCode(code) => format!("POST {url} answered HTTP {code}"),
            e => format!("POST {url} failed: {e}"),
        })?;
        let reader = BufReader::new(res.into_body().into_reader());
        let mut first: Option<f64> = None;
        let keep = gen_tokens.saturating_add(1);
        let mut delta_times: Vec<f64> = Vec::with_capacity(keep.min(1 << 16));
        // a hostile or broken server must not make the CLI grow a line (or a stream) without bound
        let mut total = 0u64;
        let mut read = reader;
        loop {
            let mut raw = Vec::new();
            let n = read
                .by_ref()
                .take(MAX_STREAM_LINE + 1)
                .read_until(b'\n', &mut raw)
                .map_err(|e| format!("POST {url}: the stream broke: {e}"))?;
            if n == 0 {
                break;
            }
            if raw.len() as u64 > MAX_STREAM_LINE {
                return Err(format!(
                    "POST {url}: a stream line is larger than {} MiB",
                    MAX_STREAM_LINE >> 20
                ));
            }
            total = total.saturating_add(n as u64);
            if total > MAX_STREAM_BYTES {
                return Err(format!(
                    "POST {url}: the stream is larger than {} MiB",
                    MAX_STREAM_BYTES >> 20
                ));
            }
            let line = std::str::from_utf8(&raw)
                .map_err(|_| format!("POST {url}: the stream is not UTF-8"))?;
            match stream_line(line).map_err(|e| format!("POST {url}: {e}"))? {
                StreamLine::Done => break,
                StreamLine::Other => {}
                StreamLine::Text => {
                    let now = start.elapsed().as_secs_f64();
                    first.get_or_insert(now);
                    // more deltas than the request could produce tokens are a mismatch anyway: stop keeping them
                    if delta_times.len() < keep {
                        delta_times.push(now);
                    }
                }
            }
        }
        Ok(Streamed {
            first_text_s: first,
            delta_times,
            total_s: start.elapsed().as_secs_f64(),
        })
    }
}

/// The unsigned number at `path` in `v`, or 0 when any step is missing.
fn count(v: &Value, path: &[&str]) -> u64 {
    let mut cur = v;
    for k in path {
        match cur.get(*k) {
            Some(next) => cur = next,
            None => return 0,
        }
    }
    cur.as_u64().unwrap_or(0)
}

/// Waits until the completed-request count passes `before` (the server writes its record when a request ends, which
/// can be a moment after the stream closes), then returns the metrics. Gives up after about three seconds.
fn await_record(client: &Client, before: u64) -> Result<Value, String> {
    let mut last = client.metrics()?;
    for _ in 0..30 {
        if count(&last, &["totals", "requests"]) > before {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
        last = client.metrics()?;
    }
    Ok(last)
}

/// The finished records newer than `before_id`, newest first (the server pushes a record at request start and rewrites
/// it at the end, so a running record must not be read as this repetition's result).
fn finished_since(after: &Value, before_id: u64) -> Vec<&Value> {
    after["requests"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|r| {
                    r["id"].as_u64().is_some_and(|id| id > before_id)
                        && matches!(
                            r["state"].as_str(),
                            Some("completed" | "disconnected" | "error")
                        )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// What a line of the reply's event stream is to the clock.
#[derive(Debug, PartialEq, Eq)]
enum StreamLine {
    /// The reply is over.
    Done,
    /// A piece of the reply or of its reasoning.
    Text,
    /// Anything without a text: a blank or keep-alive line, the role, the finish reason, the usage.
    Other,
}

/// # Errors
/// An event that is not JSON, or the error that the server reports in one.
fn stream_line(line: &str) -> Result<StreamLine, String> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(StreamLine::Other);
    };
    let data = data.trim();
    if data == "[DONE]" {
        return Ok(StreamLine::Done);
    }
    let event: Value =
        serde_json::from_str(data).map_err(|e| format!("a stream event is not JSON: {e}"))?;
    if let Some(err) = event.get("error") {
        return Err(format!("the server reported an error: {err}"));
    }
    let delta = &event["choices"][0]["delta"];
    let has_text = ["content", "reasoning_content"]
        .iter()
        .any(|k| delta[*k].as_str().is_some_and(|s| !s.is_empty()));
    Ok(if has_text {
        StreamLine::Text
    } else {
        StreamLine::Other
    })
}

/// One repetition's report from its server record and the client's stream (S14-R026): the record's numbers count only
/// when it is ours; milliseconds become seconds, and missing or wrong-typed fields are zero or empty.
fn recorded_rep(
    attribution: Attribution,
    rec: Option<&Value>,
    reused: usize,
    streamed: Streamed,
) -> UrlRep {
    let rec = rec.filter(|_| attribution == Attribution::Ours);
    let number = |path: &[&str]| rec.map_or(0, |r| count(r, path)) as usize;
    let secs = |key: &str| rec.and_then(|r| r[key].as_f64()).unwrap_or(0.0) / 1000.0;
    UrlRep {
        prompt_tokens: number(&["prompt_tokens"]),
        cached_tokens: if rec.is_some() { reused } else { 0 },
        output_tokens: number(&["output_tokens"]),
        finish: rec
            .and_then(|r| r["finish"].as_str())
            .unwrap_or_default()
            .to_owned(),
        ttft_s: secs("ttft_ms"),
        decode_s: secs("decode_ms"),
        client_ttft_s: streamed.first_text_s,
        client_total_s: streamed.total_s,
        attribution,
        delta_times: streamed.delta_times,
    }
}

/// Runs the plan against the server at `client` (S14-R026). Repetitions are sequential.
///
/// # Errors
/// An invalid plan, or a request or `/metrics` read that failed (the sentence names it).
pub fn run(client: &Client, url: &str, plan: &Plan) -> Result<UrlReport, String> {
    plan.validate()?;
    let mut reps = Vec::with_capacity(plan.reps);
    let mut model = String::new();
    for rep in 0..plan.reps {
        let before = client.metrics()?;
        if model.is_empty() {
            model = before["engine"]["model"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
        }
        let before_n = count(&before, &["totals", "requests"]);
        let before_reused = count(&before, &["totals", "reused"]);
        let before_id = before["requests"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|r| r["id"].as_u64())
            .unwrap_or(0);
        let streamed = client.chat(
            &model,
            &prompt_text(rep, plan.prompt_tokens),
            plan.gen_tokens,
        )?;
        let after = await_record(client, before_n)?;
        let after_n = count(&after, &["totals", "requests"]);
        let finished = finished_since(&after, before_id);
        // only this repetition's record may feed the numbers: a second finished request means contention, and a
        // still-running one is not an answer at all
        let newest = (finished.len() == 1).then(|| finished[0]);
        let attribution = attribution(before_n, after_n, newest.and_then(|r| r["path"].as_str()));
        let reused = count(&after, &["totals", "reused"]).saturating_sub(before_reused) as usize;
        reps.push(recorded_rep(attribution, newest, reused, streamed));
    }
    Ok(UrlReport {
        url: url.trim_end_matches('/').to_owned(),
        model,
        plan: plan.clone(),
        reps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // covers S14-R026
    #[test]
    fn only_a_text_of_the_reply_starts_the_clock() {
        let delta = |d: &str| format!("data: {{\"choices\":[{{\"delta\":{d}}}]}}\r\n");
        for text in [
            delta(r#"{"content":"a"}"#),
            delta(r#"{"reasoning_content":"b"}"#),
            // the space after the colon is optional
            delta(r#"{"content":" "}"#).replacen("data: ", "data:", 1),
        ] {
            assert_eq!(stream_line(&text), Ok(StreamLine::Text), "{text}");
        }
        for other in [
            String::new(),
            "\n".into(),
            ": keep-alive\n".into(),
            "event: message\n".into(),
            delta(r#"{"role":"assistant","content":""}"#),
            delta("{}"),
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3}}\n".into(),
        ] {
            assert_eq!(stream_line(&other), Ok(StreamLine::Other), "{other}");
        }
        assert_eq!(stream_line("data: [DONE]\r\n"), Ok(StreamLine::Done));
        let error = stream_line("data: {\"error\":{\"message\":\"no memory\"}}\n").unwrap_err();
        assert!(error.contains("no memory"), "{error}");
        assert!(stream_line("data: {\n").unwrap_err().contains("not JSON"));
    }

    // covers S14-R026
    #[test]
    fn a_request_record_becomes_a_url_rep() {
        let rec = json!({"prompt_tokens": 12, "output_tokens": 5, "ttft_ms": 1250.0, "decode_ms": 350.0, "finish": "stop"});
        let s = Streamed {
            first_text_s: None,
            delta_times: vec![],
            total_s: 0.0,
        };
        let r = recorded_rep(Attribution::Ours, Some(&rec), 3, s.clone());
        assert!(r.prompt_tokens == 12 && r.cached_tokens == 3 && r.output_tokens == 5);
        assert!(r.finish == "stop" && r.ttft_s == 1.25 && r.decode_s == 0.35);
        let r = recorded_rep(Attribution::Contended, Some(&rec), 3, s.clone());
        assert!(r.prompt_tokens == 0 && r.cached_tokens == 0 && r.finish.is_empty());
        let bad = json!({"prompt_tokens": 7.0, "ttft_ms": 500, "finish": 4});
        let r = recorded_rep(Attribution::Ours, Some(&bad), 1, s);
        assert!(r.prompt_tokens == 0 && r.output_tokens == 0 && r.cached_tokens == 1);
        assert!(r.finish.is_empty() && r.ttft_s == 0.5 && r.decode_s == 0.0);
    }

    fn rep(
        attr: Attribution,
        prompt: usize,
        cached: usize,
        out: usize,
        ttft: f64,
        decode: f64,
    ) -> UrlRep {
        UrlRep {
            prompt_tokens: prompt,
            cached_tokens: cached,
            output_tokens: out,
            finish: "length".into(),
            ttft_s: ttft,
            decode_s: decode,
            client_ttft_s: Some(ttft + 0.01),
            client_total_s: ttft + decode + 0.02,
            attribution: attr,
            delta_times: Vec::new(),
        }
    }

    // covers S14-R027
    #[test]
    fn url_windows_use_only_attributed_reps_whose_delta_count_matches() {
        let times = |n: usize| (0..n).map(|i| i as f64 * 0.01).collect::<Vec<f64>>();
        let mut ok = rep(Attribution::Ours, 100, 0, 65, 0.5, 0.64);
        ok.delta_times = times(65);
        let mut short = rep(Attribution::Ours, 100, 0, 65, 0.5, 0.64);
        short.delta_times = times(61);
        let mut foreign = rep(Attribution::Contended, 100, 0, 65, 0.5, 0.64);
        foreign.delta_times = times(65);
        let report = UrlReport {
            url: "http://x".into(),
            model: "m".into(),
            plan: Plan {
                prompt_tokens: 100,
                gen_tokens: 65,
                reps: 3,
            },
            reps: vec![ok, short, foreign],
        };
        let w = report.windows().expect("one matching repetition");
        assert_eq!(w.count, 2);
        assert!((w.median - 100.0).abs() < 1e-6);
        assert!(
            report
                .notes()
                .iter()
                .any(|n| n.contains("repetition 2: 61 text deltas for 65 tokens")),
            "{:?}",
            report.notes()
        );
        assert_eq!(report.to_json()["decode_windows"]["count"], 2);
        assert!(report.render_human().contains("2 windows of 32 tokens"));
        // a few tokens without text still count, and the note says the windows are in deltas
        let mut near = rep(Attribution::Ours, 100, 0, 65, 0.5, 0.64);
        near.delta_times = times(62);
        let report = UrlReport {
            reps: vec![near],
            ..report
        };
        assert_eq!(report.windows().map(|w| w.count), Some(1));
        assert!(
            report
                .notes()
                .iter()
                .any(|n| n.contains("62 of 65 tokens wrote one"))
        );
        assert!(
            deltas_cover(95, 100)
                && !deltas_cover(94, 100)
                && !deltas_cover(101, 100)
                && deltas_cover(0, 0)
        );
    }

    // covers S14-R026
    #[test]
    fn the_counted_prompt_length_leaves_out_repetitions_without_a_record() {
        let report = |reps| UrlReport {
            url: "http://x".into(),
            model: "m".into(),
            plan: Plan {
                prompt_tokens: 100,
                gen_tokens: 8,
                reps: 3,
            },
            reps,
        };
        let ours = |n| rep(Attribution::Ours, n, 0, 8, 0.1, 0.1);
        let lost = || rep(Attribution::Contended, 0, 0, 0, 0.0, 0.0);
        let r = report(vec![lost(), ours(98), lost()]);
        assert_eq!(r.median_counted(), Some(98));
        assert!(r.notes()[0].ends_with("a median of 98"), "{:?}", r.notes());
        assert_eq!(
            report(vec![ours(98), ours(90), ours(99)]).median_counted(),
            Some(98)
        );
        let none = report(vec![lost()]);
        assert_eq!(none.median_counted(), None);
        assert!(!none.notes().iter().any(|n| n.contains("median")));
    }

    #[test]
    fn only_finished_records_newer_than_the_baseline_count() {
        // a record still running (a foreign request started after ours) is not an answer
        let after = serde_json::json!({"requests": [
            {"id": 6, "path": "/v1/chat/completions", "state": "running"},
            {"id": 5, "path": "/v1/chat/completions", "state": "completed"}]});
        let finished = finished_since(&after, 4);
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0]["id"], 5);
        assert_eq!(finished_since(&after, 5).len(), 0);
        // two finished records after ours are contention, not one of them
        let after = serde_json::json!({"requests": [
            {"id": 7, "path": "/v1/chat/completions", "state": "completed"},
            {"id": 6, "path": "/v1/chat/completions", "state": "completed"}]});
        assert_eq!(finished_since(&after, 4).len(), 2);
    }

    #[test]
    fn a_record_is_ours_only_when_exactly_one_chat_request_finished() {
        assert_eq!(
            attribution(4, 5, Some("/v1/chat/completions")),
            Attribution::Ours
        );
        assert_eq!(
            attribution(4, 6, Some("/v1/chat/completions")),
            Attribution::Contended
        );
        assert_eq!(
            attribution(4, 5, Some("/v1/messages")),
            Attribution::Contended
        );
        assert_eq!(attribution(4, 4, None), Attribution::NoRecord);
        assert_eq!(attribution(0, 1, None), Attribution::Contended);
        // a server counter at the top of the range must not wrap into "a request finished"
        assert_eq!(
            attribution(u64::MAX, 0, Some("/v1/chat/completions")),
            Attribution::Contended
        );
        assert_eq!(attribution(u64::MAX, u64::MAX, None), Attribution::NoRecord);
    }

    #[test]
    fn the_prompt_text_is_rotated_per_repetition_and_sized_by_words() {
        let a = prompt_text(0, 40);
        let b = prompt_text(1, 40);
        assert_ne!(a.split_whitespace().next(), b.split_whitespace().next());
        assert_eq!(a.split_whitespace().count(), 30);
        assert_eq!(prompt_text(0, 1).split_whitespace().count(), 1);
    }

    #[test]
    fn only_attributed_reps_feed_the_server_rates_and_the_client_ttft_covers_all() {
        let report = UrlReport {
            url: "http://x".into(),
            model: "m".into(),
            plan: Plan {
                prompt_tokens: 40,
                gen_tokens: 5,
                reps: 3,
            },
            reps: vec![
                rep(Attribution::Ours, 40, 0, 5, 0.5, 1.0),
                rep(Attribution::Contended, 9000, 0, 5, 9.0, 9.0),
                rep(Attribution::Ours, 40, 10, 5, 0.25, 1.0),
            ],
        };
        assert_eq!(report.attributed_count(), 2);
        // prefill: (40 - 0) / 0.5 = 80 and (40 - 10) / 0.25 = 120; the contended rep is left out
        let p = report.prefill().unwrap();
        assert!(
            (p.median - 100.0).abs() < 1e-9 && p.min == 80.0 && p.max == 120.0,
            "{p:?}"
        );
        // decode: (5 - 1) / 1.0 = 4 for both attributed reps
        assert_eq!(report.decode().unwrap().median, 4.0);
        assert!((report.client_ttft().unwrap().max - 9.01).abs() < 1e-9);
        let notes = report.notes();
        assert!(
            notes.iter().any(|n| n.contains("shared the server")),
            "{notes:?}"
        );
        assert!(
            notes
                .iter()
                .any(|n| n.starts_with("KV window: not reported"))
        );
        let v = report.to_json();
        assert_eq!(v["mode"], "url");
        assert_eq!(v["attributed_reps"], 2);
        assert!(v["kv_window"].is_null());
        assert_eq!(v["rep_details"][1]["attribution"], "contended");
        assert!(report.render_human().contains("2 attributed"));
    }

    #[test]
    fn a_run_with_no_attributed_rep_reports_n_a_not_zero() {
        let report = UrlReport {
            url: "http://x".into(),
            model: String::new(),
            plan: Plan {
                prompt_tokens: 8,
                gen_tokens: 2,
                reps: 1,
            },
            reps: vec![rep(Attribution::NoRecord, 0, 0, 0, 0.0, 0.0)],
        };
        assert!(report.prefill().is_none());
        assert!(report.to_json()["decode_tok_s"].is_null());
        assert!(report.render_human().contains("decode  n/a"));
    }
}
