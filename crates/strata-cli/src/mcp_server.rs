//! `strata mcp`: an MCP server on stdio that lets an AI assistant inspect and control this Strata (spec S22).
//!
//! One JSON-RPC 2.0 message per line on stdin/stdout (stdout carries only protocol lines; diagnostics go to stderr).
//! The tools are thin, checking layers over the existing CLI surfaces: `launch` (start/stop/status/logs), `doctor`,
//! `models list|catalog|pull`, `connect`, the server's `/health`, `/status`, `/metrics` and the same engine call
//! `strata generate` uses for the speed test. No new dependencies and no new capabilities.
//!
//! ```text
//! claude mcp add strata -- strata mcp
//! ```

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::catalog;
use crate::connect;
use crate::doctor;
use crate::download;
use crate::models;
use crate::runstate::{self, RunState, is_alive};

/// Protocol revisions this server answers (S22-R003).
pub const PROTOCOLS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
/// The revision answered when the client asks for an unknown one (S22-R003).
pub const PROTOCOL: &str = "2025-06-18";
/// Longest accepted request line; a longer one is refused and drained (S22-R001).
pub const MAX_LINE_BYTES: usize = 1 << 20;
/// How long EOF waits for tool calls that are already running (S22-R007); upstream joins with 5 s too.
const EXIT_JOIN: Duration = Duration::from_secs(5);
/// How much of a log is read before taking its tail (S22-R014).
const LOG_TAIL_BYTES: usize = 64 * 1024;
/// How long a benchmark waits for its worker (S22-R015).
const BENCH_TIMEOUT: Duration = Duration::from_secs(300);

/// The `strata_start` schema's `wait_seconds` maximum (some AI apps end a tool call after 60 s).
const MAX_WAIT_SECONDS: u64 = 600;

/// The `strata_benchmark` schema's `max_tokens` maximum (the CPU engine runs around 1 token/s on the big packs).
const MAX_BENCH_TOKENS: u64 = 64;
/// Fixed benchmark prompt: short, so the prompt timing stays small against the decode timing.
const BENCH_PROMPT: &str = "Write one short sentence about a lighthouse at night.";
/// The instructions sent in the `initialize` answer.
const INSTRUCTIONS: &str = "This is the local Strata server's own MCP server. Call strata_status first: it says whether a model server is running, which model files exist and what this PC can run. strata_models shows the model files on disk and the catalog; strata_pull downloads one catalog entry (it returns a plan first: ask the user, then call it again with confirm=true). strata_start starts a server in the background and returns when it answers or after wait_seconds; strata_stop unloads the model and stops the server. strata_logs shows the server log when something fails, strata_benchmark measures tokens/s on a model file, and strata_connect_info tells other apps how to reach the server.";

/// Where the MCP server looks (S22-R021): the `strata mcp` flags; no tool can change them.
#[derive(Debug, Clone)]
pub struct Options {
    /// Run-state directory (`launch`'s state files and the logs).
    pub state_dir: PathBuf,
    /// Search only this model directory (default: the CLI's data dir).
    pub models_dir: Option<PathBuf>,
    /// Catalog file (default: the CLI's default catalog path).
    pub catalog: Option<PathBuf>,
}

/// A download this server started (`strata models pull`), tracked while it runs (S22-R011).
struct PullJob {
    child: Child,
    log: PathBuf,
    started_at: u64,
}

/// A `strata launch` child this server started and has not seen answer `/health` yet (S22-R012).
struct StartJob {
    port: u16,
    model: String,
    pid: u32,
    log: PathBuf,
    started_at: u64,
    child: Child,
}

/// The MCP server state.
pub struct Mcp {
    opts: Options,
    protocol: Mutex<String>,
    bench_busy: Arc<AtomicBool>,
    starts: Mutex<Vec<StartJob>>,
    /// Starts that exited without answering (oldest first, at most [`FAILED_STARTS_KEPT`]), so `strata_status` can
    /// report why the server never came up instead of silently dropping the job.
    failed_starts: Mutex<Vec<Value>>,
    pulls: Mutex<HashMap<String, PullJob>>,
}

/// How many failed starts `strata_status` remembers.
const FAILED_STARTS_KEPT: usize = 8;

/// One output stream shared by the reader thread and the tool threads.
pub struct Sink<W: Write + Send> {
    out: Mutex<W>,
}

impl<W: Write + Send> Sink<W> {
    /// Wraps a writer (stdout in production).
    pub fn new(out: W) -> Self {
        Self {
            out: Mutex::new(out),
        }
    }

    /// Writes one JSON-RPC message as one line and flushes.
    ///
    /// # Errors
    /// I/O errors (a closed stdout).
    pub fn send(&self, msg: &Value) -> std::io::Result<()> {
        let line = serde_json::to_string(msg).unwrap_or_else(|_| "{}".to_owned());
        let mut out = self.out.lock().unwrap_or_else(|e| e.into_inner());
        out.write_all(line.as_bytes())?;
        out.write_all(b"\n")?;
        out.flush()
    }
}

/// One input line.
enum Line {
    /// The line, without its newline.
    Text(Vec<u8>),
    /// The line was longer than the bound and was drained.
    TooLong,
    /// Input ended.
    Eof,
}

fn read_line_bounded<R: BufRead>(input: &mut R, max: usize) -> std::io::Result<Line> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let chunk = input.fill_buf()?;
        if chunk.is_empty() {
            return Ok(if buf.is_empty() {
                Line::Eof
            } else {
                Line::Text(buf)
            });
        }
        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
            let long = buf.len() + pos > max;
            if !long {
                buf.extend_from_slice(&chunk[..pos]);
            }
            input.consume(pos + 1);
            return Ok(if long { Line::TooLong } else { Line::Text(buf) });
        }
        let all = chunk.len();
        if buf.len() + all > max {
            input.consume(all);
            loop {
                let rest = input.fill_buf()?;
                if let Some(pos) = rest.iter().position(|&b| b == b'\n') {
                    input.consume(pos + 1);
                    break;
                }
                if rest.is_empty() {
                    break;
                }
                let n = rest.len();
                input.consume(n);
            }
            return Ok(Line::TooLong);
        }
        buf.extend_from_slice(chunk);
        input.consume(all);
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A JSON-RPC success response.
fn result_response(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

/// A JSON-RPC error response.
fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// The `tools/call` result wrapper: text always, `structuredContent` on protocol >= 2025-06-18 (S22-R006).
fn content(res: &Value, is_error: bool, modern: bool) -> Value {
    let text = serde_json::to_string_pretty(res).unwrap_or_else(|_| "{}".to_owned());
    let mut out = json!({"content": [{"type": "text", "text": text}], "isError": is_error});
    if modern {
        out["structuredContent"] = res.clone();
    }
    out
}

/// One `GET`/`POST` to `127.0.0.1:port`; `(status, parsed body)` with status 0 when nothing answered (S22-R002).
fn http(
    port: u16,
    path: &str,
    body: Option<&Value>,
    key: Option<&str>,
    timeout: Duration,
) -> (u16, Option<Value>) {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .build()
        .into();
    let url = format!("http://127.0.0.1:{port}{path}");
    let sent = if let Some(b) = body {
        let mut req = agent.post(&url).header("accept", "application/json");
        if let Some(k) = key {
            req = req.header("authorization", format!("Bearer {k}"));
        }
        req.header("content-type", "application/json")
            .send(b.to_string())
    } else {
        let mut req = agent.get(&url).header("accept", "application/json");
        if let Some(k) = key {
            req = req.header("authorization", format!("Bearer {k}"));
        }
        req.call()
    };
    let Ok(mut resp) = sent else {
        return (0, None);
    };
    let status = resp.status().as_u16();
    let text = crate::http::read_body(resp.body_mut(), "the server's answer").unwrap_or_default();
    (status, serde_json::from_str(&text).ok())
}

/// What a probe of a port found: a Strata server's facts, "something else" or nothing.
fn probe(port: u16, key: Option<&str>) -> Option<Value> {
    let (st, health) = http(port, "/health", None, None, Duration::from_secs(3));
    if st == 0 {
        return None;
    }
    let Some(health) = health.filter(|h| h["service"] == "strata" && st == 200) else {
        return Some(
            json!({"port": port, "other": true, "note": "something else answers on this port (not a Strata server)"}),
        );
    };
    let mut info = json!({
        "port": port,
        "url": format!("http://127.0.0.1:{port}"),
        "model": health["model"],
        "context": health["max_context"],
        "images": health["images"],
        "loaded": health["loaded"],
        "api_key_required": health["api_key"],
    });
    let (st, status) = http(port, "/status", None, key, Duration::from_secs(3));
    if st == 200 {
        info["busy"] = status.as_ref().map_or(Value::Null, |s| s["busy"].clone());
        info["queued"] = status.as_ref().map_or(Value::Null, |s| s["queued"].clone());
        info["state"] = status.as_ref().map_or(Value::Null, |s| s["state"].clone());
    } else if st == 401 {
        info["status_note"] = json!("the server wants an API key this tool does not have");
    }
    let (st, metrics) = http(port, "/metrics", None, key, Duration::from_secs(3));
    if st == 200
        && let Some(m) = &metrics
    {
        info["requests"] = m["totals"]["requests"].clone();
        info["output_tokens"] = m["totals"]["output_tokens"].clone();
        info["tokens_per_s"] = m["live"]["tok_s"].clone();
    }
    Some(info)
}

/// What one poll of a start's child says (S22-R012).
#[derive(Debug, PartialEq, Eq)]
enum JobState {
    /// Still running.
    Live,
    /// Ended with status 0.
    Done,
    /// Ended otherwise: its exit code, or `signal`.
    Failed(String),
}

fn job_state(exited: Option<std::process::ExitStatus>) -> JobState {
    match exited {
        None => JobState::Live,
        Some(st) if st.success() => JobState::Done,
        Some(st) => JobState::Failed(st.code().map_or("signal".to_owned(), |c| c.to_string())),
    }
}

/// Whether `strata_stop` may touch the server on `port`, from what [`probe`] said (S22-R013). A key mismatch hides whether a
/// request runs, so it counts as one unless `force` is set.
fn stop_allowed(port: u16, info: Option<&Value>, force: bool) -> Result<(), String> {
    let Some(info) = info.filter(|i| i["other"] != true && !force) else {
        return Ok(());
    };
    if info["status_note"].is_string() {
        return Err(format!(
            "the Strata server on port {port} does not accept the API key in its run state, so a running request cannot be ruled out; call strata_stop with force=true to stop it anyway"
        ));
    }
    if info["busy"].as_bool() == Some(true) {
        return Err(busy_error(port));
    }
    Ok(())
}

fn busy_error(port: u16) -> String {
    format!(
        "a request is running on port {port} right now; wait for it, or call strata_stop with force=true to stop anyway"
    )
}

/// What the answer to `POST /unload` means for `strata_stop`: whether the model was unloaded, or why the server must stay up
/// (S22-R013). 409 is a request that began after the probe.
fn unload_outcome(
    port: u16,
    status: u16,
    body: Option<&Value>,
    force: bool,
) -> Result<bool, String> {
    match status {
        401 if !force => Err(format!(
            "the Strata server on port {port} refused the API key while unloading; call strata_stop with force=true to stop it anyway"
        )),
        409 if !force => Err(busy_error(port)),
        _ => Ok(status == 200 && body.is_some_and(|b| b["status"] == "unloaded")),
    }
}

/// The settings of the apps `strata connect` knows, as `strata_connect_info` shows them (S22-R016): the same content, with a
/// placeholder in `t.key` where the key goes.
fn app_examples(t: &connect::Target) -> Value {
    let example = |app| {
        let r = connect::render(app, t, true);
        let env: std::collections::BTreeMap<_, _> = r.env.into_iter().collect();
        (
            r.files.into_iter().next(),
            json!({"env": env, "notes": r.notes}),
        )
    };
    let (_, claude) = example(connect::App::ClaudeCode);
    let (file, mut codex) = example(connect::App::Codex);
    if let Some(f) = file {
        codex["file"] = json!(format!("~/{}", f.path.display()));
        codex["toml"] = json!(f.content);
    }
    let (file, mut opencode) = example(connect::App::OpenCode);
    if let Some(f) = file {
        opencode["file"] = json!(format!("~/{}", f.path.display()));
        opencode["json"] = serde_json::from_str(&f.content).unwrap_or(Value::Null);
    }
    json!({"claude_code": claude, "codex_cli": codex, "opencode": opencode})
}

/// The tail of a log text: `\r`-rewritten progress lines collapse to their last version, then the last `n` lines
/// (upstream's `read_tail`, S22-R014).
#[must_use]
pub fn tail_lines(text: &str, n: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in text.split('\n') {
        if let Some(part) = raw.split('\r').rfind(|p| !p.trim().is_empty()) {
            out.push(part.trim_end().to_owned());
        }
    }
    let start = out.len().saturating_sub(n);
    out.split_off(start)
}

/// Reads at most `max_bytes` from the end of `path` and returns its last `lines` lines (S22-R014).
///
/// # Errors
/// I/O errors other than a missing file (the caller handles that).
pub fn read_tail(path: &Path, lines: usize, max_bytes: usize) -> std::io::Result<Vec<String>> {
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(max_bytes as u64)))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    Ok(tail_lines(&String::from_utf8_lossy(&buf), lines))
}

/// Parses `strata models pull`'s progress line (`  42%  123 / 456 MiB`, possibly rewritten with `\r`);
/// the last one in the text wins (S22-R011).
#[must_use]
pub fn pull_progress(text: &str) -> Option<(u64, u64, u64)> {
    let mut found = None;
    for chunk in text.split(['\r', '\n']) {
        let s = chunk.trim();
        let Some(pct_end) = s.find('%') else { continue };
        let Ok(percent) = s[..pct_end].trim().parse::<u64>() else {
            continue;
        };
        let rest = s[pct_end + 1..].trim();
        let Some((done, tail)) = rest.split_once(" / ") else {
            continue;
        };
        let Some(total) = tail.strip_suffix("MiB") else {
            continue;
        };
        let (Ok(done), Ok(total)) = (done.trim().parse::<u64>(), total.trim().parse::<u64>())
        else {
            continue;
        };
        found = Some((percent.min(100), done, total));
    }
    found
}

/// [`pull_progress`] with the MiB counters converted to bytes (S22-R011).
#[must_use]
pub fn pull_progress_bytes(text: &str) -> Option<(u64, u64, u64)> {
    pull_progress(text).map(|(percent, done, total)| {
        (
            percent,
            done.saturating_mul(1 << 20),
            total.saturating_mul(1 << 20),
        )
    })
}

/// The free bytes of the first existing ancestor of `dir` (a download may target a directory that is made later).
fn free_bytes(dir: &Path) -> Option<u64> {
    let mut p = dir;
    loop {
        if p.exists() {
            return download::free_space(p).ok();
        }
        p = p.parent()?;
    }
}

/// `"got \"x\""` style rendering of a JSON value for error sentences.
fn display(v: &Value) -> String {
    v.to_string()
}

/// The tool's input schemas, enforced before anything runs (S22-R005, upstream's `check_schema`).
///
/// # Errors
/// A one-sentence reason: unknown or missing argument, wrong type or range.
pub fn check_args(schema: &Value, args: Option<&Value>) -> Result<Value, String> {
    let mut out = match args {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => return Err("arguments must be a JSON object".to_owned()),
    };
    let props = schema
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for k in out.keys() {
        if !props.contains_key(k) {
            let takes = if props.is_empty() {
                "no arguments".to_owned()
            } else {
                props.keys().cloned().collect::<Vec<_>>().join(", ")
            };
            return Err(format!("unknown argument {k:?}; this tool takes: {takes}"));
        }
    }
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for r in required.iter().filter_map(Value::as_str) {
            if !out.contains_key(r) {
                return Err(format!("missing argument {r:?}"));
            }
        }
    }
    for (k, prop) in &props {
        let Some(v) = out.get(k) else { continue };
        let ty = prop.get("type").and_then(Value::as_str).unwrap_or("");
        let mut value = v.clone();
        match ty {
            "integer" => {
                let n = match v {
                    Value::Number(num) if num.as_i64().is_some() => num.as_i64().unwrap_or(0),
                    Value::Number(num) if num.as_u64().is_some() => {
                        i64::try_from(num.as_u64().unwrap_or(0)).unwrap_or(i64::MAX)
                    }
                    Value::Number(num) if num.as_f64().is_some_and(|f| f.fract() == 0.0) => {
                        num.as_f64().unwrap_or(0.0) as i64
                    }
                    Value::String(s)
                        if !s.is_empty()
                            && s.len() <= 7
                            && s.bytes().all(|b| b.is_ascii_digit()) =>
                    {
                        s.parse::<i64>().unwrap_or(0)
                    }
                    _ => return Err(format!("{k} must be a whole number")),
                };
                if let Some(min) = prop.get("minimum").and_then(Value::as_i64)
                    && n < min
                {
                    let max = prop
                        .get("maximum")
                        .and_then(Value::as_i64)
                        .unwrap_or(i64::MAX);
                    return Err(format!("{k} must be between {min} and {max} (got {n})"));
                }
                if let Some(max) = prop.get("maximum").and_then(Value::as_i64)
                    && n > max
                {
                    let min = prop
                        .get("minimum")
                        .and_then(Value::as_i64)
                        .unwrap_or(i64::MIN);
                    return Err(format!("{k} must be between {min} and {max} (got {n})"));
                }
                value = Value::from(n);
            }
            "boolean" => {
                value = match v {
                    Value::Bool(_) => v.clone(),
                    Value::String(s) if s == "true" => Value::Bool(true),
                    Value::String(s) if s == "false" => Value::Bool(false),
                    _ => return Err(format!("{k} must be true or false")),
                };
            }
            "string" => {
                let Value::String(s) = v else {
                    return Err(format!("{k} must be a string"));
                };
                let max = prop.get("maxLength").and_then(Value::as_u64).unwrap_or(300) as usize;
                if s.chars().count() > max || s.contains(['\0', '\n', '\r']) {
                    return Err(format!("{k} is too long or contains control characters"));
                }
            }
            _ => {}
        }
        if let Some(allowed) = prop.get("enum").and_then(Value::as_array)
            && !allowed.contains(&value)
        {
            let list = allowed.iter().map(display).collect::<Vec<_>>().join(", ");
            return Err(format!(
                "{k} must be one of: {list} (got {})",
                display(&value)
            ));
        }
        out.insert(k.clone(), value);
    }
    Ok(Value::Object(out))
}

/// The eight tool definitions (S22-R008).
#[must_use]
pub fn tool_defs() -> Vec<Value> {
    let port = |about: &str| json!({"type": "integer", "minimum": 1024, "maximum": 65535, "description": about});
    let model = json!({
        "type": "string", "maxLength": 1024,
        "description": "a model file path or name that strata_models lists (only files under the model directories); default: the running server's model, else the most recently changed file"
    });
    let ro = json!({"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false});
    vec![
        json!({
            "name": "strata_status", "title": "Strata status",
            "description": "Is Strata (the local model server) running and what is installed? Reports the running servers (model, port, context, busy or idle, requests, tokens), a server that is still loading, any other program on those ports, the model files on disk, and with hardware=true this PC's CPU/RAM/graphics and which model files fit. Read-only; call it first.",
            "inputSchema": {"type": "object", "additionalProperties": false, "properties": {
                "port": port("the server's port (default: every port in the run state, plus 8080)"),
                "hardware": {"type": "boolean", "description": "include this PC and the fit of the model files (default true; takes a moment)"}}},
            "annotations": ro
        }),
        json!({
            "name": "strata_models", "title": "Strata models",
            "description": "The model files this PC has (architecture, quant mix, size, fit in RAM, complete?) and the catalog entries available for download (size, license, whether the file is already here). Read-only. There are no setup size tables here: context is chosen when a server starts, and the model file is the real limit.",
            "inputSchema": {"type": "object", "additionalProperties": false, "properties": {}},
            "annotations": ro
        }),
        json!({
            "name": "strata_pull", "title": "Download a model",
            "description": "Download one catalog model file with resumable, verified bytes. Without confirm=true it only returns the plan (size, license, free disk): show it to the user and call again with confirm=true once they agree. The download runs in the background; call it again with the same name for progress, or with cancel=true to stop it (a later call resumes it). Only catalog entry names are accepted, never URLs or paths.",
            "inputSchema": {"type": "object", "additionalProperties": false, "required": ["name"], "properties": {
                "name": {"type": "string", "maxLength": 49, "pattern": "[A-Za-z0-9][A-Za-z0-9_.-]{0,48}",
                          "description": "a catalog entry's name (never a URL or path); strata_models lists them"},
                "confirm": {"type": "boolean", "description": "true = really start the download (after the user agreed to the size)"},
                "cancel": {"type": "boolean", "description": "true = stop the download this server started"}}},
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": true}
        }),
        json!({
            "name": "strata_start", "title": "Start Strata",
            "description": "Start a model server in the background (the same command as `strata launch`) and wait until it answers. Loading a large model takes minutes; if it is not ready within wait_seconds this returns 'loading' and keeps loading - check again with strata_status. The server keeps running until strata_stop.",
            "inputSchema": {"type": "object", "additionalProperties": false, "properties": {
                "model": model,
                "port": port("the port the server will listen on (default 8080)"),
                "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 600,
                                 "description": "how long to wait for it to answer (default 50: some AI apps end a tool call after 60 s)"}}},
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false}
        }),
        json!({
            "name": "strata_stop", "title": "Stop Strata",
            "description": "Unload the model through the server's own API, then stop the server this tool (strata launch) started. A server started elsewhere is only unloaded, never signalled. Refuses while a request is running unless force=true.",
            "inputSchema": {"type": "object", "additionalProperties": false, "properties": {
                "port": port("the server's port (default: every server in the run state)"),
                "force": {"type": "boolean", "description": "stop even while a request is running"}}},
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false}
        }),
        json!({
            "name": "strata_logs", "title": "Strata logs",
            "description": "The last lines of the server log (the launch log: loading, requests, errors; the engine writes there too). source=engine reads the same file; source=setup answers that this build has no installer. Read-only.",
            "inputSchema": {"type": "object", "additionalProperties": false, "properties": {
                "source": {"type": "string", "enum": ["server", "engine", "setup"],
                           "description": "which log (default server)"},
                "port": port("the server's port (default: the only server)"),
                "lines": {"type": "integer", "minimum": 1, "maximum": 500, "description": "how many lines (default 80)"}}},
            "annotations": ro
        }),
        json!({
            "name": "strata_benchmark", "title": "Strata speed test",
            "description": "A short greedy generation on a model file (the same engine call as `strata generate`): reports output tokens/s and prompt tokens/s. Read-only, but it loads the model into this process; if a server is running the model then lives in memory twice. At most 64 tokens (default 16).",
            "inputSchema": {"type": "object", "additionalProperties": false, "properties": {
                "model": model,
                "max_tokens": {"type": "integer", "minimum": 1, "maximum": 64,
                               "description": "how many tokens to generate (default 16; the CPU engine runs around 1 token/s on the big packs)"}}},
            "annotations": ro
        }),
        json!({
            "name": "strata_connect_info", "title": "Connect to Strata",
            "description": "How to point other apps at the local server: the OpenAI and Anthropic base URLs, the model name, whether an API key is needed, and ready-to-paste settings for Claude Code, Codex CLI, the OpenAI SDK, curl, OpenCode and other OpenAI-compatible apps. The key itself is never printed. Read-only.",
            "inputSchema": {"type": "object", "additionalProperties": false, "properties": {
                "port": port("the server's port (default: the running server, else 8080)")}},
            "annotations": ro
        }),
    ]
}

/// Why a `tools/call` could not run: an unknown name (a JSON-RPC error, S22-R006) or a tool failure (an `isError`
/// result).
enum CallError {
    Unknown(String),
    Tool(String),
}

impl Mcp {
    /// A server with no tracked jobs.
    #[must_use]
    pub fn new(opts: Options) -> Self {
        Self {
            opts,
            protocol: Mutex::new(PROTOCOL.to_owned()),
            bench_busy: Arc::new(AtomicBool::new(false)),
            starts: Mutex::new(Vec::new()),
            failed_starts: Mutex::new(Vec::new()),
            pulls: Mutex::new(HashMap::new()),
        }
    }

    fn lock_protocol(&self) -> MutexGuard<'_, String> {
        self.protocol.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock_starts(&self) -> MutexGuard<'_, Vec<StartJob>> {
        self.starts.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock_pulls(&self) -> MutexGuard<'_, HashMap<String, PullJob>> {
        self.pulls.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Removes and returns the tracked start job with this pid.
    fn take_start(&self, pid: u32) -> Option<StartJob> {
        let mut jobs = self.lock_starts();
        let i = jobs.iter().position(|j| j.pid == pid)?;
        Some(jobs.swap_remove(i))
    }

    fn search_dirs(&self) -> Vec<PathBuf> {
        models::search_dirs(self.opts.models_dir.as_deref(), &[], &|k| {
            std::env::var(k).ok()
        })
    }

    fn installed(&self) -> Vec<Value> {
        models::list(&self.search_dirs())
    }

    /// The catalog entries and the file they came from; a missing default catalog is an empty list.
    fn catalog_entries(&self) -> Result<(Vec<catalog::Entry>, Option<PathBuf>), String> {
        let explicit = self.opts.catalog.is_some();
        let path = self
            .opts
            .catalog
            .clone()
            .or_else(|| catalog::default_path(&|k| std::env::var(k).ok()));
        match path {
            None => Ok((Vec::new(), None)),
            Some(p) => catalog::load(&p, explicit)
                .map(|e| (e, Some(p)))
                .map_err(|e| e.to_string()),
        }
    }

    /// The directory `strata_pull` downloads into (S22-R011).
    fn pull_dir(&self) -> Result<PathBuf, String> {
        if let Some(d) = &self.opts.models_dir {
            return Ok(d.clone());
        }
        self.search_dirs().into_iter().next().ok_or_else(|| {
            "no directory to download into: pass --models-dir to `strata mcp`".to_owned()
        })
    }

    /// The model file to use: `want` matched against `strata models list`, else the running server's, else the most
    /// recently changed file (S22-R012).
    fn pick_model(&self, want: Option<&str>) -> Result<(PathBuf, Value), String> {
        let models = self.installed();
        if models.is_empty() {
            let dirs = self
                .search_dirs()
                .iter()
                .map(|d| d.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "no model files were found under {dirs}: put a .gguf there, or download one with strata_pull"
            ));
        }
        let names = || {
            models
                .iter()
                .filter_map(|m| m["path"].as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let chosen = if let Some(w) = want {
            let by = models
                .iter()
                .find(|m| m["path"].as_str() == Some(w) || m["name"].as_str() == Some(w));
            match by {
                Some(m) => m.clone(),
                None => {
                    return Err(format!(
                        "no model {w:?} was found; only model files under the model directories are accepted. Found: {}",
                        names()
                    ));
                }
            }
        } else {
            let states = runstate::read_all(&self.opts.state_dir, &is_alive);
            let running = states.iter().max_by_key(|s| s.started_at).and_then(|s| {
                models
                    .iter()
                    .find(|m| m["path"].as_str() == Some(s.model.as_str()))
            });
            match running {
                Some(m) => m.clone(),
                None => {
                    let mut best: Option<(&Value, u64)> = None;
                    for m in &models {
                        if let Some(p) = m["path"].as_str() {
                            let t = std::fs::metadata(p)
                                .and_then(|md| md.modified())
                                .ok()
                                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                                .map_or(0, |d| d.as_secs());
                            if best.is_none_or(|(_, bt)| t > bt) {
                                best = Some((m, t));
                            }
                        }
                    }
                    match best {
                        Some((m, _)) => m.clone(),
                        None => models.first().cloned().unwrap_or(Value::Null),
                    }
                }
            }
        };
        let path = chosen["path"]
            .as_str()
            .ok_or_else(|| "a model entry has no path".to_owned())?;
        Ok((PathBuf::from(path), chosen))
    }

    /// Jobs this server started that have not answered yet; finished children are reaped (S22-R012). A child that
    /// exits without the server answering is recorded (exit code and last log line), so a start that fails after
    /// `strata_start`'s `wait_seconds` is still explained by `strata_status`.
    fn starting_jobs(&self) -> Vec<Value> {
        let mut jobs = self.lock_starts();
        let mut live = Vec::new();
        let mut failed = Vec::new();
        // one poll decides each job: a child that ends between two polls used to be listed as live and then dropped, its
        // failure never recorded
        for mut j in std::mem::take(&mut *jobs) {
            match job_state(j.child.try_wait().ok().flatten()) {
                JobState::Done => {}
                JobState::Failed(code) => {
                    let last = read_tail(&j.log, 1, LOG_TAIL_BYTES)
                        .ok()
                        .and_then(|t| t.into_iter().rev().find(|l| !l.trim().is_empty()))
                        .unwrap_or_default();
                    failed.push(json!({
                        "port": j.port, "model": j.model, "pid": j.pid, "log": j.log,
                        "started": j.started_at, "ended": now(), "exit": code,
                        "summary": format!(
                            "the launch on port {} stopped before the server answered (exit code {code}): {last}",
                            j.port
                        ),
                        "last": last,
                    }));
                }
                JobState::Live => {
                    live.push(
                        json!({"port": j.port, "model": j.model, "pid": j.pid, "log": j.log,
                                      "started": j.started_at}),
                    );
                    jobs.push(j);
                }
            }
        }
        drop(jobs);
        if !failed.is_empty() {
            let mut kept = self.failed_starts.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(failed);
            let excess = kept.len().saturating_sub(FAILED_STARTS_KEPT);
            if excess > 0 {
                kept.drain(..excess);
            }
        }
        live
    }

    /// The remembered failed starts, newest last.
    fn failed_starts(&self) -> Vec<Value> {
        self.failed_starts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Runs one tool by name (S22-R008..S22-R016), validating its arguments first (S22-R005). A panic in a tool is
    /// caught and becomes an internal-error sentence (S22-R006); it must never end the process or lose the answer.
    fn call_tool(&self, name: &str, arguments: Option<&Value>) -> Result<Value, CallError> {
        let defs = tool_defs();
        let Some(def) = defs.iter().find(|d| d["name"] == name) else {
            return Err(CallError::Unknown(name.to_owned()));
        };
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let args = check_args(&def["inputSchema"], arguments)?;
            match name {
                "strata_status" => self.tool_status(&args),
                "strata_models" => self.tool_models(),
                "strata_pull" => self.tool_pull(&args),
                "strata_start" => self.tool_start(&args),
                "strata_stop" => self.tool_stop(&args),
                "strata_logs" => self.tool_logs(&args),
                "strata_benchmark" => self.tool_benchmark(&args),
                "strata_connect_info" => self.tool_connect_info(&args),
                other => Err(format!("internal error: no implementation for {other}")),
            }
        }));
        match run {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(m)) => Err(CallError::Tool(m)),
            Err(_) => Err(CallError::Tool(format!(
                "internal error in {name}: the tool failed unexpectedly"
            ))),
        }
    }

    /// `strata_status` (S22-R009).
    fn tool_status(&self, args: &Value) -> Result<Value, String> {
        let port_arg = port_of(args)?;
        let hardware = args["hardware"].as_bool().unwrap_or(true);
        let states = runstate::read_all(&self.opts.state_dir, &is_alive);
        let mut probes: Vec<(u16, Option<String>)> = Vec::new();
        match port_arg {
            Some(p) => probes.push((
                p,
                states
                    .iter()
                    .find(|s| s.port == p)
                    .and_then(|s| s.api_key.clone()),
            )),
            None => {
                for s in &states {
                    probes.push((s.port, s.api_key.clone()));
                }
                if !probes.iter().any(|(p, _)| *p == 8080) {
                    probes.push((8080, None));
                }
            }
        }
        let mut running = Vec::new();
        let mut other_ports = Vec::new();
        for (p, key) in probes {
            match probe(p, key.as_deref()) {
                Some(v) if v["other"] == true => other_ports.push(v),
                Some(mut v) => {
                    if let Some(s) = states.iter().find(|s| s.port == p) {
                        v["model_path"] = json!(s.model);
                        if v["context"].is_null() {
                            v["context"] = json!(s.context);
                        }
                        v["started_by"] = json!("run state");
                        v["uptime_s"] = json!(now().saturating_sub(s.started_at));
                    } else {
                        v["started_by"] =
                            json!("not in the run state (started by its own command or window)");
                    }
                    running.push(v);
                }
                None => {}
            }
        }
        let models = self.installed();
        let starting = self.starting_jobs();
        let failed = self.failed_starts();
        let downloads = self.pull_reports();
        let model_count = models.len();
        let mut summary = if let Some(r) = running.first() {
            let busy = match r["busy"].as_bool() {
                Some(true) => ", busy",
                Some(false) => ", idle",
                None => "",
            };
            format!(
                "Strata is running on port {}: {}{busy}",
                r["port"],
                r["model"].as_str().unwrap_or("?")
            )
        } else if let Some(s) = starting.first() {
            format!(
                "Strata is loading {} (port {})",
                s["model"].as_str().unwrap_or("?"),
                s["port"]
            )
        } else if let Some(f) = failed.last() {
            format!(
                "Strata is not running; the last start on port {} failed (exit {}): {}",
                f["port"],
                f["exit"].as_str().unwrap_or("?"),
                f["last"].as_str().unwrap_or("no log line")
            )
        } else {
            "Strata is not running".to_owned()
        };
        if let Some(d) = downloads
            .iter()
            .find(|d| d["result"] == "running")
            .and_then(|d| d["download"]["name"].as_str())
        {
            summary.push_str(&format!("; a download is running ({d})"));
        }
        summary.push_str(&if model_count == 0 {
            "; no model files were found".to_owned()
        } else {
            format!("; {model_count} model files found on disk")
        });
        let mut out = json!({
            "summary": summary,
            "running": running,
            "starting": starting,
            "failed_starts": failed,
            "downloads": downloads,
            "installed": models,
        });
        if !other_ports.is_empty() {
            out["other_ports"] = json!(other_ports);
        }
        if hardware {
            let sizes = model_sizes(&self.installed());
            let report = doctor::inspect(&sizes, None);
            out["hardware"] = doctor::to_json(&report);
        }
        out["notes"] = json!([
            "ports come from the run state of `strata launch` (validated against the live process) plus 8080; a server started in another way is shown when it answers /health",
        ]);
        Ok(out)
    }

    /// `strata_models` (S22-R010).
    fn tool_models(&self) -> Result<Value, String> {
        let models = self.installed();
        let sizes = model_sizes(&models);
        let report = doctor::inspect(&sizes, None);
        let doctor_json = doctor::to_json(&report);
        let fit_note: HashMap<String, String> = doctor_json["models"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| {
                Some((
                    m["path"].as_str()?.to_owned(),
                    format!(
                        "{}: {}",
                        m["fit"].as_str().unwrap_or("?"),
                        m["note"].as_str().unwrap_or("")
                    ),
                ))
            })
            .collect();
        let mut installed = Vec::new();
        for m in &models {
            let mut m = m.clone();
            if let Some(p) = m["path"].as_str() {
                m["fit_note"] = json!(fit_note.get(p));
            }
            installed.push(m);
        }
        let (entries, catalog_path) = self.catalog_entries()?;
        let dir = self.pull_dir().ok();
        let disk_free = dir.as_deref().and_then(free_bytes);
        let installed_files: Vec<String> = models
            .iter()
            .filter_map(|m| m["path"].as_str().map(str::to_owned))
            .collect();
        let mut catalog_out = Vec::new();
        for e in &entries {
            let file = entry_file(e);
            let here = file.as_ref().is_some_and(|f| {
                installed_files
                    .iter()
                    .any(|p| Path::new(p).file_name().is_some_and(|n| n == f.as_str()))
            });
            // the catalog is untrusted: a `file` with a directory component or a traversal must not reach `join`
            // (the pull path refuses it too). An unsafe name simply reports no partial file.
            let partial = dir.as_ref().and_then(|d| {
                file.as_ref()
                    .filter(|f| crate::download::check_name(f).is_ok())
                    .and_then(|f| std::fs::metadata(d.join(format!("{f}.partial"))).ok())
                    .map(|m| m.len())
            });
            catalog_out.push(json!({
                "name": e.name,
                "file": file,
                "url": e.url,
                "size_bytes": e.size_bytes,
                "license": e.license,
                "license_url": e.license_url,
                "arch": e.arch,
                "installed": here,
                "partial_bytes": partial,
            }));
        }
        let count = installed.len();
        let summary = format!(
            "{count} model file{} on disk; {} catalog entr{}",
            if count == 1 { "" } else { "s" },
            catalog_out.len(),
            if catalog_out.len() == 1 { "y" } else { "ies" }
        );
        Ok(json!({
            "summary": summary,
            "installed": installed,
            "catalog": catalog_out,
            "catalog_path": catalog_path,
            "models_dir": self.search_dirs(),
            "disk_free_bytes": disk_free,
            "this_pc": {
                "memory": doctor_json["memory"],
                "cpu": doctor_json["cpu"],
                "gpus": doctor_json["gpus"],
            },
            "notes": [
                "there are no setup size tables in this build: the catalog shows what is configured for download and the files on disk show what is installed",
                "context length is chosen when a server starts (`strata launch --context`); the model file's trained context is the real limit",
            ],
        }))
    }

    /// `strata_pull` (S22-R011).
    fn tool_pull(&self, args: &Value) -> Result<Value, String> {
        let Some(name) = args["name"].as_str() else {
            return Err("name is required".to_owned());
        };
        if args["cancel"].as_bool().unwrap_or(false) {
            return self.cancel_pull(name);
        }
        let confirm = args["confirm"].as_bool().unwrap_or(false);
        let (entries, catalog_path) = self.catalog_entries()?;
        let entry = catalog::find(&entries, name).ok_or_else(|| {
            let known = entries
                .iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "no catalog entry {name:?}; known entries: {}",
                if known.is_empty() {
                    "none (the catalog is empty)".to_owned()
                } else {
                    known
                }
            )
        })?;
        let file = entry_file(entry)
            .ok_or_else(|| format!("catalog entry {name:?} names no file", name = entry.name))?;
        // the catalog may be an untrusted file: a `file` with a directory component must not reach `join` below
        crate::download::check_name(&file).map_err(|e| e.to_string())?;
        let dir = self.pull_dir()?;
        let target = dir.join(&file);
        // A tracked job from this process: report it instead of starting a second one (S22-R011).
        if let Some(report) = self.pull_report(&entry.name) {
            return Ok(report);
        }
        if target.exists() {
            return Err(format!(
                "{} is already downloaded ({})",
                entry.name,
                target.display()
            ));
        }
        let partial = dir.join(format!("{file}.partial"));
        let partial_bytes = std::fs::metadata(&partial).ok().map(|m| m.len());
        let free = free_bytes(&dir);
        // a resume continues from the bytes already there, so only the missing part needs room (the CLI's own
        // `download::preflight` subtracts them the same way)
        let need = remaining_with_slack(entry.size_bytes, partial_bytes.unwrap_or(0));
        let short = match (need, free) {
            (Some(need), Some(free)) if free < need => Some(format!(
                "not enough free disk space for {}: about {} GiB needed at {}, {:.1} GiB free; free some space or point --models-dir at a bigger drive",
                entry.name,
                need as f64 / (1u64 << 30) as f64,
                dir.display(),
                free as f64 / (1u64 << 30) as f64
            )),
            _ => None,
        };
        let plan = json!({
            "name": entry.name,
            "file": file,
            "url": entry.url,
            "size_bytes": entry.size_bytes,
            "license": entry.license,
            "license_url": entry.license_url,
            "target_dir": dir,
            "target": target,
            "partial_bytes": partial_bytes,
            "disk_free_bytes": free,
            "disk_needed_bytes": need,
            "disk_short": short,
        });
        if !confirm {
            let size = entry
                .size_bytes
                .map_or("size not stated in the catalog".to_owned(), |s| {
                    format!("{:.1} GiB", s as f64 / (1u64 << 30) as f64)
                });
            let mut summary = format!(
                "Plan: download {} ({size}) to {}. Nothing was done yet: show this to the user, then call strata_pull again with confirm=true.",
                entry.name,
                dir.display()
            );
            if let Some(s) = &short {
                summary = format!("{summary} {s}");
            }
            return Ok(json!({"summary": summary, "plan": plan}));
        }
        if let Some(s) = short {
            return Err(s);
        }
        let mut cmd = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
        cmd.arg("models")
            .arg("pull")
            .arg(&entry.name)
            .arg("--dir")
            .arg(&dir);
        if let Some(c) = &catalog_path {
            cmd.arg("--catalog").arg(c);
        }
        std::fs::create_dir_all(&self.opts.state_dir).map_err(|e| e.to_string())?;
        let log_path = self.opts.state_dir.join(format!("pull-{}.log", entry.name));
        let log = File::create(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
        cmd.stdin(Stdio::null())
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log);
        let child = cmd
            .spawn()
            .map_err(|e| format!("could not start the download: {e}"))?;
        let pid = child.id();
        let started = now();
        // the catalog lookup is case-insensitive; the job map must be too, or a differently spelled follow-up
        // starts a second download and reports the flock failure as this one's result
        self.lock_pulls().insert(
            pull_key(&entry.name),
            PullJob {
                child,
                log: log_path.clone(),
                started_at: started,
            },
        );
        Ok(json!({
            "summary": format!("Download of {} started in the background; call strata_pull again with the same name for progress (a finished download is never started twice).", entry.name),
            "download": {"name": entry.name, "pid": pid, "log": log_path, "started": started},
            "plan": plan,
        }))
    }

    /// Every tracked download this process started, as `pull_report` sees it (S22-R009/R011).
    fn pull_reports(&self) -> Vec<Value> {
        let names: Vec<String> = self.lock_pulls().keys().cloned().collect();
        names.iter().filter_map(|n| self.pull_report(n)).collect()
    }

    /// The tracked job's state, or `None` when this process is not downloading `name` (S22-R011).
    fn pull_report(&self, name: &str) -> Option<Value> {
        let mut jobs = self.lock_pulls();
        let key = pull_key(name);
        let (exited, log, started) = {
            let job = jobs.get_mut(&key)?;
            (
                job.child.try_wait().ok().flatten(),
                job.log.clone(),
                job.started_at,
            )
        };
        if exited.is_some() {
            jobs.remove(&key);
        }
        let tail = read_tail(&log, 200, LOG_TAIL_BYTES).unwrap_or_default();
        let text = tail.join("\n");
        let progress = pull_progress(&text);
        let bytes = pull_progress_bytes(&text);
        match exited {
            None => Some(json!({
                "summary": format!("{name} is downloading ({})", progress.map_or("starting".to_owned(), |(p, done, total)| format!("{p}%  {done} / {total} MiB"))),
                "download": {
                    "name": name, "running": true, "log": log, "started": started,
                    "percent": progress.map(|p| p.0),
                    "done_bytes": bytes.map(|p| p.1),
                    "total_bytes": bytes.map(|p| p.2),
                    "last_line": tail_lines(&text, 1).into_iter().next_back(),
                },
                "result": "running",
            })),
            Some(st) => {
                let code = st.code();
                let ok = code == Some(0);
                let result = if ok { "downloaded" } else { "failed" };
                let last = tail_lines(&text, 1).into_iter().next_back();
                let mut out = json!({
                    "summary": format!("the download of {name} {}", if ok { "finished" } else { "failed" }),
                    "download": {
                        "name": name, "running": false, "log": log, "started": started,
                        "exit_code": code,
                        "last_line": last,
                    },
                    "result": result,
                });
                if !ok {
                    out["error"] = json!(
                        tail.iter()
                            .rev()
                            .find(|l| !l.trim().is_empty())
                            .cloned()
                            .unwrap_or_default()
                    );
                }
                Some(out)
            }
        }
    }

    /// Stops a download this process started (S22-R011).
    fn cancel_pull(&self, name: &str) -> Result<Value, String> {
        let mut jobs = self.lock_pulls();
        let Some(mut job) = jobs.remove(&pull_key(name)) else {
            return Err(format!(
                "no download of {name:?} was started by this server; only downloads it started can be cancelled"
            ));
        };
        let killed = job.child.kill().is_ok();
        let _ = job.child.wait();
        Ok(json!({
            "summary": format!("the download of {name} was stopped; calling strata_pull again resumes it"),
            "download": {"name": name, "running": false},
            "result": if killed { "stopped" } else { "already finished" },
        }))
    }

    /// `strata_start` (S22-R012).
    fn tool_start(&self, args: &Value) -> Result<Value, String> {
        let port = port_of(args)?.unwrap_or(8080);
        let wait = bounded_arg(args, "wait_seconds", 50, MAX_WAIT_SECONDS)?;
        let states = runstate::read_all(&self.opts.state_dir, &is_alive);
        if let Some(s) = states.iter().find(|s| s.port == port) {
            let info = running_entry(s);
            return Ok(json!({
                "summary": format!("Strata is already running on port {port} ({}); nothing was started", info["model"].as_str().unwrap_or("?")),
                "server": info,
            }));
        }
        if let Some(job) = self
            .starting_jobs()
            .into_iter()
            .find(|j| j["port"].as_u64() == Some(u64::from(port)))
        {
            return Ok(json!({
                "summary": format!("Strata is already loading {} (port {port}); nothing was started", job["model"].as_str().unwrap_or("?")),
                "loading": job,
            }));
        }
        match probe(port, None) {
            Some(v) if v["other"] == true => {
                return Err(format!(
                    "port {port} is used by another program (not a Strata server); choose another port (port=...)"
                ));
            }
            Some(v) => {
                return Ok(json!({
                    "summary": format!("a Strata server already runs on port {port} ({}), started outside this tool; stop it first or use another port", v["model"].as_str().unwrap_or("?")),
                    "server": v,
                }));
            }
            None => {}
        }
        let (model_path, model) = self.pick_model(args["model"].as_str())?;
        std::fs::create_dir_all(&self.opts.state_dir).map_err(|e| e.to_string())?;
        let log_path = self.opts.state_dir.join(format!("mcp-start-{port}.log"));
        let log = File::create(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
        let mut cmd = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
        cmd.arg("launch")
            .arg("--model")
            .arg(&model_path)
            .arg("--port")
            .arg(port.to_string())
            .arg("--state-dir")
            .arg(&self.opts.state_dir)
            .arg("--yes")
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log);
        let child = cmd
            .spawn()
            .map_err(|e| format!("could not start the server: {e}"))?;
        let pid = child.id();
        let started = now();
        self.lock_starts().push(StartJob {
            port,
            model: model_path.display().to_string(),
            pid,
            log: log_path.clone(),
            started_at: started,
            child,
        });
        let deadline = Instant::now() + Duration::from_secs(wait);
        loop {
            let (exited, missing) = {
                let mut jobs = self.lock_starts();
                match jobs.iter_mut().find(|j| j.pid == pid) {
                    Some(j) => (j.child.try_wait().ok().flatten(), false),
                    None => (None, true),
                }
            };
            // a concurrent `strata_status` reaps an exited job (`starting_jobs`); without its own check the wait loop
            // used to report "loading" for the whole `wait_seconds` although the start had already failed
            if missing
                && !crate::launch::health_ok("127.0.0.1", port)
                && let Some(f) = self
                    .failed_starts()
                    .into_iter()
                    .find(|v| v["pid"].as_u64() == Some(u64::from(pid)))
            {
                return Err(f["summary"]
                    .as_str()
                    .unwrap_or("the launch stopped before the server answered")
                    .to_owned());
            }
            if let Some(st) = exited {
                if let Some(mut job) = self.take_start(pid) {
                    let _ = job.child.wait();
                }
                let tail = read_tail(&log_path, 3, LOG_TAIL_BYTES).unwrap_or_default();
                let last = tail
                    .iter()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .cloned()
                    .unwrap_or_default();
                let code = st.code().map_or("signal".to_owned(), |c| c.to_string());
                return Err(format!(
                    "the launch stopped before the server answered (exit code {code}): {last}"
                ));
            }
            if crate::launch::health_ok("127.0.0.1", port) {
                // the launch process itself exits right after the server answers; reap it on a thread
                if let Some(mut job) = self.take_start(pid) {
                    thread::spawn(move || {
                        let _ = job.child.wait();
                    });
                }
                let state = runstate::read_all(&self.opts.state_dir, &is_alive)
                    .into_iter()
                    .find(|s| s.port == port);
                let info = state.map_or_else(
                    || json!({"port": port, "url": format!("http://127.0.0.1:{port}"), "model": model["name"]}),
                    |s| running_entry(&s),
                );
                return Ok(json!({
                    "summary": format!("Strata is running: {} on http://127.0.0.1:{port}/v1 (chat page at http://127.0.0.1:{port}/)", info["model"].as_str().unwrap_or("?")),
                    "server": info,
                }));
            }
            if Instant::now() >= deadline {
                return Ok(json!({
                    "summary": format!("Strata is loading {} (port {port}; this takes minutes for a large model). Check again with strata_status in a minute.", model["name"].as_str().unwrap_or("?")),
                    "loading": {"port": port, "model": model_path, "pid": pid, "log": log_path, "started": started},
                }));
            }
            thread::sleep(Duration::from_millis(200));
        }
    }

    /// `strata_stop` (S22-R013).
    fn tool_stop(&self, args: &Value) -> Result<Value, String> {
        let port_arg = port_of(args)?;
        let force = args["force"].as_bool().unwrap_or(false);
        let mut states = runstate::read_all(&self.opts.state_dir, &is_alive);
        if let Some(p) = port_arg {
            states.retain(|s| s.port == p);
        }
        if states.is_empty() {
            let port = port_arg.unwrap_or(8080);
            let Some(info) = probe(port, None) else {
                return Ok(
                    json!({"summary": "Strata is not running.", "stopped": [], "engine_unloaded": null}),
                );
            };
            if info["other"] == true {
                return Ok(json!({
                    "summary": format!("nothing to stop: port {port} is used by another program (not a Strata server)"),
                    "stopped": [], "engine_unloaded": null,
                }));
            }
            let (st, body) = http(
                port,
                "/unload",
                Some(&json!({})),
                None,
                Duration::from_secs(120),
            );
            match st {
                401 => {
                    return Err(format!(
                        "the Strata server on port {port} wants an API key this tool does not have; stop it with the command that started it"
                    ));
                }
                409 => {
                    return Err(format!(
                        "the Strata server on port {port} is busy (a request is running); try again when it is done"
                    ));
                }
                _ => {}
            }
            let unloaded = body.as_ref().is_some_and(|b| b["status"] == "unloaded");
            return Ok(json!({
                "summary": format!("the Strata server on port {port} was started outside this tool, so only its model was unloaded ({}); the server keeps running", if unloaded { "unloaded" } else { "the server did not confirm it" }),
                "stopped": [], "engine_unloaded": unloaded, "port": port,
            }));
        }
        // every server is asked before one is stopped: a refusal must not leave half of them down
        let probed: Vec<_> = states
            .into_iter()
            .map(|s| (probe(s.port, s.api_key.as_deref()), s))
            .collect();
        for (info, s) in &probed {
            stop_allowed(s.port, info.as_ref(), force)?;
        }
        let mut stopped = Vec::new();
        let mut unloaded: Option<bool> = None;
        for (info, s) in probed {
            if info.is_some_and(|i| i["other"] != true) {
                let (st, body) = http(
                    s.port,
                    "/unload",
                    Some(&json!({})),
                    s.api_key.as_deref(),
                    Duration::from_secs(120),
                );
                let done = unload_outcome(s.port, st, body.as_ref(), force).map_err(|e| {
                    if stopped.is_empty() {
                        e
                    } else {
                        format!("{e} (already stopped: {stopped:?})")
                    }
                })?;
                unloaded = Some(done);
            }
            let ports = runstate::stop(&self.opts.state_dir, Some(s.port), Duration::from_secs(20))
                .map_err(|e| e.to_string())?;
            stopped.extend(ports);
        }
        let list = stopped
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        Ok(json!({
            "summary": if stopped.is_empty() {
                "Strata is not running.".to_owned()
            } else {
                format!("Strata stopped ({list}).")
            },
            "stopped": stopped,
            "engine_unloaded": unloaded,
        }))
    }

    /// `strata_logs` (S22-R014).
    fn tool_logs(&self, args: &Value) -> Result<Value, String> {
        let source = args["source"].as_str().unwrap_or("server");
        let lines = args["lines"].as_u64().unwrap_or(80) as usize;
        if source == "setup" {
            return Err(
                "this build has no installer, so there is no setup log; model files come from strata_pull"
                    .to_owned(),
            );
        }
        let states = runstate::read_all(&self.opts.state_dir, &is_alive);
        let port = match port_of(args)? {
            Some(p) => p,
            None => match states.as_slice() {
                [one] => one.port,
                [] => match log_ports(&self.opts.state_dir).as_slice() {
                    [only] => *only,
                    [] => {
                        return Err(
                            "no server log exists yet: start a server with strata_start".to_owned()
                        );
                    }
                    other => {
                        return Err(format!(
                            "several launch logs exist ({}); pass port to choose one",
                            other
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                    }
                },
                _ => {
                    return Err(format!(
                        "several servers are running ({}); pass port to choose one",
                        states
                            .iter()
                            .map(|s| s.port.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
            },
        };
        // a launch writes launch-<port>.log; a start through this MCP server writes its own log until the server is
        // up, so a start that failed before that point is readable here too (S22-R014)
        let launch_log = self.opts.state_dir.join(format!("launch-{port}.log"));
        let mcp_log = self.opts.state_dir.join(format!("mcp-start-{port}.log"));
        let mtime = |p: &std::path::Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        // A live server's own log is the one to read. Otherwise (a start that failed before `launch` created its log) a
        // failed start leaves the previous server's launch log in place: pick the newer file then.
        let live = states.iter().any(|s| s.port == port);
        let log = if live && launch_log.exists() {
            launch_log
        } else {
            match (launch_log.exists(), mcp_log.exists()) {
                (true, true) => match (mtime(&launch_log), mtime(&mcp_log)) {
                    (Some(a), Some(b)) if b > a => mcp_log,
                    _ => launch_log,
                },
                (true, false) => launch_log,
                (false, true) => mcp_log,
                (false, false) => {
                    return Ok(json!({
                        "summary": format!("no {source} log exists yet ({})", launch_log.display()),
                        "source": source, "log": launch_log, "lines": [],
                    }));
                }
            }
        };
        let tail = read_tail(&log, lines, LOG_TAIL_BYTES).map_err(|e| e.to_string())?;
        let mut notes = vec![
            "log lines can contain whatever the server printed; the API key is not printed by this tool",
        ];
        if source == "engine" {
            notes.push("this build writes the engine's output into the same log as the server");
        }
        Ok(json!({
            "summary": format!("last {} lines of the {source} log", tail.len()),
            "source": source, "log": log, "lines": tail, "notes": notes,
        }))
    }

    /// `strata_benchmark` (S22-R015).
    fn tool_benchmark(&self, args: &Value) -> Result<Value, String> {
        let max_tokens = bounded_arg(args, "max_tokens", 16, MAX_BENCH_TOKENS)? as usize;
        let (path, model) = self.pick_model(args["model"].as_str())?;
        if self.bench_busy.swap(true, Ordering::SeqCst) {
            return Err(
                "a speed test is already running in this server; wait for it to finish".to_owned(),
            );
        }
        let busy = Arc::clone(&self.bench_busy);
        let (tx, rx) = mpsc::channel();
        let bench_path = path.clone();
        thread::spawn(move || {
            let out = run_benchmark(&bench_path, max_tokens);
            busy.store(false, Ordering::SeqCst);
            let _ = tx.send(out);
        });
        match rx.recv_timeout(BENCH_TIMEOUT) {
            Ok(Ok(mut v)) => {
                v["model"] = json!(path.display().to_string());
                v["model_name"] = model["name"].clone();
                Ok(v)
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Err(format!(
                "the speed test did not finish in {} s; the model may be larger than RAM and reading from disk",
                BENCH_TIMEOUT.as_secs()
            )),
        }
    }

    /// `strata_connect_info` (S22-R016).
    fn tool_connect_info(&self, args: &Value) -> Result<Value, String> {
        let states = runstate::read_all(&self.opts.state_dir, &is_alive);
        let port_arg = port_of(args)?;
        let state = match port_arg {
            Some(p) => states.iter().find(|s| s.port == p),
            None => states.first(),
        };
        let port = port_arg.unwrap_or_else(|| state.map_or(8080, |s| s.port));
        let running = probe(port, state.and_then(|s| s.api_key.as_deref()));
        let (is_running, context, model, key_required) = match &running {
            Some(v) if v["other"] != true => (
                true,
                v["context"].as_u64().unwrap_or(8192),
                v["model"]
                    .as_str()
                    .map_or_else(|| "strata".to_owned(), str::to_owned),
                v["api_key_required"].as_bool().unwrap_or(false),
            ),
            _ => (
                false,
                state.map_or(8192, |s| s.context),
                state.map_or_else(
                    || "strata".to_owned(),
                    |s| {
                        Path::new(&s.model).file_stem().map_or_else(
                            || "strata".to_owned(),
                            |n| n.to_string_lossy().into_owned(),
                        )
                    },
                ),
                state.is_some_and(|s| s.api_key.is_some()),
            ),
        };
        let base = format!("http://127.0.0.1:{port}");
        let key = if key_required {
            "<the API key from the run state>"
        } else {
            "not required"
        };
        let env_key = if key_required {
            key
        } else {
            "not required (any value)"
        };
        let summary = format!(
            "Strata {} at {base}: OpenAI base URL {base}/v1, Anthropic base URL {base}{}",
            if is_running { "runs" } else { "will run" },
            if key_required {
                " (an API key is required)"
            } else {
                " (no API key)"
            }
        );
        let apps = app_examples(&connect::Target {
            url: base.clone(),
            key: key_required.then(|| key.to_owned()),
            model: model.clone(),
            context: context as usize,
        });
        Ok(json!({
            "summary": summary,
            "running": is_running,
            "port": port,
            "openai_base_url": format!("{base}/v1"),
            "anthropic_base_url": base,
            "anthropic_messages_endpoint": format!("{base}/v1/messages"),
            "chat_page": format!("{base}/"),
            "model": model,
            "context": context,
            "api_key": if key_required { "required" } else { "not required" },
            "examples": {
                "claude_code": apps["claude_code"],
                "codex_cli": apps["codex_cli"],
                "openai_python": format!("from openai import OpenAI\nclient = OpenAI(base_url=\"{base}/v1\", api_key=\"{env_key}\")\nr = client.chat.completions.create(model=\"{model}\", messages=[{{\"role\": \"user\", \"content\": \"Hello!\"}}])\nprint(r.choices[0].message.content)"),
                "curl": format!("curl {base}/v1/chat/completions -H \"Content-Type: application/json\" -H \"Authorization: Bearer {env_key}\" -d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello!\"}}]}}'"),
                "opencode": apps["opencode"],
                "openai_compatible_apps": {
                    "base_url": format!("{base}/v1"),
                    "api_key": key,
                    "model": model,
                    "apps": "Cursor (Settings > Models > OpenAI base URL override), Continue, Open WebUI, aider (--openai-api-base {base}/v1)".replace("{base}", &base),
                },
            },
            "notes": [
                "the server listens on this PC only; to reach it from your network, run `strata launch --access lan` yourself (an API key is generated)",
                "`strata connect APP` prints the same settings for opencode, claude-code, codex and chat apps, and can write them",
            ],
        }))
    }
}

/// `(path, size)` pairs for `doctor`.
fn model_sizes(models: &[Value]) -> Vec<(String, u64)> {
    models
        .iter()
        .filter_map(|m| Some((m["path"].as_str()?.to_owned(), m["size_bytes"].as_u64()?)))
        .collect()
}

/// The catalog entry's file name: `file`, else the last URL path segment (S22-R010/R011).
fn entry_file(e: &catalog::Entry) -> Option<String> {
    e.file.clone().or_else(|| {
        e.url
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    })
}

/// Disk space a download needs: the stated size plus a 1 GiB allowance for the partial file's metadata, saturating so a
/// hostile catalog size cannot wrap the check into "there is room".
fn needed_with_slack(size_bytes: Option<u64>) -> Option<u64> {
    size_bytes.map(|s| s.saturating_add(1 << 30))
}

/// Disk space a *resumed* download still needs: the part not already in the `.partial` file, plus the same allowance.
/// A partial larger than the catalog's size needs only the allowance (a plan, not a promise about the file's origin).
fn remaining_with_slack(size_bytes: Option<u64>, partial_bytes: u64) -> Option<u64> {
    needed_with_slack(size_bytes.map(|s| s.saturating_sub(partial_bytes)))
}

/// The key of the download job map: the catalog's own lookup is case-insensitive, so the map is too.
fn pull_key(name: &str) -> String {
    name.to_ascii_lowercase()
}

/// Ports with a `launch-<port>.log` in the state dir (S22-R014).
fn log_ports(dir: &Path) -> Vec<u16> {
    let mut out: Vec<u16> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let port = name
                .strip_prefix("launch-")
                .or_else(|| name.strip_prefix("mcp-start-"))?
                .strip_suffix(".log")?;
            port.parse().ok()
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// A run-state server as a status entry, probed with its recorded key (S22-R009).
fn running_entry(s: &RunState) -> Value {
    let mut v = match probe(s.port, s.api_key.as_deref()) {
        Some(v) if v["other"] != true => v,
        _ => json!({
            "port": s.port,
            "url": format!("http://{}:{}", s.host, s.port),
            "note": "the run state records a server here but it does not answer /health right now",
        }),
    };
    v["model_path"] = json!(s.model);
    if v["context"].is_null() {
        v["context"] = json!(s.context);
    }
    v["started_by"] = json!("run state");
    v["uptime_s"] = json!(now().saturating_sub(s.started_at));
    v
}

/// The benchmark worker: the same engine call as `strata generate` (S22-R015).
fn run_benchmark(path: &Path, max_tokens: usize) -> Result<Value, String> {
    use strata_engine::sampler::SamplerParams;
    use strata_server::engine::{Engine, GenRequest};
    let engine = strata_server::cpu::CpuEngine::open_lazy(path, "model", 1 << 20)
        .map_err(|e| format!("could not read {}: {e}", path.display()))?;
    Engine::load(&engine).map_err(|e| format!("could not load {}: {e}", path.display()))?;
    let tok = engine.tokenizer();
    let mut ctx = json!({
        "messages": [{"role": "user", "content": BENCH_PROMPT}],
        "tools": null,
        "add_generation_prompt": true,
        "enable_thinking": false,
    });
    strata_server::template_special_vars(tok, &mut ctx);
    let text = engine
        .chat_template()
        .render(&ctx)
        .map_err(|e| format!("the model's chat template failed: {e}"))?;
    let ids = strata_server::encode_prompt(tok, &text, &[]).map_err(|e| e.to_string())?;
    let params = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    let req = GenRequest {
        ids: ids.clone(),
        max_new: max_tokens,
        sampling: params,
        progress: Default::default(),
        prefill: Default::default(),
        pin: None,
        checkpoint: true,
    };
    let cancel = AtomicBool::new(false);
    let start = Instant::now();
    let mut first: Option<Duration> = None;
    let mut produced = 0usize;
    let stats = engine
        .generate(&req, &cancel, &mut |_id| {
            first.get_or_insert_with(|| start.elapsed());
            produced += 1;
        })
        .map_err(|e| e.to_string())?;
    let total = start.elapsed();
    let ttft = first.unwrap_or(total);
    let decode_s = total.saturating_sub(ttft).as_secs_f64();
    let round1 = |x: f64| (x * 10.0).round() / 10.0;
    let output_tok_s =
        (produced > 1 && decode_s > 0.0).then(|| round1((produced - 1) as f64 / decode_s));
    let prompt_tok_s = (!ids.is_empty() && ttft.as_secs_f64() > 0.0)
        .then(|| round1(ids.len() as f64 / ttft.as_secs_f64()));
    let wall_s = round1(total.as_secs_f64());
    let speed = output_tok_s.unwrap_or_else(|| {
        if total.as_secs_f64() > 0.0 {
            round1(produced as f64 / total.as_secs_f64())
        } else {
            0.0
        }
    });
    let mut summary = format!("{produced} tokens at {speed} tokens/s");
    if let Some(p) = prompt_tok_s {
        summary.push_str(&format!(" (prompt {p} tokens/s)"));
    }
    summary.push_str(&format!(", {wall_s} s in total"));
    Ok(json!({
        "summary": summary,
        "prompt_tokens": ids.len(),
        "output_tokens": produced,
        "wall_s": wall_s,
        "ttft_s": round1(ttft.as_secs_f64()),
        "output_tok_s": output_tok_s,
        "prompt_tok_s": prompt_tok_s,
        "finish": format!("{:?}", stats.finish).to_lowercase(),
        "settings": format!("greedy (temperature 0), thinking off, max_tokens {max_tokens}, a fixed short prompt"),
        "note": "output speed depends on the context length, the free RAM and what else the PC is doing; the first request after a load is slower",
    }))
}

/// Tracks the tool-call threads so EOF can give them a moment to write their answers (S22-R007).
#[derive(Default)]
struct Workers {
    pending: Mutex<usize>,
    done: Condvar,
}

/// Concurrent `tools/call` workers one MCP server runs. Each `strata_start` can spawn a server, so an unbounded
/// pipeline of calls from one client could start hundreds of processes (hardening pass 10).
const MAX_PENDING_CALLS: usize = 8;

impl Workers {
    /// Starts `f` on a worker thread; `false` when [`MAX_PENDING_CALLS`] are already running.
    fn start<F: FnOnce() + Send + 'static>(self: &Arc<Self>, f: F) -> bool {
        {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if *pending >= MAX_PENDING_CALLS {
                return false;
            }
            *pending += 1;
        }
        let me = Arc::clone(self);
        thread::spawn(move || {
            f();
            let mut pending = me.pending.lock().unwrap_or_else(|e| e.into_inner());
            *pending = pending.saturating_sub(1);
            me.done.notify_all();
        });
        true
    }

    /// Waits until no call is running or `timeout` passes.
    fn wait(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        while *pending > 0 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            let (guard, _) = self
                .done
                .wait_timeout(pending, left)
                .unwrap_or_else(|e| e.into_inner());
            pending = guard;
        }
    }
}

/// Handles one parsed message; `None` means "nothing to answer" (a notification, or a response to something this
/// server never asks).
fn handle(server: &Mcp, msg: &Value) -> Option<Value> {
    if msg.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(error_response(
            msg.get("id").cloned().unwrap_or(Value::Null),
            -32600,
            "invalid request",
        ));
    }
    let method = match msg.get("method") {
        Some(Value::String(m)) => m.clone(),
        Some(_) => {
            return Some(error_response(
                msg.get("id").cloned().unwrap_or(Value::Null),
                -32600,
                "invalid request",
            ));
        }
        None => return None,
    };
    let id = msg.get("id").cloned();
    let Some(id) = id.filter(|i| !i.is_null()) else {
        return None; // a notification: accepted, never answered
    };
    let params = msg.get("params").cloned().unwrap_or(Value::Null);
    if method == "initialize" {
        let asked = params["protocolVersion"].as_str().unwrap_or("");
        let agreed = if PROTOCOLS.contains(&asked) {
            asked.to_owned()
        } else {
            PROTOCOL.to_owned()
        };
        *server.lock_protocol() = agreed.clone();
        return Some(result_response(
            id,
            json!({
                "protocolVersion": agreed,
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "strata", "title": "Strata", "version": env!("CARGO_PKG_VERSION")},
                "instructions": INSTRUCTIONS,
            }),
        ));
    }
    if !params.is_null() && !params.is_object() {
        return Some(error_response(id, -32602, "params must be an object"));
    }
    match method.as_str() {
        "ping" => Some(result_response(id, json!({}))),
        "tools/list" => Some(result_response(id, json!({"tools": tool_defs()}))),
        "tools/call" => {
            let name = params["name"].as_str().unwrap_or("").to_owned();
            match server.call_tool(&name, params.get("arguments")) {
                Ok(res) => {
                    let modern = server.lock_protocol().as_str() >= PROTOCOL;
                    Some(result_response(id, content(&res, false, modern)))
                }
                Err(CallError::Unknown(missing)) => Some(error_response(
                    id,
                    -32602,
                    &format!("unknown tool: {missing}"),
                )),
                Err(CallError::Tool(m)) => {
                    let modern = server.lock_protocol().as_str() >= PROTOCOL;
                    Some(result_response(
                        id,
                        content(&json!({"error": m}), true, modern),
                    ))
                }
            }
        }
        "resources/list" => Some(result_response(id, json!({"resources": []}))),
        "prompts/list" => Some(result_response(id, json!({"prompts": []}))),
        other => Some(error_response(
            id,
            -32601,
            &format!("method not found: {other}"),
        )),
    }
}

/// Reads messages until EOF. `tools/call` runs on its own thread so a long start or download does not block `ping`
/// and other requests (S22-R007).
///
/// # Errors
/// I/O errors on the input or output stream.
pub fn serve<W: Write + Send + 'static>(
    server: &Arc<Mcp>,
    mut input: impl BufRead,
    sink: &Arc<Sink<W>>,
) -> std::io::Result<()> {
    let workers = Arc::new(Workers::default());
    loop {
        match read_line_bounded(&mut input, MAX_LINE_BYTES)? {
            Line::Eof => break,
            Line::TooLong => {
                sink.send(&error_response(
                    Value::Null,
                    -32600,
                    "request too large (over 1048576 bytes)",
                ))?;
            }
            Line::Text(bytes) => {
                let text = String::from_utf8_lossy(&bytes).trim().to_owned();
                if text.is_empty() {
                    continue;
                }
                let Ok(msg) = serde_json::from_str::<Value>(&text) else {
                    sink.send(&error_response(Value::Null, -32700, "parse error"))?;
                    continue;
                };
                let is_call = msg.get("method").and_then(Value::as_str) == Some("tools/call")
                    && msg.get("id").is_some_and(|i| !i.is_null());
                if is_call {
                    let server = Arc::clone(server);
                    let worker_sink = Arc::clone(sink);
                    let id = msg.get("id").cloned().unwrap_or(Value::Null);
                    let started = workers.start(move || {
                        if let Some(answer) = handle(&server, &msg) {
                            let _ = worker_sink.send(&answer);
                        }
                    });
                    if !started {
                        sink.send(&error_response(
                            id,
                            -32000,
                            "too many concurrent tool calls; retry when one finishes",
                        ))?;
                    }
                } else if let Some(answer) = handle(server, &msg) {
                    sink.send(&answer)?;
                }
            }
        }
    }
    workers.wait(EXIT_JOIN);
    Ok(())
}

/// Runs the MCP server on stdin/stdout until EOF (S22-R001..R007).
///
/// # Errors
/// I/O errors on stdin/stdout.
pub fn run(opts: Options) -> std::io::Result<()> {
    let server = Arc::new(Mcp::new(opts));
    eprintln!(
        "[strata-mcp] ready ({} tools; state dir {})",
        tool_defs().len(),
        server.opts.state_dir.display()
    );
    let sink = Arc::new(Sink::new(std::io::stdout()));
    let stdin = std::io::stdin();
    serve(&server, stdin.lock(), &sink)
}

/// The optional `port` tool argument: absent is `None`; present it must be an integer in 1..=65535 (a bare `as u16`
/// would turn 70000 into port 4464 and aim the tool at another server).
fn port_of(args: &Value) -> Result<Option<u16>, String> {
    match args.get("port") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|p| u16::try_from(p).ok())
            .filter(|&p| p != 0)
            .map(Some)
            .ok_or_else(|| "port: expected an integer in 1..65535".to_owned()),
    }
}

/// A bounded integer tool argument. `check_args` enforces the same schema maximum before dispatch; the tool method
/// repeats it so a future caller that skips that layer cannot reach `Instant + Duration` with an absurd value.
fn bounded_arg(args: &Value, key: &str, default: u64, max: u64) -> Result<u64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|&n| n <= max)
            .ok_or_else(|| format!("{key}: expected an integer in 0..={max}")),
    }
}

#[cfg(test)]
mod port_tests {
    use super::{
        MAX_BENCH_TOKENS, MAX_WAIT_SECONDS, bounded_arg, needed_with_slack, port_of,
        remaining_with_slack,
    };
    use serde_json::json;

    // covers S22-R012
    #[test]
    fn a_start_is_live_done_or_failed() {
        use super::{JobState, job_state};
        use std::os::unix::process::ExitStatusExt;
        let of = |raw| job_state(Some(std::process::ExitStatus::from_raw(raw)));
        assert_eq!(job_state(None), JobState::Live);
        assert_eq!(of(0), JobState::Done);
        assert_eq!(of(3 << 8), JobState::Failed("3".into()));
        assert_eq!(of(9), JobState::Failed("signal".into()));
    }

    // covers S22-R013
    #[test]
    fn a_server_with_a_request_is_stopped_only_by_force() {
        use super::{stop_allowed, unload_outcome};
        let busy = json!({"busy": true});
        let locked = json!({"status_note": "the server wants an API key"});
        for (info, refused) in [
            (Some(&busy), true),
            (Some(&locked), true),
            (Some(&json!({"busy": false})), false),
            (Some(&json!({"other": true, "busy": true})), false),
            (None, false),
        ] {
            assert_eq!(
                stop_allowed(8080, info, false).is_err(),
                refused,
                "{info:?}"
            );
            assert_eq!(stop_allowed(8080, info, true), Ok(()));
        }
        let done = json!({"status": "unloaded"});
        assert_eq!(unload_outcome(8080, 200, Some(&done), false), Ok(true));
        assert_eq!(unload_outcome(8080, 200, None, false), Ok(false));
        assert_eq!(unload_outcome(8080, 0, None, false), Ok(false));
        for status in [401, 409] {
            let e = unload_outcome(8080, status, Some(&json!({"error": {}})), false).unwrap_err();
            assert!(e.contains("force=true"), "{status}: {e}");
            assert_eq!(unload_outcome(8080, status, None, true), Ok(false));
        }
    }

    // covers S22-R016
    #[test]
    fn the_app_examples_are_what_strata_connect_writes() {
        use crate::connect::{App, Target, render};
        for key in [None, Some("<the key>".to_owned())] {
            let t = Target {
                url: "http://127.0.0.1:8080".into(),
                key: key.clone(),
                model: "m".into(),
                context: 8192,
            };
            let v = super::app_examples(&t);
            let toml = v["codex_cli"]["toml"].as_str().unwrap();
            assert_eq!(toml, render(App::Codex, &t, true).files[0].content);
            // without `env_key` Codex sends no key, and a server that wants one answers 401
            assert_eq!(toml.contains("env_key = \"STRATA_API_KEY\""), key.is_some());
            assert_eq!(v["codex_cli"]["env"]["STRATA_API_KEY"], json!(key));
            assert_eq!(v["codex_cli"]["file"], "~/.codex/config.toml");
            let limit = &v["opencode"]["json"]["provider"]["strata"]["models"]["strata"]["limit"];
            assert!(
                limit["input"].is_u64() && limit["output"].is_u64(),
                "{limit}"
            );
            assert_eq!(
                v["claude_code"]["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"],
                "8192"
            );
        }
    }

    // covers S22-R023
    #[test]
    fn port_argument_is_range_checked_not_truncated() {
        assert_eq!(port_of(&json!({})), Ok(None));
        assert_eq!(port_of(&json!({"port": null})), Ok(None));
        assert_eq!(port_of(&json!({"port": 8080})), Ok(Some(8080)));
        for bad in [
            json!(0),
            json!(65536),
            json!(70000),
            json!(-1),
            json!("80"),
            json!(1.5),
        ] {
            assert!(port_of(&json!({ "port": bad })).is_err(), "{bad}");
        }
    }

    #[test]
    fn wait_and_benchmark_arguments_are_bounded_not_advertised_only() {
        assert_eq!(bounded_arg(&json!({}), "wait_seconds", 50, 600), Ok(50));
        assert_eq!(
            bounded_arg(&json!({"wait_seconds": 0}), "wait_seconds", 50, 600),
            Ok(0)
        );
        assert_eq!(
            bounded_arg(
                &json!({"wait_seconds": MAX_WAIT_SECONDS}),
                "wait_seconds",
                50,
                600
            ),
            Ok(600)
        );
        // the schema maximum is enforced here too: the deadline arithmetic must not depend on the caller
        for bad in [
            json!(601),
            json!(u64::MAX),
            json!(-1),
            json!("50"),
            json!(1.5),
        ] {
            assert!(
                bounded_arg(&json!({"wait_seconds": bad}), "wait_seconds", 50, 600).is_err(),
                "{bad}"
            );
        }
        assert_eq!(
            bounded_arg(&json!({}), "max_tokens", 16, MAX_BENCH_TOKENS),
            Ok(16)
        );
        assert!(
            bounded_arg(
                &json!({"max_tokens": MAX_BENCH_TOKENS + 1}),
                "max_tokens",
                16,
                MAX_BENCH_TOKENS
            )
            .is_err()
        );
    }

    #[test]
    fn the_disk_need_saturates_on_an_absurd_catalog_size() {
        assert_eq!(needed_with_slack(None), None);
        assert_eq!(needed_with_slack(Some(0)), Some(1 << 30));
        assert_eq!(
            needed_with_slack(Some(u64::MAX)),
            Some(u64::MAX),
            "a size near u64::MAX must not wrap into a small disk need"
        );
    }

    // covers S22-R011
    #[test]
    fn a_resumed_download_only_needs_the_bytes_it_is_missing() {
        let gib = 1u64 << 30;
        // 10 GiB, 4 GiB already in the partial: the missing 6 GiB plus the allowance
        assert_eq!(remaining_with_slack(Some(10 * gib), 4 * gib), Some(7 * gib));
        // nothing partial: the whole size plus the allowance
        assert_eq!(remaining_with_slack(Some(10 * gib), 0), Some(11 * gib));
        // a partial larger than the stated size (a stale catalog) needs only the allowance
        assert_eq!(remaining_with_slack(Some(10 * gib), 12 * gib), Some(gib));
        // an unknown size stays unknown
        assert_eq!(remaining_with_slack(None, 4 * gib), None);
    }
}

#[cfg(test)]
mod line_and_args_tests {
    use std::io::{BufReader, Cursor};

    use serde_json::json;

    use super::{Line, check_args, pull_progress, pull_progress_bytes, read_line_bounded};

    #[test]
    fn a_line_is_read_with_or_without_its_newline_and_eof_is_eof() {
        let mut input = Cursor::new(b"hello\nworld\n".to_vec());
        assert!(
            matches!(read_line_bounded(&mut input, 16).unwrap(), Line::Text(b) if b == b"hello")
        );
        assert!(
            matches!(read_line_bounded(&mut input, 16).unwrap(), Line::Text(b) if b == b"world")
        );
        assert!(matches!(
            read_line_bounded(&mut input, 16).unwrap(),
            Line::Eof
        ));
        let mut tail = Cursor::new(b"tail".to_vec());
        assert!(matches!(read_line_bounded(&mut tail, 16).unwrap(), Line::Text(b) if b == b"tail"));
        assert!(matches!(
            read_line_bounded(&mut tail, 16).unwrap(),
            Line::Eof
        ));
        assert!(matches!(
            read_line_bounded(&mut Cursor::new(Vec::new()), 16).unwrap(),
            Line::Eof
        ));
    }

    #[test]
    fn a_line_at_the_bound_is_kept_and_one_past_it_is_drained() {
        let mut exact = Cursor::new(b"12345\n".to_vec());
        assert!(
            matches!(read_line_bounded(&mut exact, 5).unwrap(), Line::Text(b) if b == b"12345")
        );
        let mut over = Cursor::new(b"123456\nnext\n".to_vec());
        assert!(matches!(
            read_line_bounded(&mut over, 5).unwrap(),
            Line::TooLong
        ));
        // the newline was consumed: the next line is intact
        assert!(matches!(read_line_bounded(&mut over, 5).unwrap(), Line::Text(b) if b == b"next"));
        let mut no_newline = Cursor::new(b"123456".to_vec());
        assert!(matches!(
            read_line_bounded(&mut no_newline, 5).unwrap(),
            Line::TooLong
        ));
        assert!(matches!(
            read_line_bounded(&mut no_newline, 5).unwrap(),
            Line::Eof
        ));
    }

    #[test]
    fn an_oversized_line_is_drained_in_chunks() {
        // BufReader returns two-byte chunks, so the first fill has no newline and the drain loop runs
        let mut input = BufReader::with_capacity(2, Cursor::new(b"aaaa\nbb\n".to_vec()));
        assert!(matches!(
            read_line_bounded(&mut input, 3).unwrap(),
            Line::TooLong
        ));
        assert!(matches!(read_line_bounded(&mut input, 3).unwrap(), Line::Text(b) if b == b"bb"));
    }

    #[test]
    fn arguments_are_typed_bounded_and_named() {
        let schema = json!({
            "properties": {
                "n": {"type": "integer", "minimum": 0, "maximum": 10},
                "flag": {"type": "boolean"},
                "s": {"type": "string", "maxLength": 3},
                "mode": {"type": "string", "enum": ["a", "b"]}
            },
            "required": ["n"]
        });
        assert!(check_args(&schema, None).unwrap_err().contains("missing"));
        assert!(
            check_args(&schema, Some(&json!([])))
                .unwrap_err()
                .contains("object")
        );
        let v = check_args(&schema, Some(&json!({"n": "7", "flag": "true", "s": "ok"}))).unwrap();
        assert_eq!(v["n"], json!(7));
        assert_eq!(v["flag"], json!(true));
        assert!(
            check_args(&schema, Some(&json!({"n": -1})))
                .unwrap_err()
                .contains("between")
        );
        assert!(
            check_args(&schema, Some(&json!({"n": 11})))
                .unwrap_err()
                .contains("between")
        );
        assert!(
            check_args(&schema, Some(&json!({"n": 1.5})))
                .unwrap_err()
                .contains("whole number")
        );
        assert!(
            check_args(&schema, Some(&json!({"n": 1, "flag": "yes"})))
                .unwrap_err()
                .contains("true or false")
        );
        assert!(
            check_args(&schema, Some(&json!({"n": 1, "s": "toolong"})))
                .unwrap_err()
                .contains("too long")
        );
        assert!(
            check_args(&schema, Some(&json!({"n": 1, "s": "a\nb"})))
                .unwrap_err()
                .contains("too long")
        );
        assert!(
            check_args(&schema, Some(&json!({"n": 1, "x": 2})))
                .unwrap_err()
                .contains("unknown argument")
        );
        assert!(
            check_args(&schema, Some(&json!({"n": 1, "mode": "c"})))
                .unwrap_err()
                .contains("must be one of")
        );
        let v = check_args(&schema, Some(&json!({"n": 1, "mode": "b"}))).unwrap();
        assert_eq!(v["mode"], json!("b"));
        // a u64 past i64::MAX is clamped instead of wrapping negative
        let wide = json!({"properties": {"n": {"type": "integer", "minimum": 0}}});
        let v = check_args(&wide, Some(&json!({"n": u64::MAX}))).unwrap();
        assert_eq!(v["n"], json!(i64::MAX));
    }

    #[test]
    fn a_progress_line_is_parsed_and_malformed_ones_are_ignored() {
        assert_eq!(pull_progress(" 42%  123 / 456 MiB"), Some((42, 123, 456)));
        // the last line in the text wins, and a percentage above 100 is capped
        assert_eq!(
            pull_progress("1% 1 / 2 MiB\r99% 10 / 20 MiB\r"),
            Some((99, 10, 20))
        );
        assert_eq!(pull_progress("200% 1 / 2 MiB"), Some((100, 1, 2)));
        assert_eq!(pull_progress("nonsense"), None);
        assert_eq!(pull_progress("42% 123/456 MiB"), None);
        assert_eq!(pull_progress("42% 123 / 456 GiB"), None);
        assert_eq!(pull_progress("x% 1 / 2 MiB"), None);
        assert_eq!(
            pull_progress_bytes("1% 1 / 2 MiB"),
            Some((1, 1 << 20, 2 << 20))
        );
        assert_eq!(
            pull_progress_bytes("1% 18446744073709551615 / 1 MiB"),
            Some((1, u64::MAX, 1 << 20))
        );
    }
}

#[cfg(test)]
mod start_tests {
    use std::process::Command;
    use std::time::{Duration, Instant};

    use serde_json::json;

    use super::{Mcp, Options, StartJob, now};

    /// A start that returns "loading" and fails later (after the `wait_seconds` of the first call) must still be
    /// explained by `strata_status`, and its MCP log must be readable through `strata_logs` (S22-R012, R014).
    #[test]
    fn a_start_that_fails_after_the_wait_is_reported_by_status_and_logs() {
        let root = tempfile::tempdir().unwrap();
        let mcp = Mcp::new(Options {
            state_dir: root.path().to_owned(),
            models_dir: None,
            catalog: None,
        });
        let port = 12345u16;
        let log = root.path().join(format!("mcp-start-{port}.log"));
        std::fs::write(
            &log,
            "loading the model\nboom: this file cannot be loaded\n",
        )
        .unwrap();
        let child = Command::new("sh")
            .arg("-c")
            .arg("exit 3")
            .spawn()
            .expect("a shell to exit with 3");
        let pid = child.id();
        mcp.lock_starts().push(StartJob {
            port,
            model: "/models/x.gguf".to_owned(),
            pid,
            log: log.clone(),
            started_at: now(),
            child,
        });
        // the child is reaped the first time the status asks; wait until that is possible
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let exited = {
                let mut jobs = mcp.lock_starts();
                jobs.iter_mut()
                    .find(|j| j.pid == pid)
                    .is_some_and(|j| matches!(j.child.try_wait(), Ok(Some(_))))
            };
            if exited {
                break;
            }
            assert!(Instant::now() < deadline, "the shell did not exit");
            std::thread::sleep(Duration::from_millis(20));
        }
        let status = mcp
            .tool_status(&json!({"port": port, "hardware": false}))
            .unwrap();
        assert_eq!(status["starting"], json!([]));
        let failed = status["failed_starts"].as_array().expect("failed starts");
        assert_eq!(failed.len(), 1, "{status}");
        assert_eq!(failed[0]["exit"], "3");
        assert_eq!(failed[0]["last"], "boom: this file cannot be loaded");
        assert!(
            status["summary"]
                .as_str()
                .unwrap()
                .contains("the last start on port 12345 failed"),
            "{status}"
        );
        // the launch log does not exist, so the start's own log answers
        let logs = mcp.tool_logs(&json!({"port": port})).unwrap();
        assert_eq!(logs["log"], log.display().to_string());
        assert!(
            logs["lines"]
                .as_array()
                .unwrap()
                .iter()
                .any(|l| l.as_str() == Some("boom: this file cannot be loaded")),
            "{logs}"
        );
    }
}

#[cfg(test)]
mod worker_cap_tests {
    use super::{MAX_PENDING_CALLS, Workers};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    #[test]
    fn only_the_cap_of_tool_calls_runs_at_once() {
        let workers = Arc::new(Workers::default());
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        for _ in 0..MAX_PENDING_CALLS {
            let g = Arc::clone(&gate);
            assert!(workers.start(move || {
                let (open, ready) = &*g;
                let mut open = open.lock().unwrap();
                while !*open {
                    open = ready.wait(open).unwrap();
                }
            }));
        }
        // the ninth call is refused instead of starting another (possibly model-loading) thread
        assert!(!workers.start(|| {}));
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        workers.wait(Duration::from_secs(5));
    }
}
