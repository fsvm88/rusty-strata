//! `strata monitor`: the terminal monitor of a running server (spec S14-R016..R018). Seven views read from
//! `/metrics`, `/v1/status`, `/api/requests`, `/slots` and `/metrics?format=prometheus`; the TUI renders them with
//! ratatui, `--once`/a non-terminal stdin prints one snapshot as plain text or JSON. Read-only: nothing is sent to the
//! server, and the API key is never printed.

use std::io::IsTerminal;
use std::time::Duration;

use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind};
use ratatui::crossterm::execute;
use ratatui::crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Paragraph};
use serde_json::Value;

/// The seven views (S14-R016).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// Model, context, live state and the totals.
    Overview,
    /// The live counters (`/metrics.live` + `/v1/status`).
    Live,
    /// The recent-request ring of `/metrics`.
    Requests,
    /// The monitor records of `/api/requests` (S15-R007).
    Records,
    /// The slot list of `/slots`.
    Slots,
    /// The Prometheus text.
    Metrics,
    /// The connection and the key map.
    Server,
}

impl View {
    /// Every view, in order (the number keys 1..7).
    pub const ALL: [View; 7] = [
        View::Overview,
        View::Live,
        View::Requests,
        View::Records,
        View::Slots,
        View::Metrics,
        View::Server,
    ];

    /// The view's title, as the list shows it.
    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            View::Overview => "Overview",
            View::Live => "Live",
            View::Requests => "Requests",
            View::Records => "Records",
            View::Slots => "Slots",
            View::Metrics => "Metrics",
            View::Server => "Server",
        }
    }

    /// The next view (`Tab`).
    #[must_use]
    pub fn next(self) -> Self {
        let i = Self::ALL.iter().position(|&v| v == self).unwrap_or(0);
        Self::ALL[(i + 1) % Self::ALL.len()]
    }

    /// The previous view (`BackTab`).
    #[must_use]
    pub fn previous(self) -> Self {
        let i = Self::ALL.iter().position(|&v| v == self).unwrap_or(0);
        Self::ALL[(i + Self::ALL.len() - 1) % Self::ALL.len()]
    }

    /// The view of a `--view` number (1..=7).
    ///
    /// # Errors
    /// The plain sentence for a number outside the range (S14-R011).
    pub fn parse(n: usize) -> Result<Self, String> {
        Self::ALL
            .get(n.wrapping_sub(1))
            .copied()
            .ok_or_else(|| format!("--view {n}: the monitor has views 1 to 7"))
    }
}

/// One fetched snapshot of the server (S14-R016/R017). `requests`, `slots` and `prometheus` are `None` when the
/// endpoint answered 404 (the monitor records need `server.api_monitor`).
#[derive(Clone, Debug)]
pub struct Snapshot {
    /// `GET /metrics` (JSON).
    pub metrics: Value,
    /// `GET /v1/status`.
    pub status: Value,
    /// `GET /api/requests` (404 = `None`).
    pub requests: Option<Value>,
    /// `GET /slots` (404 = `None`).
    pub slots: Option<Value>,
    /// `GET /metrics?format=prometheus` (404 = `None`).
    pub prometheus: Option<String>,
}

/// The HTTP client of the monitor: one agent, the base URL and the optional API key.
pub struct Client {
    agent: ureq::Agent,
    base: String,
    key: Option<String>,
}

impl Client {
    /// A client for `base` (e.g. `http://127.0.0.1:8080`), sending `Authorization: Bearer <key>` when a key is given.
    #[must_use]
    pub fn new(base: &str, key: Option<String>) -> Self {
        Self {
            agent: ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(5)))
                .build()
                .into(),
            base: base.trim_end_matches('/').to_string(),
            key,
        }
    }

    /// `GET path`, 404 = `Ok(None)`, any other non-2xx a plain sentence (S14-R011).
    fn get(&self, path: &str) -> Result<Option<ureq::Body>, String> {
        let url = format!("{}{path}", self.base);
        let mut req = self.agent.get(&url);
        if let Some(key) = &self.key {
            req = req.header("authorization", format!("Bearer {key}"));
        }
        match req.call() {
            Ok(res) => Ok(Some(res.into_body())),
            Err(ureq::Error::StatusCode(404)) => Ok(None),
            Err(ureq::Error::StatusCode(code)) => Err(format!("GET {url} answered HTTP {code}")),
            Err(e) => Err(format!("GET {url} failed: {e}")),
        }
    }

    fn get_json(&self, path: &str) -> Result<Option<Value>, String> {
        match self.get(path)? {
            None => Ok(None),
            Some(mut body) => {
                let text = crate::http::read_body(&mut body, &format!("GET {}{path}", self.base))?;
                let v = serde_json::from_str(&text)
                    .map_err(|e| format!("GET {}{path}: unparsable JSON: {e}", self.base))?;
                Ok(Some(v))
            }
        }
    }

    /// Fetches one snapshot (S14-R017): `/metrics` and `/v1/status` must answer; `/api/requests`, `/slots` and the
    /// Prometheus text are optional (404 = absent).
    ///
    /// # Errors
    /// A plain sentence for a connection failure, a non-2xx (a 401 is named) or an unparsable body.
    pub fn snapshot(&self) -> Result<Snapshot, String> {
        let metrics = self
            .get_json("/metrics")?
            .ok_or_else(|| format!("GET {}/metrics: no body", self.base))?;
        let status = self
            .get_json("/v1/status")?
            .ok_or_else(|| format!("GET {}/v1/status: no body", self.base))?;
        let requests = self.get_json("/api/requests")?;
        let slots = self.get_json("/slots")?;
        let prometheus = match self.get("/metrics?format=prometheus")? {
            None => None,
            Some(mut body) => Some(crate::http::read_body(
                &mut body,
                &format!("GET {}/metrics?format=prometheus", self.base),
            )?),
        };
        Ok(Snapshot {
            metrics,
            status,
            requests,
            slots,
            prometheus,
        })
    }
}

/// A number from a JSON value, `0` when absent (a view never panics on a missing field).
fn num(v: &Value, path: &[&str]) -> f64 {
    let mut cur = v;
    for p in path {
        cur = &cur[*p];
    }
    cur.as_f64().unwrap_or(0.0)
}

/// A `u64` from a JSON value, `0` when absent.
fn count(v: &Value, path: &[&str]) -> u64 {
    num(v, path).round() as u64
}

/// A string from a JSON value, `-` when absent.
fn text(v: &Value, path: &[&str]) -> String {
    let mut cur = v;
    for p in path {
        cur = &cur[*p];
    }
    match cur {
        Value::String(s) => s.clone(),
        Value::Null | Value::Object(_) | Value::Array(_) => "-".into(),
        other => other.to_string(),
    }
}

/// Round to one decimal, as the server reports its rates.
fn one(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Renders one view as ratatui lines (S14-R016). `url` and `interval_s` are shown in the Server view; the key itself
/// is never rendered, only whether one is presented.
#[must_use]
pub fn render(
    view: View,
    snap: &Snapshot,
    url: &str,
    key: bool,
    interval_s: u64,
) -> Vec<Line<'static>> {
    let m = &snap.metrics;
    let s = &snap.status;
    match view {
        View::Overview => vec![
            line(format!("model        {}", text(m, &["engine", "model"]))),
            line(format!(
                "context      {} tokens",
                count(m, &["engine", "max_context"])
            )),
            line(format!("state        {}", text(m, &["live", "state"]))),
            Line::default(),
            line(format!(
                "requests     {}",
                count(m, &["totals", "requests"])
            )),
            line(format!(
                "prompt       {} tokens in {} ms",
                count(m, &["totals", "prompt_tokens"]),
                count(m, &["totals", "prompt_ms"])
            )),
            line(format!(
                "output       {} tokens in {} ms ({:.1} tok/s)",
                count(m, &["totals", "output_tokens"]),
                count(m, &["totals", "decode_ms"]),
                if num(m, &["totals", "decode_ms"]) > 0.0 {
                    num(m, &["totals", "output_tokens"]) * 1000.0 / num(m, &["totals", "decode_ms"])
                } else {
                    0.0
                }
            )),
            line(format!(
                "reused       {} prompt tokens (prefix cache)",
                count(m, &["totals", "reused"])
            )),
        ],
        View::Live => vec![
            line(format!(
                "running      {}   queued {}",
                count(m, &["live", "running"]),
                count(m, &["live", "queued"])
            )),
            line(format!(
                "prompt       {} tokens ({} read)",
                count(m, &["live", "prompt_tokens"]),
                count(m, &["live", "prompt_read"])
            )),
            line(format!(
                "generated    {} tokens",
                count(m, &["live", "generated"])
            )),
            line(format!(
                "tok/s        live {:.1}   prefill mean {:.1}",
                one(num(m, &["live", "tok_s"])),
                one(num(m, &["live", "prefill_tok_s_mean"]))
            )),
            Line::default(),
            line(format!(
                "in flight    {} (requests {}, state {})",
                count(s, &["activity", "in_flight"]),
                count(s, &["activity", "requests"]),
                text(s, &["state"])
            )),
            line(format!(
                "status       busy {}   elapsed {} s   tokens/s {}",
                s["busy"],
                one(num(s, &["elapsed_s"])),
                one(num(s, &["tokens_per_s"]))
            )),
        ],
        View::Requests => {
            let mut out = vec![line(format!(
                "{:>6}  {:<28} {:<12} {:>5} {:>5} {:>7} {:>7} {:>7}",
                "id", "path", "state", "in", "out", "ttft", "tok/s", "wall"
            ))];
            let reqs = m["requests"].as_array().cloned().unwrap_or_default();
            if reqs.is_empty() {
                out.push(line("(no finished requests yet)".into()));
            }
            for r in reqs.iter().take(12) {
                out.push(line(format!(
                    "{:>6}  {:<28} {:<12} {:>5} {:>5} {:>6}ms {:>7} {:>6}s",
                    count(r, &["id"]),
                    text(r, &["path"]),
                    text(r, &["state"]),
                    count(r, &["prompt_tokens"]),
                    count(r, &["output_tokens"]),
                    count(r, &["ttft_ms"]),
                    one(num(r, &["decode_tok_s"])),
                    one(num(r, &["wallclock_s"]))
                )));
            }
            out
        }
        View::Records => match &snap.requests {
            None => vec![line(
                "(the monitor records are off: set server.api_monitor=true and restart the server)"
                    .into(),
            )],
            Some(v) => {
                let mut out = vec![line(format!(
                    "{:>6}  {:<28} {:<12} {:>8} {:>8} {:>5} {:>6} {:>6}",
                    "id", "path", "state", "queue", "wall", "http", "in", "out"
                ))];
                let recs = v.as_array().cloned().unwrap_or_default();
                if recs.is_empty() {
                    out.push(line("(no requests recorded yet)".into()));
                }
                for r in recs.iter().take(12) {
                    out.push(line(format!(
                        "{:>6}  {:<28} {:<12} {:>7}s {:>7}s {:>5} {:>6} {:>6}{}",
                        count(r, &["id"]),
                        text(r, &["path"]),
                        text(r, &["state"]),
                        one(num(r, &["queue_s"])),
                        one(num(r, &["wallclock_s"])),
                        count(r, &["http_status"]),
                        count(r, &["usage", "prompt_tokens"]),
                        count(r, &["usage", "completion_tokens"]),
                        match r["error"].as_str() {
                            Some(e) => format!("  {}", e.lines().next().unwrap_or("")),
                            None => String::new(),
                        }
                    )));
                }
                out
            }
        },
        View::Slots => match &snap.slots {
            None => vec![line("(the server answered no slot list)".into())],
            Some(v) => {
                let slots = v.as_array().cloned().unwrap_or_default();
                let mut out = vec![line(format!(
                    "{:>6}  {:<12} {:<28} {:>8}",
                    "id", "state", "model", "context"
                ))];
                if slots.is_empty() {
                    out.push(line("(no slots)".into()));
                }
                for a in slots.iter().take(12) {
                    out.push(line(format!(
                        "{:>6}  {:<12} {:<28} {:>8}",
                        count(a, &["id"]),
                        text(a, &["state"]),
                        text(a, &["model"]),
                        count(a, &["context"])
                    )));
                }
                out
            }
        },
        View::Metrics => match &snap.prometheus {
            None => vec![line("(the server answered no Prometheus text)".into())],
            Some(body) => body
                .lines()
                .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
                .take(256)
                .map(|l| line(l.to_string()))
                .collect(),
        },
        View::Server => vec![
            line(format!("url          {url}")),
            line(format!("model        {}", text(m, &["engine", "model"]))),
            line(format!(
                "context      {} tokens",
                count(m, &["engine", "max_context"])
            )),
            line(format!(
                "api key      {}",
                if key { "presented (not shown)" } else { "none" }
            )),
            line(format!("refresh      every {interval_s} s")),
            Line::default(),
            line("keys         q quit  1-7/Tab view  r refresh  Up/Down scroll".into()),
        ],
    }
}

/// One plain text line (the once mode and the TUI share the renderer).
fn line(s: String) -> Line<'static> {
    Line::from(Span::raw(s))
}

/// The plain-text render of one view (S14-R017): `--once`, a non-terminal stdout, or a test.
#[must_use]
pub fn render_text(view: View, snap: &Snapshot, url: &str, key: bool, interval_s: u64) -> String {
    let title = format!("strata monitor - {} ({url})", view.title());
    let mut out = vec![title];
    for l in render(view, snap, url, key, interval_s) {
        out.push(l.to_string());
    }
    out.join("\n")
}

/// What the monitor run should do (parsed from the command's arguments in `main.rs`; tested here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// The view to show (1..=7).
    pub view: View,
    /// Refresh interval in seconds (at least 1).
    pub interval_s: u64,
    /// Print one snapshot and exit.
    pub once: bool,
    /// Print one snapshot as JSON and exit.
    pub json: bool,
}

impl Options {
    /// Checks `--interval` (S14-R017: at least 1 second).
    ///
    /// # Errors
    /// The plain sentence for an interval below 1.
    pub fn new(view: View, interval_s: u64, once: bool, json: bool) -> Result<Self, String> {
        if interval_s < 1 {
            return Err("--interval 0: the monitor refreshes at least once per second".into());
        }
        Ok(Self {
            view,
            interval_s,
            once,
            json,
        })
    }
}

/// Runs the monitor: one snapshot when `once`, `json` or a non-terminal stdout; the TUI otherwise (S14-R017).
///
/// # Errors
/// The fetch or terminal errors as plain sentences (exit 1 in `main.rs`).
pub fn run(client: &Client, url: &str, key: bool, opts: Options) -> Result<(), String> {
    let snap = client.snapshot()?;
    if opts.once || opts.json || !std::io::stdout().is_terminal() {
        if opts.json {
            let v = serde_json::json!({
                "metrics": snap.metrics,
                "status": snap.status,
                "requests": snap.requests,
                "slots": snap.slots,
                "prometheus": snap.prometheus,
            });
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
        } else {
            println!(
                "{}",
                render_text(opts.view, &snap, url, key, opts.interval_s)
            );
        }
        return Ok(());
    }
    tui(client, url, key, opts, snap)
}

/// What one key press asks the interactive loop to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyAction {
    /// Nothing beyond the view/scroll update `apply_key` already made.
    Continue,
    /// Fetch a fresh snapshot now.
    Refresh,
    /// Leave the alternate screen.
    Quit,
}

/// Applies one key press to the monitor's state (`q`/Esc quits, 1-7 picks a view, Tab/BackTab cycles, Up/Down scroll,
/// `r` refreshes). Factored out of the terminal loop so the state machine is testable without a terminal.
fn apply_key(view: &mut View, scroll: &mut u16, code: KeyCode) -> Result<KeyAction, String> {
    match code {
        KeyCode::Char('q') | KeyCode::Esc => return Ok(KeyAction::Quit),
        KeyCode::Char(c @ '1'..='7') => {
            *view = View::parse(c as usize - '0' as usize)?;
            *scroll = 0;
        }
        KeyCode::Tab => {
            *view = view.next();
            *scroll = 0;
        }
        KeyCode::BackTab => {
            *view = view.previous();
            *scroll = 0;
        }
        KeyCode::Up => *scroll = scroll.saturating_sub(1),
        KeyCode::Down => *scroll = scroll.saturating_add(1),
        KeyCode::Char('r') => return Ok(KeyAction::Refresh),
        _ => {}
    }
    Ok(KeyAction::Continue)
}

/// The interactive loop (S14-R016): alternate screen, keys, a refresh every `interval_s` seconds.
fn tui(
    client: &Client,
    url: &str,
    key: bool,
    opts: Options,
    mut snap: Snapshot,
) -> Result<(), String> {
    let mut view = opts.view;
    let mut scroll = 0u16;
    let mut stdio = std::io::stdout();
    enable_raw_mode().map_err(|e| format!("terminal: {e}"))?;
    execute!(stdio, EnterAlternateScreen).map_err(|e| {
        let _ = disable_raw_mode();
        format!("terminal: {e}")
    })?;
    let backend = CrosstermBackend::new(stdio);
    let mut term = Terminal::new(backend).map_err(|e| {
        let _ = disable_raw_mode();
        format!("terminal: {e}")
    })?;
    let res = (|| -> Result<(), String> {
        let mut last = std::time::Instant::now();
        loop {
            term.draw(|f| {
                let area = f.area();
                let chunks =
                    Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).split(area);
                let mut tabs = String::new();
                for (i, v) in View::ALL.iter().enumerate() {
                    let mark = if *v == view { ">" } else { " " };
                    tabs.push_str(&format!("{mark}{} {} ", i + 1, v.title()));
                }
                f.render_widget(
                    Paragraph::new(tabs).style(Style::default().fg(Color::Cyan)),
                    chunks[0],
                );
                let body =
                    Paragraph::new(Text::from(render(view, &snap, url, key, opts.interval_s)))
                        .block(
                            Block::default()
                                .borders(Borders::ALL)
                                .title(format!(" strata monitor - {} ", view.title())),
                        )
                        .scroll((scroll, 0));
                f.render_widget(body, chunks[1]);
            })
            .map_err(|e| format!("terminal: {e}"))?;
            if event::poll(Duration::from_millis(200)).map_err(|e| format!("terminal: {e}"))?
                && let Event::Key(k) = event::read().map_err(|e| format!("terminal: {e}"))?
                && k.kind == KeyEventKind::Press
            {
                match apply_key(&mut view, &mut scroll, k.code)? {
                    KeyAction::Quit => return Ok(()),
                    KeyAction::Refresh => snap = client.snapshot()?,
                    KeyAction::Continue => {}
                }
            }
            if last.elapsed().as_secs() >= opts.interval_s {
                snap = client.snapshot()?;
                last = std::time::Instant::now();
            }
        }
    })();
    let _ = disable_raw_mode();
    let _ = execute!(term.backend_mut(), LeaveAlternateScreen);
    let _ = term.show_cursor();
    res
}

/// A snapshot from JSON bodies, for tests and callers building one from a capture.
#[must_use]
pub fn snapshot_from(
    metrics: Value,
    status: Value,
    requests: Option<Value>,
    slots: Option<Value>,
    prometheus: Option<String>,
) -> Snapshot {
    Snapshot {
        metrics,
        status,
        requests,
        slots,
        prometheus,
    }
}

/// The line style the tests use to look for a value (exposed so a test does not repeat it).
#[must_use]
pub fn bold() -> Style {
    Style::default().add_modifier(Modifier::BOLD)
}

#[cfg(test)]
mod key_tests {
    use ratatui::crossterm::event::KeyCode;

    use super::{KeyAction, View, apply_key};

    #[test]
    fn quit_keys_and_the_refresh_key_are_the_actions() {
        let (mut view, mut scroll) = (View::Overview, 3u16);
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Char('q')).unwrap(),
            KeyAction::Quit
        );
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Esc).unwrap(),
            KeyAction::Quit
        );
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Char('r')).unwrap(),
            KeyAction::Refresh
        );
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Char('x')).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(scroll, 3, "an unhandled key leaves the scroll alone");
    }

    #[test]
    fn number_tab_and_arrow_keys_move_the_view_and_the_scroll() {
        let (mut view, mut scroll) = (View::Overview, 0u16);
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Char('4')).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(view, View::ALL[3]);
        assert_eq!(scroll, 0);
        scroll = 7;
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Char('2')).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(view, View::ALL[1]);
        assert_eq!(scroll, 0, "a view change resets the scroll");
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Tab).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(view, View::ALL[2]);
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::BackTab).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(view, View::ALL[1]);
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Down).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(scroll, 1);
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Up).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(scroll, 0);
        // no underflow at the top
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Up).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(scroll, 0);
        // wrapping
        view = View::ALL[6];
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::Tab).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(view, View::ALL[0]);
        assert_eq!(
            apply_key(&mut view, &mut scroll, KeyCode::BackTab).unwrap(),
            KeyAction::Continue
        );
        assert_eq!(view, View::ALL[6]);
    }
}
