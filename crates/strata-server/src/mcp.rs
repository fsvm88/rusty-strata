//! MCP client hub (spec S12g): stdio and Streamable HTTP servers, their tools, calls and status.
//!
//! A [`Hub`] is built from [`McpSettings`] and starts every server in the background. Tools are offered to the model
//! as `<server>__<tool>`; [`Hub::call`] routes a call back to its server and returns text, with failures rendered as
//! `error: ...` results instead of failing the request. The chat tool loop and `GET /mcp` live in `lib.rs` (stage 2),
//! over this hub.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, PoisonError};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use strata_config::mcp::McpServerCfg;
use strata_config::{Config, ConfigError, Secret};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader as AsyncBufReader};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout};
use tokio::sync::Mutex as AsyncMutex;
use tokio::sync::oneshot;

/// The MCP revision Strata asks for; a server's answer is used as given.
pub const PROTOCOL: &str = "2025-06-18";

/// Longest line accepted from a server (stdio stdout/stderr and HTTP event streams). A longer line is cut off and
/// treated like any other line that does not parse as JSON, so a server that prints a huge line cannot exhaust memory.
pub const MAX_LINE_BYTES: usize = 8 * 1024 * 1024;

/// Most `tools/list` pages a server may send.
const MAX_PAGES: usize = 100;
/// Stderr lines kept for an error message.
const MAX_STDERR_LINES: usize = 40;
/// Characters of the last stderr line quoted in an error.
const STDERR_TAIL_CHARS: usize = 300;
/// Bound on one stdin write: a child that stops draining its pipe must not hold the FIFO forever.
const STDIO_WRITE_TIMEOUT: Duration = Duration::from_secs(10);
/// A server that failed to start is retried at most this often.
const RESTART_BACKOFF: Duration = Duration::from_secs(10);
/// Poll interval for cancellation and deadlines.
const POLL: Duration = Duration::from_millis(50);

fn lock<T>(m: &StdMutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A server specification for the hub: the transport and its settings.
#[derive(Clone, Debug)]
pub struct ServerSpec {
    /// Name used in route names and status.
    pub name: String,
    /// How to reach the server.
    pub transport: TransportSpec,
}

/// The transport of one server.
#[derive(Clone, Debug)]
pub enum TransportSpec {
    /// A program Strata starts; newline-delimited JSON-RPC on stdin/stdout.
    Stdio {
        /// Program to run (resolved on `PATH`).
        command: String,
        /// Program arguments.
        args: Vec<String>,
        /// Extra environment variables; values are redacted from `Debug`.
        env: Vec<(String, Secret)>,
        /// Working directory.
        cwd: Option<PathBuf>,
    },
    /// Streamable HTTP: JSON-RPC messages POSTed to `url`.
    Http {
        /// Endpoint (http or https).
        url: String,
        /// Extra headers; values are redacted from `Debug`.
        headers: Vec<(String, Secret)>,
    },
}

impl TransportSpec {
    /// `"stdio"` or `"http"`, as the status reports it.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Stdio { .. } => "stdio",
            Self::Http { .. } => "http",
        }
    }
}

impl ServerSpec {
    /// A stdio server.
    #[must_use]
    pub fn stdio(name: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            transport: TransportSpec::Stdio {
                command: command.into(),
                args: Vec::new(),
                env: Vec::new(),
                cwd: None,
            },
        }
    }

    /// An HTTP server.
    #[must_use]
    pub fn http(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            transport: TransportSpec::Http {
                url: url.into(),
                headers: Vec::new(),
            },
        }
    }

    /// Adds program arguments (stdio).
    #[must_use]
    pub fn with_args<S: Into<String>>(mut self, args: impl IntoIterator<Item = S>) -> Self {
        if let TransportSpec::Stdio { args: a, .. } = &mut self.transport {
            a.extend(args.into_iter().map(Into::into));
        }
        self
    }

    /// Adds an environment variable (stdio); configured values win over the process environment.
    #[must_use]
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        if let TransportSpec::Stdio { env, .. } = &mut self.transport {
            env.push((key.into(), Secret::new(value)));
        }
        self
    }
}

/// The hub settings, after config defaults and the `--mcp-config` file are applied.
#[derive(Clone, Debug)]
pub struct McpSettings {
    /// `tools/call` deadline.
    pub timeout: Duration,
    /// `initialize` and each `tools/list` page deadline.
    pub start_timeout: Duration,
    /// Cap on a tool result in Unicode code points.
    pub max_result_chars: usize,
    /// Tool-executing chat rounds.
    pub max_rounds: usize,
    /// Servers to start.
    pub servers: Vec<ServerSpec>,
}

impl Default for McpSettings {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(60),
            start_timeout: Duration::from_secs(120),
            max_result_chars: 20_000,
            max_rounds: 8,
            servers: Vec::new(),
        }
    }
}

/// The longest MCP deadline (one year). A config value above this is clamped: `Instant + Duration::MAX` panics, so a
/// large-but-finite `mcp.timeout_s` could otherwise take the server down on the first tool call.
const MAX_TIMEOUT: Duration = Duration::from_secs(365 * 24 * 60 * 60);

fn duration(seconds: f64) -> Duration {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Duration::ZERO;
    }
    Duration::try_from_secs_f64(seconds)
        .unwrap_or(MAX_TIMEOUT)
        .min(MAX_TIMEOUT)
}

/// The instant `timeout` from now, saturated at [`MAX_TIMEOUT`] so no caller can overflow an `Instant` (a panic).
fn deadline_in(timeout: Duration) -> Instant {
    Instant::now()
        .checked_add(timeout)
        .unwrap_or_else(|| Instant::now() + MAX_TIMEOUT)
}

impl McpSettings {
    /// Builds the settings from a validated config and the optional `--mcp-config` file (spec S12g-R003).
    ///
    /// # Errors
    /// [`ConfigError`] for a bad server table or file; the message names the key or path.
    pub fn from_config(cfg: &Config, mcp_config: Option<&Path>) -> Result<Self, ConfigError> {
        let resolved = cfg.mcp.resolved(mcp_config)?;
        let mut servers = Vec::with_capacity(resolved.servers.len());
        for (name, server) in resolved.servers {
            servers.push(server_spec(name, &server)?);
        }
        Ok(Self {
            timeout: duration(resolved.timeout_s),
            start_timeout: duration(resolved.start_timeout_s),
            max_result_chars: usize::try_from(resolved.max_result_chars).unwrap_or(usize::MAX),
            max_rounds: usize::try_from(resolved.max_rounds).unwrap_or(usize::MAX),
            servers,
        })
    }
}

fn server_spec(name: String, server: &McpServerCfg) -> Result<ServerSpec, ConfigError> {
    let transport = match (&server.command, &server.url) {
        (_, Some(url)) => TransportSpec::Http {
            url: url.clone(),
            headers: server
                .headers
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        },
        (Some(command), None) => TransportSpec::Stdio {
            command: command.clone(),
            args: server.args.clone(),
            env: server
                .env
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            cwd: server.cwd.as_ref().map(PathBuf::from),
        },
        (None, None) => {
            return Err(ConfigError::Invalid(format!(
                "mcp.servers.{name}: needs command or url"
            )));
        }
    };
    Ok(ServerSpec { name, transport })
}

/// One tool as the hub offers it.
#[derive(Clone, Debug, PartialEq)]
pub struct McpTool {
    /// Route name (`<server>__<tool>`, cleaned and made unique).
    pub route: String,
    /// Configured server name.
    pub server: String,
    /// The tool's own name.
    pub tool: String,
    /// Description, or the title when there is no description.
    pub description: String,
    /// The input schema, or an empty object schema when the server sent none.
    pub input_schema: Value,
}

impl McpTool {
    /// The chat-template shape: the function object the template's `tools` list holds (spec S12g-R011).
    #[must_use]
    pub fn template(&self) -> Value {
        json!({
            "name": self.route,
            "description": self.description,
            "parameters": self.input_schema,
        })
    }

    /// The OpenAI function-tool shape (`{"type": "function", "function": ...}`, spec S12g-R011).
    #[must_use]
    pub fn openai(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.route,
                "description": self.description,
                "parameters": self.input_schema,
            },
        })
    }
}

/// The result of one [`Hub::call`], in the shape of spec S12g-R013 (`is_error` is the inverse of its `ok`).
#[derive(Clone, Debug, PartialEq)]
pub struct CallResult {
    /// Text the model reads (capped, with the truncation note).
    pub text: String,
    /// True for a tool's own `isError`, a timeout, a crash, an unreachable server or an unknown route.
    pub is_error: bool,
    /// Full text length in Unicode code points, before truncation.
    pub chars: usize,
    /// Whether the text was capped.
    pub truncated: bool,
    /// Elapsed time in whole milliseconds.
    pub ms: u64,
    /// Server name, or `None` when the route is unknown.
    pub server: Option<String>,
    /// Raw tool name (the route name when the route is unknown).
    pub tool: String,
}

/// Why a call did not produce a result.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpError {
    /// The chat was stopped while the call ran; never turned into an `error:` result.
    #[error("stopped")]
    Cancelled,
    /// The server answered with a JSON-RPC error.
    #[error("{message} (code {code})")]
    Rpc {
        /// JSON-RPC error code.
        code: i64,
        /// JSON-RPC error message.
        message: String,
    },
    /// A transport, timeout or protocol failure.
    #[error("{0}")]
    Message(String),
}

/// A server's lifecycle state (spec S12g-R005).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Created, not started.
    Idle,
    /// `initialize`/`tools/list` in progress.
    Starting,
    /// Tools listed.
    Ready,
    /// The start failed.
    Failed,
    /// Was ready or starting and its transport ended.
    Stopped,
}

impl Status {
    /// The spelling the status JSON uses.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Failed => "failed",
            Self::Stopped => "stopped",
        }
    }
}

#[derive(Clone, Debug)]
struct RawTool {
    name: String,
    description: String,
    title: Option<String>,
    input_schema: Value,
}

#[derive(Clone, Debug)]
struct ServerState {
    status: Status,
    error: Option<String>,
    info: Value,
    tools: Vec<RawTool>,
    last_start: Option<Instant>,
}

impl Default for ServerState {
    fn default() -> Self {
        Self {
            status: Status::Idle,
            error: None,
            info: json!({}),
            tools: Vec::new(),
            last_start: None,
        }
    }
}

struct Server {
    spec: ServerSpec,
    settings: Arc<McpSettings>,
    state: StdMutex<ServerState>,
    /// Holding this lock serializes start/call/close; the transport lives in it.
    op: AsyncMutex<Option<Transport>>,
}

impl Server {
    fn new(spec: ServerSpec, settings: Arc<McpSettings>) -> Self {
        Self {
            spec,
            settings,
            state: StdMutex::new(ServerState::default()),
            op: AsyncMutex::new(None),
        }
    }

    fn state(&self) -> ServerState {
        lock(&self.state).clone()
    }

    fn status(&self) -> Status {
        lock(&self.state).status
    }

    fn tools(&self) -> Vec<RawTool> {
        lock(&self.state).tools.clone()
    }

    fn mark_starting(&self) {
        let mut st = lock(&self.state);
        st.status = Status::Starting;
        st.error = None;
        st.last_start = Some(Instant::now());
    }

    fn fail(&self, error: &str) {
        let mut st = lock(&self.state);
        st.status = Status::Failed;
        st.error = Some(error.to_owned());
        st.tools.clear();
    }

    async fn start(&self) {
        let mut slot = self.op.lock().await;
        let _ = self.start_locked(&mut slot).await;
    }

    async fn start_locked(&self, slot: &mut Option<Transport>) -> Result<(), String> {
        if let Some(old) = slot.take() {
            old.close().await;
        }
        {
            let mut st = lock(&self.state);
            st.status = Status::Starting;
            st.error = None;
            st.tools.clear();
            st.last_start = Some(Instant::now());
        }
        let mut transport = match self.make_transport() {
            Ok(t) => t,
            Err(e) => {
                self.fail(&e);
                tracing::warn!(target: "strata::mcp", server = %self.spec.name, error = %e,
                    "MCP server did not start; its tools are left out");
                return Err(e);
            }
        };
        match handshake(&mut transport, self.settings.start_timeout).await {
            Ok((info, tools)) => {
                let count = tools.len();
                let names = tools
                    .iter()
                    .take(8)
                    .map(|t| t.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                *slot = Some(transport);
                {
                    let mut st = lock(&self.state);
                    st.status = Status::Ready;
                    st.error = None;
                    st.info = info;
                    st.tools = tools;
                }
                if names.is_empty() {
                    tracing::info!(target: "strata::mcp", server = %self.spec.name, tools = count,
                        "MCP server ready");
                } else {
                    tracing::info!(target: "strata::mcp", server = %self.spec.name, tools = count,
                        "MCP server ready ({names})");
                }
                Ok(())
            }
            Err(e) => {
                transport.close().await;
                let msg = e.to_string();
                self.fail(&msg);
                tracing::warn!(target: "strata::mcp", server = %self.spec.name, error = %msg,
                    "MCP server did not start; its tools are left out");
                Err(msg)
            }
        }
    }

    fn make_transport(&self) -> Result<Transport, String> {
        match &self.spec.transport {
            TransportSpec::Stdio {
                command,
                args,
                env,
                cwd,
            } => StdioTransport::spawn(command, args, env, cwd.as_deref()).map(Transport::Stdio),
            TransportSpec::Http { url, headers } => {
                Ok(Transport::Http(HttpTransport::new(url, headers)))
            }
        }
    }

    async fn call(
        &self,
        tool: &str,
        arguments: Value,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, McpError> {
        let mut slot = self.op.lock().await;
        if !slot.as_ref().is_some_and(Transport::alive) {
            let st = self.state();
            if st.status == Status::Failed
                && st.last_start.is_some_and(|t| t.elapsed() < RESTART_BACKOFF)
            {
                let why = st.error.unwrap_or_else(|| "it stopped".into());
                return Err(McpError::Message(format!(
                    "the server is not running ({why})"
                )));
            }
            tracing::info!(target: "strata::mcp", server = %self.spec.name,
                "MCP server had stopped; starting it again");
            self.start_locked(&mut slot).await.map_err(|e| {
                McpError::Message(format!("the server could not be started again: {e}"))
            })?;
        }
        let Some(transport) = slot.as_ref() else {
            return Err(McpError::Message("the server is not running".into()));
        };
        let params = json!({"name": tool, "arguments": arguments});
        match transport
            .request("tools/call", params, self.settings.timeout, cancel)
            .await
        {
            Ok(result) => Ok(result),
            Err(McpError::Cancelled) => Err(McpError::Cancelled),
            Err(e) => {
                if !transport.alive() {
                    let mut st = lock(&self.state);
                    st.status = Status::Stopped;
                    st.error = Some(e.to_string());
                }
                Err(e)
            }
        }
    }

    async fn close(&self) {
        let mut slot = self.op.lock().await;
        if let Some(transport) = slot.take() {
            transport.close().await;
        }
        let mut st = lock(&self.state);
        if matches!(st.status, Status::Ready | Status::Starting) {
            st.status = Status::Stopped;
        }
    }
}

struct Route {
    server: Arc<Server>,
    route: String,
    tool: RawTool,
}

/// Every configured server and the merged, namespaced tool list the model sees.
pub struct Hub {
    settings: Arc<McpSettings>,
    servers: Vec<Arc<Server>>,
}

impl std::fmt::Debug for Hub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hub")
            .field("servers", &self.servers.len())
            .finish_non_exhaustive()
    }
}

impl Hub {
    /// Creates the hub and starts every server concurrently in the background.
    ///
    /// Must be called inside a Tokio runtime.
    #[must_use]
    pub fn start(settings: McpSettings) -> Self {
        let settings = Arc::new(settings);
        let servers: Vec<Arc<Server>> = settings
            .servers
            .iter()
            .map(|spec| Arc::new(Server::new(spec.clone(), Arc::clone(&settings))))
            .collect();
        for server in &servers {
            server.mark_starting();
            let server = Arc::clone(server);
            tokio::spawn(async move { server.start().await });
        }
        Self { settings, servers }
    }

    /// The configured limit on executed tool rounds (spec S12g-R015).
    #[must_use]
    pub fn max_rounds(&self) -> usize {
        self.settings.max_rounds
    }

    /// Waits (at most `timeout` in total) for servers that are still starting.
    pub async fn wait_ready(&self, timeout: Duration) {
        let deadline = deadline_in(timeout);
        loop {
            if self.servers.iter().all(|s| s.status() != Status::Starting) {
                return;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            tokio::time::sleep(left.min(Duration::from_millis(20))).await;
        }
    }

    fn routes(&self) -> Vec<Route> {
        let mut out: Vec<Route> = Vec::new();
        let mut names: HashSet<String> = HashSet::new();
        for server in &self.servers {
            let status = server.status();
            if status != Status::Ready && status != Status::Stopped {
                continue;
            }
            let mut seen: HashSet<String> = HashSet::new();
            for tool in server.tools() {
                if !seen.insert(tool.name.clone()) {
                    tracing::warn!(target: "strata::mcp", server = %server.spec.name, tool = %tool.name,
                        "duplicate tool name; keeping the first");
                    continue;
                }
                let mut name = truncate(
                    &format!("{}__{}", clean(&server.spec.name), clean(&tool.name)),
                    64,
                );
                let mut n = 2;
                while names.contains(&name) {
                    name = format!("{}_{}", truncate(&name, 60), n);
                    n += 1;
                }
                names.insert(name.clone());
                out.push(Route {
                    server: Arc::clone(server),
                    route: name,
                    tool,
                });
            }
        }
        out
    }

    /// The tools of every ready (or stopped, so a call can restart it) server, in route order.
    #[must_use]
    pub fn tools(&self) -> Vec<McpTool> {
        self.routes()
            .into_iter()
            .map(|r| {
                let description = if r.tool.description.is_empty() {
                    r.tool.title.clone().unwrap_or_default()
                } else {
                    r.tool.description.clone()
                };
                let input_schema = if r
                    .tool
                    .input_schema
                    .as_object()
                    .is_some_and(|o| !o.is_empty())
                {
                    r.tool.input_schema.clone()
                } else {
                    json!({"type": "object", "properties": {}})
                };
                McpTool {
                    route: r.route,
                    server: r.server.spec.name.clone(),
                    tool: r.tool.name,
                    description,
                    input_schema,
                }
            })
            .collect()
    }

    /// Runs one tool. Transport and tool errors become `error: ...` text; only cancellation is returned as an error.
    ///
    /// # Errors
    /// [`McpError::Cancelled`] when `cancel` was set while the call ran.
    pub async fn call(
        &self,
        route_name: &str,
        arguments: Value,
        cancel: Option<&AtomicBool>,
    ) -> Result<CallResult, McpError> {
        let t0 = Instant::now();
        let routes = self.routes();
        let Some(route) = routes.iter().find(|r| r.route == route_name) else {
            let text = format!("error: there is no tool named '{route_name}'");
            return Ok(CallResult {
                chars: text.chars().count(),
                text,
                is_error: true,
                truncated: false,
                ms: elapsed_ms(t0),
                server: None,
                tool: route_name.to_owned(),
            });
        };
        let arguments = if arguments.is_object() {
            arguments
        } else {
            json!({})
        };
        let (text, is_error) = match route.server.call(&route.tool.name, arguments, cancel).await {
            Ok(result) => told(&result),
            Err(McpError::Cancelled) => return Err(McpError::Cancelled),
            Err(e) => (format!("error: {e}"), true),
        };
        let (text, chars, truncated) = cut_to(text, self.settings.max_result_chars);
        Ok(CallResult {
            text,
            is_error,
            chars,
            truncated,
            ms: elapsed_ms(t0),
            server: Some(route.server.spec.name.clone()),
            tool: route.tool.name.clone(),
        })
    }

    /// The status data of spec S12g-R019 (without the HTTP endpoint).
    #[must_use]
    pub fn status(&self) -> Value {
        let routes = self.routes();
        let servers: Vec<Value> = self
            .servers
            .iter()
            .map(|server| {
                let st = server.state();
                let tools: Vec<Value> = server
                    .tools()
                    .iter()
                    .map(|tool| {
                        let name = routes
                            .iter()
                            .find(|r| Arc::ptr_eq(&r.server, server) && r.tool.name == tool.name)
                            .map_or_else(|| tool.name.clone(), |r| r.route.clone());
                        json!({
                            "name": name,
                            "tool": tool.name,
                            "description": truncate(&tool.description, 300),
                        })
                    })
                    .collect();
                json!({
                    "name": server.spec.name,
                    "transport": server.spec.transport.kind(),
                    "status": st.status.as_str(),
                    "error": st.error,
                    "info": st.info,
                    "tools": tools,
                })
            })
            .collect();
        json!({
            "servers": servers,
            "tools": routes.len(),
            "settings": {
                "timeout_s": self.settings.timeout.as_secs_f64(),
                "max_result_chars": self.settings.max_result_chars,
                "max_rounds": self.settings.max_rounds,
            },
        })
    }

    /// Closes every server best-effort: stdio by closing stdin and ending its process group, HTTP by `DELETE`.
    pub async fn close(&self) {
        for server in &self.servers {
            server.close().await;
        }
    }
}

async fn handshake(
    transport: &mut Transport,
    timeout: Duration,
) -> Result<(Value, Vec<RawTool>), McpError> {
    let init = transport
        .request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "strata", "title": "Strata", "version": "1"},
            }),
            timeout,
            None,
        )
        .await?;
    let protocol = init
        .get("protocolVersion")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(PROTOCOL)
        .to_owned();
    transport.set_protocol(&protocol);
    let mut info = Map::new();
    if let Some(server_info) = init.get("serverInfo").and_then(Value::as_object) {
        for key in ["name", "title", "version"] {
            if let Some(value) = server_info.get(key).and_then(Value::as_str) {
                info.insert(key.to_owned(), Value::from(value));
            }
        }
    }
    info.insert("protocol".to_owned(), Value::from(protocol));
    transport.notify("notifications/initialized", None).await?;
    let mut tools = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..MAX_PAGES {
        let params = cursor
            .as_ref()
            .map_or_else(|| json!({}), |c| json!({"cursor": c}));
        match transport.request("tools/list", params, timeout, None).await {
            Ok(page) => {
                let (listed, next) = tools_page(&page);
                tools.extend(listed);
                cursor = next;
                if cursor.is_none() {
                    break;
                }
            }
            Err(McpError::Rpc { code: -32601, .. }) if tools.is_empty() => break,
            Err(e) => return Err(e),
        }
    }
    Ok((Value::Object(info), tools))
}

#[derive(Clone, Copy)]
enum WaitError {
    Cancelled,
    Timeout,
}

async fn wait_response<T>(
    rx: &mut oneshot::Receiver<Result<T, McpError>>,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<Result<T, McpError>, WaitError> {
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(WaitError::Cancelled);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(WaitError::Timeout);
        }
        let step = (deadline - now).min(POLL);
        match tokio::time::timeout(step, &mut *rx).await {
            Ok(Ok(value)) => return Ok(value),
            Ok(Err(_)) => return Ok(Err(McpError::Message("the server stopped".into()))),
            Err(_) => {}
        }
    }
}

fn response_result(msg: Value) -> Result<Value, McpError> {
    if let Some(error) = msg.get("error") {
        let (code, message) = match error {
            Value::Object(object) => (
                object.get("code").and_then(Value::as_i64).unwrap_or(0),
                object
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("error")
                    .to_owned(),
            ),
            other => (0, other.to_string()),
        };
        return Err(McpError::Rpc { code, message });
    }
    Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})))
}

enum Transport {
    Stdio(StdioTransport),
    Http(HttpTransport),
}

impl Transport {
    fn alive(&self) -> bool {
        match self {
            Self::Stdio(t) => t.alive(),
            Self::Http(t) => t.alive(),
        }
    }

    fn set_protocol(&mut self, protocol: &str) {
        if let Self::Http(t) = self {
            t.set_protocol(protocol);
        }
    }

    async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, McpError> {
        match self {
            Self::Stdio(t) => t.request(method, params, timeout, cancel).await,
            Self::Http(t) => t.request(method, params, timeout, cancel).await,
        }
    }

    async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        match self {
            Self::Stdio(t) => t.notify(method, params).await,
            Self::Http(t) => t.notify(method, params).await,
        }
    }

    async fn close(&self) {
        match self {
            Self::Stdio(t) => t.close().await,
            Self::Http(t) => t.close().await,
        }
    }
}

// ------------------------------------------------------------------------------------------------ stdio

struct StdioInner {
    child: AsyncMutex<Child>,
    stdin: AsyncMutex<Option<ChildStdin>>,
    pending: AsyncMutex<HashMap<u64, oneshot::Sender<Result<Value, McpError>>>>,
    stderr: StdMutex<VecDeque<String>>,
    ended: AtomicBool,
    next_id: AtomicU64,
    stderr_task: StdMutex<Option<tokio::task::JoinHandle<()>>>,
    tasks: StdMutex<Vec<tokio::task::JoinHandle<()>>>,
}

#[derive(Clone)]
struct StdioTransport {
    inner: Arc<StdioInner>,
}

impl StdioTransport {
    fn spawn(
        command: &str,
        args: &[String],
        env: &[(String, Secret)],
        cwd: Option<&Path>,
    ) -> Result<Self, String> {
        let mut cmd = tokio::process::Command::new(command);
        cmd.args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        for (key, value) in env {
            cmd.env(key, value.expose());
        }
        if let Some(cwd) = cwd {
            cmd.current_dir(cwd);
        }
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("could not start '{command}': {e}"))?;
        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("could not start '{command}': no stdout pipe"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| format!("could not start '{command}': no stderr pipe"))?;
        let inner = Arc::new(StdioInner {
            child: AsyncMutex::new(child),
            stdin: AsyncMutex::new(stdin),
            pending: AsyncMutex::new(HashMap::new()),
            stderr: StdMutex::new(VecDeque::new()),
            ended: AtomicBool::new(false),
            next_id: AtomicU64::new(0),
            stderr_task: StdMutex::new(None),
            tasks: StdMutex::new(Vec::new()),
        });
        let stderr_task =
            tokio::spawn(read_stderr(AsyncBufReader::new(stderr), Arc::clone(&inner)));
        *lock(&inner.stderr_task) = Some(stderr_task);
        let stdout_task =
            tokio::spawn(read_stdout(AsyncBufReader::new(stdout), Arc::clone(&inner)));
        lock(&inner.tasks).push(stdout_task);
        Ok(Self { inner })
    }

    fn alive(&self) -> bool {
        !self.inner.ended.load(Ordering::SeqCst)
    }

    async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, McpError> {
        self.inner.request(method, params, timeout, cancel).await
    }

    async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        self.inner.notify(method, params).await
    }

    async fn close(&self) {
        self.inner.close().await;
    }
}

impl StdioInner {
    fn tail(&self) -> String {
        let tail = lock(&self.stderr);
        tail.back().map_or_else(String::new, |line| {
            format!(": {}", truncate(line, STDERR_TAIL_CHARS))
        })
    }

    async fn send(&self, msg: &Value) -> Result<(), McpError> {
        let mut line = serde_json::to_vec(msg)
            .map_err(|e| McpError::Message(format!("could not encode a message: {e}")))?;
        line.push(b'\n');
        let mut stdin = self.stdin.lock().await;
        let Some(writer) = stdin.as_mut() else {
            return Err(McpError::Message(format!(
                "the server stopped{}",
                self.tail()
            )));
        };
        if let Err(e) = writer.write_all(&line).await {
            self.ended.store(true, Ordering::SeqCst);
            return Err(McpError::Message(format!(
                "the server stopped: {e}{}",
                self.tail()
            )));
        }
        if let Err(e) = writer.flush().await {
            self.ended.store(true, Ordering::SeqCst);
            return Err(McpError::Message(format!(
                "the server stopped: {e}{}",
                self.tail()
            )));
        }
        Ok(())
    }

    async fn send_within(&self, msg: &Value, timeout: Duration) -> Result<(), McpError> {
        match tokio::time::timeout(timeout, self.send(msg)).await {
            Ok(r) => r,
            Err(_) => {
                // a child that stops reading its stdin must not wedge the FIFO (and every later request) forever
                self.ended.store(true, Ordering::SeqCst);
                Err(McpError::Message(format!(
                    "the server did not read its stdin within {} s{}",
                    seconds(timeout),
                    self.tail()
                )))
            }
        }
    }

    async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        let mut msg = json!({"jsonrpc": "2.0", "method": method});
        if let Some(params) = params {
            msg["params"] = params;
        }
        self.send_within(&msg, STDIO_WRITE_TIMEOUT).await
    }

    async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, McpError> {
        if self.ended.load(Ordering::SeqCst) {
            return Err(McpError::Message(format!(
                "the server is not running{}",
                self.tail()
            )));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let (tx, mut rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        if let Err(e) = self.send_within(&msg, timeout).await {
            self.pending.lock().await.remove(&id);
            return Err(e);
        }
        let deadline = deadline_in(timeout);
        match wait_response(&mut rx, deadline, cancel).await {
            Ok(Ok(value)) => response_result(value),
            Ok(Err(e)) => Err(e),
            Err(WaitError::Cancelled) => {
                self.pending.lock().await.remove(&id);
                let _ = self
                    .notify(
                        "notifications/cancelled",
                        Some(json!({"requestId": id, "reason": "stopped"})),
                    )
                    .await;
                Err(McpError::Cancelled)
            }
            Err(WaitError::Timeout) => {
                self.pending.lock().await.remove(&id);
                let reason = format!("{method} timed out after {} s", seconds(timeout));
                let _ = self
                    .notify(
                        "notifications/cancelled",
                        Some(json!({"requestId": id, "reason": reason.clone()})),
                    )
                    .await;
                Err(McpError::Message(reason))
            }
        }
    }

    async fn dispatch(&self, msg: &Value) {
        if let Some(method) = msg.get("method") {
            let Some(id) = msg.get("id") else {
                return; // a notification: ignored
            };
            let reply = if method.as_str() == Some("ping") {
                json!({"jsonrpc": "2.0", "id": id, "result": {}})
            } else {
                json!({"jsonrpc": "2.0", "id": id, "error": {
                    "code": -32601,
                    "message": format!("method not supported: {}", method.as_str().unwrap_or("")),
                }})
            };
            let _ = self.send_within(&reply, STDIO_WRITE_TIMEOUT).await;
            return;
        }
        let Some(id) = msg.get("id").and_then(Value::as_u64) else {
            return;
        };
        if let Some(tx) = self.pending.lock().await.remove(&id) {
            let _ = tx.send(Ok(msg.clone()));
        }
    }

    async fn exit_code(&self) -> Option<i32> {
        let mut child = self.child.lock().await;
        match child.try_wait() {
            Ok(Some(status)) => return status.code(),
            Ok(None) => {}
            Err(_) => return None,
        }
        match tokio::time::timeout(Duration::from_millis(500), child.wait()).await {
            Ok(Ok(status)) => status.code(),
            _ => None,
        }
    }

    async fn close(&self) {
        self.ended.store(true, Ordering::SeqCst);
        self.stdin.lock().await.take();
        {
            let mut child = self.child.lock().await;
            match tokio::time::timeout(Duration::from_secs(2), child.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    if let Some(pid) = child.id() {
                        signal_group(pid, libc::SIGTERM);
                    }
                    if tokio::time::timeout(Duration::from_secs(2), child.wait())
                        .await
                        .is_err()
                    {
                        if let Some(pid) = child.id() {
                            signal_group(pid, libc::SIGKILL);
                        }
                        let _ = child.wait().await;
                    }
                }
            }
        }
        if let Some(task) = lock(&self.stderr_task).take() {
            task.abort();
        }
        for task in lock(&self.tasks).drain(..) {
            task.abort();
        }
        self.pending.lock().await.clear();
    }
}

#[cfg(unix)]
fn signal_group(pid: u32, signal: i32) {
    #[allow(unsafe_code)]
    // SAFETY: killpg(2) only sends a signal; the pid is one we spawned into its own group.
    unsafe {
        libc::killpg(pid as libc::pid_t, signal);
    }
}

#[cfg(not(unix))]
fn signal_group(_pid: u32, _signal: i32) {}

async fn read_stderr(mut reader: AsyncBufReader<ChildStderr>, inner: Arc<StdioInner>) {
    while let Ok(Some(line)) = read_line_capped(&mut reader, MAX_LINE_BYTES).await {
        let line = String::from_utf8_lossy(&line).trim_end().to_owned();
        if line.is_empty() {
            continue;
        }
        if strata_gguf::switch::given("STRATA_DEBUG") {
            tracing::debug!(target: "strata::mcp", "{line}");
        }
        let mut tail = lock(&inner.stderr);
        if tail.len() == MAX_STDERR_LINES {
            tail.pop_front();
        }
        tail.push_back(line);
    }
}

async fn read_stdout(mut reader: AsyncBufReader<ChildStdout>, inner: Arc<StdioInner>) {
    while let Ok(Some(line)) = read_line_capped(&mut reader, MAX_LINE_BYTES).await {
        let line = String::from_utf8_lossy(&line).trim().to_owned();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(&line) {
            Ok(Value::Array(batch)) => {
                for msg in batch {
                    inner.dispatch(&msg).await;
                }
            }
            Ok(msg) => inner.dispatch(&msg).await,
            Err(_) => {
                let mut tail = lock(&inner.stderr);
                if tail.len() == MAX_STDERR_LINES {
                    tail.pop_front();
                }
                tail.push_back(line);
            }
        }
    }
    inner.ended.store(true, Ordering::SeqCst);
    let stderr_task = lock(&inner.stderr_task).take();
    if let Some(task) = stderr_task {
        let _ = tokio::time::timeout(Duration::from_secs(1), task).await;
    }
    let mut msg = String::from("the server stopped");
    if let Some(code) = inner.exit_code().await {
        msg.push_str(&format!(" (exit code {code})"));
    }
    msg.push_str(&inner.tail());
    let mut pending = inner.pending.lock().await;
    for (_, tx) in pending.drain() {
        let _ = tx.send(Err(McpError::Message(msg.clone())));
    }
}

/// Adds what `buf` holds of the current line to `line`, up to `cap` bytes in all; the rest of a longer line is dropped. Returns the
/// bytes of `buf` that are done with, and whether the line ended in them.
fn take_line(line: &mut Vec<u8>, buf: &[u8], cap: usize) -> (usize, bool) {
    let newline = buf.iter().position(|b| *b == b'\n');
    let text = &buf[..newline.unwrap_or(buf.len())];
    let room = cap.saturating_sub(line.len());
    line.extend_from_slice(&text[..text.len().min(room)]);
    (newline.map_or(buf.len(), |i| i + 1), newline.is_some())
}

/// The next line without its newline, cut to `cap` bytes; `None` at the end.
async fn read_line_capped<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    cap: usize,
) -> std::io::Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    loop {
        let buf = reader.fill_buf().await?;
        if buf.is_empty() {
            return Ok((!line.is_empty()).then_some(line));
        }
        let (used, ended) = take_line(&mut line, buf, cap);
        reader.consume(used);
        if ended {
            return Ok(Some(line));
        }
    }
}

// ------------------------------------------------------------------------------------------------ HTTP

struct HttpInner {
    url: String,
    headers: Vec<(String, Secret)>,
    session: StdMutex<Option<String>>,
    protocol: StdMutex<Option<String>>,
    broken: StdMutex<Option<String>>,
    next_id: AtomicU64,
}

#[derive(Clone)]
struct HttpTransport {
    inner: Arc<HttpInner>,
}

impl HttpTransport {
    fn new(url: &str, headers: &[(String, Secret)]) -> Self {
        Self {
            inner: Arc::new(HttpInner {
                url: url.to_owned(),
                headers: headers.to_vec(),
                session: StdMutex::new(None),
                protocol: StdMutex::new(None),
                broken: StdMutex::new(None),
                next_id: AtomicU64::new(0),
            }),
        }
    }

    fn alive(&self) -> bool {
        lock(&self.inner.broken).is_none()
    }

    fn set_protocol(&self, protocol: &str) {
        *lock(&self.inner.protocol) = Some(protocol.to_owned());
    }

    async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, McpError> {
        if let Some(broken) = lock(&self.inner.broken).clone() {
            return Err(McpError::Message(broken));
        }
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let inner = Arc::clone(&self.inner);
        let (tx, mut rx) = oneshot::channel();
        tokio::task::spawn_blocking(move || {
            let _ = tx.send(inner.post(
                &msg,
                Some(id),
                timeout.saturating_add(Duration::from_secs(5)),
            ));
        });
        let deadline = deadline_in(timeout);
        match wait_response(&mut rx, deadline, cancel).await {
            Ok(Ok(Some(value))) => response_result(value),
            Ok(Ok(None)) => Err(McpError::Message(
                "the server's answer did not contain a response".into(),
            )),
            Ok(Err(e)) => Err(e),
            Err(WaitError::Cancelled) => {
                self.cancel(id, "stopped").await;
                Err(McpError::Cancelled)
            }
            Err(WaitError::Timeout) => {
                let reason = format!("{method} timed out after {} s", seconds(timeout));
                self.cancel(id, &reason).await;
                Err(McpError::Message(reason))
            }
        }
    }

    async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        let mut msg = json!({"jsonrpc": "2.0", "method": method});
        if let Some(params) = params {
            msg["params"] = params;
        }
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || inner.post(&msg, None, Duration::from_secs(10)))
            .await
            .map_err(|e| McpError::Message(format!("the HTTP request failed: {e}")))?
            .map(|_| ())
    }

    async fn cancel(&self, id: u64, reason: &str) {
        let _ = tokio::time::timeout(
            Duration::from_secs(1),
            self.notify(
                "notifications/cancelled",
                Some(json!({"requestId": id, "reason": reason})),
            ),
        )
        .await;
    }

    async fn close(&self) {
        let inner = Arc::clone(&self.inner);
        let _ = tokio::task::spawn_blocking(move || inner.delete()).await;
    }
}

impl HttpInner {
    fn request_headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![
            ("Content-Type".to_owned(), "application/json".to_owned()),
            (
                "Accept".to_owned(),
                "application/json, text/event-stream".to_owned(),
            ),
            ("User-Agent".to_owned(), "strata".to_owned()),
        ];
        for (key, value) in &self.headers {
            headers.retain(|(name, _)| !name.eq_ignore_ascii_case(key));
            headers.push((key.clone(), value.expose().to_owned()));
        }
        if let Some(session) = lock(&self.session).clone() {
            headers.push(("Mcp-Session-Id".to_owned(), session));
        }
        if let Some(protocol) = lock(&self.protocol).clone() {
            headers.push(("MCP-Protocol-Version".to_owned(), protocol));
        }
        headers
    }

    fn agent(timeout: Duration) -> ureq::Agent {
        ureq::Agent::config_builder()
            .http_status_as_error(false)
            .proxy(None)
            .timeout_global(Some(timeout))
            .build()
            .into()
    }

    fn post(
        &self,
        msg: &Value,
        id: Option<u64>,
        timeout: Duration,
    ) -> Result<Option<Value>, McpError> {
        let body = serde_json::to_vec(msg)
            .map_err(|e| McpError::Message(format!("could not encode a message: {e}")))?;
        let mut request = Self::agent(timeout).post(&self.url);
        for (key, value) in self.request_headers() {
            request = request.header(key, value);
        }
        let mut response = request
            .send(body)
            .map_err(|e| McpError::Message(format!("could not reach {}: {e}", self.url)))?;
        if let Some(session) = response
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
        {
            *lock(&self.session) = Some(session.to_owned());
        }
        let status = response.status();
        let code = status.as_u16();
        if !(200..300).contains(&code) {
            // the error body is truncated for display anyway: read at most 64 KiB so a hostile server cannot make the
            // hub allocate a whole response just to name the failure
            let mut detail = String::new();
            let _ = response
                .body_mut()
                .as_reader()
                .take(64 << 10)
                .read_to_string(&mut detail);
            let detail = detail.chars().take(300).collect::<String>();
            if code == 404 && lock(&self.session).is_some() {
                *lock(&self.broken) = Some("the server ended the session".to_owned());
            }
            let reason = status.canonical_reason().unwrap_or("");
            let mut err = format!("HTTP {code} {reason}");
            if !detail.is_empty() {
                err.push_str(": ");
                err.push_str(&detail);
            }
            return Err(McpError::Message(err.trim_end().to_owned()));
        }
        let Some(id) = id else {
            return Ok(None);
        };
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        if content_type.contains("text/event-stream") {
            let mut reader = BufReader::new(response.body_mut().as_reader());
            return from_events(&mut reader, id);
        }
        let mut bytes = Vec::new();
        response
            .body_mut()
            .as_reader()
            .take(MAX_LINE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| McpError::Message(format!("could not reach {}: {e}", self.url)))?;
        if bytes.len() as u64 > MAX_LINE_BYTES as u64 {
            return Err(McpError::Message(format!(
                "the server's answer is larger than {} MiB",
                MAX_LINE_BYTES >> 20
            )));
        }
        if bytes.iter().all(u8::is_ascii_whitespace) {
            return Err(McpError::Message(
                "the server's answer did not contain a response".into(),
            ));
        }
        let parsed: Value = serde_json::from_slice(&bytes)
            .map_err(|e| McpError::Message(format!("the server's answer was not JSON: {e}")))?;
        find_response(&parsed, id).map(Some).ok_or_else(|| {
            McpError::Message("the server's answer did not contain a response".into())
        })
    }

    fn delete(&self) {
        if lock(&self.session).is_none() {
            return;
        }
        let mut request = Self::agent(Duration::from_secs(3)).delete(&self.url);
        for (key, value) in self.request_headers() {
            request = request.header(key, value);
        }
        let _ = request.call();
    }
}

fn from_events<R: BufRead>(reader: &mut R, id: u64) -> Result<Option<Value>, McpError> {
    let mut data: Vec<String> = Vec::new();
    let mut total = 0usize;
    loop {
        let line = read_line_capped_sync(reader, MAX_LINE_BYTES)
            .map_err(|e| McpError::Message(format!("could not read the event stream: {e}")))?;
        let Some(line) = line else {
            break;
        };
        total = total.saturating_add(line.len());
        if total > MAX_LINE_BYTES {
            return Err(McpError::Message(format!(
                "the event stream is larger than {} MiB",
                MAX_LINE_BYTES >> 20
            )));
        }
        let line = String::from_utf8_lossy(&line);
        let line = line.trim_end_matches(['\r', '\n']);
        if let Some(rest) = line.strip_prefix("data:") {
            data.push(rest.trim_start_matches(' ').to_owned());
        } else if line.is_empty() && !data.is_empty() {
            let joined = data.join("\n");
            data.clear();
            if let Ok(parsed) = serde_json::from_str::<Value>(&joined)
                && let Some(found) = find_response(&parsed, id)
            {
                return Ok(Some(found));
            }
        }
    }
    Ok(None)
}

/// [`read_line_capped`] on a blocking reader.
fn read_line_capped_sync<R: BufRead>(
    reader: &mut R,
    cap: usize,
) -> std::io::Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok((!line.is_empty()).then_some(line));
        }
        let (used, ended) = take_line(&mut line, buf, cap);
        reader.consume(used);
        if ended {
            return Ok(Some(line));
        }
    }
}

fn find_response(value: &Value, id: u64) -> Option<Value> {
    match value {
        Value::Array(items) => items.iter().find_map(|item| find_response(item, id)),
        Value::Object(object) => {
            if object.get("method").is_none()
                && object.get("id").and_then(Value::as_u64) == Some(id)
            {
                Some(value.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ results

/// The tools of one `tools/list` answer and the cursor of the next page, if there is one. An entry without a name cannot be called and
/// is left out.
fn tools_page(page: &Value) -> (Vec<RawTool>, Option<String>) {
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(str::to_owned);
    let listed = page.get("tools").and_then(Value::as_array);
    let tools = listed.into_iter().flatten().filter_map(|tool| {
        Some(RawTool {
            name: text(tool, "name").filter(|n| !n.is_empty())?,
            description: text(tool, "description").unwrap_or_default(),
            title: text(tool, "title"),
            input_schema: tool.get("inputSchema").cloned().unwrap_or(Value::Null),
        })
    });
    let next = text(page, "nextCursor").filter(|c| !c.is_empty());
    (tools.collect(), next)
}

/// What the model is told of a `tools/call` result, and whether the tool reported an error (spec S12g-R013).
fn told(result: &Value) -> (String, bool) {
    let text = result_text(result);
    if result.get("isError").and_then(Value::as_bool) != Some(true) {
        return (text, false);
    }
    let why = if text.is_empty() {
        "the tool reported an error"
    } else {
        &text
    };
    (format!("error: {why}"), true)
}

/// `text` cut to its first `cap` characters (0: no limit) with a note that says so, its length before, and whether it was cut
/// (spec S12g-R013).
fn cut_to(text: String, cap: usize) -> (String, usize, bool) {
    let chars = text.chars().count();
    if cap == 0 || chars <= cap {
        return (text, chars, false);
    }
    let head: String = text.chars().take(cap).collect();
    let note = format!(
        "[... truncated: the tool returned {} characters; only the first {} are shown]",
        commas(chars),
        commas(cap)
    );
    (format!("{head}\n\n{note}"), chars, true)
}

/// Renders a `tools/call` result as the text the model reads (spec S12g-R012).
#[must_use]
pub fn result_text(result: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(content) = result.get("content").and_then(Value::as_array) {
        for block in content {
            let Some(object) = block.as_object() else {
                continue;
            };
            match object.get("type").and_then(Value::as_str) {
                Some("text") => match object.get("text") {
                    Some(value) => parts.push(py_str(value)),
                    None => parts.push(String::new()),
                },
                Some("resource") => {
                    let resource = object.get("resource").and_then(Value::as_object);
                    match resource.and_then(|r| r.get("text")) {
                        Some(text) => parts.push(py_str(text)),
                        None => {
                            let uri = resource
                                .and_then(|r| r.get("uri"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let mime = resource
                                .and_then(|r| r.get("mimeType"))
                                .and_then(Value::as_str)
                                .unwrap_or("binary");
                            parts.push(format!("[resource {uri} ({mime}), not shown]"));
                        }
                    }
                }
                Some("resource_link") => {
                    let name = object.get("name").and_then(Value::as_str).unwrap_or("");
                    let uri = object.get("uri").and_then(Value::as_str).unwrap_or("");
                    let mut text = format!("[resource link: {name} {uri}]");
                    while text.contains("  ") {
                        text = text.replace("  ", " ");
                    }
                    parts.push(text);
                }
                Some(kind @ ("image" | "audio")) => {
                    let mime = object
                        .get("mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("?");
                    let size = object
                        .get("data")
                        .and_then(Value::as_str)
                        .map_or(0, |data| data.len() * 3 / 4);
                    parts.push(format!(
                        "[{kind} ({mime}, {} bytes): not shown to the model]",
                        commas(size)
                    ));
                }
                _ => parts.push(strata_template::py_json::dumps(block, None, false)),
            }
        }
    }
    if parts.is_empty()
        && let Some(structured) = result.get("structuredContent").filter(|v| !v.is_null())
    {
        parts.push(strata_template::py_json::dumps(structured, None, false));
    }
    parts.join("\n")
}

fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        other => strata_template::py_json::dumps(other, None, false),
    }
}

fn clean(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "x".into()
    } else {
        cleaned
    }
}

fn truncate(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

fn seconds(duration: Duration) -> String {
    format!("{}", duration.as_secs_f64())
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn commas(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod answer_tests {
    use super::{cut_to, told, tools_page};
    use serde_json::json;

    // covers S12g-R013
    #[test]
    fn a_long_result_is_cut_by_characters_and_says_so() {
        let text = "\u{e8}bcde";
        for cap in [0, 5, 6] {
            assert_eq!(cut_to(text.into(), cap), (text.into(), 5, false), "{cap}");
        }
        let (cut, chars, truncated) = cut_to(text.into(), 4);
        assert_eq!((chars, truncated), (5, true));
        assert_eq!(
            cut,
            "\u{e8}bcd\n\n[... truncated: the tool returned 5 characters; only the first 4 are shown]"
        );
        assert_eq!(cut_to(String::new(), 4), (String::new(), 0, false));
    }

    // covers S12g-R013
    #[test]
    fn an_error_of_the_tool_is_marked_even_without_a_text() {
        let result = |text: &str, error| json!({"content": [{"type": "text", "text": text}], "isError": error});
        assert_eq!(
            told(&result("sunny", json!(false))),
            ("sunny".into(), false)
        );
        assert_eq!(
            told(&result("no key", json!(true))),
            ("error: no key".into(), true)
        );
        assert_eq!(
            told(&json!({"isError": true})),
            ("error: the tool reported an error".into(), true)
        );
        // only a JSON true is an error
        assert_eq!(told(&result("x", json!("true"))), ("x".into(), false));
    }

    #[test]
    fn a_page_lists_the_tools_with_a_name_and_the_next_cursor() {
        let page = json!({"tools": [
            {"name": "a", "description": "does a", "title": "A", "inputSchema": {"type": "object"}},
            {"name": ""}, {"description": "no name"}, "text", {"name": 3}, {"name": "b"}], "nextCursor": "2"});
        let (tools, next) = tools_page(&page);
        let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(
            (tools[0].description.as_str(), tools[0].title.as_deref()),
            ("does a", Some("A"))
        );
        assert_eq!(
            (&tools[0].input_schema, &tools[1].input_schema),
            (&json!({"type": "object"}), &json!(null))
        );
        assert_eq!(next.as_deref(), Some("2"));
        for last in [
            json!({}),
            json!({"nextCursor": ""}),
            json!({"nextCursor": null}),
            json!({"tools": "x"}),
        ] {
            let (tools, next) = tools_page(&last);
            assert!(tools.is_empty() && next.is_none(), "{last}");
        }
    }
}

#[cfg(test)]
mod line_tests {
    use super::{read_line_capped, read_line_capped_sync};

    /// Every line of `input` cut to `cap` bytes, as reading the whole text at once gives them.
    fn lines(input: &str, cap: usize) -> Vec<Vec<u8>> {
        let mut parts: Vec<&str> = input.split('\n').collect();
        // what follows the last newline is a line only when there is something
        if parts.last() == Some(&"") {
            parts.pop();
        }
        let cut = |l: &&str| l.as_bytes()[..l.len().min(cap)].to_vec();
        parts.iter().map(cut).collect()
    }

    #[tokio::test]
    async fn a_line_is_cut_at_the_cap_wherever_the_reads_end() {
        for input in [
            "",
            "\n",
            "abc\n",
            "abc",
            "abcd\nx\n",
            "abcde\nx",
            "\n\nabcdefghijk\n\nxy",
            "abcdefghijklmnop",
        ] {
            // a cap of 4 with reads of 1 to 7 bytes: the newline falls before, at and after the cap, and between two reads
            for size in 1..=7 {
                let (mut sync, mut asynch) = (Vec::new(), Vec::new());
                let mut r = std::io::BufReader::with_capacity(size, input.as_bytes());
                while let Some(line) = read_line_capped_sync(&mut r, 4).unwrap() {
                    sync.push(line);
                }
                let mut r = tokio::io::BufReader::with_capacity(size, input.as_bytes());
                while let Some(line) = read_line_capped(&mut r, 4).await.unwrap() {
                    asynch.push(line);
                }
                assert_eq!(sync, lines(input, 4), "{input:?} by {size}");
                assert_eq!(asynch, sync, "{input:?} by {size}");
            }
        }
    }
}

#[cfg(test)]
mod deadline_tests {
    use super::{MAX_TIMEOUT, deadline_in, duration};
    use std::time::{Duration, Instant};

    #[test]
    fn absurd_config_timeouts_are_clamped_and_never_overflow_an_instant() {
        // `Kind::Num` accepts any finite value > 0: 1e300 used to become `Duration::MAX` and `Instant::now() +` panicked
        assert_eq!(duration(1.0e300), MAX_TIMEOUT);
        assert_eq!(duration(f64::MAX), MAX_TIMEOUT);
        assert_eq!(duration(0.0), Duration::ZERO);
        assert_eq!(duration(-5.0), Duration::ZERO);
        assert_eq!(duration(f64::NAN), Duration::ZERO);
        assert_eq!(duration(0.5), Duration::from_millis(500));
        let deadline = deadline_in(MAX_TIMEOUT);
        assert!(deadline > Instant::now());
        assert!(deadline <= Instant::now() + MAX_TIMEOUT + Duration::from_secs(1));
    }
}
