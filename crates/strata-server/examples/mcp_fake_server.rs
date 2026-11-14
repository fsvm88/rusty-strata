//! A small MCP server for the hub tests (spec S12g): stdio by default, Streamable HTTP with `--http PORT`.
//!
//! Tools: `echo` (returns its text), `fail` (a tool error, `isError`), `sleep` (answers after `seconds`), `big`
//! (`n` characters, `char` repeated, default `y`), `die` (the process exits mid-call), `add` (two integers). With
//! `--rpc-error` a seventh tool, `rpc_error`, answers with a JSON-RPC error. `tools/list` pages two tools at a time
//! (`--page N`). `--crash-at-start` exits before answering anything. `--garbage` prints a non-JSON line, a truncated
//! line and a line longer than the hub's cap before serving. With `FAKE_MCP_LOG` set, one JSON line per call,
//! cancellation and HTTP request is appended to that file.

#![allow(missing_docs)]
// A test fixture (the integration tests spawn it), never shipped; the production panic policy does not apply to it.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const MAX_LINE_BYTES: usize = 8 * 1024 * 1024;
const SESSION: &str = "s-1";

static PAGE: AtomicUsize = AtomicUsize::new(2);
static RPC_ERROR: AtomicBool = AtomicBool::new(false);
static HTTP_SESSION: AtomicBool = AtomicBool::new(false);
static CANCELLED: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(|| Mutex::new(HashSet::new()));
static LOG_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

fn log(event: &Value) {
    let Some(path) = std::env::var_os("FAKE_MCP_LOG") else {
        return;
    };
    let _guard = LOG_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(file, "{event}");
    }
}

fn text(value: &str, error: bool) -> Value {
    json!({"content": [{"type": "text", "text": value}], "isError": error})
}

fn tools() -> Vec<Value> {
    let mut tools = vec![
        json!({"name": "echo", "description": "Returns the text it is given.",
            "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}),
        json!({"name": "fail", "description": "Always fails.",
            "inputSchema": {"type": "object", "properties": {}}}),
        json!({"name": "sleep", "description": "Waits, then answers.",
            "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number"}}}}),
        json!({"name": "big", "description": "Returns n characters.",
            "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}, "char": {"type": "string"}}}}),
        json!({"name": "die", "description": "Ends the server.",
            "inputSchema": {"type": "object", "properties": {}}}),
        json!({"name": "add", "description": "Adds two integers.",
            "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}),
    ];
    if RPC_ERROR.load(Ordering::SeqCst) {
        tools.push(
            json!({"name": "rpc_error", "description": "Answers with a JSON-RPC error.",
            "inputSchema": {"type": "object", "properties": {}}}),
        );
    }
    tools
}

fn argument<'a>(args: &'a Value, key: &str) -> &'a Value {
    args.get(key).unwrap_or(&Value::Null)
}

fn handle(msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
    let Some(id) = msg.get("id") else {
        if method == "notifications/cancelled"
            && let Some(request_id) = params.get("requestId").and_then(Value::as_u64)
        {
            CANCELLED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(request_id);
            log(&json!({"cancelled": request_id}));
        }
        return None;
    };
    match method {
        "initialize" => Some(json!({"jsonrpc": "2.0", "id": id, "result": {
            "protocolVersion": params.get("protocolVersion").cloned().unwrap_or_else(|| json!("2025-06-18")),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake", "version": "0.1"},
        }})),
        "tools/list" => {
            let all = tools();
            let start = params
                .get("cursor")
                .and_then(Value::as_str)
                .and_then(|c| c.parse::<usize>().ok())
                .unwrap_or(0);
            let page = PAGE.load(Ordering::SeqCst).max(1);
            let end = (start + page).min(all.len());
            let mut result = json!({"tools": all[start.min(all.len())..end]});
            if end < all.len() {
                result["nextCursor"] = Value::from(end.to_string());
            }
            Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
        }
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            log(&json!({"call": name, "arguments": args}));
            let result = match name {
                "echo" => text(argument(&args, "text").as_str().unwrap_or(""), false),
                "fail" => text("it failed on purpose", true),
                "sleep" => {
                    let seconds = argument(&args, "seconds").as_f64().unwrap_or(1.0).max(0.0);
                    std::thread::sleep(Duration::from_secs_f64(seconds));
                    text("slept", false)
                }
                "big" => {
                    let n = argument(&args, "n").as_u64().unwrap_or(100_000);
                    let n = usize::try_from(n).unwrap_or(usize::MAX);
                    let unit = argument(&args, "char").as_str().unwrap_or("y");
                    text(&unit.repeat(n), false)
                }
                "die" => {
                    eprintln!("dying on purpose");
                    let _ = std::io::stderr().flush();
                    std::process::exit(3);
                }
                "add" => {
                    let a = argument(&args, "a").as_i64().unwrap_or(0);
                    let b = argument(&args, "b").as_i64().unwrap_or(0);
                    text(&(a + b).to_string(), false)
                }
                "rpc_error" if RPC_ERROR.load(Ordering::SeqCst) => {
                    return Some(json!({"jsonrpc": "2.0", "id": id,
                        "error": {"code": -32000, "message": "boom"}}));
                }
                other => {
                    return Some(json!({"jsonrpc": "2.0", "id": id,
                        "error": {"code": -32602, "message": format!("unknown tool {other}")}}));
                }
            };
            Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
        }
        other => Some(json!({"jsonrpc": "2.0", "id": id,
            "error": {"code": -32601, "message": format!("no method {other}")}})),
    }
}

fn write_line(msg: &Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{msg}");
    let _ = out.flush();
}

fn stdio(garbage: bool, hang: bool, stop_after: Option<usize>) {
    log(&json!({"pid": std::process::id()}));
    if garbage {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "not json");
        let _ = writeln!(out, "{{\"jsonrpc\":");
        let _ = writeln!(out, "{}", "x".repeat(MAX_LINE_BYTES + 16));
        let _ = out.flush();
    }
    if hang {
        // accepts no input and answers nothing: the client's start timeout must fire
        loop {
            std::thread::sleep(Duration::from_secs(3600));
        }
    }
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    let mut seen = 0usize;
    loop {
        // a child that stops draining its pipe: the hub's write must time out instead of holding the FIFO forever
        if stop_after.is_some_and(|n| seen >= n) {
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        line.clear();
        if input.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        seen += 1;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if msg.get("method").and_then(Value::as_str) == Some("tools/call") {
            // calls run on threads: a slow one must not block cancellation
            std::thread::spawn(move || {
                let id = msg.get("id").and_then(Value::as_u64);
                let response = handle(&msg);
                if let Some(response) = response
                    && !id.is_some_and(|id| {
                        CANCELLED
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .contains(&id)
                    })
                {
                    write_line(&response);
                }
            });
        } else if let Some(response) = handle(&msg) {
            write_line(&response);
        }
    }
}

fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

async fn respond(
    stream: &mut TcpStream,
    status: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (key, value) in headers {
        head.push_str(&format!("{key}: {value}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.shutdown().await
}

async fn handle_http(mut stream: TcpStream) -> std::io::Result<()> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buffer.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buffer.len() > 64 * 1024 {
            return Ok(());
        }
    };
    let head = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| {
            let (key, value) = line.split_once(':')?;
            Some((key.trim().to_owned(), value.trim().to_owned()))
        })
        .collect();
    let length = header(&headers, "content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = buffer[header_end + 4..].to_vec();
    while body.len() < length {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    let session = header(&headers, "mcp-session-id").map(str::to_owned);
    let protocol = header(&headers, "mcp-protocol-version").map(str::to_owned);
    let rpc = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|msg| msg.get("method").and_then(Value::as_str).map(str::to_owned));
    log(
        &json!({"http": method, "rpc": rpc, "path": path, "session": session, "protocol": protocol}),
    );
    if path != "/mcp" {
        return respond(&mut stream, "404 Not Found", &[], b"").await;
    }
    if method == "DELETE" {
        HTTP_SESSION.store(false, Ordering::SeqCst);
        return respond(&mut stream, "200 OK", &[], b"").await;
    }
    if method != "POST" {
        return respond(&mut stream, "405 Method Not Allowed", &[], b"").await;
    }
    let Ok(msg) = serde_json::from_slice::<Value>(&body) else {
        return respond(&mut stream, "400 Bad Request", &[], b"").await;
    };
    let is_initialize = msg.get("method").and_then(Value::as_str) == Some("initialize");
    if !is_initialize && session.as_deref() != Some(SESSION) {
        return respond(&mut stream, "400 Bad Request", &[], b"").await;
    }
    let response = if msg.get("method").and_then(Value::as_str) == Some("tools/call") {
        // a slow tool must not block the runtime that serves other requests
        let call = msg.clone();
        tokio::task::spawn_blocking(move || handle(&call))
            .await
            .ok()
            .flatten()
    } else {
        handle(&msg)
    };
    let Some(response) = response else {
        return respond(&mut stream, "202 Accepted", &[], b"").await;
    };
    if msg.get("method").and_then(Value::as_str) == Some("tools/call") {
        let note = json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}});
        let mut events = format!("event: message\ndata: {note}\n\n");
        events.push_str(&format!("event: message\ndata: {response}\n\n"));
        let head = format!(
            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: text/event-stream\r\n\r\n{events}"
        );
        stream.write_all(head.as_bytes()).await?;
        return stream.shutdown().await;
    }
    let body = response.to_string();
    let mut headers = vec![("Content-Type", "application/json")];
    if is_initialize {
        HTTP_SESSION.store(true, Ordering::SeqCst);
        headers.push(("Mcp-Session-Id", SESSION));
    }
    respond(&mut stream, "200 OK", &headers, body.as_bytes()).await
}

fn http(port: u16) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("the HTTP runtime");
    runtime.block_on(async move {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .await
            .expect("bind 127.0.0.1");
        println!(
            "listening on http://127.0.0.1:{}/mcp",
            listener.local_addr().expect("a local address").port()
        );
        let _ = std::io::stdout().flush();
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let _ = handle_http(stream).await;
            });
        }
    });
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut page = 2;
    let mut http_port: Option<u16> = None;
    let mut crash = false;
    let mut garbage = false;
    let mut hang = false;
    let mut rpc_error = false;
    let mut stop_after: Option<usize> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--page" => {
                i += 1;
                page = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(2);
            }
            "--http" => {
                i += 1;
                http_port = Some(args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0));
            }
            "--crash-at-start" => crash = true,
            "--garbage" => garbage = true,
            "--hang" => hang = true,
            "--rpc-error" => rpc_error = true,
            "--stop-reading-after" => {
                i += 1;
                stop_after = args.get(i).and_then(|s| s.parse().ok());
            }
            _ => {}
        }
        i += 1;
    }
    PAGE.store(page, Ordering::SeqCst);
    RPC_ERROR.store(rpc_error, Ordering::SeqCst);
    if crash {
        eprintln!("cannot start: missing configuration");
        std::thread::sleep(Duration::from_millis(100));
        std::process::exit(2);
    }
    match http_port {
        Some(port) => http(port),
        None => stdio(garbage, hang, stop_after),
    }
}
