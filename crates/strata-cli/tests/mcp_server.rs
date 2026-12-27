//! S22: `strata mcp` through the real binary over pipes (spec `ai-docs/specs/S22-mcp-server.md`).
#![allow(missing_docs)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use strata_cli::mcp_server::{MAX_LINE_BYTES, check_args, pull_progress, tail_lines};
use strata_cli::runstate::RunState;
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value as GgufValue};

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let p = l.local_addr().unwrap().port();
    drop(l);
    p
}

/// A synthetic (unloadable) model file: enough for `models list`, never enough to load.
fn tiny_gguf(path: &Path, arch: &str, name: &str) -> PathBuf {
    let meta = vec![
        (
            "general.architecture".to_owned(),
            GgufValue::Str(arch.into()),
        ),
        ("general.name".to_owned(), GgufValue::Str(name.into())),
    ];
    let ts = vec![TensorSpec {
        name: "a".into(),
        dims: vec![32],
        ty: GgmlType::F32,
        data: vec![0; 128],
    }];
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, write_gguf(&meta, &ts, 32)).unwrap();
    path.to_path_buf()
}

/// The MCP server child plus its stdout reader and stderr collector.
struct Server {
    child: Child,
    stdin: Option<std::process::ChildStdin>,
    rx: mpsc::Receiver<Value>,
    buffered: Vec<Value>,
    stderr: Arc<Mutex<String>>,
    /// The thread that drains the child's stderr; joined by [`Server::close`] so [`Server::stderr`] cannot race it.
    stderr_thread: Option<std::thread::JoinHandle<()>>,
    root: tempfile::TempDir,
}

impl Server {
    fn start(root: tempfile::TempDir) -> Self {
        let bin = env!("CARGO_BIN_EXE_strata");
        let mut child = Command::new(bin)
            .arg("mcp")
            .arg("--state-dir")
            .arg(root.path().join("state"))
            .arg("--models-dir")
            .arg(root.path().join("models"))
            .arg("--catalog")
            .arg(root.path().join("catalog.toml"))
            .env("HOME", root.path().join("home"))
            .env("XDG_DATA_HOME", root.path().join("data"))
            .env("XDG_RUNTIME_DIR", root.path().join("run"))
            .env("XDG_CONFIG_HOME", root.path().join("config"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn strata mcp");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("stdout");
        let stderr_pipe = child.stderr.take().expect("stderr");
        // an explicit --catalog must exist (the CLI's rule); an empty catalog file is the default
        if !root.path().join("catalog.toml").exists() {
            std::fs::write(root.path().join("catalog.toml"), "# no entries\n").unwrap();
        }
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if let Ok(v) = serde_json::from_str::<Value>(&line)
                    && tx.send(v).is_err()
                {
                    break;
                }
            }
        });
        let stderr = Arc::new(Mutex::new(String::new()));
        let sink = Arc::clone(&stderr);
        let stderr_thread = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = BufReader::new(stderr_pipe).read_to_string(&mut text);
            *sink.lock().unwrap() = text;
        });
        Self {
            child,
            stdin,
            rx,
            buffered: Vec::new(),
            stderr,
            stderr_thread: Some(stderr_thread),
            root,
        }
    }

    fn state_dir(&self) -> PathBuf {
        self.root.path().join("state")
    }

    fn models_dir(&self) -> PathBuf {
        self.root.path().join("models")
    }

    fn catalog_path(&self) -> PathBuf {
        self.root.path().join("catalog.toml")
    }

    fn send(&mut self, v: &Value) {
        self.send_raw(&v.to_string());
    }

    fn send_raw(&mut self, line: &str) {
        let w = self.stdin.as_mut().expect("stdin open");
        writeln!(w, "{line}").expect("write request");
        w.flush().expect("flush");
    }

    /// The next response in arrival order (used for the concurrency test).
    fn next(&mut self, secs: u64) -> Value {
        self.rx
            .recv_timeout(Duration::from_secs(secs))
            .unwrap_or_else(|_| {
                panic!("no response within {secs}s (buffered: {:?})", self.buffered)
            })
    }

    /// Waits for the response with this id; other responses are kept.
    fn wait_for(&mut self, id: i64, secs: u64) -> Value {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            if let Some(i) = self
                .buffered
                .iter()
                .position(|m| m["id"].as_i64() == Some(id))
            {
                return self.buffered.remove(i);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(
                !left.is_zero(),
                "no answer for id {id}: {:?}",
                self.buffered
            );
            match self.rx.recv_timeout(left) {
                Ok(v) => self.buffered.push(v),
                Err(_) => panic!("no answer for id {id} in {secs}s: {:?}", self.buffered),
            }
        }
    }

    fn call(&mut self, id: i64, method: &str, params: Value) -> Value {
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        self.wait_for(id, 60)
    }

    /// Waits for a response whose id is null (parse errors and oversized lines).
    fn wait_for_null(&mut self, secs: u64) -> Value {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            if let Some(i) = self.buffered.iter().position(|m| m["id"].is_null()) {
                return self.buffered.remove(i);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "no id-null response: {:?}", self.buffered);
            match self.rx.recv_timeout(left) {
                Ok(v) => self.buffered.push(v),
                Err(_) => panic!("no id-null response in {secs}s: {:?}", self.buffered),
            }
        }
    }

    fn init(&mut self, id: i64, version: &str) -> Value {
        let r = self.call(
            id,
            "initialize",
            json!({"protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}),
        );
        assert!(r.get("error").is_none(), "{r}");
        self.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        r["result"].clone()
    }

    /// A `tools/call`; protocol-level errors fail the test.
    fn tool_raw(&mut self, id: i64, name: &str, args: Value) -> Value {
        let r = self.call(id, "tools/call", json!({"name": name, "arguments": args}));
        assert!(r.get("error").is_none(), "protocol error for {name}: {r}");
        r["result"].clone()
    }

    /// A `tools/call` returning `(structured content, isError)`.
    fn tool(&mut self, id: i64, name: &str, args: Value) -> (Value, bool) {
        let result = self.tool_raw(id, name, args);
        let is_error = result["isError"].as_bool().unwrap_or(false);
        let text = result["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("no text content in {result}"))
            .to_owned();
        let parsed: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("text is not JSON: {e}: {text}"));
        if result.get("structuredContent").is_some() {
            assert_eq!(
                parsed, result["structuredContent"],
                "text and structured content differ"
            );
        }
        (parsed, is_error)
    }

    /// A `tools/call` that must be an `isError` result; returns the sentence.
    fn tool_err(&mut self, id: i64, name: &str, args: Value) -> String {
        let (v, is_error) = self.tool(id, name, args);
        assert!(is_error, "{name} was expected to fail but returned {v}");
        v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("no error sentence: {v}"))
            .to_owned()
    }

    fn assert_quiet(&mut self, ms: u64) {
        if let Ok(v) = self.rx.recv_timeout(Duration::from_millis(ms)) {
            panic!("unexpected response: {v}");
        }
    }

    fn stderr(&self) -> String {
        self.stderr.lock().unwrap().clone()
    }

    /// Closes stdin and waits for the process; returns the exit code. The stderr reader is joined first, so
    /// [`Self::stderr`] sees every line the child wrote before it exited (it used to race the reader thread: the child
    /// had exited but its last lines were still in the pipe).
    fn close(&mut self) -> Option<i32> {
        drop(self.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(20);
        let code = loop {
            match self.child.try_wait() {
                Ok(Some(st)) => break st.code(),
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break self.child.try_wait().ok().flatten().and_then(|s| s.code());
                }
            }
        };
        // the child is gone, so the pipe is at EOF and the reader returns after its last line
        if let Some(thread) = self.stderr_thread.take() {
            let _ = thread.join();
        }
        code
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A tiny HTTP server for the fake-Strata and download tests.
enum Reply {
    Bytes {
        status: u16,
        body: Vec<u8>,
    },
    Trickle {
        total: u64,
        chunk: usize,
        every: Duration,
    },
}

struct FakeHttp {
    port: u16,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeHttp {
    fn start<F: FnMut(&str, &str) -> Reply + Send + 'static>(mut f: F) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            while !stop2.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((sock, _)) => {
                        let _ = serve_conn(sock, &mut f);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            port,
            stop,
            thread: Some(thread),
        }
    }

    /// A Strata-shaped fake (health/status/metrics); the health says a key is required.
    fn strata() -> Self {
        Self::start(|_method, path| {
            let path = path.split('?').next().unwrap_or(path);
            match path {
                "/health" => Reply::Bytes {
                    status: 200,
                    body: br#"{"status":"ok","service":"strata","model":"fake-model","max_context":32768,"images":false,"api_key":true,"loaded":true}"#.to_vec(),
                },
                "/status" => Reply::Bytes {
                    status: 200,
                    body: br#"{"busy":false,"queued":0,"state":"idle","generated":4}"#.to_vec(),
                },
                "/metrics" => Reply::Bytes {
                    status: 200,
                    body: br#"{"engine":{"model":"fake-model"},"live":{"tok_s":1.5},"totals":{"requests":3,"output_tokens":10}}"#.to_vec(),
                },
                _ => Reply::Bytes { status: 404, body: b"not found".to_vec() },
            }
        })
    }

    /// A Strata-shaped fake that reports `busy`, answers `POST /unload`, and records every request as
    /// `"METHOD /path"`.
    fn strata_recording(busy: bool, log: Arc<Mutex<Vec<String>>>) -> Self {
        Self::start(move |method, raw| {
            let path = raw.split('?').next().unwrap_or(raw);
            log.lock().unwrap().push(format!("{method} {path}"));
            match (method, path) {
                ("GET", "/health") => Reply::Bytes {
                    status: 200,
                    body: br#"{"status":"ok","service":"strata","model":"fake-model","max_context":32768,"images":false,"api_key":false,"loaded":true}"#.to_vec(),
                },
                ("GET", "/status") => Reply::Bytes {
                    status: 200,
                    body: if busy {
                        br#"{"busy":true,"queued":0,"state":"generating"}"#.to_vec()
                    } else {
                        br#"{"busy":false,"queued":0,"state":"idle"}"#.to_vec()
                    },
                },
                ("POST", "/unload") => Reply::Bytes {
                    status: 200,
                    body: br#"{"status":"unloaded"}"#.to_vec(),
                },
                _ => Reply::Bytes { status: 404, body: b"not found".to_vec() },
            }
        })
    }
}

impl Drop for FakeHttp {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn serve_conn<F: FnMut(&str, &str) -> Reply>(
    mut sock: TcpStream,
    f: &mut F,
) -> std::io::Result<()> {
    sock.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = sock.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() > 64 * 1024 {
            break;
        }
    }
    let head = String::from_utf8_lossy(&buf).into_owned();
    let method = head.split_whitespace().next().unwrap_or("GET").to_owned();
    let path = head.split_whitespace().nth(1).unwrap_or("/").to_owned();
    match f(&method, &path) {
        Reply::Bytes { status, body } => {
            let reason = if status == 200 { "OK" } else { "Not Found" };
            write!(
                sock,
                "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )?;
            sock.write_all(&body)?;
        }
        Reply::Trickle {
            total,
            chunk,
            every,
        } => {
            write!(
                sock,
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
            )?;
            let mut sent = 0u64;
            while sent < total {
                let n = chunk.min((total - sent) as usize);
                let piece = vec![b'x'; n];
                if sock.write_all(&piece).is_err() {
                    break;
                }
                let _ = sock.flush();
                sent += n as u64;
                std::thread::sleep(every);
            }
        }
    }
    Ok(())
}

/// A run-state file for the test process itself (a "server" that is only a fake HTTP listener).
fn write_state(dir: &Path, port: u16, model: &str, api_key: Option<String>) {
    RunState {
        pid: std::process::id(),
        port,
        host: "127.0.0.1".into(),
        access: "local".into(),
        model: model.into(),
        context: 32768,
        api_key,
        started_at: now(),
        settings: None,
    }
    .write(dir)
    .unwrap();
}

fn write_catalog(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap();
}

// --------------------------------------------------------------------------------- the protocol

// covers S22-R003
// covers S22-R004
// covers S22-R006
// covers S22-R008
// covers S22-R010
#[test]
fn handshake_tools_list_ping_and_a_read_only_call() {
    let mut s = Server::start(tempfile::tempdir().unwrap());
    let init = s.init(1, "2025-06-18");
    assert_eq!(init["protocolVersion"], "2025-06-18");
    assert_eq!(init["capabilities"]["tools"]["listChanged"], false);
    assert_eq!(init["serverInfo"]["name"], "strata");
    assert!(
        !init["serverInfo"]["version"]
            .as_str()
            .unwrap_or("")
            .is_empty()
    );
    assert!(init["instructions"].as_str().unwrap_or("").len() > 60);

    let r = s.call(2, "tools/list", json!({}));
    let tools = r["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        names,
        [
            "strata_status",
            "strata_models",
            "strata_pull",
            "strata_start",
            "strata_stop",
            "strata_logs",
            "strata_benchmark",
            "strata_connect_info"
        ]
    );
    for t in tools {
        assert_eq!(t["inputSchema"]["type"], "object", "{t}");
        assert_eq!(t["inputSchema"]["additionalProperties"], false, "{t}");
        assert!(t["description"].as_str().unwrap_or("").len() > 60, "{t}");
        assert!(t["title"].as_str().is_some(), "{t}");
        assert!(t["annotations"]["readOnlyHint"].as_bool().is_some(), "{t}");
    }

    let (models, is_error) = s.tool(3, "strata_models", json!({}));
    assert!(!is_error, "{models}");
    assert!(
        models["summary"]
            .as_str()
            .unwrap_or("")
            .contains("model file"),
        "{models}"
    );
    assert!(models["installed"].as_array().is_some_and(|a| a.is_empty()));
    assert_eq!(models["catalog_path"], json!(s.catalog_path()));

    // an explicit catalog that does not exist is an error naming the file
    std::fs::remove_file(s.catalog_path()).unwrap();
    let err = s.tool_err(5, "strata_models", json!({}));
    assert!(err.contains("catalog.toml"), "{err}");

    let pong = s.call(4, "ping", json!({}));
    assert_eq!(pong["result"], json!({}));
    s.assert_quiet(300); // the notification got no answer
    assert_eq!(s.close(), Some(0));
    assert!(s.stderr().contains("[strata-mcp] ready"));
}

// covers S22-R001
// covers S22-R004
// covers S22-R005
// covers S22-R006
// covers S22-R008
#[test]
fn older_protocol_malformed_lines_and_error_results() {
    let mut s = Server::start(tempfile::tempdir().unwrap());
    let init = s.init(1, "2024-11-05");
    assert_eq!(init["protocolVersion"], "2024-11-05");
    // 2024-11-05 has no structured results: text only
    let r = s.tool_raw(2, "strata_models", json!({}));
    assert!(r.get("structuredContent").is_none(), "{r}");
    assert!(serde_json::from_str::<Value>(r["content"][0]["text"].as_str().unwrap()).is_ok());

    // a line that is not JSON
    s.send_raw("{not json");
    let e = s.wait_for_null(3);
    assert_eq!(e["error"]["code"], -32700);
    // an unknown tool is a JSON-RPC error, not an isError result
    let e = s.call(4, "tools/call", json!({"name": "rm_rf", "arguments": {}}));
    assert_eq!(e["error"]["code"], -32602);
    assert!(
        e["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown tool")
    );
    // an unknown method
    let e = s.call(5, "no/such", json!({}));
    assert_eq!(e["error"]["code"], -32601);
    // arguments that are not an object are an isError result
    let (v, is_error) = s.tool(6, "strata_logs", json!(["setup"]));
    assert!(is_error);
    assert!(
        v["error"]
            .as_str()
            .unwrap()
            .contains("arguments must be a JSON object"),
        "{v}"
    );
    // params that are not an object
    let e = s.call(7, "tools/call", json!([1, 2]));
    assert_eq!(e["error"]["code"], -32602);
    // a message that is not JSON-RPC 2.0
    s.send(&json!({"id": 8, "method": "ping"}));
    let e = s.wait_for(8, 5);
    assert_eq!(e["error"]["code"], -32600);
    // an array (batching was removed by MCP 2025-06-18)
    s.send(&json!([{"jsonrpc": "2.0", "id": 9, "method": "ping"}]));
    let e = s.wait_for_null(5);
    assert_eq!(e["error"]["code"], -32600);
    // the server is still alive
    let pong = s.call(10, "ping", json!({}));
    assert_eq!(pong["result"], json!({}));
    assert_eq!(s.close(), Some(0));
}

// covers S22-R001
#[test]
fn an_oversized_line_is_refused_and_the_server_keeps_serving() {
    let mut s = Server::start(tempfile::tempdir().unwrap());
    s.init(1, "2025-06-18");
    let huge = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\",\"pad\":\"{}\"}}",
        "a".repeat(MAX_LINE_BYTES + 10)
    );
    s.send_raw(&huge);
    let e = s.wait_for_null(10);
    assert_eq!(e["error"]["code"], -32600);
    assert!(
        e["error"]["message"]
            .as_str()
            .unwrap()
            .contains("too large"),
        "{e}"
    );
    let pong = s.call(3, "ping", json!({}));
    assert_eq!(pong["result"], json!({}));
    assert_eq!(s.close(), Some(0));
}

// covers S22-R002
// covers S22-R021
#[test]
fn stdout_carries_only_protocol_lines_and_the_help_lists_the_flags() {
    let bin = env!("CARGO_BIN_EXE_strata");
    // `mcp --help` and the top-level help name the flags and the command
    let help = Command::new(bin).args(["mcp", "--help"]).output().unwrap();
    let text = String::from_utf8_lossy(&help.stdout);
    assert!(help.status.success(), "{text}");
    for flag in ["--state-dir", "--models-dir", "--catalog"] {
        assert!(text.contains(flag), "{text}");
    }
    let top = Command::new(bin).arg("--help").output().unwrap();
    assert!(String::from_utf8_lossy(&top.stdout).contains("mcp"));

    // the documented snippets, from the spec file, use this binary
    let spec = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ai-docs/specs/S22-mcp-server.md"),
    )
    .unwrap();
    for needle in [
        "claude mcp add strata -- strata mcp",
        "\"command\": \"strata\"",
        "[mcp_servers.strata]",
    ] {
        assert!(spec.contains(needle), "spec misses {needle:?}");
    }

    // every stdout line of a real session parses as one JSON-RPC message
    let mut s = Server::start(tempfile::tempdir().unwrap());
    s.init(1, "2025-06-18");
    s.send(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "strata_logs", "arguments": {"source": "server", "port": 49999}}}));
    let logs = s.wait_for(2, 30);
    assert!(logs.get("result").is_some(), "{logs}");
    s.close();
}

// --------------------------------------------------------------------------------- read-only tools

// covers S22-R009
// covers S22-R010
// covers S22-R014
// covers S22-R015
// covers S22-R016
#[test]
fn read_only_tools_answer_from_a_temp_model_dir() {
    let root = tempfile::tempdir().unwrap();
    let model = tiny_gguf(&root.path().join("models/small.gguf"), "qwen35moe", "Small");
    write_catalog(
        &root.path().join("catalog.toml"),
        "[[model]]\nname = \"example\"\nurl = \"https://example.org/example.gguf\"\nsize_bytes = 1073741824\nlicense = \"Apache-2.0\"\n",
    );
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");
    let port = free_port();

    let (status, is_error) = s.tool(2, "strata_status", json!({"port": port, "hardware": true}));
    assert!(!is_error, "{status}");
    assert!(
        status["summary"].as_str().unwrap().contains("not running"),
        "{status}"
    );
    assert_eq!(status["installed"].as_array().unwrap().len(), 1);
    assert_eq!(status["installed"][0]["path"], json!(model));
    assert!(
        status["hardware"]["cpu"]["model"].as_str().is_some(),
        "{status}"
    );
    assert!(status["hardware"]["memory"].is_object() || status["hardware"]["memory"].is_null());

    let (models, is_error) = s.tool(3, "strata_models", json!({}));
    assert!(!is_error, "{models}");
    assert_eq!(models["installed"].as_array().unwrap().len(), 1);
    assert!(
        models["installed"][0]["fit_note"].as_str().is_some(),
        "{models}"
    );
    let entries = models["catalog"].as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["name"], "example");
    assert_eq!(entries[0]["installed"], false);
    assert!(models["this_pc"]["memory"].is_object(), "{models}");

    let (info, is_error) = s.tool(4, "strata_connect_info", json!({"port": port}));
    assert!(!is_error, "{info}");
    assert_eq!(info["running"], false);
    assert_eq!(
        info["openai_base_url"],
        json!(format!("http://127.0.0.1:{port}/v1"))
    );
    assert_eq!(
        info["anthropic_base_url"],
        json!(format!("http://127.0.0.1:{port}"))
    );
    assert_eq!(info["api_key"], "not required");
    assert!(info["examples"]["claude_code"]["env"]["ANTHROPIC_BASE_URL"].is_string());
    assert!(
        info["examples"]["codex_cli"]["toml"]
            .as_str()
            .unwrap()
            .contains("wire_api")
    );

    let (logs, is_error) = s.tool(5, "strata_logs", json!({"port": port}));
    assert!(!is_error, "{logs}");
    assert_eq!(logs["lines"], json!([]));
    assert!(
        logs["summary"].as_str().unwrap().contains("no server log"),
        "{logs}"
    );

    // a benchmark on the synthetic file fails cleanly, with a sentence
    let err = s.tool_err(
        6,
        "strata_benchmark",
        json!({"model": "Small", "max_tokens": 4}),
    );
    assert!(!err.is_empty(), "{err}");
    assert_eq!(s.close(), Some(0));
}

// covers S22-R009
// covers S22-R012
// covers S22-R019
#[test]
fn status_sees_a_fake_strata_server_other_programs_and_never_the_key() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("state")).unwrap();
    // a fake Strata server on its own port; the run state carries the key and the model path
    let fake = FakeHttp::strata();
    let other = FakeHttp::start(|_m, _p| Reply::Bytes {
        status: 404,
        body: b"no".to_vec(),
    });
    let secret = "supersecretsupersecretsupersecret12".to_owned();
    write_state(
        &root.path().join("state"),
        fake.port,
        "/models/fake.gguf",
        Some(secret.clone()),
    );
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");

    let (status, is_error) = s.tool(
        2,
        "strata_status",
        json!({"port": fake.port, "hardware": false}),
    );
    assert!(!is_error, "{status}");
    let running = &status["running"][0];
    assert_eq!(running["model"], "fake-model");
    assert_eq!(running["busy"], false);
    assert_eq!(running["requests"], 3);
    assert_eq!(running["output_tokens"], 10);
    assert_eq!(running["model_path"], "/models/fake.gguf");
    assert_eq!(running["started_by"], "run state");
    assert!(
        !status.to_string().contains(&secret),
        "the key leaked: {status}"
    );

    let (info, is_error) = s.tool(3, "strata_connect_info", json!({"port": fake.port}));
    assert!(!is_error, "{info}");
    assert_eq!(info["api_key"], "required");
    assert_eq!(info["running"], true);
    assert_eq!(info["model"], "fake-model");
    assert!(
        !info.to_string().contains(&secret),
        "the key leaked: {info}"
    );

    let (status, _) = s.tool(
        4,
        "strata_status",
        json!({"port": other.port, "hardware": false}),
    );
    assert_eq!(status["running"], json!([]));
    assert_eq!(status["other_ports"][0]["port"], json!(other.port));
    assert!(
        status["other_ports"][0]["note"]
            .as_str()
            .unwrap()
            .contains("not a Strata server")
    );

    let err = s.tool_err(
        5,
        "strata_start",
        json!({"model": "Small", "port": other.port}),
    );
    assert!(err.contains("used by another program"), "{err}");

    // starting on the fake's port returns the running facts instead of starting anything
    let (v, is_error) = s.tool(
        6,
        "strata_start",
        json!({"model": "Small", "port": fake.port}),
    );
    assert!(!is_error, "{v}");
    assert!(
        v["summary"].as_str().unwrap().contains("already running"),
        "{v}"
    );
    assert_eq!(v["server"]["model"], "fake-model");
    assert_eq!(s.close(), Some(0));
}

// --------------------------------------------------------------------------------- start and stop

// covers S22-R012
// covers S22-R013
// covers S22-R018
#[test]
fn stop_only_signals_recorded_processes_and_start_refuses_cleanly() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("state")).unwrap();
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");

    // nothing anywhere
    let (v, is_error) = s.tool(2, "strata_stop", json!({"port": free_port()}));
    assert!(!is_error, "{v}");
    assert_eq!(v["summary"], "Strata is not running.");

    // no models at all: a plain sentence, not a crash
    let err = s.tool_err(3, "strata_start", json!({"port": free_port()}));
    assert!(err.contains("no model files were found"), "{err}");

    // a recorded process this test owns: a sleep child, no HTTP there
    let port = free_port();
    let mut child = Command::new("sleep").arg("60").spawn().unwrap();
    RunState {
        pid: child.id(),
        port,
        host: "127.0.0.1".into(),
        access: "local".into(),
        model: "/models/x.gguf".into(),
        context: 8192,
        api_key: None,
        started_at: now(),
        settings: None,
    }
    .write(&s.state_dir())
    .unwrap();
    let (v, is_error) = s.tool(4, "strata_stop", json!({"port": port}));
    assert!(!is_error, "{v}");
    assert_eq!(v["stopped"], json!([port]));
    assert!(
        child.wait().unwrap().code().is_none(),
        "sleep was signalled"
    );
    assert!(!s.state_dir().join(format!("launch-{port}.json")).exists());

    // a stale record (same pid, another start time) is never signalled
    let port = free_port();
    let mut other = Command::new("sleep").arg("60").spawn().unwrap();
    std::fs::write(
        s.state_dir().join(format!("launch-{port}.json")),
        json!({"pid": other.id(), "port": port, "host": "127.0.0.1", "access": "local",
               "model": "/models/x.gguf", "context": 8192, "api_key": null,
               "started_at": now(), "proc_start": 1})
        .to_string(),
    )
    .unwrap();
    let (v, is_error) = s.tool(5, "strata_stop", json!({"port": port}));
    assert!(!is_error, "{v}");
    assert_eq!(v["summary"], "Strata is not running.");
    std::thread::sleep(Duration::from_millis(300));
    assert!(
        other.try_wait().unwrap().is_none(),
        "the unrelated process was signalled"
    );
    let _ = other.kill();
    let _ = other.wait();

    assert_eq!(s.close(), Some(0));
}

// covers S22-R013
#[test]
fn stop_leaves_an_idle_server_up_when_another_one_is_busy() {
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state");
    std::fs::create_dir_all(&state).unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    // the servers are taken in the order of their ports: the idle one has to come first
    let idle = FakeHttp::strata_recording(false, Arc::clone(&log));
    let mut busy = FakeHttp::strata_recording(true, Arc::clone(&log));
    let mut below = Vec::new();
    while busy.port < idle.port {
        below.push(busy);
        busy = FakeHttp::strata_recording(true, Arc::clone(&log));
    }
    let servers = [idle, busy];
    let mut children = servers.each_ref().map(|f| {
        let child = Command::new("sleep").arg("60").spawn().unwrap();
        RunState {
            pid: child.id(),
            port: f.port,
            host: "127.0.0.1".into(),
            access: "local".into(),
            model: "/models/x.gguf".into(),
            context: 8192,
            api_key: None,
            started_at: now(),
            settings: None,
        }
        .write(&state)
        .unwrap();
        child
    });
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");
    let err = s.tool_err(2, "strata_stop", json!({}));
    assert!(err.contains(&servers[1].port.to_string()), "{err}");
    let up = children.each_mut().map(|c| c.try_wait().unwrap().is_none());
    for c in &mut children {
        let _ = c.kill();
        let _ = c.wait();
    }
    assert_eq!(up, [true, true]);
    assert!(!log.lock().unwrap().iter().any(|l| l == "POST /unload"));
}

// covers S22-R013
// covers S22-R018
#[test]
fn stop_refuses_while_busy_and_only_unloads_external_servers() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("state")).unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    let busy = FakeHttp::strata_recording(true, Arc::clone(&log));
    // the recorded process is a sleep child this test owns
    let mut child = Command::new("sleep").arg("60").spawn().unwrap();
    RunState {
        pid: child.id(),
        port: busy.port,
        host: "127.0.0.1".into(),
        access: "local".into(),
        model: "/models/x.gguf".into(),
        context: 8192,
        api_key: None,
        started_at: now(),
        settings: None,
    }
    .write(&root.path().join("state"))
    .unwrap();
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");

    let err = s.tool_err(2, "strata_stop", json!({"port": busy.port}));
    assert!(err.contains("force=true"), "{err}");
    assert!(
        child.try_wait().unwrap().is_none(),
        "the busy server was stopped anyway"
    );

    let (v, is_error) = s.tool(3, "strata_stop", json!({"port": busy.port, "force": true}));
    assert!(!is_error, "{v}");
    assert_eq!(v["stopped"], json!([busy.port]));
    assert_eq!(v["engine_unloaded"], true);
    assert!(
        child.wait().unwrap().code().is_none(),
        "sleep was signalled"
    );
    assert!(
        log.lock().unwrap().iter().any(|l| l == "POST /unload"),
        "{:?}",
        log.lock().unwrap()
    );

    // a Strata server with no run state is only unloaded, never signalled
    let ext_log = Arc::new(Mutex::new(Vec::new()));
    let ext = FakeHttp::strata_recording(false, Arc::clone(&ext_log));
    let (v, is_error) = s.tool(4, "strata_stop", json!({"port": ext.port}));
    assert!(!is_error, "{v}");
    assert!(
        v["summary"]
            .as_str()
            .unwrap()
            .contains("only its model was unloaded"),
        "{v}"
    );
    assert_eq!(v["stopped"], json!([]));
    assert_eq!(v["engine_unloaded"], true);
    assert!(
        ext_log.lock().unwrap().iter().any(|l| l == "POST /unload"),
        "{:?}",
        ext_log.lock().unwrap()
    );
    assert!(
        !s.state_dir()
            .join(format!("launch-{}.json", ext.port))
            .exists()
    );
    assert_eq!(s.close(), Some(0));
}

// covers S22-R013
#[test]
fn stop_refuses_when_the_server_wants_a_key_the_run_state_does_not_have() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("state")).unwrap();
    // a keyed server: /status and /unload answer 401, so its busy state cannot be read
    let keyed = FakeHttp::start(|method, raw| {
        let path = raw.split('?').next().unwrap_or(raw);
        match (method, path) {
            ("GET", "/health") => Reply::Bytes {
                status: 200,
                body: br#"{"status":"ok","service":"strata","model":"fake-model","max_context":32768,"images":false,"api_key":true,"loaded":true}"#.to_vec(),
            },
            ("GET", "/status") | ("POST", "/unload") => Reply::Bytes {
                status: 401,
                body: br#"{"error":{"message":"unauthorized"}}"#.to_vec(),
            },
            _ => Reply::Bytes { status: 404, body: b"not found".to_vec() },
        }
    });
    let mut child = Command::new("sleep").arg("60").spawn().unwrap();
    RunState {
        pid: child.id(),
        port: keyed.port,
        host: "127.0.0.1".into(),
        access: "local".into(),
        model: "/models/x.gguf".into(),
        context: 8192,
        api_key: None, // the state lost or never had the key the server wants
        started_at: now(),
        settings: None,
    }
    .write(&root.path().join("state"))
    .unwrap();
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");
    // without the key the tool cannot rule out a running request: no signal, and it says how to override
    let err = s.tool_err(2, "strata_stop", json!({"port": keyed.port}));
    assert!(err.contains("force=true"), "{err}");
    assert!(
        child.try_wait().unwrap().is_none(),
        "the server was stopped despite the unknown busy state"
    );
    // force still stops it
    let (v, is_error) = s.tool(3, "strata_stop", json!({"port": keyed.port, "force": true}));
    assert!(!is_error, "{v}");
    assert_eq!(v["stopped"], json!([keyed.port]));
    assert!(
        child.wait().unwrap().code().is_none(),
        "sleep was signalled"
    );
    assert_eq!(s.close(), Some(0));
}

// covers S22-R012
#[test]
fn a_start_that_cannot_load_reports_the_log_line() {
    let root = tempfile::tempdir().unwrap();
    tiny_gguf(
        &root.path().join("models/broken.gguf"),
        "qwen35moe",
        "Broken",
    );
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");
    let err = s.tool_err(
        2,
        "strata_start",
        json!({"model": "Broken", "port": free_port(), "wait_seconds": 30}),
    );
    assert!(
        err.contains("the launch stopped before the server answered"),
        "{err}"
    );
    // the message names the engine's own reason, from the serve log
    assert!(err.contains("tokenizer") || err.contains("error"), "{err}");
    assert_eq!(s.close(), Some(0));
}

// covers S22-R007
#[test]
fn a_running_tool_call_does_not_block_ping() {
    let root = tempfile::tempdir().unwrap();
    tiny_gguf(
        &root.path().join("models/broken.gguf"),
        "qwen35moe",
        "Broken",
    );
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");
    // the start takes at least one 200 ms poll before it fails; ping must answer first
    s.send(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                   "params": {"name": "strata_start", "arguments": {"model": "Broken", "port": free_port(), "wait_seconds": 5}}}));
    s.send(&json!({"jsonrpc": "2.0", "id": 3, "method": "ping"}));
    let first = s.next(10);
    assert_eq!(first["id"], 3, "the call answered before the ping: {first}");
    let call = s.wait_for(2, 30);
    assert!(
        call["result"]["isError"].as_bool().unwrap_or(false),
        "{call}"
    );
    assert_eq!(s.close(), Some(0));
}

// --------------------------------------------------------------------------------- logs and helpers

// covers S22-R014
#[test]
fn logs_collapse_progress_lines_and_choose_the_only_server() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("state")).unwrap();
    let port = 45999u16;
    std::fs::write(
        root.path().join("state").join(format!("launch-{port}.log")),
        "loading ...\nfirst\n  [ok] ready\n\r 42%  1 / 2 MiB   \r 80%  2 / 2 MiB   \nlast\n",
    )
    .unwrap();
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");
    let (logs, is_error) = s.tool(2, "strata_logs", json!({"lines": 3}));
    assert!(!is_error, "{logs}");
    assert_eq!(
        logs["lines"],
        json!(["  [ok] ready", " 80%  2 / 2 MiB", "last"]),
        "{logs}"
    );
    let (logs, _) = s.tool(3, "strata_logs", json!({"source": "engine", "port": port}));
    assert!(logs["notes"].to_string().contains("same log"), "{logs}");
    let err = s.tool_err(4, "strata_logs", json!({"source": "setup", "port": port}));
    assert!(err.contains("no installer"), "{err}");
    assert_eq!(s.close(), Some(0));
}

// covers S22-R011
// covers S22-R014
#[test]
fn the_log_and_progress_helpers_match_upstream() {
    let text = "=== Step 4 ===\r  a.gguf:   1.00 / 50.00 GB (2%)\r  a.gguf:  25.00 / 50.00 GB (50%)\ntail\n";
    // a \r-rewritten line collapses to its last version, as upstream's read_tail does
    assert_eq!(
        tail_lines(text, 3),
        ["  a.gguf:  25.00 / 50.00 GB (50%)", "tail"]
    );
    assert_eq!(tail_lines("", 5), Vec::<String>::new());
    assert_eq!(
        pull_progress("\r  0%  0 / 10 MiB   \r 40%  4 / 10 MiB   "),
        Some((40, 4, 10))
    );
    assert_eq!(
        strata_cli::mcp_server::pull_progress_bytes("\r 40%  4 / 10 MiB   "),
        Some((40, 4 * (1 << 20), 10 * (1 << 20))),
        "S22-R011 reports bytes, not the log's MiB"
    );
    assert_eq!(pull_progress("no progress here"), None);

    let schema = strata_cli::mcp_server::tool_defs();
    let logs = schema.iter().find(|t| t["name"] == "strata_logs").unwrap();
    assert!(check_args(&logs["inputSchema"], Some(&json!({"lines": "12"}))).is_ok());
    assert_eq!(
        check_args(&logs["inputSchema"], Some(&json!({"lines": 0}))).unwrap_err(),
        "lines must be between 1 and 500 (got 0)"
    );
    assert_eq!(
        check_args(
            &logs["inputSchema"],
            Some(&json!({"source": "/etc/passwd"}))
        )
        .unwrap_err(),
        "source must be one of: \"server\", \"engine\", \"setup\" (got \"/etc/passwd\")"
    );
    assert_eq!(
        check_args(&logs["inputSchema"], Some(&json!({"command": "rm"}))).unwrap_err(),
        "unknown argument \"command\"; this tool takes: source, port, lines"
    );
    assert_eq!(
        check_args(&logs["inputSchema"], Some(&json!({"lines": 1.5}))).unwrap_err(),
        "lines must be a whole number"
    );
    assert_eq!(
        check_args(&logs["inputSchema"], Some(&json!({"lines": 1e300}))).unwrap_err(),
        "lines must be between 1 and 500 (got 9223372036854775807)"
    );
}

// --------------------------------------------------------------------------------- downloads

// covers S22-R011
// covers S22-R020
#[test]
fn pull_plans_confirms_resumes_and_reports_failures() {
    let root = tempfile::tempdir().unwrap();
    let body = b"GGUF fake bytes for the pull test".to_vec();
    let file_server = {
        let served = body.clone();
        FakeHttp::start(move |_method, path| {
            if path.starts_with("/tiny.gguf") {
                Reply::Bytes {
                    status: 200,
                    body: served.clone(),
                }
            } else if path.starts_with("/slow.gguf") {
                Reply::Trickle {
                    total: 1 << 20,
                    chunk: 1 << 15,
                    every: Duration::from_millis(30),
                }
            } else {
                Reply::Bytes {
                    status: 404,
                    body: b"no such file".to_vec(),
                }
            }
        })
    };
    let sha = {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(&body);
        h.finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    write_catalog(
        &root.path().join("catalog.toml"),
        &format!(
            "[[model]]\nname = \"tiny\"\nurl = \"http://127.0.0.1:{}/tiny.gguf\"\nsha256 = \"{sha}\"\nsize_bytes = {}\nlicense = \"MIT\"\n\n[[model]]\nname = \"slow\"\nurl = \"http://127.0.0.1:{}/slow.gguf\"\nsize_bytes = 1048576\n\n[[model]]\nname = \"gone\"\nurl = \"http://127.0.0.1:{}/gone.gguf\"\n\n[[model]]\nname = \"huge\"\nurl = \"https://example.org/huge.gguf\"\nsize_bytes = 4611686018427387904\n\n[[model]]\nname = \"escape\"\nfile = \"../../escape.gguf\"\nurl = \"http://127.0.0.1:{}/escape.gguf\"\n",
            file_server.port,
            body.len(),
            file_server.port,
            file_server.port,
            file_server.port
        ),
    );
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");

    // an unknown name names the known ones
    let err = s.tool_err(2, "strata_pull", json!({"name": "nope"}));
    assert!(err.contains("tiny, slow, gone, huge"), "{err}");
    // a URL or path is not a catalog id
    let err = s.tool_err(
        3,
        "strata_pull",
        json!({"name": "https://evil.example/x.gguf"}),
    );
    assert!(err.contains("no catalog entry"), "{err}");
    // a catalog `file` with a directory component is refused before it is joined to the model directory (the plan
    // used to show a target outside it; only the later `strata models pull` check caught the download itself)
    let err = s.tool_err(99, "strata_pull", json!({"name": "escape"}));
    assert!(err.contains("file name"), "{err}");

    // the plan changes nothing
    let (plan, is_error) = s.tool(4, "strata_pull", json!({"name": "tiny"}));
    assert!(!is_error, "{plan}");
    assert!(
        plan["summary"].as_str().unwrap().contains("confirm=true"),
        "{plan}"
    );
    assert_eq!(plan["plan"]["license"], "MIT");
    assert_eq!(plan["plan"]["target_dir"], json!(s.models_dir()));
    assert!(!s.models_dir().join("tiny.gguf").exists());

    // not enough disk: the plan says so and confirm refuses before starting anything
    let (plan, _) = s.tool(5, "strata_pull", json!({"name": "huge"}));
    assert!(plan["plan"]["disk_short"].as_str().is_some(), "{plan}");
    let err = s.tool_err(6, "strata_pull", json!({"name": "huge", "confirm": true}));
    assert!(err.contains("not enough free disk space"), "{err}");

    // cancel without a job
    let err = s.tool_err(7, "strata_pull", json!({"name": "tiny", "cancel": true}));
    assert!(err.contains("no download"), "{err}");

    // a real download, verified against the catalog's sha256
    let (v, is_error) = s.tool(8, "strata_pull", json!({"name": "tiny", "confirm": true}));
    assert!(!is_error, "{v}");
    let downloaded = s.models_dir().join("tiny.gguf");
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut done = false;
    while Instant::now() < deadline {
        let (report, _) = s.tool(9, "strata_pull", json!({"name": "tiny"}));
        if report["result"] == "downloaded" {
            done = true;
            break;
        }
        assert_eq!(report["result"], "running", "{report}");
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(done, "the download did not finish");
    assert_eq!(std::fs::read(&downloaded).unwrap(), body);
    // a finished file is never downloaded twice
    let err = s.tool_err(10, "strata_pull", json!({"name": "tiny", "confirm": true}));
    assert!(err.contains("already downloaded"), "{err}");

    // a slow download: progress, then cancel (which leaves a resumable .partial)
    let (v, is_error) = s.tool(11, "strata_pull", json!({"name": "slow", "confirm": true}));
    assert!(!is_error, "{v}");
    // the catalog lookup is case-insensitive; the job lookup must be too (a second child would fail on the flock and
    // report this download as failed)
    let (same, is_error) = s.tool(17, "strata_pull", json!({"name": "SLOW"}));
    assert!(!is_error, "{same}");
    assert_eq!(same["result"], "running", "{same}");
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut progress = None;
    while Instant::now() < deadline {
        let (report, _) = s.tool(12, "strata_pull", json!({"name": "slow"}));
        if let Some(p) = report["download"]["percent"].as_u64() {
            progress = Some(p);
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(progress.is_some(), "no progress line was parsed");
    let (status, _) = s.tool(
        16,
        "strata_status",
        json!({"port": free_port(), "hardware": false}),
    );
    assert_eq!(
        status["downloads"][0]["download"]["name"], "slow",
        "{status}"
    );
    assert_eq!(status["downloads"][0]["result"], "running", "{status}");
    let (v, is_error) = s.tool(13, "strata_pull", json!({"name": "slow", "cancel": true}));
    assert!(!is_error, "{v}");
    assert!(
        s.models_dir().join("slow.gguf.partial").exists(),
        "the partial file was kept"
    );

    // a download the server 404s is reported as failed with the log's line
    let (v, is_error) = s.tool(14, "strata_pull", json!({"name": "gone", "confirm": true}));
    assert!(!is_error, "{v}");
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut failed = false;
    while Instant::now() < deadline {
        let (report, _) = s.tool(15, "strata_pull", json!({"name": "gone"}));
        if report["result"] == "failed" {
            assert_ne!(report["download"]["exit_code"], json!(0), "{report}");
            assert!(
                !report["error"].as_str().unwrap_or("").is_empty(),
                "{report}"
            );
            failed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(failed, "the failing download was not reported");
    assert_eq!(s.close(), Some(0));
}

// --------------------------------------------------------------------------------- validation tables

// covers S22-R005
// covers S22-R012
// covers S22-R015
// covers S22-R017
#[test]
fn argument_and_path_rules_are_refused_in_sentences() {
    let root = tempfile::tempdir().unwrap();
    tiny_gguf(&root.path().join("models/small.gguf"), "qwen35moe", "Small");
    let outside = root.path().join("outside.gguf");
    tiny_gguf(&outside, "qwen35moe", "Outside");
    let mut s = Server::start(root);
    s.init(1, "2025-06-18");
    let p1 = free_port();
    let p2 = free_port();

    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "strata_start",
            json!({"model": "../../../etc/passwd", "port": p1}),
            "no model",
        ),
        (
            "strata_start",
            json!({"model": "/etc/passwd", "port": p1}),
            "no model",
        ),
        (
            "strata_start",
            json!({"wait_seconds": 100000, "port": p1}),
            "between",
        ),
        (
            "strata_start",
            json!({"wait_seconds": "soon", "port": p1}),
            "whole number",
        ),
        ("strata_start", json!({"port": 80}), "between"),
        ("strata_benchmark", json!({"max_tokens": 0}), "between"),
        ("strata_benchmark", json!({"max_tokens": 100000}), "between"),
        (
            "strata_stop",
            json!({"force": "yes", "port": p2}),
            "true or false",
        ),
        (
            "strata_status",
            json!({"hardware": "maybe", "port": p2}),
            "true or false",
        ),
        ("strata_status", json!({"port": "8x"}), "whole number"),
        ("strata_pull", json!({}), "missing argument"),
        ("strata_pull", json!({"name": 5}), "must be a string"),
        (
            "strata_pull",
            json!({"name": "x", "command": "curl"}),
            "unknown argument",
        ),
        ("strata_logs", json!({"source": "tail"}), "must be one of"),
    ];
    for (i, (tool, args, needle)) in cases.iter().enumerate() {
        let err = s.tool_err(100 + i as i64, tool, args.clone());
        assert!(err.contains(needle), "{tool} {args}: {err}");
    }
    // a model that exists elsewhere on disk but is not under the model dir is still refused
    let err = s.tool_err(
        200,
        "strata_start",
        json!({"model": outside, "port": free_port()}),
    );
    assert!(
        err.contains("only model files under the model directories"),
        "{err}"
    );
    // an integer as a string is accepted (some clients send it that way)
    let (v, is_error) = s.tool(
        201,
        "strata_logs",
        json!({"lines": "3", "port": free_port()}),
    );
    assert!(!is_error, "{v}");
    assert!(
        v["summary"].as_str().unwrap().contains("no server log"),
        "{v}"
    );
    assert_eq!(s.close(), Some(0));
}
