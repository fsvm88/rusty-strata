//! S12g: the MCP client hub over stdio and Streamable HTTP.
#![allow(missing_docs)]

mod common;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use common::mcp::{entries, fake, fake_bin, wait_entries, with_log};
use serde_json::{Value, json};
use strata_config::Config;
use strata_server::mcp::{Hub, McpError, McpSettings, ServerSpec, TransportSpec, result_text};
use tokio::io::AsyncBufReadExt;
use tokio::process::Command;

async fn started(settings: McpSettings) -> Hub {
    let hub = Hub::start(settings);
    hub.wait_ready(Duration::from_secs(15)).await;
    hub
}

fn settings(servers: Vec<ServerSpec>) -> McpSettings {
    McpSettings {
        timeout: Duration::from_secs(5),
        start_timeout: Duration::from_secs(5),
        servers,
        ..McpSettings::default()
    }
}

struct HttpFake {
    child: tokio::process::Child,
    url: String,
    log: PathBuf,
    _dir: tempfile::TempDir,
}

impl Drop for HttpFake {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

async fn start_http_fake() -> HttpFake {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let mut child = Command::new(fake_bin())
        .args(["--http", "0"])
        .env("FAKE_MCP_LOG", &log)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn the fake HTTP server");
    let stdout = child.stdout.take().expect("the fake server's stdout");
    let mut lines = tokio::io::BufReader::new(stdout).lines();
    let line = tokio::time::timeout(Duration::from_secs(10), lines.next_line())
        .await
        .expect("the fake HTTP server printed its address")
        .expect("read the address line")
        .expect("an address line");
    let url = line
        .split_whitespace()
        .last()
        .expect("a URL after 'listening on'")
        .to_owned();
    assert!(url.starts_with("http://127.0.0.1:"), "{line}");
    HttpFake {
        child,
        url,
        log,
        _dir: dir,
    }
}

// covers S12g-R005 S12g-R008
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn initialize_and_list_every_page() {
    let hub = started(settings(vec![
        fake("fake", &[]),
        fake("paged", &["--page", "4"]),
    ]))
    .await;
    let status = hub.status();
    let servers = status["servers"].as_array().unwrap();
    assert_eq!(servers.len(), 2);
    for server in servers {
        assert_eq!(server["status"], "ready", "{server}");
        assert_eq!(server["transport"], "stdio");
        assert_eq!(server["error"], Value::Null);
        assert_eq!(server["info"]["name"], "fake");
        assert_eq!(server["info"]["version"], "0.1");
        assert_eq!(server["info"]["protocol"], "2025-06-18");
        assert_eq!(server["tools"].as_array().unwrap().len(), 6, "{server}");
    }
    // the default pages two tools at a time, the other four; both lists are complete and in order
    let want = ["echo", "fail", "sleep", "big", "die", "add"];
    for server in servers {
        let names: Vec<&str> = server["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["tool"].as_str().unwrap())
            .collect();
        assert_eq!(names, want, "{server}");
    }
    assert_eq!(servers[0]["tools"][0]["name"], "fake__echo");
    assert_eq!(hub.tools().len(), 12);
    assert_eq!(status["tools"], 12);
    hub.close().await;
}

// covers S12g-R011
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn namespaced_openai_tools() {
    let hub = started(settings(vec![
        fake("fake", &[]),
        fake("paged", &["--page", "4"]),
    ]))
    .await;
    let tools = hub.tools();
    let echo = tools
        .iter()
        .find(|tool| tool.route == "fake__echo")
        .expect("fake__echo");
    assert_eq!(echo.server, "fake");
    assert_eq!(echo.tool, "echo");
    assert_eq!(echo.description, "Returns the text it is given.");
    let openai = echo.openai();
    assert_eq!(openai["type"], "function");
    assert_eq!(openai["function"]["name"], "fake__echo");
    assert_eq!(
        openai["function"]["parameters"]["properties"]["text"]["type"],
        "string"
    );
    assert!(tools.iter().any(|tool| tool.route == "paged__echo"));
    hub.close().await;
}

// covers S12g-R005 S12g-R011 S12g-R019
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_server_that_fails_is_left_out() {
    let hub = started(settings(vec![
        fake("fake", &[]),
        fake("broken", &["--crash-at-start"]),
        ServerSpec::stdio("missing", "strata-no-such-program-xyz"),
    ]))
    .await;
    let status = hub.status();
    let servers = status["servers"].as_array().unwrap();
    let by = |name: &str| {
        servers
            .iter()
            .find(|server| server["name"] == name)
            .unwrap_or_else(|| panic!("no server {name}: {status}"))
    };
    assert_eq!(by("broken")["status"], "failed");
    let error = by("broken")["error"].as_str().unwrap();
    assert!(
        error.contains("cannot start: missing configuration"),
        "{error}"
    );
    assert_eq!(by("missing")["status"], "failed");
    let error = by("missing")["error"].as_str().unwrap();
    assert!(error.contains("could not start"), "{error}");
    assert_eq!(by("fake")["status"], "ready");
    assert_eq!(status["tools"], 6);
    assert_eq!(status["settings"]["timeout_s"], 5.0);
    assert_eq!(status["settings"]["max_result_chars"], 20_000);
    assert_eq!(status["settings"]["max_rounds"], 8);
    assert!(hub.tools().iter().all(|tool| tool.server == "fake"));
    hub.close().await;
}

// covers S12g-R012 S12g-R013
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn call_returns_text_and_route_metadata() {
    let hub = started(settings(vec![fake("fake", &[])])).await;
    let result = hub
        .call("fake__echo", json!({"text": "hello wörld"}), None)
        .await
        .unwrap();
    assert!(!result.is_error);
    assert_eq!(result.text, "hello wörld");
    assert_eq!(result.server.as_deref(), Some("fake"));
    assert_eq!(result.tool, "echo");
    assert_eq!(result.chars, "hello wörld".chars().count());
    assert!(!result.truncated);
    let result = hub
        .call("fake__add", json!({"a": 2, "b": 40}), None)
        .await
        .unwrap();
    assert_eq!(result.text, "42");
    // arguments that are not an object become {}
    let result = hub.call("fake__add", json!([1, 2]), None).await.unwrap();
    assert_eq!(result.text, "0");
    hub.close().await;
}

// covers S12g-R013
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn errors_become_error_text() {
    let hub = started(settings(vec![fake("fake", &["--rpc-error"])])).await;
    let result = hub.call("fake__fail", json!({}), None).await.unwrap();
    assert!(result.is_error);
    assert_eq!(result.text, "error: it failed on purpose");
    let result = hub.call("nobody__nothing", json!({}), None).await.unwrap();
    assert!(result.is_error);
    assert_eq!(
        result.text,
        "error: there is no tool named 'nobody__nothing'"
    );
    assert_eq!(result.server, None);
    assert_eq!(result.tool, "nobody__nothing");
    let result = hub.call("fake__rpc_error", json!({}), None).await.unwrap();
    assert!(result.is_error);
    assert_eq!(result.text, "error: boom (code -32000)");
    hub.close().await;
}

// covers S12g-R009 S12g-R013
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn timeout_is_an_error_result_and_the_server_stays_usable() {
    let hub = started(McpSettings {
        timeout: Duration::from_millis(1500),
        ..settings(vec![fake("fake", &[])])
    })
    .await;
    let t0 = Instant::now();
    let result = hub
        .call("fake__sleep", json!({"seconds": 5}), None)
        .await
        .unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(4),
        "took {:?}",
        t0.elapsed()
    );
    assert!(result.is_error);
    assert!(
        result.text.contains("tools/call timed out after 1.5 s"),
        "{}",
        result.text
    );
    let result = hub
        .call("fake__echo", json!({"text": "still here"}), None)
        .await
        .unwrap();
    assert_eq!(result.text, "still here");
    assert_eq!(hub.status()["servers"][0]["status"], "ready");
    hub.close().await;
}

// covers S12g-R013
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_child_that_stops_reading_its_stdin_times_out_and_does_not_wedge_the_hub() {
    let hub = started(McpSettings {
        timeout: Duration::from_millis(1500),
        ..settings(vec![fake("fake", &["--stop-reading-after", "3"])])
    })
    .await;
    // the initialize handshake and tools/list fit in three lines; the next write (a call larger than the pipe buffer)
    // blocks in the child, and the hub must give up on its request timeout instead of holding the FIFO forever
    let big = json!({"text": "x".repeat(256 * 1024)});
    let t0 = Instant::now();
    let result = hub.call("fake__echo", big, None).await.unwrap();
    assert!(result.is_error, "{}", result.text);
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "the write was not bounded: {:?}",
        t0.elapsed()
    );
    // the transport is marked broken; a later call is refused quickly rather than queued behind the stuck write
    let t1 = Instant::now();
    let _ = hub.call("fake__echo", json!({"text": "hi"}), None).await;
    assert!(
        t1.elapsed() < Duration::from_secs(5),
        "a broken transport still queued: {:?}",
        t1.elapsed()
    );
    hub.close().await;
}

// covers S12g-R013
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn truncation_uses_comma_thousands() {
    let hub = started(McpSettings {
        max_result_chars: 1000,
        ..settings(vec![fake("fake", &[])])
    })
    .await;
    let result = hub
        .call("fake__big", json!({"n": 50_000}), None)
        .await
        .unwrap();
    assert!(!result.is_error);
    assert!(result.truncated);
    assert_eq!(result.chars, 50_000);
    let want = format!("{}\n\n[... truncated", "y".repeat(1000));
    assert!(result.text.starts_with(&want), "{}", result.text);
    assert!(result.text.contains("50,000 characters"), "{}", result.text);
    assert!(
        result.text.contains("only the first 1,000 are shown"),
        "{}",
        result.text
    );
    assert!(result.text.len() < 1200);
    hub.close().await;
}

// covers S12g-R013
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn truncation_counts_unicode_code_points() {
    let hub = started(McpSettings {
        max_result_chars: 3,
        ..settings(vec![fake("fake", &[])])
    })
    .await;
    let result = hub
        .call("fake__big", json!({"n": 5, "char": "é"}), None)
        .await
        .unwrap();
    assert_eq!(result.chars, 5);
    assert!(result.truncated);
    assert!(
        result.text.starts_with("ééé\n\n[... truncated"),
        "{}",
        result.text
    );
    assert_eq!(result.text.chars().take(3).collect::<String>(), "ééé");
    assert!(result.text.len() > 3);
    hub.close().await;
}

// covers S12g-R006 S12g-R010 S12g-R013
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn crash_mid_call_then_restart() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = started(settings(vec![with_log(fake("solo", &[]), &log)])).await;
    let result = hub.call("solo__die", json!({}), None).await.unwrap();
    assert!(result.is_error);
    assert!(
        result.text.contains("the server stopped"),
        "{}",
        result.text
    );
    assert!(result.text.contains("dying on purpose"), "{}", result.text);
    assert!(result.text.contains("exit code 3"), "{}", result.text);
    assert_eq!(hub.status()["servers"][0]["status"], "stopped");
    // the tools stay routable so the next call can restart the server
    assert!(hub.tools().iter().any(|tool| tool.route == "solo__echo"));
    let result = hub
        .call("solo__echo", json!({"text": "back"}), None)
        .await
        .unwrap();
    assert_eq!(result.text, "back");
    assert_eq!(hub.status()["servers"][0]["status"], "ready");
    hub.close().await;
}

// covers S12g-R009 S12g-R018
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_stops_the_call_and_notifies_the_server() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = started(settings(vec![with_log(fake("solo", &[]), &log)])).await;
    let cancel = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&cancel);
    let timer = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        flag.store(true, Ordering::SeqCst);
    });
    let t0 = Instant::now();
    let error = hub
        .call(
            "solo__sleep",
            json!({"seconds": 1.2}),
            Some(cancel.as_ref()),
        )
        .await
        .unwrap_err();
    assert_eq!(error, McpError::Cancelled);
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "took {:?}",
        t0.elapsed()
    );
    timer.await.unwrap();
    let all = wait_entries(&log, |entries| {
        entries.iter().any(|entry| entry.get("cancelled").is_some())
    })
    .await;
    assert!(
        all.iter()
            .any(|entry| entry.get("cancelled").is_some_and(Value::is_u64)),
        "{all:?}"
    );
    hub.close().await;
}

// covers S12g-R007 S12g-R008 S12g-R012
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_lists_calls_and_sends_the_session_id() {
    let fake = start_http_fake().await;
    let hub = started(settings(vec![ServerSpec::http("web", fake.url.clone())])).await;
    let status = hub.status();
    assert_eq!(status["servers"][0]["status"], "ready", "{status}");
    assert_eq!(status["servers"][0]["transport"], "http");
    assert_eq!(
        status["servers"][0]["tools"].as_array().unwrap().len(),
        6,
        "{status}"
    );
    let result = hub
        .call("web__echo", json!({"text": "over http"}), None)
        .await
        .unwrap();
    assert_eq!(result.text, "over http"); // the event-stream answer
    let result = hub.call("web__fail", json!({}), None).await.unwrap();
    assert_eq!(result.text, "error: it failed on purpose");
    let result = hub
        .call("web__add", json!({"a": 2, "b": 40}), None)
        .await
        .unwrap();
    assert_eq!(result.text, "42");

    let all = entries(&fake.log);
    let http: Vec<&Value> = all
        .iter()
        .filter(|entry| entry.get("http").is_some())
        .collect();
    let posts: Vec<&Value> = http
        .iter()
        .copied()
        .filter(|entry| entry["http"] == "POST")
        .collect();
    assert!(
        posts
            .iter()
            .any(|entry| entry["rpc"] == "initialize" && entry["session"].is_null()),
        "{all:?}"
    );
    let after: Vec<&Value> = posts
        .iter()
        .copied()
        .filter(|entry| entry["rpc"] != "initialize")
        .collect();
    assert!(after.len() >= 7, "{all:?}");
    assert!(
        after.iter().all(|entry| entry["session"] == "s-1"),
        "every later request carries the session id: {all:?}"
    );
    assert!(
        after.iter().all(|entry| entry["protocol"] == "2025-06-18"),
        "the negotiated protocol is sent: {all:?}"
    );
    assert!(
        posts
            .iter()
            .filter(|entry| entry["rpc"] == "tools/list")
            .count()
            >= 3,
        "all three pages were requested: {all:?}"
    );
    assert!(
        posts
            .iter()
            .filter(|entry| entry["rpc"] == "tools/call")
            .count()
            >= 3,
        "{all:?}"
    );
    hub.close().await;
    let all = wait_entries(&fake.log, |entries| {
        entries.iter().any(|entry| entry["http"] == "DELETE")
    })
    .await;
    let delete = all.iter().find(|entry| entry["http"] == "DELETE").unwrap();
    assert_eq!(delete["session"], "s-1");
}

// covers S12g-R007 S12g-R009 S12g-R013
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_timeout_and_unreachable() {
    let fake = start_http_fake().await;
    let hub = started(McpSettings {
        timeout: Duration::from_millis(800),
        ..settings(vec![
            ServerSpec::http("web", fake.url.clone()),
            ServerSpec::http("down", "http://127.0.0.1:9/mcp"),
        ])
    })
    .await;
    let status = hub.status();
    let servers = status["servers"].as_array().unwrap();
    let down = servers
        .iter()
        .find(|server| server["name"] == "down")
        .unwrap();
    assert_eq!(down["status"], "failed", "{status}");
    let error = down["error"].as_str().unwrap();
    assert!(error.contains("could not reach"), "{error}");
    let t0 = Instant::now();
    let result = hub
        .call("web__sleep", json!({"seconds": 3}), None)
        .await
        .unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "took {:?}",
        t0.elapsed()
    );
    assert!(
        result.text.contains("tools/call timed out after 0.8 s"),
        "{}",
        result.text
    );
    let result = hub
        .call("web__echo", json!({"text": "up again"}), None)
        .await
        .unwrap();
    assert_eq!(result.text, "up again");
    hub.close().await;
}

// covers S12g-R002 S12g-R003
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_and_file_build_the_settings() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("claude_desktop_config.json");
    std::fs::write(
        &path,
        r#"{"mcpServers": {"a": {"command": "from-file"},
            "b": {"url": "http://127.0.0.1:9/mcp"},
            "off": {"command": "x", "disabled": true}}}"#,
    )
    .unwrap();
    let config = Config::from_toml(
        "[mcp]\ntimeout_s = 5\nmax_result_chars = 100\nmax_rounds = 3\n\n\
         [mcp.servers.a]\ncommand = \"old\"\n\n[mcp.servers.c]\ncommand = \"c\"\n",
    )
    .unwrap();
    let settings = McpSettings::from_config(&config, Some(&path)).unwrap();
    assert_eq!(settings.timeout, Duration::from_secs(5));
    assert_eq!(settings.max_result_chars, 100);
    assert_eq!(settings.max_rounds, 3);
    let names: Vec<&str> = settings
        .servers
        .iter()
        .map(|server| server.name.as_str())
        .collect();
    assert_eq!(names, ["a", "b", "c"]);
    assert!(
        matches!(&settings.servers[0].transport, TransportSpec::Stdio { command, .. } if command == "from-file"),
        "the file wins a name clash"
    );
    assert_eq!(settings.servers[1].transport.kind(), "http");
    assert_eq!(settings.servers[2].transport.kind(), "stdio");

    // defaults, and no servers means no hub
    let defaults = McpSettings::from_config(&Config::from_toml("").unwrap(), None).unwrap();
    assert_eq!(defaults.timeout, Duration::from_secs(60));
    assert_eq!(defaults.start_timeout, Duration::from_secs(120));
    assert_eq!(defaults.max_result_chars, 20_000);
    assert_eq!(defaults.max_rounds, 8);
    assert!(defaults.servers.is_empty());
    let hub = Hub::start(defaults);
    assert_eq!(hub.status()["servers"], json!([]));
    assert_eq!(hub.status()["tools"], 0);
}

// covers S12g-R002 S12g-R003
#[test]
fn incomplete_configs_stop_the_start() {
    for toml in [
        "[mcp.servers.x]\n",
        "[mcp.servers.x]\ncommand = \"a\"\nurl = \"http://a/mcp\"\n",
        "[mcp.servers.x]\ncommand = \"a\"\nargs = \"b\"\n",
        "[mcp.servers]\nx = 1\n",
        "[mcp]\ntimeout_s = 0\n",
        "[mcp]\nmax_rounds = 1.5\n",
    ] {
        assert!(Config::from_toml(toml).is_err(), "{toml}");
    }
    let config = Config::from_toml("[mcp]\n").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.json");
    for text in [
        r#"{"mcpServers": {"x": {"url": "http://a", "type": "sse"}}}"#,
        r#"{"mcpServers": ["x"]}"#,
        r#"{"mcpServers": {"x": {}}}"#,
    ] {
        std::fs::write(&path, text).unwrap();
        assert!(
            McpSettings::from_config(&config, Some(&path)).is_err(),
            "{text}"
        );
    }
    let missing = dir.path().join("missing.json");
    assert!(McpSettings::from_config(&config, Some(&missing)).is_err());
    // a disabled-only entry is valid and produces no server
    let config = Config::from_toml("[mcp.servers.x]\ndisabled = true\n").unwrap();
    assert!(
        McpSettings::from_config(&config, None)
            .unwrap()
            .servers
            .is_empty()
    );
}

// covers S12g-R006
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn garbage_on_stdout_does_not_break_the_handshake() {
    let hub = started(settings(vec![fake("fake", &["--garbage"])])).await;
    assert_eq!(hub.status()["servers"][0]["status"], "ready");
    assert_eq!(hub.tools().len(), 6);
    hub.close().await;
}

// covers S12g-R006 S12g-R009
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_server_that_never_answers_times_out() {
    let hub = started(McpSettings {
        timeout: Duration::from_millis(300),
        start_timeout: Duration::from_millis(300),
        servers: vec![fake("hang", &["--hang"])],
        ..McpSettings::default()
    })
    .await;
    let status = hub.status();
    assert_eq!(status["servers"][0]["status"], "failed", "{status}");
    let error = status["servers"][0]["error"].as_str().unwrap();
    assert!(
        error.contains("initialize timed out after 0.3 s"),
        "{error}"
    );
    hub.close().await;
}

// covers S12g-R005 S12g-R006
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn close_ends_the_stdio_process_group() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("fake.jsonl");
    let hub = started(settings(vec![with_log(fake("solo", &[]), &log)])).await;
    let all = wait_entries(&log, |entries| {
        entries.iter().any(|entry| entry.get("pid").is_some())
    })
    .await;
    let pid = all
        .iter()
        .find_map(|entry| entry.get("pid").and_then(Value::as_u64))
        .unwrap();
    let proc = PathBuf::from(format!("/proc/{pid}"));
    assert!(proc.exists(), "the fake server is running");
    hub.close().await;
    let deadline = Instant::now() + Duration::from_secs(5);
    while proc.exists() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!proc.exists(), "the fake server was killed");
}

// covers S12g-R011
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn routes_are_cleaned_and_collisions_are_renamed() {
    let hub = started(settings(vec![fake("a.b", &[]), fake("a_b", &[])])).await;
    let tools = hub.tools();
    let routes: Vec<&str> = tools.iter().map(|tool| tool.route.as_str()).collect();
    assert!(routes.contains(&"a_b__echo"), "{routes:?}");
    assert!(routes.contains(&"a_b__echo_2"), "{routes:?}");
    hub.close().await;
}

// covers S12g-R012
#[test]
fn result_text_renders_every_content_block() {
    let result = json!({
        "content": [
            {"type": "text", "text": "one"},
            {"type": "text", "text": 42},
            {"type": "resource", "resource": {"uri": "file:///a", "mimeType": "text/plain", "text": "inside"}},
            {"type": "resource", "resource": {"uri": "file:///b"}},
            {"type": "resource_link", "name": "", "uri": "file:///c"},
            {"type": "image", "mimeType": "image/png", "data": "AAAA"},
            {"type": "audio", "data": "AAAAAAAA"},
            {"type": "weird", "x": 1},
            {"type": "text", "text": "last"}
        ],
        "structuredContent": {"ignored": true}
    });
    assert_eq!(
        result_text(&result),
        "one\n42\ninside\n[resource file:///b (binary), not shown]\n\
         [resource link: file:///c]\n[image (image/png, 3 bytes): not shown to the model]\n\
         [audio (?, 6 bytes): not shown to the model]\n{\"type\": \"weird\", \"x\": 1}\nlast"
    );
    // structuredContent only when there are no parts; non-object blocks are skipped
    let structured = json!({"content": [], "structuredContent": {"a": [1, 2]}});
    assert_eq!(result_text(&structured), "{\"a\": [1, 2]}");
    assert_eq!(
        result_text(&json!({"content": [1, {"type": "text", "text": "x"}]})),
        "x"
    );
    // a text block without a text field contributes an empty string
    assert_eq!(
        result_text(&json!({"content": [{"type": "text"}, {"type": "text", "text": "x"}]})),
        "\nx"
    );
    assert_eq!(result_text(&json!({"structuredContent": null})), "");
    assert_eq!(result_text(&json!({})), "");
}

// covers S12g-R003
#[test]
fn an_absurd_mcp_timeout_is_clamped_before_it_becomes_a_deadline() {
    let config = Config::from_toml("[mcp]\ntimeout_s = 1e300\nstart_timeout_s = 1e300\n").unwrap();
    let s = McpSettings::from_config(&config, None).unwrap();
    let year = Duration::from_secs(365 * 24 * 60 * 60);
    assert!(s.timeout <= year, "{:?}", s.timeout);
    assert!(s.start_timeout <= year, "{:?}", s.start_timeout);
    // `Duration::MAX` used to panic here (on the first tool call), not at config load
    assert!(Instant::now().checked_add(s.timeout).is_some());
}
