//! The fake MCP stdio server (the `mcp_fake_server` example) and the log file it writes.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;
use strata_server::mcp::ServerSpec;

/// The path of the fake MCP server bin: cargo builds every `[[bin]]` before an integration test and sets
/// `CARGO_BIN_EXE_<name>`, so this works under `cargo test --tests` and `cargo llvm-cov` too (an example target
/// would not be built by either).
pub fn fake_bin() -> PathBuf {
    let path = PathBuf::from(env!("CARGO_BIN_EXE_mcp_fake_server"));
    assert!(
        path.is_file(),
        "the fake server bin is missing at {}",
        path.display()
    );
    path
}

pub fn fake(name: &str, args: &[&str]) -> ServerSpec {
    let bin = fake_bin();
    ServerSpec::stdio(name, bin.to_string_lossy().into_owned()).with_args(args.iter().copied())
}

pub fn with_log(spec: ServerSpec, log: &Path) -> ServerSpec {
    spec.with_env("FAKE_MCP_LOG", log.to_string_lossy().into_owned())
}

pub fn entries(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

pub async fn wait_entries(path: &Path, done: impl Fn(&[Value]) -> bool) -> Vec<Value> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let all = entries(path);
        if done(&all) {
            return all;
        }
        assert!(
            Instant::now() < deadline,
            "the fake server's log never matched: {all:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}
