//! The `before_load` hook: an external program run (without a shell) before the model loads (spec S13-R006).

use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// How long the pipes are drained after the hook exits. A background process the hook started can inherit the pipes and
/// keep them open forever; the readers are then abandoned instead of blocking the model load (they end when that
/// process does).
const DRAIN_GRACE: Duration = Duration::from_secs(1);

/// How long the program may take before it is stopped and the load refused.
const TIMEOUT: Duration = Duration::from_secs(120);

/// Runs the `lifecycle.before_load` program (S13-R006) and logs what it prints; an empty `argv` is no program.
///
/// # Errors
/// As [`run`].
pub fn before_load(argv: &[String]) -> Result<(), String> {
    if argv.is_empty() {
        return Ok(());
    }
    let out = run(argv, TIMEOUT)?;
    if !out.trim().is_empty() {
        tracing::info!(target: "strata::load", "before_load hook output: {}", out.trim());
    }
    Ok(())
}

/// Runs `argv`, returning its combined output on exit status 0.
///
/// # Errors
/// A one-sentence message when the program cannot start, exits non-zero or outlives `timeout` (it is killed).
pub fn run(argv: &[String], timeout: Duration) -> Result<String, String> {
    let (program, args) = argv
        .split_first()
        .ok_or_else(|| "before_load: the hook is empty".to_owned())?;
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("before_load: cannot run {program}: {e}"))?;
    // Drain both pipes on threads so a chatty hook cannot fill them and stall. The bytes are collected as they arrive
    // rather than at EOF: a process the hook leaves behind can hold the write ends open, and waiting for that EOF would
    // wedge the model load forever.
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!(
            "before_load: cannot capture the output of {program}"
        ));
    };
    let (tx, rx) = mpsc::channel::<()>();
    let (out, err) = (
        std::sync::Arc::new(std::sync::Mutex::new(String::new())),
        std::sync::Arc::new(std::sync::Mutex::new(String::new())),
    );
    for (pipe, buf) in [
        (Box::new(stdout) as Box<dyn Read + Send>, out.clone()),
        (Box::new(stderr) as Box<dyn Read + Send>, err.clone()),
    ] {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let mut pipe = pipe;
            let mut chunk = [0u8; 8192];
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push_str(&String::from_utf8_lossy(&chunk[..n])),
                }
            }
            let _ = tx.send(());
        });
    }
    drop(tx);
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "before_load: {program} timed out after {:.0} s and was stopped",
                    timeout.as_secs_f64()
                ));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => return Err(format!("before_load: waiting for {program} failed: {e}")),
        }
    };
    // Wait a bounded time for the readers; a hook that left a background process holding the pipes must not hold the
    // load. Whatever arrived by then is the output the caller sees.
    let drain_deadline = Instant::now() + DRAIN_GRACE;
    let mut drained = 0;
    while drained < 2 {
        let left = drain_deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        match rx.recv_timeout(left) {
            Ok(()) => drained += 1,
            Err(_) => break,
        }
    }
    let (mut text, err_text) = (
        out.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
        err.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
    );
    text.push_str(&err_text);
    if status.success() {
        Ok(text)
    } else {
        let code = status
            .code()
            .map_or_else(|| "a signal".to_owned(), |c| format!("exit status {c}"));
        let tail: String = text
            .trim()
            .lines()
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        Err(format!(
            "before_load: {program} ended with {code}, so the model was not loaded ({tail})"
        ))
    }
}
