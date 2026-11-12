//! The `before_load` hook: an external program run (without a shell) before the model loads (spec S13-R006).

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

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
    // drain both pipes on threads so a chatty hook cannot fill them and stall
    let drain = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut s = String::new();
            let _ = r.read_to_string(&mut s);
            s
        })
    };
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!(
            "before_load: cannot capture the output of {program}"
        ));
    };
    let out = drain(Box::new(stdout));
    let err = drain(Box::new(stderr));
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
    let mut text = out.join().unwrap_or_default();
    text.push_str(&err.join().unwrap_or_default());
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
