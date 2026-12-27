//! S13-R006: the before_load hook runner.
#![allow(missing_docs)]

use std::time::Duration;

use strata_server::hook::{before_load, run};

fn argv(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| (*s).to_owned()).collect()
}

// covers S13-R006
#[test]
fn success_returns_the_output() {
    let out = run(&argv(&["echo", "freed 3 GiB"]), Duration::from_secs(5)).unwrap();
    assert_eq!(out.trim(), "freed 3 GiB");
}

// covers S13-R006
#[test]
fn no_configured_program_is_no_error() {
    assert_eq!(before_load(&[]), Ok(()));
    assert_eq!(before_load(&argv(&["true"])), Ok(()));
    let e = before_load(&argv(&["false"])).unwrap_err();
    assert!(e.starts_with("before_load: false ended with"), "{e}");
}

// covers S13-R006
#[test]
fn a_failing_hook_blocks_with_its_exit_code_and_output() {
    let e = run(
        &argv(&["sh", "-c", "echo no room >&2; exit 3"]),
        Duration::from_secs(5),
    )
    .unwrap_err();
    assert!(
        e.contains("before_load") && e.contains('3') && e.contains("no room"),
        "{e}"
    );
}

// covers S13-R006
#[test]
fn a_missing_program_and_a_hang_are_reported() {
    let e = run(&argv(&["/nonexistent/hook"]), Duration::from_secs(5)).unwrap_err();
    assert!(e.contains("/nonexistent/hook"), "{e}");
    let t = std::time::Instant::now();
    let e = run(&argv(&["sleep", "30"]), Duration::from_millis(300)).unwrap_err();
    assert!(e.contains("timed out"), "{e}");
    assert!(t.elapsed() < Duration::from_secs(5));
    assert!(run(&[], Duration::from_secs(1)).is_err());
}

// covers S13-R006
#[test]
fn a_background_process_holding_the_pipes_cannot_wedge_the_load() {
    // the shell exits at once, but the sleeping child inherits stdout/stderr: waiting for EOF there would block the
    // model load forever (the hook runner stops draining after a short grace)
    let t = std::time::Instant::now();
    let out = run(
        &argv(&["sh", "-c", "sleep 5 & echo started; exit 0"]),
        Duration::from_secs(5),
    )
    .expect("the hook exited successfully");
    assert_eq!(out.trim(), "started");
    assert!(
        t.elapsed() < Duration::from_secs(4),
        "the runner waited for the background process: {:?}",
        t.elapsed()
    );
}

// covers S13-R006
#[test]
fn no_shell_is_involved() {
    let out = run(
        &argv(&["echo", "a; touch /tmp/strata-hook-should-not-exist $HOME"]),
        Duration::from_secs(5),
    )
    .unwrap();
    assert!(out.contains("a; touch") && out.contains("$HOME"), "{out}");
    assert!(!std::path::Path::new("/tmp/strata-hook-should-not-exist").exists());
}
