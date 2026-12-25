//! The strict switch of the device tests: `STRATA_REQUIRE_DEVICE=hip,vulkan,gpu` makes a test that finds no such device fail
//! instead of printing SKIP and passing (S27-R026).

use std::process::{Command, Stdio};

pub const SWITCH: &str = "STRATA_REQUIRE_DEVICE";
const BACKENDS: [&str; 3] = ["hip", "vulkan", "gpu"];

/// What a test without its `backend` does under the value of [`SWITCH`]: the line to print, or the message to fail with.
pub fn verdict(switch: Option<&str>, backend: &str, why: &str) -> Result<String, String> {
    let names = switch.unwrap_or_default().split(',').map(str::trim);
    let names: Vec<_> = names.filter(|n| !n.is_empty()).collect();
    if let Some(name) = names.iter().find(|n| !BACKENDS.contains(n)) {
        let known = BACKENDS.join(", ");
        return Err(format!(
            "{SWITCH}: {name:?} is not one of {known} ({backend}: {why})"
        ));
    }
    if names.contains(&backend) {
        return Err(format!("{SWITCH} requires {backend}: {why}"));
    }
    Ok(format!("SKIP: {why}"))
}

/// Called by a test that cannot run because `backend`, which its build has, is not there or lacks what the test needs of it (the
/// shaders, double precision, the memory budget): says so, or fails under [`SWITCH`]. Not for a card that is only full.
pub fn missing(backend: &str, why: &str) {
    say(verdict(std::env::var(SWITCH).ok().as_deref(), backend, why));
}

fn say(verdict: Result<String, String>) {
    match verdict {
        Ok(line) => eprintln!("{line}"),
        Err(e) => panic!("{e}"),
    }
}

/// [`verdict`] on a `nemochonk` file that `backend` does not load, with the load's own error. A card without room for the
/// matrices is there: that skips whatever is required.
pub fn load_verdict(switch: Option<&str>, backend: &str, error: &str) -> Result<String, String> {
    let why = format!("{backend} does not load the model here: {error}");
    let full = error.contains("the dense matrices need");
    verdict(switch.filter(|_| !full), backend, &why)
}

/// [`missing`] for a load that failed: see [`load_verdict`].
pub fn not_loaded(backend: &str, error: &str) {
    let switch = std::env::var(SWITCH).ok();
    say(load_verdict(switch.as_deref(), backend, error));
}

/// Runs the tests of this test binary whose names contain `filter` again with every card hidden from them, without the switch and
/// with it for each of `backends`, those this binary has: a test that skipped must fail then, and one that needs no device must
/// not. The name of the calling test must contain `hidden_card`, which leaves it out.
pub fn check_hidden_card(filter: &str, backends: &[&str]) {
    let run = |switch: Option<&str>| {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([filter, "--skip", "hidden_card", "--show-output"])
            .env("HIP_VISIBLE_DEVICES", "-1")
            .env("VK_DRIVER_FILES", "/nonexistent.json")
            .env_remove(SWITCH)
            .envs(switch.map(|s| (SWITCH, s)))
            .stdin(Stdio::null());
        let out = cmd.output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(text.contains("test result:"), "no tests ran: {text}");
        (out.status.success(), text)
    };
    let skips = |text: &str| {
        let lines = text.lines().filter(|l| l.starts_with("SKIP"));
        lines.map(str::to_owned).collect::<Vec<_>>()
    };
    let (passed, text) = run(None);
    assert!(passed, "without the switch: {text}");
    if backends.is_empty() {
        // a build without any backend: nothing of it is missing
        let (passed, text) = run(Some("hip,vulkan,gpu"));
        assert!(passed, "a backend that is not built: {text}");
        return;
    }
    assert!(!skips(&text).is_empty(), "nothing skipped: {text}");
    for backend in backends {
        let (passed, text) = run(Some(backend));
        assert!(!passed, "{SWITCH}={backend}, and no {backend}: passed");
        // every failure is one of the switch, for the backend that was asked for
        let panics = text.matches("panicked at").count();
        let named = text
            .lines()
            .filter(|l| l.contains(SWITCH) && l.contains(backend))
            .count();
        assert_eq!(panics, named, "{SWITCH}={backend}: {text}");
        // what still skips does so for another backend, and says which
        let mut left = skips(&text);
        let others: Vec<_> = backends.iter().filter(|b| *b != backend).collect();
        left.retain(|l| !others.iter().any(|b| l.to_lowercase().contains(**b)));
        assert_eq!(left, [""; 0], "{SWITCH}={backend}");
    }
    if backends.len() > 1 {
        let (_, text) = run(Some(&backends.join(",")));
        assert_eq!(skips(&text), [""; 0], "{SWITCH}={}", backends.join(","));
    }
}
