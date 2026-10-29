//! S14-R011: exit codes and the JSON error shape, through the real binary.
#![allow(missing_docs)]

use std::process::Command;

fn strata(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args(args)
        .output()
        .expect("run strata");
    (
        o.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

// covers S14-R011
#[test]
fn success_failure_and_usage_have_their_own_exit_codes() {
    assert_eq!(strata(&["connect"]).0, 0);
    // a usage error: 2, a plain sentence on stderr
    let (code, out, err) = strata(&["connect", "vim"]);
    assert_eq!(code, 2);
    assert!(out.is_empty());
    assert!(err.starts_with("error: unknown app"), "{err}");
    // clap's own parse errors are usage errors too
    assert_eq!(strata(&["no-such-command"]).0, 2);
    // an operation that fails: 1
    let (code, _, err) = strata(&["serve", "--model", "/nonexistent/model.gguf"]);
    assert_eq!(code, 1, "{err}");
}

// covers S14-R011
#[test]
fn json_output_turns_errors_into_a_json_object() {
    for args in [
        ["connect", "vim", "--output", "json"],
        ["connect", "vim", "--output=json", ""],
    ] {
        let args: Vec<&str> = args.iter().copied().filter(|a| !a.is_empty()).collect();
        let (code, out, err) = strata(&args);
        assert_eq!(code, 2);
        assert!(err.is_empty(), "nothing on stderr in json mode: {err}");
        let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["ok"], false);
        assert!(v["error"].as_str().unwrap().contains("unknown app"));
    }
    let (code, out, _) = strata(&["connect", "--output", "json"]);
    assert_eq!(code, 0);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(out.trim()).unwrap()["ok"],
        true
    );
}
