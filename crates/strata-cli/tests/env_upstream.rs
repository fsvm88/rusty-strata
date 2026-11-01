//! S13-R012: `strata env --upstream` and the server's startup notice for set-but-unread upstream switches.
#![allow(missing_docs)]

use std::process::Command;

fn strata(args: &[&str], env: &[(&str, &str)]) -> std::process::Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_strata"));
    c.args(args);
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().unwrap()
}

// covers S13-R012
#[test]
fn env_upstream_lists_the_inventory_with_this_build_s_treatment() {
    let out = strata(&["env", "--upstream"], &[]);
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("upstream STRATA_* inventory (522 names"),
        "the header names the count"
    );
    assert!(text.contains("honoured  STRATA_API_KEY"), "{text}");
    assert!(text.contains("mapped    STRATA_MODEL"), "{text}");
    assert!(text.contains("dropped   STRATA_CUDA:"), "{text}");
    assert!(
        text.contains("another backend"),
        "the dropped names carry a reason"
    );
    // without --upstream the inventory is not listed
    let out = strata(&["env"], &[]);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("STRATA_API_KEY"));
    assert!(!text.contains("upstream STRATA_* inventory"), "{text}");
}

// covers S13-R012
#[test]
fn serve_says_which_set_upstream_switches_it_does_not_read() {
    // a set tuning switch and a mapped one: one line each, before the model is even touched; a registered variable
    // stays silent
    let out = strata(
        &["serve", "--model", "/nonexistent.gguf"],
        &[
            ("STRATA_CUDA_TESTS", "1"),
            ("STRATA_MODEL", "/models/x.gguf"),
            ("STRATA_API_KEY", "k"),
            ("FOO", "1"),
        ],
    );
    assert!(!out.status.success(), "the missing model still fails");
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(
        err.starts_with("STRATA_CUDA_TESTS is an upstream switch this build does not read"),
        "{err}"
    );
    assert!(err.contains("STRATA_MODEL is an upstream switch"), "{err}");
    assert!(
        !err.contains("STRATA_API_KEY is an upstream switch"),
        "{err}"
    );
    assert!(!err.contains("FOO is an upstream switch"), "{err}");
    assert!(
        err.contains("the model could not be read") || err.contains("No such file"),
        "{err}"
    );
    // with nothing unread set there is no notice
    let out = strata(
        &["serve", "--model", "/nonexistent.gguf"],
        &[("STRATA_API_KEY", "k")],
    );
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(!err.contains("is an upstream switch"), "{err}");
}
