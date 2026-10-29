//! S16-R004/R006: the catalog file, license lines, and `models pull NAME` through the real binary.
#![allow(missing_docs)]

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::Command;

use sha2::{Digest, Sha256};
use strata_cli::catalog::{CatalogError, default_path, find, license_lines, parse};

const GOOD: &str = r#"
[[model]]
name = "tiny"
url = "https://example.org/tiny.gguf"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
size_bytes = 1048576
license = "Apache-2.0"
license_url = "https://www.apache.org/licenses/LICENSE-2.0"
arch = "qwen35moe"

[[model]]
name = "Other"
url = "https://example.org/other.gguf"
file = "other-q4.gguf"
"#;

// covers S16-R006
#[test]
fn entries_parse_and_licenses_are_shown() {
    let e = parse(GOOD).unwrap();
    assert_eq!(e.len(), 2);
    assert_eq!(find(&e, "TINY").unwrap().arch.as_deref(), Some("qwen35moe"));
    assert!(find(&e, "missing").is_none());
    assert_eq!(
        license_lines(&e[0]),
        ["License of tiny: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0)"]
    );
    // no license stated is said plainly, never assumed
    assert!(license_lines(&e[1])[0].contains("not stated"));
    assert!(parse("").unwrap().is_empty(), "an empty catalog is fine");
    let env = |k: &str| match k {
        "HOME" => Some("/home/u".to_owned()),
        _ => None,
    };
    assert_eq!(
        default_path(&env).unwrap().to_str().unwrap(),
        "/home/u/.config/strata/catalog.toml"
    );
    let xdg = |k: &str| (k == "XDG_CONFIG_HOME").then(|| "/cfg".to_owned());
    assert_eq!(
        default_path(&xdg).unwrap().to_str().unwrap(),
        "/cfg/strata/catalog.toml"
    );
}

// covers S16-R006
#[test]
fn every_problem_is_reported_at_once() {
    let bad = r#"
[[model]]
name = "a b"
url = "http://example.org/x.gguf"
sha256 = "xyz"
file = "x.bin"

[[model]]
name = "dup"
url = "https://example.org/d.gguf"

[[model]]
name = "DUP"
url = "https://example.org/e.gguf"
license_url = "https://example.org/license"
"#;
    let CatalogError::Entries(p) = parse(bad).unwrap_err() else {
        panic!("expected entry problems")
    };
    let all = p.join("\n");
    for needle in [
        "short word",
        "must start with https",
        "64 hexadecimal",
        "end in .gguf",
        "used twice",
        "needs a license name",
    ] {
        assert!(all.contains(needle), "{needle} in:\n{all}");
    }
    assert!(matches!(
        parse("[[model]]\nname = 1").unwrap_err(),
        CatalogError::Parse(_)
    ));
    assert!(
        matches!(
            parse("[[model]]\nname = \"x\"\nurl = \"https://e/x.gguf\"\nsurprise = 1").unwrap_err(),
            CatalogError::Parse(_)
        ),
        "unknown keys are refused"
    );
}

fn serve_once(body: Vec<u8>) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/m.gguf", l.local_addr().unwrap());
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { return };
            let mut r = BufReader::new(s.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
            }
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            let _ = s.write_all(&body);
        }
    });
    url
}

// covers S16-R004
// covers S16-R006
#[test]
fn pull_by_name_prints_the_license_and_verifies_hash_and_size() {
    let body: Vec<u8> = (0..70_000u32).map(|i| (i % 251) as u8).collect();
    let sum: String = Sha256::digest(&body)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let url = serve_once(body.clone());
    let dir = tempfile::tempdir().unwrap();
    let cat = dir.path().join("catalog.toml");
    let entry = |sha: &str, size: usize| {
        format!(
            "[[model]]\nname = \"m\"\nurl = \"{url}\"\nsha256 = \"{sha}\"\nsize_bytes = {size}\nlicense = \"MIT\"\nlicense_url = \"https://opensource.org/license/mit\"\n"
        )
    };
    let run = |extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_strata"))
            .args(["models", "pull", "m", "--catalog"])
            .arg(&cat)
            .arg("--dir")
            .arg(dir.path().join("models"))
            .args(["--reserve-gb", "0"])
            .args(extra)
            .output()
            .unwrap();
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    // the wrong size is caught even when the hash would pass, and nothing is left behind
    std::fs::write(&cat, entry(&sum, body.len() + 1)).unwrap();
    let (code, _, err) = run(&[]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("were expected"), "{err}");
    assert!(!dir.path().join("models/m.gguf").exists());
    assert!(!dir.path().join("models/m.gguf.partial").exists());
    // the right entry downloads; the license comes first
    std::fs::write(&cat, entry(&sum, body.len())).unwrap();
    let (code, out, err) = run(&[]);
    assert_eq!(code, 0, "{err}");
    assert!(
        out.starts_with("License of m: MIT (https://opensource.org/license/mit)"),
        "{out}"
    );
    assert_eq!(
        std::fs::read(dir.path().join("models/m.gguf")).unwrap(),
        body
    );
    // an unknown name is a usage error that lists what exists
    let o = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args(["models", "pull", "nope", "--catalog"])
        .arg(&cat)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("not in the catalog (m)"));
    // the catalog command lists it
    let o = Command::new(env!("CARGO_BIN_EXE_strata"))
        .args(["models", "catalog", "--output", "json", "--catalog"])
        .arg(&cat)
        .output()
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["models"][0]["name"], "m");
}
