//! S11-R011: `unsafe` lives only at audited sites, each with a `SAFETY:` comment. The compiler denies `unsafe_code`
//! workspace-wide (Cargo.toml); this test checks that every exception is listed and explained.
#![allow(missing_docs)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// Does `line` use the `unsafe` keyword (not a comment, not `unsafe_code`, not the word inside an identifier)?
fn uses_unsafe(line: &str) -> bool {
    let code = line.split("//").next().unwrap_or("");
    let b = code.as_bytes();
    code.match_indices("unsafe").any(|(i, _)| {
        let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        (i == 0 || !ident(b[i - 1])) && b.get(i + 6).is_none_or(|&c| !ident(c))
    })
}

// covers S11-R011
#[test]
fn unsafe_is_confined_to_listed_files_and_explained() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let allowed: BTreeSet<String> =
        std::fs::read_to_string(root.join("ai-docs/unsafe-allowlist.txt"))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| l.split_whitespace().next().unwrap().to_owned())
            .collect();
    let mut files = Vec::new();
    rs_files(&root.join("crates"), &mut files);
    rs_files(&root.join("xtask"), &mut files);
    let (mut with_unsafe, mut with_allow) = (BTreeSet::new(), BTreeSet::new());
    let mut problems = Vec::new();
    for f in files {
        let rel = f
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel.ends_with("tests/unsafe_policy.rs") {
            continue; // this file talks about the keyword
        }
        let text = std::fs::read_to_string(&f).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if line.contains("allow(unsafe_code)") {
                with_allow.insert(rel.clone());
            }
            if uses_unsafe(line) {
                with_unsafe.insert(rel.clone());
                let from = i.saturating_sub(6);
                if !lines[from..=i].iter().any(|l| l.contains("SAFETY:")) {
                    problems.push(format!(
                        "{rel}:{}: `unsafe` without a SAFETY: comment in the 6 lines above",
                        i + 1
                    ));
                }
            }
        }
    }
    for f in &with_unsafe {
        if !allowed.contains(f) {
            problems.push(format!(
                "{f}: uses `unsafe` but is not in ai-docs/unsafe-allowlist.txt"
            ));
        }
    }
    for f in &with_allow {
        if !allowed.contains(f) {
            problems.push(format!(
                "{f}: allows unsafe_code but is not in ai-docs/unsafe-allowlist.txt"
            ));
        }
    }
    for f in &allowed {
        if !with_unsafe.contains(f) {
            problems.push(format!(
                "{f}: is in the allowlist but no longer uses `unsafe` (remove it)"
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "unsafe policy:\n{}",
        problems.join("\n")
    );
}

// covers S11-R011
#[test]
fn the_detector_sees_real_uses_only() {
    assert!(uses_unsafe("    let x = unsafe { f() };"));
    assert!(uses_unsafe("unsafe {"));
    assert!(!uses_unsafe("// unsafe { not code }"));
    assert!(!uses_unsafe("#![allow(unsafe_code)]"));
    assert!(!uses_unsafe("let unsafely = 1; // x"));
    assert!(!uses_unsafe("fn unsafe_requests_are_refused() {"));
}
