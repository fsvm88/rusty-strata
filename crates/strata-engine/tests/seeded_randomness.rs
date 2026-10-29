//! S11-R014: randomised tests draw from seeded, in-tree generators only. Every test source in the workspace is
//! scanned for entropy sources that would make a failure impossible to reproduce.
#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};

/// Entropy APIs that must not appear in test code. Built from pieces so this file does not match itself.
fn banned() -> Vec<String> {
    [
        ["thread", "_rng"].concat(),
        ["from", "_entropy"].concat(),
        ["get", "random"].concat(),
        ["Os", "Rng"].concat(),
        ["rand", "::"].concat(),
        ["fastrand", "::"].concat(),
        ["Random", "State::new"].concat(),
    ]
    .to_vec()
}

fn unseeded_uses(text: &str) -> Vec<String> {
    banned()
        .into_iter()
        .filter(|p| text.contains(p.as_str()))
        .collect()
}

fn test_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            test_sources(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn the_scanner_sees_a_banned_source() {
    let bad = format!("let r = {}();", ["thread", "_rng"].concat());
    assert_eq!(unseeded_uses(&bad), vec![["thread", "_rng"].concat()]);
    assert!(unseeded_uses("let mut s = 0x9e37_79b9_7f4a_7c15u64;").is_empty());
}

// covers S11-R014
#[test]
fn test_code_draws_only_from_seeded_generators() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in fs::read_dir(&crates).unwrap().flatten() {
        test_sources(&entry.path().join("tests"), &mut files);
    }
    assert!(files.len() >= 20, "found only {} test sources", files.len());
    let mut hits = Vec::new();
    for f in &files {
        let text = fs::read_to_string(f).unwrap();
        for pat in unseeded_uses(&text) {
            hits.push(format!("{} uses {pat}", f.display()));
        }
    }
    assert!(hits.is_empty(), "unseeded randomness in tests: {hits:#?}");
}
