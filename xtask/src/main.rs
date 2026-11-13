//! Repository automation. `cargo run -p xtask -- spec-coverage` maps spec requirement ids to tests.
#![allow(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some("spec-coverage") => spec_coverage(),
        Some("hip-layout") => hip_layout(),
        _ => {
            eprintln!("usage: xtask spec-coverage|hip-layout");
            ExitCode::from(2)
        }
    }
}

/// Finds `Sxx[a]-Rnnn` ids (e.g. `S04-R010`, `S12a-R003`) at `pos`.
fn id_at(s: &[u8], pos: usize) -> Option<String> {
    let rest = s.get(pos..)?;
    if rest.first() != Some(&b'S') || !rest.get(1..3)?.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut i = 3;
    if rest.get(i).is_some_and(u8::is_ascii_lowercase) {
        i += 1;
    }
    if rest.get(i..i + 2)? != b"-R" || !rest.get(i + 2..i + 5)?.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some(String::from_utf8_lossy(&rest[..i + 5]).into_owned())
}

fn all_ids(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    (0..b.len()).filter_map(|i| id_at(b, i)).collect()
}

fn walk(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            walk(&p, ext, out);
        } else if p.extension().is_some_and(|x| x == ext) {
            out.push(p);
        }
    }
}

/// Compiles and runs the host-only C++ check of the HIP block-layout header. The HIP kernels are compiled by hipcc
/// in the device CI pass; this check needs only a host C++ compiler, and skips cleanly when none is installed.
fn hip_layout() -> ExitCode {
    use std::process::Command;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let hip = root.join("crates/strata-hip/hip");
    let out = root.join("target/hip-block-layout-test");
    let compile = Command::new("c++")
        .args(["-std=c++17", "-I"])
        .arg(&hip)
        .arg("-I")
        .arg(hip.join("ggml"))
        .arg("-I")
        .arg(hip.join("include"))
        .arg(hip.join("block_layout_test.cpp"))
        .arg("-o")
        .arg(&out)
        .status();
    match compile {
        Ok(s) if s.success() => {}
        Ok(s) => {
            eprintln!("error: the HIP block-layout host check did not compile ({s})");
            return ExitCode::FAILURE;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!("hip-layout: no host c++ compiler; skipped");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("error: cannot run c++: {e}");
            return ExitCode::FAILURE;
        }
    }
    match Command::new(&out).status() {
        Ok(s) if s.success() => {
            println!("hip-layout: the block structs match the header");
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("error: the HIP block-layout host check failed: {other:?}");
            ExitCode::FAILURE
        }
    }
}

fn spec_coverage() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut defined = BTreeSet::new();
    let mut specs = Vec::new();
    walk(&root.join("ai-docs/specs"), "md", &mut specs);
    for f in &specs {
        let text = fs::read_to_string(f).unwrap_or_default();
        // a requirement is *defined* where it appears in bold: `**S01-R001`
        for line in text.lines() {
            let mut rest = line;
            while let Some(i) = rest.find("**S") {
                if let Some(id) = id_at(rest.as_bytes(), i + 2) {
                    defined.insert(id);
                }
                rest = &rest[i + 3..];
            }
        }
    }
    let mut covered: BTreeMap<String, usize> = BTreeMap::new();
    let mut unknown = BTreeSet::new();
    let mut srcs = Vec::new();
    walk(&root.join("crates"), "rs", &mut srcs);
    for f in &srcs {
        let text = fs::read_to_string(f).unwrap_or_default();
        for line in text.lines().filter(|l| l.contains("covers ")) {
            for id in all_ids(line) {
                if defined.contains(&id) {
                    *covered.entry(id).or_default() += 1;
                } else {
                    unknown.insert(format!("{id} in {}", f.display()));
                }
            }
        }
    }
    println!(
        "requirements defined: {}, with tests: {}",
        defined.len(),
        covered.len()
    );
    let mut per_spec: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for id in &defined {
        let e = per_spec
            .entry(&id[..id.find('-').unwrap_or(3)])
            .or_default();
        e.0 += 1;
        e.1 += usize::from(covered.contains_key(id));
    }
    for (spec, (total, with)) in per_spec {
        println!("  {spec}: {with}/{total}");
    }
    if unknown.is_empty() {
        ExitCode::SUCCESS
    } else {
        for u in unknown {
            eprintln!("error: test covers unknown requirement {u}");
        }
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requirement_ids_are_found_exactly_at_their_boundaries() {
        assert_eq!(id_at(b"S01-R001", 0).as_deref(), Some("S01-R001"));
        assert_eq!(id_at(b"S12a-R003", 0).as_deref(), Some("S12a-R003"));
        assert_eq!(id_at(b"xx S04-R010 yy", 3).as_deref(), Some("S04-R010"));
        // not an id: too short, a missing separator, a non-digit, an unknown suffix
        assert_eq!(id_at(b"S01-R00", 0), None);
        assert_eq!(id_at(b"S01X-R001", 0), None);
        assert_eq!(id_at(b"S0a-R001", 0), None);
        assert_eq!(id_at(b"X01-R001", 0), None);
        assert_eq!(id_at(b"S01-R00a", 0), None);
        assert_eq!(id_at(b"S01-R001", 1), None);
        assert_eq!(id_at(b"", 0), None);
    }

    #[test]
    fn every_id_in_a_line_is_collected_in_order() {
        assert_eq!(
            all_ids("covers S04-R010 and S04-R011, see S12a-R003"),
            ["S04-R010", "S04-R011", "S12a-R003"]
        );
        assert!(all_ids("no ids here S01R001").is_empty());
    }

    #[test]
    fn the_walk_skips_target_directories_and_keeps_the_requested_extension() {
        let dir = std::env::temp_dir().join(format!("xtask-walk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("a/target")).expect("mkdir");
        fs::create_dir_all(dir.join("a/b")).expect("mkdir");
        fs::write(dir.join("a/one.md"), "x").expect("write");
        fs::write(dir.join("a/target/two.md"), "x").expect("write");
        fs::write(dir.join("a/b/three.md"), "x").expect("write");
        fs::write(dir.join("a/b/four.rs"), "x").expect("write");
        let mut found = Vec::new();
        walk(&dir, "md", &mut found);
        found.sort();
        let names: Vec<String> = found
            .iter()
            .map(|p| p.strip_prefix(&dir).unwrap().display().to_string())
            .collect();
        assert_eq!(names, ["a/b/three.md", "a/one.md"]);
        // a missing directory is not an error (it yields nothing)
        let mut none = Vec::new();
        walk(&dir.join("missing"), "md", &mut none);
        assert!(none.is_empty());
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
