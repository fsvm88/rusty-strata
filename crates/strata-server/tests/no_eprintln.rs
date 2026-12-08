//! S23-R006, S23-R008 (source half): library and server code logs through `tracing`, not `eprintln!`, and the server
//! engines open the `prefill` and `decode` spans.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

// covers S23-R006
#[test]
fn library_code_has_no_eprintln() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut bad = Vec::new();
    for c in ["strata-server", "strata-gpu", "strata-hip"] {
        let mut files = Vec::new();
        rs_files(&crates.join(c).join("src"), &mut files);
        // a file whose module is declared as `#[cfg(test)] mod name;` (a unit-test module in its own file) is test code whole
        let mut test_mods = std::collections::HashSet::new();
        for f in &files {
            let text = std::fs::read_to_string(f).unwrap();
            let lines: Vec<&str> = text.lines().map(str::trim).collect();
            for w in lines.windows(2) {
                if w[0] == "#[cfg(test)]"
                    && let Some(name) = w[1].strip_prefix("mod ").and_then(|r| r.strip_suffix(';'))
                {
                    test_mods.insert(name.to_string());
                }
            }
        }
        for f in files {
            if f.file_stem()
                .is_some_and(|s| test_mods.contains(s.to_string_lossy().as_ref()))
            {
                continue;
            }
            let text = std::fs::read_to_string(&f).unwrap();
            // unit tests (and their SKIP messages) sit after the first `#[cfg(test)]`
            let lib = text.split("#[cfg(test)]").next().unwrap();
            for (n, l) in lib.lines().enumerate() {
                let code = l.split("//").next().unwrap();
                if code.contains("eprintln!") || code.contains("eprint!") {
                    bad.push(format!("{}:{}", f.display(), n + 1));
                }
            }
        }
    }
    assert!(bad.is_empty(), "eprintln! in library code: {bad:?}");
}

// covers S23-R008
#[test]
fn server_engines_open_prefill_and_decode_spans() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    // the two device engines (`gpu.rs`, `hip.rs`) run their requests through `device_seq.rs` (ADR 0026 stage 3)
    for f in ["cpu.rs", "device_seq.rs"] {
        let text = std::fs::read_to_string(src.join(f)).unwrap();
        for span in ["\"prefill\"", "\"decode\""] {
            assert!(
                text.contains(&format!("debug_span!(target: \"strata::engine\", {span}")),
                "{f} lacks the {span} span"
            );
        }
    }
}
