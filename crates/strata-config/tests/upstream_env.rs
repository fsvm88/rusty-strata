//! S13-R012/O2: the upstream `STRATA_*` inventory. The generated list is checked against a fresh scan of the
//! upstream checkout when it is present on this machine (skipped with a note otherwise), every name classifies, the
//! registry's honoured names are exactly the upstream names this build reads, and the startup notice covers only set
//! upstream switches this build does not read.
#![allow(missing_docs)]

use std::collections::BTreeSet;
use std::path::Path;

use strata_config::env::{
    REGISTRY, UpstreamClass, unimplemented_notice, unimplemented_switches, upstream_class,
};
use strata_config::upstream_env::UPSTREAM;

/// The scan of `tools/upstream_env.py`, in Rust (the same extensions and skipped directories), so the committed list
/// can be re-derived here.
fn scan(root: &Path) -> BTreeSet<String> {
    fn walk(dir: &Path, out: &mut BTreeSet<String>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if p.is_dir() {
                if name.starts_with(".git")
                    || matches!(name, "third_party" | ".venv" | "node_modules" | "build")
                {
                    continue;
                }
                walk(&p, out);
            } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| {
                matches!(
                    x,
                    "c" | "cc"
                        | "cpp"
                        | "cu"
                        | "h"
                        | "hpp"
                        | "py"
                        | "sh"
                        | "md"
                        | "txt"
                        | "json"
                        | "toml"
                        | "yaml"
                        | "yml"
                        | "cmake"
                )
            }) && let Ok(text) = std::fs::read_to_string(&p)
            {
                let mut rest = text.as_str();
                while let Some(i) = rest.find("STRATA_") {
                    let tail = &rest[i..];
                    let end = tail
                        .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                        .unwrap_or(tail.len());
                    if end > "STRATA_".len() {
                        out.insert(tail[..end].to_string());
                    }
                    rest = &tail[end..];
                }
            }
        }
    }
    let mut out = BTreeSet::new();
    walk(root, &mut out);
    out
}

// covers S13-R012
#[test]
fn the_inventory_matches_a_fresh_scan_of_the_checkout() {
    let root = Path::new("/var/lib/strata/strata");
    if !root.is_dir() {
        eprintln!("SKIP: the upstream checkout is not on this machine");
        return;
    }
    let fresh = scan(root);
    let listed: BTreeSet<String> = UPSTREAM.iter().map(|s| (*s).to_string()).collect();
    let missing: Vec<&String> = fresh.difference(&listed).collect();
    let extra: Vec<&String> = listed.difference(&fresh).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "the committed inventory drifted: {} names not listed (first: {:?}), {} listed but not found (first: {:?}); regenerate with `python3 tools/upstream_env.py`",
        missing.len(),
        missing.first(),
        extra.len(),
        extra.first()
    );
    eprintln!(
        "inventory: {} upstream names, equal to a fresh scan",
        listed.len()
    );
}

// covers S13-R012
#[test]
fn every_name_classifies_and_the_registry_matches_its_upstream_names() {
    let mut honoured: Vec<&str> = Vec::new();
    for name in UPSTREAM {
        match upstream_class(name) {
            Some(UpstreamClass::Honoured) => honoured.push(name),
            Some(UpstreamClass::Mapped(note)) | Some(UpstreamClass::Dropped(note)) => {
                assert!(!note.is_empty(), "{name}: an empty note");
            }
            None => panic!("{name} is in the inventory but classifies as nothing"),
        }
    }
    // the honoured upstream names are exactly the registry's names that the checkout uses
    let mut expected: Vec<&str> = REGISTRY
        .iter()
        .map(|v| v.name)
        .filter(|n| UPSTREAM.contains(n))
        .collect();
    expected.sort_unstable();
    assert_eq!(
        honoured, expected,
        "honoured upstream names vs the registry"
    );
    // our own variables are not upstream names, and classify as nothing
    for v in REGISTRY {
        if !UPSTREAM.contains(&v.name) {
            assert_eq!(upstream_class(v.name), None, "{} is ours", v.name);
        }
    }
    assert!(
        honoured.contains(&"STRATA_API_KEY"),
        "the API key switch is honoured"
    );
    eprintln!(
        "inventory: {} honoured upstream names: {honoured:?}",
        honoured.len()
    );
}

// covers S13-R012
#[test]
fn the_notice_lists_only_set_upstream_switches_this_build_does_not_read() {
    let vars = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    };
    // a backend tuning switch, a mapped switch and an unrelated variable: two notices, in name order
    let set = vars(&[
        ("STRATA_MODEL", "/models/x.gguf"),
        ("HOME", "/home/x"),
        ("STRATA_CUDA_TESTS", "1"),
    ]);
    let lines = unimplemented_notice(set.clone().into_iter());
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0].starts_with("STRATA_CUDA_TESTS is an upstream switch"),
        "{lines:?}"
    );
    assert!(lines[0].contains("another backend"), "{lines:?}");
    assert!(
        lines[1].starts_with("STRATA_MODEL is an upstream switch"),
        "{lines:?}"
    );
    assert!(lines[1].contains("`--model`"), "{lines:?}");
    // a registered variable and our own ones are silent
    let quiet = vars(&[
        ("STRATA_API_KEY", "k"),
        ("STRATA_LOG", "debug"),
        ("STRATA_NO_SIMD", "1"),
        ("PATH", "/bin"),
    ]);
    assert!(unimplemented_switches(quiet.into_iter()).is_empty());
    eprintln!("notice: 2 of 3 set names reported; registered and foreign variables stay silent");
}
