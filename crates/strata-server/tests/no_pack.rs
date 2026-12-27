//! S16-R001: the engine loads a GGUF directly and writes nothing next to it (no pack step, no sidecar cache).
#![allow(missing_docs)]

// the tiny random qwen4exp fixture from the engine tests, as in prefill_chunk.rs
mod common;

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use strata_server::cpu::CpuEngine;
use strata_server::engine::Engine;

/// The directory's entries with their sizes and contents.
fn snapshot(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let p = e.unwrap().path();
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read(&p).unwrap(),
            )
        })
        .collect()
}

/// Restores write permission on drop so the temporary directory can be removed.
struct Writable(PathBuf);

impl Drop for Writable {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
    }
}

fn model_bytes() -> Vec<u8> {
    // the fixture has no tokenizer or chat template; the CPU engine needs both to load
    common::arch::qwen4_bytes()
}

// covers S16-R001
#[test]
fn a_gguf_loads_and_generates_from_a_read_only_directory_leaving_it_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny-qwen4.gguf");
    std::fs::write(&path, model_bytes()).unwrap();
    let before = snapshot(dir.path());
    // read-only: a derived file written next to the model would fail here
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o555)).unwrap();
    let _restore = Writable(dir.path().to_path_buf());

    let engine = CpuEngine::load(&path, "m", 1024).expect("a GGUF loads with no pack present");
    let req = common::generation::request_greedy(vec![1, 2, 3], 4);
    let mut out = Vec::new();
    engine
        .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
        .expect("generation runs from the GGUF alone");
    assert!(!out.is_empty(), "the fixture generates something");

    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(
        snapshot(dir.path()),
        before,
        "nothing was written next to the model"
    );
}
