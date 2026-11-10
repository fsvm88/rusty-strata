//! The body the HIP-engine architecture tests share (spec S24-R004, R007, R010; ADR 0025): for each synthetic variant, the HIP engine's
//! greedy text equals the CPU engine's, a follow-up reuses the live prefix by position rollback with the same text, and a slot file
//! saved by one engine is served by a fresh one. Skips with a note without an AMD GPU.

use std::path::PathBuf;

use strata_server::cpu::CpuEngine;
use strata_server::engine::Engine;
use strata_server::hip::HipEngine;

use super::generation::{gen_stats, request_greedy};

/// Runs the checks on each `(name, fixture path)` case. The cases are built only once the device check has passed; each fixture
/// is removed after its case. Slot files are named `<slot_stem>-<name>-<pid>.slot`.
pub fn serves_like_the_cpu_engine(
    slot_stem: &str,
    cases: impl FnOnce() -> Vec<(&'static str, PathBuf)>,
) {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    for (name, path) in cases() {
        let cpu = CpuEngine::open_lazy(&path, "cpu", 64).expect("cpu engine");
        let hip = HipEngine::open(&path, "hip", 64).expect("hip engine");
        let first = request_greedy(vec![5, 17, 3, 9, 41, 2], 8);
        let (want, _) = gen_stats(&cpu, &first);
        let (got, s1) = gen_stats(&hip, &first);
        assert!(!got.is_empty(), "{name}: non-vacuous");
        assert_eq!(
            got, want,
            "{name}: the HIP text differs from the CPU engine's"
        );
        assert_eq!(s1.cached_tokens, 0);
        // a follow-up that repeats the prompt and the reply reuses the live prefix (position rollback) and keeps the text
        let mut ids = vec![5, 17, 3, 9, 41, 2];
        ids.extend(&got);
        ids.extend([7, 11]);
        let follow = request_greedy(ids, 6);
        let (want2, _) = gen_stats(&cpu, &follow);
        let (got2, s2) = gen_stats(&hip, &follow);
        assert!(s2.cached_tokens >= 6, "{name}: cached {}", s2.cached_tokens);
        assert_eq!(got2, want2, "{name}: reuse changed the text");
        // a slot round trip through a fresh engine: saved after the first request, served to the follow-up
        let saver = HipEngine::open(&path, "hip", 64).expect("hip engine");
        let (g1, _) = gen_stats(&saver, &first);
        assert_eq!(g1, want);
        let slot =
            std::env::temp_dir().join(format!("{slot_stem}-{name}-{}.slot", std::process::id()));
        let info = saver.slot_save(&slot).expect("slot save");
        let fresh = HipEngine::open(&path, "hip", 64).expect("hip engine");
        let back = fresh
            .slot_restore(&slot)
            .unwrap_or_else(|e| panic!("{name}: slot restore: {e:?}"));
        assert_eq!(back.tokens, info.tokens);
        let (got3, s3) = gen_stats(&fresh, &follow);
        assert_eq!(
            s3.cached_tokens, info.tokens,
            "{name}: the restored prefix is served"
        );
        assert_eq!(got3, want2, "{name}: the restored session changed the text");
        let _ = std::fs::remove_file(&slot);
        let _ = std::fs::remove_file(&path);
    }
}
