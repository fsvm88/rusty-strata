//! The HIP engine serving `deepseek4` and `deepseek41` files through the matvec offload (spec S24-R010, ADR 0025): greedy text equal to the CPU engine's, prefix
//! reuse by position rollback, and a slot file round trip, on every synthetic variant. Skips with a note without an AMD GPU.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::PathBuf;

use common::generation::{gen_stats, request_greedy};
use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::engine::Engine;
use strata_server::hip::HipEngine;

fn meta() -> Vec<(String, Value)> {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(vec![Value::Str("a b".into())]),
        ),
        (
            "tokenizer.chat_template".into(),
            Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
        ),
    ]
}

fn files() -> Vec<(&'static str, PathBuf)> {
    let dir = std::env::temp_dir();
    let v4 = dir.join(format!("strata-hipd4srv-{}.gguf", std::process::id()));
    std::fs::write(
        &v4,
        engine_common::tiny_deepseek4_opts(
            13,
            &engine_common::Deepseek4Opts {
                meta: meta(),
                ..engine_common::Deepseek4Opts::default()
            },
        ),
    )
    .unwrap();
    let v41 = dir.join(format!("strata-hipd41srv-{}.gguf", std::process::id()));
    std::fs::write(
        &v41,
        engine_common::tiny_deepseek41_opts(
            13,
            &engine_common::Deepseek41Opts {
                meta: meta(),
                ..engine_common::Deepseek41Opts::default()
            },
        ),
    )
    .unwrap();
    vec![("v4", v4), ("v41", v41)]
}

// covers S24-R010
#[test]
fn the_hip_engine_serves_deepseek4_and_41_like_the_cpu_engine() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    for (name, path) in files() {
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
            std::env::temp_dir().join(format!("strata-hipd4x-{name}-{}.slot", std::process::id()));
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
