//! The HIP engine serving `deepseek2` / `deepseek32` files (spec S24-R004, ADR 0025): greedy text equal to the CPU engine's, prefix
//! reuse by position rollback, and a slot file round trip, on every synthetic variant. Skips with a note without an AMD GPU.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, GenRequest, Prefill};
use strata_server::hip::HipEngine;

fn variants() -> Vec<(&'static str, common::Deepseek2Opts)> {
    let d = common::Deepseek2Opts::default;
    vec![
        ("v2", d()),
        ("lite", common::Deepseek2Opts { lite: true, ..d() }),
        ("v3", common::Deepseek2Opts { v3: true, ..d() }),
        ("v32", common::Deepseek2Opts { dsa: true, ..d() }),
    ]
}

fn fixture(tag: &str, mut opts: common::Deepseek2Opts) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    opts.meta = vec![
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
    ];
    let path = std::env::temp_dir().join(format!(
        "strata-hipds2srv-{tag}-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, common::tiny_deepseek2_opts(11, &opts)).unwrap();
    path
}

fn request(ids: Vec<u32>, max_new: usize) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

fn gen_stats(e: &dyn Engine, req: &GenRequest) -> (Vec<u32>, strata_server::engine::GenStats) {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let stats = e
        .generate(req, &cancel, &mut |t| out.push(t))
        .expect("generate");
    (out, stats)
}

// covers S24-R004
#[test]
fn the_hip_engine_serves_deepseek2_like_the_cpu_engine() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    for (name, opts) in variants() {
        let path = fixture(name, opts);
        let cpu = CpuEngine::open_lazy(&path, "cpu", 64).expect("cpu engine");
        let hip = HipEngine::open(&path, "hip", 64).expect("hip engine");
        let first = request(vec![5, 17, 3, 9, 41, 2], 8);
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
        let follow = request(ids, 6);
        let (want2, _) = gen_stats(&cpu, &follow);
        let (got2, s2) = gen_stats(&hip, &follow);
        assert!(s2.cached_tokens >= 6, "{name}: cached {}", s2.cached_tokens);
        assert_eq!(got2, want2, "{name}: reuse changed the text");
        // a slot round trip through a fresh engine: saved after the first request, served to the follow-up
        let saver = HipEngine::open(&path, "hip", 64).expect("hip engine");
        let (g1, _) = gen_stats(&saver, &first);
        assert_eq!(g1, want);
        let slot =
            std::env::temp_dir().join(format!("strata-hipds2-{name}-{}.slot", std::process::id()));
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
