//! Rope scaling at the server boundary (spec S20): the model file's `rope.scaling.*` keys reach the engine, and
//! `CpuEngine::with_rope_scaling` (the flags/config path) overrides them.
#![allow(missing_docs)]

// the tiny random qwen3moe fixture from the engine tests (included from its file, not copied; tokenizer keys added
// through its `extra` hook)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use common::generation::PROMPT;
use strata_engine::rope::{RopeScalingArgs, RopeScalingType};
use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, GenRequest, Prefill};

fn greedy(max_new: usize) -> GenRequest {
    GenRequest {
        ids: PROMPT.to_vec(),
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

/// The tiny qwen3moe model, with a tokenizer and `rope_meta` keys added (already `qwen3moe.`-prefixed).
fn fixture(tag: &str, seed: u64, rope_meta: Vec<(String, Value)>) -> PathBuf {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let mut meta = vec![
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
    meta.extend(rope_meta);
    let bytes = engine_common::tiny_qwen3moe_opts(
        seed,
        &engine_common::Qwen3Opts {
            meta,
            ..engine_common::Qwen3Opts::default()
        },
    );
    let path = std::env::temp_dir().join(format!(
        "strata-q3rope-{tag}-{seed}-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// The greedy continuation of the engine with these rope args (`None` = the file's keys decide).
fn greedy_tokens(path: &Path, rope: Option<RopeScalingArgs>, n: usize) -> Result<Vec<u32>, String> {
    let e = CpuEngine::open_lazy(path, "m", 1024).unwrap();
    let e = match rope {
        Some(r) => e.with_rope_scaling(r),
        None => e,
    };
    let mut out = Vec::new();
    e.generate(&greedy(n), &AtomicBool::new(false), &mut |t| out.push(t))
        .map_err(|err| err.to_string())?;
    Ok(out)
}

fn yarn_file_meta(factor: f32) -> Vec<(String, Value)> {
    vec![
        ("rope.scaling.type".into(), Value::Str("yarn".into())),
        ("rope.scaling.factor".into(), Value::F32(factor)),
    ]
}

fn yarn_args(factor: f64) -> RopeScalingArgs {
    RopeScalingArgs {
        kind: Some(RopeScalingType::Yarn),
        factor: Some(factor),
        ..RopeScalingArgs::default()
    }
}

// covers S20-R002
#[test]
fn file_keys_reach_the_engine_and_the_override_wins() {
    // A tiny random model sometimes keeps the same greedy path under scaling. Equality is asserted for every
    // seed; separation is required from at least one, or the file keys could be ignored without noticing.
    let mut separated = 0;
    for seed in 1..=8u64 {
        let scaled = fixture("file-yarn", seed, yarn_file_meta(2.0));
        let plain = fixture("file-none", seed, Vec::new());

        let scaled_default = greedy_tokens(&scaled, None, 6).unwrap();
        let plain_default = greedy_tokens(&plain, None, 6).unwrap();
        assert_eq!(scaled_default.len(), 6);
        if scaled_default != plain_default {
            separated += 1;
        }

        // an explicit `none` opts out of the file's scaling: the plain file's tokens, exactly
        let opted_out = greedy_tokens(
            &scaled,
            Some(RopeScalingArgs {
                kind: Some(RopeScalingType::None),
                ..RopeScalingArgs::default()
            }),
            6,
        )
        .unwrap();
        assert_eq!(
            opted_out, plain_default,
            "seed {seed}: an explicit none must be the unscaled run, token for token"
        );

        // the flags' yarn factor 2 over an unscaled file reproduces the scaled file's run
        let flagged = greedy_tokens(&plain, Some(yarn_args(2.0)), 6).unwrap();
        assert_eq!(
            flagged, scaled_default,
            "seed {seed}: the flag override must resolve to the same rotation as the file's keys"
        );

        std::fs::remove_file(&scaled).unwrap();
        std::fs::remove_file(&plain).unwrap();
    }
    assert!(
        separated > 0,
        "no seed separated the scaled and unscaled greedy runs"
    );
}

// covers S20-R008
#[test]
fn invalid_overrides_fail_the_load_with_a_message() {
    let plain = fixture("bad-args", 11, Vec::new());
    let bad = RopeScalingArgs {
        factor: Some(0.5),
        kind: Some(RopeScalingType::Linear),
        ..RopeScalingArgs::default()
    };
    let e = CpuEngine::open_lazy(&plain, "m", 1024)
        .unwrap()
        .with_rope_scaling(bad);
    let err = match e.generate(&greedy(2), &AtomicBool::new(false), &mut |_| {}) {
        Ok(_) => panic!("--rope-scale 0.5 must fail the load"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("rope scale") && err.contains(">= 1"), "{err}");
    std::fs::remove_file(&plain).unwrap();
}
