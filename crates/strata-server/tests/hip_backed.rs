//! The HIP engine behind the server's `Engine` trait (spec S11-R013): a synthetic qwen3moe file, greedy generation
//! against the CPU engine, and the typed refusals. Skips with a note when no AMD GPU is visible.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::engine::{Engine, GenRequest};
use strata_server::hip::HipEngine;

/// xorshift64*: the fixture writer's generator.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[path = "../../strata-gpu/tests/common/fixture.rs"]
mod fixture;

use fixture::{Cfg, Family};

fn tokenizer_meta(vocab: usize) -> Vec<(String, Value)> {
    let tokens: Vec<Value> = (0..vocab).map(|i| Value::Str(format!("t{i}"))).collect();
    vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
        ("tokenizer.ggml.merges".into(), Value::Array(Vec::new())),
        (
            "tokenizer.chat_template".into(),
            Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
        ),
    ]
}

fn model_file(dir: &std::path::Path, family: Family, seed: u64) -> std::path::PathBuf {
    let cfg = Cfg {
        vocab: 96,
        extra_meta: tokenizer_meta(96),
        ..Cfg::base(family, seed)
    };
    let path = dir.join(format!("synthetic-hip-{family:?}.gguf"));
    std::fs::write(&path, fixture::write(&cfg)).unwrap();
    path
}

fn request(ids: Vec<u32>, max_new: usize) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams::default(),
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::default(),
        pin: None,
        checkpoint: true,
    }
}

fn run(engine: &dyn Engine, req: &GenRequest) -> (Vec<u32>, usize) {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let stats = engine
        .generate(req, &cancel, &mut |t| out.push(t))
        .expect("generate");
    (out, stats.completion_tokens)
}

// covers S11-R013
#[test]
fn the_hip_engine_generates_the_cpu_engines_text() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let hip = HipEngine::open(&path, "hip-synthetic", 64).expect("hip engine");
    let cpu =
        strata_server::cpu::CpuEngine::open_lazy(&path, "cpu-synthetic", 64).expect("cpu engine");
    for ids in [vec![5, 17, 3, 90], vec![9, 42, 1]] {
        let req = request(ids, 6);
        let (want, n) = run(&cpu, &req);
        let (got, m) = run(&hip, &req);
        assert_eq!(got, want, "HIP text differs from the CPU engine's");
        assert_eq!(m, n);
        assert!(!got.is_empty(), "non-vacuous");
    }
    eprintln!(
        "HIP engine: {} (loaded {})",
        hip.describe(),
        hip.is_loaded()
    );
}

// covers S11-R013
#[test]
fn a_context_too_small_is_the_typed_refusal() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let engine = HipEngine::open(&path, "hip-synthetic", 4).expect("hip engine");
    let cancel = AtomicBool::new(false);
    let e = engine
        .generate(&request(vec![1, 2, 3, 4, 5], 2), &cancel, &mut |_| {})
        .expect_err("prompt over the context");
    assert!(
        matches!(e, strata_server::engine::EngineError::ContextFull { .. }),
        "{e:?}"
    );
}

// covers S11-R013
#[test]
fn the_hip_engine_serves_qwen2moe_and_mixtral() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for (family, seed) in [(Family::Qwen2Moe, 72), (Family::Mixtral, 73)] {
        let path = model_file(dir.path(), family, seed);
        let hip = HipEngine::open(&path, "hip-synthetic", 64).expect("hip engine");
        let cpu = strata_server::cpu::CpuEngine::open_lazy(&path, "cpu-synthetic", 64)
            .expect("cpu engine");
        let req = request(vec![5, 17, 3, 90], 5);
        let (want, n) = run(&cpu, &req);
        let (got, m) = run(&hip, &req);
        assert_eq!(
            got, want,
            "{family:?}: HIP text differs from the CPU engine's"
        );
        assert_eq!(m, n);
        assert!(!got.is_empty());
        eprintln!("HIP {family:?}: {}", hip.describe());
    }
}

// covers S11-R013
#[test]
#[ignore = "real file + HIP device; hand-run"]
fn the_real_qwen35_engine_loads_and_reports_the_split() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN35") else {
        eprintln!("SKIP: STRATA_REAL_QWEN35 is not set");
        return;
    };
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = HipEngine::open_with_budget(
        std::path::Path::new(&path),
        "hip-qwen35",
        64,
        0,
        Some(6144 << 20),
    )
    .expect("hip engine");
    let text = hip.describe();
    assert!(text.contains("qwen35moe"), "{text}");
    assert!(text.contains("of 40 layers"), "{text}");
    assert_eq!(hip.max_context(), 64);
    assert!(hip.is_loaded());
    eprintln!("HIP qwen35 engine: {text}");
}

// covers S11-R013
#[test]
#[ignore = "real 68 GB pack + HIP device; hand-run"]
fn the_real_qwen4_engine_loads_and_reports_the_layers() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN4") else {
        eprintln!("SKIP: STRATA_REAL_QWEN4 is not set");
        return;
    };
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = HipEngine::open_with_budget(
        std::path::Path::new(&path),
        "hip-qwen4",
        64,
        0,
        Some(6144 << 20),
    )
    .expect("hip engine");
    let text = hip.describe();
    assert!(text.contains("qwen4exp"), "{text}");
    assert_eq!(hip.max_context(), 64);
    assert!(hip.is_loaded());
    eprintln!("HIP qwen4 engine: {text}");
}
