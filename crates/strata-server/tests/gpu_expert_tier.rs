//! S08-R013 on the server's device engine: the adaptive expert tier (`device.expert_adapt_every`,
//! `device.expert_adapt_max_swaps`, `device.expert_profile_save`) through `GpuBackedEngine`, on a synthetic `qwen3moe`
//! file with four layers, three of them on the device with one expert resident per layer. Built only with
//! `--features gpu`; skips with a printed note without an adapter or with `STRATA_TEST_GPU=0`.
#![cfg(feature = "gpu")]
#![allow(missing_docs)]

// the synthetic fixture writer of strata-gpu, compiled unchanged
#[path = "../../strata-gpu/tests/common/mod.rs"]
mod gpu_common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use gpu_common::fixture::{self, Cfg, Family};
use strata_engine::expert_plan::Profile;
use strata_engine::sampler::SamplerParams;
use strata_gguf::Value as GgufValue;
use strata_gpu::Split;
use strata_server::cpu::CpuEngine;
use strata_server::device::Refusal;
use strata_server::engine::{Engine, GenRequest, GenStats, Prefill};
use strata_server::gpu::{GpuBackedEngine, GpuOptions};

/// The payload seed of the fixture.
const SEED: u64 = 1;
/// Device layers: the first three of four, so the staged expert cache runs with one CPU layer and the head.
const DEVICE_LAYERS: usize = 3;
/// One expert of the fixture's three F32 projections (gate and up 256 x 256, down the same): the budget of one resident
/// expert per device layer.
const ONE_EXPERT: u64 = 3 * 256 * 256 * 4;
/// Two prompts with no shared prefix, so the second request never reuses the first one's session.
const P1: [u32; 12] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
const P2: [u32; 8] = [40, 41, 42, 43, 44, 45, 46, 47];

fn device_or_skip(test: &str) -> bool {
    if std::env::var("STRATA_TEST_GPU").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_GPU=0");
        return false;
    }
    match strata_gpu::Gpu::new(false) {
        Ok(Some(_)) => true,
        Ok(None) => {
            eprintln!("SKIP {test}: no wgpu adapter on this machine");
            false
        }
        Err(e) => {
            eprintln!("SKIP {test}: {e}");
            false
        }
    }
}

/// The byte-level tokenizer keys: one token per byte.
fn tokenizer_meta() -> Vec<(String, GgufValue)> {
    let tokens: Vec<GgufValue> = (0..=255u8)
        .map(|b| GgufValue::Str(strata_tok::byte_to_char(b).to_string()))
        .collect();
    vec![
        ("tokenizer.ggml.model".into(), GgufValue::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), GgufValue::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)),
        ("tokenizer.ggml.merges".into(), GgufValue::Array(Vec::new())),
        (
            "tokenizer.chat_template".into(),
            GgufValue::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
        ),
    ]
}

fn write_model(dir: &Path) -> PathBuf {
    let cfg = Cfg {
        vocab: 256,
        extra_meta: tokenizer_meta(),
        n_layer: 4,
        ..Cfg::base(Family::Qwen3Moe, SEED)
    };
    let path = dir.join("synthetic-qwen3moe-4l.gguf");
    std::fs::write(&path, fixture::write(&cfg)).unwrap();
    path
}

/// The server's options for the tier: one expert resident per device layer, `adapt_every` device tokens between passes
/// (`None` off), two swaps per layer and pass, and the profile path.
fn options(adapt_every: Option<u64>, profile: Option<&Path>) -> GpuOptions {
    GpuOptions {
        split: Split::Layers(DEVICE_LAYERS),
        reserve_bytes: 0,
        cap_bytes: None,
        gumbel: false,
        spec_draft: 0,
        expert_cache_bytes: Some(ONE_EXPERT),
        mtp_path: None,
        kv_resident: None,
        mtp_draft_vocab: None,
        spec_adaptive: false,
        mtp_tuning: Default::default(),
        expert_adapt_every: adapt_every,
        expert_adapt_max_swaps: 2,
        expert_profile_save: profile.map(Path::to_path_buf),
    }
}

fn open(path: &Path, opts: GpuOptions) -> Result<GpuBackedEngine, Refusal> {
    GpuBackedEngine::open(path, "m", 64, opts, &[])
}

fn request(ids: &[u32], max_new: usize) -> GenRequest {
    GenRequest {
        ids: ids.to_vec(),
        max_new,
        sampling: SamplerParams {
            temperature: 0.0,
            seed: 1,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

fn generate(e: &dyn Engine, ids: &[u32], max_new: usize) -> (Vec<u32>, GenStats) {
    let mut out = Vec::new();
    let st = e
        .generate(&request(ids, max_new), &AtomicBool::new(false), &mut |t| {
            out.push(t)
        })
        .unwrap();
    (out, st)
}

fn cpu_text(path: &Path, ids: &[u32], max_new: usize) -> Vec<u32> {
    let cpu = CpuEngine::open_lazy(path, "m", 64).unwrap();
    generate(&cpu, ids, max_new).0
}

fn read_profile(path: &Path) -> Profile {
    let bytes = std::fs::read(path).expect("the profile file");
    Profile::from_bytes(&bytes).expect("a readable expert profile")
}

// covers S08-R013
/// Off (the default): no pass runs, whatever the routing counts are, and the greedy text is the CPU engine's, as it was
/// before the tier existed.
#[test]
fn the_tier_is_off_by_default_and_the_text_is_the_cpu_engines() {
    if !device_or_skip("the_tier_is_off_by_default_and_the_text_is_the_cpu_engines") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let e = open(&path, options(None, None)).expect("device engine with a partial expert cache");
    for prompt in [&P1[..], &P2[..]] {
        let (got, _) = generate(&e, prompt, 6);
        assert_eq!(got, cpu_text(&path, prompt, 6), "greedy ids, tier off");
    }
    assert_eq!(e.expert_swaps_total(), 0, "off: no swap is ever made");
    assert!(
        e.expert_routes_total() > 0,
        "the routes are still counted (the counts cost nothing to the text)"
    );
}

// covers S08-R013
/// On: the pass waits for the request after the one that crossed the interval (never inside a request), it swaps hot
/// experts in, and the greedy text after the swaps still equals the CPU engine's.
#[test]
fn the_pass_runs_between_requests_and_the_text_still_equals_the_cpu_engine() {
    let name = "the_pass_runs_between_requests_and_the_text_still_equals_the_cpu_engine";
    if !device_or_skip(name) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    // 8 device tokens between passes; request 1 steps 17 (12 prompt, 5 fed of its 6 replies), past the interval
    let e = open(&path, options(Some(8), None)).expect("device engine with the tier on");
    let (g1, _) = generate(&e, &P1, 6);
    assert_eq!(g1, cpu_text(&path, &P1, 6), "request 1 (before any pass)");
    assert_eq!(
        e.expert_swaps_total(),
        0,
        "the interval was crossed inside request 1: the pass waits for the next request"
    );
    let (g2, _) = generate(&e, &P2, 6);
    assert_eq!(g2, cpu_text(&path, &P2, 6), "request 2, after the pass");
    assert!(
        e.expert_swaps_total() > 0,
        "one expert of eight resident per layer: the routed hot ones must come in"
    );
}

// covers S08-R013
/// The learned profile is saved when the model unloads (not during a request), the counts carry over an unload and a
/// reload, and the next save includes the later requests.
#[test]
fn the_profile_is_saved_on_unload_and_the_counts_carry_over_a_reload() {
    let name = "the_profile_is_saved_on_unload_and_the_counts_carry_over_a_reload";
    if !device_or_skip(name) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let profile = dir.path().join("learned-profile.bin");
    let e = open(&path, options(None, Some(&profile))).expect("device engine");
    let _ = generate(&e, &P1, 6);
    let routes = e.expert_routes_total();
    assert!(routes > 0, "request 1 routed experts");
    assert!(!profile.exists(), "nothing is saved during a request");

    assert!(e.unload(), "the model was loaded");
    let first = read_profile(&profile);
    assert_eq!(
        first.n_layers, DEVICE_LAYERS as u32,
        "one ranking over the device layers"
    );
    assert_eq!(
        e.expert_routes_total(),
        routes,
        "unloaded: the counts of the earlier load are kept"
    );

    e.load().expect("reload");
    assert_eq!(
        e.expert_routes_total(),
        routes,
        "a reloaded engine starts with the carried counts, not zero"
    );
    let _ = generate(&e, &P2, 6);
    assert!(
        e.expert_routes_total() > routes,
        "request 2 adds its routes"
    );
    assert!(e.unload());
    let second = read_profile(&profile);
    assert!(
        second.ranked.len() >= first.ranked.len(),
        "counts only grow, so the ranking never loses an expert"
    );
}

// covers S08-R013
/// A dropped engine saves its learned profile too, so a process that exits without an unload keeps what it learned.
#[test]
fn dropping_the_engine_saves_the_learned_profile() {
    let name = "dropping_the_engine_saves_the_learned_profile";
    if !device_or_skip(name) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let profile = dir.path().join("dropped-profile.bin");
    let e = open(&path, options(None, Some(&profile))).expect("device engine");
    let _ = generate(&e, &P1, 6);
    assert!(!profile.exists());
    drop(e);
    let p = read_profile(&profile);
    assert_eq!(p.n_layers, DEVICE_LAYERS as u32);
    assert!(!p.ranked.is_empty(), "the routed experts are ranked");
}

// covers S08-R013
/// The tier and the profile need an expert cache: without `device.expert_cache_mib` the load refuses and names the key.
#[test]
fn the_tier_without_an_expert_cache_is_refused_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let mut opts = options(Some(8), None);
    opts.expert_cache_bytes = None;
    let refusal = match open(&path, opts) {
        Err(r) => r,
        Ok(_) => panic!("a tier without an expert cache must refuse"),
    };
    match refusal {
        Refusal::Option(m) => assert!(m.contains("expert_cache_mib"), "{m}"),
        other => panic!("expected an option refusal, got {other:?}"),
    }
}
