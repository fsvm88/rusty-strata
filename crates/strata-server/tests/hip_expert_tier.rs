//! The HIP expert tier's profile (S08-R013): the device counters of the routed experts, read at each request end, on
//! unload and on drop, and the profile saved from them (atomically, periodically). The adaptive swap is refused on HIP
//! (no per-expert swap path, ADR 0019 addendum). Synthetic qwen3moe files only; skips without a HIP device.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::time::Duration;

use strata_engine::attention::KvFormat;
use strata_engine::expert_plan::Profile;
use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::engine::{Engine, GenRequest, GenStats};
use strata_server::hip::{HipEngine, HipLoadError, HipTier};

/// xorshift64*: the fixture writer's generator (the fixture reads it as `super::Rng`).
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

#[path = "../../strata-gpu/tests/common/mod.rs"]
mod gpu_common;

use gpu_common::fixture::{self, Cfg, Family};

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

fn model_file(dir: &std::path::Path, seed: u64) -> std::path::PathBuf {
    let cfg = Cfg {
        vocab: 96,
        extra_meta: tokenizer_meta(96),
        ..Cfg::base(Family::Qwen3Moe, seed)
    };
    let path = dir.join(format!("synthetic-tier-{seed}.gguf"));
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

fn gen_stats(engine: &dyn Engine, req: &GenRequest) -> (Vec<u32>, GenStats) {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let stats = engine
        .generate(req, &cancel, &mut |t| out.push(t))
        .expect("generate");
    (out, stats)
}

/// A budget of zero: every routed expert of every layer is in pinned host memory (the expert offload), so the
/// placement-derived counts are all misses and the device counters have something to agree with.
fn offloaded(path: &std::path::Path, tier: HipTier) -> HipEngine {
    HipEngine::open_tiered(
        path,
        "hip-tier",
        64,
        0,
        None,
        Some(0),
        None,
        KvFormat::F32,
        None,
        tier,
    )
    .expect("open with the tier")
}

fn counting(path: &std::path::Path) -> HipTier {
    HipTier {
        segment_mib: None,
        profile: None,
        profile_save: Some(path.to_path_buf()),
        profile_save_every: None,
    }
}

fn total(counts: &[Vec<u64>]) -> u64 {
    counts.iter().flatten().sum()
}

/// The profile ranks exactly the experts with a count, hottest first, and agrees with the engine's counts.
fn assert_ranked_as_counted(profile: &Profile, counts: &[Vec<u64>]) {
    assert_eq!(profile.n_layers as usize, counts.len(), "layers");
    assert_eq!(profile.n_expert as usize, counts[0].len(), "experts");
    let nonzero = counts.iter().flatten().filter(|&&c| c > 0).count();
    assert_eq!(profile.ranked.len(), nonzero, "one entry per routed expert");
    let count_of = |(l, e): (u16, u16)| counts[l as usize][e as usize];
    for w in profile.ranked.windows(2) {
        assert!(count_of(w[0]) >= count_of(w[1]), "hottest first: {w:?}");
    }
}

fn read_profile(path: &std::path::Path) -> Profile {
    Profile::from_bytes(&std::fs::read(path).expect("the profile file")).expect("a valid profile")
}

fn no_temp_files(dir: &std::path::Path) {
    for e in std::fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.ends_with(".tmp"), "a temporary file was left: {name}");
    }
}

// covers S08-R013
#[test]
fn with_the_tier_off_the_text_is_the_same_and_the_device_is_never_read_for_counts() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 71);
    let reqs = [request(vec![5, 17, 3, 90], 6), request(vec![40, 41], 4)];
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let off = offloaded(&path, HipTier::default());
    let on = offloaded(&path, counting(&dir.path().join("p.strp")));
    for req in &reqs {
        let (want, _) = gen_stats(&resident, req);
        let (got_off, _) = gen_stats(&off, req);
        let (got_on, _) = gen_stats(&on, req);
        assert_eq!(got_off, want, "tier off: the offloaded text");
        assert_eq!(got_on, want, "tier on: counting does not change the text");
    }
    assert!(
        !off.counting_enabled(),
        "off: the counters are not allocated"
    );
    assert!(off.expert_counts().is_empty());
    // the request ends and the unload skipped the device read: nothing was folded while the tier is off
    assert!(off.unload());
    assert_eq!(
        off.route_count_reads(),
        0,
        "no readback of the counters when the tier is off"
    );
    assert!(on.counting_enabled());
    assert!(
        on.route_count_reads() >= 2,
        "the tier reads the counters at each request end"
    );
}

// covers S08-R013
#[test]
fn the_counts_agree_with_the_placement_derived_uses_of_every_device_layer() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 77);
    let prof = dir.path().join("p.strp");
    let engine = offloaded(&path, counting(&prof));
    let (_, s) = gen_stats(&engine, &request(vec![5, 17, 3, 90], 6));
    let counts = engine.expert_counts();
    assert!(!counts.is_empty(), "the tier counted something");
    // the device counters and the placement-derived stats are two independent counts of the same routed uses
    let uses = s.steps.expert_cache_hits.unwrap_or(0) + s.steps.expert_cache_misses.unwrap_or(0);
    assert_eq!(total(&counts), uses, "every routed use is counted once");
    assert!(
        counts
            .iter()
            .any(|row| row.iter().filter(|&&c| c > 0).count() >= 2),
        "non-vacuous: a layer routed more than one expert"
    );
    assert!(
        !prof.exists(),
        "nothing is written before an unload, a drop or a periodic due point"
    );
}

// covers S08-R013
#[test]
fn the_profile_is_saved_on_unload_and_the_counts_carry_across_a_reload() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 79);
    let prof = dir.path().join("profile.strp");
    let engine = offloaded(&path, counting(&prof));
    let (_, s1) = gen_stats(&engine, &request(vec![5, 17, 3, 90], 6));
    assert!(engine.unload());
    let counts1 = engine.expert_counts();
    assert_eq!(
        total(&counts1),
        s1.steps.expert_cache_hits.unwrap_or(0) + s1.steps.expert_cache_misses.unwrap_or(0)
    );
    let p1 = read_profile(&prof);
    assert_ranked_as_counted(&p1, &counts1);
    no_temp_files(dir.path());
    // reload: the next request adds to the counts of the first (one learned tier across the reload)
    engine.load().expect("reload");
    let (_, s2) = gen_stats(&engine, &request(vec![40, 41, 42], 4));
    let counts2 = engine.expert_counts();
    assert_eq!(
        total(&counts2),
        total(&counts1)
            + s2.steps.expert_cache_hits.unwrap_or(0)
            + s2.steps.expert_cache_misses.unwrap_or(0),
        "the counts carry across the reload"
    );
    // a drop saves the newer counts
    drop(engine);
    let p2 = read_profile(&prof);
    assert_ranked_as_counted(&p2, &counts2);
    assert_ne!(p1, p2, "the drop wrote the counts of the reloaded request");
    no_temp_files(dir.path());
}

// covers S08-R013
#[test]
fn the_periodic_save_is_written_while_loaded_once_the_interval_has_passed() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 81);
    let prof = dir.path().join("periodic.strp");
    let engine = offloaded(
        &path,
        HipTier {
            segment_mib: None,
            profile: None,
            profile_save: Some(prof.clone()),
            profile_save_every: Some(Duration::from_millis(1)),
        },
    );
    std::thread::sleep(Duration::from_millis(20));
    let _ = gen_stats(&engine, &request(vec![5, 17, 3, 90], 6));
    assert!(engine.is_loaded(), "still loaded: no unload happened");
    let p = read_profile(&prof);
    assert_ranked_as_counted(&p, &engine.expert_counts());
    no_temp_files(dir.path());
}

// covers S08-R013
#[test]
fn a_periodic_save_that_is_not_due_waits_for_the_unload() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 83);
    let prof = dir.path().join("late.strp");
    let engine = offloaded(
        &path,
        HipTier {
            segment_mib: None,
            profile: None,
            profile_save: Some(prof.clone()),
            profile_save_every: Some(Duration::from_secs(3600)),
        },
    );
    let _ = gen_stats(&engine, &request(vec![5, 17, 3, 90], 6));
    assert!(!prof.exists(), "not due: nothing written yet");
    assert!(engine.unload());
    assert!(prof.exists(), "the unload save writes it");
}

// covers S08-R013
#[test]
fn a_resize_keeps_the_counts_and_the_text() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 85);
    let prof = dir.path().join("resize.strp");
    let engine = offloaded(&path, counting(&prof));
    let req = request(vec![5, 17, 3, 90], 6);
    let (before, s1) = gen_stats(&engine, &req);
    let sum1 = total(&engine.expert_counts());
    // the resize unloads (folding and saving the counts) and reloads with the new budget
    engine.resize_expert_cache(0).expect("resize");
    assert!(prof.exists(), "the resize's unload saved the profile");
    let (after, s2) = gen_stats(&engine, &req);
    assert_eq!(before, after, "the text does not change across a resize");
    let uses2 = s2.steps.expert_cache_hits.unwrap_or(0) + s2.steps.expert_cache_misses.unwrap_or(0);
    assert_eq!(total(&engine.expert_counts()), sum1 + uses2, "counts carry");
    let _ = s1;
}

// covers S08-R013
#[test]
fn the_tier_keys_without_their_prerequisites_are_refused_at_open() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 87);
    let prof = dir.path().join("refused.strp");
    // a profile without an expert budget: the counters would have no placement to inform
    match HipEngine::open_tiered(
        &path,
        "x",
        64,
        0,
        None,
        None,
        None,
        KvFormat::F32,
        None,
        counting(&prof),
    ) {
        Err(HipLoadError::Unsupported(m)) => {
            assert!(m.contains("device.expert_cache_mib"), "{m}");
        }
        Err(e) => panic!("the wrong refusal: {e}"),
        Ok(_) => panic!("a profile without a budget must be refused"),
    }
    // the periodic save without a path: nowhere to write
    match HipEngine::open_tiered(
        &path,
        "x",
        64,
        0,
        None,
        Some(0),
        None,
        KvFormat::F32,
        None,
        HipTier {
            segment_mib: None,
            profile: None,
            profile_save: None,
            profile_save_every: Some(Duration::from_secs(60)),
        },
    ) {
        Err(HipLoadError::Unsupported(m)) => {
            assert!(m.contains("device.expert_profile_save"), "{m}");
        }
        Err(e) => panic!("the wrong refusal: {e}"),
        Ok(_) => panic!("a periodic save without a path must be refused"),
    }
    assert!(!prof.exists(), "a refusal writes nothing");
}

// covers ADR 0021 stage 2: a profile places the experts one by one and the text does not change; the hit rate is measured
#[test]
fn a_profile_places_the_experts_and_the_text_is_the_same() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 81);
    let reqs = [request(vec![5, 17, 3, 90], 6), request(vec![40, 41], 4)];
    // every expert of the two layers ranked, the first ones hottest; two slots of ~768 KiB fit a 2 MiB budget
    let counts: Vec<u64> = (0..16).map(|i| 100 - i as u64).collect();
    let profile = Profile::from_counts(2, 8, 2, &counts);
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let placed = HipEngine::open_tiered(
        &path,
        "hip-placed",
        64,
        0,
        None,
        Some(2 << 20),
        None,
        KvFormat::F32,
        None,
        HipTier {
            segment_mib: None,
            profile: Some(Arc::new(profile)),
            profile_save: None,
            profile_save_every: None,
        },
    )
    .expect("open with a profile");
    for req in &reqs {
        let (want, want_stats) = gen_stats(&resident, req);
        let (got, got_stats) = gen_stats(&placed, req);
        assert_eq!(got, want, "the placed text equals the resident text");
        assert_eq!(
            want_stats.steps.expert_cache_hits, None,
            "no budget: nothing counted"
        );
        // measured from the device counters, not derived from the placement: the rate is published
        assert!(
            !got_stats.steps.expert_counts_derived,
            "per-expert counts are measured"
        );
        let uses = got_stats.steps.expert_cache_hits.unwrap_or(0)
            + got_stats.steps.expert_cache_misses.unwrap_or(0);
        assert!(uses > 0, "the routed uses are counted");
        assert!(
            got_stats.steps.expert_cache_misses.unwrap_or(0) > 0,
            "some experts are not resident, so some uses miss"
        );
    }
    assert!(
        placed.counting_enabled(),
        "a profile turns the route counters on"
    );
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The tier's cost on the synthetic file: medians of repeated requests, tier off against on (not a claim about a real
/// model). Run by hand: `cargo test -p strata-server --features hip --test hip_expert_tier -- --ignored --nocapture`.
/// The repeats share a prompt, so the prefix is reused after the first run in both engines alike.
#[test]
#[ignore = "timing measurement, run by hand"]
fn measure_the_tier_cost_on_the_synthetic_file() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 91);
    let off = offloaded(&path, HipTier::default());
    let on = offloaded(&path, counting(&dir.path().join("measure.strp")));
    let long = request(vec![5, 17, 3, 90], 40);
    let short = request(vec![5, 17, 3, 90], 1);
    let _ = gen_stats(&off, &long);
    let _ = gen_stats(&on, &long);
    for (name, engine) in [("off", &off), ("on", &on)] {
        let mut per_token = Vec::new();
        for _ in 0..7 {
            let t = std::time::Instant::now();
            let (out, _) = gen_stats(engine, &long);
            per_token.push(t.elapsed().as_secs_f64() * 1e3 / out.len().max(1) as f64);
        }
        let mut per_request = Vec::new();
        for _ in 0..25 {
            let t = std::time::Instant::now();
            let _ = gen_stats(engine, &short);
            per_request.push(t.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "tier {name}: decode {:.3} ms/token (median of 7 runs of 64 tokens); \
             one-token request {:.3} ms (median of 25)",
            median(per_token),
            median(per_request)
        );
    }
}
