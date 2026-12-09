//! The HIP expert tier (S08-R013): the device counters of the routed experts, read at each request end, on unload and on
//! drop, and the profile saved from them (atomically, periodically). The adaptive pass (ADR 0021 stage 4) runs at a
//! request's start on the per-expert placement, from the cumulative counts. Synthetic qwen3moe files only; skips without
//! a HIP device.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

mod common;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use strata_engine::attention::KvFormat;
use strata_engine::expert_plan::{Profile, plan_swaps};
use strata_server::engine::{Engine, GenRequest, GenStats};
use strata_server::hip::{HipEngine, HipLoadError, HipTier};

use strata_testkit::device;

use common::generation::request_default;
use common::meta::sized_tokenizer_meta;
use device::fixture::{self, Cfg, Family};

fn model_file(dir: &std::path::Path, seed: u64) -> std::path::PathBuf {
    let cfg = Cfg {
        vocab: 96,
        extra_meta: sized_tokenizer_meta(96),
        ..Cfg::base(Family::Qwen3Moe, seed)
    };
    let path = dir.join(format!("synthetic-tier-{seed}.gguf"));
    std::fs::write(&path, fixture::write(&cfg)).unwrap();
    path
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
        adapt_every: None,
        adapt_max_swaps: None,
        fast: false,
        profile: None,
        profile_save: Some(path.to_path_buf()),
        profile_save_every: None,
        cold_start: false,
        vram_governor: false,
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
    let reqs = [
        request_default(vec![5, 17, 3, 90], 6),
        request_default(vec![40, 41], 4),
    ];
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
    let (_, s) = gen_stats(&engine, &request_default(vec![5, 17, 3, 90], 6));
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
    let (_, s1) = gen_stats(&engine, &request_default(vec![5, 17, 3, 90], 6));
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
    let (_, s2) = gen_stats(&engine, &request_default(vec![40, 41, 42], 4));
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
            adapt_every: None,
            adapt_max_swaps: None,
            fast: false,
            profile: None,
            profile_save: Some(prof.clone()),
            profile_save_every: Some(Duration::from_millis(1)),
            cold_start: false,
            vram_governor: false,
        },
    );
    std::thread::sleep(Duration::from_millis(20));
    let _ = gen_stats(&engine, &request_default(vec![5, 17, 3, 90], 6));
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
            adapt_every: None,
            adapt_max_swaps: None,
            fast: false,
            profile: None,
            profile_save: Some(prof.clone()),
            profile_save_every: Some(Duration::from_secs(3600)),
            cold_start: false,
            vram_governor: false,
        },
    );
    let _ = gen_stats(&engine, &request_default(vec![5, 17, 3, 90], 6));
    assert!(!prof.exists(), "not due: nothing written yet");
    assert!(engine.unload());
    assert!(prof.exists(), "the unload save writes it");
}

// covers S08-R016
/// ADR 0021 stage 5 through `POST /v1/vram`: a model placed per expert is resized in place. A reserve above the free memory
/// shrinks (every expert ends up read from its home), a reserve of zero grows back; the text never changes, the loaded
/// model survives (the prefix cache still serves the prompt after each resize, which an unload and reload would drop), the
/// counts carry, and the answer says what moved.
#[test]
fn a_placed_model_is_resized_in_place_and_keeps_its_prefix_cache() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 101);
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let engine =
        adaptive(&path, 7 << 19, 1_000_000, None, None).expect("open with the adaptive tier");
    let req = request_default(vec![5, 17, 3, 90, 41, 41, 8], 6);
    let want = gen_stats(&resident, &req).0;
    let (got, _) = gen_stats(&engine, &req);
    assert_eq!(got, want);
    let before = resident_mask(&engine, 2, 8);
    assert!(
        before.iter().any(|&r| r) && before.iter().any(|&r| !r),
        "premise: a partial placement"
    );
    let counts = total(&engine.expert_counts());
    // shrink: a reserve far above what is free
    let shrunk = engine
        .resize_expert_cache(1 << 30)
        .expect("shrink in place");
    assert_eq!(shrunk["in_place"], true);
    assert!(shrunk["segments_freed"].as_u64().unwrap() > 0, "{shrunk}");
    assert!(shrunk["freed_mib"].as_u64().is_some());
    assert!(
        resident_mask(&engine, 2, 8).iter().all(|&r| !r),
        "everything demoted: the reserve exceeds the card"
    );
    assert!(engine.is_loaded(), "the model stays loaded");
    let (again, s2) = gen_stats(&engine, &req);
    assert_eq!(again, want, "the text does not change after the shrink");
    assert!(
        s2.cached_tokens > 0,
        "the prefix cache survived: {}",
        s2.cached_tokens
    );
    // grow back: nothing to keep free
    let grown = engine.resize_expert_cache(0).expect("grow in place");
    assert_eq!(grown["in_place"], true);
    assert!(grown["segments_added"].as_u64().unwrap() > 0, "{grown}");
    assert!(
        resident_mask(&engine, 2, 8).iter().any(|&r| r),
        "the grow placed experts again"
    );
    let (last, s3) = gen_stats(&engine, &req);
    assert_eq!(last, want, "the text does not change after the grow");
    assert!(s3.cached_tokens > 0, "the prefix cache survived the grow");
    assert!(total(&engine.expert_counts()) >= counts, "the counts carry");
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
    let req = request_default(vec![5, 17, 3, 90], 6);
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
            adapt_every: None,
            adapt_max_swaps: None,
            fast: false,
            profile: None,
            profile_save: None,
            profile_save_every: Some(Duration::from_secs(60)),
            cold_start: false,
            vram_governor: false,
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
    let reqs = [
        request_default(vec![5, 17, 3, 90], 6),
        request_default(vec![40, 41], 4),
    ];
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
            adapt_every: None,
            adapt_max_swaps: None,
            fast: false,
            profile: Some(Arc::new(profile)),
            profile_save: None,
            profile_save_every: None,
            cold_start: false,
            vram_governor: false,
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

/// The adaptive tier on the synthetic file (ADR 0021 stage 4): an expert budget of `budget` bytes (two slots of this
/// fixture), a pass every `every` device tokens, at most `max` swaps per layer (`None` is the engine's default).
fn adaptive(
    path: &std::path::Path,
    budget: u64,
    every: u64,
    max: Option<usize>,
    save: Option<std::path::PathBuf>,
) -> Result<HipEngine, HipLoadError> {
    HipEngine::open_tiered(
        path,
        "hip-adapt",
        64,
        0,
        None,
        Some(budget),
        None,
        KvFormat::F32,
        None,
        HipTier {
            segment_mib: None,
            profile: None,
            profile_save: save,
            profile_save_every: None,
            cold_start: false,
            vram_governor: false,
            adapt_every: Some(every),
            adapt_max_swaps: max,
            fast: false,
        },
    )
}

/// One request with the probes the tests need: the handle's open state and the swap count, read in every token callback
/// (both are lock-free, so the callback may ask them while the request runs).
fn probed(engine: &HipEngine, req: &GenRequest) -> (Vec<u32>, GenStats, Vec<(bool, u64)>) {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let mut seen = Vec::new();
    let stats = engine
        .generate(req, &cancel, &mut |t| {
            out.push(t);
            seen.push((engine.requests_open(), engine.expert_swaps_total()));
        })
        .expect("generate");
    (out, stats, seen)
}

/// The residency of every (layer, expert), layer-major, as the published placement says it is now.
fn resident_mask(engine: &HipEngine, n_layer: usize, n_expert: usize) -> Vec<bool> {
    let report = engine.expert_placement_report().expect("a loaded model");
    let mut mask = vec![false; n_layer * n_expert];
    for &(l, e) in &report.resident {
        mask[l as usize * n_expert + e as usize] = true;
    }
    mask
}

/// `mask` after `swaps` (each `(layer, hot, cold)`: hot comes in, cold goes out).
fn after(mask: &[bool], swaps: &[(usize, usize, usize)], n_expert: usize) -> Vec<bool> {
    let mut m = mask.to_vec();
    for &(l, hot, cold) in swaps {
        m[l * n_expert + cold] = false;
        m[l * n_expert + hot] = true;
    }
    m
}

/// The experts of one layer's counts, hottest first (ties to the lower id, as the swap rule breaks them).
fn hottest(row: &[u64]) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..row.len()).collect();
    ids.sort_by(|&a, &b| row[b].cmp(&row[a]).then(a.cmp(&b)));
    ids
}

// covers S08-R013
/// ADR 0021 stage 4, the cold start: no profile and no save path. The first request crosses the interval, so the pass
/// waits for the second request's start. That pass makes exactly the swaps the pure rule gives on the cumulative counts,
/// and afterwards the layer's residents are its two hottest experts. Every text equals the resident engine's, and the
/// metrics are the measured per-expert counts.
#[test]
fn the_pass_waits_for_the_next_request_and_swaps_toward_the_counts_without_a_profile() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 101);
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let engine = adaptive(&path, 7 << 19, 8, None, None).expect("open with the adaptive tier");
    let (r1, r2) = (
        request_default(vec![5, 17, 3, 90], 6),
        request_default(vec![40, 41, 42], 6),
    );
    // the cold start: the planner's prefix of the expert-by-expert ranking (four slots), so experts 0 and 1 of each layer
    let n_expert = 8;
    let start = resident_mask(&engine, 2, n_expert);
    assert_eq!(
        start,
        [
            vec![true, true, false, false, false, false, false, false],
            vec![true, true, false, false, false, false, false, false]
        ]
        .concat(),
        "the cold start places the first two experts of every layer"
    );
    // request 1 steps past the interval: the pass must not run inside it
    let (got1, s1, seen1) = probed(&engine, &r1);
    assert_eq!(
        got1,
        gen_stats(&resident, &r1).0,
        "request 1 text equals the resident engine's"
    );
    assert!(
        seen1.iter().all(|&(open, swaps)| open && swaps == 0),
        "a request holds the handle, and no swap ran in it"
    );
    assert_eq!(
        engine.expert_swaps_total(),
        0,
        "the pass waits for the next request"
    );
    // the counts the pass will rank, and the swaps the pure rule makes on them
    let counts = engine.expert_counts();
    let expected = plan_swaps(
        &counts.iter().flatten().copied().collect::<Vec<u64>>(),
        &start,
        n_expert,
        8,
    );
    assert!(
        !expected.is_empty(),
        "premise: the routed experts make at least one swap"
    );
    // request 2 starts with the pass
    let (got2, s2, seen2) = probed(&engine, &r2);
    assert_eq!(
        got2,
        gen_stats(&resident, &r2).0,
        "request 2 text equals the resident engine's, after the swaps"
    );
    assert!(
        seen2
            .iter()
            .all(|&(open, swaps)| open && swaps == expected.len() as u64),
        "the pass ran before request 2's first token: {seen2:?}"
    );
    let now = resident_mask(&engine, 2, n_expert);
    assert_eq!(
        now,
        after(&start, &expected, n_expert),
        "the placement is the pure rule's result"
    );
    // layer 0 ends with its two hottest experts resident (the bound is not reached: at most two swaps fit a layer of two)
    let row0 = &counts[0];
    let mut want0 = hottest(row0)[..2].to_vec();
    want0.sort_unstable();
    let got0: Vec<usize> = (0..n_expert).filter(|&e| now[e]).collect();
    assert_eq!(got0, want0, "layer 0 keeps its two hottest experts");
    // the metrics: measured per expert, so the rate is published
    assert!(
        !s2.steps.expert_counts_derived,
        "the per-expert counts are measured"
    );
    let uses = s1.steps.expert_cache_hits.unwrap_or(0)
        + s1.steps.expert_cache_misses.unwrap_or(0)
        + s2.steps.expert_cache_hits.unwrap_or(0)
        + s2.steps.expert_cache_misses.unwrap_or(0);
    // one pass ran, and the totals decay by 7/8 at each due pass (ADR 0021 count decay): fewer than every use, more than half
    let total = engine.expert_routes_total();
    assert!(
        total < uses && total * 2 > uses,
        "the totals hold the routed uses, decayed once: {total} of {uses}"
    );
    assert!(
        !resident.counting_enabled(),
        "the resident engine counts nothing"
    );
    assert!(
        engine.counting_enabled(),
        "the adaptive tier counts without a save path"
    );
}

// covers S08-R013
/// `device.expert_adapt_max_swaps` bounds each layer's swaps in a pass. With a bound of one, the pass makes the pure
/// rule's first swap of each layer, and the rest of the placement is left as it was.
#[test]
fn the_pass_makes_at_most_max_swaps_per_layer() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 101);
    let engine = adaptive(&path, 7 << 19, 8, Some(1), None).expect("open with a bound of one");
    let n_expert = 8;
    // this prompt routes two experts of layer 0 above its two residents (the premise below checks it)
    let (r1, r2) = (
        request_default(vec![60, 61, 62, 63, 64, 65], 6),
        request_default(vec![40, 41, 42], 6),
    );
    let _ = probed(&engine, &r1);
    let counts = engine.expert_counts();
    let flat: Vec<u64> = counts.iter().flatten().copied().collect();
    let start = resident_mask(&engine, 2, n_expert);
    let unbounded = plan_swaps(&flat, &start, n_expert, usize::MAX);
    let bounded = plan_swaps(&flat, &start, n_expert, 1);
    assert!(
        unbounded.iter().filter(|s| s.0 == 0).count() > 1,
        "premise: the unbounded rule makes more than one swap in layer 0"
    );
    let _ = probed(&engine, &r2);
    assert_eq!(
        engine.expert_swaps_total(),
        bounded.len() as u64,
        "the bound's swaps, no more"
    );
    assert_eq!(
        resident_mask(&engine, 2, n_expert),
        after(&start, &bounded, n_expert),
        "one swap per layer; the other residents stay"
    );
}

// covers S08-R013
/// The request holds the handle open for its whole run and releases it when it returns, so an expert swap pass cannot run
/// inside a request (ADR 0021 D7). Asked in the token callback, the guard reads open; after the return it reads closed.
#[test]
fn the_request_holds_the_handle_for_its_whole_run() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 105);
    let engine = adaptive(&path, 2 << 20, 8, None, None).expect("open");
    assert!(!engine.requests_open(), "no request before the first");
    let (_, _, seen) = probed(&engine, &request_default(vec![5, 17, 3, 90], 6));
    assert!(!seen.is_empty(), "the callback ran");
    assert!(
        seen.iter().all(|&(open, _)| open),
        "open for every token of the request"
    );
    assert!(!engine.requests_open(), "closed when the request returns");
}

// covers S08-R013
/// The profile is saved on unload with the adaptive tier on, and the pass does not depend on it: the same two requests
/// swap as without a save path, and the saved ranking is the counts.
#[test]
fn the_profile_is_saved_with_the_adaptive_tier_on() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 101);
    let prof = dir.path().join("adaptive.strp");
    let engine = adaptive(&path, 2 << 20, 8, None, Some(prof.clone())).expect("open");
    let (r1, r2) = (
        request_default(vec![5, 17, 3, 90], 6),
        request_default(vec![40, 41, 42], 6),
    );
    let _ = probed(&engine, &r1);
    assert!(!prof.exists(), "nothing is saved during a request");
    let _ = probed(&engine, &r2);
    assert!(engine.expert_swaps_total() > 0, "premise: the pass swapped");
    assert!(engine.unload());
    let p = read_profile(&prof);
    assert_ranked_as_counted(&p, &engine.expert_counts());
    no_temp_files(dir.path());
}

// covers S08-R013
/// A pass that fails part way (the second expert copy of the first swap, after one matrix has been copied) must not
/// serve from the half-changed placement: the model is unloaded and the request is served by a fresh load, with the
/// resident engine's text. No later pass runs on this engine, even when one falls due again.
#[test]
fn a_failed_pass_reloads_the_model_and_no_later_pass_runs() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 109);
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let prof = dir.path().join("learned.bin");
    let engine = adaptive(&path, 2 << 20, 8, None, Some(prof.clone())).expect("open");
    let (r1, r2, r3) = (
        request_default(vec![5, 17, 3, 90], 6),
        request_default(vec![40, 41, 42], 6),
        request_default(vec![60, 61, 62], 6),
    );
    let start = resident_mask(&engine, 2, 8);
    let _ = probed(&engine, &r1);
    let expected = plan_swaps(
        &engine
            .expert_counts()
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<u64>>(),
        &start,
        8,
        8,
    );
    assert!(
        expected.len() >= 2,
        "premise: the pass copies at least two experts (six copies)"
    );
    engine.fail_swap_copy_after(2);
    let (got2, _, _) = probed(&engine, &r2);
    assert_eq!(
        got2,
        gen_stats(&resident, &r2).0,
        "the failed pass does not change the text"
    );
    assert_eq!(
        engine.expert_swaps_total(),
        0,
        "a failed pass counts no swap"
    );
    // the fresh load places by the learned counts blended over the cold start (a reload is a fresh plan, never the
    // half-changed one); the unload saved those counts, so an engine opened on them places the same way
    let reloaded = resident_mask(&engine, 2, 8);
    assert_eq!(
        reloaded.iter().filter(|&&r| r).count(),
        start.iter().filter(|&&r| r).count(),
        "the fresh load fills the same budget"
    );
    let restarted = adaptive(&path, 2 << 20, 8, None, Some(prof.clone())).expect("restart");
    assert_eq!(
        resident_mask(&restarted, 2, 8),
        reloaded,
        "a restart on the saved counts places as the reload did"
    );
    drop(restarted);
    // the failed pass unloaded the model, and the request loaded it again; a later due point must not pass
    assert!(engine.is_loaded(), "the request reloaded the model");
    let (got3, _, _) = probed(&engine, &r3);
    assert_eq!(
        got3,
        gen_stats(&resident, &r3).0,
        "a later request is served correctly"
    );
    assert_eq!(
        engine.expert_swaps_total(),
        0,
        "no pass runs after a failure"
    );
    assert_eq!(
        resident_mask(&engine, 2, 8),
        reloaded,
        "no pass moved the placement after the failure"
    );
}

// covers S08-R013
/// The adaptive keys' refusals and the bound's silence: the adaptive pass needs the expert budget (named), a bound without
/// the pass is ignored (no counting, no swap), and a segment size is accepted with the pass.
#[test]
fn the_adaptive_keys_refusals_and_the_ignored_bound() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 111);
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
        HipTier {
            segment_mib: None,
            profile: None,
            profile_save: None,
            profile_save_every: None,
            cold_start: false,
            vram_governor: false,
            adapt_every: Some(8),
            adapt_max_swaps: None,
            fast: false,
        },
    ) {
        Err(HipLoadError::Unsupported(m)) => {
            assert!(
                m.contains("device.expert_adapt_every needs device.expert_cache_mib"),
                "{m}"
            );
        }
        Err(e) => panic!("the wrong refusal: {e}"),
        Ok(_) => panic!("the adaptive pass without a budget must be refused"),
    }
    // a bound without the pass: nothing counts and nothing swaps
    let off = HipEngine::open_tiered(
        &path,
        "off",
        64,
        0,
        None,
        Some(2 << 20),
        None,
        KvFormat::F32,
        None,
        HipTier {
            segment_mib: None,
            profile: None,
            profile_save: None,
            profile_save_every: None,
            cold_start: false,
            vram_governor: false,
            adapt_every: None,
            adapt_max_swaps: Some(3),
            fast: false,
        },
    )
    .expect("open with a bound and no pass");
    assert!(!off.counting_enabled(), "a bound alone counts nothing");
    let _ = gen_stats(&off, &request_default(vec![5, 17, 3, 90], 6));
    assert_eq!(off.expert_swaps_total(), 0, "a bound alone swaps nothing");
    // the segment size is the per-expert placement's: accepted with the pass, as with a profile
    let seg = HipEngine::open_tiered(
        &path,
        "seg",
        64,
        0,
        None,
        Some(2 << 20),
        None,
        KvFormat::F32,
        None,
        HipTier {
            segment_mib: Some(64),
            profile: None,
            profile_save: None,
            profile_save_every: None,
            cold_start: false,
            vram_governor: false,
            adapt_every: Some(8),
            adapt_max_swaps: None,
            fast: false,
        },
    );
    assert!(
        seg.is_ok(),
        "a segment size with the adaptive pass is accepted"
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
    let long = request_default(vec![5, 17, 3, 90], 40);
    let short = request_default(vec![5, 17, 3, 90], 1);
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

// covers S19-R153, S19-R155
/// ADR 0056 G2 (S19-R153, S19-R155): a governed load warms the device up and seals it, so requests of several prompt
/// lengths (GEMM rows, distinct prompt-tail sizes, decode) allocate no device memory the governor did not plan, and the
/// warm-up leaves no trace in the text: it equals the ungoverned resident engine's.
#[test]
fn a_governed_load_is_warmed_up_and_its_requests_allocate_nothing_late() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 83);
    let counts: Vec<u64> = (0..16).map(|i| 100 - i as u64).collect();
    let profile = Profile::from_counts(2, 8, 2, &counts);
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let governed = HipEngine::open_tiered(
        &path,
        "hip-governed",
        64,
        0,
        None,
        // the ceiling: two slots of this fixture
        Some(2 << 20),
        None,
        KvFormat::F32,
        None,
        HipTier {
            segment_mib: None,
            adapt_every: None,
            adapt_max_swaps: None,
            fast: false,
            profile: Some(Arc::new(profile)),
            profile_save: None,
            profile_save_every: None,
            cold_start: false,
            vram_governor: true,
        },
    )
    .expect("open governed");
    assert_eq!(
        governed.late_alloc_bytes(),
        Some(0),
        "nothing is late right after the load"
    );
    let prompt = |n: usize, seed: u32| -> Vec<u32> {
        (0..n as u32).map(|i| (i * 7 + seed) % 90 + 3).collect()
    };
    let reqs = [
        request_default(prompt(4, 1), 6),
        request_default(prompt(45, 2), 5),
        request_default(prompt(33, 3), 4),
        request_default(prompt(51, 4), 3),
        request_default(prompt(2, 5), 8),
    ];
    for req in &reqs {
        let (want, _) = gen_stats(&resident, req);
        let (got, _) = gen_stats(&governed, req);
        assert_eq!(got, want, "the governed text equals the resident text");
    }
    assert_eq!(
        governed.late_alloc_bytes(),
        Some(0),
        "no request allocated device memory after the warm-up"
    );
}

/// A governed engine on the synthetic file: a two-slot ceiling, the profile ranking the low experts hottest.
fn governed(path: &std::path::Path, lazy: bool) -> HipEngine {
    let counts: Vec<u64> = (0..16).map(|i| 100 - i as u64).collect();
    let tier = HipTier {
        segment_mib: None,
        adapt_every: None,
        adapt_max_swaps: None,
        fast: false,
        profile: Some(Arc::new(Profile::from_counts(2, 8, 2, &counts))),
        profile_save: None,
        profile_save_every: None,
        cold_start: false,
        vram_governor: true,
    };
    let open = if lazy {
        HipEngine::open_tiered_lazy
    } else {
        HipEngine::open_tiered
    };
    open(
        path,
        "hip-governed",
        64,
        0,
        None,
        Some(2 << 20),
        None,
        KvFormat::F32,
        None,
        tier,
    )
    .expect("open governed")
}

/// Resident experts of the synthetic file's two layers of eight (the placement report is the load's; the mask follows a
/// resize).
fn resident_experts(engine: &HipEngine) -> usize {
    resident_mask(engine, 2, 8).iter().filter(|&&r| r).count()
}

// covers S19-R156
/// `POST /v1/vram` on a governed, loaded engine sets the reserve and settles: a reserve above the card demotes every
/// expert, and a reserve of zero grows back only to the ceiling (two slots), not to every expert the card could hold.
#[test]
fn a_governed_vram_post_settles_within_the_ceiling() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 85);
    let engine = governed(&path, false);
    let at_load = resident_experts(&engine);
    // two slots of ~768 KiB fit the 2 MiB ceiling
    assert!(at_load > 0 && at_load <= 2, "premise: {at_load}");
    let shrunk = engine.resize_expert_cache(1 << 30).expect("shrink");
    assert_eq!(resident_experts(&engine), 0, "{shrunk}");
    let grown = engine.resize_expert_cache(0).expect("grow");
    let after = resident_experts(&engine);
    assert!(after > 0, "the grow placed experts again: {grown}");
    assert!(
        after <= 2,
        "the grow stays within the ceiling: {after} experts, {grown}"
    );
    assert!(
        grown["expert_cache_mib"].as_u64().is_some_and(|m| m <= 2),
        "{grown}"
    );
}

// covers S19-R156
/// On an unloaded governed engine the POST's reserve is the one the next load sizes the expert cache to.
#[test]
fn a_governed_vram_post_while_unloaded_sizes_the_next_load() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 87);
    let engine = governed(&path, true);
    assert!(!engine.is_loaded(), "premise: lazy");
    let answer = engine.resize_expert_cache(1 << 30).expect("post");
    assert_eq!(answer["status"], "not loaded", "{answer}");
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let req = request_default(vec![5, 17, 3, 90], 4);
    let (want, _) = gen_stats(&resident, &req);
    let (got, _) = gen_stats(&engine, &req);
    assert_eq!(got, want, "the text is the resident engine's");
    assert_eq!(
        resident_experts(&engine),
        0,
        "a reserve above the card leaves no expert on the device"
    );
}

// covers S19-R158
/// The governor's tick (ADR 0056 G3) on a governed engine: a reserve above the card demotes every expert at the first
/// tick; with the reserve back at zero and no dwell, ticks grow the cache again, never past the ceiling; the text stays
/// the resident engine's throughout.
#[test]
fn governor_ticks_shrink_below_the_reserve_and_grow_back_within_the_ceiling() {
    use strata_server::vram_governor::Policy;
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 89);
    let engine = governed(&path, false);
    assert!(engine.governs_vram());
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let req = request_default(vec![5, 17, 3, 90, 41], 5);
    let (want, _) = gen_stats(&resident, &req);
    let eager = Policy {
        hysteresis: 0,
        dwell_secs: 0.0,
        step: u64::MAX,
        min_grow: 0,
        freeze_secs: 0.0,
        alpha: 0.1,
        k_sigma: 0.0,
    };
    assert!(resident_experts(&engine) > 0, "premise");
    engine.set_governor(eager, 1 << 50);
    engine.governor_tick();
    assert_eq!(
        resident_experts(&engine),
        0,
        "a reserve above the card shrinks to nothing"
    );
    assert_eq!(engine.governor_resizes(), 1);
    assert_eq!(gen_stats(&engine, &req).0, want);
    engine.set_governor(eager, 0);
    for _ in 0..3 {
        engine.governor_tick();
    }
    let n = resident_experts(&engine);
    assert!(
        n > 0 && n <= 2,
        "grown back within the two-slot ceiling: {n}"
    );
    assert_eq!(gen_stats(&engine, &req).0, want);
}

// covers S19-R159
/// The in-request guard (ADR 0056 G4): with the reserve raised above the card while the engine is idle, the next request
/// demotes the experts at its first pass, mid-request, and finishes with the resident engine's text; a request without
/// a shortfall shrinks nothing.
#[test]
fn the_in_request_guard_shrinks_at_a_pass_boundary_and_the_text_holds() {
    use strata_server::vram_governor::Policy;
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), 91);
    let engine = governed(&path, false);
    let resident = HipEngine::open(&path, "hip", 64).expect("resident");
    let req = request_default(vec![5, 17, 3, 90, 41, 8, 8, 30], 8);
    let (want, _) = gen_stats(&resident, &req);
    engine.set_guard_every(std::time::Duration::ZERO);
    assert_eq!(gen_stats(&engine, &req).0, want);
    assert_eq!(engine.emergency_shrinks(), 0, "no shortfall, no shrink");
    assert!(resident_experts(&engine) > 0, "premise");
    engine.set_governor(Policy::default(), 1 << 50);
    let (got, _) = gen_stats(&engine, &req);
    assert_eq!(got, want, "the text holds across the mid-request shrink");
    assert!(engine.emergency_shrinks() >= 1);
    assert_eq!(resident_experts(&engine), 0, "every expert demoted");
    // the next request runs on the shrunk placement without failing
    assert_eq!(gen_stats(&engine, &req).0, want);
}
