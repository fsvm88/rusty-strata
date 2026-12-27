//! The host LRU expert cache preload (`HipQwen4::preload_host_experts`, upstream's `--resident-budget-gib`): the profile's
//! hottest non-resident experts are staged at load. Synthetic `qwen4exp` fixture; skips without a HIP device.
//!
//! What is checked:
//! - the logits of every step are bit-equal with and without the preload (a staged expert is the bytes a miss stages);
//! - the preload stages exactly the profile's hottest non-resident experts that fit the budget, and never a resident one;
//! - with the whole cold set preloaded, the steps take no host-cache miss, while the on-demand run takes some;
//! - a zero budget stages nothing.

#![allow(missing_docs)]

mod common;
use common::{Arch, CTX, PREFILL, Quant, Rng, hip_enabled_for, n_experts, slot_bytes};
#[path = "common/expert.rs"]
mod expert;
use expert::{fixture_set, fixture_set_qwen4_experts};

use strata_engine::expert_plan::Profile;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::expert_place::PreloadReport;
use strata_hip::model4::HipQwen4;
use strata_hip::moe::{HipMoe, MoeFamily};

const TOKENS: [u32; 13] = [5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58];

fn profile(n_layer: usize, n_expert: usize) -> Profile {
    let mut rng = Rng::new(7);
    let counts: Vec<u64> = (0..n_layer * n_expert)
        .map(|_| rng.below(1000) + 1)
        .collect();
    Profile::from_counts(n_layer as u32, n_expert as u32, 0, &counts)
}

struct Run {
    steps: Vec<Vec<f32>>,
    preload: PreloadReport,
    /// Host-cache misses of the prefill and steps (after the preload).
    misses: u64,
    resident: Vec<(u16, u16)>,
}

fn run(set: &GgufSet, n_layer: usize, prof: &Profile, budget: u64, preload: u64) -> Run {
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(budget);
    hip.set_expert_profile(Some(prof.clone()));
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    hip.set_host_expert_cache_from_env();
    assert!(hip.host_expert_cache_enabled(), "the host cache is on");
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, set, CTX, &mask).expect("load");
    let report = m.preload_host_experts(preload).expect("preload");
    let (_, before, _, _) = m.hip().host_expert_cache_stats();
    m.prefill(&TOKENS[..PREFILL]).expect("prefill");
    let steps = TOKENS[PREFILL..]
        .iter()
        .map(|&t| m.forward(t).expect("forward"))
        .collect();
    let (_, after, _, _) = m.hip().host_expert_cache_stats();
    assert_eq!(
        m.expert_table_mismatches().expect("download"),
        0,
        "the device tables follow the host maps"
    );
    Run {
        steps,
        preload: report,
        misses: after - before,
        resident: m.hip().expert_placement_report().resident,
    }
}

fn same(a: &Run, b: &Run, what: &str) {
    for (i, (x, y)) in a.steps.iter().zip(&b.steps).enumerate() {
        let bad = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(bad, 0, "{what}: step {i} has {bad} logits that differ");
    }
}

#[test]
fn the_preload_stages_the_hottest_cold_experts_and_changes_no_logit() {
    if !hip_enabled_for("the_preload_stages_the_hottest_cold_experts_and_changes_no_logit") {
        return;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP: STRATA_HOST_EXPERT_CACHE=0");
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let n_expert = n_experts(&set);
    let prof = profile(n_layer, n_expert);
    // about a quarter of the experts on the device
    let budget = (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_expert as u64 / 4;
    let base = run(&set, n_layer, &prof, budget, 0);
    assert_eq!(
        base.preload,
        PreloadReport::default(),
        "a zero budget stages nothing"
    );
    assert!(base.misses > 0, "the on-demand run misses");
    let cold = n_layer * n_expert - base.resident.len();
    assert!(cold > 0 && !base.resident.is_empty(), "partial residency");

    // everything: no miss afterwards
    let all = run(&set, n_layer, &prof, budget, u64::MAX / 4);
    same(&base, &all, "whole cold set preloaded");
    assert_eq!(all.preload.experts, cold, "every cold expert staged");
    assert_eq!(all.misses, 0, "a fully preloaded cache takes no miss");

    // a partial budget: exactly the profile's hottest cold experts that fit
    let per = |l: u16| -> u64 {
        // the host slot of one expert over its three matrices (padded like a device slot)
        slot_bytes(&set, usize::from(l))
    };
    let half = all.preload.bytes / 2;
    let some = run(&set, n_layer, &prof, budget, half);
    same(&base, &some, "half the cold set preloaded");
    let mut want = 0usize;
    let mut used = 0u64;
    for &(l, e) in &prof.ranked {
        if base.resident.contains(&(l, e)) {
            continue;
        }
        if used + per(l) > half {
            break;
        }
        used += per(l);
        want += 1;
    }
    assert_eq!(
        some.preload.experts, want,
        "the hottest cold experts that fit"
    );
    assert_eq!(some.preload.bytes, used, "their bytes");
    assert!(some.misses <= base.misses, "a preload never adds misses");
}

/// The shrink under memory pressure must be able to give back a preloaded cache (on the real IQ3_S pack the
/// preload had staged the hottest experts as one chunk per matrix; the running layer's experts are the hot ones, so the
/// chunk was never droppable and 7.5 GB of pressure freed 0.5 GB). Preload everything, fake a `MemAvailable` below the
/// reserve, step: the policy's granted bytes must drop by most of the shortfall, the logits stay bit-equal.
#[test]
fn a_preloaded_cache_gives_memory_back_under_pressure_with_the_same_logits() {
    let name = "a_preloaded_cache_gives_memory_back_under_pressure_with_the_same_logits";
    if !hip_enabled_for(name) {
        return;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP: STRATA_HOST_EXPERT_CACHE=0");
        return;
    }
    let (set, n_layer) = fixture_set_qwen4_experts(64);
    let n_expert = n_experts(&set);
    let prof = profile(n_layer, n_expert);
    let budget = (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_expert as u64 / 4;
    let base = run(&set, n_layer, &prof, budget, 0);

    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(budget);
    hip.set_expert_profile(Some(prof.clone()));
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    hip.set_host_expert_cache_from_env();
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, &set, CTX, &mask).expect("load");
    m.preload_host_experts(u64::MAX / 4).expect("preload");
    let (_, _, granted0, _) = m.hip().host_expert_cache_stats();
    assert!(granted0 > 0, "the preload granted bytes");
    // the reserve the cache keeps free, as the policy reads it
    let reserve = std::env::var("STRATA_HOST_EXPERT_CACHE_RESERVE_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(2048)
        << 20;
    let need = granted0 / 4;
    m.hip()
        .set_host_mem_available_bytes(Some(reserve.saturating_sub(need)));
    // every pass, not just the first: once the cache has shrunk below a layer's set, a miss must not evict an expert the
    // layer reads (S19-R171: that pointed its table entry at the dummy's zeros). With the pressure held below the reserve
    // the cache cannot grow back to a layer's set either, so a pass may fail cleanly; it must never give wrong logits.
    let pass = |m: &mut HipQwen4<'_>| -> Result<Vec<Vec<f32>>, strata_hip::HipError> {
        m.reset()?;
        m.prefill(&TOKENS[..PREFILL])?;
        TOKENS[PREFILL..].iter().map(|&t| m.forward(t)).collect()
    };
    let mut passes = Vec::new();
    let mut refused = 0;
    // 64 lookups pass between two memory checks of one cache: sixteen short passes reach it
    for _ in 0..16 {
        match pass(&mut m) {
            Ok(steps) => passes.push(steps),
            Err(strata_hip::HipError::Unsupported(e)) if e.contains("cannot grow") => refused += 1,
            Err(e) => panic!("pass under pressure: {e:?}"),
        }
    }
    let (_, _, granted1, _) = m.hip().host_expert_cache_stats();
    eprintln!("preload {granted0} B, pressure {need} B, after {granted1} B");
    assert!(
        granted0 - granted1 >= need / 2,
        "under {need} B of pressure the cache gave back {} B of {granted0} B",
        granted0 - granted1
    );
    // the pressure ends: the cache grows back to the layer's set and every pass runs again
    m.hip().set_host_mem_available_bytes(Some(u64::MAX / 4));
    for _ in 0..2 {
        passes.push(pass(&mut m).expect("a pass once the pressure has ended"));
    }
    eprintln!("{refused} of 16 passes refused under pressure");
    for (pass, steps) in passes.iter().enumerate() {
        for (i, (x, y)) in steps.iter().zip(&base.steps).enumerate() {
            let bad = x
                .iter()
                .zip(y)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "pass {pass} step {i} has {bad} logits that differ under pressure"
            );
        }
    }
}

/// S19-R142: free pinned slots reserved at load serve the first request's misses without a pinned allocation. With no
/// preload and a reserve of a whole layer's experts per matrix, the steps still miss (the slots start empty), the policy's
/// granted bytes do not move after the reserve, and every logit is the on-demand run's.
// covers S19-R142
#[test]
fn reserved_free_slots_take_the_first_misses_without_growing_and_change_no_logit() {
    let name = "reserved_free_slots_take_the_first_misses_without_growing_and_change_no_logit";
    if !hip_enabled_for(name) {
        return;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP: STRATA_HOST_EXPERT_CACHE=0");
        return;
    }
    // 64 experts a layer: the reserve is eight growth chunks per matrix, not one
    let (set, n_layer) = fixture_set_qwen4_experts(64);
    let n_expert = n_experts(&set);
    let prof = profile(n_layer, n_expert);
    let budget = (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_expert as u64 / 4;
    let base = run(&set, n_layer, &prof, budget, 0);
    assert!(base.misses > 0, "the on-demand run misses");

    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(budget);
    hip.set_expert_profile(Some(prof.clone()));
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    hip.set_host_expert_cache_from_env();
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, &set, CTX, &mask).expect("load");
    let added = m.reserve_host_expert_slots(n_expert).expect("reserve");
    assert!(added > 0, "the reserve allocated slots");
    let (_, before, granted0, _) = m.hip().host_expert_cache_stats();
    // every layer has host experts here (a quarter on the device): `n_expert` free slots in each of its three matrices
    let want = (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_expert as u64;
    assert!(
        granted0 >= want,
        "the reserve holds {granted0} B, {want} B wanted"
    );
    assert_eq!(
        m.reserve_host_expert_slots(n_expert)
            .expect("reserve again"),
        0,
        "a second reserve finds the slots free"
    );
    m.prefill(&TOKENS[..PREFILL]).expect("prefill");
    let steps: Vec<Vec<f32>> = TOKENS[PREFILL..]
        .iter()
        .map(|&t| m.forward(t).expect("forward"))
        .collect();
    let (_, after, granted1, _) = m.hip().host_expert_cache_stats();
    assert_eq!(after - before, base.misses, "the same misses as on demand");
    assert_eq!(granted1, granted0, "no pinned growth after the reserve");
    assert_eq!(
        m.expert_table_mismatches().expect("download"),
        0,
        "the device tables follow the host maps"
    );
    let got = Run {
        steps,
        preload: PreloadReport::default(),
        misses: after - before,
        resident: Vec::new(),
    };
    same(&base, &got, "spare slots reserved");
}

/// One load, prefill and the first steps; then, with `pass`, a swap pass whose counts invert the profile (the cold experts
/// become the hot ones, so many swap); then the remaining steps. Returns the logits of the steps after the pass point, and
/// for the pass: its swap count, the host-cache misses and the bytes staged from the GGUF while it ran.
fn swap_run(
    set: &GgufSet,
    n_layer: usize,
    prof: &Profile,
    budget: u64,
    pass: bool,
    squeeze: bool,
) -> (Vec<Vec<f32>>, usize, u64, u64) {
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(budget);
    hip.set_expert_profile(Some(prof.clone()));
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    hip.set_host_expert_cache_from_env();
    assert!(hip.host_expert_cache_enabled(), "the host cache is on");
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, set, CTX, &mask).expect("load");
    if squeeze {
        // the whole cold set staged, then no room to grow: every staging in the pass must evict
        m.preload_host_experts(u64::MAX / 4).expect("preload");
        let reserve = std::env::var("STRATA_HOST_EXPERT_CACHE_RESERVE_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(2048)
            << 20;
        m.hip().set_host_mem_available_bytes(Some(reserve));
    }
    m.prefill(&TOKENS[..PREFILL]).expect("prefill");
    let split = PREFILL + 4;
    for &t in &TOKENS[PREFILL..split] {
        m.forward(t).expect("forward");
    }
    let (mut swaps, mut misses, mut staged) = (0, 0, 0);
    if pass {
        let n_expert = n_experts(set);
        let mut counts = vec![0u64; n_layer * n_expert];
        for (rank, &(l, e)) in prof.ranked.iter().enumerate() {
            // the profile's coldest expert gets the highest count
            counts[usize::from(l) * n_expert + usize::from(e)] = rank as u64 + 1;
        }
        let _ = m.hip().take_host_copy();
        let (_, before, _, _) = m.hip().host_expert_cache_stats();
        swaps = m
            .expert_swap_pass(&counts, usize::MAX)
            .expect("pass")
            .swaps
            .len();
        let (_, after, _, _) = m.hip().host_expert_cache_stats();
        misses = after - before;
        staged = m.hip().take_host_copy().1;
        assert_eq!(
            m.expert_table_mismatches().expect("download"),
            0,
            "the device tables follow the host maps"
        );
        assert_eq!(
            m.host_staged_mismatches().expect("compare"),
            0,
            "every staged slot holds the GGUF's bytes"
        );
    }
    let steps = TOKENS[split..]
        .iter()
        .map(|&t| m.forward(t).expect("forward"))
        .collect();
    assert_eq!(
        m.host_staged_mismatches().expect("compare"),
        0,
        "every staged slot still holds the GGUF's bytes"
    );
    (steps, swaps, misses, staged)
}

// covers S19-R162
#[test]
fn a_swap_pass_stages_its_demoted_experts_from_the_device_and_changes_no_logit() {
    if !hip_enabled_for(
        "a_swap_pass_stages_its_demoted_experts_from_the_device_and_changes_no_logit",
    ) {
        return;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP: STRATA_HOST_EXPERT_CACHE=0");
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let n_expert = n_experts(&set);
    let prof = profile(n_layer, n_expert);
    let budget = (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_expert as u64 / 4;
    let (plain, _, _, _) = swap_run(&set, n_layer, &prof, budget, false, false);
    let (after, swaps, misses, staged) = swap_run(&set, n_layer, &prof, budget, true, false);
    assert!(swaps > 0, "the inverted counts swap");
    // the demoted experts' bytes were on the device until their slots were reused: the pass copies them back from
    // there, so it neither misses nor reads the file
    assert_eq!(misses, 0, "{swaps} swaps: the pass took host-cache misses");
    assert_eq!(
        staged, 0,
        "{swaps} swaps: the pass staged bytes from the GGUF"
    );
    for (i, (x, y)) in plain.iter().zip(&after).enumerate() {
        let bad = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(
            bad, 0,
            "step {i} after the pass: {bad} logits differ from the run without it"
        );
    }
}

// covers S19-R162 (a full cache that cannot grow: every staging evicts, never the hot expert's slot)
#[test]
fn a_swap_pass_on_a_full_cache_keeps_every_staged_byte_and_logit() {
    if !hip_enabled_for("a_swap_pass_on_a_full_cache_keeps_every_staged_byte_and_logit") {
        return;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP: STRATA_HOST_EXPERT_CACHE=0");
        return;
    }
    let (set, n_layer) = fixture_set_qwen4_experts(64);
    let n_expert = n_experts(&set);
    let prof = profile(n_layer, n_expert);
    let budget = (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_expert as u64 / 4;
    let (plain, _, _, _) = swap_run(&set, n_layer, &prof, budget, false, true);
    let (after, swaps, misses, staged) = swap_run(&set, n_layer, &prof, budget, true, true);
    eprintln!("{swaps} swaps, {misses} misses, {staged} B staged from the file");
    assert!(swaps > 0, "the inverted counts swap");
    for (i, (x, y)) in plain.iter().zip(&after).enumerate() {
        let bad = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(
            bad, 0,
            "step {i} after the pass on a full cache: {bad} logits differ from the run without it"
        );
    }
}

// covers S19-R137
#[test]
fn an_architecture_that_does_not_stage_experts_keeps_them_pinned() {
    if !hip_enabled_for("an_architecture_that_does_not_stage_experts_keeps_them_pinned") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen3, Quant::Mixed);
    let run = |cache: bool| -> Vec<Vec<f32>> {
        let hip = Hip::open().expect("HIP opens");
        // room for a few experts only
        hip.set_expert_vram_budget(64 << 10);
        hip.set_expert_profile(Some(profile(n_layer, 8)));
        hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
        if cache {
            hip.set_host_expert_cache_from_env();
        }
        let mut m = HipMoe::load_split(hip, &set, CTX, n_layer, MoeFamily::Qwen3).expect("load");
        m.prefill(&TOKENS[..PREFILL]).expect("prefill");
        let steps = TOKENS[PREFILL..].iter();
        steps.map(|&t| m.forward(t).expect("forward")).collect()
    };
    assert_eq!(run(true), run(false));
}
