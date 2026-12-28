//! ADR 0060 D3/D6 recovery regressions for the `qwen4exp` CPU expert pool and prompt-chunk expert staging:
//! join-status visibility on the `want_logits = false` path, reset after a failed join, reading/reporting the previous
//! join status at both CPU spawn sites (including a non-final-layer failure), and preserving buffers after a failed
//! stager quiesce. Synthetic fixture; skips without a HIP device.

#![allow(missing_docs)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;
use common::{Arch, CTX, Quant, Rng, n_experts};
#[path = "common/expert.rs"]
mod expert;
use expert::fixture_set;

use strata_engine::expert_plan::Profile;
use strata_gguf::GgufSet;
use strata_hip::model4::HipQwen4;
use strata_hip::{
    Hip, live_device_buffers, live_device_bytes, record_device_events, take_device_events,
};

fn profile(n_layer: usize, n_expert: usize) -> Profile {
    let mut rng = Rng::new(7);
    let counts: Vec<u64> = (0..n_layer * n_expert)
        .map(|_| rng.below(1000) + 1)
        .collect();
    Profile::from_counts(n_layer as u32, n_expert as u32, 0, &counts)
}

fn enabled(test: &str) -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_HIP=0");
        return false;
    }
    if !Hip::is_available() {
        eprintln!("SKIP {test}: no HIP device");
        return false;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_HOST_EXPERT_CACHE=0");
        return false;
    }
    true
}

/// Every routed expert of the synthetic model lives in the host cache (`budget = 0`), so every layer takes the CPU pool
/// path and spawns a job regardless of which experts the token routes to.
fn load_all_host<'a>(set: &'a GgufSet, n_layer: usize, cpu_early: bool) -> HipQwen4<'a> {
    let hip = Hip::open().expect("HIP opens");
    hip.set_fast_matvec(true);
    hip.set_expert_vram_budget(0);
    hip.set_expert_profile(Some(profile(n_layer, n_experts(set))));
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    hip.set_host_expert_cache_from_env();
    assert!(hip.host_expert_cache_enabled(), "the host cache is on");
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, set, CTX, &mask).expect("load");
    m.set_cpu_experts(64);
    m.set_cpu_spin(true);
    m.set_route_pub(true);
    m.debug_set_cpu_early(cpu_early);
    m
}

/// The `want_logits = false` prefill path must wait for the queued join before reading its error word: a join timeout
/// that only publishes after the layers are queued cannot be missed as an old zero word.
#[test]
fn want_logits_false_syncs_before_reading_the_cpu_error() {
    if !enabled("want_logits_false_syncs_before_reading_the_cpu_error") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let mut m = load_all_host(&set, n_layer, true);
    // The last layer's join waits for a generation the CPU job never writes: the device deadline elapses after the
    // layer loop returned.
    m.debug_skew_join_want_at_layer(Some(n_layer - 1));
    record_device_events(true);
    let r = m.prefill(&[5]);
    let events = take_device_events();
    record_device_events(false);
    let err = r.expect_err("a timed-out CPU join must fail the prefill");
    let msg = format!("{err}");
    assert!(msg.contains("CPU expert pool failed"), "{msg}");
    assert!(msg.contains("device gave up waiting"), "{msg}");
    assert_eq!(
        events.last(),
        Some(&"sync"),
        "the step must synchronise the stream after the layer loop and before reading the error word: {events:?}"
    );
    assert_eq!(m.debug_cpu_join_words().map(|(_, err)| err), Some(1));
}

/// A failed CPU job leaves both the join error and the sequence state dirty; reset must quiesce the old job and clear
/// the join cell, the fused-route counter and the generation so a later step can succeed.
#[test]
fn reset_recovers_after_a_cpu_failure() {
    if !enabled("reset_recovers_after_a_cpu_failure") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let mut m = load_all_host(&set, n_layer, false);
    m.debug_fail_cpu_job_at_layer(Some(n_layer - 1));
    let err = m
        .forward(5)
        .expect_err("a failed CPU job must fail the step");
    let msg = format!("{err}");
    assert!(msg.contains("CPU expert pool failed"), "{msg}");
    assert!(msg.contains("CPU job failed"), "{msg}");
    assert_eq!(m.debug_cpu_join_words().map(|(_, err)| err), Some(2));
    assert!(m.cpu_pool_jobs() > 0);
    assert!(m.debug_set_route_done(9));
    assert_eq!(m.debug_route_done(), Some(9));

    m.reset().expect("reset after the failed step");
    assert_eq!(m.debug_cpu_join_words(), Some((0, 0)));
    assert_eq!(m.debug_route_done(), Some(0));
    assert_eq!(m.cpu_pool_jobs(), 0, "reset clears the CPU generation");

    let out = m.forward(5).expect("a step after reset succeeds");
    assert_eq!(out.len(), m.vocab());
    assert!(m.cpu_pool_jobs() > 0);
    assert_eq!(m.debug_cpu_join_words().map(|(_, err)| err), Some(0));
}

/// Both `cpu_pool::spawn` sites (the early spawn before the device expert launches and the late spawn after them) read
/// the previous join status before clearing or spawning: a nonzero status fails immediately, spawns nothing and leaves
/// the word intact for reset.
#[test]
fn both_cpu_spawn_sites_report_the_previous_join_error() {
    if !enabled("both_cpu_spawn_sites_report_the_previous_join_error") {
        return;
    }
    for (cpu_early, status, reason) in [
        (true, 1u32, "the device gave up waiting for the CPU"),
        (true, 2, "the CPU job failed"),
        (true, 3, "unknown CPU join status 3"),
        (false, 1, "the device gave up waiting for the CPU"),
        (false, 2, "the CPU job failed"),
    ] {
        let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
        let mut m = load_all_host(&set, n_layer, cpu_early);
        assert!(
            m.debug_set_cpu_join_error(status),
            "the model has a CPU join cell"
        );
        let before = m.cpu_pool_jobs();
        let err = m.forward(5).expect_err(
            "a previous join status must fail the step before a new CPU job is spawned",
        );
        let msg = format!("{err}");
        assert!(msg.contains("CPU expert pool failed"), "{msg}");
        assert!(msg.contains(reason), "status {status}: {msg}");
        assert_eq!(
            m.cpu_pool_jobs(),
            before,
            "cpu_early={cpu_early} status {status}: no job may be spawned"
        );
        assert_eq!(
            m.debug_cpu_join_words().map(|(_, err)| err),
            Some(status),
            "cpu_early={cpu_early} status {status}: the error word must not be cleared"
        );
    }
}

/// A failure on a non-final layer must be reported before the next layer spawns: the next spawn reads layer 0's
/// nonzero join status and aborts without clearing it, so a later layer cannot erase the request's error.
#[test]
fn non_final_layer_cpu_failure_is_not_erased_by_the_next_spawn() {
    if !enabled("non_final_layer_cpu_failure_is_not_erased_by_the_next_spawn") {
        return;
    }
    for cpu_early in [true, false] {
        let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
        assert!(n_layer >= 2, "the fixture has more than one layer");
        let mut m = load_all_host(&set, n_layer, cpu_early);
        m.debug_fail_cpu_job_at_layer(Some(0));
        let before = m.cpu_pool_jobs();
        let err = m
            .forward(5)
            .expect_err("layer 0's CPU failure must fail the whole request");
        let msg = format!("{err}");
        assert!(msg.contains("CPU expert pool failed"), "{msg}");
        assert!(msg.contains("CPU job failed"), "{msg}");
        assert_eq!(
            m.debug_cpu_join_words().map(|(_, err)| err),
            Some(2),
            "cpu_early={cpu_early}: layer 1 must not clear layer 0's error"
        );
        assert_eq!(
            m.cpu_pool_jobs(),
            before + 1,
            "cpu_early={cpu_early}: only layer 0 may spawn; layer 1 aborts before its spawn"
        );
    }
}

/// Loads the all-host model, runs one token to populate the host caches, and stages layer 0 into the stager; returns
/// the model and the number of distinct pinned source chunks the staged copies reference.
fn staged_source_model<'a>(set: &'a GgufSet, n_layer: usize) -> (HipQwen4<'a>, usize) {
    let mut m = load_all_host(set, n_layer, true);
    let out = m.forward(5).expect("forward populates the host caches");
    assert_eq!(out.len(), m.vocab());
    let counts = m.debug_stage_layer(0).expect("stage layer 0");
    assert!(counts.layers == 1 && counts.copies > 0, "{counts:?}");
    let sources = m.debug_stager_source_chunks();
    assert!(sources > 0, "layer 0 references pinned source chunks");
    (m, sources)
}

/// A failed quiesce must preserve not only the eight stager destination buffers but every pinned SOURCE chunk its
/// pending copies read, keep those chunks allocated when the model drops, and poison the cache/stager so the source
/// slots cannot be released, reused or overwritten while the copies are uncertain.
#[test]
fn failed_quiesce_preserves_pending_source_chunks_and_poisons_the_cache() {
    if !enabled("failed_quiesce_preserves_pending_source_chunks_and_poisons_the_cache") {
        return;
    }
    let base = live_device_buffers();
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let (mut m, sources) = staged_source_model(&set, n_layer);
    let id = m
        .debug_host_first_staged(0, 0)
        .expect("layer 0 has a staged source expert");
    let before = m
        .debug_host_staged_bytes(0, 0, id)
        .expect("the source slot holds bytes");
    let other = (id + 1) % n_experts(&set);

    assert!(m.debug_fail_stager_sync());
    let err = m
        .debug_quiesce_stager()
        .expect_err("the injected side-stream sync failure must be returned");
    assert!(format!("{err}").contains("injected"), "{err}");
    assert!(m.debug_stager_poisoned());

    let err = m
        .debug_stage_layer(1)
        .expect_err("a poisoned stager must refuse fresh copies");
    assert!(format!("{err}").contains("poisoned"), "{err}");
    let err = m
        .reset()
        .expect_err("a poisoned stager must refuse reset without a reload");
    assert!(format!("{err}").contains("poisoned"), "{err}");

    let err = m
        .debug_ensure_host(0, &[other])
        .expect_err("a poisoned host cache must refuse ensure/eviction");
    assert!(format!("{err}").contains("poisoned"), "{err}");
    let err = m
        .debug_release_host_expert(0, 0, id)
        .expect_err("a poisoned host cache must refuse releasing a source slot");
    assert!(format!("{err}").contains("poisoned"), "{err}");
    let after = m
        .debug_host_staged_bytes(0, 0, id)
        .expect("the poisoned source slot still holds bytes");
    assert_eq!(before, after, "the source slot must not be overwritten");

    drop(m);
    assert_eq!(
        live_device_buffers() - base,
        8 + sources as i64,
        "a failed quiesce must leak the 8 stager buffers and {sources} referenced source chunks"
    );
}

/// A failed sync in `ExpertStager::drop` with real pending copies must preserve the referenced pinned source chunks
/// too, and poison their cache; dropping the model afterwards must leave the eight stager buffers and those source
/// chunks allocated.
#[test]
fn failed_drop_preserves_pending_source_chunks() {
    if !enabled("failed_drop_preserves_pending_source_chunks") {
        return;
    }
    let base = live_device_buffers();
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let (mut m, sources) = staged_source_model(&set, n_layer);
    let id = m
        .debug_host_first_staged(0, 0)
        .expect("layer 0 has a staged source expert");
    let before = m
        .debug_host_staged_bytes(0, 0, id)
        .expect("the source slot holds bytes");
    assert!(m.debug_fail_stager_sync());
    // Changing the staging size drops the stager now, taking its Drop failure path.
    m.set_prefill_stage_mib(usize::MAX);
    let err = m
        .debug_ensure_host(0, &[id])
        .expect_err("the failed drop must poison the source cache");
    assert!(format!("{err}").contains("poisoned"), "{err}");
    assert_eq!(
        m.debug_host_staged_bytes(0, 0, id).as_deref(),
        Some(before.as_slice()),
        "the source slot must not be overwritten after the failed drop"
    );
    drop(m);
    assert_eq!(
        live_device_buffers() - base,
        8 + sources as i64,
        "a failed drop must leak the 8 stager buffers and {sources} referenced source chunks"
    );
}

/// A proven successful quiesce clears the source references: normal destruction (including a direct successful drop
/// with pending copies) frees everything, and a later unrelated failure leaks only the stager's own eight buffers,
/// not source chunks from the completed copy.
#[test]
fn successful_quiesce_clears_source_references_and_normal_drop_frees_everything() {
    if !enabled("successful_quiesce_clears_source_references_and_normal_drop_frees_everything") {
        return;
    }
    let base = live_device_buffers();
    {
        let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
        let (m, sources) = staged_source_model(&set, n_layer);
        assert!(sources > 0);
        // Direct successful drop with pending copies: `Drop` syncs the side stream and frees everything normally.
        drop(m);
    }
    assert_eq!(
        live_device_buffers() - base,
        0,
        "normal destruction with pending copies frees all staging and source chunks"
    );
    {
        let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
        let (mut m, sources) = staged_source_model(&set, n_layer);
        assert!(sources > 0);
        m.debug_quiesce_stager().expect("clean quiesce");
        assert_eq!(
            m.debug_stager_source_chunks(),
            0,
            "a proven done clears source references"
        );
        assert!(!m.debug_stager_poisoned());
        assert!(m.debug_host_first_staged(0, 0).is_some());
    }
    assert_eq!(
        live_device_buffers() - base,
        0,
        "normal destruction after a clean quiesce frees all staging and source chunks"
    );

    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let (mut m, sources) = staged_source_model(&set, n_layer);
    assert!(sources > 0);
    m.debug_quiesce_stager()
        .expect("clean quiesce clears sources");
    assert_eq!(m.debug_stager_source_chunks(), 0);
    assert!(m.debug_fail_stager_sync());
    m.debug_quiesce_stager()
        .expect_err("the later injected failure must be returned");
    assert!(m.debug_stager_poisoned());
    drop(m);
    assert_eq!(
        live_device_buffers() - base,
        8,
        "a later failure preserves only the eight stager buffers, not already-consumed source chunks"
    );
}

/// Normal stager destruction still frees its buffers and device bytes after a successful side-stream sync.
#[test]
fn clean_stager_drop_still_frees_its_buffers() {
    if !enabled("clean_stager_drop_still_frees_its_buffers") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let mut m = load_all_host(&set, n_layer, true);
    assert!(m.debug_init_stager(4096, 256));
    let live0 = live_device_buffers();
    let bytes0 = live_device_bytes();
    record_device_events(true);
    // Changing the size drops the stager (and its side stream after a successful sync).
    m.set_prefill_stage_mib(usize::MAX);
    let events = take_device_events();
    record_device_events(false);
    assert_eq!(
        live0 - live_device_buffers(),
        8,
        "two slots of 1 + 3 buffers"
    );
    assert_eq!(bytes0 - live_device_bytes(), 2 * 4096);
    assert_eq!(
        events.iter().filter(|&&e| e == "free").count(),
        8,
        "{events:?}"
    );
}

/// A failed side-stream sync in `ExpertStager::drop` must preserve both slots' scratch/table buffers (and the side
/// stream) instead of freeing memory a copy may still write; the accounting stays allocated.
#[test]
fn failed_stager_drop_preserves_buffers() {
    if !enabled("failed_stager_drop_preserves_buffers") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let mut m = load_all_host(&set, n_layer, true);
    assert!(m.debug_init_stager(4096, 256));
    assert!(m.debug_fail_stager_sync());
    let live0 = live_device_buffers();
    let bytes0 = live_device_bytes();
    record_device_events(true);
    m.set_prefill_stage_mib(usize::MAX);
    let events = take_device_events();
    record_device_events(false);
    assert_eq!(
        live_device_buffers(),
        live0,
        "the failed-quiesce buffers must stay allocated"
    );
    assert_eq!(live_device_bytes(), bytes0);
    assert!(
        !events.contains(&"free"),
        "no preserved buffer may be freed: {events:?}"
    );
}

/// The same contract on the explicit `ExpertStager::quiesce` failure path (the next step's quiesce before the host
/// caches are touched).
#[test]
fn failed_stager_quiesce_preserves_buffers() {
    if !enabled("failed_stager_quiesce_preserves_buffers") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let mut m = load_all_host(&set, n_layer, true);
    assert!(m.debug_init_stager(4096, 256));
    assert!(m.debug_fail_stager_sync());
    let live0 = live_device_buffers();
    let bytes0 = live_device_bytes();
    record_device_events(true);
    m.debug_quiesce_stager()
        .expect_err("the injected side-stream sync failure must be returned");
    let events = take_device_events();
    record_device_events(false);
    assert_eq!(
        live_device_buffers(),
        live0,
        "the failed quiesce must keep every buffer allocated"
    );
    assert_eq!(live_device_bytes(), bytes0);
    assert!(
        !events.contains(&"free"),
        "no preserved buffer may be freed: {events:?}"
    );
}
