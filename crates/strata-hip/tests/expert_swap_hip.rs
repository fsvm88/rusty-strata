//! The expert swap pass on the HIP backend (ADR 0021 stage 3): one pass between requests, `plan_swaps` for the counts,
//! each swap a host-to-device copy of the hot expert's home bytes into the cold expert's slot, then the table upload.
//! Synthetic fixtures; skips without a HIP device. Run with `--test-threads=1`: each test opens the device.
//!
//! What is checked, on all five architectures unless a test says otherwise:
//! - the pass makes exactly the swaps the pure rule plans for the counts (the counts are designed from a probe run, so
//!   the swapped experts are routed by the requests after the pass, as the test asserts from their own route counts);
//! - afterwards the placement is a fresh load's: the same residency, the same host/device split of every table entry,
//!   and for every expert the bytes behind its table entry (read back from the device) equal the file's bytes; the
//!   device table the kernels read equals the host map (a readback, which the host path does not exercise);
//! - the logits are bit-equal to the run without a pass and to a fresh load of the post-swap placement (D8), and the route
//!   counts and the offloaded bytes do not change (a one-for-one swap within a layer keeps both);
//! - a slot poisoned before the pass (only the slots the pass overwrites) is restored by the copy, so the output is the
//!   same; the poison is read back first, so it is known to be there;
//! - a pass while a request is open is refused with `HipError::RequestOpen`, and changes nothing;
//! - the expert statistics read after the pass count the requests before it under the placement they ran under (D9);
//! - a pass on a model not placed per expert is refused, and so is a counts vector of the wrong length;
//! - flat counts make no swap (no churn), and the device table is left as it was;
//! - several passes with shifting counts end at the resident set the pure rule gives, with the same logits.

#![allow(missing_docs)]

mod common;
use common::Rng;
use common::{
    ARCHS, Arch, CTX, MatCheck, Quant, Spec, hip_enabled_for, host_bytes, load_hip,
    mask_from_tables, mask_of, mat_checks, n_experts, profile_of, same_logits, slot_bytes,
    spec_for,
};
#[path = "common/expert.rs"]
mod expert;
use expert::fixture_set;

use strata_engine::expert_plan::{self, Profile};
use strata_gguf::GgufSet;
use strata_hip::expert_place::{PlacementReport, SwapReport};
use strata_hip::model4::HipQwen4;
use strata_hip::model35::HipQwen35;
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::{ExpertStats, Hip, HipError};

/// The token script: each request consumes the next tokens (prefill, then single-token forwards).
const TOKENS: [u32; 32] = [
    5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58, 2, 77, 19, 44, 9, 88, 51, 26, 73, 14, 60, 33,
    66, 4, 85, 29, 11, 70, 48,
];
/// The byte a poisoned slot is filled with before a pass.
const POISON: u8 = 0xA5;

/// The starting placement: the first half of every layer's experts, layer-balanced (expert-major ranking).
fn balanced(set: &GgufSet, n_layer: usize, n_expert: usize) -> (Profile, u64) {
    let mut ranked = Vec::new();
    for e in 0..n_expert {
        for l in 0..n_layer {
            ranked.push((l as u16, e as u16));
        }
    }
    ranked.truncate(n_layer * n_expert / 2);
    profile_of(set, n_layer, n_expert, &ranked)
}

/// The residency after the swaps of a pass (each hot in, cold out).
fn apply(mask: &[bool], n_expert: usize, swaps: &[(usize, usize, usize)]) -> Vec<bool> {
    let mut out = mask.to_vec();
    for &(l, hot, cold) in swaps {
        out[l * n_expert + hot] = true;
        out[l * n_expert + cold] = false;
    }
    out
}

/// One event of a run.
#[derive(Clone)]
enum Ev {
    /// A request: `prefill` tokens as one prefill, then `fwd` single-token forwards (the logits are kept).
    Req { prefill: usize, fwd: usize },
    /// Poisons the slots that a pass with these counts would overwrite, then reads them back (the premise).
    Poison { counts: Vec<u64>, max: usize },
    /// A swap pass, between requests.
    Pass { counts: Vec<u64>, max: usize },
    /// A swap pass attempted while a request is open: refused, and the placement must not change.
    RefusedPass { counts: Vec<u64>, max: usize },
}

fn req1() -> Ev {
    Ev::Req { prefill: 8, fwd: 4 }
}

fn req2() -> Ev {
    Ev::Req { prefill: 4, fwd: 8 }
}

/// What a run produced.
struct Trace {
    /// The logits of every forward, in order.
    logits: Vec<Vec<f32>>,
    /// The route counts of each request (layer-major), taken after it.
    routes: Vec<Vec<u64>>,
    /// The Hip-level offloaded bytes after each request.
    offloaded: Vec<u64>,
    /// The report of each pass.
    passes: Vec<SwapReport>,
    /// Each swapped expert's slot holds its home's bytes after its pass (read back).
    swap_bytes_ok: bool,
    /// The poison was written and read back, for each poison event.
    poison_ok: Vec<bool>,
    /// The results of each `RefusedPass`: whether it was refused with `RequestOpen` and the placement did not change.
    refused_ok: Vec<bool>,
    /// The placement report at the end.
    report: PlacementReport,
    /// The matrices at the end (device readback).
    mats: Vec<MatCheck>,
    /// The residency from the gate tables (`!on_host`), and from the planner's list in the report: they must agree.
    mask_table: Vec<bool>,
    mask_report: Vec<bool>,
    /// The expert statistics read at the end (`take_expert_stats`).
    stats: Option<ExpertStats>,
}

/// The model of one architecture, for the driver.
#[allow(clippy::large_enum_variant)] // a test-only handle, one per run
enum Model<'a> {
    Qwen3(HipMoe<'a>),
    Moe(HipMoe<'a>),
    Qwen35(HipQwen35<'a>),
    Qwen4(HipQwen4<'a>),
}

impl Model<'_> {
    fn hip(&self) -> &Hip {
        match self {
            Self::Qwen3(m) => m.hip(),
            Self::Moe(m) => m.hip(),
            Self::Qwen35(m) => m.hip(),
            Self::Qwen4(m) => m.hip(),
        }
    }

    fn prefill(&mut self, t: &[u32]) {
        let r = match self {
            Self::Qwen3(m) => m.prefill(t),
            Self::Moe(m) => m.prefill(t),
            Self::Qwen35(m) => m.prefill(t),
            Self::Qwen4(m) => m.prefill(t),
        };
        r.expect("prefill");
    }

    fn forward(&mut self, t: u32) -> Vec<f32> {
        let r = match self {
            Self::Qwen3(m) => m.forward(t),
            Self::Moe(m) => m.forward(t),
            Self::Qwen35(m) => m.forward(t),
            Self::Qwen4(m) => m.forward(t),
        };
        r.expect("forward")
    }

    fn pass(&mut self, counts: &[u64], max: usize) -> Result<SwapReport, HipError> {
        match self {
            Self::Qwen3(m) => m.expert_swap_pass(counts, max),
            Self::Moe(m) => m.expert_swap_pass(counts, max),
            Self::Qwen35(m) => m.expert_swap_pass(counts, max),
            Self::Qwen4(m) => m.expert_swap_pass(counts, max),
        }
    }

    /// The route counts since the last call (the counters are on for a placed model).
    fn routes(&self) -> Vec<u64> {
        let r = match self {
            Self::Qwen3(m) => m.take_route_counts(),
            Self::Moe(m) => m.take_route_counts(),
            Self::Qwen35(m) => m.take_route_counts(),
            Self::Qwen4(m) => m.take_route_counts(),
        };
        r.expect("route counts")
            .expect("counting is on for a placed model")
    }

    fn take_stats(&mut self) -> Option<ExpertStats> {
        match self {
            Self::Qwen3(m) => m.take_expert_stats(),
            Self::Moe(m) => m.take_expert_stats(),
            Self::Qwen35(m) => m.take_expert_stats(),
            Self::Qwen4(m) => m.take_expert_stats(),
        }
    }
}

fn load<'a>(arch: Arch, hip: Hip, set: &'a GgufSet, n_layer: usize) -> Model<'a> {
    match arch {
        Arch::Qwen3 => Model::Qwen3(
            HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Qwen3).expect("load"),
        ),
        Arch::Qwen2 => {
            Model::Moe(HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Qwen2).expect("load"))
        }
        Arch::Mixtral => Model::Moe(
            HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Mixtral).expect("load"),
        ),
        Arch::Qwen35 => Model::Qwen35(HipQwen35::load_split(hip, set, CTX, n_layer).expect("load")),
        Arch::Qwen4 => {
            let mask = vec![true; n_layer];
            Model::Qwen4(HipQwen4::load_split(hip, set, CTX, &mask).expect("load"))
        }
    }
}

/// After a pass: each swapped expert's slot holds the bytes of its home row, for every matrix of its layer.
#[allow(unsafe_code)] // the addresses come from the placement report of a live model
fn swapped_bytes_ok(hip: &Hip, report: &PlacementReport, swaps: &[(usize, usize, usize)]) -> bool {
    let mut ok = true;
    for &(layer, hot, _) in swaps {
        for mp in report.mats.iter().filter(|m| m.layer == layer) {
            ok &= !mp.table_on_host[hot];
            // SAFETY: both ranges lie in live allocations of this model and are `per_expert` bytes long
            let slot = unsafe { hip.read_address(mp.table[hot], mp.per_expert) }.expect("slot");
            // SAFETY: the home row is part of the pinned host allocation the report names
            let home = unsafe { hip.read_address(mp.home + hot * mp.per_expert, mp.per_expert) }
                .expect("home");
            ok &= slot == home;
        }
    }
    ok
}

/// Runs the events on a fresh device with `spec`, and reports.
#[allow(unsafe_code)] // the poisoned-slot reads name addresses from the placement report of a live model
fn drive(
    arch: Arch,
    set: &GgufSet,
    n_layer: usize,
    n_expert: usize,
    spec: &Spec,
    events: &[Ev],
) -> Trace {
    let hip = load_hip(spec);
    let mut m = load(arch, hip, set, n_layer);
    let mut t = Trace {
        logits: Vec::new(),
        routes: Vec::new(),
        offloaded: Vec::new(),
        passes: Vec::new(),
        swap_bytes_ok: true,
        poison_ok: Vec::new(),
        refused_ok: Vec::new(),
        report: PlacementReport::default(),
        mats: Vec::new(),
        mask_table: Vec::new(),
        mask_report: Vec::new(),
        stats: None,
    };
    let mut pos = 0usize;
    for ev in events {
        match ev {
            Ev::Req { prefill, fwd } => {
                if *prefill > 0 {
                    m.prefill(&TOKENS[pos..pos + prefill]);
                    pos += prefill;
                }
                for _ in 0..*fwd {
                    t.logits.push(m.forward(TOKENS[pos]));
                    pos += 1;
                }
                t.routes.push(m.routes());
                t.offloaded.push(m.hip().offloaded_expert_bytes());
            }
            Ev::Poison { counts, max } => {
                let report = m.hip().expert_placement_report();
                let mask = mask_from_tables(&report, n_layer, n_expert);
                let swaps = expert_plan::plan_swaps(counts, &mask, n_expert, *max);
                let mut ok = !swaps.is_empty();
                for &(layer, _, cold) in &swaps {
                    for mp in report.mats.iter().filter(|x| x.layer == layer) {
                        ok &= !mp.table_on_host[cold];
                        let fill = vec![POISON; mp.per_expert];
                        // SAFETY: the cold slot is a live `per_expert`-byte range of this model
                        unsafe { m.hip().write_address(mp.table[cold], &fill) }.expect("poison");
                        // SAFETY: as above
                        ok &= unsafe { m.hip().read_address(mp.table[cold], mp.per_expert) }
                            .expect("poison readback")
                            == fill;
                    }
                }
                t.poison_ok.push(ok);
            }
            Ev::Pass { counts, max } => {
                let report = m.pass(counts, *max).expect("the pass");
                let after = m.hip().expert_placement_report();
                t.swap_bytes_ok &= swapped_bytes_ok(m.hip(), &after, &report.swaps);
                t.passes.push(report);
            }
            Ev::RefusedPass { counts, max } => {
                let before = m.hip().expert_placement_report();
                let scope = m.hip().begin_request();
                let r = m.pass(counts, *max);
                drop(scope);
                let refused = matches!(r, Err(HipError::RequestOpen(_)));
                let unchanged = m.hip().expert_placement_report() == before;
                t.refused_ok.push(refused && unchanged);
            }
        }
    }
    let report = m.hip().expert_placement_report();
    t.mats = mat_checks(m.hip(), set, &report);
    t.mask_table = mask_from_tables(&report, n_layer, n_expert);
    t.mask_report = mask_of(&report.resident, n_layer, n_expert);
    t.stats = m.take_stats();
    t.report = report;
    t
}

/// The base run of a scenario and the counts that force one swap per device layer.
struct Scenario {
    n_layer: usize,
    n_expert: usize,
    spec: Spec,
    /// The placement before any pass, and its run with no pass (the reference).
    mask0: Vec<bool>,
    base: Trace,
    /// Counts that make exactly one swap per device layer, and those swaps.
    counts: Vec<u64>,
    swaps: Vec<(usize, usize, usize)>,
}

/// Designs the counts from a probe run's route counts (`post`, of the second request): in each layer, a resident
/// expert and a non-resident expert that the second request routes. The hot one gets a count that no other expert
/// has, the cold one the only zero among the residents, so the rule makes exactly that swap (with a bound of one).
fn design(
    post: &[u64],
    mask: &[bool],
    n_layer: usize,
    n_expert: usize,
) -> (Vec<u64>, Vec<(usize, usize, usize)>) {
    let mut counts = vec![0u64; n_layer * n_expert];
    let mut swaps = Vec::new();
    for l in 0..n_layer {
        let base = l * n_expert;
        let hot = (0..n_expert)
            .find(|&e| !mask[base + e] && post[base + e] > 0)
            .expect("premise: the second request routes a non-resident expert of this layer");
        let cold = (0..n_expert)
            .find(|&e| mask[base + e] && post[base + e] > 0)
            .expect("premise: the second request routes a resident expert of this layer");
        for e in 0..n_expert {
            counts[base + e] = if mask[base + e] { 5 } else { 0 };
        }
        counts[base + cold] = 0;
        counts[base + hot] = 1000;
        swaps.push((l, hot, cold));
    }
    (counts, swaps)
}

fn scenario(arch: Arch, set: &GgufSet, n_layer: usize) -> Scenario {
    let n_expert = n_experts(set);
    let (profile, budget) = balanced(set, n_layer, n_expert);
    let spec = Spec::Placed {
        budget,
        profile,
        segment: 2 * slot_bytes(set, 0),
    };
    let base = drive(arch, set, n_layer, n_expert, &spec, &[req1(), req2()]);
    let mask0 = mask_of(&base.report.resident, n_layer, n_expert);
    assert_eq!(
        mask0.iter().filter(|&&r| r).count(),
        n_layer * n_expert / 2,
        "premise: the starting placement holds half the experts"
    );
    assert_eq!(
        base.mask_table, mask0,
        "premise: the tables and the planner agree at load"
    );
    let (counts, swaps) = design(&base.routes[1], &mask0, n_layer, n_expert);
    assert_eq!(
        expert_plan::plan_swaps(&counts, &mask0, n_expert, 1),
        swaps,
        "premise: the designed counts make the designed swaps"
    );
    Scenario {
        n_layer,
        n_expert,
        spec,
        mask0,
        base,
        counts,
        swaps,
    }
}

/// The checks every placement after a pass must pass: the table is a fresh load's, and the bytes are right.
fn assert_fresh_placement(after: &Trace, fresh: &Trace, mask: &[bool], what: &str) {
    assert_eq!(
        after.mask_table, mask,
        "{what}: the tables hold the expected residents"
    );
    assert_eq!(
        after.mask_report, mask,
        "{what}: the report's resident list agrees with the tables"
    );
    assert_eq!(
        fresh.mask_table, mask,
        "{what}: the fresh load holds the same residents"
    );
    assert_eq!(after.mats.len(), fresh.mats.len(), "{what}: matrix count");
    for (a, f) in after.mats.iter().zip(&fresh.mats) {
        assert_eq!(
            (a.layer, a.matrix),
            (f.layer, f.matrix),
            "{what}: matrix order"
        );
        assert_eq!(
            a.on_host, f.on_host,
            "{what}: layer {} {}: the host/device split",
            a.layer, a.matrix
        );
    }
    for m in after.mats.iter().chain(&fresh.mats) {
        assert!(
            m.dev_ok,
            "{what}: layer {} matrix {}: the device table is not the host map",
            m.layer, m.matrix
        );
        assert!(
            m.bytes_ok,
            "{what}: layer {} matrix {}: an entry's bytes differ from the file",
            m.layer, m.matrix
        );
        assert!(
            m.home_ok,
            "{what}: layer {} matrix {}: a home entry is not home + e * per_expert",
            m.layer, m.matrix
        );
    }
}

/// (1) The pass makes the planned swaps, and the placement, the logits, the route counts and the offloaded bytes are
/// those of a fresh load of the post-swap placement (and of the run with no pass).
fn one_pass_matches_a_fresh_load(arch: Arch, quant: Quant) {
    let (set, n_layer) = fixture_set(arch, quant);
    let s = scenario(arch, &set, n_layer);
    let (n_layer, n_expert) = (s.n_layer, s.n_expert);
    let what = format!("{arch:?} {quant:?}");

    // the pass, between the two requests, with the counts designed from the probe
    let a = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &s.spec,
        &[
            req1(),
            Ev::Pass {
                counts: s.counts.clone(),
                max: 1,
            },
            req2(),
        ],
    );
    assert_eq!(
        a.passes[0].swaps, s.swaps,
        "{what}: the pass makes the planned swaps"
    );
    assert!(
        a.swap_bytes_ok,
        "{what}: a swapped slot does not hold its home's bytes"
    );
    // the swapped experts are routed after the pass (from the post-pass request's own counts)
    for &(l, hot, cold) in &s.swaps {
        assert!(
            a.routes[1][l * n_expert + hot] > 0 && a.routes[1][l * n_expert + cold] > 0,
            "{what}: premise: layer {l}'s swapped experts are both routed after the pass"
        );
    }
    same_logits(
        &a.logits,
        &s.base.logits,
        &format!("{what}: the pass against the run without one"),
    );
    assert_eq!(
        a.routes, s.base.routes,
        "{what}: the route counts do not change"
    );
    assert_eq!(
        a.offloaded, s.base.offloaded,
        "{what}: the offloaded bytes do not change"
    );
    assert_eq!(
        a.offloaded[1], a.offloaded[0],
        "{what}: a one-for-one swap keeps the offloaded bytes"
    );

    // a fresh load of the post-swap residency: the same logits, and the same placement
    let mask1 = apply(&s.mask0, n_expert, &s.swaps);
    let fresh = drive(
        arch,
        &set,
        n_layer,
        n_expert,
        &spec_for(&set, n_layer, n_expert, &mask1),
        &[req1(), req2()],
    );
    same_logits(
        &a.logits,
        &fresh.logits,
        &format!("{what}: the pass against a fresh load"),
    );
    assert_fresh_placement(&a, &fresh, &mask1, &what);
    assert_eq!(
        fresh.offloaded, a.offloaded,
        "{what}: the fresh load's offloaded bytes"
    );
}

/// The bytes poisoned in the slots the pass overwrites are restored by the copy: the output is unchanged.
fn a_poisoned_slot_is_restored_by_the_copy(arch: Arch, quant: Quant) {
    let (set, n_layer) = fixture_set(arch, quant);
    let s = scenario(arch, &set, n_layer);
    let a = drive(
        arch,
        &set,
        s.n_layer,
        s.n_expert,
        &s.spec,
        &[
            req1(),
            Ev::Poison {
                counts: s.counts.clone(),
                max: 1,
            },
            Ev::Pass {
                counts: s.counts.clone(),
                max: 1,
            },
            req2(),
        ],
    );
    let what = format!("{arch:?} {quant:?}");
    assert_eq!(
        a.poison_ok,
        vec![true],
        "{what}: the poison is in the cold slots, read back"
    );
    assert_eq!(
        a.passes[0].swaps, s.swaps,
        "{what}: the poisoned slots are the ones the pass overwrites"
    );
    assert!(a.swap_bytes_ok, "{what}: the copy did not restore the slot");
    same_logits(
        &a.logits,
        &s.base.logits,
        &format!("{what}: poisoned and passed, against no pass"),
    );
}

/// (3) A pass while a request is open is refused with a typed error, and changes nothing; the pass after it works.
fn a_pass_inside_a_request_is_refused(arch: Arch) {
    let (set, n_layer) = fixture_set(arch, Quant::Plain);
    let s = scenario(arch, &set, n_layer);
    let a = drive(
        arch,
        &set,
        s.n_layer,
        s.n_expert,
        &s.spec,
        &[
            req1(),
            Ev::RefusedPass {
                counts: s.counts.clone(),
                max: 1,
            },
            Ev::Pass {
                counts: s.counts.clone(),
                max: 1,
            },
            req2(),
        ],
    );
    let what = format!("{arch:?}");
    assert_eq!(
        a.refused_ok,
        vec![true],
        "{what}: refused with RequestOpen, placement unchanged"
    );
    assert_eq!(
        a.passes[0].swaps, s.swaps,
        "{what}: the pass after the request makes the planned swaps"
    );
    same_logits(
        &a.logits,
        &s.base.logits,
        &format!("{what}: refused, then passed"),
    );
}

/// (5) A model not placed per expert has no swaps, and a counts vector of the wrong length is refused.
#[test]
fn a_pass_is_refused_without_a_placement_and_on_wrong_counts() {
    if !hip_enabled_for("a_pass_is_refused_without_a_placement_and_on_wrong_counts") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen3, Quant::Plain);
    let n_expert = n_experts(&set);
    let hip = load_hip(&Spec::Default);
    let mut m = load(Arch::Qwen3, hip, &set, n_layer);
    let counts = vec![1u64; n_layer * n_expert];
    let e = m.pass(&counts, 1).expect_err("no placement, no swaps");
    assert!(matches!(e, HipError::Invalid(_)), "{e:?}");

    let (profile, budget) = balanced(&set, n_layer, n_expert);
    let hip = load_hip(&Spec::Placed {
        budget,
        profile,
        segment: 2 * slot_bytes(&set, 0),
    });
    let mut m = load(Arch::Qwen3, hip, &set, n_layer);
    let e = m
        .pass(&counts[..counts.len() - 1], 1)
        .expect_err("one count short");
    assert!(matches!(e, HipError::Invalid(_)), "{e:?}");
    // and the refused calls changed nothing: the placement still answers, and a proper pass runs
    let report = m.hip().expert_placement_report();
    assert_eq!(report.resident.len(), n_layer * n_expert / 2);
    let ok = m.pass(&counts, 0).expect("a zero bound makes no swap");
    assert!(ok.swaps.is_empty());
}

/// (4) The statistics read after a pass: the requests before it are counted under the placement they ran under, the
/// ones after it under the new one (D9). The test computes both from the route counts and the two residencies.
#[test]
fn the_stats_after_a_pass_use_the_placement_of_each_request() {
    if !hip_enabled_for("the_stats_after_a_pass_use_the_placement_of_each_request") {
        return;
    }
    for arch in ARCHS {
        let (set, n_layer) = fixture_set(arch, Quant::Plain);
        let s = scenario(arch, &set, n_layer);
        let (n_layer, n_expert) = (s.n_layer, s.n_expert);
        let a = drive(
            arch,
            &set,
            n_layer,
            n_expert,
            &s.spec,
            &[
                req1(),
                Ev::Pass {
                    counts: s.counts.clone(),
                    max: 1,
                },
                req2(),
            ],
        );
        let mask1 = apply(&s.mask0, n_expert, &s.swaps);
        // hits, misses and read bytes of a request's counts under a residency
        let stats = |counts: &[u64], mask: &[bool]| {
            let mut st = ExpertStats::default();
            for (i, &c) in counts.iter().enumerate() {
                let l = i / n_expert;
                if mask[i] {
                    st.hits += c;
                } else {
                    st.misses += c;
                    st.read_bytes += c * host_bytes(&set, l);
                }
            }
            st
        };
        let (c1, c2) = (&a.routes[0], &a.routes[1]);
        let before = stats(c1, &s.mask0);
        let after = stats(c2, &mask1);
        let wrong = stats(c1, &mask1);
        let expected = ExpertStats {
            hits: before.hits + after.hits,
            misses: before.misses + after.misses,
            read_bytes: before.read_bytes + after.read_bytes,
        };
        let alt = ExpertStats {
            hits: wrong.hits + after.hits,
            misses: wrong.misses + after.misses,
            read_bytes: wrong.read_bytes + after.read_bytes,
        };
        assert_ne!(
            expected, alt,
            "{arch:?}: premise: the first request's stats differ under the two placements"
        );
        assert_eq!(
            a.stats,
            Some(expected),
            "{arch:?}: each request counted under its own placement"
        );
    }
}

/// (6) Flat counts make no swap, and leave the device table as it was (no churn).
#[test]
fn flat_counts_make_no_swap_and_leave_the_table_alone() {
    if !hip_enabled_for("flat_counts_make_no_swap_and_leave_the_table_alone") {
        return;
    }
    for arch in ARCHS {
        let (set, n_layer) = fixture_set(arch, Quant::Plain);
        let s = scenario(arch, &set, n_layer);
        let flat = vec![3u64; s.n_layer * s.n_expert];
        let a = drive(
            arch,
            &set,
            s.n_layer,
            s.n_expert,
            &s.spec,
            &[
                req1(),
                Ev::Pass {
                    counts: flat,
                    max: 4,
                },
                req2(),
            ],
        );
        assert!(
            a.passes[0].swaps.is_empty(),
            "{arch:?}: a tie makes no swap, but the pass made {:?}",
            a.passes[0].swaps
        );
        assert_eq!(
            a.mask_table, s.mask0,
            "{arch:?}: the residents are unchanged"
        );
        assert!(a.swap_bytes_ok, "{arch:?}");
        assert!(
            a.mats.iter().all(|m| m.dev_ok && m.bytes_ok && m.home_ok),
            "{arch:?}: the tables are intact"
        );
        same_logits(
            &a.logits,
            &s.base.logits,
            &format!("{arch:?}: flat counts, against no pass"),
        );
    }
}

/// (7) Several passes with shifting counts end at the resident set the pure rule gives, with the same logits as a run
/// with no pass.
#[test]
fn a_sequence_of_passes_ends_at_the_expected_resident_set() {
    if !hip_enabled_for("a_sequence_of_passes_ends_at_the_expected_resident_set") {
        return;
    }
    for arch in ARCHS {
        let (set, n_layer) = fixture_set(arch, Quant::Plain);
        let n_expert = n_experts(&set);
        let (profile, budget) = balanced(&set, n_layer, n_expert);
        let spec = Spec::Placed {
            budget,
            profile,
            segment: 2 * slot_bytes(&set, 0),
        };
        let mut rng = Rng::new(0x5EED + arch as u64);
        let passes: Vec<Vec<u64>> = (0..3)
            .map(|_| (0..n_layer * n_expert).map(|_| rng.below(5)).collect())
            .collect();
        let tail = [
            req1(),
            Ev::Req { prefill: 4, fwd: 8 },
            Ev::Req { prefill: 4, fwd: 2 },
            Ev::Req { prefill: 0, fwd: 2 },
        ];
        let reference = drive(arch, &set, n_layer, n_expert, &spec, &tail);
        let events = [
            req1(),
            Ev::Pass {
                counts: passes[0].clone(),
                max: 2,
            },
            Ev::Req { prefill: 4, fwd: 8 },
            Ev::Pass {
                counts: passes[1].clone(),
                max: 2,
            },
            Ev::Req { prefill: 4, fwd: 2 },
            Ev::Pass {
                counts: passes[2].clone(),
                max: 2,
            },
            Ev::Req { prefill: 0, fwd: 2 },
        ];
        let run = drive(arch, &set, n_layer, n_expert, &spec, &events);
        let mut mask = mask_of(&reference.report.resident, n_layer, n_expert);
        let mut total = 0;
        for (i, counts) in passes.iter().enumerate() {
            let want = expert_plan::plan_swaps(counts, &mask, n_expert, 2);
            assert_eq!(
                run.passes[i].swaps, want,
                "{arch:?}: pass {i} makes the planned swaps"
            );
            total += want.len();
            mask = apply(&mask, n_expert, &want);
        }
        assert!(total > 0, "{arch:?}: premise: the passes swap something");
        assert_eq!(
            run.mask_table, mask,
            "{arch:?}: the final residents are the expected ones"
        );
        assert_eq!(run.mask_report, mask, "{arch:?}: the report agrees");
        let fresh = drive(
            arch,
            &set,
            n_layer,
            n_expert,
            &spec_for(&set, n_layer, n_expert, &mask),
            &tail,
        );
        assert_fresh_placement(
            &run,
            &fresh,
            &mask,
            &format!("{arch:?} after {total} swaps"),
        );
        same_logits(
            &run.logits,
            &reference.logits,
            &format!("{arch:?}: the passes against no pass"),
        );
        same_logits(
            &run.logits,
            &fresh.logits,
            &format!("{arch:?}: the passes against a fresh load"),
        );
    }
}

#[test]
fn one_pass_matches_a_fresh_load_plain() {
    if !hip_enabled_for("one_pass_matches_a_fresh_load_plain") {
        return;
    }
    for arch in ARCHS {
        one_pass_matches_a_fresh_load(arch, Quant::Plain);
    }
}

#[test]
fn one_pass_matches_a_fresh_load_mixed() {
    if !hip_enabled_for("one_pass_matches_a_fresh_load_mixed") {
        return;
    }
    for arch in ARCHS {
        one_pass_matches_a_fresh_load(arch, Quant::Mixed);
    }
}

#[test]
fn a_poisoned_slot_is_restored_by_the_copy_plain() {
    if !hip_enabled_for("a_poisoned_slot_is_restored_by_the_copy_plain") {
        return;
    }
    for arch in ARCHS {
        a_poisoned_slot_is_restored_by_the_copy(arch, Quant::Plain);
    }
}

#[test]
fn a_poisoned_slot_is_restored_by_the_copy_mixed() {
    if !hip_enabled_for("a_poisoned_slot_is_restored_by_the_copy_mixed") {
        return;
    }
    for arch in ARCHS {
        a_poisoned_slot_is_restored_by_the_copy(arch, Quant::Mixed);
    }
}

#[test]
fn a_pass_inside_a_request_is_refused_and_changes_nothing() {
    if !hip_enabled_for("a_pass_inside_a_request_is_refused_and_changes_nothing") {
        return;
    }
    for arch in ARCHS {
        a_pass_inside_a_request_is_refused(arch);
    }
}
