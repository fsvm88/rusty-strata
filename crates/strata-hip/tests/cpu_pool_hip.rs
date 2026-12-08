//! The CPU expert pool (`STRATA_CPU_EXPERTS`, `cpu_pool.rs`): host-resident experts are computed by a pool thread while the
//! device runs the rest, and a device kernel joins the result. Synthetic `qwen4exp` fixture; skips without a HIP device.
//!
//! The CPU kernels sum in another order than the device's, so the logits are not bit-equal; they must stay within a small
//! tolerance of the pool-off run, and two pool runs must be bit-equal to each other (the split is a fixed rule).

#![allow(missing_docs)]

mod common;
use common::{Arch, CTX, PREFILL, Quant, Rng, hip_enabled_for, n_experts, slot_bytes};
#[path = "common/expert.rs"]
mod expert;
use expert::fixture_set;

use strata_engine::expert_plan::Profile;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::model4::HipQwen4;

const TOKENS: [u32; 13] = [5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58];

fn profile(n_layer: usize, n_expert: usize) -> Profile {
    let mut rng = Rng::new(7);
    let counts: Vec<u64> = (0..n_layer * n_expert)
        .map(|_| rng.below(1000) + 1)
        .collect();
    Profile::from_counts(n_layer as u32, n_expert as u32, 0, &counts)
}

fn run(
    set: &GgufSet,
    n_layer: usize,
    budget: u64,
    pool: usize,
    spin: bool,
) -> (Vec<Vec<f32>>, u32, strata_hip::PoolCounts) {
    let (steps, jobs, counts, _) = run_with(set, n_layer, budget, pool, spin, None);
    (steps, jobs, counts)
}

/// [`run`], or with `fused = Some(on)` in fast mode (the server's) with the fused route publish (S19-R137) on or off; also
/// returns the fused launches made.
fn run_with(
    set: &GgufSet,
    n_layer: usize,
    budget: u64,
    pool: usize,
    spin: bool,
    fused: Option<bool>,
) -> (Vec<Vec<f32>>, u32, strata_hip::PoolCounts, u64) {
    let hip = Hip::open().expect("HIP opens");
    if fused.is_some() {
        hip.set_fast_matvec(true);
    }
    hip.set_expert_vram_budget(budget);
    hip.set_expert_profile(Some(profile(n_layer, n_experts(set))));
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    hip.set_host_expert_cache_from_env();
    assert!(hip.host_expert_cache_enabled(), "the host cache is on");
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, set, CTX, &mask).expect("load");
    m.set_cpu_experts(pool);
    m.set_cpu_spin(spin);
    m.set_route_pub(fused.unwrap_or(true));
    m.prefill(&TOKENS[..PREFILL]).expect("prefill");
    let steps = TOKENS[PREFILL..]
        .iter()
        .map(|&t| m.forward(t).expect("forward"))
        .collect();
    (
        steps,
        m.cpu_pool_jobs(),
        m.cpu_pool_counts(),
        m.route_pub_launches(),
    )
}

// covers S19-R137
#[test]
fn the_fused_route_publish_decodes_the_same_bits() {
    if !hip_enabled_for("the_fused_route_publish_decodes_the_same_bits") {
        return;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP: STRATA_HOST_EXPERT_CACHE=0");
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let budget =
        (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_experts(&set) as u64 / 4;
    let (a, _, ca, fa) = run_with(&set, n_layer, budget, 3, true, Some(false));
    let (b, _, cb, fb) = run_with(&set, n_layer, budget, 3, true, Some(true));
    assert_eq!(fa, 0, "off: no fused launch");
    assert!(fb > 0, "on: the decode steps took the fused launch");
    let split = |c: strata_hip::PoolCounts| (c.layers, c.host_routed, c.taken, c.jobs);
    assert_eq!(split(ca), split(cb), "the same experts went to the CPU");
    assert_eq!(
        a, b,
        "the fused route publish leaves every logit bit-identical"
    );
}

#[test]
fn the_pool_stays_within_tolerance_and_is_deterministic() {
    if !hip_enabled_for("the_pool_stays_within_tolerance_and_is_deterministic") {
        return;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP: STRATA_HOST_EXPERT_CACHE=0");
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let n_expert = n_experts(&set);
    let budget = (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_expert as u64 / 4;
    let (off, off_jobs, off_c) = run(&set, n_layer, budget, 0, false);
    let (a, jobs, c) = run(&set, n_layer, budget, 3, false);
    let (b, _, _) = run(&set, n_layer, budget, 3, false);
    let (sp, _, spc) = run(&set, n_layer, budget, 3, true);
    assert_eq!(
        a, sp,
        "the spinning pool sums in the same order: bit-equal to the rayon pool"
    );
    assert_eq!(spc.taken, c.taken);
    assert_eq!(off_jobs, 0, "pool off starts no job");
    assert!(jobs > 0, "the pool took experts from the device");
    assert_eq!(off_c.taken, 0, "pool off takes nothing");
    assert_eq!(off_c.jobs, 0);
    assert!(c.taken > 0 && c.taken <= c.host_routed, "{c:?}");
    assert_eq!(
        c.jobs,
        u64::from(jobs),
        "every job finished and was counted"
    );
    assert!(c.job_ns > 0, "{c:?}");
    assert_eq!(c.taken + c.left_to_device(), c.host_routed);
    eprintln!("pool counters: {c:?}");
    assert_eq!(
        a, b,
        "the split is a fixed rule: two pool runs agree bit for bit"
    );
    let mut changed = 0usize;
    for (i, (x, y)) in off.iter().zip(&a).enumerate() {
        let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = x.iter().zip(y).fold(0f32, |m, (p, q)| m.max((p - q).abs())) / scale;
        assert!(worst < 2e-3, "step {i}: logits differ by {worst} of scale");
        changed += usize::from(x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits()));
    }
    eprintln!("{changed} of {} steps differ in the last bits", off.len());
}
