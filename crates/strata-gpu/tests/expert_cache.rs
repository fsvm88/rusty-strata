//! The expert cache on the last device layer (ADR 0018 slice 4, option 2; S08-R010): a `HybridEngine` whose device prefix
//! ends in a partially resident MoE layer must produce the all-resident engine's logits, because the host completes the
//! experts the card does not hold and merges them into the residual. Synthetic qwen3moe fixtures; skips without an adapter.

mod common;

use common::fixture::{self, Cfg, Family};
use common::{gpu_or_skip, rel_err};
use strata_gguf::GgufSet;
use strata_gpu::{EngineOptions, HybridEngine, Split};

/// The bound: the merge moves one expert to the CPU and adds it after the device's residual (S11's MoE tolerance class;
/// the measured error is far smaller).
const TOL: f64 = 1e-3;

// covers S08-R010
#[test]
fn a_partially_resident_last_layer_matches_the_all_resident_split() {
    let Some(gpu) = gpu_or_skip("a_partially_resident_last_layer_matches_the_all_resident_split")
    else {
        return;
    };
    // Three layers, of which the first two go on the device, so the last device layer (index 1) is the one with a
    // residency and the CPU tail still runs the third.
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C0)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    let mut all = HybridEngine::load(&gpu, &set, opts, Split::Layers(2)).expect("all-resident");
    assert_eq!(
        all.split_k(),
        2,
        "the split must keep two layers on the device"
    );

    // Two experts' worth of bytes: a partial layer whatever the fixture's expert count.
    let n_expert = all.n_expert();
    let expert_bytes = all.last_layer_expert_bytes();
    assert!(expert_bytes > 0, "the last device layer has no expert size");
    assert!(
        n_expert > 2,
        "the fixture needs several experts, got {n_expert}"
    );
    let mut partial = HybridEngine::load_with_expert_cache(
        &gpu,
        &set,
        EngineOptions {
            budget: u64::MAX,
            kv_capacity: 12,
        },
        Split::Layers(2),
        expert_bytes * 2,
    )
    .expect("expert cache");
    assert!(partial.expert_cache_active(), "the cache was not applied");
    assert!(
        partial.device_expert_bytes() < all.device_expert_bytes(),
        "the cached engine must upload fewer expert bytes ({} vs {})",
        partial.device_expert_bytes(),
        all.device_expert_bytes()
    );

    let tokens = [3u32, 7, 1, 9, 5, 2];
    let mut worst = 0f64;
    for (i, &t) in tokens.iter().enumerate() {
        let (ta, la) = all.step_logits(&gpu, t).expect("all-resident step");
        let (tp, lp) = partial.step_logits(&gpu, t).expect("partial step");
        assert_eq!(ta, tp, "token {i}: the greedy token");
        let err = rel_err(&lp, &la);
        worst = worst.max(err);
        assert!(
            err < TOL,
            "token {i}: the partially resident engine differs from the all-resident one, rel err {err:.3e}"
        );
    }
    println!(
        "expert cache: {worst:.3e} worst rel err over {} tokens",
        tokens.len()
    );
}

// covers S08-R010
/// ADR 0018 option (1) in the engine: with `device.expert_cache_mib` and `K > 1`, every device layer is a stack of its
/// own and both are completed on the host between layers. Two split layers must match the all-resident split.
#[test]
fn two_staged_split_layers_match_the_all_resident_engine() {
    let Some(gpu) = gpu_or_skip("two_staged_split_layers_match_the_all_resident_engine") else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 4,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C1)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    // three layers on the device: the staged engine must split all three, not just the last
    let mut all = HybridEngine::load(&gpu, &set, opts(), Split::Layers(3)).expect("all-resident");
    assert_eq!(all.split_k(), 3);
    let expert_bytes = all.last_layer_expert_bytes();
    assert!(expert_bytes > 0);
    let mut staged = HybridEngine::load_with_expert_cache(
        &gpu,
        &set,
        opts(),
        Split::Layers(3),
        expert_bytes, // one expert per layer
    )
    .expect("staged expert cache");
    assert!(staged.expert_cache_active());
    assert!(
        staged.device_expert_bytes() < all.device_expert_bytes(),
        "the staged engine must upload fewer expert bytes ({} vs {})",
        staged.device_expert_bytes(),
        all.device_expert_bytes()
    );

    let tokens = [3u32, 7, 1, 9, 5, 2];
    let mut worst = 0f64;
    for (i, &t) in tokens.iter().enumerate() {
        let (ta, la) = all.step_logits(&gpu, t).expect("all-resident step");
        let (ts, ls) = staged.step_logits(&gpu, t).expect("staged step");
        assert_eq!(ta, ts, "token {i}: the greedy token");
        let err = rel_err(&ls, &la);
        worst = worst.max(err);
        assert!(
            err < TOL,
            "token {i}: the staged engine differs from the all-resident one, rel err {err:.3e}"
        );
    }
    println!(
        "staged engine: {worst:.3e} worst rel err over {} tokens",
        tokens.len()
    );
}
