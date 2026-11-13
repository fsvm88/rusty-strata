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

// covers S08-R016
/// Slice 5a: resizing the expert cache moves the placement (fewer/more experts resident per layer) and the sequence
/// continues on the new placement within the S11 tolerance. The free-VRAM figure drives the budget on this machine, so
/// the test asks for two very different reserves and checks the slot counts it reports against what it can accept.
#[test]
fn resizing_the_expert_cache_keeps_the_output() {
    let Some(gpu) = gpu_or_skip("resizing_the_expert_cache_keeps_the_output") else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 4,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C2)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    let mut all = HybridEngine::load(&gpu, &set, opts(), Split::Layers(3)).expect("all-resident");
    let expert_bytes = all.last_layer_expert_bytes();
    let mut staged = HybridEngine::load_with_expert_cache(
        &gpu,
        &set,
        opts(),
        Split::Layers(3),
        expert_bytes * 2,
    )
    .expect("expert cache");

    // the sequence so far must survive the resize (the engine replays its history into the new placement)
    let prompt = [3u32, 7, 1, 9];
    let mut all_ref = HybridEngine::load(&gpu, &set, opts(), Split::Layers(3)).expect("all-ref");
    for &t in &prompt {
        let (ta, _) = all_ref.step_logits(&gpu, t).expect("all step");
        let (ts, _) = staged.step_logits(&gpu, t).expect("staged step");
        assert_eq!(ta, ts, "prompt token {t}: greedy before the resize");
    }
    let _ = &mut all;

    // shrink hard: ask for a huge reserve, which floors the cache at one expert per layer
    let shrunk = staged.resize_expert_cache(&gpu, 1_000_000).expect("shrink");
    println!(
        "shrink: slots {} of {}, cache {} of {} MiB, free {} MiB",
        shrunk.expert_slots,
        shrunk.expert_slots_full,
        shrunk.expert_cache_mib,
        shrunk.expert_cache_full_mib,
        shrunk.vram_free_mib
    );
    assert_eq!(shrunk.expert_slots, 1, "a huge reserve floors the cache");

    // the continuation after the resize matches an all-resident engine at the same position
    let mut replay =
        HybridEngine::load(&gpu, &set, opts(), Split::Layers(3)).expect("all-resident replay");
    for &t in &prompt {
        let _ = replay.step_logits(&gpu, t).expect("replay prompt");
    }
    let token = 5u32;
    let (ta, la) = replay.step_logits(&gpu, token).expect("all continuation");
    let (ts, ls) = staged
        .step_logits(&gpu, token)
        .expect("staged continuation");
    assert_eq!(ta, ts, "the continuation's greedy token after the resize");
    let err = rel_err(&ls, &la);
    assert!(
        err < TOL,
        "the continuation after the resize differs, rel err {err:.3e}"
    );

    // grow back: no reserve at all keeps as many experts as fit
    let grown = staged.resize_expert_cache(&gpu, 0).expect("grow");
    println!(
        "grow: slots {} of {}, cache {} of {} MiB, free {} MiB",
        grown.expert_slots,
        grown.expert_slots_full,
        grown.expert_cache_mib,
        grown.expert_cache_full_mib,
        grown.vram_free_mib
    );
    assert!(
        grown.expert_slots >= shrunk.expert_slots,
        "growing must not shrink the cache ({} -> {})",
        shrunk.expert_slots,
        grown.expert_slots
    );
    // the staged engine is now at prompt + [token]; the reference must be there too
    let mut reference =
        HybridEngine::load(&gpu, &set, opts(), Split::Layers(3)).expect("all after grow");
    for &t in prompt.iter().chain(std::iter::once(&token)) {
        let _ = reference.step_logits(&gpu, t).expect("reference step");
    }
    let next = 6u32;
    let (tr, lr) = reference
        .step_logits(&gpu, next)
        .expect("reference continuation");
    let (tg, lg) = staged
        .step_logits(&gpu, next)
        .expect("staged after the grow");
    assert_eq!(tg, tr, "the greedy token after the grow");
    let err = rel_err(&lg, &lr);
    assert!(err < TOL, "after the grow, rel err {err:.3e}");
}

// covers S08-R013
/// Slice 5b: the adaptive tier counts the routed experts and swaps hot non-resident ones for cold resident ones, bounded
/// per layer, using the resize path. The output must stay the all-resident engine's within the S11 tolerance, and the
/// profile it saves must be a readable `expert_plan::Profile`.
#[test]
fn adapting_the_expert_tier_moves_the_placement_and_keeps_the_output() {
    let Some(gpu) =
        gpu_or_skip("adapting_the_expert_tier_moves_the_placement_and_keeps_the_output")
    else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 4,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C3)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: 16,
    };
    let mut all = HybridEngine::load(&gpu, &set, opts(), Split::Layers(3)).expect("all-resident");
    let expert_bytes = all.last_layer_expert_bytes();
    let mut staged = HybridEngine::load_with_expert_cache(
        &gpu,
        &set,
        opts(),
        Split::Layers(3),
        expert_bytes, // one expert per layer at the start
    )
    .expect("expert cache");

    // feed a prompt so the counts build up
    let prompt: Vec<u32> = (0..8).map(|i| (i * 3 + 1) as u32).collect();
    for &t in &prompt {
        let _ = all.step_logits(&gpu, t).expect("all step");
        let _ = staged.step_logits(&gpu, t).expect("staged step");
    }

    let adapted = staged.adapt_expert_tier(&gpu, 2).expect("adapt");
    println!(
        "adapt: {} swaps {:?}, resident {:?}",
        adapted.swaps.len(),
        adapted.swaps,
        adapted.resident
    );
    assert!(
        !adapted.swaps.is_empty(),
        "one expert per layer of eight should swap within 8 tokens"
    );
    for (layer, hot, cold) in &adapted.swaps {
        assert_ne!(hot, cold, "layer {layer}: a swap needs two experts");
    }
    // the saved profile reads back as the plan's own format
    let path =
        std::env::temp_dir().join(format!("strata-expert-profile-{}.bin", std::process::id()));
    staged.expert_profile_save(&path).expect("profile save");
    let bytes = std::fs::read(&path).expect("profile file");
    let profile = strata_engine::expert_plan::Profile::from_bytes(&bytes).expect("profile parses");
    assert_eq!(profile.n_layers, staged.split_k() as u32);
    std::fs::remove_file(&path).ok();

    // the continuation after the adaptation matches the all-resident engine
    let token = 11u32;
    let (ta, la) = all.step_logits(&gpu, token).expect("all continuation");
    let (ts, ls) = staged
        .step_logits(&gpu, token)
        .expect("staged continuation");
    assert_eq!(ta, ts, "the greedy token after the adaptation");
    let err = rel_err(&ls, &la);
    assert!(err < TOL, "after the adaptation, rel err {err:.3e}");
}

// covers S19-R114
/// The whole-model window head (S19-R114's open half): with K = N there is no CPU tail, and the window runs the device's
/// own per-token path (head included), one logits row per token. Every row must be **bit-for-bit** the per-token
/// `step_logits` row, and the engine must accept drafts on it (the server's gate is exercised by `staged_expert_cache`).
#[test]
fn a_whole_model_window_matches_the_per_token_device_path_bit_for_bit() {
    let Some(gpu) =
        gpu_or_skip("a_whole_model_window_matches_the_per_token_device_path_bit_for_bit")
    else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C4)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: 16,
    };
    // the whole model on the device: a head, no CPU tail
    let n_layer = 3;
    let mut whole = HybridEngine::load(&gpu, &set, opts(), Split::Layers(n_layer)).expect("K = N");
    assert_eq!(
        whole.split_k(),
        n_layer,
        "the whole model must be on the device"
    );
    assert!(!whole.staged_expert_cache());

    let window = [3u32, 7, 1, 9];
    let rows = whole
        .window_logits(&gpu, &window)
        .expect("whole-model window");
    let vocab = rows.len() / window.len();
    assert_eq!(rows.len(), window.len() * vocab);

    // the same tokens through the per-token path on a fresh engine
    let mut per_token =
        HybridEngine::load(&gpu, &set, opts(), Split::Layers(n_layer)).expect("K = N again");
    for (i, &t) in window.iter().enumerate() {
        let (_, want) = per_token.step_logits(&gpu, t).expect("per-token step");
        let got = &rows[i * vocab..(i + 1) * vocab];
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "window row {i} is not bit-identical to the per-token row"
        );
    }
    // and the window advanced the sequence like the per-token path did
    let (a, la) = whole.step_logits(&gpu, 5).expect("whole continuation");
    let (b, lb) = per_token
        .step_logits(&gpu, 5)
        .expect("per-token continuation");
    assert_eq!(a, b);
    assert_eq!(la, lb);
    println!(
        "whole-model window: {} rows bit-identical, continuation equal",
        window.len()
    );
}

// covers S23-R012
/// The counters (S23-R012) on the single last-layer path, exact on both ends: with no expert resident every routed
/// expert is a miss (read by the host, one expert's stored bytes each); with every expert resident every routed
/// expert is a hit and nothing is read. The counters are taken once per request, so a second take is empty.
#[test]
fn the_expert_cache_counts_every_routed_expert_as_a_hit_or_a_miss() {
    let Some(gpu) = gpu_or_skip("the_expert_cache_counts_every_routed_expert_as_a_hit_or_a_miss")
    else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C2)
    };
    let top_k = cfg.k;
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    let all = HybridEngine::load(&gpu, &set, opts(), Split::Layers(1)).expect("all-resident");
    let expert_bytes = all.last_layer_expert_bytes();
    let n_expert = all.n_expert() as u64;
    assert!(expert_bytes > 0 && n_expert > 0);
    let tokens = [3u32, 7, 1, 9, 5, 2];
    let routed = tokens.len() as u64 * top_k as u64;

    // one device layer (`K = 1`, so not staged): the last layer is the only one with a residency
    // nothing resident: all misses, the host reads each missed expert once
    let mut none = HybridEngine::load_with_expert_cache(&gpu, &set, opts(), Split::Layers(1), 0)
        .expect("empty expert cache");
    assert!(none.expert_cache_active());
    assert_eq!(
        none.take_expert_stats(),
        None,
        "nothing is counted before a token"
    );
    for &t in &tokens {
        none.step_logits(&gpu, t).expect("step");
    }
    let s = none.take_expert_stats().expect("the residency was used");
    assert_eq!(s.hits, 0);
    assert_eq!(s.misses, routed, "every routed expert of every token");
    assert_eq!(s.read_bytes, routed * expert_bytes);
    assert_eq!(none.take_expert_stats(), None, "the take clears the counts");

    // every expert resident: all hits, nothing read
    let mut full = HybridEngine::load_with_expert_cache(
        &gpu,
        &set,
        opts(),
        Split::Layers(1),
        expert_bytes * n_expert,
    )
    .expect("full expert cache");
    for &t in &tokens {
        full.step_logits(&gpu, t).expect("step");
    }
    let s = full.take_expert_stats().expect("the residency was used");
    assert_eq!(s.hits, routed);
    assert_eq!(s.misses, 0);
    assert_eq!(s.read_bytes, 0);
}

// covers S23-R012
/// Staged (ADR 0018 option 1): every device layer is a residency, so the counts cover all of them. With no expert
/// resident, three layers give three routes per token.
#[test]
fn a_staged_engine_counts_every_device_layer() {
    let Some(gpu) = gpu_or_skip("a_staged_engine_counts_every_device_layer") else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 4,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C3)
    };
    let top_k = cfg.k;
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    let all = HybridEngine::load(&gpu, &set, opts(), Split::Layers(3)).expect("all-resident");
    let expert_bytes = all.last_layer_expert_bytes();
    let mut staged = HybridEngine::load_with_expert_cache(&gpu, &set, opts(), Split::Layers(3), 0)
        .expect("staged, nothing resident");
    assert!(staged.expert_cache_active());
    let tokens = [3u32, 7, 1, 9];
    for &t in &tokens {
        staged.step_logits(&gpu, t).expect("step");
    }
    let s = staged.take_expert_stats().expect("counted");
    let routed = tokens.len() as u64 * top_k as u64 * 3;
    assert_eq!(s.hits, 0);
    assert_eq!(s.misses, routed);
    assert_eq!(
        s.read_bytes,
        routed * expert_bytes,
        "the fixture's layers share one expert shape"
    );
}

// covers S19-R101
/// The server starts a sequence that shares no prefix with the live one by `truncate_to(0)`. On a staged engine that
/// rolled back only the single-stack engine: each layer's stack kept its position, so the new sequence attended over the
/// old one. Now every stack rolls back, and the logits of the new sequence are the fresh engine's, bit for bit.
#[test]
fn a_staged_engine_starts_a_new_sequence_after_truncate_to_zero() {
    let Some(gpu) = gpu_or_skip("a_staged_engine_starts_a_new_sequence_after_truncate_to_zero")
    else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 4,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C4)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: 16,
    };
    let expert_bytes = HybridEngine::load(&gpu, &set, opts(), Split::Layers(3))
        .expect("probe")
        .last_layer_expert_bytes();
    let load = || {
        HybridEngine::load_with_expert_cache(&gpu, &set, opts(), Split::Layers(3), expert_bytes)
            .expect("staged expert cache")
    };
    let first: Vec<u32> = (0..6).map(|i| (i * 5 + 1) as u32).collect();
    let second: Vec<u32> = (0..6).map(|i| (i * 7 + 30) as u32).collect();

    let mut fresh = load();
    let mut want = Vec::new();
    for &t in &second {
        want = fresh.step_logits(&gpu, t).expect("fresh step").1;
    }

    let mut reused = load();
    for &t in &first {
        let _ = reused.step_logits(&gpu, t).expect("first sequence");
    }
    reused
        .truncate_to(0)
        .expect("roll back to the empty sequence");
    assert_eq!(reused.positions(), 0, "the sequence is empty");
    let mut got = Vec::new();
    for &t in &second {
        got = reused.step_logits(&gpu, t).expect("second sequence").1;
    }
    assert_eq!(got.len(), want.len());
    let same = got
        .iter()
        .zip(&want)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(
        same,
        "the second sequence after a rollback to zero must equal a fresh engine's logits bit for bit (rel err {:.3e})",
        rel_err(&got, &want)
    );
}

// covers S19-R106
#[test]
fn a_staged_prefix_prefill_counts_each_token_once() {
    let Some(gpu) = gpu_or_skip("a_staged_prefix_prefill_counts_each_token_once") else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C1)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    let probe = HybridEngine::load(&gpu, &set, opts, Split::Layers(2)).expect("probe");
    let bytes = probe.last_layer_expert_bytes();
    let mut staged =
        HybridEngine::load_with_expert_cache(&gpu, &set, opts, Split::Layers(2), bytes * 2)
            .expect("expert cache");
    assert!(staged.expert_cache_active());
    let tokens = [3u32, 7, 1, 9];
    staged
        .prefill_prefix(&gpu, &tokens)
        .expect("staged prefix prefill");
    assert_eq!(
        staged.positions(),
        tokens.len(),
        "the staged per-token path must not be counted twice"
    );
    assert_eq!(
        staged.history(),
        &tokens,
        "history holds each prompt token once"
    );
    // the continuation sees the same state as a step-by-step run
    let (t1, l1) = staged.step_logits(&gpu, 5).expect("continuation");
    let mut stepwise =
        HybridEngine::load_with_expert_cache(&gpu, &set, opts, Split::Layers(2), bytes * 2)
            .expect("second cache");
    let mut last = None;
    for &t in tokens.iter().chain(std::iter::once(&5)) {
        last = Some(stepwise.step_logits(&gpu, t).expect("stepwise"));
    }
    let (t2, l2) = last.unwrap();
    assert_eq!(t1, t2, "same greedy token");
    assert!(rel_err(&l1, &l2) < TOL, "same state");
}

// covers S08-R010
#[test]
fn a_cache_on_a_whole_model_split_keeps_one_layer_on_the_cpu() {
    let Some(gpu) = gpu_or_skip("a_cache_on_a_whole_model_split_keeps_one_layer_on_the_cpu") else {
        return;
    };
    let cfg = Cfg {
        family: Family::Qwen3Moe,
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_00C5)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    let mut all = HybridEngine::load(&gpu, &set, opts(), Split::Layers(3)).expect("all-resident");
    let bytes = all.last_layer_expert_bytes() * 2;
    // Split::Layers(3) would put every layer on the device; with a cache the load must keep the last one on the CPU
    let mut cached =
        HybridEngine::load_with_expert_cache(&gpu, &set, opts(), Split::Layers(3), bytes)
            .expect("a cache load must not build a tail-less staged engine");
    assert_eq!(cached.split_k(), 2, "one layer stays on the CPU");
    assert!(cached.expert_cache_active());
    for &t in &[3u32, 7, 1] {
        let (ta, la) = all.step_logits(&gpu, t).expect("all-resident");
        let (tb, lb) = cached.step_logits(&gpu, t).expect("cached");
        assert_eq!(ta, tb);
        assert!(rel_err(&lb, &la) < TOL);
    }
}
