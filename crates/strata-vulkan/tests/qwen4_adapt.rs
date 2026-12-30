//! Qwen4 Vulkan routed-expert counters and the adaptive slot-pool pass.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use strata_gguf::GgmlType;
use strata_testkit::device::qwen4::{Cfg4, Kinds4, set_of};
use strata_vulkan::Qwen4Vk;

#[test]
fn route_counts_and_adaptive_loading() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(67, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    // 8 MiB is smaller than the 32 experts, so the adaptive pass has cold experts to bring in.
    let mut vk = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open");
    let tokens = [3u32, 17, 41, 8];
    let mut before = Vec::new();
    for &t in &tokens {
        before = vk.step(t).expect("step");
    }
    let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
    let hp = &cpu.hp;
    let counts = vk.take_route_counts();
    assert_eq!(counts.len(), hp.n_layer * hp.n_expert);
    assert_eq!(
        counts.iter().sum::<u64>(),
        (tokens.len() * hp.n_layer * hp.n_expert_used) as u64,
        "each routed use is counted once"
    );
    assert!(
        vk.take_route_counts().iter().all(|&c| c == 0),
        "take resets"
    );

    // A pass on a cache where every expert is equally hot loads nothing: no candidate is strictly hotter.
    let all = vec![1u64; hp.n_layer * hp.n_expert];
    let slots_before = vk.expert_slots();
    assert!(
        slots_before < all.len(),
        "fixture cache should be smaller than every expert"
    );
    assert_eq!(vk.adapt_from_counts(&all, 4).expect("adapt"), 0);
    // On a fresh cache free slots are filled up to the swap limit.
    let mut vk_adapt = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open adapt");
    assert_eq!(vk_adapt.adapt_from_counts(&all, 4).expect("adapt fresh"), 4);
    assert!(
        vk_adapt
            .adapt_from_counts(&all[..all.len() - 1], 4)
            .is_err()
    );

    // Adaptation changes residency only, never the result.
    let mut vk2 = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open 2");
    let mut after = Vec::new();
    for &t in &tokens {
        after = vk2.step(t).expect("step 2");
    }
    let mut adapted = Vec::new();
    for &t in &tokens {
        adapted = vk_adapt.step(t).expect("step adapted");
    }
    let scale = before.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let d = after.iter().zip(&before).fold(0f64, |m, (a, b)| {
        m.max(f64::from((a - b).abs()) / f64::from(scale))
    });
    let da = adapted.iter().zip(&after).fold(0f64, |m, (a, b)| {
        m.max(f64::from((a - b).abs()) / f64::from(scale))
    });
    assert!(d < 1e-4, "reopen changed logits: {d:.3e}");
    assert!(da < 1e-4, "adaptation changed logits: {da:.3e}");
}

#[test]
fn segment_size_option_sizes_the_slot_pool_segments() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(69, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let base = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open base");
    let slots = base.expert_slots();
    let slot_bytes = base.expert_cache_capacity_bytes() / slots as u64;
    assert!(slots > 4, "fixture cache has only {slots} slots");
    assert!(
        base.expert_segments() <= 1 || base.expert_segment_slots() == 8,
        "default segments: {} of {} slots",
        base.expert_segments(),
        base.expert_segment_slots()
    );
    // A 2-slot segment splits the pool across ceil(slots / 2) segment buffers.
    let two = Qwen4Vk::open_with_kv_segment(
        &set,
        64,
        8 << 20,
        None,
        strata_vulkan::KvKind::F32,
        Some(2 * slot_bytes),
    )
    .expect("open segments");
    assert_eq!(two.expert_slots(), slots);
    assert_eq!(two.expert_segment_slots(), 2);
    assert_eq!(two.expert_segments(), slots.div_ceil(2));
    // A segment smaller than one expert still holds one expert (never zero slots).
    let tiny =
        Qwen4Vk::open_with_kv_segment(&set, 64, 8 << 20, None, strata_vulkan::KvKind::F32, Some(1))
            .expect("open tiny segments");
    assert_eq!(tiny.expert_segment_slots(), 1);
    assert_eq!(tiny.expert_segments(), slots);
    // Segmenting changes residency only, never the logits.
    let mut a = base;
    let mut b = two;
    let mut la = Vec::new();
    let mut lb = Vec::new();
    for &t in &[3u32, 17, 41, 8] {
        la = a.step(t).expect("step base");
        lb = b.step(t).expect("step segments");
    }
    let scale = la.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let d = lb.iter().zip(&la).fold(0f64, |m, (x, y)| {
        m.max(f64::from((x - y).abs()) / f64::from(scale))
    });
    assert!(d < 1e-4, "segmenting changed logits: {d:.3e}");
}

#[test]
fn adaptive_pass_swaps_up_to_max_per_layer() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(71, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
    let hp = &cpu.hp;
    let total = hp.n_layer * hp.n_expert;
    let mut vk = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open");
    assert!(
        vk.expert_slots() >= hp.n_layer,
        "fixture cache has {} slots for {} layers",
        vk.expert_slots(),
        hp.n_layer
    );
    // Fill the cache with expert 0 of every layer, then make expert 1 of every layer hotter.
    let mut scores = vec![0u64; total];
    for il in 0..hp.n_layer {
        scores[il * hp.n_expert] = 100;
    }
    assert_eq!(
        vk.preload_hottest(&scores, usize::MAX).expect("preload"),
        hp.n_layer
    );
    let mut counts = vec![0u64; total];
    for il in 0..hp.n_layer {
        counts[il * hp.n_expert] = 1;
        counts[il * hp.n_expert + 1] = 10;
    }
    let swaps = vk.adapt_from_counts(&counts, 1).expect("adapt");
    assert_eq!(
        swaps, hp.n_layer,
        "max_swaps is per layer: one swap in each of the {} layers",
        hp.n_layer
    );
}
