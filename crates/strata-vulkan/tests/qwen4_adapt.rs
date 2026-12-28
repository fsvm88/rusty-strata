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
