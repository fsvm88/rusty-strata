//! A small expert cache (misses staged and overlapped with resident experts) must match a full-cache engine on the
//! same tokens, for decode and chunked prefill.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use strata_gguf::GgmlType;
use strata_testkit::device::qwen4::{Cfg4, Kinds4, set_of};
use strata_vulkan::Qwen4Vk;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max(f64::from((x - y).abs()) / f64::from(scale))
    })
}

#[test]
fn small_cache_decode_and_prefill_match_full_cache() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(79, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let mut full = Qwen4Vk::open_with(&set, 64, 4096 << 20, None).expect("open full");
    // Slots hold only a fraction of the experts, so every token mixes resident and missing experts.
    let mut small = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open small");
    assert!(small.expert_slots() > 2 && small.expert_slots() < 8 * 4);

    let prompt = [1u32, 2, 3];
    let want = full.prefill(&prompt).expect("full prefill");
    let got = small.prefill(&prompt).expect("small prefill");
    let d = rel(&got, &want);
    assert!(d < 1e-4, "small-cache prefill differs from full: {d:.3e}");

    for tok in [12u32, 25, 33, 41, 58] {
        let want = full.step(tok).expect("full step");
        let got = small.step(tok).expect("small step");
        let d = rel(&got, &want);
        assert!(d < 1e-4, "small-cache decode token {tok} differs: {d:.3e}");
    }
    let stats = small.take_expert_stats();
    assert!(
        stats.hits > 0 && stats.misses > 0,
        "fixture did not mix residency: {stats:?}"
    );
}

#[test]
fn small_cache_quant_chunk_prefill_overlap_matches_full_cache() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(
            53,
            Kinds4 {
                mix: GgmlType::Q8_0,
                exp_gu: GgmlType::Q5K,
                exp_down: GgmlType::Q6K,
                sh_gu: GgmlType::Q8_0,
                sh_down: GgmlType::Q4K,
            },
            GgmlType::Bf16,
        )
    };
    let set = set_of(&cfg);
    let mut full = Qwen4Vk::open_with(&set, 64, 4096 << 20, None).expect("open full");
    let mut small = Qwen4Vk::open_with(&set, 64, 2 << 20, None).expect("open small");
    assert!(small.expert_slots() > 8 && small.expert_slots() < 32);
    let _ = full.step(7).expect("full step");
    let _ = small.step(7).expect("small step");
    let prompt = [7u32, 1, 2, 3, 4, 5, 6, 8];
    let want = full.prefill(&prompt).expect("full prefill");
    let got = small.prefill(&prompt).expect("small prefill");
    let d = rel(&got, &want);
    eprintln!("small-cache quant chunk prefill vs full: {d:.3e}");
    assert!(
        d < 1e-4,
        "small-cache quant chunk prefill differs from full: {d:.3e}"
    );
    let stats = small.take_expert_stats();
    assert!(
        stats.hits > 0 && stats.misses > 0,
        "fixture did not mix residency during prefill: {stats:?}"
    );
}
