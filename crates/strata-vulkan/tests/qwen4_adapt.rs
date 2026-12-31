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
fn mixed_layer_layouts_pack_per_class_and_preload_all_slots() {
    let kinds_a = Kinds4 {
        mix: GgmlType::Q8_0,
        exp_gu: GgmlType::Q5K,
        exp_down: GgmlType::Q6K,
        sh_gu: GgmlType::Q8_0,
        sh_down: GgmlType::Q4K,
    };
    let kinds_b = Kinds4 {
        exp_gu: GgmlType::Q6K,
        ..kinds_a
    };
    let cfg = Cfg4 {
        state: 128,
        layer_kinds: Some(vec![kinds_a, kinds_a, kinds_b, kinds_b]),
        ..Cfg4::base(73, kinds_a, GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
    let hp = &cpu.hp;
    let budget = 4u64 << 20;
    let mut vk = Qwen4Vk::open_with(&set, 64, budget, None).expect("open mixed");
    // A uniform max-stride pool would hold floor(budget / (3 Q6_K expert matrices)) slots; compact per-class
    // slots fit more (the layers 0-1 gate/up are Q5_K, 12 KB smaller per expert).
    let max_slot_bytes = 3 * (hp.n_ff_exp * hp.n_embd / 256 * 210) as u64;
    let uniform_slots = (budget / max_slot_bytes) as usize;
    assert!(
        vk.expert_slots() > uniform_slots,
        "mixed slots {} are not tighter than uniform {uniform_slots}",
        vk.expert_slots()
    );
    assert!(
        vk.expert_slots() < hp.n_layer * hp.n_expert,
        "fixture cache should be smaller than all experts"
    );
    assert!(vk.expert_cache_capacity_bytes() <= budget);
    // Preloading fills every slot of every class without evicting the experts already placed.
    let scores = vec![1u64; hp.n_layer * hp.n_expert];
    let loaded = vk.preload_hottest(&scores, usize::MAX).expect("preload");
    assert_eq!(loaded, vk.expert_slots());
    assert_eq!(vk.expert_resident_slots(), vk.expert_slots());

    // Mixed-class placement and eviction change residency only, never the logits.
    let mut full = Qwen4Vk::open_with(&set, 64, 4096 << 20, None).expect("open full");
    let prompt = [1u32, 2, 3];
    let want = full.prefill(&prompt).expect("full prefill");
    let got = vk.prefill(&prompt).expect("mixed prefill");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let d = got.iter().zip(&want).fold(0f64, |m, (x, y)| {
        m.max(f64::from((x - y).abs()) / f64::from(scale))
    });
    assert!(
        d < 1e-4,
        "mixed-class small cache differs from full: {d:.3e}"
    );
    for tok in [11u32, 27, 43] {
        let want = full.step(tok).expect("full step");
        let got = vk.step(tok).expect("mixed step");
        let d = got.iter().zip(&want).fold(0f64, |m, (x, y)| {
            m.max(f64::from((x - y).abs()) / f64::from(scale))
        });
        assert!(d < 1e-4, "mixed-class decode token {tok} differs: {d:.3e}");
    }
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

#[test]
fn host_cache_preloads_nonresident_experts_once_and_keeps_decode_working() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(77, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
    let hp = &cpu.hp;
    let mut ranked = Vec::with_capacity(hp.n_layer * hp.n_expert);
    for l in 0..hp.n_layer {
        for e in 0..hp.n_expert {
            ranked.push((l as u16, e as u16));
        }
    }
    let profile = strata_engine::expert_plan::Profile {
        n_layers: hp.n_layer as u32,
        n_expert: hp.n_expert as u32,
        slots: 0,
        ranked,
    };
    let mut vk = Qwen4Vk::open_with(&set, 64, 8 << 20, Some(&profile)).expect("open");
    if !vk.host_expert_cache_enabled() {
        return;
    }
    assert_eq!(
        vk.host_cache_bytes(),
        0,
        "device preload must not fill host RAM"
    );
    let report = vk
        .preload_host_experts(u64::MAX)
        .expect("preload host cache");
    assert!(report.experts > 0, "some experts are nonresidential");
    assert_eq!(vk.host_cache_bytes(), report.bytes);
    let again = vk.preload_host_experts(u64::MAX).expect("preload again");
    assert_eq!(
        again.experts, 0,
        "second preload must skip cached/resident experts"
    );
    let mut logits = Vec::new();
    for &t in &[3u32, 17, 41] {
        logits = vk.step(t).expect("step");
    }
    assert!(logits.iter().all(|v| v.is_finite()));
    let counts = vk.take_route_counts();
    let routed: u64 = counts.iter().sum();
    assert_eq!(routed, (3 * hp.n_layer * hp.n_expert_used) as u64);
}

// covers S19-R151
#[test]
fn a_grow_adds_the_global_prefix_not_a_layers_cold_tail() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(79, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
    let hp = &cpu.hp;
    let nexp = hp.n_expert;
    assert!(hp.n_layer >= 2 && nexp >= 3, "fixture too small");
    let vk = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open");
    // Layer 0 holds the single hottest expert; layer 1 holds a cold tail whose total is larger than layer 0's offer.
    // The grow must follow the global order (the hottest first), not the layer with the largest total.
    let mut scores = vec![0u64; hp.n_layer * nexp];
    scores[0] = 100;
    for id in 0..nexp {
        scores[nexp + id] = 10;
    }
    let (device, _) = vk.expert_residency();
    assert!(!device[0], "fixture starts without expert (0, 0)");
    let before = vk.expert_resident_slots();
    assert_eq!(vk.preload_hottest(&scores, 1).expect("grow by one"), 1);
    let (device, _) = vk.expert_residency();
    assert!(device[0], "the hottest expert is loaded first");
    assert_eq!(vk.expert_resident_slots(), before + 1);
    // The next grow takes the hottest of the rest: layer 1's experts, lowest ids first (ties by layer, then expert).
    assert_eq!(vk.preload_hottest(&scores, 2).expect("grow by two"), 2);
    let (device, _) = vk.expert_residency();
    assert!(
        device[nexp] && device[nexp + 1],
        "layer 1 ids 0 and 1 follow"
    );
    assert!(!device[nexp + 2], "only the two slots offered were filled");
    assert_eq!(vk.expert_resident_slots(), before + 3);
}

// covers S19-R012
#[test]
fn a_scores_length_mismatch_is_refused_before_any_upload() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
    let total = cpu.hp.n_layer * cpu.hp.n_expert;
    let vk = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open");
    let resident = vk.expert_resident_slots();
    let before = vk.expert_residency();
    let short = vec![1u64; total - 1];
    let err = vk
        .preload_hottest(&short, 4)
        .expect_err("a scores vector one short is a size error");
    assert!(err.to_string().contains("cells"), "{err}");
    assert_eq!(vk.expert_resident_slots(), resident, "nothing was uploaded");
    assert_eq!(vk.expert_residency(), before);
}

// covers S19-R170
#[test]
fn host_cache_staged_experts_hold_the_gguf_bytes() {
    // k-quant expert matrices, so the host cache holds raw stored bytes (the pread path)
    let kinds = Kinds4 {
        mix: GgmlType::Q8_0,
        exp_gu: GgmlType::Q5K,
        exp_down: GgmlType::Q6K,
        sh_gu: GgmlType::Q8_0,
        sh_down: GgmlType::Q4K,
    };
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(83, kinds, GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
    let hp = &cpu.hp;
    let mut ranked = Vec::with_capacity(hp.n_layer * hp.n_expert);
    for l in 0..hp.n_layer {
        for e in 0..hp.n_expert {
            ranked.push((l as u16, e as u16));
        }
    }
    let profile = strata_engine::expert_plan::Profile {
        n_layers: hp.n_layer as u32,
        n_expert: hp.n_expert as u32,
        slots: 0,
        ranked,
    };
    // a pool too small for every expert of the k-quant kinds, so some experts are left for the host cache
    let vk = Qwen4Vk::open_with(&set, 64, 1 << 20, Some(&profile)).expect("open");
    if !vk.host_expert_cache_enabled() {
        return;
    }
    let report = vk
        .preload_host_experts(u64::MAX)
        .expect("preload host cache");
    assert!(report.experts > 0, "some experts are nonresidential");
    let names = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];
    let (device, host) = vk.expert_residency();
    let mut checked = 0usize;
    for il in 0..hp.n_layer {
        let tensors: Vec<&[u8]> = names
            .iter()
            .map(|n| set.tensor_data(&format!("blk.{il}.{n}.weight")).unwrap())
            .collect();
        for id in 0..hp.n_expert {
            let flat = il * hp.n_expert + id;
            if device[flat] || !host[flat] {
                continue;
            }
            let staged = vk
                .host_expert_raw(il, id)
                .expect("a cached k-quant expert is raw");
            assert_eq!(staged.len(), 3);
            for (j, data) in tensors.iter().enumerate() {
                let per = data.len() / hp.n_expert;
                assert_eq!(
                    staged[j].as_slice(),
                    &data[id * per..(id + 1) * per],
                    "layer {il} expert {id} matrix {} differs from the GGUF",
                    names[j]
                );
            }
            checked += 1;
        }
    }
    assert_eq!(checked, report.experts, "every staged expert was compared");
}
