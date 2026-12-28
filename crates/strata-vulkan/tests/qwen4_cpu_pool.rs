//! Qwen4 Vulkan CPU expert pool: determinism, agreement with the device path and counters.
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
fn cpu_pool_is_deterministic_counted_and_close_to_the_device_path() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(71, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let tokens = [5u32, 12, 33, 64];

    let mut off = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open off");
    let mut want = Vec::new();
    for &t in &tokens {
        want = off.step(t).expect("step off");
    }
    assert_eq!(off.cpu_pool_counts(), Default::default());

    let mut on = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open on");
    on.enable_cpu_experts(2).expect("enable cpu pool");
    let mut got = Vec::new();
    for &t in &tokens {
        got = on.step(t).expect("step on");
    }
    // The CPU and device kernels differ in summation/dequant path, so agreement is numerical, not bitwise.
    let d = rel(&got, &want);
    assert!(d < 1e-2, "CPU pool diverged from the device path: {d:.3e}");

    let hp = &strata_engine::model4::Qwen4Exp::load(&set).unwrap().hp;
    let c = on.cpu_pool_counts();
    assert_eq!(c.layers, (tokens.len() * hp.n_layer) as u64);
    assert_eq!(
        c.routed,
        (tokens.len() * hp.n_layer * hp.n_expert_used) as u64
    );
    assert_eq!(c.taken, (tokens.len() * hp.n_layer * 2) as u64);
    assert_eq!(
        c.left_to_device(),
        (tokens.len() * hp.n_layer * (hp.n_expert_used - 2)) as u64
    );
    // The CPU-computed experts are still counted as routed uses.
    let counts = on.take_route_counts();
    assert_eq!(
        counts.iter().sum::<u64>(),
        (tokens.len() * hp.n_layer * hp.n_expert_used) as u64
    );

    // A fresh engine with the same pool gives identical bits (the pool splits by slot, never by timing).
    let mut fresh = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open fresh");
    fresh.set_cpu_experts(2).expect("set pool");
    let mut fresh_out = Vec::new();
    for &t in &tokens {
        fresh_out = fresh.step(t).expect("fresh step");
    }
    assert_eq!(got, fresh_out, "CPU pool is not deterministic");

    // Turning the pool off restores the device path for the next tokens and stops the counters.
    let mut off2 = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open off2");
    let mut on2 = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open on2");
    on2.enable_cpu_experts(2).expect("enable on2");
    for &t in &tokens[..2] {
        on2.step(t).expect("on2 step 1");
        off2.step(t).expect("off2 step 1");
    }
    let c_before = on2.cpu_pool_counts();
    on2.set_cpu_experts(0).expect("disable pool");
    let back = on2.step(tokens[2]).expect("on2 step 2");
    let want_one = off2.step(tokens[2]).expect("off2 step 2");
    let d = rel(&back, &want_one);
    assert!(d < 1e-2, "disabling the pool kept a CPU path: {d:.3e}");
    assert_eq!(
        on2.cpu_pool_counts(),
        c_before,
        "disabled pool still counted"
    );
    // A fresh engine that enables and immediately disables is back to exact device bits.
    let mut off3 = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open off3");
    let mut on3 = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open on3");
    on3.enable_cpu_experts(2).expect("enable on3");
    on3.set_cpu_experts(0).expect("disable on3");
    let a = off3.step(tokens[0]).expect("off3 step");
    let b = on3.step(tokens[0]).expect("on3 step");
    assert_eq!(a, b, "a disabled pool changed the device bits");
    assert_eq!(on3.cpu_pool_counts(), Default::default());
}

#[test]
fn prefill_stays_on_the_device_with_the_pool_on() {
    let cfg = Cfg4 {
        state: 128,
        ..Cfg4::base(73, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let mut vk = Qwen4Vk::open_with(&set, 64, 8 << 20, None).expect("open");
    vk.enable_cpu_experts(2).expect("enable");
    let logits = vk.prefill(&[1, 2, 3]).expect("prefill");
    let c = vk.cpu_pool_counts();
    assert_eq!(c.layers, 0, "prefill must not run the decode CPU pool");
    assert_eq!(c.taken, 0);
    assert_eq!(logits.len(), cfg.vocab);
    let _ = vk.step(4).expect("step");
    assert!(
        vk.cpu_pool_counts().layers > 0,
        "decode should use the pool"
    );
}
