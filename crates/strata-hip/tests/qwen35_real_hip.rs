//! The real Qwen3.8-35B-A3B-Distill Q6_K file (492 MB) on the HIP backend, whole model on the device. Hand-run.
#![allow(missing_docs)]

mod common;
use common::argmax;
use strata_engine::attention::KvFormat;
use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::model35::{HipQwen35, plan_split};

// covers S11-R013
#[test]
#[ignore = "real file + HIP device; hand-run"]
fn the_real_qwen35_file_runs_whole_on_hip() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN35") else {
        eprintln!("SKIP: STRATA_REAL_QWEN35 is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let split = plan_split(&set, 64, budget_mib << 20, KvFormat::F32).expect("a layer fits");
    let mut st = cpu.new_state();
    // `STRATA_REAL_FAST=1`: the native Q8_1 kernels the server uses. The Ternary Bonsai PQ2_0/PTQ1_0 packings have no
    // exact kernel, so they only run this way (within the tolerance below, not bit for bit).
    let hip = Hip::open().expect("hip");
    hip.set_fast_matvec(std::env::var_os("STRATA_REAL_FAST").is_some_and(|v| v == "1"));
    let mut model = HipQwen35::load_split(hip, &set, 64, split).expect("hip model");
    eprintln!(
        "HIP qwen35 plan: {} of {} layers under {budget_mib} MiB",
        model.device_layers(),
        model.total_layers()
    );
    let prompt = [760u32, 6511, 314, 9338, 369];
    let (mut worst, mut top1) = (0f64, 0usize);
    for (pos, &tok) in prompt.iter().enumerate() {
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let mut row = 0f64;
        for (&g, &w) in got.iter().zip(&want) {
            row = row.max(f64::from((g - w).abs() / scale));
        }
        worst = worst.max(row);
        let (a, b) = (argmax(&got), argmax(&want));
        if a != b {
            top1 += 1;
        }
        eprintln!("token {pos} (id {tok}): worst relative {row:e}, top-1 HIP {a} CPU {b}");
    }
    eprintln!("HIP qwen35 real: worst relative {worst:e}, top-1 mismatches {top1}");
    assert_eq!(top1, 0, "top-1 must agree");
    assert!(worst < 1e-1, "worst {worst:e} over 0.1");
}

// covers S19-R107 (token-batched prompt reading on HIP, recurrent model)
#[test]
#[ignore = "real file + HIP device; hand-run"]
fn the_real_qwen35_file_prompt_rate_by_chunk() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN35") else {
        eprintln!("SKIP: STRATA_REAL_QWEN35 is not set");
        return;
    };
    let set = strata_gguf::GgufSet::open(std::path::Path::new(&path)).expect("open");
    let hip = strata_hip::Hip::open().expect("HIP");
    hip.set_fast_matvec(std::env::var_os("STRATA_REAL_FAST").is_some_and(|v| v == "1"));
    let split =
        strata_hip::model35::plan_split(&set, 256, 13000 << 20, KvFormat::F32).expect("split");
    let mut m = strata_hip::model35::HipQwen35::load_split(hip, &set, 256, split).expect("model");
    let prompt: Vec<u32> = (0..64u32).map(|i| 100 + (i * 37) % 5000).collect();
    let t = std::time::Instant::now();
    for &tok in &prompt {
        m.forward(tok).expect("forward");
    }
    let one = t.elapsed();
    m.reset().unwrap();
    let t = std::time::Instant::now();
    m.prefill(&prompt).expect("prefill");
    let chunked = t.elapsed();
    eprintln!(
        "qwen35moe {split} of 40 layers: one token at a time {:.1} ms/token, prefill chunks {:.1} ms/token",
        one.as_secs_f64() * 1000.0 / 64.0,
        chunked.as_secs_f64() * 1000.0 / 64.0
    );
}

fn vram_used_mib() -> u64 {
    std::fs::read_to_string("/sys/class/drm/card1/device/mem_info_vram_used")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(0, |b| b >> 20)
}

/// Where the footprint of a whole-model load goes: the planner's estimate (found by bisecting the budget at which
/// `plan_split` keeps every layer), the bytes `live_device_bytes` counts after the load, after a prefill chunk and
/// after decode steps, against the card's own VRAM reading. Hand-run: `STRATA_REAL_QWEN35=<file> STRATA_FOOT_CTX=131072
/// STRATA_FOOT_KV=int8 STRATA_REAL_FAST=1 cargo test -p strata-hip --features hip --test qwen35_real_hip footprint -- --ignored --nocapture`.
#[test]
#[ignore = "real file + HIP device; hand-run"]
fn the_footprint_breakdown_of_a_whole_model_load() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN35") else {
        eprintln!("SKIP: STRATA_REAL_QWEN35 is not set");
        return;
    };
    let ctx: usize = std::env::var("STRATA_FOOT_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(131_072);
    let kv = strata_reference::kv::KvFormat::parse(
        &std::env::var("STRATA_FOOT_KV").unwrap_or_else(|_| "int8".into()),
    )
    .expect("kv");
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let n_layer = Qwen35Moe::load(&set).expect("cpu").hp.n_layer;
    // the smallest budget (MiB) at which every layer stays: the planner's own estimate
    let (mut lo, mut hi) = (1u64, 65_536u64);
    while lo < hi {
        let mid = (lo + hi) / 2;
        match plan_split(&set, ctx, mid << 20, kv) {
            Ok(n) if n == n_layer => hi = mid,
            _ => lo = mid + 1,
        }
    }
    eprintln!("planner estimate for {n_layer} layers at {ctx} cells, {kv:?}: {lo} MiB");
    let card_idle = vram_used_mib();
    let hip = Hip::open().expect("hip");
    hip.set_fast_matvec(std::env::var_os("STRATA_REAL_FAST").is_some_and(|v| v == "1"));
    let (kf, vf) = strata_hip::format_codes(kv);
    hip.set_kv_format(kf, vf);
    let live0 = strata_hip::live_device_bytes();
    let card_ctx = vram_used_mib();
    let mut m = HipQwen35::load_split(hip, &set, ctx, n_layer).expect("load");
    let mib = |b: u64| b >> 20;
    let live1 = strata_hip::live_device_bytes() - live0;
    let card1 = vram_used_mib();
    eprintln!(
        "after load:    live {} MiB, card +{} MiB (HIP context itself +{} MiB before the load)",
        mib(live1),
        card1 - card_ctx,
        card_ctx - card_idle
    );
    let prompt: Vec<u32> = (0..512u32).map(|i| 100 + (i * 37) % 5000).collect();
    m.prefill_h(&prompt).expect("prefill");
    let live2 = strata_hip::live_device_bytes() - live0;
    eprintln!(
        "after 512 prefill: live {} MiB, card +{} MiB",
        mib(live2),
        vram_used_mib() - card_ctx
    );
    for &t in &prompt[..32] {
        m.forward(t).expect("forward");
    }
    let live3 = strata_hip::live_device_bytes() - live0;
    eprintln!(
        "after 32 decode:   live {} MiB, card +{} MiB",
        mib(live3),
        vram_used_mib() - card_ctx
    );
    eprintln!(
        "SUMMARY plan {lo} | live(load) {} | live(end) {} | card(end, minus HIP ctx) {} MiB",
        mib(live1),
        mib(live3),
        vram_used_mib() - card_ctx
    );
}
