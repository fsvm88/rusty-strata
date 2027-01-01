//! The native Vulkan Qwen4 engine behind the server (`VulkanBackedEngine`) on a synthetic `qwen4exp` file.
#![cfg(feature = "vulkan")]
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::generation::{PROMPT, request_greedy};
use common::meta::byte_tokenizer_meta;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, EngineError};
use strata_server::vulkan::{VulkanBackedEngine, VulkanOptions};

fn synthetic_qwen4(dir: &Path) -> PathBuf {
    let cfg = strata_testkit::device::qwen4::Cfg4 {
        state: 128,
        vocab: 256,
        extra_meta: byte_tokenizer_meta(),
        ..strata_testkit::device::qwen4::Cfg4::base(
            7,
            strata_testkit::device::qwen4::Kinds4 {
                mix: strata_gguf::GgmlType::Q8_0,
                exp_gu: strata_gguf::GgmlType::Q5K,
                exp_down: strata_gguf::GgmlType::Q6K,
                sh_gu: strata_gguf::GgmlType::Q8_0,
                sh_down: strata_gguf::GgmlType::Q4K,
            },
            strata_gguf::GgmlType::Bf16,
        )
    };
    let path = dir.join("synthetic-qwen4exp.gguf");
    std::fs::write(&path, strata_testkit::device::qwen4::write(&cfg)).unwrap();
    path
}

// covers S19-R095
#[test]
fn qwen4exp_vulkan_engine_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let vk: Arc<dyn Engine> =
        Arc::new(VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap());
    assert_eq!(vk.load_info().unwrap().arch, "qwen4exp");
    assert_eq!(vk.load_info().unwrap().device, "vulkan");
    // greeting prompt (byte tokenizer: ids are bytes)
    let req = request_greedy(PROMPT.to_vec(), 8);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        let st = e
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let _ = &req;
    let (want, wst) = run(cpu.as_ref());
    let (got, gst) = run(vk.as_ref());
    eprintln!(
        "cpu {want:?} finish {:?}; vk {got:?} finish {:?}",
        wst.finish, gst.finish
    );
    assert_eq!(want.len(), got.len());
    assert_eq!(got, want, "Vulkan qwen4exp greedy ids vs CPU");
}

// covers S19-R012
#[test]
fn qwen4exp_vulkan_context_overflow_is_the_typed_context_full_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let cancel = AtomicBool::new(false);
    // a prompt filling the context is refused before the device runs
    let vk = VulkanBackedEngine::open(&path, "m", 4, VulkanOptions::default(), &[]).unwrap();
    let req = request_greedy(vec![1, 2, 3, 4, 5], 2);
    let err = vk
        .generate(&req, &cancel, &mut |_| {})
        .expect_err("prompt over the context");
    assert!(
        matches!(err, EngineError::ContextFull { pos: 5, max: 4 }),
        "{err:?}"
    );
    drop(vk);
    // a prompt that fits, then a reply past the context: the Vulkan error is mapped to ContextFull
    let vk = VulkanBackedEngine::open(&path, "m", 8, VulkanOptions::default(), &[]).unwrap();
    let req = request_greedy(vec![1, 2, 3, 4], 20);
    let err = vk
        .generate(&req, &cancel, &mut |_| {})
        .expect_err("generation past the context");
    assert!(
        matches!(err, EngineError::ContextFull { pos: 8, max: 8 }),
        "{err:?}"
    );
}

#[test]
fn lazy_vulkan_qwen4_opens_unloaded_and_loads_on_demand() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let marker = dir.path().join("hook-ran");
    let hook = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        format!("echo x >> {}", marker.display()),
    ];
    let vk =
        VulkanBackedEngine::open_lazy(&path, "m", 32, VulkanOptions::default(), &hook).unwrap();
    assert!(!vk.is_loaded());
    assert!(vk.load_info().is_none());
    assert!(vk.describe().contains("not loaded"), "{}", vk.describe());
    assert!(!marker.exists(), "before_load ran at lazy open");
    vk.load().unwrap();
    assert!(vk.is_loaded());
    assert!(vk.load_info().is_some());
    let runs = std::fs::read_to_string(&marker)
        .unwrap_or_default()
        .lines()
        .count();
    assert_eq!(runs, 1, "the hook ran {runs} times");
    let text = vk.describe();
    assert!(text.contains("layers on the device"), "{text}");
}

// covers S08-R016, S19-R156
#[test]
fn qwen4exp_vulkan_expert_cache_resizes_and_keeps_the_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let options = VulkanOptions {
        expert_cache_mib: Some(4),
        vram_governor: true,
        vram_reserve_mib: 0,
        ..VulkanOptions::default()
    };
    let vk = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
    assert!(vk.governs_vram());
    let req = request_greedy(PROMPT.to_vec(), 6);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        e.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        out
    };
    let want = run(cpu.as_ref());
    assert_eq!(run(&vk), want);
    let before = vk.load_info().unwrap();
    assert_eq!(before.device, "vulkan");
    // a huge reserve shrinks the slot pool by whole segments, and generation still matches.
    let shrunk = vk.resize_expert_cache(Some(1_000_000)).expect("shrink");
    eprintln!("shrink: {shrunk}");
    assert_eq!(shrunk["in_place"], true);
    assert!(shrunk.get("freed_mib").is_some());
    assert_eq!(run(&vk), want);
    // a zero reserve grows it back into the ceiling/total slots.
    let grown = vk.resize_expert_cache(Some(0)).expect("grow");
    eprintln!("grow: {grown}");
    assert_eq!(grown["in_place"], true);
    assert_eq!(run(&vk), want);
    // the governor tick runs between requests without breaking anything.
    vk.governor_tick();
    assert_eq!(run(&vk), want);
}

// covers S19-R152
#[test]
fn a_shrink_stages_the_demoted_experts_into_the_host_cache() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let options = VulkanOptions {
        expert_cache_mib: Some(4),
        vram_governor: true,
        vram_reserve_mib: 0,
        ..VulkanOptions::default()
    };
    let vk = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
    // grow the pool to its ceiling, then route a request so the pool holds experts to demote
    let grown = vk.resize_expert_cache(Some(0)).expect("grow");
    assert_eq!(grown["in_place"], true);
    let req = request_greedy(PROMPT.to_vec(), 4);
    vk.generate(&req, &AtomicBool::new(false), &mut |_| {})
        .expect("generate");
    let (device_before, _) = vk
        .expert_cache_residency()
        .expect("a qwen4exp model is loaded");
    let demoted: Vec<usize> = device_before
        .iter()
        .enumerate()
        .filter_map(|(flat, &resident)| resident.then_some(flat))
        .collect();
    assert!(!demoted.is_empty(), "the request made experts resident");
    // a huge reserve shrinks the pool to its floor; the experts it lets go must be staged before the next request
    let shrunk = vk.resize_expert_cache(Some(1_000_000)).expect("shrink");
    assert!(shrunk["freed_mib"].as_u64().is_some());
    let (device, host) = vk.expert_cache_residency().unwrap();
    let kept = device.iter().filter(|&&d| d).count();
    assert!(
        kept < demoted.len(),
        "the shrink demoted experts: {kept} kept of {}",
        demoted.len()
    );
    for (flat, &resident) in device.iter().enumerate() {
        if !resident {
            assert!(
                host[flat],
                "expert {flat} is off the device but not in the host cache"
            );
        }
    }
}

// covers S19-R158
#[test]
fn a_governor_tick_shrinks_the_pool_below_the_reserve() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let options = VulkanOptions {
        expert_cache_mib: Some(4),
        vram_governor: true,
        vram_reserve_mib: 0,
        ..VulkanOptions::default()
    };
    let vk = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
    assert!(vk.governs_vram());
    vk.resize_expert_cache(Some(0)).expect("grow");
    // generate once so the pool holds experts the governor can take back
    let req = request_greedy(PROMPT.to_vec(), 4);
    let mut out = Vec::new();
    vk.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
        .expect("generate");
    let mut want = Vec::new();
    cpu.generate(&req, &AtomicBool::new(false), &mut |t| want.push(t))
        .expect("cpu generate");
    assert_eq!(out, want);
    let (device, _) = vk.expert_cache_residency().unwrap();
    let resident_before = device.iter().filter(|&&d| d).count();
    assert!(
        resident_before > 0,
        "the pool holds experts before the tick"
    );
    let resizes = vk.governor_resizes();
    // the card now holds less free than the reserve: the tick must shrink the pool, at once and without a dwell
    vk.set_governor_reserve_unapplied_mib(1 << 30);
    vk.governor_tick();
    let (device, _) = vk.expert_cache_residency().unwrap();
    let resident_after = device.iter().filter(|&&d| d).count();
    assert!(
        resident_after < resident_before,
        "the tick shrank the pool: {resident_after} resident, {resident_before} before"
    );
    assert_eq!(
        vk.governor_resizes(),
        resizes + 1,
        "the applied resize is counted"
    );
}

// covers S19-R159
#[test]
fn a_shortfall_during_a_request_shrinks_the_pool_and_keeps_the_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let cpu: Arc<dyn Engine> = Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap());
    let options = VulkanOptions {
        expert_cache_mib: Some(4),
        vram_governor: true,
        vram_reserve_mib: 0,
        ..VulkanOptions::default()
    };
    let vk = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
    vk.set_pass_guard_interval(std::time::Duration::ZERO);
    vk.resize_expert_cache(Some(0)).expect("grow");
    let req = request_greedy(PROMPT.to_vec(), 8);
    let mut want = Vec::new();
    cpu.generate(&req, &AtomicBool::new(false), &mut |t| want.push(t))
        .expect("cpu generate");
    let mut out = Vec::new();
    // warm the pool, so that there is something to give back
    vk.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
        .expect("generate");
    let (device, _) = vk.expert_cache_residency().unwrap();
    let before = device.iter().filter(|&&d| d).count();
    let resizes = vk.governor_resizes();
    out.clear();
    // the card runs short of the reserve after the first token of the reply
    vk.generate(&req, &AtomicBool::new(false), &mut |t| {
        out.push(t);
        vk.set_governor_reserve_unapplied_mib(1 << 30);
    })
    .expect("generate");
    assert_eq!(out, want, "the shrink keeps the text");
    assert!(
        vk.governor_resizes() > resizes,
        "the request's own pass boundaries shrank the pool"
    );
    let (device, _) = vk.expert_cache_residency().unwrap();
    let after = device.iter().filter(|&&d| d).count();
    assert!(after < before, "{after} resident, {before} before");
}

#[test]
fn qwen4exp_vulkan_lookup_drafts_keep_the_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let req = request_greedy(PROMPT.to_vec(), 10);
    let run = |spec_draft: usize| {
        let options = VulkanOptions {
            spec_draft,
            ..VulkanOptions::default()
        };
        let engine = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
        let mut out = Vec::new();
        let stats = engine
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, stats)
    };
    let (plain, _) = run(0);
    let (drafted, stats) = run(3);
    assert_eq!(drafted, plain, "lookup drafts changed the text");
    assert!(stats.steps.layers_on_device.unwrap_or(0) > 0);
}

#[test]
fn qwen4exp_vulkan_mtp_drafts_keep_the_text() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = strata_testkit::device::qwen4::Cfg4 {
        state: 128,
        vocab: 256,
        mtp: true,
        extra_meta: byte_tokenizer_meta(),
        ..strata_testkit::device::qwen4::Cfg4::base(
            7,
            strata_testkit::device::qwen4::Kinds4 {
                mix: strata_gguf::GgmlType::Q8_0,
                exp_gu: strata_gguf::GgmlType::Q5K,
                exp_down: strata_gguf::GgmlType::Q6K,
                sh_gu: strata_gguf::GgmlType::Q8_0,
                sh_down: strata_gguf::GgmlType::Q4K,
            },
            strata_gguf::GgmlType::Bf16,
        )
    };
    let path = dir.path().join("synthetic-qwen4exp-mtp.gguf");
    std::fs::write(&path, strata_testkit::device::qwen4::write(&cfg)).unwrap();
    let req = request_greedy(PROMPT.to_vec(), 8);
    let run = |spec_draft: usize| {
        let options = VulkanOptions {
            spec_draft,
            ..VulkanOptions::default()
        };
        let engine = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
        let mut out = Vec::new();
        let stats = engine
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, stats)
    };
    let (plain, _) = run(0);
    let (drafted, stats) = run(3);
    assert_eq!(drafted, plain, "MTP drafts changed the text");
    let _ = stats;
}

#[test]
fn qwen4exp_vulkan_repeats_reuse_the_prompt_session() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let vk = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    let run = |req: &strata_server::engine::GenRequest| {
        let mut out = Vec::new();
        let st = vk
            .generate(req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let first = request_greedy(PROMPT.to_vec(), 3);
    let (a, s1) = run(&first);
    assert_eq!(s1.cached_tokens, 0);
    let second = request_greedy(PROMPT.to_vec(), 3);
    let (b, s2) = run(&second);
    assert_eq!(a, b, "an identical prompt gives the identical reply");
    assert_eq!(
        s2.cached_tokens,
        PROMPT.len(),
        "the end-of-prompt session is restored"
    );
}

#[test]
fn qwen4exp_vulkan_slots_save_restore_and_resave_identically() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let file = dir.path().join("slot.bin");
    let a = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    let req = request_greedy(PROMPT.to_vec(), 4);
    let mut tokens = Vec::new();
    a.generate(&req, &AtomicBool::new(false), &mut |t| tokens.push(t))
        .expect("generate");
    let saved = a.slot_save(&file).expect("slot_save");
    let fed = PROMPT.len() + tokens.len() - 1;
    assert_eq!(saved.tokens, fed);
    let bytes = std::fs::read(&file).unwrap();
    let set = strata_gguf::GgufSet::open(&path).unwrap();
    let decoded =
        strata_engine::slotfile::Slot::decode(&bytes, &set.model_id().to_string()).unwrap();
    let mut want_ids = PROMPT.to_vec();
    want_ids.extend(&tokens[..tokens.len() - 1]);
    assert_eq!(decoded.ids, want_ids);
    assert_eq!(decoded.logits.len(), 256);
    // a fresh engine takes the file; the restored prefix serves the same reply, and resaves the same bytes
    let b = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
    let restored = b.slot_restore(&file).expect("slot_restore");
    assert_eq!(restored.tokens, fed);
    assert_eq!(restored.bytes, bytes.len() as u64);
    let again = request_greedy(PROMPT.to_vec(), 4);
    let mut tokens2 = Vec::new();
    let st = b
        .generate(&again, &AtomicBool::new(false), &mut |t| tokens2.push(t))
        .expect("generate restored");
    assert_eq!(tokens2, tokens);
    let _ = st;
    b.slot_save(&file).expect("resave");
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
}

#[test]
fn qwen4exp_vulkan_f16_kv_matches_the_cpu_engine_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = strata_testkit::device::qwen4::Cfg4 {
        state: 128,
        vocab: 256,
        extra_meta: byte_tokenizer_meta(),
        ..strata_testkit::device::qwen4::Cfg4::base(
            7,
            strata_testkit::device::qwen4::Kinds4::a(),
            strata_gguf::GgmlType::Bf16,
        )
    };
    let path = dir.path().join("synthetic-qwen4exp-f16.gguf");
    std::fs::write(&path, strata_testkit::device::qwen4::write(&cfg)).unwrap();
    let req = request_greedy(PROMPT.to_vec(), 5);
    let run = |e: &dyn Engine| {
        let mut out = Vec::new();
        e.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        out
    };
    // Compare each format with the CPU engine in the same KV format (the synthetic model is sensitive to KV rounding,
    // so different formats can route to different experts after a few tokens).
    let set = strata_gguf::GgufSet::open(&path).unwrap();
    let model = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
    let expected = |fmt: strata_engine::attention::KvFormat| {
        let mut st = model.new_state_with(fmt);
        let mut last = None;
        for &t in &PROMPT {
            last = Some(model.forward(&mut st, t, None).unwrap());
        }
        let mut out = Vec::new();
        for _ in 0..5 {
            let logits = last.take().unwrap();
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            out.push(next);
            last = Some(model.forward(&mut st, next, None).unwrap());
        }
        out
    };
    for (kind, fmt) in [
        (
            strata_vulkan::KvKind::F16,
            strata_engine::attention::KvFormat::F16,
        ),
        (
            strata_vulkan::KvKind::Int8,
            strata_engine::attention::KvFormat::Int8,
        ),
        (
            strata_vulkan::KvKind::Q4,
            strata_engine::attention::KvFormat::Q4,
        ),
        (
            strata_vulkan::KvKind::K8V4,
            strata_engine::attention::KvFormat::K8V4,
        ),
    ] {
        let options = VulkanOptions {
            kv: kind,
            ..VulkanOptions::default()
        };
        let vk: Arc<dyn Engine> =
            Arc::new(VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap());
        let got = run(vk.as_ref());
        assert_eq!(
            got,
            expected(fmt),
            "{kind:?} KV Vulkan tokens vs CPU same-format"
        );
    }
}

#[test]
fn qwen4exp_vulkan_route_counts_adaptive_pass_and_profile_save() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let profile_path = dir.path().join("learned.strp");
    let options = VulkanOptions {
        expert_cache_mib: Some(2),
        expert_adapt_every: Some(1),
        expert_adapt_max_swaps: 8,
        expert_profile_save: Some(profile_path.clone()),
        expert_segment_mib: Some(64),
        ..VulkanOptions::default()
    };
    let vk = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
    let req = request_greedy(PROMPT.to_vec(), 4);
    let run = || {
        let mut out = Vec::new();
        let st = vk
            .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, st)
    };
    let (a, _s1) = run();
    let counts = vk.expert_counts();
    assert_eq!(counts.len(), 4);
    assert_eq!(counts[0].len(), 8);
    let total: u64 = counts.iter().flatten().sum();
    assert!(total > 0, "no routed expert uses were counted");
    // The next request starts with an adaptive pass (the counts are already due) and keeps the same text.
    let (b, _s2) = run();
    assert_eq!(a, b, "adaptive pass changed the reply");
    let folded_total: u64 = vk.expert_counts().iter().flatten().sum();
    eprintln!(
        "expert counts total {total} -> {folded_total}, adaptive swaps {}",
        vk.expert_swaps_total()
    );
    // Unload folds the counters and writes the learned profile and lifetime counts.
    assert!(vk.unload());
    let bytes = std::fs::read(&profile_path).expect("profile written on unload");
    let profile = strata_engine::expert_plan::Profile::from_bytes(&bytes).expect("valid profile");
    assert_eq!((profile.n_layers, profile.n_expert), (4, 8));
    assert!(!profile.ranked.is_empty());
    let mut counts_file = profile_path.as_os_str().to_owned();
    counts_file.push(".counts");
    let cbytes = std::fs::read(&counts_file).expect("counts written on unload");
    let (l, e, lifetime) =
        strata_engine::expert_plan::counts_from_bytes(&cbytes).expect("valid counts");
    assert_eq!((l, e), (4, 8));
    assert!(
        lifetime.iter().sum::<u64>() > total,
        "lifetime counts include both requests: {} > {total} (decayed current {folded_total})",
        lifetime.iter().sum::<u64>()
    );
    // A fresh engine seeds its lifetime totals from the counts file.
    let options = VulkanOptions {
        expert_cache_mib: Some(2),
        expert_profile_save: Some(profile_path),
        expert_segment_mib: Some(64),
        ..VulkanOptions::default()
    };
    let vk2 = VulkanBackedEngine::open(&path, "m", 64, options, &[]).unwrap();
    let mut out2 = Vec::new();
    vk2.generate(&req, &AtomicBool::new(false), &mut |t| out2.push(t))
        .expect("generate");
    assert_eq!(out2, a);
}

#[test]
fn qwen4exp_vulkan_cpu_pool_counters_and_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let req = request_greedy(PROMPT.to_vec(), 4);
    let run = |pool: usize| {
        let vk = VulkanBackedEngine::open(
            &path,
            "m",
            64,
            VulkanOptions {
                expert_cache_mib: Some(4),
                ..VulkanOptions::default()
            },
            &[],
        )
        .unwrap();
        vk.set_cpu_experts(pool).unwrap();
        let mut out = Vec::new();
        vk.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate");
        (out, vk.cpu_pool_counts())
    };
    let (off_tokens, off_counts) = run(0);
    assert_eq!(off_counts, Default::default());
    let (on_tokens, on_counts) = run(2);
    assert!(on_counts.layers > 0, "CPU pool did not run");
    assert_eq!(on_counts.routed % on_counts.layers, 0);
    let used = on_counts.routed / on_counts.layers;
    assert!(used >= 2, "fixture routes fewer than 2 experts: {used}");
    assert_eq!(on_counts.taken, on_counts.layers * 2);
    assert_eq!(on_counts.left_to_device(), on_counts.layers * (used - 2));
    assert_eq!(on_tokens, off_tokens, "CPU pool changed the greedy tokens");
    // Without STRATA_CPU_EXPERTS set, the Vulkan server's default leaves the synchronous host pool off (it is slower
    // than the device engine at this decode speed).
    if strata_gguf::switch::number::<usize>("STRATA_CPU_EXPERTS").is_none() {
        let vk = VulkanBackedEngine::open(
            &path,
            "m",
            64,
            VulkanOptions {
                expert_cache_mib: Some(4),
                ..VulkanOptions::default()
            },
            &[],
        )
        .unwrap();
        let mut out = Vec::new();
        vk.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .expect("generate auto");
        assert_eq!(
            vk.cpu_pool_counts(),
            Default::default(),
            "the server's auto pool default should stay off on Vulkan"
        );
        assert_eq!(out, off_tokens);
    }
}

// covers S05-R014
/// Replies with device candidates and with the full row are the same tokens, greedy and sampled, through a follow-up
/// on the reply, the restored session and a slot round trip (the row a save stores is read back after the loop).
#[test]
fn qwen4exp_vulkan_device_top_k_gives_the_full_rows_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let run = |device_top_k: bool| {
        let vk = VulkanBackedEngine::open(&path, "m", 64, VulkanOptions::default(), &[]).unwrap();
        vk.set_device_top_k(device_top_k);
        let go = |req: &strata_server::engine::GenRequest| {
            let mut out = Vec::new();
            vk.generate(req, &AtomicBool::new(false), &mut |t| out.push(t))
                .expect("generate");
            out
        };
        let sampled = |mut r: strata_server::engine::GenRequest| {
            r.sampling.temperature = 1.0;
            r.sampling.top_k = 20;
            r.sampling.seed = 7;
            r
        };
        let mut replies = Vec::new();
        for make in [|r| r, sampled] {
            let first = go(&make(request_greedy(PROMPT.to_vec(), 6)));
            let mut follow = PROMPT.to_vec();
            follow.extend(&first);
            follow.push(65);
            replies.push(go(&make(request_greedy(follow, 6))));
            replies.push(first);
        }
        let slot = dir.path().join(format!("slot-{device_top_k}"));
        vk.slot_save(&slot).expect("save");
        (
            replies,
            std::fs::read(&slot).unwrap(),
            vk.device_top_steps(),
        )
    };
    let (full, full_slot, full_steps) = run(false);
    let (top, top_slot, top_steps) = run(true);
    assert_eq!(full_steps, 0);
    assert!(top_steps > 0, "the candidate path ran");
    assert_eq!(top, full);
    assert_eq!(top_slot, full_slot, "the saved state and its logits row");
}

// Not tagged with S19-R053: the refusal comes after the dense upload, not before any buffer.
/// A VRAM budget that leaves no room for one layer's selected experts is refused at load, not on every request.
#[test]
fn a_budget_under_one_layers_experts_is_refused_at_load() {
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_qwen4(dir.path());
    let options = VulkanOptions {
        vram_budget_mib: Some(0),
        vram_governor: true,
        ..VulkanOptions::default()
    };
    let err = VulkanBackedEngine::open(&path, "m", 64, options, &[])
        .err()
        .expect("0 MiB cannot hold a layer's experts")
        .to_string();
    assert!(
        err.contains("device.vram_budget_mib") && err.contains("bytes"),
        "{err}"
    );
}
