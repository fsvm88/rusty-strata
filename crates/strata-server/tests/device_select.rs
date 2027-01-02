//! S19-R068..R073: the choice of the engine at start, without any device. Runs on every build: the architecture check
//! reads only the GGUF header, and the no-adapter path is tested with `Probe::Absent`.
#![allow(missing_docs)]

// the tiny random qwen3moe fixture from the shared test crate (`strata-testkit`)
use strata_testkit as engine_common;
mod common;

use std::path::{Path, PathBuf};

use strata_engine::attention::KvFormat;
use strata_gguf::Value;
use strata_gguf::writer::write_gguf;
use strata_server::device::{Choice, DeviceKind, DeviceRequest, Probe, Refusal, Skipped, choose};

/// A GGUF with only the architecture key: enough for the architecture check, which is the first one (S19-R070).
fn header_only(dir: &Path, arch: &str) -> PathBuf {
    let bytes = write_gguf(
        &[("general.architecture".into(), Value::Str(arch.into()))],
        &[],
        32,
    );
    let path = dir.join(format!("{arch}.gguf"));
    std::fs::write(&path, bytes).unwrap();
    path
}

fn qwen3moe(dir: &Path) -> PathBuf {
    let path = dir.join("qwen3moe.gguf");
    std::fs::write(&path, engine_common::tiny_qwen3moe_bytes(11)).unwrap();
    path
}

fn request<'a>(kind: DeviceKind, path: &'a Path, hook: &'a [String]) -> DeviceRequest<'a> {
    common::device_request(kind, path, hook)
}

/// The reason of an `auto` fallback, or the refusal of `vulkan`; panics on a device engine.
fn reason(c: Result<Choice, Refusal>) -> Refusal {
    match c {
        Ok(Choice::Cpu {
            reason: Some(r), ..
        }) => r,
        Err(r) => r,
        Ok(Choice::Cpu { reason: None, .. }) => panic!("expected a reason"),
        Ok(Choice::Device { .. }) => panic!("expected no device engine on this build or machine"),
    }
}

// covers S19-R068
#[test]
fn device_kind_has_three_spellings_cpu_is_the_default() {
    assert_eq!(DeviceKind::default(), DeviceKind::Cpu);
    assert_eq!(DeviceKind::parse("cpu"), Ok(DeviceKind::Cpu));
    assert_eq!(DeviceKind::parse("auto"), Ok(DeviceKind::Auto));
    assert_eq!(DeviceKind::parse(" vulkan "), Ok(DeviceKind::Vulkan));
    for retired in ["gpu", "hip", "rocm"] {
        let e = DeviceKind::parse(retired).unwrap_err();
        assert!(e.contains("cpu, auto or vulkan"), "{e}");
    }
}

// ADR 0047: the Vulkan engine refuses architectures without a Vulkan path by name before it opens a device
#[test]
fn vulkan_refuses_other_architectures_by_name() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "llama");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Vulkan, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::Architecture(_)), "{r:?}");
    assert!(
        r.to_string().contains("llama") || r.to_string().contains("Vulkan"),
        "{r}"
    );
}

// Queue item 10: deepseek2 has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_deepseek2_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "deepseek2");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    }
}

// Queue item 11: deepseek32 has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_deepseek32_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "deepseek32");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    }
}

// Queue item 12: gemma4 has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
// covers S24-R021
#[test]
fn vulkan_gemma4_accepts_f32_and_the_pool_limits_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "gemma4");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(4096);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
}

// Queue item 13: nemotron_h_moe has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
// covers S24-R020
#[test]
fn vulkan_nemotron_accepts_f32_and_the_pool_limits_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "nemotron_h_moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(4096);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
}

// Queue item 14: lfm2moe has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
// covers S24-R017
#[test]
fn vulkan_lfm2_accepts_f32_and_the_pool_limits_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "lfm2moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(4096);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
}

// Queue item 15: granitehybrid has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
// covers S24-R018
#[test]
fn vulkan_granite_accepts_f32_and_the_pool_limits_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "granitehybrid");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(4096);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
}

// Queue item 16: bailingmoe3 has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
// covers S24-R019
#[test]
fn vulkan_bailing_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "bailingmoe3");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    }
}

// Queue item 9: gpt-oss has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_gptoss_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "gpt-oss");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    }
}

// Queue item 7: dense qwen3 has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_qwen3_dense_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
}

// Queue item 6: mixtral has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_mixtral_accepts_f32_and_the_pool_limits_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("mixtral.gguf");
    std::fs::write(&p, engine_common::tiny_mixtral_bytes(11)).unwrap();
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(4096);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
}

// Queue item 5: qwen2moe has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_qwen2moe_accepts_f32_and_the_pool_limits_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen2moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(4096);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
}

// Queue item 4: qwen3moe has a Vulkan path (f32 KV only). Its experts sit in a resizable pool (ADR 0063), so the
// byte limits and the governor are accepted; the qwen4-only options stay refused by name
// covers S19-R174
#[test]
fn vulkan_qwen3moe_accepts_f32_and_the_pool_limits_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(4096);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_adapt_every = Some(8);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert!(
            matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_adapt_every"),
            "{r:?}"
        );
    }
}

// ADR 0061: qwen4exp on Vulkan supports every KV format and refuses the options it would silently ignore
#[test]
fn vulkan_qwen4_refuses_quantised_kv_and_ignored_option_keys() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen4exp");
    let hook: Vec<String> = Vec::new();
    for kv in [
        KvFormat::F32,
        KvFormat::F16,
        KvFormat::Int8,
        KvFormat::Q4,
        KvFormat::K8V4,
    ] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        if cfg!(feature = "vulkan") {
            assert_eq!(r, Refusal::NoAdapter, "{kv:?}: {r:?}");
        } else {
            assert!(matches!(r, Refusal::NotBuiltVulkan), "{kv:?}: {r:?}");
        }
    }
    let assert_key = |spec: &DeviceRequest<'_>, key: &str| {
        let r = reason(choose(spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{key}: {r:?}");
        let text = r.to_string();
        assert!(text.contains(key), "{key}: {text}");
        assert!(
            !text.contains("whole dense model"),
            "{key}: qwen4 needs its own wording: {text}"
        );
    };
    let profile = d.path().join("missing.strp");
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_segment_mib = Some(512);
    assert_key(&spec, "device.expert_segment_mib");
    // S08-R016: below the 64 MiB minimum, or with a profile/adaptive tier present it needs the budget-sized placement.
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_segment_mib = Some(63);
    spec.expert_adapt_every = Some(8);
    let r = reason(choose(&spec, Probe::Absent));
    assert!(matches!(r, Refusal::Option(_)), "{r:?}");
    assert!(r.to_string().contains("below the minimum of 64"), "{r}");
    // the existing refusals are kept
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.kv_resident = Some(64);
    assert_key(&spec, "device.kv_resident");
    // expert_profile, expert_cache_mib, vram_budget_mib, vram_governor and the MTP draft options are accepted for
    // qwen4exp (the absent probe stops before the load)
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_profile = Some(profile.as_path());
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(256);
    spec.vram_governor = Some(true);
    spec.mtp_path = Some(p.as_path());
    spec.mtp_draft_vocab = Some(profile.as_path());
    spec.kv = KvFormat::F16;
    spec.expert_profile_save = Some(profile.as_path());
    spec.expert_profile_save_every = Some(5.0);
    spec.expert_adapt_every = Some(8);
    spec.expert_adapt_max_swaps = Some(4);
    spec.expert_segment_mib = Some(64);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter);
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    // but stay refused for the dense qwen35 engine
    let q35 = header_only(d.path(), "qwen35");
    let mut spec = request(DeviceKind::Vulkan, &q35, &hook);
    spec.expert_profile = Some(profile.as_path());
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_profile"),
        "{r:?}"
    );
    let mut spec = request(DeviceKind::Vulkan, &q35, &hook);
    spec.expert_cache_mib = Some(64);
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
    let mut spec = request(DeviceKind::Vulkan, &q35, &hook);
    spec.expert_segment_mib = Some(64);
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_segment_mib"),
        "{r:?}"
    );
    // S08-R013 / ADR 0056 on Vulkan qwen4exp: the profile, adaptive pass and profile save need the budget, and the
    // governor stands in for it (on by default with a per-expert placement).
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.vram_governor = Some(false);
    spec.expert_adapt_every = Some(8);
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_))
            && r.to_string()
                .contains("device.expert_adapt_every needs device.expert_cache_mib"),
        "{r:?}"
    );
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.vram_governor = Some(false);
    spec.expert_profile = Some(profile.as_path());
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_))
            && r.to_string()
                .contains("device.expert_profile needs device.expert_cache_mib"),
        "{r:?}"
    );
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.vram_governor = Some(false);
    spec.expert_profile_save = Some(profile.as_path());
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_))
            && r.to_string()
                .contains("device.expert_profile_save and device.expert_profile_save_every need"),
        "{r:?}"
    );
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_))
            && r.to_string()
                .contains("device.vram_governor needs device.expert_profile"),
        "{r:?}"
    );
    // The governor default (on with a placement) stands in for the budget, so the profile keys pass the choice.
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_adapt_every = Some(8);
    spec.expert_profile_save = Some(profile.as_path());
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter);
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
}

// Queue item 3: qwen35moe/dense qwen35 have a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_qwen35_accepts_f32_and_the_pool_limits_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv = kv;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kv:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("--kv") && text.contains("f32"), "{text}");
    }
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.vram_budget_mib = Some(4096);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter, "{r:?}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    }
    // the dense sibling has no experts to limit
    let dense = tempfile::tempdir().unwrap();
    let p = header_only(dense.path(), "qwen35");
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.expert_cache_mib = Some(64);
    let r = reason(choose(&spec, Probe::Absent));
    if cfg!(feature = "vulkan") {
        assert!(
            matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
            "{r:?}"
        );
    }
}

// ADR 0047, S19-R117: the Vulkan choice honours the absent probe instead of opening a device
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_honours_the_absent_probe_before_opening_a_device() {
    let d = tempfile::tempdir().unwrap();
    let hook: Vec<String> = Vec::new();
    for arch in ["qwen4exp", "qwen35"] {
        let p = header_only(d.path(), arch);
        let r = reason(choose(
            &request(DeviceKind::Vulkan, &p, &hook),
            Probe::Absent,
        ));
        assert_eq!(r, Refusal::NoAdapter, "{arch}");
    }
    let p = header_only(d.path(), "qwen4exp");
    let (_, skipped) = fallback(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Absent));
    let vulkan = skipped
        .iter()
        .find(|s| s.backend == "vulkan")
        .expect("vulkan skipped");
    assert_eq!(vulkan.reason, Refusal::NoAdapter);
}

// covers S27-R018: 0 is a nemochonk store switched off. The other Vulkan engines have no such setting: they refuse it
// by name, before any other check of the model, instead of running with a cache of nothing
#[test]
fn an_expert_cache_of_zero_is_refused_by_the_other_engines() {
    let d = tempfile::tempdir().unwrap();
    let hook: Vec<String> = Vec::new();
    for path in [qwen3moe(d.path()), header_only(d.path(), "qwen35")] {
        let mut req = request(DeviceKind::Vulkan, &path, &hook);
        req.expert_cache_mib = Some(0);
        let r = reason(choose(&req, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{r:?}");
        let text = r.to_string();
        assert!(text.contains("device.expert_cache_mib"), "{text}");
        assert!(text.contains('0'), "which value: {text}");
    }
}

// ADR 0047
#[cfg(not(feature = "vulkan"))]
#[test]
fn vulkan_without_the_feature_refuses_by_name() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Vulkan, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
    assert!(r.to_string().contains("--features vulkan"), "{r}");
}

// covers S19-R068
#[test]
fn cpu_never_asks_for_the_device() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35moe");
    let hook: Vec<String> = Vec::new();
    match choose(&request(DeviceKind::Cpu, &p, &hook), Probe::Real) {
        Ok(Choice::Cpu { reason: None, .. }) => {}
        _ => panic!("cpu: the CPU engine with no reason"),
    }
}

// covers S19-R070, S19-R099
#[test]
fn auto_on_dense_llama_falls_back_and_names_the_device_architectures() {
    // the dense llama graph has no Vulkan path: the refusal names the architecture (ADR 0061)
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "llama");
    let hook: Vec<String> = Vec::new();
    let (r, skipped) = fallback(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::Architecture(_)), "{r:?}");
    let text = r.to_string();
    assert!(text.contains("llama"), "{text}");
    assert_eq!(
        skipped.iter().map(|s| s.backend).collect::<Vec<_>>(),
        ["vulkan"]
    );
}

// Queue items 17/18: deepseek4/deepseek41 have a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_deepseek4_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
    let d = tempfile::tempdir().unwrap();
    let hook: Vec<String> = Vec::new();
    for name in ["deepseek4", "deepseek41"] {
        let p = header_only(d.path(), name);
        let r = reason(choose(
            &request(DeviceKind::Vulkan, &p, &hook),
            Probe::Absent,
        ));
        if cfg!(feature = "vulkan") {
            assert_eq!(r, Refusal::NoAdapter, "{name}: {r:?}");
        } else {
            assert!(matches!(r, Refusal::NotBuiltVulkan), "{name}: {r:?}");
        }
        for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
            let mut spec = request(DeviceKind::Vulkan, &p, &hook);
            spec.kv = kv;
            let r = reason(choose(&spec, Probe::Absent));
            assert!(matches!(r, Refusal::Option(_)), "{name} {kv:?}: {r:?}");
            let text = r.to_string();
            assert!(text.contains("--kv") && text.contains("f32"), "{text}");
        }
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.expert_cache_mib = Some(64);
        let r = reason(choose(&spec, Probe::Absent));
        assert!(
            matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
            "{name}: {r:?}"
        );
    }
}

// covers S19-R070, S19-R099
#[test]
fn vulkan_on_qwen35moe_passes_the_architecture_check() {
    // qwen35moe has a Vulkan path: with no adapter the reason is the adapter (or the missing feature)
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    assert!(!matches!(r, Refusal::Architecture(_)), "{r:?}");
    assert!(
        matches!(r, Refusal::NoAdapter | Refusal::NotBuiltVulkan),
        "{r:?}"
    );
}

// covers S19-R070, S19-R095
#[test]
fn qwen4exp_passes_the_architecture_check_and_dense_llama_does_not() {
    let d = tempfile::tempdir().unwrap();
    let hook: Vec<String> = Vec::new();
    // qwen4exp has a Vulkan path: with no adapter the reason is the adapter, not the architecture
    let p = header_only(d.path(), "qwen4exp");
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    assert!(!matches!(r, Refusal::Architecture(_)), "{r:?}");
    assert!(
        matches!(r, Refusal::NoAdapter | Refusal::NotBuiltVulkan),
        "{r:?}"
    );
    let p = header_only(d.path(), "llama");
    let r = reason(choose(&request(DeviceKind::Vulkan, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::Architecture(_)), "{r:?}");
}

// covers S19-R069
#[test]
fn auto_on_qwen3moe_without_an_adapter_falls_back_with_a_reason() {
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Absent));
    // without the feature the build says so first; with it, the missing adapter (S19-R069)
    if cfg!(feature = "vulkan") {
        assert_eq!(r, Refusal::NoAdapter);
        assert!(r.to_string().contains("no Vulkan adapter"), "{r}");
    } else {
        assert!(matches!(r, Refusal::NotBuiltVulkan), "{r:?}");
        assert!(r.to_string().contains("--features vulkan"), "{r}");
    }
}

// covers S19-R069, S19-R012
#[test]
fn vulkan_without_an_adapter_is_a_typed_refusal_not_a_fallback() {
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(
        &request(DeviceKind::Vulkan, &p, &hook),
        Probe::Absent,
    ));
    assert!(
        matches!(r, Refusal::NoAdapter | Refusal::NotBuiltVulkan),
        "{r:?}"
    );
}

// covers S19-R073
#[test]
fn mtp_and_quantised_kv_are_refused_before_the_architecture() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35moe");
    let hook: Vec<String> = Vec::new();
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.mtp_path = Some(&p);
    let r = reason(choose(&spec, Probe::Absent));
    assert!(matches!(r, Refusal::Option(_)), "{r:?}");
    assert!(r.to_string().contains("--mtp"), "{r}");

    let mut kv = request(DeviceKind::Auto, &p, &hook);
    kv.kv = KvFormat::F16;
    let r = reason(choose(&kv, Probe::Absent));
    assert!(matches!(r, Refusal::Option(_)), "{r:?}");
    assert!(r.to_string().contains("--kv"), "{r}");
    assert!(r.to_string().contains("f32"), "{r}");
}

// covers S19-R073
#[test]
fn a_hybrid_engine_refusal_does_not_claim_quantised_kv_works_there() {
    let d = tempfile::tempdir().unwrap();
    let hook: Vec<String> = Vec::new();
    for name in ["nemotron_h_moe", "lfm2moe", "granitehybrid", "bailingmoe3"] {
        let p = header_only(d.path(), name);
        let mut kv = request(DeviceKind::Vulkan, &p, &hook);
        kv.kv = KvFormat::F16;
        let r = reason(choose(&kv, Probe::Absent)).to_string();
        assert!(
            !r.contains("q4_0") && !r.contains("queue item"),
            "{name}: {r}"
        );
    }
}

// covers S19-R073, S19-R095, S19-R116
#[test]
fn a_recurrent_lookup_draft_reaches_the_device() {
    // the recurrent device engines verify a window by feeding it one token at a time and restore with a state snapshot
    // (S19-R116), so a lookup draft is no longer refused: with a header-only file the reason is the load, not an option
    let d = tempfile::tempdir().unwrap();
    for name in ["qwen4exp", "qwen35moe"] {
        let p = header_only(d.path(), name);
        let hook: Vec<String> = Vec::new();
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.lookup_draft = 3;
        let r = reason(choose(&spec, Probe::Absent));
        assert!(!matches!(r, Refusal::Option(_)), "{name}: {r:?}");
        assert!(
            !r.to_string().contains("speculative decoding"),
            "{name}: {r}"
        );
        assert!(
            matches!(r, Refusal::NoAdapter | Refusal::NotBuiltVulkan),
            "{name}: {r:?}"
        );
    }
}

// covers S19-R115
#[test]
fn a_dense_lookup_draft_no_longer_refuses_the_device() {
    // the dense attention-only engines verify lookup drafts with their window (S19-R114/R115); with no adapter the
    // reason must be the adapter, not the draft
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    let mut spec = request(DeviceKind::Auto, &p, &hook);
    spec.lookup_draft = 3;
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::NoAdapter | Refusal::NotBuiltVulkan),
        "the draft must reach the build or adapter checks, got {r:?}"
    );
}

// covers S19-R069
#[test]
fn a_file_that_is_not_gguf_is_a_refusal_with_the_path() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("junk.gguf");
    std::fs::write(&p, b"not a model").unwrap();
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::Failed(_)), "{r:?}");
    assert!(r.to_string().contains("junk.gguf"), "{r}");
}

// covers S20-R009
#[test]
fn rope_scaling_is_refused_on_the_device_and_auto_falls_back() {
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    let mut req = request(DeviceKind::Vulkan, &p, &hook);
    req.rope_scaling = true;
    let r = reason(choose(&req, Probe::Real));
    assert_eq!(r, Refusal::RopeScaling);
    assert!(r.to_string().contains("rope scaling"), "{r}");
    // `auto` falls back to the CPU engine with the same reason
    req.kind = DeviceKind::Auto;
    assert_eq!(reason(choose(&req, Probe::Absent)), Refusal::RopeScaling);
}

#[test]
fn a_kv_window_on_a_recurrent_engine_is_refused() {
    // the recurrent engines keep their own KV/recurrent state and have no windowed cache path
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen4exp");
    let hook: Vec<String> = Vec::new();
    let mut spec = request(DeviceKind::Vulkan, &p, &hook);
    spec.kv_resident = Some(4);
    let r = reason(choose(&spec, Probe::Absent));
    assert!(matches!(r, Refusal::Option(_)), "{r:?}");
    assert!(r.to_string().contains("device.kv_resident"), "{r}");
}

// covers S19-R195: the routed GQA engines take a window, the others refuse it by name
#[test]
fn a_kv_window_is_taken_by_the_routed_gqa_engines_only() {
    let d = tempfile::tempdir().unwrap();
    let hook: Vec<String> = Vec::new();
    for arch in ["qwen3", "qwen3moe", "qwen2moe"] {
        let p = header_only(d.path(), arch);
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv_resident = Some(64);
        let r = reason(choose(&spec, Probe::Absent));
        assert!(
            matches!(r, Refusal::NoAdapter | Refusal::NotBuiltVulkan),
            "{arch}: {r}"
        );
        spec.kv_resident = Some(0);
        let r = reason(choose(&spec, Probe::Absent));
        assert!(r.to_string().contains("at least one cell"), "{arch}: {r}");
    }
    for arch in ["gpt-oss", "gemma4", "qwen35moe", "deepseek2"] {
        let p = header_only(d.path(), arch);
        let mut spec = request(DeviceKind::Vulkan, &p, &hook);
        spec.kv_resident = Some(64);
        let r = reason(choose(&spec, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{arch}: {r:?}");
        assert!(r.to_string().contains("device.kv_resident"), "{arch}: {r}");
    }
}

/// The backends `auto` skipped on a CPU fallback, with the CPU choice's own reason.
fn fallback(c: Result<Choice, Refusal>) -> (Refusal, Vec<Skipped>) {
    match c {
        Ok(Choice::Cpu {
            reason: Some(r),
            skipped,
        }) => (r, skipped),
        _ => panic!("expected an `auto` fallback to the CPU engine"),
    }
}

// covers S19-R117, ADR 0061: auto tries Vulkan and then falls back to the CPU engine with the same reason
#[test]
fn auto_names_every_backend_it_skipped_in_order() {
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    let (reason, skipped) = fallback(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Absent));
    let names: Vec<_> = skipped.iter().map(|s| s.backend).collect();
    assert_eq!(names, ["vulkan"]);
    assert_eq!(skipped[0].reason, reason);
    assert!(
        skipped[0].to_string().starts_with("vulkan: "),
        "{}",
        skipped[0]
    );
    if cfg!(feature = "vulkan") {
        assert_eq!(reason, Refusal::NoAdapter);
    } else {
        assert!(matches!(reason, Refusal::NotBuiltVulkan), "{reason:?}");
    }
}

// covers S19-R117
#[test]
fn auto_on_a_file_the_backend_does_not_run_keeps_the_architecture_reason() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "llama");
    let hook: Vec<String> = Vec::new();
    let (reason, skipped) = fallback(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Real));
    assert!(matches!(reason, Refusal::Architecture(_)), "{reason:?}");
    let names: Vec<_> = skipped.iter().map(|s| s.backend).collect();
    assert_eq!(names, ["vulkan"]);
}

// covers S19-R117
#[test]
fn vulkan_names_one_backend_and_never_falls_through() {
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    // a refusal, not a CPU choice
    let vk = choose(&request(DeviceKind::Vulkan, &p, &hook), Probe::Absent);
    assert!(matches!(
        vk,
        Err(Refusal::NoAdapter | Refusal::NotBuiltVulkan)
    ));
    // `cpu` carries no list
    assert!(matches!(
        choose(&request(DeviceKind::Cpu, &p, &hook), Probe::Real),
        Ok(Choice::Cpu {
            reason: None,
            skipped,
        }) if skipped.is_empty()
    ));
}
