//! S19-R068..R073: the choice of the engine at start, without any device. Runs on every build: the architecture check
//! reads only the GGUF header, and the no-adapter path is tested with `Probe::Absent`.
#![allow(missing_docs)]

// the tiny random qwen3moe fixture from the shared test crate (`strata-testkit`)
use strata_testkit as engine_common;
mod common;
#[cfg(feature = "hip")]
use common::logs;

use std::path::{Path, PathBuf};

use strata_engine::attention::KvFormat;
use strata_gguf::Value;
use strata_gguf::writer::write_gguf;
use strata_server::device::{Choice, DeviceKind, DeviceRequest, Probe, Refusal, Skipped, choose};

#[cfg(feature = "hip")]
fn hip_backend_built() -> bool {
    strata_hip::Hip::is_built()
}

#[cfg(not(feature = "hip"))]
fn hip_backend_built() -> bool {
    false
}

fn assert_not_built_hip(r: &Refusal) {
    assert!(matches!(r, Refusal::NotBuiltHip), "{r:?}");
}

#[cfg(feature = "hip")]
fn assert_missing_hipcc(r: &Refusal) {
    assert_not_built_hip(r);
    let text = r.to_string();
    assert!(text.contains("hipcc"), "{text}");
    assert!(!text.contains("--features hip"), "{text}");
}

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

/// The reason of an `auto` fallback, or the refusal of `gpu`; panics on a device engine.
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
fn device_kind_has_four_spellings_cpu_is_the_default() {
    assert_eq!(DeviceKind::default(), DeviceKind::Cpu);
    assert_eq!(DeviceKind::parse("cpu"), Ok(DeviceKind::Cpu));
    assert_eq!(DeviceKind::parse(" gpu "), Ok(DeviceKind::Gpu));
    assert_eq!(DeviceKind::parse("auto"), Ok(DeviceKind::Auto));
    assert_eq!(DeviceKind::parse("hip"), Ok(DeviceKind::Hip));
    assert_eq!(DeviceKind::parse("vulkan"), Ok(DeviceKind::Vulkan));
    let e = DeviceKind::parse("rocm").unwrap_err();
    assert!(e.contains("cpu, gpu, auto, hip or vulkan"), "{e}");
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
}

// Queue item 12: gemma4 has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_gemma4_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
}

// Queue item 13: nemotron_h_moe has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_nemotron_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
}

// Queue item 14: lfm2moe has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_lfm2_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
}

// Queue item 15: granitehybrid has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_granite_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
}

// Queue item 16: bailingmoe3 has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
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
fn vulkan_mixtral_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
}

// Queue item 5: qwen2moe has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_qwen2moe_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
}

// Queue item 4: qwen3moe has a Vulkan path (f32 KV only; qwen4-only options stay refused by name)
#[test]
fn vulkan_qwen3moe_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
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
fn vulkan_qwen35_accepts_f32_and_refuses_other_kv_or_qwen4_options() {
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
    let r = reason(choose(&spec, Probe::Absent));
    assert!(
        matches!(r, Refusal::Option(_)) && r.to_string().contains("device.expert_cache_mib"),
        "{r:?}"
    );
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

// covers S27-R018: 0 is a nemochonk store switched off. The other engines have no such setting: they refuse it by name, before any
// other check of the model, instead of running with a cache of nothing
#[test]
fn an_expert_cache_of_zero_is_refused_by_the_other_engines() {
    let d = tempfile::tempdir().unwrap();
    let hook: Vec<String> = Vec::new();
    for (kind, built, path) in [
        (DeviceKind::Gpu, cfg!(feature = "gpu"), qwen3moe(d.path())),
        (DeviceKind::Hip, hip_backend_built(), qwen3moe(d.path())),
        (
            DeviceKind::Vulkan,
            cfg!(feature = "vulkan"),
            header_only(d.path(), "qwen35"),
        ),
    ] {
        if !built {
            continue;
        }
        let mut req = request(kind, &path, &hook);
        req.expert_cache_mib = Some(0);
        let r = reason(choose(&req, Probe::Absent));
        assert!(matches!(r, Refusal::Option(_)), "{kind:?}: {r:?}");
        let text = r.to_string();
        assert!(text.contains("device.expert_cache_mib"), "{kind:?}: {text}");
        assert!(text.contains('0'), "{kind:?}: which value: {text}");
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

// covers S11-R013
#[cfg(not(feature = "hip"))]
#[test]
fn hip_without_the_feature_refuses_by_name() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Hip, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::NotBuiltHip), "{r:?}");
    let text = r.to_string();
    assert!(text.contains("--features hip"), "{text}");
    assert!(!text.contains("hipcc"), "{text}");
}

// covers S11-R013: the Cargo feature and the hipcc backend are different missing pieces
#[cfg(feature = "hip")]
#[test]
fn hip_without_hipcc_names_the_backend_instead_of_asking_for_the_feature() {
    if hip_backend_built() {
        eprintln!("SKIP: the real HIP backend is built");
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Hip, &p, &hook), Probe::Real));
    assert_missing_hipcc(&r);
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
    // the dense llama graph has no device path: the refusal names the architectures the device runs (S19-R099)
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "llama");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::Architecture(_)), "{r:?}");
    let text = r.to_string();
    assert!(text.contains("dense llama"), "{text}");
    assert!(
        text.contains("qwen3moe, qwen2moe, mixtral, qwen4exp and qwen35moe"),
        "{text}"
    );
}

// covers S17e-R011
#[test]
fn gpt_oss_has_no_device_path_and_auto_names_why() {
    // gpt-oss still has no wgpu path; the refusal names the architecture for `gpu`
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "gpt-oss");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Gpu, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::Architecture(_)), "{r:?}");
    assert!(r.to_string().contains("gpt-oss has no device path"), "{r}");
    // `auto` reaches Vulkan (absent adapter) and then wgpu (architecture refusal), which is the final reason
    let choice = choose(&request(DeviceKind::Auto, &p, &hook), Probe::Absent).unwrap();
    let Choice::Cpu {
        reason: Some(last),
        skipped,
        ..
    } = choice
    else {
        panic!("expected a CPU fallback");
    };
    if cfg!(feature = "vulkan") {
        let v = skipped
            .iter()
            .find(|s| s.backend == "vulkan")
            .expect("vulkan skipped");
        assert_eq!(v.reason, Refusal::NoAdapter);
    } else {
        assert!(skipped.iter().all(|s| s.backend != "vulkan"));
    }
    assert!(matches!(last, Refusal::Architecture(_)), "{last:?}");
    assert!(
        last.to_string().contains("gpt-oss has no device path"),
        "{last}"
    );
    // `hip` is refused too (by the HIP engine's own architecture check once the file is opened, or earlier); never chosen
    let hip = choose(&request(DeviceKind::Hip, &p, &hook), Probe::Real);
    assert!(hip.is_err(), "hip must not take gpt-oss");
}

// covers S17f-R011
#[test]
fn deepseek2_has_no_device_path() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "deepseek2");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Gpu, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::Architecture(_)), "{r:?}");
    assert!(
        r.to_string().contains("deepseek2 has no device path"),
        "{r}"
    );
    let choice = choose(&request(DeviceKind::Auto, &p, &hook), Probe::Absent).unwrap();
    let Choice::Cpu {
        reason: Some(last),
        skipped,
        ..
    } = choice
    else {
        panic!("expected a CPU fallback");
    };
    if cfg!(feature = "vulkan") {
        let v = skipped
            .iter()
            .find(|s| s.backend == "vulkan")
            .expect("vulkan skipped");
        assert_eq!(v.reason, Refusal::NoAdapter);
    } else {
        assert!(skipped.iter().all(|s| s.backend != "vulkan"));
    }
    assert!(matches!(last, Refusal::Architecture(_)), "{last:?}");
    assert!(
        last.to_string().contains("deepseek2 has no device path"),
        "{last}"
    );
}

// covers S17g-R011
#[test]
fn deepseek32_has_no_device_path() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "deepseek32");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Gpu, &p, &hook), Probe::Real));
    assert!(matches!(r, Refusal::Architecture(_)), "{r:?}");
    assert!(
        r.to_string().contains("deepseek32 has no device path"),
        "{r}"
    );
    let choice = choose(&request(DeviceKind::Auto, &p, &hook), Probe::Absent).unwrap();
    let Choice::Cpu {
        reason: Some(last),
        skipped,
        ..
    } = choice
    else {
        panic!("expected a CPU fallback");
    };
    if cfg!(feature = "vulkan") {
        let v = skipped
            .iter()
            .find(|s| s.backend == "vulkan")
            .expect("vulkan skipped");
        assert_eq!(v.reason, Refusal::NoAdapter);
    } else {
        assert!(skipped.iter().all(|s| s.backend != "vulkan"));
    }
    assert!(matches!(last, Refusal::Architecture(_)), "{last:?}");
    assert!(
        last.to_string().contains("deepseek32 has no device path"),
        "{last}"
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
fn gpu_on_qwen35moe_passes_the_architecture_check() {
    // qwen35moe has a device path now (S19-R099): with no adapter the reason is the adapter (or the missing feature)
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35moe");
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Gpu, &p, &hook), Probe::Absent));
    assert!(!matches!(r, Refusal::Architecture(_)), "{r:?}");
    assert!(matches!(r, Refusal::NoAdapter | Refusal::NotBuilt), "{r:?}");
}

// covers S19-R070, S19-R095
#[test]
fn qwen4exp_passes_the_architecture_check_and_dense_llama_does_not() {
    let d = tempfile::tempdir().unwrap();
    let hook: Vec<String> = Vec::new();
    // qwen4exp has a device path now (S19-R095): with no adapter the reason is the adapter, not the architecture
    let p = header_only(d.path(), "qwen4exp");
    let r = reason(choose(&request(DeviceKind::Gpu, &p, &hook), Probe::Absent));
    assert!(!matches!(r, Refusal::Architecture(_)), "{r:?}");
    assert!(matches!(r, Refusal::NoAdapter | Refusal::NotBuilt), "{r:?}");
    let p = header_only(d.path(), "llama");
    let r = reason(choose(&request(DeviceKind::Gpu, &p, &hook), Probe::Real));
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
    if cfg!(feature = "gpu") {
        assert_eq!(r, Refusal::NoAdapter);
        assert!(r.to_string().contains("no GPU adapter"), "{r}");
    } else {
        assert_eq!(r, Refusal::NotBuilt);
        assert!(r.to_string().contains("--features gpu"), "{r}");
    }
}

// covers S19-R069
#[test]
fn gpu_without_an_adapter_is_a_typed_refusal_not_a_fallback() {
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    let r = reason(choose(&request(DeviceKind::Gpu, &p, &hook), Probe::Absent));
    assert!(matches!(r, Refusal::NoAdapter | Refusal::NotBuilt), "{r:?}");
}

// covers S19-R073
#[test]
fn mtp_and_quantised_kv_are_refused_before_the_architecture() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35moe");
    let hook: Vec<String> = Vec::new();
    let mut spec = request(DeviceKind::Gpu, &p, &hook);
    spec.mtp_path = Some(&p);
    let r = reason(choose(&spec, Probe::Real));
    assert!(matches!(r, Refusal::Option(_)), "{r:?}");
    assert!(r.to_string().contains("MTP drafting"), "{r}");

    let mut kv = request(DeviceKind::Auto, &p, &hook);
    kv.kv = KvFormat::F16;
    let r = reason(choose(&kv, Probe::Real));
    assert!(matches!(r, Refusal::Option(_)), "{r:?}");
    assert!(r.to_string().contains("KV format other than f32"), "{r}");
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
        let mut spec = request(DeviceKind::Gpu, &p, &hook);
        spec.lookup_draft = 3;
        let r = reason(choose(&spec, Probe::Real));
        assert!(!matches!(r, Refusal::Option(_)), "{name}: {r:?}");
        assert!(
            !r.to_string().contains("speculative decoding"),
            "{name}: {r}"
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
    // with the gpu feature the adapter check is reached; without it the build-support check is (both come after the
    // draft check, S19-R069/R115)
    assert!(
        matches!(r, Refusal::NoAdapter | Refusal::NotBuilt),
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
    let mut req = request(DeviceKind::Gpu, &p, &hook);
    req.rope_scaling = true;
    let r = reason(choose(&req, Probe::Absent));
    assert_eq!(r, Refusal::RopeScaling);
    assert!(r.to_string().contains("rope scaling"), "{r}");
    // `auto` falls back to the CPU engine with the same reason
    req.kind = DeviceKind::Auto;
    assert_eq!(reason(choose(&req, Probe::Absent)), Refusal::RopeScaling);
}

// covers S07-R005
#[test]
fn a_kv_window_on_a_recurrent_engine_is_refused() {
    // the recurrent engines keep their own KV/recurrent state and have no windowed cache path
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen4exp");
    let hook: Vec<String> = Vec::new();
    let mut spec = request(DeviceKind::Gpu, &p, &hook);
    spec.kv_resident = Some(4);
    let r = reason(choose(&spec, Probe::Real));
    assert!(matches!(r, Refusal::Option(_)), "{r:?}");
    assert!(r.to_string().contains("KV residency window"), "{r}");
}

// covers S07-R005
#[cfg(feature = "hip")]
#[test]
fn a_kv_window_reaches_the_hip_engine() {
    // the HIP engine takes the window itself (dense models; the recurrent ones refuse it at load), so the server's
    // device choice no longer turns it away as an option: with a header-only file the reason is the load
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.kv_resident = Some(64);
    let r = reason(choose(&spec, Probe::Real));
    if !hip_backend_built() {
        assert_not_built_hip(&r);
    } else {
        assert!(
            !r.to_string().contains("KV residency window"),
            "the window is not refused up front: {r}"
        );
    }
}

// covers S08-R013
#[cfg(feature = "hip")]
#[test]
fn the_hip_engine_refuses_the_adaptive_pass_without_a_budget_and_a_profile_without_a_budget_by_name()
 {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    // the adaptive pass swaps the experts of the expert budget: without `device.expert_cache_mib` it is refused by name
    // (ADR 0021 stage 4; the HIP engine no longer refuses the key itself). The VRAM governor, on by default with a
    // per-expert placement, stands in for the budget (S19-R149), so these refusals are for a configuration that opts out.
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.vram_governor = Some(false);
    spec.expert_adapt_every = Some(8);
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string()
            .contains("device.expert_adapt_every needs device.expert_cache_mib"),
        "{r}"
    );
    assert!(!r.to_string().contains("no adaptive swap"), "{r}");
    // with a budget the key is no longer a refusal of its own (the load may still refuse the header-only file)
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.expert_adapt_every = Some(8);
    spec.expert_cache_mib = Some(64);
    let r = reason(choose(&spec, Probe::Real));
    if !hip_backend_built() {
        assert_not_built_hip(&r);
    } else {
        assert!(!r.to_string().contains("device.expert_adapt_every"), "{r}");
    }
    // the profile needs the expert budget: without it every expert is already on the card
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.expert_profile_save = Some(d.path());
    let r = reason(choose(&spec, Probe::Real));
    assert!(r.to_string().contains("device.expert_cache_mib"), "{r}");
}

// covers S08-R013
#[cfg(feature = "hip")]
#[test]
fn the_hip_engine_takes_the_profile_keys_with_a_budget_and_needs_a_path_for_the_periodic_save() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.expert_profile_save_every = Some(5.0);
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string()
            .contains("device.expert_profile_save_every needs device.expert_profile_save"),
        "{r}"
    );
    // with a path the keys pass the choice; the header-only file then fails at the load, not as an option
    let prof = d.path().join("p.strp");
    spec.expert_profile_save = Some(prof.as_path());
    let r = reason(choose(&spec, Probe::Real));
    if !hip_backend_built() {
        assert_not_built_hip(&r);
    } else {
        assert!(
            !r.to_string().contains("device.expert_"),
            "the keys are accepted: {r}"
        );
    }
}

// covers ADR 0021 (device.expert_profile): the wgpu engine refuses the key rather than ignoring it, on every build
#[test]
fn the_wgpu_engine_refuses_the_expert_profile_key_by_name() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let prof = d.path().join("p.strp");
    let mut spec = request(DeviceKind::Gpu, &p, &hook);
    spec.expert_profile = Some(prof.as_path());
    spec.expert_cache_mib = Some(64);
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string().contains("device.expert_profile")
            && r.to_string().contains("HIP engine only"),
        "{r}"
    );
}

// covers ADR 0021 (device.expert_profile): the HIP engine needs the budget, and reads the profile file at the choice
#[cfg(feature = "hip")]
#[test]
fn the_hip_engine_refuses_an_expert_profile_without_a_budget_or_a_bad_file() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let prof = d.path().join("p.strp");
    std::fs::write(&prof, b"not a profile at all, just bytes").unwrap();
    let missing = d.path().join("missing.strp");
    // no budget and the governor opted out: refused by name
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.vram_governor = Some(false);
    spec.expert_profile = Some(prof.as_path());
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string()
            .contains("device.expert_profile needs device.expert_cache_mib"),
        "{r}"
    );
    // a budget, but the file is not a profile: refused at the choice, with the reader's message
    spec.expert_cache_mib = Some(64);
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string().contains("device.expert_profile") && r.to_string().contains("bad magic"),
        "{r}"
    );
    // a file that does not exist: refused at the choice, naming the path
    spec.expert_profile = Some(missing.as_path());
    let r = reason(choose(&spec, Probe::Real));
    assert!(r.to_string().contains("missing.strp"), "{r}");
}

// covers S08-R016 (device.expert_segment_mib): the segment size needs the profile, and at least 64 MiB, by name
#[cfg(feature = "hip")]
#[test]
fn the_segment_size_key_needs_the_profile_and_the_minimum() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let prof = d.path().join("p.strp");
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.expert_cache_mib = Some(64);
    spec.expert_segment_mib = Some(512);
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string()
            .contains("device.expert_segment_mib needs device.expert_profile"),
        "without a profile: {r}"
    );
    spec.expert_profile = Some(prof.as_path());
    spec.expert_segment_mib = Some(63);
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string()
            .contains("device.expert_segment_mib 63 is below the minimum of 64 MiB"),
        "below the minimum: {r}"
    );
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

// covers S19-R117
#[test]
fn auto_names_every_backend_it_skipped_in_order() {
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    let (reason, skipped) = fallback(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Absent));
    // the HIP engine first, then the wgpu engine; the CPU choice's reason is the last one's (S19-R069)
    let names: Vec<_> = skipped.iter().map(|s| s.backend).collect();
    // the Vulkan step sits between them in builds with that feature (ADR 0047)
    let want: &[&str] = if cfg!(feature = "vulkan") {
        &["hip", "vulkan", "gpu"]
    } else {
        &["hip", "gpu"]
    };
    assert_eq!(names, want);
    assert_eq!(skipped[skipped.len() - 1].reason, reason);
    let hip = if hip_backend_built() {
        Refusal::NoHipDevice
    } else {
        Refusal::NotBuiltHip
    };
    assert_eq!(skipped[0].reason, hip);
    assert!(
        skipped[0].to_string().starts_with("hip: "),
        "{}",
        skipped[0]
    );
}

// covers S19-R117
#[test]
fn auto_on_a_file_neither_backend_runs_keeps_the_architecture_reason() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "llama");
    let hook: Vec<String> = Vec::new();
    let (reason, skipped) = fallback(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Real));
    assert!(matches!(reason, Refusal::Architecture(_)), "{reason:?}");
    let names: Vec<_> = skipped.iter().map(|s| s.backend).collect();
    let want: &[&str] = if cfg!(feature = "vulkan") {
        &["hip", "vulkan", "gpu"]
    } else {
        &["hip", "gpu"]
    };
    assert_eq!(names, want);
}

// covers S19-R117
#[test]
fn gpu_and_hip_name_one_backend_and_never_fall_through() {
    let d = tempfile::tempdir().unwrap();
    let p = qwen3moe(d.path());
    let hook: Vec<String> = Vec::new();
    // a refusal, not a CPU choice, and never the other backend's reason
    let gpu = choose(&request(DeviceKind::Gpu, &p, &hook), Probe::Absent);
    assert!(matches!(gpu, Err(Refusal::NoAdapter | Refusal::NotBuilt)));
    let hip = choose(&request(DeviceKind::Hip, &p, &hook), Probe::Absent);
    if hip_backend_built() {
        assert!(
            matches!(&hip, Err(Refusal::NoHipDevice)),
            "unexpected HIP choice"
        );
    } else if cfg!(feature = "hip") {
        match &hip {
            Err(r) => assert_not_built_hip(r),
            Ok(_) => panic!("HIP must refuse"),
        }
    } else {
        assert!(
            matches!(&hip, Err(Refusal::NotBuiltHip)),
            "unexpected HIP choice"
        );
    }
    // `cpu` carries no list
    assert!(matches!(
        choose(&request(DeviceKind::Cpu, &p, &hook), Probe::Real),
        Ok(Choice::Cpu {
            reason: None,
            skipped,
        }) if skipped.is_empty()
    ));
}

// covers S19-R117
#[test]
fn the_hip_step_refuses_the_deepseek4_family_before_the_configured_program_runs() {
    let d = tempfile::tempdir().unwrap();
    let mark = d.path().join("hook-ran");
    let hook = vec!["touch".to_owned(), mark.display().to_string()];
    for name in ["deepseek4", "deepseek41"] {
        let _ = std::fs::remove_file(&mark);
        let p = header_only(d.path(), name);
        let named = |r: &Refusal| {
            if hip_backend_built() {
                matches!(r, Refusal::Architecture(m) if m.contains(&format!("not {name}")))
            } else {
                matches!(r, Refusal::NotBuiltHip)
            }
        };
        let hip = choose(&request(DeviceKind::Hip, &p, &hook), Probe::Real);
        assert!(hip.as_ref().is_err_and(&named), "{name}: {:?}", hip.err());
        assert!(
            !mark.exists(),
            "{name}: before_load ran for a refused HIP file"
        );
        // `auto` still lists the HIP refusal first; Vulkan now has a deepseek4 family path and may run the hook
        let (_, skipped) = fallback(choose(&request(DeviceKind::Auto, &p, &hook), Probe::Real));
        assert_eq!(skipped[0].backend, "hip");
        assert!(named(&skipped[0].reason), "{name}: {:?}", skipped[0]);
    }
}

// covers S19-R117
#[cfg(all(feature = "hip", feature = "gpu"))]
#[test]
fn auto_runs_the_before_load_program_once_when_the_hip_step_fails_after_it() {
    // a header-only `qwen35moe` file passes every option check of both device steps and fails to load in each, after the hook: the hook must not run again
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35moe");
    let marker = d.path().join("hook-ran");
    let hook = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        format!("echo x >> {}", marker.display()),
    ];
    let _ = choose(&request(DeviceKind::Auto, &p, &hook), Probe::Real);
    let runs = std::fs::read_to_string(&marker)
        .unwrap_or_default()
        .lines()
        .count();
    assert_eq!(runs, 1, "the hook ran {runs} times");
}

// covers S13-R006
#[cfg(feature = "hip")]
#[test]
fn the_before_load_program_of_a_hip_start_is_logged_and_its_error_named_once() {
    if !hip_backend_built() {
        eprintln!("SKIP: the HIP backend is not built");
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen35moe");
    let run = |script: &str| {
        let hook = ["sh", "-c", script].map(str::to_owned);
        let sink = logs::Sink::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(sink.clone())
            .with_ansi(false)
            .finish();
        let r = tracing::subscriber::with_default(subscriber, || {
            reason(choose(&request(DeviceKind::Hip, &p, &hook), Probe::Real)).to_string()
        });
        let log = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
        (r, log)
    };
    let (_, log) = run("echo freed 3 GiB");
    assert!(
        log.contains("before_load hook output: freed 3 GiB"),
        "{log}"
    );
    let (error, _) = run("echo no room >&2; exit 3");
    assert!(error.contains("no room"), "{error}");
    assert_eq!(error.matches("before_load").count(), 1, "{error}");
}

// covers S19-R149
#[cfg(feature = "hip")]
#[test]
fn the_vram_governor_needs_a_per_expert_placement_and_stands_in_for_the_budget() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    // alone: refused by name, it has nothing to resize
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string().contains(
            "device.vram_governor needs device.expert_profile or device.expert_adapt_every"
        ),
        "{r}"
    );
    // with the adaptive pass and no `device.expert_cache_mib`: the budget refusal no longer applies
    spec.expert_adapt_every = Some(8);
    let r = reason(choose(&spec, Probe::Real));
    if !hip_backend_built() {
        assert_not_built_hip(&r);
    } else {
        assert!(
            !r.to_string().contains("needs device.expert_cache_mib"),
            "{r}"
        );
        assert!(!r.to_string().contains("device.vram_governor needs"), "{r}");
    }
}

// covers S19-R149
#[test]
fn the_wgpu_engine_refuses_the_vram_governor_by_name() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    let mut spec = request(DeviceKind::Gpu, &p, &hook);
    spec.vram_governor = Some(true);
    let r = reason(choose(&spec, Probe::Real));
    assert!(
        r.to_string()
            .contains("device.vram_governor applies to the HIP engine only"),
        "{r}"
    );
}

// covers S19-R149
#[cfg(feature = "hip")]
#[test]
fn the_vram_governor_is_on_by_default_with_a_per_expert_placement() {
    let d = tempfile::tempdir().unwrap();
    let p = header_only(d.path(), "qwen3moe");
    let hook: Vec<String> = Vec::new();
    // unset: a placement turns it on, so no budget is needed
    let mut spec = request(DeviceKind::Hip, &p, &hook);
    spec.expert_adapt_every = Some(8);
    let r = reason(choose(&spec, Probe::Real));
    if !hip_backend_built() {
        assert_not_built_hip(&r);
    } else {
        assert!(
            !r.to_string().contains("needs device.expert_cache_mib"),
            "{r}"
        );
    }
    // unset without a placement: off, and nothing is refused for it
    let spec = request(DeviceKind::Hip, &p, &hook);
    let r = reason(choose(&spec, Probe::Real));
    if !hip_backend_built() {
        assert_not_built_hip(&r);
    } else {
        assert!(!r.to_string().contains("device.vram_governor"), "{r}");
    }
    // the wgpu engine refuses only an explicit `true`
    let spec = request(DeviceKind::Gpu, &p, &hook);
    let r = reason(choose(&spec, Probe::Real));
    assert!(!r.to_string().contains("device.vram_governor"), "{r}");
}
