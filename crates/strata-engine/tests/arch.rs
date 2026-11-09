//! S17-R001: architecture registry.
#![allow(missing_docs)]

use strata_engine::arch::{Arch, ArchError};

// covers S17-R001
#[test]
fn known_architectures_resolve_and_unknown_ones_list_the_supported() {
    assert_eq!(Arch::from_name("qwen35moe").unwrap(), Arch::Qwen35Moe);
    assert_eq!(Arch::from_name("qwen4exp").unwrap(), Arch::Qwen4Exp);
    assert_eq!(Arch::from_name("qwen3moe").unwrap(), Arch::Qwen3Moe);
    assert_eq!(Arch::Qwen4Exp.name(), "qwen4exp");
    for a in Arch::ALL {
        assert_eq!(Arch::from_name(a.name()).unwrap(), *a, "names round-trip");
    }
    let e = Arch::from_name("llama").unwrap_err();
    assert!(matches!(e, ArchError::Unsupported { .. }));
    let msg = e.to_string();
    assert!(
        msg.contains("llama") && msg.contains("qwen35moe") && msg.contains("qwen4exp"),
        "{msg}"
    );
    // no silent fallback for look-alikes or empty names
    assert!(Arch::from_name("Qwen35MoE").is_err());
    let e = Arch::from_name("").unwrap_err().to_string();
    assert!(e.contains("general.architecture"), "{e}");
}

// covers S17e-R011
#[test]
fn gpt_oss_resolves_by_name_and_is_listed_in_the_supported_families() {
    assert_eq!(Arch::from_name("gpt-oss").unwrap(), Arch::GptOss);
    assert_eq!(Arch::GptOss.name(), "gpt-oss");
    let msg = Arch::from_name("gpt-oss2").unwrap_err().to_string();
    assert!(msg.contains("gpt-oss"), "{msg}");
}

// covers S17f-R011
#[test]
fn deepseek2_resolves_by_name_and_is_listed_in_the_supported_families() {
    assert_eq!(Arch::from_name("deepseek2").unwrap(), Arch::Deepseek2);
    assert_eq!(Arch::Deepseek2.name(), "deepseek2");
    let msg = Arch::from_name("deepseek3").unwrap_err().to_string();
    assert!(msg.contains("deepseek2"), "{msg}");
}

// covers S17g-R011
#[test]
fn deepseek32_resolves_by_name_and_is_listed_in_the_supported_families() {
    assert_eq!(Arch::from_name("deepseek32").unwrap(), Arch::Deepseek32);
    assert_eq!(Arch::Deepseek32.name(), "deepseek32");
    let msg = Arch::from_name("deepseek5").unwrap_err().to_string();
    assert!(msg.contains("deepseek32"), "{msg}");
}

// covers S17h-R011
#[test]
fn deepseek4_resolves_by_name_and_is_listed_in_the_supported_families() {
    assert_eq!(Arch::from_name("deepseek4").unwrap(), Arch::Deepseek4);
    assert_eq!(Arch::Deepseek4.name(), "deepseek4");
    let msg = Arch::from_name("deepseek5").unwrap_err().to_string();
    assert!(msg.contains("deepseek4"), "{msg}");
}
