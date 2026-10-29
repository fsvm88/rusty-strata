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
