//! `STRATA_REQUIRE_DEVICE`: when a device test that finds no device may pass (S27-R026).
#![allow(missing_docs)]

use strata_testkit::require::{SWITCH, verdict};

const WHY: &str = "no HIP device";

// covers S27-R026
#[test]
fn a_test_without_a_device_that_nobody_requires_skips() {
    for switch in [
        None,
        Some(""),
        Some(" "),
        Some("vulkan"),
        Some("gpu,vulkan"),
    ] {
        assert_eq!(
            verdict(switch, "hip", WHY),
            Ok(format!("SKIP: {WHY}")),
            "{switch:?}"
        );
    }
}

// covers S27-R026
#[test]
fn a_test_without_a_required_device_fails_and_says_why() {
    for (switch, backend) in [
        ("hip", "hip"),
        ("hip,vulkan,gpu", "hip"),
        ("hip,vulkan,gpu", "vulkan"),
        ("hip,vulkan,gpu", "gpu"),
        (" vulkan , hip ", "hip"),
        ("vulkan,", "vulkan"),
    ] {
        let e = verdict(Some(switch), backend, WHY).expect_err(switch);
        for part in [SWITCH, backend, WHY] {
            assert!(e.contains(part), "{switch:?}: {part}: {e}");
        }
        assert!(!e.contains("SKIP"), "{e}");
    }
}

// covers S27-R026: a misspelt name must not switch the check off
#[test]
fn a_name_that_is_no_backend_fails_whatever_is_missing() {
    for switch in [
        "vulcan",
        "hip,vulcan",
        "vulcan,hip",
        "HIP",
        "1",
        "hip vulkan",
    ] {
        for backend in ["hip", "gpu"] {
            let e = verdict(Some(switch), backend, WHY).expect_err(switch);
            assert!(e.contains(SWITCH), "{switch:?}: {e}");
            assert!(e.contains("hip, vulkan, gpu"), "no list of names: {e}");
        }
    }
}
