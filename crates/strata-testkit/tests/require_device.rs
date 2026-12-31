//! `STRATA_REQUIRE_DEVICE`: when a device test that finds no device may pass (S27-R026).
#![allow(missing_docs)]

use strata_testkit::require::{SWITCH, verdict};

const WHY: &str = "no Vulkan device";

// covers S27-R026
#[test]
fn a_test_without_a_device_that_nobody_requires_skips() {
    for switch in [None, Some(""), Some(" ")] {
        assert_eq!(
            verdict(switch, "vulkan", WHY),
            Ok(format!("SKIP: {WHY}")),
            "{switch:?}"
        );
    }
}

// covers S27-R026
#[test]
fn a_test_without_a_required_device_fails_and_says_why() {
    for switch in ["vulkan", " vulkan ", "vulkan,"] {
        let e = verdict(Some(switch), "vulkan", WHY).expect_err(switch);
        for part in [SWITCH, "vulkan", WHY] {
            assert!(e.contains(part), "{switch:?}: {part}: {e}");
        }
        assert!(!e.contains("SKIP"), "{e}");
    }
}

// covers S27-R026: a misspelt or retired name must not switch the check off
#[test]
fn a_name_that_is_no_backend_fails_whatever_is_missing() {
    for switch in [
        "vulcan",
        "hip",
        "gpu",
        "hip,vulcan",
        "vulcan,hip",
        "HIP",
        "1",
        "vulkan cpu",
    ] {
        let e = verdict(Some(switch), "vulkan", WHY).expect_err(switch);
        assert!(e.contains(SWITCH), "{switch:?}: {e}");
        assert!(e.contains("vulkan"), "no list of names: {e}");
    }
}
