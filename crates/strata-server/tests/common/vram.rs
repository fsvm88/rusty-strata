//! The other-process memory holders of the offload pressure tests (S27-R011, S27-R025). Each test binary keeps its
//! own `#[cfg]`-attributed test functions with the names the `Holder` children are started under; their bodies live here.

/// Holds `bytes` of device memory through the HIP runtime until the test driver says otherwise.
#[cfg(feature = "hip")]
pub fn hold_hip_memory() {
    strata_testkit::vram::hold_when_asked(|bytes| {
        let hip = strata_hip::Hip::open().unwrap();
        (hip.alloc(usize::try_from(bytes).unwrap()).unwrap(), hip)
    });
}

/// Holds `bytes` of device memory through a Vulkan buffer until the test driver says otherwise.
#[cfg(feature = "vulkan")]
pub fn hold_vulkan_memory() {
    strata_testkit::vram::hold_when_asked(|bytes| {
        let vk = strata_vulkan::Vulkan::new().unwrap();
        (vk.buffer(bytes).unwrap(), vk)
    });
}
