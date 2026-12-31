# 0012: Multi-layer device graph, typed errors, teacher-forced comparison

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)** (wgpu code deleted).

**Decided:** typed device errors and a device-lost state, one arena per graph, one readback per token, and tests that
feed the device's own token and per-layer input to the CPU chain.

**Lesson that holds:** compare a device engine teacher-forced; a free-running comparison becomes meaningless after the
first divergence.
