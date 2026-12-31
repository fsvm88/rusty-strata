# 0009: wgpu/WGSL kernel spike

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)** (the `strata-gpu` crate is deleted).

**Decided:** try GPU kernels as WGSL compute shaders through wgpu in an optional crate.

**Lessons that hold:** on this card one host round trip costs about 80 us, so a call-by-call offload loses to the CPU and
activations must stay on the device for a whole token; a dispatch gap is 5.5-7 us; byte-wise unpacking makes quantised
kernels compute-bound (about 12% of nominal bandwidth for IQ2_S).
