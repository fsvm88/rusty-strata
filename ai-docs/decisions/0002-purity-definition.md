# 0002: "Pure Rust" means no non-Rust code of our own, except in GPU kernels

Status: accepted (user choice). The kernel-language part is decided by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md).

**Context:** the goal is a pure-Rust reimplementation. GPU kernels are normally written in another language.

**Decision:** all code we write is Rust; FFI to vendor runtimes through binding crates is allowed. Vendoring upstream
C++/CUDA kernels as our own sources, or linking llama.cpp/ggml, is not. GPU kernels are the exception: they live in
`strata-vulkan`, written in Rust for rust-gpu (`shaders/rust`) or in GLSL (`shaders/*.comp`, the ADR 0061 exception list
plus the kernels not yet ported; about 137 `.comp` files against about 74 Rust entry points). Both compile to SPIR-V in `build.rs`. Embedded third-party
web assets are not our code ([0017](0017-embedded-web-app-assets.md)).

**Alternatives:** rust-cuda (NVIDIA only; the target is AMD), WGSL through wgpu (tried and removed, 0009), vendored HIP
kernels (tried and removed, 0019), hand-written PTX or device assembly.

**Invalidated if** a kernel path in Rust cannot reach usable speed and the GLSL set stops being a small, reviewed
exception.
