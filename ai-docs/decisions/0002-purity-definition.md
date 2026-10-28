# 0002: "Pure Rust" means no non-Rust code of our own

Status: accepted (user choice).

**Decision:** all code we write is Rust. FFI to vendor GPU SDKs (CUDA/HIP runtime, via bindings crates) is allowed.
GPU kernels are the open question: HIP/CUDA kernels are normally C++. Candidates, to be decided by a Phase 4 spike
(new ADR then): (a) Rust GPU kernels via rust-gpu/rust-cuda-style toolchains, (b) wgpu/Vulkan compute shaders (WGSL),
(c) hand-written device assembly/PTX emitted from Rust. Until then kernels are not committed to any option.

**Not allowed:** vendoring upstream C++/CUDA kernels as our own sources, or linking llama.cpp/ggml.

**Invalidated if:** the spike shows no Rust-only kernel path reaches usable speed; then revisit (e.g. allow a small C++ kernel crate).
