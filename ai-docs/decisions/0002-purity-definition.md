# 0002: "Pure Rust" means no non-Rust code of our own

Status: accepted (user choice); **amended by ADR 0019 at the user's request** (the optional HIP backend vendored upstream MIT HIP/CUDA kernels; no llama.cpp/ggml was linked). **Amended by ADR 0061 (2026-12-31):** the HIP and wgpu crates are retired; GPU kernels are written in Rust for rust-gpu where supported, with named GLSL exceptions (currently the integer-dot matvec kernels), all compiled to SPIR-V by `strata-vulkan`. No other-language kernel sources remain in the tree.

**Decision:** all code we write is Rust. FFI to vendor GPU SDKs (CUDA/HIP runtime, via bindings crates) is allowed.
GPU kernels are the open question: HIP/CUDA kernels are normally C++. Candidates, to be decided by a Phase 4 spike
(new ADR then): (a) Rust GPU kernels via rust-gpu/rust-cuda-style toolchains, (b) wgpu/Vulkan compute shaders (WGSL),
(c) hand-written device assembly/PTX emitted from Rust. Until then kernels are not committed to any option.

**Not allowed:** vendoring upstream C++/CUDA kernels as our own sources, or linking llama.cpp/ggml.

**Amendment (user decision): WGSL is allowed in optional device crates.** The strict "all Rust" rule holds for
the default build, the engine, server and CLI. Inside optional device-backend crates (`strata-gpu`: WGSL shaders through
wgpu; `strata-hip`: vendored HIP kernels) kernel source text in the device language is accepted. Porting the kernels to
Rust (rust-gpu style) was not rejected, only deferred: it is unproven and unmeasured. A later experiment may compare it
with WGSL for speed and effort; until then WGSL stands. Invalidated if: that experiment shows a Rust-kernel path of equal
speed at acceptable cost and the user then prefers it.

**Invalidated if:** the spike shows no Rust-only kernel path reaches usable speed; then revisit (e.g. allow a small C++ kernel crate).

**Amendment.** The user asked for the native AMD backend ("Lets build the HIP backend"). `strata-hip`
(ADR 0019) was opt-in and vendored upstream Strata's MIT HIP/CUDA kernel sources unchanged, with attribution; the rest of
the crate was Rust and FFI. This was the "small C++ kernel crate" the invalidation clause anticipated, scoped to one
optional backend. The default build and the portable device path (`strata-gpu`, WGSL through wgpu) remained Rust-only.

**Final state (2026-12-31, ADR 0061).** Both optional backends (`strata-hip` and `strata-gpu`) are retired from the
tree; the sole GPU backend is `strata-vulkan`, whose kernels are rust-gpu Rust and the documented GLSL exceptions
(integer dot product). The purity rule for code we write still holds; the GLSL exception is the small, reviewed set
named in ADR 0061, not a return to vendored C++ kernels.
