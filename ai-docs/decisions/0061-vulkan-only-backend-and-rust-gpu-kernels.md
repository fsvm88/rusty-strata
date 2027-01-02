# ADR 0061: native Vulkan is the single GPU backend; kernels move to rust-gpu where supported

Status: accepted, implemented: `strata-hip` and `strata-gpu`, their features, `--device hip|gpu` and their CI steps are
deleted. The GPU paths are CPU + Vulkan only. Supersedes ADR 0019 and ADR 0026 and the HIP-specific ADRs. The kernel
move to rust-gpu is partial.

## Context
The native Vulkan engine (ADR 0047) matched or beat HIP on the models both ran (Bonsai 27B, NemoChonk). What remained of
HIP was coverage (Qwen4 and other families, expert placement machinery), and wgpu failed real-file parity. The user chose
to port everything to Vulkan, then retire both.

## Decision
1. **One GPU backend, `strata-vulkan`.** `--device auto` tries Vulkan (for `nemochonk`, the Vulkan offload, ADR 0058),
   then the CPU engine, and logs why it skipped Vulkan. The CPU engine and `strata-reference` stay as fallback and oracle.
2. **Kernels: rust-gpu first, GLSL as the documented exception.** The host layer is Rust over `ash`. GLSL (`glslc`) is for
   what rust-gpu cannot express or validate on this target (integer dot product) or a measured regression.
3. **Current state:** most kernels are still GLSL: 144 `.comp` files in `crates/strata-vulkan/shaders/` against 74 compute
   entry points in `shaders/rust/`. `build.rs` states that GLSL holds the exception list **and the kernels not yet
   ported**. Without `glslc` the GLSL table is empty; the Rust table is always required.

## W0: rust-gpu capability results (rust-gpu 0.11.0, `spirv-unknown-vulkan1.3`, RX 9070 XT / RADV)
| Capability | Result |
|---|---|
| storage buffers, push constants, invocation ids | works |
| subgroup ops with required size 32; workgroup memory, barriers, atomics | works |
| f16, f64 | works (f64 only where the device has it) |
| cooperative matrix 16x16x16 f16 -> f32 | works |
| integer dot product (`OpSDot`, packed 4x8) | **fails**: no safe API; inline SPIR-V `asm!` crashes the rust-gpu linker |

Consequences for the build: `cargo-gpu-install` and `spirv-builder` 0.11 in `build.rs` compile the shader crate with its
own pinned nightly (installed by rustup, backend cached in `~/.cache/rust-gpu`); the workspace stays on stable. A cold
build needs network. A Rust entry point must be named `main` (`entry_point_name = "main"`): a module without it crashed
RADV's pipeline creation with no error. Capabilities are crate-wide, which did not block pipelines that use fewer.

Exception added 2027-01-02: the `gdp_*` and `stream_*` kernels and `exact.glsl` of `nemochonk`'s device graph need `shaderFloat64`, and
rust-gpu's capabilities are crate-wide, so asking for it there would change every Rust module. The graph's
`matvec_f32_exact` needs no `shaderFloat64`; it is GLSL only to stay with the graph's other kernels.

## Alternatives
GLSL only (rejected as the default, kept as the exception); `krnl` (old toolchain, no cooperative matrix); wgpu/WGSL
(slower, no matrix cores, failed parity); keeping HIP for MoE placement (only the machinery was needed, ported as the
first item, Qwen4).

## Consequences and invalidation
A second toolchain for shaders. Vulkan is required for any GPU use: there is no HIP fallback. If rust-gpu stops building
with a workable toolchain, the affected kernels stay GLSL. ADR 0002's "no non-Rust code of our own" is amended for the
GLSL kernels.
