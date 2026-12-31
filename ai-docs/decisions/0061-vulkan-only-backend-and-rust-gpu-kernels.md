# 0061: Native Vulkan is the single GPU backend; kernels move to rust-gpu where supported

Status: **accepted (user, 2026-12-28); implemented (2026-12-31)**: queue item 19 deleted `strata-hip` and `strata-gpu`,
their features and device paths; the GPU paths are CPU + Vulkan only. Implementation is queued in
[`research/vulkan-port-queue.md`](../research/vulkan-port-queue.md). **W0 (the rust-gpu capability/build spike)
is done; results in the addendum below** (most features work; integer dot product is not expressible in rust-gpu
0.11 and stays a named GLSL exception). ADR 0019 (HIP backend), ADR 0026 (two device backends)
and the HIP-specific ADRs are marked superseded (2026-12-31).

## Context

`strata-vulkan` (native Vulkan through `ash`, ADR 0047) now matches or beats HIP on both models they share:
Bonsai 27B in server chat (Vulkan Q2_0 84.3-85.7 against HIP 71.0 tok/s, PTQ1_0 91.2-92.1 against 68.3-69.7) and
NemoChonk (freshbench reply rate 28.7 / 29.0 against HIP 25.4 / 27.8; prompt 2,624 tokens 99.4 against 83.4 tok/s).
The remaining reason to keep `strata-hip` is coverage, not speed: Qwen4-35B-A3B and thirteen other families have
no Vulkan engine, and the device expert placement/governor/host-LRU/CPU-pool machinery is HIP-only. `strata-gpu`
(wgpu/WGSL) is slower, fails the real-file parity cap (S19-R079) and is superseded by the native Vulkan engine.

The user's choices for the port (2026-12-28):
1. Port Qwen4 and every other architecture to Vulkan, one architecture per work item, in
   [`research/vulkan-port-queue.md`](../research/vulkan-port-queue.md).
2. Kernel source: **rust-gpu** (Rust -> SPIR-V) wherever its features and speed allow; **GLSL** stays only as a
   deliberate, documented escape hatch where no rust-gpu/Vulkan equivalent exists (or where a kernel cannot be
   expressed without an unacceptable gap).
3. Retire **both** `strata-hip` and `strata-gpu`/wgpu after per-architecture parity: the GPU paths become CPU +
   Vulkan only. The CPU engine and `strata-reference` stay (the oracle and the fallback).

Note on the current state: the Vulkan crate is **not** full Rust today. The host layer (`crates/strata-vulkan/src`,
about 6.7k lines, `ash 0.38`) is Rust; the kernels are 92 GLSL files (about 2.9k lines) compiled by `glslc` in
`build.rs`. Moving kernels to rust-gpu changes that, not the host runtime.

## Decision

1. **One GPU backend: `strata-vulkan`.** New device work goes into the native Vulkan crate. `strata-hip` and
   `strata-gpu` stay buildable and tested as fallbacks until their architecture's Vulkan item is done, then are
   removed by queue item 19 (crates, features, `--device hip|gpu`, options, CI steps, docs). `--device auto` then
   tries Vulkan (and the Vulkan offload for `nemochonk`) then the CPU engine. The CPU engine and `strata-reference`
   are unchanged.

2. **Kernels: rust-gpu first, GLSL as an exception.** New kernels for the port and ported existing kernels are
   written in Rust for rust-gpu (`spirv-std`, `#![no_std]`, a `spirv-unknown-vulkan1.3`-class target) and loaded
   as SPIR-V by the existing ash host. GLSL (`glslc`) is kept only for:
   - a feature the rust-gpu version cannot express or validate on this target (for example cooperative matrix,
     integer dot product, subgroup operations, f16/f64 or shared-memory forms if the W0 spike finds a gap);
   - a measured performance regression that cannot be fixed in the Rust shader.
   Every GLSL exception is named with its reason in this ADR's addendum or the queue item; it is the "unsafe"
   escape hatch, not a default. Existing GLSL kernels are ported when their architecture item touches them;
   during the migration both kinds of SPIR-V sit in the same shader table.

3. **W0 spike before the architecture items.** Test rust-gpu on the features these kernels need (storage buffers,
   push constants, workgroup memory and barriers, atomics, subgroup intrinsics with required subgroup size, f16,
   f64, cooperative matrix `SPV_KHR_cooperative_matrix`, integer dot product via inline SPIR-V asm or a GLSL
   exception) and settle the build/CI integration: rust-gpu requires a pinned nightly toolchain (0.11 uses
   `nightly-2026-08-15`, `main` `nightly-2026-09-25`) and a matching `spirv-std`/`spirv-builder`, while the
   workspace pins stable `1.98.1`. The options to measure are `cargo-gpu-install`/`spirv-builder` in
   `strata-vulkan`'s `build.rs` (network/cache cost in CI and packaging) and precompiled SPIR-V assets checked
   into the tree plus a dev command to regenerate them (stable builds, a separate generator step). The spike
   records the supported/exception feature table, a first kernel tested through the ash host, speed against the
   GLSL equivalent, and the chosen build path.

4. **Port order and gates.** The architecture order, per-item scope, synthetic/real-file evidence and acceptance
   rules are in the queue file. Nothing old is deleted before every architecture that uses it is on Vulkan and
   its gate has passed; item 19 is the only deletion step.

## Alternatives considered

- **Keep GLSL entirely.** Fastest to finish the port and reuses the tuned shaders, but does not meet the user's
  preference for Rust kernels; rejected as the default, retained as the exception escape hatch.
- **`krnl`** (safe Rust compute DSL on rust-gpu): pinned to `spirv-std 0.9.0` / `nightly-2023-05-27`, no
  cooperative-matrix or integer-dot API, older runtime; rejected as-is (see the previous review).
- **wgpu/WGSL as the portable path**: slower, cannot express cooperative matrices, fails real-file parity
  (S19-R079); rejected by the user.
- **Keep HIP for MoE/expert placement**: unnecessary for speed after the NemoChonk Vulkan result; its value is
  the machinery to port, which is queue item 1 work.

## Invalidation

- If the W0 spike shows rust-gpu cannot build with a workable toolchain story (or cannot express the needed
  Vulkan features without a large GLSL exception set), the decision is revisited: the fallback is GLSL for the
  affected kernels (already allowed) or, if that becomes most of the kernel set, record a GLSL-kept decision
  before the architecture ports start.
- If a ported architecture cannot reach usable speed or memory on Vulkan, its item stays open and the HIP
  fallback stays; retirement waits.
- Whatever ADR 0002 says about "no non-Rust code of our own" is satisfied for rust-gpu kernels and amended for
  the named GLSL exceptions.

## W0 spike addendum (2026-12-28): results

Spike run in a scratch workspace (`/tmp/opencode/rgspike*`, not committed) against rust-gpu **0.11.0**
(`spirv-std`, `spirv-builder`, `cargo-gpu-install` 0.11.0), target `spirv-unknown-vulkan1.3`, on the host stable
toolchain (workspace's 1.98.1) with the RX 9070 XT / RADV device through `strata_vulkan::Vulkan::pipeline` +
`dispatch`. Kernels were run on the device and checked against CPU values unless marked.

| Capability | Result |
| --- | --- |
| storage buffers at set 0 bindings, push constants, `global_invocation_id` | works (`add` f32 kernel correct on device) |
| `subgroup_local_invocation_id`, `subgroup_size`, `arch::subgroup_i_add`, pipeline with `Some(32)` | works (two subgroup sums correct) |
| `#[spirv(workgroup)]` shared memory, `workgroup_memory_barrier_with_group_sync`, `arch::atomic_i_add` (Workgroup scope) | works (64-lane sum 2016) |
| `f16` (`#![feature(f16)]`, `Capability::Float16`) | works (`half_add` correct) |
| `f64` (`Capability::Float64`) | works with `Vulkan::new()` (which enables shaderFloat64 where available); not tested on `new_without_float64` |
| cooperative matrix 16x16x16 `f16` x `f16` -> `f32` load / `mul_add` / store (`spirv_std::cooperative_matrix`, `Capability::CooperativeMatrixKHR` + `Float16` + `StorageBuffer16BitAccess`, extension `SPV_KHR_cooperative_matrix`) | works (16x16x16 GEMM correct on device) |
| integer dot product (`OpSDot ... PackedVectorFormat4x8Bit`) | **fails**: no safe `spirv-std` 0.11 API; inline SPIR-V `asm!` ICEs the rust-gpu 0.11 linker (`spirv_type_constraints.rs` models SDot operands as vectors; `unreachable` panic at `linker/specializer.rs:1980`). The `main` checkout (2026-12-09) has the same constraint. |

Build/toolchain findings:
- `cargo-gpu-install` in a build script (upstream template style) compiles the shader crate with its pinned
  nightly (`nightly-2026-08-15` for 0.11, installed automatically by rustup on first use; it did not exist on this
  machine before), caches the codegen backend in `~/.cache/rust-gpu/codegen/0_11_0` (~39 MB). First build in the
  spike took about 2 min (build-dependencies + backend); incremental shader rebuilds took under 1 s. The stable
  workspace toolchain is untouched; the host `cargo build`/`cargo test` ran on 1.98.1. Requires network (crates
  + rustup) on a cold build; offline/CI cache behaviour was not tested.
- Entry point: `strata-vulkan::Vulkan::pipeline` creates pipelines with the entry name `main`; rust-gpu names an
  entry after the Rust function unless `entry_point_name = "main"` is given. A module whose only entry was
  `"add"` made `vkCreateComputePipelines` segfault inside RADV (no error returned) in the probe. Rust shaders
  must use `entry_point_name = "main"` until the host accepts an entry name (planned plumbing in item 1).
- `builder.multimodule = true` emits one `.spv` per entry; each entry carries `entry_point_name = "main"` for the
  current host (or the host is extended to choose the entry).
- Capabilities/extensions are crate-wide `-C target-feature` flags from `SpirvBuilder`; every module of a
  multi-module build declares all enabled ones. A non-cooperative kernel built with the cooperative-matrix
  capability enabled still created a pipeline and ran, so unused feature declarations were not a blocker, but
  per-shader crates/feature sets (or per-kernel crates in one workspace) keep the declarations accurate.
- **Chosen build path:** `cargo-gpu-install` + `spirv-builder` 0.11 in `strata-vulkan`'s build script (pinned
  versions), matching the upstream template; the precompiled-SPIR-V-asset alternative is kept as fallback if CI's
  network/toolchain install becomes a problem.
- **GLSL exceptions from W0:** integer dot product kernels (the int8-activation 2-bit/PTQ1 matvec family and
  any other `GL_EXT_integer_dot_product` kernel) stay GLSL for now; a Rust replacement (plain integer
  multiplies/shifts) is unmeasured and can be tried per kernel later. Everything else probed can be written in
  rust-gpu. Real-kernel speed against the existing GLSL kernels was not measured in W0; measure it when the first
  real kernel is ported (item 1).

## Consequences

- A second toolchain for shaders (isolated from the stable workspace build) or a generated-SPIR-V step; CI and
  packaging gain rust-gpu if build.rs is chosen.
- `strata-vulkan` gains a Rust shader crate and host plumbing for rust-gpu entry points (entry names, bindings,
  push constants layout) while keeping the tuned GLSL kernels until they are ported or listed as exceptions.
- `strata-hip` and `strata-gpu` remain in the tree until item 19; their ADRs, features and tests are removed then.
