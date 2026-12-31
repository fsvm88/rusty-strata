# 0009: GPU kernels for the spike are wgpu compute shaders in WGSL (`strata-gpu`, optional)

Status: **retired by ADR 0061 (2026-12-31)**: the wgpu/WGSL spike and optional `strata-gpu` crate were deleted; the sole
GPU backend is native Vulkan (ADR 0047, ADR 0061). Historical status: **spike result, not accepted as a backend**. Approved by the maintainer as the S11-R013 spike (ADR 0002
candidate (b)). Nothing outside `crates/strata-gpu` depends on it. Whether the engine gets a GPU backend is a later decision.

**Decision.**
1. Kernels are WGSL compute shaders, run through wgpu on the Vulkan backend (RADV on testbox). Host code is Rust.
2. The crate is `crates/strata-gpu`, a workspace member that no other crate depends on. It is `unsafe`-free (`unsafe_code = "deny"`
   inherited). Tests need an adapter: without one they print `SKIP` and pass (`STRATA_TEST_GPU=0` skips explicitly). Benchmarks
   are `#[ignore]`.
3. Dependencies, pinned in `crates/strata-gpu/Cargo.toml`:
   - `wgpu = "30.0.1"` with `default-features = false, features = ["std", "vulkan", "wgsl"]`. No GLES, DX12 or Metal code is
     built. Its `rust-version` is 1.87, below the workspace's 1.98. The build graph (`cargo tree -p strata-gpu`) has 77 crates
     and no C or C++ source files and no build script that compiles C (checked).
   - `pollster = "0.4.0"` (block_on for wgpu's async adapter and device requests). No dependencies of its own.
   - dev-only: `rayon = "1.10.0"` (already in the workspace, used to print the CPU thread count in the benchmark).
   - Path dependencies: `strata-gguf` (block layouts, the IQ2_S table) and `strata-engine` (CPU references).
4. The IQ2_S grid comes from `strata_gguf::vecdot::iq2s_grid()`, a new accessor on the existing table. The table is not copied.
5. The shaders read GGUF bytes directly: Q8_0 (34-byte blocks) and IQ2_S (82-byte blocks) are uploaded unchanged and read with
   unaligned byte loads. Nothing is re-laid out on the host.

**Alternatives considered.**
- *HIP C++ kernels through FFI.* Rejected for the spike. ADR 0002 allows FFI to a vendor runtime, but the kernels would be C++
  source of our own, which 0002 forbids unless the spike shows no Rust-only path. This spike is that test, and a Rust-only path
  exists (below).
- *rust-gpu (Rust compiled to SPIR-V).* Not chosen. It needs a pinned nightly rustc_codegen_spirv toolchain, which conflicts
  with the stable `rust-version = "1.98"` pin, and its maintenance status is unclear. Re-check when a stable release exists.
- *rust-cuda.* Not chosen. NVIDIA only; the target is gfx1201 (AMD).
- *vulkano, or ash with hand-written SPIR-V.* Rejected. `ash` is raw Vulkan and needs `unsafe` at every call, which S11-R011 and
  ADR 0007 keep out of new code. `vulkano` is safe, but it is a much larger API than wgpu for compute-only work. Without naga,
  hand-written SPIR-V is more error-prone than WGSL.
- *Stay CPU.* This stays the default. The CPU path is the reference and the oracle for any GPU path. The numbers below say
  when the GPU path would be worth building.

**What the spike built and measured** (numbers in S11 R013 status; all from `crates/strata-gpu/tests/bench.rs`, release build,
weights rotated over 256 MiB so they come from memory, see the bench's module doc):
- Q8_0 matvec with f32 activations: worst relative error 1.1e-7 against the f64 reference over nine shapes (up to 70001 rows,
  past the 65535 dispatch limit). Kernel 23 us for 2048x4096 (388 GB/s, 60% of the nominal 644.6 GB/s).
- IQ2_S matvec with Q8_K activations: worst relative error 1.6e-7 against the CPU integer path over six shapes. Kernel 33 us
  for 2048x4096 (80 GB/s, 12% of nominal). The kernel is compute-bound: the per-byte unpacking and grid lookups dominate.
- Gated delta-net step: matches `delta_step` over 24 steps for three shapes (dk 16, 64, 128): worst output relative error 6.6e-7,
  worst state relative error 2.3e-7. Not timed.
- Dispatch cost: the GPU-side gap between consecutive dispatches is 5.5 to 7.2 us (timestamps). A batch of rotated dispatches
  costs 13 to 40 us per op in wall clock, against 5 to 33 us of kernel time.
- Host round trip: about 80 us for a 4-byte device-to-host copy (submit, wait, map). A kept staging buffer saves nothing
  measurable, so the cost is the submission and wait, not the allocation.

**Consequences.**
- No `unsafe`, so the allowlist (`ai-docs/unsafe-allowlist.txt`) is unchanged and ADR 0007 is unaffected.
- **Per op, in a batch, the GPU wins for attention-sized matrices.** 2048x4096 Q8_0: 30 us per op on the GPU against 269 us on
  the CPU with 32 threads (535 us on one thread). 2048x4096 IQ2_S: 40 us against 177 us (996 us on one thread). Expert-sized
  matrices win less: 13.5 us against 61 us for Q8_0, and 30 us against 46 us for IQ2_S.
- **Call by call, the GPU loses.** Every `matvec` pays about 80 us of round trip, so a call that uploads x and reads y takes
  131 to 196 us on the GPU against 46 to 269 us on the CPU. Only the attention-sized Q8_0 call beats the CPU
  (139 us against 269 us). A GPU decode path must keep activations on the device and read back once per token.
- Not shown: a whole token graph. The gap is 5.5 to 7.2 us per dispatch, so a token with several hundred dispatches would carry
  a few milliseconds of gap overhead on this machine. That is arithmetic, not a measurement of a model.
- **Comparability.** The GPU Q8_0 path multiplies f32 activations, and the CPU path quantises the activation to Q8_0 first.
  The two are different numerics, and the GPU path does not follow the S11-R002 contract (activation quantised to the weight
  type's `vec_dot_type`). A real backend would need the Q8_0 x Q8_0 integer form to be checked against the CPU reference.
- **Untested.** Subnormal f16 block scales: `unpack2x16float` may flush them to zero on the GPU, and the test data uses only
  normal scales. Not checked.
- **Purity question for the maintainer (ADR 0002).** The shaders are WGSL, non-Rust source text of our own. ADR 0002 lists
  WGSL as candidate (b) and does not rule it out, but 0002 also says "all code we write is Rust". This ADR reads 0002 as
  allowing WGSL shaders for the GPU kernels. The maintainer should confirm that reading before any backend depends on it.
  The Vulkan loader (`libvulkan.so`) is a system library opened at run time by `ash`. It is not vendored or compiled here,
  the same category as the HIP runtime that 0002 allows.

**What would invalidate it.**
- A tuned Q8_0 kernel does not stay near 60% of nominal bandwidth on decode shapes, or the IQ2_S kernel cannot be brought from
  12% to a usable fraction. Then the GPU path does not pay for the work.
- A whole-token device graph, measured on a real model, is slower than the CPU multi-thread path once the gap cost of its
  dispatches is included.
- wgpu or naga stops supporting Vulkan on RADV, or the crate needs `unsafe` in our code to keep working.
- The WGSL or wgpu route cannot express a needed feature portably (for example subgroup or matrix instructions for the IQ2_S
  inner loop). Then choose between a vendor-specific route and staying on the CPU.
- The maintainer rules that WGSL shaders break ADR 0002. Then use candidate (a) or (c), or stay on the CPU.
- The GPU numerics, f32 in WGSL, shift a full-model greedy decode away from the CPU reference beyond the S11 tolerance policy.
  Not tested here: the spike does not run a model.

**Purity ruled:** the user accepted WGSL in optional device crates (ADR 0002 amendment). The notes below that call it open are historical.

**Follow-up (spec S19, G1; the decision above stands, status still spike).**
- *Q8_0 contract.* The G1 device graph follows S11-R002 for Q8_0: activations are quantised on the device (S19-R003), so the "f32 activations" caveat above no longer applies to the layer path. The spike's `DeviceMatrix` Q8_0 kernel still takes f32 activations; it is kept as the spike bench, not used by the layer.
- *Whole-token graph, measured for one layer.* A 50.1 MB dense layer (2048 wide, FFN 6144, 22 dispatches) runs in 246 us of GPU pass time, and 438 us of wall time per token including host writes, submission, wait and readback (release build, RX 9070 XT, medians over 30 tokens). The CPU reference takes 1141 us for the same layer on 32 threads. That is 2.6x faster in wall time and 4.6x in pass time, for one cache-warm-optimistic layer. It is not a model measurement, so the invalidation condition (a whole-token graph slower than the CPU) is not met for one layer and remains open for a full model.
- *Numerics.* Per stage on the device's own inputs the layer matches the CPU ops to 4.4e-7. End to end, shapes A to C match to 2e-7. On shape D, one token has one attention-output quant one step off (a 5e-7 float difference upstream), which cascades to 13 FFN-input and 128 activation quant differences and gives 4.8e-3 at the output (S19-R010). The strict 1e-3 end-to-end target is therefore not met on every token; the flip-aware bound is the amended contract. No greedy decision is measured here (no model run), so the "shift a full-model greedy decode" condition is still open for G4.
- *Purity.* The shaders are still WGSL, and the maintainer has not ruled on it. G1 adds no new non-Rust source type; it adds more WGSL. Nothing built on it is accepted until the question is answered.
- *Memory.* No device buffer is allocated outside a layer or op runner, and every test drops its `Gpu` at its end. Bytes per layer are stated in S19-R011.

