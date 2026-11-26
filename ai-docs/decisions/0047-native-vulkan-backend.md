# 0047: A native Vulkan backend for the Ternary Bonsai path

Date:. Status: stages 1 and 2 built (the runtime, and the prompt GEMM of the 2-bit weights at 61-70 TFLOP/s); the kernel set and the engine are not started.

## Context

ADR 0046 brought Ternary Bonsai to the wgpu engine (Vulkan through wgpu, RADV): decode 48 tok/s (the PrismML fork's Vulkan backend: 55.1 on the same card) but prefill about 150 tok/s against the fork's 1,146 (pp256). The profile says what is left: the 16-token tiled kernels are ALU-bound, and the fork's number comes from the matrix cores (`VK_KHR_cooperative_matrix`, the f16 and int8 16x16 forms). wgpu 30 cannot express them (`EXPERIMENTAL_COOPERATIVE_MATRIX` is 8x8 f32 only). The user decided (asked as a new-subsystem check-in) on a **full native Vulkan backend**, decode and prefill, rather than a prefill-only add-on, a wait for wgpu, or other work.

## Decision

A new crate `strata-vulkan`: the Vulkan API through `ash` (the version wgpu-hal already pulls in), GLSL kernels compiled to SPIR-V by `glslc` at build time (`build.rs`, a stub without `glslc` like the HIP crate without `hipcc`), no wgpu. Stages, each with its own measurement and commit:

1. **Runtime and probe (built).** Instance, device (compute queue; the features the kernels need: 16- and 8-bit storage, float16 and int8 arithmetic, the Vulkan memory model, subgroup size control, integer dot product, push descriptors), device-local buffers, compute pipelines with push descriptors and a required subgroup size, timestamps; `coop_shapes()` reports the device's cooperative-matrix configurations. Findings on the RX 9070 XT (RADV): f16 x f16 -> f32 and f16 -> f16, bf16 and fp8 inputs, and **int8 (signed and unsigned) x int8 -> int32 saturating or not, all 16x16x16**, subgroup sizes 32 and 64. A deliberately naive GLSL kernel (global-memory `coopMatLoad`, 64x64 workgroup tile, no shared memory) reaches **37 TFLOP/s f16** at 4096^3 and 22 at the 4096 x 17408 x 5120 shape (`tests/coopmat_bench.rs`, hand-run). The Bonsai prompt costs about 54 GFLOP per token, so 37 TFLOP/s is about 690 tok/s before any tuning and the int8 form should do better.
2. **Prompt GEMM kernels.** The 2-bit Bonsai matrices (the `Pq2x` form of ADR 0046 item 9, or an int8-tile form of it) as the A operand dequantised in shared memory, activations as f16 or Q8 tiles, int32/f32 accumulation with the per-group scales applied per tile; shared-memory tiling and double buffering; checked against the CPU kernels on identical quants.
   **Stage 2 built:** `gemm_pq2x_f16.comp` (`tests/gemm_pq2x.rs`): `Y[t][r] = sum_k X[t][k] (f16) * W[r][k]` with `W` in the shared aligned layout (`strata_gguf::pq2x`, moved out of the wgpu loaders so both engines use one definition): a 64 x 64 tile per workgroup of 4 subgroups, each k step of 64 dequantises the weight tile into shared memory as f16 (exact), activation tiles load straight from global memory into the cooperative-matrix operand, f32 accumulation. Correct against a CPU reference on the unpacked weights and the f16 activations (relative error 1e-6, three shapes). Rate on the 27B model's layer shapes (hand-run `the_pq2x_gemm_rate`): 256 x 17408 x 5120 **61.5 TFLOP/s**, 256 x 5120 x 17408 64.1, 512 tokens 68.6 / 70.2, with plain single-buffered shared-memory tiling: the GEMMs alone are about 1,200 tok/s of prefill at 27B x 2 flops a token, so the stage-2 criterion (about 400 tok/s) is met with room for the rest of the prompt path. Not yet done in the kernel: int8 tiles (the device also exposes them), double buffering, bigger tiles.
   **Stage 3 begun:** the runtime records reusable command buffers (`Recorder`: dispatches over buffer sub-ranges with `Bind`, barriers, copies, resubmission) and has persistent host-visible buffers (`HostBuffer`), so a token is one cached command buffer fed through a mapped input; `tests/recorder.rs` runs copy, barrier, GEMM, copy twice with new host input (exact against the CPU reference). The kernels and the engine are still to write.
3. **The kernel set and the engine.** GLSL ports of what the wgpu engine runs per token (RMS norm, Hadamard, activation quantisation, the 2-bit matvec, the cell-split attention, rope, the delta-net conv, gates and recurrence, the head), the GGUF loader and weight upload, the sequence engine (`Hybrid35Engine`'s role: embedding and the sampler on the host, everything else on the device, a cached command buffer per token), the chunked prompt path on the GEMM kernels, slot save and restore, `--device vulkan` in the CLI and server with the refusal list of S19-R073.
4. **Parity and tuning**: against the CPU engine on the real files (teacher forced, as `bonsai_real_gpu`), against the fork's Vulkan backend on speed, then the decode kernels (subgroup operations and the int8 dot product).

## Alternatives considered

- Native Vulkan only for the prompt GEMMs inside the wgpu engine (raw Vulkan commands recorded into wgpu's encoder through `as_hal`): less code, but two runtimes sharing one command stream and one memory tracker, and decode would stay on wgpu. The user chose the full backend.
- Waiting for wgpu to expose the f16/int8 cooperative matrices: no date.
- More tuning of the WGSL tiled kernels: bounded at a few percent (ADR 0046 items 11-12).

## What would invalidate it

A driver where `VK_KHR_cooperative_matrix` is absent (the crate then reports no device and the wgpu engine stays); a measurement showing the cooperative-matrix GEMM under about 400 tok/s of prefill after tiling (stage 2 decides whether stages 3 and 4 continue).

## Not done

Everything after stage 2: the kernel set (norms, Hadamard, quantisation, the decode matvec, attention, the delta net, rope), the loader, the engine, the CLI and server wiring, parity and speed against the fork.
