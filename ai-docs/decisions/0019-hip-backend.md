# ADR 0019: the HIP (ROCm) backend

Status: **implemented, first slice**. The scope is a whole `qwen3moe` forward on an AMD GPU (layer-split to
fit a budget), with the CPU reference's arithmetic orders, a strict parity test on the synthetic fixture and a real-file
run on Qwen3-30B Q4_K_M under the 6 GB cap; the remaining device features of S19 (batched prefill, speculation, slots, the
other architectures) are not part of this slice.

## Context

`strata-gpu` is the wgpu/Vulkan device path (ADR 0009/0014/0015). It covers every shipped architecture, but it is a
portable backend, not the native AMD path: the upstream project's HIP build (`build-hip/`, `src/kernels/cuda/*.cu`
through `include/strata/hip_compat`) is a large, tuned kernel set. This machine has ROCm 7.2, `hipcc` and a gfx1201
card (RX 9070 XT, 16 GB), so a native backend can be built and measured here.

The upstream quantised matvec kernels are MIT and already written against the CUDA runtime behind a HIP compatibility
layer; they compile for gfx1201 unchanged. They are the fast path for every GGUF kind that has a kernel. The model graph
kernels (norm, rope, attention, router, SiLU) are small and were written here, with the CPU engine's exact orders
(S17c-U12), so a whole-model comparison can be strict instead of tolerance-bounded.

## Decision

**1. `strata-hip` is a separate optional crate** (like `strata-gpu`), with `strata-server/hip` and `strata-cli` feature
`hip`. A build without ROCm's `hipcc` compiles `hip/stub.c` instead: the API exists and every call reports
`HipError::Missing`, so the workspace builds everywhere. `--device hip` is an explicit choice; `auto` remains the wgpu
path's auto.

**2. The vendored kernels are the upstream Strata sources, unchanged, under MIT.** `hip/native_mmvq.cu`,
`hip/iq_kernels.cu`, `hip/s26_tsum.cuh`, `hip/include/strata/kernels/*`, `hip/include/strata/hip_compat/*` and
`hip/ggml/ggml-common.h` are copied from the read-only upstream checkout; `hip/README.md` and
`THIRD_PARTY_NOTICES.md` carry the attribution. `kernels.hip` is ours.

**3. The exact path is the CPU's arithmetic, not an approximation.** Q8_0 matvec: 8 exact lane sums of four products per
block, one fma per lane per block, ggml's `hsum_float_8` reduction. F32/F16/BF16 matvecs: 32 elements into four 8-lane
fma accumulators, ggml's reduction and the two compiled leftover forms. RMS norm accumulates in f64; QK norm + NEOX rope
use the fma forms; attention is one f32 dot per output dimension; softmax/SiLU use the `ggml_v_expf` polynomial per
8-group with a libm tail; the router is softmax + top-k with the CPU's tie order and normalisation floor. The whole-model
synthetic Q8_0 test is therefore **bit-identical** to the CPU engine (0 differing logits).

**4. The first slice is `qwen3moe` only, layer-split, one sequence.** `HipQwen3Moe` uploads every tensor of the first
`split` layers once, allocates their KV caches at the requested context, and runs one token at a time; the remaining
layers and the head run on the CPU reference (`forward_layers` + `head`) against the same GGUF, and the device's
residual stream crosses the bus once per token. `plan_split` chooses the largest prefix whose weights fit the free
memory minus `device.vram_reserve_mib`, capped by `device.vram_budget_mib`, with the embedding table and a 64 MiB scratch
allowance counted. It accepts F32/F16/BF16/Q8_0 tensors on the exact path and Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/Q2_0
through the native kernels (documented as tolerance-bounded, because they quantise activations to Q8_1 while the CPU uses
Q8_K/Q8_0). The embedding gather runs on the device for F32/F16/BF16/Q8_0 and as one host-dequantised row per token for
every other kind (no second full table). Other kinds, rope scaling and the server features listed below are typed
refusals, not silent fallbacks.

**5. Server scope.** `HipEngine` implements the same `Engine` trait: tokenizer/template, prompt reading, greedy or
sampled decoding with the engine sampler, stop ids, context-full errors, load/unload. It refuses speculation, MTP, prefix
cache, slot files, a KV window, an expert cache and rope scaling — each is a typed `--device hip` refusal. Requests are
serialized by a mutex.

## Evidence (RX 9070 XT, gfx1201)

- `crates/strata-hip/src/lib.rs`: device open/info; buffer round trip; exact F32 and Q8_0 matvecs bit-identical to
  `strata_engine`'s kernels.
- `crates/strata-hip/tests/qwen3moe_hip.rs`: whole-model Q8_0 **bit-identical** to the CPU engine over a prompt plus six
  greedy tokens; F32 4.6e-7 relative; tied head + F16 norm/router 1.7e-7; every vendored kind within 6.8e-3 on a 256x256
  matvec.
- `crates/strata-hip/tests/qwen3moe_real_hip.rs` (ignored, hand-run): the real **Qwen3-30B-A3B Q4_K_M** file, layer-split
  under 6144 MiB, puts **15 of 48 layers** on the device and runs the same five-token prompt as the CPU oracle:
  **top-1 5/5**, worst relative **5.479e-2 = 0.66x the file's own 8.309e-2 CPU float-order floor** (the S17b noise
  measurement), in 7.6 s including the load.
- `crates/strata-server/tests/hip_backed.rs`: `HipEngine` produces the CPU engine's tokens on the synthetic file; a
  prompt over the context is `EngineError::ContextFull`.
- Gates: workspace 1059 tests / 219 binaries; `scripts/ci.sh` also builds/tests the `hip` feature (stub builds without
  ROCm).

## Limits / next slices

- **Layer split only**: the leading prefix fits VRAM and crosses the bus once per token; there is no batching, and the
  CPU tail's speed dominates. `device.vram_reserve_mib` / `device.vram_budget_mib` choose the split (the 30B run used the
  6 GB cap); the split plan is an estimate from tensor bytes plus KV and a 64 MiB scratch, and an allocation failure is
  still possible if another process takes memory.
- One architecture (`qwen3moe`), one sequence, f32 KV only.
- No batched prefill, speculation, slot files, prefix cache, KV window or expert cache; no timing claim (the real-file run
  measures correctness, not speed).
- The native kernels are the upstream CUDA source through upstream's HIP compatibility layer; their numeric path is
  Q8_1, not the CPU's Q8_0/Q8_K. The exact path is bit-identical only for F32/F16/BF16/Q8_0 weights.
- Hosts without `hipcc` get the stub and `--device hip` refuses with `NotBuiltHip`; a host with the runtime but no visible
  AMD GPU refuses with `NoHipDevice`.
