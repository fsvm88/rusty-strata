# ADR 0047: a native Vulkan backend

Status: accepted and built. Extended by ADR 0061: `strata-vulkan` is the sole GPU backend, for every ported
architecture. Per-architecture notes are in `research/vulkan-engines.md`. This ADR records the design and the
measurements of the Ternary Bonsai path it started with.

## Context
The wgpu engine could not express the matrix-core forms needed for prefill (ADR 0046). The user chose a full native
Vulkan backend over a prefill-only add-on or waiting for wgpu.

## Decision
`strata-vulkan`: Vulkan through `ash`, a compute queue, device-local buffers, push descriptors, required subgroup sizes,
cooperative matrices (`VK_KHR_cooperative_matrix`), recorded reusable command buffers. Kernels are GLSL and rust-gpu
SPIR-V built by `build.rs` (ADR 0061). Stages: (1) runtime and probe, (2) the prompt GEMM, (3) the sequence engine,
slots, server wiring, MTP; then parity and tuning.

## Design of the Bonsai engine (stage 3)
- **Weights:** 2-bit packings in the 36-byte `Pq2x` form (ADR 0046 item 9); `PTQ1_0` stays in its own 28-byte blocks
  (**native PTQ1_0**; `STRATA_VK_PTQ1=repack` converts). Mapped file pages are dropped after upload.
- **Decode:** int8 activations, a dot-product 2-bit matvec (1 to 8 rows), Hadamard, norm and quantise fused into one
  dispatch, independent projections sharing one barrier (`STRATA_VK_JOIN=0` opts out), dedicated compute queue
  (`STRATA_VK_QUEUE=graphics` opts out).
- **Prompts:** chunks of up to 256 rows, 16x16x16 f16 cooperative-matrix GEMM with a 128-token tile above 64 rows,
  cooperative-matrix flash attention with an online softmax and 128 query rows per workgroup, split over cell ranges at
  2,048 cells and more.
- **Attention at decode:** split over 512-cell ranges, one workgroup per (KV head, row, range), then merged. The packed
  cache forms need head size 256 and 6 query heads per KV head.
- **KV formats:** f32, f16, int8, q4_0, k8v4 (`KvKind`), each matching the CPU engine's `KvStore` bit layout, so state
  moves in and out without conversion and slot files are the CPU engine's (version 3 writes each cache in its own form).
- **Verify windows:** up to `SNAP_ROWS = 4` rewind points per delta layer; a window row is bit-identical to a single step
  (windows of up to 8 rows use the same kernels as one token).
- **MTP:** ADR 0045; catch-up in blocks of 64 rows (`STRATA_MTP_BLOCK`).
- **Device loss:** a request failing with `ERROR_DEVICE_LOST` unloads the engine so the next one rebuilds it (matched on
  the error text; never provoked on hardware). No CPU fallback for this model: it would be slower than a reload.

## Measured (RX 9070 XT, RADV, `Ternary-Bonsai-2.5-27B`, MTP off unless said)
- Direct engine, `Q2_0`, f16 cache: prefill 1,529 tok/s at 1k-2k tokens, decode 61.6; at 21,000 tokens 1,333 and 52.1
  (f16) / 56.4 (q4). At 250,000 tokens q4: 554 tok/s average prefill, decode 15.4 (synthetic token ids; quality not
  checked).
- `PTQ1_0` native against repacked: about 1.5 GiB less device memory (6,338 MiB of weights against 7,864), decode about
  12% faster, prompt GEMM about 5% slower.
- CPU-engine parity: top-1 equal on teacher-forced runs, worst relative logit difference below 1e-2 for f32/f16 KV.
- **Memory-bound audit:** a cold matvec reads at 590-628 GB/s of the card's 640, so decode is weight-bandwidth bound;
  what is left is barrier drain (about 2.3 ms of a 16 ms token) and small kernels. Fewer weight bytes per token (a smaller
  packing, drafting) is the only large decode lever. Prefill GEMMs reach about 80 TFLOP/s and are arithmetic bound.

## Negative results (do not repeat)
- int8 prompt GEMM: 2.1-2.6x slower than f16 with per-32 activation scales.
- Prefetching the next matrix into the last-level cache beside latency-bound kernels: every variant slower.
- q4 decode attention on the matrix cores: 2.9x slower. Other layout, split and in-flight probes: at most 4%; a
  cheaper-to-decode cache format would not help (time follows bytes plus a format-independent per-cell cost).
- Token-tiled alpha/beta matvec: no gain.

## Desktop under load
A tiny graphics-queue submission waits under 2 ms behind the engine on the compute family, against 14 ms (decode) to
270 ms (prefill) on the graphics family (`tests/queue_latency.rs`). Repeated frame-rate runs showed the 144 Hz desktop at
full rate during decode; some earlier runs dropped frames for a cause not found. A low queue priority and pacing decode
made no difference. The user accepted this.

## Alternatives
Raw Vulkan GEMMs recorded into wgpu's encoder (two runtimes sharing one command stream); waiting for wgpu; tuning WGSL.

## Consequences and invalidation
Needs `VK_KHR_cooperative_matrix`. Summation orders differ between kernel forms (cooperative, split, scalar), so changes
there are checked by tolerance against the CPU engine and by bit equality between window and single-step rows. `/v1/vram`
applies to `qwen4exp` only (ADR 0056; since ADR 0063 also to the engines with an expert pool).
