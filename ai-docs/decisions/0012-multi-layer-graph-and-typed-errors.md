# 0012: Multi-layer device graph, typed errors and device-loss state, shared arena, teacher-forced comparison

Status: **accepted for the test-only G2c and G3a harness** (spec S19 R035..R046). Not a backend; no engine path
uses it. ADR 0009 still governs the WGSL question (open for the maintainer).

## Context

S19 G1 to G2b had one layer per graph, `unwrap`-free but panicking on wgpu validation, a device-lost state that was only a
failed poll, and one set of per-token buffers per layer. A model is N layers, a head and a token choice, and the comparison
with the CPU has to run over many tokens without one divergence making the rest meaningless.

## Decision

1. **Typed errors through error scopes, not through every helper.** Each constructor (and `Gpu::buffer`) runs inside wgpu's
   out-of-memory and validation scopes; the scope's error becomes the constructor's `GpuError` with its context. Errors
   outside a scope go to the uncaptured handler, which stores the first one; every entry point calls `Gpu::check` first.
   Size limits are checked on the host before the wgpu call (`BufferTooBig`). Device loss is a state set by the device-lost
   callback and by `Gpu::destroy`, and it wins over everything else in `check`.
2. **One arena per graph.** Per-token intermediates are one `Scratch` sized to the largest layer. Per layer stay the KV
   cache, the residual output and the expert ids and weights, because the comparison needs them per layer.
3. **One readback per token.** The graph ends with the device argmax (lowest index on ties) and copies each MoE layer's
   expert ids into one 8 + 4k byte buffer; the host reads that buffer once. The logits stay on the device (tests read them
   with extra submissions).
4. **Teacher-forced comparison.** The device's token is the next input on both sides. The CPU chain runs each layer on the
   device's own input, so each layer is checked by S19-R010 check 2 and by the routing rule of S19-R019, and the argmax by a
   margin derived from the logit bound. A free-running CPU decode is only used for timing.

## Alternatives considered

- **`Result` through every helper** (`attention`, `Acts::new`, `Step::new`): about 30 call sites for the same information the
  scopes give at the constructor boundary. Rejected for now; the scopes are checked by tests.
- **Free-running CPU comparison:** one disagreement makes every later token incomparable. Rejected for correctness; kept for timing.
- **Full logits per token:** a vocabulary of floats per token for a token id. Rejected for the production readback; the tests
  read the logits separately.
- **A separate arena per layer** (the status quo): measured at the bench shape, four layers hold 890,832 bytes of arena and
  the stack 251,632. Kept as the baseline in the tests.
- **Device embedding lookup:** not built; the host writes the embedding row (no loader yet, G3b).

## Consequences and measurements

- Greedy agreement 24/24 on the test stack; worst end-to-end 4.9e-7 per layer, no quant flip on any token (so the flip-aware
  bound was not exercised by the stack test). Timing at 2048 hidden, four layers: device 1336 us wall, 975 us GPU, CPU 7394 us.
- The arena saves about 0.64 MB at the bench shape, 0.2% of the device footprint; weights and KV dominate.
- Device loss is forced, not produced by a driver. The wgpu callback path is not tested separately.
- `OutOfMemory` is typed by construction and not injected; no test exhausts VRAM (1.5 GiB rule).
- Device argmax needs finite logits: WGSL leaves NaN unspecified. The tests check finiteness of the logits they compare.

## What would invalidate this decision

- A real device loss that does not reach the callback or `check` (then the forced test is not evidence; a driver test is needed).
- A driver whose error scopes drop validation errors raised by asynchronous work (then a submit scope is needed).
- A model whose layers need different attention shapes (then the arena and the shared rope table do not hold; S19-R041 is wrong).
- A vocabulary larger than 524,280 rows (the head's dispatch limit), or NaN logits from a real model.
