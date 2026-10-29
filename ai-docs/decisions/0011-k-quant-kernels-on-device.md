# 0011: Integer matvec kernels on the device (sign split, Q8_K and Q8_0 activations, table buffers)

Status: **accepted for the test-only G2b harness** (spec S19 G2b, S19-R021..R034). Amended: all
twelve weight types with a CPU integer kernel are on the device (the first three were IQ2_S, Q4_K, Q6_K). Not a backend;
no engine path uses it. ADR 0009 still governs the WGSL question (open for the maintainer).

## Context

S19 G1 and G2 ran Q8_0 weights only. The Swift IQ2_XS pack and the Qwen3.6 IQ2_M pack use IQ2_S, the K-quants and the
other integer types, which the CPU reference computes with Q8_K or Q8_0 activations (S11-R002). The spike's IQ2_S kernel
(ADR 0009) reached 12% of the nominal bandwidth, because it was compute-bound: a byte-wise load and a scalar
multiply-accumulate for every value. The device also had no Q8_K quantiser, so the activation came from the host.

## Decision

1. **Activation types follow the CPU's `vec_dot_type`.** `WeightKind` names the weight type. Q8_0, Q2_0 and IQ4_NL
   read Q8_0 activations (`vecdot::has_kernel_q8_0`; 32-value blocks, S19-R003). The other nine integer kinds read Q8_K
   (`vecdot::has_kernel`; 256-value blocks, S19-R022), quantised on the device by the CPU's `quantize_q8_k` rule: the
   first element of largest magnitude gives the scale, `iscale = -127 / max`, quants are `round(iscale * x)` clamped to
   ±127 with WGSL's round-to-even. A unit test checks the activation rule, block sizes and bytes against the GGUF type
   table without a device.
2. **Integer sums with `dot4I8Packed`, signs split by a byte mask.** The grid and nibble bytes are the packed operands. A
   signed sum is `dot(g, y) - 2 * dot(g, y & m)`, with `m` the 0xFF bytes of the negative lanes. The activation is never
   negated. Where the grid holds signed bytes (IQ1_M) no split is needed. Where the codebook is not linear (IQ4_NL,
   IQ4_XS), each nibble is looked up and four looked-up values are packed into one word.
3. **One kernel template, one item file per kind.** `kquant_main.wgsl` has the workgroup (256 threads, 8 rows of 32 lanes),
   the item loop and the tree reduction. Each `kq_*.wgsl` defines `kitem`, the contribution of one item, and says which
   activation blocks it reads (Q2_0 maps weight block `b` to activation blocks `2b` and `2b+1`). The expert variant
   adds a slot dimension and `ids`, so dense and expert matvecs are one code path (S19-R024).
4. **Tables are storage buffers, bound per kind.** The grids, the sign masks and the codebook are uploaded once from
   `strata_gguf::vecdot` accessors (added for this, no behaviour change). A kind binds exactly the tables its shader
   declares (auto layout rejects the others). No table is copied into WGSL.
5. **Float combine in our order.** Item contributions are accumulated per lane and then tree-reduced, not in the CPU's
   block order, so the kernels differ from the CPU by float rounding only (1e-7 to 5e-7 norm-wise, measured).

## Alternatives considered

- *Keep the spike's byte-wise kernel and tune loads.* Not chosen: the per-value sign and grid work is the cost; the item
  form removes most of the per-value operations.
- *Negate the activation per lane, then one `dot4I8Packed`.* Needs a per-byte conditional negation with borrows across
  bytes. The split form is exact and needs no arithmetic on packed bytes.
- *Subgroup reductions.* Needs `Features::SUBGROUP` and a fallback. Not needed for the measured shapes.
- *Host-side quantisation (the spike).* Keeps the device path from matching the layer's own activations. Rejected for the
  layer path.
- *More lanes per row (64 or 128), which gives fewer items per lane.* Re-measured with an interleaved A/B (IQ2_S only,
  one process per run, three rounds each): 128 lanes gave 179.6 to 181.1 GB/s at 2048x4096 (32 lanes: 132.2 to 172.7),
  but 65.6, 69.4 and 58.3 GB/s at 512x2048 (32 lanes: 70.0 to 74.3). The keep rule (both shapes) is not met, so 32 lanes
  stay. A per-shape lane count would need one pipeline per shape; that is the open decision (S19 G2b status).
- *Two items per loop iteration (independent loads together).* Tried for IQ2_S and all kinds. No measurable gain in
  three runs. Reverted.
- *Concatenating all tables into one buffer with offsets.* Not needed: a kernel binds seven storage buffers at most (IQ2_XXS
  and IQ3_XXS: weights, activations, scales, ids, output, grid, signs; the uniform is separate), and the device is created
  with the adapter's limits, not wgpu's default of eight.

## What would invalidate it

- A flip-token error that the bounds cannot hold. Observed in the flip sweep (S19-R034, 16 seeds x 2 shapes x 12 tokens
  per kind): **IQ4_XS reaches 2.26e-2 on a quant-flip token, above the 2e-2 bound**; Q4_K 1.7e-2, Q5_K 1.65e-2, IQ3_S
  1.6e-2, Q6_K 1.4e-2, IQ3_XXS 1.2e-2. The fixed-seed CI test passes, but the bound is not a guarantee. The condition
  this ADR named (a K-kind layer above the flip bound on a real case) is met for IQ4_XS in the sweep. The response
  recorded in S19 G2b: the bound is not raised; the flip rule (S19-R010) needs a count per token, or the per-activation
  quantiser needs review. No device-vs-CPU kernel mismatch was found: every kernel is within 5e-7 of its scalar kernel on
  the same quants.
- Stage and KV checks at their 1e-3 bounds on flip tokens: the sweep's worst chained stage is 1.2e-3 (IQ3_XXS) and 1.5e-3
  (IQ3_S); the worst KV error is 1.9e-3 (Q5_K). These are the same flip effect seen one stage earlier, not new faults.
- A driver without the packed dot capability: naga then emits the polyfill (the same arithmetic), so results stay exact
  but the speed changes; the bench reports the device.
- The IQ2_S kernel staying far from bandwidth on real shapes (20 to 30% of nominal in the bench, with run-to-run spread).
  The two structural attempts above did not move it; the next step would be a different data layout (aligned 32-bit
  reads of the 82-byte blocks), which is a format decision, not a tweak.
