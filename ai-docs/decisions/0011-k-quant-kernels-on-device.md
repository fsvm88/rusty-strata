# 0011: K-quant matvec kernels on the device (integer form, sign split, Q8_K quantiser on the device)

Status: **accepted for the test-only G2b harness** (spec S19 G2b, S19-R021..R032). Not a backend; no engine path uses it. ADR 0009 still governs the WGSL question (open for the maintainer).

## Context

S19 G1 and G2 run Q8_0 weights only. The Swift IQ2_XS pack and the Qwen3.6 IQ2_M pack use IQ2_S and the K-quants, which
the CPU reference computes with Q8_K activations (S11-R002). The spike's IQ2_S kernel (ADR 0009) reached 12% of the
nominal bandwidth, because it was compute-bound: a byte-wise load and a scalar multiply-accumulate for every value. The
device also had no Q8_K quantiser, so the activation came from the host.

## Decision

1. **Activation types follow the CPU's `vec_dot_type`.** `WeightKind` (Q8_0, IQ2_S, Q4_K, Q6_K) names the weight type;
   Q8_0 uses the S19-R003 quantiser and the K kinds use a device Q8_K quantiser (S19-R022). Its rule is the CPU's
   `quantize_q8_k`: the first element of largest magnitude gives the scale, `iscale = -127 / max`, quants are
   `round(iscale * x)` clamped to ±127 with WGSL's round-to-even. (Tie-break to the lowest index is what makes the sign of
   the maximum match.)
2. **Integer sums with `dot4I8Packed`, signs split by a byte mask.** The grid and nibble bytes are the packed operands
   (non-negative, at most 43 for IQ2_S). A signed sum is `dot(g, y) - 2 * dot(g, y & m)`, with `m` the 0xFF bytes of the
   negative lanes. The activation is never negated, so the operands stay in range. naga 30 lowers the builtin to `OpSDot`
   when wgpu-hal declares the packed dot capabilities.
3. **One kernel template, one item function per kind.** A workgroup is 8 rows by 32 lanes; a lane takes items
   `lane, lane + 32, ...` of a row; per-row partials are reduced in workgroup memory. The expert variant adds a slot
   dimension and an `ids` lookup, so dense and expert matvecs are the same code (S19-R024).
4. **Float combine in our order.** Item contributions are accumulated per lane and then tree-reduced, not in the CPU's
   block order, so the kernels differ from the CPU by float rounding only (about 1.5e-7 norm-wise, measured).
5. **The IQ2_S grid stays in one table.** It is uploaded from `strata_gguf::vecdot::iq2s_grid()` (ADR 0009); it is read
   from a storage buffer, not copied into WGSL and not staged per workgroup.

## Alternatives considered

- *Keep the spike's kernel and tune the byte loads.* Not chosen: the per-value sign and grid work is the cost, and the
  spike already had the byte loads. The new item form removes most of the per-value operations.
- *Negate the activation per lane, then one `dot4I8Packed`.* Needs a per-byte conditional negation with borrows across
  bytes (`(x ^ m) - m` is wrong for packed bytes). The split form is exact and needs no arithmetic on packed bytes.
- *Subgroup reductions.* Needs `Features::SUBGROUP` and a fallback. The workgroup-memory tree reduction is enough for
  this harness; subgroups are a later optimisation.
- *Host-side Q8_K quantisation (the spike).* Keeps the device path from matching the layer's own activations. Rejected
  for the layer path; kept only in the spike `DeviceMatrix` bench.

## What would invalidate it

- The device quantiser diverging from `quantize_q8_k` beyond the one-LSB and one-ULP differences measured (0 of 2048
  quants in the test; a real model might hit more). Then the quant flip rule of S19-R010 needs a count per token.
- A driver without the packed dot capability. naga then emits the polyfill (the same arithmetic), so results stay exact but
  the speed changes; the bench reports the device, and a second adapter would be needed to measure that.
- A K-kind layer that fails the flip-aware bound on real files (the test's worst is 1.2e-2 against 2e-2, on a flip token).
  Then the bound or the per-activation quantiser needs revisiting.
- The IQ2_S kernel staying far from bandwidth on the real shapes (20% measured). Then a different item or lane layout, or
  workgroup-memory grids, become the next step (S19 G2b status).
