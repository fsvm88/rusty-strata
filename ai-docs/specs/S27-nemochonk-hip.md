# S27 - `nemochonk` on the HIP engine

Status: **N0 done** (gate passed, numbers in ADR 0058 "N0 result"; S27-R003 checked on the real file: `trace-counts` took the 40 x 512 trace unchanged); N1-N7 are listed in [ADR 0058](../decisions/0058-nemochonk-on-hip.md) D11 and
have **no requirements written yet**: they are written when each step starts (spec first), not before. Nothing device-side is built.
Honesty rule: every figure here is marked measured or estimated; the routing curve is measured on the corpora named, which are small and
not the user's real traffic.

## N0 - routing trace and the hit-rate curve (CPU engine)

Why first: the expert cache holds about 16-20% of the 14,336 routed experts (ADR 0058 D1, an estimate). How much of the Qwen4 cache
machinery (per-expert placement, learned profile, adaptive swaps) is worth porting depends on how skewed the real routing is. The CPU engine
can answer that now, with no device code.

- **S27-R001 Trace hook.** `STRATA_ROUTE_TRACE=DIR` (and `STRATA_ROUTE_TRACE_MAX_GIB`, default 200) makes the CPU `NemoChonk` engine append
  every router decision to the ADR 0044 trace format (`strata_engine::routetrace`): header `n_layer` = the block count (40), `used` = 10,
  `n_expert` = 512; a token record per token fed, then one layer record per MoE block (block index as the layer id) with the ten expert ids
  and their final weights. Dense and attention-only blocks write nothing. It never fails a request (the ADR 0044 rules: an I/O error or the
  cap stops the trace and logs one line). It is off unless the variable is set.
- **S27-R002 No effect on the result.** Logits with the trace on are bit-identical to logits with it off, for every token (test).
- **S27-R003 Counts.** `cargo run -p xtask -- trace-counts DIR OUT.counts` (exists, ADR 0044) sums the trace into the route-counts file the
  HIP engine seeds a placement from; it must accept this trace unchanged (40 x 512, ids below 512).
- **S27-R004 The hit-rate curve.** `cargo run -p xtask -- route-curve <trace files or dirs...> [--sizes N,N,...] [--every 32] [--decay F]`
  prints, for each cache size (in experts, with the GiB at the model's expert size), the fraction of routed expert reads that hit a cache of
  that size, for four placements:
  1. **uniform**: `size / total experts`, the no-skew baseline;
  2. **static, held out**: the global top-`size` experts by counts over the training sequences (the first half of the sequences, by `seq`),
     evaluated on the held-out second half; the figure to believe;
  3. **static, in sample**: the same ranking evaluated on the sequences it was built from; an upper bound, not a result;
  4. **adaptive**: a cache that every `--every` tokens re-ranks by exponentially decayed counts (`--decay` per period) and takes the top
     `size`, evaluated online over all sequences in order; **optimistic** (unlimited swaps per period; the real swap rule moves fewer).
  Unit-tested on synthetic traces: a skewed distribution must beat uniform on the held-out column; a uniform-random trace must stay within
  a stated tolerance of the uniform baseline on it; the adaptive column must follow a distribution that changes between sequences where the
  static one does not.
  The model's expert total is (blocks that appear in the trace) x `n_expert`: dense and attention-only blocks have no experts and must
  not dilute the uniform baseline.
  **Decode only:** `--prompt-lens N,N,...` gives the prompt length of each sequence, in trace order; rows at `pos < N` are dropped, so the
  curve covers generated tokens alone (the gate is about decode). The count must equal the number of sequences, else the tool refuses.
- **S27-R005 What the numbers can and cannot say.** The curve is over the corpora named in the ADR's status (ordered by when they are
  run); it measures the model's routing on that text, not the user's traffic, and it is computed with equal-size experts (every expert is
  3,342,336 bytes in this file). It does not include the host tier, the CPU pool's cost, or PCIe.

## Later steps (no requirements yet)

N1 exact device kernels, N2 whole-model device forward with experts on the CPU pool, N3 per-expert VRAM cache, N4 overlap, N5 host tiers and
the governor, N6 prefill, adaptive tier and speed pass, N7 selection and docs: see ADR 0058 D11.
