# ADR 0054: software programmatic-dependent-launch for the HIP decode chain (PROPOSED, not built)

Status: proposed; nothing implemented. Follows ADR 0051 (parity), 0052 (graph, ~+8% ceiling, blocked by the host handshake) and 0053.

## Context
After the bit-identical fusions, any-order groups and the 512-block grid-pad fix, decode is ~65 tok/s at 8k (reference 90.6). Of the traced ~19.8 ms token (15.4 real), dependent launches cost ~3.7 us each x ~1,400. Software PDL (any-order launch + device completion flags; `research/software-pdl-microbench.hip`) measured 2.06-2.43 us/link against 3.26-3.47 ordered: ~1.0-1.4 us saved per dependent link, **~1.0-1.4 ms/token, ~+7-9%** over ~1,000 links, plus unmeasured weight-prefetch overlap.

## Mechanism
Producer: its last block (atomic arrival counter, `__threadfence`, release store of a generation flag) signals. Consumer: launched with `hipExtAnyOrderLaunch`, loads constant weights, spins (acquire, agent scope) on the producer's flag, then reads activations. Deadlock-free: workgroups of a packet dispatch in order, so every producer workgroup is already dispatched before any consumer workgroup takes a slot.

## Integration cost (why this needs a decision, not a drive-by)
- A kernel needs its flag arguments as parameters (a `DepArgs {prev_flag, prev_gen, arr, self_flag, self_gen}` trailing default-null argument); there is no per-launch slot a kernel can read otherwise. ~25 kernel types in the layer chain across `kernels.hip` and `native_mmvq.cu` (matvec families with several launchers each, hc mix, norms, attention pieces, GDN, router, quantisers).
- Every converted kernel needs a block-completion point that tolerates its early returns (matvec warps with `threadIdx.y > 0`, spare blocks, guard returns).
- Regions: a flagged region must be contiguous and fully converted (an unconverted kernel inside it hangs its successor); regions end at memcpys, the CPU join and the host handshake. The region start launches ordered.
- Failure mode is a hang, not wrong output: needs a bounded spin with a debug trap, and a `STRATA_SOFT_PDL=0` opt-out.
- Test: bit-identical hashes (both prompts, repeated), plus a stress test with randomised inter-launch delays.

## Expected value
~+7-9% (65 -> ~70 tok/s) for the full chain; ~+1.8% for the hyper-connection mix chain alone (4 kernels, 240 links/token), which is the cheapest first slice and the way to measure the real per-link gain inside the decode before converting the rest.

## Alternatives
Segmented graphs (ADR 0052, ~+8%, host handshake limits it); persistent per-layer kernels (unestimated, much larger); stop at ~65.

## Would invalidate
The first converted slice (hc mix) showing less than ~0.5 us saved per link in the decode, or any hang/race the stress test finds that the flag protocol cannot cure.
