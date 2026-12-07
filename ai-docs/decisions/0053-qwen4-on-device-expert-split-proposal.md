# ADR 0053: on-device CPU/device expert split and fewer, larger kernels per layer (PROPOSED, not built)

Status: proposed; **step 1 kernel built (unused by decode)**; no measurement of the end state exists. Follows ADR 0051 (parity) and ADR 0052 (graph ceiling).

## Context
Decode is ~62 tok/s at 8k; the reference is 90.6 (11 ms/token). Our token: 14.5 ms kernel-busy, ~16 ms real, 1,396 launches. Measured levers left (`research/qwen4-35b-a3b.md`): segmented graphs ~+8%, small-matvec ramp ~+10% at most, CPU-pool join wait ~0.93 ms/token (~6%). Together ~75 tok/s. None removes kernel-busy time, and the reference's whole token is below ours.

## What the host does per layer today
Waits for routed ids, tops up the host expert cache (`ensure_host`), picks the CPU's experts (`cpu_pool::pick`: up to k of the host-resident ones, highest slot first), rewrites the pinned id/weight lists (`ids_g`/`wts_g`) the device expert kernels read, kicks the CPU pool, and the device later joins on a flag (`k_combine_join_gate`). This prevents a whole-token graph (ADR 0052) and puts the CPU pool's latency on the critical path in 26 of 40 layers.

## Proposal
1. **Device-side split.** A kernel after the router applies the same fixed rule as `pick` (needs a device-visible `on_host` bit per expert: the table already has one per expert, `host[id].1`) and writes the device's id/weight lists and the CPU's list into pinned memory; the CPU pool polls that list (it already spins) and signals the join. No host round trip per layer; token-level host work shrinks to the embedding/PLE uploads and the cache top-up between tokens (cache misses of the *previous* token), which changes `ensure_host`'s timing and needs its own design (a miss is then served by the CPU pool or zero-copy, never staged mid-token).
2. **Then** whole-token graph capture becomes possible (ADR 0052's ~+10-12% ceiling), and
3. **Fewer, larger kernels**: fuse per layer-half chains that are dependent but small (router -> publish -> id split; pair -> silu -> down) into one kernel with device-wide sync only where the data dependency is real. Only this removes kernel-busy time; unmeasured, the whole-forward floor is not known.

## Risks / what would invalidate
- Bit-identity: the CPU and device expert numerics already differ (greedy hashes change with the CPU expert count), so the split rule must be identical to `pick` to keep `f788b1ddbf90`.
- A cache miss with no mid-token staging may lower the hit rate the CPU pool relies on.
- If the device-side split adds more latency than the host round trip removes, or the CPU pool's per-expert time (not the handshake) dominates the join wait, the gain is small: measure first by timing the join wait with the CPU pool given zero work (`STRATA_CPU_EXPERTS` set so no expert is host-routed).

## First step: measured
CPU pool off (`STRATA_CPU_EXPERTS=0`, paired fresh-server arm, 8k): **52.63 tok/s against 62.03** with the default (hashes `0ed277af6e9f` vs `f788b1ddbf90`, as the numerics differ). Trace with the pool off: 1,396 launches, busy 16.37 ms/token (vs 14.5), span 21.5 ms; the routed expert kernels grow from `k_matvec_q6k_wave` 1.32 -> 2.75 ms and `k_matvec_q8k_kfast_pair` 1.20 -> 2.69 ms per token (the host-resident experts read zero-copy over the bus), i.e. the pool removes ~2.9 ms of device time and its join wait costs back ~0.93 ms: **the net CPU-pool handshake + wait is at most ~0.93 ms/token (~6%)**. So step 1 alone (device-side split) is worth at most ~6%; its real value is enabling the whole-token graph (+10-12%) and per-layer kernel fusion (unmeasured). Combined ceiling with everything measured here: ~62 -> ~75 tok/s.

## Build log
- **Step 1a (built, not wired in):** `Hip::expert_split` / `k_expert_split` (`kernels.hip`) applies the `cpu_pool::pick` rule on the device: given the routed ids/weights, a per-expert host-resident byte table and `k`, it writes keep/cpu counts, ids, f32 weight bits and CPU slots. `tests/expert_split_hip.rs`: 300 random cases (0..16 slots, k 0..6, host density 0-100%) equal the host rule exactly, run on the real device. Nothing in decode calls it; the per-expert host-bit table is not yet maintained on the device (the host table `(addr, on_host)` is published as addresses only). Next: keep that bit table in step with the host table at every publish, then use the split kernel under an opt-in flag with the CPU pool polling pinned lists.
