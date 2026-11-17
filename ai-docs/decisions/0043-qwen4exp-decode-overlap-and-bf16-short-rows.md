# ADR 0043: qwen4exp decode, shared-expert overlap with the id read-back, and one-wave BF16 short rows

Status: accepted (user goal: work the qwen4exp speed queue until nothing is left; an advisor review of the first pass pointed at the idle gaps).

## What was measured
`rocprofv3` (works again since rocprofiler-sdk 10.1-3) on the IQ3_S daily placement, KV Q8, 8k, host expert cache on:
- Decode kernel time is about 45 ms of 56 ms per token, 2,500+ launches per token. In a 6 s decode window the GPU was busy 57% under the kernel trace; the gaps were 2-5 us launch latency (about 16%) plus 20-100 us stalls behind `__amd_rocclr_copyBuffer` (the per-layer routed-id download that the host cache needs, then `ensure_host` and the launch of the routed chain).
- `k_matvec_bf16_fast_u4` was 19% of GPU time (8 launches per layer-token, the `hc_*` and indexer matrices). The `hc` up projection (320 -> 10240) ran at 139 GB/s: one 128-thread block per 640-byte row, 88 threads idle.
- The exact expert kernels (29%) are **not** the limit: a table-aware `mmvq_ids` replacement ran correctly and gave the same tok/s (see `ai-docs/research/qwen4exp-speed-pass-2.md`, reverted).

## Decision
1. **Overlap the shared expert with the id read-back** (`model4.rs`, `HipQwen4` one-token path, host cache on only). The ids are copied to a pinned buffer and an event recorded right behind the copy (`PinnedFetch`, `strata_hip_event_*`); the shared expert (independent of the routed ids) is then queued on its own scratch (`sgate/sup/stmp/sscalar/q8s_*`) while the host waits for that event only, runs `ensure_host` and queues the routed launches. `axpy_silu_gate` still adds the shared output after the routed combine, so the arithmetic and its order are unchanged (bit-identical text on the A/B).
2. **A one-wave-per-row BF16 matvec for rows of at most 1024 inputs** (`k_matvec_bf16_fast_short`): four rows per block, lane `l` takes the groups `l, l+32, l+64, l+96` exactly as threads `l, l+32, ...` of the 128-thread kernel do, and the four wave sums are added in the same tree, so the result is bit-identical to `k_matvec_bf16_fast_u4`. Pinned by `the_fast_bf16_matvec_keeps_its_reduction_order_for_short_and_long_rows` (a host reference of the tree, short and long rows).

## Result (IQ3_S, KV Q8, 8k, 128/128 over HTTP, interleaved A/B, 2 rounds x 6 reps, same text)
Baseline `a22e465` 16.91 / 17.63 tok/s median; overlap 18.31 / 18.01; overlap + BF16 short 18.56 / 18.39 (about +5% and +7%). One machine, one pack; the baseline itself drifted 16.8-17.9 between sessions, so the figures are only comparable inside one interleaved run.

## Alternatives considered
- A second stream for the shared expert: more machinery (stream creation, cross-stream events) for the same overlap; the single-stream order plus an event does it.
- Unrolled 16-byte loads in the BF16 kernel: bit-identical but no faster (the long `hc` down rows are already at 320-340 GB/s).
- Splitting long BF16 rows across blocks: changes the summation order (fast-mode tolerance, but not needed for the gain).

## What would invalidate it
A device that does not keep a queued kernel chain running while the host waits on an event; a model whose shared expert is large enough that running it before the routed experts delays the host's staging (the wait would then be on the shared chain's end, not the copy's).

## Open
The `hc` down rows (10240 -> 320, 2 launches per layer) and the indexer projections are still at 130-340 GB/s; the other `hc_*` and small BF16 launches could be fused (hc down and inject read the same activation). Not done.
