# ADR 0052: whole-token HIP graph for the qwen4exp one-token decode (PROPOSED, not built)

Status: proposed; **not accepted, nothing implemented**. Needs the user's go because it touches every launch site of the one-token path (a new top-level mechanism, per the project defaults).

## Context
ADR 0051 targets parity with the reference engine. After the bit-identical fusions, attention/rank work and any-order launches, decode is ~62 tok/s at 8k (target 60 met); the reference measured 90.6 tok/s the same hour (Vulkan, so its kernels cannot be traced). Trace of ours: 1,396 launches/token, 14.5 ms kernel-busy, ~20 ms span under the tracer, median dependent-launch gap 3.7 us, one `hipStreamSynchronize` per token (`research/qwen4-35b-a3b.md`, "whole-token HIP graph, ceiling measured").

## Measured ceiling
`research/graph-launch-microbench.hip`: dependent launches cost 2.93-7.3 us direct and 2.35 us in a captured graph. Against our 3.7 us gap that is ~1.9 ms/token saved of ~16: **about +10-12% (62 -> ~69 tok/s)**. Not parity (90.6 needs a ~11 ms token; our kernel-busy time alone is 14.5 ms).

## Blocking finding (read of `step_rows_inner` / `device_layer`)
A **whole-token** graph is not possible with the current design: the host is in the loop every MoE layer. Per token it uploads the embedding row, computes the PLE rows on the host mid-token (`ple_embedding_for`, table reads) and uploads them, and **per layer** waits for the routed ids (`fetch_w.finish_f32`), runs `ensure_host`, picks the CPU's experts (`cpu_pool::pick`), rewrites the pinned id/weight lists the device expert kernels read (`ids_g.write_host`) and kicks the CPU pool. Which experts run where, and therefore which kernels read which lists, is decided on the host each layer. Only **per-layer segments** (attention/GDN + hyper-connection half; router chain; expert half) between those handshakes could be captured: ~80-120 graph launches per token, each with its own submission cost, so the +10-12% above is an upper bound that the segmenting reduces (unmeasured; the micro-benchmark would need segments of 10-30 nodes). The alternative that restores a whole-token graph is moving the CPU-vs-device expert split on the device (a fixed rule on ids with the host pool polling pinned ids), which is a redesign of the CPU pool handshake, not a launch change.

**Segmented measurement** (`research/graph-segment-microbench.hip`, 1,400 dependent 64-block kernels, one graph launch per segment): 10 nodes 2.91, 20 nodes 2.87, 30 nodes 2.69, 60 nodes 2.55, 1,400 nodes 2.45 us/node. At ~30-node segments the per-node cost is ~2.7 us against our traced 3.7 us gap: about 1 us x 1,400 = **~1.4 ms/token, ~+8%** (62 -> ~67 tok/s), before the cost of rebuilding the segments that change shape with the host's CPU/device expert split. The benchmark's direct-launch figure (7.3 us at 64 blocks) is host-submission bound and not comparable with our real 3.7 us, so the saving is measured against the real gap, not the benchmark's direct arm.

## Decision (proposed)
Capture per-layer segments of the one-token forward (a whole-token graph is blocked, see above) into graphs once per (device-layer count, cache layout) and replay it per token, with the per-token scalars read from a small device-resident parameter block instead of kernel arguments.

## What must change (unverified count; enumerate before starting)
- Per-token scalar kernel arguments: position/KV length, ring and append offsets, QSA widths, the embedding and PLE row uploads (become memcpy nodes on a fixed pinned buffer), expert-table pointers. Each launch site in `model4.rs`'s `step_rows_inner`/`device_layer` that passes one needs a device-parameter variant or a `hipGraphExecKernelNodeSetParams` patch.
- Any-order groups become real parallel branches.
- The CPU pool join (`k_combine_join_gate` spin on a host flag) and the host expert-cache publish must stay valid inside a replay (the join spin is a device-side wait; the host kicks the pool from the pinned ids: both outside the graph's control flow, to verify).
- The cache grow/shrink and `/v1/vram` resize invalidate the graph: re-capture.
- Opt-out `STRATA_DECODE_GRAPH=0`; bit-identity gate: both greedy hashes, repeated runs.

## Alternatives
- Small-matrix batching and the remaining micro-fusions: each 1-3% (the wave32 per-row kernel was measured -4 tok/s and reverted).
- One persistent kernel per layer block: the only route that also removes kernel-busy time, much larger and riskier.
- Accept ~62 tok/s (target met, parity not).

## Would invalidate
A trace showing the graph replay's per-node gap on gfx1201 is not below ~3 us for our mixed kernel sizes (the micro-benchmark uses identical one-kernel nodes), or a per-token parameter patch cost above ~1 ms.
