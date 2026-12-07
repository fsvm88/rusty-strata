# ADR 0052: whole-token HIP graph for the qwen4exp one-token decode (PROPOSED, not built)

Status: proposed; **not accepted, nothing implemented**. Needs the user's go because it touches every launch site of the one-token path (a new top-level mechanism, per the project defaults).

## Context
ADR 0051 targets parity with the reference engine. After the bit-identical fusions, attention/rank work and any-order launches, decode is ~62 tok/s at 8k (target 60 met); the reference measured 90.6 tok/s the same hour (Vulkan, so its kernels cannot be traced). Trace of ours: 1,396 launches/token, 14.5 ms kernel-busy, ~20 ms span under the tracer, median dependent-launch gap 3.7 us, one `hipStreamSynchronize` per token (`research/qwen4-35b-a3b.md`, "whole-token HIP graph, ceiling measured").

## Measured ceiling
`research/graph-launch-microbench.hip`: dependent launches cost 2.93-7.3 us direct and 2.35 us in a captured graph. Against our 3.7 us gap that is ~1.9 ms/token saved of ~16: **about +10-12% (62 -> ~69 tok/s)**. Not parity (90.6 needs a ~11 ms token; our kernel-busy time alone is 14.5 ms).

## Decision (proposed)
Capture the one-token forward into a graph once per (device-layer count, cache layout) and replay it per token, with the per-token scalars read from a small device-resident parameter block instead of kernel arguments.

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
