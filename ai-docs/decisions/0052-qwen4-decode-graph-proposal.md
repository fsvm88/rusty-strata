# ADR 0052: whole-token HIP graph for the Qwen4 decode

Status: retired proposal, never adopted (HIP removed, ADR 0061).

Proposed: capture per-layer segments of the one-token forward into HIP graphs to save launch latency.

Measured and rejected: a first-half graph gained +1.0 tok/s at 8k and lost 2.0 on a long prompt. The "+25%" estimate from
a sync-bracketed probe was wrong: a synced direct run pays cold-queue latency that a pipelined decode hides.
