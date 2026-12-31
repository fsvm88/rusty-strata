# ADR 0036: split-KV attention in fast mode

Status: retired (HIP removed, ADR 0061). The Vulkan engines have their own split and cooperative-matrix attention
(ADR 0047).

Decided: decode and prompt attention split the cache into cell chunks, one block per (head, chunk), then merged.

Negative results worth not repeating (measured on HIP, RX 9070 XT):
- Staging the value tile in shared memory for the matrix-core attention: -3% (barriers cost more than the loads).
- Larger prompt chunks (512, 1,024 rows) and sharing one Q8_1 activation quantisation between q/k/v: within noise.
- A packed cache that is dequantised once per cell per head is instruction bound; split it earlier than f32.
