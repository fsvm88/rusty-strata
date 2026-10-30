# 0016: qwen4exp and qwen35moe on the device

Status: accepted. Spec: S19-R084..R091.

## Context
The only real file of the family here is the Swift pack (`qwen4exp`, 68 GB, 48 layers: 36 delta-net, 12 gated attention,
4-stream hyper-connections, a per-layer-embedding block at layer 0, IQ and Q2_0 weights). The device engine runs
`qwen3moe`, `qwen2moe` and `mixtral` only. The user asked for "whatever's missing" to be built, which is the
sign-off for this new device subsystem.

## Decision
Build it in the order G6a..G6g of S19-R087, each step tested against the CPU engine. The device prefix takes a
host-computed residual stream (the embedding and PLE stay on the CPU, so no IQ gather is needed) and returns the stream
after K layers. Device attention is dense inside the engine's `dense_limit`, so the indexer is not ported.

## Alternatives
- Port the indexer and sparse attention: only matters beyond `dense_limit`, where the CPU engine refuses too. Not now.
- Gather the IQ4_XS embedding on the device: would let the device start from a token, but the host path is needed anyway
  for the PLE block, and the gather is a long tail of kernels. Rejected for this pack.
- Wait for a smaller qwen35moe file: none is on this machine.

## What would invalidate it
Measuring that K of about 16 layers gives no speedup over the CPU engine (the layer-split hybrid is then not worth the
complexity for this pack), or a parity failure that the S19-R083 accounting cannot explain.
