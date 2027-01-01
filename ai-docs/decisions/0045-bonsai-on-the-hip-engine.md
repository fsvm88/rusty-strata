# ADR 0045: Ternary Bonsai (folded dense `qwen35`) on a device, and its draft head

Status: the HIP build is retired (ADR 0061). The design below is what the Vulkan engine (ADR 0047) and the shared draft
code implement.

## Context
Ternary Bonsai 2.5 27B (PrismML, Apache 2.0, base Qwen3.8-27B) is a dense hybrid `qwen35` with exactly ternary weights
stored in a blockwise Hadamard basis (`prism.hadamard.*`), in three packings: `Q2_0`, `PQ2_0`, `PTQ1_0`.

## Decision
1. The Hadamard transform is a device operation, bit-identical to the CPU butterfly (reorder, signs, add/subtract stages,
   one `1/sqrt(block)` multiply). A file whose weights sharing an activation are not folded alike is refused.
2. The transform is out of place: the delta net's `ssm_alpha`/`ssm_beta` are unfolded F32 matrices that read the raw normed
   activation while the other matrices read `H(Dx)`.
3. Device activations are int8 per 32 values (not the CPU engine's Q8_K), so device and CPU agree to quantisation noise.
4. The file's `blk.{n_layer}.nextn.*` MTP head drafts by default: 3 tokens, 1 to 7 with `STRATA_QWEN35_MTP`, 0 = off, and
   not started unasked past a 32,768-cell context (that was the HIP engine; the Vulkan engine arms it at every context,
   `vulkan.rs`, and the limit was not examined for it). It costs about 1.7 GB of video memory.
   Which rows the head has seen is `strata_engine::draft_rows::DraftRows`: rows waiting for the next proposal are only
   dropped by a rollback.

Cited items of the retired HIP build: **13** verify windows with per-row rewind points (the Vulkan engine keeps
`SNAP_ROWS = 4` of them); **17** prompt attention staging K and V once per 128 query vectors; **18** prompt chunk scratch
scaled with the context. 17 and 18 were HIP-only.

## Alternatives
Folding the transform into the weights offline (the point is to run PrismML's files); a transform inside each matvec (the
activation is shared); a Q8_K device path for bit parity (a second activation format for one family).

## Consequences and invalidation
Drafted output equals plain decoding up to float rounding. A release whose unfolded matrices are not float kinds, or
logit disagreement beyond quantisation noise, invalidates this. Vision is not built; logits were never compared with the
PrismML fork.
