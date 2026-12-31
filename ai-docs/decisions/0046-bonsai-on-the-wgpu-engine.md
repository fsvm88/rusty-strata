# ADR 0046: Ternary Bonsai on the wgpu engine

Status: retired (wgpu removed, ADR 0061), except item 9.

Decided: run the folded dense `qwen35` family through WGSL kernels. Its prefill stayed about 8x behind a matrix-core
backend because wgpu could not express 16x16 f16/int8 cooperative matrices, which led to ADR 0047.

**Item 9, live: one aligned device form for the three 2-bit packings** (`strata_gguf::pq2x`, `PQ2X_BYTES = 36`). A block of
128 values is word 0 with two f16 scales (weights 0..63 and 64..127) and words 1..8 with 2-bit codes, word `w`, byte `b`,
field `j` holding weight `16w + 4j + b`, so four lanes line up with one int8 activation word. The native 18- and 34-byte
blocks force unaligned byte reads. `Q2_0` and `PQ2_0` are repacked to it; `PTQ1_0` stays native on Vulkan by default
(ADR 0047).
