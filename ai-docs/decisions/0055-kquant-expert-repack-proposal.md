# ADR 0055: aligned repack of the Q6_K / Q5_K expert weights for the HIP decode kernels (PROPOSED, not built)

Status: proposed; nothing implemented. Follows ADR 0051 (parity). All numbers below are estimates unless marked measured.

## Context
Measured (trace `prof7`, pad on): `k_matvec_q6k_wave` 56 launches/token, 23.7 us average, 1.33 ms/token; `k_matvec_q8k_kfast_pair` 32 launches, 36.6 us, 1.17 ms/token. The reference's equivalents are 16.6 us (`moe_gemv_q6_k`) and 23.9 us (`moe_gemv_q5_k`) per launch (profile). The dense Q8_0 path (repacked, near the bandwidth floor) takes the same time as the reference's, so the K-quant expert kernels are where our kernel-busy time is larger.
The Q6_K kernel reads the GGUF's 210-byte blocks straight from the table (no repack exists for K-quants; checked by grep): the stride is not a multiple of 4, so every load is a single byte; `#pragma unroll 4` on its block loop changed nothing (measured, not kept).

## Proposal
At load (or when an expert is staged), repack each K-quant expert matrix into a row-padded layout (blocks padded to 16-byte multiples, scales and the high-bit planes split into their own aligned regions) so the kernels read 16 bytes a lane. The integer dot and the float chain order stay exactly as they are (the repack changes addresses only), so outputs stay bit-identical to the current kernels. The host LRU cache stages GGUF bytes for the CPU pool, which reads the GGUF layout: either keep both layouts (more host memory) or repack on the device upload only (then the device copy differs from the host copy: `table_bytes` and the cold-expert staging paths need the conversion in the upload).

## Expected value (estimate, not measured)
Bytes per launch at the Qwen4 expert shapes, if the kernels reached ~640 GB/s: roughly 11 us per Q6_K launch against 23.7 now, so up to ~0.7 ms/token for Q6_K and a similar order for the Q5_K pair kernel: **~1 ms/token, ~+7% decode (65 -> ~69-70 tok/s)** at best. Not parity (reference HIP 81.9) on its own.

## Cost and risk
Touches the expert upload path, the host cache staging, the per-expert placement code (ADR 0021 stages 1-6), the table publish and the expert-split step 1 kernels; the CPU pool must keep reading GGUF bytes. Two layouts live at once. Memory: padding adds a few percent to the device expert bytes (less to the cache budget). Test: bit-identical hashes at the fixed config plus a layout-equality test per quant type.

## Cheapest first measurement (before any of this)
A micro-benchmark of the current Q6_K wave kernel against an aligned-load kernel reading the same number of bytes at the real expert shapes (random data, this card): if the aligned kernel is not at least ~1.5x faster, drop the proposal.

## Alternatives
Persistent per-layer kernels (much larger, unestimated); stop at ~65.

## Correction after reading the launch shapes (same day)
Decode-trace grids (`prof7`): the Q6_K wave kernel runs as 8 experts x 2,048 rows (K=512, nb=2; 65,536 threads = 512 workgroups x 4 rows, y=8) at 20.3 us and 8 experts x 512 rows (K=2,048) at 19.7 us; each launch reads ~6.9 MB (0.86 MB per expert), which is ~10.8 us at 640 GB/s. Adding the ~5 us fixed ramp/tail every small kernel carries (see the class table in the research note) the floor is ~16 us, so the headroom is **~4 us per launch x 56 = ~0.2 ms/token (~+1.5%)**, and about the same for the Q5_K pair kernel: **the estimate above (~+7%) was too high; realistic value ~+2-3% for a two-layout change across the expert upload path. Not worth building on its own; status: proposed, deprioritised.**
