# 0039: AVX2 kernels for the legacy quantisations and a batched forward for gemma4 and nemotron_h on the CPU engine

Status: accepted (found while measuring the batched-prompt-chunk idea of ADR 0038).

## Context
The hybrid engines of ADR 0038 spend most of their time in the CPU tail: on Nemotron-3 (42 of 52 layers on the device) the device runs took 1.05 s and the
tail 5.97 s for a 128-token prompt plus 8 generated tokens. A `perf` profile of the CPU engine on that file showed 88% of its time in two
**scalar** kernels: `vec_dot_q8_0_scalar` (the Q4_0 and Q5_0 blocks, which have no AVX2 kernel) and `q8_1_style_dot` (Q4_1, Q5_1). The Q4_K_M files of
Gemma 4 and Nemotron-3 carry those types in some tensors. Separately, the CPU engines for these two architectures fed prompts token by token, so a
CPU prefill ran at the decode speed.

## Decision
1. `strata-gguf/src/simd.rs`: AVX2 kernels for the integer sums of Q4_0, Q5_0, Q4_1 and Q5_1 blocks (`legacy_values` unpacks the nibbles and the fifth bit,
   `legacy_sums` is one `maddubs` pair sum against the quants, minus `8` or `16` times the quant sum for the signed types). The float combination is
   the existing `q8_0_dot_with` / the new shared `q8_1_style_dot_with`, so every result is bit-identical to the scalar kernel (the integer sums are
   exact: pair sums stay under 7874 in magnitude, no saturation). Covered by the existing SIMD parity harness (`simd_parity.rs`, random and edge-pattern
   blocks, bit for bit), now listing Q4_1 and Q5_1 as well.
2. `Mamba2Weights::tokens` (the in and out projections as `matmul` over a chunk, the convolution and state update token by token),
   `NemotronH::forward_layers_batch` / `moe_batch` and `Gemma4::forward_layers_batch` / `moe_batch`: layer by layer over a chunk of up to 64 prompt tokens,
   the routed experts grouped by expert and run through `matmul` (each weight row read once per chunk), everything else in token order. `matmul` is
   bit-identical to `matvec` per activation, so the batched forward equals the one-token path bit for bit (tests with 150-token prompts for both,
   including the fused and separate gate/up experts of the gemma4 fixture). `forward_batch` uses it for all but the last token.
3. `HipNemotron::prefill` / `HipGemma4::prefill` with some layers on the host process chunks run by run: device runs token by token, host runs as one
   batched CPU forward.

## Consequences
**Real files (12288 MiB cap, 128-token prompt, 32 generated; the CPU rows without a budget; greedy 64-token chat identical to the earlier output in every case):**
- Nemotron-3-Nano Q4_K_M, CPU engine: decode 6.2 to 12.9 tok/s, prefill 6.5 to 18.5. Hybrid (42 of 52 layers on the device): decode 17.5 to 29.0, prefill 21.4 to 50.3.
- Gemma 4 26B-A4B UD-Q4_K_M, CPU engine: decode 8.0 to 10.0, prefill 10.2 to 19.0 (memory-bound after the kernels: 69% in the SIMD dot). Hybrid (23 of 30): decode 17.8 to 20.3, prefill 25 to 45.
The measurement that ADR 0038 called "batching the device layers would gain at most 15%" stands; the gain came from the CPU side it pointed at.

## What would invalidate this
A CPU without AVX2 (the scalar kernels remain, `STRATA_NO_SIMD` turns the new ones off); a chunk size where the grouped-expert gather costs more than
the weight reads it saves (64 was not tuned).

## Addendum: granitehybrid and lfm2moe (same day)
The same batched forward for the other two hybrid CPU engines: `GraniteHybrid::forward_layers_batch` (batched Mamba2 projections, the routed experts through
`moe.rs`'s grouped `moe_forward_batch_routed_probed_with`, shared and dense blocks per token) and `Lfm2Moe::forward_layers_batch` (`conv_tokens`: the in and out
projections of the short convolution as `matmul`s; a grouped sigmoid/softmax-routed SwiGLU MoE), used by `forward_batch` in chunks of 64. Bit-identical to
the one-token path on 150-token prompts (`granitehybrid_and_lfm2moe_chunked_batches_equal_one_token_at_a_time_bit_for_bit`). **Real files, CPU engine,
128-token prompt:** LFM2.5-8B-A1B Q4_K_M prefill 23.4 to 44.7 tok/s (decode 26.1 unchanged), Granite-4.0-H-Tiny Q4_K_M prefill 24.4 to 29.3 (decode 26.9): Granite's
experts are small and its Mamba layers dominate, so the batching saves less there.

## Addendum: nested row parallelism in the per-expert tasks (same day)
`perf stat` showed the CPU decode of Nemotron using about 6 cores of 32: each selected expert was one single-threaded task (`matvec_seq` inside a `par_iter` over
6 to 8 experts). Using the row-parallel `matvec` inside those tasks (rayon nests them; same values bit for bit) gave **LFM2.5-8B CPU decode 26.1 to 36.3 tok/s
(prefill 44.7 to about 55)** and Nemotron-3 13.6 (from 12.9, text identical). No change on Gemma 4 (10.9 either way: memory-bound), Granite (26.5) or the qwen3moe path in
`moe.rs`, which already switches between task and row parallelism by expert size (`EXPERT_TASK_MAX_BYTES`), so those were left as they were. Tried and dropped on warm runs (3 reps, twice): Ling-3.0-tiny 40.4 vs 41.6 tok/s, gpt-oss-20b 14.5 vs 14.6, GLM-4.7-Flash 9.8 vs 9.8 (a first cold run had made them look like gains).

## Not done
NEON kernels.

**Later (2026-12-27):** the one-token and the chunk forms described above are one function per model now (a token is a chunk of one). `Matrix::rows`
picks `matvec` for one row and `matmul` for more, and `moe::routed_sum` runs one row's experts as one task each and several rows' experts grouped, so
each case keeps the kernels it had. `moe_batch` is `moe`. The bits are unchanged (`refactor-survey.md`, section 11).
