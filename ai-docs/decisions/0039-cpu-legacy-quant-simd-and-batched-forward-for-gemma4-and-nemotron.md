# ADR 0039: AVX2 kernels for the legacy quantisations and a batched CPU forward for the hybrid architectures

Status: accepted, built (CPU engine).

## Context
The Q4_K_M files of Gemma 4 and Nemotron-3 carry Q4_0/Q5_0/Q4_1/Q5_1 tensors, which had only scalar kernels (88% of CPU
time on Nemotron-3). The `gemma4` and `nemotron_h` engines also fed prompts token by token.

## Decision
1. `strata-gguf/src/simd.rs` has AVX2 integer sums for Q4_0, Q5_0, Q4_1 and Q5_1 blocks. The float combination is shared
   with the scalar path and the integer sums are exact, so results are bit-identical (`simd_parity.rs`).
   `STRATA_NO_SIMD` turns the AVX2 kernels off.
2. `gemma4`, `nemotron_h`, `granitehybrid` and `lfm2moe` take a prompt in chunks of up to 64 tokens
   (`forward_layers_batch`): matrix products over the chunk (`matmul` is bit-identical to `matvec` per row), routed experts
   grouped by expert (`moe::routed_sum`), recurrent state token by token. A token is a chunk of one. Batch equals
   one-token-at-a-time bit for bit (tests with 150-token prompts).
3. Per-expert tasks use the row-parallel `matvec` inside them (nested rayon), since one single-threaded task per routed
   expert used about 6 of 32 cores. (Later, ADR 0022: a single row runs each routed expert on its own thread, `moe.rs`.)

## Measured (RX 9070 XT machine, Ryzen 9 5950X, 128-token prompt, CPU engine)
Nemotron-3-Nano Q4_K_M decode 6.2 -> 13.6 tok/s, prefill 6.5 -> 18.5. Gemma 4 26B Q4_K_M 8.0 -> 10.0 and 10.2 -> 19.0
(memory bound afterwards). LFM2.5-8B prefill 23 -> 55.

## Alternatives
Batching only the device layers of the retired hybrid engine (at most 15% of prefill). Nested parallelism made no
difference on Gemma 4, Granite, Ling-3.0-tiny, gpt-oss-20b or GLM-4.7-Flash and was not applied where it did not.

## Consequences and invalidation
There are no NEON kernels. Chunk size 64 was not tuned; revisit if the grouped-expert gather costs more than the weight
reads it saves.
