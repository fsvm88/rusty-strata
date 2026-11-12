# 0034: Grouped expert launches for MoE prompt chunks (fast mode)

Status: accepted (user: "go ahead one by one"; open item 2, MoE prefill).

## Context
A resident MoE model processed a prompt in chunks of 16 tokens, each (token, slot) pair as its own row of an expert-indexed launch. Profiled
on Qwen3-Coder-30B UD-IQ2_XXS (fully resident, 12288 MiB cap, 1024-token prompt): prefill 288 tok/s; the IQ expert kernels took half the GPU
time because every pair decoded the expert's weights again, and 16 tokens give about one pair per expert so nothing could be shared.

## Decision
In fast mode, for a MoE model whose every device layer qualifies (`hip.chunk_rows() > 16`, no KV window, resident table-less routed experts
of a kind with a grouped kernel, attention, router and shared matrices with a fast native kernel), the chunk is 256 rows (as ADR 0030's dense
path) and a chunk of more than 16 rows runs the routed experts as grouped tiles:
- `group_build_kernel` (one block): histogram of the pair ids per expert, stable sort of the pair ids by expert, tiles of at most 8 pairs
  per expert (`GroupTile {expert, start, count}`, at most `experts + pairs / 8` of them);
- `mmvq_grouped_kernel<TY>` (grid: 4 rows per block x tiles, tiles past the device-side count return): each warp decodes a weight row part once
  (`Split<TY>::load` where the i-quants have one, else the per-column dot) and applies it to the tile's pairs (`row_dot_multi`), Q8_1
  activations (token rows for gate and up, pair rows for down), the IQ grid tables staged in shared memory as in the multi-column kernels;
- the pair activation (`silu(gate) * up`), the Q8_1 quantisation of it and `combine_pairs` as in the bucketed path.
Kinds: IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_M, IQ4_NL/XS, Q2_0, Q2_K, Q4_K, Q5_K, Q6_K, MXFP4, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 (not Q3_K: such a model
keeps 16-row chunks). Also in this step: the GEMM dequantiser covers the i-quants, Q3_K, Q2_0, IQ4_NL/XS and the legacy 32-blocks
(`iq_dequant_f16`; Q2_K and a few others are not on it), and the prompt-chunk attention uses `k_attention_sink` with -inf sinks (a plain
causal softmax) in place of the exact-order kernel (for `n >= 2` rows; decode keeps the exact-order kernel). The sink kernel was rewritten
with float4 lanes and thread groups after a first version took 7 ms a call.

## Consequences
Not bit-identical to the per-pair path or the CPU engine (float order, Q8_1 activations, fp16 GEMM, parallel softmax). Kernel level: every
grouped kind within 1e-4 of the per-pair native launch (`the_grouped_expert_launch_equals_the_per_pair_native_launch`); model level
(`a_fast_mode_prompt_chunk_runs_the_grouped_experts_within_tolerance_of_the_cpu_engine`, Q4_K/Q5_K/Q6_K synthetic): 6e-4 to 6e-2 (Q6_K random
blocks). A Q8_0 synthetic model is left out of that test: its quants are all non-negative, the attention softmax is one-hot and an fp16
perturbation flips the winning key (the grouped Q8_0 kernel and the fp16 GEMM are checked on their own).
Qwen3-Coder-30B UD-IQ2_XXS prefill, 1024-token prompt, 12288 MiB cap, 2 reps: 288 to about 1000 tok/s (second rep 1110-1130); decode
unchanged at 80. Greedy chat text coherent and equal in its first tokens to exact mode's. After this the GPU time of a chunk is 60% grouped
experts (about 700 us a call at 2048 pairs, not at the dp4a limit: 16-pair tiles gave no gain), 20% attention.

## What would invalidate this
A real-model quality loss from the combined fast-mode rounding on a benchmark; a model with a routed kind outside the list (it keeps the
16-row path).

## Follow-up
`qwen35moe` (`HipQwen35`) takes the same grouped chunk path (GDN and gated-attention layers unchanged, no sink attention there because of the
output gate): Qwen3.5-35B-A3B UD-IQ2_XXS fully resident, 1024-token prompt, 2 reps: prefill 270 to about 750 tok/s (second rep 1025), decode
53, text coherent and equal in its first tokens to exact mode's; synthetic fixture (`a_fast_mode_qwen35moe_prompt_chunk_runs_the_grouped_experts_within_tolerance_of_the_cpu_engine`, i-quant experts, Q6_K/Q8_0/Q4_K elsewhere) 3e-2 to 4e-2.
`Mat::fast_rows_ok` also accepts F32/F16/BF16 matrices (their row kernels have no 16-row scratch).

`gpt-oss` (`HipGptOss`), when the device routing and attention of ADRs 0031/0032 are on: 256-row prompt chunks, routing (bias, `router_rows`), grouped
MXFP4 experts (with a decode-once `Split<39>` after a first version re-decoded per column and spent 91% of the GPU time in the grouped kernel),
`k_swiglu_oai_pairs` and `k_moe_combine_rows` (down biases, weighted sum, residual), the attention in pieces of 16 rows (its score scratch stays
small). gpt-oss-20b MXFP4, 12288 MiB cap, 2 reps: prefill 231 to about 1000 tok/s (512-token prompt 985, 2048-token prompt 1075), decode
unchanged 125/122; 64-token greedy chat text identical to exact mode's. Synthetic fixture (MXFP4 variant, 37-token prompt, slot round trip and
rollback) within 5e-2.

`deepseek2` (`HipDeepseek2`, GLM-4.7-Flash), with ADR 0033's device MLA attention: 256-row prompt chunks whose attention is batched (the
latent cells of all rows in one launch `k_mla_cache_rows`, `k_mla_q` per row, the per-head absorption and expansion as grouped launches with pair =
(token, head) and expert = head, `k_mla_attn_part`/`k_mla_merge` over rows in pieces of 16) and whose routed experts are grouped tiles after the device
routing. GLM-4.7-Flash UD-IQ2_M, 12288 MiB cap: prefill about 130 to 527 tok/s (512-token prompt, 2 reps), 380 at 2048 tokens, decode unchanged
(58 / 49); greedy chat text identical to exact mode's. The synthetic `wide_mla` fixture now also stores the routed experts as Q8_0 and uses signed quants
(its first one-sided quants made the softmax one-hot and a rollback replay flip one token): 2e-7 of scale against the CPU engine, prefill, slot
round trip and rollback included. The old `prefill_dense_fn!` macro is gone (both users write `prefill` by hand).

## Not done
`qwen4exp` prompt chunks (their own chunk paths keep 16 rows); Q3_K; the KV window; tuning the grouped kernel
further (LDS tiling of the weights, WMMA).
