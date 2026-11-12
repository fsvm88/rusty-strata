# 0037: The V3.2 lightning indexer on the HIP device (fast mode)

Status: accepted (the last open item speed-up list; user: "work autonomously through the remaining wins").

## Context
`deepseek32` models (spec S17g) pick, per token, the `top_k` cached positions the MLA attention may read, with a per-layer "lightning
indexer". The HIP engine ran the indexer's three projections on the device but left the stateful part (the key cache, the scores, the selection
and the attention) on the host core, so a V3.2 file never used the device MLA attention of ADR 0033.

## Decision
In fast mode with an f32 cache, a head size that is a multiple of 4 and the split or legacy per-head matrices, `HipDeepseek2` runs the indexer on
the device for the layers it holds:
- the indexer query heads (`indexer.attn_q_b` on the normed query latent) and the key (`indexer.attn_k`) are rotated NEOX-style on their first
  `rope` values with the same rope table as the MLA key (`hip.rope`), the key first through `k_layer_norm_bias` (weight, bias, eps 1e-6); the key
  goes into a per-layer device cache `[cell][indexer_dim]` (`dik`, f32);
- once the cache holds more than `top_k` cells, `k_idx_score` computes `sum_h relu(iq_h . ik_p) * w_h / sqrt(dim * heads)` for every cached
  position and `k_topk_select` (one 1024-thread block: a radix selection of the k-th largest score, then an ordered compaction) writes the `top_k`
  best positions ascending to a cell list; `k_mla_attn_part` takes that list (`cells`) instead of the contiguous range, so the existing split MLA
  attention reads only the selected cells;
- slot state and restore merge and split the cache row `[latent, rotated k_pe, indexer key]` the CPU engine stores, `kv_usage` counts the key cache.
Prompt tokens go one at a time (the chunked paths know no selection); the Hadamard rotation of llama.cpp is not applied, as in the CPU engine
(S17g-R005).

## Consequences
Not bit-identical to the CPU engine (fast mode). **Ties:** among equal scores (a ReLU score of exactly zero is common) the CPU engine takes the
positions libstdc++'s heap-based `partial_sort` leaves, the device takes the lowest positions, so the two diverge at a tie on the selection boundary;
the synthetic test therefore uses seeds without such a tie (2, 3, 6, 7; the other tested seeds diverge at one). Kinds without an expert-indexed
kernel, packed KV formats (`--kv`) and exact mode keep the host core.

**Evidence.** Synthetic: `the_device_indexer_selects_and_attends_like_the_cpu_engine` (S24-R026; token by token, prefill, slot round trip and rollback at two
splits, 4 seeds, 1e-7 of scale). Real file (V3.2 4-layer Q8_0, 3 of 4 layers on the device with a 12288 MiB budget, fast mode, a 2100-token prompt of
random ids, `STRATA_HIP_FAST=1` on the hand-run test `the_real_v32_indexer_selects_on_the_device_past_its_window...`): top-1 identical to the CPU
engine at positions 2047, 2048, 2060 and 2099 (the selection starts at 2048), worst relative logit difference 2.4e-3 to 4.7e-3 of the row maximum. No
speed figure: the host-side CPU layer dominates that run (255 s).

## What would invalidate this
A real V3.2 file where tie order matters for quality (llama.cpp's own order is also implementation-defined); a context so long that the single-block
selection (4 passes over `n` scores) shows up in decode time.
