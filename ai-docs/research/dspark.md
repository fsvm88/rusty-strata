# DSpark (confidence-scheduled, semi-autoregressive speculative decoding) for DeepSeek V4 Flash

Researched for ADR 0027 / spec S25. Everything below is from the sources listed, read through a page summariser except
the GGUF header, which was read from the real file. Nothing here was run against llama.cpp: no llama.cpp checkout or build exists on this
machine, so the numbers and the graph are the sources' claims, and the port's acceptance rate is what will test them.

## Sources

- Paper: "DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation", arXiv 2607.05147 (the PDF could not
  be text-extracted here; its method is taken from the llama.cpp sources below, not from the paper itself).
- llama.cpp PR #25173 (DSpark on a Qwen3 backbone, merged 2026-07-28) and PR #25784 "DeepseekV4 MTP + DSpark" (merged 2026-08-02);
  `docs/speculative.md`; `src/models/dflash.cpp`, `src/models/deepseek4.cpp`, `common/speculative.cpp` on master.
- Model cards: `singulared/DeepSeek-V4-Flash-0731-DSpark-GGUF` (Q2K-Q4K 7.83 GiB, BF16 10.15 GiB), `YanissAmz/DeepSeek-V4-Flash-DSpark-draft-GGUF`.

## What it is

A **block drafter**: one forward pass of a small DeepSeek-V4-shaped network (3 blocks) produces a whole block of draft tokens. It is
conditioned on the **target's hidden states** (a "tap" of three layers), injected into the drafter's attention as extra keys/values.
"Semi-autoregressive" is the **Markov head**: a low-rank logit bias that depends on the previous draft token, chained greedily inside the
block, so each position still sees its left neighbour without a second forward pass. A **confidence head** predicts each position's
acceptance probability; the block is cut at the first position below `p_min`. The target verifies the block in one batched pass, so the
output equals plain decoding whatever the drafter proposes (our `decode` already keeps a draft only when the sampler would pick it).

## The drafter file (read from `DeepSeek-V4-Flash-0731-DSpark-Q2K-Q4K.gguf`)

- `general.architecture = dflash`, 3 blocks, no token embedding and no output matrix: **the target's are used** (vocabulary 129280).
- Hparams under `dflash.*`: `embedding_length 4096`, 64 heads, 1 KV head (shared K = V), `key_length 512`, `q_lora_rank 1024`,
  `output_group_count 8`, `output_lora_rank 1024`, `rope.dimension_count 64`, `sliding_window 128`, `compress_ratios [0,0,0]` (no compression,
  no indexer used), 256 experts / 6 used / width 2048 / 1 shared, `expert_gating_func 4` (sqrt-softplus), `swiglu_clamp 10`, 4 hyper-connection
  streams, `block_size 5`, `target_layers [41, 42, 43]`, `tokenizer.ggml.mask_token_id 128799`, yarn rope keys (`factor 16`, base 10000).
- Per block, the **same tensor names as a V4 layer** (`attn_q_a/b`, `attn_kv`, `attn_kv_a_norm`, `attn_output_a/b`, `attn_sinks`, `hc_attn_*`,
  `hc_ffn_*`, `ffn_gate_inp`, `exp_probs_b.bias`, routed and shared experts): Q8_0 attention, Q2_K gate/up and Q4_K down experts in this file.
- Global: `fc.weight [12288, 4096]` (three tapped states to the model width), `enc.output_norm.weight`, `output_hc_{fn,base,scale}.weight` (the
  hyper-connection head), `output_norm.weight`, `markov_w1.weight [256, vocab]`, `markov_w2.weight [256, vocab]` (rank 256), `conf_proj.weight [4352]`
  (= 4096 + 256, no bias).

## The target side

- The tap is the residual stream **entering** layer `il` for `il` in `target_layers` below the layer count, averaged over the 4 hyper-connection streams
  (`build_hc_mean`: sum / hc, no learned weights); the id equal to the layer count (43) is the output of the last layer, same mean. Width 4096 each.
- The three taps of one position are stacked into a 12288 row (the order of `target_layers`).

## The procedure (llama.cpp `common_speculative_impl_draft_dflash`, DSpark mode)

1. **Inject.** For every target position processed (prompt and verified tokens), `g = RMSNorm(fc · taps, enc.output_norm)`. In each drafter
   block: `kv = kv_norm(attn_kv · g)`, rotated at the **target** position on its trailing 64 dims; written to the block's sliding-window
   cache (K = V). Nothing is written for rejected drafts.
2. **Draft.** One batch: the anchor (the last accepted token, not yet fed to the target) at position `pos0`, then `n - 1` mask tokens
   (`mask_token_id`) at the next positions (`n` = draft length, at most `block_size`). Anchor-first: the anchor's own output position already
   predicts the first draft token (`sample_from_anchor`, the default).
3. **Block forward.** Embedding from the target's table. Per block: HC pre-mix, `attn_norm`, latent query `q_b(RMSNorm(q_a x))`, per-head RMS
   norm and rope on the query; the block rows' own `kv` as in step 1; attention is **non-causal**: every block row attends to the cached
   context window and to all block rows; softmax with the per-head sink; inverse rope on the values; grouped low-rank output projection; HC
   post; HC pre-mix, `ffn_norm`, MoE (6 of 256, shared expert); HC post. Then the hyper-connection head, `output_norm` (`h_i`) and the target's
   output matrix (`logits_i`).
4. **Markov chain (greedy).** `prev_0 = anchor`; for each position `i`: `m_i = markov_w1[prev_i]` (256 values), `bias_i = markov_w2ᵀ m_i`
   (a vector over the vocabulary), `col_i = logits_i + bias_i`, `draft_i = argmax col_i`, `prev_{i+1} = draft_i`.
5. **Confidence.** `conf_i = sigmoid(conf_proj · [h_i ; m_i])`. With `p_min > 0` the block is cut before the first position with `conf_i < p_min`.
6. **Verify and roll back.** The target feeds `[anchor, draft_0 ..]` in one pass; accepted positions' taps are injected; the block's own
   keys/values are never kept (the cache holds only injected context).

## Not in the sources / unverified

- The exact ordering and scaling of the rope on the block rows and the injected rows for this checkpoint (yarn keys are present; whether the
  window-only layers use them is not stated), and whether `fc` consumes the taps in `target_layers` order. A wrong guess lowers the acceptance rate; it
  cannot change the text. These are the first things to vary if the real acceptance rate is far below the published 0.5-0.75.
- Published speed-ups (+43..47% at `n_max 2` on a Radeon 8060S; 1.73x vs 1.56x for MTP on a GB10; some setups report a slowdown) are from GPU
  rigs. Our CPU engine runs this target at about 3.4 tok/s, so a measurement here is the only thing that says what it gains.

## Result of the port

Measured on the real files (spec S25-R009): acceptance 90% on code and 40-50% on free text with 2-3 drafts, text identical to plain decoding, but slower on this disk-bound machine. The drafter was removed on 2026-12-27 (ADR 0027). The published speed-ups were not reproduced here and
should not be expected on a machine whose target does not fit in memory. The unverified choices listed above (rope on injected rows, tap order in `fc`) were not varied: the acceptance rate does not call for it.

