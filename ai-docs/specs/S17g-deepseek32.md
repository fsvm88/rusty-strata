# S17g: DeepSeek V3.2 (`general.architecture = deepseek32`)

Same module as V2/V3,
`strata_engine::deepseek2` (the `indexer` field of the hyperparameters selects the sparse path); Vulkan: `strata_vulkan::Deepseek2Vk`.
Parent: [S17](S17-multi-architecture.md). Base: [S17f](S17f-deepseek2.md), whose MLA attention, routing, YaRN set-up, FFN and layer/head rules
all apply unchanged. Decision record: [ADR 0024](../decisions/0024-new-architectures-cpu-first-synthetic-oracle.md). Reference (read-only,
MIT, the llama.cpp fork vendored by upstream Strata): `src/models/deepseek32.cpp`, `src/llama-graph.cpp` (`build_attn` with `top_k`),
`src/llama-kv-cache.cpp` (the Hadamard matrix), `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_top_k_f32`).

## What differs from V3 (DeepSeek Sparse Attention)
- **A lightning indexer per layer** chooses which cached positions the MLA attention may read. For the token at `pos`:
  `iq = indexer.attn_q_b . rms(wq_a . x)` (the same normed latent query the main query uses), `indexer_heads` heads of `indexer_dim`;
  `ik = LayerNorm(indexer.attn_k . x)` with weight and bias, epsilon 1e-6 (`hparams.f_norm_eps`), `indexer_dim` wide; both are rotated
  NEOX-style over their **first** `rope.dimension_count` elements (the layout is `[rope | nope]`, the reverse of the main query), with the
  model's rope scaling; the head weights are `w = indexer.proj . x / sqrt(indexer_dim * indexer_heads)`.
  The score of cached position `j` is `sum_h relu(iq_h . ik_j) * w_h` (the `w` scale cannot change a ranking and is kept to match).
- **Sparse attention.** The attention softmax and the weighted latent run over the `top_k` best-scoring positions only; while the cache holds
  `top_k` positions or fewer, over all of them. The score scale, rope, absorbed query and value expansion are V3's.
- **Ties follow libstdc++.** ggml keeps the `top_k` set with `std::partial_sort(idx, idx + k, idx + n, data[a] > data[b])`. A ReLU makes exact
  zeros common, so ties at the selection boundary are common, and which tied positions stay is the heap algorithm's doing, not the lowest
  index. `partial_sort_top_k` reproduces libstdc++'s heap selection exactly; replacing it by "lowest index first" fails the oracle.
- **The Hadamard rotation is not applied.** llama.cpp multiplies `iq` and `ik` by an orthonormal Walsh-Hadamard matrix (blocks of the largest
  power of two, at least 64, dividing the head width) after the rope and before the dot products. Applied to both, an orthogonal matrix
  leaves every dot product unchanged, so only the rounding differs (measured: oracle differences stay below 5e-6).
- **Routing without groups:** the group keys are not read for this architecture (llama.cpp's loader does not), so no group-limited routing;
  sigmoid or softmax gating, selection bias, normalisation and scale as in V3. The query is always low-rank (`attn_q_a` required).
- **The cache row** is `[c, k_pe, ik]` per position on the key side (`kv_lora + rope + indexer_dim`), nothing on the value side; the indexer
  key is stored after the rope, before llama.cpp's Hadamard rotation (above).

## Requirements
- **S17g-R001 Hyperparameters:** `deepseek32.attention.indexer.head_count`, `.key_length`, `.top_k` are required (a missing key is a typed
  error naming it); zero values, an indexer width below `rope.dimension_count` and a missing `attention.q_lora_rank` are errors; the
  group keys are ignored; everything else is S17f-R001 under the prefix `deepseek32.`.
- **S17g-R002 Tensors:** per layer, in addition to S17f-R002: `indexer.k_norm.weight` and `.bias` (`[indexer_dim]`), `indexer.proj.weight`
  (`[n_embd, indexer_heads]`), `indexer.attn_k.weight` (`[n_embd, indexer_dim]`), `indexer.attn_q_b.weight` (`[q_lora, indexer_heads *
  indexer_dim]`), on dense layers too. A missing tensor or a wrong shape names the tensor.
- **S17g-R003 Cache layout:** one key row of `kv_lora + rope + indexer_dim` per position per layer, value side empty.
- **S17g-R004 State:** chunks are bit-identical to single tokens; checkpoint and restore roll the indexer keys back with the rows.
- **S17g-R005 Indexer and selection:** as above (score, `top_k`, libstdc++ tie rule, rope on the first `rope` elements, LayerNorm, no
  Hadamard); with `top_k` at or above the context length the model reads everything.
- **S17g-R010 llama.cpp oracle:** logits and top-1 agree with llama.cpp (CPU, one thread, F32 KV, flash attention off) at nine positions of
  a synthetic model within 1e-4 absolute, for two cases with `top_k` 3 (so six of the nine positions select): `deepseek2_synth_dsa` and
  `_dsa_yarn` (YaRN factor 4 with a log multiplier). Measured worst differences: 4.5e-6 and 2.9e-6. Mutants (run and reverted):
  no sparsity (582 mismatches), `top_k + 1` (582), lowest-index tie-break (291, first at position 6 of the `dsa` case), no ReLU (580), no
  rope on the indexer key (483 and 580), no LayerNorm bias (194). **Not detected:** dropping the `1/sqrt(indexer_dim * indexer_heads)` weight
  scale (it cannot change a ranking, so it cannot change a result).
- **S17g-R011 Registry and server:** `general.architecture = deepseek32` resolves to `Arch::Deepseek32`; the CPU server engine runs it, and so
  does the Vulkan engine (`Deepseek2Vk`, synthetic files only).
- **S17g-R006 Session files:** as S17f-R012; the key row is `kv_lora + rope + indexer_dim` wide, so a V3 file cannot be bound to a V3.2 model.

## Unknowns and limits (honest state)
- **U1 No full model has run.** One real file with the indexer has been checked on the CPU engine:
  `sszymczyk/DeepSeek-V3.2-4Layers-GGUF` `Q8_0` (16 GB, the first four layers: width 7168, 128 heads, 256 experts with 8
  used in 8 groups with 4 kept, sigmoid gating, indexer 64 heads of 128 keeping 2048; not on disk now). 2100-token
  prompts of random ids against llama.cpp (`oracle_rows`, `moe_real_oracle.rs` with `STRATA_LLAMA_TOKENS` /
  `STRATA_LLAMA_POSITIONS`), including positions past 2048 where the indexer selects: top-1 identical at all listed
  positions but one near tie, worst relative logit error 8.2e-2 = 0.18x the float-order sensitivity (loose). The other
  57 layers and a context far past `top_k` are unchecked. The synthetic model is width 64 with an indexer of 2 heads of
  64 keeping 3 positions. The unsloth V3.2 pack is stored as `deepseek2` without indexer tensors (S17f U4).
- **U2 Speed.** The indexer scores every cached position against every indexer head for every token and layer, token by token, with no
  batching or parallelism: quadratic in the context and unmeasured.
- **U3 Ties on real data.** The tie rule is exact for libstdc++'s `std::partial_sort`; llama.cpp built with another standard library, or
  with the fused lightning-indexer kernel (`cparams.fused_lid`), may break ties differently. The oracle ran the unfused CPU path.
- **U4 Not implemented:** the next-token-prediction (MTP) block (refused if present), the indexer's quantised cache types (the cache format
  is the engine's KV format), `deepseek32` variants with a different rope type for the indexer, GLM-DSA (`glm-dsa`, not built).
- **U5 Tokenizer:** V3.2 uses the `deepseek-v3` pre-tokenizer (S02-R048), checked by split only; no V3.2 vocabulary is on this machine and
  its chat template has not been run (S17g does not cover templates).
- **U6 Vulkan** as S17f-U7; the indexer projections run on the device, the selection on the host. Synthetic only. See
  [vulkan-engines.md](../research/vulkan-engines.md).
