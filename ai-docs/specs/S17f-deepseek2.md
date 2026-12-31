# S17f: DeepSeek V2 / V3 (`general.architecture = deepseek2`)

Parent: [S17](S17-multi-architecture.md) (R004, "M4"). Siblings: [S17e](S17e-gptoss.md) and the attention-only MoEs. Decision record:
[ADR 0024](../decisions/0024-new-architectures-cpu-first-synthetic-oracle.md). Reference (read-only, MIT, the llama.cpp fork vendored by
upstream Strata): `src/models/deepseek2.cpp` (`llama_model_deepseek2`, the `is_mla` branch of `graph`), `src/llama-graph.cpp`
(`build_moe_ffn`), `src/llama-context.cpp` (the YaRN `attn_factor` set-up), `src/llama-model.cpp` (`llama_model_rope_type`: NORM).
DeepSeek V3 uses this same architecture name; V3.2 (`deepseek32`) is [S17g](S17g-deepseek32.md), built in this module; V4 (`deepseek4`) is [S17h](S17h-deepseek4.md), its own module.
Vulkan engine: `strata_vulkan::Deepseek2Vk`.

## Purpose and what differs from the other MoEs
- **Multi-head latent attention, absorbed form** (the layout of current GGUF converters: `attn_k_b` and `attn_v_b` present, `key_length_mla`
  set). Per token: the query is `wq_b . rms(wq_a . x)` (`wq . x` in the lite variant), `nope + rope` wide per head. The key/value input is
  `kv = wkv_a_mqa . x`: the first `kv_lora` values are the latent `c` (RMS normed with `attn_kv_a_norm`), the last `rope` the rotary key `k_pe`.
  RoPE is **NORM** (adjacent pairs) over the `rope` values only: `k_pe` and each head's query `rope` part. The query's `nope` part is absorbed:
  `q_abs[h] = wk_b[h] . q_nope[h]` (`kv_lora` wide). Every head scores `[q_abs[h], q_pe[h]]` against the cached rows `[c, k_pe]` (one kv head),
  softmax, weights the cached latents, then `wv_b[h]` expands to `v_dim` per head, and `wo` projects the concatenation.
- **Score scale** `mscale^2 / sqrt(nope + rope)` with llama.cpp's YaRN pre-scaling: `attn_factor_org = attn_factor * (1 + 0.1 ln(1/freq_scale))`,
  `mscale = attn_factor_org * (1 + 0.1 * yarn_log_mul * ln(1/freq_scale))`, where `yarn_log_mul` is the key `rope.scaling.yarn_log_multiplier`
  divided by 0.1 (the converter writes `mscale_all_dim * 0.1`). With no scaling this is `1 / sqrt(nope + rope)`.
- **YaRN attention factor for the RoPE** (llama.cpp `get_yarn_attn_factor`, `llama-model.cpp` and `models/deepseek2.cpp`): with
  `ext_factor != 0` and `f = 1/freq_scale`, the factor handed to RoPE is `a / (1 + 0.1 ln f)`, times `rope.scaling.attn_factor` when present.
  `a` is `get_mscale(f, 1)` when `log_mul` is 0, else 1 for `deepseek2` (its `mscale` and `mscale_all_dim` are equal and cancel) and
  `get_mscale(f, 1) / get_mscale(f, log_mul)` for `deepseek32`; `get_mscale(s, m)` is 1 for `s <= 1` and `0.1 m ln s + 1` otherwise. The two
  agree at a `log_mul` of 1, the only value the llama.cpp oracle cases use: a `deepseek32` file with another one is checked against
  llama.cpp's source only, not against its output.
- **FFN:** the first `leading_dense_block_count` layers are a dense SwiGLU of `feed_forward_length`; the others are a routed MoE plus a shared
  expert (`expert_shared_count * expert_feed_forward_length` wide), outputs added.
- **Router:** logits `ffn_gate_inp . x`; probabilities by `expert_gating_func` (absent or 1: softmax, 2: sigmoid); a selection bias
  (`exp_probs_b.bias`, V3) is added for the selection only; with `expert_group_count > 1` each group scores the sum of its two best selection
  scores, the best `expert_group_used_count` groups stay and the other experts are masked out; the top `expert_used_count` of the selection
  scores are chosen; the weights are the *unbiased* probabilities of those experts, divided by their sum (floor `6.1035e-5`) when
  `expert_weights_norm` is true, then multiplied by `expert_weights_scale` when that is neither 0 nor 1.

## Requirements
- **S17f-R001 Hyperparameters:** keys under `deepseek2.`: `block_count`, `embedding_length`, `attention.head_count`, `rope.dimension_count`,
  `attention.kv_lora_rank`, `attention.layer_norm_rms_epsilon`, `attention.key_length_mla`, `attention.value_length_mla` are required (a
  missing one is a typed error naming it; the two `_mla` keys' absence is "only the MLA layout is implemented"); `attention.q_lora_rank` is
  required when the file has `attn_q_a.weight`; the others default as in llama.cpp (dense layers 0, `expert_gating_func` softmax, scale 0, norm
  false, base 10000). Invalid values (zero sizes, an odd `rope`, `key_length_mla <= rope`, dense layers beyond the block count, `expert_used_count`
  above `expert_count`, a group count that does not divide the experts, kept groups outside `1..groups`, kept groups that cannot hold
  `expert_used_count` experts, a missing shared expert, a gating function other than 1 or 2) are `ModelError::Hparam` or `Unsupported`.
- **S17f-R002 Tensors:** `token_embd.weight`, `output_norm.weight`, `output.weight` (absent: the input table), and per layer `attn_norm`,
  `attn_q_a` + `attn_q_a_norm` + `attn_q_b` or `attn_q`, `attn_kv_a_mqa`, `attn_kv_a_norm`, `attn_k_b` (`[nope, kv_lora, n_head]`), `attn_v_b`
  (`[kv_lora, v_dim, n_head]`), `attn_output`, `ffn_norm`; dense layers `ffn_gate/up/down`; MoE layers `ffn_gate_inp`, optional
  `exp_probs_b.bias`, `ffn_{gate,up,down}_exps`, `ffn_{gate,up,down}_shexp`. A missing tensor or a wrong shape names the tensor.
- **S17f-R003 Refused, not ignored:** a fused `ffn_gate_up_exps`, biases on the router, experts, query or output
  projection, `rope_freqs.weight`, `.scale` tensors, a next-token-prediction block past the last layer, per-layer array widths, and a file that
  mixes the plain and the low-rank query across layers are `ModelError::Unsupported`.
- **S17f-R004 Attention and cache:** as above. The KV cache holds one row `[c, k_pe]` per position on the key side and nothing on the value side
  (the values are the latent half of the key row); `forward_batch` positions are consecutive.
- **S17f-R005 Rope:** NORM pairing over the `rope` values; the scaling is the file's (S20) with the attention factor above; flags and config
  replace it (`set_rope_scaling`).
- **S17f-R006 Routing and FFN:** as above; experts run in parallel, one task each, accumulated in the router's order; the shared expert is added
  after the routed sum.
- **S17f-R007 Layer and head:** `x_out = ffn(norm(attn(norm(x)) + x)) + (attn(norm(x)) + x)`; head = output RMS norm and output matrix; a
  non-finite value is `ModelError::NonFinite`.
- **S17f-R008 Chunks:** `forward_batch` and `forward_batch_all` are bit-identical to feeding the tokens one by one (also for any `prefill_rows` block size, U2).
- **S17f-R009 State:** attention-only `SeqState`; checkpoint, restore, truncation and every KV format work; a refused token or an empty chunk
  consumes nothing.
- **S17f-R010 llama.cpp oracle:** logits and top-1 agree with llama.cpp (CPU, one thread, F32 KV, flash attention off) at nine positions of a
  synthetic model within 1e-4 absolute, for four cases: V2 routing (`deepseek2_synth_v2`), V3 routing with sigmoid, bias, groups, normalisation
  and scale (`_v3`), the lite variant with 27 layers (`_lite`) and V3 with YaRN and a log multiplier (`_yarn`). Measured worst differences: 4.1e-6, 4.7e-6, 2.6e-5, 3.8e-6. Seven mutants die: no group masking, no selection bias, weights from the biased scores, no
  log multiplier in the score scale (yarn case only), NEOX instead of NORM for `k_pe`, no shared expert, the wrong head's `wk_b`.
- **S17f-R011 Registry and server:** `general.architecture = deepseek2` resolves to `Arch::Deepseek2`; the CPU server engine runs it, and so does the
  Vulkan engine (`Deepseek2Vk`).
- **S17f-R012 Session files:** a `deepseek2` / `deepseek32` session saves as slot kind 7 (the attention-only state: per layer the key rows and an empty value side)
  and restores bit-exactly (the continuation of the restored state equals the continuation of the live one); a file whose rows are not `pos` rows of the
  model's row width, a file of another model or architecture, a position that disagrees with the prompt, and a damaged file are refused with a sentence
  (S10 slot rules). The server test saves on one engine, restores on another and checks the continuation against a third that never saw the first request.

## Unknowns and limits
- **U1 Model shapes.** The oracle numbers above are a synthetic model (width 64, 4 heads, latent 24). The V2 (236B) and
  DeepSeek-V3 shapes and quantisation mixes are unverified: neither has been run.
- **U2 Batched prefill** (also `deepseek32`). A chunk runs in blocks of `prefill_rows` rows (default 256,
  `set_prefill_rows`): the query, latent key/value and indexer projections, `wo`, the router, every expert and the shared
  and dense FFN matrices run once per block (`matmul`); the stateful part (rope, cache append, indexer selection,
  attention) runs row by row in order. Bit-identical to token by token for any block size
  (`any_prefill_block_size_gives_the_same_bits`: V2, lite, V3, V3.2 with the indexer, legacy `attn_kv_b`). Single-token
  `forward` uses `matvec`. On the real DeepSeek-Coder-V2-Lite Q4_K_M (`strata bench`, CPU, 8 threads pinned to one CCD,
  128-token prompt, 16 generated, 2 reps): prefill 22.6 tok/s (min 20.1), decode 15.1 tok/s.
- **U3 Session files** (R012): the slot file stores the key rows (`kv_lora + rope` values per cell, one more indexer key
  on V3.2) and an empty value side; the file is the whole cache in f32. Not run against a real model.
- **U4 Real files.** Older conversions (`bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF` `Q4_K_M`, 10.4 GB: unsplit
  `attn_kv_b.weight`, no `*_mla` keys, Q5_0 expert tensors) are accepted: the loader splits `attn_kv_b` per head, the
  same values as llama.cpp's non-absorbed path with different rounding; a synthetic legacy file gives the split model's
  logits within 1e-4. This file generates coherent code, and `tests/moe_real_oracle.rs`
  (`real_deepseek2_logits_match_llama_cpp`, ignored) compares five prompt positions with llama.cpp: worst relative logit
  error 4.4e-2 of the row maximum, 0.83x the model's own float-order sensitivity (5.4e-2); top-1 agrees at four positions
  and differs at one where llama.cpp's own gap is inside that noise. Weak evidence by construction. The V3 layout was run
  on `unsloth/DeepSeek-V3.2-UD-TQ1_0.gguf` (161 GB, `general.architecture = deepseek2`, no indexer tensors, 61 layers,
  256 experts, needs IQ1_S, S01-R031): a sensible answer and top-1 identical at five positions, worst relative error
  4.6e-2 = 0.18x a very high sensitivity (2.5e-1; a very loose bound). Not run: V2, DeepSeek-V3 proper, long contexts.
- **U5 Not implemented:** `deepseek2-ocr`, GLM-4.7 Lite (llama.cpp picks a sigmoid default by layer count and
  vocabulary; not applied here, so such a file runs with softmax unless it writes `expert_gating_func`), Kimi and
  Mistral-large attention temperature scaling (`attention.temperature_scale`).
- **U6 Tokenizer.** The `deepseek-llm`, `deepseek-coder`, `deepseek-v3` pre-tokenizers are built (S02-R048): splits equal
  llama.cpp's, ids equal on its llm and coder vocabularies; `deepseek-v3` has no vocabulary to check ids against. The
  DeepSeek chat templates render byte-identically to the Python reference (S03-R012); special tokens are unchecked
  against a real vocabulary.
- **U7 Vulkan** (`Deepseek2Vk`): matrix projections and FFN on the device; indexer selection on the host with the CPU engine's own
  code; the MLA attention core runs on the device within size limits (not bit-identical on quantised weights) and on the
  host otherwise; f32 KV only, slots of the CPU kind, synthetic parity tests and a
  hand-run real-file check on V2-Lite (`strata-vulkan/tests/moe_real.rs`, approximate parity, near ties can flip top-1).
  No V3.2 indexer file or the 161 GB file has run there. See [vulkan-engines.md](../research/vulkan-engines.md).
