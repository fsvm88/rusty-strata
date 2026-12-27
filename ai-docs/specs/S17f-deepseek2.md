# S17f: DeepSeek V2 / V3 (`general.architecture = deepseek2`)

Status: **built for the CPU engine; oracle-tested on synthetic files; one real file run (DeepSeek-Coder-V2-Lite Q4_K_M, U4)**. `strata_engine::deepseek2`.
Parent: [S17](S17-multi-architecture.md) (R004, "M4"). Siblings: [S17e](S17e-gptoss.md) and the attention-only MoEs. Decision record:
[ADR 0024](../decisions/0024-new-architectures-cpu-first-synthetic-oracle.md). Reference (read-only, MIT, the llama.cpp fork vendored by
upstream Strata): `src/models/deepseek2.cpp` (`llama_model_deepseek2`, the `is_mla` branch of `graph`), `src/llama-graph.cpp`
(`build_moe_ffn`), `src/llama-context.cpp` (the YaRN `attn_factor` set-up), `src/llama-model.cpp` (`llama_model_rope_type`: NORM).
DeepSeek V3 uses this same architecture name; V3.2 (`deepseek32`) is [S17g](S17g-deepseek32.md), built in this module; V4 (`deepseek4`) is [S17h](S17h-deepseek4.md), its own module.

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
  llama.cpp's source only (read 2026-12-27), not against its output.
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
  and scale (`_v3`), the lite variant with 27 layers (`_lite`) and V3 with YaRN and a log multiplier (`_yarn`). Measured worst differences,
: 4.1e-6, 4.7e-6, 2.6e-5, 3.8e-6. Seven mutants die: no group masking, no selection bias, weights from the biased scores, no
  log multiplier in the score scale (yarn case only), NEOX instead of NORM for `k_pe`, no shared expert, the wrong head's `wk_b`.
- **S17f-R011 Registry and server:** `general.architecture = deepseek2` resolves to `Arch::Deepseek2`; the CPU server engine runs it; the device
  engines refuse it by name.
- **S17f-R012 Session files:** a `deepseek2` / `deepseek32` session saves as slot kind 7 (the attention-only state: per layer the key rows and an empty value side)
  and restores bit-exactly (the continuation of the restored state equals the continuation of the live one); a file whose rows are not `pos` rows of the
  model's row width, a file of another model or architecture, a position that disagrees with the prompt, and a damaged file are refused with a sentence
  (S10 slot rules). The server test saves on one engine, restores on another and checks the continuation against a third that never saw the first request.

## Unknowns and limits (honest state)
- **U1 No real file.** Every number above is a synthetic model (width 64, 4 heads, latent 24). The real models' sizes are **[UNVERIFIED, recalled, not in this repository]**
  (V2-Lite around 27 layers with 64 routed experts and softmax routing, V3 around 61 layers with 256 experts, sigmoid routing, expert groups and 128
  heads; only the layer counts 61 and 27 appear in the llama.cpp loader's `switch`) and so are their quantisation mixes. None of them has been run.
  No such file is on this machine.
- **U2 Batched prefill (built; also `deepseek32`).** A chunk runs in blocks of `prefill_rows` rows (default 256, `set_prefill_rows`): the query, latent key/value and indexer projections, `wo`, the router, every expert and the shared and dense FFN matrices run once per block (`matmul`); the stateful part (rope, cache append, indexer selection, attention) runs row by row in order. Bit-identical to token-by-token for any block size (`any_prefill_block_size_gives_the_same_bits`: V2, lite, V3, V3.2 with the indexer, legacy `attn_kv_b`; 40 tokens, blocks 1, 7, 16, 256). Single-token `forward` is unchanged (it still uses `matvec`). Measured on the real DeepSeek-Coder-V2-Lite Q4_K_M (`strata bench`, CPU, 8 threads pinned to one CCD, 128-token prompt, 16 generated, 2 reps): prefill 22.6 tok/s (min 20.1), decode 15.1 tok/s; the pre-change prefill was **not measured** here (it ran token by token, so it was at decode speed or below). The heads of a token still run as rayon tasks (results independent of the schedule). The V3.2 real indexer file (4 layers) was not re-run after this change; only the synthetic oracle tests were.
- **U3 Session files** (built, R012): the slot file stores the key rows (`kv_lora + rope` values per cell, one more indexer key on V3.2) and an empty value side. Not
  run against a real model; the file size is the whole cache, f32.
- **U4 Legacy files and the one real run.** Older conversions (the real `bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF` `Q4_K_M`, 10.4 GB: unsplit `attn_kv_b.weight`, no `*_mla` keys, `attention.key_length` 192 / `value_length` 128, Q5_0 expert tensors) are accepted: the loader splits `attn_kv_b` per head (key rows dequantised once to f32 and applied absorbed, value rows read in place), the same values as llama.cpp's non-absorbed path with different rounding; a synthetic legacy file gives the split model's logits within 1e-4. The real file generates coherent code (`strata generate --chat`, 80 tokens, 9 s wall including load; no speed claim) and `tests/moe_real_oracle.rs` (`real_deepseek2_logits_match_llama_cpp`, ignored, by hand) compares five prompt positions with llama.cpp: worst relative logit error 4.4e-2 of the row maximum, 0.83x the model's own float-order sensitivity (5.4e-2; even a 1e-7 nudge moves the logits by 3.5e-2 here, probably routing flips); top-1 agrees at four positions and differs at one where llama.cpp's own gap between the two picks (0.11) is inside that noise. Weak evidence by construction.
  **V3-scale:** `unsloth/DeepSeek-V3.2-GGUF` `DeepSeek-V3.2-UD-TQ1_0.gguf` (161 GB single file, the split `attn_k_b`/`attn_v_b` layout, 61 layers, 256 experts, q-LoRA, mixes IQ1_S, IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_K, Q4_K, Q5_K, Q6_K, Q8_0, F16, F32) loads and runs through this module after IQ1_S was added (S01-R031; the first real IQ1_S data): `strata generate --chat` reasons to "Paris" (120 s wall including load on a 62 GB machine; no speed claim), and the five-position llama.cpp comparison gives top-1 identical at all five, worst relative logit error 4.6e-2 = 0.18x the model's float-order sensitivity (2.5e-1: a 1.6-bit pack is very sensitive, so the bound is very loose). **The file's architecture key is `deepseek2` and it has no indexer tensors**, so it exercises V3 attention and routing, not the `deepseek32` indexer (S17g): the real V3.2 indexer path is still untested on a real file. Not run: V2 (236B), DeepSeek-V3 proper, a q-LoRA model (V2-Lite has the plain query), long contexts, speed.
- **U5 `deepseek2-ocr`, GLM-4.7 Lite (a sigmoid default chosen by layer count and vocabulary in llama.cpp), Kimi and Mistral-large attention
  temperature scaling** (`attention.temperature_scale`) are not implemented. A file relying on them is refused only where a key or tensor says so;
  the GLM default (sigmoid when `expert_gating_func` is absent) is *not* applied here, so such a file would run with softmax: write the key.
- **U6 The DeepSeek tokenizer** (`pre` values `deepseek-llm`, `deepseek-coder`, `deepseek-v3`) is built (S02-R048): splits equal
  llama.cpp's, ids equal on its llm and coder vocabularies; `deepseek-v3` has no vocabulary to check ids against, and the DeepSeek chat templates (V3.1, V3.2, V4, V4-Flash, R1-Distill-Qwen) render byte-identically to the Python reference (S03-R012)
  but have not been run against a real file or vocabulary (special tokens such as `<｜User｜>` unchecked).
- **U7 No device path** (wgpu, HIP): refused by architecture.
