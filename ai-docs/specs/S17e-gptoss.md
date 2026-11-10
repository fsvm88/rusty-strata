# S17e: `gpt-oss` (`general.architecture = gpt-oss`)

Status: **built for the CPU engine; oracle-tested on synthetic files; one real file run (gpt-oss-20b MXFP4, U1)**. `strata_engine::gptoss`.
Parent: [S17](S17-multi-architecture.md) (R004, "M4"). Siblings: [S17b](S17b-qwen3moe.md), [S17c](S17c-qwen2moe.md), [S17d](S17d-mixtral.md).
Decision record: [ADR 0024](../decisions/0024-new-architectures-cpu-first-synthetic-oracle.md). Reference (read-only, MIT, the llama.cpp fork vendored by upstream Strata): `src/models/openai-moe.cpp`
(`llama_model_openai_moe`), `src/llama-graph.cpp` (`build_moe_ffn`, `LLM_FFN_SWIGLU_OAI_MOE`, `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT`),
`ggml/src/ggml-cpu/ops.cpp` (`swiglu_oai`, `soft_max_ext` with sinks), `src/llama-hparams.cpp` (`set_swa_pattern`), `src/llama-hparams.h`
(`is_masked_swa`).

## Purpose and what differs from the other attention-only MoEs
Plain grouped-query attention plus a routed MoE, like `qwen3moe` and Mixtral, with these differences (all read from the reference):
- **Attention sinks:** each head has a learned scalar `attn_sinks[h]`; its logit joins the softmax maximum and denominator, and its weight has
  no value row (the attention output is `sum_p softmax_p * v_p` with the sink's mass removed).
- **Sliding window on every other layer:** layer `il` is windowed when `il % 2 < 1` (default pattern 2, `dense_first = false`), with
  `attention.sliding_window` positions: a cell at position `p0` is visible from position `p` when `p - p0 < n_swa`.
- **Biases everywhere:** Q, K, V (each optional on its own), the output projection (required), the router (required) and the three expert
  stacks (required, one row per expert).
- **A post-attention RMS norm** (`post_attention_norm.weight`) before the MoE, as the FFN norm; the residual add is `attn_out + input`.
- **Router:** logits plus bias; the experts are the top `n_expert_used` of the biased logits; the weights are a softmax over those selected
  logits only (`SOFTMAX_WEIGHT`), not renormalised, scaled by `expert_weights_scale` when that is neither 0 nor 1.
- **Activation `swiglu_oai`:** `x = min(gate, 7)`, `y = clamp(up, -7, 7)`, `out = x / (1 + expf(-1.702 x)) * (y + 1)`.
- **NEOX RoPE** over the full head with the file's scaling (the real model ships YaRN: S20).
- **MXFP4 experts** (S01-R028), normally; the attention matrices are usually BF16 or Q8_0 in real files.
- Untied output (`output.weight` is required).

## Requirements
- **S17e-R001 Hyperparameters:** keys under `gpt-oss.`: `block_count`, `embedding_length`, `attention.head_count`,
  `attention.layer_norm_rms_epsilon`, `attention.sliding_window`, `expert_count`, `expert_used_count`, `expert_feed_forward_length` are
  required (a missing one is a typed error naming the key); `attention.head_count_kv` defaults to the head count, `attention.key_length` /
  `value_length` / `rope.dimension_count` default to `embedding_length / head_count` and must be equal to each other, `rope.freq_base` defaults to
  10000, `expert_weights_scale` to 0 (none). Zero sizes, a head count that is not a multiple of the kv head count, `expert_used_count` above
  `expert_count`, an odd rotated width and a non-finite or non-positive epsilon or base are `ModelError::Hparam`.
- **S17e-R002 Tensors:** `token_embd.weight`, `output_norm.weight`, `output.weight`, and per layer `attn_norm.weight`,
  `post_attention_norm.weight`, `attn_q/k/v.weight` (+ optional `.bias`), `attn_output.weight` and `.bias`, `attn_sinks.weight` (`n_head`),
  `ffn_gate_inp.weight` and `.bias`, `ffn_gate_exps.weight`, `ffn_up_exps.weight`, `ffn_down_exps.weight` and their `.bias` (`[n_ff_exp or
  n_embd, n_expert]`). A missing tensor or a wrong shape names the tensor.
- **S17e-R003 Refused, not ignored:** a per-layer array for `expert_feed_forward_length` or `attention.head_count_kv`, an array
  `attention.sliding_window_pattern`, a `rope.freq_base_swa` different from `rope.freq_base`, and the tensors `attn_qkv`, `attn_q_norm`,
  `attn_k_norm`, `ffn_gate_up_exps`, any shared-expert tensor, `rope_freqs.weight` and the `.scale` tensors are `ModelError::Unsupported` naming
  the key or tensor. (llama.cpp reads some of these; this engine does not run them, so it refuses the file.)
- **S17e-R004 Attention:** Q and K get NEOX RoPE under the file's scaling; the score is `q.k / sqrt(head_dim)`; the softmax includes the head's
  sink (`ops::softmax_with_sink`, ggml's order: maximum over scores and sink, group sums, `expf(sink - max)` added to the double sum); the
  values are one f32 dot per output dimension. On a windowed layer only the last `n_swa` cells are scored. The KV cache holds every position
  also on windowed layers (U3).
- **S17e-R005 Window pattern:** default `il % 2 < 1`; `attention.sliding_window_pattern` as an unsigned number `n` gives `il % n < n - 1`
  (`0`: every layer windowed); the position that first loses a cell is `n_swa`.
- **S17e-R006 MoE:** as in the Purpose list. Experts run in parallel, one task each, and their outputs are accumulated in the router's order
  (slot 0 first). MXFP4 expert matrices run through the Q8_0-activation kernel (S01-R028).
- **S17e-R007 Layer and head:** `x_out = moe(post_norm(attn(norm(x)) + x)) + (attn(norm(x)) + x)`; the head is the output RMS norm and the
  untied output matrix; a non-finite value anywhere is `ModelError::NonFinite`.
- **S17e-R008 Chunks:** `forward_batch` and `forward_batch_all` are bit-identical to feeding the tokens one by one (also through the batched prefill of
  Any block size, see U2).
- **S17e-R009 State:** the sequence state is the attention-only `SeqState`; checkpoint, restore, truncation and every KV format work as for
  the other attention-only models; a refused token or an empty chunk consumes nothing.
- **S17e-R010 llama.cpp oracle:** logits and top-1 agree with llama.cpp (CPU, one thread, F32 KV, flash attention off) at nine positions of a
  synthetic model, within 1e-4 absolute: F32 weights (`gptoss_synth_f32`, with a window of 4 so the window bites from position 4), MXFP4 experts
  (`gptoss_synth_mxfp4`) and YaRN scaling (`gptoss_synth_yarn`). Measured worst differences,: 8.1e-6, 1.4e-6, 1.2e-5. The
  tests fail if the generated GGUF changes without the fixture (the header carries its SHA-256).
- **S17e-R011 Registry and server:** `general.architecture = gpt-oss` resolves to `Arch::GptOss`; the CPU server engine runs it; the HIP engine
  runs it (S24-R005..R007; the MXFP4 kernel is S24-R001), the wgpu engine refuses it with the unsupported-architecture error.

## Unknowns and limits (honest state)
- **U1 Two real files (20b and 120b).** gpt-oss-120b (`ggml-org/gpt-oss-120b-GGUF`, `gpt-oss-120b-MXFP4.gguf`, 63.4 GB, read through the page cache on a 62 GB machine) generates the same answer (83 s wall including load, 40 tokens; no speed claim) and passes the same five-position llama.cpp comparison: top-1 identical, worst relative logit error 3.1e-2 = 0.82x the noise floor 3.8e-2 (a 1e-7 nudge already gives 3.7e-2, so the floor does not shrink with the nudge and the bound is loose). The paragraph below was written for the 20b file.
  **20b:** `ggml-org/gpt-oss-20b-GGUF` `gpt-oss-20b-MXFP4.gguf` (12.1 GB) loads, `strata generate --chat` answers "What is the capital of France?" with the Harmony analysis channel and then "Paris" (47 s wall including load, 40 tokens; no speed claim), and `tests/moe_real_oracle.rs` (`real_gptoss_logits_match_llama_cpp`, ignored, by hand) compares five prompt positions with llama.cpp: top-1 identical at all five, worst relative logit error 1.2e-2 of the row maximum, 0.32x the model's own float-order sensitivity (3.7e-2, measured by nudging every layer input; the bound is loose because the model is sensitive, so this is weaker evidence than the synthetic 1e-5). Not run: long contexts (the window and YaRN beyond a few tokens), speed.
- **U2 Speed (measured, `strata bench`, CPU, 8 threads pinned to one CCD, 128-token prompt, 16 generated, gpt-oss-20b MXFP4):** 11.3 tok/s decode and 13.7 tok/s prefill after the AVX2 MXFP4 kernel (S01-R028; 3.0 and 3.1 tok/s before it, bit-identical results). Decode reads about 2.6 GB per token (Q8_0 head 0.6 GB, MXFP4 experts 1.3 GB, Q8_0 attention 0.7 GB), so 11 tok/s is about 29 GB/s, near what the pinned CCD streams: decode is bandwidth-bound. Prefill gets no benefit from the prompt length. DeepSeek-Coder-V2-Lite Q4_K_M reached 15.5 tok/s on both (before the kernel work). **Batched prefill (built).** A chunk runs through the layers in blocks of up to 128 rows: the projections, the output projection, the router and every expert matrix run once per block (`matmul`: each weight row is read once for all the rows that use it), attention stays row by row in order, and each row's expert outputs are summed in slot order; every result is bit-identical to feeding the tokens one at a time (`a_chunk_longer_than_the_internal_chunk_is_bit_identical_to_token_by_token`: 300 tokens, F32 and MXFP4 experts, every logit row and the continuation). Measured on gpt-oss-20b (128-token prompt): prefill 13.7 -> 28.3 tok/s, 512-token prompt 26 tok/s; decode is unchanged (bandwidth-bound). The device paths still refuse the architecture.
- **U3 Full KV on windowed layers.** Memory a window-sized cache would save; the arithmetic is the same.
- **U4 `expert_gating_func` is not read** (llama.cpp does not read it for this architecture either).
- **U5 The MXFP4 dot follows ggml's generic kernel order**, not its AVX2 order (S01-R028); measured difference 1.4e-6 on the synthetic file.
- **U6 Device path:** HIP (S24); wgpu refuses it by architecture.
- **U7 Tokenizer partly built.** The `gpt-4o` pre-tokenizer (the one a real gpt-oss file names) exists (S02-R047, checked against llama.cpp over a synthetic vocabulary and against Python `regex` on 1528 splits). The Harmony chat template (llama.cpp's copy of OpenAI's) renders byte-identically to the Python reference on 56 conversations (S03-R012, needed `strftime_now`). Not checked: a real gpt-oss vocabulary (its special tokens `<|start|>`, `<|channel|>`, `<|message|>`, ... and how the tokenizer cuts them out of the rendered text) and that a real GGUF carries this exact template.
