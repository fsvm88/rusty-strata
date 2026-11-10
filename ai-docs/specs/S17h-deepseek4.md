# S17h: DeepSeek V4 (`general.architecture = deepseek4`)

Status: **built for the CPU engine; oracle-tested on synthetic files; one real file run (DeepSeek-V4-Flash-0731 UD-Q4_K_XL, U1)**.
`strata_engine::deepseek4`. Parent: [S17](S17-multi-architecture.md). Siblings: [S17f](S17f-deepseek2.md), [S17g](S17g-deepseek32.md). Decision
record: [ADR 0024](../decisions/0024-new-architectures-cpu-first-synthetic-oracle.md). Reference (read-only, MIT, the llama.cpp fork vendored
by upstream Strata): `src/models/deepseek4.cpp`, `src/llama-kv-cache-dsv4.cpp` (`dsv4_build_comp_plan`), `src/llama-graph.cpp`
(`build_moe_ffn`, the compressed-block masks), `ggml/src/ggml-cpu/ops.cpp` (`swiglu_clamp`, `top_k`).

## What the graph is
- **Hyper-connections.** The residual stream is `hc = 4` parallel streams of `n_embd` (the token embedding repeated four times). Around the
  attention and again around the FFN: `flat = rms(x)` over all `hc * n_embd` values (no weight), `mixes = hc_fn . flat` (`(2 + hc) * hc = 24`
  values); `pre[i] = sigmoid(mixes[i] * scale[0] + base[i]) + eps`, `post[i] = 2 * sigmoid(mixes[hc + i] * scale[1] + base[hc + i])`, `comb`
  = `mixes[2hc ..] * scale[2] + base[2hc ..]` as an `hc x hc` matrix (`comb[dst + hc * src]`) turned doubly stochastic by Sinkhorn: a softmax
  over `dst` for every `src`, `+ eps`, divide by the sum over `src` (`+ eps`), then `iterations - 1` times (divide by the sum over `dst`,
  `+ eps`; divide by the sum over `src`, `+ eps`). The sublayer's input is `sum_h pre[h] * x[h]`; its output `y` becomes
  `out[dst] = post[dst] * y + sum_src comb[dst][src] * x[src]`. After the last layer one more mix (`output_hc_fn`, base, a single scale; no
  `post` or `comb`) gives the vector the output norm and matrix see.
- **Attention (every layer).** `qr = rms_w(wq_a . x, q_a_norm)`; `q = wq_b . qr`, RMS normed per head (no weight), the trailing `rope`
  elements of each head rotated (NORM pairing) at the token position; `kv = rms_w(wkv . x, kv_norm)` rotated the same way. One key/value head
  (`K = V = kv`) serves every query head. Scores are `q . row / sqrt(head_dim)` over the raw window (the last `sliding_window` tokens, the token
  itself included) and the compressed blocks the token may read, softmax with the head's attention sink (`attn_sinks`, a logit in the
  denominator that adds no value). The output `sum_i p_i row_i` has its trailing `rope` elements rotated back (the inverse rotation at the
  token position, so the compressed and raw keys' rotations act as relative positions), then the grouped output projection: heads split into
  `output_group_count` groups of contiguous heads, `wo_a[g]` maps a group's `heads/groups * head_dim` values to `output_lora_rank`, `wo_b` maps the
  concatenation to `n_embd`.
- **Compression** (layers whose `compress_ratios` entry `r` is 4 or 128; 0: raw window only). Per position: `kv_state = wkv_c . x`,
  `score = wgate_c . x + ape[pos mod r]`. When `(pos + 1) mod r == 0` a block closes: its key is, per channel, the sum over the block's `r`
  positions of `softmax(score) * kv_state`, RMS normed (`attn_compressor_norm`), rotated at the block's **first** position. `r = 4` overlaps:
  `kv_state` and `score` are `2 * head_dim` wide, and a block pools the previous window's rows (first `head_dim` channels) together with its own
  window's rows (last `head_dim` channels) in one softmax over `2r` rows; the first block has no previous window (those rows are zero values with
  score minus infinity). A token reads the blocks completed up to and including itself: the first `(pos + 1) / r`.
- **4-ratio layers read only the best blocks.** A second compressor of the same shape over `indexer_head_size` channels pools the indexer keys
  (`indexer_compressor_*`, norm, rotated at the block start). The indexer query is `indexer.attn_q_b . qr` (`indexer_heads` heads, trailing
  `rope` elements rotated at the token position), the head weights `indexer.proj . x / sqrt(indexer_dim * indexer_heads)`; block `b` scores
  `sum_h relu(iq_h . ik_b) * w_h`; the best `top_k` blocks (ggml's `std::partial_sort` tie order, as S17g) are read, all of them while fewer
  exist. 128-ratio layers read every completed block.
- **Rope.** Layers that compress rotate with the file's rope scaling at `compress_rope_freq_base` and llama.cpp's attention factor
  `1 / (1 + 0.1 ln(1/freq_scale))` when YaRN is on (it cancels YaRN's own magnitude term); layers without compression use the plain base,
  no scaling. The compressed keys and the indexer use the compress rope.
- **MoE.** `probs = sqrt(softplus(router . x))`; the first `hash_layer_count` layers take their experts from `ffn_gate_tid2eid[token]`
  (`n_expert_used` experts per token id, an I32 table), the others the top `n_expert_used` of `probs + exp_probs_b`; the weights are the
  unbiased `probs` of the chosen experts, divided by their sum (floor 6.1035e-5) when `expert_weights_norm`, times `expert_weights_scale` when
  that is neither 0 nor 1. Experts and the shared expert use `swiglu_clamp`: `min(gate, limit) * sigmoid * clamp(up, -limit, limit)` when the
  layer's limit exceeds 1e-6, plain SwiGLU otherwise (`swiglu_clamp_exp[il]`, `swiglu_clamp_shexp[il]` or, when absent, the routed values).
- **Not applied:** llama.cpp's Hadamard rotations of queries, keys, outputs, compressed keys and indexer vectors. Each is orthonormal and applied
  to both sides of every product, so values are unchanged (rounding differs).

## Requirements
- **S17h-R001 Hyperparameters:** under `deepseek4.`: `block_count`, `embedding_length`, `attention.{head_count, key_length, layer_norm_rms_epsilon,
  q_lora_rank, output_group_count, output_lora_rank, sliding_window, compress_ratios, compress_rope_freq_base}`,
  `attention.indexer.{head_count, key_length, top_k}`, `expert_{count, used_count, feed_forward_length, shared_count, weights_scale, weights_norm,
  gating_func}`, `swiglu_clamp_exp` (one value or one per layer), `hash_layer_count`, `hyper_connection.{count, sinkhorn_iterations, epsilon}`,
  `rope.{freq_base, dimension_count}` are required (a missing one is a typed error naming it); `attention.value_length` must equal `key_length`
  when present. Refused: gating other than 4 (sqrt-softplus), `hyper_connection.count` other than 4, a ratio other than 0, 4, 128, zero sizes, an
  odd `rope` or one not below the head width, an indexer narrower than `rope`, heads not divisible by the groups, `expert_used_count` above
  `expert_count`, `hash_layer_count` above the layers, a ratio list shorter than `block_count`.
- **S17h-R002 Tensors:** `token_embd`, `output_norm`, `output`, `output_hc_{fn, base, scale}`, and per layer `attn_{norm, sinks, q_a, q_a_norm, q_b, kv,
  kv_a_norm, output_a, output_b}`, `hc_{attn, ffn}_{fn, base, scale}`, `ffn_gate_inp`, `ffn_norm`, `ffn_{gate, up, down}_exps`, `ffn_{gate, up,
  down}_shexp`, `exp_probs_b.bias` (layers from `hash_layer_count` on) or `ffn_gate_tid2eid` (the hash layers); on compressing layers
  `attn_compressor_{kv, gate, ape, norm}`, on 4-ratio layers also `indexer.{proj, attn_q_b}` and `indexer_compressor_{kv, gate, ape, norm}`.
  `attn_output_a` may be 2-D `[group_dim, lora * groups]` (as files are written) or 3-D. A missing tensor or wrong shape names the tensor.
- **S17h-R003 Refused, not ignored:** fused `ffn_gate_up_exps`, the image-token routing bias `exp_probs_b_vl`, biases, `rope_freqs`, `.scale`
  tensors, and a next-token-prediction block.
- **S17h-R004 Hash table:** `ffn_gate_tid2eid` is an I32 tensor `[n_expert_used, n_vocab]` (new tensor type, S01-R029); an entry outside
  `0..n_expert` is a typed error naming the tensor and the id.
- **S17h-R005 Chunks and tokens:** `forward_batch` and `forward_batch_all` are bit-identical to feeding the tokens one by one (for any `prefill_rows`
  block size, the batched path: projections, output projection, router and expert matrices as `matmul`, the stateful attention core row by row;
  `any_prefill_block_size_gives_the_same_bits`, 140 tokens, blocks 1, 7, 64, 256; speed on a real file unmeasured); a refused token or an empty chunk consumes nothing.
- **S17h-R006 State (and the byte count):** `LayerState::Dsv4` per layer (the raw window, the pooling rows of the last `2r` positions, the closed blocks, and the same
  for the indexer); a checkpoint clones it whole and a restore puts it back (like the recurrent state of the hybrid models); the KV format
  argument is ignored (always f32); `kv_bytes` (the server's `kv_host_bytes`) counts the whole layer state (window, pooling rows, blocks). A
  second request that continues the first is served from the cached prefix by this checkpoint (test: a 100-token prompt, then 40 more tokens
  crossing the first 128-ratio block, equals a fresh run).
- **S17h-R007 Window and blocks:** the raw window holds at most `sliding_window` rows; a compressor keeps the last `2r` pooling rows and one
  block per `r` positions (the test counts the bytes at known positions).
- **S17h-R008 Rope:** as above (the YaRN case of the oracle exercises the compress layers' attention factor).
- **S17h-R009 Graph:** as above (the oracle exercises every rule: windows, both ratios, the indexer, hash and biased routing, clamps, sinks,
  Sinkhorn, the grouped output).
- **S17h-R010 llama.cpp oracle:** logits and top-1 agree with llama.cpp (CPU, one thread, F32 KV, flash attention off, one batch of 300 tokens)
  at 55 positions (the start, the window edge, the first 4-ratio blocks, the first and second 128-ratio blocks, the tail) of a synthetic model within
  1e-4 absolute, for two cases: plain (`deepseek4_synth_base`) and YaRN factor 4 (`_yarn`). Measured worst differences,: 9.8e-6 and
  9.3e-6. 22 mutants die (each run and reverted): no window, bias instead of hash routing, no 128-ratio blocks, no indexer selection, `top_k + 1`,
  lowest-index ties in the indexer, no previous window in the overlap, rope at the token instead of the block start, no output de-rotation, one
  fewer Sinkhorn iteration, clamps ignored, no sinks, no `ape`, transposed `comb`, no per-head query norm, indexer query rotated at position 0,
  the wrong channel half for the current window, one block too few visible, a changed `pre` epsilon, the wrong output group, the selection bias
  dropped.
- **S17h-R011 Registry and server:** `general.architecture = deepseek4` resolves to `Arch::Deepseek4`; the CPU server engine runs it (greedy
  tokens equal the engine's loop over a 150-token prompt); the HIP engine runs it through a matvec offload (S24-R008..R010; slower than the CPU engine), the wgpu engine refuses it by name; `--mtp` is refused with a sentence.
- **S17h-R012 Session files:** a `deepseek4` session saves as slot kind 8 (per layer the raw window, and each compressor's first pooling position,
  pooling rows, scores and blocks, as f32) and restores bit-exactly; every layer is checked against what `pos` positions leave (the window has
  `min(pos, sliding_window)` rows, a compressor `min(pos, 2r)` pooling rows ending at `pos - 1` and `pos / r` blocks, state only on layers that have
  the compressor), and a file that is not is refused naming the layer and the reason. The server test saves 100 positions on one engine, restores on
  another and continues across the first 128-ratio block boundary, equal to a third engine's fresh run.

## Unknowns and limits (honest state)
- **U1 One real file, five tokens.** `unsloth/DeepSeek-V4-Flash-0731-GGUF` `UD-Q4_K_XL` (5 shards, 155 GB: 43 layers, width 4096, 64 heads of 512, 256 experts with 6 used, q-LoRA 1024, window 128, compress ratios 4/128, indexer top-k 512, 4 hyper-connection streams, 3 hash layers; experts MXFP4, the rest Q8_0/F32/BF16, hash tables I32; tokenizer `joyai-llm`) loads on the first try with no loader change, and `strata generate --chat` answers "Paris" to the capital-of-France prompt (23 s wall on a 62 GB machine reading the file through the page cache; no speed claim). `tests/moe_real_oracle.rs` (`real_deepseek4_logits_match_llama_cpp`, ignored, by hand, `Deepseek4::forward_nudged` for the noise floor) compares five prompt positions with llama.cpp: top-1 identical at all five, worst relative logit error 4.58e-2 of the row maximum = **1.00x** the model's own float-order sensitivity (4.57e-2; a 1e-7 nudge already gives 3.2e-2): weak evidence by construction, and the closest to the 2x bound of the three real families. **Not checked on the real file:** anything past five tokens, so the 128-token window, the compression blocks (ratio 4 closes its first block at the fourth token, so only one block was read) and the indexer selection (needs more than 512 blocks) never bit; a 400-token llama.cpp run (`oracle_rows`) was started and the system killed it for low memory (the 155 GB file with a 400-token batch on 62 GB), so it was not repeated. The longer-context behaviour is therefore verified on the synthetic 300-token files only. Not run: V4-Flash at other quantisations, V4-Pro, V4.1 is a different architecture (`deepseek41`, [S17i](S17i-deepseek41.md)). **Against llama.cpp master** the synthetic YaRN case differs by up to 1.8e-4 (base: 9.5e-6): rounding differences of ggml's CPU expert matmul between the two builds (about 1e-7 at layer 0's routed output, bit-identical inputs), amplified by the YaRN model's attention; not a changed rule (ADR 0024, follow-up).
  **140 tokens (later):** the first long attempts (400 tokens) were killed by the system's memory guard and a second one thrashed, because llama.cpp's CPU weight repacking copies the expert tensors into anonymous memory; with repacking off (`STRATA_ORACLE_NO_REPACK=1` in `oracle_rows.c`, `use_extra_bufts = false`) a 140-token decode of the 155 GB file takes 2.5 minutes inside a 36 GB cgroup. Engine against llama.cpp at positions 5, 100, 130, 139: top-1 identical at 100, 130 and 139 (past the 128-token window, so the raw window is full and the ratio-4 layers have 25 to 35 blocks), position 5 differs inside the noise bound (a near tie in llama.cpp's logits); worst relative logit error 4.5e-2 = 1.00x the model's own sensitivity (4.6e-2). Still unchecked on the real file: the first ratio-128 block needs 128 positions and was crossed (127 < 130), but the indexer's selection (512 blocks, about 2048 tokens) and the second ratio-128 block (255) were not reached.
- **U2 Speed and memory.** One token at a time, no batching, no head or layer parallelism beyond the routed experts; a layer's state holds
  every closed block and pooling rows as f32 (V4's own cache is far leaner); a checkpoint clones the whole state. All unmeasured.
- **U3 Session files** exist (R012) but are the whole state in f32, so a long context writes a large file; and the device path is only the matvec offload (S24; slower than the CPU engine on the real file).
- **U4 KV formats:** `--kv-type` is ignored (f32).
- **U5 Not implemented:** the next-token-prediction block (refused), image-token routing (`exp_probs_b_vl`, refused), `hyper_connection.count` other
  than 4, compression ratios other than 0, 4, 128, Kimi-style or other attention temperature, the `DFLASH` and `HY_V4` variants that reuse parts
  of this graph.
- **U6 Ties:** the indexer's tie order is libstdc++'s `std::partial_sort` (as S17g-U3); llama.cpp built differently, or with its fused
  lightning-indexer kernel, may break ties differently. The hash layers' table has no ties; biased routing uses lowest-index-first among equal
  scores (as S17f).
- **U7 Tokenizer and template:** V4 uses the `deepseek-v3` pre-tokenizer (S02-R048, split-checked only) and its chat template renders like
  the Python reference (S03-R012); the real file's template and `joyai-llm` vocabulary were used by the one real run above (answer "Paris"); token ids were not compared with libllama over a corpus. `joyai-llm` is accepted as an alias of `deepseek-v3` (same regex list, S02-R048).
