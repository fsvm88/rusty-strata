# S17i: DeepSeek V4.1 (`general.architecture = deepseek41`)

Status: **built for the CPU engine; oracle-tested on synthetic files against llama.cpp master; one real file run (DeepSeek-V4.1-Flash-1017 UD-IQ1_S, 233 GB, U1)**.
`strata_engine::deepseek41`. Parent: [S17](S17-multi-architecture.md). Siblings: [S17h](S17h-deepseek4.md) (V4, whose structure this keeps),
[S17g](S17g-deepseek32.md). Decision record: [ADR 0024](../decisions/0024-new-architectures-cpu-first-synthetic-oracle.md) and its night addendum.
Reference (read-only, MIT): **ggml-org/llama.cpp master, commit `0a94a3f289687883617b9a2abbc7e0ade2d6b6c4`**: `src/models/deepseek41.cpp`
(loader hyperparameters, tensors, `engram_hash`, `build_engram`, `build_attention41`, the graph), `src/models/deepseek4.cpp` (the
hyper-connection helpers), `src/llama-kv-cache-dsv4.cpp` (block plans for ratios 1 and 2), `ggml/src/ggml-cpu/ops.cpp` (`top_k`).
This commit is later than the fork the other fixtures came from; see the ADR addendum.

## What changes from V4 (S17h)
- **Lagged pre-mix.** A sublayer still computes `pre`, `post`, `comb` from the streams, but its *input* is collapsed with the previous
  sublayer's `pre`: the FFN reads `attn_mix.pre` (computed from the streams entering the layer, after the n-gram embedding), the next layer's
  attention reads the previous layer's `ffn_mix.pre`, the first layer's attention reads stream 0 unmixed, and the output reads the last FFN's
  `pre`. **No hyper-connection head** (`output_hc_*` tensors are not read).
- **No per-head query norm.** `q = wq_b . qr`, rotated; V4 normed every head first.
- **Ratios 1 and 2, no overlap, no position embedding.** A block pools `ratio` consecutive positions: per channel a softmax of the gate
  (`attn_compressor_gate . x`; at ratio 1 there is no gate tensor and the scores are 0) over the block's positions weights the values
  (`attn_compressor_kv . x`); the result is RMS normed (`attn_compressor_norm`) and rotated at the block's first position. A token reads
  `(pos + 1) / ratio` blocks. Layers with ratio 0 keep the raw window only.
- **Shared rows.** Only the layers in `attention.kv_source_layers` own a compressor. A block's row is `[key | index key]`; the index key is
  `RMS(indexer.attn_k . latent) * indexer.k_norm` of the normed latent *before* its rotation, rotated at the block's first position on its
  trailing `rope` elements. A compressed layer reads the rows of the latest kv source at or before it (which must have the same ratio).
- **Shared selection.** Only the layers in `attention.indexer.source_layers` score the rows: `iq = rope(indexer.attn_q_b . qr)`, weights
  `indexer.proj . x / sqrt(idx_dim * idx_heads)`, score `sum_h relu(iq_h . ik_j) * w_h`; the best `top_k` (libstdc++ `partial_sort` ties, S17g)
  are read, all of them while fewer exist. A compressed layer reads the selection of the latest index source at or before it.
- **Candidate groups** (when `attention.indexer.candidate_source_layer` `c` is present): layer `c` also keeps the
  `candidate_top_k_blocks` groups of `candidate_block_size` rows with the best row score, adding 1e30 to the group of the newest visible row
  so it is always kept; every index source after `c` adds minus infinity to the rows outside the kept groups before taking its top `top_k`.
- **Engram** (layers in `ple.layers`, when the file has `ple.*`): at the start of the layer, before the hyper-connection mixes, with the token
  `t` and its previous `ngram_size - 1` tokens: each is mapped through `engram.token_map` (a negative or out-of-range id is "dead"; once a
  shift is dead, or the sequence is too short, every longer shift is the padding id `token_map[engram.pad_token_id]`); with this module's
  multipliers `m`, `rolling = tok[0]*m[0]`, then for each order `o >= 1` `rolling ^= tok[o]*m[o]` (wrapping u64) and for each head `h` the row
  `rolling % prime[col] + offset[col]`, `col = (o-1)*heads + h`; the rows of `per_layer_token_embd` (one `head_dim` row per column) are
  concatenated and projected by `engram_kv` into `n_embd * (hc + 1)` values: a key per stream and one value. Per stream
  `d = sum(rms(x_h) * rms(key_h) * engram_gate_h) / sqrt(n_embd)`, `gate = sigmoid(copysign(sqrt(max(|d|, 1e-6)), d))`, `x_h += value * gate`.
- **Other.** `expert_weights_norm` divides only when more than one expert is used; no hash layers; `exp_probs_b.bias` on every layer; RMS
  epsilon from the file (1e-20 in the real file); no MTP block.
- **Not applied:** llama.cpp's Hadamard rotations (only used with a quantised K cache here), and the DSpark draft (a separate GGUF; no drafter exists for V4.1, and the one for `deepseek4` was removed, S25).

## Requirements
- **S17i-R001 Hyperparameters:** under `deepseek41.`: V4's keys except `hash_layer_count` (must be 0 or absent) plus `attention.kv_source_layers`,
  `attention.indexer.source_layers`; optional `attention.indexer.candidate_{source_layer, top_k_blocks, block_size}` and the `ple.*` /
  `engram.*` / `embedding_length_per_layer_input` group (all or none). Refused with a sentence naming the key or rule: gating other than 4,
  `hyper_connection.count` other than 4, a ratio above 2, a source layer out of range or with ratio 0, a compressed layer without a kv
  and an index source of its ratio at or before it, a candidate source that is not an index source or later index sources with another ratio,
  a candidate span `(top_k_blocks - 1) * block_size` below `top_k`, inconsistent Engram metadata, `value_length != key_length`.
- **S17i-R002 Tensors:** as S17h-R002 without the `output_hc_*` tensors, the `ape` and indexer-compressor tensors and `tid2eid`; on kv sources
  `attn_compressor_{kv, gate (ratio 2 only), norm}`, `indexer.{attn_k, k_norm}`; on index sources `indexer.{attn_q_b, proj}`; on Engram
  layers `engram_{kv, gate}`; `per_layer_token_embd` `[head_dim, rows]` with at least `max(offset + prime)` rows (any type with a dequantiser; IQ4_NL in
  the real file, 768 million rows read row by row). A missing tensor or wrong shape names the tensor.
- **S17i-R003 Refused, not ignored:** fused `ffn_gate_up_exps`, `ffn_gate_tid2eid`, biases, `rope_freqs`, `.scale` tensors, `attn_compressor_ape`, and
  a next-token-prediction block. (`exp_probs_b_vl`, the image-token routing bias, is neither read nor refused: text tokens never use it.)
- **S17i-R004 Engram:** as above (the oracle exercises the hash with dead tokens and sequence starts, both modules, the gate sign and the
  history).
- **S17i-R005 Chunks and tokens:** `forward_batch` / `forward_batch_all` are bit-identical to feeding the tokens one by one; a refused token or
  an empty chunk consumes nothing.
- **S17i-R006 State:** `LayerState::Dsv41` per layer: the raw window, on kv sources the open block's rows and the closed blocks, and on layer 0
  the previous `ngram_size - 1` tokens; a checkpoint clones it and a restore puts it back (a continuation after a restore is bit-identical);
  `kv_bytes` counts it.
- **S17i-R007 Rows kept:** the window holds at most `sliding_window` rows; a kv source holds `pos mod ratio` open rows and `pos / ratio` blocks of
  `head_dim + idx_dim` values; other layers hold none (the test counts them at a known position).
- **S17i-R008 Rope:** layers that compress rotate with the file's rope scaling at `compress_rope_freq_base` and llama.cpp's YaRN attention factor,
  the others with the plain base and no scaling (as S17h-R008); the compressed keys and the indexer use the compress rope.
- **S17i-R009 Graph:** as above.
- **S17i-R010 llama.cpp oracle:** logits and top-1 agree with llama.cpp master (CPU, one thread, F32 KV, flash attention off, one batch of 200
  tokens) at 49 positions of a synthetic model within 1e-4 absolute, plain (`deepseek41_synth_base`) and YaRN factor 4 (`_yarn`). Measured
  worst differences,: 6.8e-6 and 6.9e-6. 19 of 20 mutants die (ADR 0024 addendum, `tools/oracle/README.md` section 13); the survivor
  (layer 0 collapsing with `pre` instead of reading stream 0) cannot be told apart on a fixture whose four streams start identical.
- **S17i-R011 Registry and server:** `general.architecture = deepseek41` resolves to `Arch::Deepseek41`; the CPU server engine runs it (greedy
  tokens equal the engine's loop; a second turn through the prefix cache equals a fresh run); the HIP engine runs it through a matvec offload (S24-R008..R010; not benchmarked on the real pack), the wgpu engine refuses it by name; `--mtp` is
  refused with a sentence.
- **S17i-R012 Session files:** slot kind 9: per layer the raw window, the open block's value and score rows, the closed blocks and the token
  history, as f32 / u32, restored bit-exactly; every layer is checked against what `pos` positions leave (window `min(pos, sliding_window)` rows;
  on a kv source `pos mod ratio` open rows and `pos / ratio` blocks, none elsewhere; `min(pos, ngram_size - 1)` history tokens on layer 0 only,
  each inside the vocabulary), and a file that is not is refused naming the layer and the reason.

## Unknowns and limits (honest state)
- **U1 One real file, five tokens, with a very loose bound.** `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` `UD-IQ1_S` (5 shards, 233 GB: 40 layers,
  width 5120, 64 heads of 512, 384 experts with 6 used, q-LoRA 1280, window 128, ratios 2 for layers 2-19 and 1 for 20-39, kv sources 2, 8, 14,
  20, index sources 2, 8, 14, 20, 24, 28, 32, 36, candidate groups of 8 rows keeping 2048 from layer 20, Engram on layers 1 and 14 with 4-grams and
  8 heads per order over a 768-million-row IQ4_NL table (110 GB), RMS epsilon 1e-20; weights IQ1_S, IQ2_XXS, Q5_K, Q6_K, Q8_0, BF16, F32) loads
  and `strata generate --chat` answers "Paris" (85 s wall on a 62 GB machine, 30 tokens; no speed claim). Against llama.cpp on five positions the
  free-running logits differ by up to 0.66 of the row maximum, which is inside the model's own sensitivity (a 1e-7 nudge of every layer input
  moves them by 0.5-0.8) but **proves nothing by itself**: top-1 differs at three of five positions. What does show correctness: (a) the layer-0
  FFN and attention fed llama.cpp's own inputs agree to 1e-7 (routed experts 1.2e-7, shared expert 1.1e-7, `qr_norm`/`q`/`kv`/`attn_derope`
  1e-7, `wo_a` 4e-7); (b) the remaining 1.5e-4 of layer 0's attention comes from `wo_b` (Q6_K) receiving an input that differs by 4e-7, i.e. one
  flipped int8 rounding of the activation quantisation; (c) teacher forcing, each of the 40 layers fed llama.cpp's own input for all 5 tokens:
  worst difference per layer 3e-7 (layers 5, 20, 29) to 1e-2 (layer 16), median about 2e-3, no layer far off. The larger per-layer
  differences are consistent with routing near-ties and further rounding flips but were **not** individually attributed. **600 tokens:** a 600-token prompt of random token ids decoded by llama.cpp master (`oracle_rows` with `STRATA_ORACLE_NO_REPACK=1`, 5 min inside a 36 GB cgroup; the repack must be off or the 233 GB file fills anonymous memory) and by the engine (25 min for two passes): top-1 identical at all five listed positions (100, 130, 300, 520, 599), worst relative logit error 1.1e-1 of the row maximum = 1.26x the model's own sensitivity measured by one nudge size (9.0e-2), inside the 2x bound. This crosses the 128-token window, fills the ratio-2 layers' 300 blocks and, from position 512 on, makes the ratio-1 layers (20-39) hold more than the indexer's 512 rows, so the real indexer selection ran for the first time on a real V4.1 file. **1100 tokens with small candidate groups:** the group sizes are plain metadata, so a copy of shard 1 with `candidate_top_k_blocks` 2048 -> 8 and `candidate_block_size` 8 -> 80 (a 5.7 MB patch of two u32 values; the other shards are symlinks; both llama.cpp and the engine read the patched file, the weights are the real ones) makes the restriction bite within a short prompt. An 1100-token prompt of random ids: top-1 identical at positions 400, 800, 1050 and 1099, worst relative logit error 1.3e-1 = 0.82x the measured sensitivity (1.6e-1; 46 minutes for the engine's two passes). On this prompt the ratio-2 layers hold 550 blocks (above the indexer's 512, so their selection ran), the ratio-1 layers up to 1100 rows (indexer selection) and, past 640 rows, the candidate restriction ran on the index sources after layer 20 (layers 24 to 36). **So every rule of the graph has now run on real weights;** what is still not shown is the unpatched candidate size (2048 groups of 8), which only differs in how many rows it keeps, and the other quantisations and the DSpark draft.
- **U2 Batched prefill (built), speed only partly measured.** A chunk runs in blocks of `prefill_rows` rows (default 256, `set_prefill_rows`): the attention projections, the output projection, the router and every expert and shared-expert matrix run once per block (`matmul`), the stateful attention core (window, pooling, blocks, selection) runs row by row in order, the hyper-connection mixes are per row. Every result is bit-identical to feeding the tokens one at a time for any block size (`a_chunk_longer_than_the_internal_block_is_bit_identical_to_token_by_token`: 230 tokens, block sizes 1, 7, 64, 256, three splits, the continuation). Measured on the real 233 GB file (128-token prompt, 64-row blocks): prefill 1.42 tok/s against 0.97 tok/s decode; the file does not fit in memory (62 GB), so both are limited by reading the experts and the attention matrices from disk. The 256-row default was measured (`strata bench`, 128-token prompt, which is one 256-row block, 2 generated, 1 rep, page cache warm): prefill 1.41 tok/s, decode 1.39 tok/s (TTFT 90.8 s), so one block gives no gain over 64-row blocks on this file: the run is bound by reading the weights from disk, not by the matrix products. Longer prompts (several blocks) were not timed. The 110 GB Engram table is read row by row through the page cache.
- **U2b Unpatched candidate groups on the real file (run).** The real file keeps 2048 groups of 8 rows from layer 20, whose ratio is 1 (layers 20-39), so the restriction first applies past 16384 visible rows, about 16.4k tokens (not 65k). A 17000-token prompt of random ids (seed 41) was decoded by llama.cpp master `0a94a3f` (`oracle_rows`, repack off, 8 threads, 512-row micro-batches, 1 h 41 min) and by the engine through the batched prefill (default 256-row blocks, 2 h 20 min, logits only at the listed positions: `STRATA_NOISE_FLOOR` mode): top-1 identical at all five positions (16000, 16383, 16384, 16500, 16999), worst relative logit error 1.53e-1 of the row maximum = 1.70x the noise floor, inside the 2x bound. **The floor is borrowed, not measured on this prompt:** 9.0e-2, from the 600-token run (no nudge passes at this length); the 1100-token run measured 1.6e-1 for its prompt, so 1.70x is against the lower of the two. This is the first real-file run past 16384 rows; it is one prompt, and the error is not attributed to individual routing flips.
- **U3 Candidate groups with too few rows.** The reference picks rows outside the kept groups, in an order that depends on the batch, when fewer
  than `top_k` rows lie inside them; this engine refuses such a file (R001) instead of guessing.
- **U4 Tokenizer and template.** The real file names `tokenizer.ggml.pre = joyai-llm` (an alias of `deepseek-v3`, S02-R048) and carries its own
  chat template, which rendered a plausible prompt in the one real run; token ids were not compared with libllama over a corpus.
- **U5 Device paths** refuse the architecture by name (ADR 0024).
