# S26 - `nemochonk` (Mistral 5 Nano) on the CPU engine

Status: **built and checked on the real `UD-Q4_K_XL` file against llama.cpp: logits on short prompts, the top choice up to 7,193 tokens.**
Prompts go in chunks of 32 tokens (S27-R016), and HIP or Vulkan can take the matrices and part of the experts ([S27](S27-nemochonk-hip.md)).
Design and feasibility: [ADR 0057](../decisions/0057-nemochonk-mistral-5-nano.md). Oracle: llama.cpp master at
`5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098` (the `nemochonk` arch, `src/models/nemochonk.cpp`), CPU, one thread, F32 K/V, no flash attention.
Nothing was ported from llama.cpp, upstream Strata or Mistral's vLLM fork: the graph was read, then written against a synthetic
oracle (the repo's clean-room habit for new arches).

## Requirements

- **S26-R001 Registry.** `Arch::Nemochonk` (`general.architecture = nemochonk`) loads through `NemoChonk::load` on the CPU engine
  (`strata-server/src/cpu.rs`). `--device hip|vulkan|auto` run that engine with a matvec offload (S27-R009, R011); `--device gpu` has no
  path for it and refuses it by name (no test asks for this).
- **S26-R002 Hparams.** From `nemochonk.*`: `block_count` (minus `nextn_predict_layers`, 0 or 1), `embedding_length`,
  `attention.{head_count,key_length,value_length,layer_norm_rms_epsilon,layer_norm_epsilon}`, per-block arrays
  `attention.head_count_kv` (at most 1), `feed_forward_length` and `expert_feed_forward_length`, `attention.indexer.{head_count,
  key_length,top_k}`, `ssm.{group_count,time_step_rank,inner_size,state_size,conv_kernel}` (rank must equal the group count),
  `hyper_connection.count`, `moe_latent_size`, `expert_{count,used_count,weights_norm,weights_scale}`, `router_bias_space`
  (`score` or `logit`; `score` for Nano), `expert_gating_func` = 2 (sigmoid only), exactly one shared expert, optional
  `ssm.decay_min`. `NemoChonkHparams::validate` and `load` refuse inconsistent geometry naming the key. As in llama.cpp, the two FFN
  widths decide whether a block has an FFN: one that lacks its tensors is refused by the tensor's name, and so is an `ffn_norm` the widths do
  not call for (`tests/nemochonk_load.rs`).
- **S26-R003 Tensor shapes.** The real file pads its matrices to `[cols, rows, 1, 1]`; `matrix` and `experts` compare dims with
  trailing 1s dropped (`model::dims_match`, unit-tested; every other arch inherits the relaxation, which cannot change layout).
- **S26-R004 Residual streams.** `n_stream` (3) streams. Block read `RMSNorm(sum_s w[s] * stream[s]) * norm`; write
  `stream[o] = sum_i mix[o*3+i] * stream[i] + write[o] * update`. The MoE shortcut read (`hc_moe_read`, `ffn_pre_exp_norm`) is taken
  from the streams **before** the mixer's update and feeds the router and `latent_down`; the FFN read feeds the shared expert only.
  Final read `hc_head_read` + `output_norm`, then the untied Q8_0 head.
- **S26-R005 GDP block.** Fused q|k|v projection, causal depthwise conv (kernel 4) + SiLU, L2 norm of q and k (eps 1e-6),
  `beta = sigmoid(ssm_beta x)` laid out `[step][head]`, `g = softplus(alpha x + dt_b) * ssm_a`; decay on step 0 only, three
  Householder delta-rule steps, q read on the last step scaled `1/sqrt(dk)`; then `* silu(wg x)`, per-head RMS norm (eps 1e-5),
  `* ssm_norm`, `wo`. State `[head][dv][dk]` plus the conv tail, in `LayerState::Linear`.
- **S26-R006 Sparse MQA block.** 16 query heads, 1 KV head, head dim 256, no rope, scale `1/sqrt(256)`. Lightning indexer: 4 heads of
  128, LayerNorm with bias (eps 1e-6), score `sum_h relu(q_h . k) * w_h`, `w = proj x / sqrt(128 * 4)`; when the context exceeds
  `top_k` (2048) the `top_k` best are kept, sorted ascending, then a softmax over them. A NaN score loses to every number. Of a KV cache that is not
  `f32` only the rows some token of the run reads are converted. The indexer's keys live in
  `KvCache.index.raw` with `ratio = RAW_ONLY_RATIO` so the shared slot-file consistency rule holds.
- **S26-R007 Latent MoE.** 512 experts, top 10, sigmoid gate, selection bias in score space (never added to the weights), weights
  normalised over the selected ten (sum floor 6.1035156e-5) and scaled 3.16; `ffn_routed_norm` RMS on the 768-wide latent, expert
  `up`/`gate`/`down`, `latent_up`; one shared expert; dense blocks (0, 1, 38, 39) use width 12,288. Every FFN is squared-ReLU with the
  clamp `relu(16 tanh(x / 16))^2`.
- **S26-R008 Tokenizer.** `tokenizer.ggml.pre = tekken-num3` (`strata-tok`, registry entry, case-category tables from
  `tools/gen_unicode_case_tables.py`, Unicode 16.0.0): Tekken words, digits in right-aligned groups of three, `ignore_merges`,
  `clean_spaces` off, BOS added. The registry notes that llama.cpp's own `Lm` set is a copy of `Lo`; this build uses the real `Lm`.
- **S26-R009 Slots.** `KIND_NEMOCHONK = 15` in the slot file (`encode_nemochonk` / `into_nemochonk`). A saved and restored
  session continues with the bits of one never saved (`strata-engine/tests/nemochonk_slots.rs`: five KV formats, eight cuts around the
  32-token chunk, recurrent state and raw indexer keys), and through the server's slots (`strata-server/tests/offload_reporting.rs`).
  Those are synthetic models; the real file is in the table below.
- **S26-R010 Rewinding a verify window.** After a window of draft tokens of which only the first `kept` hold, the state goes back without running
  those again: the recurrent states come from the checkpoint and take the delta rule's steps of the kept tokens, whose inputs the window
  computed; the convolution's history comes from the window's projections; the caches and the indexer keys lose the cells behind. The bits are those
  of restoring and feeding the kept tokens. A window of one token, of more than one chunk (32) or under a route trace has no record and is fed again.

## Evidence

| What | Result | Where |
|---|---|---|
| Synthetic 6-block file against llama.cpp (F32, 12 positions, indexer fires from position 5) | worst logit difference 6.3e-6 (tolerance 1e-4); three mutants (clamp 16 to 17, decay on step 1, indexer threshold +100) all fail it | `tests/nemochonk_oracle.rs`, `testdata/oracle/nemochonk_synth_f32.txt` |
| Tokenizer on the real vocabulary, 461 texts (digit runs 1-7, mixed case, combining marks, CJK, Arabic, Devanagari, emoji, specials as text) | all 461 equal to llama.cpp's `llama_tokenize`; a one-line mutant of the digit grouping fails 23 | `tests/nemochonk_real.rs` (gated `STRATA_TEST_NEMOCHONK_GGUF`), `testdata/tokenizer/nemochonk_corpus.json` |
| Real `UD-Q4_K_XL`, 6 tokens | top-1 6/6, worst logit difference 0.850, noise floor 0.633 | `tests/nemochonk_real_oracle.rs` (ignored, by hand) |
| Real `UD-Q4_K_XL`, 62 tokens | top-1 61/62 (the miss: llama.cpp's margin was 0.40), worst logit difference 1.855, noise floor 1.413 | same |
| Machine, CLI `strata generate`, 8 threads | "The capital of France is" -> " Paris. It is the largest city in France and one of the most visited cities in the world." Chat mode renders the template and the model opens a `[THINK]` block | by hand |
| Machine, `strata bench`, 128-token prompt + 32 generated, first version (2026-12-24) | **decode 7.01 tok/s, prefill 7.01 tok/s** (token by token), TTFT 18.3 s, load 0.43 s | by hand, page cache warm |
| Machine, CPU engine with chunked prompts (2026-12-24), prompts of 2,624 / 7,024 tokens | prefill 20.3 / 20.1 tok/s, decode after them 7.4 / 7.2 (one run each) | by hand, [research note](../research/nemochonk-freshbench-2026-12-24.md) |
| Real file, a slot through the server on Vulkan and on HIP (2026-12-25): prompt of 2,624 tokens, `F32` K/V, experts at 6,000 MiB, greedy | restored in a new process (86.5 MB), the prompt, a follow-up and, after another follow-up, a rewind to the slot give the replies and the saved state and logits (sha256 of the slot files) of an uninterrupted or a cold run; the same files on both devices. One prompt; not run on the CPU engine | `scripts/real-files.sh nemochonk` |
| `strata serve`, OpenAI chat, 21-token prompt, 60 tokens, temperature 0 | answered, template applied | by hand |

The noise floor is the model's own sensitivity: every embedding element scaled by `1 + 1e-6 u` (`u` in [-1, 1), fixed xorshift) moves
the logits by that much against the clean run, and flips the top-1 at 2 of 62 positions. This file is far more float-order sensitive
than the plain MoE families (probably near-tied top-10 routing and the delta-rule recurrence); the criterion is therefore the
distance to llama.cpp within twice that floor plus top-1 agreement of at least 95%, not equality. Observed ratio 1.3x on both
prompts, one seed, one eps. The weights are Q4_K_XL's MXFP4/Q8_0/F32 only; activations quantise to Q8 as in llama.cpp.

## Not done, not measured (honesty list)

- ~~The indexer's top-2048 selection has not run on the real file~~ **Checked 2026-12-24:** a 5,148-token sequence (148 prompt, 5,000 reply,
  generated with the Vulkan matvec offload of ADR 0058 I1) fed to llama.cpp gives the same top-1 next token at 98.0-99.8% of positions in
  every 500-token band, before and after 2,048; no miss has a logit gap above 2. One sequence, hand-run, top-1 only (no logit distances).
  **2026-12-24, 7,024 tokens:** given that prompt and our 169-token reply, llama.cpp has our token as its top choice at 168 of the 169
  positions; the miss is a near tie (0.009). Again one sequence, hand-run, top-1 only.
- **A long prompt takes minutes on the CPU alone:** 20 tok/s, 350 s for 7,024 tokens. The CPU decode ceiling estimated in ADR 0057 was
  about 9 tok/s; 7.0-7.4 is measured with 8 threads and a warm cache, not tuned (`strata tune` not run).
- Memory: a 24-token `generate` peaked at 13.2 GB resident (mapped pages touched, not a steady state); the working set over a long
  chat, and coexistence with `strata.service` (Qwen4-35B-A3B on the same RAM), are unmeasured.
- **The file's sampling values are not used** (temperature 1.0, `top_p` 1.0, `min_p` 0.005; S13-R009): a request without a temperature is
  greedy unless `sampling.temperature` is set. The two benchmark replies that loop when greedy end, and are right, with the file's values
  (three seeds each, 2026-12-26); of the 30 problems that greedy solves 29 are solved, one seed each (ADR 0058, "Sampling and the two looping
  replies"). To use them: `[sampling] temperature = 1.0, top_p = 1.0, min_p = 0.005`.
- Not built: MTP head, vision, Flash, the recurrent state and the attention on a device (S27).
- Not run: more than 7,193 tokens against llama.cpp, `--kv` formats other than F32 on the real file (only their slot round trip is
  tested, on synthetic models), Q2_K_XL (its IQ2/IQ3 kernels exist in the repo; not run on this file).
- ADR open question 1 (vLLM clamp in dense and shared FFNs), 2 (`dsa.sharing`), 4 (top-k tie order on the real file) remain open;
  llama.cpp, the oracle used, clamps everywhere and uses the indexer on all eight attention blocks.
