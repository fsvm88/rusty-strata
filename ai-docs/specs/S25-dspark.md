# S25 - DSpark drafter for `deepseek4`

Status: **built (R001-R008 tested on synthetic files, R009 measured on the real files); the measurement says it is NOT a gain on this machine, so it stays opt-in and off by default** (see the R009 result below). Decision: [ADR 0027](../decisions/0027-dspark-drafter-for-deepseek4.md).
Research and sources: [research/dspark.md](../research/dspark.md). Honesty rule: no llama.cpp oracle exists locally, so "matches llama.cpp" is **not** claimed anywhere here;
fidelity is judged by the acceptance rate on the real file (R009).

Stages (each can stop): (1) taps, R002; (2) drafter loader, R001; (3) injection, block forward and Markov head, R003-R005; (4) `Drafter` and the engine wiring, R006-R008; (5) real-file measurement, R009.

## Requirements

- **S25-R001 Drafter file.** A GGUF with `general.architecture = dflash` whose tensors are the V4 block set (`blk.N.attn_q_a/q_b/kv/kv_a_norm/output_a/output_b/sinks/norm`,
  `hc_attn_*`, `hc_ffn_*`, router with `exp_probs_b.bias`, routed and shared experts), plus `fc.weight`, `enc.output_norm.weight`, `output_hc_{fn,base,scale}.weight`,
  `output_norm.weight`, `markov_w1.weight`, `markov_w2.weight`, `conf_proj.weight`, and `dflash.*` hparams (`block_count`, `embedding_length`, heads, `key_length`,
  `q_lora_rank`, `output_group_count`, `output_lora_rank`, `rope.dimension_count`, `sliding_window`, `compress_ratios` all 0, expert keys, `hyper_connection.*`,
  `block_size`, `target_layers`) loads as a `Dspark` bound to a `Deepseek4` target. It is refused, naming the reason, when: the architecture is not `dflash`; a compress ratio is
  non-zero or an indexer tensor is present; a hparam differs from the target's (`embedding_length`, `hyper_connection.count`, vocabulary, `head_dim`, expert shape);
  `fc.weight` is not `[len(target_layers) * n_embd, n_embd]`; a `target_layers` id is above the target's layer count; a tensor is missing or mis-shaped.
- **S25-R002 Target taps.** `Deepseek4::forward_batch_taps(state, tokens, layers, all_rows)` returns what `forward_batch`/`forward_batch_all` return plus, per fed token, the
  stacked taps for `layers` (ids in `0..=n_layer`): for `il < n_layer` the mean over the hyper-connection streams of the residual entering layer `il`, for `il == n_layer` the same mean of the last
  layer's output, each `n_embd` wide, in the order given. The logits are bit-identical to `forward_batch`/`forward_batch_all` on the same state, for every chunking.
- **S25-R003 Injection.** For a position with taps `t` (the stacked row): `g = RMSNorm(fc t, enc.output_norm)`; per drafter block `kv = RMSNorm_w(attn_kv g, attn_kv_a_norm)` rotated on its trailing
  `rope` dims at the **target position**, pushed to that block's window of `sliding_window` rows. The window keeps the newest rows; injecting position `p` after a rollback to `p`
  replaces the rows from `p` on.
- **S25-R004 Block forward.** For an anchor token at position `p0` and `n <= block_size` rows (the anchor, then `n - 1` copies of the mask token id) at positions `p0..p0+n`: per block,
  the V4 attention-sublayer arithmetic with the key/value rows of the block's own rows appended to the window rows and **every** block row attending to **all** window rows and **all**
  block rows (no causal mask inside the block), per-head sink, inverse rope on the values, grouped output projection; then the V4 FFN sublayer (sqrt-softplus routing with bias, shared
  expert, clamped SwiGLU). After the blocks: the hyper-connection head and `output_norm` give `h_i`; the logits are the **target's** output matrix applied to `h_i`. The drafter's window is not
  changed by a draft (the block's own rows are discarded).
- **S25-R005 Markov head and confidence.** `prev_0 = anchor`; per row `i`: `m_i = markov_w1[prev_i]` (rank values), `col_i = logit_i + markov_w2^T m_i`, `draft_i = argmax col_i` (lowest id on a tie),
  `prev_{i+1} = draft_i`; `conf_i = sigmoid(conf_proj . [h_i ; m_i])`. With a minimum confidence `p_min > 0` the block is cut before the first `i` with `conf_i < p_min`; `p_min = 0` cuts nothing.
- **S25-R006 Drafter.** `DsparkDrafter` implements `Drafter` (`wants_residuals` true; `observe_residuals` receives the stacked taps of the committed positions, in order): it injects them (R003), `propose(max_draft)` returns
  up to `min(max_draft, block_size)` drafts for the context's last committed token as the anchor (none while no position has been injected), `on_round` needs no rollback because only committed rows are injected.
  The tokens emitted with a `DsparkDrafter` equal the tokens emitted without drafting, for greedy and sampled requests (S06-R001/R002), on every chunking of the prompt.
- **S25-R007 Engine and options.** The CPU engine runs `deepseek4` with `--dspark PATH` (config `model.dspark`, S13) through the target's tap forward and the drafter above; the draft length is
  `--lookup-draft N` as with `--mtp` (default 3 when `--dspark` is given without it), at most `block_size`; `--spec-min-p P` is the confidence threshold of R005. Prefix-cache reuse is off for a request
  with the drafter, as for MTP (the reused prefix's taps are gone). `strata serve` and `bench` report the drafter's proposed/accepted counts.
- **S25-R008 Refusals.** `--dspark` is refused with a sentence naming the reason for: a model that is not `deepseek4` (`deepseek41` included: no drafter exists), `--device gpu|hip|auto` (a device run of `deepseek4`
  is the HIP matvec offload, S24; the drafter is the CPU engine's), a drafter that fails R001, `--mtp` together with it.
- **S25-R009 Real-file measurement (hand-run, one file at a time).** Real V4-Flash 0731 `UD-Q4_K_XL` with the real drafter: the acceptance rate and the decode tokens/s with and without the drafter, same prompt,
  alternating, with the cap and the page-cache state noted. The result is recorded in this file whether it is a gain or not, and decides whether the option stays.

## Status

- **R001-R008 built and tested** on tiny random targets and drafters (`strata-engine/tests/dspark.rs`, `deepseek4.rs` for the taps, `strata-server/tests/dspark_server.rs`). No llama.cpp oracle: structure only (see the honesty rule above).
  The CLI refusal for `--device gpu|hip|auto` (R008, `serve` and `bench`) is covered by `strata-cli/tests/main_commands.rs`.
- **The real drafter binds and drafts** (`strata-engine/tests/dspark_real.rs`, hand-run): the real `DeepSeek-V4-Flash-0731-DSpark-Q2K-Q4K.gguf` (7.83 GiB) binds to the real V4-Flash target in 0.00 s (mmap), a block of 2 drafts in 0.14 s and of 5 in 0.07 s on the CPU.
- **R009 result (hand-run): not a gain here.** Real V4-Flash 0731 `UD-Q4_K_XL` (155 GB, 62 GB of RAM, so the run is **disk and page-cache bound**), real drafter, `strata serve --device cpu`, three chat prompts at
  temperature 0 (40, 56 and 40 new tokens; the third ended at 11), one server per configuration, run alternately (plain, 3, plain, 5, plain, 2), page cache not controlled between runs.
  - **The text is byte-identical to plain decoding in every run** (the invariant that matters, S06-R001).
  - **Acceptance (kept / proposed):** 2 drafts: 21/36, 36/40, 5/12; 3 drafts: 24/48, 41/45, 6/15; 5 drafts: 25/75, 44/60, 6/25. On the code prompt it is 90% (published: 0.46-0.76), so the structure and the unverified choices of
    `research/dspark.md` are not wrong enough to matter; the free-text prompts sit at the published level or below.
  - **Decode seconds per token (`(seconds - ttft) / tokens`), prompt 1 / 2 / 3:** plain 0.73 / 0.76 / 0.94, then 0.55 / 1.22 / 1.51, then 0.52 / 0.99 / 2.12; with `--lookup-draft 2`: 0.75 / 1.18 / 2.95; with 3: 2.24 / 1.32 / 2.55; with 5: 4.32 / 1.58 / 3.38.
    The plain runs themselves differ by up to 2x (cold or warm page cache), so only large differences mean anything: **with the drafter it is 20-45% slower at 2 drafts and 2-6x slower at 5**, on every prompt, including the 90%-accepted one.
  - **Why (measured, `strata-server/tests/dspark_real_routes.rs`, hand-run):** the target is bandwidth-bound and an MoE, and a verify window reads the *union* of its tokens' routed experts. On the real file (a 48-token greedy continuation, route probe on every
    layer, 43 layers, 6 experts per token) a window of 1 token touches 6.00 distinct experts per layer, of 2 tokens 9.79 (1.63x), of 3 tokens 13.11 (**2.19x**, what 2 drafts verify), of 4 tokens 16.03 (2.67x) and of 6 tokens 21.26 (**3.54x**, 5 drafts). A pass over 3 tokens
    thus reads about 2.2x the expert bytes of a plain step and, at the 50-90% acceptance above, gains about 2 tokens: no net win when the bytes come off a disk, and a loss beyond that. The published gains are on machines where the model fits in memory and a window costs about one
    step. A machine with the 155 GB in RAM (or a smaller V4-family model) is where it could pay; none is available here. (The arithmetic of "about 2 tokens" uses the measured acceptance; the end-to-end slowdown above is the measurement, the amplification is its explanation.)
  - **Confidence-threshold sweep (same three prompts, same method, alternating with two plain runs; `--spec-min-p` is the cut of R005).** The cut raises acceptance and does not buy speed. Accepted / proposed: 2 drafts with `p_min` 0.6: 20/24, 36/40, 5/12;
    3 drafts with 0.8: 19/22, 36/41, 5/10; 2 drafts with 0.8: 18/19, 33/34, 5/8. Decode seconds per token, prompt 1 / 2 / 3: plain 1.19 / 1.34 / 1.56 and 1.14 / 1.21 / 1.50 (the page cache was colder than in the first series); 2 drafts at 0.6: 1.85 / 1.17 / 3.01;
    3 drafts at 0.8: 1.13 / 1.28 / 3.12; 2 drafts at 0.8: 2.18 / 1.55 / 2.38. **At best parity on the first two prompts and about 2x slower on the third**; the text is identical to plain decoding in every run. Short blocks do not escape the cost of a verify window (a 2-token window already reads
    1.63x the experts of one, measured above), and the cut cannot predict the free-text prompts' rejections early enough.
  - Not measured, and not worth it here: a warm, controlled-cache comparison (the 155 GB cannot be cached in 62 GB), the BF16 drafter (same experts-read argument), varying the two unverified choices of `research/dspark.md` (acceptance already matches the published range, and a better drafter cannot undo the 2-3.5x expert reads).
- The gaps above that were not pursued are recorded as not feasible on this machine in `ai-docs/README.md` ("Not feasible on this machine").
- Left as it is: opt-in (`--dspark`, `model.dspark`), off by default, with this result in the option's help text pointing here.
