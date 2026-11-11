# S25 - DSpark drafter for `deepseek4`

Status: **drafted, nothing built yet** (this line is updated as stages land; statuses below are as of their own date). Decision: [ADR 0027](../decisions/0027-dspark-drafter-for-deepseek4.md).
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

Nothing built. (Updated per stage below.)
