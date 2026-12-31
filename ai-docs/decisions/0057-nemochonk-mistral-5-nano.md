# ADR 0057: Mistral 5 Nano (`nemochonk`): CPU first, Q4 first, Nano only

Status: accepted, built. Spec and evidence: [S26](../specs/S26-nemochonk.md). Device path: ADR 0058.

## Context
Mistral 5 (NemoChonk) is the recent Mistral MoE that is small enough to hold here (Nano 95B total / 6.7B active;
Flash is about 250 GB). Dense `llama`-family files are refused by decision (ADR 0008). Licence: Mistral 5 Ecosystem
Open-Weight License (modified MIT; separate agreement for model-as-a-service and organisations above USD 1B revenue);
the licence text ships with the weights.

## Decision
1. A CPU-engine architecture (`strata-engine/src/nemochonk.rs`), GGUF input only, multi-shard via `split.*`.
2. **Q4 first:** Unsloth `UD-Q4_K_XL` (53 GB). Its experts are Mistral's own MXFP4 bytes and everything else is Q8_0 or
   F32, so no new format was needed; it is the quality and oracle target. `UD-Q2_K_XL` (38 GB, re-quantised experts,
   91% top-1 by Unsloth's table) is a possible day-to-day file; it was never run here. Q3 and IQ2 files are not planned.
3. Not built: the MTP draft head, vision (ADR 0023), Flash, 1M context.
4. Reproduced from llama.cpp's MIT source and upstream Strata's docs; no code copied.
5. Oracle: llama.cpp, on a synthetic file from our generator and on the real file (S26).

## The graph
Per block, with 3 residual streams of width 3072 (initialised from the token embedding):
- `read(w, norm)` = `RMSNorm(sum_s w[s] * streams[s]) * norm`; a mixer runs on it, then
  `streams = mix(3x3) @ streams + write_w (outer) update`.
- An optional FFN block reads again. A MoE block also takes a **shortcut read** from the streams *before* the mixer's
  update and feeds it to the router and latent projection; the post-mixer read feeds the shared expert only. So the routed
  chain of a block does not depend on its mixer.
- Final read, output norm, Q8_0 head, F32 logits.
- **40 blocks:** 32 GDP mixers, 8 sparse-attention (3, 7, 12, 17, 22, 27, 32, 36); 28 MoE FFNs, 4 dense FFNs (0, 1, 38, 39).
- **GDP:** 24 heads; q 128, v 64 wide; `wk`/`wv` carry 3 Householder steps per token; causal conv (kernel 4) with SiLU
  over q|k|v; q and k L2-normalised (eps 1e-6); decay applied on the first step, output read on the last; output gate
  `silu(wg x)`, per-head RMS norm.
- **Sparse attention:** 16 query heads, 1 KV head, width 256, no rope; a lightning indexer (4 heads x 128) selects the
  top 2,048 cached positions (dense below that), ties to the lower cell.
- **Latent MoE:** 512 experts, top 10, sigmoid gating, weights normalised and scaled by 3.16; the selection bias chooses
  but does not enter the weights (bias in `score` or `logit` space). Experts see a 768-wide latent:
  `up` 768->4096, squared ReLU with a `16*tanh(x/16)` clamp, `down`. The same clamp applies in the shared and dense FFNs.
- Tokenizer: GPT-2 BPE, pre-tokenizer `tekken-num3`; Jinja template with `reasoning_effort` (low/high/max).

## Alternatives
Mixtral only (old); running llama.cpp or upstream Strata instead (they stay as oracles; the point is the port); porting
upstream's CUDA engine wholesale; starting at Q2 (adds format risk to a graph-correctness job); Flash first.

## Consequences and invalidation
On the real file, top-1 agrees with llama.cpp at 61 of 62 positions, with a logit distance about 1.3x the model's own
float-order noise. The model is sensitive: a 1e-6 relative nudge of the embedding moves logits by up to 1.4, so a device
path must be bit-exact to be checkable (ADR 0058). Invalid if llama.cpp reworks the graph or Mistral's final release
changes layout or template. The file is 45 GiB of experts on a 62 GiB machine, so it does not stay warm beside
another large model.
