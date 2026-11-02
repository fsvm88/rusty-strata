# S17b: `qwen3moe` (M3, first plain-attention MoE)

Status: **implemented and tested; reviewed**. `strata_engine::qwen3moe`. **10/10** requirement ids have tests: the synthetic llama.cpp oracle (R010) and, a **real-file comparison on Qwen3-30B-A3B Q4_K_M** (`tests/qwen3moe_real_oracle.rs`: top-1 equal on all five prompt tokens, worst logit 4.221e-2 relative = 0.72x the file's own 1e-5 float-order floor of 5.865e-2), plus the real slot round trip. Honest limits: five tokens on one prompt, one file; the tensor names/shapes were not compared against the fork loader's header reader (U2). **Real-file numbers:** measured arithmetic-order change (S17c-U12) and not re-run since; the synthetic Q8_0 oracle is bit-identical after it.
Implementation: `strata_engine::qwen3moe`. Parent: [S17](S17-multi-architecture.md) (R004, M3). Test status: R001-R009
have tests (see Test plan). R010 is a committed oracle test against llama.cpp: met at 1e-4 absolute, top-1 at every
position, in the configuration with F32 KV cache and flash attention disabled; not met with llama.cpp's defaults (see U5).
**Amended ([S20](S20-rope-scaling.md)):** R003's rope-scaling refusal is lifted; the keys are read and
resolved as defaults under S20.

## Purpose
Second family after `qwen35moe` and `qwen4exp` for the "any MoE" goal (ADR 0003 item 4). `qwen3moe` is the
simplest useful MoE graph: every layer is plain grouped-query attention with per-head RMS QK-norm and RoPE, followed
by a softmax-routed MoE FFN with **no shared expert**, **no delta-net**, **no output gate**. It exercises the shared
MoE and attention code without any of the qwen4exp-only pieces, so it is the cheapest check that the shared blocks
are not secretly tied to one family.

## Sources studied
Reference (read-only, MIT, llama.cpp fork vendored by upstream):
- `third_party/llama.cpp/src/models/qwen3moe.cpp`: `load_arch_hparams` (lines 3-12), `load_arch_tensors` (14-56),
  graph constructor (62-end). Per-layer order and every call used below are from here.
- `third_party/llama.cpp/src/llama-model.cpp`: generic hparams loader (lines 1327-1400: rope base default 10000 at
  1346, rope scaling keys 1349-1364, `attention.key_length`/`value_length`/`rope.dimension_count` defaults at 1371-1383);
  `llama_model_rope_type` (case list from 2995, `return LLAMA_ROPE_TYPE_NEOX` at 3051); `create_tensor_qkv`
  (3270-3300, optional `attn_*.bias` and fused `attn_qkv.weight`).
- `third_party/llama.cpp/src/llama-graph.cpp`: `build_moe_ffn` (1993-2160): router logits 2024-2032, softmax 2041,
  top-k 2109, weight normalisation 2134-2146 (sum clamped to 6.1035e-5), scale 2149 (applied only if not 0 and not 1).
- `third_party/llama.cpp/src/llama-arch.cpp`: arch name `qwen3moe` (line 37); key templates `%s.expert_feed_forward_length`
  (203), `%s.expert_count` (210), `%s.expert_used_count` (211), `%s.expert_weights_scale` (215), `%s.attention.key_length`
  (259), `%s.attention.value_length` (260), `%s.attention.layer_norm_rms_epsilon` (262), `%s.rope.dimension_count` (320),
  `%s.rope.freq_base` (323). Tensor names are the standard `blk.N.*` set.
- `llama-hparams.cpp:74`: per-layer accessor `n_ff_exp(il)` over `n_ff_exp_arr`.
- Our own: `strata_engine::{model, model4, moe, attention, blocks, rope, ops}` (shared pieces, S17-R002).

## Hyperparameters (GGUF keys, prefix `qwen3moe.`)

| Key | Use | Required | Default / rule |
| --- | --- | --- | --- |
| `block_count` | layers | yes | |
| `context_length` | not used by the arithmetic | yes for llama.cpp's loader (`key not found` otherwise, found by the oracle run); this engine does not read it | |
| `embedding_length` | `n_embd` | yes | |
| `attention.head_count` | `n_head` | yes | |
| `attention.head_count_kv` | `n_head_kv` | no | `n_head` (fork default) |
| `attention.key_length` | `head_dim` | no | `n_embd / n_head` (fork default) |
| `attention.value_length` | must equal `head_dim` | no | `n_embd / n_head`; a different value is an error (fork asserts equality) |
| `rope.dimension_count` | `n_rot` | no | `head_dim`; must equal `head_dim` (fork asserts `n_embd_head == n_rot`) |
| `rope.freq_base` | RoPE base | no | `10000` (fork default) |
| `attention.layer_norm_rms_epsilon` | RMS eps | yes | |
| `expert_count` | `n_expert` | yes | |
| `expert_used_count` | `n_expert_used` | yes | must be `<= n_expert` |
| `expert_feed_forward_length` | `n_ff_exp` | no | `feed_forward_length / expert_used_count` (fork fallback); if neither key exists: error. Array-valued (per-layer) form: error (not implemented) |
| `rope.scaling.type`, `rope.scaling.factor`, `rope.scaling.original_context_length`, `rope.scaling.yarn_*` | rope scaling | no | read as defaults under the new S20 rules (type `none`/`linear`/`yarn`, anything else `Unsupported`); the flags/config override them; `none` (or absent keys) is the trained rotation, bit for bit |
| `expert_weights_scale` | | | **not read** for this arch, so the router scale is `0.0` (no scaling). The engine reads nothing and applies nothing |
| `expert_weights_norm` | | | not read; the graph always normalises the top-k weights (`norm_w = true`) |

Validation (`Hparams` of this arch, errors name the field): any of block_count, embedding_length, head_count,
head_count_kv, head_dim, expert_count, expert_used_count, n_ff_exp, vocab size is zero: error;
`head_count % head_count_kv != 0`: error; `expert_used_count > expert_count`: error; `n_rot` odd or `!= head_dim`:
error; RMS eps or rope base not positive and finite: error.

## Tensors (GGUF dims are innermost first, `[cols, rows(, experts)]`)

| Name | Dims | Notes |
| --- | --- | --- |
| `token_embd.weight` | `[n_embd, n_vocab]` | vocab = dims[1] |
| `output_norm.weight` | `[n_embd]` | |
| `output.weight` | `[n_embd, n_vocab]` | optional; absent means tied: use `token_embd.weight` (fork: `TENSOR_DUPLICATED`) |
| `blk.N.attn_norm.weight` | `[n_embd]` | |
| `blk.N.attn_q.weight` | `[n_embd, n_head*head_dim]` | no output gate (qwen35moe has `2*` here; qwen3moe does not) |
| `blk.N.attn_k.weight` | `[n_embd, n_head_kv*head_dim]` | |
| `blk.N.attn_v.weight` | `[n_embd, n_head_kv*head_dim]` | |
| `blk.N.attn_output.weight` | `[n_head*head_dim, n_embd]` | |
| `blk.N.attn_q_norm.weight` | `[head_dim]` | per-head RMS gain for queries |
| `blk.N.attn_k_norm.weight` | `[head_dim]` | per-head RMS gain for keys |
| `blk.N.ffn_norm.weight` | `[n_embd]` | norm before the MoE |
| `blk.N.ffn_gate_inp.weight` | `[n_embd, n_expert]` | router |
| `blk.N.ffn_gate_exps.weight` | `[n_embd, n_ff_exp, n_expert]` | |
| `blk.N.ffn_up_exps.weight` | `[n_embd, n_ff_exp, n_expert]` | |
| `blk.N.ffn_down_exps.weight` | `[n_ff_exp, n_embd, n_expert]` | |

Rejected as `Unsupported` (the fork would load or apply them, this engine does not): `blk.N.attn_qkv.weight` (fused
QKV), `blk.N.attn_{q,k,v,output}.bias` (the fork adds them when present), and the shared-expert tensors
`blk.N.ffn_{gate,up,down}_shexp.weight` / `blk.N.ffn_gate_inp_shexp.weight` (qwen3moe has no shared expert; a file
carrying them is not this graph). Unknown extra tensors are not checked (S17-R003 warning not implemented).

## Graph, per layer (fork `qwen3moe.cpp`)

Let `x` be the residual stream (`n_embd`), `t` the token position.
1. `h = RMSNorm(x; attn_norm, eps)`.
2. `q = W_q h` (`n_head*head_dim`), `k = W_k h` (`n_head_kv*head_dim`), `v = W_v h` (`n_head_kv*head_dim`). No bias.
3. Per head: `q = RMSNorm(q_head; attn_q_norm, eps)`, then NEOX RoPE on `q` at position `t`.
4. Per kv head: `k = RMSNorm(k_head; attn_k_norm, eps)`, then NEOX RoPE on `k` at `t`. `v` is not normalised or rotated.
5. Causal attention over the cache including this token: `softmax(q k^T / sqrt(head_dim)) v` per query head; GQA
   maps query head `h` to kv head `h / (n_head/n_head_kv)`. No gate, no softcap, no sinks, no sliding window.
6. `a = W_o (attention output)`; `y = a + x` (residual 1).
7. `g = RMSNorm(y; ffn_norm, eps)`; `m = MoE(g)` (below); `x' = m + y` (residual 2).

After the last layer: `z = RMSNorm(x; output_norm, eps)`, logits `= W_out z` (`W_out` is `output.weight` or the tied
`token_embd.weight`). `RMSNorm(x; w) = x / sqrt(mean(x^2) + eps) * w`; the mean is accumulated in f64 (as in `ops.rs`).

**RoPE:** kind NEOX (pair `i` with `i + n_rot/2`), `n_rot = head_dim`, angle `pos * base^(-2i/n_rot)`, no mrope/imrope
sections (the fork's `LLAMA_ROPE_TYPE_NEOX` case; `rope_text` in this repo is that rotation). The angles may be rescaled
by the opt-in rope scaling of [S20](S20-rope-scaling.md) (`none` by default, which is bit-identical to the lines above).

**MoE router (fork `build_moe_ffn`, `norm_w = true`, `w_scale` = 0, gating = softmax, no bias, no groups):**
1. `logits = W_router g` (`n_expert`).
2. `p = softmax(logits)` over **all** experts.
3. Select the `expert_used_count` largest `p` (no bias term, so selection uses `p`).
4. `w_i = p_{sel_i}`; `w_i <- w_i / max(sum_j w_j, 6.1035e-5)` (weights of the selected experts sum to 1).
5. No weight scale (see the hparams table).

**Expert FFN (SwiGLU, per selected expert `e`):** `d_e = W_down,e (silu(W_gate,e g) * (W_up,e g))`; the layer output is
`m = sum_i w_i d_{sel_i}`. No activation bias, no shared expert, no gate on the output.

## Requirements

- **S17b-R001 Hyperparameters:** the keys and defaults of the table load; a missing required key is an error naming
  the key; the validation rules above reject zero, inconsistent or non-finite values with an error naming the field.
- **S17b-R002 Tensor map:** every tensor of the table is bound with its dims; a missing required tensor is an error
  naming it; a wrong shape is an error naming the tensor and both dim lists. Tied embeddings: `output.weight` absent
  gives the same logits as an explicit copy of `token_embd.weight`.
- **S17b-R003 Unsupported features are refused:** fused QKV, attention biases, shared-expert tensors,
  per-layer expert widths, `value_length != key_length`, `rope.dimension_count != key_length`: each gives
  `Unsupported`/`Hparam` error, never a silent approximation. **Amended (S20):** rope scaling is now
  accepted when configured: the `<arch>.rope.scaling.*` keys the loader refused before are read and resolved under
  [S20](S20-rope-scaling.md); an unknown scaling type name is still refused.
- **S17b-R004 Forward equals the reference:** the logits of every position of a tiny random model match an
  independent f64 implementation of the graph above within `1e-4 * (1 + |want|)` (`tests/qwen3moe_reference.rs`).
- **S17b-R005 Chunk invariance:** `forward_batch` (last row) and `forward_batch_all` (every row) are bit-identical to
  feeding the same tokens one by one with `forward`, for every partition of the sequence into chunks (S09-R001 pattern).
- **S17b-R006 Checkpoint and restore:** restoring a checkpoint and replaying the same tokens gives bit-identical logits;
  a rejected token (bad id) leaves the state unchanged.
- **S17b-R007 KV formats:** every `KvFormat` (F32, F16, Int8, Q4, K8V4) runs the graph with finite logits, is
  deterministic, and is chunk-invariant. The size of the error versus F32 is **not** measured here (unverified).
- **S17b-R008 Quantised weights:** Q8_0 matrices and expert stacks run the same graph, with ggml's Q8_0 activation rule
  (`quantize_q8_0` in the engine; `q8_0_activation` in the reference). Three checks. (a) Kernel: a single Q8_0 matvec is within
  0.8% of its f64 reference (worst of 64 rows, measured). (b) Oracle: the quantised synthetic (seed 55, committed fixture
  `testdata/oracle/qwen3moe_synth_q8_f32.txt`) agrees with llama.cpp on the same bytes to 4.8e-7 absolute, top-1 at every position
  (`tests/qwen3moe_oracle.rs::quantised_logits_match_the_llama_cpp_oracle`). (c) f64 reference with the Q8_0 activation rule: the
  quantised model stays within 10% of the largest logit (measured 8.4e-8; without the rule 8.5%, the same finding as S17d-U6), with
  greedy flips only inside the margin. **Met** on the committed seed. A seed sweep (not committed; seeds 1-12, 7 distinct models)
  agrees with llama.cpp to under 1e-6 at every position.
- **S17b-R009 Server:** `serve` (CPU engine) loads a `qwen3moe` file and generates greedy tokens equal to the
  engine's own greedy loop; `--mtp` is refused for this arch; slot save/restore round-trips the attention-only state
  (slot kind 3; see the test plan); an unknown architecture is still refused with the supported list (S17-R001).
  **Status: met on the synthetic server fixture, and the slot round trip also on a real Qwen3-30B-A3B Q4_K_M file
  (8-token prompt, model dropped and reloaded, same four greedy tokens after the restore).**
- **S17b-R010 Oracle (llama.cpp):** logits of the synthetic model from `libllama` (CPU, the fork built from a copy,
  `tools/oracle/`) agree with this engine within 1e-4 absolute, and the top-1 token agrees at every position, in a
  configuration where both sides use full-precision KV and no flash attention. **Status: met (committed test
  `tests/qwen3moe_oracle.rs`, fixture `testdata/oracle/qwen3moe_synth_f32.txt` with provenance, worst
  difference 1.5e-6); not met with llama.cpp's default configuration (U5).**

## Test plan
- Synthetic tiny model (`tests/common/mod.rs::tiny_qwen3moe_*`, F32; Q8_0 variant for R008): 3 layers, `n_embd=64`,
  `n_head=4`, `n_head_kv=2`, `head_dim=16`, 8 experts, 2 used, `n_ff_exp=32`, vocab 96, tied and untied variants.
- R001-R003: `tests/qwen3moe.rs` (hparams errors, missing/shape errors, unsupported-feature errors).
- R004: `tests/qwen3moe_reference.rs`, f64 code with its own RMS, RoPE, attention, router and SwiGLU; shares only the
  dequantiser with the engine.
- R005-R008: `tests/qwen3moe.rs`.
- R009: `crates/strata-server/tests/qwen3moe.rs` (tokenizer keys added through the fixture's `extra` hook), plus
  `crates/strata-engine/tests/slotfile.rs` for the slot encoding (kind 3).
- R010: `crates/strata-engine/tests/qwen3moe_oracle.rs` (committed llama.cpp output; regeneration in `tools/oracle/README.md`).

## Unverified items (honest list)
- **U1** ggml `argsort_top_k` tie order: this engine breaks ties by lower index. Ties need exactly equal f32 probabilities,
  which is rare with real router logits, but it is not checked against ggml.
- **U2** Real `qwen3moe` GGUF files: one is on this machine (`/data/rusty-strata-models/Qwen3-30B-A3B-Q4_K_M.gguf`,
  Q4_K_M). It loads and generates, its slot round trip is tested (`tests/slotfile_real.rs`), and **llama.cpp logits were
  taken on it** (`tests/qwen3moe_real_oracle.rs`, hand-run, recipe in `tools/oracle/README.md` section 9):
  five prompt tokens, every one of 151,936 logits compared, top-1 equal on all five, worst relative error 4.221e-2
  against a floor of 5.865e-2 — the file's own float-order sensitivity under a 1e-5 relative nudge of its layer inputs,
  measured by the same test — i.e. **0.72x the model's own noise**. Two Q4_K implementations cannot be bit-equal
  (llama.cpp's `vec_dot` and the engine's AVX2 kernels accumulate in different orders), so the bound is the envelope, not
  a fixed absolute; a real bug would sit far outside it. Still not compared: the file's tensor names and shapes against
  the fork loader's header reader. Five tokens, one prompt, one file.
- **U3** Whether real Qwen3-MoE files carry `attention.key_length`: the fallback `n_embd / n_head` is used only when the
  key is absent; for models where `head_dim != n_embd/n_head` a missing key would be a silent misread in llama.cpp too.
- **U4** Per-layer (array) `expert_feed_forward_length`: the fork accepts it; this engine rejects it.
- **U5** Logit agreement with llama.cpp (oracle run, synthetic F32 file, 9 positions, CPU, 9 tokens in
  one batch, `llama-completion`'s `libllama` from the scratch build). Worst logit difference, engine (F32 KV) against:
  - llama.cpp F32 KV cache, flash attention off: **1.5e-6 absolute, 4.4e-7 of the row's largest logit** (top-1 9/9,
    every position at f32 rounding). This is the configuration the R010 match is claimed for.
  - llama.cpp defaults (F16 KV cache, flash attention auto): 3.4e-3 absolute, 9.1e-4 relative (top-1 9/9). Not met.
  - F32 KV cache, flash attention on: 3.4e-3 (identical to the default). So the cache type alone does not explain it.
  - F16 KV cache, flash attention off: 1.9e-3. So the F16 cache rounding is one source.
  The flash-attention kernel contributes the rest (its own arithmetic; the cause inside the kernel is not isolated, and
  the earlier engine-side F16 emulation was not a valid comparison because it did not reproduce llama's kernel).
  No further attribution was done.
- **U6** Performance: the per-token path is the reference (same style as `qwen35moe`); no speed claim.

## Test status
- R001, R002, R003, R005, R006, R007, R008: `crates/strata-engine/tests/qwen3moe.rs` (9 tests, all pass).
- R004, R008(c): `crates/strata-engine/tests/qwen3moe_reference.rs` (3 tests, all pass). Untied and tied models agree with
  the f64 reference to about 1e-6 relative. The quantised model agrees to 8.4e-8 of the largest logit with the Q8_0 activation
  rule (8.5% without it).
- R008(b): `tests/qwen3moe_oracle.rs::quantised_logits_match_the_llama_cpp_oracle` (passes, worst 4.8e-7 over 9 positions).
- R009: `crates/strata-server/tests/qwen3moe.rs` (3 tests, pass): greedy tokens equal the engine loop; `--mtp` is
  refused with a qwen3moe message; a saved session restores into a second engine and serves the same tokens.
  `crates/strata-engine/tests/slotfile.rs` (`qwen3moe_sessions_round_trip`, pass): the slot resumes bit-identically
  and re-encodes to the same bytes.
- R010: `tests/qwen3moe_oracle.rs` (1 test, passes): the GGUF bytes must match the fixture's SHA-256; logits within
  1e-4 absolute of the committed llama.cpp output at all 9 positions; top-1 equal at every position. Met in the
  F32-KV, no-flash-attention configuration (U5). Coverage in the xtask report: 10 of 10 for S17b.
- Real file: `tests/slotfile_real.rs::real_qwen3moe_session_survives_a_save_reload_restore` (ignored, release)
  loads `/data/rusty-strata-models/Qwen3-30B-A3B-Q4_K_M.gguf`, reads 8 tokens, saves a 2,182,011-byte slot, drops and
  reloads the model, restores and gets the same continuation `[1196, 760, 3253, 1196]`; 5.9 s. Not run: llama.cpp logits
  or a quant check on this file (U2). No speed numbers (U6).

## Open questions
- Q1 Whether to share the `model::SeqState`/`Checkpoint` types (done: `qwen3moe` uses them, all layers `LayerState::Attn`).
- Q2 Slot files for `qwen3moe`: **closed.** Slot kind 3 (`Slot::encode_qwen3`/`into_qwen3`) stores the
  attention-only `SeqState`; the CPU engine saves and restores it. Covered by `tests/slotfile.rs`,
  `crates/strata-server/tests/qwen3moe.rs`, and the real-file round trip in `tests/slotfile_real.rs`.
