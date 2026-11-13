# S17c: `qwen2moe` (M3, plain GQA with QKV biases and a shared expert)

Status: **implemented and tested, including a real file; reviewed**. `strata_engine::qwen2moe`. **11/11** requirement ids have tests. The "no real file" limit is **closed**: Qwen1.5-MoE-A2.7B-Chat Q2_K (5.9 GB, a quant mix of 169 F32, 145 Q2_K, 72 Q3_K, 24 IQ4_NL and 1 Q6_K tensors) loads end to end, and `tests/qwen2moe_real_oracle.rs` compares it against llama.cpp on five prompt tokens — **all 151,936 logits per row** — with **top-1 equal on every token**, worst relative error **9.511e-2 = 0.97x the file's own float-order floor** (9.835e-2, measured by the same test over 1e-7/1e-6/1e-5 nudges; re-run after U12). Reaching it needed **Q2_K and Q3_K support**, which was added (S01-R026/R027). The synthetic **Q8_0** oracle is now **bit-identical** to llama.cpp on all eight sampled models (U12 fixed: the CPU reference follows llama.cpp's compiled Q8_0/f32 dot, RoPE, softmax and SiLU orders).
Implementation: `strata_engine::qwen2moe`. Parent: [S17](S17-multi-architecture.md) (R004, M3). Sibling: [S17b](S17b-qwen3moe.md)
(`qwen3moe`, the template this spec follows). Test status: see "Test status" below; R010 is a committed oracle test against
llama.cpp in the F32-KV, no-flash-attention configuration.

## Purpose
Third plain-attention MoE after `qwen3moe` (S17b). It adds three things `qwen3moe` does not have, and drops one:
- **QKV biases** (optional per tensor in the fork, applied before RoPE).
- **A shared expert** with a scalar sigmoid gate on its output (`ffn_*_shexp`, `ffn_gate_inp_shexp`), added to the routed
  output. The shared expert is the one `qwen35moe` already uses (`moe.rs`, S04-R040).
- **No router weight normalisation.** The graph passes `norm_w = false`, so the top-k weights are the softmax
  probabilities of the selected experts and do not sum to one. `qwen3moe` normalises them.
- **No QK-norm.** Queries and keys get RoPE only.
- **`output.weight` is required.** The fork has no tied-embedding fallback for this arch (S17b has one).

It shares with `qwen3moe` the attention cache and kernel, the RoPE, the state and checkpoint types, the expert arithmetic
and the batched MoE path.

## Sources studied
Reference (read-only, MIT, the llama.cpp fork vendored by upstream Strata, `third_party/llama.cpp/src`):
- `models/qwen2moe.cpp`: `load_arch_hparams` (lines 3-14: expert widths via `get_key_or_arr`, `expert_shared_feed_forward_length`
  optional, RMS eps), `load_arch_tensors` (16-59: `attn_q/k/v` via `create_tensor_qkv` with n_embd, n_embd, n_embd_gqa,
  n_embd_gqa; `attn_output` `{n_embd, n_embd}`; router; routed experts with width `n_ff_exp` (fallback `n_ff / n_expert_used`);
  shared expert with width `n_ff_shexp` (fallback `n_ff`)), graph (65-end: per layer `build_qkv`, RoPE on Q and K with
  `rope_type`, `build_attn` with scale `1/sqrt(n_embd_head)`, `build_moe_ffn(..., norm_w = false, w_scale = hparams.expert_weights_scale, SOFTMAX)`
  at lines 132-143, shared expert at 145-168 with the gate `silu(z)/z` (z = `ffn_gate_inp_shexp` applied to the normed input); residual at 170).
- `llama-graph.cpp`: `build_moe_ffn` (1993-2165): softmax gating, top-k selection, `norm_w` branch (weights divided by their sum
  clamped to `6.1035e-5`), `w_scale` applied only if not 0 and not 1. `build_qkv` (1633-1700): separate Q/K/V path adds each
  `wq_b`, `wk_b`, `wv_b` when it exists, before any reshape or RoPE.
- `llama-model.cpp`: `llama_model_rope_type` (case group that contains `LLM_ARCH_QWEN2MOE`, lines 2993 and the NEOX return
  near 3051); `create_tensor_qkv` (3270-3300, optional `attn_*.bias`, fused `attn_qkv.weight` if present); generic hparams
  loader (1320-1400: `feed_forward_length` as `n_ff_arr`, rope base default 10000, `attention.key_length` defaults).
- `llama-arch.cpp`: arch name `qwen2moe` (line 34); key templates `%s.expert_shared_feed_forward_length` (204) and `%s.expert_feed_forward_length`.
- `expert_weights_scale`, `expert_weights_norm` and `expert_gating_func` are written by the saver but **never read by the loader**
  for any architecture (grep of `llama-model.cpp`, `llama-arch.cpp`, `llama-hparams.cpp`): the router scale is 0, the gating is
  the softmax passed explicitly by the graph.
- `attention.clamp_kqv` is read only by other architectures (`dbrx`, `mpt`), not by `qwen2moe`.
- Our own: `strata_engine::{model, moe, attention, blocks, rope, ops, qwen3moe}` (shared pieces, S17-R002).
- Upstream checkout is read-only; the oracle build is the one recorded in `testdata/oracle/qwen2moe_synth_f32.txt` (source tree
  digest `1799452b...`, which matches the upstream tree).

## Hyperparameters (GGUF keys, prefix `qwen2moe.`)

| Key | Use | Required | Default / rule |
| --- | --- | --- | --- |
| `block_count` | layers | yes | |
| `context_length` | not used by the arithmetic | yes for llama.cpp's loader (`key not found` otherwise); this engine does not read it | |
| `embedding_length` | `n_embd` | yes | |
| `attention.head_count` | `n_head` | yes | |
| `attention.head_count_kv` | `n_head_kv` | no | `n_head` (fork default) |
| `attention.key_length` | `head_dim` | no | `n_embd / n_head` (fork default); **must satisfy `n_head * head_dim == n_embd`** (see below) |
| `attention.value_length` | must equal `head_dim` | no | `head_dim`; a different value is an error (this engine's choice, see U7) |
| `rope.dimension_count` | `n_rot` | no | `head_dim`; must equal `head_dim` (the fork asserts `n_embd_head == n_rot`) |
| `rope.freq_base` | RoPE base | no | `10000` (fork default) |
| `attention.layer_norm_rms_epsilon` | RMS eps | yes | |
| `expert_count` | `n_expert` | yes | |
| `expert_used_count` | `n_expert_used` | yes | must be `<= n_expert` |
| `expert_feed_forward_length` | `n_ff_exp` | no | `feed_forward_length / expert_used_count` (fork fallback); if neither key exists: error. Array-valued: error (U4) |
| `expert_shared_feed_forward_length` | `n_ff_shexp` | no | `feed_forward_length` (fork fallback `n_ff`); if neither key exists: error |
| `feed_forward_length` | only as the fallback above | no | |
| `rope.scaling.type`, `rope.scaling.factor`, `rope.scaling.original_context_length`, `rope.scaling.yarn_*` | rope scaling | no | read as defaults under [S20](S20-rope-scaling.md) (type `none`/`linear`/`yarn`; other names `Unsupported`); formerly refused |
| `expert_weights_scale`, `expert_weights_norm`, `expert_gating_func` | | | **not read** by the loader (see Sources); the router scale is 0 and the normalisation is off (`norm_w = false` in the graph) |
| `attention.clamp_kqv` | | | not read for this arch |

Validation (errors name the field): any of block_count, embedding_length, head_count, head_count_kv, head_dim, expert_count,
expert_used_count, n_ff_exp, n_ff_shexp, vocab size is zero: error; `head_count % head_count_kv != 0`: error;
`head_count * head_dim != embedding_length`: error (the reference's query and output projections are `{n_embd, n_embd}`, so
the fork cannot load another width; this engine says so instead of a shape error); `expert_used_count > expert_count`: error;
`head_dim` odd: error; `n_rot != head_dim`: error; RMS eps or rope base not positive and finite: error.

## Tensors (GGUF dims are innermost first, `[cols, rows(, experts)]`)

| Name | Dims | Required | Notes |
| --- | --- | --- | --- |
| `token_embd.weight` | `[n_embd, n_vocab]` | yes | vocab = dims[1] |
| `output_norm.weight` | `[n_embd]` | yes | |
| `output.weight` | `[n_embd, n_vocab]` | **yes** | no tied fallback (the fork's `output` has no `TENSOR_DUPLICATED`); a missing `output.weight` is an error naming it (U8) |
| `blk.N.attn_norm.weight` | `[n_embd]` | yes | |
| `blk.N.attn_q.weight` | `[n_embd, n_head*head_dim]` | yes | `n_head*head_dim = n_embd` |
| `blk.N.attn_q.bias` | `[n_head*head_dim]` | no | added to the query projection before RoPE, if present |
| `blk.N.attn_k.weight` | `[n_embd, n_head_kv*head_dim]` | yes | |
| `blk.N.attn_k.bias` | `[n_head_kv*head_dim]` | no | |
| `blk.N.attn_v.weight` | `[n_embd, n_head_kv*head_dim]` | yes | |
| `blk.N.attn_v.bias` | `[n_head_kv*head_dim]` | no | |
| `blk.N.attn_output.weight` | `[n_head*head_dim, n_embd]` | yes | no bias (see R003) |
| `blk.N.ffn_norm.weight` | `[n_embd]` | yes | norm before the MoE and the shared expert |
| `blk.N.ffn_gate_inp.weight` | `[n_embd, n_expert]` | yes | router |
| `blk.N.ffn_gate_exps.weight` | `[n_embd, n_ff_exp, n_expert]` | yes | |
| `blk.N.ffn_up_exps.weight` | `[n_embd, n_ff_exp, n_expert]` | yes | |
| `blk.N.ffn_down_exps.weight` | `[n_ff_exp, n_embd, n_expert]` | yes | |
| `blk.N.ffn_gate_inp_shexp.weight` | `[n_embd]` | yes | the shared expert's scalar gate vector |
| `blk.N.ffn_gate_shexp.weight` | `[n_embd, n_ff_shexp]` | yes | |
| `blk.N.ffn_up_shexp.weight` | `[n_embd, n_ff_shexp]` | yes | |
| `blk.N.ffn_down_shexp.weight` | `[n_ff_shexp, n_embd]` | yes | |

Rejected as `Unsupported` (the fork would load or ignore them; this engine refuses, so a file carrying them is not silently run
as the wrong graph): `blk.N.attn_qkv.weight` (fused QKV); `blk.N.attn_output.bias` (the fork never loads it and warns that it is
unused, see U6); `blk.N.attn_q_norm.weight` and `blk.N.attn_k_norm.weight` (QK-norm is not part of this arch, U6).
Unknown extra tensors are not checked (S17-R003 warning not implemented).

## Graph, per layer (fork `qwen2moe.cpp`)

Let `x` be the residual stream (`n_embd`), `t` the token position.
1. `h = RMSNorm(x; attn_norm, eps)`.
2. `q = W_q h (+ b_q)`, `k = W_k h (+ b_k)`, `v = W_v h (+ b_v)`; each bias only if the tensor exists. Widths `n_head*head_dim`, `n_head_kv*head_dim`, `n_head_kv*head_dim`.
3. NEOX RoPE on `q` (per head) and on `k` (per kv head) at position `t`. **No norm** on `q` or `k`. `v` is not rotated.
4. Causal attention over the cache including this token: `softmax(q k^T / sqrt(head_dim)) v` per query head; GQA maps query head `h` to kv head `h / (n_head/n_head_kv)`. No gate, no softcap, no sliding window.
5. `a = W_o (attention output)` (no bias); `y = a + x` (residual 1).
6. `g = RMSNorm(y; ffn_norm, eps)`.
7. Routed: `p = softmax(W_router g)` over all experts; select the `expert_used_count` largest `p` (ties: lower index, U1); the weights are `w_i = p_{sel_i}`, **not normalised** (`norm_w = false`), and not scaled.
   `r = sum_i w_i SwiGLU_{e_i}(g)` with `SwiGLU_e(g) = W_down,e (silu(W_gate,e g) * (W_up,e g))`, widths `n_ff_exp`.
8. Shared: `s = sigma(gate_inp_shexp . g) * SwiGLU_shared(g)`, with `SwiGLU_shared` of widths `n_ff_shexp` and `sigma` the logistic
   function (llama.cpp computes `silu(z)/z` for the same value, see U9).
9. `m = r + s`; `x' = m + y` (residual 2).

After the last layer: `z = RMSNorm(x; output_norm, eps)`, logits `= W_out z` (`W_out` is `output.weight`).
`RMSNorm(x; w) = x / sqrt(mean(x^2) + eps) * w`; the mean is accumulated in f64 (as in `ops.rs`).

## Requirements

- **S17c-R001 Hyperparameters:** the keys and defaults of the table load; a missing required key is an error naming the key;
  the validation rules above reject zero, inconsistent (including `head_count * head_dim != embedding_length`) or non-finite
  values with an error naming the field. The shared-expert width falls back to `feed_forward_length` when its key is absent.
- **S17c-R002 Tensor map:** every required tensor of the table is bound with its dims; a missing required tensor (including
  `output.weight`) is an error naming it; a wrong shape is an error naming the tensor and both dim lists. The biases are optional
  per tensor: a file with some of them, or none, runs with the ones present (llama.cpp does the same).
- **S17c-R003 Unsupported features are refused:** fused QKV, `attn_output.bias`, QK-norm tensors, per-layer expert
  widths, `value_length != key_length`, `rope.dimension_count != key_length`: each gives an `Unsupported` or `Hparam` error, never
  a silent approximation. **Amended (S20):** rope scaling is accepted when configured (the keys are read
  and resolved under [S20](S20-rope-scaling.md)); an unknown scaling type name is still refused.
- **S17c-R004 Forward equals the reference:** the logits of every position of a tiny random model with biases and a shared expert
  match an independent f64 implementation of the graph above within `1e-4 * (1 + |want|)` (`tests/qwen2moe_reference.rs`).
- **S17c-R005 Chunk invariance:** `forward_batch` (last row) and `forward_batch_all` (every row) are bit-identical to feeding the
  same tokens one by one with `forward`, for every partition of the sequence into chunks.
- **S17c-R006 Checkpoint and restore:** restoring a checkpoint and replaying the same tokens gives bit-identical logits; a rejected
  token (bad id) and an empty chunk leave the state unchanged.
- **S17c-R007 KV formats:** every `KvFormat` (F32, F16, Int8, Q4, K8V4) runs the graph with finite logits, is deterministic and is
  chunk-invariant. The size of the error versus F32 is **not** measured here (unverified).
- **S17c-R008 Quantised weights:** Q8_0 matrices and expert stacks run the same graph, with ggml's Q8_0 activation rule. Three
  checks. (a) Kernel as S17b-R008. (b) Oracle: the quantised synthetic with seed 55 (committed fixture
  `testdata/oracle/qwen2moe_synth_q8_f32.txt`) agrees with llama.cpp on the same bytes to 4.8e-7 absolute, top-1 at every position
  (`tests/qwen2moe_oracle.rs::quantised_logits_match_the_llama_cpp_oracle`). **Partly met:** a seed sweep (7 distinct models,
  seeds 1, 2, 4, 6, 8, 10, 12, since `seed | 1` pairs them; reproducible, tools/oracle/README.md section 8) shows five models
  within 1.1e-6 of llama.cpp and two that differ by more than 1e-5 at one position each: 9.5e-3 (seed 2 = model 3, position 4)
  and 2.8e-3 (seed 12 = model 13, position 1). Both come from one Q8_0 rounding flip at the output head; see U12. (c) f64 reference with the Q8_0 activation
  rule: within 10% of the largest logit (measured 7.8e-8; without the rule 7.5%, S17d-U6), with greedy flips only inside the margin.
- **S17c-R009 Router without normalisation:** the selected experts' weights are the softmax probabilities and are not divided by
  their sum (`norm_w = false`). Checked by the reference (R004), and by a direct test that the engine's routed output for a
  token equals the sum of the unnormalised weighted expert outputs.
- **S17c-R010 Server:** `serve` (CPU engine) loads a `qwen2moe` file and generates greedy tokens equal to the engine's own greedy
  loop; `--mtp` is refused for this arch; slot save/restore round-trips the attention-only state (slot kind 4); an
  unknown architecture is still refused with the supported list (S17-R001).
- **S17c-R011 Oracle (llama.cpp):** logits of the synthetic model from `libllama` (CPU, the fork built from a copy, `tools/oracle/`)
  agree with this engine within 1e-4 absolute, and the top-1 token agrees at every position, in a configuration where both sides use
  full-precision KV and no flash attention (`tests/qwen2moe_oracle.rs`, fixture `testdata/oracle/qwen2moe_synth_f32.txt`).

## Test plan
- Synthetic tiny model (`tests/common/mod.rs::tiny_qwen2moe_*`, F32; Q8_0 variant for R008): 3 layers, `n_embd = 64`,
  `n_head = 4`, `n_head_kv = 2`, `head_dim = 16` (so `n_head * head_dim = n_embd`), 8 experts with 2 used, routed width 32, shared
  width 48, `feed_forward_length = 96` (used only by the fallback test), vocabulary 96, QKV biases present, output untied.
- R001-R003: `tests/qwen2moe.rs` (hparams and fallbacks, errors, missing/shape errors, unsupported features).
- R004: `tests/qwen2moe_reference.rs`, f64 code with its own RMS, RoPE, attention, router, SwiGLU and shared expert; shares only the
  GGUF reader and the dequantiser with the engine.
- R005-R009: `tests/qwen2moe.rs` (R009 router check included).
- R010: `crates/strata-server/tests/qwen2moe.rs`.
- R011: `crates/strata-engine/tests/qwen2moe_oracle.rs` (committed llama.cpp output; regeneration in `tools/oracle/README.md`
  section 4).

## Unverified items (honest list)
- **U1** ggml `argsort_top_k` tie order: this engine breaks ties by lower index (same as S17b-U1). Not checked against ggml.
- **U2** Real `qwen2moe` GGUF files: none on this machine. The tensor names and shapes come from the fork loader, not from a real
  file's header. Real Qwen1.5/Qwen2 MoE files are expected to carry `expert_shared_feed_forward_length` and the QKV biases, but this
  is not checked.
- **U3** Whether real files carry `attention.key_length`: the fallback `n_embd / n_head` is used when the key is absent, as in S17b-U3.
- **U4** Per-layer (array) `expert_feed_forward_length`: the fork accepts it; this engine rejects it.
- **U5** Pre-tokenizer: real qwen2-family files are expected to name the tokenizer `pre` value `qwen2` (not checked: no such file
  here). Resolved: the tokenizer registry accepts `qwen2` (S02-R017, verified against llama.cpp by S02-R019). Before that date the server rejected it; the synthetic test uses `qwen35` and was never affected.
- **U6** Refusal versus the fork's behaviour: the fork ignores `attn_output.bias`, `attn_q_norm`/`attn_k_norm` and other unused
  tensors with a warning; this engine refuses them. Deliberate (a file with these is not the graph described here).
- **U7** `attention.value_length != attention.key_length`: the fork's graph asserts the head widths are equal for this arch;
  this engine refuses with a named error.
- **U8** `output.weight` absent: the fork requires it (no tied fallback). **Checked against the fork** (the oracle
  harness on a copy of the file without it): llama.cpp fails to load with `check_tensor_dims: tensor 'output.weight' not found`.
  This engine refuses with a named error.
- **U9** Shared-expert gate numerics (**measured; not the cause of U12**). llama.cpp computes `silu(z) / z`, which
  equals `sigmoid(z)` up to rounding, and at exactly `z = 0` the quotient alone is `0 / 0 = NaN` (by reading of the fork, not run).
  Since the U12 arithmetic-order pass this engine computes the same quotient (not the old `sigmoid(z)`); the
  CPU engine, the HIP host path and the HIP `axpy_silu_gate` kernel take the `z = 0` limit **0.5** instead of NaN (a zeroed or
  orthogonal `ffn_gate_inp_shexp` row must not poison the residual stream), with a zero-gate-row unit test in `moe.rs` and a
  kernel test in `strata-hip/tests/shared_gate_hip.rs`. Measured on the seven sampled Q8_0 models (traces of every layer and
  position): the traced gate differs from llama.cpp by at most 1.1e-6 relative, and the logit `z` by at most 1.9e-6 absolute.
  A temporary switch of the engine to `silu(z)/z` (since kept) changes the traced gate by at most one ulp (on `z = 1.39` both
  give 0.8005326) and leaves the seed-2 and seed-12 logit deviations unchanged to the printed digits (9.499e-3, 2.828e-3). The
  exact `z = 0` case is now covered here (0.5); llama.cpp's NaN was not run.
- **U10** Performance: the per-token path is the reference (same style as `qwen3moe`); no speed claim.
- **U11** The oracle comparison covers one synthetic file, 9 positions, F32 KV, flash attention off, CPU. It does not cover llama.cpp's
  default configuration (F16 KV, flash attention on), which differs from the engine at the 1e-3 level on other models (S17b-U5).

- **U12 Fixed: the CPU reference reproduces llama.cpp bit for bit on every sampled model.** The history:
  Q8_0 oracle agreement was not uniform (five models within 1.1e-6, seed 2 9.50e-3, seed 12 2.83e-3); the deviations were
  traced to one rounding flip of the output head's Q8_0 input, itself caused by the engine's float-operation order
  differing from the oracle's. Two earlier partial attempts (S17c-U12) fixed some orders but
  still left seed 6 at 2.79e-2, so they were reverted. The complete set below removes every difference.
  - **The exact compiled orders** (recovered from `libggml-cpu.so` of the oracle build; `tools/oracle/README.md` section 8):
    - **Q8_0 dot** (`ggml_vec_dot_q8_0_q8_0`): per 32-value block, the 8 lane sums of four exact products
      (`mul_sum_i8_pairs_float`'s `maddubs`+`madd` grouping), `acc = fma(d, lane, acc)` into 8 float lanes, reduced by
      `hsum_float_8` — `((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))` — not one exact sum per block.
    - **RoPE** (`rotate_pairs<float>`): GCC contracts `x0*c - x1*s` to `fma(x0, c, -(x1*s))` and `x0*s + x1*c` to
      `fma(x0, s, x1*c)` (one `vfmaddsub` for the pair).
    - **f32 dot** (`ggml_vec_dot_f32`, `GGML_F32_STEP=32`, `GGML_F32_ARR=4`): 32 elements per step into four 8-lane
      accumulators with `vfmadd231ps`; reduce `x0 += x2`, `x1 += x3`, `x0 += x1`, then two `vhaddps`. The leftovers have
      two compiled forms: **8 or more** remaining elements are products (`vmulps`) followed by sequential non-fused adds;
      **fewer than 8** are a fused `vfmadd231ss` chain. The attention score dot (16) and V dot (cells) hit different forms.
    - **Attention V**: one f32 dot per output dimension over the cells (`mul_mat`), not a per-cell accumulate of `w * v`.
    - **Softmax** (`ggml_vec_soft_max_f32`): full 8-element groups use ggml's AVX2 `ggml_v_expf` polynomial (fma order and
      the two special-case bit paths), their f32 horizontal sum accumulated in double; the tail uses libm `expf`, also in
      double; `1.0/sum` (double) scales in f32.
    - **SiLU** (`ggml_vec_swiglu_f32`, `ggml_v_silu`): full 8-element groups use the same vector `expf`, the tail libm;
      the shared-expert gate is `silu(z)/z` (llama.cpp), not the engine's old `sigmoid(z)`.
  - **Result (measured):** all seven sampled models (seeds 1, 2, 4, 6, 8, 10, 12 = models 1, 3, 5, 7, 9, 11, 13)
    **and the committed seed 55 are bit-identical to llama.cpp**: 0 differing logits at every position (previously seed 55
    4.77e-7, five models <=1.1e-6, seed 2 9.4986e-3, seed 12 2.8281e-3). The full battery is
    `quantised_logits_match_the_llama_cpp_oracle` (seed 55) plus the seed-2 and seed-12 fixtures, all at the general 1e-4
    bound; the sweep itself is reproduced with `STRATA_ORACLE_SEED` and `dump_trace` (the `{:.9e}` trace round trips f32).
  - **Former known-deviation fixtures:** `testdata/oracle/qwen2moe_synth_q8_seed2_f32.txt` and
    `..._seed12_f32.txt` are still committed, but their tests (`the_seed_2_fixture_matches_the_llama_cpp_oracle`,
    `the_seed_12_fixture_matches_the_llama_cpp_oracle`) now use the general 1e-4 bound and no longer assert that a
    deviation must exist; both measure 0. The 2e-2/5e-3 bounds are gone.
  - **Device note:** the device softmax/SiLU kernels use the same polynomial (WGSL `fma`/`round`/`ldexp`; a few ulp from
    the CPU's fused form), so the synthetic quantized corpus bound moved from 5e-2 to 6e-2 (the soft bound and flip count
    are unchanged); S19-R083's real-file 5e-2 criterion is untouched.
  - **U9 (shared-expert gate):** the engine now computes `silu(z)/z` with the same rounding as llama.cpp; the old
    `sigmoid(z)` difference is gone.
  Mixtral and qwen3moe showed no such case in the same sweep (S17d-U6, S17b-R008).

## Test status
- R001, R002, R003, R005, R006, R007, R009: `crates/strata-engine/tests/qwen2moe.rs` (13 tests, all pass). R009 is
  checked directly: the selected weights are the raw probabilities (`moe_forward_with(norm = false)` equals the sum of the
  experts weighted by probabilities plus the gated shared expert, within 1e-5), and the normalised variant differs by more than
  1e-3, so the flag is not ignored.
- R004, R008(c): `crates/strata-engine/tests/qwen2moe_reference.rs` (3 tests, pass). Two seeds agree with the f64 reference to
  1.7e-6 relative. The quantised model agrees to 7.8e-8 of the largest logit with the Q8_0 activation rule (7.5% without it), with
  0 greedy flips in 9 positions.
- R008(b): `tests/qwen2moe_oracle.rs::quantised_logits_match_the_llama_cpp_oracle` (seed 55, passes, **0** since U12's fix) plus
  the seed-2 and seed-12 fixtures (both **0**, general 1e-4 bound). The full seven-seed sweep is also 0 at every logit (U12,
Reproduced with `STRATA_ORACLE_SEED` and `dump_trace`).
- R010: `crates/strata-server/tests/qwen2moe.rs` (3 tests, pass): greedy tokens equal the engine loop; `--mtp` is refused
  with a qwen2moe message; a saved session restores into a second engine and serves the same tokens.
  `crates/strata-engine/tests/slotfile.rs` (`qwen2moe_sessions_round_trip`, pass): the slot resumes bit-identically and
  re-encodes to the same bytes.
- R011: `crates/strata-engine/tests/qwen2moe_oracle.rs` (1 test, passes): the GGUF bytes match the fixture's SHA-256; logits
  within 1e-4 of the committed llama.cpp output at all 9 positions; top-1 equal at every position. **Worst absolute difference
  4.5e-6** (F32 KV, flash attention off, CPU; the same harness build whose qwen3moe body reproduces the committed fixture byte
  for byte). Coverage in the xtask report: 11 of 11 for S17c.
- Diagnostics (trace only; the output is unchanged): `Qwen2Moe::forward_traced` passes the intermediate activations
  to a `Tracer` under llama.cpp's node names (the same names as the other models' traces); `moe::moe_forward_with` now also reports
  the routed sum as `ffn_moe_routed`. Ignored test `dump_trace` writes a trace (tools/oracle/README.md section 8).
- Mutation checks on the oracle (run and reverted): renormalising the top-k weights gives 866 mismatches; dropping
  the shared expert (zeroing the routed+shared output) gives 869; removing the QKV bias of the query gives 769. The oracle
  therefore sees each of the three differences from qwen3moe.
- R011 (real file): `crates/strata-engine/tests/qwen2moe_real_oracle.rs` (ignored by default; run by hand with
  `STRATA_REAL_QWEN2MOE` and `STRATA_LLAMA_LOGITS`) on `Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf`, the first real file that exercises
  the Q2_K and Q3_K weight types: top-1 equal on all 5 prompt tokens, worst relative logit 9.511e-2 at token 0 = 0.97x the
  model's own float-order noise floor (9.835e-2, measured by the same test; re-run after U12), 0 top-1 mismatches; passes.
- Not run: speed (U10); llama.cpp's default configuration (U11).

## Open questions
- Q1 Slot files for `qwen2moe`: **closed.** Slot kind 4 (`Slot::encode_qwen2`/`into_qwen2`) stores the
  attention-only `SeqState`; the CPU engine saves and restores it (same encoding as S17b-Q2).
- Q2 Tokenizer `pre = qwen2` (U5): needed before real files can be served; the S02 spec owns it.
