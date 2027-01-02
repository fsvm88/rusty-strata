# S17d: Mixtral (`general.architecture = llama` with experts)

`strata_engine::mixtral` (engine), `strata_engine::arch::Arch::Mixtral` (registry, `Arch::from_gguf`), `strata_engine::rope::rope_text_interleaved`
(shared NORM RoPE). Parent: [S17](S17-multi-architecture.md) (R004, M3). Siblings: [S17b](S17b-qwen3moe.md) (`qwen3moe`, the template),
[S17c](S17c-qwen2moe.md) (`qwen2moe`). Vulkan engine: `strata_vulkan::MixtralVk`.

## Purpose
Mixtral is the dense `llama` graph with its feed-forward replaced by a routed MoE. In GGUF it is **not** a separate architecture name: the
file says `general.architecture = llama` and carries `llama.expert_count > 0`. A `llama` file without experts is a dense llama, which this
engine does not run; it is refused with a typed error (`ArchError::DenseLlama`, "dense llama not supported yet"). Nothing falls back silently.

Compared with `qwen2moe` and `qwen3moe` it differs in these ways (all from the reference, see Sources):
- **RoPE is NORM** (adjacent pairs `(2i, 2i+1)`), not NEOX (`qwen*` use NEOX). This is a new shared function `rope_text_interleaved`.
- **Renormalised top-k** (`norm_w = true`): the selected softmax probabilities are divided by their sum (as `qwen3moe`; not as `qwen2moe`).
- **No shared expert**, no output gate, no QK-norm.
- **Optional QKV biases** (as `qwen2moe`); the output projection has no bias in real files and a bias is refused (U10).
- **Expert width from `feed_forward_length`** (the reference's `n_ff`), not `expert_feed_forward_length`.
- **Output head**: `output.weight` if present, else the token table (the reference's `TENSOR_DUPLICATED`; `qwen2moe` has no fallback, `qwen3moe` does).

It shares with `qwen3moe` and `qwen2moe` the attention cache and kernel, the state and checkpoint types, the routed MoE arithmetic
(`moe::RoutedMoe`, `moe_forward_routed_with(norm = true)` and the batched path), the bias add (`qwen2moe::add_bias`) and the feature
checks (`qwen3moe`'s unsupported-key refusals, `opt_u`). Their results are unchanged: `qwen2moe` and `qwen3moe` tests and oracles pass without edits.

## Sources studied
Reference (read-only, MIT, the llama.cpp fork vendored by upstream Strata, `third_party/llama.cpp/src`). Line numbers are approximate
(some ranges were read in part, by grep and partial views):
- `models/llama.cpp`: `llama_model_llama::load_arch_hparams` (vocab size, RMS eps, type by layer count only), `load_arch_tensors` (lines 1-100:
  attention via `create_tensor_qkv` with optional biases, optional `attn_output.bias` as `wo_b`, the `n_expert == 0` branch for dense FFN,
  the MoE branch with `ffn_gate_inp {n_embd, n_expert}`, `ffn_gate_exps` / `ffn_up_exps` `{n_embd, n_ff, n_expert}`, `ffn_down_exps` `{n_ff, n_embd, n_expert}`,
  and the optional `ffn_*_shexp` when `n_ff_shexp > 0`), the graph (`graph<embed>::graph`, lines 130-240: per layer `build_qkv`, `ggml_rope_ext`
  on Q and K with `rope_type`, `build_attn` with `kq_scale = 1/sqrt(n_embd_head)` unless `f_attention_scale`, the MoE branch at 195-215:
  `build_moe_ffn(..., LLM_FFN_SILU, true, hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, ...)`; no shared expert is passed).
- `llama-model.cpp`: `llama_model_rope_type` (2975: `LLM_ARCH_LLAMA` returns `LLAMA_ROPE_TYPE_NORM`), `ml.get_key` calls for experts
  (1263-1265: `expert_count`, `expert_used_count`), the generic hparams (1320-1400: `feed_forward_length` as `n_ff_arr`, rope base default 10000,
  `key_length` / `value_length` / `rope.dimension_count` defaults `n_embd / n_head`, `rope.scaling.type` default `"linear"`, the scaling
  factor default giving scale 1), `get_rope_factors` (2259: `rope_freqs` when present), the generic `.scale` pass (1560-1625).
- `llama-graph.cpp`: `build_moe_ffn` (1949-2165): softmax gating (2033), top-k (2095), the `norm_w` branch (divide by the sum, clamped to
  `6.1035e-5`), `w_scale` applied only when not 0 and not 1.
- `llama-hparams.h` 17-21: `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX = 1`.
- `llama-arch.cpp`: arch name `llama` (line 10); tensor names `rope_freqs` (438, layer-repeating), key templates.
- `expert_weights_scale`, `expert_weights_norm`, `expert_gating_func` are written by the saver but **not read** by the loader for `llama`
  (grep of `llama-model.cpp`, `llama-arch.cpp`, `llama-hparams.cpp`: only `models/afmoe.cpp` reads the first two).
- Our own: `strata_engine::{moe, attention, model, rope, ops, qwen2moe, qwen3moe}` (shared pieces, S17-R002).
- Oracle build: `testdata/oracle/mixtral_synth_f32.txt` header (source tree digest `1799452b...`, the upstream tree, checked).

## Hyperparameters (GGUF keys, prefix `llama.`)

| Key | Use | Required | Default / rule |
| --- | --- | --- | --- |
| `general.architecture` | must be `llama` | yes | other names: see the registry (S17-R001) |
| `expert_count` | `n_expert` | yes; **absent or 0: dense llama, refused** | |
| `expert_used_count` | `n_expert_used` | yes | `1 <= n_expert_used <= n_expert` |
| `block_count` | layers | yes | |
| `embedding_length` | `n_embd` | yes | |
| `feed_forward_length` | expert FFN width `n_ff` | yes | (not `expert_feed_forward_length`, see U4) |
| `attention.head_count` | `n_head` | yes | |
| `attention.head_count_kv` | `n_head_kv` | no | `n_head` |
| `attention.key_length` | `head_dim` | no | `n_embd / n_head`; `value_length` must equal it |
| `attention.value_length` | must equal `head_dim` | no | `head_dim` |
| `rope.dimension_count` | `n_rot` | no | `head_dim`; must equal `head_dim` (the reference asserts it) |
| `rope.freq_base` | RoPE base | no | `10000` (fork default) |
| `attention.layer_norm_rms_epsilon` | RMS eps | yes | |
| `context_length` | not used by the arithmetic | yes for llama.cpp's loader | this engine does not read it |
| `rope.scaling.type`, `rope.scaling.factor`, `rope.scaling.original_context_length`, `rope.scaling.yarn_*` | rope scaling | no | read as defaults under [S20](S20-rope-scaling.md) (type `none`/`linear`/`yarn`; other names `Unsupported`) |
| `expert_weights_scale` | | | must be 0 (or absent); otherwise refused (U3) |
| `expert_weights_norm` | | | `true` or absent; `false` refused (U2) |
| `expert_gating_func` | | | `1` (softmax) or absent; any other value refused (U3) |

Architecture resolution (S17d-R001): `Arch::from_gguf(set)`: `general.architecture = "llama"` with `llama.expert_count > 0` gives
`Arch::Mixtral`; `llama` without it gives `ArchError::DenseLlama`. Any other name goes through `Arch::from_name` as before.
`Arch::from_name("llama")` still errors (the name alone cannot tell the families apart), so the older registry tests are unchanged.

Validation (errors name the field): zero for any of block_count, embedding_length, head_count, head_count_kv, head_dim, expert_count,
expert_used_count, feed_forward_length, vocabulary size; `head_count % head_count_kv != 0`; `expert_used_count > expert_count`; `head_dim` odd;
`value_length != key_length`; `rope.dimension_count != key_length`; RMS eps or rope base not positive and finite. **Not checked:**
`head_count * head_dim == embedding_length` (the reference allows another width, see U8).

## Tensors (GGUF dims are innermost first, `[cols, rows(, experts)]`)

| Name | Dims | Required | Notes |
| --- | --- | --- | --- |
| `token_embd.weight` | `[n_embd, n_vocab]` | yes | vocab = dims[1] |
| `output_norm.weight` | `[n_embd]` | yes | |
| `output.weight` | `[n_embd, n_vocab]` | no | if absent, the token table is the output head (tied, R002) |
| `blk.N.attn_norm.weight` | `[n_embd]` | yes | |
| `blk.N.attn_q.weight` | `[n_embd, n_head*head_dim]` | yes | |
| `blk.N.attn_q.bias` | `[n_head*head_dim]` | no | added before RoPE, if present |
| `blk.N.attn_k.weight` | `[n_embd, n_head_kv*head_dim]` | yes | |
| `blk.N.attn_k.bias` | `[n_head_kv*head_dim]` | no | |
| `blk.N.attn_v.weight` | `[n_embd, n_head_kv*head_dim]` | yes | |
| `blk.N.attn_v.bias` | `[n_head_kv*head_dim]` | no | |
| `blk.N.attn_output.weight` | `[n_head*head_dim, n_embd]` | yes | no bias (R003) |
| `blk.N.ffn_norm.weight` | `[n_embd]` | yes | norm before the MoE |
| `blk.N.ffn_gate_inp.weight` | `[n_embd, n_expert]` | yes | router |
| `blk.N.ffn_gate_exps.weight` | `[n_embd, n_ff, n_expert]` | yes | required here (U14); or the per-expert tensors `blk.N.ffn_gate.E.weight` `[n_embd, n_ff]` for every E (R013) |
| `blk.N.ffn_up_exps.weight` | `[n_embd, n_ff, n_expert]` | yes | |
| `blk.N.ffn_down_exps.weight` | `[n_ff, n_embd, n_expert]` | yes | |

Refused as `Unsupported` (R003): `blk.N.attn_qkv.weight`, `blk.N.attn_output.bias`, `blk.N.attn_q_norm.weight`, `blk.N.attn_k_norm.weight`,
`blk.N.rope_freqs.weight`, `blk.N.rope_factors_long.weight`, `blk.N.rope_factors_short.weight`, `blk.N.ffn_gate_up_exps.weight`,
`blk.N.ffn_{gate,up,down}_shexp.weight`, `blk.N.ffn_gate_inp_shexp.weight`, `blk.N.{attn_q,attn_k,attn_v,attn_output}.scale`,
`blk.N.ffn_{gate,up,down}_exps.scale`, `blk.N.ffn_gate_inp.bias`.

## Graph, per layer (fork `models/llama.cpp`, MoE branch)

Let `x` be the residual stream (`n_embd`), `t` the token position.
1. `h = RMSNorm(x; attn_norm, eps)`.
2. `q = W_q h (+ b_q)`, `k = W_k h (+ b_k)`, `v = W_v h (+ b_v)`; each bias only if the tensor exists.
3. **NORM RoPE** on `q` (per head) and on `k` (per kv head) at position `t`: pair `i` is `(2i, 2i+1)`, angle `t * base^(-2i/head_dim)`,
   `(a, b) -> (a cos - b sin, a sin + b cos)`. No norm on `q` or `k`. `v` is not rotated.
4. Causal attention over the cache including this token: `softmax(q k^T / sqrt(head_dim)) v`, GQA mapping `h -> h / (n_head/n_head_kv)`.
   No gate, softcap or sliding window. (`kq_scale` is `1/sqrt(n_embd_head)`; `f_attention_scale` is not read for `llama`.)
5. `a = W_o (attention output)`; `y = a + x`.
6. `g = RMSNorm(y; ffn_norm, eps)`.
7. `p = softmax(W_router g)` over all experts; select the `expert_used_count` largest `p` (ties: lower index, U1); the weights
   are `w_i = p_{sel_i} / sum_j p_{sel_j}` (**renormalised**, the sum clamped below by `6.1035e-5` as in llama.cpp, never reached here).
   `r = sum_i w_i SwiGLU_{e_i}(g)` with `SwiGLU_e(g) = W_down,e (silu(W_gate,e g) * (W_up,e g))`, widths `n_ff`.
8. `x' = r + y` (residual 2). There is no shared expert.

After the last layer: `z = RMSNorm(x; output_norm, eps)`, logits `= W_out z`, `W_out` = `output.weight` or, if absent, the token table.
`RMSNorm(x; w) = x / sqrt(mean(x^2) + eps) * w`; the mean is accumulated in f64 (as in `ops.rs`).

## Requirements

- **S17d-R001 Hyperparameters and architecture resolution:** the keys and defaults of the table load; a missing required key is an error
  naming it; the validation rules reject zero, inconsistent or non-finite values with an error naming the field. `general.architecture = llama`
  with `llama.expert_count > 0` resolves to `Arch::Mixtral`; without it (absent or 0) `Arch::from_gguf` returns `ArchError::DenseLlama` and
  `Mixtral::load` returns an error saying "dense llama not supported yet". Nothing is loaded as Mixtral by fallback.
- **S17d-R002 Tensor map:** every required tensor of the table is bound with its dims; a missing required tensor is an error naming it; a
  wrong shape is an error naming the tensor and both dim lists. Each QKV bias is optional on its own. A file without `output.weight` runs with
  the token table as the output head (the tied fallback, measured against the reference).
- **S17d-R003 Unsupported features are refused:** the list above (fused QKV, the output bias, QK-norm, RoPE factors and tensors, shared expert,
  `.scale` tensors, the MoE gate-up fused tensor, the router bias), array-valued `feed_forward_length` / `head_count` /
  `expert_used_count`, `expert_weights_norm = false`, a non-zero `expert_weights_scale`, a gating function other than softmax. Each gives an
  `Unsupported` or `Hparam` error naming the item, never a silent approximation. Rope scaling is accepted
  when configured (the keys are read and resolved under [S20](S20-rope-scaling.md)); an unknown scaling type name is still refused.
- **S17d-R004 Forward equals the reference:** the logits of every position of a tiny random model (biases, untied output and tied output)
  match an independent f64 implementation of the graph above within `1e-4 * (1 + |want|)` (`tests/mixtral_reference.rs`, two seeds). Measured
  worst relative error 1.5e-6 (seed 91), 1.3e-6 (seed 3), 2.7e-6 (tied).
- **S17d-R005 Chunk invariance:** `forward_batch` (last row) and `forward_batch_all` (every row) are bit-identical to feeding the same tokens one
  by one with `forward`, for every partition of the sequence into chunks.
- **S17d-R006 Checkpoint and restore:** restoring a checkpoint and replaying the same tokens gives bit-identical logits; a rejected token (bad id)
  and an empty chunk leave the state unchanged.
- **S17d-R007 KV formats:** every `KvFormat` (F32, F16, Int8, Q4, K8V4) runs the graph with finite logits, is deterministic and is chunk-invariant.
  The size of the error versus F32 is not measured here (unverified).
- **S17d-R008 Quantised weights:** Q8_0 matrices and expert stacks run the same graph, with ggml's Q8_0 activation rule (the
  activation of every Q8_0 product is quantised to 32-blocks, `strata_engine::quant::quantize_q8_0`). Three checks. (a) Kernel: one Q8_0
  matvec (attention matrix, expert matrix) is within 1% of its largest output of the f64 dot product of the dequantised weights (measured
  0.3-0.5%). (b) Oracle: the full quantised model agrees with llama.cpp on the same bytes (`testdata/oracle/mixtral_synth_q8_f32.txt`, seed 55):
  logits within 1e-4 absolute, top-1 equal at every position, and the routed experts and their weights equal llama.cpp's at every layer and
  position (`testdata/oracle/mixtral_synth_q8_routes.txt`). Measured: 4.8e-7 maximum logit difference, 27 of 27 routing decisions equal,
  weights within 3e-7. (c) f64 reference: the full quantised model stays within 10% of the largest logit of an f64 reference of the dequantised
  weights that applies the same Q8_0 activation rule (`q8_0_activation` in `tests/mixtral_reference.rs`), with greedy flips only inside the
  margin. Measured 5.6e-8 with the rule; 27% without it (U6). Holds for the committed synthetic (seed 55) and, in a sweep not committed, for
  the seeds 1-12 (7 distinct models: `seed | 1` pairs them): every Q8_0 position within 1e-6 of llama.cpp.
- **S17d-R009 Renormalised router:** the selected experts' weights are the softmax probabilities divided by their sum. Checked against an
  f64 expectation computed from the raw tensors (tests/mixtral.rs), and the unnormalised variant differs by more than 1e-3, so the flag is not ignored.
- **S17d-R010 Server:** `serve` (CPU engine) loads a Mixtral file and generates greedy tokens equal to the engine's own greedy loop; `--mtp` is
  refused with a message naming the architecture (`"llama"`); slot save/restore round-trips the attention-only state (slot kind 5);
  a dense llama is refused with the supported list (S17-R001, `crates/strata-server/tests/arch.rs`, existing test, unchanged).
- **S17d-R011 Oracle (llama.cpp):** logits of the synthetic model from `libllama` (CPU, F32 KV, flash attention off) agree with this engine
  within 1e-4 absolute, and the top-1 token agrees at every position (`tests/mixtral_oracle.rs`, fixture `testdata/oracle/mixtral_synth_f32.txt`).
  The same holds for the Q8_0 synthetic (seed 55, fixture `testdata/oracle/mixtral_synth_q8_f32.txt`) and its routing trace (R008(b)).
  Measured worst absolute difference 2.1e-6. Mutation checks (run and reverted): renormalisation off gives 865 mismatches; NEOX instead of NORM
  gives 774. The oracle sees both differences.
- **S17d-R013 Per-expert tensors:** the old llama.cpp Mixtral layout writes each routed expert as its own tensor,
  `blk.N.ffn_{gate,up,down}.E.weight` (`E = 0..n_expert`, dims `[cols, rows]`), instead of the stack `blk.N.ffn_*_exps.weight`.
  The loader takes this layout when `blk.0.ffn_gate.0.weight` is present (a file with both layouts is refused); each expert is a slice
  of the file (`ExpertSet` holds one slice per expert, no bytes are copied). A missing expert tensor is an error naming it.
  Checked (`tests/mixtral.rs`): a per-expert file (F32 and Q8_0, same bytes as the stacks, split at the expert boundaries) gives
  logits bit-identical to the stacked file token by token. Not checked against llama.cpp. The Vulkan engine takes
  this layout too (R014). See U16 for the real file.
- **S17d-R014 Per-expert tensors on the device:** `MixtralVk` takes both layouts of R013. An expert whose stack
  `blk.N.ffn_X_exps.weight` is absent is read from `blk.N.ffn_X.E.weight` (`strata_engine::mixtral::per_expert_name`), one
  2-D tensor, into the same pool slot.
- **S17d-R015 F16 router on the device:** `ffn_gate_inp.weight` may be F32 or F16. An F16 router is dequantised to f32 at
  upload, and the activation is rounded to F16 before the product, as the CPU engine (ggml) does.
- **S17d-R016 Q3_K on the device:** a Q3_K block is repacked at upload into a Q6_K block
  (`strata_gguf::q3_k_to_q6_k`) with bit-identical values: same `d`, scale `field - 32` as i8, quant `level + 32`. The
  device row takes 210 bytes per 256 values instead of 110.
- **S17d-R017 Q2_K on the device:** the k-quant matvec kernels (`kquant_matvec`, `kquant_matvec_t`) have kind 7, Q2_K, read
  from the stored 84-byte blocks. No other layout holds a Q2_K block exactly (Q6_K has no min, Q4_K has wider sub-blocks).
  Only `MixtralVk` prepares Q2_K and Q3_K this way; other engines' loaders are unchanged.
- **S17d-R018 Expert byte accounting:** the server counts per-expert tensors as routed experts
  (`strata_engine::mixtral::is_routed_expert_tensor`), not as fixed weights.
- **S17d-R012 NORM RoPE:** `rope::rope_text_interleaved` pairs `(2i, 2i+1)` with the angle of NEOX pair `i`. Unit tests (`strata_engine::rope`):
  position 0 is the identity; a hand-computed rotation; bit-identical to the NEOX rotation of the de-interleaved layout; elements beyond
  `n_rot` pass through. The NEOX path is unchanged (the existing bit tests pass).

## Test plan
- Synthetic tiny model (`strata-testkit` `tiny_mixtral_opts`, F32; Q8_0 variant for R008): 3 layers, `n_embd = 64`, `n_head = 4`,
  `n_head_kv = 2`, `head_dim = 16` (so `n_head * head_dim = n_embd`), 8 experts with 2 used, expert width 32 (`feed_forward_length`),
  vocabulary 96, QKV biases present, output untied, rope base 10000 over the full head.
- R001-R003, R005-R009: `crates/strata-engine/tests/mixtral.rs`.
- R004, R008(c), tied output: `crates/strata-engine/tests/mixtral_reference.rs` (f64 code, its own RMS, NORM RoPE, attention, router, SwiGLU;
  shares only the GGUF reader and the dequantiser with the engine; for Q8_0 weights it applies the Q8_0 activation rule).
- R008 (kernel): `tests/mixtral.rs::q8_matvec_is_close_to_the_f64_dot_product_of_the_dequantised_weights`.
- R010: `crates/strata-server/tests/mixtral.rs` (three tests); the dense-llama refusal is in `crates/strata-server/tests/arch.rs`.
- R011 and R008(b): `crates/strata-engine/tests/mixtral_oracle.rs` (committed llama.cpp output for F32 and Q8_0, and the Q8_0 routing trace;
  regeneration in `tools/oracle/README.md` sections 6 and 7).
- R012: unit tests in `crates/strata-engine/src/rope.rs`.
- R014-R018, without a GPU: `crates/strata-gguf/tests/repack.rs` (R016 bit equality; R017 a host mirror of the kernel's
  block indexing against the CPU kernel), `crates/strata-engine/tests/mixtral.rs` (R018 names; the device fixture
  `Cfg::mixtral_q2k` runs on the CPU, per-expert bit-identical to stacked).
- R014-R017, **written, not yet run** (need the `strata-vulkan` tests, and all but the first need the card):
  `weights.rs::mixtral_preparation_keeps_q2_k_repacks_q3_k_and_widens_an_f16_router` (device-free),
  `tests/kquant_matvec_t.rs` (kind 7), `mixtral.rs::synthetic_mixtral_q2k_*` (parity with the CPU engine, tolerance
  1e-3 unmeasured).
- R013: `crates/strata-engine/tests/mixtral.rs`: `the_per_expert_layout_gives_the_stacked_layouts_logits_bit_for_bit` (F32 and Q8_0),
  `the_per_expert_layout_is_bit_identical_through_the_batch_path`, `a_per_expert_layout_with_a_missing_expert_tensor_names_it` (a whole
  projection, then single experts), `a_file_with_both_layouts_is_refused_by_name`. Fixture: `MoeOpts::per_expert` in `strata-testkit`.

## Unverified items (honest list)
- **U1** ggml `argsort_top_k` tie order: this engine breaks ties by lower index (as S17b-U1). Not checked against ggml.
- **U2** `expert_weights_norm`: the reference never reads it and always renormalises (`norm_w = true`). This engine renormalises
  unconditionally and refuses a file that declares `false` (a deliberate refusal: the file would be run as a different model by its author's
  reading). A file with `true` or without the key runs the same.
- **U3** `expert_weights_scale` and `expert_gating_func`: the reference never reads them for `llama` (the router scale is 0, the gate is the
  softmax passed by the graph). This engine refuses a non-zero scale and a gating other than softmax, deliberately.
- **U4** `expert_feed_forward_length`: the reference reads the expert width from `feed_forward_length` for `llama` and ignores this key. This
  engine does the same; it refuses only the array form (`Keys::refuse_arrays`, a conservative extra refusal).
- **U5** `.scale` tensors (NVFP4-style per-tensor scales): loaded by the reference's generic pass; the graph multiplies by them (by reading of the
  `build_lora_mm` and `build_moe_ffn` scale arguments, not run). This engine refuses them. Not tested with a real file.
- **U6** The Q8_0 activation rule is part of the function: ggml (and this engine, `quantize_q8_0`) quantises the
  activation of every Q8_0 product first, so an f64 reference that multiplies the dequantised weights by unquantised
  activations differs by 27% of the largest logit here (8.5% on `qwen3moe`, 7.5% on `qwen2moe`). Such a reference is only
  a check of F32 weights, or of Q8_0 weights with the rule applied. An activation flip (one int8 value rounded the other
  way because the upstream f32 value differs by float-summation order) can move a logit by ~1e-3 of its scale (S17c U12).
- **U7** One real file checked: Mixtral-8x7B-Instruct-v0.1 Q2_K (mradermacher's conversion, recorded with `ffn_*_exps.weight` layout;
  see U16 for the file on disk now) with `tests/mixtral_real_oracle.rs` (ignored): five prompt tokens, all 32,000 logits per row, top-1 equal on every
  token, worst relative error 5.685e-2 = 0.32x the file's own float-order floor (1.804e-1). Conversions with the
  pre-2024 3-D expert layout (`blk.N.ffn_gate.weight`, e.g. TheBloke's) do not load, here or in the reference fork (the CPU engine reads
  only the stacks and the per-expert tensors, R013). The
  SPM tokenizer is implemented (S02-R025..R045) and served through `strata-server/tests/spm_mixtral.rs` on a synthetic
  model; a real Mixtral file has not been served through the server. Stop and turn tokens come from the metadata
  (S02-R020..R024).
- **U8** Non-square attention (`head_count * head_dim != embedding_length`): the code and the f64 reference handle it as the reference does, but no
  test exercises it. Unverified.
- **U9** The default RoPE base 10000 is the fork's default. Real Mixtral files carry a larger base (1e6 in the public files, from memory, not
  checked on this machine). The base is read from the file when present.
- **U10** `attn_output.bias`: the reference loads it and applies it. This engine refuses it (not implemented; no real Mixtral file needs it).
- **U11** Rope scaling: `rope.scaling.type = "linear"` with factor 1 is a no-op in the reference; this engine reads the keys
  under [S20](S20-rope-scaling.md) (`none` stays the bit-identical trained rotation).
- **U12** `rope_freqs.weight` (llama3-style frequency factors): refused. The reference applies it when present.
- **U13** Performance: the per-token path is the reference (same style as `qwen3moe`); no speed claim.
- **U14** `ffn_gate_exps.weight` is `TENSOR_NOT_REQUIRED` in the reference; a file with fused `ffn_gate_up_exps` (and no `ffn_gate_exps`) is
  refused here as a missing tensor, and that case is named explicitly in R003.
- **U15** llama.cpp's default configuration (F16 KV, flash attention on) is not compared (as S17c-U11).
- **U16** The real file `Mixtral-8x7B-Instruct-v0.1.Q2_K.gguf` on disk (mtime 2026-12-29) has the per-expert layout (`blk.N.ffn_{gate,up,down}.E.weight`,
  256 of each). U7's stacked layout was recorded in commit 3fe19c18 (2026-11-01); the file was probably replaced on 2026-12-29, but
  this is not checked. Vulkan's notes and ADR 0065 already say the file on disk is per-expert and refused. Consequence: `tests/mixtral_real_oracle.rs`
  (which reads this path) was not run against the current file, and its layout assumption is unverified. On 2027-01-02 the CPU CLI loaded the file with the per-expert loader (R013) and generated 3 greedy tokens for the prompt
  "The capital of France is" (`generate --n 3`, prompt tokens `[1, 415, 5565, 302, 4843, 349]`, output "Paris and it", 5.0 s to the first
  token, 2.1 tok/s after). That is a load-and-answer check only: no logits compared with llama.cpp, and `mixtral_real_oracle.rs` was not run.

## Vulkan engine
`MixtralVk` (`strata-vulkan/src/mixtral.rs`): the same graph with the experts in a resizable pool (ADR 0063), f32 KV only, 64-token prompt
chunks, the CPU engine's slot kind 5; a file with rope scaling is refused. It takes both expert layouts, an F16 router,
Q2_K and Q3_K (R014-R017). Parity with the CPU engine on F32/Q8_0 synthetic files was tested before R014-R017. **The real
Q2_K file has not been loaded on the card, and the R014-R017 device code is compiled but not run.** From the file's tensor
sizes (not measured): the routed experts are about 14.8 GB, so the pool cannot hold them all under the 13.5 GB cap, and
the Q3_K repack makes the 32 output projections about 210 MB larger on the card than in the file, which the server's
load estimate does not count (its fixed allowance is 2.5 GB). See [vulkan-engines.md](../research/vulkan-engines.md).
