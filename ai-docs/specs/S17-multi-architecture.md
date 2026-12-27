# S17: Multi-architecture strategy ("any MoE")

Status: **implemented in part; reviewed**. **13/13** requirement ids have tests. Built: the arch registry (R001/R003), the shared blocks (R002, passes 1-3: norms/RoPE, MoE, hyper-connections, the attention arm and the chunk delta-net arm), per-arch conformance for `qwen35moe`, `qwen4exp`, `qwen3moe`, `qwen2moe` and Mixtral (R004), and the draft-head report (R006, wired). Pass 6 built the `LayerPlan` description (`layer_plan.rs`, one accessor per model, checked against the fixtures' tensors); pass 7 made the per-token and chunked layer loops of `qwen3moe`, `qwen2moe` and `mixtral` run over that plan (see "R002 status (pass 7)"). Not built: the `LayerPlan`-as-data genericity R002 asks for as the end state (pass 8 moved the `qwen35moe` and `qwen4exp` loops onto the plan too, so every model's loops read it; the drivers still take each model's closures for the parts that differ), and the other architectures on R004's list (deepseek2/3, ...) which are demand-driven, not required for parity with the upstream engine's shipped set. **Update:** built since: `gpt-oss` ([S17e](S17e-gptoss.md)), the DeepSeek family ([S17f](S17f-deepseek2.md) to [S17i](S17i-deepseek41.md)), dense `qwen3`/`qwen35`, `bailingmoe3`, `granitehybrid`, `nemotron_h_moe`, `lfm2moe` and `gemma4` (R008-R013), and `nemochonk` ([S26](S26-nemochonk.md)).

## Purpose
Support more than `qwen4exp` without turning the engine into a pile of special cases, and pick the order in which architectures arrive.

## Sources studied
`third_party/llama.cpp/src/models/` (156 files; MoE-relevant names listed below), `qwen35moe.cpp` (741 lines, skimmed: standard per-layer RMS norms + `output_norm`, no hyper-connections/indexer/PLE, same DeltaNet/rope/shared-expert structure as `qwen4exp`), `qwen4exp.cpp`, headers of two local GGUFs (`strata-eval/baseline`).

## Facts
- Local test models: `Qwen3.6-35B-A3B-UD-IQ2_M.gguf` (11.5 GB, arch `qwen35moe`, 40 layers, d=2048, 256 experts/8 used, expert FFN 512, 30 recurrent + 10 attention layers, 16 heads/2 kv, same tokenizer (`qwen35` pre, 248,320 tokens), same IMRoPE sections) fits RAM; `Qwen3.8-35B-A3B-Distill-Q6_K.gguf` is **truncated (515 MB)**, unusable.
- `qwen35moe` ⊂ `qwen4exp` in structure: qwen4exp = qwen35moe with (a) hyper-connections replacing pre/post norms, (b) QSA sparse attention on attention layers, (c) PLE n-gram embedding on one layer, (d) 512 experts/10 used.
- MoE-capable archs in the llama.cpp fork (candidates, in rough popularity order): qwen3moe, qwen2moe, qwen3next, qwen35moe, qwen3vlmoe (text part), mixtral (llama arch + experts), deepseek2/3/32/4 (MLA attention), gpt-oss (`openai-moe`), olmoe, granitemoe, phimoe, glm4-moe, minimax-m2/m3, hunyuan-moe, ernie4-5-moe, bailingmoe/2/3, dots1, kimi-linear, lfm2moe, grovemoe, nemotron-h-moe, exaone-moe, step35, afmoe, cohere2moe, smallthinker. Not triaged individually.

## Requirements
- **S17-R001 Arch registry:** `general.architecture` string → `ArchSpec { hparams_loader, tensor_map, graph_builder, tokenizer_pre, chat_template_hints }`. Unknown architecture ⇒ clear error listing supported ones (no silent fallback).
- **S17-R002 Shared building blocks** (**partly**: three blocks are shared by both models and tested, the attention arm (one token and chunk) and the chunk delta-net arm are shared since pass 3, the ungated attention arm of `qwen3moe`/`qwen2moe`/`mixtral` since pass 4, the query/key rope is also used by the MTP draft layer and the QSA indexer, the MoE router and expert pieces are single-sourced; the per-token delta-net arm since pass 5; the other pieces are per model or not started, see the status below) (each specified once, tested once, reused): `rms_norm`, `rope(kind: normal|neox|mrope|imrope, yarn params)`, `attention(gqa, qk_norm, gate, sliding_window? Sinks?)`, `mla` (later), `gated_delta_net`, `moe(router: softmax|sigmoid|sqrt_softplus, bias, groups, norm_topk, scale; experts: swiglu|…; shared expert (+gate))`, `hyper_connection`, `qsa_indexer`, `ple`, `ffn_dense`. An architecture = a list of layer kinds wired from these blocks by data (`LayerPlan`), not bespoke code, as far as possible.
- **S17-R003 Tensor naming/shape contract** per arch derived from the fork's `load_arch_tensors` (as done in S04 for qwen4exp), with validation: missing required tensor ⇒ error naming it; shape mismatch ⇒ error; unexpected extra tensors ⇒ warning. **Partly implemented:** missing-tensor/shape errors and `Hparams::validate` (zero/inconsistent hyperparameters are errors, not panics; qwen35moe and qwen4exp; extra-tensor warning not done).
- **S17-R003a nextn block:** a `qwen35moe` file whose `nextn_predict_layers` is `n` and whose `blk.{block_count-n}.nextn.eh_proj.weight` exists has a trunk of `block_count - n` layers; the nextn block is neither bound as a layer nor run. Without the tensor the count is ignored (llama.cpp's rule). Tests: `tests/qwen35moe_nextn.rs`.
- **S17-R008 Dense FFN families `qwen3` and `qwen35`** (queue item Q1, built, CPU engine only): `general.architecture = "qwen3"` (Qwen3-4B..32B) and `"qwen35"` (Qwen3.5-9B and the like) are the dense siblings of `qwen3moe` and `qwen35moe`: the same attention (QK-norm, NEOX rope; for `qwen35` the gated delta net and the gated attention) with `down(silu(gate x) * up x)` (`ffn_gate`, `ffn_up`, `ffn_down`, width `feed_forward_length`) in every layer instead of the routed experts, no router and no shared expert. They load through the same types (`Qwen3Moe` with `Qwen3Ffn::{Routed, Dense}`, `Qwen35Moe` with a per-layer `LayerFfn::{Moe, Dense}`), so every CPU path, slot files and the prefix cache work unchanged; `Arch::Qwen3` and `Arch::Qwen35` are separate registry entries. `LayerPlan`'s `Ffn` gained `dense`. A model with `expert_count = 0` and a dense width is a dense model; with neither it is the usual named error. **The HIP engine runs both (Q1b, below); the wgpu engine refuses both by name** (`--device auto` tries HIP first, then falls back to the CPU engine). Dense `llama` stays refused (ADR 0008). **Evidence:** synthetic F32 and Q8_0 models against llama.cpp (`tests/qwen3_dense_oracle.rs`, `tests/qwen35_dense_oracle.rs`; fixtures `testdata/oracle/qwen3_dense_synth_*.txt` and `qwen35_dense_synth_*.txt`): `qwen3` F32 worst 2.4e-6, Q8_0 bit-identical (0), `qwen35` F32 7.3e-6, Q8_0 4.8e-7 (tolerance 1e-4); chunk read bit-identical to token by token, plan and refusals in `tests/dense_ffn.rs`; real files against llama.cpp (five tokens, the `moe_real_oracle`/`qwen3moe_real_oracle` method): Qwen3-4B-Instruct-2507 Q4_K_M worst relative error 4.231e-2 = 0.86x the file's noise floor (4.933e-2), top-1 4/5 (the miss is a near-tie: llama.cpp's own gap is 0.024), CPU decode 14.6 tok/s; Qwen3.5-9B Q4_K_M worst 3.054e-2 = 0.95x the floor (3.211e-2), top-1 5/5, CPU decode 7.6 tok/s. Not checked: other dense sizes, long contexts, chat templates, speculation. **HIP device path (Q1b):** a dense layer runs as a one-expert layer of the existing device models: the router is an all-zero F32 matrix made on the device (`Mat::zeros_f32`), the one expert is the layer's plain `ffn_gate`/`ffn_up`/`ffn_down` (always resident, outside the expert budget), `n_expert = n_expert_used = 1` so the router kernel returns expert 0 with weight 1.0; the `qwen3` family goes through `HipMoe` (`MoeFamily::Qwen3`, `MoeHp::dense`), `qwen35` through `HipQwen35` (`Hp35::dense`, `Moe35::dense`; the shared expert is skipped, its matrices are one-row stubs). Expert offload (`device.expert_cache_mib`) and per-expert placement (`device.expert_profile`) are refused for a dense model by name (nothing to offload); layer splits with a CPU tail work. Hadamard-folded files (Ternary Bonsai) stay on the CPU engine: the server refuses `--device hip` for them by name (the device has no input transform). **Evidence:** synthetic dense models against the CPU engine on the device (`strata-hip/tests/qwen3moe_hip.rs`, `recurrent_seq_hip.rs`): worst difference 0 for `qwen3` (Q8_0, whole model) and for `qwen35` (whole model and a CPU tail from layer 1); real Qwen3-4B-Instruct-2507 Q4_K_M through the server (`--device hip`, 12288 MiB cap): all 36 layers on the device, the 92-token greedy answer is character-identical to the CPU engine's, about 60 tok/s including prefill (one run, 19-token prompt; CPU 14.6), a 617-token prompt answers sensibly, and an 8-of-36-layer split (1400 MiB cap) gives the identical text; real Qwen3.5-9B Q4_K_M: 32 of 32 layers on the device, the 78-token greedy answer is identical to the CPU engine's, about 24 tok/s including prefill (one run; CPU 7.6), a 7-of-32 split (2500 MiB cap) is identical too. Single short prompts each; no logit-level comparison on the real files, no long-context or sampling runs, no wgpu path.
- **S17-R009 Hadamard-folded weights** (`prism.hadamard.*` metadata; Ternary Bonsai; queue item Q6, built, CPU engine, dense `qwen35` only): a folded weight is `W_f = W * D * H` (+1/-1 signs `D` per input width, normalised blockwise Sylvester-Walsh-Hadamard `H` of `block_size` 1024), so `W x = W_f (H (D x))`: the engine applies `D` then `H` to the input of every weight listed in `prism.hadamard.weight_names`, before the activation is quantised for the weight's kernel (`Matrix::with_input_transform`); an embedding table listed in `inverse_weight_names` is stored latent and each looked-up row becomes `D (H z)` (`with_row_transform`); `gdn_v_grouped` makes the input of `ssm_out` be permuted from `[hd, nk, rep]` to `[hd, rep, nk]` (first index fastest) before `D` and `H`; `tied_output` (version 2) applies both on the tied table. Everything is in `strata-engine/src/hadamard.rs` (a fast butterfly, not the reference's dense matrix product, so values differ from it at rounding level; the reference's K/V rotations of the attention cache are neutral and not implemented). Malformed or unknown metadata (version, transform, axis, sign mode, a block size that is not a power of two, sign values other than +1/-1, a width without a sign vector) is a named error; `Arch::from_gguf` refuses a folded file of any family but `qwen35` (`ArchError::HadamardFolded`), and `qwen35moe` refuses folded experts. **Evidence:** a synthetic dense `qwen35` folded offline reproduces the unfolded logits (worst relative difference below 2e-4) and a flipped declared sign changes them by over 1e-2 (`tests/hadamard_fold.rs`); butterfly equals the dense matrix, signs-then-H order and the head permutation (unit tests); real Ternary-Bonsai-2-27B against PrismML's llama.cpp fork (CPU build, five tokens, the `moe_real_oracle` method): `Q2_0` worst relative error 7.504e-3 = 1.15x the file's noise floor (6.528e-3), `PQ2_0` 8.322e-3 = 0.89x (9.383e-3), `PTQ1_0` 6.545e-3 = 0.99x (6.580e-3); top-1 identical at all five positions in all three. CPU decode: `Q2_0` 2.7 tok/s, `PQ2_0` 2.95, `PTQ1_0` 0.86. Not checked: the vision tower (mmproj, ADR 0023), long contexts, the `Ternary-Bonsai-27B` (v1) and `dspark` files, text quality, the chat template and reasoning behaviour, folded `qwen3` dense or MoE families. **Device path (ADR 0045, HIP only):** `HipQwen35` runs a folded dense `qwen35` with the transform as a device kernel bit-identical to the CPU one (`hadamard_tests`), out-of-place because `ssm_alpha`/`ssm_beta` are unfolded F32 and read the raw normed activation, the embedding rows mapped back on the host, `PQ2_0`/`PTQ1_0` native kernels (S01-R033), a fused decode lane for up to eight rows (`STRATA_BONSAI_LANE=0` off) and the fp16 GEMM for prefill; the device quantises activations to Q8_1 (the CPU uses Q8_K for `PQ2_0` rows of 256), so device and CPU agree to quantisation noise, not bit for bit. Real Ternary-Bonsai-2.5-27B, all three packings: greedy text equal to the CPU engine on three prompts. wgpu refuses folded files by name. Numbers and limits: `research/bonsai-2-5-hip.md`.
- **S17-R010 `bailingmoe3` (Ling-3.0)** (queue item Q2, built, CPU engine only, `strata-engine/src/bailingmoe3.rs`): a hybrid stack. Layers whose `attention.head_count_kv` entry is 0 are **Kimi Delta Attention** layers: three projections (`attn_q`, `attn_k`, `attn_v`, width `n_head * kda.head_dim`) each through its own depthwise causal convolution (`ssm_conv1d_{q,k,v}`, kernel `ssm.conv_kernel`, SiLU; the three are concatenated into one convolution state, reusing `deltanet::conv_step`), L2-normalised query and key, the log decay of every key channel `g = kda.gate_lower_bound * sigmoid((f_a x + dt_b) * a_head)` (`ssm_f_a`, `ssm_dt.bias`, `ssm_a`), `beta = sigmoid(ssm_beta x)`, the delta rule with the decay applied per key channel (`deltanet::kda_step`: `S[:, i] *= exp(g[i])`, `d = (v - S k) beta`, `S += d k^T`, `out = S q / sqrt(dk)`), a per-head RMS norm (`ssm_norm`) times `sigmoid(ssm_g_a x)`, then `attn_output`; the others are **absorbed MLA** (query latent `attn_q_a`/`attn_q_a_norm`/`attn_q_b`, latent KV `attn_kv_a_mqa`/`attn_kv_a_norm`, per-head `attn_k_b` and `attn_v_b`, NORM-paired rope on the rotated parts, scale `1/sqrt(key_length_mla)`) with a per-head sigmoid output gate (`attn_gate`). The FFN is dense for the first `leading_dense_block_count` layers and otherwise a DeepSeek-style MoE (sigmoid or softmax gating, `exp_probs_b` selection bias, `expert_group_count`/`expert_group_used_count` group selection, weights normalised and scaled by `expert_weights_scale`) plus one shared expert. State: `LayerState::Linear` for the delta layers and `LayerState::Attn` (rows of latent plus rotated key, no value side) for the MLA ones; slot files `Slot::encode_bailingmoe3`/`into_bailingmoe3`. The next-token-prediction block (`nextn_predict_layers`, MTP) is not run. A batch is run token by token. **Evidence:** a synthetic model (`tests/bailingmoe3_synth_oracle.rs`, fixture `testdata/oracle/bailingmoe3_synth_f32.txt`): worst difference from llama.cpp 1.16e-4 against a measured model sensitivity of 7.7e-5 for a 1e-7 nudge (tolerance 2e-4; routing margins large; three mutations die); the real Ling-3.0-tiny Q4_K_M file against llama.cpp (five tokens, `moe_real_oracle`): top-1 identical at all five positions, worst relative error 7.465e-2 = 0.37x the file's noise floor (1.999e-1); through the server with the file's chat template it answers a factual question correctly; CPU decode 38.5 tok/s, prefill 46 tok/s (8 threads, short prompt). Device paths refuse it by name. Not checked: long contexts, the 124B variant, speculation, tool calls, other quants.
- **S17-R011 Mamba2 hybrids: `granitehybrid` and `nemotron_h_moe`** (queue item Q3, built, CPU engine only; `strata-engine/src/{mamba2,granitehybrid,nemotron_h}.rs`): the **Mamba2 mixer** (`mamba2.rs`, shared): one input projection (`ssm_in`) gives `z`, the convolution input `xBC` (`d_inner + 2 * n_group * d_state` channels) and `dt` (one per head); a depthwise causal convolution with bias and SiLU (window state like the delta-net layers'); the selective state update per head with a scalar decay `dA = exp(softplus(dt + ssm_dt.bias) * ssm_a)`, `S = S * dA + B * (x * softplus(..))`, `y = S. C` (B and C shared by the heads of a group); `y = silu(z) * (y + x * ssm_d)`, a grouped RMS norm (`ssm_norm`) when the layer has it, `ssm_out`. State: a `LinearState` (window and `[head][dim][state]`). **`granitehybrid`** (IBM Granite 4.0-H): layers with `attention.head_count_kv` 0 are Mamba2, the others grouped-query attention (no rope unless `rope.scaling.finetuned` is true or absent; score scale `attention.scale`, else `1/sqrt(head_dim)`); each layer is mixer, then a softmax-routed MoE (weights renormalised, `expert_weights_scale` when set) plus a shared expert, or a dense SwiGLU; `embedding_scale` on the embedding, `residual_scale` on each block output before it joins the residual, the logits divided by `logit_scale`. **`nemotron_h_moe`** (Nemotron-3-Nano): single-purpose blocks, each `x + block(rms_norm(x))`: Mamba2 (kv heads 0, no `feed_forward_length`), attention (kv heads, no rope unless asked), or FFN (`feed_forward_length` > 0): with experts an MoE (sigmoid routing, `exp_probs_b` selection bias, weights normalised and scaled, up/down experts with squared ReLU and no gate, an optional latent projection `ffn_latent_down`/`up` around the experts, a squared-ReLU shared expert), without experts a dense squared-ReLU FFN. Per-layer `head_count_kv` and `feed_forward_length` arrays mark the kinds; expert groups, attention biases and per-layer key/value head counts are refused by name; a next-token-prediction block (`nextn_predict_layers`) is not run. A batch is run token by token; slot files `Slot::encode_granitehybrid`/`encode_nemotron_h` and their `into_*`. **Evidence:** synthetic models against llama.cpp (`tests/hybrid_synth_oracle.rs`, fixtures `testdata/oracle/{granitehybrid,nemotron_h}_synth_f32.txt`): worst difference 7.5e-7 (Granite) and 3.8e-6 (Nemotron), tolerance 1e-4, mutation checked; real files against llama.cpp (five tokens, `moe_real_oracle`): Granite-4.0-H-Tiny Q4_K_M worst relative error 9.805e-2 = 0.33x the file's noise floor (2.948e-1), top-1 identical at four positions and a near tie inside the bound at the fifth, CPU decode 27.5 tok/s; Nemotron-3-Nano-30B-A3B Q4_K_M worst 2.168e-1 = 0.79x (2.738e-1), the same pattern, CPU decode 5.2 tok/s (warm cache, 24.6 GB file, 8 threads); both answer a factual question correctly through the server with their chat templates. Not checked: other sizes (Granite 4.0-H small/micro, Nemotron with a latent size), long contexts, the Mamba2 convolution/state at chunk boundaries (a batch is token by token), MTP, other quants; Nemotron's Q5_1 shared-expert tensors use the f32-activation path (not ggml bit-identical, S01-R030) and still land inside the noise floor. Device paths refuse both families by name.
- **S17-R012 `lfm2moe` (Liquid AI LFM2 MoE)** (queue item Q4, built, CPU engine only, `strata-engine/src/lfm2.rs`): layers whose `attention.head_count_kv` entry is 0 are **short-convolution** layers: `shortconv.in_proj` makes `b`, `c`, `x` (each `n_embd` wide), `b * x` goes through a depthwise causal convolution of width `shortconv.l_cache` (kernel `shortconv.conv`, `l_cache` taps per channel, no bias, no activation; the window holds the last `l_cache - 1` values of `b * x`), the result is multiplied by `c` and projected by `shortconv.out_proj`; the others are grouped-query attention with a per-head RMS norm of the query and key (`attn_q_norm`, `attn_k_norm`), NEOX rope over the whole head and score scale `1/sqrt(head_dim)`. Every layer is `x + mixer(attn_norm(x))` then `x + ffn(ffn_norm(x))`; the first `leading_dense_block_count` layers have a SwiGLU FFN, the rest a routed MoE (sigmoid or softmax gating, `exp_probs_b` selection bias, weights always renormalised, `expert_weights_scale` when set, no shared expert, no groups). The final norm is `token_embd_norm.weight`; the head ties to the embedding without `output.weight`. State: `LayerState::Linear` (window only) and `LayerState::Attn`; slot files `Slot::encode_lfm2`/`into_lfm2`. Not run: attention biases, per-layer key/value head counts, per-layer expert widths (refused by name), the colbert dense heads. **Evidence:** synthetic model against llama.cpp (`tests/hybrid_synth_oracle.rs`, fixture `testdata/oracle/lfm2moe_synth_f32.txt`): worst difference 3.8e-6 (tolerance 1e-4); real LFM2.5-8B-A1B Q4_K_M against llama.cpp (five tokens, `moe_real_oracle`): worst relative error 4.774e-1 = 0.59x the file's noise floor (8.140e-1; this file is very sensitive to float-order noise, so the real-file check is weak and the synthetic one carries the proof), top-1 identical at three positions and a near tie inside the bound at two; the `lfm2` pre-tokenizer alias matches llama.cpp on 416 cases of the real vocabulary (S02-R051); it answers a factual question correctly through the server with its chat template (S03-R014); CPU decode 34.1 tok/s, prefill 38.8 tok/s (8 threads). Device paths refuse it by name. Not checked: LFM2-24B, dense LFM2 (`lfm2`, a different architecture name), long contexts, other quants.
- **S17-R013 `gemma4` (Google Gemma 4 MoE, 26B-A4B)** (queue item Q5, built, CPU engine only, `strata-engine/src/gemma4.rs`): each layer is `x + post_attention_norm(attn(attn_norm(x)))` then a dense GELU MLP (`ffn_norm`, gate/up/down) and, on layers with `ffn_gate_inp.weight`, a routed branch next to it: `post_ffw_norm_1(mlp)` + `post_ffw_norm_2(moe)` where the experts read `pre_ffw_norm_2(attn_out)` and the router reads the *plain* RMS norm of `attn_out` scaled by `1/sqrt(n_embd)` and per channel by `ffn_gate_inp.scale` (softmax over all experts, top-k, renormalised, each expert's output multiplied by its `ffn_down_exps.scale` entry; fused `ffn_gate_up_exps` or separate gate/up); the sum goes through `post_ffw_norm`, is added to `attn_out`, and multiplied by `layer_output_scale`. Attention: per-layer head width (`key_length` full, `key_length_swa` sliding), per-layer KV head counts, per-head RMS norms of q and k with weights and of v **without** weights (v is the raw key projection when a layer has no `attn_v`), score scale **1.0** (no 1/sqrt(d)), NEOX rope (`rope.dimension_count` / `_swa`, base `freq_base` / `freq_base_swa`; the full layers divide the angles by `rope_freqs.weight`), sliding-window layers (pattern `attention.sliding_window_pattern`, window `attention.sliding_window`) see only the last `window` positions (`gqa_attend_window`). The embedding is scaled by `sqrt(n_embd)`, the head ties to the embedding, logits are soft-capped (`final_logit_softcapping`). GELU is ggml's CPU one **with its binary16 table rounding** (`ggml_vec_gelu_f32`, input and output rounded to binary16, zero below -10, identity above 10): the synthetic oracle showed a 5e-3 logit difference with a plain f32 GELU, so this is part of the contract. State: `LayerState::Attn` only; slot files `Slot::encode_gemma4`/`into_gemma4` (kind 14); rope scaling is the default only. Refused by name: per-layer embeddings (`embedding_length_per_layer_input > 0`, the E2B/E4B models), shared KV layers, per-layer feed-forward widths, value width different from key width. **Evidence:** synthetic model against llama.cpp (`tests/gemma4_synth_oracle.rs`, fixture `testdata/oracle/gemma4_synth_f32.txt`; nine tokens against a window of 4, fused and split expert tensors, a dense-only layer, a layer without `attn_v`): tolerance 1e-4, passes; mutation checks (no window, unweighted-v norm dropped, no down scale, no layer scale, rope factors on sliding layers, no softcap) each fail it by 0.45 to 8.0; real Gemma-4-26B-A4B-it UD-Q4_K_M (16.9 GB) against llama.cpp (five tokens, `moe_real_oracle`): worst relative error 0.80x the file's noise floor (4.1e-1; a noisy file, so the synthetic check carries the proof), top-1 identical at four positions and a near tie inside the bound at one; the server answers a factual question correctly with the file's chat template; CPU decode about 4.3 tok/s through the server on this machine (one 100-token run including prefill; a 16.9 GB file, 8 threads, not tuned). Device paths (wgpu, HIP) refuse it by name. Not checked: the larger 31B dense Gemma 4 (30+ layers with other shapes), the E2B/E4B models (per-layer embeddings, not built), vision, long contexts beyond the window, other quants. **Slot validation:** a `gemma4` slot with more layers than the model is a `Mismatch` (the per-layer width closure used to index past the model and panic), and a `nemotron_h_moe` slot with an empty KV cache for a real attention layer is refused instead of accepted as a feed-forward layer's state.
- **S17-R004 Order of arrival (decision, ADR 0004):** M0 synthetic tiny models for every block; M1 `qwen35moe` (real model: Qwen3.6-35B-A3B IQ2_M, on disk); M2 `qwen4exp` (target); M3 `qwen3moe`/`qwen2moe`/`mixtral` (plain attention + MoE, high user value, little new code); M4 `deepseek2/3` (MLA) and `gpt-oss`; then by demand. Each new arch requires: a spec delta (graph, tensors, hparams), op-level and model-level oracle vectors, and a GGUF fixture (real small model or synthetic). **Status (synthetic only):** model-level oracle against llama.cpp (CPU, F32 K/V, flash attention off, 9 positions, 96-token synthetic vocabulary, fixtures with provenance in `testdata/oracle/`) for `qwen35moe` (`tests/qwen35moe_synth_oracle.rs`) and for `qwen4exp`, dense and with a PLE block (`tests/qwen4exp_synth_oracle.rs`), tolerance 1e-4 absolute and top-1 agreement at every position: met on the committed fixtures (worst 3.1e-5 for qwen35moe, 1.9e-6 for qwen4exp dense and PLE). Met for imrope sections `1,1,1,1` as well since the S04-R021 fix: the two reproductions are no longer `#[ignore]`d; before the fix they differed by 1.58e-3 (qwen35moe) and 4.3e-4 (qwen4exp). The real-file layer tests (`qwen35moe_oracle.rs`, `qwen4exp_oracle.rs`) were not run in this session. No numbered S04 requirement covers the model-level oracle; the tests are tagged `covers S17-R004` (and `S04-R070` for the qwen4exp logits).
- **S17-R005 Tokenizers:Partly implemented:** the registry (S02-R016) accepts `gpt2` with `pre` `qwen35`, `qwen2`, `llama-bpe` (and the listed aliases); `Tokenizer::from_gguf` rejects any other `model` or `pre` with a typed error naming it and listing the supported names (tests: `strata-tok/tests/registry.rs`; server load error: `strata-server/tests/tokenizer_pre_error.rs`). Not started: SPM (`model=llama`, Mixtral-style) and any other `pre` (deepseek, gpt-oss, ...). Spec text: registry by `tokenizer.ggml.model` + `pre`: `gpt2/qwen35`, `gpt2/qwen2`, `gpt2/llama-bpe` (S02); then other `pre` values, then SPM/`llama` (Mixtral). Chat templates are data (S03) — no per-arch code except probe-able capabilities.
- **S17-R006 MTP / speculative** only where the GGUF carries a draft head; otherwise prompt-lookup drafting only. `strata_engine::mtp::draft_head_report(main, sibling)` reports a head when a `qwen4exp` GGUF has `mtp.*` tensors (embedded) or a sibling file has architecture `qwen4exp-mtp`; a qwen35moe model, or a qwen4exp model with neither, reports none. **Implemented and wired.** `MtpWeights::bind` accepts a `qwen4exp-mtp` file or a `qwen4exp` model carrying the tensors; the CPU engine records the report at load (`Loaded::mtp_embedded`) and, with drafting on (`spec_draft`/`--lookup-draft` > 0) and no `--mtp`, opens the model file again as its own draft source (S06-R016); `CpuEngine::with_mtp` accepts a head-carrying file (the main file itself counts) and refuses a file without a head with a message naming both accepted forms; a non-qwen4exp model is still refused by name. Tests: `strata-engine/tests/draft_head.rs` (the four detection cases plus **bit for bit** the same proposal and cache for a drafter bound to the embedded file and to the sibling file built from the same streams, with a different-seed control), `strata-server/tests/mtp.rs` (the embedded head drafts without `--mtp`, the text equals the plain run, drafting off leaves it unused; `--mtp <the head-carrying main file>` is accepted; a qwen4exp file without `mtp.*` is refused naming them). Limits: `launch --plan` still reports the `--mtp` flag rather than the auto-detected head (the plan does not open the model); the device engines refuse MTP entirely (S19); synthetic fixtures only (no real embedded-head file exists here).
- **S17-R007 Quant types** (**covered by tests**, `strata-engine/tests/quant_types.rs`: the 17 S01 types (Q2_K and Q3_K included) have spec geometry, zero-block dequant and product paths; other ids give `UnknownType` naming the id). Spec text: supported grow with the packs we meet (S01 list is the Swift set; Qwen3.6 IQ2_M uses Q4_K(12), Q5_K(13), Q6_K(14), IQ3_S? (18=IQ3_XXS), IQ2_XXS(16), IQ4_XS(23) per the tensor census of that file — S01 must add Q4_K, Q5_K, IQ3_XXS dequant + dots when M1 starts).

### R002 status (pass 1)

Inventory before the pass (tree at commit fd87cfe; `model.rs` 918 lines, `model4.rs` 1269 lines). Each duplicated arithmetic
region exists once in the one-token `forward` and once in the chunk `run_batch` of each model, so four copies per region.

- Gated attention prep (per token: query split into query and gate per head, query norm, key norm, RoPE on both):
  model.rs `forward` 824-851 and `run_batch` 632-656; model4.rs `forward` 734-761 and `run_batch` 1018-1042. Identical
  arithmetic. **Extracted** as `blocks::QkNormRope::apply`.
- Delta-net gates (`beta = sigmoid(beta_raw)`, `g = softplus(alpha + dt_bias) * a`): model.rs `forward` 763-770 (with trace
  calls), `run_batch` 579-585; model4.rs `forward` 693-698, `run_batch` 963-969. **Extracted** as `blocks::delta_gates`.
- Delta-net output (per-head RMS norm, then gating by an activation of z): model.rs `forward` 794-808 and `run_batch`
  596-607, both SiLU; model4.rs `forward` 704-717 and `run_batch` 981-992, both sigmoid. **Extracted** as
  `blocks::gated_head_norm` with `blocks::OutGate::{Silu, Sigmoid}`. This enum is the one difference between the two
  delta nets.
- Linear mixer arm as a whole (model.rs `forward` 737-812, `run_batch` 554-610; model4.rs `forward` 667-721,
  `run_batch` 938-995): **not extracted**. The projections are matvec in one and matmul in the other, the trace names
  differ (model.rs also traces `a_softplus` and the q/k/v pre-delta values; model4 traces neither), and the sequences
  interleave trace points. The arithmetic of the parts is shared; the glue stays per model.
- Attention arm as a whole (model.rs `forward` 813-870, `run_batch` 611-673; model4.rs `forward` 722-780, `run_batch`
  996-1067): **not extracted**. model4 calls `sparse_cells` (the QSA indexer, `qsa.rs`) between the prep and `attend`;
  model.rs does not.
- Residual adds and `ensure_finite` after each mixer and expert block: trivial, left in place.

Already shared before this pass (not counted): `moe::moe_forward` and `moe::moe_forward_batch` (both models call them);
`attention::attend` with `KvCache`/`KvStore` (KV append and readback, including the sparse selection argument);
`deltanet::conv_step` and `delta_step`; `ops::{rms_norm_weighted, silu, sigmoid, softplus}`; `rope::rope_text`; the
`LayerState` and `SeqState` kinds; loaders `model::{matrix, experts, f32_tensor, key_u, key_f}`.

Duplicated but deliberately not touched: the linear-mixer tensor binding (both `load`, `Mixer::Linear` at model.rs 414
and model4.rs 414), the MoE weight binding (model.rs 440-467, model4.rs 470-491), `new_state_with` (model.rs 486-496,
model4.rs 517-535), and `Hparams::validate` (model.rs 244-285) against `Hp4::validate` (model4.rs 50-93), which run the same
checks in a different order. The order decides which error is reported first, and `tests/hp4_validate.rs` depends on it.
Also outside the two models, the same q/k-norm-then-RoPE pattern appears in `mtp.rs` 600-640 (MTP draft layer, not covered
by the snapshot below) and in `qsa.rs` 116-117 and 142-144 (indexer); neither was touched in pass 1 (both done in pass 2, see below).

Status after pass 1:
- Shared and tested: `QkNormRope::apply`, `delta_gates`, `gated_head_norm`. Each is called from the one-token `forward` and
  the chunk `run_batch` of both models. Unit tests in `blocks.rs` (tag `covers S17-R002`) compare each with a closed-form
  f64 reference on seeded random inputs (tolerance 1e-4 for q and k, 1e-5 for gates and norms); the gate copy in
  `QkNormRope` is compared bit for bit.
- Behaviour evidence: the llama.cpp trace oracles (`tests/qwen35moe_oracle.rs`, `tests/qwen4exp_oracle.rs`) skip on this
  machine (no GGUF or dump environment), so they were not re-run. The evidence is a temporary bit-level snapshot over the
  synthetic fixtures, removed before commit: both models, KV F32 and F16, quantised and plain qwen35moe weights, plain,
  PLE and QSA qwen4exp. It hashed every per-token logit, every traced intermediate (name and values), greedy generation,
  and batched and chunked logits and residuals. All hashes were identical before and after the pass.
- Not shared: the linear and attention mixer arms, the hyper-connection residual streams (`hc_mix`, `hc_combine`, qwen4exp
  only), the PLE block (qwen4exp only), the QSA indexer (`qsa.rs`, qwen4exp only), the loaders, the validation functions,
  the state constructors and the layer enums.
- Not started from the R002 list: rope kinds other than text (neox, mrope, imrope, yarn), attention options
  (`sliding_window`, `sinks`), `mla`, router variants other than softmax and the router options (bias, groups, norm_topk,
  scale), `ffn_dense`. `ops::rms_norm` and `rms_norm_weighted` already exist as the shared norm.
- The pass stopped at three extractions by decision. Next candidates: the attention arm (needs the sparse-selection hook as an
  option) and the linear arm (needs a trace hook that both models can use).

### R002 status (pass 2)

Scope: the two follow-up items of pass 1 that could be done without moving the attention or linear arms. Rules as in pass 1: existing tests unmodified, float operation order unchanged, results bit-identical.

Changed:
- `blocks::norm_rope_heads` (new, `pub(crate)`): per-head RMS norm with a gain, then RoPE over the whole vector. It is the
  shared q/k-norm-then-RoPE step.
- `blocks::QkNormRope` is split into `query` (gated query: returns `q` and the raw gate) and `key` (returns `k`). `apply`
  is `query` plus `key`, so the two model call sites are unchanged.
- MTP draft layer (`mtp.rs`, previously 600-640): `kv()` now uses `QkNormRope::key` and `cell_body` uses
  `QkNormRope::query`, through one `MtpDrafter::qk()` that builds the block from the draft layer's weights. This is the
  MTP's use of the shared block, not a second copy.
- QSA indexer (`qsa.rs`): the query and the pooled key use `norm_rope_heads`. They do not use `QkNormRope` itself: the
  indexer query is a plain per-head vector with no interleaved gate, which does not match `QkNormRope`'s input layout.
- MoE (`moe.rs`): `moe_forward` and `moe_forward_batch` already were one function used by `model.rs`, `model4.rs` and
  `mtp.rs`. Pass 2 removed the copies inside `moe.rs`: the router (softmax, top-k, normalised weights) is one function
  `route_traced` used by `moe_forward`, `moe_forward_batch` and `route`; the routed expert SwiGLU is `routed_expert`
  (used by `moe_forward`, `expert_ffn_add`); the shared expert SwiGLU and its gate are `shared_part` (used by
  `moe_forward`, `shared_expert_add`). Trace calls stay in the callers' order.

Not shared (kept per model or per caller, deliberately):
- The MoE residual step and `ensure_finite` after it: `model.rs` adds `x = f + r`, `model4.rs` and `mtp.rs` use
  `hc_combine`. The trace names are also per model.
- The per-expert grouped matmul path of `moe_forward_batch` (batch only); it is not a copy of the one-token path.
- The MoE is not moved into `blocks.rs`: it already lives in `moe.rs` as one module, and moving it would only rename it.
- Everything listed under "Not shared" in pass 1 (linear and attention arms, hyper-connection streams, PLE, loaders,
  validation, state constructors, layer enums) is unchanged.

Evidence and limits:
- Bit-level snapshot, temporary (deleted before commit, not kept as a test): on the synthetic fixtures (qwen35moe plain and
  quantised; qwen4exp plain, PLE and QSA; the MTP draft file, default and zero-norms). The model cases ran with KV F32, F16
  and Int8. The MTP cases ran F32 only (`MtpDrafter::load` uses F32 and the main state is `new_state()`). It hashed
  per-token logits, every traced tensor (name and values), batched all-row logits, chunked (3 and 4) all-row and last-row
  logits and residuals, greedy generation of 8 tokens, and MTP cell outputs (in order, after `truncate`, and after
  `front`). 135 cases. The hashes were identical before and after this pass, and after `cargo fmt`.
- Sensitivity, one check only: a one-ulp-scale change in the MoE router normalisation (multiply by the reciprocal instead
  of dividing) changed 120 of the 135 hashes. The 15 unchanged are exactly the greedy-generation lines, since argmax
  absorbs the perturbation. This does not test the q/k or `norm_rope_heads` path, which was checked only by the
  equality above.
- The snapshot was not kept as a regression test: it stores no expected values, and its hashes depend on the platform's
  `exp`/`sin`/`cos`, so they are not shown to be identical across machines.
- The llama.cpp trace oracles (`tests/qwen35moe_oracle.rs`, `tests/qwen4exp_oracle.rs`) skip on this machine and were not
  re-run. The real-model QSA parity test was not run.
- `scripts/ci.sh` exits 0 on the working tree (uncommitted at the time of writing).

Still open after pass 2: the linear arm (needs a trace hook for model.rs's extra stages; the batched half is now shared,
see pass 3) and the per-token linear arm.

### R002 status (pass 3)

Scope: the two arms pass 1 and pass 2 stopped at. Rules as in pass 2: existing tests unmodified, float operation order
unchanged, results bit-identical.

Changed (`crates/strata-engine/src/blocks.rs`):
- `AttnWeights` + `blocks::attn_token`: the gated-attention arm of one token — the query/key/value projections, the
  query/key norm and RoPE, and `attend` — ending before the output projection, so each model keeps its own trace points
  (`model.rs` traces `attn_gated` between `attend` and `attn_output`; `model4.rs` traces only `attn_output`). The caller
  computes the QSA selection and passes it as `Option<&[usize]>`, which is how one function serves both models: the indexer
  and the key/value stores are independent, and `QkNormRope::apply_with` does not touch the cache, so the selection may run
  before the arm (`model4.rs` used to run it after the prep). `model4.rs`'s comment now states that.
- `AttnWeights` + `blocks::attn_batch`: the chunk form — the projections run once for the whole chunk, the per-row prep and
  attention stay in row order, and a `select` closure is called once per row before its attention (`model.rs` passes
  `|_, _, _| None`, `model4.rs` calls `sparse_cells` with `NoTrace`, exactly as before).
- `LinearWeights` + `blocks::linear_batch`: the chunk form of the delta net arm — the four projections run once for the
  chunk, the convolution/delta rule/gated head norm stay per row, the output projection runs once. `OutGate` is the only
  difference between the models (SiLU for `qwen35moe`, sigmoid for `qwen4exp`). Neither model traces inside the batched
  arm.

Not extracted, with the reason:
- **The per-token linear arm.** Its trace stage sets differ by design: `model.rs` emits `a_softplus` (the softplus stage
  that `delta_gates` folds into `g`) and the pre-delta q/k norms (`q_conv_predelta`, `k_conv_predelta`, `v_conv_predelta`),
  and the committed `qwen35moe` oracle trace fixtures carry them; `model4.rs` emits neither. A shared arm would need a flag
  whose only job is "one model traces more", which makes the arm harder to read than the ~12 lines of plumbing it removes.
  Its arithmetic is already shared (`delta_gates`, `conv_step`, `delta_step`, `gated_head_norm`).
- `qwen3moe`/`qwen2moe`/`mixtral` keep their own `attend_token`: their attention is ungated (`attention::attend_ungated`),
  uses `norm_rope_heads` directly rather than `QkNormRope`, and has no imrope sections.

Evidence and limits:
- Bit-level snapshot, temporary (deleted before commit): 41 hashes over `qwen35moe` in KV F32/F16/Int8, `qwen4exp` dense
  and PLE in F32/F16, and `qwen4exp` with QSA layers. Each case hashed the per-position logits (traced and untraced runs,
  which must agree), every traced tensor name and value, `forward_batch_all` and `forward_batch` rows, and an 8-token greedy
  generation. All 41 were identical before and after each of the three extractions, taken one arm at a time.
- `cargo test --workspace` exits 0 on the working tree (201 test binaries), `cargo clippy --workspace --all-targets
  -D warnings` and the `gpu`-feature server/CLI clippy are clean, `cargo fmt --check` is clean. `crates/strata-gpu`'s
  device tests still pass.
- The snapshot hashes depend on the platform's `exp`/`sin`/`cos` and were not kept as a regression test (same limitation as
  pass 2). The llama.cpp trace oracles and the real-file tests were not re-run for this pass; the shared code is exercised
  by the synthetic oracle tests and the device synthetic suites, which do run.

### R002 status (pass 4)

Scope: the ungated attention arm that pass 3 left in `qwen3moe`, `qwen2moe` and `mixtral` (their `attend_token`).

Changed (`crates/strata-engine/src/blocks.rs`): `UngatedQk` (the query/key prep: `Neox`, `Norm`, or `NormNeox` for
`qwen3moe`'s QK-norm before NEOX rope) and `blocks::attn_ungated_token`, which rotates the raw query and key, calls a
`trace` closure with them (only `qwen2moe` traces `Qcur`/`Kcur`), appends the key and value and calls `attend_ungated`.
The three models keep their projections and their `attend_token` wrappers, so the batched callers are unchanged.

Evidence: a temporary snapshot of the untraced per-token logits (3 seeds, F32 and Q8_0 weights, KV F32/F16/Int8, 8 tokens,
432 hashes over `qwen3moe`, `qwen2moe` and `mixtral`) was identical before and after the change. Not hashed: `qwen2moe`'s traced
`Qcur`/`Kcur` (it now goes through the closure) and the batched callers; those rest on the model suites only; the snapshot test was deleted, not kept (its
hashes depend on the platform's `exp`/`sin`/`cos`). The `qwen3moe`, `qwen2moe` and `mixtral` suites (oracle, reference and
real-file-gated tests included; the real-file ones skip here) pass, and clippy with `-D warnings` is clean.

The per-token linear arm was still per model after this pass; pass 5 shares it.

### R002 status (pass 5)

Scope: the per-token delta-net arm that pass 3 left per model (its trace stages differed: `qwen35moe` traces `a_softplus`
and the three pre-delta values, `qwen4exp` does not).

Changed (`crates/strata-engine/src/blocks.rs`): `LinearStage` (the stages, with the names `qwen35moe` has always traced
them under) and `blocks::linear_token`, which runs the four projections, the gates, the convolution, the delta rule and the
gated head norm, and calls `trace` with every stage in `qwen35moe`'s order. The trace-only stages are computed in the arm
(softplus of alpha plus dt_bias, and the L2-normed query/key slices) and passed to the callback; they do not feed the
arithmetic. `model.rs` traces every stage under its layer suffix with `OutGate::Silu`; `model4.rs` passes `OutGate::Sigmoid`
and drops the four stages it never traced, so its trace names are unchanged. This is the closure hook pass 3 said was
missing; it replaces the flag, so the arm does not need to know which model is tracing.

Cost, stated: the trace-only values are computed on every token, also when no tracer is attached (`qwen4exp` included): one
softplus per value head and one L2 norm over the query and key widths, a small fraction of the arm's projections. Not timed.

Evidence: a temporary bit-level snapshot over both models, KV F32/F16/Int8, two seeds, F32 and Q8_0 weights for `qwen35moe`
(`qwen4exp` F32 only, as its file is F32 in the fixture): 324 hashes of untraced per-token logits, traced per-token logits
and the whole traced stream (every name and value, in order, and the count), `forward_batch_all` and a two-chunk
`forward_batch` run. All 324 were identical before and after the change; the snapshot was deleted, not kept (its hashes
depend on the platform's `exp`/`sin`/`cos`). The `qwen35moe` and `qwen4exp` oracle, synthetic and QSA suites pass (the llama.cpp
trace oracles that need external files skip here, as before). Clippy with `-D warnings` is clean for `strata-engine`.

Still open after pass 6: the `LayerPlan`-as-data end state (R002's "as far as possible"; the description exists, the drivers do not use it yet); the other architectures on R004's list (blocked, see pass 6).

### R002 status (pass 6): LayerPlan step 1 (description only); R004 remaining architectures blocked

Scope: the `LayerPlan` end state R002 names. Stopped after step 1 by decision (see below). Behaviour-preserving only.

Built (new `src/layer_plan.rs`, pub, covers S17-R002): `LayerKind { mixer, residual, ffn, ple }`, `Mixer::{Linear { silu_out }, Attention { gated, qk_norm, bias, sparse }}`, `Residual::{Plain, HyperConnection}`, `Ffn { shared_expert, shared_gate }`, `LayerPlan { layers }`. Each model has a `layer_plan()` that reads its loaded structure: `qwen35moe` (`model.rs`), `qwen4exp` (`model4.rs`, sparse from the indexer weights, PLE from the layer's PLE block), `qwen3moe`, `qwen2moe` (bias from the loaded biases), `mixtral`. `tests/layer_plan.rs` checks every plan against the tensor names of the synthetic file it came from (attention from `attn_q.weight`, indexer and PLE and shared expert from their tensor names), for all five architectures and their fixtures (qwen4exp plain, PLE and QSA; qwen3moe, qwen2moe and mixtral F32 and Q8_0). The forward passes do not read the plan.

Not done, with the reason:
- **Driving the layer loops from the plan (step 2 of the plan).** The three attention-only models (`qwen3moe`, `qwen2moe`, `mixtral`) share the same norm, ungated attention, residual, norm, MoE skeleton, but differ in the MoE call (`moe_forward_routed` with a norm flag, `moe_forward_with` with a shared expert, `moe_forward_routed_with` with a route probe), in the QKV biases, and in the trace points and batched paths of each. A shared driver would take a closure for each of these; that is the plumbing the linear-arm decision in pass 3 declined, and the batched paths would need the same. Not started.
- **The `qwen35moe`/`qwen4exp` drivers** (step 3): their residual streams (plain vs hyper-connection) and trace sets differ, and the plan does not replace them.
- **R004's remaining architectures (deepseek2/3 MLA, gpt-oss)**: blocked *(unblocked by the maintainer's go-ahead: gpt-oss is built, S17e, ADR 0024; the sentence below records the state at pass 6)*. They are new numeric behaviour, not refactors: they need an MLA attention or a sink/SWA attention that does not exist here, a spec delta, op-level and model-level oracle vectors and a GGUF fixture (none exists in `testdata/oracle/`), and tokenizer `pre` values that S17-R005 does not support. Nothing to prove bit-identity against, and no real-model runs are allowed in this pass.

Evidence, bit-identity (the claim this pass rests on):
- A temporary snapshot harness (deleted from the tree, kept outside it) hashed, per case, the untraced per-token logits, the traced logits and the whole trace stream (names, values, count), `forward_batch_all`, two-chunk `forward_batch` runs (splits at 2 and 4), a single whole-prompt chunk, the qwen4exp residual streams, an 8-token greedy run, and the qwen4exp MTP drafter's cells before and after `truncate`. Cases: `qwen35moe` F32 and Q8_0; `qwen4exp` plain, PLE and QSA; `qwen3moe`, `qwen2moe`, `mixtral` F32 and Q8_0; KV F32, F16 and Int8; seeds 1 and 2. 592 lines. Two runs on the unchanged tree were identical (determinism). After the change the output was byte-identical (`cmp`).
- Sensitivity, one-ulp-scale perturbations (each reverted): the ungated attention output moved `qwen3moe`, `qwen2moe` and `mixtral` (30, 48, 42 lines) and no gated model; the gated attention output moved `qwen35moe` and `qwen4exp` (48, 144) and the MTP cells (4); the routed-MoE weights after the normalisation branch moved all five (the normalisation branch alone does not reach `qwen2moe`, which does not normalise its top-k weights); the delta-net convolution output moved `qwen35moe` and `qwen4exp` (48, 144). So every architecture's arithmetic is reached by at least one perturbation.
- The snapshot covers the one-token, traced, batched and chunked paths of all five models on synthetic files only; no real file was run. The traced streams include `qwen2moe`'s `Qcur`/`Kcur`. The hashes depend on the platform's `exp`/`sin`/`cos` and were not kept as a regression test (same limitation as passes 2-5).
- The pass adds code without touching any forward path, so the snapshot equality is the evidence that the forward passes did not change.

### R002 status (pass 7): the attention-only loops run over the LayerPlan (pass 6 step 2, three of five architectures)

Scope: the pass 6 "step 2" for `qwen3moe`, `qwen2moe` and `mixtral` only (the attention-only models, which share the norm,
ungated attention, residual and MoE skeleton). Behaviour-preserving. Four commits on the worktree branch: step 1 (untraced
per-token), step 2a (mixtral's route-probed loop), step 2b (qwen2moe's traced loop), step 3 (the chunked loops).

Built (`blocks.rs`): `AttnDims` (the sizes), `AttnLayer` (one layer's weights: norms, projections, optional biases), `attn_token_layers`
(per token; plan iteration, the norm, projections with biases, `attend`, output and residual, `ffn`, residual; the tracer
is a parameter and the trace points that qwen2moe emits are in the driver, each under `enabled()`), and `attn_batch_layers`
(the chunk: `matmul` projections over the chunk, attention row by row, per-row norms, a chunk `ffn`). Each model has
`layer_plan()` (unchanged, read per forward call), `attn_dims()` and `attn_layer()`; `forward_layers`, `forward_traced`
(`run_layers`) and `run_batch` call the drivers. The per-model closures keep what differs: the rope style (`attend_token`:
NormNeox for qwen3moe, Neox for qwen2moe, Norm for mixtral), the MoE call (routed with the norm flag, `moe_forward_with`
with the shared expert, routed with `NORM_TOPK`), the qwen2moe trace names of `Qcur`/`Kcur` and the shared-expert gate, and
mixtral's route probe. The drivers assert the plan kinds they implement (softmax attention, ungated, dense, plain residual,
no PLE); they do not gate the biases on `Mixer::Attention { bias }`: `add_bias` runs on each `Option` as before (a no-op on
`None`), so a plan and a file that disagreed about a bias could not change the arithmetic. The head (logits) and the
embedding stay per model. `layer_plan.rs`'s module doc says so.

Evidence (bit identity): the snapshot harness of pass 6 (592 lines: untraced per-token logits, traced logits and the full trace
stream, `forward_batch_all`, two-chunk and whole-prompt `forward_batch`, an 8-token greedy run; `qwen3moe`, `qwen2moe`,
`mixtral` F32 and Q8_0 weights, KV F32/F16/Int8, seeds 1 and 2; the other three architectures in the same file). The
baseline was recorded on the unchanged tree and was deterministic (two runs). After steps 1, 2a, 2b and 3 (and again after a
clippy-driven loop rewrite inside step 3) the output was byte-identical (`cmp`). One caveat: `cargo fmt -p` reformatted the
harness's copy in the worktree once (step 1), so that single comparison used the formatted copy; the later runs used the
original bytes again.
Gate after each commit: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and
`VK_ICD_FILENAMES=/dev/null STRATA_TEST_GPU=0 cargo test -q --workspace` (249 `test result: ok` lines, no failure). The
harness is not committed (its hashes depend on the platform's `exp`/`sin`/`cos`, as in passes 2-6).

Sensitivity (one-ulp perturbation, reverted each time, cmp-verified after the revert):
- In the per-token driver (`mixed[0]` +1 ulp after the attention residual, measured at step 1): 30 snapshot lines changed,
  the `step` lines of `qwen3moe`, `qwen2moe` and `mixtral` (F32 weights, all KV formats) and qwen2moe's
  `traced_logits_eq_untraced`, which was still on the old traced loop at that step. The `greedy` lines did not change (the
  argmax tokens absorbed the perturbation). After step 2b the qwen2moe `traced_logits` and `trace_stream` moved too (2b),
  and after step 2a mixtral's traced logits and trace stream did (2a).
- In the chunked driver (the same perturbation, batch-only, at step 3): 53 of the 72 `batch_all`/`chunk2`/`chunk4`/`chunk_all`
  lines of the three models with F32 weights moved (all 24 at F32 KV, 6 of 24 at F16 KV, which moved only `batch_all`, and
  23 of 24 at Int8 KV); no per-token `step` line moved, so the probe reached only the chunked loop. Which lines a one-ulp
  change reaches depends on the KV format's rounding; the F16 chunk lines did not move under this probe, and this pass did
  not investigate why.
- Q8_0 weights: one ulp in the driver does not move their lines (the int8 activation quantisation absorbs it). A larger
  probe (`mixed[0] *= 1.001`) moved 31 Q8_0 lines, so those paths are reached. The Q8_0 lines are sensitive only to larger
  perturbations, which is a property of the quantised dot product, not of the harness.

Not done, with the reason:
- The `qwen35moe` and `qwen4exp` loops (pass 6's step 3): not started in this pass (the task named three models). Their
  residual streams (hyper-connections, `qwen4exp`) and trace sets (`qwen35moe`'s stages) differ, and the pass 5 stage callback
  already shares their arms; the plan does not replace those loops yet.
- Caching the plan in the struct: not done. `layer_plan()` builds a small `Vec` of `LayerKind` (Copy) on each forward call,
  O(n_layer) per token. Not timed; expected to be negligible against the matvecs, but this is an assumption, not a measurement.
- The output head (`head`/the logits rows) is still written out in each model; the three copies are identical text, so
  sharing them would change nothing numerically and was left for a later pass.
- Nothing in this pass ran on a real file or on a GPU. The snapshot is synthetic only.

### R002 status (pass 8): the recurrent loops run over the LayerPlan; every model's plan is built once at load

Scope: pass 6's step 3 for `qwen35moe` and `qwen4exp` (the per-token and the chunked loops), and the plan cache that pass 7 left open, for all five models. Behaviour-preserving only; synthetic files only, no real model and no GPU. Five code commits on the worktree branch: the cache (step 1), `qwen35moe` per-token (step 2), `qwen35moe` chunked (step 3), `qwen4exp` per-token (step 4), `qwen4exp` chunked (step 5); then this doc.

Built (`blocks.rs`):
- `plain_token_layers` and `plain_batch_layers` (plain residuals, `qwen35moe`): the input norm, the model's mixer closure (its delta net or gated attention, which traces its own stages), the residual add, the post-mixer norm, the model's MoE closure, the FFN residual. The driver owns the trace points `attn_norm`, `attn_residual`, `attn_post_norm`, `ffn_out` and `l_out`.
- `hyper_token_layers` and `hyper_batch_layers` (hyper-connection streams, `qwen4exp`): the per-layer PLE hook where the plan has one, the attention-site read, the model's mixer closure, the check on the mixer output, the attention-site write, the FFN-site read, the MoE closure, the check on the expert output, the `ffn_out` trace, the FFN-site write, the `l_last` trace. The stream reads and writes go through a `HyperStreams` trait that `Qwen4Exp` implements (`hc_mix` and `hc_combine`).
- Each driver asserts the plan kinds it runs (a SiLU or sigmoid output gate, gated dense attention with QK-norm, no projection bias, the residual kind, PLE where present) and does not choose arithmetic from them. Each `layer_plan()` stays public and returns a clone of a field built once by `load` from the loaded layers (`build_plan`); the forward paths read the field. Nothing changes the layer list after load (`set_rope_scaling`, the MTP binding and the expert offload touch no layer kind; the checkpoint restore touches state only). The five models carry the field; the `layer_plan()` clone is for tests and the device code only.
- `ple_block` and `ple_for_layer` (`qwen4exp`) take the PLE history and the previous tokens instead of the whole sequence state, so the PLE hook can borrow the history while the driver borrows the layer states. The arithmetic is unchanged.

What the models still supply (closures or the stream trait), each with its own order: `qwen35moe` traces every delta-net stage and its attention output under the layer suffix; `qwen4exp` drops four delta-net stages from its trace, runs its QSA selection before the attention projections per token (inside the attention closure per row in the chunk), skips layer 0's PLE in the per-token loop (`embed` applies it, as before) and applies every planned PLE in the chunk loop (its own timing with the advancing `prev`). The finiteness labels differ on purpose: `qwen35moe` checks the residual sum as `attention output`, `qwen4exp` checks its raw mixer output as `mixer output`. The output heads and the embeddings stay per model (as in pass 7).

Not done, and why it is not blocked: the `LayerPlan`-as-data end state is only partly built. The plan now drives all five loops, but the drivers take the model's closures for everything that differs; a planned kind outside the drivers' set is refused by assertion, not dispatched by a generic interpreter. Making the plan choose the arithmetic would be a different pass (O1 in this spec: decide by benchmark). The other architectures on R004's list stay blocked (pass 6).

Evidence (bit identity): the snapshot harness of pass 6 (592 lines, kept outside the tree and not committed): untraced per-token logits, traced logits and the whole trace stream, `forward_batch_all`, two-chunk and whole-prompt `forward_batch`, the `qwen4exp` residual streams, an 8-token greedy run and the `qwen4exp` MTP drafter's cells before and after `truncate`; `qwen35moe` F32 and Q8_0, `qwen4exp` plain, PLE and QSA, and the three attention-only models; KV F32, F16 and Int8; seeds 1 and 2. The baseline was recorded twice before the first change (identical, cmp). After every step the output was byte-identical (cmp), each time after `cargo fmt`. Hashes depend on the platform's `exp`/`sin`/`cos`, so they are not a regression test (as in passes 2-7).

Sensitivity (one-ulp perturbation in the new driver, reverted, cmp-verified after each):
- step 2 (`plain_token_layers`, after the attention residual): 36 `qwen35moe` lines moved (`step`, `traced_logits`, `trace_stream` for F32 and Q8_0, all KV formats, both seeds); no batch or chunk line.
- step 3 (`plain_batch_layers`, after the chunk residual): 30 `qwen35moe` lines moved (`batch_all`, `chunk2`, `chunk4`, `chunk_all`; 6 of the 24 Q8_0 batch lines moved, so a one-ulp probe reaches the quantised path only partly, as in pass 7); no per-token line.
- step 4 (`hyper_token_layers`, after the mixer output): 54 `qwen4exp` lines moved (`step`, `traced_logits`, `trace_stream` for plain, PLE and QSA at every KV format and seed); no chunk, residual, greedy or MTP line.
- step 5 (`hyper_batch_layers`, after the chunk mixer output): the `qwen4exp` `batch_all`, `chunk2`, `chunk4`, `chunk_all` and `residuals` lines, and the MTP drafter's `cells` and `after_truncate` lines (its residuals come from the chunk path); no per-token `step` line.
- The QSA fixture's dense budget (`top_k + ratio - 1`, 8 plus the compress ratio minus one) is below the 17 positions the harness runs (9 prompt tokens and 8 greedy steps), so the sparse selection is reached; the QSA lines moved under the probe.

Gate after each commit: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `VK_ICD_FILENAMES=/dev/null STRATA_TEST_GPU=0 cargo test -q --workspace` (249 `test result: ok` lines, no failure). Three steps needed a fix before their gate passed: the first `cargo fmt` (formatting of the new closures, step 2), and clippy's `manual_is_multiple_of` on the new stream-width asserts (steps 4 and 5); each fix is in its commit and the snapshot was re-recorded after it.

Limits, stated plainly: no real model was run, so the real-file paths (`qwen35moe` on Qwen3.6, `qwen4exp` on the Swift pack) are untested by this pass; the harness covers the synthetic files only; the cache is structural (a field) and is covered by the existing `tests/layer_plan.rs` checks of each plan against its file's tensors, plus the snapshot.

## Test plan
Per-arch conformance: hparams parse golden; tensor-map validation (good and broken GGUFs, synthetic); graph build smoke; model-level oracle (llama.cpp-fork CPU build in scratch, same GGUF) top-1 agreement; sampling of `LayerPlan` property tests (shapes consistent for random valid hparams).

## Open questions
O1 How generic can `LayerPlan` get before it becomes an interpreter slower than hand-written graphs (decide by benchmark at M3). O2 Vision/audio towers: out of scope (S18 deferred). O3 Licensing of per-arch reference code: all references are MIT llama.cpp; keep attribution.

## Hardening

- gemma4 slot restore builds each layer's quantised KV rows with that layer's own width (`kv_row_width`); the SWA and full layers differ in head size, so one global width silently mis-scaled int8/q4/k8v4 caches after a restore. Covered for Int8, Q4 and K8V4 in `tests/hybrid_models.rs::gemma4_loads_batches_and_resumes_from_a_slot`.
- **Hostile hyperparameters are typed errors, never overflow panics:** every architecture checks the products and sums it multiplies before using them: `head_count * key_length` (`qwen2moe`, `qwen3moe`, `mixtral`, `gptoss`, `deepseek4`, `deepseek41`, `granitehybrid`, `nemotron_h`, `lfm2`, `qwen4exp`), the MLA per-head widths and the legacy `attn_kv_b` row count (`deepseek2`, `bailingmoe3`), the qwen4exp linear-attention state/window widths and hyper-connection counts, the qwen4exp PLE head count/history (a zero `ple.conv_kernel` used to underflow `new_state`, a huge `heads_per_ngram` overflowed at load, and a huge history asked for an unbounded allocation), the `deepseek41` two-level candidate span (`(top_k_blocks - 1) * block_size`), and the Mamba2 convolution/state widths. Each check has a regression case in the architecture's test file (`tests/qwen2moe.rs`, `qwen3moe.rs`, `mixtral.rs`, `gptoss.rs`, `deepseek2.rs`, `deepseek4.rs`, `deepseek41.rs`, `bailingmoe3.rs`, `hybrid_models.rs`, `synthetic4.rs`, `hp4_validate.rs`) or `src/mamba2.rs`; the error text names the product/sum and `overflows`.
