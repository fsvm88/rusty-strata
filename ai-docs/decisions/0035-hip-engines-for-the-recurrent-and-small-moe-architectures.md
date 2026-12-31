# 0035: HIP engines for the architectures added in the model-expansion queue (lfm2moe first)

Status: **superseded by ADR 0061** (HIP backend retired 2026-12-31; these architectures now have Vulkan engines in
`research/vulkan-port-queue.md` items 12-16). Historical status: accepted (user: "work autonomously through the list of open items"; open item 3). Updated as each engine lands.

## Context
Q2..Q5 added `bailingmoe3`, `granitehybrid`, `nemotron_h`, `lfm2moe` and `gemma4` on the CPU engine only. The ones that fit this card whole run at
5 to 40 tok/s on the CPU engine. The pattern of ADRs 0031-0034 (fast mode only, whole model or leading layers on the device, native expert-indexed
launches, device routing) applies; each architecture needs its own mixer kernels.

## Decision
One HIP engine per architecture in `strata-hip`, fast mode only (the engine refuses `STRATA_HIP_EXACT`, a KV window, a KV format other than f32 and
routed expert kinds without a native expert-indexed kernel with `HipError::Unsupported`, so `--device auto` falls back to the CPU engine and
`--device hip` reports why), the model on the device as a whole (no layer split: `plan_fit` refuses a model that does not fit), token-by-token
prefill first (a batched prefill is a later step), tolerance against the CPU engine instead of bit identity, slot files in the CPU engine's format.

## lfm2moe (built)
`strata-hip/src/lfm2.rs` (`HipLfm2`): short-convolution layers (in-projection, `k_lfm2_conv` over a window of `l_cache - 1` values per channel,
out-projection), attention layers (the existing QK-norm + rope kernel, a device f32 KV cache, the sink-softmax attention kernel with -inf sinks), dense
leading FFNs, MoE FFNs through `k_route_ds2` (sigmoid or softmax gating, selection bias, normalised weights) and expert-indexed launches. No rollback
(recurrent state), as for `qwen35moe`. Synthetic fixture with Q8_0 experts (`tiny_lfm2moe_q8`): 3.6e-4 of scale against the CPU engine over 40 tokens,
a prefill, a slot round trip and a reset. LFM2.5-8B-A1B Q4_K_M, 24 of 24 layers on the device, 12288 MiB cap, one run: decode 254 tok/s (CPU engine
27), prefill 176 to 274 tok/s (token by token); chat text coherent, equal to the CPU engine's for about 35 tokens.

## granitehybrid (built)
`strata-hip/src/granite.rs` (`HipGranite`) and the Mamba2 device mixer `strata-hip/src/mamba2.rs` (shared with the next hybrid): `k_mamba2_conv`
(causal depthwise convolution over the window, bias, SiLU), `k_mamba2_scan` (the selective state update, one thread per (head, dim), the
`silu(z) * (y + x * D)` gate), `k_group_rms_norm`; attention layers with the model's interleaved rope over `n_rot` values (when it rotates) and its own
score scale (`k_attention_sink` gained an `attn_scale` argument, 0 meaning `1/sqrt(hd)`); the residual scale as `axpy`s, the logit scale on the host;
softmax-gated MoE (`k_route_ds2`, normalised) plus the optional shared expert. Synthetic Q8_0-expert fixture (`tiny_granitehybrid_q8`): 1.2e-6 of
scale against the CPU engine over 40 tokens, a prefill, a slot round trip and a reset. Granite-4.0-H-Tiny Q4_K_M, 40 of 40 layers on the device,
12288 MiB cap, one run: decode 123 tok/s (CPU engine 27), prefill 103 to 127 tok/s (token by token); 64-token chat text identical to the CPU engine's.

## bailingmoe3 (built)
`strata-hip/src/bailing.rs` (`HipBailing`) and `mla.rs` (the device MLA decode step of ADR 0033 with explicit dimensions, a compact copy of
`deepseek2.rs`'s that could be consolidated): Kimi Delta Attention layers (three projections, the Mamba2 convolution kernel at offset 0 for the
`[q | k | v]` convolution with SiLU, `k_kda_step`: block per head and one thread per state row, L2-normalised q and k, the per-key-channel decay
`bound * sigmoid((g + dt_b) * a)`, the delta-rule update; `k_kda_out`: per-head RMS norm times `sigmoid(og)`), MLA layers with the per-head output gate
(`k_head_sigmoid_gate`), the MoE with expert groups through `k_route_ds2` plus the shared expert. Synthetic fixture (`tiny_bailingmoe3_q8`: a 32-wide nope
part, Q8_0 per-head matrices and experts): 5e-3 of scale against the CPU engine over 40 tokens, a prefill, a slot round trip and a reset. Ling-3.0-tiny
Q4_K_M, 24 of 24 layers on the device, 12288 MiB cap: decode 127 tok/s (CPU engine 37), prefill 118 to 133 tok/s (token by token); chat text
coherent and equal to the CPU engine's opening.

## Batched prompt paths (built, same day)
Each engine has a chunk path of up to 256 rows (`chunk.rs`: row-batched matvecs through the fp16 GEMM, `GroupBufs` for the grouped routed experts
of ADR 0034) when every matrix has a row-batched fast kernel and the routed experts qualify; otherwise (and for a single token) the token-by-token
step runs. The recurrent mixers stay sequential on the device inside a chunk (short convolution, Mamba2 convolution + scan + norm, KDA convolution +
step + output, one launch each per token); the attention layers use `attention_sink` in pieces of 16 rows; `bailingmoe3`'s MLA uses the batched
`mla_rows` of ADR 0034 with grouped per-head launches (`mla.rs`). Prefill (one real file each, 12288 MiB cap, 2 reps, 512 and 2048 tokens): LFM2.5-8B
176-274 to 920-1150 tok/s, Granite-4.0-H-Tiny 103-127 to 380-460, Ling-3.0-tiny 118-133 to 890-980; decode and chat text unchanged. The synthetic tests
assert the batched path is on for their 30-token prefill and compare the continuation with the CPU engine and with a slot round trip.
Bug found on the way: the recurrent state buffers (convolution windows, Mamba2 and KDA state) were not zeroed at load (device allocations are not
zeroed); an engine started clean only by luck. All three engines now start with `dirty: true`, which zeroes the state before the first token.

## nemotron_h_moe (built, synthetic only)
`strata-hip/src/nemotron.rs` (`HipNemotron`): one block per layer behind a pre-norm and a residual: the shared device Mamba2 mixer, attention (as
granite), a dense squared-ReLU FFN, or the sigmoid-routed MoE (bias, optional normalisation and scale, optional latent down/up projections, gate-less
squared-ReLU experts via `k_relu_sq`, a shared squared-ReLU expert). Token by token. Synthetic Q8_0-expert fixture (`tiny_nemotron_h_q8`): 1.8e-7 of
scale against the CPU engine over 40 tokens, a prefill, a slot round trip and a reset. **Not run on a real file:** the 24.6 GB Nemotron-3-Nano file needs
about 23.6 GB of video memory against 14.8 GB available here, so `plan_fit` refuses it (`--device hip` says so; `auto` uses the CPU engine); the latent
projections and the dense-FFN blocks are not exercised by the fixture either. Treat it as untested against real weights until it has run on a larger card.

## gemma4 (built, synthetic only)
`strata-hip/src/gemma4.rs` (`HipGemma4`): sliding-window and full attention layers with their own head widths and KV head counts (per-layer `Kv`, window through the sink kernel's `n_swa`, score scale 1.0), weighted per-head RMS norms on q and k and an unweighted one on v (the raw key projection on layers without `attn_v`), NEOX rope from a host-made (cos, sin) table per token (`k_rope_neox_tab`; the full layers fold in `rope_freqs`), a dense GELU MLP (`k_gelu_mul`, ggml's binary16-rounded GELU) and, with experts, the parallel softmax-routed branch (router input norm with `scale / sqrt(e)` as weights, `route_ds2` softmax, fused or separate gate/up experts with `k_gelu_mul_fused`, per-expert down factor folded into the weights by `k_scale_wts`), post norms, residual and `k_scale_all` for the layer output scale; soft-cap on the host. Token by token. Synthetic Q8_0-expert fixture (`tiny_gemma4_q8`, both fused and separate gate/up, a layer without a value projection): 2.2e-3 of scale against the CPU engine over 40 tokens (the GELU's binary16 rounding), a prefill, a slot round trip and a reset. **Not run on a real file:** the 16.9 GB Gemma 4 file needs more than the 14.8 GB available here, so `plan_fit` refuses it (`auto` uses the CPU engine); per-layer embeddings and shared KV layers stay refused by the CPU loader. Treat it as untested against real weights until it has run on a larger card.


**Update (ADR 0038):** both engines now split by layer (`load_split`), so the real gemma4 and nemotron_h_moe files run on this card as a device prefix plus a CPU tail (checked: identical greedy text to the CPU engine, 2x decode); the "not run on a real file" caveats above are superseded for the split path (the latent projections and dense-FFN blocks of nemotron are exercised by the real file).

## Not done
`gemma4` (16.9 GB, does not fit this card; no layer-split engine exists) and `qwen4exp` prompt chunks (hyper-connections, per-layer embeddings and the indexer
all run at the chunk size; the only real file is 68 GB). Both need either a bigger card or a layer-split engine to be checked on a real file.
