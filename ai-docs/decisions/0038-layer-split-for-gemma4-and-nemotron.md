# 0038: Layer split for the gemma4 and nemotron_h_moe HIP engines

Status: accepted (user: "layer-split engine approved: go ahead"). Supersedes the "refused by `plan_fit`" outcome of ADR 0035 for these two.

## Context
ADR 0035 built whole-model device engines for gemma4 and nemotron_h_moe that could only run on the synthetic fixtures: the real files (16.9 GB and
24.6 GB) do not fit the 15.5 GB card, `plan_fit` refused them and `--device auto` fell back to the CPU engine.

## Decision
`HipGemma4::load_split` and `HipNemotron::load_split` (and `plan_split`, as `deepseek2` has) put the largest leading prefix of layers that fits the
budget (weights, KV, scratch; the head counted only when every layer fits) on the device. Per token the device runs its layers, the hidden vector comes
back (`n_embd` floats), and the CPU engine's `forward_layers` runs the remaining layers and `head` (including gemma4's soft-cap) against a host
`SeqState` for those layers. A prompt token without logits still runs the host layers (their state must advance). Slot state merges the device
layers' KV / Mamba state with the host layers' into one CPU-format `SeqState`; `install_slot_state` splits it again; `kv_usage` reports both sides.
`load` is `load_split` with every layer. The server arms use `plan_split`.
The sink attention kernel (`k_attention_sink`) now takes head sizes up to 512 (the real gemma4's full-attention layers use 512; the split and tiled
kernels stay at 256 and are not used for it).

## Consequences
Fast mode, token by token, not bit-identical to the CPU engine. **Synthetic:** `a_split_model_runs_the_leading_layers_on_the_device_and_the_rest_on_the_cpu_engine`
for both (S24-R027): every split `1..=n_layer` within 2.1e-3 (gemma4, binary16 GELU) / 1.9e-7 (nemotron) of scale, prefill, slot round trip, reset.
**Real files (12288 MiB cap, 128-token prompt, 32 generated, 1 rep, same machine):**
- Gemma 4 26B-A4B UD-Q4_K_M: 23 of 30 layers on the device; decode 17.7 tok/s (CPU engine 8.0), prefill 18.3 (10.2); a 64-token greedy chat is identical to the CPU engine's.
- Nemotron-3-Nano 30B-A3B Q4_K_M: 29 of 52 layers on the device; decode 11.5 (CPU 6.2), prefill 9.0 (6.5); 64-token chat identical.
The tail layers, their weights (paged from disk) and the CPU head set the speed, so the gain follows the share of layers on the device.

## What would invalidate this
A model whose first layers are the slow ones (the prefix is by position, not by cost); the per-token hidden-vector transfer dominating for very small
tails; per-layer embeddings or shared-KV Gemma variants (still refused by the CPU loader).

## Not done
A batched prompt path for either engine (token by token, also for the host tail); choosing the device layers by cost instead of as a prefix.
