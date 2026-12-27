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
`load` is `load_split` with every layer. The server arms used `plan_split` until the addendum below; it was removed on 2026-12-27, when only its
own test still called it (`plan_layers` for both engines is one function now, `strata-hip/src/whole_model.rs`).
The sink attention kernel (`k_attention_sink`) now takes head sizes up to 512 (the real gemma4's full-attention layers use 512; the split and tiled
kernels stay at 256 and are not used for it).

## Consequences
Fast mode, token by token, not bit-identical to the CPU engine. **Synthetic:** `a_split_model_runs_the_leading_layers_on_the_device_and_the_rest_on_the_cpu_engine`
for both (S24-R027): every split `1..=n_layer` within 2.1e-3 (gemma4, binary16 GELU) / 1.9e-7 (nemotron) of scale, prefill, slot round trip, reset.
**Real files (12288 MiB cap, 128-token prompt, 32 generated, 1 rep, same machine):**
- Gemma 4 26B-A4B UD-Q4_K_M: 23 of 30 layers on the device; decode 17.7 tok/s (CPU engine 8.0), prefill 18.3 (10.2); a 64-token greedy chat is identical to the CPU engine's.
- Nemotron-3-Nano 30B-A3B Q4_K_M: 29 of 52 layers on the device; decode 11.5 (CPU 6.2), prefill 9.0 (6.5); 64-token chat identical.
The tail layers, their weights (paged from disk) and the CPU head set the speed, so the gain follows the share of layers on the device.

## Addendum: the device layers chosen by cost, not as a prefix (same day, S24-R028)
`plan_layers` replaces the prefix in the server: the whole model when it fits, else the layers with the most bytes the CPU engine would read per token
per byte of video memory (everything of an attention, recurrent or dense block, but only `n_expert_used / n_expert` of the routed expert tensors),
until the budget is spent; `HipGemma4::load_masked` / `HipNemotron::load_masked` run any subset (the hidden vector crosses the bus where device and
host runs meet; `load_split` is the prefix mask). Test `an_arbitrary_set_of_device_layers_matches_the_cpu_engine` (several masks, prefill, slot
round trip, `plan_layers`). **Real files, same setup as above:** Nemotron-3-Nano 29 to 42 of 52 layers on the device (all Mamba and attention
blocks plus the routed-expert layers that fit, so only expert-heavy layers stay on the CPU): decode 11.5 to 17.5 tok/s (CPU 6.2), prefill 9.0 to 21.4;
64-token chat identical to the CPU engine. Gemma 4: unchanged at 23 of 30 layers, 17.8 tok/s (its layers are uniform, so there is nothing to gain).
**Batched prompt chunks** for the split engines, measured before deciding (Nemotron-3, 42 of 52 layers on the device, wall time per run of
layers over a 128-token prompt plus 8 generated tokens, device runs synchronised by a readback; temporary instrumentation, not committed): the
device runs took 1.05 s in total and the CPU tail 5.97 s, so **85% of the time is the host tail**. A batched prompt path for the *device* layers
could therefore save at most 15% of prefill, and only after a batched Mamba2 / attention / grouped-expert chunk path for Nemotron (granite and
lfm2 have one; gemma4 and nemotron do not) plus one for gemma4's two-branch MoE, for a gain inside the run-to-run spread (21 vs 17.5 tok/s
prefill vs decode). The lever is the other side: a batched CPU forward for these two architectures (the matrices of a chunk as `matmul`, the
routed experts grouped as `moe.rs` does for qwen3moe; the CPU engines for them feed prompts token by token today, so CPU prefill is no faster than
decode, 6.5 vs 6.2 tok/s on Nemotron). That is a CPU-engine feature with its own bit-identity obligations (batch equals token by token), larger
than this ADR, and would speed the CPU-only and the hybrid runs alike; built afterwards as ADR 0039 (it also fixed scalar legacy-quant kernels that were most of the CPU time): hybrid Nemotron prefill 21.4 to 50.3 tok/s, decode 17.5 to 29.0.

## What would invalidate this
A model whose first layers are the slow ones (the prefix is by position, not by cost); the per-token hidden-vector transfer dominating for very small
tails; per-layer embeddings or shared-KV Gemma variants (still refused by the CPU loader).

## Not done
A batched prompt path for either engine (85% of hybrid time is the token-by-token CPU tail; see the addendum: the candidate is a batched CPU forward for both architectures).
