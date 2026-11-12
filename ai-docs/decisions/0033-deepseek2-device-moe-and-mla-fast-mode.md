# 0033: deepseek2 routing, experts and MLA attention on the device (fast mode only)

Status: accepted (user: "go ahead one by one"; the deepseek2 sibling of ADR 0031/0032).

## Context
ADR 0025 kept the whole stateful core of `deepseek2` (rope, the latent cache, the attention) and the routing on the host, and ran each
routed expert as separate launches: about 1.3 ms per layer. GLM-4.7-Flash IQ2_M (47 layers) decoded at 15 tok/s on a card whose weight
reads allow several times that.

## Decision
In fast mode only (`STRATA_HIP_EXACT=1` and every case below that fails its condition keep ADR 0025's path untouched):
1. **Routing and experts.** A new kernel `k_route_ds2` is the engine's `route_from_logits` on the device (softmax or sigmoid gating, the
   selection bias for the choice only, the group filter, top-k by selection score with the lower index on ties, unbiased probabilities as
   weights, normalisation with the CPU's floor, the scale). The selected experts then run as expert-indexed launches
   (`matvec_slots`/`matvec_rows` with ids, the native kernels of ADR 0029) and `combine_pairs`, for decode and the prefill chunk.
2. **MLA attention** when the file has the split `attn_k_b`/`attn_v_b` (not the legacy `attn_kv_b`, which the CPU engine dequantises to f32),
   no V3.2 indexer, per-head matrices of a kind and width the native indexed launch runs (Q8_0 with 32-multiple columns qualifies), an f32
   unwindowed cache and scratch under 256 MiB: the latent norm and the interleaved-rotated rope key are written straight into the layer's
   device cache cell (`[cell][kl + rope]`, f32); `k_mla_q` splits the query and rotates its rope part with the host-made (cos, sin) table;
   the nope part is absorbed per head by `attn_k_b` as an expert-indexed launch (expert h reads row h); `k_mla_attn_part`/`k_mla_merge`
   attend over the latent cache with the cells split across blocks (128 per block, a local softmax each, merged with the running maximum);
   the weighted latent is expanded per head by `attn_v_b`. The prefill chunk does the same token by token.
3. Slot state, `truncate_to`, `kv_usage` handle the device cache: the slot file is the same host `SeqState` as before (device rows read
   back into the K store, or uploaded on install).

## Consequences
Not bit-identical to the CPU engine: wide synthetic variants (Q8_0 per-head matrices) within 3e-3 of scale (the Q8_1 activation rounding),
the others 1e-6; prefill, slot round trip and rollback checked by `the_device_mla_attention_prefills_saves_restores_and_rolls_back_like_the_cpu_engine`.
GLM-4.7-Flash UD-IQ2_M, 47 of 47 layers, 12288 MiB cap, one run each: decode 62 / 60 / 50 tok/s at 64 / 512 / 2048 prompt tokens (was 15 /
16 / not measured), prefill 133 / 122 / 112 (was 32). The greedy text of the chat prompt equals exact mode's.
DeepSeek-Coder-V2-Lite (legacy `attn_kv_b`) got step 1 only until the addendum below. The device latent cache is not counted by the VRAM planner.
An early version of the attention kernel (one block per head, a serial loop over cells) was latency-bound: 62 tok/s at 64 context fell to
18 at 2048; the split-cells version removed that.

## What would invalidate this
A quality loss from the parallel float order or the Q8_1 activations on a real benchmark; a model whose per-head matrices are a kind the
native indexed launch lacks (falls back to the host core).

## Not done
The legacy `attn_kv_b` layout, the V3.2 indexer, packed KV formats and the KV window on this path; prefill attention is per token.

## Addendum: the legacy unsplit `attn_kv_b` (S24-R022)
The device MLA attention now also runs files with the legacy `attn_kv_b.weight`: at load the tensor is split once (`Mat::legacy_kv_b`). The value half (`wv_b`) is the file's own blocks byte-copied per head (bit-identical to the CPU engine's view). The key half is stored transposed in that layout, so it is dequantised, transposed and **requantised to Q8_0** (needs `nope % 32 == 0` and a kind with an expert-indexed kernel for the value half); the CPU engine keeps that half in f32, so this half is not bit-identical (Q8_0 weight rounding, plus the device's quantised activation where the CPU engine's legacy path uses f32). Everything else is the existing device path (batched chunks included). Synthetic `legacy wide` fixture: 1.8e-2 of scale in fast mode (the fixture's random weights amplify; the `wide` split fixture is 2e-7), threshold 5e-2. **Real file (DeepSeek-Coder-V2-Lite Q4_K_M, 12288 MiB cap, 2 reps):** decode 32 to 127 / 118 tok/s at 64 / 512 prompt tokens, prefill 63 to 477 (64) and 707 (512) tok/s. Greedy 400-token chat: same text as the CPU engine for the first 681 characters, then one near-tie word differs and both continue coherently (not a longer identity check). `STRATA_HIP_EXACT=1` keeps the host core, bit-identical.
