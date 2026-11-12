# 0031: gpt-oss routing and expert activation on the device (fast mode only)

Status: accepted (autonomous run after ADR 0030; the user asked to work through the open list).

## Context
ADR 0025 keeps the stateful core, the routing, `swiglu_oai` and the weighted sum of `gpt-oss` on the host so that every logit is
bit-identical to the CPU engine. A decode token cost three device syncs per layer (qkv readback, router logits readback, gate/up
readback) plus the host attention. Measured on gpt-oss-20b MXFP4 (12288 MiB cap, all 24 layers resident): device layers
14.6 ms per token at 64 context (host attention 3.4 ms of it, the rest launch and sync latency around 8 ms of kernels), about 700 kernel
launches per token, kernel time about 7.6 ms. After the native MXFP4 kernels (S11-R015) the experts were no longer the limit.

## Decision
In fast mode only (`Hip::fast_matvec`, the server default; `STRATA_HIP_EXACT=1` keeps ADR 0025's path untouched) and when the model's
`expert_weights_scale` is 0 or 1:
- the router runs on the device: bias add, then `router_rows` (softmax over all experts, top-k, renormalise). Softmax over the top-k logits
  equals the renormalised full softmax up to float rounding; the selected set is the same unless two logits tie to float precision.
- `swiglu_oai` with the experts' gate and up biases is one kernel (`k_swiglu_oai_ids`, the device `expf`), reading the selected expert ids on
  the device; the gate/up/down matrices and the combine stay as before.
- `Mat::wants_q8_0_matvec` / `wants_q8_0_ids` skip the Q8_0 activation quantisation that the native kernels do not read.
One device sync per layer remains (the attention core is still the CPU engine's).

## Consequences
Tolerance given up: the logits are no longer bit-identical (synthetic gpt-oss, F32 and MXFP4 experts, 40 tokens: worst 4e-6 of scale; real
gpt-oss-20b greedy text coherent and close to exact mode, not identical). Decode at 64 context 62.6 to 76.8 tok/s; at 544 context 38 to 44:
the host attention (scalar `fmaf` for bit-exactness, grows with context) now dominates.

## What would invalidate this
A model with `expert_weights_scale` other than 0 or 1 (falls back to the host path); a measured quality loss on a real benchmark.

## Not done
The device attention (sink softmax, sliding window, YaRN rope, device KV cache with the slot save/restore, S24) which would remove the last
sync and the context-dependent host cost; the chunked prefill still routes and activates on the host.

## Measurements behind the "next" list (one run each, RX 9070 XT, 12288 MiB cap)
- Launch overhead is not the limit: a standalone `hipcc` benchmark of 1000 tiny dependent kernels gives 2.86 us per eager launch and 2.39 us
  per graph node, so HIP graphs would save little. Per-kernel dispatch latency is a GPU-side floor of about 2.5 us; only fewer kernels (fusion)
  lower it. Qwen3-Coder-30B IQ2_XXS decode is about 1000 launches per token and 7 ms of kernel time against 12.7 ms wall; each candidate
  fusion (one Q8_1 quantisation shared by q/k/v and by gate/up, norm + quantise) removes 3-4 launches per layer, a few percent each.
- The host attention is O(context) per layer per token even before the dots: `GptOss::attend` rebuilds a dequantised K buffer and a
  transposed V buffer from the cache for every position each token. That is the 62 to 38 tok/s fall between 64 and 544 tokens of context.
  Cure: the device attention (above), or a persistent transposed mirror in the CPU engine (bit-identical, helps the CPU engine too).
- GLM-4.7-Flash (deepseek2, 47 layers, 15 tok/s) and DeepSeek-Coder-V2-Lite (27 layers, 28 tok/s) cost about 1.3 ms per layer: the same
  host-core limit (S24), not expert placement.

