# ADR 0058: `nemochonk` on a device: matvec offload and expert store (planned as a HIP engine)

Status: accepted. Built: N0 and the interim stage I1, on Vulkan (`--device vulkan|auto`; the HIP form is retired,
ADR 0061). The whole-model device graph is built on Vulkan (S27-R040..R046), opt-in
and slower than the offload ([design](../research/nemochonk-device-graph.md)); the rest of N1-N7, including long prompt
passes (D8), is not. Spec: [S27](../specs/S27-nemochonk-hip.md).

## Context
The CPU engine decodes the Q4 file at 6.6-7.0 tok/s: a token reads about 5.2 GiB and the DRAM ceiling is about 50 GB/s.
Unlike Qwen4, the **non-expert** weights dominate a token (about 4.3 GiB against 0.87 GiB for 10 of 512 experts in each of
28 MoE blocks) and they fit the card. An expert is `up` + `down` MXFP4, 3,342,336 bytes, no gate; all experts are
44.6 GiB. The routed chain depends only on the pre-mixer shortcut read, so it can run beside the mixer. The model is
float-order sensitive (ADR 0057), so a device path within "tolerance" could not be told from a bug.

## Decision
A device path in the Qwen4 pattern, bit-identical to the CPU engine. The design (D1-D11, N0-N7) below is the plan; each
item says what exists.
- **D1** no layer split: non-experts, head, KV and GDP state on the device. *Built: dense Q8_0 matrices only (I1); state,
  attention, router and hyper-connections stay on the CPU.*
- **D2** per-expert placement in device memory. *Built as the expert store.*
- **D3** exact kernels first; placement must not change a bit; fast modes opt-in only. *Holds.*
- **D4** misses on the CPU pool beside the mixer. *Built (experts overlap the mixer).*
- **D5** VRAM governor with `device.vram_reserve_mib` (default 1,024). *Built as the store guard.* The indexer keys are
  always F32: at f16 the KV is 12 KiB a token.
- **D6** hit-rate adaptation and a learned profile. *Built: frequency-gated store, warm profile.*
- **D7** host tiers (pinned LRU). *Not built: misses read the mapped file.*
- **D8** prefill on the device with long passes. *Not built; prompts go in 32-token chunks.*
- **D9** decode speed pass. **D10** `auto` takes the device only if at least 1.5x the CPU's decode (it is 3-4x). *The speed gate is not built: `auto` takes the device when it loads (S27-R011).*
- **D11** order: N0 routing curve; N1 exact kernels; N2 whole-model forward; N3 cache; N4 overlap; N5 host tiers and
  governor; N6 prefill and adaptation; N7 selection and docs.

## N0 result: routing is skewed, so the cache is worth it
CPU engine, real file, 33 requests, 10,527 decode tokens; held-out = ranked on 16 requests, evaluated on 17.

| experts held | uniform | static, held out | built policy (replayed) |
|---|---|---|---|
| 1,000 | 7.0% | 26.4% | 44.5% |
| 1,880 | 13.1% | 39.3% | 58.0% |
| 2,900 | 20.2% | 51.2% | 68.4% |

The 82 most used experts of a block (16%) take 36-59% of its reads, and an equal per-block quota loses almost nothing,
so cross-block slot rebalancing is not built. Small constructed corpus, one run.

## Interim stage I1 (the path that exists)
`--device vulkan` serves the CPU engine's request path with a device offload (`strata-server/src/offload_device.rs`,
`strata-vulkan/src/offload.rs`, `experts.rs`). `auto` tries Vulkan, then the CPU engine, at every load (S27-R011).
- **Dense matrices** (393) on the card, repacked `Q8_0` blocks, about 4.5 GiB. Products sharing an activation are grouped;
  a chunk's activations (up to 32) go in one dispatch, four per invocation; an FFN with its activation is one submission
  (needs `shaderFloat64`). `ffn_latent_down` stays on the CPU.
- **Expert store** (S27-R018/R019), on a second logical device: `device.expert_cache_mib` unset takes the free memory
  beside the reserve and a 512 MiB margin, a number is a ceiling, 0 is off. Replacement is frequency-gated (margin 2,
  counts halved every 64 tokens). About 1,600 experts at 6,000 MiB; measured hit rates 53-60% in decode, and flat in speed
  from 4,000 MiB up.
- **Guard** (S27-R025): the whole store is one allocation. A request looks at free memory at most every 2 s and drops it
  below the reserve; it returns after 30 s with room, the wait doubling after failed allocations. With the guard, prompt
  passes are at most 64 tokens. One drop measured about 0.2 s after another program took memory and cost a quarter of the
  decode speed until the store was back.
- **CPU side:** chunked prompts (S27-R016), attention heads on a side pool, packed top-k selection (`best_cells`, ties to
  the lower cell, NaN loses), conversion of only the read rows of a non-f32 cache, draft rewind (S26-R010), prompt cache
  (4,096 MiB default; a snapshot is 20 KiB a token at f32 KV, so 1,024 held none past 50,000 tokens).
- **Sampling defaults** are the file's `general.sampling.*` (S13-R009). Greedy replies can loop: `clock_sixty` and
  `odd_pal_parts` did; with the file's values all seeds solved them, and llama.cpp follows the same loop greedily, so it
  is the model's behaviour.

## Q4 warm profile and residency policy
`device.expert_profile`, `expert_profile_save`, `expert_profile_save_every` (S27-R027): stable `(block, expert)` keys,
ranked preload into the store, atomic saves; a preloaded expert counts as one choice (larger counts kept other text's
experts out). **Opt-in and no default profile:** it shortens the first request after a load (about 6-12% on the request),
but its upload costs about 1 s of load, so with load counted it gains nothing on balance. Store period 64 and margin 2
beat 64/0 and 128/0 in paired runs.

## Measured (Vulkan, RX 9070 XT, store 6,000 MiB unless said, `f32` KV)
| Prompt length | prefill tok/s | decode tok/s | indexer scores, share of a token |
|---|---|---|---|
| 7,024 | 114.4 | 27.0 | 4-5% |
| 16,184 | 106.1 | 25.4 | 8-9% |
| 32,574 | 91.1 | 21.6 | 13% |
| 65,024 | 79.3 | 19.3 | 19-20% |

**Long context:** what grows is the CPU's scan of the indexer keys (measured before the packed selection, which gained
5% at 65,024). Decode at 64k is good to about 10% only. Short-context decode with the store size unset: about 36 tok/s.
128k and 256k were not run.

## Device state: ceiling (not built)
The estimates of this section predate the Vulkan device graph, which has the attention and GDP state on the card.
Moving GDP state and attention to the card was estimated to save 18-21% of a token at 7,024 tokens if the experts chain
does not lengthen, and nothing if every chain waits for the mixer. An injected-work experiment on HIP put it at 14-17%
(the 15% threshold), with the attention blocks' launch blocking behind queued work for a cause not found. Exactness would
need ported `expf`/`logf`, the CPU's dot orders, the indexer `LayerNorm` and score, and the attention value-sum order.
The user queued it behind prompts-on-the-card (D8), which needs the same blocks; neither was built (on HIP).

## MTP (not built)
Verifying three tokens costs 1.84-1.91 plain tokens (measured with injected drafts). With an unmeasured head, two drafts a
round come out between -17% and +29%; it needs a high acceptance and a cheap head. The head is a separate 3.5 GB file that
is not on this machine.

## Negative results (do not repeat)
- Rejected for no gain or a loss: router and `latent_down` as one CPU group, delta rule row by row, chunk sizes other than
  32, one shader workgroup per row, shader-side host memory, fence polling, keeping the card awake, `latent_up` or shared
  FFN on the CPU, sharing the latent quantisation or serial expert products, a second queue for the store, staging depth
  other than 4, `MXFP4` or `Q8_0` repacks, skipping `tanh` for negative inputs, one walk over indexer keys for several
  tokens, a four-query product call, a multi-token `MXFP4` CPU kernel.
- Admissions were staged on the CPU pool (two halves of four experts): +7-10% on cold prompts.

## Alternatives
More CPU work (cannot pass the DRAM ceiling); layer split (the dense bytes fit, so it strands VRAM); whole expert tensors
in VRAM (44.6 GiB); reading misses over PCIe (likely slower than the CPU pool, unmeasured); fast-mode kernels by default
(placement would change bits); porting llama.cpp kernels (must match our CPU bits); Q2 on the CPU only.

## Invalidation
Exactness proving unreachable for the delta rule or top-k order; the expert store not paying off on real workloads.
