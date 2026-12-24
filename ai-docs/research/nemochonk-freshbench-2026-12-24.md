# `nemochonk` on HIP and Vulkan: tuning result and freshbench snapshot (2026-12-24)

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`) on a Ryzen 9 5950X and an RX 9070 XT (16 GB), `strata serve` at
`a0596294` built with `hip,vulkan`. Design and per-change measurements: [ADR 0058](../decisions/0058-nemochonk-on-hip.md).

## Speed, before and after

Greedy, real file. "Before" is the first working device path (the matvec offload); "after" has the speed passes and the opt-in
expert cache at `device.expert_cache_mib = 6000`. Single runs or short arms; this machine varies by 1-2 tok/s between runs.

| | Before, HIP / Vulkan | After, HIP / Vulkan |
|---|---|---|
| Decode, short context | 9.5 / 14.7 tok/s | ~29.5 / 28-30 tok/s |
| Prompt | 19-22 tok/s | 75-81 / 79-85 tok/s |
| Decode after a 2,624 or 7,024 token prompt | ~15.5 tok/s | 22-23 / ~22 tok/s |

The Vulkan short-context figure is from the build before the fused FFN. Without the cache (the default) short-context decode is
about 23.5 tok/s on Vulkan.

## freshbench and freshbench2

Harness: local-setup `freshbench/rusty-strata-eval/rs_bench.py`, context 32,768, server-default thinking, 25,000-token reply cap,
`--set device.vram_budget_mib=14336 --set device.expert_cache_mib=6000`. One run each.

| Run | freshbench | freshbench2 coding | freshbench2 reasoning | freshbench2 total | Problem time | Reply rate |
|---|---|---|---|---|---|---|
| HIP | 7/7 | 14/15 | 9/10 | **23/25** | 164 s + 4,186 s (~72 min) | 24.0 / 24.3 tok/s |
| Vulkan | 7/7 | not run | not run | - | 162 s | 24.3 tok/s |

Reply rate is completion tokens over wall time per problem, so it includes the prompt.

- Both freshbench2 failures ran to the 25,000-token cap, about 17.5 minutes each: `odd_pal_parts` (coding) and `clock_sixty`
  (reasoning). `odd_pal_parts` was seen looping on 2026-12-24, and llama.cpp agreed with our top-1 choice on 98-99.8% of the
  tokens of that reply (ADR 0058), so the loop is taken to be the model's greedy behaviour. `clock_sixty` was not checked
  that way.
- The 7 freshbench replies are character for character the same on HIP, on Vulkan, and in the earlier Vulkan run
  (which took 382 s against 162 s now).
- The earlier freshbench2 snapshot (21/25) used a 5,000-token cap, so its score does not compare with this one.
- freshbench2 was not run on Vulkan. Peak VRAM was not recorded (one sample during the HIP run: 12.2 GB for the whole card).

Result files (in local-setup, not committed): `results/nemochonk-q4-{hip,vulkan}-cache6000-2026-12-24.{json,log}`.

## What was not done

Listed in ADR 0058 ("Open costs at depth"): attention and KV stay on the CPU, the delta-rule blocks and the experts that miss
the cache are the largest per-token costs, and the device path steps N1-N7 are not built. HIP's slow and fast speed states are
unexplained. The expert cache stays opt-in.
