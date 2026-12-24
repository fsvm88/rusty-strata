# `nemochonk` on HIP and Vulkan: tuning result and freshbench (2026-12-24)

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`) on a Ryzen 9 5950X and an RX 9070 XT (16 GB), `strata serve` built once
from `82ebb813` with `hip,vulkan`. Design, per-change measurements and what is left: [ADR 0058](../decisions/0058-nemochonk-on-hip.md).

## freshbench and freshbench2

Harness: local-setup `freshbench/rusty-strata-eval/rs_bench.py`, context 32,768, server-default thinking, 25,000-token reply cap,
`--set device.vram_budget_mib=14336 --set device.expert_cache_mib=6000`. One run each, one after the other, no game running.

| Run | freshbench | freshbench2 coding | reasoning | freshbench2 total | Problem time | Reply rate, freshbench / 2 |
|---|---|---|---|---|---|---|
| **HIP** | 7/7 | 14/15 | 9/10 | **23/25** | 155 s + 3,656 s (~64 min) | 25.4 / 27.8 tok/s |
| **Vulkan** | 7/7 | 14/15 | 9/10 | **23/25** | 137 s + 3,503 s (~61 min) | 28.7 / 29.0 tok/s |
| HIP, that morning (`a0596294`) | 7/7 | 14/15 | 9/10 | 23/25 | 164 s + 4,187 s (~73 min) | 24.1 / 24.3 tok/s |

Reply rate is completion tokens over wall time, so it includes the prompt. Highest VRAM use of the whole card, desktop included, sampled
every 10 s: 15.2 GB on HIP, 14.1 GB on Vulkan.

- **All 32 answers are the same on HIP, on Vulkan and in that morning's HIP run**, with the same token counts (the harness keeps the
  answer, not the reasoning text).
- Both failures run into the 25,000-token cap: `odd_pal_parts` (coding) and `clock_sixty` (reasoning), about 15 minutes each. The first
  is taken to be the model's greedy behaviour: llama.cpp agreed with our top choice on 98-99.8% of the tokens of that reply, over 5,148
  tokens (ADR 0058). The second was not checked that way.
- The earlier snapshot (21/25) used a 5,000-token cap: its score does not compare.

## Speed, first working device path to now

Greedy, real file, expert cache 6,000 MiB in the last two columns. Tok/s, given as ranges over the day's runs; one binary moved by this
much between hours (HIP above all), cause unknown.

| | First device path, HIP / Vulkan | HIP now | Vulkan now |
|---|---|---|---|
| Decode, short context | 9.5 / 14.7 | 30-37.6 | 30-35 |
| Prompt of 2,624 to 7,024 tokens | 19-22 | 83-106 | 96-105 |
| Decode after those prompts | ~15.5 | 25-29 | 24-28 |

The CPU engine of the same build: prompts 20.3 / 20.1 tok/s and decode 7.4 / 7.2 tok/s at 2,624 / 7,024 tokens (one run each). Its
96-token greedy replies at both depths are the ones HIP and Vulkan give (same hashes). llama.cpp was compared over the 5,148 tokens
named above, not at 7,024. The expert cache is opt-in; its default (off) was not measured on this build.

Result files (local-setup, not committed there): `results/nemochonk-q4-{hip,vulkan}-final-2026-12-24.{json,log}`.

## Not done

- GDP state and attention stay on the CPU. Moving both to the card is estimated to save 18-21% of a token at depth if the experts chain
  does not get longer, and about nothing if it does (ADR 0058, "Device state: ceiling"): proposed, not built.
- `--device auto` keeps the CPU engine for this model (S27-R011 says why), and no Q2 file was run on the card.
- HIP's change of speed between hours is unexplained.
