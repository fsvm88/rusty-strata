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

Greedy, real file, tok/s. The last two columns are the benchmarked binary with the expert cache at 6,000 MiB, every run that evening (a
first run discarded), HIP and Vulkan in turn.

| | First device path, HIP / Vulkan | HIP | Vulkan |
|---|---|---|---|
| Decode, short context | 9.5 / 14.7 | 31.4, 31.7, 32.3 | 32.7, 33.1, 34.3 |
| Prompt of 2,624 tokens, empty store | 19-22 | 83.4, 82.2 | 99.4, 99.6 |
| Prompt of 7,024 tokens, empty store | 19-22 | 83.1, 84.1 | 94.2, 96.5 |
| Decode after 2,624 | ~15.5 | 26.6, 26.8 | 25.3, 26.7 |
| Decode after 7,024 | not measured | 25.0, 25.7 | 24.4, 24.9 |

A prompt that follows one of another text is slower, because the store holds the first one's experts: 79.4-81.2 on HIP and 81.6-83.2 on
Vulkan for 3,002 tokens (earlier build of the same day, same store code). HIP was faster in some hours of the day (prompts up to 106,
short decode up to 37.6 with one binary); the cause is unknown.

The CPU engine of the same build: prompts 20.3 / 20.1 tok/s and decode 7.4 / 7.2 tok/s at 2,624 / 7,024 tokens (one run each). Its
96-token greedy replies at both depths are the ones HIP and Vulkan give (same hashes). llama.cpp, given the
7,024-token prompt and our 169-token reply to it, has our token as its top choice at 168 positions; the one miss is a near tie (0.009). The expert cache was opt-in then, and off was not measured on this build; since 2026-12-26 it is on by default and sizes itself (ADR 0058, "On by default": speeds with it).

Result files (local-setup, not committed there): `results/nemochonk-q4-{hip,vulkan}-final-2026-12-24.{json,log}`.

## Not done

- GDP state and attention stay on the CPU. Moving both to the card is estimated to save 18-21% of a token at depth if the experts chain
  does not get longer, and about nothing if it does (ADR 0058, "Device state: ceiling"): proposed, not built.
- `--device auto` kept the CPU engine for this model at the time of these runs; since 2026-12-25 it tries Vulkan, then HIP (S27-R011) (HIP first since 2026-12-26). No
  Q2 file was run on the card.
- HIP's change of speed between hours is unexplained.
- ~~The two failures with sampling.~~ **Done 2026-12-26:** these runs were greedy (the same token counts in three runs, while a sampled run is
  seeded from the clock). With the file's own values (temperature 1.0, `min_p` 0.005) both failures are solved with each of three seeds, and
  29 of the other 30 problems with one seed (ADR 0058, "Sampling and the two looping replies").
