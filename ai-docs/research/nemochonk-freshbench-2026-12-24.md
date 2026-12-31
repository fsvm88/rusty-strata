# `nemochonk` on Vulkan: freshbench and speed (2026-12-24)

`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` on a Ryzen 9 5950X and an RX 9070 XT (16 GB), build `82ebb813`. Design and
later per-change figures: [ADR 0058](../decisions/0058-nemochonk-on-hip.md). Result files are in local-setup
(`results/nemochonk-q4-vulkan-final-2026-12-24.{json,log}`, not committed there).

## freshbench and freshbench2

Harness `freshbench/rusty-strata-eval/rs_bench.py`, context 32,768, greedy (no sampling section then), 25,000-token reply
cap, `device.vram_budget_mib=14336`, `device.expert_cache_mib=6000`, one run.

- freshbench 7/7; freshbench2 coding 14/15, reasoning 9/10 (23/25); problem time 137 s + 3,503 s; reply rate 28.7 / 29.0
  tok/s (includes the prompt); peak whole-card VRAM 14.1 GB.
- Both failures (`odd_pal_parts`, `clock_sixty`) ran into the reply cap. With the file's sampling values (temperature 1.0,
  `min_p` 0.005) both are solved on each of three seeds, and 29 of the other 30 problems on one seed (ADR 0058,
  "Sampling defaults").

## Speed, greedy, tok/s (several runs)

| | Vulkan | CPU engine (one run) |
|---|---|---|
| Decode, short context | 32.7-34.3 | |
| Prompt of 2,624 tokens, empty store | 99.4-99.6 | 20.3 |
| Prompt of 7,024 tokens, empty store | 94.2-96.5 | 20.1 |
| Decode after 2,624 | 25.3-26.7 | 7.4 |
| Decode after 7,024 | 24.4-24.9 | 7.2 |

A prompt that follows a different text is slower, because the expert store holds the first one's experts (81.6-83.2
tok/s for 3,002 tokens, earlier build of that day). The CPU engine's 96-token greedy replies are the device's (same
hashes); llama.cpp had our token as its top choice at 168 of 169 positions after a 7,024-token prompt.

Attention and GDN state run on the CPU; moving them to the card is estimated to save 18-21% of a token at depth if the
expert chain does not grow, and nothing if it does (ADR 0058, "Device state: ceiling"; not built).
