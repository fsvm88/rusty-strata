# Model files on this machine

Under `/var/lib/strata/Strata-data/models/`. Sizes are `du` figures (GiB). Which files the Vulkan engine loads, their parity
and speed are in `vulkan-engines.md`.

| Directory or file | Size | Content |
|---|---:|---|
| `qwen4-35b-a3b/` | 121 GiB | `UD-Q4_K_M`, `UD-Q5_K_XL`, `UD-Q6_K`, learned expert profiles, `qwen4_vocab.gguf` |
| `bonsai25/` | 21 GiB | Ternary Bonsai 2.5 27B (Q2_0, PQ2_0, PTQ1_0) |
| `nemochonk-nano-q4/` | 50 GiB | NemoChonk-Nano-95B-A7B UD-Q4_K_XL, two shards |
| `deepseek41/`, `deepseek4/`, `deepseek32/` | 217 / 145 / 151 GiB | DeepSeek V4.1 (UD-IQ1_S), V4 (UD-Q4_K_XL), V3.2 (UD-TQ1_0; does not exercise the `deepseek32` indexer) |
| `qwen3moe-30b/`, `qwen35-35b/`, `nemotron-3-nano/`, `gemma4-26b/` | 18 / 11 / 23 / 16 GiB | Q4_K_M, except Qwen3.6-35B UD-IQ2_M and gemma4 UD-Q4_K_M |
| `gpt-oss-20b/`, `dsv2-lite/`, `qwen2moe-1.5/` | 12 / 9.7 / 8.9 GiB | MXFP4; Q4_K_M; Q4_K_M |
| `qwen35-9b/`, `lfm2-8b/`, `ling-3-tiny/`, `granite-4-tiny/`, `qwen3-4b/` | 5.3 / 4.9 / 4.5 / 4.0 / 2.4 GiB | Q4_K_M |
| `Mixtral-8x7B-Instruct-v0.1.Q2_K.gguf`, `Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf` | 15 / 5.5 GiB | Q2_K/Q3_K files |
