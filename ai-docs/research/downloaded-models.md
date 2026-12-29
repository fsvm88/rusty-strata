# Real model files on this machine (fetched 2026-12-29)

User requested fetching every model for the Vulkan port queue that fits on disk. Plan calculation: 1,190 GB free
before the fetch; selected 15 architectures/files totalled 687.38 GB (incl. DeepSeek4 155.10 GB and DeepSeek4.1
232.98 GB), leaving ~503 GB; downloads were split across background agents with exact byte-size and GGUF-header
verification. The pre-existing files were `bonsai25/` (21 GB), `nemochonk-nano-q4/` (50 GB) and `qwen4-35b-a3b/`
(121 GB).

| Model / file (under `/var/lib/strata/Strata-data/models/`) | Bytes | Types (GGUF inventory) | Queue use / status |
|---|---:|---|---|
| `qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf` | 18,556,686,912 | Q4_K/Q6_K/F32 | item 4 real file; kinds supported, exceeds 16 GB card resident (needs expert store/offload or smaller supported-kind quant) |
| `qwen35-35b/Qwen3.6-35B-A3B-UD-IQ2_M.gguf` | 11,522,702,304 | Q5_K/Q6_K/Q4_K/IQ4_XS/IQ2_XXS/IQ3_XXS/F32 | item 3 real-file parity: 4 tokens rel 4.975e-2 top-1 369 + 4 greedy equal; speed unmeasured (resident model OOM risk) |
| `qwen2moe-1.5/Qwen1.5-MoE-A2.7B-Chat-Q4_K_M.gguf` | 9,496,236,768 | Q4_K/Q6_K/Q8_0/Q5_0/F32 | item 5 real-file gate: Q5_0 repacked to signed-int8 Q8_0 layout; parity rel 5.501e-2, greedy equal, decode 31.84/28.95/26.05 tok/s |
| `Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf` (at the models root) | 5,890,163,424 | Q2_K/Q3_K/Q6_K/IQ4_NL/F32 | historical item-5 file; Vulkan refuses Q2_K/Q3_K |
| `Mixtral-8x7B-Instruct-v0.1.Q2_K.gguf` (at the models root, the old test doc path) | 15,644,035,008 | Q2_K/Q3_K/Q8_0/Q6_K/F16/F32 | item 6 real file; Q2_K/Q3_K unsupported, larger supported-kind quants exceed resident card |
| `qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | 2,497,281,120 | Q4_K/Q6_K/F32 | item 7 real-file gate: parity rel 2.957e-2 / decode 43.49/42.04/36.13 tok/s |
| `qwen35-9b/Qwen3.5-9B-Q4_K_M.gguf` | 5,680,522,464 | Q4_K/Q5_K/Q6_K/Q8_0/F32 | item 8 real-file gate: rel 2.713e-2 / decode 46.46/45.86/45.21 tok/s (added Q8_0 SSM gates) |
| `gpt-oss-20b/gpt-oss-20b-MXFP4.gguf` | 12,109,566,624 | MXFP4/Q8_0/F32 | item 9 real-file engine parity rel 2.820e-2 / decode 29.93/31.21/30.26 tok/s; server needs gpt-4o pre-tokenizer |
| `dsv2-lite/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` | 10,364,416,768 | Q4_K/Q6_K/Q8_0/Q5_0/F32 | item 10 real-file engine gate: legacy `attn_kv_b`, Q5_0 via shared repack; parity rel 1.851e-2 (tokens 760,6511,314,9338), top-1 + 4 greedy equal, 3x decode 19.76/17.03/13.44 tok/s |
| `gemma4-26b/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` | 16,947,541,728 | Q8_0/Q4_K/Q5_1/F32 | item 12 engine done synthetic (rel 4.07e-7); real-file run blocked by Q5_1 matrices and 16.95 GB > 16 GB resident |
| `nemotron-3-nano/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf` | 24,574,373,664 | Q4_K/Q8_0/Q5_0/Q5_1/F32 | item 13 engine done synthetic (decode rel 4.42e-7); real-file run blocked by Q5_1 matrices and 24.57 GB > 16 GB resident |
| `lfm2-8b/LFM2.5-8B-A1B-Q4_K_M.gguf` | 5,155,564,768 | Q4_K/Q6_K/F32 | item 14 real-file gate: rel 3.177e-1, greedy equal, decode **71.60/68.69/68.24 tok/s** (ctx 4096) |
| `granite-4-tiny/granite-4.0-h-tiny-Q4_K_M.gguf` | 4,254,815,392 | Q4_K/Q5_K/Q6_K/F32 | item 15 real-file gate: rel 1.239e-1, greedy equal, decode **27.15/26.72/26.16 tok/s** (ctx 4096) |
| `ling-3-tiny/Ling-3.0-tiny-Q4_K_M.gguf` | 4,823,894,944 | Q4_K/Q6_K/Q5_0/F32 | item 16 real-file gate (4-token prompt): rel 3.074e-2, greedy equal, decode **2.73/2.85/2.85 tok/s** (host-stateful unoptimized) |
| `deepseek4/UD-Q4_K_XL/` (5 shards) | 155,101,631,104 | per S17h spec (mixed; to inventory when item 17 starts) | item 17 real file, verified |
| `deepseek32/DeepSeek-V3.2-UD-TQ1_0.gguf` | 161,280,830,528 | per S17f-U4 spec (IQ1_S/IQ2_XXS/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/Q2_K/Q4_K/Q5_K/Q6_K/Q8_0/F16/F32; arch key `deepseek2` with no indexer tensors) | V3.2 file verified GGUF and exact size (curl resume after HF xet CAS error); does not exercise the deepseek32 indexer, blocked by unsupported IQ/ternary kinds and size > 16 GB resident |
| `deepseek41/UD-IQ1_S/` (5 shards) | 232,979,608,420 | per S17i spec (mixed IQ1_S etc.; shard 1 header ~5.8 MB) | item 18 real file, verified via curl shard 5 after HF xet CAS error; all 5 shards GGUF and exact sizes |

Pre-existing: `qwen4-35b-a3b/` has Qwen4-35B-A3B UD-Q4_K_M, UD-Q5_K_XL and UD-Q6_K (121 GB), used for item 1
real runs; `bonsai25/` has the three Ternary Bonsai 2.5 27B files (Q2_0, PQ2_0, PTQ1_0); `nemochonk-nano-q4/` has
`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` in two shards.

Real-file test harnesses: `crates/strata-vulkan/tests/moe_real.rs` (qwen3moe, dense qwen3, qwen2moe, mixtral,
qwen35moe, dense qwen35, deepseek2; parity + optional `STRATA_REAL_SPEED=1` calibrated ~10 s decode ×3),
`crates/strata-vulkan/tests/gptoss_real.rs` (parity + 300-token ×3 speed), plus existing `bonsai_real.rs` and
`qwen4_real.rs`.

Download note: Xet (`hf download`) stalled under sibling-agent contention for some jobs; they fell back to
parallel HTTP-range `curl` with resume, exact byte-size check (and HF LFS SHA-256 for Agent B / Qwen2Moe Q4_K_M) and
GGUF magic check. Disk free after the completed set: ~650 GB before the two DeepSeek files finish.
