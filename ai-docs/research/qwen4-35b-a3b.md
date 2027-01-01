# Qwen4-35B-A3B: the model, the loader facts and what was learned

Engines: CPU and Vulkan. The Vulkan port and its figures are in `vulkan-engines.md`; loader rules are S04-R071..R073
and ADR 0049. Speed figures below marked **(HIP)** come from the retired HIP backend and are kept only where they show
something that still applies.

## The model

- Official `Qwen/Qwen4-35B-A3B` (bf16 safetensors, Apache-2.0, `qwen4_moe`). Quants: `unsloth/Qwen4-35B-A3B-GGUF`
  (`general.architecture = qwen4exp`). `strata-engine/Qwen4-35B-A3B-Strata` on the Hub was not inspected and is not known
  to be related to this repo; treat it as untrusted.
- llama.cpp support: PR ggml-org/llama.cpp#33626 (the `qwen4exp` architecture; `--ple` is PR #31185).
- It is the smaller sibling of the 48-layer Qwen3.8 / Swift 1.5 `qwen4exp` model:

| field | Qwen4-35B-A3B | Swift / Qwen3.8 |
|---|---|---|
| layers | 41 = 40 main + 1 in-file MTP layer | 48 |
| hidden / q heads / kv heads / head dim | 2048 / 16 / 2 / 256 | 2560 / 24 / 2 / 256 |
| experts used of total; expert and shared FFN | 8 of 256; 512 | 10 of 512; 640 |
| linear attention (`ssm.*`) | conv 4, state 128, groups 16, dt rank 32, inner 4096 | 4, 128, 16, 48, 6144 |
| full attention every | 4th layer (30 linear, 10 sparse) | 4th (36 / 12) |
| hyper-connections | 4 streams, rank 256 | 4, 320 |
| indexer | 4 heads, key 128, top-k 2048, compress ratio 4 | same |
| PLE | layer index 1, 3-gram, 16 heads, conv 4, row width 128 | same, width 160 |
| PLE table | `[128, 160,003,584]` | `[160, 320,001,536]` |
| RoPE | theta 1e7, dim 64, sections 11,11,10,0 | same |
| context; vocabulary | 1,048,576; 248,320 (gpt2 BPE) | 262,144; same |

Swift pack facts: expert tensors are stacked 3D (`ffn_*_exps` [in, out, 512]) with quant types mixed across layers; the
pack named IQ2_XS has no IQ2_XS tensors; type 42 is Q2_0 (Strata's ggml).

## Loader facts (confirmed on the real file)

- Fused tensors, read from upstream llama.cpp (the loader accepts fused and split forms): `attn_qkv_gate` rows are
  `[qkv | gate]`; `ssm_beta_alpha` is `[beta | alpha]` (not qwen3next's `ssm_ba`); `hc_{attn,ffn}_down_inject` rows are
  `[down (256) | inject (4)]`, both scaled by `1/hc` before the split.
- `block_count` is 41: the main model has `block_count - nextn_predict_layers` layers; loading layer 40 as a main layer
  gives wrong output with no error.
- Pre-tokenizer `qwen4` is `qwen35` with `ignore_merges = true`, `clean_spaces = false` (S02-R053; matches llama.cpp).
- The PLE table is the whole second shard (`per_layer_token_embd.weight`), in IQ4_NL, Q5_1, Q8_0 or BF16. It cannot be
  K-quantised (128-wide rows). RMSE against BF16: IQ4_NL 0.076, Q5_1 0.038, Q8_0 0.005.
- Vision (`mmproj-*`) is out of scope (ADR 0023).

## Correctness evidence

- **CPU engine against llama.cpp** (UD-Q5_K_XL, 8 tokens, F32 KV): top-1 agrees at every position, KL 0.0011-0.073;
  llama.cpp against itself (F16 KV, flash attention) gives 0.0007-0.111, so the engine is inside the reference's noise.
  Layer 0 `ffn_out` and `linear_attn_out` of layers 0-1 are bit-identical (`tools/oracle/oracle_trace_qwen4.c`).
- **MTP head:** matches llama.cpp's own MTP context (first three pairs bit-identical, worst KL 0.0048 of seven pairs;
  S06-R031, `tools/oracle/oracle_mtp_qwen4.c`, `tests/mtp_nextn_oracle.rs`).
- **Perplexity, CPU engine, 2,047 positions of the repo's own docs, one run each** (`tests/qwen4_real_ppl.rs`):
  Q5_K_XL 9.156, Q6_K 9.228. No sign Q6 is better; the text is small and domain-specific.

## Quant choice (freshbench, **HIP**, one run each)

On the first runs decode and quality were level across UD-Q4_K_M, Q5_K_XL and Q6_K within the harness's noise: freshbench coding 5/5 and
reasoning 1-2 of 2 everywhere; HellaSwag/WinoGrande (generative multiple choice) 83.0/81.0, 79.75/79.0 and 80.5/80.3.
A later same-session rerun on a newer engine
had Q6_K 2.7-6.6% slower on decode than Q5_K_XL at 8k-64k with no measurable quality gain, so the daily file is Q5_K_XL.
Core + table: UD-Q4_K_M ~33 GiB, Q5_K_XL 40.2 GiB, Q6_K 47.5 GiB. Q6_K_XL, Q8_0 (core
35.6 GiB) and BF16 were not run.

## Settings for reasoning use (upstream model card, one source)

- Thinking (default): temperature 1.0, top_p 0.95, top_k 20, min_p 0. Non-thinking: 0.7 / 0.80 / 20, presence penalty
  1.5. The GGUF carries `general.sampling.*`, which the server reads (S13-R009).
- `reasoning_effort`: `xhigh`, `high` (default), `low`, `off`; `enable_thinking=false` equals `off`. Mixing
  `enable_thinking=true` with `off` raises a template error. The server passes the value through and the template
  resolves it (ADR 0050).
- Output budget: 262,144 reasoning plus 131,072 answer tokens within 1M context; a 64k context can run out on `xhigh`.
- Thinking-mode quality was not measured (benchmarks ran with thinking off). Seeded runs (25 problems): T=1.0 23.3/25,
  T=0.6 24.0, about the same as Bonsai at 2.2x less time and 3.9x fewer tokens.

## CPU expert pool and drafting

- Snapshot names used in code comments: **s10** (Q5_K_XL, `STRATA_CPU_EXPERTS=3`) 37.8 / 38.0 / 40.1 tok/s at
  8k / 32k / 64k against 36.0 / 36.0 / 36.6 without (s1); **s12** (Q6_K, same pool) 35.3 / 39.2 / 40.5. **(HIP)**, one
  run each. The pool was worth +40% on a cold placement. Vulkan's default is off (`cpu-kernels.md`).
- The in-file MTP head as a draft source (s7) read 15-16 tok/s against 36 **(HIP)**: verify windows read extra cold
  experts and the draft cell ran on the CPU. 57.6% of drafts were accepted on a code prompt.

## Provenance: the reference engine

[RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata) has a custom licence: running,
benchmarking and study are allowed, copying code would put our work under its licence. Figures were first taken
black-box (its `bench` and kernel traces: names, counts, durations). **At the user's explicit request its docs and source,
and upstream Strata's docs, were later read**; the designs are recorded here in our words and no code was copied. ADR
0051's clean-room claim holds only up to that point.

Its design (1.5.2, HIP): decode misses are computed on the CPU while the GPU continues (ids, weights and activation go
through host-mapped memory; a spinning worker answers; the combine waits only for layers that missed); the whole token
is one recorded command graph; activations are quantised by the producer; a VRAM expert cache with a slot table swaps the
coldest for the hottest missed expert every 8 tokens with hysteresis, and keeps a persisted long-memory profile that
excludes prompt routing; prompts run in 4096-token chunks with grouped expert GEMMs sorted by expert, missed experts
staged in groups with overlapped copies and an adaptive CPU share.

## What the HIP parity work taught

The HIP engine ended at 4.7 tok/s behind the reference on decode (71.0 against 75.75, same file, card and runs), later
about 1.6 behind at 7,168 MiB of experts, and level on warm prefill within a few percent.

- **The expert cache size mattered more than any single kernel** once measured cleanly: 5,632 -> 8,192 MiB was about
  +4 tok/s; flat above that. Earlier contrary readings came from a contended GPU.
- A larger prompt chunk reads each host-resident expert fewer times: 2,048 -> 4,096 rows gave -15% time to first token
  on 8k; host-resident expert reads were PCIe-bound (~26 GB/s).
- Placement should use decode routing: counting prompt routing lowered the hit rate (0.77 without against 0.67 with,
  replay). Vulkan counts routes only in its one-token steps.
  Adapting every 8-32 tokens beat 128 by about 7%.
- A prefill scratch sized by context shrank chunks as context grew, re-reading experts many times; size chunk
  buffers by rows.
- Launch fusion, software PDL, a persistent kernel and command graphs mostly did not survive the real decode. A probe
  that bracketed one segment with stream syncs predicted +14% from a replayed graph; the built first-half graph gave
  +1.0 / -2.0 tok/s (ADR 0052). Per-launch micro-benchmarks overpredict too.
- A fused kernel with a serial epilogue can cost what the removed launch saved.
- On this card some one-row grids within a few blocks of a multiple of 512 ran several times slower back to back (cause
  unknown).
- Two numerics traps: a multiply-add contracted into an fma in one build and not in another; and device and CPU expert
  paths rounding differently, so output depends on the split.
- The Infinity Cache, power limit (~320 W in prefill) and FP64 (1/32 rate) all showed up: an exact `expf` rewritten in
  float-float arithmetic (all 2^32 inputs checked) took one sum from 1.30 to 0.49 ms.

The harness is in `qwen4-parity-harness/`.
