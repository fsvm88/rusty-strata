# 0036: Split-KV attention in fast mode (decode and tiled prompt chunks)

Status: accepted (continuation of ADR 0029; user: "Go ahead" on the remaining speed-ups).

## Context
Profiling Qwen3-4B Q4_K_M at a 2048-token context (rocprofv3, 12288 MiB cap) showed attention as the largest kernel family on both phases:
decode ran `k_attention` at about 128 us per layer and token (the whole 4.6 ms of the 14 ms/token that the context adds; one block per
head walks all cells serially, about 4x off the KV bandwidth bound), and prefill chunks ran `k_attention_sink` at about 2 ms per layer and
chunk, 567 ms of about 1.1 s. Each (row, head) block re-read the whole K/V from L2 (about 4 TB/s of L2 traffic).

## Decision
In fast mode, for f32 caches without a ring or a cell list and with at least 384 cells to read (and room for the partials in the existing
score scratch), `Hip::attention`, `attention_rows(_gated)` and `attention_sink` launch a split-KV attention instead:
- `k_attn_split_part` (decode and few rows): one block per (head, 256-cell chunk, row) scores its chunk, takes the chunk maximum and
  exponentials and writes the unnormalised value sum with (max, sum); `k_attn_tile_part` (8 or more rows): one block per (kv head, chunk,
  tile of rows) handles all `G` query heads of the group and `16 / G` rows at once, so each K/V row is read once per tile;
  `k_attn_split_merge` combines the chunks (and the sink logit, when there is one) and applies the optional sigmoid gate.
- Chunks are absolute (cells `c * 256 ..`) clipped to the row's window, so one layout serves the window and the tiles.
- The partials live in the existing score scratch (`stride` floats per (row, head); the check is `chunks * (hd + 2) <= stride`), so no
  buffer changed. Anything else (packed or ringed caches, short contexts, exact mode, heads over 256) keeps the old kernels, which stay
  bit-identical to the CPU engine in exact mode.

## Consequences
Not bit-identical to the CPU engine (a different float order, like the rest of fast mode); tolerance 3e-7 of scale against an f64 host
reference on every layout tested (`tests/attention_split_hip.rs`: GQA 4/1/8/16, MHA, head sizes 64/128/256, decode, chunks, window,
sinks, gate). **Evidence (12288 MiB cap, 2 reps, 2048-token prompt):** Qwen3-4B Q4_K_M decode 72.5 to 96 tok/s, prefill 1825 to about 2270
tok/s; gpt-oss-20b decode 96 to 121 tok/s; Qwen3-Coder-30B IQ2_XXS decode 90, prefill 937 (not measured before this change at 2048).
Prefill attention was still the largest kernel there (355 ms of about 0.9 s on Qwen3-4B, about 3.4 TFLOPS of fp32 with the queries in LDS); see the addendum.

## What would invalidate this
A quality regression from the changed float order on a real benchmark; a head layout where `G` over 16 or `hd / 4` not dividing 256 makes the
tiled kernel fall back (it does, silently, to the per-head split kernel).

## Addendum: matrix-core prompt attention (same day)
For chunks of 16 rows or more on a gfx12 device, with a group size `G` dividing 16 and a head size that is a multiple of 16 (up to 256),
`k_attn_wmma_part` replaces the tiled kernel: the 16 query vectors of a tile are one WMMA row block (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`),
S = Q K^T and O += P V run on the matrix cores with binary16 operands (the scaled queries, the keys and values read from the f32 cache and
rounded on the fly, P after the f32 chunk softmax) and f32 accumulation; the chunk maximum and sum stay f32 and the same merge kernel
finishes. `STRATA_HIP_NO_WMMA_ATTN=1` turns it off. Looser than the f32 kernels: 3e-4 to 4e-4 of scale against the f64 reference on every layout
(`tests/attention_split_hip.rs`, threshold 3e-3 for chunks of 16 rows or more, 2e-5 for the rest). **Evidence (Qwen3-4B Q4_K_M, 2048-token
prompt, 12288 MiB cap, 3 reps):** prefill 2610 (tiled f32) to 3400 tok/s (1825 before this ADR), prompt attention 355 to 175 ms of about 0.6 s; a
400-token greedy chat gave the same text as the tiled kernel. A 512-row chunk (half the per-chunk weight dequantisation, which is 116 ms of
the prefill) was tried and gave no gain at 2048 tokens; reverted. Not done: staging the value tile in LDS (the B fragment of P V is 8 scalar
strided loads per lane), which is the likely next win.

## Addendum: packed KV on gpt-oss (same day)
`k_attention_sink` now reads packed caches (f16, int8, q4, k8v4) through the CPU engine's dequantisation (`kv_get`, via `kv_load4`), and
`HipGptOss` no longer requires an f32 cache for its device attention, so `--kv f16|int8|q4_0|k8v4` keeps the layers on the device (they ran on
the host core before). On this date the split and tiled kernels stayed f32-only, so a packed cache used the sink kernel at any length; the
Addendum below gives the shared decode split packed reads (the gpt-oss sink path itself stays f32). Test
`the_device_attention_runs_packed_kv_formats_like_the_cpu_engine` (S24-R024; prefill, slot round trip, rollback against the CPU engine with the
same format: worst 1.5e-5 of scale, threshold 5e-2). **Evidence (gpt-oss-20b MXFP4, 12288 MiB cap, 2048-token prompt, 1 rep):** `--kv f16`
decode 14.1 to 93.6 tok/s, prefill 29 to 602; `--kv int8` decode 13.6 to 90.9, prefill 27 to 612 (f32 KV: 121 / 966). deepseek2's MLA latent cache
is covered by the next section.

## Addendum: packed latent cache on deepseek2 (same day)
The MLA latent cache (`[cell][kl + rope]`, one row per cell) can now be packed (`--kv f16|int8|q4_0|k8v4`, key-side format): the device layers write
a cell into one f32 staging cell (`Work::mstage` for a token, a grown `Hip` staging buffer for chunks) and `k_kv_pack_rows` packs it as the CPU's
`KvStore::push` does (per-row scale for int8/q4); `k_mla_attn_part` reads values through `mla_at` (`kv_get` for packed modes). Slot state and
restore go through `kv_read` / `kv_write`, `kv_usage` counts the packed cell bytes (not the per-row scales). Test
`the_device_mla_attention_runs_packed_latent_caches_like_the_cpu_engine` (S24-R025): prefill, slot round trip and rollback against the CPU engine with
the same format on the wide synthetic fixture at two splits: 1e-7 of scale for int8/q4/k8v4, up to 2.8e-3 for f16 (threshold 5e-2). **Evidence
(GLM-4.7-Flash UD-IQ2_M, 12288 MiB cap, 512-token prompt, 1 rep):** decode f16 41.1, int8 42.4, q4_0 44.4 tok/s (f32: 55.8; the layers ran on the host
core, about 15 tok/s, before), prefill 317 to 369 (f32 362). The legacy `attn_kv_b` layout and the old non-split `k_mla_attention` kernel (bailing) are unchanged. (That kernel had lost its last caller by 2026-12-27 and was removed.)

## Addendum: packed KV in the split decode attention
The split decode kernel (`k_attn_split_part`) now reads packed caches too: `kv_load4` returns a f32 `float4` for an f32 cache and four
dequantised values for f16/int8/q4, with the f16 read using the hardware conversion (the split/tiled kernels run in fast mode only; the exact
`k_attention` keeps the CPU's `f16_to_f32` in `kv_get`). The packed decode crossover is 128 cells; the f32 path keeps 384 (the generic kernel is
much slower for a packed cache because it dequantises every value once per cell, so the split wins earlier). The f16 append (`kv_store_cell_ex`)
converts every value across the block instead of one thread per kv head row (the old path left 2 of 256 threads doing all the work: 43 us against
3.7 us per token on the f16 append). Test `the_packed_split_attention_matches_the_f32_cache`: the same q/k/v over f32 (1.7e-7 of scale), f16
(1.7e-4), int8 (3.6e-3) and q4 (7.6e-2) at 1000 and 300 cells. **Evidence (Qwen3-4B Q4_K_M, 12288 MiB cap, 2048 ctx, 512-token prompt, 1 rep):**
`--kv f16` decode 49.5 to 98.3 tok/s (f32 92.8); the local-setup harness 8k/32k/64k rows 62.1/62.2/19.0 to 86.2/86.4/86.5 (the 64k row also
includes the `plan_split` fix; 58.6 after it), 128k/256k 14.4/13.0 to 19.0/14.2. The server path is unchanged by this: `strata bench --url`
measures 98.8 tok/s at 8k f16 against 98.3 in-process, so the earlier "server slower than direct" reading was the f16 KV format, not the server.
**Not done:** the tiled prompt path and the gpt-oss sink split stay f32 (a packed prompt chunk keeps the generic row kernel).

## Tried and dropped (same day, Qwen3-4B Q4_K_M, 2048-token prompt, 5 reps, 12288 MiB cap; baseline prefill 3313 tok/s)
- **Value tile staged in LDS** for the WMMA attention (transposed binary16 tile, one 16-byte LDS read per B fragment, two barriers per 16 cells):
  correct against the reference but prefill 3205 tok/s (-3%): the barriers cost more than the scalar strided loads they replace. Reverted.
- **Larger prompt chunks** (512 and 1024 rows; the score-scratch cap of `ChunkWork` still limits a chunk to about 400 rows at this context, so
  per-chunk weight dequantisation drops from 8 to 6 passes): 3345 and 3290 tok/s, within noise. Reverted. The 116 ms of fp16 weight dequantisation per
  prefill is already near the bandwidth bound per matrix (one pass over each quantised weight and one fp16 write); removing it needs a cache of
  dequantised weights (about 8 GB for this model) or a fused dequantising GEMM, neither worth the memory or the work here.
- **Sharing the Q8_1 activation quantisation** between the q/k/v matvecs of a decode step (`Mat::matvec_shared`: quantise once into the first
  matrix's scratch, then `strata_hip_mmvq_q81` per matrix; bit-identical, tests green): decode 105.7 vs 106.0 tok/s on Qwen3-4B and 102.3 vs 102.6 on
  Qwen3-Coder-30B IQ2_XXS (3 reps, 64-token prompt), no gain. The launch queue hides the small kernels, so the earlier launch-count estimate
  (about 2.5%) was wrong: decode is bound by the large matvecs, not by launch gaps. Reverted.
- **The V3.2 indexer on the device** was not built: the only real V3.2 files are the 161 GB `UD-TQ1_0` and a 16 GB 4-layer Q8_0 file, neither of
  which a layer-split run on this card makes faster than the CPU engine's disk-bound path, and a synthetic-only device path would add risk with no measurable gain.

## Not done
The MLA split kernels (`k_mla_attn_part`) already have their own split; the MLA prompt attention is not matrix-core.
