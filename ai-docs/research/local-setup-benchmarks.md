# local-setup benchmarks on the rusty-strata server (opened; second run; qwen4exp packs rerun)

Request (user): look at `~/src/local-setup/` (the testing methodology) and run the same benchmarks with the models rusty-strata can now run.
Second request: re-run the pipeline on the current HEAD (144 commits later: hardening passes 3-10 and the DRY follow-up) and say whether anything improved or regressed.
Harness and raw results: `~/src/local-setup/freshbench/rusty-strata-eval/` (`rs_bench.py`, `run_all.sh`, `summarize.py`, `results/*.json`, its own README). **Not committed in the local-setup repo.**

## The reference artifacts (checked)
Two published pages named "Local LLM Benchmarks" (the second is the same page with the repo path removed) hold the Lemonade/llama.cpp benchmark table for this GPU (RX 9070 XT, 13.5 GB weights budget):
weights VRAM, tok/s at 8k/32k/64k/128k/256k context, quality check, HellaSwag/WinoGrande, freshbench, RWS v2. They contain no rusty-strata data. Internal check: the RWS arithmetic reproduces
(Ling 80.36, Granite 78.49, driver 89.84 recomputed from their inputs); the Round 14 callout says Ling's throughput goes "81.3 to 92.9 tok/s" over 8k-131k while the table row has 81.3, 81.4, 81.4, 74.7 at 128k (inconsistent).
Like-for-like speed references from it (llama.cpp, 8k context, other quants): gpt-oss-20b 123, Qwen3-4B 151, Coder-30B UD-Q3_K_XL 151, LFM2-8B 247, Granite Q6_K 92, Ling Q8_0 81, Gemma 4 UD-IQ3_S 168 (fully on the GPU), Nemotron-3 UD-Q3_K_XL 61 (fully on the GPU), GLM-4.7-Flash Q3 98.

## Method differences (all recorded in the harness README)
Server path (HTTP streaming, thinking off) not a direct engine bench; **12288 MiB cap** (standing rusty-strata test cap, not the 13.5 GB weights budget); KV f16 for the speed sweep (f32 fallback when the engine refuses it);
**HellaSwag/WinoGrande are generative multiple choice** (no logprobs on this server), so they and the RWS built from them are **not comparable** with the artifact; the speed scenarios are stand-ins for `lemonade bench`'s code-short/code-explain;
quality check = the round 13 run-length-encoding bug, graded by executing the returned function (the first judge concatenated all code blocks and wrongly failed a correct answer; fixed); freshbench graded with the original `run_bench.py` functions, server-default sampling (temperature 0).
The HIP engine runs **fast mode** throughout: `device.rs` sets `fast` unless `STRATA_HIP_EXACT` is set, and `rs_bench.py` never sets it (granite, LFM2, Ling and the other fast-only architectures cannot even load in exact mode). The Nov-12 claims that these are fast-mode numbers were correct.

## First run (commit `c2ee8ce`; single runs)

| model (quant) | layers on device | weights VRAM GB | tok/s @8k/32k/64k/128k/256k | quality check | HellaSwag/WinoGrande (gen. MC) | freshbench | RWS (not comparable) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | 36/36 | 3.58 | 62.4 / 62.3 / 19.1 / 15.1 / 13.3 | pass 3.6 s | 89.0 / 62.3 | 7/7 | 87.8 |
| LFM2.5-8B-A1B Q4_K_M | 24/24 | not measured | 250.0 / 250.2 / 250.0 / 249.9 / 249.7 | pass 3.2 s | 63.2 / 62.3 | 7/7 | 81.4 |
| granite-4.0-h-tiny Q4_K_M | 40/40 | 5.09 | 111.3 / 113.3 / 112.3 / 112.8 / 112.5 | pass 2.1 s | 80.0 / 59.3 | 5/7 (can_balance, max_gapped_sum) | 76.3 |
| gpt-oss-20b MXFP4 | 24/24 | 12.43 | 99.6 / 106.8 / 106.9 / 39.1 / 39.1 | pass 3.3 s | **missing** (first run invalid; the low-effort rerun hit the GPU fault) | 7/7 | none |
| Ling-3.0-tiny Q4_K_M | 24/24 | 5.32 | 99.2 / 103.4 / 103.5 / 103.6 / 103.5 | pass 3.4 s | 82.0 / 64.0 | 5/7 (search_rotated, max_gapped_sum) | 77.9 |
| Qwen3.5-9B Q4_K_M | 32/32 | 6.76 | 41.8 / 41.9 / 42.3 / 16.0 / 10.7 | pass 3.8 s | not run (interrupted by the stray-server hang) | not run | none |

Readings: the long-context rows fall where the planner has to move layers to the CPU engine to fit the 12 GiB budget (Qwen3-4B with f16 KV: 36 of 36 layers at 8k/32k, 20 of 36 at 64k, 11 at 128k, 5 at 256k),
not because attention gets slower; models with small or no KV growth (LFM2, Granite, Ling) stay flat. gpt-oss at 12.43 GB weights-alone is over the 12 GiB cap at 128k+ (39 tok/s).
The recurrent/short-conv models run at their direct-bench speeds (LFM2 250, Granite 112-113); the dense and MoE attention models run slower through the server than in `strata bench` (Qwen3-4B 62 tok/s here against 96-106 direct; **cause found: the sweep's `--kv f16` cache, not the server path** — see "The f16 KV slowdown" below).
Freshbench: Qwen3-4B 7/7 here against 6/7 for the Lemonade row (it is non-thinking and answered in 96-610 tokens); Granite 5/7 matches its Lemonade row (same two problems missed).

## Second run (HEAD `6b104e2`)

Method: the same `rs_bench.py`, labels suffixed `-r2` so both runs stay on disk. Headline numbers are one quiet-window sweep (idle VRAM 1.16 GB, no other GPU client) at an f16 sweep KV.
Because a first sweep was **polluted** (a desktop GPU consumer held 2.1-2.5 GB and faked drops of 20% on granite and 4% on Ling), the regression evidence is a set of **adjacent interleaved old/new A/B pairs** (the Nov-12 binary `c2ee8ce` rebuilt at `/tmp/opencode/target-old`, alternating each server start with the HEAD one; LFM2 and Qwen3.5 also run in reverse order).
Run-to-run drift is ±5% on this machine; only the A/B pairs are used for the improve/regress verdict. Peak VRAM at every unchanged context is bit-identical between the two binaries, so the memory measurements are not noisy, only the tok/s are.

| model (quant) | layers on device (8k) | weights VRAM GB | tok/s @8k/32k/64k/128k/256k | delta vs first run | quality check | HellaSwag/WinoGrande | freshbench | RWS |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | 36/36 | 3.88 (measurement artifact: the delta is sampled right after the 256k server stops; peak VRAM identical) | 62.1 / 62.2 / 19.0 / 14.4 / 13.0 | -0.4 / -0.3 / -0.5 / **-4.8** / -1.7% | pass 3.6 s | 89.0 / 62.0 | 7/7 | 87.8 |
| LFM2.5-8B-A1B Q4_K_M | 24/24 | 5.83 | 250.8 / 250.7 / 250.4 / 250.5 / 250.3 | +0.3 / +0.2 / +0.2 / +0.2 / +0.2% | pass 3.2 s | 63.0 / 62.3 | 7/7 | 81.3 |
| granite-4.0-h-tiny Q4_K_M | 40/40 | 5.09 | 112.0 / 113.2 / 112.9 / 113.4 / 112.5 | +0.7 / -0.1 / +0.5 / +0.5 / 0.0% | pass 2.0 s | 80.0 / 59.3 | 5/7 | 76.3 |
| gpt-oss-20b MXFP4 | 24/24 (21/17/12/7 at 32k/64k/128k/256k) | 12.43 | 109.0* / **29.8** / **21.6** / **14.3** / **12.3** | +9.5* / **-72.1** / **-79.8** / **-63.4** / **-68.6%** | pass 15.6 s (low-effort reasoning, not comparable) | missing | 7/7 (Nov-12; not re-run) | none |
| Ling-3.0-tiny Q4_K_M | 24/24 | 5.32 | 103.7* / 103.5 / 103.7 / 103.4 / 103.6 | +4.5* / +0.1 / +0.2 / -0.2 / 0.0% | pass 3.5 s | 81.8 / 64.0 | 5/7 | 77.9 |
| Qwen3.5-9B Q4_K_M | 32/32 | 6.76 | 41.9 / 41.9 / 42.4 / 16.0 / 10.1 | +0.1 / +0.1 / +0.2 / -0.2 / **-5.5%** | pass 3.8 s | 93.5 / 70.7 (first complete run) | 4/7 (first run) | 78.2 |

`*` the 8k row of each model is its first server start after the binary changed, so it also pays a cold page cache: the A/B pairs measured Ling 98.9 -> 98.8 and gpt-oss 107.9 -> 108.1, i.e. unchanged. The same applies to the Nov-12 8k rows.
Qwen3.5's 128k row stays 28/32; its 256k row is 18/32 against 19/32 (the `model35` plan now counts its chunk scores, the intended fix of `906596d`).

**Verdict.** The dedup/hardening work between the two runs is **speed-neutral**: every unchanged configuration lands within ±0.5%, and the interleaved pairs rule out environment drift. Quality is unchanged within the MC noise (0.2-0.3 points, same freshbench items, RWS identical to 0.1).
The diff has exactly two regressions, both from the plan accounting of `906596d` (`hip: count every device cache and chunk-scratch term`), not from the hardening:
1. **Qwen3-4B 128k**: 11 -> 10 device layers, -4.8%; 256k -1.7%. Intended: the newer plan also counts the 16-row score block; one fewer layer is a fair price for not overcommitting.
2. **gpt-oss 32k-256k**: 24/24 -> 21/17/12/7 layers and -72/-80/-63/-69%. This one is a **bug**, see below.

Both are resolved by the `plan_split` fix and retest in the next section: gpt-oss returns to 24/24 at 128k/256k (36-37 tok/s), Qwen3-4B to 36/36 at 64k and 20/36 at 128k.

## The gpt-oss placement regression (`906596d`, `crates/strata-hip/src/gptoss.rs:171-219`)

`plan_split` charges every layer `attn = context * (2*n_head_kv*head_dim + n_head) * 4` bytes plus `16*n_head*context*4` of score scratch. Two errors make that over-count:
- The `* 4` assumes an f32 KV cache. The speed sweep (like the Nov-12 one) runs `--kv f16`, and `Hip::kv_cache_buffer` allocates per the configured format (`cell_side_bytes`, f16 = 2 bytes). The plan therefore charges **twice** the real cache. `set_kv_format` runs before `plan_split` (`crates/strata-server/src/hip.rs:725-735` then `:809`), so the information is available; `plan_split` just takes no format argument.
- At context >= 128k the engine sets `device_attn = false` (16-row score block over 256 MiB, `gptoss.rs:259-263`) and allocates **no device KV at all** (`dkv = None`, `gptoss.rs:391`); the layer's KV is the CPU state. The plan still charges the f32 term on all 24 layers plus the score scratch, 14.2 GB at 128k and 28.5 GB at 256k of memory that is never allocated, so 12 and 17 layers move to the CPU.
The moved MoE layers dominate: gpt-oss is a 3.6B-active model, so a handful of CPU-resident layers cost more than their share of the weights, and throughput collapses from ~106 to 21-30 tok/s. The Nov-12 binary gave 24/24 at every context because it charged no cache at all (the behaviour `906596d` meant to fix).
A fix keeps the intent and drops the over-count: pass the KV format (or the two `cell_side_bytes` figures) into `plan_split`, and return 0 for the `attn` and score terms when the `device_attn` condition is false. **Fixed, retested below.**

## Fix and retest (after `2680a7c`, commit `e2d0a59`)

The fix is in the plan functions themselves (`crates/strata-hip/src/{gptoss,moe,model35,deepseek2}.rs`), not only in gpt-oss, because the same f32-KV literal sat in every split plan. `KvPlan` (`crates/strata-hip/src/kvfmt.rs`) carries the configured `KvFormat` and the KV window; `layer_bytes(context, nkv, hd)` returns two f32 rings of `min(window, context)` cells when a window is set (the dense sequence caches allocate f32 rings), else both `cell_side_bytes` sides in the format, so `--kv f16` is half of f32 and `int8`/`q4`/`k8v4` are their packed sizes plus a scale per head row. `gptoss::plan_split` also takes the fast-mode flag and charges the KV, the per-layer score row and the shared 16-row score block **only** when its `device_attn` condition is true; one private helper (`device_attn_enabled`) now guards both the plan and `load_split`, so they cannot drift. `deepseek2` counts its latent cache in the format and keeps the V3.2 indexer key in f32 (the indexer is never packed); `model35` takes no window, so it takes the format alone. The server passes `KvPlan::of(&hip)` (the format it just set and the window it has) and the same `fast` flag it gives the loader. Tests: `KvPlan` arithmetic (every format, window and no-window), a qwen3moe plan where two f16 layers fit the f32 one-layer budget, the gpt-oss exact-total/f16/`device_attn`-off cases, and every existing plan call updated.

Retest method: the harness's own code paths (`rs_bench.py`'s `Server`, prompts and VRAM poll) driven one context at a time, f16 sweep, 12.288 GiB cap, quiet window. The old figures are the second-run rows above. These rows are not interleaved A/B pairs, but the placement changes are far outside the ±5% drift and the large moves are 2-3x.

| model | context | layers (old -> new) | tok/s (old -> new) | delta | peak VRAM GB (over idle) |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | 64k | 20 -> 36 | 19.0 -> 58.6 | +208% | 12.92 |
| Qwen3-4B-Instruct-2507 Q4_K_M | 128k | 10 -> 20 | 14.4 -> 17.3 | +20% | 12.98 |
| Qwen3-4B-Instruct-2507 Q4_K_M | 256k | 5 -> 10 | 13.0 -> 13.5 | +4% | 12.30 |
| gpt-oss-20b MXFP4 | 32k | 21 -> 23 | 29.8 -> 31.9 | +7% | 12.86 |
| gpt-oss-20b MXFP4 | 64k | 17 -> 20 | 21.6 -> 24.3 | +12% | 12.91 |
| gpt-oss-20b MXFP4 | 128k | 12 -> 24 | 14.3 -> 36.5 | +155% | 12.26 |
| gpt-oss-20b MXFP4 | 256k | 7 -> 24 | 12.3 -> 37.2 | +202% | 12.05 |

Readings: gpt-oss is back to 24/24 at 128k/256k and 36-37 tok/s (the Nov-12 39.1), because the device attention is off there and the plan now charges no cache at all; at 32k it holds 23 of 24 (not 24: the -r2 24-layer peak was 13.97 GB, 1.1 GB over the 12.288 GiB cap, so an honest plan keeps one layer on the CPU) and at 64k 20 of 24. Qwen3-4B: the f32 over-count was the whole 64k regression (20 of 36 layers) and half of 128k's; 8k/32k were already 36/36 and are unchanged. The Qwen3-4B 128k row gains 10 layers but only 20% tok/s (the CPU tail is cheap for a dense model); 64k gains 208% because 20 -> 36 layers removes the tail entirely. Peak VRAM now tracks the plan at every row (12.0-13.0 GB delta against a 12.288 GiB = 12.88 GB budget; the poll is 0.5 s and the 64k rows land at the top of it).


## The f16 KV slowdown

The "server path" gap in open problem 3 was not server overhead. In-process and over HTTP agree at the same KV format: Qwen3-4B, 8k
context, `--kv f32`, a 512-token prompt: direct 98.9 tok/s, `strata bench --url` 103.1 (the server's own clock). The speed sweep forces
`--kv f16` (llama.cpp's default cache), and the f16 cache fell back to the generic `k_attention` kernel (one block per query head,
dequantising every key and value per cell) while the f32 cache used the split-KV kernel (eight cell chunks per head): exactly 2x, 49.5
against 95.0 tok/s at 2048 context, same binary and server.

Fix (S24-R031, ADR 0036 addendum): the split decode kernel reads packed caches (f16/int8/q4) through `kv_load4`, its crossover is 128
cells for a packed cache (f32 stays 384), and the f16 append parallelises its conversion across the block. Direct Qwen3-4B at 2048:
`--kv f16` 49.5 to 98.3 tok/s (f32 92.8); `strata bench --url` at 8k f16: 98.8 against 98.3 in-process, so the server is not the
bottleneck. The harness's own numbers, rerun (same `rs_bench.py`, f16, 12288 MiB cap, quiet; streamed-chunk counting):

| context | second run | after `plan_split` | after S24-R031 | layers on device |
|---|---|---|---|---|
| 8k | 62.1 | 62.1 | **86.2** | 36/36 |
| 32k | 62.2 | 62.2 | **86.4** | 36/36 |
| 64k | 19.0 | 58.6 | **86.5** | 36/36 |
| 128k | 14.4 | 17.3 | **19.0** | 20/36 |
| 256k | 13.0 | 13.5 | **14.2** | 10/36 |

The 128k/256k rows gain little because the CPU tail dominates them. The harness counts streamed chunks, not tokens, so its numbers are
about 13% below the server's own token clock when a detokenised piece merges several tokens (86.2 against 98.8 at 8k); both the before
and after rows use the same counting, so the delta is real. Qwen3.5-9B is unchanged (40.9/41.0/41.7 at 8k/32k/64k against 41.8/41.9/42.4):
its attention is not the bottleneck. Prefill on the f16 path still takes the generic row kernel (620 against 928 tok/s f32 at 2048); the
split prompt path is f32-only (noted in S24-R031), which the benchmark's decode numbers do not measure.

## Third run: the three qwen4exp packs at HEAD (`de94875`, labels `-r3`)

Request (user): "run a freshbench pass and lets retest the numbers. The machine is free". Same protocol as the
sweep (`research/qwen4exp-ssd-queue.md`, "Freshbench sweep of the three packs"): `run_qwen38.sh` copied as
`run_qwen38_r3.sh` with `-r3` labels (daily placement 4096 MiB dense + 8192 MiB expert cache + profile + adapt 128, f16 KV,
2 warm passes, 64k context server, 48/48 layers). `strata.service` was stopped for the run (the machine was free); the
binary was rebuilt from HEAD with `--features hip`. Single runs. Results are scratch in `local-setup/.../results/*-r3.json`.

| pack | tok/s 8k/32k/64k | vs | peak VRAM 8k/32k/64k (GB) | quality check | MC (HellaSwag / WinoGrande) | freshbench | RWS | wall |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| Swift IQ2_XS | **27.5 / 27.2 / 27.2** | 16.4/16.1/16.5 (**+67%**) | 14.19 / 14.88 / 15.79 | 32 s, pass | 96.8 / 84.3 | 7/7 | 93.8 | 31 min |
| Swift IQ3_S | **21.9 / 21.9 / start failed** | 13.4/13.6/13.5 (**+63%** at 8k) | 15.07 / 15.76 / - | 52 s, pass | 97.0 / 87.3 | 7/7 | 92.1 | 38 min |
| unsloth UD-IQ1_M | **27.5 / 27.3 / 27.0** | 17.2/17.2/17.3 (**+60%**) | 14.54 / 15.23 / 16.00 | 30 s, pass | 97.0 / 85.3 | 7/7 | 94.4 | 31 min |

- **Speed:** +60-67% decode on all three, consistent with the speed pass 2 work (ADR 0043: the kept kernel changes and
  the removed redundant quantisations). The caveat still applies: these are the harness's two scenarios on a
  freshly loaded server (the 2 warm passes only partly warm a 40 GB host cache), not a settled-server number.
- **Quality unchanged:** MC and freshbench match the sweep item for item (the quality check passes in a
  shorter time because decode is faster). **RWS is not quality**: its patience term uses the quality-check wall time, so
  88.2/88.4/90.8 -> 93.8/92.1/94.4 is the speed change (the column is +-3 anyway).
- **Missing cells:** 128k and 256k fail to start for all three at f16 and at the f32 fallback (`HIP malloc failed (2):
  out of memory`), as then (f16 KV at 128k needs ~23 GB). **IQ3_S 64k also failed to start this time**
  (13.5 tok/s, peak 16.68 GB).

### IQ3_S at 64k: a VRAM-margin failure, not a regression in the code

The run peaked at 16.68 GB on a card with 16,048 MiB free: about 140 MiB of margin. Reproduced twice (the
sweep and a separate rerun, GPU idle at 60 MB). Evidence, in order:

- **Not a code regression:** `f1166cb` (before the 11-16 cache-policy change), `5d5fc53` and `3127db7` each failed the
  same 64k start when built in a separate worktree and run with the same flags. (A first bisect was **invalid**: its
  test script could not import the harness's `problems` module, so every step counted as "bad"; redone with direct
  endpoint builds.) The difference to is therefore not in the engine commits after `f1166cb`; what changed in
  the environment was not identified.
- **Margin confirmed:** the same 64k config with `device.expert_cache_mib=7680` (512 MiB less) starts and decodes at
  **21.7 tok/s**, peak 16.15 GB (`-r3c`).
- **Where the allocation fails:** a temporary trace (removed) showed `Chunk4::new` (a 132 MB prefill-chunk buffer)
  failing with 688 MB nominally free. `Chunk4`, `Work4`, the output matrix and the head allocate **after**
  `expert_place::load_placed` returns, so its replan never sees them; the harness runs also showed expert-segment
  failures first (44.5/44.5/65.4 MB, then a 134 MB non-segment one).
- **Replan loop changed (same day, ADR 0021 addendum):** the shrink per replan doubles (1, 2, 4, ... times the failed
  bytes) and an out-of-memory allocation of anything else inside the load closure now replans too. This did **not**
  fix the 64k start (`-r3d`: still `server did not start`), because the final failure is after the closure. Open:
  allocate the post-closure scratch before the experts, or move it into the closure, so the expert budget absorbs it.
  Until then the working setting is a smaller expert cache at 64k on IQ3_S.

### Short sweep after the hc-to-Q8_0 default (labels `-r4`, HEAD `d4e2f71`)

User: "run a short sweep with 32k/64k, and validate the numbers". `run_r4.sh` (local-setup harness): phases `vram,speed,qc`,
contexts 32k and 64k, f16 KV, the same daily placement and 2 warm passes; single runs; compared with the `-r3` rows above.

| pack | tok/s 32k / 64k (now) | tok/s 32k / 64k (`-r3`) | peak VRAM 32k / 64k (now, GB) | peak VRAM (`-r3`) | quality check |
| --- | --- | --- | --- | --- | --- |
| Swift IQ2_XS | 27.7 / 26.8 | 27.2 / 27.2 | **14.08 / 14.99** | 14.88 / 15.79 | 31 s, pass |
| Swift IQ3_S | 22.2 / **22.4** | 21.9 / start failed | **14.95 / 15.87** | 15.76 / - | 58 s, pass |
| unsloth UD-IQ1_M (control) | 27.1 / 27.0 | 27.3 / 27.0 | 15.23 / 16.14 | 15.23 / 16.00 | 32 s, pass |

- **Footprint:** both Swift packs drop by **0.80-0.81 GB** at both contexts (the 768 MiB of the hc matrices); the unsloth
  pack, whose hc matrices were already Q8_0, is unchanged at 32k (15.23 = 15.23) and +0.14 GB at 64k (noise), so the
  saving is the requantisation and not the sweep.
- **Speed:** every cell is within +-2% of `-r3` (27.7/26.8 against 27.2/27.2 is run-to-run spread), and the IQ3_S 64k row
  now exists: 22.4 tok/s at 64k f16 with the 8192 MiB cache.
- **Quality:** the quality-check task passes on all three; MC and freshbench were **not** rerun (a short sweep). The
  quality evidence for the change is the KLD measurement (`research/vram-reduction.md` 8.2: +0.0245 mean KLD, top-1 94.2%).
- One column does not validate: "weights VRAM" for UD-IQ1_M read 14.25 GB against 13.74 in `-r3` although its code path
  did not change (no BF16 hc matrices), so that column is not stable between runs at +-0.5 GB; the peak-VRAM columns
  above are the ones to trust.

## Quality and the GPU fault
- HellaSwag/WinoGrande re-ran for five models: maximum change 0.3 points (Qwen3-4B 62.3 -> 62.0 winogrande, Ling 82.0 -> 81.8 hellaswag, LFM2 63.2 -> 63.0); freshbench item-for-item identical; RWS identical. Qwen3.5-9B got its first complete quality run: 93.5 / 70.7, freshbench 4/7 (zigzag_merge, max_gapped_sum, siblings_ages missed), RWS 78.2. gpt-oss MC still cannot complete.
- **The Nov-12 GPU fault is now understood, and it is no longer a hang.** Replaying the 278-token HellaSwag prompt that faulted gives a clean `503` in ~1 s: `HIP backend: non-finite value in the attention output of layer 21; the model produced garbage and the request was stopped` (`ModelError::NonFinite`, `ensure_finite` in `strata-engine/src/model.rs:70` / `blocks.rs:551`). The pass-9 all-NaN guard in `k_router_fast` (`kernels.hip:4661-4770`) closes the `bi = 0x7fffffff` out-of-bounds write that matches the old `Memory access fault ... Page not present` signature, and `ensure_finite` turns a bad activation into a refused request instead of a wedged queue. No GPU resets occurred during either sweep.
- The non-finite activation itself is **not fixed**: gpt-oss produces one about every 70-90 MC requests, so its MC phase still aborts at ~request 70-90 (now at the first 503, before the fault). Root cause undiagnosed; the failing prompt is reproducible (`/tmp/opencode/repro_gptoss.py`, seed 0, port 8202).

## Open problems
1. ~~**gpt-oss `plan_split` over-count**: f32 KV charged on an f16 sweep, and a KV/score charge at >= 128k where no device cache exists.~~ Fixed in the plan functions of all four split architectures (`KvPlan`, `cell_side_bytes`, the shared `device_attn_enabled`), retested above.
2. **gpt-oss non-finite attention output** (~1 in 70-90 generated requests): now a clean 503, root cause unknown; blocks the gpt-oss MC/RWS entries.
3. ~~Speed gap between the server path and the direct engine (Qwen3-4B 62 tok/s here against 96-106 direct).~~ **Resolved:** not the server; the sweep's `--kv f16` cache. The packed split-KV fix (S24-R031) raises the harness rows to 86.2/86.4/86.5 at 8k/32k/64k (see "The f16 KV slowdown").
4. LFM2.5's first-run weights-VRAM entry is missing (harness bug, fixed); the second run measures 5.83 GB.
5. Comparisons to the Lemonade table are indicative only: other engine, other quants (Q4_K_M here against UD-Q3_K_XL / Q6_K / Q8_0 / IQ3_S there), other KV format, other VRAM cap, generative MC.
6. **IQ3_S cannot start a 64k f16 server at the 8192 MiB expert cache** (see the third run): post-`load_placed` allocations are outside the replan. Works at 7680 MiB.
7. Not started (no baseline, unchanged): GLM-4.7-Flash UD-IQ2_M, Qwen3-Coder-30B UD-IQ2_XXS, Gemma 4 UD-Q4_K_M, Nemotron-3 Q4_K_M, Ornith-1.5, Qwen3.5-35B (`run_all.sh` lists the first four).

## Clean retest r5 (rusty-strata HEAD; user: "run ../local-setup freshbench on the models for which we have the downloads, a clean retest")
Raw results, scripts and per-attempt logs: `~/src/local-setup/freshbench/rusty-strata-eval/` (`results/*-r5.json`, `RESULTS.md`, `run_r5.sh`, `run_r5b.sh`, `run_r5c.sh`, `run_r5d.sh`, `vram_watchdog.sh`, `status_r5.py`, `final_report.py`). The artifact page "Local LLM Benchmarks" (the Lemonade/llama.cpp one) got a separate rusty-strata section; its numbers are not comparable with that page's table.

Harness: `local-setup/freshbench/rusty-strata-eval/rs_bench.py` (phases vram, speed, qc, mc, fresh), rusty-strata HEAD (HIP engine, fast mode), RX 9070 XT. Server path over HTTP, thinking off for the speed sweep, KV f16, one run per row. HellaSwag/WinoGrande are **generative multiple choice on data rebuilt (1,000 HellaSwag validation items, 1,267 WinoGrande dev items)**; they are **not comparable with the Lemonade/llama.cpp rounds' scores** (log-likelihood scorer), and neither is the RWS built from them.

| model | what | expert cache MiB | layers on device | weights VRAM GB | tok/s @ 8k / 32k / 64k / 128k / 256k | quality check | HellaSwag / WinoGrande | freshbench | RWS v2 (not comparable) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | Q4_K_M, dense, 12 GB cap | - | 36 of 36 | 3.82 | 83.6 / 89.6 / 77.8 / 18.2 / 14.4 | 3.6s ok | 72.2 / 62.0 | 7/7 | 83.6 |
| Qwen3.5-9B | Q4_K_M, dense hybrid, 12 GB cap | - | 32 of 32 | 7.11 | 60.5 / 61.2 / 61.8 / 62.1 / 15.7 | 3.5s ok | 77.0 / 71.3 | 5/7 (missed zigzag_merge, siblings_ages) | 78.5 |
| Qwen3-30B-A3B | Q4_K_M, MoE, layer split under the 12 GB cap | - | 31 of 48 | 13.46 | 22.6 / 22.4 / 19.7 / 18.6 / 16.9 | 107.0s ok | 75.5 / 62.0 | 7/7 | 73.5 |
| Bonsai 2.5 27B PTQ1_0 | ternary 1.75 bit, dense, MTP head | - | 64 of 64 | 9.75 | 72.9 / 72.6 / 41.5 / - / - | 4.5s ok | 81.5 / 73.7 | 6/7 (missed max_gapped_sum) | 84.5 |
| Bonsai 2.5 27B PQ2_0 | ternary 2 bit, dense, MTP head | - | 64 of 64 | 9.82 | 72.5 / 72.9 / 41.4 / - / - | 4.5s ok | 81.5 / 73.7 | 6/7 (missed max_gapped_sum) | 84.5 |
| Bonsai 2.5 27B Q2_0 | 2 bit, dense, MTP head | - | 64 of 64 | 10.24 | 66.2 / 72.0 / 39.5 / - / - | 4.5s ok | 81.8 / 73.7 | 7/7 | 88.9 |
| Qwen3.8 Swift IQ2_XS | GSQ-RCO IQ2_XS, qwen4exp MoE, daily placement | 4096 | 48 of 48 | 9.84 | 28.8 / 28.5 / 28.5 / 28.7 / x | 21.2s ok | 88.0 / 85.7 | 7/7 | 93.3 |
| Qwen3.8 Swift IQ3_S | GSQ-RCO IQ3_S, qwen4exp MoE, daily placement | 6144 | 48 of 48 | 12.86 | 25.0 / 24.9 / 25.4 / 24.9 / - | 45.3s ok | 90.8 / 88.0 | 7/7 | 91.5 |
| Qwen3.8 Swift IQ3_XXS | GSQ-RCO IQ3_XXS, qwen4exp MoE, daily placement | 6144 | 48 of 48 | 12.48 | 27.7 / 27.6 / 27.8 / 27.5 / - | 29.2s ok | 88.0 / 86.3 | 7/7 | 92.4 |
| Qwen3.8 Unsloth UD-IQ1_M | UD-IQ1_M, qwen4exp MoE, daily placement | 5120 | 48 of 48 | 12.04 | 29.5 / 30.1 / 30.6 / 30.5 / - | 20.2s ok | 89.2 / 86.3 | 7/7 | 93.9 |
| Qwen3.8 Unsloth UD-Q4_K_XL | UD-Q4_K_XL, qwen4exp MoE, daily placement | 5120 | 48 of 48 | 12.73 | 12.7 / 12.7 / 12.8 / 12.8 / - | 70.9s ok | 91.8 / 88.3 | 7/7 | 88.7 |

`x` = the server did not start at that context (or the point failed); `-` = not run. 12 GB cap = the harness default `device.vram_budget_mib=12288` with layers that do not fit on the CPU engine.

### Against the previous round of the same file

| model | previous label | tok/s now / before @ 8k | @ 32k | @ 64k | freshbench now / before | quality check now / before |
|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | Qwen3-4B-Instruct-2507_Q4_K_M-r2 | 83.6 / 62.1 | 89.6 / 62.2 | 77.8 / 19.0 | 7/7 / 7/7 | 3.6s / 3.6s |
| Qwen3.5-9B | Qwen3.5-9B_Q4_K_M-r2 | 60.5 / 41.9 | 61.2 / 41.9 | 61.8 / 42.4 | 5/7 / 4/7 | 3.5s / 3.8s |
| Bonsai 2.5 27B PTQ1_0 | bonsai25-final-PTQ1_0 | 72.9 / 64.8 | 72.6 / 64.7 | 41.5 / - | 6/7 / 7/7 | 4.5s / 4.8s |
| Bonsai 2.5 27B PQ2_0 | bonsai25-final-PQ2_0 | 72.5 / - | 72.9 / - | 41.4 / - | 6/7 / 7/7 | 4.5s / 4.4s |
| Bonsai 2.5 27B Q2_0 | bonsai25-final-Q2_0 | 66.2 / - | 72.0 / - | 39.5 / - | 7/7 / 7/7 | 4.5s / 4.4s |
| Qwen3.8 Swift IQ2_XS | Qwen3.8-Flash-Next_Swift-IQ2_XS-r4 | 28.8 / - | 28.5 / 27.7 | 28.5 / 26.8 | 7/7 / - | 21.2s / 31.2s |
| Qwen3.8 Swift IQ3_S | Qwen3.8-Flash-Next_Swift-IQ3_S-r4 | 25.0 / - | 24.9 / 22.2 | 25.4 / 22.4 | 7/7 / - | 45.3s / 57.8s |
| Qwen3.8 Unsloth UD-IQ1_M | Qwen3.8-Flash-Next_Unsloth-UD-IQ1_M-r4 | 29.5 / - | 30.1 / 27.1 | 30.6 / 27.0 | 7/7 / - | 20.2s / 32.0s |

Earlier rounds differ in method (r2: HEAD `6b104e2`; r4: short sweep 32k/64k, daily placement with an 8192 MiB cache; bonsai25-final), so read the deltas as directional.

### Run notes

- Order and method: `run_r5.sh` (the first six models and the aborted first try of IQ2_XS), `run_r5b.sh` (killed by the watchdog), `run_r5c.sh`, `run_r5d.sh` (the Qwen3.8 packs with a cache ladder). One server at a time on port 8201, `strata.service` untouched.
- **The Qwen3.8 packs ran in the daily placement (`vram_budget_mib=4096`, `expert_cache_mib` per the column, `expert_adapt_every=128`, per-pack profile, two warm passes)** but the cache size is not the 8192 MiB of the earlier rounds for most of them: the first attempt at 8192 MiB (in `run_r5.sh`) killed the desktop compositor (amdgpu `Not enough memory for command submission`, `cosmic-comp` SIGABRT), so `vram_watchdog.sh` was added (kills the run at under 1,100 MiB free VRAM or on an amdgpu memory error) and `run_r5c.sh`/`run_r5d.sh` step the cache down 8192, 7168, 6144, 5120, 4096 until a pack passes. The cache that finished each pack is in the table; the earlier trips are in `results/watchdog_r5.log`.
- **The 256k speed point was dropped for the packs run in `run_r5d.sh`** (IQ3_S, IQ3_XXS, UD-IQ1_M, UD-Q4_K_XL). In part 3 the last aborted attempt of IQ3_S (cache 4096 MiB) and of IQ2_XS (5120 MiB) were both killed by the watchdog while the server was loading the 262,144-token context (the logs of the earlier attempts were overwritten, so those were not checked); IQ2_XS's own 256k attempt at cache 4096 ended with `server did not start`. The cache ladder could not fix it, so part 4 swept 8k/32k/64k/128k only. 256k was **not the only trigger**: IQ3_S, IQ3_XXS, UD-IQ1_M and UD-Q4_K_XL still tripped the watchdog at 8192-6144 MiB in part 4 (probably at the 128k load; the failing context was not logged), which is why their final caches are 5120-6144 MiB. The three Bonsai files were swept at 8k/32k/64k only, as in earlier rounds.
- **Bonsai PTQ1_0 and PQ2_0 score identically (81.5 / 73.7, same missed problem)**: the server repacks PTQ1_0 to the PQ2_0 layout at upload (`STRATA_PTQ1_REPACK`, default), so the arithmetic is the same and the outputs match; Q2_0 is a different quantisation (81.8 / 73.7). Their speed columns are with the MTP draft head on (the server default up to a 32,768-token context), so decode is draft-assisted: the plain-decode figures are 45-57 tok/s (`research/bonsai-2-5-hip.md` in rusty-strata).
- **Qwen3-4B and Qwen3.5-9B are 35-45% faster at 8k and 32k than round** with the same method. The likely cause is the `--kv f16` decode path, which was slow then and was fixed (split-KV decode kernel reading packed f16 caches, parallel f16 append; rusty-strata `S24-R031`); not re-bisected here. Qwen3-4B at 64k went from 19.0 to 77.8 tok/s, which I did not investigate (more layers fitting under the cap is a candidate). Qwen3.5-9B went from 4/7 to 5/7 on freshbench (single runs of 7 problems: one problem is noise).
- The Qwen3.8 rows were measured with the desktop closed (idle VRAM about 60 MB against about 1.2 GB with the desktop open), so weights VRAM (total used minus idle) is comparable, but free headroom was larger than a normal session has.

### What the run shows (one run per row; read differences under about 5% as noise)
- **Every file with a download on disk ran every phase** except the 256k speed point of the Qwen3.8 packs (see the notes above). Freshbench: Qwen3-4B 7/7, Qwen3.5-9B 5/7, Qwen3-30B-A3B 7/7, Bonsai PTQ1_0 and PQ2_0 6/7 (both miss `max_gapped_sum`, and they score identically because the server repacks PTQ1_0 to the PQ2_0 layout), Bonsai Q2_0 7/7, and **all five Qwen3.8 packs 7/7**.
- **Generative multiple choice puts the Qwen3.8 packs highest** (HellaSwag 88.0-91.8 and WinoGrande 85.7-88.3, against 62-82 for the other rows), but this scorer differs from the Lemonade log-likelihood one, and the Qwen3.8 packs were prompted the same way as the rest. Do not rank them against the old page.
- **Speed.** The Qwen3.8 packs run at 25-30 tok/s flat from 8k to 128k in the daily placement (UD-Q4_K_XL, the largest, 12.7). Against the short sweep (r4) at 32k/64k: IQ2_XS 27.7 / 26.8 to 28.5 / 28.5, IQ3_S 22.2 / 22.4 to 24.9 / 25.4 (+12%), UD-IQ1_M 27.1 / 27.0 to 30.1 / 30.6 (+11%), even though r4 used an 8192 MiB expert cache and these used 4096-6144; the engine work of 11-18 to 11-28 (see the IQ3_S bisect in `qwen4exp-ssd-queue.md`) is the likely cause, not bisected here. The dense models at 8k/32k are 35-45% faster than the round.
- **The 256k point did not fit** the daily placement with the desktop's memory headroom kept: IQ2_XS's server did not start at 262,144 tokens at cache 4096, and the last aborted attempts of IQ3_S (4096) and IQ2_XS (5120) were killed by the watchdog (free VRAM under 1,100 MiB) while loading it. That is a limit of this 16 GB card with f16 KV and the planner's placement, not a result for or against those packs. Memory headroom, not 256k alone, set the final caches: the packs also tripped at larger caches without 256k.
- **The desktop crashed once** (-00:45: amdgpu `Not enough memory for command submission`, then `cosmic-comp` SIGABRT and a session restart) when the Qwen3.8 daily placement ran with an 8192 MiB expert cache and the desktop open (see memory `vram-cap`). After `vram_watchdog.sh` was added there were 20 watchdog kills across the Qwen3.8 packs (lowest free VRAM 281 MiB), no further compositor abort, and the final cache per pack is 4096 (IQ2_XS), 6144 (IQ3_S, IQ3_XXS), 5120 (UD-IQ1_M, UD-Q4_K_XL). The Qwen3.8 rows were therefore not run at the earlier rounds' 8192 MiB cache.
- **Not done:** a second run per row, the 256k point for 4 of the 5 Qwen3.8 packs, the Bonsai files beyond 64k, and a comparison of the multiple-choice scorer against log-likelihood on the same files.
