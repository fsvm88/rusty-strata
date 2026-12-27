# qwen4exp storage/quant queue

Queued after the "could we stream from SSD / what do these links contain" discussion. **Status: Q1-Q9 are
done.** Every item has a measured result below or a typed refusal/limit, and the supported configurations are listed in
"Supported configurations" under the queue. Short version for daily use at 64k context, Q8 KV, 48 of 48 layers, 8 GB
device expert cache + the host LRU on SSD: **Swift IQ2_XS** (68.15 GB) warm decode 19.4-20.9 tok/s / prefill 67-78;
**unsloth UD-IQ1_M** (68.01 GB) the same decode and 9-17% more prefill; **Swift IQ3_S** (83.74 GB) 19.4-19.9 decode with
the lower KLD. Q7 and Q8 are the additions (the official 1-bit pack and the quality gate); Q5's host LRU is
the default for per-expert `qwen4exp` placements.

## Constraints on this machine

- 62.7 GiB RAM (about 54 GiB available after the desktop and the engine), 16 GB VRAM (about 14.5 GiB free), NVMe
  measured at about 4.6 GB/s sequential.
- cleanup, `/data` had **1001 GB free**; after the IQ3_S, UD-Q4_K_XL and UD-IQ1_M downloads
  (Q4, Q6, Q7) it has **866 GB** (the disk plan has the itemized list). `/data/rusty-strata-models` was removed
  (809 GB freed).
- The PLE/ngram table is 28.8 GB and is read 16 rows per token (about 1.4 KB/token). The routed experts are 35.5 GB
  in the 68 GB pack. The 68 GB pack fits RAM+VRAM; the 84 GB pack's non-PLE part is about 55 GB and fits only if the
  PLE table is actually kept on SSD; the 111.3 GB pack's non-PLE part is about 82 GB and does not fit.
- The fast mode is not bit-exact (ADR 0029). Any quality comparison must use the same sampling settings and a task set,
  not just KLD from different reference models.

## Queue

| ID | Item | Goal | Prereq | Measurement / done when |
| --- | --- | --- | --- | --- |
| Q1 | **DONE.PLE SSD streamer** | Keep `per_layer_token_embd.weight` on SSD with an explicit row path (`pread` or mmap + `madvise(MADV_RANDOM)`/`MADV_DONTNEED`), plus a small row cache. Stop the OS page cache from absorbing the whole 28.8 GB table. | None; engine change in `strata-gguf`/`strata-hip`/`strata-engine` (PLE gather paths). | 68 GB Swift pack: same text on a fixed prompt, `MemAvailable` before/after, decode tok/s, PLE read bytes/token; page-cache share of the PLE range measured (mincore/fincore or equivalent). |
| Q2 | **DONE.PLE baseline with the 68 GB pack** | Measure the current pack with Q1 on and off; confirm whether freeing the PLE cache changes speed or only headroom. | Q1 | Two-run A/B, same prompt/context, 48/48, 8 GB expert cache, profile+adapt; report tok/s, hit rate, `MemAvailable`, page-fault counts. |
| Q3 | **DONE.Grouped expert verify for n > 1** | Lower the grouped expert launch threshold so a 2-8 token verify window (MTP or lookup) reads each selected expert once per tile, not once per token. This is the Edge0 "spread the weight read over more output tokens" idea. | Q1/Q2 optional; independent engine change in `model4.rs`/`moe` grouped path. | 2/4/8-token verify windows: grouped vs per-slot launches, output within the fast-mode tolerance, draft acceptance, decode tok/s with `--mtp` and prompt lookup, on the 68 GB pack. |
| Q4 | **DONE; pack-specific profile trained, steady state unchanged (Q4b).84 GB IQ3_S with PLE on SSD** | Run a higher-quality IQ3_S (Swift GSQ-RCO or ISTA GSQ-RCO; verify the exact repo/size) with the 28.8 GB PLE table on SSD and the non-PLE ~55 GB in RAM+VRAM. Expected to fit; estimate ~15-20 tok/s at the time of queuing (measured: 19.4-19.9 warm, Q4/Q4b/Q7). | Q1; disk 84 GB (1001 GB free); a profile trained for the pack (routing differs from Swift IQ2_XS). | Load 48/48 or a measured split; `MemAvailable`, VRAM, prefill/decode tok/s, hit rate; fixed-prompt text and a small code/math spot check. If the non-PLE set does not fit, record the overflow and whether cold experts hit SSD. |
| Q5 | **DONE; prefetch and shrink follow-up DONE (Q5b).Host LRU cold-expert tier** | If Q4 does not fit, or Q6/Q7 needs it, add a third expert tier: cold experts file-backed on SSD, staged into a pinned host buffer before the matvec, with a double-buffered prefetch of the next layer's expected experts. | Q4 result; engine work in `expert_place`/`Mat`/`model4` (the table already points at host/device, add a file/staging tier). | Cold fraction, prefetch hit rate, SSD bytes/token, decode tok/s vs the all-host placement; text within fast-mode tolerance. The prefetch was measured and is **off by default** (no effect on the cold set); shrink is unit-tested only (Q5b). |
| Q6 | **DONE.UD-Q4_K_XL 111.3 GB stress test** (test only, not a supported config) | Download the official-base Unsloth UD-Q4_K_XL (111.3 GB; the Swift GSQ-RCO repo has no Q4 tier), attempt load and a minimal run, and record where it breaks. Expected: ~5 tok/s if it runs at all; the non-PLE ~82 GB exceeds the ~70 GB RAM+VRAM budget. | Q5 ideally; disk 111.3 GB (1001 GB free); keep the pack after recording. | Load result (success/typed refusal/OOM), peak RAM/VRAM, prefill/decode tok/s on 8-16 tokens, page-fault/SSD bytes, text sanity. Record as a measured limit, **not** as a working configuration. |
| Q7 | **DONE.UD-IQ1_M A/B** | Compare the official-base 1-bit Unsloth quant (68.0 GB current HF shards; 74.5 GB in Unsloth docs/Kaitchup — verify the revision) against Swift IQ2_XS on speed and a few prompts. The official UD-IQ1_M is untested locally and its HC down/up are Q8_0, so the BF16 fast kernel matters less. | Disk 68 GB (1001 GB free); run after Q4 or before it; the packs can coexist. | Same 5-6 prompts (math/code/general), same template/sampling; decode/prefill tok/s, memory, output sanity; no KLD ranking across different references. |
| Q8 | **DONE.Quality gate for agentic coding** | Use 3-5 small code/agent tasks (same prompts, greedy or the model's recommended sampling) to compare Swift IQ2_XS, UD-IQ1_M, IQ3_S, and Q4 if Q6 runs. Kaitchup's public summary says even Q2 degrades on agentic coding; Q4_K_XL and GSQ-RCO IQ3_S are on par, IQ3_S recommended. | Q4/Q6/Q7 as available. | Pass/fail per task, tokens used, wall time; note harness/prompt/template; do not treat KLD/top-1 as task accuracy. |
| Q9 | **DONE.Docs and limits** | Record every measured result and the supported/unsupported configurations in `ai-docs/research/` and `ai-docs/README.md`; keep the honesty markers (estimated vs measured). | Q1-Q8. | Queue file updated with results; README/research notes linked; no claim that Q4 is supported unless Q6 passes and is measured. |

## Supported configurations (as measured on this machine)

The machine is 62.7 GiB RAM, a 16 GB RX 9070 XT and ~4.6 GB/s NVMe; "works" below means a real pack loaded and ran, not
a synthetic file.

**Works (measured).** All of these are `--device hip`, 48 of 48 layers, the host LRU cold-expert tier on (the default),
PLE streaming on (`STRATA_PLE_CACHE_MIB=0`), a per-pack expert profile with `device.expert_adapt_every=128`,
`device.vram_budget_mib=4096`, `device.expert_cache_mib=8192`, 32 threads, `--cpu-set none`.

| Pack | Disk | Context / KV | Decode (warm) | Prefill | Host RSS | VRAM | Q8 gate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Swift IQ2_XS | 68.15 GB | 64k / Q8 (int8) | **19.4-20.9** | 67-78 | 37.8-38.2 GB | 15.62 GB | 4/5 |
| unsloth UD-IQ1_M | 68.01 GB | 64k / Q8 | **19.4-20.8** | **83-86** | 37.5-37.7 GB | 15.97 GB | 5/5 (at 2048) |
| Swift IQ3_S | 83.74 GB | 64k / Q8 | **19.4-19.9** | 84-86 | 40.2 GB | 16.68 GB (sweep, f16 KV) | 5/5 |

- Decode/prefill ranges: the IQ2_XS and IQ1_M figures are Q7's two warm runs each; IQ3_S is Q7's bench rows (prefill) and
  Q8's run (RSS, quality). The **honest 64k Q8 band under the host cache is 17.4-20.9 tok/s**: Q5's cold-start 6-rep run
  read 17.4-19.6 (median 18.35), Q5b/Q7's runs after a full warmup pass read 19.4-20.9. The pinned path (host cache off)
  reads 20-22, so the host cache costs ~3-6% of warm decode for ~19 GB of RAM. The spread is warming, not a config.
- **128k context is only supported with KV Q4**: IQ2_XS Q4 19.89 tok/s (VRAM 16.01 GB) and IQ3_S Q4 20.26 (16.38 GB)
  loaded 48/48; IQ2_XS Q8 128k technically loads at 19.92 tok/s but leaves ~0.3 GB of VRAM. **f16 KV at 128k must not be
  run**: it needs ~23 GB of KV plus weights and exhausted the card (desktop GPU VMs killed, no reset).
  f16 fits 64k only barely (16.85/16.91 GB).
- KV Q8 at 64k is the stable default (IQ2_XS 20.19, IQ3_S 21.09 tok/s in Q4d); Q4 KV is rejected for its output quality
  by the user and is only used where VRAM forces it (128k).
- Prefill-heavy use: UD-IQ1_M is the better pack (Q7), at the same disk size.
- The freshbench sweep ("Freshbench sweep of the three packs") gives the cold-server view of the same three: 16.4 / 13.4
  / 17.2 tok/s at 8k with f16 KV, all 7/7 on freshbench, and 128k/256k failing for all three at f16 (HIP OOM).

**Works with caveats.** The prefetch measured as a wash and was removed on 2026-12-27; the host
cache shrink is unit-tested only (both Q5b). A pack-specific profile for IQ3_S lifts the cold hit rate but not steady
state (Q4b); IQ1_M ran with the Swift profile (Q7). The 9 GB expert cache helps IQ2_XS only at long context (Q4c).

**Does not work (measured limits, not configurations to use).**
- **UD-Q4_K_XL 111.3 GB**: the 48/48 per-expert placement refuses at load (`pinned homes 73450 MiB do not fit
  MemAvailable 57699 MiB`); the layer split runs 6 of 48 layers at **prefill 1.23 / decode 2.09 tok/s** (Q6). Kept only
  as a test fixture; no claim that it is supported.
- **f16 KV at 128k** (see above), and IQ3_S Q8 at 128k (HIP malloc OOM, Q4d).
- **`STRATA_PLAN_KV_EXCLUDED=1`** (strict planner budget): a diagnostic, 16/48 and 11/48 layers at 6.8-7.1 / 5.6-6.2
  tok/s.
- **MTP and prompt-lookup drafting**: `--mtp mtp-q2_0.gguf --lookup-draft 3` read 2.8-6.2 tok/s with 11-161 s TTFT on
  both packs (Q4c); the lookup window is functional (84% acceptance) but slower than plain decode (Q3).
- Qwen4 on the CPU engine or on wgpu is out of scope for these packs (the fast device path is HIP-only).

## Results

### Q1: implemented

- `strata-gguf`: `TensorAdvice` and `GgufFile::advise_tensor_range`/`advise_tensor`, `GgufSet::advise_tensor`/
  `drop_tensor_range`; `MADV_RANDOM`/`MADV_WILLNEED` are safe memmap2 advice, `MADV_DONTNEED` is the crate's
  `UncheckedAdvice` used under the documented read-only-file-mapping safety argument. A non-mapped set is a no-op; an
  out-of-range range is a typed `GgufError::DataOutOfRange`, never an madvise on unrelated pages.
- `strata-engine`: `PleStream` (`enabled`, `cache_mib`; `STRATA_PLE_STREAM`, `STRATA_PLE_CACHE_MIB`), `Qwen4Exp::load_with`,
  `PleTable` (bounded direct-mapped dequantised row cache) and `Qwen4Exp::ple_cache_stats`. With streaming on, the model
  `MADV_DONTNEED`s the whole table at load (so a previous process's cache does not survive), then `MADV_RANDOM`, then
  drops each read row's pages after the row has been copied.
- **Default changed (Q1):** streaming is **on** unless `STRATA_PLE_STREAM=0`; `STRATA_PLE_CACHE_MIB`
  defaults to **0** (row cache disabled). The shared-page-cache caveat below now applies to every Qwen4 load, so the
  upstream service must be idle while a tool loads the same pack (or run that tool with `STRATA_PLE_STREAM=0`).
- Tests: `mat::tests::the_fast_16_bit_matvec_matches_the_exact_kernel` was already there; new
  `container.rs::page_cache_advice_is_a_no_op_on_an_owned_set`,
  `container.rs::page_cache_advice_on_a_mapped_file_checks_the_range`, and
  `synthetic4.rs::the_ple_row_streamer_keeps_the_embeddings_identical` (off vs on, bit-identical embeddings, 36 rows
  over 9 tokens, `hits + misses == rows`).
- Env registry: `STRATA_PLE_STREAM` and `STRATA_PLE_CACHE_MIB` are in `strata-config/src/env.rs`; the fresh-scan test
  passes.
- **Shared page-cache caveat:** the load-time `MADV_DONTNEED` drops the PLE range from the shared page cache. Another
  process serving the same pack (the upstream `strata.service` here) can lose its PLE pages and re-read them. Keep the
  streamer off while that service is loaded, or measure the interaction; the runs had the upstream service
  unloaded.
- **Correction (S19-R166):** `MADV_DONTNEED` on a file mapping only unmaps the range from this process; the
  page cache keeps the pages (reclaimable), so neither the load-time drop nor the per-row drop evicted anything, and the
  streamed rows were page-cache hits (~2.7 us a row measured on the Qwen4 decode, 96-byte rows), not storage reads. The
  per-row drop cost ~8 us in TLB shootdowns. The rows are now positioned reads (`pread`, cached ones via
  `preadv2(RWF_NOWAIT)` inline), never mapped, with no per-row drop; the memory profile (off the process RSS, in the
  reclaimable page cache) is the same. The caveat above about the shared service therefore does not apply.

### Q2: measured

**Real-pack PLE gather** (`crates/strata-engine/tests/ple_stream_real.rs`, ignored, 100 random token ids, 1,600 rows):

| Mode | Time | Rows/s | PLE row-cache stats |
| --- | ---: | ---: | --- |
| off | 0.278 s | 5,745 | none |
| on, 64 MiB cache | 0.006 s | 285,171 | (0 hits, 1,600 misses) |
| on, 0 MiB cache | 0.005 s | 326,775 | (0 hits, 1,600 misses) |

The random token sequence produced no repeated rows, so the row cache had no hits; the **50x gather-speed gain is the
`MADV_RANDOM`/`DONTNEED` path avoiding readahead**, not the cache. A repetitive prompt can hit the row cache; 0 MiB
gives the same speed here and can be used when memory matters.

**48/48 server A/B** (Swift IQ2_XS, 8 GB expert cache, profile + adaptive tier, context 8192, f16 KV, same 256-token
prompt, 3 requests on the streamed server / 2 off):

| Run | Decode | Expert hit rate | `MemAvailable` | Notes |
| --- | ---: | ---: | ---: | --- |
| off, requests 1-2 | 22.2 / 22.2 | 0.730 / 0.730 | 23.8 / 23.4 GB | page-cache baseline |
| on, requests 1-3 (with `DontNeed` at load) | 23.4 / 23.4 / 23.4 | 0.730 | 24.1 / 23.7 / 23.7 GB | no speed regression, ~5% faster in this pair |
| on, earlier pair without the load-time `DontNeed` | 23.8 / 26.1 | 0.730 / 0.797 | 23.5 / 23.2 GB | the 26.1 is the adaptive hit-rate rise, not the PLE |

`fincore` on shard 1 (where the PLE table lives): 5.73 GB resident before the streamed load, 5.14 GB after load,
4.64 GB after the three requests; the off server was 5.95 GB after its three requests. `VmRSS` 55.4 GB streamed vs
55.8 GB off; `MemAvailable` about 0.4 GB higher. The PLE table is 28.8 GB but the OS held only ~1-2 GB of it; the
streamer's main effect is bounding it and removing readahead, not freeing 28.8 GB. Major faults at load+requests were
96,688 streamed vs 1,325,278 off, but the cross-process page-cache state makes that number only directional.

**Verdict for Q2:** the streamer is safe on the 68 GB pack: no speed regression, ~5% better in the paired run, and
about 1.1-1.3 GB less shard-1 page cache after three requests. It does not by itself make the 68 GB pack faster; its
value is the bounded table and the prerequisite for Q4 (the 84 GB IQ3_S fit).

### Q3: implemented and measured

- The grouped expert launch (`strata_hip_mmvq_grouped`) now takes an optional per-expert pointer table: the kernel
  reads `table[expert]` instead of `base + expert * per_expert`, so the profile/per-expert placement groups too. The
  table is null for the per-tensor placement, unchanged. `Mat::grouped_ok` allows a table when the table-aware grouped
  flag is set (fast mode and a grouped-supported kind); `load_planned` sets it.
- The `n > CHUNK_ROWS` gate in `HipQwen4::step_rows` is now `n > 1 && grouped`, so a 2-8 token verify window takes
  the grouped launch instead of one launch per slot. The head of a multi-row chunk is now computed for **every** row
  (a new `head_logits` buffer, at most `MAX_VERIFY_ROWS = 8` rows) and `HipQwen4::window` returns one vocab row per
  token; the server's `Seq::window` uses it for `qwen4exp` and keeps the per-token fallback for the other families.
- Synthetic fast-mode test: `recurrent_seq_hip::a_fast_mode_qwen4exp_prompt_chunk...` now also compares a 5-token
  window with the one-token path; the worst relative difference is **0e0** on the fixture (bit-identical).
- Real Swift pack, profile/table placement, 8 GB expert cache, 48/48, context 8192, f16 KV:

| Run | Before (profile/table) | After Q3 |
| --- | ---: | ---: |
| prefill, ~64-token prompt | 45-49 tok/s | **76.6** (first 45.4 cold, second 107.7) |
| prefill, ~512-token prompt | not measured | **137.9** |
| plain decode, 64/512 prompt | 23.4 | 22.7 / 21.2 |
| lookup verify (`--lookup-draft 4`), repeated-sentence prompt | — | 13.2 tok/s, **44 drafts offered / 37 accepted (84%)**, text correct |

The prefill gain is the table-aware grouped launch (one expert read per tile). The lookup window is functional and
accepts 84% of drafts but is **slower** than plain decode on this model (13.2 vs 22.7 tok/s); the window still pays
4 rows of dense work per pass, and the expert reads were not the dominant cost at this cache hit rate. MTP was not
re-measured; the same window path applies.

### Q4: measured

The Swift GSQ-RCO IQ3_S pack (83.74 GB, two shards) loaded **48 of 48** layers with **39,771 MiB of experts in host
memory**, context 8192, 8 GB expert cache, 4096 MiB layer budget, `STRATA_PLE_STREAM=1` (PLE on SSD, cache 0) and
the **Swift IQ2_XS** expert profile as a starting placement. Load took ~100 s. The pack fits, but the host is tight:
`MemAvailable` 9.4 GB after the 64-token bench (8.8 GB after the 512-token one), VRAM 16.79 GB (the card is nearly
full), process RSS 56.3 GB.

| Metric | Swift IQ2_XS (68.15 GB) | Swift IQ3_S (83.74 GB) |
| --- | ---: | ---: |
| Decode, ~64-token prompt | 22.7 tok/s | **19.9** (18.8 / 21.0) |
| Decode, ~512-token prompt | 21.2 | **18.75** |
| Prefill, ~64-token prompt | 76.6 | **71.4** |
| Prefill, ~512-token prompt | 137.9 | **112.8** |
| Expert hit rate, 64-token | 0.73 | 0.51 → 0.61 (reused profile + adapt) |
| Host experts | 25.6 GiB | 39.8 GiB |
| `MemAvailable` after bench | ~23.7 GB | 9.4 GB |
| VRAM used | 16.36 GB | 16.79 GB |
| Vendor KLD vs its BF16 | 0.3413 | **0.1447** |

Quality spot checks (greedy, thinking off): a Rust/serde parser answer is coherent and well formatted in 128 tokens;
the train word problem sets up the equation correctly in 128 tokens. No task-level benchmark was run. The reused
IQ2_XS profile gave hit 0.51-0.61 against 0.73 for IQ2_XS. A pack-specific profile was then trained and saved
(`/var/lib/strata/Strata-data/models/swift-iq3_s/iq3s-profile.bin`, 179,212 bytes); it lifted the cold hit to
0.60-0.67 but left steady-state decode unchanged (Q4b). The earlier single-sequence numbers above (19.9/18.75) are
superseded by the paired table in Q4b for the daily-model decision.

### Q4b: IQ2_S vs IQ3_S, paired with PLE streaming on

Both packs ran on the same machine with the same settings: `--device hip`, 48/48 device layers, context 8192, f16 KV,
8 GB expert cache, 4096 MiB layer budget, `device.expert_adapt_every=128`, `STRATA_PLE_STREAM=1`,
`STRATA_PLE_CACHE_MIB=0`. IQ2_XS used its own `expert-profile.bin`; IQ3_S used the pack-specific
`swift-iq3_s/iq3s-profile.bin` trained (the reused IQ2_XS profile gave the same steady state within
noise: 20.4/17.5/12.8 vs 19.9/17.8/13.0). Protocol: fresh load; a first cold sequence (64/64, 512/32, 512/64,
2048/16, 2048/32); one 295-token warmup request; then the table's sequence (64/64 x2, 512/64, 2048/32). The warmup
replaced the prompt cache, so the 512/2048 prefill columns are real prefill. The first request after a fresh load can
be slower while the adaptive tier settles; one IQ3_S first rep read 5.0 tok/s and a repeat read 19.6, so that is
cold-start variance, not steady state.

| Prompt tokens (server counted) | IQ2_XS prefill | IQ3_S prefill | IQ2_XS decode | IQ3_S decode | Decode gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 107 | 93.3 tok/s | 71.2 | 23.9 | **19.9** | -16.7% |
| 494 | 137.8 | 105.6 | 21.1 | **17.8** | -15.8% |
| 1833 | 135.2 | 108.7 | 15.0 | **13.0** | -13.1% |

Memory and quality:

| | Swift IQ2_XS | Swift IQ3_S |
| --- | ---: | ---: |
| Host experts | 25,621 MiB | 39,771 MiB |
| Process RSS | 53.4 GB | 58.6-59.1 GB |
| `MemAvailable` | 23.4 GB | 7.6-9.9 GB |
| VRAM used | 15.81 GB | 16.66 GB |
| Vendor KLD vs its BF16 | 0.3413 | **0.1447** |
| Expert hit rate (warmed) | 0.75-0.78 | 0.62-0.68 |

**Reading:** IQ3_S is 3-4 tok/s (13-17%) slower at decode and 20-24% slower at prefill, with a KLD 2.4x lower. That
is a real but modest speed cost, not the "very low distance" of the earlier single runs: the paired warm numbers are
19.9 vs 23.9 at short context, 17.8 vs 21.1 at 500 tokens and 13.0 vs 15.0 at 1.8k. The price is host memory: IQ3_S
runs at 59 GB RSS and leaves 7.6-9.9 GB `MemAvailable`, against 53 GB and 23.4 GB for IQ2_XS. IQ3_S also requires
the PLE stream (its 39.8 GiB host experts plus the 28.8 GB PLE table do not both fit in RAM); the numbers above
already include that SSD path. For daily use, IQ3_S is viable if the desktop stays light and the service is switched
to the IQ3_S pack; IQ2_XS remains the fast fallback and the safer choice when other memory-hungry apps run. Do not
run both packs in one service: 59 GB + 53 GB cannot fit in 62 GB.

### Q4c: KV precision and speed tuning

Six-config KV matrix on the 8192-context daily config: 48/48 layers, 8 GB expert cache, 4096 MiB layer
budget, `STRATA_PLE_STREAM=1`, pack-specific profile, `device.expert_adapt_every=128`, `strata bench --url`
with a 295-token warmup and 2 reps per length. Decode tok/s (median; server-counted prompt tokens in the
header):

| Config | 162 | 494 | 1833 |
| --- | ---: | ---: | ---: |
| IQ2_XS f16 | 22.7 | 22.3 | 17.8 |
| IQ2_XS Q8 (int8) | 22.6 | 22.0 | 18.6 |
| IQ2_XS Q4 (q4_0) | 22.3 | 21.9 | 18.7 |
| IQ3_S f16 | 15.9* | 12.9* | 15.9 |
| IQ3_S Q8 (int8) | 19.8 | 19.0 | 16.5 |
| IQ3_S Q4 (q4_0) | 19.1 | 19.9 | 16.2 |

Prefill (same order): IQ2_XS f16 110.9/137.8/129.9, Q8 111.8/136.2/131.8, Q4 103.9/133.2/133.1 tok/s;
IQ3_S f16 41.1/97.3/106.2, Q8 82.2/111.5/107.6, Q4 76.8/105.2/106.3 tok/s. TTFT at the 1833-token prompt is
13.8-14.1 s (IQ2_XS) and 17.0-17.3 s (IQ3_S). \*The IQ3_S f16 row is contaminated by cold-start stalls (one 512
rep decoded at 6.1 tok/s, one 128 rep had a 14.8 s TTFT); the Q8/Q4 rows are stable. VRAM barely moves with KV
precision (IQ2_XS 16.28 -> 16.16 GB f16 -> Q4; IQ3_S 16.81 -> 16.73 GB), so the gain is KV read traffic in the
attention kernel, not a placement change.

Tuning on the best KV per model (decode tok/s at 162/494/1833):

| Variant | 162 | 494 | 1833 |
| --- | ---: | ---: | ---: |
| IQ2_XS Q4 baseline (8 threads, 8 GB cache) | 22.3 | 21.9 | 18.7 |
| + 16 threads, `--cpu-set none` | 22.4 | 22.3 | 19.2 |
| + 9216 MiB expert cache | 20.9* | 22.7 | 19.3 |
| final: 16 threads + 9216 cache, Q4 | 23.8 | 22.3 | **20.0** |
| final: 16 threads + 9216 cache, Q8 | **24.1** | **23.5** | 19.6 |
| IQ3_S Q8 baseline (8 threads, 8 GB cache) | 19.8 | 19.0 | 16.5 |
| + 16 threads, `--cpu-set none` | 20.8 | 19.9 | 16.8 |
| + 9216 MiB expert cache | 20.0 | 19.6 | 16.4 |
| final: 16 threads, 8 GB cache, Q8 | **21.2** | **19.9** | **17.0** |

The 9216 MiB cache fits both packs (IQ2_XS host experts 25,621 -> 24,596 MiB, VRAM 16.56 GB; IQ3_S 39,771 ->
38,748 MiB, VRAM 16.95 GB) but only helps IQ2_XS at long context; IQ3_S is better at 8 GB. **MTP drafting is a
negative:** `--mtp mtp-q2_0.gguf --lookup-draft 3` ran at **2.8-6.2 tok/s** with TTFT 11-161 s on both packs, so
the MTP head is not a viable speed path on this machine.

**Reading:** the ~20 tok/s target is feasible on IQ2_XS across the tested contexts (Q8 24.1/23.5/19.6; Q4
23.8/22.3/20.0), and on IQ3_S up to ~500 tokens (21.2/19.9); at 1833 tokens IQ3_S is 17.0 and that is the
practical limit with these levers. Q8 is the safer default (KV numerics), Q4 buys 0.4 tok/s at 1.8k on IQ2_XS.
The final IQ2_XS config uses 16 threads, `--cpu-set none`, 9216 MiB expert cache, 4096 MiB layer budget, Q8,
8192 context, PLE stream on, profile + adapt 128; the final IQ3_S config is the same with 8 GB cache and Q8
(7-8 GB `MemAvailable`, so it remains the tighter daily choice).

### Q4d: 128k scaling with 12GB weights, KV separate

The user's "12GB reserved (KV cache excluded)" sweep, using the **daily 12GB weights** split: 4096 MiB dense
layer budget + 8192 MiB expert cache (48/48 layers on device), KV separate, `STRATA_PLE_STREAM=1`,
`STRATA_PLE_CACHE_MIB=1024`, 16 host threads, `--cpu-set none`, pack-specific profile, `device.expert_adapt_every=128`.
Contexts 8192/32768/65536/131072; KV f16, Q8 (int8) and Q4 (q4_0); `strata bench --url` with a 64-token warmup
then a 128-token prompt / 64 generated tokens, one rep. This measures placement and VRAM scaling like the
local-setup sweep; it does **not** fill a 128k prompt.

Decode tok/s (48/48 layers on every successful row):

| Context | IQ2_XS f16 | IQ2_XS Q8 | IQ2_XS Q4 | IQ3_S f16 | IQ3_S Q8 | IQ3_S Q4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 20.70 | 20.17 | 20.53 | 21.57 | 20.94 | 20.87 |
| 32768 | 16.83* | 20.08 | 20.22 | 21.57 | 18.08* | 19.47 |
| 65536 | 20.83 | 20.19 | 21.21 | 20.30 | 21.09 | 21.21 |
| 131072 | **fail** | **19.92** | **19.89** | **fail** | **fail** | **20.26** |

\*One-rep dips at 32768 (IQ2 f16 and IQ3 Q8); the surrounding rows are ~19-21.6.

128k status and memory (rocm-smi total used, card ~17.1 GB):

| Model | KV | Layers | Decode | Prefill | TTFT | VRAM | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| IQ2_XS | f16 | — | — | — | — | 16.65 GB | no ready in 240 s after a 57 MB expert-segment replan |
| IQ2_XS | Q8 | 48/48 | 19.92 | 53.2 | 3.04 s | 16.80 GB | works |
| IQ2_XS | Q4 | 48/48 | 19.89 | 55.2 | 2.93 s | 16.01 GB | works |
| IQ3_S | f16 | — | — | — | — | 0.06 GB | `HIP malloc failed (2): out of memory` |
| IQ3_S | Q8 | — | — | — | — | 0.06 GB | `HIP malloc failed (2): out of memory` |
| IQ3_S | Q4 | 48/48 | 20.26 | 47.2 | 3.43 s | 16.38 GB | works |

**Reading:** with the daily 12GB weights and KV kept separate, **128k is feasible at ~20 tok/s with Q4 on both
packs**, and with Q8 on IQ2_XS; f16 fails at 128k (IQ2_XS does not finish loading; IQ3_S OOMs) and IQ3_S Q8
OOMs. f16 still fits at 64k on both, barely (IQ2_XS 16.85 GB, IQ3_S 16.91 GB); at 128k the Q4 KV (3.8 GB for
48 layers) is the only format that leaves room. The speed is flat ~20 tok/s from 8k to 128k wherever it fits,
so the context length costs VRAM, not decode throughput, in this configuration. The 1 GiB PLE cache plus SSD
streaming kept `MemAvailable` at 26 GB (IQ2_XS) and ~50 GB (IQ3_S) during the 128k runs.

**Operational note:** the IQ2_XS 128k **f16** attempt is what exhausted the card. `dmesg`
shows `amdgpu 0000:09:00.0: [drm] *ERROR* Not enough memory for command submission!`, then the
desktop's GPU VM contexts (cosmic-comp, cosmic-panel, Xwayland, firefox, losslesscut) were finalized;
cosmic-comp and several applets took SIGABRT-55. The card did **not** reset: `rocm-smi` and
`rocminfo` still see gfx1201, 39 C, ~1 GB used, no ring timeout or VM fault is logged. f16 128k would need
~23 GB of KV plus weights on a 16 GB card, so it must not be run. Q8 128k on IQ2_XS fits (16.80 GB) but leaves
only ~0.3 GB of VRAM; **Q8 64k (16.17 GB, 20.19 tok/s) is the stable Q8 configuration.** IQ3_S Q8 128k OOMs;
Q8 64k (16.20 GB, 21.09 tok/s) fits but has only ~11 GB of host memory headroom.

The **strict planner-budget** variant (12288 MiB for the layer plan, no expert cache, `STRATA_PLAN_KV_EXCLUDED=1`)
is a different and much slower configuration: 16/48 layers (IQ2_XS, 8k/32k), 15/48 at 64k/128k, and 11/48
(IQ3_S) on device, decoding at **6.8-7.1** and **5.6-6.2 tok/s** respectively, flat across 8k-128k; all KV
formats fit at 128k because only those layers' KV is allocated (VRAM 13.5-14.3 GiB). It is useful as a
diagnostic, but the daily 4 GB + 8 GB split is the one that keeps 48/48 layers and ~20 tok/s. The
`STRATA_PLAN_KV_EXCLUDED` environment variable is listed in `strata-config/src/env.rs` as a diagnostic, not a
supported production mode.

**Settlement:** the Qwen4 daily is **IQ2_XS, Q8 KV, 64k**, 4096 MiB dense + 8192 MiB
expert cache, **32 threads**, `--cpu-set none`, PLE stream with **`STRATA_PLE_CACHE_MIB=0`** (the 1 GiB
PLE cache measured slower in the paired runs: 19.4-20.2 vs 21.7, and costs 1 GiB of host RAM), profile +
adapt 128. One 2-rep run: **21.71 tok/s**, prefill 75.2, TTFT 2.17 s, VRAM 16.56 GB; 16 threads/PLE 0
measured 19.71 and 16 threads/1 GiB 20.19, so **20-22 tok/s is the honest range**. **30 tok/s is not
reachable** on Qwen4 IQ2 at 64k with this engine: the 25.6 GB expert set and the 8 GB device cache dominate
(the best Qwen4 number measured is 24.1 at 8k with 16 threads, a 9 GB cache and PLE 0). A 30+ tok/s daily
needs a smaller model: **Qwen3.5-9B (42 tok/s, 5.3 GB)** or **Qwen3-4B (86 tok/s, 2.3 GB)**, whose RSS is
35-45 GB lower; use them for routine agent loops and keep Qwen4 for the hard tasks. On the pinned-home
path, host RAM can only be trimmed by ~1 GB (PLE cache 0) or ~2 GB (32k context plus a 9 GB cache);
**Q5 changes that**: the host LRU is default-on, keeps cold experts in the GGUF, and the same 64k Q8
config runs **11-14 first / 17.4-19.6 warm** at **~20-21 GB system RAM in use** (process RSS 26.2-27.7 GB;
vs ~39-40 GB used on the pinned path) with `MemAvailable` 41-42 GB; `STRATA_HOST_EXPERT_CACHE=0`
restores the 20-22 tok/s pinned path.

### Q5: host LRU cold-expert tier

Implemented and **on by default for `qwen4exp`** when the model is placed per expert:

- **PLE streaming is on by default** (`STRATA_PLE_STREAM=0` disables it) and the PLE row cache defaults to
  **0** (`STRATA_PLE_CACHE_MIB`).
- The **host LRU expert cache** starts empty. Cold experts stay in the GGUF on SSD; on a routed miss the
  expert is copied into a pinned host slot, the page range is dropped from the page cache, and the device
  expert-pointer table is updated. It grows in 8-slot chunks only when it has no free slot; eviction is LRU.
- Defaults: soft ceiling **65% of `MemTotal`**, hard ceiling **85%**, a **2048 MiB** reserve, and growth
  toward the hard ceiling only after 4096 host lookups when the host hit rate is below **80%**. Every
  grant is also bounded by `MemAvailable - reserve` (the practical version of `total - used`: page cache
  is reclaimable and the cold-expert path drops its own pages).
- ~~The adaptive device tier is disabled while the host cache is on~~ **Superseded (ADR 0043 item 7):** the swap, shrink and grow passes now take an expert's bytes from its staged host slot or, if it is not staged, from the GGUF mapping, and a demoted expert points at the shared dummy slot until `ensure_host` stages it. The adaptive pass and the in-place `/v1/vram` resize work in this mode.
- Code: `crates/strata-hip/src/host_cache.rs` (policy + cache), `Mat::load_planned`/`Mat::ensure_host` in
  `mat.rs`, the per-layer id download + `ensure_host` in `model4.rs`, and the `qwen4exp` opt-in in
  `strata-server/src/hip.rs`. Env switches: `STRATA_HOST_EXPERT_CACHE`,
  `STRATA_HOST_EXPERT_CACHE_{SOFT,HARD}_PCT`, `..._RESERVE_MIB`, `..._HIT_PCT`. `host_cache.rs` is in the
  unsafe allowlist (the pinned slots are written from the GGUF mmap; the `GgufSet` outlives the model).
- Unit tests cover the soft/hard/warmup/reserve policy; the full gate passes (770 device tests, 9 skipped).

Measured on the real Swift IQ2_XS at 64k, Q8, 32 threads, 8 GB device cache, profile + adapt 128 (adaptive
tier disabled by the host cache):

| Metric | Pinned-home path | Host LRU (default) |
| --- | ---: | ---: |
| Load time | ~27-45 s | **~10 s** (3 s with a warm page cache) |
| Decode, first 128-token request | ~20.2 | **11-14** (cold) |
| Decode, warm 128-token requests | 20.2 | **17.4-19.6** (6-rep median 18.35) |
| Decode, 494-token prompt, 3 reps | 20.2 | **16.5** (median; max 18.25) |
| System RAM in use after requests | ~39-40 GB | **~20-21 GB** |
| Process RSS after requests | ~53 GB (8k, Q4b) | **26.2-27.7 GB** (64k) |
| `MemAvailable` after requests | 23.4 GB (8k, Q4b) | **41-42 GB** |
| 128k Q8 | 20.0 | **12.2 cold / 16.8 warm**, RSS 25.9 GB |

Host-cache stats on the 64k run: after request 1, 61,704 hits / 24,444 misses (**71.6%**), 11,433 MiB
resident; after request 2, 145,872 / 26,226 (**84.8%**), 12,245 MiB; after request 3, 230,607 / 26,739
(**89.6%**), 12,503 MiB. The soft ceiling is 25,679 MiB; the cache stopped at ~12.5 GB because that was
the working set, not because it hit the ceiling. The hot/cold split is now 8 GB device + ~12.5 GB host
LRU; the rest of the 35.5 GB expert set stays on SSD.

**Reading:** the tier does what it was meant to do — system RAM in use drops by ~19 GB and process RSS by ~26 GB,
load time drops, and repeated queries recover to within ~3-6% of the pinned-home speed. The cost is the cold first
request and the larger-prompt misses (494-token: ~16.5 vs 20.2). The 40% ceiling is a ceiling, not a target; the 75%
expansion is mostly dormant on IQ2_S because the whole cold set is only ~25.6 GB. Prefetch (double-buffered staging of
the next layer's expected experts) is built since Q5b: it measured as a wash and is **off by default**, and the shrink
path is unit-tested only (see Q5b). The gate is `scripts/ci.sh` exit 0 (259 s; 770
device tests, 9 skipped; 1,885 tests total).

**Not measured: IQ3_S.** The daily quality pack's cold set is ~39.8 GiB, so the same 40%-of-`MemTotal` soft ceiling
(~25 GB) would leave about 14 GB more on SSD than IQ2_S does, with a lower hit rate and more SSD traffic; the 75%
expansion would only engage if the host hit rate stays below 80%. Measure IQ3_S (and consider a pack-specific profile)
before switching the daily service to the host-cache path.

*Partial answer from Q7/Q8.* IQ3_S did run under the host cache at 64k Q8 with its pack-specific profile:
decode 19.4-19.9 tok/s, prefill 84-86, **the cache filled to the 25,679 MiB soft ceiling** (5,276,433 hits / 118,227
misses, 97.8%, so the 75% expansion never engaged) and process RSS 40.2 GB; the Q8 gate passed 5/5. That is the
speed/quality side only: a dedicated memory A/B (a settled `MemAvailable`, the working-set size, the cold first request)
was not run, so the "~14 GB more on SSD" expectation is still unconfirmed.

### Q5b: prefetch and shrink follow-up

Two gaps from the Q5 section were built and measured: the double-buffered prefetch of the next layer's experts and a
shrink path for later memory pressure.

**Prefetch.** After a layer's last device call, `model4.rs` stages the *next* layer's predicted experts with the same
`Mat::ensure_host` path the layer itself uses. The prediction is the previous token's routing for that layer (stored per
layer in `HipQwen4::prefetch`), and the current layer's ids are the keep set, so a wrong prediction cannot evict what is
in flight. `STRATA_HOST_EXPERT_PREFETCH` switched it, off by default. **Removed on 2026-12-27** (the user's cleanup) for
the result below; the code is in the history before that date.

Real-pack A/B (Swift IQ2_XS, 48/48 profile/table placement, 64k context, Q8 KV, 32 threads, `--cpu-set none`, 8 GB
expert cache, 4096 MiB layer budget, PLE stream on with cache 0, profile + adapt 128, `strata bench --url`, one
128-token warmup first):

| Prompt / gen / reps | Prefetch on | Prefetch off |
| --- | ---: | ---: |
| 128 / 128 / 6 (twice on: 19.76 and 19.65) | 19.76 (17.78-21.04) | 19.76 (18.37-21.26) |
| 512 / 64 / 3, forward pair | 16.85 | 16.02 |
| 512 / 64 / 3, reverse pair | 18.27 | 18.17 |

**Reading: a wash.** The two on-runs of the 128-token row differ by 0.6%, which is the noise level at 6 reps. The
reverse 512 pair, which is the controlled one (both runs in the same machine state), is +0.5%, inside that noise; the
forward pair's +5% came with a +14% prefill difference, i.e. drift, not prefetch. The reason
is visible in the counters: the misses are **identical to the digit** with prefetch on and off (128-token run:
29,298 / 29,796 / 30,510 cumulative misses after requests 1-3; 512-token run: 36,123 / 36,900), while the hits exactly
double (852,993 -> 1,711,764 after request 3). The prefetch therefore staged **zero** cold experts: it predicts the
previous token's routing for the same layer, which the LRU still holds (hits are 95-98% of lookups), so every predicted
expert is already resident and the staging is a duplicate lookup. It can only hide a read that is not happening, so it
cannot help this engine; keeping it default-on would just add ~1 lookup per real one.

**Shrink.** `HostExpertCache::relieve` reads `/proc/meminfo` at most once per 64 lookups; when `MemAvailable` is under
the reserve it calls `shrink`, which drops whole chunks newest first (skipping any chunk that holds an expert in the
running layer's keep set), points the evicted experts back at the dummy, and returns the bytes to the policy budget so
the cache can grow again later. Two safety rules: a dropped chunk never takes the cache below one live chunk
(`MIN_LIVE_SLOTS`) and never below `keep.len()` live slots, because a shrunk cache cannot grow while it is under the
reserve and a cache with no live slot left could not evict one either, so the request would fail instead of slowing down
to SSD reads. `release` also returns the sub-chunk remainder of a growth grant, so the accounting stays exact.

Unit tests: `the_relief_is_the_shortfall_below_the_reserve`, `the_drop_plan_frees_newest_chunks_until_the_need_is_met`,
`the_drop_plan_never_evicts_a_kept_expert`, `the_drop_plan_keeps_a_floor_of_live_slots`,
`the_drop_plan_ignores_dead_slots`, `a_released_chunk_returns_to_the_budget`, `release_never_underflows`.

**The shrink was not observed on the real pack, and it cannot be reached by the cache alone.** `grant` bounds growth by
`MemAvailable - reserve`, so the cache stops growing exactly where `MemAvailable` reaches the reserve; only *another*
process taking memory can push it under. With the 2048 MiB default on this 62 GB machine that would need ~45 GB of
external pressure, so the path was unit-tested only (superseded: observed on the real pack, found ineffective for a preloaded cache and fixed, see the last section). The honest statement was: the cache gives memory back when the
desktop takes it, not before, and it stops at one chunk rather than failing the request.

**Follow-ups (not done):** a dedicated IQ3_S memory A/B (its 39.8 GiB cold set would make misses common enough to test
the shrink under load; Q7/Q8 only gave its speed and quality under the cache, and it did fill to the 25.7 GB soft
ceiling with 118,227 misses); a prediction that is *not* the last routing (e.g. the next layer's ids from the previous
token are always resident, so the only useful prediction would be a layer further ahead or a frequency-based set, and
that is unmeasured); and a load-time refusal when the reserve is above `MemAvailable`, which today leaves the cache
unable to grow at all (the first request fails with `no slot and the cache cannot grow` instead of starting without the
cache).

### Q6: measured (test only, not a supported configuration)

The official-base Unsloth UD-Q4_K_XL pack is 103.69 GiB on disk (111.33 GB: four shards, 0.01 + 49.72 + 32.80 +
28.80 GB). The `strata models list` header reads `Qwen3.8 Flash Next [qwen4exp] 103.69 GiB`.

1. **Profile/table 48/48:** refused cleanly at load:
   `per-expert placement: the pinned homes of the device layers (73450 MiB) do not fit the available host memory
   (57699 MiB, MemAvailable); ADR 0021 D4`. The non-PLE pack is ~82 GB against ~56 GB available; the refusal is the
   expected limit, and no process was killed.
2. **Layer split:** `strata bench --model ... --device hip --vram-budget-mib 12000 --prompt-tokens 8 --gen 2 --reps 1`
   ran at **prefill 1.23 tok/s, decode 2.09 tok/s**, ttft 6.53 s, load 3.67 s, with **6 of 48 layers** on the device
   (the rest on the CPU). It is a measured limit, not a usable configuration.

This is the expected wall: the 111 GB Q4 pack needs ~82 GB of non-PLE weights; the machine has ~56 GB of available
host memory and 16 GB of VRAM. The 48/48 profile/table placement is ~16 GB over, so a cold-expert SSD tier (Q5) would
be the prerequisite for it; the layer split already runs, just at ~2 tok/s. The 84 GB IQ3_S (Q4) is the largest Qwen4
pack that fits this machine with the PLE on SSD; the 111 GB Q4 is a test fixture, not a supported configuration.

### Q7: UD-IQ1_M A/B

**Pack and revision.** The official `unsloth/Qwen3.8-Flash-Next-GGUF` UD-IQ1_M at revision
`f5d175de2cf7f720d45d6064019a81fcf056e986` (last modified) is **three shards, 68.01 GB (63.34 GiB)**
(0.01 + 39.20 + 28.80 GB), i.e. the queue's 68.0 GB figure; the 74.5 GB in the Unsloth docs/Kaitchup table does not
match this revision. Downloaded to `/var/lib/strata/Strata-data/models/unsloth-iq1_m/UD-IQ1_M/` (disk 866 GB free
after). The Swift IQ2_XS pack stays at 68.15 GB, so the two are the same size on disk.

**Config, both packs.** `strata serve --device hip`, 48/48 layers, context 65536, int8 KV, 32 threads,
`--cpu-set none`, `--set device.expert_cache_mib=8192`, `--set device.vram_budget_mib=4096`,
`--set device.expert_adapt_every=128`, `STRATA_PLE_STREAM=1`, `STRATA_PLE_CACHE_MIB=0`, and **the same Swift IQ2_XS
expert profile** for both (the IQ1_M has no pack-specific one; see the caveat below). Protocol per run: two bench
warmups (128/128, 512/64) and one full pass of the six prompts, then the measured `strata bench --url` at 128/128
(4 reps) and 512/64 (3 reps) and a second pass of the six prompts. Prompts (greedy, `temperature 0`, 256 tokens, the
model's own chat template, thinking left on as the template defaults to): a two-train meeting problem, trailing zeros
of 200!, a `parse_csv_i64` function with tests, a bug-fix of a substring function, "why a KV cache" and bf16-vs-fp8.
The texts are in `/tmp/opencode/q7-*` (not committed).

**Warm results** (two runs per pack; decode/prefill tok/s):

| Metric | IQ2_XS A | IQ2_XS B | IQ1_M A | IQ1_M B |
| --- | ---: | ---: | ---: | ---: |
| Prefill, 128/128 | 76.95 | 78.41 | 83.30 | 85.29 |
| Decode, 128/128 | 20.77 | 20.93 | 20.46 | 20.75 |
| Prefill, 512/64 | 71.92 | 75.64 | 83.93 | 85.88 |
| Decode, 512/64 | 19.40 | 19.86 | 19.81 | 19.44 |
| TTFT, 128 / 512 | 2.11 / 6.87 s | 2.07 / 6.53 | 1.95 / 5.89 | 1.90 / 5.75 |
| Process RSS | 38.19 GB | 37.83 GB | 37.51 GB | 37.66 GB |
| `MemAvailable` | 33.8 GB | 34.4 GB | 35.0 GB | 35.0 GB |
| VRAM used | 15.62 GB | 15.62 GB | 15.97 GB | 15.97 GB |
| Host LRU resident | 23,515 MiB | 23,515 MiB | 22,727 MiB | 22,727 MiB |
| Host misses (cumulative) | 50,826 | 50,826 | 49,971 | 49,971 |

Load: IQ2_XS 2.1 s warm page cache, IQ1_M **20.3 s** on the first load after the download (cold); the IQ1_M logs
"48 of 48 layers on the device" and runs under the same host-cache mode. One extra IQ2_XS run executed right after the
IQ1_M had filled the page cache read 20.02/17.51 decode and 67.1/66.1 prefill, which is the variance band of that pack
when its own pages are cold — the per-prompt decode spread is 17.1-19.9 tok/s for IQ2_XS and 17.4-19.9 for IQ1_M.

**Reading.**

- **Decode is a wash** (20.5-20.9 at 128 tokens, 19.4-19.9 at 512 for both). The 1-bit pack does not decode faster
  even though its experts are ~30% fewer bits per weight: with the host LRU answering 99.3% of lookups from pinned
  RAM, decode is not expert-IO bound (as it was when the cold tier was SSD-only); the dense layers, attention and
  launch count dominate, and IQ1_M's dequantisation is more work per byte.
- **Prefill is 9-17% faster on IQ1_M** (83.3-85.9 vs 67.1-78.4, and TTFT 5.8-5.9 s vs 6.5-6.9 s at 512): the prompt
  path reads each selected expert once per 256-row tile, so the smaller expert bytes do pay there.
- **Memory**: IQ1_M uses ~0.5 GB less RSS and leaves ~0.6-1.2 GB more `MemAvailable`, at the cost of ~0.35 GB more
  VRAM (it needs the same 8 GB expert cache with smaller slots, so more of the device cache is spent on the dense
  side, plus the official pack's Q8_0 hyper-connection matrices).
- **Output sanity**: both packs answer 200! -> 49 with the right derivation, produce the same bug analysis, and write
  coherent general text; no degeneration or repeated loops. One IQ1_M answer stopped at 216 tokens on EOS where
  IQ2_XS ran to the 256-token cap. This is a sanity check, not the Q8 task benchmark.
- **No KLD ranking**: IQ1_M's card says mean KLD 0.3147 vs base BF16 and IQ2_XS 0.3413 vs Swift BF16, from different
  references; those numbers are not comparable and are not used to rank the two here.

**Verdict.** The official UD-IQ1_M is not a decode upgrade over Swift IQ2_XS on this machine (same 20-21 tok/s at 64k
Q8 with the host LRU), but it is a real prefill upgrade (~+10-15%) at the same disk and host-memory size. Keep both
(136 GB, they coexist): IQ1_M for long-prompt/agent traffic, IQ2_XS unchanged as the alternative.

**Caveat.** The IQ1_M ran with the *Swift* profile, not a pack-specific one, and its adaptive tier is off under the
host cache; a profile trained for it (pinned path, like IQ3_S's) could move the hit rate and the cold-start numbers,
but the steady-state decode is not expert-bound, so it is unlikely to change the verdict. Not measured: IQ1_M on the
pinned (no host cache) path, and the 1-bit pack's quality beyond the six-prompt sanity check (Q8).

### Q8: small agentic quality gate

**Harness.** Five single-shot tasks, all auto-checked: the answer's fenced code block (or the whole answer for the JSON
task) is extracted and executed. Python runs under `python3` with fixed asserts, Rust is compiled with `rustc -O` and
run with its asserts in `main`, the bash script runs in a temp directory (three `.txt` files, one existing `.bak` clobber
pair, one subdirectory), the JSON is parsed and compared key by key. The checkers were validated **before any model
ran**: each passed a reference solution and failed a deliberately wrong one (the original buggy Kadane, a merge that
does not merge touching intervals, `count` as a string, an `mv -f` that clobbers the existing `.bak`). Sampling:
greedy (`temperature 0`), `reasoning_effort: low`, `max_tokens` 1024, each pack's own chat template — the prompt token
counts are identical across all four packs (123 / 110 / 154 / 145 / 131), so the templates and tokenizers agree.
Configs as Q7 (48/48, 64k, int8 KV, 32 threads, host LRU on, profiles as noted); the Q4 pack is Q6's layer split
(6 of 48 layers, 12 GB budget, no per-expert placement) and is a **quality** result from the same weights, not a usable
configuration.

**Tasks.** (1) `py-merge`: merge integer intervals, touching ones merge, input not mutated. (2) `rs-longest`:
`longest_unique` against five cases including `"pwwkew"` and `""`. (3) `py-kadane`: explain and fix a Kadane that
returns 0 for an all-negative list. (4) `json-files`: one JSON object with exactly `files`/`count`/`total_bytes`/
`largest` and exact values. (5) `bash-rename`: rename `*.txt` to `.bak`, skip a file whose `.bak` exists, no recursion,
print the count.

| Task | Swift IQ2_XS | unsloth UD-IQ1_M | Swift IQ3_S | UD-Q4_K_XL (6/48) |
| --- | --- | --- | --- | --- |
| py-merge | PASS 532 tok / 96 s | PASS 792 / 115 | PASS 339 / 162 | PASS 513 / 197 |
| rs-longest | **FAIL** 531 / 50 | PASS 1443 / 146 (see note) | PASS 1013 / 209 | PASS 504 / 200 |
| py-kadane | PASS 228 / 21 | PASS 287 / 23 | PASS 229 / 96 | PASS 296 / 225 |
| json-files | PASS 177 / 20 | PASS 177 / 14 | PASS 182 / 64 | PASS 147 / 157 |
| bash-rename | PASS 506 / 36 | PASS 514 / 30 | PASS 513 / 98 | PASS 475 / 296 |
| **Score** | **4/5** | **4/5 at 1024, 5/5 at 2048** | **5/5** | **5/5** |
| Tokens for the 5 | 1,974 | 3,213 | 2,276 | 1,935 |

Note on IQ1_M's Rust task: at the 1024-token cap it produced **only reasoning** (1024 tokens, `finish_reason: length`,
empty answer, so the checker counted a fail); re-run with `max_tokens` 2048 it answered correctly in 1,443 tokens. That
is a budget/verbosity difference, not a wrong answer, and the row above reports both.

**The one quality failure.** Swift IQ2_XS's `longest_unique` used `usize::MAX` as the "not seen" sentinel and then
compared it with `left`:

```rust
if last_seen[c] >= left { left = last_seen[c] + 1; }
```

For a byte never seen, `usize::MAX >= left` is true, so `left` becomes `MAX + 1`; in release it wraps to 0, and the
window silently reopens (`"pwwkew"` returned 4, the test asserts 3). The trace in its reasoning shows it believed the
sentinel comparison was safe. IQ3_S, UD-IQ1_M and UD-Q4_K_XL all wrote the `>= 0`-guard form correctly.

**Reading.** On this gate the 1-bit and 2-bit packs are **not visibly degraded**: one failure in 20 task runs, on one
task, with the 3-bit and 4-bit packs clean. That does not reproduce Kaitchup's "even Q2 degrades on agentic coding", and
the honest statement is that **five single-shot greedy tasks are a weak instrument** (no tool calls, no multi-turn
agent loop, no repo edits, `n = 5`); a task suite with real edits and a patch/test loop would be needed to see the
degradation the public studies report. What the gate does show is a cost difference: UD-IQ1_M spends ~60% more thinking
tokens for the same five tasks (3,213 vs 1,974 / 2,276 / 1,935). The wall times include each pack's cold host-cache
phase (fresh load, no warmup pass), so they are not a speed comparison — the warm numbers are in Q7.

**Verdict.** No quality reason from this gate to drop IQ2_XS or UD-IQ1_M; IQ3_S and UD-Q4_K_XL are clean and the 4-bit
pack is on par (consistent with Kaitchup's summary). Recorded as a measured, narrow result, not as an agentic-coding
benchmark.

### Freshbench sweep of the three packs (Q7 follow-up)

Request (user): "do the freshbench sweep with both Swift and Unsloth models". The pipeline is
`~/src/local-setup/freshbench/rusty-strata-eval/rs_bench.py` (the same harness as the runs;
results in `results/Qwen3.8-Flash-Next_*.json`, scratch, not committed). Method deviations, all deliberate:

- **Daily placement instead of the flat 12288 MiB cap.** With the harness's default the `qwen4exp` packs load in the
  strict-planner mode (16/48 layers, Q4d's 6.8-7.1 tok/s diagnostic), not the configuration we serve. Added a repeatable
  `--set` and ran `device.vram_budget_mib=4096` + `device.expert_cache_mib=8192` + the pack's profile + adapt 128, KV
  separate, as Q4d/Q5/Q7.
- **`--warm-passes 2`.** The harness measures two 256/512-token scenarios after a 16-token warmup; for an SSD-streamed
  expert cache that is the cold fill (a smoke run read **3.1 / 6.7 tok/s**). The measured pass now runs after two
  discarded passes, so the numbers are the steady state of the harness's own scenarios.
- `--ctxs` and `--start-timeout` added for the same reason (long-context loads can hang instead of failing fast).

All three: 48 of 48 layers, 64k context, **f16 KV** (the sweep's format), 32 threads, host LRU on, 2 warm passes.

| pack (disk) | weights VRAM | tok/s @8k/32k/64k | 128k/256k | quality check | HellaSwag/WinoGrande (gen. MC) | freshbench | RWS | wall |
| --- | ---: | --- | --- | --- | --- | --- | ---: | ---: |
| Swift IQ2_XS (68.15 GB) | 13.57 GB | 16.4 / 16.1 / 16.5 | fail / fail | 76 s, pass | 96.8 / 84.3 | **7/7** | 88.2 | 41 min |
| Swift IQ3_S (83.74 GB) | 14.76 GB | 13.4 / 13.6 / 13.5 | fail / fail | 82 s, pass | **97.0 / 87.3** | **7/7** | 88.4 | 49 min |
| unsloth UD-IQ1_M (68.01 GB) | 14.24 GB | **17.2 / 17.2 / 17.3** | fail / fail | **58 s**, pass | **97.0** / 85.3 | **7/7** | **90.8** | 42 min |

Peak VRAM at 64k: 15.80 / 16.68 / 16.15 GB. The weights-alone figures exceed the 12 GB budget because they include the
KV cache and scratch at context 2048 (the artifact measures the same way). **128k and 256k fail for all three at f16 and
at the f32 fallback**: `error: --device hip: device: HIP malloc failed (2): out of memory`. f16 KV at 128k needs ~23 GB
(Q4d's incident); the practical 128k config stays KV Q4 (Q4d), which the sweep does not test.

**Reading.** The three packs are flat 8k-64k (48/48 layers everywhere: nothing moves to the CPU). IQ1_M is the quickest
(+5% over IQ2_XS at 8k, +7% at 64k) and has the fastest quality check; IQ3_S is the slowest of the three at this
protocol (-18% vs IQ2_XS) but the best on both MC columns and ties 7/7 on freshbench. These speed rows are **not** Q7's
19-20 tok/s: the harness's two scenarios after a fresh load never warm a 40 GB host cache, so what they measure is
"fresh-server responsiveness" — the state a server is in right after a restart. Q7's longer warmup remains the number
for a settled server.

**Policy change the sweep forced (defaults and the grant rule).** At the old soft ceiling (40% of `MemTotal`
= 25.7 GB) IQ3_S's 39.8 GiB cold set could not fit, and a *distinct-prompt* workload thrashed it: 4200 misses and 6-11 s
TTFT per 250-token MC request against 95 misses and 1.2 s for IQ2_XS (whose 25.6 GiB set just fits). At 40% the IQ3_S
speed rows read 12.2 / 11.5 / 11.7; raising the ceilings to **65% / 85%** (user's call: ~16-22 GB stays free, and 85%
under pressure) made them 13.2 / 13.6 / 13.5 and halved the MC wall time. The second half of the fix is in the grant
rule: the soft/hard percentages only bind if the cache can reach them, and `grant` used to require
`MemAvailable - reserve >= granted`, which converges to about **half of RAM** because `MemAvailable` already excludes
what the cache holds. It stopped IQ3_S at 28.7 GB. `grant` now bounds each chunk by that headroom (the reserve stays
free) and caps the total at the ceiling: the cache reached **39,706 MiB of the 41,728 MiB ceiling** — the whole cold
set — and the MC phase dropped from 39 to 31 min. IQ2_XS (25.6 GiB) and IQ1_M (25.0 GiB) never reached the old clamp,
so their rows were unaffected, and their speed numbers are unchanged within noise across the three policy runs
(16.6/16.7/16.4 -> 16.4/16.1/16.5).

**Rerun (HEAD `120b752`, after speed pass 2):** the same three rows now read 27.5/27.2/27.2 (IQ2_XS), 21.9/21.9/start failed (IQ3_S) and 27.5/27.3/27.0 (UD-IQ1_M) tok/s, with MC and freshbench unchanged item for item; the table above is the state. Details, and the IQ3_S 64k start failure (VRAM margin, 7680 MiB cache works): `research/local-setup-benchmarks.md` ("Third run").

**RWS caveat.** The RWS column is only comparable within this harness (generative MC, no logprobs) and its patience term
uses the quality-check wall time: IQ2_XS's 88.2 vs 88.4 moved only because the qc request took 76 s instead of 51 s in
the earlier run. Treat it as +/-3.

**Verdict on "IQ3_S is a very good quant with reasonable memory and sort-of-fast responsiveness":** yes, with the
ceiling fix. It is the best of the three on quality (KLD 0.145, MC 97.0/87.3, 7/7, Q8 5/5), holds its whole expert set in
the new 65% ceiling (39.7 of 41.7 GB, RSS ~40 GB), and delivers 19.4-19.9 tok/s on a settled server or 13.5 tok/s
right after a fresh load. The caveats stand: it is the slowest of the three in a cold-server sweep, it needs the 65%
ceiling (i.e. ~40 GB of pinned RAM), and 128k still requires KV Q4.

## Disk plan

- Current free: **866 GB** after the UD-IQ1_M download (68.01 GB, Q7), on top of the IQ3_S (78 GiB) and
  UD-Q4_K_XL (104 GiB) ones. Kept: Swift IQ2_XS 68 GB, unsloth UD-IQ1_M 68.01 GB, Swift IQ3_S 78 GiB, Qwen3.8
  UD-Q4_K_XL 104 GiB (test fixture), Qwen3-4B 2.3 GB, Qwen3.5-9B 5.3 GB, Qwen4 MTP 6.5 GB and the tokenizer pack
  1.5 GB. The IQ3_S pack-specific profile is 175 KiB next to the pack; the IQ1_M has none (it used the Swift profile).
- Run one pack at a time so the speed and memory measurements stay clean: the page cache after a fresh download or a
  run of another pack moves the measured decode by up to ~10% (Q7 saw 20.0 vs 20.9 tok/s on the same pack).
- Do not delete the kept models without explicit confirmation.
- If Q4/Q6 is run, keep the pack after recording the result unless a later item needs the space.

## References

- Edge0-145B blog: tiered loading (hot experts in VRAM, ~40 GB expert library in system memory, ~48 GB vocabulary on
  SSD), overlap, CPU+GPU, speculative decoding. The 29 GB/80 tok/s numbers are for a different shared-expert
  architecture and are not a target for Qwen3.8-Flash-Next.
- Unsloth Qwen3.8 page (`/docs/models/qwen3.8`): the Nov 11 Dynamic V3.1 update is for **Qwen3.8-27B**, not
  Flash-Next; the useful parts are the RAM+VRAM ≈ quant-size rule and the "disk offloading is much slower" caveat.
- Unsloth Qwen3.8-Flash-Next page (`/docs/models/qwen3.8-next`): the PLE/Ngram SSD mmap tip, the 1-bit/2-bit/3-bit/4-bit
  KLD table, MTP.
- Swift GSQ-RCO GGUF card: IQ2_XS 68.15 GB, development KLD 0.3413 vs Swift BF16; IQ3_S 83.74 GB, KLD 0.1447.
- Unsloth UD-IQ1_M: 68.0 GB current HF shards (74.5 GB in the docs/Kaitchup table), top-1 79.691%, mean KLD 0.3147 vs
  base BF16.
- Kaitchup: Qwen3.8 Flash Next GGUF study (non-agentic 95% recovery; agentic Q2 degradation; UD-Q4_K_XL and GSQ-RCO
  IQ3_S on par; IQ3_S recommended); the 27B Q1 warning is not a Flash-Next result.
- Local measurements: Swift IQ2_XS 23.9 decode tok/s, 45-49 prefill with profile/table; 17.8/70.6 on the per-tensor
  placement; 68 GB pack, 8 GB expert cache, 48/48, context 8192, f16 KV. The Q1/Q2 A/B: PLE gather 0.278 s
  (off) -> 0.006 s (on) for 1,600 rows, server decode 22.2 -> 23.4 tok/s, shard-1 resident 5.73 -> 4.64 GB after three
  requests.

## Cold-start decomposition and the pre-pin experiment

Question: why is the first request after a load slow (TTFT 74-83 s for 2,459 tokens, against 36-40 s warm)? New counters
(committed in `705e77b`, printed in the `host expert cache:` log line) split it on IQ3_S, dump off:

| part | seconds |
| --- | ---: |
| staging missed experts from the GGUF (29.5 GB) | 7-9 (about 4 GB/s: the SSD, file layout and btrfs are not the limit; the files carry the no-compress attribute, are 100% uncompressed and 16 extents long) |
| allocating the pinned host chunks (hipHostMalloc of 8 slots, ~5.6 MiB each) | 31 originally, 20-26 after dropping the zero-filled `Vec` and copy (`Hip::buffer_host_uninit`) |
| the rest of the cold gap | ~12 s, **not identified** |
| warm prefill | 56-69 tok/s |

Experiments that did **not** pay (all reverted, nothing of them is in the tree):
- Standalone pinning benchmark (hipcc): with free memory a single thread pins 4.4-6.3 GB/s (5.6 MiB chunks 30% slower than 32-512
  MiB); with the page cache full, 2.0-2.5 GB/s whatever the thread count or chunk size. An early "4 threads = 4x" reading was a
  measurement artefact (the first run paid the page-cache reclaim); the claim was withdrawn.
- Dropping the tensor's page cache before the first chunk doubled the benchmark rate (4.3 vs 2.2 GB/s) but not the service's
  pinned allocation (22.5 s, inside the 20-26 s noise).
- A background pre-pin pool started by the first request (chunks of 32 slots): 4 threads **harmed**: 29 GB took 243 thread-seconds
  (0.5 GB/s aggregate, kernel memory-lock contention, swapping), cold TTFT 127 s; pinning the whole 41 GB soft cap swapped and the
  request failed after 326 s; 1 thread pinned 29 GB in 7.4 s but cold TTFT stayed 73 s (no gain). Decision: not built.
- The user accepts ~60 s with 2-3 stutters on a cold first request; a shortened-to-nothing alternative was not found.
- a different approach did pay: staging the profile's hottest cold experts at load
  (`STRATA_HOST_EXPERT_PRELOAD_MIB`, default 16 GiB; `upstream-speed-gap.md`, "resident budget"): IQ2_XS first-pass decode
  +50% from an empty page cache, five requests 7 s sooner, load ~10 s longer; IQ3_S 64k: a 2,644-token first prompt's TTFT 108 -> 83 s, same peak memory.

Harness note: opencode (`Strata/swift-1.5-iq3_s`) sends ~13.4k tokens of system prompt and tools; its first turn took 818 s to first token cold (16 tok/s)
and later turns 38-187 s. A delegated 150-line Rust module (T1, calibration histogram) was not produced within the 25-minute cap
and was written directly. For this machine, delegation needs short, self-contained prompts.

## IQ3_S under the default-on host LRU cache (measured; closes "not yet measured on IQ3_S")
Swift GSQ-RCO IQ3_S (83.74 GB), `strata serve --device hip` 48/48 layers, context 65,536, int8 KV, 32 threads, `--cpu-set none`, `device.vram_budget_mib=4096`, **`expert_cache_mib=6144` (not the 8192 of Q7: kept lower so the desktop keeps VRAM headroom)**, `expert_adapt_every=128`, the pack's `iq3s-profile.bin`, `STRATA_PLE_STREAM=1`, `STRATA_PLE_CACHE_MIB=0`. Binary of `8ee58876`. Protocol: two warm-up benches, then `bench --url` 128/128 (4 reps) and 512/64 (3 reps); one server start per arm, so one run per arm (no repeats).

| arm | load | decode 128/128 | decode 512/64 | prefill 128 / 512 | MemAvailable after | system used |
|---|---|---|---|---|---|---|
| host LRU (default) | 39 s | 30.4 (29.6-31.0) | 28.7 (28.0-31.6) | 59.9 / 74.2 | 27.5 GB | 36.7 GB |
| pinned (`STRATA_HOST_EXPERT_CACHE=0`) | 207 s | 31.0 (28.3-32.5) | 30.7 (27.6-32.0) | 75.2 / 78.9 | 10.9 GB | 53.3 GB |

- The LRU arm costs about 2-7% decode and 5-20% prefill against the pinned arm, for **16.6 GB more free memory and a 5x faster load**. The ranges overlap, so the decode gap is within the noise of a single run per arm.
- **Why these figures (28-31 tok/s) are far above Q7's 19.4-19.9: the engine got faster, not the protocol (bisected).** The identical protocol, LRU arm, 6144 MiB, one run per build: `2e2dcd30` (11-17, the start of speed pass 2) **17.6** decode at 128/128 and 15.1 at 512/64 (matches the doc's 17.4); `3eac892a^` (11-22) **26.1 / 23.6**; `b5c94f49` (11-24) **27.8 / 22.3**; HEAD **30.4 / 28.7**. HEAD with `expert_cache_mib=8192` gave 30.2 / 30.2, so the cache size is not it. The steps follow the git history: speed pass 2 (11-17/18: exact int8 attention 4.4x faster, skipped Q8_0 quantisations +7.5%, ~15 fusions, hyper-connection matrices at Q8_0 freeing 768 MiB for experts at about +0.6 tok/s per GiB) and the 11-23/24 work (preload from the profile, demoted experts staged during the swap pass +6-10% warm, polling the routing read-back +2%, the FFN quantisation fusion +3%, more fusions). Which commit is worth how much was not bisected below that; the step 11-17 -> 11-22 is the largest (+48%) and was not split further.
- The LRU arm's last request logged 145,545-1,248,621 host-cache events per request (miss counts in the server log; the exact field is truncated in the capture); the cache had not reached its 65% soft ceiling (37 GB used system-wide, 30 GB shared).
- Not measured: Q8 quality on this run, long context, a second run per arm.

## The shrink path on the real pack: found ineffective, fixed
Before this the shrink was "unit-tested only". Observed on Swift IQ3_S (config of the section above, `STRATA_HOST_EXPERT_CACHE_RESERVE_MIB` set 18 GB under the current `MemAvailable` so the cache grows to about 17 GB, then a separate process holding and touching 8 GB):
- **Before the fix:** `MemAvailable` fell to 34.7 GB against a 42.5 GB reserve and the resident cache stayed at 16,548 MiB (a debug build showed the check firing 1,300+ times with 7.6 GB of need and freeing 0 MiB on 90% of the calls, 477 MiB in total). Cause: the load-time preload (`HostExpertCache::preload`) staged the hottest experts as **one chunk per matrix** (134-177 slots); the running layer's experts are the hot ones, so each big chunk held one of them and `drop_plan` skipped it. Only the later 8-slot chunks could be shed.
- **Fix:** `preload` grows in `CHUNK_SLOTS` (8) chunks. Regression test `a_preloaded_cache_gives_memory_back_under_pressure_with_the_same_logits` (`host_preload_hip.rs`, qwen4exp fixture with 64 experts; the stock 8-expert fixture sits under the 8-slot live floor and can never shrink): 0 bytes given back before, all but the floor after, logits bit-equal to the run without pressure.
- **After the fix, real pack:** resident 13,207 -> 5,345 -> 3,658 -> 3,884 MiB over three benches under the 8 GB of pressure, `MemAvailable` back to 41.1-41.8 GB (reserve 41.8 GB); decode fell to 5.4-6.7 tok/s (the experts are re-read from the file, misses 227k -> 381k), which is the intended trade: it protects the desktop's memory, not the speed. The preload itself took 8.3 s for 8,422 experts / 16,383 MiB, pinned chunk allocation 0.13 s. **Single run; not repeated; the pre-fix load time of the same preload was not measured**, so a change in load time from the smaller chunks is unquantified.
- **Not addressed, seen:** every cache sheds the whole current shortfall on its own check, so a burst of checks can overshoot before `MemAvailable` updates (resident ended near 3.7 GB where about 5 GB would have covered the 8 GB, partly because the external process also displaced page cache). It converges, and the cache regrows once memory is free, but it is more aggressive than needed.
- **Caveat found (S19-R171):** until `82c1aebf`, a miss in a cache smaller than a layer's working set could evict an expert of that same layer, so the device read zeros for it (wrong logits, no error). The shrunken runs above (resident 3.7-5.3 GB) and the 40% IQ3_S thrash run are in that regime and may have computed with zeroed experts; the text was not checked against a reference there, and the packs are gone, so this is **unverified either way**. Runs at the default caps without pressure did not shrink below a layer's set and should not have been affected. Since the fix, a miss never evicts the layer's own experts, the cache grows past its soft cap for the working set within the `MemAvailable - reserve` headroom, and with no headroom the request fails cleanly.

## Q1 follow-up: a token's streamed rows are read in parallel
With streaming on, `ple_embedding_after` reads the token's rows (16 for Swift, `(ngram - 1) * heads_per_ngram`) on rayon, each into its own head's slice, instead of one after another: one storage latency a token instead of one a row. Page-cache mode (`STRATA_PLE_STREAM=0`) keeps the serial loop. Bit-identical (`the_ple_row_streamer_keeps_the_embeddings_identical` now also checks the uncached streamed path). Measured on Qwen4-35B-A3B only (decode +1.6 tok/s mean over four settled requests, equal to the page-cache figure; `qwen4-35b-a3b.md`); not measured on Swift.
