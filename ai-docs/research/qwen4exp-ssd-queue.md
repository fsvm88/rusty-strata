# `qwen4exp` storage tiers and pack comparison

The 48-layer `qwen4exp` packs (Swift IQ2_XS / IQ3_S, Unsloth UD-IQ1_M / UD-Q4_K_XL, 68-111 GB) on a 62 GB RAM,
16 GB VRAM, NVMe (~4.6 GB/s) machine. **All timings and quality figures were measured with the retired HIP backend,
and these packs are no longer on this machine.** The labels Q1-Q8 are cited by code and ADRs.

## Q1/Q2: PLE table streaming (current behaviour, CPU reference and Vulkan loaders share it)

- The 28.8 GB PLE table is read 16 rows a token. With `STRATA_PLE_STREAM` (default on) the engine advises the table
  random-access and reads rows with positioned reads (`pread`, cached rows inline through `preadv2(RWF_NOWAIT)`, the
  rest on rayon), keeping it out of the process's resident set; `STRATA_PLE_CACHE_MIB` (default 0) adds a dequantised row
  cache. Embeddings are bit-identical either way.
- `MADV_DONTNEED` on a file mapping only unmaps: the page cache keeps the pages. An early per-row drop cost ~8 us a row
  in TLB shootdowns and was removed (S19-R166). The load still advises the table once.
- No speed change of note on the 68 GB pack; the value is that a pack whose non-PLE part is ~55 GB fits. A 1 GiB row
  cache measured slower than none.

## Q5: host LRU cold-expert tier

Cold experts stay in the GGUF; a routed miss copies the expert into a host cache with a soft ceiling of 65% of `MemTotal`,
a hard ceiling of 85% (used only while the host hit rate is below 80%) and a 2,048 MiB reserve under `MemAvailable`
(`STRATA_HOST_EXPERT_CACHE*`). `STRATA_HOST_EXPERT_PRELOAD_MIB` (16 GiB) stages the profile's hottest non-resident
experts at load. The Vulkan implementation is `strata-vulkan/src/qwen4_host_cache.rs`.

- Against pinning every expert: ~19-26 GB less host memory and a load several times faster, for 2-7% of decode and 5-20%
  of prefill on a warmed server; a cold first request is much slower.
- The soft ceiling was 40% at first: a 39.8 GiB cold set then thrashed (~8 s time to first token per distinct prompt).
- Preload on a first pass from an empty page cache: decode +50%, load ~10 s longer.
- Cold start was dominated by pinned-memory allocation; a background pre-pinning pool made it worse.
- Next-layer prefetch from the previous token's routing staged nothing (the LRU already held it).

## Q4/Q7/Q8: packs compared

Configuration: 48 of 48 layers, 64k context, int8 KV, 8 GiB of experts on the card.

| Pack | Disk | Decode (warm) | Prefill | Vendor KLD vs its BF16 | Q8 gate |
|---|---:|---:|---:|---:|---|
| Swift IQ2_XS | 68.15 GB | 19.4-20.9 | 67-78 | 0.341 | 4/5 |
| UD-IQ1_M (rev `f5d175de`) | 68.01 GB | 19.4-20.8 | 83-86 | 0.315 (other reference) | 4/5 at 1024 tokens, 5/5 at 2048 |
| Swift IQ3_S | 83.74 GB | 19.4-19.9 | 84-86 | 0.145 | 5/5 |

The KLD figures are the vendors' own against different references and do not rank the packs. Later engine work raised all
three well above these speeds. The Q8 gate is five single-shot auto-checked coding tasks, a weak instrument.
IQ3_S cost more host memory (7.6-9.9 GB free on the pinned path) and needs its own profile for a good cold hit rate,
which changes nothing in steady state.

## Q6: UD-Q4_K_XL (111 GB) is beyond this machine

Per-expert placement refused it at load (pinned experts over `MemAvailable`); a 6-of-48 layer split decoded at ~2 tok/s.

## Limits found

- **f16 KV at 128k must not be run on 16 GB:** it needs ~23 GB and once exhausted the card, killing desktop GPU
  contexts. 128k fits with Q4 KV (~20 tok/s), and Q8 only barely on IQ2_XS.
- MTP and prompt-lookup drafting read 2.8-6.2 tok/s on these packs.
- A lookup verify window accepted 84% of drafts and was still slower than plain decode (13 against 23 tok/s).
