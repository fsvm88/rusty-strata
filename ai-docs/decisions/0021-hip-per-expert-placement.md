# ADR 0021: per-expert placement, slot pool, swaps and host cache

Status: **accepted; live in the Vulkan `qwen4exp` engine** (`strata-vulkan/src/qwen4.rs`, `qwen4_host_cache.rs`,
`strata-server/src/vulkan.rs`). Designed for the HIP engine, which is retired
([0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)). Config surface: [0018](0018-expert-cache-on-the-device.md);
governor: [0056](0056-vram-reserve-governor.md). The labels D1-D10 and "stage N" are kept because code and specs cite them.

## Context

Placing each fused expert tensor whole leaves no per-expert location and no way to move one expert. Per-expert residency
lets the hot experts use the video memory.

## Decision

- **D1/D2, indirection:** kernels reach each routed expert's matrices through per-slot device addresses, not by
  multiplying the expert id into one buffer.
- **D3, D4, stage 2:** a ranking decides what is preloaded: recent route counts, else the profile
  (`device.expert_profile`, stage 2's load-time input), else saved lifetime counts. Non-resident experts have no pinned home: a miss is staged from the host cache or from the mapped GGUF.
- **D5, segments:** slots live in segment buffers. Layers with the same matrix layout form a size class that shares
  slots; the budget gives each class its share. `device.expert_segment_mib` sets the segment size (minimum 64 MiB). Unset,
  a segment holds at most 512 MiB, 64 slots or a quarter of the class's experts.
- **Eviction:** least recently used, but the top-ranked experts of each class are evicted only when nothing else fits, so
  a prompt prefill does not flush them; the ranked placement is restored after a prefill.
- **D6, swap rule:** `strata_engine::expert_plan::plan_swaps` is a pure function: per layer, at most `max_swaps` times,
  swap the hottest non-resident expert with the coldest resident one if strictly hotter; ties go to the lowest id. The
  engine also fills empty slots with the hottest non-resident experts.
- **D7, boundary:** a pass runs between requests, or once inside a request as in 0018.
- **D8:** placement does not change which experts are computed; bit invariance is limited as stated in 0018.
- **D9, counts:** routed uses are counted per (layer, expert); hits and misses come from the slot lookups. The server
  multiplies its counts by 7/8 at each request-start pass, so the ranking and the saved profile are recency-weighted
  (the one mid-request pass of 0018 reads the engine's undecayed counts); lifetime counts are saved separately.
- **D10, resize in place (stage 5):** the sequence and prefix cache survive. With one size class, a shrink drops whole
  trailing segments (not the coldest) and may free up to one segment less than asked, and a grow appends segments. With
  several classes, the pool is freed and rebuilt **empty**, then refilled by later traffic or preload. A grow preloads new
  slots from the ranking.

## Host LRU cache (stage 6)

`STRATA_HOST_EXPERT_CACHE` (on by default) keeps cold experts of the GGUF in an LRU of host buffers, preloaded from the
profile (`STRATA_HOST_EXPERT_PRELOAD_MIB`, default 16,384). Ceilings are 65% (soft) and 85% (hard, only when the hit
rate is under 80% after 4,096 lookups) of `MemTotal`, and every grant keeps `MemAvailable` above a 2,048 MiB reserve.
Under memory pressure the coldest entries are dropped. `STRATA_HOST_EXPERT_CACHE=0` makes a miss read the mapped GGUF.

## Alternatives

Slot index plus two bases (needs one contiguous slab per matrix, so a segment cannot be freed alone); one pool rebuilt on
resize (needs old plus new video memory when it is short; the several-class case does rebuild, but frees first and so
loses the contents); one allocation per slot (too many allocations); pinning a home
for every expert (RAM equal to all routed experts).

## Evidence and limits

- Synthetic tests: `qwen4_adapt.rs` (counts, per-class packing, swap bound, host cache), `vulkan_qwen4.rs` (resize keeps
  the text, governor tick).
- Measured on the retired HIP engine, not re-run on Vulkan: decay 7/8 was best or within 1 point of best among 1/2..none
  on Qwen3-30B (84.8-85.8% hit rate on the new topic, one run each); the host cache held the Swift IQ2_XS run to ~20 GB
  system RAM against ~40 GB pinned ([qwen4exp-ssd-queue](../research/qwen4exp-ssd-queue.md), all HIP).
- Cross-layer slot rebalancing is not built. Its ceiling on Qwen3-30B was about 1.9 points of hit rate.

**Invalidated if** routing changes faster than the decay half-life (passes would churn), or the class rebuild's empty
pool costs more than it saves.
