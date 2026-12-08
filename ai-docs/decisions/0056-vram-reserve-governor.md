# ADR 0056: a reserve-governed, elastic device expert cache (PROPOSED, not built)

Status: proposed (design agreed with the user); nothing implemented. Builds on ADR 0021 stage 5 (in-place
resize, `expert_shrink_pass` / `expert_grow_pass`, `POST /v1/vram {reserve_mib}`) and S19-R071 (`device.vram_reserve_mib`, applied at
load only).

## Context
- The expert cache is sized by a fixed `device.expert_cache_mib`. That is a guess about everyone else's use of the card: at 7,168 MiB the
  like-for-like left 2,990 MiB free on a quiet desktop (ADR 0051), but the desktop does not stay quiet.
- The desktop's VRAM, from GreptimeDB (`strata_vram_used_bytes{origin="testbox"}` is the whole card's used VRAM; samples under 4.6 GB
  are the desktop alone, ~7,000 one-minute maxima, the idle strata service's ~140 MiB included): mean 1.7 GB, p50 1.8,
  p90 2.8, p95 3.1, p99 4.0, max 4.6 GB; p50 2.1, p95 3.0, p99 3.8. Excursions above 3 GB: 51, mostly 3-15 minutes.
  The series exists only while the strata service is scraped (about a third of the time), and a flat 2,731/2,790 MiB plateau is
  probably a static allocation, not desktop activity: an approximation, not a census.
- Our own footprint, traced at 20 ms (cache 7,168): ~12.1 GB, allocated during load (the expert cache in ~100 MiB steps
  over 36 s, then 1.67 GB of chunk buffers and KV in the last 0.1 s). Three 8k requests moved the card by at most +290 MiB, at the first
  request (lazy allocations, not yet identified). A steady-state pass allocates nothing.
- So the risk is other processes growing after we loaded, not our passes. Out of VRAM, the compositor fails command submission (seen
  in the freshbench watchdog's history).

## Decision
Invert the knob: the operator sets the VRAM that must stay free for everyone else (`device.vram_reserve_mib`, default raised from 700
to **1,024**), and the engine sizes and resizes the device expert cache around it. `expert_cache_mib` becomes an optional ceiling.

1. **Load (sizing).** The expert cache is `free_at_load - reserve - (our remaining load-time allocations)`, capped by the ceiling and by
   the experts' total. The chunk buffers and KV are counted before the cache is filled, not discovered after.
2. **No lazy device allocation after load.** The first request's lazy allocations move into load, so a loaded engine's footprint is
   fixed. Every device allocation after load goes through one accounting call that declares its bytes in advance (the look-ahead's
   input); a test fails on an undeclared one.
3. **Look-ahead before a pass.** Before a request (and before each decode token or prompt chunk, as a cheap guard), the governor reads
   the card's free memory and computes `free_after = free_now - declared_alloc`. If `free_after < reserve`, it frees the least-hit
   resident experts covering the shortfall before the allocating work runs.
4. **Deferred eviction (the hybrid the user chose).** The normal path plans per request: shrinks and grows happen between requests, so
   placement, and therefore the reply's bits, are stable within a request. Only when the card is already below the reserve mid-request
   does the governor act per pass: it marks victims (least-hit resident experts covering the shortfall), lets the current pass use them,
   and frees them at the pass boundary (after the pass's kernels completed), never under a running kernel. That emergency path may
   change the reply's bits (placement-dependent CPU-pool sums); it is logged and counted.
5. **No oscillation.** The target is a running average of the other processes' usage (an EWMA of `used_total - ours`, with its
   variance), not the instantaneous free figure. Shrink quickly (a short dwell, or at once below the reserve); grow only after free has
   stayed above `reserve + hysteresis` (default 512 MiB) for a dwell (default 30 s), in small steps (a few segments), between requests,
   and never into the margin the average's recent variance says the desktop uses.
6. **Host side unchanged.** The pinned host LRU already behaves this way against `MemAvailable` (soft/hard limits); evicted device
   experts fall back to it, then to the CPU pool, as today.

## Plan (each step spec first, tests first, measured)
- G1: load-time sizing from the reserve (the chunk/KV allocation counted first); `expert_cache_mib` as ceiling.
- G2: find and move the first request's lazy device allocations into load; the declared-allocation accounting and its test.
- G3: the between-requests governor (EWMA, hysteresis, dwell, small steps) on top of `expert_shrink_pass` / `expert_grow_pass`.
- G4: the per-pass look-ahead guard and the deferred emergency eviction at pass boundaries.
- G5: real-pack measurement: resize timing, decode while a synthetic process grows its VRAM in steps (an allocator test tool), the
  lowest free VRAM against the reserve, and the like-for-like at the reserve's default.

## Alternatives
- A fixed cache size (today): either wastes the card on a quiet desktop or under-reserves on a busy one.
- Evicting mid-pass: unsafe while kernels read the experts; deferred eviction gives the same memory one pass later.
- Leaving it to the driver (TTM evicting our buffers to GTT): silent, slow, and it does not protect the compositor.

## Would invalidate
- A resize (shrink or grow) on the real pack too slow to run between requests without a visible gap (G5 measures it).
- The desktop's growth turning out faster than one pass plus the reserve can absorb (it would need a larger default reserve, not a
  different design).
- Placement changes between requests costing more decode than the memory they free is worth.
