# ADR 0056: a reserve-governed, elastic device expert cache (G1-G4 built, on by default; G5 partly measured, freshbench runs -10)

Status: proposed (design agreed with the user); G1 built and measured the same night (see "G1 built"); G2 built (see "G2 built"); G3-G5 not built. Builds on ADR 0021 stage 5 (in-place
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

## G1 built
- `device.vram_governor = true` (HIP only, off by default; S19-R149): the load's expert budget is `free - reserve - (device
  non-expert bytes + 2,560 MiB allowance)`, capped by `device.expert_cache_mib` (now a ceiling) and the experts' total
  (`strata-server/src/vram_governor.rs`, pure, unit-tested; `governed_expert_budget` in `hip.rs`). The non-expert estimate
  leaves out what the engines read from host memory: `per_layer_token_embd.*` (14.6 GB of the Qwen4 35B pack, streamed) and
  `token_embd.weight` when `output.weight` exists. The first version counted them and sized the budget to 0.
- The settle (S19-R150): after every load, a shrink by the shortfall below the reserve or a grow within the ceiling when
  the room is at least 64 MiB, in place (`settle_expert_cache`, on the stage-5 `resize_in_place`, split into a
  decision-driven `resize_in_place_by`). Wrong placement fixed on the way: a resize right after a load ranked experts by
  the recent route counts, which are empty until the device counts traffic, so it took the lowest expert ids. A 7 GB
  settle grow from a zero budget then decoded at ~35-40 tok/s against ~77 for the load's own placement. It now ranks by
  the load placement's ranking until traffic is counted (`resize_counts`). The bug was already there for any
  `POST /v1/vram` issued right after a load.
- `device.vram_reserve_mib` default 700 -> 1,024 MiB (CLI and the wgpu `DEFAULT_VRAM_RESERVE`).
- **Measured (Qwen4-35B UD-Q5_K_XL, the like-for-like `cfgP7` plus `vram_governor = true`, reserve 1,024, ceiling 7,168,
  quiet desktop, one run):**
  - Free 13,846 MiB at load gave a budget of 7,168 (the ceiling binds), and the settle held.
  - The three 8k requests gave the baseline's exact text hashes, decode 77.5 / 78.9 / 76.4 tok/s.
  - Free VRAM was 1,835 MiB after load and 1,642 MiB at its lowest during the requests: the reserve held, but the first
    request's lazy allocation still takes ~200 MiB (G2).
- **Found while measuring, then fixed (S19-R151, S19-R152), the same night:** a placement reached by an in-place shrink and then a grow decodes slower
  than a load's placement of the same size. Shrink to 4,953 MiB, then grow to 7,065: 64.0 / 62.5 / 66.8 tok/s against
  ~77 (one run each, ranking fix in). Grow to 8,042 with ~1 GB free: 61.8-68.9. Not yet explained. The suspects are
  partly filled segments after the shrink (more segments per layer, so more launches), and the grow's per-segment greedy
  choosing differently from the planner's global prefix. G3's between-requests grows would pay this, so it has to be
  understood (or the governor made to re-place with the planner) first.
  - Cause 1, the grow rule: the layer whose full one-segment offer had the highest total count won, so whole cold tails
    went in ahead of hotter experts elsewhere. Host hits on the first request rose from 68,127 to 82,590 (+21%). Now the
    grow follows the planner's global order (S19-R151, amends ADR 0021 D10).
  - Cause 2, the host copy (advisor's catch; ADR Decision 6 was not true as built): experts a shrink demoted had no
    pinned host copy, since they were resident at the preload. Their first use missed and staged from the file: ~1,500
    misses and ~1.1 s of pinned allocation on the next request. A shrink now reruns the profile preload, which skips what
    is cached (S19-R152).
  - **After both (one run per arm, desktop holding ~5 GB more that night, cache ~5 GB):**
    - Arm A, a governed load: host hits 93,705 on request 1, 279,498 cumulative; decode 64.3 / 55.1 / 71.0 tok/s.
    - Arm B, the same load shrunk by 2,034 MiB and grown back: 94,110 and 286,803 hits, 2,925 misses against 3,636;
      decode 66.7 / 69.1 / 66.8.
    - The placement loss is gone within the noise. The settle grew 156-320 MiB on these loads, so the allowance
      over-reserves by about that much, as designed.
- Still open:
  - G2: the reserve is broken by the first request's lazy allocation (~200-290 MiB), so a load settled to exactly
    the reserve sits under it during requests.
  - `POST /v1/vram` on an unloaded governed engine answers "applied when the model loads", but a governed load sizes
    from the reserve and ignores that budget. The natural fix is for `POST /v1/vram` to set the governor's reserve.
- Also open: `POST /v1/vram` does not respect the governor's ceiling (it grew to 8,042 past 7,168). It is a manual
  override for now.
- Evidence level: unit tests for the sizing, settle and ranking; the config and refusal tests; the real-pack runs above,
  one each. The 2,560 MiB allowance is a round figure above the ~2.4 GB the trace shows for KV plus chunk buffers plus
  scratch on this pack, not derived per model.

## On by default (the user's decision)
`device.vram_governor` unset now means on wherever the HIP engine places experts one by one (`expert_profile` or
`expert_adapt_every`), and off otherwise without a refusal. `true` still requires a placement, and `false` opts out.
Existing configurations all set `expert_cache_mib` with a placement (it was required), so that size becomes their
ceiling: the governor holds it on a quiet card and lowers it when the card is short of `free - reserve`. It never grows
past it. With the governor on, a placement no longer needs `expert_cache_mib`.

Made default before G2: until the first request's lazy ~200-290 MiB moves into the load, a load settled at exactly the
reserve sits under it by that much during requests. That happens only when the card is short; a quiet card is held at
the ceiling.
- Checked the same night: the unchanged harness config (`cfgP7.toml`, no governor key) loads governed. With 10,928 MiB
  free it sized the cache to 4,858 MiB and settled to 5,096, against the fixed 7,168 it would have taken. The settle
  grow left 961 MiB free, 63 MiB under the reserve: the grow does not count its tables or the allocation rounding.
  Open, small; G2's accounting should cover it.

## G2 built
- **What the first request allocated** (Qwen4-35B UD-Q5_K_XL, `cfgP7`, governed, one run, a debug log of the card's free memory
  and our counted device bytes around each request): the first 8k request took 161 MiB of the card, 101 MiB of it ours
  (the fp16 GEMM's weight and input scratch, 4 + 64 + 32 MiB, grown on first use in `gemm::Inner::ensure`, and a 1 MiB rope
  table) and ~60 MiB the runtime's (kernel code objects and the BLAS libraries' kernels, loaded on first launch). The second
  and third requests took nothing. Our allocations were found with a temporary backtrace hook in `Hip::alloc`.
- **The warm-up (S19-R153).** A governed load runs one prompt piece (4,096 rows on this pack) of one fixed token and one
  decode step (plus a rollback point and a verify window with drafting on, lazy loads only), resets the sequence, drops the
  warm-up's expert counts and keeps the adaptive interval where it was, before the settle. A warm-up, not pre-sizing, because
  it also catches the runtime's lazy loads, which no size we compute would. It runs only with the governor on.
- **Rope tables (S19-R154).** One table per (rotated dims, step, one row or several), rewritten in place on a miss, its
  buffer only growing; before, each distinct prompt-tail chunk size made a new device table (up to 64).
- **The accounting (S19-R155).** After the warm-up the handle is sealed; a later `Hip::alloc` outside a declared scope (the
  in-place resize and the adaptive pass declare theirs) is counted in `Hip::late_alloc_bytes` and logged at debug
  (`device allocation after the load`). The request log has `request vram` at debug (card free, our bytes) at each
  request's start and end. Test `a_governed_load_is_warmed_up_and_its_requests_allocate_nothing_late` (synthetic qwen3moe:
  five requests of 2-51 prompt tokens; 5,120 late bytes without the warm-up, 0 with it; text equal to the ungoverned engine).
- **The settle's grow now trims (the 63 MiB overshoot).** A settle that grew re-measures and shrinks by any
  shortfall below the reserve (the grow's segment tables and the allocator's rounding are not in the bytes it was given).
  Unit-tested only through the settle arithmetic; not yet seen firing on the real pack (the run below held at the ceiling).
- **Measured (same pack and config, one run, quiet desktop):** `device warmed up rows=4096 seconds=2.312 took_mib=161`; the
  settle held at the ceiling with 3,439 MiB free; the three requests then left the card at 3,439 / 3,439 / 3,438 MiB free
  (our bytes 11,120 MiB throughout). Same text hashes as before (`5493d633b129`, `94219ba94c87`, `69667ed50083`). The first
  request's TTFT fell from 5.75 s to 4.70 s (its lazy allocation and code loading moved into the load), decode 79.4 / 80.1 /
  77.3 tok/s. The load is ~2.3 s longer.
- Still open after G2: `POST /v1/vram` under the governor (see G1), G3-G5. The eager open's warm-up runs before the drafting
  options are set, so with drafting on the rollback-point buffers are still allocated on the first drafted request (small:
  the recurrent state of the linear layers).

## `POST /v1/vram` under the governor (S19-R156)
- With the governor on, the POST sets the governor's reserve (one atomic value the load sizing and the settle read; G3
  reads it too) and runs the settle, which caps a grow at the ceiling. An unloaded engine answers `"not loaded"` and its
  next load sizes to the new reserve. The layer split keeps the configured `device.vram_reserve_mib`, so a POST does not
  move dense layers to the CPU at the next load. An operator's POST grows into any room (no 64 MiB minimum); the automatic
  settles keep the minimum. A body without `reserve_mib` still means 0, as before (S08-R016): under the governor that is
  "keep nothing free" up to the ceiling.
- Tests (synthetic qwen3moe, two-slot ceiling): `a_governed_vram_post_settles_within_the_ceiling` (before: the grow placed
  all 16 experts past the ceiling) and `a_governed_vram_post_while_unloaded_sizes_the_next_load` (before: the load placed
  two experts despite a reserve above the card). Not run on the real pack.

## G3 design (before the code)
- **When it runs.** Not only at request boundaries: an idle server never sees a request, and the desktop growing while we
  sit idle with a full cache is the compositor-OOM case this ADR exists for. A sampler thread (like the idle unloader:
  it holds a weak reference to the server state, so it never keeps the engine alive) ticks every 2 s and skips the tick
  while a request runs or waits (`busy`). The engine's tick also skips when its sequence lock is taken. So placement still
  changes only between requests (Decision 4), and a request that arrives during a step waits for that one bounded step.
- **The policy is pure** (`vram_governor::Governor`, time and usage passed in, unit-tested with a fake clock):
  - it keeps an EWMA (weight 0.1 a sample) of the other programs' usage, `others = total - free - ours`, where `ours` is the
    engine's counted device bytes (`live_device_bytes`; the runtime's own ~60 MiB counts as "others", a constant), and
    its variance;
  - below the reserve it shrinks at once by the shortfall;
  - it grows only once `free - reserve` has stayed above the margin (`hysteresis` 512 MiB plus two standard deviations of
    `others`) for the dwell (30 s), by at most one step (512 MiB) a tick and never into the margin, and only while
    the resident bytes are under the ceiling; the dwell restarts when the room falls under the margin;
  - after any resize of ours it ignores samples for 5 s: `hipFree`d memory shows in the free figure seconds later (measured
    3 s, `resize_in_place_by`), while our counted bytes drop at once, so `others` would read a phantom rise and trigger a
    second shrink.
- **The actuator is the settle path** (`resize_in_place_by`): it re-measures free under the sequence lock, so a decision
  made on a sample a moment old is applied to the card as it is.
- Constants, not configuration, until a measurement says otherwise (G5).

## G3 built, and a first G5 run
- Built as designed above (S19-R157 policy, S19-R158 sampler and tick), with two changes the real-pack run forced:
  - **A shortfall shrinks even during the freeze.** With the freeze blocking shrinks, the pressure tool's next 512 MiB
    step landed inside it and the card sat ~400 MiB under the reserve for up to 5 s. The resize already returns only
    after ~90% of what it freed shows in the free figure, so a shortfall seen during the freeze is real. The freeze now
    only keeps samples out of the EWMA and blocks grows.
  - **No grow under the 64 MiB minimum, even to reach the ceiling.** With 0.7 MiB left under the ceiling (less than a
    segment), a futile grow pass ran every 7 s.
- **The run** (`cfgP7`, governed, reserve 1,024 MiB, ceiling 7,168, idle server; a pressure tool `vgrow` in the scratchpad
  (`hipMalloc` + memset of 512 MiB every 5 s up to 4 GiB, a hard floor of 300 MiB free, held 40 s, then released at the same
  pace); card free from sysfs each second; one run per build):
  - Four shrinks of 428-522 MiB, 0.16-0.20 s each (with the R152 host-cache restage), the cache 7,167 -> 5,291 MiB.
  - Lowest free 609 MiB. Each dip under the reserve lasted 1-2 s with the final build (the 2 s tick), against ~5 s with the
    freeze blocking shrinks; 6 s under 1,000 MiB in all, against 11 s.
  - Grow-back after the release: three steps of 512 / 512 / 358 MiB in 8-30 ms each, then ~70 MiB steps. The tool's
    4 GiB swing raised the others' variance, so the margin stays wide until the EWMA forgets it. Back at the ceiling
    after ~1.5 minutes.
  - Then the three 8k requests: same hashes as a fresh load (`5493d633b129`, `94219ba94c87`, `69667ed50083`), decode
    78.7 / 79.6 / 76.6 tok/s (79.4 / 80.1 / 77.3 on a fresh load the same afternoon).
- Not measured yet (G5): pressure during a request (that is G4's case; G3 waits for the request to end), a desktop that
  grows faster than one step per tick, the like-for-like at the default reserve.

## G4 design (before the code)
- A shrink is refused while a request is open (`resize_setup`, ADR 0021 D7). Its body syncs the device, detaches
  segments, republishes the tables and syncs again, so at a pass boundary (the previous pass finished: the guard syncs
  first) it is safe: the next pass reads the new tables. G4 adds one sanctioned exception, shrink only, opened by the
  guard around its own call.
- "Deferred eviction" (Decision 4) becomes: the check runs at the start of a pass, after the previous one completed; the
  victims are freed before the new pass launches. No kernel ever runs on freed segments, and no pass is split.
- The check is gated to once per 250 ms (the free query is `hipGetDeviceProperties` + `hipMemGetInfo` + a sysfs read):
  at ~80 tok/s about one check per 20 tokens.
- The R152 restage is skipped on this path (it reads the GGUF from disk); the demoted experts miss once and stage.
- Spec S19-R159.

## G4 built
- Built as designed (S19-R159). Two details from the test: a guard check that finds nothing left to free (every expert
  already off the card) does nothing and logs nothing; the G3 tick likewise counts and logs only a resize that moved bytes.
- Test `the_in_request_guard_shrinks_at_a_pass_boundary_and_the_text_holds` (synthetic qwen3moe, reserve raised above the
  card between requests, guard interval 0): every expert demoted at the request's first pass, the text equal to the
  resident engine's, and the next request unaffected.
- **Measured** (`cfgP7`, the three 8k requests, the pressure tool taking 512 MiB every 2 s up to 4 GiB from 6 s after the
  first request began, held 10 s, released; free from sysfs every 0.25 s; one run):
  - Four emergency shrinks of 428-522 MiB, 0-39 ms each (sync included; no restage), the cache 7,167 -> 5,284 MiB: one
    in the first request and three in the second (the log's per-request summaries).
  - Lowest free 621 MiB; 12 samples of 200 under the reserve (~3 s in all over four steps: the 250 ms gate plus the
    sampling).
  - The text hashes were the fresh load's on all three requests (`5493d633b129`, `94219ba94c87`, `69667ed50083`); with
    the CPU pool on, the bits could change with the placement (Decision 4); this run they did not.
  - Decode 79.2 / 67.1 / 51.5 tok/s: the cache was 26% smaller and the demoted experts staged on first use (no restage on
    this path). The cost of keeping the reserve while another program takes 4 GiB, not a regression of the steady state.
- Still open (G5): the like-for-like at the default reserve with the governor and guard on; a desktop growing faster
  than one step per tick or check; whether the guard's 250 ms and the tick's 2 s should be tighter (each dip lasted at
  most one interval in these runs).

## The load counts the KV cache of its context (S19-R160)
- Found by the first freshbench run with the governor on (no ceiling, int8 KV, a fresh server per context): with the
  fixed 2,560 MiB allowance the settle trimmed ~100 MiB at 8k and ~340 MiB at 32k, and at 64k the load itself (the KV
  and chunk buffers are allocated after the experts) took the card to 502 MiB free before the settle could act; the
  benchmark's watchdog (600 MiB) stopped the run. The G1 assumption "the estimate errs high" held only up to ~16k.
- Fix: the load's fixed bytes add a KV estimate from the file's metadata for the configured context and format
  (S19-R160). Real pack, one load each: 64k estimates 1,144 MiB (lowest free 1,079 MiB through load, warm-up and settle);
  256k estimates 4,576 MiB (lowest 1,051; expert cache 5,430 MiB). Both settles grew and trimmed ~137 MiB, so the
  estimate still errs high, as intended.

## G5: freshbench,
- Harness: local-setup `freshbench/rusty-strata-eval/rs_bench.py`, Qwen4-35B-A3B UD-Q5_K_XL, int8 KV, learned profile,
  adaptive tier every 32, a fresh server per context, one run each. Build `1863e85c`. Raw results and table in the
  local-setup `freshbench/rusty-strata-eval/README.md` ("Status").
- Governor on (reserve 1,024 MiB, no ceiling): decode 67.9 / 66.0 / 65.6 / 63.6 / 55.9 tok/s at 8k / 32k / 64k / 128k /
  256k, peak card use 15.35-15.38 GB at every context (the cache takes what the KV leaves). qc pass, freshbench 7/7,
  freshbench2 25/25. Lowest free VRAM over the whole run 1,033 MiB.
- Governor off, fixed 8,192 MiB cache (the pre-governor setting), same build: 64.6 / 63.8 / 64.6 tok/s at 8k / 32k / 64k,
  peak 13.70 / 14.16 / 14.71 GB. So the governor buys +1.0 to +3.3 tok/s (2-5%) here by using the 1.6-2.4 GB the fixed
  setting left idle, and makes 128k/256k fit without hand-tuning the cache. One run per arm: the 64k gap (1.0) is within
  run-to-run noise seen elsewhere on this harness.
- Not measured here: the governor's behaviour under external pressure during the benchmark (G3/G4 have their own runs
  above); the quality runs were not repeated with the governor off (the gates are the comparison: fresh 7/7,
  fresh2 23-24/25).

## G5 rerun: freshbench,
- Same harness and settings as then, build `e8d6f384` (R168 radix QSA selection, S05-R013/R014 device top-K),
  GPU otherwise idle (a browser open). Raw results: local-setup `results/gov{,-fresh2b}.{json,log}`.
- Decode 69.5 / 69.2 / 67.4 / 61.5 / 55.5 tok/s at 8k / 32k / 64k / 128k / 256k (67.9 / 66.0 / 65.6 / 63.6 /
  55.9); peak card use 14.64-14.7 GB against 15.35-15.38 (the governor settled ~0.7 GB less cache: the desktop held more
  VRAM at load), which probably explains the 128k drop; one run per point, not separated further.
- qc pass, freshbench 7/7. freshbench2 22/25 on the first run (`odd_pal_parts`, `kth_nonsquare_missing`, `ring_sums`),
  25/25 on a fresh2-only rerun: the server samples with a clock seed, so this is sampling spread (earlier runs 23-25),
  and the same-seed A/B of these changes gives identical text (S05-R014, S19-R168). Lowest free VRAM 1,038 MiB.
