# ADR 0056: a reserve-governed, elastic device expert cache

Status: accepted. Built for Vulkan `qwen4exp` (G1, G3); G2 and G4 existed on HIP only. The `nemochonk` expert store has
its own simpler guard (ADR 0058, S27-R025). Measurements (G5) were taken on HIP; none on Vulkan.

Since ADR 0066 and 0067 the reserve actually kept is at least the 768 MiB floor plus 256 MiB, whatever is configured,
and the Vulkan engines refuse and retry allocations themselves.

## Context
A fixed `device.expert_cache_mib` guesses what other programs use. The desktop's share varies (about 1.8 GB median,
4.6 GB maximum observed), and out of video memory the compositor fails. A loaded engine's own footprint is nearly fixed,
so the risk is other processes growing after the load.

## Decision
Invert the knob: the operator says what must stay **free** for others (`device.vram_reserve_mib`, default 1,024), and the
engine sizes the expert cache around it. `device.expert_cache_mib` is a ceiling.
`device.vram_governor`: unset is on wherever a per-expert placement exists (`expert_profile` or `expert_adapt_every`),
`true` requires one, `false` opts out. (Later, ADR 0063: this is `qwen4exp`'s rule; in the engines with an expert pool the
governor is on when unset.)

- **G1, load sizing and settle.** Budget = free - reserve - (non-expert device bytes estimated from the file + KV estimate
  for the context and format, S19-R160 + a 2,560 MiB allowance), capped by the ceiling and the experts' total
  (`vram_governor::initial_expert_budget`). Host-read tensors (per-layer embeddings, a gathered `token_embd`) are not
  counted. After the load the cache is settled in place: shrink by any shortfall, else grow (S19-R150). The estimate errs
  high on purpose.
- **G2, no lazy allocation after load** (warm-up pass and sealed allocator): HIP only; the Vulkan engine has neither.
- **G3, between requests.** A sampler ticks every 2 s and skips while a request runs, so placement (and the reply's bits)
  is stable within a request. The policy (`vram_governor::Governor`, pure) keeps an EWMA (0.1) and variance of the other
  programs' use; below the reserve it shrinks at once; it grows only after the room has stayed above the margin
  (512 MiB + 2 sigma) for 30 s, in steps of at most 512 MiB; after our own resize samples are ignored for 5 s (freed
  memory shows up seconds late), but a shortfall still shrinks.
- **G4, guard inside a request** (S19-R159, on Vulkan 2027-01-01): before a decode step or a prompt piece, at most every
  250 ms, a shortfall against the configured reserve shrinks the expert pool by that much. Shrink only. Tested on
  synthetic files (`qwen4exp`, `qwen3moe`: same text, fewer experts resident); **untested on a real file**, its cost
  unmeasured. Two attempts on `qwen3moe` 30B could not make a shortfall: with about 1.5 GiB free, a second process's
  3 GiB model and a 1.2 GiB buffer both left the card's VRAM use unchanged (the driver placed them elsewhere), and the
  reply was the same text. Whether the desktop's own growth shows up in that state is not known.
- **G5**, real-pack measurement.

`POST /v1/vram {reserve_mib}` sets the governor's reserve and settles, respecting the ceiling; an unloaded engine applies
it at the next load. Without the governor it resizes to the reserve. The reserve actually kept includes the prefill
headroom of the layer-major prompt path. A resize ranks experts by recent route counts, else the profile, else lifetime
counts; ranking by empty counts once placed the lowest ids and cost half the decode speed.

## Measured (HIP, Qwen4-35B-A3B UD-Q5_K_XL, int8 KV, one run per arm)
Governor on against a fixed 8,192 MiB cache: +1 to +3 tok/s decode, and 128k/256k contexts fit without hand-tuning.
Under 4 GiB of pressure the between-request and in-request shrinks took 0-200 ms per 0.5 GiB and kept at least 600 MiB
free; decode fell while the cache was smaller.

## Alternatives
A fixed size (wastes or under-reserves); evicting mid-pass (kernels read the experts); leaving it to the driver
(silent GTT eviction that does not protect the compositor).

## Consequences and invalidation
Placement changes between requests, and a placement change can change reply bits where CPU-pool sums are involved.
Invalid if a resize is too slow between requests, or the desktop grows faster than a tick plus the reserve absorbs.
