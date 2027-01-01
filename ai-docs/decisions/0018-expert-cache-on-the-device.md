# ADR 0018: expert cache on the device (S08-R010..R013, R016)

Status: **accepted; live in the Vulkan `qwen4exp` engine.** The first implementation (a last-layer residency in the wgpu
engine) is gone ([0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)). The mechanics of the slot pool and the host
cache are in [0021](0021-hip-per-expert-placement.md), the VRAM governor in [0056](0056-vram-reserve-governor.md).
`nemochonk` has its own expert store (S27-R018), which this record does not cover.

## Context

Keeping every routed expert in video memory does not fit large packs. Upstream keeps hot experts on the card and reads
the rest from host memory.

## Decision

- The unit of residency is one expert's three matrices (gate, up, down) of one layer.
- Placement never changes which experts are computed (S08-R010). Reply bits are invariant on the exact decode path and
  the full-cache device-id fallback; other paths (chunk prefill, narrow or non-indexed shapes, an explicit CPU pool) use
  the fast kernels and agree within tolerance. A routed expert that is not resident is loaded into a slot before the
  layer runs.
- **Slice 4, the budget:** `device.expert_cache_mib` caps the whole slot pool (default 4,096 MiB; with the governor the
  size comes from free memory). `device.vram_budget_mib` also caps all device bytes; a cap that cannot hold one layer's
  selected experts is refused at load. A too-small `expert_cache_mib` alone is not refused at load: requests fail when a
  layer's experts do not fit.
- **Slice 5a, `POST /v1/vram {reserve_mib}`:** resizes the pool between requests to leave that much video memory free.
  Only `qwen4exp` has a pool to resize; other engines answer with an error, and an unloaded engine records the reserve
  for the next load. (Later: the engines with an expert pool resize too, ADR 0063.)
- **Adaptive tier (5b, 5c):** `device.expert_adapt_every` (device tokens) enables a swap pass with at most
  `device.expert_adapt_max_swaps` swaps per layer (default 64). It runs at the start of a request once the interval has
  passed; a request whose tier was not adapted at its start runs one pass when it has decoded that many tokens.
- **Profile (5d):** `device.expert_profile` preloads the hottest experts; `device.expert_profile_save` writes the learned
  ranking at unload, and every `device.expert_profile_save_every` (off when unset or 0) at the next request boundary.
  Raw counts are saved beside it, and a later load blends them into the profile. Writes are atomic
  (`expert_plan::write_atomic`).
- The adapt and profile keys need an expert budget (`expert_cache_mib` or the governor).

## Alternatives

- Layer split with a CPU fallback ([0014](0014-residency-layer-split-with-cpu-fallback.md)): residency only at layer
  granularity.
- A CPU computation of missed experts merged into the device result: the Vulkan CPU expert pool exists
  (`STRATA_CPU_EXPERTS`) but is off by default because synchronous host matvecs are slower than the device at its decode
  speed.

## Consequences and limits

- Tested on synthetic files: full-cache and CPU-miss replies bit-identical (`qwen4_bit_exact.rs`); small-cache against
  full-cache within 1e-4 (`qwen4_overlap.rs`); resize and adaptation (`qwen4_adapt.rs`, `vulkan_qwen4.rs`).
- S08-R015 (replan with fewer slots after an allocation failure) is **not built** on Vulkan:
  `replan_after_alloc_failure`, `expert_plan::plan` and `ResidencyTable` in `strata-engine` have no engine caller.
- The swap count default and the decay factor are not tuned on Vulkan.

**Invalidated if** a second engine needs per-expert residency (then the slot pool should move out of `qwen4.rs`).
