# ADR 0018: expert cache and host fallback on the device (S08-R010..R013, R016)

Status: **proposed**. The design below is fixed; the code lands in slices, and each slice is listed with its
state. Nothing in this ADR changes the output of a model: placement invariance (S08-R010) is the acceptance rule.

## Context

The device path is a **layer split**: the first `K` layers live on the card, the rest and the head run on the CPU
(ADR 0014). That is the only residency this engine has. Upstream instead keeps **hot experts** in VRAM and streams the
rest from host RAM (`docs/DISJOINT_EXPERT_CACHE.md`), which is what lets a 64 GB pack run on a 24 GB card without a
layer split. Our planner (`strata_engine::expert_plan`: `Profile`, `plan`, `Placement`, `ResidencyMap`,
`ResidencyTable`) has existed with tests, and has never been consumed by an engine — S08's status says
"not wired into an engine". This ADR is that wiring.

## Decision

**1. The unit of residency is one expert's three matrices (gate, up, down) of one layer**, because that is what the
router picks and what the CPU fallback must compute as a whole. Expert bytes per layer come from the tensor types of that
layer (they differ in the real packs: the Swift pack's gate/up are IQ2_S, IQ2_XXS or IQ1_M and its down is Q2_0).

**2. The planner decides, the engine obeys.** `strata_engine::expert_plan::plan(free_bytes, host_ram, profile,
expert_bytes, counts)` returns `Placement { resident: Vec<(layer, expert)>, ... }`. The device never invents its own
order: it takes the prefix the planner returns. `strata-gpu` converts it into `ExpertResidency` (below), which is the
only form the kernels see.

**3. The device keeps a slot table.** `ExpertResidency` maps `(layer, expert) -> slot` (dense `i32`, `-1` = not on the
device). It is uploaded once as a storage buffer and read by the expert kernels, so a kernel can never read a slot that
the host did not upload. Publishing a new table is `ResidencyTable`'s atomic snapshot/publish (S08-R012): the compute
pass holds an `Arc<ResidencyMap>` for the whole submission, so a swap can only happen between submissions, never inside
one.

**4. Non-resident experts are computed on the CPU and merged.** For a token whose router picks an expert that is not
resident, the device returns the token's *routes* (ids and weights) to the host, the host computes those experts with the
existing CPU expert path (S08-R014, all quant types, the rayon pool), and the weighted contribution is added to the
`ffn_out` the device produced from its resident experts. One expert is computed exactly once per token (R010), and the
merge order is the router order, so the result is the same up to the S11 tolerance as the all-resident path.

**5. Failure is a replan, never an abort (S08-R015).** A device allocation failure halves the requested slots
(`replan_after_alloc_failure`), logs, and retries; when nothing fits, `K`-layer placement is still available, so the
engine always starts.

**6. `POST /v1/vram` (S08-R016) moves only the expert cache**, in segments (default 512 MiB, minimum 64 MiB), and replies
with the table upstream documents. It is opt-in and off by default; a request that cannot be honoured (no expert cache,
or a segment that would evict every expert) is a 400 naming why.

**7. Adaptive tier (S08-R013) is off by default and needs (3)-(4) to exist.** It counts routed experts, swaps hot
non-resident experts for cold resident ones at most `max_swaps` times per period, and can save the learned counts with
`expert_profile_save`. Because the table is atomic per submission, an adaptation cannot corrupt a token.

## Slices

| Slice | What | State |
|---|---|---|
| 1 | `strata-gpu::expert_residency::ExpertResidency` — the planner's `Placement` as a slot table, with the tests that it agrees with `plan` and never exceeds its byte budget | **built** |
| 2 | the slot table as a device buffer + the expert kernels reading slots instead of expert ids; partial upload of a layer's expert stacks | **built** (per-token path; the chunked-prefill path refuses a residency, slice 4) |
| 3 | the host fallback merge in the MoE step (routes out, CPU compute, weighted add) and the S08-R010 invariance test on a synthetic layer with a tiny budget | **half built**: `moe::experts_contribution` computes a given set of experts and adds the weighted sum in router order, and a test asserts it reproduces the engine's routed sum bit for bit; the device's skip report (slice 2) exists, the merge in the MoE step is pending |
| 4 | the engine-level wiring: `HybridEngine` chooses an expert budget when the layer split alone is not enough, and `--expert-cache` / `expert_cache_mib` config | **option (2) built**: `device.expert_cache_mib` (`--set device.expert_cache_mib=N`) makes the **last device layer** keep the planner's prefix of its experts; `HybridEngine::load_with_expert_cache`/`load_with_cached` wire it, `Stack::forward_prefix_with_host` merges the missing ones into the residual, and `tests/expert_cache.rs` shows a partial last layer matching the all-resident split to **3.7e-7** over six tokens with a merge on every one. **Option (1)'s mechanism is built too**: `Stack::new_host_prefix` + `forward_residual_with_host` run a stack over an activation (not a token id) and merge before returning, so one stack per device layer can be chained through the residual; `tests/moe_residency.rs::two_staged_partial_layers_match_the_all_resident_chain` holds **two** layers at 1 of 8 experts each and matches the all-resident chain to **1.5e-7** with a merge on every token. **The engine switch is built too**: with `device.expert_cache_mib` and `K > 1`, `HybridEngine` builds one `Stack` per device layer, chains `forward_prefix_with_host` then `forward_residual_with_host` with `routed_moe(il)` per layer, and refuses the paths that assume a single stack (slot save/restore, the verify window, chunked prefill) with a typed message. `tests/expert_cache.rs::two_staged_split_layers_match_the_all_resident_engine` splits **all three** device layers to one expert each and matches the all-resident split to **1.06e-6** over six tokens |
| 5 | `POST /v1/vram` (R016) and the adaptive tier (R013) | **(a) built**: `HybridEngine::resize_expert_cache` rebuilds the staged prefix with the new per-layer expert budget and replays the history; `POST /v1/vram {reserve_mib}` answers the `docs/VRAM_ELASTIC.md` table (200 `ok` with slots/cache/free figures, `not loaded`, 400 with the engine's reason). Measured: shrink to **1 of 8** experts (1 MiB) then grow to **8 of 8** (6 MiB), with the continuation matching the all-resident engine. **(b) the adaptive tier (R013) is built**: routing counts per layer, `adapt_expert_tier(max_swaps)` swapping hot non-resident for cold resident experts through the same rebuild-and-replay path, and `expert_profile_save`. Measured (8 tokens, 1 of 8 experts resident): 2 swaps, output unchanged within the S11 tolerance. Off by default: the caller schedules the calls |

## Slice 2 state

`MoeLayer::new_with_residency(ops, shape, weights, &ExpertResidency, layer)` uploads only the resident experts of
`layer`, compacted into slot order (`ExpertResidency::layer_map` gives the layer's slice), and binds that slice as an
`i32` storage buffer at binding 8 of the expert matvecs (Q8_0, f32 and the K kinds). A workgroup whose routed id maps
to `-1` writes `+0.0` to its output rows, so that slot's `wts[s] * down[s]` term is exactly zero; `moe_skips.wgsl`
writes the per-token report `[count][ids...]` (`1 + n_used` u32 words), read back by `MoeLayer::skipped_experts` and
included in `MoeLayerTrace::skipped`. `MoeLayer::new` and the no-map expert ops bind a dummy word with `use_map = 0`
and are bit-identical to before. The chunked-prefill path (`MoeDev::push_chunk`) refuses a residency: the tiled expert
kernels do not read the slot map yet (slice 4). Tests (`crates/strata-gpu/tests/moe_residency.rs`, Q8_0 and Q4_K): an
all-resident map is bit-identical to `MoeLayer::new` at every traced stage and the output; a partial map (14 of 32
experts, slots in descending id order) that covers the routed set is bit-identical; and a routed non-resident expert is
reported exactly, leaves `+0.0` in its `act`/`down` rows, and the output is bit-equal to the all-resident combine with
that slot's term omitted. A partial layer is still **not servable**: a real token that routes a non-resident expert
loses that contribution until slice 3 merges it, which is exactly what the third test measures.

## Slice 5c: the tier is wired into the server

- `device.expert_adapt_every` (device tokens) runs `HybridEngine::adapt_expert_tier(max_swaps)` at the start of a request,
  before the prefix decision: the engine is idle there, so a swap never lands inside a token or a request. A pass can
  only come after the interval is crossed, so a long request can overrun it; the tier never adapts mid-request.
- `device.expert_adapt_max_swaps` bounds the swaps per device layer and pass (default 8, not measured; upstream's default
  is 96 for its own cache sizes).
- `device.expert_profile_save` writes `expert_profile_save` on unload and on drop, and only when some expert was counted,
  so an empty run never overwrites a learned profile. The counts carry over an unload and a reload
  (`HybridEngine::expert_counts` and `seed_expert_counts`): without the carry an idle unload would overwrite a learned
  profile with the counts of the last load alone.
- Refused at load: the keys without `device.expert_cache_mib`. The HIP engine refused the adaptive keys (no swap path; *superseded, ADR 0021 stage 4*) and
  takes the profile keys with the budget (slice 5e; its counters are device-side, the wgpu tier's are host-side).
- Found while wiring, and fixed in the same slice: a staged engine's `truncate_to` rolled back only the single-stack engine.
  A second request with no shared prefix returned other tokens than the CPU engine even with every expert resident (the
  per-layer stacks kept their positions). `a_staged_engine_starts_a_new_sequence_after_truncate_to_zero` fails without the
  fix (relative error 1.1) and passes with it. The same slice keeps the sequence when a rebuild fails (it was dropped).
- **Evidence:** synthetic only. `gpu_expert_tier.rs` (five tests, one expert resident per device layer, four layers, three
  on the device): the tier off gives the CPU engine's text and no swap; a pass waits for the next request and the text
  after the swaps equals the CPU engine's; the profile on unload and on drop; the carry across a reload; the refusal.
  Mutation checks: each test failed once with its mutation, and the source was restored.
- **Not measured or built:** any real file; the cost of a pass (a rebuild and a replay of the whole sequence); VRAM
  effect; the swaps a real workload makes; the HIP path (the swap: see slice 5e; the profile: built there).

## Slice 5e: the HIP profile, and why HIP has no swap

- **No swap on HIP.** The HIP expert offload (ADR 0019) places each layer's fused expert tensor
  (`ffn_{gate,up,down}_exps`) in video memory or in pinned host memory, one tensor at a time in load order
  (`Mat::load_expert` → `Hip::claim_expert_bytes`). Its kernels index one buffer by expert id, and there is no per-expert
  slot map. `/v1/vram` on HIP is an unload and a reload with a new byte budget, not a rebuild-and-replay. Each row routes
  exactly `used` experts in every device layer, so every layer is equally hot and a whole-tensor move has no signal to act
  on; only per-expert residency would. So `device.expert_adapt_every` is refused on HIP, not faked. *(Superseded by ADR 0021 stage 4: the HIP engine takes the key with the expert budget, on the per-expert placement.)*
- **What a real HIP swap would need** (designed, not built): every fused tensor split into video-memory slots plus a host
  remainder; a per-layer slot map buffer; every expert kernel reading that map (the per-token matvec, the `RowSel` rows
  path, the bucketed path, and the quantised variants); a move between the two memories between requests. That is new
  device-memory management and kernel work across four model families, so it is the next task if the user wants it.
- **What is built:** exact device-side counts of the routed experts (one counting kernel after each router call, only
  while the tier counts; counters zeroed and read once per request end, on unload and on drop; host `u64` totals that
  carry across unloads, reloads and resizes), and the profile from those counts (`Profile::from_counts`, `write_atomic`),
  saved on unload, drop and at the periodic due point, after the request, never inside a token. Refused without
  `device.expert_cache_mib`: without a budget every expert of the device layers is on the card, so there is no
  placement the profile would inform.
- **Why the counters are not read per token:** a per-token readback would sync the stream once per token; the device
  counters cost one launch per device layer per token and one download per request end. Measured on the synthetic file
  (ADR 0019 addendum): about 0.01 ms per token on a 2-layer model, which is launch overhead, not a readback.
- **Evidence:** synthetic only. `route_counts_hip.rs` (the kernel against a host histogram of the router's ids),
  `hip_expert_tier.rs` (seven tests; the counts equal the placement-derived uses; the profile on unload, carried across a
  reload, saved on drop; periodic while loaded; not-due waits; resize keeps counts and text; the open-time refusals), and
  `device_select.rs` (the HIP refusals by name). Mutation checks: ten (one in strata-hip, the kernel's layer offset;
  nine in the server), each caught and restored; one survived (the unload-time fold: the request-end fold has already
  read the counts, so it only matters after a failed end-of-request read, a case no test forces).
- **Not measured:** any real file; the readback at a real layer count; what a real workload ranks.

## Slice 5d: the periodic profile save

- Added `device.expert_profile_save_every`, upstream's `expert_profile_save_every` (in minutes; upstream's default is 10
  and its `0` means quit only). Here it is off when unset, and `0` is off too. Off by default, because the profile file
  is a side effect the user should choose.
- The save runs at a request's start, after the adaptation pass, in the same idle slot: never mid-token. The interval
  is counted from the engine's open, and restarts at each due point, whether or not something was written. Nothing is
  written before an expert was counted.
- Every profile write now goes through `expert_plan::write_atomic`: a temporary file in the same directory (created
  exclusively), fsync, rename over the target. Before this slice the unload and drop save used `fs::write`, which a kill
  could leave torn. Both paths are on the same write now.
- Refused at load: the key, zero included, without `device.expert_profile_save` (there is no file to write; the message
  says so), and the key without `device.expert_cache_mib`. HIP refused the key with the other tier keys in this slice; slice 5e
  (below) takes the profile keys on HIP.
- **Evidence:** synthetic only. `gpu_expert_tier.rs` (four tests): the file appears after the interval with no unload and
  ranks the counts the earlier request left; an existing file is replaced whole with no temp file beside it; off when
  unset and at zero (the unload save still writes); the refusal without a path. `expert_plan.rs` (two unit tests): the
  replace leaves no temp file; a failed write (a read-only directory, so the temp file cannot be created) leaves the old
  profile byte-for-byte. Each test was mutation-checked once (the request-start call, the existence skip, the unset-as-zero
  mutation, the missing refusal, a direct `fs::write` in `write_atomic`, `write_atomic` copying instead of renaming and
  keeping the temporary file (caught by the stray-entry check of the replace test), and the integer kind for the key
  (caught by the config test); the source was restored each time, and the diff was checked clean.
- **Not measured:** the cost of a save; any real file. **Not covered:** a kill during a real run (the atomicity test is a
  failed create, not a kill); the saved profile is only as recent as the last request boundary, so counts from a request
  that never ends are lost.

## Consequences

- The layer split stays the default. The expert cache is an addition, not a replacement: it needs the device MoE layer
  (G2) and the host expert path, both of which exist.
- A model can be served with fewer device layers but more resident experts; which combination wins is a measurement, not
  a decision, and will be recorded per file.
- The acceptance rule is unchanged: the output must match the CPU engine within the S11 tolerance for **every**
  placement, and the real-file tests keep asserting only the flip bound and the VRAM budget (S19-R083).
- Honest limit until slice 3 lands: a partial residency runs on the device but cannot be served, because a routed
  non-resident expert contributes exactly nothing until the host merge adds it back (slice 2's third test measures
  exactly that loss). `ExpertResidency` is no longer data without a consumer, but the planner is still not magic, and
  this ADR does not claim a speed-up.

### Slice 4's blocker, found

Wiring the residency into `HybridEngine` is not a matter of passing a plan: the device `Stack` records **all K device
layers into one submission per token** (S19-R001, now asserted by `Gpu::graph_submissions`), so a layer whose experts are
split between the card and the host cannot be completed between layers. Two options, measured costs included:

1. **Staged per-layer execution** — one submission per layer, the host merge between the stages. The current code already
   has the pieces (`MoeDev::forward_with_host` is per layer); the cost is the per-layer host round trip. The
   spike measured about 80 µs per round trip, and slice 3 needs four readbacks per staged layer (`h2`, `ids`, `wts`, the
   skip report), so a 32-layer model would spend roughly 32 × 4 × 80 µs ≈ 10 ms per token on readbacks — acceptable
   against this engine's 2-10 tok/s, and it turns "one submission per token" into "one per layer", which must be recorded
   as a deliberate change of S19-R001's shape for that mode.
2. **Residency on the last device layer only** — the missing experts' contribution is additive to the residual the CPU
   tail consumes, so it can be merged after the stack returns, with no extra submissions. It buys at most one layer's
   worth of experts (about 1/32 of the expert bytes on Mixtral), so it is a demonstration, not a capacity feature.

Recommendation: do (1) as an opt-in mode (`--expert-cache`, `expert_cache_mib`), guarded so the default path keeps the
one-submission-per-token shape and the existing tests; (2) is a cheap smoke test of the merge inside an engine, and can
land first. Nothing in this slice is built yet.
