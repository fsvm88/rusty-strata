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
| 2 | the slot table as a device buffer + the expert kernels reading slots instead of expert ids; partial upload of a layer's expert stacks | pending |
| 3 | the host fallback merge in the MoE step (routes out, CPU compute, weighted add) and the S08-R010 invariance test on a synthetic layer with a tiny budget | **half built**: `moe::experts_contribution` computes a given set of experts and adds the weighted sum in router order, and a test asserts it reproduces the engine's routed sum bit for bit; the device's skip report and the merge are pending |
| 4 | the engine-level wiring: `HybridEngine` chooses an expert budget when the layer split alone is not enough, and `--expert-cache` / `expert_cache_mib` config | pending |
| 5 | `POST /v1/vram` (R016) and the adaptive tier (R013) | pending |

## Consequences

- The layer split stays the default. The expert cache is an addition, not a replacement: it needs the device MoE layer
  (G2) and the host expert path, both of which exist.
- A model can be served with fewer device layers but more resident experts; which combination wins is a measurement, not
  a decision, and will be recorded per file.
- The acceptance rule is unchanged: the output must match the CPU engine within the S11 tolerance for **every**
  placement, and the real-file tests keep asserting only the flip bound and the VRAM budget (S19-R083).
- Honest limit until slice 3 lands: a partial residency cannot be served at all, so `ExpertResidency` is data with no
  consumer yet — the planner is not magic, and this ADR does not claim a speed-up.
