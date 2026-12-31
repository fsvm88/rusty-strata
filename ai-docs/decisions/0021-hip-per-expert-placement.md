# ADR 0021: HIP per-expert placement, device-side expert table, and swaps

Status: **superseded by ADR 0061** (retired 2026-12-31: the HIP crate and its per-expert engine are gone; the Vulkan
`qwen4exp` and `nemochonk` paths own the expert slot pool, host LRU, adaptive/profile and governor logic below).
The historical status was: **proposed (design draft); stage 1 built (the indirection with the identity placement, test
switch only; synthetic evidence; see "Stage 1 built" below); stage 2 built (planner-driven per-expert placement from `device.expert_profile`, no swaps; synthetic evidence only; see "Stage 2 built" below). Stage 3 built (the swap pass, engine API only; synthetic evidence only; see "Stage 3 built" below). Stage 4 built (the server's adaptive keys and the pass at request starts; synthetic evidence only; see "Stage 4 built" below). Stage 5 built (in-place `/v1/vram` resize; synthetic tests and one real-file run; see "Stage 5 built" below).** Refines the seventh addendum of
ADR 0019 (which said, when written, that there is no HIP swap; stage 3 supersedes that) and ports S08-R011/R012/R013/R016 to the HIP backend. Evidence and the site
inventory are in `ai-docs/research/hip-expert-placement-sites.md` (line references there). Numbers below are estimates
unless marked measured.

## Context

- The HIP expert offload places each fused `ffn_{gate,up,down}_exps` tensor whole, in VRAM or pinned host memory, in
  load order (`qwen3moe.rs:81-90` via `Hip::claim_expert_bytes`, `lib.rs:416`). The expert kernels index one buffer
  by expert id: `base + eid * per_expert` in one helper, `sel_weights` (`kernels.hip:85-88`), plus the two bucketed
  kernels (`kernels.hip:2315`, `:2456`) and the host offset in `Mat::matvec` (`qwen3moe.rs:307`).
- So there is no per-expert location, no slot, and no way to move one expert. `POST /v1/vram` on HIP is a full
  unload and reload (`hip.rs:977-1030`).
- The wgpu engine already has per-expert residency (ADR 0018) with a planner (`strata_engine::expert_plan::plan`),
  a `(layer, expert) -> slot` table, and a swap rule (`strata-gpu/src/engine.rs:2060-2100`). Its swap rebuilds the
  staged device and replays the sequence, because its non-resident experts are served by a CPU fallback.
- HIP has an advantage: non-resident experts are read by the GPU over the bus (zero copy), so a miss needs no CPU
  fallback and no replay. The sequence state (KV, slot files, prefix pins) does not depend on placement.
- Decode for `qwen3moe`, `qwen2moe`, `mixtral` and `qwen35moe` is `step_rows(&[token])` with device-routed ids
  (`qwen3moe.rs:852-857`, `moe.rs:665-670`, `model35.rs:659-664`), so the default decode runs the `RowSel` path. For
  `qwen4exp` the MoE is `moe4` with host ids on every token (`model4.rs:1334`, `:1407`, `:1423`), so its routed
  matvecs are host-indexed.

## Decision

**D1. Indirection: a per-(layer, matrix) device pointer table.** Each routed matrix (gate, up, down) of a layer gets
a device array `ptrs[n_expert]` of `const uint8_t*`, 8 bytes per expert. An entry is the address of that expert's
bytes: a slot in a device segment (D5), or the expert's pinned home row. The host keeps the placement as `ResidencyMap`
(`expert_plan.rs:363`) and converts it to pointers when it publishes the table.
- `sel_weights` reads `eptrs[eid]` instead of computing `base + eid * per_expert`. The bucketed kernels read
  `ptrs[tile_expert[tile]]` instead of `w_base + tile_expert[tile] * per_expert`.
- The host path (`Mat::matvec(Some(e))`) resolves `(buffer, offset)` from its own map. Its kernels do not change.
- Rejected: slot index plus two bases (one `int32` per expert: a slot in a device region, or a row in a host region).
  The three reasons, each decisive on its own:
  (a) it needs one contiguous device slab per matrix, which rules out the segmented pools of D5 (a shrink would have
  to copy the slab, or a segment could never be freed on its own);
  (b) it fixes the host layout (the home of expert `e` is at `host_base + e * per_expert`), which rules out option B
  of D4 (a home row recycled to another expert);
  (c) it needs a per-block select between two base pointers in every routed kernel.
  The pointer table has none of the three: a segment can be any allocation, a home can sit anywhere, and each block
  does one load.
- Cost: a block-uniform address (`eid` depends only on `blockIdx.y`), so the load may compile to a scalar load. This is
  **inferred, not checked** (no `--save-temps` or resource-usage output was taken).

**D2. The table is only used in per-expert mode, and the default path is unchanged.** When the kernels are given
`eptrs == nullptr`, they keep today's arithmetic (`base + eid * per_expert`). A default decode (no expert cache) does
not set the table, so its code path is the same, apart from one uniform branch in `sel_weights`. The branch's cost is
**unmeasured** (see Cost).

**D3. When per-expert mode is on.** Today's per-tensor placement stays for an offload with no profile. Per-expert mode
is on when a profile is given or when adaptation is on (`device.expert_adapt_every`, D6). Without a profile, per-expert
mode ranks experts in layer-major order (Q2). **No profile is read at load today, on either backend:**
`Profile::from_bytes` (`expert_plan.rs:75`) exists but no server code calls it, and the wgpu last-layer residency uses a
uniform profile (`strata-gpu/src/engine.rs:340-350`). The load-time input is therefore a new key, `device.expert_profile`
(stage 2). The save side exists (`device.expert_profile_save`, `config/src/lib.rs:341`).

**D4. Host homes: every expert of a device layer has a pinned home row (all-pinned, the recommended default).** Pinned
host memory is `hipHostMallocMapped` (`kernels.hip:2803-2806`), the same memory today's offload uses. In all-pinned
mode the host copy is read-only: a swap is one host-to-device copy, and a shrink is a table edit plus a free.
- Cost: pinned RAM equals the bytes of all routed experts of the device layers, resident ones included. About 15.6 GiB
  for a Qwen3-30B-shaped Q4_K file (estimate, appendix section 6). Today's offload pins only the non-resident part.
- Alternative (option B, Q1): pin only the non-resident experts, and on a swap copy the cold expert back into the freed
  host row (one device-to-host copy). Pinned RAM then equals today's. The cost is a device-to-host copy per swap and
  more bookkeeping.
- The Swift pack (stated here as about 60 GB of routed experts against 62 GB of RAM) cannot be placed per expert under either option. **Wrong, corrected:** the routed experts are 35.5 GB (measured from the GGUF tensor offsets), the 28.8 GB `per_layer_token_embd` table is what makes the file large, and the pack does load with per-expert placement (see the addendum below).
  Per-expert mode is refused when the homes do not fit host RAM (`expert_plan::Placement::fits_host`).

**D5. Segments and budget.** The device slots of a layer are held in **segments**: each segment is one allocation per
matrix (gate, up, down), and holds `K_l` expert slots, with `K_l = max(1, floor(segment_bytes / slot_bytes(l)))`.
`segment_bytes` is S08-R016's segment size: 512 MiB by default, 64 MiB minimum (Q9). A layer's `S_l` slots are split
into `ceil(S_l / K_l)` segments, and the last one may be shorter, so the allocated bytes equal `S_l` slots exactly.
- The slot stride is `round_up(per_expert, 256)`, so every slot base is 256-byte aligned (kernels already address experts
  at byte offsets, so this only adds alignment). The planner's per-layer size is the sum of the three padded strides, and
  `plan()` already takes a per-layer size (`expert_plan.rs:271`). Padding costs at most 3 x 255 bytes per slot (about
  0.03% of a 2.53 MiB expert). The budget counts the padded bytes actually allocated.
- Granularity, stated plainly: for a 128-expert layer of the Qwen3-30B shape (about 324 MiB per layer, estimate), the
  512 MiB default puts a whole layer in one segment, so a shrink frees a layer's worth at once. A 64 MiB segment gives
  roughly 25-slot segments (estimate). Which default to use is Q9.
- **Shrink (D10), no peak.** Choose a victim segment (the lowest-ranked or least-counted residents). Point its experts at
  their pinned homes (a table edit; in all-pinned mode the homes exist). Any expert the plan keeps may move only into a
  free slot already in another segment (a device-to-device copy); if there is none, it is demoted. Sync, then free the
  victim's allocations. No new allocation happens during a shrink, so it never needs more VRAM than it had.
- **Grow (D10).** Allocate one new segment (at most `segment_bytes`), copy the chosen experts into it from their homes,
  publish their table entries (stream-ordered), and only then use the slots. The grow needs one segment of free VRAM; if
  the allocation fails it is refused with a typed error and the placement stays as it was (S08-R015).

**D6. Swap rule: a pure function in `expert_plan`.** `plan_swaps(counts, resident, max_swaps) -> Vec<(layer, hot,
cold)>` follows the wgpu rule (`engine.rs:2060-2100`): per layer, at most `max_swaps` times, take the hottest
non-resident expert and the coldest resident one, and swap only if the hot count is strictly greater. It is a pure
function and unit-tested. Sharing it with wgpu is a follow-up (it changes `strata-gpu`, not this ADR). Built (stage 3) as
`strata_engine::expert_plan::plan_swaps(counts, resident, n_expert, max_swaps)` over layer-major slices. Its tie-break
differs from wgpu's on purpose: the hot expert is the lowest id among the hottest, the cold one the lowest id among the
coldest. wgpu's `max_by_key`/`min_by_key` pick the last maximum and the first minimum of its own resident list. The
strict rule is the same, so a tie never swaps on either. A wgpu migration would change only which expert is picked among
ties.
- Counts: the rule needs routing counts, and today the device counters are enabled only when
  `device.expert_profile_save` is set (`HipTier::counts`, `hip.rs:539-541`, passed to `set_route_counting` at load,
  `hip.rs:396`). **Adaptive mode enables route counting
  at load whenever `device.expert_adapt_every` is set, with or without a save path** (Stage 4 changes that condition).
- Execution: the hot expert's three matrices are copied from its home into the cold expert's slot (the slot is reused,
  so no free slot is needed). The table entries are then set: hot to slot, cold to home. In option B the cold expert
  is first copied back to the freed home row.

**D7. Synchronisation: one stream, and the boundary is the request.** Copies, table uploads and kernel launches all
run on the engine's single stream, so a launch can never read a half-updated table (S08-R012 holds by construction).
A pass runs at a request's start, after `hip.sync()`. A segment is freed only after a sync. No reader exists outside the
stream. Unlike wgpu, there is no rebuild or replay: the sequence state is untouched.

**D8. Numerics do not depend on placement.** The kernels read the same bytes from a different address, and the
accumulation order follows the `used` slot loop (`moe.rs:1177`, `qwen3moe.rs:1469`), not where an expert lives. So
placement cannot change the output. The bucketed and rows paths are already bit-equal (ADR 0019 second pass;
`the_expert_bucketed_chunks_are_the_token_by_token_rows`), so the bucket gate can change with placement without changing
output. The gate (`qwen3moe.rs:1449`, `self.offloaded > 0`, cached at load) is recomputed whenever the placement changes.

**D9. Metrics.** The routed-expert hit and miss counts (`ExpertStats`, `lib.rs:2050`ff) and `expert_slots()`
(`qwen3moe.rs:791`) are derived from whole-tensor placement, so they are wrong once one layer is mixed. In per-expert
mode they are derived from the device counters, which are exact per request: hits = sum over experts of
`counts[layer][e]` times `resident(layer, e)`, using the placement at that request (constant within a request). If the
counters are off, nothing is reported, and `expert_counts_derived` is set to false for the mode. With D6's counting rule,
the hit metrics are available in every adaptive run.

**D10. Resize in place (per-expert mode only).** `POST /v1/vram` shrinks and grows by whole segments (D5), with no
unload and no reload, and keeps the sequence. The shrink needs no new VRAM; the grow needs one segment. The budget
formula (`hip.rs:977-1000`) is unchanged. The non-per-expert mode keeps today's unload and reload.
- **The resulting placement is not the planner's output for the new budget.** A shrink removes the victim segment's
  experts, so the resident set afterwards is the old set minus those experts. The planner's prefix is global across
  layers, and nothing re-plans on a shrink. With adaptation off, the placement stays that way until the next full load,
  so the Stage 2 invariant "table equals the plan's prefix" stops holding after the first shrink. With adaptation on, later
  swap passes move the set back toward the counts. To keep the victim useful, fill segments in rank order within each
  layer, so a segment holds that layer's coldest experts (an optional refinement).
- Tests for the resulting placement (see Stage 5): after a shrink the resident set equals the old set minus the victim's
  experts; after a grow it equals the old set plus the copied experts. Output equality alone cannot show this, because
  D8 makes the output placement-invariant.

## Staged plan

Each stage can be tested on its own, and the default behaviour is unchanged until stage 2 is switched on.

**Stage 0 (this ADR).** Docs only.

**Stage 1. The indirection, placement unchanged.**
- Changes: `RowSel` gains `eptrs` (`kernels.hip:40-49`, mirrored in `batch.rs:21-30`); `sel_weights`; the bucketed
  kernels; the tiled guard in `launch_q8k` (`kernels.hip:3426`) must test `eptrs == nullptr` as well as `eids`; the
  host map in `Mat`. A test-only switch sets the table. Production never sets it.
- Tests (`crates/strata-hip/tests/expert_table_hip.rs`, new): (a) for each exact kind, the table result equals the
  formula result bit for bit, on a **permuted** layout (experts copied in a shuffled order into the slots, the table
  pointing at the shuffle), for one row, several rows and the bucketed path (n >= 2); (b) the whole model on the synthetic files for
  `qwen3moe`, `qwen2moe`, `mixtral`, `qwen35moe` and `qwen4exp`, with the permuted layout, against the CPU engine.
  The identity table cannot prove the indirection, because a kernel that ignores the table still passes it.
- Mutation checks: a kernel that ignores `eptrs` (must fail (a) and (b)); an entry off by one expert; a bucketed
  kernel that uses the wrong layer's table; a shared expert wrongly routed through the table; the tiled guard removed
  (routed rows then take the shared-weight path). A struct-layout mismatch fails the `static_assert`s on both sides
  (`offsetof` and `sizeof` for `RowSel`).
- Also recorded (not claimed): the resource usage of the changed kernels before and after (`hipcc
  -Rpass-analysis=kernel-resource-usage`).
- Default: unchanged, because the table is never set.

**Stage 2. Planner-driven placement, no swaps.**
- Changes: a new load-time key `device.expert_profile` (read with `Profile::from_bytes`, mismatched dimensions refused).
  The loader computes `slot_bytes(layer)` (padded, D5), calls `plan()` with the profile's ranking (or the layer-major
  default, Q2), builds the segments (D5) for the resident experts, pins homes for all (D4), and builds the table.
  Derived counters per D9, and the bucket gate per D8. Per-expert mode is refused when the homes do not fit host RAM.
- Tests (synthetic): placement invariance. For seeded random resident sets (all resident, none resident, random masks,
  profile-driven), logits are bit-equal to the CPU engine and to each other. Planner determinism and monotonicity (unit).
  The table entries equal the plan's resident prefix (a test that compares them). Padded bytes allocated equal the
  planner's `resident_bytes` (a free-memory delta on the card, with a stated tolerance).
- Mutation checks: the ranking reversed (table and plan must disagree and the test must fail); a home row missing for a
  non-resident expert (must fail on logits); the stride unpadded (alignment assertion).
- Real file (6 GB cap, Qwen3-30B Q4_K_M, the only file with a measured baseline): **first, learn a profile** with the
  existing counters (`device.expert_profile_save` with `device.expert_cache_mib`, ADR 0019 seventh addendum). Then
  compare, at the same budget: today's per-tensor placement, per-expert with the default ranking, per-expert with the
  learned profile. Report decode ms per token (`bench_hip.rs`, repeated, as ADR 0019's tables do), the measured hit rate,
  and whether the argmax matches the CPU engine.

**Stage 3. The swap pass (engine API, not the server).**
- Changes: `plan_swaps` (D6); a model method that runs one pass between requests (D7); the copy, the table upload and
  the sync order as in D6 and D7.
- Tests (synthetic): `plan_swaps` unit tests (strict `>`, the bound, ties give no swap, all resident, none resident).
  After a pass, the table equals a fresh load with the same placement, and the logits are bit-equal to that fresh load.
  A swapped slot's bytes equal its home's bytes (read back and compared). A poisoned segment (test-only fill) freed after
  the pass leaves the output unchanged. A pass inside a request is refused with a typed error.
- Mutation checks: skip the host-to-device copy (a stale slot; must fail on logits); skip the table upload (must fail);
  drop the strict `>` (a tie-swap test shows churn in the swap count).
- Real file: pass cost in milliseconds and bytes, measured. No claim until measured.

**Stage 4. Server wiring.** Remove the HIP refusals for `device.expert_adapt_every` and
`device.expert_adapt_max_swaps` (`device.rs:330`). Enable route counting at load whenever `device.expert_adapt_every` is
set, with or without `device.expert_profile_save` (D6). Today's gate is `HipTier::counts` (`hip.rs:539-541`); the refusal
at `hip.rs:674` (counts without `expert_vram`) stays, and the adaptive keys need `expert_vram` for the same reason. Run the pass at request
start, as `gpu.rs:546` does. Use the D9 metrics.
- Tests: extend `crates/strata-server/tests/hip_expert_tier.rs` (the pass waits for the next request; the text equals
  the CPU engine's; the profile is saved; the refusals). Mutation-check each new test once.

**Stage 5. In-place resize (D10).**
- Tests (synthetic): a conversation with a resize between turns keeps the sequence, so the next logits equal an
  uninterrupted run. Grow and shrink give the fresh-load logits for the same placement, and the resident set after each
  is checked as in D10 (old set minus the victim's experts; old set plus the copied experts). A shrink under memory pressure (the test holds a
  reserve that leaves no room for one more segment) frees the victim segment's bytes and allocates nothing: the test
  counts the device allocations made during the shrink, which must be zero, and checks the freed byte count equals the
  segment's. A grow adds exactly one segment (one allocation per matrix, counted), and its logits equal a fresh load
  with the same placement. A grow that does not fit free VRAM is refused with the placement unchanged. A layer
  switching between the rows path and the bucketed path after a resize gives equal output.
- Mutation checks: a shrink implemented as a rebuild (allocate the new segment before freeing the old) must fail the
  zero-allocation count; a shrink that frees before the sync must fail the poisoned-segment test; a grow that uses the
  slots before the table is published must fail the logits test.
- Real file: resize timing against unload and reload, and the VRAM the shrink frees (`hipMemGetInfo` delta), measured.

**What is verified where.**
- Synthetic files (`tests/*hip*.rs`, `hip_expert_tier.rs`): kernel and table correctness, the permuted layout, the
  planner integration, the swap and resize logic, the refusals, and the mutations. They do not cover VRAM limits, timing,
  the real quant mixes (Q4_K_M sets some layers' `ffn_down` to Q6_K), or real hit rates.
- Real file under the 6 GB cap (Qwen3-30B Q4_K_M): the profile, the timings, the hit rates and the memory. Swift is out
  of scope for per-expert placement (D4); Qwen3.6 and Mixtral are optional checks.

## Stage 1 built (synthetic evidence only)

What is in the tree (commits `fc268f4`, `4f322b7`, `1543bb6`, and the docs commit):
- The kernels read the table. `RowSel` has `eptrs` after `per_expert` (48 bytes; `static_assert`s in `kernels.hip` and a
  `const` assert in `batch.rs`). `sel_weights` returns `eptrs[eid]` when the table is set and the stride otherwise. The
  two bucketed kernels read `eptrs[tile_expert[tile]]` the same way. `plain_sel` sets `eptrs = nullptr`. The tiled
  guard in `launch_q8k` also requires `eptrs == nullptr`. `RowSel::with_table` sits on top of `with_experts`, so the
  table path keeps the stride too.
- The host path: `Mat::matvec(Some(e))` resolves the expert's bytes from its own host map (address and pinned flag per
  expert) and passes a non-owning `Buffer` view (`Buffer::borrowed`, which frees nothing) to the unchanged `_at` kernels.
  The Iq4Nl/Q2_0 branch takes the same view.
- Only routed tensors get a table (`load_expert` with more than one expert); the shared expert is loaded with `load` and
  never has one. A table is built only when the test switch `Hip::set_expert_table_layout` is set (`#[doc(hidden)]`,
  production never sets it). `Hip::expert_tables_built()` counts the uploads. A tabled matrix refuses a rows call without
  ids (`matvec_rows` with `experts = None`).
- Layouts for the test switch: `Identity` (the table of today's placement), `Permuted(seed)` (every expert stored in
  another slot, one seeded cycle, so no fixed point), `Mixed(seed)` (the even or odd experts also copied to device
  memory, and the table points at the copy for those and at the tensor's own bytes for the rest).
- The table is 8 bytes per expert on the device (`Mat::table`, boxed so the production `Mat` does not grow).

Verified (`crates/strata-hip/tests/expert_table_hip.rs`, synthetic fixtures, RX 9070 XT; each run once with
`--test-threads=1`, all passing):
- The 17 exact kinds (F32, F16, BF16, Q8_0, Q2_0, IQ4_NL, Q2_K..Q6_K, IQ2_XXS, IQ3_XXS, IQ2_S, IQ3_S, IQ1_M, IQ4_XS)
  through `Hip::matvec_rows`, one row and three rows, the table on a derangement of the experts against the stride path
  on the unpermuted tensor, bit for bit.
- Whole models, five architectures, full split and partial split (the last layer on the CPU, which sends the device
  layers down the per-token path), offload off and on (`AllHost`, and `FirstResident`, where layer 0's gate and up are
  resident): the identity, permuted and mixed tables give the stride path's logits (every step) and slot file, bit for
  bit. The table count is three per device layer, so the shared expert has none.
- qwen3moe with Q4_K experts offloaded: the bucketed prefill (8 rows, enabled and offloaded per the model's own reports)
  with the identity, permuted and mixed tables, bit for bit.
- No table without the switch (`the_default_path_builds_no_expert_table`).

Mutation checks (each applied once, its test run, then restored from the committed file; all restored, `git status` clean):

| Mutant | Caught by |
|---|---|
| M1 `sel_weights` ignores the table | permuted, bucketed, kernel test (identity and mixed pass: their storage is the stride order, as the design says) |
| M2 the bucketed Q8_K kernel ignores the table | permuted, bucketed |
| M3 table entry off by one expert (device and host map) | identity, permuted, mixed, bucketed |
| M4 host path reads entry 0 | identity, permuted, mixed (the host path is reached in the partial split; the test does not say which device layers took it) |
| M5 shared expert gets a table | identity, permuted, mixed, bucketed (refused with an error on its first matvec) |
| M6 default load builds an identity table | the default-path test |
| M7 a device copy holds another expert's bytes | mixed, bucketed |
| M8 Rust `offset_of!(RowSel, eptrs)` wrong | compile error (E0080) |
| M8c C `static_assert` wrong | hipcc error |
| M10 the `up` table takes the `gate` slot order | permuted, bucketed |

Not mutated: the tiled-guard change (`eptrs == nullptr` in `launch_q8k`). It is an equivalent mutant on every path built
here, because a table is only ever set together with `eids` (`with_table` requires `with_experts`), so the guard's value
does not change; it guards a call shape nothing builds yet. The "wrong matrix's table" case is M10 (a table built from
another matrix's layout), not a call site that swaps two matrices' tables: a table belongs to its `Mat`, and no code
path hands one matrix another's table.

Default-path cost (`the_default_decode_ms_per_token_on_the_synthetic_file`, release, synthetic qwen3moe with Q4_K experts,
8 layers, 64 experts, 8 used, width 512, 100-token decode after a 4-token prompt, the median of 5 runs of 100 tokens per
process; the card idle, `rocm-smi` 0%): the baseline binary (before this stage) and the stage 1 binary, alternated,
10 process pairs each. Baseline medians of the process medians: 3.466 ms/token (range 3.464 to 3.535); with the table
code: 3.470 ms/token (range 3.468 to 3.476). Difference about +0.1%, under the 1% threshold (Q7). The earlier pairs,
run while another session had the card busy (76% GPU use), spread from 3.5 to 20 ms/token and showed nothing, and were
discarded. The timing is of a launch-bound 8-layer synthetic model.
**Real file, measured:** Qwen3-30B-A3B Q4_K_M, `strata bench --device hip`, 12,000 MiB cap (32 of 48 layers on
the device, the CPU runs the other 16), 64-token prompt, 64 generated, 3 reps per run, 5 alternating process pairs, release
builds of `4f322b74^` (before stage 1) and `4f322b74` (stage 1), both with a one-line patch that reads the cap from an env
var (their `bench` has no cap flag; the patch is not in the repo). Decode medians of the runs, baseline 12.995, 13.004,
12.972, 12.924, 12.931 (mean 12.965 tok/s); stage 1 12.946, 12.941, 12.957, 12.967, 12.996 (mean 12.961): **-0.03%**,
inside the spread. Prefill is 22.4-22.9 tok/s on both. This is the exact-kernel build of then, on a run where a third
of the layers are on the CPU (device layers 5.8 s of 14 s per rep), so it bounds the table's cost on the device share
only; the fast-mode kernels and later were not part of the comparison.
Because the cost is under the threshold, the uniform branch in `sel_weights` and the bucketed kernels is kept, and no
separate kernel specialisation is compiled.

Built with the stub too: `ROCM_PATH=/nonexistent cargo test -p strata-hip --no-run` (a separate target dir) exits 0 with
no warnings.

Not done (stage 1 is open on these): no resource-usage comparison of the changed kernels (`-Rpass-analysis`); no
measurement of the offloaded decode with a table; no real-file run; the bucketed path is covered only in qwen3moe (the
only family with a bucketed kernel); the `qwen4exp` decode through `moe4` is covered by the partial split only when the
device layers take the per-token path (the test asserts the tables and the output, not which host route ran).

## Stage 2 built (synthetic evidence only)

What is in the tree (commits `b9239b9` planner and loaders, `b37f8a8` config and server, `961d295` and the test commits
after it):
- **Config.** `device.expert_profile` (a path; unset keeps the per-tensor placement). The server reads and parses the file
  at HIP engine open (a refusal names the path and the reader's message), refuses it without `device.expert_cache_mib`,
  and refuses it on the wgpu engine by name. The loader checks the profile's dimensions against the model (typed
  `Invalid`, no panic).
- **Planner (`crates/strata-hip/src/expert_place.rs`).** `build` takes the profile's ranking restricted to the device
  layers and calls `expert_plan::plan` with the padded slot bytes (the sum of the three matrices' strides, D5). Each
  device layer's resident experts take slots in rank order, the same in gate, up and down. Segments: `K_l = max(1,
  floor(segment / slot))` slots per segment, `ceil(S_l / K_l)` segments, the last one shorter. The stride is the
  per-expert bytes rounded up to 256 (D5). `DEFAULT_SEGMENT_BYTES` = 512 MiB (Q9); `MIN_SEGMENT_BYTES` = 64 MiB is
  enforced since follow-up 3 (only the synthetic override goes below it).
- **Loader (`Mat::load_planned` in `qwen3moe.rs`; `Mat::load_routed` dispatches).** The whole fused tensor is one pinned
  home (all-pinned, D4; the host copy is never written). Resident experts are uploaded into one device allocation per
  segment and matrix. The table is the stage 1 `ExpertTable`: the device array of addresses, the host map, and the
  segments, which the `Mat` owns (`Buffer` drops them). A slot address that is not 256-aligned is a typed error at load.
  The four loaders (qwen3moe, `moe` for qwen2moe and mixtral, qwen35moe, qwen4exp) call `plan_model` before their layer
  loop. With no profile it returns `None` and each call takes `Mat::load_expert` as before; the only other default-path
  change is that the Q8_K scratch allocation moved into a helper (`q8k_scratch`) with the same code.
- **Refusals (typed `HipError::Invalid`).** The stage 1 test switch with a profile; no expert budget (the message names
  `device.expert_cache_mib`); the homes do not fit host memory (`MemAvailable` since follow-up 2, or a test override); a profile of other
  dimensions. The budget is never claimed per tensor in this mode (`claim_expert_bytes` is not called).
- **Bucket gate (D8).** The non-resident stored bytes are added to `offloaded` at load, so `offloaded > 0 && eligible`
  follows the placement.
- **Metrics (D9).** `expert_place::Account` drains the device counters once and feeds two host accumulators: the route
  counts (the profile fold reads them, and they keep their meaning across requests) and the stats (cleared on each read).
  Hits are the counts of resident experts, misses the rest, and `read_bytes` the misses times the stored bytes of one
  expert's three matrices. Per-tensor `ExpertCount` is off in this mode. `expert_slots` is the resident count. The server
  sets `expert_counts_derived` to false in this mode, so the hit rate is measured and published. A profile turns the
  route counters on (`Hip::set_expert_profile`).

Verified (synthetic fixtures, RX 9070 XT; each binary run once with `--test-threads=1`, one device test at a time):
- `crates/strata-hip/tests/expert_place_hip.rs` (new), 10 tests: 9 pass, 1 hand-run (ignored by default).
  - `placement_does_not_change_the_logits_on_any_architecture`: five architectures, Plain (F32) and Mixed (K-quant)
    weights, six placements each (all resident; none resident; three seeded random profile and budget pairs; a skewed
    profile at a third of the bytes). Every step's logits are bit-equal to the default per-tensor path. Each published
    resident set equals the test's own `expert_plan::plan` on its own inputs; every non-resident entry is its home; the
    resident slots are aligned and a stride apart within a segment; the segments hold exactly the residents. On the qwen3moe
    Q4_K file the bucket gate is seen both off (all resident) and on (none resident).
  - `the_placed_logits_equal_the_cpu_engine_on_the_q8_0_file`: bit-equal to the CPU engine, on a width-96 Q8_0 qwen3moe
    file (34-byte blocks, so the stored bytes per expert are not 256-aligned), under three placements.
  - `the_unaligned_experts_are_padded_in_their_slots` (the same file, the premise asserted), and
    `a_partial_split_places_only_the_device_layers` (last layer on the CPU; bit-equal to the default partial split).
  - `the_hits_and_misses_follow_the_placement_on_a_mixed_layer`: the stats equal the route counts times the placement,
    exactly (hits, misses, read bytes); each routed use is counted once (six tokens, two experts, two layers); both
    readers are drained afterwards; the order in which the two readers are called does not change the stats.
  - Refusals: wrong dimensions (layers, then experts), no budget, homes that do not fit host memory, the test switch with a
    profile (`a_profile_of_the_wrong_dimensions_is_refused_at_load`, `a_per_expert_placement_is_refused_without_a_budget_or_when_the_homes_do_not_fit`).
  - `the_default_path_builds_no_placement` (five architectures: nothing published, no table uploaded) and
    `with_no_resident_expert_every_entry_is_a_home`.
  - Hand-run `the_segments_take_the_planned_bytes_of_free_memory` (`--ignored`): two qwen3moe loads that differ only in the
    resident set. The free-memory delta is 6,291,456 bytes, equal to the planner's padded bytes, within a 1 MiB tolerance.
    The first attempt used Q4_K experts (0.84 MiB planned) and read a delta of 0, below the driver's reporting granularity;
    that is why the fixture is F32.
- Pure unit tests in `expert_place` (8, no device): the stride padding, the segment arithmetic, the prefix and padding,
  the off-device layers, determinism and monotonicity in the budget (over `build`, which calls `expert_plan::plan`), the
  wrong dimensions, and the homes refusal.
- Server (`strata-server`): `hip_expert_tier::a_profile_places_the_experts_and_the_text_is_the_same` (the text equals the
  resident engine's; the hit rate is measured, not derived; misses occur); `device_select`:
  `the_wgpu_engine_refuses_the_expert_profile_key_by_name` and `the_hip_engine_refuses_an_expert_profile_without_a_budget_or_a_bad_file`.
  Config (`strata-config`): `expert_profile_is_a_path_text_unset_by_default`; the full config suite passes.
- Regressions, run serially on the card: `expert_table_hip` (stage 1: 6 pass, 1 ignored), `expert_counts_hip`,
  `route_counts_hip`, `qwen3moe_hip`, `moe_hip`, `rows_hip`, and the server's `hip_expert_tier` (8 pass, 1 timing test ignored)
  and `device_select`.
- Gates: `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; the same with
  `--features gpu,strata-server/hip,strata-cli/hip`; and the stub build (`ROCM_PATH=/nonexistent`, a separate target dir)
  `cargo check --workspace --all-targets --features gpu,strata-server/hip,strata-cli/hip`, which has no warnings.

Mutation checks (each applied once, its test run, then restored with `git checkout`; the tree was clean after each):

| Mutant | Caught by |
|---|---|
| M1 the planner's ranking reversed (`expert_place::build`) | `placement_does_not_change…`, at the resident-set comparison (the table and the plan disagree). The logits do not change (D8). `the_hits_and_misses…` still passes: it compares the counts with the placement the loader published, so it cannot see a wrong plan. |
| M2 every non-resident home row zeroed (`load_planned`) | `placement_does_not_change…` on the logits: Qwen3 Plain, none resident, step 0 has 96 logits that differ. |
| M3 the stride left unpadded (`padded_stride` is the identity) | `the_unaligned_experts_are_padded_in_their_slots`, at load: "expert 0 is at …, not 256-byte aligned". Equivalent on the aligned fixtures (every other test passes under it), because the stride is observable only when the per-expert bytes are not a multiple of 256. |

Not done, and what is uncertain:
- **No real-file run (Q6).** No profile has been learned on Qwen3-30B Q4_K_M, and there is no decode timing, no
  hit-rate measurement, and no comparison of placements. The synthetic tests say nothing about VRAM pressure.
- **Stages 3 to 5 not started:** the swap pass, the server's adaptive keys, and the in-place resize. `POST /v1/vram` still
  unloads and reloads, and each load re-plans at the new budget.
- **The device table is checked through its host map,** the addresses that were uploaded. There is no device readback.
- **The counters-off branch of D9** (`Account::take_stats` returns `None`) is not reachable in production, because a
  profile turns the counters on. It is untested.
- **The alignment mutant is observable only for per-expert bytes that are not a multiple of 256.** Only the width-96 Q8_0
  qwen3moe fixture has that shape. The other architectures' fixtures are all multiples of 256.
- **The CPU engine comparison is bit-equal on qwen3moe Q8_0 only.** The other four architectures are compared with their
  default device path (bit-exact) and not with the CPU engine here.
- **The planner's `fits_host` is conservative:** it charges the padded slot bytes of the device layers' homes, so up to
  3 x 255 bytes per expert more than the homes hold.

### Follow-up 1: a failed segment allocation replans (S08-R015; synthetic evidence only)

- **What.** A failed expert segment allocation no longer aborts the load. `expert_place::load_placed` runs the whole layer
  loop of each of the four loaders as a closure (dense weights are rebuilt on each attempt, which is accepted). A segment
  allocation goes through `Hip::alloc_segment`, which records the failed size; only a recorded segment failure replans.
  Any other error passes through unchanged. The failed attempt's partial buffers are freed when the closure's values
  drop. The planner then runs again at the new budget.
- **The rule.** `next = min(budget, plan.resident_bytes) - failed_segment_bytes` (saturating). Subtracting from the raw
  budget would not progress: the tests and the server use budgets far above the resident bytes, so the plan would not
  change. Subtracting from the plan's resident bytes drops at least one resident expert each time, so the loop ends. With
  no resident expert left no segment is allocated, and the load uses every pinned home. This is not S08-R015's halving of
  slots (`expert_plan::replan_after_alloc_failure`, pure, unused by the HIP path): that rule keeps a fixed fraction of the
  ranking whatever the failed size, and the budget here is in bytes. The wgpu engine's retry (`strata-gpu/src/engine.rs`)
  drops a layer instead. Each replan writes one `eprintln!` line (the crate has no logging dependency).
- **Publish once.** The side effects moved to the successful attempt: `Hip::expert_placement_published` stores the
  offloaded bytes (it was an `fetch_add` per call), and `begin_placement_attempt` clears the matrices published by an
  earlier attempt. `PlacementReport` gained `budget` and `replans`. `Hip::expert_tables_built` still counts every table
  uploaded, including those of a failed attempt (documented, not reset).
- **Fault switches (test only, hidden).** `Hip::fail_segment_alloc_after(n)` fails the nth segment allocation once;
  `Hip::fail_segment_allocs_from(n)` fails every one from n on; (`Hip::clear_segment_alloc_faults` had no caller and was removed). Off, the cost is one
  relaxed load per segment allocation.
- **Leak check.** `strata_hip::live_device_buffers()` (hidden) counts the owned device and pinned buffers alive on the
  calling thread (thread-local, so parallel tests do not see each other; borrowed views are not counted).
- **Evidence (synthetic, RX 9070 XT, `expert_place_hip`, `--test-threads=1`).**
  - `a_failed_segment_allocation_replans_to_a_plan_that_fits`: the Qwen3 Q4_K fixture with one-slot segments; every
    segment allocation of the clean run is failed once in turn. Each run's logits are bit-equal to the default path; the
    budget equals the clean plan's resident bytes less the failed segment (computed in the test), and the published
    placement passes `check_placement` at that budget (the planner's resident set, the tables, the segment bytes); the
    live-buffer count returns to its baseline. The premises assert that a matrix has two segments (so a partial exists)
    and that there are at least three segment allocations.
  - `a_placement_that_cannot_allocate_loads_every_expert_on_its_home`: every segment allocation from k on fails, for every
    k. At k = 1 the resident set is empty, no segment exists, every table entry is a home, and the logits are bit-equal.
    For every k the resident set equals the planner's at the final budget and nothing outlives the load.
  - The other `expert_place_hip` tests pass (11 pass, 1 hand-run ignored); the regression binaries `expert_table_hip`,
    `expert_counts_hip`, `route_counts_hip`, `qwen3moe_hip`, `moe_hip` and `rows_hip` pass.
  - Mutations (each applied once, the tests run, the file restored): **M1** the replan removed (the `take_segment_failure`
    check always fails): both tests fail at the load. **M2** the partial segments forgotten on a failed allocation
    (`std::mem::forget`): caught by the live-buffer count, once the failing matrix has a partial. With three-slot
    segments the fixture has one segment per matrix, so M2 survived; the first run of the tests did not catch it, and
    that is why the tests use one-slot segments.
- **Not done.** No real-file or VRAM-pressure run (the synthetic card is not under a cap); no timing of a replan; the
  wgpu engine is untouched; the failed attempt's dense rebuild is not measured.

### Follow-up 2: the homes must fit MemAvailable (synthetic evidence only)

- The host-memory bound of the homes is `MemAvailable` from `/proc/meminfo` (`expert_place::host_mem_available`), not
  `MemTotal`: the homes are allocated at load, so what the kernel can give now is the bound that matters. The parser is
  pure (`expert_place::mem_available_of`, unit-tested on sample texts: the value, the absent line, a non-number, a longer
  key). With no `MemAvailable` the load refuses with the typed error that names it. `strata-server`'s hardware probe
  already reads `MemAvailable`, but `strata-hip` cannot depend on the server, so the parser is duplicated.
- The test override is `Hip::set_host_mem_available_bytes` (hidden). The refusal test fakes 1 MiB and checks the message
  names `MemAvailable`; a second half fakes a large value and checks the homes are not refused for memory.
- Mutation: the parser reads `MemTotal` instead: the unit test `the_host_memory_is_mem_available_not_mem_total` fails.

### Follow-up 3: `device.expert_segment_mib` and the 64 MiB minimum (S08-R016; synthetic evidence only)

- **The key.** `device.expert_segment_mib` (integer MiB; unset is the engine's 512 MiB). The config table refuses below 64
  with the range message ("at least 64"); the server refuses below 64 and refuses the key without `device.expert_profile`;
  the engine's `Hip::set_expert_segment_mib` refuses below `MIN_SEGMENT_BYTES` with a typed error naming the minimum. The
  CLI reads it from the config file, as it reads `expert_profile` (the config keys have no env mapping and no flag).
- **Where it travels.** In `HipTier.segment_mib` into `Loaded::open`, not in `HipOptions`: `HipOptions` is applied after
  `open_tiered` has loaded the model (the first load happens inside `open`), so a size there would arrive after the plan
  was made. It is applied at every load, so a reload keeps it.
- **The bypass.** `Hip::set_expert_segment_bytes` (hidden) still sets any size, for the KiB-sized synthetic experts.
- **Evidence (synthetic).** `the_segment_size_public_path_refuses_below_the_minimum_and_reaches_the_placement`: 0, 1 and
  63 MiB refused, 64 and 512 accepted; then, with an F32 fixture whose slot is 9 MiB (3 MiB per matrix, e 512, nff 1536,
  eight experts, all resident), the segments of each matrix are [7, 1] at 64 MiB and [8] at 512 MiB. The count changes
  because the value reaches the planner. Config: `expert_segment_mib_is_a_whole_number_of_at_least_64_mib`. Server:
  `the_segment_size_key_needs_the_profile_and_the_minimum` (`device_select`); `hip_expert_tier` passes with the new field.
- **Mutations** (each applied once, the tests run, the file restored): the engine minimum removed (the public-path test
  fails at the first refusal); the config minimum removed (`Kind::Int(1, ..)`; the config test fails at 63).
- **Not done.** No real-file run, so the 512 MiB default and the segment size's effect on VRAM and timing are not measured.
  The segment size is not a CLI flag and not in `HipOptions`.

## Stage 2 real-file run (12 GB cap)

The stage 2 evidence on the real file, the first real-file run of the per-expert placement. Test:
`crates/strata-hip/tests/expert_place_real.rs` (one `#[ignore]` test, hand-run). One model, one machine (RX 9070 XT,
gfx1201), one learned profile, one held-out prompt. Numbers are measured unless marked. The final run is run 3; runs 1
and 2 are the reproduction checks (run 1 had the greedy-token check only, run 2 added the teacher-forced pass and
the first-divergence report, run 3 added the near-tie check on the teacher-forced flips).

**Cap and memory.** The card is shared, so the cap is 12 GB for the process, with a 12.3 GB ceiling for the card-wide
used memory. **rocm-smi (`--showmeminfo vram`, sampled once a second) is the authoritative card-wide peak.** The
in-test readings (`hipMemGetInfo`, 9.0 to 9.2 GB) are lower and I could not explain the difference: at the start of
the test the gap was about 1.5 GB in run 1 and about 2.6 GB in run 3, so it is not a constant offset.
- rocm-smi peak: **11.04 GB** in run 1 and **12.11 GB** in run 3, under the 12.3 GB ceiling. The run 3 margin was only
  about 0.19 GB.
- Baseline before the runs: 1.84 to 1.90 GB in run 1, and **2.90 GB in run 3** (2.79 GB after the run). The 2.90 GB is
  above the 2 GB you set. No compute process held the card (`rocm-smi --showpids`), so it is the desktop. The
  baseline moved between runs, and I did not control it.
- The earlier ADR 0019 real-file numbers used 6 GB and 5.5 GB caps and are **not directly comparable** to these.

**Budget.** `device.expert_cache_mib` = 7168 MiB (7 GiB) of routed experts in video memory, out of 16740 MiB of routed
expert bytes in the file (43%). The budget was chosen so that the process stays under the cap with margin; no other
budget was tried.

**Phase A: the learned profile.** Per-tensor offload at the same budget, route counting on, four learning prompts
(prose, Python, chat, JSON), each prefilled and then decoded 48 greedy tokens (501 tokens in all, 192,384 routed uses).
The counts were folded with `Profile::from_counts`, written with `expert_plan::write_atomic` (47,400 bytes) and read
back with `Profile::from_bytes` before use.

| share of (layer, expert) pairs, hottest first | pairs | share of routed uses |
|---|---|---|
| top 10% | 614 | 31.4% |
| top 25% | 1536 | 56.0% |
| top 50% | 3072 | 83.3% |

5700 of the 6144 pairs were used at least once while learning; the other 444 are never ranked and so never resident.

**Phase B: three placements, same budget, held-out prompt.** The held-out prompt is a 48-token timed prompt (of 86 tokens,
a fiction passage, not used for learning), then 16 greedy tokens. Each configuration: one warm-up run (excluded), then
five timed runs. The per-expert resident count is the planner's count; for the per-tensor placement it is the experts of
the layers whose three tensors are all resident.

Run 3 (final), medians with min and max over five runs:

| configuration | resident experts (of 6144) | resident stored MiB | prompt ms/token median (min, max) | decode ms/token median (min, max) | hit rate % (every run) | in-test peak |
|---|---|---|---|---|---|---|
| (1) per-tensor, no profile | 2560 (20 layers) | 7083 | 11.7 (11.4, 11.8) | 51.9 (51.6, 52.1) | 41.7 | 9.02 GB |
| (2) per-expert, layer-major ranking | 2626 | 7167 | 11.6 (11.4, 12.0) | 51.7 (51.5, 52.8) | 43.0 | 9.11 GB |
| (3) per-expert, learned profile | 2626 | 7165 | 8.9 (8.8, 9.1) | 48.6 (48.4, **72.0**) | 54.7 | 9.24 GB |

The 72.0 ms decode in (3) is one outlier among five runs. The other four are 48.4 to 48.9 ms. The run was at a higher
baseline, so I did not separate its cause.

Reproduction (medians, ms/token): (1) prompt 11.0, 11.4, 11.7 and decode 51.2, 51.9, 51.9; (2) prompt 11.4, 11.5, 11.6
and decode 51.8, 51.8, 51.7; (3) prompt 8.6, 8.9, 8.9 and decode 48.3, 48.4, 48.6, for runs 1, 2 and 3. The medians moved by
at most 0.7 ms, and the hit rates were identical in all three runs.

- Hit and miss counts per timed run (identical in all five runs of each configuration, since the routing is
  deterministic): (1) 10240 hits, 14336 misses; (2) 10565 and 14011; (3) 13433 and 11143. Each run has 24576 routed uses
  (64 rows x 8 used x 48 layers), so the counters add up.
- The hit rate of (1) is the placement-derived counter (`ExpertCount`, the per-tensor path, no per-expert counts). The
  hit rates of (2) and (3) come from the device route counts times the placement (D9).
- Free-running logits: the 17 rows of (2) and (3) are **bit-equal** to (1), as D8 predicts. The teacher-forced logits are
  bit-equal across the three placements too. Each configuration's five timed runs reproduced its first run's logits.
- The "no profile" per-expert mode (2) is a `Profile` built in the test that ranks every (layer, expert) in layer order.
  That is the planner's default ranking (Q2); there is no separate no-profile per-expert switch.
- Load times, not a measurement target: run 1 had a 37.3 s learning load and 2.1 s, 15.5 s, 3.2 s for (1), (2), (3);
  run 3 had 2.5 s-class loads (the page cache was warm). The spread is not explained.

**CPU comparison: the free-running greedy tokens diverge, and the divergence is a near tie.**

Free-running, the three HIP placements produce the same 16 greedy tokens, and they differ from the CPU engine's:
- HIP (all three): 5426 572 2238 2480 315 1251 323 2238 17361 13 2932 1030 264 10723 3143 279
- CPU engine:      5426 572 2238 17361 323 279 10723 2238 2588 13 2932 1030 902 4522 1128 279

The first divergence is at generated token 3, with both prefixes equal up to it. The top-2 logits of that row:
- CPU: 17361 (21.8743) then 2480 (21.8464). Margin 0.0279, which is 1.28e-3 of the row's largest logit magnitude.
- HIP: 2480 (21.9529) then 17361 (21.9440). Margin 0.0089, which is 4.0e-4 of the row's largest magnitude.

Both margins are far smaller than the row's worst relative logit difference (3.5e-2), so this is a near tie.

Teacher-forced comparison (the neighbour's method, `qwen3moe_real_hip`): the CPU engine's greedy tokens are fed to each
placement, and every step is compared with the CPU's rows. The relative diff is the worst absolute logit difference
divided by the CPU row's largest magnitude, against the file's float-order floor **8.309e-2** (S17b, cited as
`qwen3moe_real_hip` does; not re-measured here). Identical for all three placements:
- Top-1 agreement: **14 of 16**. The two disagreements are at step 3 (CPU 17361, HIP 2480; CPU margin 1.28e-3 of max
  |logit|) and step 6 (CPU 10723, HIP 16312; CPU margin 7.9e-3 of max |logit|). Both are near ties, inside the floor.
- Worst relative logit diff: **5.11e-2** (step 6), which is **0.62x** the floor. The other 15 steps range from 2.5e-2 to
  4.1e-2.
- So teacher-forced top-1 agreement is **not** exact on this prompt: it is 14 of 16, and the two flips are at logit
  margins of 1e-3 to 8e-3 of the row's magnitude. The neighbour test asserts 0 flips on 5 tokens. This one has 2 flips
  on 16, and the test does not assert 0.

**What the test asserts (run 3 passed, exit 0).** (a) The placements agree bit for bit with each other, free-running and
teacher-forced. (b) For each placement, every top-1 flip is a near tie (the CPU margin is below the floor, relative to the
row's largest magnitude), and the worst teacher-forced relative diff is below the floor. Criterion (b) was added after
seeing run 2's data: the step-3 flip was already known, and the step-6 flip's margin was printed only in run 3. The
neighbour's zero-flip assertion is not met on this prompt, and the test does not claim it.

**Commands.**

```text
STRATA_REAL_QWEN3MOE=/var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf STRATA_REAL_EXPERT_MIB=7168 \
    cargo test --release -p strata-hip --test expert_place_real -- --ignored --nocapture --test-threads=1
```

The sampler ran beside it: `while true; do echo "$(date +%s.%N) $(rocm-smi --showmeminfo vram | awk -F': ' '/VRAM Total Used/{print $NF}')"; sleep 1; done`.
The learned profile is at `target/tmp/expert_place_real.strp` in the worktree (gitignored; `STRATA_REAL_PROFILE` moves it).
Run 3's test took 69 s.

**Caveats.**
- One held-out prompt, a fiction passage. The learning prompts were science, Python, chat and JSON, so the profile is
  not tuned to this prompt's genre. The hit-rate gain of (3) may partly reflect the learning-to-held-out match, and a
  second held-out text would tell.
- One learned profile, one budget, one file, one machine. The order of the configurations was fixed (1, 2, 3) in one
  process; no order randomisation, no ABBA.
- The teacher-forced check runs one direction only (the CPU tokens fed to HIP) on one prompt. The float-order floor is
  the cited number, not measured by this test.
- The memory baseline rose from 1.84 GB to 2.90 GB between runs, and the run 3 peak margin was 0.19 GB. A higher
  baseline on a shared card would break the 12 GB cap at this budget; I did not test a smaller budget.
- Timing spread: the (3) decode median is 48.6 with one 72.0 ms outlier. The (1) and (2) decode ranges overlap, and (3)'s
  range does not overlap (1)'s except through that outlier. Five runs each, no more.
- The per-tensor hit rate is derived from the placement, not counted per expert.
- Not measured: the 512 MiB segment size's effect (estimated, not measured: about 340 MiB of experts per layer, so one
  segment per layer), the resize, the swap, and any other model.

## Stage 3 built (synthetic evidence only)

What is in the tree (commits `2649228` the planner, `59732c6` the pass, `be7c3bb` its tests):
- `strata_engine::expert_plan::plan_swaps(counts, resident, n_expert, max_swaps) -> Vec<(layer, hot, cold)>` (D6, pure,
  layer-major slices, the tie-break above). Panics on a length mismatch: the HIP side checks the counts first and returns
  a typed error.
- `expert_place::swap_pass` (one shared function, D6/D7) and `expert_swap_pass(counts, max_swaps) -> SwapReport` on
  `HipQwen3Moe`, `HipMoe` (qwen2moe and mixtral), `HipQwen35` and `HipQwen4`. Each model's method only collects its
  layers' `[gate, up, down]` and calls the shared function, so the logic is not repeated per architecture.
- Per swap, for each of the layer's three matrices: a host-to-device copy of the hot expert's `per_expert` home bytes
  into the cold expert's slot (`Mat::swap_into_slot`), and the host map updated in order (hot to the slot, cold to its
  home). After all swaps: one table upload per touched matrix (`Mat::upload_table`, in place into the existing device
  buffer), one stream sync, then the `Account` residency, the report and the offloaded bytes are updated.
- D9: `Account::settle` banks the counts made so far under the old residency before the mask changes, so `take_stats`
  classifies each request under its own placement. Without this, the first request's counts would be read as hits and
  misses of the new placement.
- A pass while a request is open is refused with `HipError::RequestOpen` (new variant). `Hip::begin_request` returns an
  owned `RequestScope` (it borrows nothing, so the model stays usable). The engine has no request notion of its own, so
  the guard only means something once the server holds one around a generation (stage 4). Nothing holds one in
  production yet.
- Hidden test helpers: `Hip::read_address` and `Hip::write_address` (device or pinned host memory), and
  `MatPlacement::table_dev`, the address of the device table, so the tests can read the table the kernels read back.
  No new FFI: the stub build is unchanged.

Deviations from the plan, decided while building:
- **The pass takes the counts from its caller.** It does not choose them. Stage 4 chooses (the cumulative counts, or
  the counts since the last pass).
- **The bucket gate and `offloaded` cannot change under a pass.** A one-for-one swap within a layer keeps the layer's
  count of non-resident experts, and every expert of a layer has the same stored bytes. The value is recomputed from the
  residency and asserted equal in the tests, but no test claims that the gate changes. The gate changes only under a
  resize (stage 5), where the resident count changes.
- **The poison test poisons only the slots the pass overwrites.** Poisoning a whole segment would corrupt the residents
  that stay, and nothing would restore them. Stage 3 frees no segment, so the ADR's wording "a segment freed after the
  pass" belongs to stage 5, where a shrink frees one.
- **Refusal semantics.** The refusal is enforced by the guard, not by the model's own calls: Rust's `&mut self` already
  stops a pass from running inside a model call.
- **No `ResidencyMap` on HIP.** The stage 3 text says "updates the host map/ResidencyMap". The HIP path keeps the residency
  in `Account`'s mask and in each matrix's host map. `ResidencyMap` is `strata_engine::expert_plan`'s table, which the HIP
  path does not use.
- **A failed copy mid-pass is not recovered.** After the first copy the slots and the tables can disagree, and the
  model must then be reloaded. Stage 3 does not handle this.

Verified (synthetic fixtures, RX 9070 XT; each binary run once with `--test-threads=1`; all passing):
- `strata-engine` `expert_plan` (7 pass, 5 new): the hand-worked case with literal swaps (`plan_swaps_worked_example`);
  flat counts and a hot expert tied with the cold one never swap; the per-layer bound; none or all resident; and seeded
  properties over 400 cases (the resident mass never falls and rises with each swap; no expert enters or leaves twice in
  one call; each swap is hot over cold; the bound holds; deterministic; an unbounded pass's result is a fixed point). The
  full `strata-engine` library suite passes (30).
- `crates/strata-hip/tests/expert_swap_hip.rs` (new, 9 pass). Each test runs the five architectures, the Plain or the
  Q4_K fixture as stated:
  - `one_pass_matches_a_fresh_load_{plain,mixed}`: the pass makes exactly the planned swaps. The swapped experts are routed
    by the second request, which the test asserts from that request's own route counts. Afterwards the placement is a
    fresh load's: the same residency, the same host/device split of every entry, every entry's bytes read back equal the
    file's, the device table equal to the host map, and every home entry at `home + e * per_expert`. The logits are
    bit-equal to the run with no pass and to a fresh load of the post-swap residency. The route counts and the offloaded
    bytes do not change.
  - `a_poisoned_slot_is_restored_by_the_copy_{plain,mixed}`: the cold slots are poisoned and read back first; the copy
    restores them, and the logits are unchanged.
  - `a_pass_inside_a_request_is_refused_and_changes_nothing`: `RequestOpen`, the report unchanged; the next pass works.
  - `a_pass_is_refused_without_a_placement_and_on_wrong_counts` (qwen3moe): no placement, and a counts vector one short,
    are `Invalid`; a zero bound makes no swap.
  - `the_stats_after_a_pass_use_the_placement_of_each_request` (all five): the total equals the first request counted under
    the old residency plus the second under the new one. The alternative (both under the new) is asserted to differ.
  - `flat_counts_make_no_swap_and_leave_the_table_alone`: flat counts, `max` 4, make no swap; the tables are intact.
  - `a_sequence_of_passes_ends_at_the_expected_resident_set`: three passes with seeded counts, bound 2, and requests in
    between. Every pass's swaps equal the pure rule iterated on the test's own residency; the final placement is a fresh
    load's and the logits equal a run with no pass.
- Regressions, serially: `expert_place_hip` (12 pass, 1 hand-run ignored), `expert_table_hip` (6 pass, 1 timing test
  ignored), `strata-hip` library (13 pass). `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D
  warnings` and the same with `--features gpu,strata-server/hip,strata-cli/hip`, the stub build
  (`ROCM_PATH=/nonexistent cargo check --workspace --all-targets --features gpu,strata-server/hip,strata-cli/hip`), and
  `strata-server`'s `no_eprintln` test: all clean or passing.

Mutation checks (each applied once, its tests run, the file restored from git; the tree was clean after each):

| Mutant | Caught by |
|---|---|
| M1 the host-to-device copy skipped (`Mat::swap_into_slot`) | `one_pass_matches_a_fresh_load_plain` at the swapped-slot readback (`swap_bytes_ok`), which runs first. With that one check disabled, the logits catch it: Qwen3 Plain, step 4, 96 logits differ. |
| M2 the table upload skipped (`swap_pass`) | The logits, on all five architectures, at step 4 (Plain): Qwen3, Qwen2, Mixtral, Qwen35 and Qwen4 each have 96 logits that differ. The sequence test also catches the device table not being the host map. Qwen4exp is caught on logits too. By elimination, the difference comes from a device-table read in its prefill, since its decode reads the host map (inferred, not traced). |
| M3 the strict rule dropped (`<=` becomes `<`, so ties swap) | Engine: `plan_swaps_never_swaps_on_a_tie`, `plan_swaps_worked_example`, `plan_swaps_properties_hold_over_seeded_cases`. HIP: `flat_counts_make_no_swap_and_leave_the_table_alone` (Qwen3: "a tie makes no swap, but the pass made …"). The churn, on the balanced start with flat counts and a bound of 4, is eight swaps in two layers: `(0,4,0), (0,0,1), (0,1,0), (0,0,1)` and the same in layer 1. Experts 0 and 1 trade places back and forth within one call. |
| M4 D9 settle skipped | `the_stats_after_a_pass_use_the_placement_of_each_request` (Qwen3: 57 hits against the expected 60). |
| M5 the request guard disabled | `a_pass_inside_a_request_is_refused_and_changes_nothing` (the refused call returned `Ok`). |

Not done, and what is uncertain:
- **No real-file run.** The pass cost (ms and bytes per pass) is unmeasured; the bus rate and the copy sizes are estimates
  (the Cost section). The effect of swaps on the real file's hit rate is unmeasured too.
- **Stage 4 (server).** Nothing chooses the counts, holds the request scope, or runs the pass at a request start.
- **Stage 5 (resize).** The poisoned-segment-freed test and the shrink's zero-allocation count belong there.
- **wgpu is not migrated** to `plan_swaps` (Q5 says later).
- **Counters-off branch of D9** is still unreachable and untested (carried over from stage 2).
- **The bucketed prefill is not shown to read a swapped entry.** The Q4_K (Mixed) qwen3moe fixture is eligible for the
  bucketed path, but no test asserts that the bucketed prefill ran after a pass. Under M2 the Mixed run failed at step 10
  and the Plain run at step 4; which path read the stale entry was not traced.
- **The `<4 GB` test limit is not measured.** The fixtures are KiB-sized, so the limit holds by construction, but no VRAM
  reading was taken for these tests.
- **A host-map-only mutant is untested.** qwen4exp's decode reads routed experts through the host map (`Mat::matvec`),
  and the mutants above break the device side (M2) or the copy (M1). A pass that updates the device table but leaves a
  host entry wrong is not a mutant I ran.

## Stage 4 built (synthetic evidence only)

What is in the tree (commits `5b845ea` the request probe and the swap-copy fault switch, `bf16063` the server wiring,
`3e9036d` the tests, then the docs commit):
- **Keys.** `device.expert_adapt_every` and `device.expert_adapt_max_swaps` are taken on `--device hip`; the refusal in
  `device.rs` is gone. The adaptive pass needs `device.expert_cache_mib`, refused by name in
  `device.rs` and again in `HipEngine::open_tiered`. `device.expert_adapt_max_swaps` without `device.expert_adapt_every`
  is ignored, as the wgpu path ignores it. `device.expert_segment_mib` is accepted with `device.expert_adapt_every` too,
  since the adaptive pass also runs the per-expert placement.
- **Counting (D6).** `HipTier::counts()` is true when a save path or `adapt_every` is set, so route counting is on at load
  with or without `device.expert_profile_save`. The counts are the engine's `RouteTotals`: cumulative since the engine
  opened, carried across unloads, reloads and resizes, folded at each request end. The wgpu pass uses the same cumulative
  counts (its `expert_counts()` includes the carried ones), so the rule is the same on both engines.
- **Cold start.** *(Changed, see "Stage 4 real-file run": the ranking is now expert by expert, not layer by layer.)* With `device.expert_adapt_every` and no `device.expert_profile`, `open_tiered` builds a layer-major
  profile (every (layer, expert) ranked, layer by layer) from `<general.architecture>.block_count` and `.expert_count`.
  The loader checks its dimensions against the model as for a file, so a disagreeing key is a load refusal. No planner
  default existed, so this stage added it. The profile is kept in `HipTier`: a reload or `POST /v1/vram` replans from it.
  The learned counts carry across the reload, the placement does not, and the next pass moves it back toward the counts.
- **Cadence.** `device.expert_adapt_every` counts **device tokens** (prompt tokens fed and tokens stepped, rejected drafts
  included), not requests. That is the key's documented meaning (S08-R013, `device.rs`) and the wgpu counter's
  (`adapt_tokens`). The task wording said "requests"; this stage keeps the documented unit, so the two engines agree. The
  counter is `Seq::adapt_tokens`. A due point resets it whatever the outcome, so a broken pass is not retried per token.
- **Boundary and guard (D7).** The pass runs at the start of `generate`, before the request's `load` and before the request
  holds the handle. The request then holds `let _scope = seq.model.hip().begin_request()` until it returns, so the stage 3
  guard is in force for every request. A token callback reads the guard lock-free through `Hip::request_probe()`
  (`RequestProbe::is_open`) and `HipEngine::requests_open()`. The pass calls `hip.sync()` first.
- **Failure.** Any error from the pass, not only the partial copy, is logged at error level (tracing, no `eprintln!`), sets
  `adapt_disabled` for the life of the process, and unloads the model. The unload folds the counts and saves the profile
  when a save path is set. The same request then calls `load()`, which replans from the initial ranking, and serves. The
  unload is needed: a mutant that keeps the half-changed model serves different text (measured below). The variant of the
  error does not tell a partial pass from a refused one (`swap_into_slot` returns `Invalid` mid-pass, "not resident"), so
  no class of error is exempted. **Deviation from wgpu:** the wgpu pass logs and continues. Its swap rebuilds the staged device and
  replays the sequence (ADR 0018), a different failure path that I did not analyse here; the HIP pass edits slots and
  tables in place, so a failure part way is possible, and the HIP path unloads instead of continuing.
- **Metrics (D9).** A profile or the adaptive pass makes the placement per-expert, so `expert_counts_derived` is false and
  the hits and misses are measured, as stage 2 built. `HipEngine::expert_swaps_total()` and `expert_routes_total()`
  mirror the wgpu engine's accessors of the same names. Neither engine publishes a swap count on `/metrics` or `/v1/status`
  (checked: the names are not in `metrics.rs`), so none was added.
- **Tests.** `crates/strata-server/tests/hip_expert_tier.rs` (synthetic qwen3moe, 14 pass, one timing test ignored), with
  `device_select.rs` (the refusal by name, the accepted keys) and `gpu_expert_tier.rs` unchanged in result:
  - `the_pass_waits_for_the_next_request_and_swaps_toward_the_counts_without_a_profile`: no pass inside the request that
    crosses the interval (swap count read in every token callback); the pass before request 2's first token makes exactly
    the pure rule's swaps on the cumulative counts (premise: at least one); the placement equals `after(start, expected)`;
    layer 0 keeps its two hottest experts; the texts equal the resident engine's; the metrics are measured; the cumulative
    counts equal the uses.
  - `the_pass_makes_at_most_max_swaps_per_layer`: bound 1, premise: the unbounded rule makes two swaps in layer 0; one
    swap in layer 0 only, the placement the bounded rule's.
  - `the_request_holds_the_handle_for_its_whole_run`: open in every token callback, closed after the return.
  - `the_profile_is_saved_with_the_adaptive_tier_on`: nothing written during a request; the unload writes the counts' ranking.
  - `a_failed_pass_reloads_the_model_and_no_later_pass_runs`: the second copy of the first swap fails (one matrix copied);
    the request's text equals the resident engine's; no swap counted; the placement is the cold start's; a later due point
    runs no pass.
  - `the_adaptive_keys_refusals_and_the_ignored_bound`: no budget refused by name; a bound alone counts nothing and swaps
    nothing; a segment size with the pass opens.
  - `device_select.rs`: `the_hip_engine_refuses_the_adaptive_pass_without_a_budget_and_a_profile_without_a_budget_by_name`.
- **Mutation checks** (each applied once, its tests run, the file restored from git; the tree was clean after each):

| Mutant | Caught by |
|---|---|
| M1 the pass never runs (`adapt_expert_tier_if_due` returns first) | `the_pass_waits…`, `the_pass_makes_at_most…`, `the_profile_is_saved_with…`. `a_failed_pass…` passes vacuously: with no pass, nothing fails. |
| M2 the pass runs inside the held request (the start call removed; `expert_swap_pass` called after `begin_request`, its error ignored) | `the_pass_waits…` and `the_pass_makes_at_most…` (the in-request call is refused by the guard, so no swap). |
| M3 counting off without a save path (`HipTier::counts` ignores `adapt_every`) | `the_pass_waits…` (no counts, no swap) and `the_pass_makes_at_most…`. |
| M4 the bound ignored (usize::MAX per layer) | `the_pass_makes_at_most_max_swaps_per_layer`. |
| M5 the scope dropped at once (`let _ = begin_request()`) | `the_request_holds_the_handle_for_its_whole_run`, and `the_pass_waits…` (the guard reads closed inside the request). |
| M6 a failed pass does not disable later passes | `a_failed_pass_reloads_the_model_and_no_later_pass_runs` (a second swap, `left: 2`). |
| M7 a failed pass does not unload (an extra mutant, not in the list the task named) | `a_failed_pass_reloads_the_model_and_no_later_pass_runs`: the text differs from the resident engine's. |

- **Gates.** `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; the same with
  `--features gpu,strata-server/hip,strata-cli/hip`; `cargo clippy -p strata-server --features hip --all-targets` (without
  `gpu`); the stub build `ROCM_PATH=/nonexistent cargo check --workspace --all-targets --features gpu,strata-server/hip,strata-cli/hip`
  (its own target directory). Serially: `expert_table_hip` (6 pass, 1 ignored), `expert_place_hip` (12 pass, 1 ignored),
  `expert_swap_hip` (9 pass), `hip_expert_tier` (14 pass, 1 ignored), `device_select` (19 pass), `gpu_expert_tier`
  (9 pass), and the policy tests `unsafe_policy` (strata-engine, 2 pass) and `no_eprintln` (strata-server, 2 pass).
  `scripts/ci.sh` was not run.

Not done, and what is uncertain:
- **No real-file run.** The pass cost (ms and bytes per pass), the swap count a real workload makes, the effect on the
  hit rate, and the default of 8 swaps per layer are unmeasured.
- **One family through the server.** The server tests run the synthetic qwen3moe file. The engine's pass is tested on
  the five architectures (stage 3). The cold-start dimensions of qwen2moe, mixtral, qwen35moe and qwen4exp are read from
  their `<architecture>.block_count` and `.expert_count` keys (checked by grep of their loaders), but not run through
  the server.
- **One failure shape.** The injected failure is the second expert copy of the first swap. The failure paths of the
  sync, the table upload and the segment allocation are not injected.
- **`adapt_disabled` is permanent for the process**, across reloads, until the server restarts. That is the conservative
  choice; a re-enable after a successful reload is not built.
- **A reload replans from the initial ranking.** The learned placement is not restored on a reload or a resize; the
  counts are. The next pass moves the placement back, after `device.expert_adapt_every` device tokens.
  **Superseded:** a load now places by the learned never-decayed route totals blended over the initial ranking
  (`Profile::blend`, weight 0.5, `placement_profile` in `strata-server/src/hip.rs`), and `device.expert_profile_save`
  also writes the counts (`<path>.counts`, `STRC` v1) that the next start seeds from (upstream's `--expert-profile-save`).
  Evidence: an offline replay of four days of real routing (`research/upstream-speed-gap.md`); the test
  `a_failed_pass_reloads_the_model_and_no_later_pass_runs` now checks that a restart on the saved counts places as the
  reload did.
- **Stage 5 (in-place resize)** was not started at this point; it is built, see "Stage 5 built".

## Stage 4 real-file run (cold start, 12 GB cap)

`crates/strata-server/tests/hip_adaptive_real.rs` (ignored, hand-run). It opens the shipped `HipEngine` the way `strata serve`
does with `device.expert_adapt_every` and no profile, at the stage 2 budget (7168 MiB of experts, Qwen3-30B-A3B Q4_K_M), feeds the
four learning prompts of the stage 2 run as separate requests three times round (12 requests, 48 generated tokens each, a pass
every 128 device tokens), and times the held-out prompt (never a learning prompt; a warm-up and five runs of a 48-token prompt
and 16 greedy tokens). A per-tensor engine at the same budget is measured first, in the same process. Command:
`STRATA_REAL_QWEN3MOE=... STRATA_REAL_EXPERT_MIB=7168 STRATA_REAL_ADAPT_EVERY=128 STRATA_REAL_MAX_SWAPS=8 cargo test --release
-p strata-server --features hip --test hip_adaptive_real -- --ignored --nocapture`.

**Finding 1: the layer-major cold start could not adapt.** A swap reuses a slot of its own layer (D6), and the layer-major ranking
fills whole layers first, so every layer was either fully resident or had no slot. Only the layer at the boundary could swap:
39 swaps in twelve requests, held-out hit rate 42.5% and 51.2 ms/token, against 41.7% and 51.8 for the per-tensor placement
(run 1). The adaptive tier did nothing useful from a cold start.

**Fix:** the cold-start profile ranks expert by expert (expert 0 of every layer, then expert 1, ...), so every layer starts with
the same number of slots (`cold_start_profile`, `hip.rs`). The explicit no-profile per-expert ranking of stage 2 (Q2,
layer-major) is unchanged; only the adaptive cold start changed. `hip_expert_tier.rs`: the two tests that assumed layer 0 holds the
slots now use a budget of four slots (two per layer); 14 pass.

**Result with the fix** (run 2: 8 swaps per layer and pass; run 3: 32), same budget, held-out prompt, medians of five:

| configuration | decode ms/token | hit rate | swaps |
| --- | --- | --- | --- |
| per-tensor (this process) | 51.0 / 51.7 | 41.7% | 0 |
| adaptive, cold start, 8 swaps, after 12 requests | 48.1 (47.7..48.5) | 50.6% | 1811 in total |
| adaptive, cold start, 32 swaps, after 12 requests | 46.8 | 50.6% | 2950 in total |
| learned profile, stage 2 (4 prompts, offline) | 48.3 | 54.7% | n/a |

In-sample (the learning prompts themselves) the hit rate went from 42.9% before the first pass to 79% for prompt 0 in round 1 and
stayed between 65% and 79% (in-sample, so inflated by repeating the same four prompts); decode 37.5 to 43 ms/token there. The
held-out text of the adaptive engine equals the per-tensor engine's (asserted; swaps do not change a token). Pass cost: the swaps
at a request start are copies from pinned homes; the first request after a pass showed no visible start delay at the
test's resolution (`first token` 0.05 s everywhere, prefix-cache hits included), but the pass duration itself is **not timed**.
Peak card-wide use (100 ms sampling, plus rocm-smi once a second): 11.51 GB (8 swaps) and 11.61 GB (32 swaps), under the 12.3 GB
limit; the baseline was 2.1 to 2.2 GB (`strata.service` idle, `loaded: false` before and after).

**What the numbers do and do not say.** From a cold start the tier reaches the learned profile's speed on a held-out prompt after
about 1400 tokens of traffic, with a lower hit rate (50.6% against 54.7%: a per-layer slot count that stays at the cold start's
uniform share, where the learned profile can give a busy layer more). The 46.8 against 48.3 ms/token is within the run-to-run
spread of the harness (about 1 ms between repeats) and across the three runs' per-tensor baselines (51.0 to 51.8), so it is
not a claim that 32 swaps beat the learned profile. One model, one prompt set, one held-out prompt; a pass's duration and the
quality after a topic change are not measured. Slots cannot move between layers: a cross-layer rebalance needs segments to
move (stage 5's segment machinery could provide it; not designed).

## Stage 5 built (synthetic tests and one real-file run)

`POST /v1/vram` on a model placed per expert (`device.expert_adapt_every` or `device.expert_profile`) now resizes in place: no unload,
no reload. The sequence, the prefix cache, the saved sessions, the learned counts and the current placement survive. A model
that is not placed per expert still unloads and reloads, as before.

**Engine** (`strata-hip`). `expert_place::shrink_pass` and `grow_pass`, with `expert_shrink_pass` / `expert_grow_pass` on the four
model types. The pure rules are `plan_shrink` (the coldest segment first: lowest route count per resident expert, an empty segment
first, ties to the later layer and segment; whole segments until at least the asked bytes are freed) and `plan_grow` (the layer
whose hottest non-resident experts have the highest total count offers up to one segment, within the bytes allowed; no counts
means the lowest ids). A placed matrix now records its device segments (`ExpertTable.segs`).
- *Shrink (D10):* settle the counters (D9), point every expert of the victim segments at its pinned home (host map), upload the tables,
  synchronise the stream, and only then free the segments. Nothing is allocated. If the table upload or the sync fails after the
  first detach, the detached segments are leaked on purpose (a device table may still point into them) and the model must be
  reloaded; the server unloads it.
- *Grow (D10):* one segment at a time: allocate the three matrices' segments, fill them from the homes, publish the table entries,
  upload and synchronise. The first segment failing to allocate or copy is an error with the placement untouched (S08-R015); a
  later failure stops the grow and is returned in `ResizeReport::stopped` with the segments already added kept.
- Both refuse while a request is open (`HipError::RequestOpen`) and on a model not placed per expert (`HipError::Invalid`).

**Server** (`HipEngine::resize_in_place`). The reserve is the free memory the caller wants left: a card with less free than the
reserve shrinks by the difference (a shrink needs no new video memory), a card with more free grows by up to the difference. The
decisions the plan left open: a resize *waits* for a running request (it takes the sequence lock the request holds) and runs
before the next, like the adaptive pass, instead of refusing; the placement after a resize is not re-planned (it is the old set
minus the victims, or plus the new segments; later adaptive passes move it toward the counts); the engine's expert budget is set
to the device bytes the experts hold afterwards, so a later reload keeps the size (it re-places from the initial ranking, as
every reload does); a failed shrink or a failed later step unloads the model, a grow whose first segment does not allocate
leaves it loaded and unchanged. The answer carries `in_place`, `freed_mib`, `added_mib`, `segments_freed`, `segments_added`,
`stopped` and `vram_free_mib`. After a shrink the call waits (at most 6 s) until the card shows 90% of the freed bytes, because the
driver returns video memory lazily (below).

**Finding: `hipMemGetInfo` does not see other programs' video memory.** On this card it reported 17.0 of 17.1 GB free while the
driver's own counter (`mem_info_vram_used`, what `rocm-smi` shows) said 2.7 GB were in use by other processes. The first real run
therefore *grew* when asked to leave 2 GiB more free: the engine believed it had slack. `strata_hip::Hip` now takes the smaller of
`hipMemGetInfo` and the total minus `mem_info_vram_used` of the DRM device with the same total size (`card_free`; the first match
when two identical cards are present; `hipMemGetInfo` alone without amdgpu sysfs). Every size decision uses it: the layer split's
free memory at load, the reload route of `/v1/vram` and the in-place route. This is also the likely cause of the unexplained gap
between the stage 2 in-test readings and `rocm-smi` (9.2 against 12.1 GB). The reload route's behaviour changes with it
(it now leaves other programs the reserve it was asked to), which is a fix, not measured separately.

**Tests.** `crates/strata-hip/tests/expert_resize_hip.rs` (7 tests, written by a Haiku agent and checked here: all five
architectures on plain and K-quant fixtures, two-slot segments): a shrink frees exactly the segment `plan_shrink` picks for the
request's own counts (`segments_freed`, `freed_bytes`, `demoted`, residents minus the demoted, every table read back from the
device equals the host map and every entry's bytes equal the file's, `live_device_buffers` drops by three and never rises, the next
request's logits are bit-equal to a run without the resize); a grow adds the segments `plan_grow` simulates (buffers rise by
three per segment, the promoted experts' bytes equal the file's, logits bit-equal); shrink then grow; a resize with a request open
is refused and changes nothing; a grow whose first segment fails (`fail_segment_alloc_after`) changes nothing; a model not placed per
expert refuses; a shrink of `u64::MAX` demotes everything and the model still runs. `expert_place.rs` unit tests (7) for the two
rules. `hip_expert_tier.rs::a_placed_model_is_resized_in_place_and_keeps_its_prefix_cache`: through `resize_expert_cache`, a
shrink and a grow keep the text and the prefix cache (`cached_tokens > 0`, which an unload would drop).
**Mutants** (applied, caught, restored with `cmp`): the grow copying nothing (2 device tests fail); the detach not pointing the
experts at their homes (3 fail); the shrink choosing the hottest segment first (the 3 shrink unit tests fail; the device tests do
not, because they take their expectation from `plan_shrink` itself). *Added:* the shrink test also asserts the gross count of buffers made (`strata_hip::device_buffers_made`, a new thread-local
counter next to `live_device_buffers`) does not move, and the "shrink as rebuild" mutant (a segment allocated and freed inside the
shrink) is caught by it; the net count alone could not see it. *Then the order too:* `record_device_events` / `take_device_events` (a thread-local log of `upload`, `sync`
and `free` events in `strata-hip`, test support) let the shrink test assert that the last table upload comes before a stream sync, which
comes before the first free, and that there are three frees per freed segment. Two mutants are caught: freeing before the upload and
freeing after the upload but before the sync. Not done: a poisoned-segment test (reading a freed segment is not possible).

**Real file** (`hip_adaptive_real.rs::an_in_place_resize_on_the_real_qwen3_file`, Qwen3-30B-A3B Q4_K_M, 7168 MiB of experts,
placement warmed by the learning prompts, peak card use 11.73 GB under the cap, `strata.service` unloaded):

| step | time | card-wide memory | what moved | next request |
| --- | --- | --- | --- | --- |
| before | | 11.722 GB | | 44.3 ms/token, hit 55.1% |
| shrink: leave 2 GiB more free (reserve 7172 MiB) | 0.107 s (3.5 ms of it the shrink, the rest the wait for the driver) | 9.492 GB (-2127 MiB), free 7251 MiB | 14 segments, 2097 MiB, expert cache 7196 -> 5069 MiB | 49.7 ms/token, hit 38.0%, tokens equal, prefix cache served 47 tokens |
| grow back (reserve 5124 MiB) | 0.092 s | 11.728 GB (+5 MiB against before) | 6 segments, 2126 MiB | 45.0 ms/token, hit 50.5%, tokens equal, cache served 47 tokens |

For scale, a fresh load of the same file takes 2.1 s (the reload route pays that and drops the sequence and the prefix cache).
Before the `card_free` fix the same run grew instead of shrinking (card 11.72 -> 12.09 GB) and its grow overshot the cap (14.2 GB):
the fix is what made the resize honour the reserve. Right after the shrink the driver showed only 559 of the 2097 MiB as free; 3 s later all
of it (hence the wait). One model, one prompt, one run: the ms/token figures are single runs (the held-out run varies by about 1 ms).
The grow brought back fewer hits than before (50.5% against 55.1%) because the new segments hold the hottest *non-resident*
experts by the cumulative counts, not the same experts that were freed; the placement is not restored, as decided above.

**Verification after the first write-up.**
- *Over real HTTP* (`strata serve --device hip --set device.expert_cache_mib=7168 --set device.expert_adapt_every=128`, Qwen3-30B Q4_K_M,
  context 1024, port 8099, `curl`; the chat model thinks, so the text compared is `reasoning_content` of a 24-token greedy request): a shrink
  asking for 2048 MiB more free freed 2092 MiB in 0.11 s (card free 4764 -> 6892 MiB against a request of 6812); the same request
  returned the same text with `cached_tokens` 15 (the prefix cache survived); a grow back took 0.10 s (free 4758 against a request of 4764),
  same text; a shrink sent while a 200-token request was running waited 8.1 s for it (it finished after 9.5 s) and then took 0.10 s; a
  request afterwards was normal, the status said `loaded: true`, the server log held no error. (An earlier script run compared two empty
  `content` fields because of the thinking output; the numbers above are from the corrected run.)
- *Other real files* (the same hand-run test with `STRATA_REAL_RESIZE_FILE`, warmed by the learning prompts, shrink to leave 2 GiB more free
  then grow back, one run each, tokens equal and the prefix cache serving the prompt in every step):

| file (architecture) | expert budget | shrink | grow back | card at start / peak | for scale, a fresh load |
| --- | --- | --- | --- | --- | --- |
| Qwen1.5-MoE-A2.7B Q2_K (`qwen2moe`) | 2048 MiB | 24 segments, 2047 MiB, 0.108 s | 11 segments, 2104 MiB, 0.093 s | 7.08 / 7.14 GB | 0.7 s |
| Qwen3.6-35B-A3B IQ2_M (`qwen35moe`) | 5120 MiB | 17 segments, 2153 MiB, 0.111 s | 10 segments, 2180 MiB, 0.130 s | 11.28 / 11.29 GB | 1.7 s |
| Mixtral-8x7B Q2_K (`mixtral`) | 4608 MiB | 15 segments, 2128 MiB, 0.107 s | 5 segments, 2128 MiB, 0.079 s | 10.05 / 10.14 GB | 3.6 s |
| Qwen3-30B-A3B Q4_K_M (`qwen3moe`, above) | 7168 MiB | 14 segments, 2097 MiB, 0.107 s | 6 segments, 2126 MiB, 0.092 s | 11.72 / 11.73 GB | 2.1 s |

  `qwen4exp` (Swift) was not run: its pinned homes (68 GB) do not fit in host memory, so the placement is refused at load. A shrink
  leaves fewer hits (Mixtral 31% -> 14%, Qwen3.6 62% -> 35%) and decode slows with it, as expected; the grow restores most of it
  (Mixtral 28% against 31%; Qwen3.6 59% against 62%).
- **A mistake on the way, for the record:** the first Mixtral run used a 7168 MiB expert budget and the card was at 12.62 GB before the first
  resize, over the 12 GB test cap (Mixtral's non-expert weights and KV are larger than Qwen3's). The test only checked the cap after each resize,
  so the overshoot was noticed after the fact. The test now asserts the cap right after the model loads and the run was repeated at 4608 MiB.

## Stage 4: the cost of a pass and a topic change (real file)

`hip_adaptive_real.rs::the_adaptive_tier_after_a_topic_change_and_the_cost_of_a_pass` (ignored, hand-run) and a new counter,
`HipEngine::expert_pass_seconds_total` (the time of each adaptive pass from the stream sync before it to its end, summed; the log line
`expert tier adapted` carries it too). Qwen3-30B-A3B Q4_K_M, cold start (expert-by-expert placement), a pass every 128 device tokens.
The budget is 6144 MiB of experts, not the 7168 MiB of the earlier runs: another program on the machine now holds 3.5 GB of video memory
at idle (it was 2.1 to 2.7 GB), and the test cap is 12 GB. So the figures are not comparable with the 7168 MiB tables above (the starting
hit rate is lower, 35% against 42%). Topic A is the four `LEARN` prompts, three rounds; topic B is four prompts in other languages and
formats (Italian prose, Chinese prose, SQL, a shell session), four rounds. Peak card use 11.58 GB (8 swaps) and 11.56 GB (32).

**Cost of a pass.** A pass is the swap copies from the pinned homes plus the table uploads and one sync, run before the request's first
token: 384 swaps (8 per layer in 48 layers) took 46 ms, 342 took 40 ms, 159 took 19 ms: about 0.12 ms per swap, i.e. roughly 20 GB/s for
the 2.5 MiB slot of this file, a host-to-device copy at bus speed. With 32 swaps per layer, 1435 swaps took 166 ms and 700 took 82 ms. All
28 requests of the run spent 0.418 s in passes (3460 swaps, 8 per layer) or 0.544 s (4579 swaps, 32 per layer): about 15 to 20 ms per request
on average, against 2 s or more of decode for the 48 generated tokens. The cost is real but small; it is paid once, at the start of the request
that follows the interval.

**Convergence on topic A** (8 swaps, in-sample hit rate of the same four prompts): 35 to 39% before the first pass; 58 to 68% after the
second; 62 to 73% after the third; decode from 56 to 40-45 ms/token. 32 swaps per layer converged one pass earlier (60 to 73% after the
second pass) and ended the same.

**After the switch to topic B** (8 swaps, in-sample hit rate, rounds 0 to 3): Italian 69.8, 75.3, 78.2, 79.3%; Chinese 44.0, 45.6, 48.3, 56.6%;
SQL 50.4, 58.9, 63.1, 64.1%; shell 36.7, 51.2, 62.1, 66.7%. The first topic-B request already hit 69.8% (the experts of topic A cover most
of the Italian prose) and the others climbed over four rounds (about 1000 device tokens); decode went from 53.9 to 48.4 ms/token for the
Chinese prompt and from 54.2 to 43.2 for the shell prompt. 32 swaps per layer gave the same curve within a point or two. The Chinese
prompt, the farthest from topic A, adapted slowest.

**Held-out prompts** (one per topic, 48-token prompt prefix, 16 tokens, median of five): after topic A, held-out A 50.8 ms/token with 43.8% hits and
held-out B 46.3 ms/token with 53.8%; after topic B, held-out B 35.9 ms/token with 80.5% and held-out A 39.8 ms/token with 72.2% (32 swaps:
35.7 / 80.5% and 38.9 / 72.2%). **These held-out figures are contaminated**: each held-out measurement is six requests that feed the same
counters, so by the second measurement the engine has seen the prompt's own tokens (about 380 tokens) before. Read the in-sample curves
above as the evidence of adaptation, and the held-out figures only as "no worse". They do show the tier did not forget topic A while it
adapted to B: the counts are cumulative and never decay, so the old topic's experts stay resident while they are still used.

**What this does not say.** One model, one split of topics, one run per setting. The cumulative counts have no decay, so a topic that is
far from everything seen earlier, or a long history (millions of tokens) that dilutes new traffic, would adapt more slowly than here;
that was not measured. The pass time is from the engine's clock around the pass (the sync included), not from a device profile.

## Cost (not measured)

- Default decode (no expert cache): the `eptrs == nullptr` branch is taken uniformly per block, and nothing else changes.
  **Measured (stage 1, synthetic, not the real file):** +0.1% (see "Stage 1 built"), under the 1% threshold,
  so the branch stays and no separate specialisation was compiled. The real-file `bench_hip.rs` run is not done.
- Offloaded decode: the table adds one load per routed block. The larger effect is the bus traffic of the misses, which
  depends on the hit rate the profile reaches. Not measured.
- Swap pass: bytes per pass at most `max_swaps` times the layers times the slot bytes. For a uniform Q4_K 2.53 MiB
  expert and the default 8 swaps per layer over 48 layers that is about 0.95 GiB, which at an unmeasured bus rate may cost
  tens of milliseconds, paid at the start of a request. Not measured.
- Memory: pinned RAM as in D4. VRAM is the segments (D5) plus the table: 8 bytes per entry, 48 x 128 x 3 entries, about
  0.14 MiB (estimate for a Qwen3-30B shape).

## Risks, and what would invalidate the design

1. **Pinned RAM (D4).** All-pinned needs the routed bytes of the device layers in pinned RAM. Invalidated if the target
   machine cannot hold that. Then option B (Q1) is the fallback.
2. **Unified addressing.** The table stores host addresses that the device reads. The engine already assumes this
   (`buffer_host` returns the pointer the kernels use, `kernels.hip:2803`), so the precondition is not new. Invalidated
   if a platform does not map pinned memory at the same address; then offload already fails.
3. **Stale pointers.** A segment freed before the stream drains is a use-after-free. Mitigated by D7 (sync before free) and
   the poison test. Invalidated by any second stream or a host reader.
4. **Hit-rate bias and churn.** Counts include verify rows and rejected drafts (ADR 0019 seventh addendum), and a
   profile from one prompt can mislead (ADR 0018). Non-stationary routing causes swaps that cost bytes without helping.
   The strict rule and the bound limit the cost, not the accuracy.
5. **Allocator at the 6 GB cap.** Segments are one allocation per matrix, so a fully resident Qwen3-30B-shaped layer is
   3 allocations at the 512 MiB default, and about 18 at 64 MiB (6 segments of about 25 slots, times 3 matrices; estimate). The shrink needs no VRAM
   and the grow needs one segment; both are measured with the free-memory delta, and a grow that does not fit is refused.
6. **Kernel cost.** The extra load per routed block and the register effect are unmeasured. Invalidated if the
   offloaded path cannot repay it through hit rate.
7. **Mixed-placement metrics (D9).** Until D9 is in, the derived counters are wrong for a mixed layer. Stage 2 is not
   done until D9 is.
8. **Missed read sites.** The inventory is complete for the expert strides (one stride, `qwen3moe.rs:137`, consumed at
   the listed sites). Invalidated by any new routed read found later: re-grep `per_expert` and `_exps` at each stage.

## Open questions for the user

- **Q1. Host RAM policy.** All-pinned (D4, recommended: the host never writes, a shrink is a table edit) or option B
  (pinned RAM equals today's, a device-to-host copy per swap)? Under option B the no-peak property of a shrink holds for
  VRAM only: a demoted expert has no pinned home, so the shrink must allocate pinned rows and copy device to host. That
  is a further argument for all-pinned.
  **ANSWERED: all-pinned homes (D4).**
- **Q2. No-profile default.** Layer-major per-expert ranking (closest to today's load order, decided per expert), or
  keep today's per-tensor placement unless a profile is given?
- **Q3. Keys.** `device.expert_adapt_every` switches on per-expert mode (it needs `device.expert_cache_mib`). Is the
  default of 8 swaps per layer (`device.expert_adapt_max_swaps`) acceptable before it is measured?
  **ANSWERED: yes, 8 swaps per layer is acceptable as the default; it is still unmeasured.**
- **Q4. In-place resize.** Per-expert mode resizes without unload and reload (D10). That changes behaviour: the
  sequence and the prefix cache survive `POST /v1/vram`. Acceptable?
  **ANSWERED: yes, in-place resize, as stage 5 (not now).**
- **Q5. Shared rule.** Move `plan_swaps` into `expert_plan` now (shared with wgpu, D6), and migrate the wgpu engine later?
  **ANSWERED: `plan_swaps` goes into `strata_engine::expert_plan` now (built, stage 3); the wgpu migration later (not now).**
- **Q6. Real run.** Stage 2 needs a learned profile from Qwen3-30B Q4_K_M under the 6 GB cap, which is GPU time. OK to
  run it?
- **Q7. Acceptance threshold.** What counts as "no cost" on the default path before stage 1 merges (for example at most
  1% on `bench_hip.rs` at the same settings)?
- **Q8. Staging.** Stages 1 and 2 touch the kernels of four families. Should stage 1 go first alone, and be merged only
  after its mutation checks and the default-path measurement?
- **Q9. Segment size.** S08-R016's default is 512 MiB (minimum 64 MiB). At 512 MiB a 128-expert layer of the Qwen3-30B
  shape is one segment, so a shrink frees a layer's worth at once. Use 64 MiB for finer shrinks (more allocations)?
  **ANSWERED: 512 MiB.**

## Alternatives considered

- Slot index plus two bases (rejected, D1).
- Single pool per (layer, matrix), rebuilt on resize (rejected): a shrink then needs old plus new VRAM at the moment VRAM
  is short, so the refusal rule would block the case the resize exists for (S08-R016, the 6 GB gaming case). Segments
  (D5) free memory without a peak.
- A per-expert allocation for every slot (rejected): about 3 allocations per slot (up to 18k for Qwen3-30B fully
  resident), and the allocator cost is unmeasured. Segments keep the count to a few per layer.
- A device-side swap kernel instead of host-driven copies: unneeded, since the swap is copies and a table upload between
  requests.
- Keeping the rebuild-and-replay of wgpu: not needed on HIP, because the sequence does not depend on placement.

## Addendum: count decay in the adaptive pass (HIP)

**Measured problem.** The route totals that rank the swap pass were cumulative. On Qwen3-30B Q4_K_M (default budget, adapt every 128 device
tokens, 8 swaps per layer, one run per setting, about 3 ms/token noise), a 24-round topic-A history made topic B adapt visibly slower than a
3-round one: first topic-B request 44.8% hits / 46.6 ms/token against 76.1% / 34.5 ms, and it had not caught up after 16 topic-B requests
(about 2,060 device tokens; the recovery point itself was not measured).

**Change.** At each due pass the HIP engine multiplies the host route totals by 7/8 (`ADAPT_DECAY_NUM/DEN` in `strata-server/src/hip.rs`;
a use's weight halves after about five passes, roughly 650 device tokens). The pass and the saved profile both see the decayed totals, so
a saved profile is recency-weighted and its absolute magnitudes are smaller than the raw count of uses. The wgpu engine is unchanged
(cumulative). The output does not depend on the placement (D8), so this moves speed only.

**After (same harness, `STRATA_REAL_TOPIC_A_ROUNDS` = 3 and 24).**

| | 3 rounds before -> after | 24 rounds before -> after |
|---|---|---|
| first topic-B request, hits / ms per token | 76.1% / 34.5 -> 81.6% / 32.4 | 44.8% / 46.6 -> 75.9% / 34.6 |
| last topic-B round, ms per token | 31-43 -> 31-39 | 39-49 -> 31-40 |
| held-out B after B, hits / ms per token | 85.5% / 31.3 -> 83.7% / 32.0 | 58.1% / 41.3 -> 82.9% / 32.3 |
| total swaps | 3421 -> 4644 | 3343 -> 8267 |

**Costs and limits.** The short case is neutral to slightly worse on the held-out metrics (about 2 points of hits, 1-2 ms, inside the
noise). Swaps rise 36% and 2.5x: more copies, but the passes stay small (total pass time about 1 s over a 287 s run). The 7/8 factor is one
untuned value on one file; no sweep was run. The `qwen4exp` pack, the stage 5 paths and the wgpu engine were not measured with it. What would
invalidate this: a workload that alternates topics faster than the half-life would churn more than it gains.

## Addendum: decay sweep (HIP, measured once per setting)

**What was run.** `the_adaptive_tier_after_a_topic_change_and_the_cost_of_a_pass` on the real Qwen3-30B-A3B Q4_K_M file, 7168 MiB of experts, adapt
every 128 device tokens, at most 8 swaps per layer and pass, one run per setting, 12 GB cap, peak card 10.6 GB. The decay factor was
varied through a throwaway env hook in a scratch worktree (not in `main`): n/16 for n = 8, 12, 14 (= 7/8, the shipped value), 15, 16 (no decay),
with 24 and 3 rounds of topic A before the switch.

| decay | A rounds | held-out B after B: hit | held-out A after B: hit (old topic kept) |
|---|---|---|---|
| 1/2 | 24 / 3 | 76.4% / 76.4% | 82.2% / 82.2% |
| 3/4 | 24 / 3 | 81.8% / 81.8% | 82.0% / 81.9% |
| **7/8** | 24 / 3 | **84.8% / 85.8%** | 83.3% / 83.5% |
| 15/16 | 24 / 3 | 81.8% / 86.8% | 83.8% / 84.3% |
| none | 24 / 3 | 60.8% / 86.6% | 73.1% / 85.5% |

**Reading.** 7/8 is the best or within 1 point of the best on both metrics at both lengths; faster decay (1/2, 3/4) forgets too much (-8 / -3 points on B);
no decay fails after a long topic A (60.8%) as the earlier addendum predicted. 15/16 is a close second. The 7/8 value stays. Hit rate is the
signal: ms/token moves by up to 5 ms between runs at equal hit rates (the same setting ranged 18-24 ms in held-out B), so it is not used here.

**Limits.** One run per cell, one file, two topics, Qwen3 only; differences of 1-3 points are inside what a second run could change. Not
measured: `qwen4exp`, Qwen3.6, the wgpu engine, topics that alternate faster than the half-life. Cause desktop VRAM exhaustion:
the first attempt at this sweep ran the file's three ignored tests in parallel (no `--exact`), about 21 GB against a 16 GB card.

## Addendum: cross-layer slot rebalancing (DESIGN ONLY, not built, not measured)

**Problem.** The cold start gives every layer the same share of slots, and a swap pass only exchanges experts inside a layer
(`plan_swaps`). A layer whose traffic concentrates on few experts holds slots it does not use; a layer with a flat distribution
misses. The only real-file evidence is the 4.1-point hit gap between the cold-started tier and a learned profile (50.6% against
54.7%, "Stage 4 real-file run") and about 1.5 ms/token (46.8 against 48.3), which sits inside the harness spread. **The ceiling of
this feature on the one file measured is therefore small**; build it only if a second file or a workload shows a larger gap.

**Mechanism (uses only stage 5's segments, D5/D10).** A segment is the unit that moves. A rebalance step is one shrink of layer A
by its last segment plus one grow of layer B by one segment of the same byte size, so net VRAM is zero and no peak is needed:
(1) shrink A first (its victim segment's residents are demoted to their pinned homes, then the segment is freed after `hip.sync()`),
(2) grow B (allocate one segment, copy its chosen experts from their homes, publish the table entries, only then use them).
This needs `segment_bytes` small enough to be a fraction of a layer: at the 512 MiB default one segment is a whole layer, so
the step would zero a layer; use 64 MiB (about 25 slots, estimate, Qwen3-30B). A layer keeps at least one segment (K_l >= 1, D5).
Layers of different slot size (qwen35moe's shared or dense layers) need the bytes, not the count, to match: pick B's grow size
as the largest whole number of B-segments that is not larger than the bytes freed.

**Rule.** With the decayed route counts (7/8 per pass) sorted per layer, the value of a layer holding s slots is the sum of its top-s
counts, `V_l(s)`. Loss of A = `V_A(S_A) - V_A(S_A - k_A)`; gain of B = `V_B(S_B + k_B) - V_B(S_B)`, both in routed tokens
per pass window, with `k` the slots in the segment. Take the pair with the largest `gain - loss` and perform the step only when
`gain > (1 + h) * loss` with a hysteresis `h` (starting value 0.25, untuned) and at most one step per layer pair per pass; stop at
the first pass where no pair qualifies. V is concave (counts are sorted), so greedy by marginal value is optimal for the
byte-equal case and the hysteresis stops oscillation between near-equal layers.

**Cost estimate (not measured).** A swap copy cost about 0.12 ms (384 swaps in 46 ms); a 25-slot segment is then about 3 ms plus
the allocation and `hip.sync()`, once per qualifying step at a request start, bounded by the same per-pass cap as swaps.

**Tests required before it counts as built.** A synthetic fixture with two layers whose routes are concentrated in one and flat in
the other (uniform shares must lose on hit rate; the rebalanced placement must reach the learned profile's hit count); logits
bit-equal across every step (placement never changes a token, as for swaps); net device bytes unchanged within one segment at
every moment (counted allocations); a shrink-after-grow mutant must fail the peak check; a no-hysteresis mutant must fail an
oscillation test with two equal layers. Then one real-file run next to the adaptive cold start.

**What would invalidate it.** Evidence that the gap to a learned profile stays within the harness spread on other files; routes that
change faster than the decay half-life (the rebalance would chase noise, the hysteresis then needs to rise); VRAM budgets so small
that a layer keeps one segment anyway.

## Addendum: stage 5 and the adaptive tier on the real qwen4exp pack; the ceiling of cross-layer rebalancing, measured

**Stage 5 on the Swift pack (previously "cannot run here"; it can, see the ADR 0019 addendum of the same date).** 48 of 48 layers, 29.7 GB of experts in host memory, `device.expert_adapt_every = 128`.
`POST /v1/vram` cycle on the live model: `reserve_mib` 9000 freed 3649 MiB (43 segments) in 0.11 s; 5500 added 3494 MiB (7 segments) in 0.19 s; 9000 again freed 3762 MiB in 0.10 s; VRAM 10.8 -> 7.2 -> 10.8 -> 7.3 GB.
After **every** step a greedy and a seeded-sampled request returned the same text as the plain 6-of-48 run (6 of 6 checks), and no unload happened. The adaptive pass ran at request starts (swaps 40, 40, 16, 16 in 1.5-3.5 ms each).
One real pack, one prompt for the checks, text equality rather than logits.

**Ceiling of cross-layer rebalancing (design addendum above).** Re-run of `the_adaptive_tier_from_a_cold_start_on_the_real_qwen3_file` (7168 MiB of experts, peak card 11.68 GB under the 12.3 GB cap):
adaptive after 12 learning requests hit **52.8%** at **35.0 ms/token** (per-tensor 41.7% at 40.4 ms/token in the same run); the learned profile, which gives each layer its best share and is therefore the most any slot reallocation across layers can reach, hit 54.7% (the harness's recorded reference from the earlier run, not re-run today).
So the headroom for rebalancing is about **1.9 points of hit rate** on this file (roughly 1-2% of decode time at the slope seen here), against a mechanism that moves segments between layers. That is the measurement behind not building it now; a file with a larger gap would change this.

## Addendum: host LRU cold-expert tier (stage 6)

**Problem.** On a pack whose routed experts exceed host RAM once the device cache is filled, stage 2's
all-pinned homes cost the full expert set in RAM (IQ2_XS: 25.6 GiB; IQ3_S: 39.8 GiB). The 68 GB IQ2_XS then
needs ~40 GB of host RAM and the 84 GB IQ3_S is tight even with the PLE table streamed.

**Design (built).** The cold tier is the GGUF itself. `Mat::load_planned` keeps only a one-expert zero dummy
as the pinned home; the pointer table initially points every non-resident expert at it. On a routed miss
`HostExpertCache::ensure` copies the expert's `per_expert` bytes from the mapping into a pinned host slot,
`GgufSet::drop_tensor_range` drops the just-read pages (so the page cache does not become an unbounded
second cache), and the whole table is re-uploaded to the device. (Correction, S19-R166: on a file mapping that
drop only unmaps the range from the process; the page cache keeps the pages as reclaimable cache, measured on the PLE
table. The expert reads were not re-measured; R162 made the swap pass stage demoted experts from the device instead.) Slots are allocated in 8-slot chunks only
when the free list is empty; eviction is LRU over the slots, and an evicted expert's table entry returns to
the dummy. Because the device-resident experts keep their device addresses, the same table mixes VRAM, the
pinned LRU and the dummy.

**Policy.** `STRATA_HOST_EXPERT_CACHE` (on by default), soft ceiling 65% of `MemTotal`, hard ceiling 85%,
2048 MiB `MemAvailable` reserve, and the hard ceiling is used only after 4,096 host lookups when the host
hit rate is below 80%. Every grant is bounded by `MemAvailable - reserve`: the 65%/85% are ceilings, not
reservations, and the cache grows only to its working set. The adaptive device tier (`device.expert_adapt_every`)
is disabled while the host cache is on, and `POST /v1/vram` segment resize/swap is refused: both rely on
the pinned homes stage 2 allocated, which the host cache no longer does. `STRATA_HOST_EXPERT_CACHE=0`
restores stage 2 exactly.

**Why not the whole cold set in pinned RAM.** Pinning the 25.6 GiB IQ2_S cold set is what stage 2 did; the
point of the tier is to make host RAM a cache rather than a mirror. Pinning the whole set also makes the
"expand to 75% if the hit rate is below 80%" rule moot (the cache is already everything), and it is what
made IQ3_S leave only 7-10 GB `MemAvailable`.

**Measured (real Swift IQ2_XS, 64k Q8, 32 threads, 8 GB device cache, profile + adapt 128; the adaptive tier
is off under the cache).** Load ~10 s (vs ~27-45 s). Decode 11-14 tok/s cold / 17.4-19.6 warm (6-rep median
18.35), 494-token prompt 16.5 (max 18.25), 128k Q8 12.2 cold / 16.8 warm. Host-cache hit rate 71.6% after
request 1, 84.8% after 2, 89.6% after 3; ~12.5 GB resident (the working set, not the 25.7 GB soft ceiling).
System RAM in use ~20-21 GB and process RSS 26.2-27.7 GB, against ~39-40 GB used and ~53 GB RSS at 8k on
the pinned path; `MemAvailable` 41-42 GB vs 23.4 GB. The cost is the cold first request and the larger-prompt
misses (494-token: ~16.5 vs 20.2 tok/s).

**Addendum: the ceilings and the grant rule (forced by the freshbench sweep).** The 40% soft ceiling
(25.7 GB here) is smaller than the Swift IQ3_S cold set (39.8 GiB), so that pack thrashed on a distinct-prompt
workload: 4,200 misses and 6-11 s TTFT per 250-token request against 95 misses and 1.2 s for IQ2_XS, whose 25.6 GiB set
just fits. The defaults are now **soft 65% / hard 85% of `MemTotal`** (~22 GB and ~9 GB left on this 62 GiB machine).
Raising them was not enough on its own: `grant` also required `MemAvailable - reserve >= granted`, and `MemAvailable`
already excludes what the cache holds, so that rule converges to about half of RAM and stopped IQ3_S at 28.7 GB.
`grant` now treats the reserve as a floor on free memory (each chunk must fit above it) and lets the ceiling cap the
cache; IQ3_S then reached 39,706 MiB of the 41,728 MiB ceiling (the whole cold set) and its MC phase went 39 -> 31 min.
IQ2_XS (25.6 GiB) and IQ1_M (25.0 GiB) never reached the old clamp, so only IQ3_S changed. Sweep numbers and caveats:
`ai-docs/research/qwen4exp-ssd-queue.md`, "Freshbench sweep of the three packs".

**Limits.** Not measured on IQ3_S (its ~39.8 GiB cold set would keep ~14 GB more on SSD under the same soft
ceiling, so expect a lower hit rate and more SSD traffic). `qwen4exp` is the only model that turns it on: the
server enables it only with `device.expert_cache_mib` and `device.expert_profile`, i.e. a per-expert
placement. `host_cache.rs` is in the unsafe allowlist because the pinned slots are written from the GGUF
mapping; the server's `Loaded` owns the `GgufSet` and drops the model before the set. Code:
`crates/strata-hip/src/host_cache.rs`, `Mat::ensure_host`, `HipQwen4::step_rows` (the per-layer id
download), and `strata-server/src/hip.rs`. Spec: S08, "Host LRU cold-expert tier"; measured table and
commands: `ai-docs/research/qwen4exp-ssd-queue.md` (Q5).

**Addendum: prefetch and shrink (Q5b).** Both gaps are closed, one with a negative result.

*Prefetch* stages layer `il+1`'s predicted experts right after layer `il`'s `hc_combine_rows` launch, so the
staging overlaps the next layer's setup; the prediction is the previous token's routing for that layer and
`il`'s ids are the keep set. It was off by default (`STRATA_HOST_EXPERT_PREFETCH`) and was **removed on 2026-12-27**:
on the real IQ2_XS pack it is a wash (19.76 vs 19.76 tok/s at 128/128 and 6 reps; 18.27 vs 18.17 in the controlled reverse
512-token pair, inside the ±0.6% noise) because the cumulative miss counts are identical to the digit with it
on and off (29,298 / 29,796 / 30,510 after requests 1-3). The prediction is one token old for the same
layer, which the LRU still holds, so every prefetch lookup hits and nothing cold is staged; it can only hide
a read that is not happening.

*Shrink* is built: `relieve` samples `/proc/meminfo` at most once per 64 lookups, and `shrink` drops whole
chunks newest first, skipping any chunk that holds an expert in the running layer's keep set, pointing the
evicted experts back at the dummy and returning the bytes to the policy budget. It never drops below one
live chunk (nor below `keep.len()` live slots): a cache under the reserve cannot grow again, so emptying it
would turn the next miss into `no slot and the cache cannot grow` instead of a slow SSD read. The
sub-chunk remainder of a growth grant is released too, so `granted` stays exact. It is unit-tested only,
because the reserve also bounds growth (`grant` uses `MemAvailable - reserve`): the cache alone cannot push
`MemAvailable` under the reserve, so only another process taking memory can trigger the shrink (~45 GB of
external pressure at the 2048 MiB default on this 62 GB machine). Follow-ups: measurement on IQ3_S, a
prediction that is not the last routing, and a load-time refusal when the reserve is above `MemAvailable`
(today that leaves the cache unable to grow at all).

## Addendum: the replan shrinks geometrically and also absorbs other out-of-memory allocations (HIP)

Trigger: the real IQ3_S pack at 64k context (8192 MiB expert cache, f16 KV) fails to start on the 16 GB card when the
margin is about 140 MiB (`research/local-setup-benchmarks.md`, "IQ3_S at 64k"). The log showed expert-segment replans
dropping one segment (44-65 MB) each, then a load error.

- **Shrink rule** (`expert_place::replan_shrink`): the failed segment's bytes times `2^n` for the `n`th earlier replan
  (capped at `2^16`, saturating): 1, 2, 4, 8, ... The first replan is unchanged, so the synthetic test
  `a_failed_segment_allocation_replans_to_a_plan_that_fits` (one replan, reduced budget = resident - failed) still
  holds; unit test `the_replan_shrink_doubles_per_earlier_replan`. Cost: a late replan may drop more experts than the
  minimum (at most twice the shortfall's worth).
- **Other out-of-memory allocations:** `Hip::alloc` now records the bytes of any allocation that fails with code 2;
  `load_placed` uses that when no segment failed and an expert is still resident (nothing is left to give back at zero).
  Before, only a recorded segment failure replanned and any other error passed through. **Not covered by a synthetic
  test** (the fault switches inject segment failures only); the real run did take the new path once (a 134,217,728-byte
  failure replanned with a ~1 GB shrink).
- **What this does not fix:** the 64k start still fails (`-r3d`). `HipQwen4::load_split` allocates `Work4`, the output
  matrix, the head and `Chunk4` after `load_placed` has returned, so a failure there bypasses the replan (trace:
  `Chunk4::new`, 132,162,912 bytes, 688 MB nominally free). Options, not built: allocate those before the experts so the
  budget absorbs them; or move them into the closure; or have the server retry the whole load with a smaller budget
  (the `Hip` handle is consumed by `load_split`, so that needs a fresh handle). The same shape exists in `model35.rs`
  and `moe.rs` (not checked).
- **Working setting:** `device.expert_cache_mib=7680` starts at 64k on IQ3_S (21.7 tok/s, peak 16.15 GB).
- Gate: `scripts/ci.sh` finished (269 s); no GPU-hardware replan test was added.


## Addendum: the all-pinned refusal does not apply with the host cache on (user: "we can't assume every time we start the model that there will be enough memory ... allocate what's feasible")
- **Bug:** a QEMU VM held 17 GB of shared memory, `MemAvailable` was 38.9 GB, and the IQ3_S load failed with `the pinned homes of the device layers (47962 MiB) do not fit the available host memory`. With the host LRU cache on (the default since Q5) no home is pinned up front: each matrix gets a one-expert dummy, and the cache starts empty, grows in 8-slot chunks under its soft ceiling and `MemAvailable - reserve`, and drops chunks when memory runs low. The refusal was a D4 check for the all-pinned mode applied to a mode that does not pin the homes.
- **Fix (`expert_place::load_placed`):** in cache mode the homes check is skipped. Instead `check_host_cache_room` compares what the cache could hold now (`min(soft ceiling, MemAvailable - reserve)`) with (a) a floor, two growth chunks per matrix of every device layer (about 1.3 GiB on the IQ3_S pack), under which the load is **refused** with a message naming the numbers and the reserve knob, and (b) the cold expert set, over which the load only **warns** (`host expert cache smaller than the cold expert set`) and runs with more GGUF reads until memory frees up; the cache grows by itself when it does. The all-pinned refusal is unchanged with `STRATA_HOST_EXPERT_CACHE=0`.
- **Tests:** `the_host_cache_needs_its_floor_but_not_the_whole_cold_set` (unit, floor arithmetic) and a block in `a_per_expert_placement_is_refused_without_a_budget_or_when_the_homes_do_not_fit` (cache on: a faked 1 MiB `MemAvailable` gives the floor message, 2 GiB + 64 MiB loads).
- **Not measured:** a real IQ3_S load and decode at 38.9 GB available. The floor is derived from the chunk size, not from a run: a layer's prompt chunk can route to far more than two chunks' worth of experts, and whether the cache then evicts instead of failing ("no slot and the cache cannot grow") is untested under a small ceiling. The `STRATA_HOST_EXPERT_CACHE_SOFT_PCT` runs of Q7/Q8 (40% thrashed but ran) are the only evidence.

## Real-file re-run at `40667275` (Qwen3-30B-A3B Q4_K_M, the only real MoE file on disk)
`qwen3moe_real_hip` (layer split 32 of 48 under 12,000 MiB): 5 prompt tokens, worst relative **0e0**, top-1 equal. `expert_place_real` (7,168 MiB of experts, cap 12.3 GB card-wide, peak 11.66 GB, exact kernels as the test uses them): the three placements are bit-equal to each other and to the CPU engine over 17 free-running and 16 teacher-forced rows (worst relative 0e0), greedy tokens equal the CPU engine's. Timing, 5 reps each, 48-token prompt + 16 decode: per-tensor 11.4 / 42.2 ms per prompt / decode token (41.7% hit), per-expert layer-major 11.7 / 43.2 (42.9%), per-expert **learned 9.0 / 36.1 (54.9%)**: about 15% faster decode and 21% faster prompt than per-tensor from a profile learned on four prompts of 309 tokens (top 25% of the (layer, expert) pairs cover 55.5% of the uses). One run each, a held-out prompt of 86 tokens. **Still not evidenced on a real file:** `qwen2moe`, `mixtral`, `deepseek2`, `gpt-oss` (files absent), the in-place `/v1/vram` resize (stage 5) and the host LRU tier (stage 6) on Qwen3 (stage 6 was run on the Swift pack, see `research/qwen4exp-ssd-queue.md`).

## Amendment (ADR 0056): the grow follows the global order
D10's grow rule ("the layer whose hottest non-resident experts have the highest total count offers up to one segment") is
replaced by the planner's global order (S19-R151): the hottest non-resident experts over every layer, as far as the bytes
allow, and the segment goes to the layer of the hottest of them, with only its members of that prefix. The total-count
rule added layers' cold tails ahead of hotter experts elsewhere: measured on the real Qwen4 pack after a shrink and a grow,
~21% more expert uses served from host memory and 62-67 against ~77 tok/s decode (ADR 0056 "G1 built").
