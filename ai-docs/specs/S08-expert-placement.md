# S08: Expert placement, caching and offload

Status: **implemented (device cache); adaptive tier wired into the server (opt-in) / reviewed**. **8/8** requirement ids have tests. The pure
planner side was built earlier: the profile format (R001), the planner and its residency table (R011/R012), the CPU
expert path (R014/R015) and the typed failure modes (R015). ADR 0018 built the device side end to end: the
residency table (slice 1), partial uploads over the slot map with the per-token skip report (slice 2), the host fallback
merge (slice 3), the engine wiring — the last device layer first, then one `Stack` per device layer under
`device.expert_cache_mib` (slice 4, both options) — and `POST /v1/vram` (R016) plus the adaptive tier (R013,
`adapt_expert_tier` + `expert_profile_save`; wired into the server, see R013). Measured: a held-out expert completed to 2.2e-7 of the all-resident layer;
three staged split layers to 1.06e-6 of the all-resident split; a resize from 1 to 8 resident experts; two adaptation
swaps. Limits, stated rather than hidden: only a staged expert-cache engine splits more than one layer, and it refuses
slot files, the verify window and chunked prefill; the residency is per-token with host readbacks (a correctness path,
not a speed claim); the CPU fallback computes the missing experts, it does not hold their weights in a host memory tier,
so the memory-offload half of the upstream feature is still absent. A second request on a staged engine was wrong before
 (its `truncate_to` rolled back one of the per-layer stacks; fixed, with a test that fails without the fix).
**Implemented (pure, CPU-only, tested; not wired into any engine):** R010 at single-layer `moe` level only (R014: see the R014 status below) (`route`, `expert_ffn_add`, `shared_expert_add` in `strata_engine::moe`; the test splits one token's routed experts between two in-process fake devices, F32 weights, all A/B masks plus random ones; not the full model, not a real device); R012 `ResidencyMap` + `ResidencyTable` (whole-map `Arc` snapshots behind `RwLock`; isolation and multi-threaded stress tests). R012 is only the table semantics: no slot memory exists, so the clause "an expert is never read while being overwritten" is **not** tested and not implemented. R015 only the pure `replan_after_alloc_failure` (halves the failed slot request, down to all-host; never panics). Untested: the log, the pinned-memory fallback and mmap read-error handling of R015. R013 and R016 are deferred (need the GPU backend). **R014 tested:** the expert FFN path (`moe::expert_ffn_add`) runs for all 17 S01 types (Q2_K and Q3_K added) and is compared with an f64 reference over the dequantised weights and the activation as the type quantises it: worst relative error 6e-7 measured (bound 1e-5; `strata-engine/tests/quant_types.rs`, `covers S08-R014`). The expert batch, matvec and matmul give identical bits on a 1-worker and a 4-worker pool (`strata-engine/tests/expert_threads.rs`). The pool is bounded by `model.threads` / `serve --threads` (S13-R010), set once at serve start. Limits: CPU only (no GPU backend); the 1-vs-N check covers the expert batch and the matrix products, not a whole-model forward; the bound is the number of workers, not a memory bound. Crate target: `strata-engine` (experts module) + backends.

## Purpose
The model has 48 x 512 = 24,576 experts (~64 GiB of weights in the target pack) that never fit in a consumer GPU. Define the tiers, the placement plan, the profile file and the invariants, so that *where* an expert lives never changes *what* is computed.

## Sources studied
`docs/HOW_IT_WORKS.md`, `include/strata/core/expert_cache.hpp` (header), `tools/make_profile.py` (header + `read_profile/write_profile/read_trace`), real profile `data/expert-profile.bin` (196,632 bytes, parsed), `docs/{VRAM_ELASTIC,DISJOINT_EXPERT_CACHE,BATCHED_DMA}.md` (heads), config `strata-swift-iq2_xs.json`, upstream `--expert-cache auto --expert-profile ... --vram-reserve-mib 2900`. Not read: `expert_cache.cpp`, `expert_source.cpp`, `peer_experts`, `remote_experts`, the adaptive tier (`--adapt-every`), CPU expert pool kernels.

> **Experiment (no change made):** `madvise(MADV_RANDOM)` on the model mapping, to stop readahead around expert reads on the 68 GB Swift pack (62 GB RAM), made no measurable difference with a warm page cache (1.24 vs 1.23 tok/s, same 12-token run twice in a row). The cold-cache case could not be tested without root (`drop_caches`), so the question stays open; do not add the option without a cold measurement. Same run: decode on the Swift pack is ~1.2 tok/s after the dequantisation speedup (was 0.87).

## Tiers
1. **VRAM expert cache**: S slots (each holds one expert's gate+up+down in the pack's native quant); `(layer, expert) -> slot | -1` residency table (`kNotResident = -1`); filled at start from the profile ranking until the VRAM budget (total VRAM − dense weights − KV − buffers − `vram_reserve_mib`) is used; adapts online (opt-in `--adapt-every`).
2. **Pinned host RAM**: all experts (or, in "low-RAM" modes, only what GPU does not hold / mmap'd). The CPU computes experts that miss in VRAM **in place** from RAM, concurrently with the GPU.
3. **SSD/file**: the mmap'd GGUF; the 26.8 GiB PLE table is read row-wise (16 rows per token) through the OS cache.
Measured upstream facts (Qwen3.8 Q2_0, RTX 5070): ~663.6 MB expert bytes per token at ~40 GB/s = 16.2 ms of a ~53 ms token if all on CPU; leave-one-out hit rate with 4,105 VRAM slots = 0.6447 [0.611, 0.675]; only 4.6% of (layer,token) pairs have all 10 experts resident. (Authors' numbers; not reproduced.)

## Profile file (`expert-profile.bin`) (**S08-R001**)
Little endian: magic `STRP`; `u32 version(=1)`, `u32 n_layers`, `u32 n_expert`, `u32 slots`, `u32 n_ranked`; then `n_ranked × (u16 layer, u16 expert)` ranked by descending frequency (hottest first); then a table `n_layers × n_expert × i32` = rank/slot of each pair or -1. Verified: `24 + 24576·4 + 48·512·4 = 196,632` bytes for the shipped file; the Coder profile (256 experts) is `24 + 12288·4 + 48·256·4 = 98,328`. Reader must reject wrong magic/version/dims with a clear error, and check `n_ranked <= n_layers·n_expert`, indices in range, table consistent with ranking.
Routing trace (`--dump-routing`): repeated records `i32 layer, i32 k, k × i32 expert ids, k × 4 bytes weights (f32 [UNVERIFIED])`. Profile builder: base ranking, then trace frequencies, then fill interleaved across layers (`make_profile.py` semantics: default appends; `--reorder` puts traces first; `--no-base`).

## Requirements
- **S08-R010 Placement invariance:** for any placement (all-CPU, all-GPU, any mix, any adaptation history), the model output is the same up to S11 tolerance; a given expert is computed by one device per token (no double counting), its contribution weighted by the router weight (**S04-R040**).
- **S08-R011 Plan:** `plan(budget, profile, model) -> Placement` is a pure function (deterministic, testable without a GPU): fills VRAM slots in profile order up to `floor(free_bytes / expert_bytes)`; reports slots, expected hit rate from the profile, host RAM needed, whether it fits. Expert bytes derive from tensor types per layer (types differ per layer in the Swift pack: gate/up IQ2_S/IQ2_XXS/IQ1_M, down Q2_0 => expert size varies by layer).
- **S08-R012 Residency table** is updated atomically relative to the compute that consumes it (a compute pass sees a consistent snapshot); an expert is never read while being overwritten.
- **S08-R013 Adaptive tier (optional M4):** counts routed experts since start, periodically swaps in hot non-resident experts for cold resident ones, bounded swaps per period; saves a learned profile on request (`expert_profile_save`). Disabled by default in the reference engine. *Built (ADR 0018 slice 5b): `HybridEngine::adapt_expert_tier(max_swaps)` counts the routed experts per layer, swaps hot non-resident ones for cold resident ones through the same rebuild-and-replay path as `/v1/vram`, and `expert_profile_save(path)` writes the counts as an `expert_plan::Profile`. *Wired (ADR 0018 slice 5c): the server's device engine runs one pass at the start of a request once
`device.expert_adapt_every` device tokens have been stepped since the last pass; a pass never runs inside a request. It swaps at
most `device.expert_adapt_max_swaps` experts per device layer (default 8, not measured). `device.expert_profile_save` writes
the learned profile when the model unloads and when the engine is dropped; the counts carry over an unload and a reload. Off
by default; needs `device.expert_cache_mib` (refused at load otherwise); the HIP engine refuses the keys (its expert offload
has no swap path). Tests: `crates/strata-server/tests/gpu_expert_tier.rs` (synthetic qwen3moe, one expert resident per device
layer): off gives the CPU engine's text and no swap; the pass waits for the next request and the text after the swaps still
equals the CPU engine's; the profile is saved on unload only, and the counts carry a reload; a drop saves; the refusal. Each
test was mutation-checked once. Not measured: any real file, the cost of a pass (it rebuilds the staged device and replays
the sequence), the VRAM effect, the swaps a real workload makes, the default of 8. *Periodic save built (ADR 0018 slice 5d): `device.expert_profile_save_every` is upstream's key in minutes
(upstream defaults to 10 and reads `0` as quit only; ours is off unset, and `0` is off too, so the profile is then saved
only on unload and drop). At a request's start, with the adaptation pass and never mid-token, the profile is written once
the interval has passed since the last save or since the engine opened. Every save, periodic or on unload or drop, goes
through `expert_plan::write_atomic` (a temporary file in the same directory, fsync, rename), so a kill during a save
keeps the previous profile and never leaves a torn one. Refused at load when the key is set (zero included) without `device.expert_profile_save`, and when
there is no expert cache; the HIP engine refuses the key. Evidence: synthetic only (`gpu_expert_tier.rs`: the file appears
after the interval with no unload and ranks the counts of the earlier request; an existing file is replaced whole with
no temp file left; off when unset and at zero; the refusal. Engine unit tests in `expert_plan.rs`: a replace leaves no
temp file, and a failed write leaves the old profile intact; `config.rs`: the key is typed in minutes). Each new test was
mutation-checked once. Not measured: any real
file, and the cost of a save. A process killed between saves loses what was counted after the last one.*
- **S08-R014 CPU expert compute** must handle all quant types in S01 (IQ2_S, IQ2_XXS, IQ1_M, Q2_0 experts) and run multi-threaded with a bounded pool; token-batch grouping (several tokens routed to the same expert read it once) is an optimisation (implemented, S09-R005).
  *Note (not implemented as a pool):* the CPU path dequantises or dot-products all 17 S01 types (`strata-gguf` dequant table; `quant_types.rs` checks geometry and zero-block products only, not numerics per type). Expert matrices use the global rayon pool row-wise (`linear.rs`), not a bounded expert pool. Token grouping exists in `moe_forward_batch`. Non-zero per-type numerics for experts are untested here.
- **S08-R015 Failure modes are typed:** VRAM allocation failure => replan with fewer slots (log), not abort; pinned-memory failure => fall back to pageable with a warning; file read errors on mmap'd experts => request error, engine stays alive.
- **S08-R016 `POST /v1/vram {reserve_mib}`** (VRAM elastic): shrink/grow the expert cache in segments (default 512 MiB, min 64) to leave VRAM for other programs; only the expert cache moves; replies per `docs/VRAM_ELASTIC.md` table; opt-in, NVIDIA-only upstream. **Deferred** (needs GPU backend first).

## GPU spike notes (not placement)
- The wgpu spike (ADR 0009, `crates/strata-gpu`) measured expert-sized matvecs only, weights from memory: 512x2048 Q8_0 (1.1 MB) takes 4.7 us of kernel time and 512x2048 IQ2_S (0.34 MB) 10 us, against about 80 us for one host round trip. A call-by-call device expert would be dominated by that round trip, which argues for one submission per token covering all of its experts (per op, a batch of expert-sized Q8_0 matvecs took 13.5 us, against 61 us on 32 CPU threads). Nothing in this spike is wired into placement, the residency table or the cache. R001, R011 and R012 are unchanged.
- S08-R014 is not affected: the spike does not run experts on the GPU.
- **G1 device graph (S19):** the dense layer keeps its Q8_0 weights resident on the device (50 MB for the 2048-wide benchmark layer), with a device KV cache of 2 x max_ctx x n_kv x head_dim x 4 bytes per layer. This is the residency S08-R012 would manage once experts go to the device. No expert on the device yet: S19 G3 (residency with a RAM-mapped fallback) is where S08 placement gets wired to the GPU path; S08-R010 invariance will then be tested there, not in G1.
- **G2 MoE on the device (S19 G2, test-only):** one MoE layer keeps all its experts resident (three Q8_0 stacks: 439 MB for 128 experts of width 512 with the attention half) and selects them on the device (router, top-k, indirect expert matvecs; S19-R013..R018). The device path has no residency table, no placement and no fallback yet, so S08-R010 is not tested on it; R012's table semantics are not used on the device. The timing rotates three such layers (1317 MB of weights, S19-R020) and peaked at 1402 MB of driver memory for the process, inside the budget.

## Tests
Profile read/write round trip and rejection cases (use the real shipped file as a fixture: size and arithmetic above); `plan()` property tests (monotone in budget, never exceeds budget, deterministic); placement-invariance test on the synthetic tiny model with randomised placements and a fake "device" that computes slightly differently (tolerance); residency-table race test with loom/stress.

## Open questions
O1 hit-rate numbers are upstream measurements; we will measure on our traces. O2 multi-GPU roles/helper caches/peer experts: out of scope (single GPU first). O3 `--expert-cache auto` sizing formula exactly. O4 whether the shipped profile is valid for other fine-tunes of the same arch (likely roughly) and for other MoE models (no; builder tool required).
