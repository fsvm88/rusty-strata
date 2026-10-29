# S08: Expert placement, caching and offload

Status: **drafted, shallow**. **Implemented: R001 (profile read/write/validate, builder from routing counts; both shipped upstream files parse and re-serialise byte for byte) and R011 (`plan`: longest ranking prefix that fits, nested/monotone in the budget, hit-rate estimate only when routing counts are supplied) in `strata_engine::expert_plan`.** Nothing consumes the plan yet: there is no GPU backend, no routing-trace dump, no `madvise`/`mlock` use of it for the CPU engine; R010, R012-R016 are untested. Crate target: `strata-engine` (experts module) + backends.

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
- **S08-R013 Adaptive tier (optional M4):** counts routed experts since start, periodically swaps in hot non-resident experts for cold resident ones, bounded swaps per period; saves a learned profile on request (`expert_profile_save`). Disabled by default in the reference engine.
- **S08-R014 CPU expert compute** must handle all quant types in S01 (IQ2_S, IQ2_XXS, IQ1_M, Q2_0 experts) and run multi-threaded with a bounded pool; token-batch grouping (several tokens routed to the same expert read it once) is an optimisation.
- **S08-R015 Failure modes are typed:** VRAM allocation failure => replan with fewer slots (log), not abort; pinned-memory failure => fall back to pageable with a warning; file read errors on mmap'd experts => request error, engine stays alive.
- **S08-R016 `POST /v1/vram {reserve_mib}`** (VRAM elastic): shrink/grow the expert cache in segments (default 512 MiB, min 64) to leave VRAM for other programs; only the expert cache moves; replies per `docs/VRAM_ELASTIC.md` table; opt-in, NVIDIA-only upstream. **Deferred** (needs GPU backend first).

## Tests
Profile read/write round trip and rejection cases (use the real shipped file as a fixture: size and arithmetic above); `plan()` property tests (monotone in budget, never exceeds budget, deterministic); placement-invariance test on the synthetic tiny model with randomised placements and a fake "device" that computes slightly differently (tolerance); residency-table race test with loom/stress.

## Open questions
O1 hit-rate numbers are upstream measurements; we will measure on our traces. O2 multi-GPU roles/helper caches/peer experts: out of scope (single GPU first). O3 `--expert-cache auto` sizing formula exactly. O4 whether the shipped profile is valid for other fine-tunes of the same arch (likely roughly) and for other MoE models (no; builder tool required).
