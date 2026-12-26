# ADR 0051: Qwen4 decode and prefill parity with a reference engine, clean-room

Status: accepted (user goal: "bring our engine to parity with theirs, using their well-proven working design, but without explicitly copying any code").

## Context
On the same RX 9070 XT and the same `Qwen4-35B-A3B-UD-Q5_K_XL` file, RustingStrata 1.5.2 (RustingStudio, commit ad3027b, run from a source build) measured, greedy, `bench --gpu --backend hip --kv q8 --vram-margin 2800 --mtp 0 --ctx 16384`, 2 reps:

| | RustingStrata | rusty-strata (`strata bench --url`, int8 KV, cache 7424 MiB) |
|---|---|---|
| decode at 8k | 66 tok/s (real text), 75 (built-in prose) | 35.4 |
| prefill at 8k | 1,033 tok/s (real), 1,620 (built-in) | 216 |

Numbers and caveats: local-setup `RESULTS.md`, `ai-docs/research/qwen4-35b-a3b.md`. Their design, as read from its source and comments and described in our words in that note: (1) decode misses are computed on the CPU while the GPU continues, signalled through pinned host memory with no per-layer stream sync, so a miss costs CPU time and no PCIe transfer; (2) a per-expert VRAM slot cache that re-ranks every 8 tokens, with prompt routing kept out of its long-term profile; (3) 4096-token prefill chunks, routed experts as grouped GEMMs sorted by expert, missed experts staged in groups with the next group's copy overlapped with the previous group's compute, and an adaptive share of missed experts computed on the CPU.

## Decision
Reach the same measured numbers (targets below) on this machine by implementing the same ideas in our own code. The license of that project (RustingStrata License 1.0) puts any substantial copied portion under its terms and attribution rules, which would conflict with our MIT-derived tree. So:

1. **No code is copied, transcribed or translated.** Ideas, data-flow designs and measured behaviour are the input; every line is written here from our own specs and tests.
2. **Clean-room discipline.** The implementer has already read parts of the reference source (expert cache, CPU worker, prefill, CPU expert kernels, mostly headers and comments). From here on the reference source is not opened while writing code: the summary above and our measurements are the only inputs, and any new question about the reference is answered by running it or profiling it (`rocprofv3`, `bench` output), not by reading it.
3. **Measure first, then change one thing.** Each step starts with a profile of our path on this machine and keeps only changes that move the benchmark (alternating paired runs, as in the pool sweep).
4. **Not bit-identical is acceptable only where the existing tests already allow it** (CPU-side summation order, as the CPU pool). Everything else keeps the oracle tests.

## Targets (same machine, same file, same harness conditions)
- Decode at 8k: 60 tok/s or more on the standard `strata bench --url` run (reference 66-75).
- Prefill at 8k: 800 tok/s or more (reference 1,033 on real text).
- Within the 13.5 GB VRAM cap and the existing parity/quality gates (qc, freshbench v1, fresh2 not worse than the current engine).

## Plan (each item a small commit, spec first)
0. Baseline and profile: `rocprofv3` of decode and 8k prefill on our path, with the reference's profile as the comparison (kernel names and call counts). Counters built (`cpu_pool_counts`, S08-R014 note). Done: CPU pool k sweep and `expert_adapt_every` sweep (cheap levers).
1. Decode (built as `spin_pool.rs`: +3.5-4.4%, bit-equal; the profile then showed the CPU job already at the DRAM ceiling, so the miss count is the lever, see the research note): replace the rayon per-layer job with a persistent spin-wait worker and a mailbox in pinned memory; let the CPU take every host-resident expert of a layer in parallel with the device's own experts; drop the per-layer sync.
2. Expert cache policy: adaptation interval, separate long-term profile that excludes prompt routing.
3. Prefill: bigger chunks (needs a prompt attention that does not allocate context-sized scratch), grouped expert GEMMs by expert, staging pipeline with copy/compute overlap, adaptive CPU share.
4. Re-measure, re-run quality gates, full `scripts/ci.sh`.

## Alternatives considered
- Adopt their code or build on their crate: ruled out by the license terms and by our spec/test-first structure.
- Stop at the CPU pool as it is: it gives +5-10% and leaves a 1.9x / 5-7x gap.

## What would invalidate this
- Profiling shows the gap comes from something outside these ideas (clocks, the kernels themselves, the KV format); then the plan changes to match the measurement.
- The reference's numbers do not reproduce on a repeat or with real prompts at depth.
- The user changes the license position.

## Status of the targets (measured, `strata bench --url`, 8k, RX 9070 XT)
- Prefill >= 800 tok/s: **met**, 888 tok/s (min 838, max 888 over a back-to-back set; run-to-run drift is ~5-10%), from 245. Levers: 2048-row chunks, four-row and decode-once (`Split<13|14>`) grouped kernels, gfx12 int8 WMMA grouped Q5_K/Q6_K kernel (1e-7 relative difference, so greedy text can differ from the first near-tie token: a tolerance gate, not a hash).
- Decode >= 60 tok/s: **not met**, ~53 tok/s late builds (41-47 before; see the research note section "decode launch work": wave-per-row Q4_K/Q5_K/Q6_K expert kernels, one publish launch, no copy launches, one combine+join+gate launch; all bit-identical). The decode is ~1,900 dependent launches per token on a GPU that is 100% busy at 3.3 GHz; the policy/hit-rate, mid-request adaptation, device-side split and second-stream shared-expert experiments gave nothing (research note, "ADR 0051 step 2/3 follow-ups"). Open: a faster expert gate/up kernel (loses CPU-order bit-exactness), fewer launches, HIP graphs.
- Quality gates after the WMMA change: `qc` passes (492 tokens, finish stop, cache 5632 MiB); freshbench v1/fresh2 **not re-run**. `scripts/ci.sh`: exit 0.

- Late update: decode ~55 tok/s on `strata bench --url` (same-day reference measured 71-79 on this machine; see the research note section "the reference profiled with rocprofv3"). Launch count per token is now at par (1,385 vs 1,300); the remaining gap is kernel time (3.5 ms per token) and a 1.3 us larger gap per launch. **ADR 0051's decode target (60) is still not met; parity with the reference's measured 71-79 is further away.**
- Quality gates on the final build (`rs_bench.py`, int8 KV, cache 5632): `qc` pass, freshbench v1 **7/7**, fresh2 **23/25** (earlier seeded range 23.3-24.0 at T=1.0/0.6, so inside the noise; one run, not a variance study). `scripts/ci.sh` exit 0. Open: decode 55 vs the 60 target.
- Final-build gates (`scripts/ci.sh` exit 0, 2,044 + 790 tests; `rs_bench.py`, int8 KV, cache 4,608 MiB, `expert_adapt_every=32`): `qc` pass, freshbench v1 **7/7**, fresh2 **24/25**. Decode is still below 60: about 48 tok/s at this cache with the desktop holding ~4.7 GB of VRAM (about 55 earlier at 1.5 GB); the same-day reference measured 71-79. **The decode target is not met.**
- Session end: **status unchanged, decode target (60) NOT met.** Best same-state decode ~50-51 tok/s (cache 5,632 MiB, `expert_adapt_every=32`, desktop using ~2.5 GB VRAM; ~55 earlier at 1.5 GB); the reference measured 78.6 tok/s in the same state with fewer experts on the card. Prefill met (864-913 vs 800). Last committed: pinned logits readback (+1 to +3 tok/s, unmeasured beyond two pairs). The gates (qc, fresh 7/7, fresh2 24/25, `scripts/ci.sh` exit 0) were run on the build before the pinned-readback commit; they were not re-run on the final commit (bit-identical change, `cpu_pool_hip` passes). Clean-room: the user explicitly lifted the rule for reading the reference's docs and code (designs recorded in words in the research note).
-** (build `23ff913a`, S19-R140): the decode target (60) is met, and decode is within ~5 tok/s of the reference on the like-for-like harness.** The harness is `ai-docs/research/qwen4-parity-harness/lflP.sh`, with the conditions in its README. The reference runs `bench --gpu --backend hip --pp 8192 --tg 200 --reps 3 --kv q8 --vram-margin 2800 --mtp 0 --ctx 16384` on a real 8,192-token document. Our server runs three streamed requests of 8,377 tokens on the same text: int8 KV, expert cache 6,144 MiB, `expert_adapt_every = 32`, the learned profile persisted with `expert_profile_save`. Two alternated rounds, idle card:

  | | Reference decode | Our decode (three requests) | Our mean | Gap |
  |---|---|---|---|---|
  | Round 1 | 75.8 (75.0-76.6) | 70.4 / 72.2 / 69.9 | 70.8 | 5.0 |
  | Round 2 | 75.7 (75.2-76.4) | 71.3 / 72.3 / 70.1 | 71.2 | 4.5 |

  Overall: our mean 71.0 against 75.75, a **gap of 4.7 tok/s**. The same harness gave a gap of about 5.8 at `b1972d3e` (R138) and 4.9 at R139.

  **Prefill is near parity but not at it.** The reference's three-rep means are 1,711 and 1,704 tok/s (reps 1,517-1,809).
  - Our settled requests (the second and third) reach 1,743-1,776, within about 2% of the reference's best rep.
  - Our first request is 1,231-1,274: TTFT 6.6-6.8 s against 4.7-4.8 settled, about 17% below the reference's first rep.
  - Our three-request mean is about 1,590, 7% behind.

  The first-request gap is pinned host allocation, which is slow while the page cache is full. It is an open item.

  Conditions the result depends on:
  - **The profile must persist** (`device.expert_profile_save`). The reference persists its profile by default; without ours, every run starts from the synthesized ranking.
  - **Reply bits depend on placement.** The CPU pool's CPU-order sums make the reply depend on which experts are host-resident, and the persisted profile changes between requests, so first and third replies differ between runs. A/B arms compare same-text pairs under a frozen profile; every change of the day kept the arms' hashes.
  - **Host state drifts during the day.** Arms alternate.

  The day's levers, all bit-identical with test or probe evidence, in the S19 spec and the research note:
  - the delta-rule and combine-norm load schedules, and the attention softmax f64 sum (R130-R132);
  - parallel PLE row reads;
  - the routed Q6_K down and the Q4_K/Q5_K gate/up load schedules (R134-R136);
  - learned placement over a cold-start base (S08-R013);
  - the router, its selection and the publish in one launch, with the shared gate scalar riding on it (R137-R138);
  - the selection rounds without scratch or `ds_bpermute`, and one write-back per publish (R139);
  - wave reductions as DPP moves (R140).

  Gates on this build (`23ff913a` code; `rs_bench.py`, int8 KV, dense 3,072 MiB, cache 6,144 MiB; label `gates`; lowest free VRAM 2,492 MiB): `qc` passes (492 tokens, finish stop); freshbench v1 coding 5/5 on all five tasks, reasoning 2/2 (7/7). fresh2 **23/25**; `unique_suffixes` and `ring_sums` fail, both finishing with stop. The earlier runs were 23/25 and 24/25, and the seeded range is 23.3-24.0: within noise, one run, not a variance study. `scripts/ci.sh` exits 0 at the close-out commit: 373 s, 2,065 + 792 tests. Three policy tests failed first, all fixed in that commit. `STRATA_ROUTE_PUB` (R137) was not in the env registry. `expf_tests.rs` (R128) was not on the unsafe allowlist. The eprintln scan read `#[cfg(test)] mod x;` files as library code.
-** evening (builds `87fecad8`..`aee76b5b`, S19-R141..R148): decode gap 4.1 tok/s at the same expert cache, 1.6 at a cache that still uses less of the card than the reference.** The open points of the entry above were worked through; every kept change is bit-identical (the S19 spec entries hold the tests, probes and per-step numbers).
  - On the frozen-profile harness (`ab.sh` arms, same reply hashes as R140), decode went from 70.1 to about 75.5 tok/s. The steps: the inject projection beside the hc down (R141, +2.2); spare pinned host slots at load and the GDN out projection on a Q8_1 row from the delta launch (R142, R143, +0.5 together); the routed Q6_K gate/up pair (R144, +0.25); the routed tails' last `ds_bpermute` as DPP (R145, ~0); small-K matvecs with every warp busy (R146, +1.9); the hc up quantising its own input (R147, +0.2..0.4). R148 (the 512-block grid padding on the multi-column launches) gave nothing in the server.
  - First-request TTFT: 5.7 -> 5.5 s (R142). The "pinned chunk allocation 4.0 s" logged at request 0 was mostly the preload's own chunks (the counters were not reset after load; they are now); with R142 the first request allocates 0.01 s. The remaining ~0.7 s first-request gap against warm requests is not allocation (unmeasured).
  - Like-for-like (`lflP.sh`, two alternated rounds, idle card). The reference measured higher today than at noon (78-79 against 75.8):

    | Our expert cache | Reference decode | Our decode (three requests a round) | Our mean | Gap | Lowest free VRAM, reference / ours |
    |---|---|---|---|---|---|
    | 6,144 MiB (`cfgP.toml`) | 78.1, 79.0 | 73.5 / 76.8 / 73.2, 73.4 / 77.0 / 72.6 | 74.4 | ~4.1 | 2,746 / 4,022 MiB |
    | 7,168 MiB (`cfgP7.toml`) | 78.4, 79.4 | 77.5 / 78.8 / 76.1, 77.5 / 79.0 / 74.9 | 77.3 | ~1.6 | 2,746 / 2,990 MiB |

    At 7,168 MiB we still leave ~244 MiB more of the card free than the reference does (dense 3,072 + cache 7,168 = 10,240 MiB, inside the 13.5 GB cap and above the 1,100 MiB floor), so this is a like-for-like footprint, not extra memory. The cache, not a kernel, takes the gap from ~4.1 to ~1.6: same-text pairs (requests 2 and 3, frozen profile) gained +1.1 to +3.4 tok/s from it. `lflP.sh` restores the frozen profile once, so its second round runs on the first round's saved profile and its first and third replies can differ between rounds (as in the noon figure). No shipped default changed: the cache size is a per-deployment setting, and the long-prompt behaviour at 7,168 is unmeasured.
  - Warm prefill at 7,168: 1,797-1,822 tok/s against the reference's 1,843-1,848 means (within ~2-3%); our first request 1,517-1,524.
  - Tried and not kept: the Q6_K contiguous-load down (decode +0.3..0.6, warm prefill ~1% slower; research note), the 512-block padding on the routed Q6_K down's 2-D grid (no change), a 32-slot spare reserve (no gain over 8).
  - Gates on `aee76b5b` (`rs_bench.py`, int8 KV, dense 3,072 MiB, cache 6,144 MiB as at noon; label `gates`; lowest free VRAM 2,845 MiB): `qc` passes (492 tokens, finish stop), freshbench v1 **7/7**, fresh2 **23/25** (the same two tasks as at noon, `unique_suffixes` and `ring_sums`, both finishing with stop). The harness `gates.sh` now names the `fresh2` phase (the noon run had added it by hand). `scripts/ci.sh` exits 0 (452 s, 2,860 tests) after one test-code lint fix.
  - Open: the ~1.6 tok/s decode gap (the CPU-pool join wait is still ~16 launches a token at ~30 us, at the DRAM ceiling); the first request's remaining ~0.7 s; prefill's last 2-3%.
- (observed, not closed): with the ADR 0056 G2 warm-up (governed loads only, the default with a placement), the
  first request's lazy GEMM scratch and kernel code loading moved into the load: on `cfgP7` its TTFT was 4.70 s against
  4.77 / 4.67 for the next two (5.75 s on the same machine an hour earlier without the warm-up). One run each, page cache
  state not controlled; the load is ~2.3 s longer.
- (2026-12-26) The parity above is with version 1.5.2. The reference is at 1.9.0 since, and publishes 91.8 tok/s decode and 2,494 tok/s prefill at 4K
  for the smaller UD-Q4_K_XL on this card, without MTP. Not run here, so parity with it is not claimed. Its user documentation, pull-request
  texts and issues were read for these numbers, no source and no diff (`research/rx-9070-engine-comparison.md`). Point 2 of the decision stays as it is.
