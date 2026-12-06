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
