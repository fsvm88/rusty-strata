# 0027 - DSpark speculative decoding for `deepseek4` (CPU engine)

Status: accepted (user: "Go ahead", after being told it is a new subsystem, needs an ~8 GB drafter file and a new draft architecture). Research:
[research/dspark.md](../research/dspark.md). Spec: [S25](../specs/S25-dspark.md).

## Decision

1. Build the DSpark drafter for the `deepseek4` architecture (DeepSeek-V4-Flash 0731) in `strata-engine`, as a `Drafter` the existing `decode` loop
   verifies. Opt-in: `--dspark PATH` (and the config key), off by default. CPU engine only in this ADR.
2. Reuse the `deepseek4` layer code for the drafter's three blocks (they are V4 layers with no compression) instead of a second implementation. The
   block attention (non-causal over an injected context window) is the only new graph piece; the Markov head, the confidence head and the tap/`fc`
   path are new and small.
3. Correctness never depends on the drafter: the verify loop keeps a draft only when plain decoding would have produced it (S06-R001). So the port is
   checked for *structure* by synthetic tests (shapes, tap equality, text equal with and without drafts) and for *fidelity* by the acceptance rate on
   the real file, which has published values to compare with. No bit-exact oracle against llama.cpp is claimed; none is available locally.
4. `deepseek41` is not covered: no drafter for it exists. Device engines (wgpu, HIP) are not covered: the drafter needs the target's taps and the CPU
   engine is where `deepseek4` runs fast enough to measure.

## Why

- The target is bandwidth-bound here (3.4 tok/s decode on V4-Flash, 155 GB in 62 GB of RAM). A verify pass over several tokens reads the shared
  weights once; published results on other machines are +40-70%. Whether it holds on this CPU is unknown and is measured (S25-R009), not assumed.
- Drafts cost time, never output, so the risk is bounded: the worst outcome is a feature that is slower and left off.

## Alternatives considered

- **Not building it.** The default if the measurement says no; the build is staged so each stage can stop (S25 stage list).
- **Calling llama.cpp.** Breaks ADR 0002 (pure Rust) and is not available here.
- **MTP instead.** The 0731 checkpoint ships no MTP head (PR #25784); only the DSpark head exists.
- **A separate drafter implementation (not reusing `deepseek4`'s layers).** More code and a second place for HC, MoE and the output projection to drift.

## Invalidated if

- The real-file acceptance rate is far below the published range after the unverified choices in the research note are varied, or the batched
  verify pass costs more than it saves on this CPU: then it stays off by default with the numbers recorded, or is removed.
- DeepSeek ships an MTP head or a different draft interface for the next V4: the loader and the tap list would change.

## Outcome

Built (S25 R001-R008) and measured (R009). **The drafter works and is not a gain on this machine**: acceptance 40-90% (the published range is 0.46-0.76), text byte-identical to plain decoding on the real file, but decode is 20-45% slower with 2 drafts and 2-6x slower with 5, because the target is a disk-bound MoE where a verify window reads several times the expert bytes of a plain step (measured on the real file: 2.19x the distinct experts per layer for a 3-token window, 3.54x for 6; numbers and caveats in S25). It stays opt-in and off by default, so the cost of having built it is the code (about 600 lines in `strata-engine`, a trait method and the engine wiring) and nothing for anyone who does not pass `--dspark`.
What would change this: the whole target in RAM (this ADR's "Invalidated if" names it), or a faster verify path for MoE windows (grouping tokens by expert is what `ffn_chunk` already does; the I/O is the limit here). A removal would take the module `deepseek4/dspark.rs`, `forward_batch_taps`, the `SeqLm` taps method, `with_dspark` and the CLI/config key; nothing else depends on them.

