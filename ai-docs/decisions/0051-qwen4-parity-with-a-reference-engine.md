# ADR 0051: Qwen4 decode and prefill parity with a reference engine, clean-room

Status: accepted; the targets were met on the HIP engine, which is retired (ADR 0061). The clean-room rule is live.

## Context
RustingStrata (RustingStudio) ran Qwen4-35B-A3B about twice as fast at decode and 5x at prefill on the same card. Its
licence puts substantial copied portions under its own terms, which conflicts with this MIT-derived tree.

## Decision
1. **No code is copied, transcribed or translated.** Ideas, data-flow designs and measured behaviour are the input; every
   line is written here from our own specs and tests. The user later allowed reading its documentation and code to record
   designs in words; no code crosses.
2. Measure first, then change one thing; alternate paired runs.
3. Output that is not bit-identical is accepted only where tests already allow it.

Plan steps cited elsewhere: **step 1** a persistent spinning CPU worker for routed misses (`strata-engine/src/spin_pool.rs`,
used by the Vulkan Qwen4 CPU-miss path); **step 2** expert cache policy, with prompt routing kept out of the long-term
ranking; **step 3** larger prefill chunks with experts grouped by expert.

## Alternatives
Adopting their code or crate (licence, and our spec-first structure); stopping at the CPU pool.

## Consequences
Targets were 60 tok/s decode and 800 tok/s prefill at 8k; both were met on HIP. Vulkan figures are in
`research/vulkan-engines.md`; a comparison with later reference versions was not run
(`research/rx-9070-engine-comparison.md`). The harness is `research/qwen4-parity-harness/`.
