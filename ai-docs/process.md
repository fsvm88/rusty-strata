# Process: spec -> tests -> code

Three gates, in order. A later gate may not start for an area until the earlier one is accepted for that area.

## Gate 1: Spec (`ai-docs/specs/Sxx-name.md`)
Written from upstream source/docs/papers/GGUF files **and** observed oracle behavior. Each spec contains:
purpose; sources studied (file:line / URL / commit); behavior (formulas, layouts, state machines, wire formats);
edge cases and error behavior; numerical tolerance policy; **requirement IDs** (`S04-R012`, one testable statement each);
test-vector plan (how the oracle/upstream produces expected values); open questions; status.
Status values: `not-started | surveyed | drafted | reviewed | accepted`. Accepted = every requirement is testable and
every open question is resolved or explicitly deferred. Unverified statements are tagged `[UNVERIFIED]`.

## Gate 2: Tests (`crates/*/tests`, `testdata/`)
Every requirement ID maps to >=1 test (`// covers S04-R012`). Expected values come from the oracle or from a hand-checkable
construction, with provenance recorded next to the vector (command, upstream commit, pack hash). Tests are written and
seen **failing for the right reason** before implementation. A spec-coverage check (`cargo run -q -p xtask -- spec-coverage`) lists requirement IDs with no test.

## Gate 3: Code
Implement until tests pass; `cargo fmt`, `clippy -D warnings`, `cargo test` (single `scripts/ci.sh`). No behavior without a
requirement: if code needs behavior the spec lacks, update the spec first.

## Numerics policy (draft, to confirm in S11)
Bit-exact for: tokenizer, chat template, dequant, quant-block layouts, sampler with fixed seed, protocol/wire formats.
Tolerance-based for: GPU/CPU matmul order effects. Parity metric for the engine: top-1 token equality under greedy decoding
over a corpus plus bounded logit error vs oracle. Tolerances to be set from measured oracle self-variance (CPU vs GPU, run vs run).

## Oracle rules
Upstream (`/var/lib/strata/strata`, service `strata.service`) is read-only reference. Capturing outputs is fine; never
modify it. Record upstream commit/engine version with every captured vector. Prefer small models (strata-eval baseline GGUFs)
for fast loops where the arch allows.
