# Process: spec -> tests -> code

1. **Spec** (`specs/`): behaviour, edge cases, tolerances and requirement IDs (`**S04-R012**`, one testable statement
   each). Unverified statements are marked. If code needs behaviour the spec lacks, the spec changes first.
2. **Tests**: each requirement ID is to have a test tagged `// covers S04-R012`, seen failing before the code. Expected values
   come from llama.cpp, the reference kernels or a hand-checkable construction, with provenance next to the vector.
   `cargo run -q -p xtask -- spec-coverage` prints tested and defined counts per spec (it names only tags for unknown IDs). A requirement the code does not meet says
   "**Not met:**"; retired or superseded entries are written without bold, so they are not counted.
3. **Code**: until the tests pass; `scripts/ci.sh` is the gate.

## Numerics

Bit-exact: tokenizer, chat template, dequantisation, quant block layouts, seeded sampler, wire formats. Tolerance-based
where operation order differs (device matmul): greedy top-1 equality plus a bounded logit error against the oracle (S11).

## Oracle rules

llama.cpp is built CPU-only by `tools/oracle/`; record the commit with every captured vector. The upstream checkout at
`/var/lib/strata/strata` is read-only.
