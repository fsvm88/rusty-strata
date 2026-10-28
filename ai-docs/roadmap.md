# Roadmap (plan only; nothing started)

Supersedes the earlier draft per ADR 0003: no desktop app, no dependency on the upstream engine at runtime, any MoE model in scope.
Every area goes through the three gates in [process.md](process.md). Phases are about *which area is in which gate*.

## Stage A: Specification (now)
Produce and review S01..S17 in [specs/README.md](specs/README.md). Suggested order:
1. S01 GGUF/quants, S02 tokenizer, S03 chat template (small, bit-exact, unblock early tests)
2. S04 forward pass (the critical-path research item), S05 sampling, S11 numerics policy
3. S06 speculation, S07 KV/state, S08 expert offload, S09 prefill, S10 conversation cache
4. S12 server API, S13 config, S15 observability, S14 CLI, S16 packs/catalog, S17 multi-arch
Exit: all non-deferred specs `accepted`; oracle capture tooling designed (what to record, how, provenance).

## Stage B: Tests
Cargo workspace skeleton; `scripts/ci.sh`; `scripts/spec-coverage`; `testdata/` with oracle-captured vectors; failing tests per requirement.
Order follows Stage A: bit-exact units first, then engine parity tests (tiny/synthetic model first), then server conformance
(ported from upstream `serve/test_*.py`), then CLI tests.

## Stage C: Implementation (suggested crate order, subject to specs)
1. `strata-gguf`, `strata-tok`, `strata-template`
2. `strata-engine` + `strata-backend-cpu` (reference, parity with oracle on Swift IQ2_XS, slow)
3. `strata-server` against an `Engine` trait (mock first, then the real engine)
4. `strata-backend-hip` (kernel-language ADR), offload/expert cache, speculation, caches
5. `strata-cli`
6. Additional MoE architectures (S17)

## Risks
- S04 is derived from ~100k lines of undocumented kernels; if the paper/code are insufficient, differential black-box probing against the oracle is the fallback.
- 64 GB pack vs 50 GB RAM budget: CPU reference engine needs mmap/streaming and may be impractically slow; small-arch fixtures needed for fast loops.
- No Rust-only GPU kernel path proven (ADR 0002 spike).

## Update (ADR 0004/0005)
Milestones: M0 synthetic + shared blocks; M1 `qwen35moe` real model on CPU + server + minimal `launch`; M2 `qwen4exp` (HC, QSA, PLE, MTP) incl. the Swift pack; M3 HIP backend + offload + speculation + caches; M4 more MoE archs + CLI niceties. Oracles: llama.cpp fork (CPU build in scratch) first, upstream service second (ADR 0005). Stage A status: all specs S01-S17 drafted (some shallow); next is a review pass, then Stage B (workspace, oracle tooling, fixtures, failing tests for M0/M1 requirements).
