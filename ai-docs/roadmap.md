# Roadmap (plan, with status as then)

**Status header:** the plan below was written when nothing existed. Most of it is now done: Stage A is drafted (not formally accepted), Stage B and most of Stage C are in the repo, and milestones M0-M2 are substantially met. Each stage carries a `Status:` line. The original plan text is kept as written, so the record of what was intended stays intact. Current state and the open list are in [README.md](README.md#current-state). **Retirement of 2026-12-31 (ADR 0061):** the GPU paths are CPU + Vulkan only; the old HIP and wgpu backends named in this historical plan were deleted.

Supersedes the earlier draft per ADR 0003: no desktop app, no dependency on the upstream engine at runtime, any MoE model in scope.
Every area goes through the three gates in [process.md](process.md). Phases are about *which area is in which gate*.

## Stage A: Specification (now)
Produce and review S01..S17 in [specs/README.md](specs/README.md). Suggested order:
1. S01 GGUF/quants, S02 tokenizer, S03 chat template (small, bit-exact, unblock early tests)
2. S04 forward pass (the critical-path research item), S05 sampling, S11 numerics policy
3. S06 speculation, S07 KV/state, S08 expert offload, S09 prefill, S10 conversation cache
4. S12 server API, S13 config, S15 observability, S14 CLI, S16 packs/catalog, S17 multi-arch
Exit: all non-deferred specs `accepted`; oracle capture tooling designed (what to record, how, provenance).

*Status:* all specs S01-S17d exist (plus the S12a-S12h sub-specs). None is formally `accepted`; most are `drafted`. The spec-coverage check reported 319 of 327 requirement IDs with tests then (current figure in [README.md](README.md#current-state)). Oracle capture tooling exists (`tools/oracle/`, see its README). Exit criterion not met: no spec has been reviewed and accepted.

## Stage B: Tests
Cargo workspace skeleton; `scripts/ci.sh`; `xtask spec-coverage` (`cargo run -q -p xtask -- spec-coverage`); `testdata/` with oracle-captured vectors; failing tests per requirement.
Order follows Stage A: bit-exact units first, then engine parity tests (tiny/synthetic model first), then server conformance
(ported from upstream `serve/test_*.py`), then CLI tests.

*Status:* done in practice. The workspace exists; `scripts/ci.sh` (fmt, clippy `-D warnings`, tests, spec coverage) is green; `testdata/` holds oracle and fixture vectors with provenance. Notes: the spec-coverage tool is `cargo run -q -p xtask -- spec-coverage`; there is no `scripts/spec-coverage` file (it lives in `xtask`, called from `scripts/ci.sh`). Server conformance is not a full port of upstream's Python suite: `S12-test-ledger.md` groups upstream test names, and the Rust tests cite requirement IDs. Whether every test was seen failing first (process.md, Gate 2) is not recorded per requirement.

## Stage C: Implementation (suggested crate order, subject to specs)
1. `strata-gguf`, `strata-tok`, `strata-template`
2. `strata-engine` + `strata-backend-cpu` (reference, parity with oracle on Swift IQ2_XS, slow)
3. `strata-server` against an `Engine` trait (mock first, then the real engine)
4. `strata-backend-hip` (kernel-language ADR), offload/expert cache, speculation, caches
5. `strata-cli`
6. Additional MoE architectures (S17)

*Status, per item:*
1. Done: `strata-gguf`, `strata-tok`, `strata-template` (all implemented and tested).
2. Done in part: the reference CPU engine is in `strata-engine`, with no separate `strata-backend-cpu` crate. Parity with llama.cpp is verified for `qwen35moe` and `qwen4exp` on the real files (the Swift IQ2_XS pack runs end to end, very slowly, about 0.9 decode tok/s, dominated by paging because the pack does not fit in RAM).
3. Done: `strata-server` with `Engine` trait, `MockEngine` and the real `CpuEngine`.
4. Not started: `strata-backend-hip` (no kernel-language ADR accepted). Done in part: prompt-lookup speculation; MTP draft layer (no speed gain on the real pack); prefix cache. Not done: expert cache / offload, which is S08 planner only and not wired.
5. Done in part: `strata-cli` has serve, launch, doctor, models, connect, config. No TUI. *(the `strata monitor` TUI exists, S14-R016..R018; `strata mcp` too, S22.)*
6. Done for three architectures on synthetic fixtures (`qwen3moe`, `qwen2moe`, `mixtral`); `qwen2moe` has an open Q8_0 float-order deviation (S17c-U12). Dense `llama` is refused.

*Original status of this step (kept):* no GPU path is a backend. The `strata-gpu` spike (ADR 0009) is not part of the roadmap's implementation order.

## Update

 statuses: the GPU path grew from the spike into an optional layer-split engine behind the
server's `Engine` trait (`--device cpu|gpu|auto`: chunked and tiled prefill S19-R106..R108, device QSA
S19-R110..R113, device lookup speculation S19-R114..R116, prefix reuse by rollback and saved sessions
S19-R101/R105, slot files R103/R104; the real-file runs are done under the 6 GB cap: Qwen3-30B-A3B at K=14
and the Swift pack at K=6, parity over the 5e-2 cap but inside the CPU noise floor, all device paths bit-exact). The opt-in sampled
speculation modes were completed for the MTP drafter (S06-R020 coupled drafting, S06-R021 q-list probabilistic
acceptance) and the draft-head report was wired (S17-R006: a `qwen4exp` model carrying `mtp.*` is its own draft
source). The upstream `STRATA_*` inventory closed O2 (S13-R012), the terminal monitor was built (S14-R016..R018),
and the conversation-cache retention and checkpoint kinds landed (S10-R010/R011). Current state and the open
list stay canonical in [README.md](README.md#current-state).

## Update

: the HIP backend exists (`strata-hip`, ADR 0019; all five architectures on gfx1201, a layer split with the CPU, and the S19 feature set: prefix reuse, slot files, lookup and MTP speculation, a KV residency window, expert offload, token-batched prefill); the wgpu device expert cache and adaptive tier (ADR 0018, S08-R013/R016 built) and, on HIP, per-expert placement with a swap pass at request starts (ADR 0021 stages 1-4; stage 5, in-place `/v1/vram` resize, is not built). Also built: the `qwen2moe` Q8_0 CPU reference is bit-identical to llama.cpp (S17c-U12), Q2_K/Q3_K and every shipped architecture have real-file evidence, logging and metrics (S23, ADR 0020), `strata bench|tune|update` (S14-R019..R026), the MTP draft-vocab assets and subset head (S16-R007), and the S17 `LayerPlan` drives every architecture's layer loops. Not done and not planned here: vision (S18, no projector file), most of the 522 upstream `STRATA_*` names, which are inventoried and reported but not honoured (S13-R012). Most HIP and expert-placement evidence is synthetic; the real-file numbers are in the README "Current state" and the ADRs. The README stays canonical.

## Update

A memory-utilisation audit of every path was done and its first Bonsai (HIP, Vulkan) and qwen3moe (HIP) items worked; results, the open list and the measured DRAM ceiling are in `research/memory-utilization-audit.md` and the README "Current state". No roadmap milestone changed.

## Risks
- S04 is derived from ~100k lines of undocumented kernels; if the paper/code are insufficient, differential black-box probing against the oracle is the fallback.
- 64 GB pack vs 50 GB RAM budget: CPU reference engine needs mmap/streaming and may be impractically slow; small-arch fixtures needed for fast loops.
- No Rust-only GPU kernel path proven (ADR 0002 spike).

*Status:* the first risk materialised as stated: the Swift pack (68 GB) is larger than RAM (62 GB) and decode is about 0.9 tok/s on the reference engine. The third risk is partly addressed by the `strata-gpu` spike, which covers matvec and the delta-net step only; whether WGSL counts as non-Rust code under ADR 0002 is open for the maintainer.

## Update (ADR 0004/0005)
Milestones: M0 synthetic + shared blocks; M1 `qwen35moe` real model on CPU + server + minimal `launch`; M2 `qwen4exp` (HC, QSA, PLE, MTP) incl. the Swift pack; M3 HIP backend + offload + speculation + caches; M4 more MoE archs + CLI niceties. Oracles: llama.cpp fork (CPU build in scratch) first, upstream service second (ADR 0005). Stage A status: all specs S01-S17 drafted (some shallow); next is a review pass, then Stage B (workspace, oracle tooling, fixtures, failing tests for M0/M1 requirements).

*Status, per milestone:*
- M0 (synthetic + shared blocks): done.
- M1 (`qwen35moe` on CPU, server, minimal `launch`): done. Real Qwen3.6-35B-A3B verified against llama.cpp.
- M2 (`qwen4exp` incl. the Swift pack): mostly done. HC, PLE, QSA verified; MTP implemented (output-identical, not faster). Swift pack runs, slowly (about 0.9 decode tok/s on this machine).
- M3 (HIP backend, offload, speculation, caches): **reached on the optional device paths (see "Update "); the line below is the status.** Then: no HIP backend; no expert offload; speculation and caches partly done on CPU (updated: device lookup speculation and the opt-in coupled/probabilistic MTP modes are built, S19-R114..R116 and S06-R020/R021; the conversation-cache retention and checkpoint kinds are built, S10-R010/R011; the wgpu device path is an optional engine, not HIP). The three M3 MoE architectures (`qwen3moe`, `qwen2moe`, `mixtral`) were implemented as M3 items in the specs and are done on synthetic fixtures.
- M4 (more MoE archs, CLI niceties): partly done (the M3 architectures above; no adaptive expert tier). The `strata monitor` TUI was built (S14-R016..R018).

Stage A exit (accepted specs) is still open; see the specs table in [specs/README.md](specs/README.md).
