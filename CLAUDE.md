# rusty-strata

Pure-Rust reimplementation of https://github.com/Niko1221/Strata (MIT), a local LLM engine + server + CLI + app.
Solo personal/research repo. Global defaults in `~/.claude/CLAUDE.md` apply (ai-docs convention, Rust CI, small commits).

- **Retirement of 2026-12-31** (ADR 0061, queue item 19): `strata-hip` and `strata-gpu` were deleted, with the `hip`
  and `gpu` Cargo features, `--device hip|gpu`, `xtask hip-layout`, the HIP/WGSL layout checks and their test support.
  The GPU paths are **CPU + Vulkan only**. The CPU engine, `strata-reference` and the activation-analysis tools stay.
  DSpark, the two lost experiments and the old device paths of `deepseek4`/`deepseek41` were already removed in the
  clean-up of 2026-12-27.
- **Refactoring of 2026-12-27** (ADR 0059, `refactor-survey.md` section 13): one checked tensor reader (`GgufSet::view`)
  and one key reader (`strata-engine/src/keys.rs`) behind the loaders; new loaders use them, and `tests/load_golden.rs`
  records what each file does with every key and tensor damaged.
- **Helper survey of 2026-12-27** (`refactor-survey.md` section 14): rules that were written several times live in
  device-free modules (`strata-vulkan/src/plan.rs`, `strata-engine/src/{indexer,ngram,le_bytes}.rs`, and the
  per-engine helpers in `strata-vulkan/src/{offload,qwen4,qwen4_host_cache}.rs`); extend those instead of adding inline
  conditions. The HIP-only helper modules named in that survey were retired with `strata-hip`.
- **State:** a working CPU reference engine, server and CLI; the architecture list and real-file evidence are in
  `ai-docs/README.md`. OpenAI Chat, Anthropic Messages and Responses APIs, MCP client and server, web app, logging and
  metrics, `strata bench|tune|update|monitor`. Spec coverage: `cargo run -q -p xtask -- spec-coverage` (current figures
  in `ai-docs/README.md`). 10 crates + `xtask` (`strata-reference` is the pure kernel oracle); the Cargo workspace has
  `strata-gguf`, `strata-tok`, `strata-engine`, `strata-reference`, `strata-template`, `strata-cli`, `strata-server`,
  `strata-config`, `strata-vulkan` and `strata-testkit`.
  - Native Vulkan engine (ADR 0047, ADR 0061, `strata-vulkan`, feature `vulkan`, `--device vulkan`): the sole GPU
    backend. It covers `qwen4exp`, `nemochonk`'s Q8_0 matvec offload and expert store under the CPU engine,
    `qwen35moe`/dense `qwen35`, `qwen3moe`/dense `qwen3`, `qwen2moe`, `mixtral`, `gpt-oss`, `deepseek2`/`deepseek32`,
    `deepseek4`/`deepseek41`, `gemma4`, `nemotron_h_moe`, `lfm2moe`, `granitehybrid` and `bailingmoe3`. Qwen4 supports
    f32/f16/int8/q4_0/k8v4 KV, host LRU, expert slot pool, VRAM governor, adaptive/profile passes and MTP; the other
    families use f32 KV in their first Vulkan engine. Kernels are rust-gpu Rust plus the named GLSL exceptions in ADR
    0061. Evidence, speed and open limits are in `ai-docs/research/vulkan-port-queue.md` and the per-port notes.
  - Device selection (ADR 0026 stage 3, ADR 0061): the Vulkan device engine runs the shared request path
    (`strata-server/src/device_seq.rs`, `DeviceSeq` + `run_request`). `--device auto` tries Vulkan, then the CPU engine,
    and logs why it skipped Vulkan (S19-R117); for `nemochonk` that retry happens at every load (S27-R011).
  - Model files for real runs are under `/var/lib/strata/Strata-data/models/`: `bonsai25/`, `nemochonk-nano-q4/`,
    `qwen4-35b-a3b/` (UD-Q4_K_M, UD-Q5_K_XL, UD-Q6_K), plus families fetched during the Vulkan port (`deepseek32`,
    `deepseek4`, `deepseek41`, `dsv2-lite`, `gemma4-26b`, `gpt-oss-20b`, `granite-4-tiny`, `lfm2-8b`, `ling-3-tiny`,
    `nemotron-3-nano`, `qwen2moe-1.5`, `qwen3-4b`, `qwen35-9b`, `qwen35-35b`, `qwen3moe-30b`, and the Mixtral / Qwen1.5
    files). Some packs are larger than the 16 GB card; per-item real-file evidence and open limits are in
    `ai-docs/research/vulkan-port-queue.md` and the per-port notes.
  - Real-file device runs use a VRAM cap, 13.5 GB for model and KV since 2026-12-04 (12 GB before; label figures with
    it), and `nemochonk` the governor's reserve instead. Many non-real-file families are synthetic-only; the honesty
    rule below applies.
  - Qwen4 storage tiers (Q1-Q5, `ai-docs/research/qwen4exp-ssd-queue.md`): PLE streaming is on by default
    (`STRATA_PLE_STREAM=0` disables; the row cache defaults to 0), and `qwen4exp` per-expert placements keep cold
    experts in the GGUF on SSD behind a default-on pinned host LRU (`STRATA_HOST_EXPERT_CACHE`, soft 65% of `MemTotal`,
    hard 85% only below an 80% host hit rate, 2048 MiB reserve). Measured on Swift IQ2_XS at 64k Q8: load ~10 s,
    11-14 cold / 17.4-19.6 warm decode tok/s, ~20-21 GB system RAM in use; `STRATA_HOST_EXPERT_CACHE=0` restores the
    pinned path. Details and numbers: `ai-docs/research/qwen4exp-ssd-queue.md`.
  - CPU-engine evidence: `arch.rs` and the per-family modules; real-file oracles where files remain (`tests/moe_real*`
    etc. under `strata-vulkan`, and the ignored real-file suite in `scripts/real-files.sh`). `deepseek4`/`deepseek41`
    never had a real file here; their Vulkan path is a host-stateful matvec offload. Not built: vision (S18, out of
    scope for now, ADR 0023); upstream `STRATA_*` switches beyond the registry in `strata-config/src/env.rs`
    (`strata env --upstream` lists all 522 with their class, S13-R012).
  - DSpark (ADR 0027, S25), a block drafter for `deepseek4`, was built, measured slower on this disk-bound machine and
    removed on 2026-12-27. The cargo-fuzz targets are in `fuzz/` (nightly + libFuzzer, local; not in CI):
    `gguf_parse`, `tokenizer_vocab`, `quant_blocks`.
  - VRAM governor (ADR 0056): the Vulkan `qwen4exp` expert cache is sized and settled to `device.vram_reserve_mib`
    (default 1,024) kept free for other programs; on by default with a per-expert placement (`expert_cache_mib` is then
    a ceiling, `device.vram_governor = false` opts out). `POST /v1/vram` sets the reserve and a 2 s between-requests
    sampler runs it (the HIP in-request guard of `qwen4exp` was not ported, S19-R159); G5 measured in part (ADR status). `nemochonk`'s expert store (Vulkan,
    S27-R018/R025) has its own guard: on by default, sized to the free memory less the reserve and 512 MiB,
    `expert_cache_mib = 0` turns it off, and its memory goes back inside a request too.
  - Qwen4-35B-A3B on Vulkan (ADR 0051, `ai-docs/research/qwen4-vulkan-port.md`): exact CPU-order production decode and
    production full-cache device-id fallback are placement-invariant; chunk prefill, narrow/non-indexed shapes and an
    explicit CPU pool keep the fast kernels. Real paired-prompt harness: Vulkan TTFT 4.74-4.92 s, decode 63.2-90.4
    tok/s; 64k direct f32 prefill 411.7 tok/s. Keep reply bits unless a test or
    measurement justifies a change, and update the research note.
  - Hardening passes 3-11, NaN hardening and earlier gates: historical detail and numbers are in
    `ai-docs/history.md` and `.claude/session-state.md`; the old HIP/wgpu paths they mention are retired. The
    latest gate and open items are in `.claude/session-state.md`.
  - Read `ai-docs/README.md` first; resume from `.claude/session-state.md`.
- Upstream reference checkout (read-only, older source-install revision): `/var/lib/strata/strata`. Do not edit it.
  `strata.service` on testbox runs **this repo's** installed binary (`/usr/local/bin/strata`, release `74b4b9c0` on Vulkan since 2026-12-31;
  the last HIP binary kept as `strata.bak-2026-12-31`) serving Qwen4-35B-A3B UD-Q5_K_XL (config `/etc/strata/strata.toml`, copy and
  rationale in local-setup `arch-node1/systemd/strata.toml` and local-setup ADR 0009; VRAM reserve 500 MiB). Do not
  stop/restart it for experiments: free the card with `scripts/unload.sh` (it reloads on the next request).
  local-setup's stock `vram_watchdog.sh` kills every process named `strata`, the service included: use a copy that kills
  only the harness's port.
- Honesty rule: mark every stub/untested/unmeasured claim as such in the docs.
- Upstream is MIT: keep attribution and the LICENSE notice when porting code or kernels.

## Working rules (set by the user)

1. **Docs before everything else.** Read `ai-docs/README.md` and the relevant ADR/spec before touching code; for new work, write or update the spec/ADR first.
2. **Tests before code.** Write the failing test (or oracle/parity check) first, then the implementation.
3. **Review before commit.** Review every diff before committing, in this order: (a) correctness, (b) performance, (c) memory usage.
4. **Docs after implementation.** Once the code is done, update the docs (ADR, spec, `architecture.md`, README index, session state) to match what was actually built and measured; mark anything unmeasured or untested.
5. **Haiku sub-agents** where feasible and where they save tokens (search, read-through, mechanical edits, log digging). Review their output; don't accept their claims unverified. This covers Claude sub-agents only; opencode/local-model delegation still needs the user's explicit permission per the global rules.
6. **Scoped tests while implementing.** Run only the tests that cover the code path you are changing (`cargo test -p <crate> <filter>`; GPU tests serial per the VRAM rules). Run full `scripts/ci.sh` before a commit or when a feature is done, as appropriate.
