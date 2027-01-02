# ai-docs index

A working CPU reference engine, a Vulkan backend, a server and a CLI. Anything not marked as verified is not verified.
Open items live in one place: [../.claude/session-state.md](../.claude/session-state.md).

## Foundation

- [vision.md](vision.md): goals and non-goals
- [architecture.md](architecture.md): crates, engines, device selection, model loading
- [process.md](process.md): spec -> tests -> code, requirement IDs, numerics
- [glossary.md](glossary.md)
- [unsafe-allowlist.txt](unsafe-allowlist.txt): the only files that may contain `unsafe` (S11-R011)

## Specs

[specs/README.md](specs/README.md) lists every spec with its status. A requirement the code does not meet is marked
**Not met** in its spec; `cargo run -q -p xtask -- spec-coverage` counts the tested ones per spec. There is no S18 (vision
input, ADR 0023).

## Decisions (`decisions/`)

Retired entries are stubs: code and specs still cite their numbers.

**In force**

- Project: [0001](decisions/0001-scope-and-order.md) docs and oracle first, [0002](decisions/0002-purity-definition.md)
  what "pure Rust" means, [0003](decisions/0003-scope-update.md) scope, [0004](decisions/0004-milestones-and-cli-scope.md)
  model order and CLI, [0005](decisions/0005-test-oracles-and-fixtures.md) oracles and fixtures,
  [0024](decisions/0024-new-architectures-cpu-first-synthetic-oracle.md) new architectures CPU-first,
  [0048](decisions/0048-dependency-refresh.md) dependencies
- Models and loading: [0008](decisions/0008-mixtral-is-llama-with-experts.md) Mixtral,
  [0049](decisions/0049-qwen4-35b-a3b-loader.md) Qwen4-35B loader, [0057](decisions/0057-nemochonk-mistral-5-nano.md)
  `nemochonk`, [0059](decisions/0059-one-checked-tensor-view.md) one tensor view
- CPU: [0007](decisions/0007-scoped-unsafe-simd.md) AVX2,
  [0022](decisions/0022-cpu-decode-parallel-regions-and-thread-count.md) decode parallelism,
  [0039](decisions/0039-cpu-legacy-quant-simd-and-batched-forward-for-gemma4-and-nemotron.md) legacy quants
- Device: [0061](decisions/0061-vulkan-only-backend-and-rust-gpu-kernels.md) Vulkan only,
  [0062](decisions/0062-one-vulkan-engine-trait.md) one engine trait and one metrics struct,
  [0063](decisions/0063-one-memory-budget-rule-for-vram-and-ram.md) one memory budget rule and resizable expert pools,
  [0064](decisions/0064-one-submission-per-moe-layer.md) fewer submissions for routed layers,
  [0065](decisions/0065-dry-queue.md) queue for removing duplicated code,
  [0066](decisions/0066-every-vram-allocation-is-admitted.md) every VRAM allocation is admitted,
  [0067](decisions/0067-the-governor-keeps-the-card-from-running-out.md) the governor makes room and retries,
  [0068](decisions/0068-resident-kv-window.md) a resident KV window for the routed GQA engines,
  [0047](decisions/0047-native-vulkan-backend.md) the backend, [0015](decisions/0015-device-selection-and-server-engine.md)
  device selection, [0018](decisions/0018-expert-cache-on-the-device.md) and
  [0021](decisions/0021-hip-per-expert-placement.md) expert cache and slot pool,
  [0025](decisions/0025-device-paths-for-the-new-architectures.md) offload seam,
  [0026](decisions/0026-shared-host-layer-for-the-device-backends.md) shared request path,
  [0045](decisions/0045-bonsai-on-the-hip-engine.md) Bonsai, [0056](decisions/0056-vram-reserve-governor.md) VRAM
  governor, [0058](decisions/0058-nemochonk-on-hip.md) `nemochonk` offload
- Server, safety, quality: [0017](decisions/0017-embedded-web-app-assets.md) web assets,
  [0020](decisions/0020-logging-and-metrics.md) logging and metrics, [0023](decisions/0023-vision-s18-out-of-scope.md) no
  vision, [0040](decisions/0040-panic-policy-and-boundary-validation.md) panic policy,
  [0041](decisions/0041-input-validation-at-the-non-rust-boundaries.md) input validation,
  [0042](decisions/0042-non-finite-values-on-the-hip-path.md) non-finite values,
  [0044](decisions/0044-always-on-router-trace.md) router trace,
  [0050](decisions/0050-reasoning-effort-is-the-models-call.md) reasoning effort,
  [0051](decisions/0051-qwen4-parity-with-a-reference-engine.md) clean-room parity rule

**Retired, removed or superseded:** 0006, 0009-0014, 0016, 0019, 0027-0038, 0043, 0046, 0052-0055, 0060.

## Research (`research/`)

- [vulkan-engines.md](research/vulkan-engines.md): what each Vulkan engine covers, its evidence and limits
- [execution-plans.md](research/execution-plans.md): per-model budgets, target pseudocode, choke points, baselines and the
  work list
- [execution-audit-2027-01-01.md](research/execution-audit-2027-01-01.md): that analysis checked against the code, and
  the queue it produced
- [nemochonk-device-graph.md](research/nemochonk-device-graph.md): the design of `nemochonk`'s device graph and its stages;
  stages 1 to 5 run on the card; the whole-model graph (opt-in `STRATA_NEMOCHONK_GRAPH`) has the CPU's bits and about half the offload's speed
- [lessons.md](research/lessons.md): rules and negative results worth not repeating
- [shared-abstractions.md](research/shared-abstractions.md): shared structs and traits, partly built (its header says what)
- [qwen4-35b-a3b.md](research/qwen4-35b-a3b.md), [qwen4exp-ssd-queue.md](research/qwen4exp-ssd-queue.md),
  [qwen4-parity-harness/](research/qwen4-parity-harness/README.md): Qwen4 facts, storage tiers, old harness
- [nemochonk-freshbench-2026-12-24.md](research/nemochonk-freshbench-2026-12-24.md)
- [cpu-kernels.md](research/cpu-kernels.md), [ram-bandwidth.md](research/ram-bandwidth.md),
  [vram-reduction.md](research/vram-reduction.md), [moe-pruning.md](research/moe-pruning.md)
- [betelgeuse.md](research/betelgeuse.md), [rx-9070-engine-comparison.md](research/rx-9070-engine-comparison.md),
  [upstream-survey.md](research/upstream-survey.md), [downloaded-models.md](research/downloaded-models.md)

## Outside `ai-docs/`

[tools/](../tools/README.md) (table generators, GGUF inspection), [tools/oracle/](../tools/oracle/README.md) (llama.cpp
oracle), [testdata/](../testdata/) (fixtures, provenance next to them), [fuzz/](../fuzz/README.md) (local, not in CI),
`scripts/ci.sh` (the gate), `scripts/real-files.sh` (ignored real-file suite).
