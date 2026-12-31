# 0026 - One host layer over two device backends (`strata-gpu` and `strata-hip` stay separate crates)

Status: accepted (user: "I agree, lets produce the ADR for option 3. I'll code it separately afterwards"). **Stages 1 and 2 are built, stage 3 (request path) and stage 4 (`auto` tries HIP first) are built, each with the deviations recorded under its heading.** It closes the open decision of `research/refactor-survey.md` section 5 (cluster H); the facts behind it are recorded there.

**Superseded in part by ADR 0061 (2026-12-31).** The two old backend crates are retired; what survives of this
decision is the shared host layer (`strata-server/src/device_seq.rs`, `DeviceSeq` + `run_request`, and `strata-testkit`'s
neutral fixtures) now used by the single Vulkan device backend. Stage 4's `auto` order no longer has HIP or wgpu: it
tries Vulkan, then the CPU engine.

## Decision

1. `strata-gpu` (wgpu/WGSL) and `strata-hip` (HIP/ROCm) stay two crates with their own kernels and their own per-architecture drivers. They are not merged into one crate and they do not get a common kernel trait.
2. What they share is lifted out of them, in four stages. Each stage is its own commit (or short run of commits) behind the gate below, and each can stop there without leaving the tree half-done.

### Stage 1: neutral test fixtures (no behaviour change)

- The synthetic GGUF writers `strata-gpu/tests/common/{fixture,qwen35,qwen4}.rs` and the helpers they need (`Rng`, `kquant_rows`, `q8_0_rows`) move to `crates/strata-engine/tests/common/device/`, next to the engine fixture writers whose tensor layouts they follow. They keep being included by `#[path]`, as today; no new crate.
- The writers take `strata_gguf::GgmlType` instead of `strata_gpu::WeightKind`. `WeightKind` stays a wgpu-private type; the HIP tests that name it (`common/mod.rs`, `exact_kernels_hip.rs`, `rows_hip.rs`, `expert_table_hip.rs`, `expert_place_hip.rs`) switch to `GgmlType`.
- Result to check: `strata-hip` has no dev-dependency on `strata-gpu`, and `strata-server`'s dev-dependency on it is needed only by the `gpu_*` tests.

**Stage 1 built.** The writers (`fixture.rs`, `qwen35.rs`, `qwen4.rs`) and one `Rng` (now with `below`) and `kquant_rows(GgmlType, ..)` are `crates/strata-engine/tests/common/device/`; `strata-gpu`'s test `common` includes them by `#[path]` and re-exports them (its `kquant_rows` is a thin `WeightKind` wrapper). Four private copies of `kquant_rows` and three of the xorshift `Rng` in the HIP tests are gone, and the `(GgmlType, WeightKind)` pairs in `exact_kernels_hip.rs`/`rows_hip.rs` are `GgmlType` only. `strata-hip` has no dev-dependency on `strata-gpu` any more; `strata-server` keeps it for the `gpu_*` tests only (`hip_backed.rs` and `hip_expert_tier.rs` use the neutral module). Gate: `scripts/ci.sh` exit 0; `cargo nextest list --workspace` identical before and after (1460 lines); `spec-coverage` output identical; the default-feature list before/after for the device-feature build was not captured (a baseline build ran out of disk quota), but the 621-test device run passes. Synthetic only: the touched tests use fixtures, no real model.

### Stage 2: shared small types (no behaviour change)

- `ExpertStats` (`hits`, `misses`, `read_bytes`; field for field the same in both crates today) is defined once in `strata-engine` and re-exported by both device crates.
- Nothing else moves in this stage. `Split`, `Placement`, the plans and the error enums differ in content between the backends and stay where they are until stage 3 shows which of them the shared engine needs.

**Stage 2 built.** `ExpertStats` is defined once in `strata-engine/src/expert_plan.rs`; `strata-gpu` and `strata-hip` re-export it (`pub use`), so every existing path still works. Gate: `scripts/ci.sh` exit 0, `nextest list --workspace` and spec-coverage identical. No behaviour change.

**Stage 3 read, (before any code; not started).** Reading both `generate` bodies (`gpu.rs` 909-1285, `hip.rs` 1529-1860) found differences in the request path itself, not only at the hook points named above:

| Where | wgpu (`gpu.rs`) | HIP (`hip.rs`) |
|---|---|---|
| Prefill driver | dense only: one `prefill_prefix` call up to `n-1`, skipped when `req.pin` is set; recurrent one token at a time | every model, in `PREFILL_PIECE` pieces that stop at the pin and at the last token; cancel checked between pieces |
| Drafting gate | `staged_expert_cache()` disables lookup drafts | no such check |
| Context | no pre-check, no `ContextFull` mapping | `ContextFull` pre-check and mapping of "context" errors |
| Truncate failure | reset only on `SequenceFailed`, other errors returned | reset on any error |
| Failed state | none beyond `SequenceFailed` | `failed` set on a `load_slot` error, checked before the end snapshot and after an `Ok` decode (`run.err`) |
| Adapt pass | after `load()`, inside the lock | before `load()` |
| Recurrent restore | no reset before `load_snapshot` | reset, then `load_slot` |
| Ownership | `Mutex<Option<Live>>` | `Arc<Loaded>` with a per-sequence mutex, `begin_request` scope held across the request |

Each row either becomes a backend branch inside the shared request path (the "Invalidated if" condition above) or is unified, which changes behaviour of one backend (the stage gate says none). **Stage 3 is therefore not started and waits for a user decision** (stop after stages 1-2; converge the behaviour first in small per-backend commits; or extract only what is already identical).

**Stage 3 converge step, (user: "Converge first").** Three small commits on the wgpu engine (`gpu.rs`) align it to HIP's request path; HIP is unchanged:
1. A prompt that fills the context is refused with `ContextFull` before any state is touched (test `a_prompt_over_the_context_is_refused_before_it_touches_the_sequence`).
2. A failed rollback (`truncate_to`) of the dense engine resets the sequence for any error, not only `SequenceFailed`; a rollback that failed after the last draft window fails the request instead of being dropped; the end-of-request snapshot of a recurrent engine is skipped when the sequence is failed. **Not injected by a test** (the wgpu engines have no fault hook): checked only by the existing suite.
3. Dense prefill is chunked around a `strata_prefix` pin (chunk, pin token, chunk, last token) as HIP's loop does; a pin used to turn chunking off (per-token prompt). The existing pin test now runs this path.
Rows that need no behaviour change and become trait methods or hooks in the move: the drafting gate (`staged_expert_cache`), the prefill piece size (HIP 64, wgpu whole chunk), the adapt-pass ordering, the recurrent restore reset (the restore overwrites the state), and the ownership/locking shape.
Gate evidence: `scripts/ci.sh` exit 0; real Qwen3-30B-A3B-Q4_K_M, four greedy chat requests (a repeat, a prefix extension, an unrelated one) through `strata serve --device hip` and `--device auto` (32 of 48 layers on wgpu, 12 GB-class budget: card at 13190 MiB free, reserve 700 MiB), before (`6be7e18`) and after. HIP output unchanged in kind (HIP code untouched, not re-run). wgpu: the first two requests differ between two runs of the **same baseline binary** ("wants me to explain" against "wants an explanation", a near-tie on the wgpu real-file path, whose parity with the CPU is already outside the 5e-2 cap, S19-R079), the new binary reproduced the second baseline run byte for byte, and `cached_tokens` and token counts are equal in every request. So the wgpu real-file gate is "equals one of the baseline's observed outputs", not byte-for-byte determinism. Not run: a real recurrent (qwen35moe/qwen4exp) request sequence; the synthetic recurrent tests pass. Scripts and outputs: `target/baseline/` (not committed).

### Stage 3: one device-sequence trait and one server device engine

- A trait `DeviceSeq` in `strata-engine/src/device_seq.rs`, beside `SeqLm`. It describes one live sequence on a device model, as the server's two wrappers already use it:
  - `step(token) -> logits`; `prefill(tokens)` and `window(tokens) -> all rows`, both with a default body that loops over `step` (HIP overrides `prefill` with its chunked path, the dense wgpu engine overrides `window` with `window_logits`);
  - `step_residual(token)` returning `None`-like "unsupported" by default (`qwen4exp` only, for the MTP head);
  - `reset`, `history`, `position`, `is_failed`;
  - how a rollback works: `truncate_to(n)` for the attention-only models, or state bytes for the recurrent ones, told apart by one `rollback_kind()` (today `Live::is_recurrent` on wgpu and `LoadedModel::is_dense` on HIP);
  - `slot_bytes(logits)` and `load_slot(bytes) -> (ids, logits)`, bytes opaque to the caller (the HIP side keeps writing the CPU engine's `Slot` format with its model id, the wgpu side its own);
  - `kv_usage`, `take_phase_secs`, `take_expert_stats`, `device_layers`, `total_layers`, `arch`;
  - an associated `Error: std::error::Error` type.
- First implementors are the server's existing wrappers (`Live` plus its `&Gpu` in `gpu.rs`, `Seq` in `hip.rs`), so the device crates do not change in this stage. Two differences the adapters absorb: the wgpu engines own the token history and the dense one needs the `&Gpu` per call; the HIP models do not, so the server's `Seq` owns history and the failed flag.
- `strata-server` gets one generic engine (`DeviceEngine<B>`) holding what `GpuBackedEngine` and `HipEngine` both implement today: the `Engine` impl, prefix reuse (live rollback, strict-prefix continuation, best snapshot), the snapshot cache, MTP gating and the draft head source, the `Decoder` run with its `Position`/`Snapshot` checkpoint, slot save/restore, load/unload and the load record.
- What stays per backend, behind a second small trait the generic engine calls at fixed points (open, request start, request end, `resize_expert_cache`, `describe`, metrics extras):
  - wgpu: the leaked adapter, device loss and CPU replay, `retire_dense`, the expert cache and its profile saves;
  - HIP: `begin_request`/`RequestEnd`, route counts and their fold, per-expert placement (swap pass, in-place resize, placement report), the fault-injection hooks.
- `device.rs` keeps its two option checks (`attempt`, `hip_attempt`); the refusals differ by design.
- Later and optional: implement `DeviceSeq` directly on the model types so `Live` and `LoadedModel` become `Box<dyn DeviceSeq>`, as `148b164` did for the CPU engine with `SeqLm`. Only if the backend-specific calls can be reached without downcasting.

**Stage 3 built as the request path only, not as a generic `DeviceEngine<B>`.** What was built, and where it differs from the text above:
- `crates/strata-server/src/device_seq.rs` holds `trait DeviceSeq` (one live sequence on a device model: `step`, `prefill`/`prefill_piece`, `window`, `step_residual`, `truncate_to`, `slot_bytes`/`load_slot`, `last`/`set_last`, `history`, failure and phase/stat/KV reads, an associated `Error`) and `run_request` (prefix reuse, the MTP and lookup drafters, chunked prefill around a pin, the window `Decoder` with its checkpoint, the end-of-request session save), plus `check_request`, the snapshot constants and the `Decoder` impl. Each backend implements the trait for its own sequence type (`Seq` in `hip.rs`, `GpuSeq` in `gpu.rs`, which borrows the live engine and the adapter per request) and calls `run_request` from `generate`, around its own start-of-request work.
- **The trait is server-local, not in `strata-engine`.** Its error mapping (`engine_error`) targets server types (`EngineError`), so it cannot sit below the server. The optional follow-up (implement it on the model types) is unchanged in kind and would need that mapping split off first.
- **No generic `DeviceEngine<B>`.** The `Engine` impls (load, unload, locking, slot save/restore, the expert tier, device loss) were left in `gpu.rs` and `hip.rs`: their shapes differ (`Mutex<Option<Live>>` with a per-call adapter against `Arc<Loaded>` with a per-sequence mutex and a request scope) and sharing them would have needed a second hook trait wider than the "fixed points" above. This is the "extract only what is identical" option the stage 3 read named; the request algorithm, which was the duplicated part, now exists once. `GpuBackedEngine` also uses the shared `SnapshotCache` instead of its own copy.
- The size estimate above was wrong: `gpu.rs` + `hip.rs` went 3,539 -> 2,816 lines and `device_seq.rs` adds 642 (code and docs, without its tests), a net of about -80. The gain is one request algorithm instead of two, not fewer lines.
- Behaviour changes beyond the converge step (small, each on one backend): a recurrent wgpu engine with an empty live history now restores a saved session instead of starting over (HIP's rule); the wgpu draft rollback that failed used to panic (`expect`) and now fails the request as HIP's does; a failed recurrent restore on wgpu resets before the restore (the restore overwrites the state, as HIP's does); with MTP on, a `strata_prefix` pin saves no checkpoint on wgpu (the engine reuses nothing, so none was ever read; HIP never saved one); the MTP subset head is cached across requests on HIP too (a pure speed difference); a `prefill chunk` debug event now also appears on HIP.
- Tests: six unit tests of `run_request` over a mock sequence (`device_seq::tests`: rollback reuse, a failed rollback starting over, the recurrent prompt-end restore, a damaged session failing the request and the sequence, a pin splitting the prefill into a checkpoint a later request reuses, the request checks). They cover the rollback-failure and damaged-session branches that no device test could inject. The test list differs from before by these and the stage 4 tests only. `no_eprintln.rs` now looks for the `prefill`/`decode` spans in `device_seq.rs` (S23-R008).
- Gate (12 GB cap, one run at a time, `strata serve` with the four-request script of the converge step): real Qwen3-30B-A3B-Q4_K_M, `--device hip` (31 of 48 layers) byte-identical to the baseline of `6be7e18` (HIP code is unchanged by this stage), `--device auto` through wgpu before stage 4 (32 of 48 layers) byte-identical to the baseline's first run; the real Swift IQ2_XS `qwen4exp` pack (`--device hip`, 16 of 48 layers, the recurrent snapshot path: the repeat reused 68 cached tokens, as before) byte-identical to a run of the `6be7e18` binary, four requests each. Not re-run: the strata-hip logits against the CPU engine on 5 tokens (`strata-hip` is untouched; the server-level text and `cached_tokens` equal the baseline) and a wgpu recurrent real-file sequence. `scripts/ci.sh` exit 0.

### Stage 4: `--device auto` may choose HIP (the only behaviour change; own commit, own spec requirement)

- `auto` tries HIP when the binary is built with `hip` and a device opens, then wgpu, then the CPU engine, and reports the reason for each backend it skipped. `--device gpu` and `--device hip` keep meaning exactly one backend.
- Needs a new S19 requirement and tests for the order and the reported reasons before the code. Until then `auto` tries only wgpu (S24).

**Stage 4 built (S19-R117, written first, tests before the code).** `choose` for `auto` tries HIP, then wgpu, then the CPU engine. `Choice::Device` and `Choice::Cpu` carry `skipped: Vec<Skipped>` (backend and reason, in order); the CPU choice's `reason` stays the last backend's refusal, so the existing reason assertions held. `--device gpu`/`hip` never fall through. `Probe::Absent` now also makes the HIP step report `NoHipDevice` (after the option checks, as wgpu's does). `strata serve` logs each skipped backend at info. Evidence: `device_select.rs` (four new tests, run on every build), `hip_backed.rs` `auto_chooses_the_hip_engine_first_when_a_device_opens` (a card is needed; skips cleanly), real Qwen3-30B-A3B through `--device auto` (HIP, 31 of 48 layers, the four requests byte-identical to the `--device hip` baseline).
- **Decision taken here, not in the text above: `auto` skips HIP for `deepseek4` and `deepseek41`** (`Refusal::Policy`, naming S24-R010): their HIP path is a matvec offload that is slower than the CPU engine on the real V4-Flash file, and `auto` should not pick the slower engine. `--device hip` still ran them. Since 2026-12-27 they have no HIP path at all: HIP refuses them by name from the file header, `auto_hip` is gone.
- **Another order for `nemochonk`** (S27-R011, 2026-12-25; HIP before Vulkan since 2026-12-26, the user's decision): its device path is a matvec offload too, but a faster one than the CPU engine, so `auto` uses it: HIP, then Vulkan, then the CPU engine, tried again at every load. wgpu is not tried. **Amended 2026-12-29 (queue item 2):** the nemochonk HIP offload is retired; `auto` tries Vulkan, then the CPU engine.
- A visible change for users of `auto` on a build with `hip`: `gpt-oss`, `deepseek2` and `deepseek32` now run on the device (HIP) where `auto` used to fall back to the CPU engine, and config keys that mean different things per backend (`device.expert_cache_mib` and the `expert_*` tier keys) now reach the HIP meaning first. A model HIP refuses (no layer fits the budget, an unsupported tensor kind) still falls through to wgpu and then the CPU, with the reasons logged.
- Not run: `auto` on a real gpt-oss or DeepSeek file through the server (those are covered by the S24 engine-level real-file runs and the synthetic server tests).

## Why

- The two `src/` trees share no code: zero repeated 8-line windows across about 11.8k and 11.4k normalised lines (scan, survey section 5). A crate merge would be packaging only, and it would bring `build.rs`/`hipcc` and the HIP crate's `unsafe` allowance into a crate that has no `unsafe` today.
- A common kernel trait does not fit both. wgpu records a `Graph` and runs one submission and one readback per token; HIP calls one kernel at a time and may read on the host mid-token (host routing in ADR 0025). HIP's bit-identity with the CPU engine depends on kernels written in the CPU's arithmetic order, which WGSL f32 does not reproduce (ADR 0025 rejected WGSL for the new architectures for this reason). One set of drivers would mean rewriting one backend and re-earning every real-file result.
- The duplication that does exist is above the crates. `strata-server/src/gpu.rs` (1,474 lines) and `hip.rs` (2,055 lines) implement the same request algorithm twice in different words (40 lines repeat literally). A fix or feature at request level is written twice today, and `auto` cannot reach HIP.
- The test coupling already exists in the wrong direction: HIP tests include wgpu's fixture files by path and import a wgpu type.

## Expected effect (estimates, not measured)

- Stage 1 and 2: a few dozen lines; the gain is the dependency edge removed.
- Stage 3: on the order of 1,000 to 1,300 lines out of `gpu.rs` + `hip.rs`. This is a reading of the two files, not a measurement; record the real number in the survey when done.
- No speed change is expected or accepted: the trait sits at one call per token or per chunk.

## Gate (every stage)

- `scripts/ci.sh` exit 0; `cargo nextest list` and `cargo run -q -p xtask -- spec-coverage` identical before and after for stages 1-3 (stage 4 adds tests and a requirement, so it differs by exactly those).
- Stage 3 additionally, before and after, one at a time under the 12 GB VRAM cap:
  - HIP: real Qwen3-30B Q4_K_M split run, logits bit-identical to the CPU engine on 5 tokens and a 16-token greedy continuation equal, timing within noise (the check of `abd3b38`);
  - HIP recurrent: one real `qwen35moe` or `qwen4exp` request sequence through the server that reuses a prefix (the snapshot path);
  - wgpu: the same Qwen3-30B file through `--device gpu` or `auto`, greedy tokens equal before and after.
- Honest limits known in advance: the wgpu adaptive tier and the HIP profile and adaptive keys have synthetic evidence only, so stage 3 can only show they still pass the synthetic tests.

## Alternatives considered

- **One crate, two feature-gated modules.** Rejected: no code saved, worse build and `unsafe` scoping.
- **One kernel/backend trait with per-architecture drivers written once.** Rejected: see "Why"; the largest cost and it puts the HIP bit-identity evidence at risk.
- **Freeze or remove the wgpu path.** Not decided here. It is the only vendor-neutral device path and the only one `auto` uses; there is no like-for-like wgpu against HIP timing (the documented numbers are from different dates, budgets and splits). A same-file, same-budget run should come before that decision.
- **A `strata-testkit` crate for the fixtures.** Rejected for now: a new crate for three files; the `#[path]` includes already work.
- **Server-local trait instead of one in `strata-engine`.** Possible for the first step of stage 3 (the first implementors are server types). Chosen against because the optional follow-up (models implement it directly) needs the trait below both device crates, and `SeqLm` already sets that place.

## Invalidated if

- The wgpu path is frozen or removed: with one backend the trait and the generic engine are overhead; fold them back.
- Stage 3's generic engine needs backend checks inside the request path beyond the fixed hook points (a sign the two request algorithms differ more than this reading found). Stop after stages 1-2 and record why.
- A device backend gains several live sequences per model (batched serving): `DeviceSeq` assumes one.

## Follow-ups evaluated (after stages 1-4)

- **wgpu against HIP, same file, same budget, same day** (the measurement the "freeze or remove the wgpu path" alternative asked for): Qwen3-30B-A3B-Q4_K_M, `strata bench` 128 prompt / 32 generated, 3 reps, `--vram-budget-mib 12288`, alternating, twice. HIP (31 of 48 layers on the device): decode 29.4 and 30.0 tok/s, prefill 50.0 and 50.2. wgpu through `--device auto` on a build without `hip` (32 of 48 layers): decode 27.2 and 27.8, prefill 45.1 and 45.6. So HIP is about 8% faster on decode and 10% on prefill here, with one layer fewer on the device; both spend the same ~1.5 s in CPU layers and 0.53 s in the head. That is not a gap that argues for removing wgpu, which is the only vendor-neutral path. The decision is left as it was (keep both).
- **`DeviceSeq` implemented directly on the model types (`Box<dyn DeviceSeq>`): not done, and not worth doing as the code stands.** The condition in the plan was that the backend-specific calls can be reached without downcasting. They cannot: the expert tier (adaptive swap pass, route counts, placement report, in-place resize), device loss and CPU replay, `retire_dense` and the fault hooks are all reached on the concrete `Live` and `LoadedModel`, and the models live in crates that cannot name the server's `EngineError`. Doing it would mean a second trait for those calls plus an error type below the server, to save two enums that already have exhaustive matches. Revisit only if a third backend appears.

## Review follow-up

A `/code-review high` pass over this session's commits found eight things; six were fixed with tests, two were left: (1) with `--device auto` the `lifecycle.before_load` program could run twice (the HIP step ran it, failed, and the wgpu step ran it again): it now runs once
(`device_select.rs`, checked by breaking the fix); (2) `with_mtp` after `with_dspark` was not refused: it is now, in both orders; (3) a failed tap injection in the DSpark drafter was silent: it is counted (`DsparkDrafter::failures`) and logged as a warning; (4) the HIP gpt-oss split plan did not
count the down-bias bytes the device now holds: it does, with a test that pins the exact budget; (5) `bench` hid the skipped-backend list on an `auto` fallback: it now lists them; (6) `--dspark` with `--lookup-draft 0` bound a drafter that could never run: `serve` now ignores it with a warning.
Not changed, with reasons: binding the target a second time for the drafter (`Deepseek4::load` is an mmap view and measured 0.2 s in total, so a downcast API would buy nothing), and computing the drafter's full-vocabulary output matmul before the confidence cut (about 0.1 s per block against multi-second verify passes;
row-by-row logits would read the output matrix once per row).

