# Refactor survey: duplication, modularity, and the safety net

Status: sections 1-6 are the first survey and its plan (measured on `e675320` unless marked *estimate*); sections 7-11 record what was done with it; section 12 is the fifth survey with its result, section 13 the refactoring after it, section 14 the latest survey, with a table of what is built.
Goal (user): shed as much code as possible, modularise, and only change code that a test suite covers and that was validated before and after.

## 1. Baseline (the safety net as it is)

Measured with `cargo llvm-cov nextest --workspace --features "gpu,strata-server/hip,strata-cli/hip"` (this machine: gfx1201 present, so the device tests really ran):

- 1521 tests passed, 104 skipped (the `#[ignore]` real-file tests), 144 s instrumented. `scripts/ci.sh` exit 0 (107 s). Spec coverage 554 of 564 ids (`xtask spec-coverage`).
- Line coverage of the whole workspace (src and tests): 89.0 % (55190 of 62002 instrumented lines), functions 86.1 %, regions 87.8 %.
- Per crate, `src/` only: gguf 97.5, tok 95.9, engine 94.7, template 90.3, config 90.8, server 89.9, gpu 89.2, hip 84.6, cli 79.7.
- Weakest files by uncovered lines: `strata-cli/src/main.rs` 59.9 % (771 lines), `strata-hip/src/model35.rs` 69.6 % (402), `strata-hip/src/moe.rs` 74.0 % (286), `strata-hip/src/qwen3moe.rs` 80.1 % (352), `strata-cli/src/mcp_server.rs` 79.8 %, `strata-server/src/hip.rs` 81.9 %, `strata-gpu/src/engine.rs` 83.5 %.
- Not in the number: the 104 real-file tests (need `STRATA_REAL_*` model paths, see `ai-docs/README.md`). They are the bit-identity evidence for the device paths and the llama.cpp oracles, so they are part of the gate (section 4) but were not run for this baseline.
- Coverage proves lines ran, not that the output is right. For the engines the real check is bit-identity (CPU vs device, and vs llama.cpp), which is what section 4 uses.

## 2. Size and duplication (clone finder: windows of 8-10 normalised lines)

Source 98 k lines in 147 files (tests ~90 k more). Lines inside a repeated window: 12 % exact, 22 % with identifiers and numbers normalised; tests 25 %. This is an upper bound on what can be removed, not a promise (a window match can be a necessary parallel structure). `cargo machete`: no unused dependencies.

Clusters, with the *estimate* of the achievable saving after the shared code is written (rough, from the share of repeated lines; to be re-measured per step):

| # | Cluster | Evidence | Estimated saving |
|---|---|---|---|
| A | CPU engines `mixtral.rs`, `qwen2moe.rs`, `qwen3moe.rs` (729/748/673 lines) | 66-81 % repeated, pairwise diffs about 390 lines each | ~900 lines: one parametrised routed-MoE transformer (hparams, norm/bias/shared-expert switches) with the three as configs |
| B | `deepseek4.rs` + `deepseek41.rs` (1681 + 2248) | 240 shared windows | ~500 lines |
| C | HIP `moe.rs`, `qwen3moe.rs`, `model35.rs`, `model4.rs` (1469/2429/1766/2431) | 41-74 % repeated; `moe.rs` vs `qwen3moe.rs` 429 shared windows | ~1500-2000 lines (layer loop, expert launch, upload helpers) |
| D | wgpu `ops.rs` (2663), `engine35.rs`/`engine4.rs`, `kquant.rs` | `ops.rs` 52 % normalised-repeated: per-op wrapper boilerplate | ~800 lines (macro or table for the wrappers) |
| E | `strata-hip/src/ffi.rs` (776) | 87 % normalised-repeated: the runtime-symbol wrappers | ~400 lines (macro; the unsafe allowlist, S11-R011, must be kept in step) |
| F | `strata-config/src/upstream_env.rs` (523) | 100 % table rows | data file plus a small loader, ~300 lines |
| G | Test fixtures: `strata-engine/tests/common/mod.rs`, per-arch `*_oracle.rs`, `strata-gpu/tests/common/*`, `hybrid35/4.rs`, `hip` expert tests | 25 % repeated | ~3000 lines, but only worth it after the code clusters, since the fixtures follow the code |
| H | Two device crates implementing the same architectures (`strata-gpu` 42 k and `strata-hip` 29 k lines including tests) | same per-arch drivers twice | the largest lever (could be the order of 10 k lines), and a **decision for the user**, not a mechanical step; see section 5 |

Modularity (size alone, no judgement of quality yet): `strata-server/src/lib.rs` 3154 lines, `strata-hip/src/lib.rs` 3053, `strata-cli/src/main.rs` 2752, `strata-gpu/src/ops.rs` 2663, `strata-hip/src/{qwen3moe,model4}.rs` ~2430 each, `strata-gpu/src/engine.rs` 2385, `strata-engine/src/deepseek41.rs` 2248, `strata-server/src/hip.rs` 2128. Splitting these into focused modules is low-risk (moves, no logic change) and is the first thing to do after the safety net is in place.

## 3. Order of work (each step: tests first, one commit, before/after check, CI green)

0. **Safety net**: raise coverage where the weak files are about to move (cli `main.rs`, hip `model35.rs`/`moe.rs`/`qwen3moe.rs`); record the golden outputs of section 4.
1. **Pure moves** (no logic change): split the big `lib.rs`/`main.rs` files. Gate: tests plus unchanged golden outputs, and `git diff -M --stat` shows moves only.
2. **Mechanical dedup** with a trivially checkable result: E (ffi macro), F (env table), D (ops wrappers).
3. **Engine dedup**: A, then B (CPU first: it is the reference, and its evidence is llama.cpp bit-identity).
4. **Device dedup**: C (HIP), checked by CPU-vs-device bit-identity on synthetic and real files.
5. **Test fixture dedup**: G, last.
6. H only on the user's decision.

## 4. Validation gate (the same before and after every step)

1. `scripts/ci.sh` exit 0, and the test count may only go down when a test was a true duplicate (say which).
2. `cargo llvm-cov` per-file coverage of the touched files does not drop (compare against the section 1 numbers).
3. Real-file golden outputs, one test at a time with `--exact`, 12 GB VRAM cap, `strata.service` untouched: for each architecture touched, the CPU-vs-llama.cpp oracle and the CPU-vs-device bit-identity test, whose current result is "0 logits differ, worst 0e0" (gpt-oss-20b: `gptoss_real_hip`, 5 tokens, re-run). Model files are in `/data/rusty-strata-models`.
4. Decode and prefill `strata bench` before and after for any hot path (a refactor must not be slower; this machine's numbers vary by about 30 % between days, so compare within one session).
5. Honesty: if a step cannot be covered, the step is not done; the doc says so.

## 5. Open decision: one device layer or two (cluster H)

Facts: `strata-gpu` (wgpu/WGSL) and `strata-hip` (HIP/ROCm) are separate optional crates with their own per-architecture drivers; the HIP crate is the newer and faster path on the only machine in use, and ADR 0025 (the new architectures) is HIP-only. Options: (a) keep both, share only the host-side logic through a common crate; (b) put a device trait in the engine and make both backends implement it; (c) freeze or remove the wgpu path. Each changes what the project claims to support, so it needs the user's call and an ADR. Not started.

**Investigated (read-only; decision in [ADR 0026](../decisions/0026-shared-host-layer-for-the-device-backends.md): option (a), not built).** Method: a fresh `codebase-memory-mcp` index (16,564 nodes) and a cross-tree clone scan (windows of 8 normalised lines, at least 160 characters).

| | `strata-gpu` (wgpu/WGSL) | `strata-hip` (HIP/ROCm) |
|---|---|---|
| Source | 24 `.rs` files, about 11.8k normalised lines, 77 WGSL shaders (4,666 lines) | 15 `.rs` files, about 11.4k normalised lines, `kernels.hip` (3,615 lines) |
| Execution | deferred: layers push steps into a `Graph`, one submission and one readback per token | immediate: one FFI kernel call per op on a `Hip` handle; the host may read mid-token |
| Numerics | f32 in WGSL, tolerance-bounded (real Qwen3-30B exceeds the 5e-2 cap; criterion (a)+(b)) | CPU arithmetic order, bit-identical to the CPU engine |
| Architectures | 5 (`qwen3moe`, `qwen2moe`, `mixtral`, `qwen35moe`, `qwen4exp`) | those 5 plus `deepseek2/32/4/41` and `gpt-oss` |
| Refuses or lacks | KV formats other than f32, rope scaling, `device.expert_profile` | not reachable from `--device auto` |
| Has alone | device-loss replay, `auto` fallback to the CPU engine | per-expert placement, in-place `/v1/vram` resize |

- Repeated windows between the two `src/` trees: **0**. Between the two test trees: 55 and 175 lines (the `common/mod.rs` helpers). Between either `src/` tree and `strata-engine/src`: 0 and 8 lines.
- `strata-server/src/gpu.rs` (1,474 lines) against `hip.rs` (2,055): 40 repeated lines, but the same request algorithm in both (prefix reuse, snapshot cache, MTP gating, adaptive expert tier, the `Decoder` run and its `Position`/`Snapshot` checkpoint). This is where the duplication is; the clone finder misses it because the wording differs (section 6).
- Existing coupling is test-only and points from HIP to wgpu: nine HIP test files include `strata-gpu/tests/common/{fixture,qwen35,qwen4}.rs` by `#[path]`, five name `strata_gpu::WeightKind`; hence the dev-dependency of `strata-hip` and `strata-server` on `strata-gpu`.
- `ExpertStats` is defined twice with the same three fields.
- Not available: a like-for-like wgpu against HIP timing. The documented real-file numbers are from different dates, budgets and splits and must not be compared.
- Consequence for the estimate in section 2, row H ("order of 10 k lines"): that figure assumed shared per-architecture drivers, which this investigation rules out. The reachable saving is in the server wrappers, estimated at 1,000 to 1,300 lines (a reading, not measured).

## 6. What this survey does not show

The clone finder is line-based, not semantic; it will miss two implementations of the same algorithm written differently, and it flags legitimate parallel structure. The savings are estimates until a step is done and measured. Coverage does not include the 104 real-file tests, so the real coverage of the device paths is higher than the number above.

## 7. Progress log (scope so far: everything except `strata-gpu` and `strata-hip`, which come after)

Each row is one commit; the gate was `scripts/ci.sh` exit 0 plus the check named. Haiku sub-agents did the edits, the reviewer (Claude) re-ran every gate itself before committing.

| Commit | Step | Result | Check |
|---|---|---|---|
| `c49a24a` | 0: tests for `strata-cli/src/main.rs` | 21 sandboxed tests, main.rs 59.9 % -> 76.3 % lines | 144 cli tests pass; no production change |
| `297096a` | 1: split `strata-cli/src/main.rs` | 2750 -> 419 lines in main.rs, 17 modules in `src/cmd/` | sorted-line proof: only 2 rustfmt re-wraps differ; `unsafe_policy` allowlist path updated |
| `d12ed99` | 1: split `strata-server/src/lib.rs` | 3154 -> 84 lines, 18 modules, public API unchanged | sorted-line proof: only rustfmt re-wraps and 3 doc links differ |
| `a85eb0d` | safety net for step 3 | `engine_golden` recorder + `testdata/golden/engine_cpu_real.txt`: SHA-256 of logits of qwen3moe, qwen2moe, mixtral on the real files (batched prefill, all rows, 4 greedy steps); deterministic across runs | n/a (it is the check) |
| `8b4e86f` | 3: cluster A | `mixtral.rs`/`qwen2moe.rs`/`qwen3moe.rs` share one generic `MoeModel` (`moe_lm.rs`); 2150 -> 1695 lines (net -455 in `strata-engine/src`) | 18 real-file hashes bit-identical; llama.cpp synthetic oracle fixtures and f64 reference tests unchanged |
| `8da0bb8` | 5: tests, `_reference` and `_real_oracle` trios | 1742 -> 1118 lines (`common/moe_trio.rs`) | test-name list (811) and spec coverage identical; mutation in `blocks.rs` fails all three archs |
| `c8af8f3` | 5: tests, `_oracle` and per-arch trios | 5261 -> 4634 lines (`moe_fixture`, `moe_engine`) | as above, plus SHA-256 of 80 fixture-builder outputs identical and numeric output identical |

Decisions and honest limits:
- **Step 2 (`upstream_env.rs`) skipped**: it is a generated, sorted list of 522 names with a drift test; moving it to a data file relocates the same lines and adds a parser. Not a code saving.
- **Cluster B (`deepseek4.rs` + `deepseek41.rs`) deferred**: almost every function differs (V4.1 adds engram, history, teacher-forced paths), the saving is estimated at a few hundred lines, and a real-file golden run needs the 145 GB and 217 GB files. Revisit with a golden recorder for those two.
- **Net lines so far** (source + tests, this scope): about -1700. The estimate in section 2 for cluster A was ~900 lines of source; the measured saving is 455 because most of the remaining code is arch-specific and doc comments were kept.
- **Not covered by the golden check**: decode paths with MTP/speculation and non-F32 KV formats on the real files (the synthetic tests cover them). The golden hashes cover default-config logits only.
- **Remaining in this scope**: the server test trio (`strata-server/tests/{mixtral,qwen2moe,qwen3moe}.rs`), `model.rs`/`model4.rs`, `deepseek2.rs`/`gptoss.rs`, `strata-server/tests/gpu_backed.rs` (device tests, so touch with `strata-gpu`). After that: `strata-gpu` and `strata-hip`.

## 8. Second pass (after a fresh index and clone scan of the whole tree)

Method: `codebase-memory-mcp` index (17,001 nodes), a stricter clone finder (8 normalised lines, windows of at least 120 characters: 6.8 % of source and 6.5 % of test lines repeated), byte-identical function bodies (138 groups, 2,740 removable lines, 615 in `src/`) and a name-count scan for definitions with no reference. Haiku sub-agents did the edits; the reviewer read each diff and re-ran the gate before each commit. Gate for every row: `scripts/ci.sh` exit 0 (1,460 default + 621 device tests) or the crate-level equivalent named, and for test changes an identical `cargo nextest list` (1,542 lines) and identical `xtask spec-coverage` output.

| Commit | What | Result | Check / limit |
|---|---|---|---|
| `af79b50` | `deepseek41.rs` shares `per_layer_f32`, `embed`, layer rope, rope tail, sinkhorn and `hc_post` with `deepseek4.rs` | one body each, but net only -17 lines (the methods sit on two different structs, so each side keeps a wrapper). `hc_tensors` and `out_proj_chunk` left: they use each file's private structs | synthetic tests only; the real-file oracles were **not** re-run |
| `2865599` | 18 functions with no caller removed (engine 2, gpu 6, cli 1, server 2, hip 7) | -291 lines | ci.sh |
| `5854de2` | `strata-hip/tests/common/` (new) | 11,811 -> 10,820 test lines | 122 passed, names identical |
| `be94fd7` | `strata-server/tests/common/` (new) | 21,468 -> 21,089 | ci.sh, names identical |
| `88d0d0a` | server per-arch test files share bodies (`common/arch.rs`, `common/hip.rs`) | 1,348 -> 988 | 477 passed with gpu+hip |
| `9084618` | engine llama.cpp oracle tests share `common/oracle.rs` | 20,602 -> 20,194 | 372 passed; bodies of ignored real-file tests not parametrised (cannot be run here) |
| `43c7779` | `strata-gpu/tests/common/shared.rs` (new) | 23,841 -> 23,555 | ci.sh; every merged constant checked to have one value; `hybrid35`/`hybrid4` test bodies left (they differ in types) |
| `148b164` | `SeqLm` trait (`strata-engine/src/seq_lm.rs`): the server CPU engine holds eight families as `Box<dyn SeqLm>` and `qwen4exp` on its own | `cpu.rs` 1,264 -> 1,095, +107 for the trait | ci.sh; per-arch generate and session tests run through the trait |
| `c014f00` | `strata-hip/src/shared_impl.rs`: identical method blocks defined once as macros (session state for `HipMoe`/`HipQwen3Moe`; expert stats, route counts and slots for the four MoE types; slot install, KV usage, `forward`, `prefill` where the bodies match) | `src` + kernels 20,856 -> 20,716 lines | ci.sh; 122 synthetic device tests; real Qwen3-30B Q4_K_M on HIP (15 of 48 layers, 5 tokens): worst relative 0e0, top-1 mismatches 0. Bodies that differ were left (qwen3moe `prefill`, model35 and model4 session methods) |
| `c0f95d7` | server `hip.rs` / `gpu.rs`: the eight methods in each whose arms are all the same expression go through `each_model!` / `each_live!` | 2,128 -> 2,080 and 1,494 -> 1,474 | ci.sh; methods with differing arms left as they are |
| `abd3b38` | HIP `qwen3moe` model folded into `strata-hip/src/moe.rs` as `MoeFamily::Qwen3` (user go-ahead): one `HipMoe` type, loader, `step` and `step_rows` for `qwen3moe`, `qwen2moe`, `mixtral`; the server's `LoadedModel::Qwen3` variant is gone. `qwen3moe.rs` keeps only `Mat`, `ChunkWork` and helpers and is renamed `mat.rs` (private module) in the next commit. The expert-bucketed chunk path stays `qwen3moe`-only (not run for the other two families). `plan_split` for `qwen3moe` now sums every `blk.<n>.*` tensor instead of a fixed list of twelve names | `moe.rs` + `qwen3moe.rs` (now `mat.rs`) 3,643 -> 2,705 lines; 21 files, +421 / -1,371 | ci.sh exit 0, test names identical, spec coverage 638/628. Real Qwen3-30B Q4_K_M before and after: same splits (15 of 48 under 6144 MiB, 26 of 48 under 10000 MiB); split 15 bit-identical to the CPU engine on 5 tokens; greedy continuation of 16 tokens equal at split 26; offload (2048 MiB of experts resident, bucketed prefill) last prompt row worst relative 0e0. Timing, one run each, within noise: split 26 prefill 32.1 -> 32.7 ms/token, decode 48.8 -> 48.4; offload prompt 14.8 -> 13.7, decode 52.1 -> 51.7. **Not re-run:** real `qwen2moe` / `mixtral` files on HIP (synthetic device tests only), `strata bench` through the server, the KV-window and per-expert placement real-file tests |
| ADR 0026 stage 3 | server `device_seq.rs`: `trait DeviceSeq` + `run_request` replace the two `generate` bodies and two `Run` decoders of `gpu.rs` and `hip.rs`; `GpuBackedEngine` uses the shared `SnapshotCache` | `gpu.rs` + `hip.rs` 3,539 -> 2,816, +642 for `device_seq.rs` (net about -80, not the 1,000-1,300 estimated: no generic engine was built) | ci.sh exit 0; real Qwen3-30B (hip, auto) and the Swift qwen4exp pack (hip) byte-identical to the pre-change binaries; six mock-sequence tests added; details in ADR 0026 |

Net of this pass (code and docs, `86c1293..c0f95d7`): 152 files changed, 3225 insertions(+), 6185 deletions(-).

Open after this pass:
- The seven HIP wrappers removed in `2865599` left no dead C code: their FFI functions are still called by the `_at` variants (checked: all 89 externs in `ffi.rs` have a Rust caller; three only from tests).
- **Not attempted, needs a decision or a stronger gate:** (the HIP `qwen3moe.rs` fold is done, see the last table row); making the single-row HIP wrappers call the `_rows` kernels (they are different GPU kernels, so it changes which kernel the validated decode path runs); WGSL `_t` shader variants; `tools/oracle` C sources (no automated check covers them).

## 10. Completion pass (user: "do the not done now")

The five open items of the third pass, in order, each gated before the next:

| Item | Result | Check |
|---|---|---|
| `scripts/real-files.sh` | the 52 `#[ignore]` real-file tests get a runner: `list`, refuses no model path, `REAL_FILES_STRICT=1` fails a skip | `list`/no-vars checked; the two DeepSeek goldens run through the same env-var convention |
| CPU metadata/validate + expert-row plumbing | `model_support::{reject_zero, check_head_kv, check_expert_used, check_rope_dim, check_positive}` in five loaders; `moe::{group_by_expert, gather_rows, scatter_rows, combine_slots}` in lfm2/nemotron/gptoss/deepseek2/4/41/gemma4 | 459 engine tests, the batch == token-by-token and hostile-metadata suites bit-identical |
| `strata-testkit` | the 2,881-line fixture module and submodules moved to a dev-only crate; 37 `#[path]` includes become one dependency; the `Engine` impls moved for the orphan rule | 1,812 tests; workspace check; panic-policy clippy; the config source scan skips the test-only crate |
| DeepSeek4/41 | `Hc` and the grouped output projection shared; `STRATA_GOLDEN_DEEPSEEK4/41` recorders added and the real 145/217 GB hashes committed | both real goldens ran (~25 s each); synthetic deepseek4/41 suites pass; a full struct/loader merge stays a design change |
| HIP split engines | `plain_forward_fn!`, `chunked_prefill_fn!`, `split_prefill_fn!` replace five copies of the forward/prefill wrappers | 179 HIP tests on the device; the `step`/`step_rows` mixer bodies remain per engine (a generic driver is a design pass) |

Net of this pass: the workspace line coverage is 90.52% (70,276/77,637) including the 4,748 testkit lines at 93.34%, or 90.33% without it — level with the 90.32% before the pass while the new code landed covered. `scripts/ci.sh` exit 0 (241 s). Commits: `9790d50`, `b95326d`, `8407188`, `a5fbfb3`, `2be5f98`, `9352357` (plus the first round's `ad541f9`..`d3cabbc`).

## 11. Fourth survey, 2026-12-27 (user: "we need to shrink a lot")

Method: fresh `codebase-memory-mcp` index; clone scan over 229,076 normalised lines (Rust, HIP/`.cu`, WGSL, GLSL, C, Python, shell, JS; `ggml/` and generated tables left out); name-count scans for unreferenced code and for what each removal would orphan. The crates, `xtask`, `fuzz`, `tools` and `scripts` hold about 339k lines, tests and fixtures in those directories included.

**Finding: deduplication cannot shrink the repo a lot.** Redundant copies are 9.5k lines exact (8-line windows) or 16.6k with identifiers normalised (10-line windows), an upper bound. Earlier passes saved well under their estimates (cluster A 455 of 900; ADR 0026 stage 3 about 80 of 1,000-1,300; pass-10 follow-up net 212). Large reductions have to come from removing features.

Removal candidates (all are the user's decision; none taken):

| Candidate | Lines (measured) | What goes with it |
|---|---|---|
| wgpu backend: `strata-gpu`, `strata-server/src/gpu.rs`, its tests | 52.9k (49.4k + 3.5k); 33 more lines orphaned outside | the only non-AMD device path for the MoE architectures (written for any Vulkan GPU, recorded runs on RADV only); device-loss replay. ADR 0026 "Follow-ups evaluated" has the same-file timing (Qwen3-30B Q4_K_M: HIP about 8% faster decode, 10% prefill; not repeated since) and kept both. `strata-vulkan` is no substitute: Bonsai and the `nemochonk` offload only, and it needs `VK_KHR_cooperative_matrix`, with 16x16 shapes and 32-lane subgroups fixed in the Bonsai kernels and no check of the device's shapes |
| DeepSeek V4/V4.1 family, with DSpark and the HIP offload wrapper | about 7.3k (7.0k in own files) | both architectures; 145/217 GB files, disk-bound here |
| of which DSpark alone | about 1.5k | slower than plain decoding here (S25-R009), off by default |
| of which `HipDeepseek4x` alone | about 450 | slower than the CPU engine (2.89 against 3.44 tok/s, ADR 0025); the rest of `offload.rs` serves `nemochonk` |
| Activation analysis: `actstat`, `actstat_tau`, `actdump` | 1.7k plus hooks in `model4.rs` and `kernels.hip` | the analysis behind `actstat-report.md`; `kld` is separate and stays |

Deduplication candidates (savings are *estimates*, already discounted): HIP wrapper boilerplate in `strata-hip/src/lib.rs` (270 functions in 7.3k non-test lines; the ADR 0041 checks must stay) 600-1,000; a generic driver for the five small HIP engines (4.6k lines, a design change) 800-1,200; the per-architecture HIP tests 350-450; Vulkan KV and fault tests about 400; `tools/oracle/oracle_trace*.c` about 400; server tests about 400; `nemotron_h`/`lfm2`/`granitehybrid` on the CPU about 300.

Checked and rejected: identical pairs inside `iq_kernels.cu` in the graph (one function indexed twice); testdata with no literal reference (names not checked against the loaders); the `*_host` runners (the kernel test harness); removing every bit-identical switch (many "0" arms are the reference side of a test).

### What was done with it (2026-12-27; user: "Keep wgpu for now, leave it there. Lets do the rest of cleaning and dead code")

Measured with `git show --shortstat` (docs included). In all 116 files, +2,853 / -9,469: **6,616 lines fewer**. `strata-gpu` was not touched, its own dead code included.

| Commit | Step | Lines |
|---|---|---|
| `7ef912b4` | functions without a caller, two unused dependencies | +32 / -53 (this section included) |
| `d00e30b0` | `STRATA_GDN_CHUNK`, `STRATA_HOST_EXPERT_PREFETCH` (measured, lost) | +15 / -431 |
| `25b1a013` | DSpark (ADR 0027) | +50 / -1,991 |
| `7d4a8e60` | HIP path of `deepseek4`/`deepseek41`; both stay on the CPU engine | +111 / -864 |
| `d7aa25f5` | tests of the five whole-model HIP engines | +313 / -861 |
| `3535e8d4` | Vulkan kernel tests | +184 / -487 |
| `b93de658` | HIP and Vulkan offload tests | +619 / -1,136 |
| `b3a81193` | CPU engine: a token is a chunk of one; one routing, expert sum and loader part for eight families | +1,038 / -2,622 |
| `9036d567` | HIP hybrid engines: planning, guards, slots, token passes; two planners only tests called | +503 / -1,036 |

Evidence for `b3a81193`: logits and state hashes of 142 configurations equal before and after. Not measured: speed on real files of the families it touches (no such file on this machine).

Left, on purpose:
- GPU kernel sources (`kernels.hip`, `iq_kernels.cu`, `native_mmvq.cu`; about 1,080 redundant lines): merging can change the generated code, so bits and speed would have to be measured again for each kernel.
- `tools/oracle/oracle_trace*.c` (about 400): no llama.cpp build here to check a rewrite against.
- One driver for the five small HIP engines, and the wrapper boilerplate in `strata-hip/src/lib.rs`: design changes, the user's decision.
- The activation-analysis tools (1.7k) and DeepSeek V4/V4.1 on the CPU: features, the user's decision.
- The rest of the scan is small pairs (most under 50 lines).

**Gate on `9036d567`**: every step of `scripts/ci.sh`, in two parallel lanes (425 s with a fresh lint build). All passed except one test of the device step, which then passed 3 full runs in a row
(`strata-cli` `mcp_server a_running_tool_call_does_not_block_ping`, timing under load, known; 10 of 10 alone). 2,405 default and 948 device tests. The first of those 3 runs failed another one,
`the_reserve_reaches_the_hip_expert_store` (370 MiB less free than the reserve, 128 allowed); the next two runs passed whole, and alone it passed 25 of 25 on the code before the clean-up and 25 of 25 after,
in turns. Its cause is not proven: the idle desktop alone moved the card's memory by 206 MiB within 20 s. `memory_taken_after_the_load_shrinks_the_store` (`strata-vulkan`) failed once the same way during the work,
and once in 25 runs on the old code. Real files, run afterwards on a binary built at `31c56a1e`: `scripts/real-files.sh nemochonk hip vulkan`, all equal on both. **Not run**: Bonsai and Qwen4-35B.

## 12. Fifth survey, 2026-12-27 (user: "identify opportunities for DRY and cleanup. We need to shrink a lot")

Survey only; no source changed. Section 11 stands: copies are 10.8k lines exact (8-line windows) and 16.3k normalised (12-line windows) of 230,738, so only removals shrink the repo much. New here:

**A. Unreachable HIP kernel code, about 2,550 lines** (`iq_kernels.cu` about 1,890, `native_mmvq.cu` about 470, `kernels.hip` about 190). Section 11 left the kernels alone because *merging* them changes generated code; this code has no caller.
Mostly the vendored grouped-expert path (`native_expert_grouped` and its S26/S27, LDS, fused and AMD variants), the packed Q6_K/Q8_0 forms and the interleaved kernels. Method: a walk by name from the functions `ffi.rs` declares, then the result stripped in a scratch copy and compiled with the flags of `build.rs` for gfx1201. The remaining device functions against the original's:

| File | Left | Gone | Difference |
|---|---|---|---|
| `kernels.hip` | 173 | 0 | none |
| `native_mmvq.cu` | 564 | 1 | none |
| `iq_kernels.cu` | 191 | 73 | offsets to constant tables only, except `mmvq_kernel<23>` (IQ4_XS), whose instructions changed; it runs only with `STRATA_OLD_IQ_MMVQ=1` |

Limits: compiled, not linked or run. The walk also took `native_mmvq_small_k_rows` and `native_mmvq_set_small_k_rows`, which `kernels.hip` calls: they stay. The scratch files are no patch (orphaned comments, empty `#if`); the edit is by hand, with a link, the device tests, an IQ4_XS check and the real files.

Found on the way: the kernels read `STRATA_*` switches that the registry does not list (`STRATA_TSUM`, `STRATA_EXPERT_V2`, `STRATA_Q6_PACKED`, `STRATA_MMVQ_WAVE`, `STRATA_MMQ_NF`, `STRATA_ATTN_V2` and others). The S13-R007 test scans `.rs` files only. Lines behind them outside the figure above: not measured.

**B. Architectures without a model file here.** The models folder holds Bonsai (`qwen35`), NemoChonk (`nemochonk`) and Qwen4-35B (`qwen4exp`); a search of `/data` and `/home/falcon`, stopped at 40 s each, found no other GGUF. Lines in files of their own (sources, tests, fixtures, oracle tools) and their builders in `strata-testkit`, measured:

| Group | Own files | Builders | Sum |
|---|---|---|---|
| `granitehybrid`, `lfm2moe`, `bailingmoe3`, `nemotron_h_moe`, `gemma4` | 8,686 | 721 | 9,407 |
| `deepseek4`, `deepseek41` (CPU only) | 5,265 | 431 | 5,696 |
| `deepseek2`, `deepseek32` | 4,961 | 285 | 5,246 |
| `gpt-oss` | 3,868 | 108 | 3,976 |
| all four | 22,780 | 1,545 | 24,325 |

On top, only if all four go (*estimate*): about 750 lines of tests in shared files, 830 of `Hip` methods and FFI, their kernels, and `mla.rs` (229, shared by `bailingmoe3` and `deepseek2`). `model.rs`, `slotfile.rs` and `seq_lm.rs` name these families, so it is not only deleting files. It narrows "any MoE" (ADR 0003, S17) and needs an ADR.
`qwen3moe`, `qwen2moe` and `mixtral` are not candidates: small, shared with `strata-gpu`, and the fixtures of the placement tests.

**C. Still open from section 11:** activation analysis (1.7k), one driver for the small HIP engines (moot if the first group of B goes), the `strata-hip/src/lib.rs` wrappers. `.claude/session-state.md` is 639 lines and 207 KB, against its purpose as a short resume journal.

Not counted as shrinking: repacking the generated tables (8.1k lines, one value per line) or minifying the JSON fixtures.

### What was done with it (2026-12-27; user: "Keep all models and their engines. I was more thinking about dead code")

**Decided:** B stays whole, and so do the activation-analysis tools. C's shared driver and wrapper rewrite are redesigns, not dead code: not done.

**A is done**: 3,517 lines fewer in the kernel directory (sources, headers, stub), more than the 2,550 above, because the survey only followed calls. Also gone:
- branches no build here compiles: CUDA (`!__HIPCC__`), `STRATA_HIP_GFX906` and `STRATA_Q6K_EXPERTS` (nothing defines the last two);
- branches behind state that only the removed functions could set: the packed Q8_0/Q6_K registries, `g_multi_exact`;
- nine weight types of `iq_mmvq` that `native_mmvq` sends to kernels of its own;
- `k_mla_attention` with its wrapper and declaration, which had no caller, not even a test.

| File | Before | After |
|---|---|---|
| `iq_kernels.cu` | 4,179 | 1,965 |
| `native_mmvq.cu` | 3,936 | 3,043 |
| `kernels.hip` | 11,896 | 11,586 |
| `iq_kernels.hpp`, `native_mmvq.hpp` | 292 | 193 |

**The remaining device code is the same**: every device function left (172 + 484 + 150) was disassembled before and after for gfx1201. The instructions are equal, except for the distances to constant tables in 47 and 105 of them.
The kernel that the survey saw change (`mmvq_kernel<23>`, IQ4_XS) is one of the nine types nothing sends there, so it went. hipcc reports no unused function or template in the three files.

**Rust side**: a scan for functions only tests call found 132 (1,089 lines, `strata-gpu` left out). A look at them found test seams, reference forms that the fast kernels are compared with, and parts that a requirement names: kept.

**Scripts**: `scripts/qwen4-bench.sh` and `scripts/paired-ab.sh` now default to the Qwen4-35B UD-Q5_K_XL file. The Swift names in `tools/oracle` and `tools/analysis` stay: they say what the committed fixtures and results were made from.

**Gate**: every step of `scripts/ci.sh`, run in parts: 2,405 default and 948 device tests, no failure, on the kernels before `k_mla_attention` went; after it (`5eab47a4`) the 404 tests of `strata-hip` and `xtask`, the lints and the single-feature builds.
Real files: `scripts/real-files.sh nemochonk hip vulkan` all equal at `5eab47a4`. Bonsai Q2_0 and Qwen4-35B UD-Q5_K_XL on HIP give the replies of `strata-r4`, a binary from before section 11 (two greedy prompts each, 160 tokens; run before `k_mla_attention` went).
Speed was not compared old against new.

**Still open:** 13 switches the kernels read are not in the registry (24 before).

## 13. Pure functions and one tensor reader (2026-12-27)

User: "focus now on refactoring: ideally I want to have more pure functions and have them properly unit-tested. And I guess the file-loading, reading at different quants etc, could be written once instead of 25x times once per engine." Design: ADR 0059, S01-R035.

**What was repeated.** Not the decoding of quantised rows, which was one function already, but the step before it (find the tensor, compare dims, check the length) and the start of every `load` (architecture, key names, fallbacks):

| In the sources | Before | After |
|---|---|---|
| calls of `tensor_data` in `strata-engine` / `strata-hip` / `strata-vulkan` | 10 / 15 / 5 | 1 / 7 / 0 |
| architecture check and key prefix written out in a loader | 15 | 1 |
| reads of embedding rows in `strata-hip` | 7 | 1 |

The seven left in `strata-hip` want raw bytes: the host cache's staging, a size estimate, and the embedding table kept for `embed_rows`. `strata-gpu` keeps its five (the user's word).

**This is not a smaller code base.** Without the tests the six crates have 21 lines fewer than before. What changed is what can be tested: about 1,670 lines of unit tests, none of which needs a card, a server or a model file.

**What was built**

| Commit | Content |
|---|---|
| `6810bca9` | `load_golden`: what each of 23 synthetic files does with every key and tensor missing or damaged, 4,131 results; recorded before anything changed |
| `7ebf96f1` | `check_shape`, `Dims`, `GgufSet::view` (`strata-gguf/src/view.rs`) |
| `c7446f86` | the CPU engine's readers over it |
| `8b9a9153` | `Keys` (`keys.rs`) and `<Hparams>::read` for all 15 CPU loaders, `source_layers` and `check_candidate_source` of `deepseek41` |
| `62a8ab45` | HIP: `weights` and `embed_rows` (`strata-hip/src/weights.rs`) |
| `17643566` | Vulkan |
| the four after it | `ReplyRoute` (server); `launch/plan.rs`, `kld`, `serve` (CLI) |
| `17eccbfb` | tests for the metadata rules of the six loaders that had none (the message of `8b9a9153` says all had them) |

Functions by length: `spawn_generation` 401 -> 222 lines, `launch` 541 -> 337, `serve` 481 -> 381, `kld_cmd` 327 -> 261.

**What behaves differently, on purpose**

- `qwen35`, `qwen35moe`, `qwen4exp`: `full_attention_interval`, `nextn_predict_layers` and the indexer widths used their default when the key had the wrong type. They now name the key, as the other loaders do for their numbers. Some booleans and arrays are still read as absent then (ADR 0059, "Limits").
- Per-layer integer arrays may hold any integer type (they took three).
- `deepseek4`: an expert-id table of a type other than I32 says so, instead of reporting dims that match. `wo_a` may be padded with ones.
- HIP: a placed expert stack and an offloaded matrix are checked by dims, not only by bytes. Prompt chunks of `moe.rs` and the draft head (`model35/mtp.rs`) read their embedding rows in parallel. `STRATA_HC_Q8_0` also requantises a matrix whose dims are padded with ones, which it used to load as stored.
- Vulkan: dims may be padded with ones, and norms may be of any type the dequantiser knows. (The message of `17643566` says that a short 2-bit matrix was cut silently. That is wrong: the reader sizes a tensor's bytes from its dims, so one with the right dims cannot be short.)
- Some error texts of the HIP and Vulkan readers are now those of `strata-gguf`.

**Evidence**

- `load_golden`: of the 4,131 results, 9 changed, all from the first point above; the logits hashes of all files that load are the same.
- Real files, `85fbd755` against `17643566`, greedy, two prompts, 64 tokens: the same replies for Bonsai Q2_0 and PTQ1_0 on HIP and Vulkan with the draft head, Qwen4-35B UD-Q5_K_XL on HIP (fixed placement) and NemoChonk on HIP and Vulkan. Peak memory within 5%. Load time the same where both runs had the file in the page cache (Bonsai, NemoChonk on Vulkan); for Qwen4-35B and NemoChonk on HIP the old binary ran first on a cold cache, so those times say nothing.
- The real files were run before the server and CLI commits: those have the tests only.
- Every other architecture: synthetic files only.
- Gate: every step of `scripts/ci.sh` in parts. On the last CLI commit 2,461 default tests and the lints; on `17eccbfb` 975 device tests, the 684 of `strata-engine` and `strata-gguf`, the lints, `hip-layout` and `spec-coverage`. One failure on the way: `hip_is_not_opened_when_its_runtime_does_not_fit_beside_the_matrices` compares the card's free memory to 100 MiB while other device tests run; it passed three times alone and in the next full pass.
- Decode speed was not measured beyond the times of those replies.

**Left as it is:** `CpuEngine::generate` (its schedule of checkpoints is already a function; the rest is the order of device and cache calls), the `step_rows*` functions, one driver for the small HIP engines (a redesign, section 12).

## 14. Sixth survey, 2026-12-27: small pure helpers, function by function

User: "Reindex the repo. Analyze again all code for DRY opportunities. I want you to evaluate each function for repeated work that can be pushed in smaller, pure, unit-testable helpers, so that the codebase becomes more robust."
Survey only, on `8df25228`: no source changed. The measure is robustness (one tested rule instead of several copies), not lines.

**How it was done, and what it does not cover**

| Pass | Covers | Does not cover |
|---|---|---|
| Fresh `codebase-memory-mcp` index (25,152 nodes), pairs with similarity 0.9 or more | 89 pairs, mostly shaders, kernels, tools | calls it could not resolve |
| Syntax-tree scan (`syn`): repeated statements and expressions with the names of variables, literals and `<`/`<=` set aside, so that near-copies show | all 4,889 non-test functions of the sources; 848 groups, 628 of them outside `strata-gpu`, the test kit and `strata-reference` | the bodies of `macro_rules!` (1,403 lines, 454 of them in the test kit); of those only `split_step_fns!` and `whole_step_fn!` were read |
| Full read, one verdict per function (five Claude sub-agents) | all 655 functions of 40 lines or complexity 10 and more outside those three crates: 377 fine, 228 with something to extract, 50 with a possible bug | the 172 long functions of `strata-gpu`, the test kit and `strata-reference`; shorter functions were scanned only |

Not looked at: GPU kernels, shaders, `tools/`, `scripts/`, the web app.

Evidence marks: **R** reproduced by a throwaway test on a copy of the tree; **C** the sites were opened and the claim holds by reading; **A** a sub-agent's claim, not checked again. Paths are `crates/strata-<first part>/src/<rest>`.

### A. Bugs found on the way (all fixed since, see the last table of this section)

| # | Mark | What | Where | Helper that would hold the rule |
|---|---|---|---|---|
| 1 | R | MCP loop: when one generation completes an own call and an MCP call, the MCP tool runs and a second generation starts. S12g-R017 says the MCP call is skipped and the loop ends. `calls` only ever holds MCP calls, so `own_done` is always 0; own calls are also missing from `totals.tool_calls` (this half C) | `server/mcp_loop.rs:194-222, 277-285` | `round_decision(mcp_complete, own_completed, cancelled, finish, rounds, limit)` |
| 2 | R (mock) | A request cancelled during its prompt returns `Ok` with a longer history and the logits of the request before. A slot save then stores that pair | `server/device_seq.rs:561-593`, saves in `gpu.rs:840`, `hip.rs`, `vulkan.rs:248` | clear `last` whenever the history moves without logits; `check_slot_logits(len, vocab)`, which today only `cpu.rs:1033` has |
| 3 | C, effect modelled | Bonsai on HIP: with the draft head armed, every step that returns logits for 1 to 4 tokens (`k + 1`, default `k` 3) records its rows twice. The second `record` does not follow on, so it drops all rows still pending. The prompt's last token is such a step: the draft head loses the prompt rows that wait (up to 256, so all of a shorter prompt) before it ever uses them. In a model of the bookkeeping 39 of 39 rows are lost for a 40-token prompt and 232 for 1,000; with one `record` none. Later windows lose nothing, since the anchor's cell covers their first row. Replies stay right (drafts are verified); the cost to acceptance, measured with the fix: see the table at the end | `hip/model35.rs:2565` and `:2608` (reached from `forward`, `shared_impl.rs:160`), `hip/model35/mtp.rs:93-112` | a small `Pending` state (item B2) |
| 4 | C | `gemma4` and `nemotron_h_moe` on HIP: a budget between "all layers" and "all layers and the head" puts everything on the card, the head uncounted | `hip/whole_model.rs:68, 80`, `gemma4.rs:208, 329` | `pick_layers(cost, base, head, budget)` (B3) |
| 5 | C | `deepseek2` on HIP: the planner's list of names leaves out `attn_k_b`, `attn_v_b` and `attn_kv_b`, which the loader uploads when the attention runs on the card. About 45 MB for V2-Lite (*estimate*), out of a 64 MiB allowance | `hip/deepseek2.rs:177-198` against `:547-556` | `layer_bytes(set, il)` by prefix, as the other planners (B3) |
| 6 | R | `nemochonk`: widths from the file are multiplied unchecked. `ssm.state_size = 2^62` passes `validate` and `conv_dim()` panics (debug; wraps in release); `load` multiplies the same widths (`h * dk * 3`). `hyper_connection.count = 2^33` passes too, but its first vector should be refused before the square is taken | `engine/nemochonk.rs:201-263, 837` | `dim_mul` in `validate`, as ADR 0040 asks (B4) |
| 7 | C | The host expert cache keeps a grant smaller than one slot: `grow_with` returns before it gives the bytes back. Under memory pressure the budget fills with memory nobody holds | `hip/host_cache.rs:541-543` | `whole_slots(granted, stride, max) -> (slots, refund)` |
| 8 | C | `lifecycle.before_load` at a HIP start: the output is not logged (S13-R006 asks for it) and an error starts with `before_load: before_load:` | `server/device.rs:767-769`; right copies in `cpu.rs:870`, `gpu.rs:415`, `hip.rs:2657`, `vulkan.rs:180` | one `hook::run_logged` |
| 9 | R | Responses: tool arguments that are valid JSON but no object are kept parsed (`{"arguments": [1,2]}`); S12c-R005 and the other two APIs keep the text | `server/responses.rs:183` | `openai::tool_arguments` after the 400 check |
| 10 | C | A worker that ends without a result is recorded as `completed` by Messages and by one arm of Responses; chat records the error | `server/messages.rs:113`, `responses_api.rs:209`, right in `chat.rs:211` | one `no_result(monitor)` |
| 11 | C | `strata_stop` (MCP) stops a server although `/unload` answered 409 busy without `force`; with several servers it can stop an idle one and then refuse because of a busy one | `cli/mcp_server.rs:1371-1415` | `stop_allowed(&[Probed], force)`, `unload_outcome(status, body, force)` |
| 12 | C | `strata bench --url` ignores `--cpu-set` and `--vram-budget-mib`, against its own comment "refused rather than ignored" | `cli/cmd/bench.rs:304` | `in_process_only_given(&BenchArgs)` |
| 13 | C | `connect_info` (MCP) prints a Codex config without `env_key` when a key is required; `strata connect` has it | `cli/mcp_server.rs:1622`, `connect.rs:217` | the existing `connect::render` |
| 14 | C | `strata tune` measures an unpinned candidate and `--write` stores `cpu_set = "none"`, but the lines it prints leave that out | `cli/tune.rs:645-685` against `:390` | print from `config_edits` |
| 15 | C | URL bench: the "server counted a median of N tokens" note counts repetitions without a record as 0 | `cli/bench_url.rs:169` | `median_counted(&[UrlRep]) -> Option<usize>` |
| 16 | C | `models pull --sha256` with a malformed hash downloads the whole file, then deletes it | `cli/download.rs:415` | `is_sha256_hex` before the request |
| 17 | C | The dump readers promise an error for a truncated record and return `Ok` for one cut inside the fixed part | `engine/actdump.rs:341, 380` | `record_end(got, want)`, `parse_act_head(&[u8; 16])` |

Latent, or only with unusual input (each a small fix next to its helper):
`hip/batch.rs:187` an unknown type runs the IQ1_M kernel (C); `hip/gptoss.rs:691` the position moves before the CPU tail can fail (C); `hip/lib.rs:1174-1194` a rope table counts as filled although its upload failed (C); `hip/model4.rs:4889` the window limit is checked after the state moved (C); `hip/model35.rs:1011` a one-row window can be rewound without a snapshot (C); `hip/deepseek2.rs:1274` a Q3_K `attn_k_b` turns the device attention on, and the grouped launch does not list the type (C);
`server/security.rs:158` a trusted origin with a trailing `/` passes one of two rules (C); `server/device.rs:469` against `hip.rs:1102` a KV window on dense `qwen3` is taken by wgpu and refused by HIP (C, perhaps on purpose); `server/hip.rs:2621` `/v1/vram` without the governor counts the streamed embeddings as card memory (C, not run); `server/hip.rs:2787` a restored slot is not kept as a saved session, as wgpu and Vulkan do (C);
`server/metrics.rs:1826` a newline in the model name breaks the metrics text (C); `hip/batch.rs:2367`, `hip/model35/mtp.rs:15` (needs chunks over 256 rows), `gguf/file.rs:722`, `engine/bailingmoe3.rs:639` (expert groups that hold fewer experts than are used), `hip/spin_pool.rs:242`, `cli/mcp_server.rs:699` (A). `engine/deepseek2.rs:563`: the YaRN factor cancels for `deepseek32` too, which llama.cpp is said not to do (the code C, the llama.cpp side A).

### B. Rules to write once, in the order I would do them

Ordered by what a drifted copy costs and by what becomes testable without a card. "Agree" means the copies do the same today.

| # | Rule | Copies | State | Helper and home | Behaviour, gate |
|---|---|---|---|---|---|
| 1 | Reading a `STRATA_*` switch | 30 on/off reads in 14 files, about 15 numbers | **Disagree**: 14 trim the value, 16 do not; empty means on for `STRATA_PHASE_PROFILE`, off for `STRATA_NO_SIMD`; a bad number silently means the default (`STRATA_QWEN35_MTP=off` leaves the head on), while `host_cache.rs:61` says "anything malformed disables the cache" | `on_unless_zero`, `off_unless_one`, `number(v, default, lo, hi)` over `Option<&str>`, in `strata-gguf` (the crate all engines share; `strata-config` is not among their dependencies) | padded values obeyed everywhere; a bad number logged |
| 2 | MTP catch-up: which rows, from which hidden state, in which batches | `hip/model35/mtp.rs:349-420`, `vulkan/engine/mtp.rs:570-641` | agree but for the batch sizes; tested only with a card | `Pending { pos0, len, cells, have_prev }` with `record`, `plan(pos, anchor)`, `commit`, in `strata-engine` | fixes A3; draft acceptance on Bonsai before and after, with short prompts and the first rounds (a long reply hides it) |
| 3 | Which layers fit a budget | `plan_split` in `model35.rs`, `moe.rs`, `deepseek2.rs`, `gptoss.rs`; `plan_layers` in `model4.rs`, `whole_model.rs` | **Disagree**: by prefix or by a list of names; the head counted always, with the last layer, or not | `layer_bytes(set, il)`, `fit_prefix(base, head, layers, budget)`, `pick_layers`, in `hip/whole_model.rs`; one builder for `Hp35` and `Hp4` (each written twice) | fixes A4, A5: unit tests on the pure planner (a budget one byte under all layers and the head; the per-head matrices counted) and the synthetic plan tests. No file of those four families is here; the real files guard `model35` and `model4` only |
| 4 | Hyperparameter checks | `reject_zero` 8 inline copies, `check_positive` 7, `check_expert_used` 6, `check_head_kv` 3, and a second set of helpers in `moe_lm.rs:308-343`; the linear-attention widths in `model.rs:436` and `model4.rs:285` | the helpers exist in `model_support.rs` and the older loaders do not use them; the two width checks cover `(kernel-1) * conv_dim`, the loaders multiply `kernel * conv_dim` | use them; `LinearShape::validate`; `check_expert_groups` | fixes A6; some error texts; `load_golden` |
| 5 | A saved state fits the model | device side: `dense_seq`, `model35`, `model4`, `deepseek2`, `gptoss` by hand, five engines through `check_slot`/`check_kv`; host side: nine `Slot::into_*` (kind, position, layer count, sizes) | mostly agree; host-tail layers are checked by kind only, and `deepseek2` without a device cache checks the layer count alone | `check_layers(state, &[Expect])` in `whole_model.rs`; `Slot::open(kind) -> (reader, pos)` and `check_restored` in `slotfile.rs` | error texts; no device needed for the tests |
| 6 | Bytes a kernel launch needs | dense matvec about 17 wrappers (`hip/batch.rs`, `gemm.rs`, `lib.rs`), delta rule 5, convolution 4, quantised rows about 30 (counts: A) | **Disagree**: four ways to handle overflow; `gdn_delta_rows` checks no buffer, `mmvq_f32` not its scratch, siblings do | `matvec_need`, `delta_need`, `gdn_conv_shapes`, `q8_0_bytes`, `q8_1_bytes`, `q8_k_bytes` in a new `hip/shapes.rs`, on the existing `fits`/`product` | only undersized buffers are newly refused; the checks of ADR 0041 stay; hot path, integers only |
| 7 | Length of the recurrent state and of the PLE history | 15 sites in `model35.rs`/`model4.rs`, 5 in `vulkan/engine.rs`; PLE 8 | agree | `LinearShape::{window_len, state_len}`, `PleHp::history_len` in `strata-engine` | none |
| 8 | A prompt's tokens and room | seven `run_batch`-like functions and the macro in `strata-engine`; seven in `hip` beside `check_prompt` | agree, except which error comes first | `check_tokens(tokens, n_vocab)`; the existing `check_prompt` | order of two errors |
| 9 | Expert profile options | `server/device.rs:519, 691`, `offload_device.rs:119` (minutes); four copies of "save_every needs save" | agree; in the default build the HIP copy is not compiled | `save_interval(Option<f64>)`, `check_profile_options`, not behind a feature | none |
| 10 | `theta_scale` | ten in `hip`, which must match `lib.rs:1129` to the bit, or the angles silently come from another path | agree | `theta_scale(freq_base, n_rot)` | bit equality |
| 11 | Geometry of the sparse attention window | about a dozen in `hip/model4.rs`, three in `strata-engine` | agree, with three ways to handle overflow | `QsaGeom { ratio, width }` in `strata-engine` `qsa` | integers only |
| 12 | Address of an expert that is not on the card | `hip/mat.rs:509, 935, 1059` | agree; a drift makes the card read another expert | `home_entry(home, e, per, cached)` | none |
| 13 | Rows to normalise and send through the head | `model.rs:958`, `model4.rs:1732`, `moe_lm.rs:885`, `gptoss.rs:754` | agree | `head_rows(hidden, e, all_rows)` for the first three, the norm as a closure | hot path: same calls, bits checked by `load_golden` |
| 14 | Exact copies between crates and files | `read_taus`/`read_up_taus`; `split_name`/`shard_of`; `civil_from_days` (cli, template); `holdback` (think, toolcall); `read_line_capped` twice; the OpenAI usage object five times; decode rate; `rope_pairs` (Vulkan, wgpu); expert weighted sum in `nemochonk.rs:1565, 1608` beside `moe::combine_slots`; `add_bias` twice; little-endian f32/f16 bytes, parallel in `slotfile.rs` and `vulkan/engine.rs` | agree | one of the two, made `pub`; bytes in `strata-gguf` | none |

### C. Decisions only a card, a server or a file can reach today

Each is index arithmetic or a choice of path that could be a function with a table of cases. Mark A unless said.

- **HIP**: copy planning of the expert stager (`expert_stage.rs:122-169`, decides what the card reads); the paths of `hc_mix_rows` (`model4.rs:3365-3530`; the fused-sum test is written twice, C) and of the grouped experts (`model4.rs:4473-4635`, two lists of a dozen terms kept in step by hand); runs of device and host layers (`shared_impl.rs`, twice in `split_step_fns!`, C) as `layer_runs(mask)`; the rope-table reuse (`lib.rs:1102`, C); blocks a chunk completes (`lib.rs:2856`) and the budget split of the sparse selection (`:2983`); decoding of the top-k readback (`lib.rs:5725`, C); segment bookkeeping of a resize (`expert_place.rs:1163`); the split of `attn_kv_b` (`mat.rs:657`).
- **Engine**: candidate blocks of `deepseek41` (`deepseek41.rs:1326`), the compression window of `deepseek4` (`deepseek4.rs:931`), the n-gram row ids (`model4.rs:1777`, `deepseek41.rs:1091`), the indexer score in four engines, the bookkeeping of an accepted token written four times in `speculate.rs`.
- **Server**: the governor's arithmetic that stayed in `hip.rs` (`:2263`, `:2423`, `:2543`); the shape of an MCP result and a page of tools (`mcp.rs:702, 844`); which prefix pin is usable (`prepare.rs:264`, `cpu.rs:1211`, `device_seq.rs:545`: three different bounds); validation of tool declarations, `tool_choice` and content parts, once per API.
- **CLI**: status, model and log choice of the MCP tools (`mcp_server.rs:643-866, 1443`); option rules of `bench`; an event line and a record of the URL bench (`bench_url.rs:445-574`); scored positions of `kld` (`:375` and `:408`, the same rule negated).
- **Vulkan**: rewind points (`engine.rs:1449` and `:1993` must agree), sizes of expert buffers, batches of a readback.

### D. Looked at and left alone

- The KV quantisers of `strata-vulkan` and `strata-reference`, scalar against SIMD kernels in `strata-gguf`, `moe_trio.rs`: the copy is the check.
- `deepseek2` and `bailingmoe3` check only the key side of a slot: their latent cache has no value side.
- `rope < head_dim` in the DeepSeek V4 loaders against `<=` elsewhere: they need a part of the head that is not rotated.
- The routed-expert block in `layers_step` of the small HIP engines: device calls, not a rule; it belongs to the shared driver, a redesign (section 12). The wrapper boilerplate of `hip/lib.rs` likewise, apart from B6.
- `strata-gpu`: 140 groups of its own, the largest the host-expert merge written three times (`moe_layer.rs:1051`, `stack.rs:569`, `:1185`) and the expert byte count five times (`engine.rs`). Frozen on the user's word; not proposed.
- `CpuEngine::generate`, `run_mcp_loop`, `step_rows*` as wholes: the order of their calls is the content; the parts worth taking out are above.

### Order of work, if the user wants it

One commit per line, the failing test first: (1) A1, A2, A8-A10 (server); (2) A11-A16 (CLI); (3) B4 with A6, A17; (4) B3 with A4 and A5; (5) B2 with A3, measured on Bonsai; (6) A7, B1; (7) B5, B7-B12; (8) B6, with decode speed before and after; (9) B13, B14 and section C as far as wanted. Steps 4, 5 and 8 need the real-file runs of section 13's gate.

The verdict on each of the 655 functions and every finding with its sites, signature and test cases: [helper-survey/](helper-survey/README.md).

### What was done with it (user, 2026-12-27: "Fix everything one commit at a time. Start with the simpler ones and progressively tackle the bigger challenges")

One commit per row, the failing test first. `strata-gpu` is not touched. A row says what changed; numbers are only given where something was measured.

| Item | What changed |
|---|---|
| A12 | `bench --url` refuses `--cpu-set` and `--vram-budget-mib` too. The list names every field of `BenchArgs`, so a new option does not compile until it is sorted |
| A15 | The URL bench takes the median prompt length over the repetitions that have a record; without any, no note |
| A16 | `models pull` refuses an `--sha256` that is not 64 hexadecimal digits before any request; the catalog check uses the same function |
| A14 | The lines `strata tune` prints come from `config_edits`, the list `--write` applies; an unpinned winner says `--cpu-set none` and `model.cpu_set = "none"` |
| A13 | `strata_connect_info` shows the Claude Code, Codex and OpenCode settings of `connect::render` instead of a copy: `env_key` when a key is needed, `limit.input`/`output` for OpenCode |
| A11 | `strata_stop` asks every server before it stops one, and takes a 409 from `/unload` as "a request is running" unless `force` is set |
| - | `strata_status` polls each started launch once: one that failed between two polls was dropped without a record |
| A17 | The readers of an activation dump report a file cut inside a record, wherever the cut is; the end between two records is still the end |
| A8 | One `hook::before_load` for all five places: a HIP start logs what the program prints and names the error once |
| A10 | `Monitor::no_result` answers and records a worker that ended without a result, for the three APIs; Messages and one arm of Responses recorded it as completed |
| A9 | Responses takes stored tool arguments through `openai::tool_arguments`: JSON that is no object is kept as text (S12c-R005) |
| S23 | The `vllm:` metrics escape a newline in the model name, with the `escape` the other metrics use |
| S07 | One `origin_listed` for `cors_origins` and `trusted_origins`: an entry with a trailing `/` or blanks counts everywhere (it passed one of three checks) |
| A1 | An own call beside an MCP call ends the MCP loop: the MCP call is closed as skipped, no second generation (S12g-R017). `round_step` holds the rule; own calls count in `totals.tool_calls` |
| A2 | `run_request` keeps `last` at the end of the history on every way out: a request cancelled inside its prompt, or failed, leaves no logits instead of those of the request before |
| S05 | `slots::check_save`, `check_restored` and `vocab_rows` for all four engines: no save after a failed or cancelled request, no restore of a short logits row (only the CPU engine checked) |
| S04 | HIP keeps a restored slot of a recurrent model as a saved session, as wgpu and Vulkan do: a repeat of its prompt is served instead of read again |
| S02 | `/v1/vram` without the governor sizes a HIP reload by `reload_expert_budget`: weights read from host memory no longer count against the card, the KV cache does |
| S08 | One `has_kv_window` for wgpu and HIP: `device.kv_resident` works for a dense `qwen3` on HIP too. The engine was already bit-exact there, now tested |
| A7 | The host expert cache gives back a grant smaller than one slot, and the bytes of an allocation that failed (`whole_slots`) |
| W5 | `exact_q8k_id` knows only the kinds of the exact Q8_K kernels, for all three wrappers; another kind is `Invalid` instead of running the IQ1_M kernel |
| W10 | `gpt-oss` on HIP moves its position after the CPU tail, not before: a token that fails leaves it where it was |
| W9 | Every split HIP engine checks the residual that leaves its device layers (`gpt-oss` only, before): the error names the device layer, not the first CPU layer |
| H02, H03 | A verify window is refused before it moves the sequence (over 8 rows, `qwen4exp`), and a one-row window, which takes no rewind points, cannot be rewound (Bonsai). `rewind_spans` is tested against a list of inputs |
| W25, H23 | One view into a buffer (`chunk::cells`), checked in release builds too: a view past the end panics instead of claiming a size no wrapper can check |
| W19, W24 | A failed GEMM is a device error (it was reported as a bad argument), and `hc_sum_inject` refuses a width whose double does not fit instead of overflowing |
| H25 | A CPU coordinator that got no thread runs its jobs on the caller; the caller waited for them forever |
| H12 | `expert_range` and `missing` in the host cache: one of the two places that take an expert's bytes added its offset unchecked |
| W11 | The choice of a rope table (`table_plan`) is a function with a table of cases, and a table counts as filled only after its upload |
| W26 | `deepseek2` runs its attention on the card only when every layer's per-head matrices are of a kind the grouped launch takes too (not Q3_K), which a prompt chunk needs; only layer 0 was asked |
| A4, A5, B3 | One packing rule for all planners: `layer_bytes` counts every tensor of a layer, `fit_prefix` and `pick_layers` charge the head with a whole model. `gemma4`, `nemotron_h_moe` no longer take the head over the budget; `deepseek2` counts its per-head attention matrices, and `gpt-oss` the gate and up biases of its experts (a third gap, found by the new test). `Hp35::of`, `Hp4::of` replace two pairs of copies |
| A6 | `nemochonk` checks every width that its loader and its states multiply (ADR 0040): a hostile file is a named error, not a panic |
| E03 | `LinearShape::validate` for `qwen35`/`qwen35moe` and `qwen4exp`: both checked `(kernel - 1) * width` and loaded `kernel * width` |
| B4, E04, E13 | One set of hyperparameter helpers: the eight older validators use `reject_zero`, `check_positive`, `check_expert_used`, `check_head_kv`, `check_rope_dim`, and the second set in `moe_lm.rs` is gone. New: `check_finite` (names the factor), `check_expert_groups` (`bailingmoe3` lacked the rule that the kept groups hold the experts a token uses) |
| B8 (engine) | One `check_tokens` for the nine places that refused an empty batch or a token outside the vocabulary |
| E01 | `deepseek32` takes llama.cpp's general YaRN attention factor; only `deepseek2` cancels it. Both rules agree at a log multiplier of 1 (the oracle cases), so another value is checked against the source only. `yarn_attn_factor` is a pure function |
| A3, B2 | `DraftRows` (`strata-engine/src/draft_rows.rs`): which rows a draft head waits for, for HIP and Vulkan. HIP records a row once now; it also keeps the rows before a rewind (Vulkan did already) and forgets them when a slot is restored. Measured on Bonsai Q2_0, HIP, f16 cache, 3 drafts, 24 prompts per length, 16 rounds each (`bonsai_mtp_real_hip.rs`), accepted drafts before and after: 43 % and 58 % for prompts of 40 tokens (first 4 rounds 23 % and 41 %), 42 % and 56 % for 160 (30 % and 49 %), 49 % and 55 % for 600 (46 % and 56 %). Vulkan proposes the same drafts as before in all 72 rounds compared. Decode speed: ADR 0045 |
| B1 | `strata_gguf::switch`: one rule for reading a `STRATA_*` variable, for 57 reads in five crates (S13-R007). Padded values work everywhere, an empty value is an unset one, `0` turns off the diagnostics that any value turned on (`STRATA_HIP_EXACT=0` asked for the exact kernels), and a bad number is logged. Not covered: `strata-gpu` (frozen) and the switches that the HIP kernel sources read themselves |
| B7 | `LinearShape::{window_len, state_len}`, the same two on the Mamba2 shape, `PleHp::history_len`: about 40 sites in the CPU, HIP and Vulkan engines wrote the products out |
| B10 | One `theta_scale` (`strata-reference`, seen through `strata_engine::rope`) for 14 copies that had to agree to the last bit; the four copies in the HIP kernel tests stay as the independent check |
| B8 (HIP) | The three older HIP engines check their tokens and the room through `check_prompt`, as the others do (eight copies less); of two errors at once, the full context is reported first now |
| B13 | `head_logits`: the step from the last hidden rows to logits, once for `qwen35`, `qwen4exp`, `gpt-oss` and the MoE family |
| B12 | `home_entry`: where the card reads an expert that is not on it, once for the load, a demotion and a resize |
| B9 | `device::profile_save_interval`: minutes to a time, and the refusal without a path, for the wgpu, HIP and offload devices; compiled and tested in the default build |
| B11 | The sparse attention window: `IndexHp` (already in the engine) gained `dense_rows`, `blocks` and `key_lens`, and HIP builds one per layer (`index_geom`) in place of a dozen copies |
| B5 (HIP) | `whole_model::check_state`: a saved state against a fresh one of the model, for the ten HIP engines, tested without a card. Layers that stay on the host were checked by kind only, and `deepseek2` and `gpt-oss` without a device cache by the number of layers: a short cache was installed there |
| B5 (engine) | `Slot::open` and `check_against`: ten binders of a decoded slot opened it and compared its layers by hand (180 lines less) |
| H24 | A rollback point, a window's rewind points and the draft head's rows go with their sequence: a reset or a restored state drops them, on HIP and Vulkan. No server path used a stale one |
| H17 | Not only latent: with the host expert cache on, `qwen3moe` (and every architecture but `qwen4exp`) read its cold experts as zeros and gave wrong logits without an error (test on the synthetic file). Those engines pin their experts now, and the one-token path refuses an expert that is not staged. The server turns the cache on for `qwen4exp` only, so no served reply was affected |
| H04 | Bonsai with `STRATA_HIP_CHUNK_ROWS` over 256: every prompt longer than that failed, with or without the draft head, because the lane's activation buffers (and then the draft head's) held 256 rows. Both follow the chunk now; 512 and 1,024 rows run on the real file |
| B6, W3, W4 | `hip/shapes.rs`: what a dense product needs of its buffers, once for 14 wrappers that had four ways to handle an overflow. Newly refused: a short scratch buffer in `mmvq_f32`/`mmvq_at` and any short buffer in `mmvq_ids`, which checked nothing (only tests and in-crate callers with right sizes use them). Not done: the delta rule, convolution and Q8_0 row sizes of the other wrappers, which agree. Decode speed before and after on the real files: Bonsai 49.7 tok/s both, Qwen4-35B Q5_K_XL 32.9 to 33.2 and 33.2 to 33.4 |
| R09 | Page cache advice is checked against the bytes of the file, not the size the tensor declares: on a truncated file it could have reached memory past the mapping (no caller did; loads refuse such a file) |
| R10 | `model.aliases` given as a list is trimmed as the comma form is: `[" b "]` was a name nobody could ask for |
| R16 | The catalog and the download take the same addresses (`http::uri_allowed`): the catalog accepted `http://127.0.0.1.example.org`, which the download then refused, and refused `http://localhost`. `serve` no longer warns about a missing API key on `::1` |
| R13 | `fsutil::replace_file`: a file is written beside the old one, synced and renamed over it, once for `connect`, `tune`, the presets and the run state (four copies). `connect --write` did not sync, so a crash could leave an app with an empty config; a write that fails removes its temporary file now |
| R14 | `runstate::default_server`: with several servers and no port, the one started last is meant, for `strata_start`, `strata_connect_info` and `launch --show-key` (the last two took the lowest port, by file name). S14-R004, S22-R016 |
| R08 | `actstat`: the report said that each half of the samples needs half of `--min-samples`; the filter asks for the total and one in each half, as the option says, so the sentence is corrected and no number changes. The filter, the held-out ranking, the completeness check of a dump and the head width are functions with tests (there were none) |
| S13 | A refused reasoning effort is named by the field of its API (`reasoning.effort`, `output_config.effort`) and for what is wrong with it: Responses answered "expected a string" to a string. Which `reasoning` objects count as a wish stays as S21-R010 has it |
| S10 | `tool_choice` none, as a word or as an object, offers no tools on any of the three APIs (`toolcall::offers_none`, S12d-R007): each read the shape of its own API only |
| S11 | A tool with an empty name is refused on every API (`openai::tool_name`), not on Responses alone. What each API takes as a schema stays as its spec has it |
| S12 | Messages: an image or document in a `tool_result` leaves the line `[image: not supported by this server, left out]`; it vanished, and the model saw an empty result. Not the 400 that was proposed here: the result stays in the client's history, so every later turn would fail. A block of another type in `system` is a 400 (S12b-R006, R007). Two stale spec lines corrected (tool-only histories, `system` roles). The three parsers of the APIs stay: their rules differ by spec |
| S24 | Responses: a failure while a call is written still delivers the reasoning that was held back for after the call. The call stays `incomplete`, without its done events: taking over the order of Messages, as proposed here, would have marked it `completed`, and a client could have run it with half its arguments |
| S22 | `toolcall::typed_value` and `is_text`: the pieces of a streamed call and its final parse give a parameter its type by one rule |
| S23 (rest) | One `holdback` for the thinking and the tool-call reader, with tests of its own, and `prompt_cache::lcp` in the device request path |
| S19 | `mcp::take_line`: the blocking and the async reader of a capped line share their one step; the test ran on both old copies first |
| S20 | `metrics::decode_rate` and `prefill_rate` for the histograms, the monitor and the request log |
| S18 | `mcp::{told, cut_to, tools_page}`: what the model is told of a tool's answer, where it is cut, and one page of a tool list, tested without a server process |
| S21 | `spec_support::mtp_depth`: the draft length of the Bonsai head for HIP and Vulkan. HIP still leaves the head out past 32,768 cells unless asked, Vulkan does not; whether it should was not examined |
| S14 | `sampling_limits`: the ranges of `temperature`, `top_p`, `top_k` and `min_p` for a request, a model file and the web page, whose temperature still ends at 2 (S21-R009) |
| B14 (thresholds) | `actdump::{write_up_taus, read_up_taus}`: `strata actstat` and the HIP engine had a reader each for the file that the first writes |
| B14 (shards) | `strata_gguf::shard_name` for the loader and `strata models list`; a number with a sign in it is no shard number |
| B14 (date) | `strata_template::civil_from_days` for the templates' dates and the backup names of `strata tune` |
| B14 (expert sum), E05 | `moe::sum_slots`: the slot-order weighted sum of the experts' rows, once for the MoE family and both paths of `nemochonk`, whose parallel parts stay apart as measured |
| B14 (bias) | One `blocks::add_bias` for the projections of the MoE family |
| B14 (usage) | `openai::usage`: the object of a chat completion, for its five places. |
| B14 (bytes) | `le_bytes::{write, to_vec, read}`: the parallel conversion of long arrays, eight times in `slotfile.rs` and the Vulkan engine. B14 is done but for `rope_pairs`, whose other copy is in the frozen `strata-gpu` |
| W15, W16 | `strata-hip/src/qsa_plan.rs`: the blocks that a chunk completes and the cell budget of the sparse selection, checked against counting and the reference selection. The rows form is still checked row by row in the kernel's entry point only |
| W23 | `decode_topk`: the words of the device's top-k readback |
| W18 | `publish_range`, `next_generation`, `PinnedFetch::next_region` and `RouteCounts::args`: the three publishing launches share their checks; every range is still checked before the first generation advances |
| W20 | `gemm::{mmq_takes, check_mmq, splits, split_args}`: which matrices the int8 matrix cores take, five times before, and when a product splits. A matrix they do not take is refused before its activations are quantised |
| H06 | `expert_stage::plan`: which runs of host-cached experts are copied where, apart from the copies |
| H10 (`qwen4exp`) | `expert_path::ExpertPath`: how a step runs a layer's experts, decided once from plain facts instead of in seven conditions; that an overlapping window is a sequential window now holds by construction |
| H16 | `hc_path::HcPath`: which launches mix the hyper-connection streams, as a table with tests; `hc_mix_rows` only follows it. One arm that could never run is gone |
| C (runs) | `whole_model::layer_runs`: the runs of device and host layers for both passes of `split_step_fns!` |
| H19 | `mat::{split_kv_b, push_q8_0}`: the split of a legacy `attn_kv_b` is tested on marked values |
| E06 | One commit and one timed sampler call for the four picks of the speculative loop; the overlapped proposal now reports its sampling time like the others (S23-R010) |
| E08, E16 | `ngram::{context, rows, remember}` for the hashed tables of `qwen4exp` and `deepseek41`; what cuts the context stays each model's own rule |
| E09, E11 | `indexer`: the score of the lightning indexer for four engines, the choice of llama.cpp's three, and the two-level choice of `deepseek41`; `nemochonk` keeps its own choice (ties to the lower cell) |
| E12 | `deepseek4::pooled_rows`: which positions, and which half of their channels, a compressed block is pooled from |
| E15 | `slotfile::{index_from, adds_up}`: the indexer keys of a slot are read and checked once for both layer tags |
| E17 | `deltanet::is_attention_layer` for the CPU loaders and the HIP engine |
| E21 | `deepseek2` and `qwen4exp` use `moe_lm::tied_output`; `qwen35moe` keeps its own form, which also takes the Hadamard transforms |
| E22 | `rope::auto_ext_factor`: the default YaRN mix of a file and of a flag |
| E20 | `residency::check_pair` for both ways to a profile upload |
| E14 | The dense limit of a sparse layer without an indexer is `qsa::IndexHp::width`'s rule, not a second spelling of it |
| S16 | `vram_governor::{to_reserve, up_to_reserve, grow_above_reserve, held_by_others}` and `hip::decayed`: what a resize does with the free memory it finds is decided without a card. Which failed resize unloads the model still depends on a text in the error |
| S17 | `prompt_cache::usable_prefix`: which prefix of a prompt can be pinned, for the resolver, the schedule and both request paths |
| R21 | `kld::scored`: perplexity and KLD count the same positions; the rows of the file go through `le_bytes` |
| R23 | `bench_url::stream_line`: which event of a reply starts and moves the clock of `strata bench --url` |
| R24 | `routecurve::{Dims, expand}` for both readers of router traces in `xtask` |
| R18 | `common::{draft_len, wants_json}` and `bench::decode_tok_s` where they were written out: `strata generate --verbose` no longer prints an infinite rate, and a wrong `--output` is named by every command |
| R17 | `mcp_choice`: which model, port and log the tools of `strata mcp` mean, and the summary of a status, from plain values |
| R20 | `special::is_harmony` for the token types and the end-of-generation set. The two readings of `add_bos_token` stay: the tokenizer takes the default for a wrong type, `SpecialTokens` reports it (S02-R020) |
| R19 | `strata-config/src/mcp_entry.rs`: the fields of an MCP server entry are typed once for the import and for `--mcp-config`; each keeps its policy (both transports given: a warning there, an error here) |
| R12, R22 | `strata-vulkan/src/plan.rs`: rewind points, the splits of a prompt attention, the batches of a readback, and a check of a whole saved state before its first upload (a bad last layer used to leave the first ones overwritten). The memory need of the offload is right as it is: its base covers the input buffers |
| H18 (segments) | `expert_place::{seg_infos, detach_order}`: the bookkeeping of a shrink; a matrix with more segments than the gate is refused as well |
| R15 | `experts::{takes, expert_bytes}` in `strata-vulkan`: which expert jobs the shaders run; stacks without a width are refused instead of dividing by zero |
| W6 | `shapes::delta_need`: what the delta rule needs of its buffers, for its five entry points. The public `gdn_delta_rows` checked none of them, `_x4`, `_snap` and `gdn_delta_at` only some (ADR 0041) |
| W22, H15 | `shapes::{split_min_cells, check_rotated, check_top_k, rows_in}`: when an attention is split, which heads and selections the kernels take, and how many rows a scratch holds. An odd rotated width is refused by name before the launch; an absurd `STRATA_HIP_SCORES_MIB` no longer shifts its bits away. Four comments that said something else than the code are corrected |
| H20, H21 | `kvfmt::{cells_of, store_from}`: packed KV cells to bytes and back, with a round trip per format; values that are not whole rows are refused. `shapes::expert_index`: the check of a routed id, three times before |

**Gate (2026-12-27).** Every step of `scripts/ci.sh`, in parts, at `1cd4ece0`: 2,611 default and 1,027 device tests, doc tests, `hip-layout`, `spec-coverage`. The three HIP commits after it: the full `strata-hip` suite (439 tests) at each, and both builds of `strata-server` (611 and 755 tests) at `a9d39f25`. `scripts/real-files.sh nemochonk hip vulkan` at `1cd4ece0`: all equal. Replies before the series (`7710cab0`) and after it (`a9d39f25`), six greedy ones each: Bonsai Q2_0 on HIP and on Vulkan without the draft head (whose drafting A3 changed), and Qwen4-35B Q5_K_XL on HIP with the CPU expert pool and a fixed expert placement: the same text, decode speed level in that one run. With the governor and the adaptation on, Qwen4-35B settled, adapted five times and replied without a warning (`1cd4ece0`; not compared). Seven real-file Vulkan Bonsai tests passed at `1683f5dc`. The files of the other architectures are gone, so for them the evidence is the synthetic oracles and `load_golden`.

**Not done.**

- Copies that agree today: W7 and W8 (sizes of the convolution and of quantised rows), W17 (last position), E18 (table sizes of the n-gram embeddings), the `moe.rs` half of H10, `rope_pairs` (other copy in the frozen `strata-gpu`).
- Parts of findings whose row above covers the rest: of H18 the host preload choice, the replan budget and the count checks; of S17 the bytes a snapshot retains; of R18 the device-only flags of `bench` and the port precedence of `launch`; of R23 the numbers taken from a request record; of R15 the rounding of cooperative rows to 128.
- H14 has one that would change behaviour: the `qwen4exp` planner charges an f32 KV cache whatever format is asked for, so with int8 or q4 it can leave layers off the card that would fit.
