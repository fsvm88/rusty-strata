# HIP kernel and synchronization sweep, 2026-12-28

Status: **audit complete; implementation authorized in ADR 0060**. Reviewed at `d5d5acf0`. This is a correctness and ownership review, not a performance claim. Implementation contracts and package gates are in `decisions/0060-hip-kernel-hardening-and-ownership.md`; no production code had changed when this audit was written.

## Scope and evidence

- Inventoried all four device translation units (`kernels.hip`, `native_mmvq.cu`, `iq_kernels.cu`, `blas.hip`), their headers, the C ABI/stub, and the Rust owners and callers for streams, scratch, pinned publication, CPU experts, GEMM, expert placement and offload.
- Found 195 native C entry points (192 in `kernels.hip`, 3 in `blas.hip`). 194 have Rust FFI and stub counterparts; the remaining one is a dead export discussed below.
- Read the synchronization and boundary paths manually, scanned every fixed-size shared-array declaration and reviewed the high-risk users and their launch guards, and traced the CPU/GPU join protocols, any-order launch sites, and expert resize/staging owners. The numerical review concentrated on paths not already pinned by the active parity suite.
- Ran `cargo test -p strata-hip -- --test-threads=1`: **447 passed, 0 failed, 58 ignored across 77 targets**. The active device and synthetic parity tests passed. Ignored real-file, exhaustive and timing probes were not run. `scripts/unload.sh` was used to free the card; the service was not stopped or restarted.
- Compiled all four device sources with broader Clang warnings (`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wuninitialized`). Most diagnostics are intentional bit-level signedness conversions; they did not add another actionable finding. This was not a clean `-Werror` build.
- Ran an external stress driver for the process-global CPU coordinator (`/tmp/opencode/spin_audit.rs`). One producer passed 3 x 1,000 jobs. Eight concurrent producers delivered only **2,442 of 8,000 jobs exactly once; 5,558 were lost**, with no duplicates. This is a reproduced failure, not a theoretical race.
- No full `scripts/ci.sh`, real-model benchmark, real device-fault injection, or before/after performance measurement was run. Findings marked “potential” still need a targeted reproduction.

## Findings, in priority order

### 1. Confirmed, high: the global CPU coordinator loses jobs with multiple producers

`Coordinator` in `crates/strata-hip/src/spin_pool.rs:217-295` has one `Mutex<Option<Job>>` slot plus `ready`/`parked` atomics. `submit` waits for `ready == false`, writes the slot under the mutex, then sets `ready`. Two producers can both observe `false` and overwrite the slot before either publishes `ready`; another interleaving can publish `ready` after the worker has already taken the slot, leaving `ready` set with no job.

The existing order test (`spin_pool.rs:393-407`) has one producer and cannot catch this. The coordinator is process-global (`cpu_pool.rs:185-188`) and is used by `cpu_pool::spawn` (`cpu_pool.rs:429-433`), so separate engine instances or other concurrent callers share the faulty protocol. The single-model server serializes its calls, which explains why the active suite does not expose it; it does not make the public crate safe for multiple engines.

A lost job has two bad effects: the device join can time out, and `Inflight::drop` spins forever waiting for `done` (`cpu_pool.rs:347-358`).

**Fix direction:** correctness first. A small producer-serialization mutex is the minimal fix, but it is not lockless. Better options are a coordinator per single-producer engine, or a real bounded MPMC queue with per-slot sequence numbers. `crossbeam-queue`'s bounded `ArrayQueue` or `SegQueue` are alternatives to writing that protocol ourselves; `std::sync::mpsc` is not a drop-in because its receiver is not sync and its wait semantics differ. Whichever option is chosen needs the external multi-producer stress test as a permanent regression test, plus a drop test proving that no submitted job can leave `Inflight` waiting forever.

### 2. Confirmed by inspection, high: CPU-join workgroups can disagree about timeout without setting the error word

Both device joins use the same pattern:

- `k_combine_join_gate`, `crates/strata-hip/hip/kernels.hip:9379-9409`;
- `k_cpu_join`, `kernels.hip:10617-10636`.

Every workgroup's thread 0 independently polls the pinned flag up to `1 << 26` iterations. Only workgroup 0 writes the error word on failure (`if (!got && blockIdx.x == 0)`). If the host publication arrives near the deadline, workgroup 0 can succeed while another workgroup times out. The successful blocks add the CPU result, the timed-out blocks omit it, and the error word remains zero. The result is a partially updated row that the caller cannot distinguish from success.

The caller checks the word only after the step (`model4.rs:3453-3473`), so it cannot repair that interleaving. Every workgroup also polls the same system-scope flag, wasting work even when all of them succeed.

**Fix direction:** at minimum, every timed-out workgroup must record the failure so the request is rejected; that does not make the partial output correct, only detectable. The better fix is one workgroup making the wait decision, followed by a stream-ordered combine that reads one consistent status, or a grid-wide status protocol with the same decision everywhere. Add a delayed-publication test with more than 256 output values and publication near the deadline. Assert both a uniform include/omit decision and a nonzero error on every timeout.

### 3. Confirmed, high: IQ error handling can terminate the whole process

`crates/strata-hip/hip/iq_kernels.cu:28-31` defines `check()` as printing and calling `std::exit(1)` when `cudaGetLastError` reports an error. It is called after IQ matvec, expert-indexed matvec, group build, grouped matvec and dequantisation (`iq_kernels.cu:1498-1510`, `1541-1556`, `1923-1962`). Safe Rust wrappers including `Hip::group_build` and `Hip::mmvq_grouped` reach these paths.

Thus an error reported at one of these points kills the server instead of becoming `HipError`. The unsupported-type `std::exit` branches are mostly guarded by capability checks; the reachable problem is the launch/error check itself, not a claim that every unsupported type exits.

The native path has a secondary diagnostic problem: its `launch_check()` throws (`native_mmvq.cu:1723-1727`), and the C wrappers' `catch (...)` returns `hipErrorInvalidValue`, discarding the actual HIP error.

**Fix direction:** return the actual error through the C ABI, or throw and translate it without exiting and without replacing it with a generic invalid-value code. Add subprocess fault-injection tests for group build, grouped matvec and IQ dequantisation proving that the caller receives an error and the process survives.

### 4. Confirmed, medium-high: public GDN entry points accept widths that silently compute only part of the state

`Hip::gdn_delta_at` and `Hip::gdn_delta_rows` accept `hd > 128`; `shapes::delta_need` checks head relations and buffer sizes but no width limit (`shapes.rs:80-103`). The C entries likewise have no limit (`kernels.hip:9473-9478`, `9794-9808`).

For every width other than exactly 128, the generic `k_gdn_delta`/`k_gdn_delta_rows` launches 128 threads. It decays the whole state, but the update and output are guarded by `if (j >= hd) return` / `if (j < hd)` with `j = threadIdx.x` (`kernels.hip:1178-1202`, `1297-1324`). At `hd > 128`, state rows and outputs at indices 128 and above are not updated, leaving stale or uninitialised values without an error.

The model loaders explicitly refuse this shape (`model4.rs:467-473`, `model35.rs:367-373`), so shipped models are protected. The public wrappers can still silently compute the wrong result for another caller.

**Fix direction:** enforce `1..=128` in the shared shape rule or both public wrappers and the C entries, with 128/129/256 boundary tests. Do not merely document the limit after the launch.

### 5. Confirmed, medium-high: safe Rust buffer contracts are not consistently enforced

Several safe public wrappers rely on comments saying the caller's buffers are large enough instead of checking them. Examples:

- `Hip::embed`, `lib.rs:2190-2222`: no table, token-list or output size check, and no practical way to validate device-resident token ids before the gather;
- `Hip::rms_norm`, `lib.rs:2229-2251`: no input, weight or output size check;
- `Hip::router`, `lib.rs:3624-3652`, and `Hip::route_ds2`, `lib.rs:5334-5371`: top-k is checked, but the logits/probabilities/ids/weights buffer sizes are not;
- `Hip::silu_mul`, `lib.rs:3659-3664`, and `Hip::argmax`, `lib.rs:5595-5600`: no buffer size checks.

These are safe methods, so a short buffer can become a device out-of-bounds access rather than a typed error. The existing API-guard tests cover many other wrappers but not these examples. This needs a systematic wrapper audit, not another comment restating the caller's contract.

The C ABI has related fixed-shape gaps:

- `strata_hip_qk_norm_rope` does not require `hd <= 256` or even a non-null `gain` (`kernels.hip:8769-8777`), while `k_qk_norm_rope` writes `tmp[256]` (`kernels.hip:782-810`). The Rust wrapper's `check_rotated` supplies the width check, but the C entry itself does not satisfy the documented boundary policy. The rows form has the same issue.
- `strata_hip_router` and `strata_hip_router_fast_rows` do not cap `k` at 64 (`kernels.hip:8650-8660`, `10407-10413`), while the exact router keeps `sel[64]` and `sel_id[64]` (`kernels.hip:4668-4777`). Rust's `check_top_k` protects its callers; direct C callers are unprotected.
- Several launch-size computations can overflow before validation, for example `n + 7` in `strata_hip_silu_mul` (`kernels.hip:10600-10605`) and `n_max = n_pos0 + rows - 1` before the `rows < 1` check in `strata_hip_attention_split` (`kernels.hip:8986-9000`). `strata_hip_fill_zero` accepts zero and attempts a zero-block launch (`kernels.hip:10608-10613`). `strata_hip_logits_topk_scratch_ints` has no input validation (`kernels.hip:10839-10843`).

**Fix direction:** centralize shape/buffer validators and use them from both Rust and C where possible. Add one short-buffer test per public wrapper family and extreme-integer C ABI tests. Device-resident ids need either a documented trusted-producer contract or a device-side bounds/error word; a host comment alone is not validation.

### 6. Confirmed, medium: the CPU-pool error check can run before the last join, and reset leaves the error sticky

`step_rows_inner` returns early when `want_logits == false` (`model4.rs:4682-4684`). `step_rows` then reads the CPU error word (`model4.rs:3453-3473`) without first synchronising the stream. On that path there may be no later readback to prove that the last layer's join has run, so the host can read the old zero word and report success before a timeout or CPU failure is published. Residual download and tracing may synchronise some configurations, but they are not guaranteed.

Separately, `HipQwen4::reset` (`model4.rs:1305-1325`) clears sequence state but not `cpu_gen`, the join cell's error word, or `route_done`. Once `cpu_gen != 0`, every later `step_rows` checks the old error word. A CPU-pool failure therefore remains fatal after an ordinary sequence reset unless the model is reloaded or the state is explicitly quiesced and cleared. A failed fused route launch can similarly leave its block counter nonzero. No test covers retry after these failures.

**Fix direction:** define the recovery contract first. Before reading the error word, prove the relevant join completed (normally with a stream sync on the CPU-pool path). On reset, drop/wait for the old `Inflight`, synchronize, then clear the join error and fused-route counter, or deliberately mark the whole model as requiring reload and document that instead of pretending reset recovers it. Add failure-then-reset-then-success tests, including `want_logits = false`.

A related lifetime risk exists in `PinnedFetch::drop` (`lib.rs:7074-7078`): it ignores a wait timeout and frees the pinned buffer anyway, although the device may publish into it later. `Bounce::drop` and `ExpertStager::drop` also ignore synchronization errors (`lib.rs:6301-6307`, `expert_stage.rs:112-116`). On a failed quiesce, leaking the allocation with a logged error is safer than freeing memory a kernel may still write.

### 7. Confirmed, low/medium: BLAS destruction and creation-failure cleanup are incomplete

`strata_hip_blas_destroy` dereferences `h` without a null check (`blas.hip:51-63`), despite the C ABI's claim that every entry validates its arguments. Rust only destroys a valid non-null handle, so this is a direct-C boundary defect.

In `strata_hip_blas_create`, if `rocblas_create_handle` succeeds but `rocblas_set_stream` fails, the error branch executes `delete ctx` without `rocblas_destroy_handle(ctx->rb)` (`blas.hip:32-39`), leaking the successfully created handle.

**Fix direction:** make destruction null-safe and destroy every successfully initialized resource on every partial-construction path. Add creation-failure injection, not just a successful GEMM test.

### 8. Confirmed, low: the split-K Q8_128 pipeline reads an uninitialised next step on its last iteration

In `native_mmq128_kernel`, `Step nxt` is declared without initialization at `native_mmvq.cu:2789`. It is loaded only when `kb + 1 < kb1`, but `cur = nxt` executes unconditionally after the barrier at `native_mmvq.cu:2845-2847`. On the last iteration, that assignment reads an uninitialised struct even though `cur` is not used afterward. This is C++ undefined behaviour, although current parity tests pass and the value has no intended consumer.

**Fix direction:** assign `cur` only when a next step exists, or initialize `nxt` (for example from `cur`) before the loop. Keep the existing split-K scalar-reference test.

### 9. Confirmed, low: dead export and stale switch inventories

- `strata_hip_memcpy_d2d` is defined at `kernels.hip:7257-7260` but has no Rust FFI declaration, caller, or stub counterpart. Remove it as dead code or deliberately wire all three surfaces.
- A fresh scan against `strata-config/src/env.rs` found **12** kernel-read switches absent from the implemented registry: `STRATA_ATTN_V2`, `STRATA_HIP_NO_WMMA_ATTN`, `STRATA_IQ_STAGE_GRID`, `STRATA_IQ_STAGE_GRID_MMVQ`, `STRATA_MMQ128_NF`, `STRATA_MMQ_MINSTEPS`, `STRATA_MMQ_NF`, `STRATA_MMQ_WAVES`, `STRATA_MMVQ1`, `STRATA_NO_MMVQ_ROWS2`, `STRATA_Q20_MULTI1`, and `STRATA_TSUM`. `hip/README.md` says 13 and S13-R007 says 24, so both records are stale. Register the supported switches or explicitly classify the rest as unsupported tuning knobs, then update the counts.

## Lockless assessment

### The main constraint is ownership, not the presence of `Mutex`

`Hip` and `Buffer` are both marked `Sync` (`lib.rs:6250-6254`, `6749-6754`), but their safety comments assume one Hip per model and one call at a time. That assumption is not enforced by the types. Safe Rust can share them between threads.

Individual field mutexes do not make a whole operation safe:

- `rope_cfg_step` releases `rope_tables` when it returns a `RopeCfg` (`lib.rs:1181-1262`), before the caller launches the kernel. Another thread can rewrite the same table before that launch. A read/write lock around only the lookup would not fix it.
- `ExpertTable::view` returns a borrowed pointer after its host-map guard has been dropped (`mat.rs:150-169`). The pointer's segment must remain alive for the entire matvec, not just the lookup.
- GEMM scratch and the single stream require whole-operation exclusion even though the BLAS plan map itself has a mutex.
- Device output buffers are interior-mutable through `&Buffer`; their safety likewise depends on external sequence serialization.

Therefore **most operations should not simply be made lockless**. Under the intended one-Hip-per-model server they are already serialized correctly. Under the public safe API, the choices are to enforce that ownership in the type/system, or introduce real per-sequence contexts. Removing the remaining mutexes without one of those changes would introduce races.

### What is already lockless and should stay that way

- `PinnedFetch` uses generation words and acquire/release publication rather than events or mutexes. Its single-owner reuse rule is explicit: finish before the next begin. Preserve that rule and fix timeout/error handling rather than replacing it with a lock.
- `SpinPool::par_for` already uses an atomic packed claim and completion count. Its caller mutex only serializes regions; it is not a per-task lock. Add multi-caller and panic-path tests before changing it.
- Route counters, statistics, configuration flags and `RequestProbe` already use atomics. Some `SeqCst` operations could be relaxed after a memory-order review, but that is unlikely to be the performance lever.
- Stream order and HIP events already provide lock-free dependency management for staging and independent any-order groups. `any_order_flag` is thread-local, but it is valid only for the independently produced inputs documented at each call site; it is not a general license to reorder dependent work.

A useful non-finding for the single CPU join cell: before the next layer's CPU job is spawned, that layer's router publish/download waits on the stream behind the previous join (`model4.rs:4319-4356`, before the spawn at `4415` or `4621`). `ExpertPath` also makes pool imply the cached overlap path (`expert_path.rs:67-73`). Thus the next router readback acts as the previous join's consume acknowledgment in the normal path. The join findings above concern timeout agreement and error/retry handling, not an ordinary next-layer overwrite.

### Candidate conversions, in descending order of expected value

| Area | Can it be lockless? | Recommended design and caveat |
|---|---|---|
| CPU coordinator | **Yes, but fix correctness first** | Per-engine single-producer coordinator, or a sequence-numbered MPMC queue. Do not keep the current check-then-act slot protocol. |
| Expert residency reads | **Yes, read-mostly** | Publish an atomic residency snapshot per request/pass and refresh it at placement changes. `expert_on_host` currently takes the host-map mutex per id (`mat.rs:1172-1181`). Pointer views still need a lifetime lease; an atomic address alone is insufficient. |
| Staged host experts | **Yes, with leases** | Replace the long host-cache mutex guard with per-slot pin/lease counts and a short map lock. Eviction skips leased slots; chunk destruction waits for zero leases and stream quiescence. This preserves the current guarantee that staged bytes cannot move during CPU computation. |
| RoPE tables | **Yes, per sequence** | Move tables into sequence-owned contexts, or publish immutable generations and retire old buffers only after stream sync. Do not merely add an `RwLock` around the current lookup. |
| GEMM/BLAS scratch | **Yes, per worker/context** | Give each sequence/worker its own stream, scratch and BLAS plan context. The current shared scratch cannot be accessed lock-free concurrently. If the intended single-owner model remains, the existing uncontended mutex is not a meaningful bottleneck. |
| NemoChonk dense offload | **Small experiment possible** | `HipOffload::experts` already uses `try_lock` and falls back (`offload.rs:918-925`), while dense `matvec`, `matvec_group` and `ffn` block on `scratch` (`offload.rs:947`, `984`, `1020`). A `try_lock` plus CPU fallback is a small A/B experiment; exact-output evidence must be checked for every accepted kind. A per-worker scratch/stream pool is the cleaner but more memory-heavy option. Measure fallback rate and speed before keeping it. |
| Expert swap/resize | **No, not as an independent lock-free operation** | Table publication, segment lifetime and requests need a single ownership protocol and stream quiescence. `RequestScope` is a useful atomic probe, but check-and-act still needs the server's sequence lock or an equivalent read/write ownership protocol. |
| Server sequence mutex | **No, not for the current single-sequence engine** | It protects the actual sequence history/logits/state for the whole request. Multiple independent sequences would be a new subsystem with per-sequence contexts and shared read-only weights, not a lockless tweak; that needs explicit design approval. |

No speedup is claimed for these candidates. The existing profile attributes much of the remaining CPU-pool wait to DRAM bandwidth and launch/dependency gaps, so lock removal alone may be small or negative. Profile lock hold times and contention before choosing one.

## Recommended order of work

1. **Coordinator correctness:** permanent multi-producer regression test, then per-engine SPSC or a real MPMC queue.
2. **Join correctness:** consistent timeout decision, synchronized error readback, and defined reset/retry behavior.
3. **Process survival:** remove every `std::exit` from library error paths and preserve actual HIP errors; add subprocess fault injection.
4. **Boundary enforcement:** GDN width, safe Rust buffer sizes, C fixed-array limits and overflow/zero-grid cases.
5. **Recovery and cleanup:** BLAS partial construction/destruction, failed-quiesce buffer lifetime, the uninitialised Q8_128 step, dead export and switch registry.
6. **Only then lockless experiments:** residency snapshots and slot leases first, per-sequence RoPE/GEMM contexts second, and a measured NemoChonk `try_lock` fallback third.

## Numerical paths with no new finding

- Generic, grouped, split, tiled, WMMA and MLA attention showed no new barrier-divergence or packed-KV defect in the reviewed paths. Early returns were warp-uniform or occurred before block barriers. The active attention golden, split, grouped, packed-format and CPU-parity tests all passed.
- Exact and native matvec/IQ paths showed no new reduction-order mismatch in the active tests. The Q8_128 issue above is lifetime/initialization UB, not an observed numerical mismatch.
- The fused route publisher's grid counter is reset by the last contributing block and dependent launches are stream-ordered. Reviewed any-order groups are for independent shared-expert/matvec work; expanding any-order launching needs a new dependency proof.
- Empty MLA attention is refused by the entry contract (`n0 >= 1`), so its unguarded merge reciprocal is not an empty-row bug through that API.
- Documented exclusions are not newly discovered defects: IQ1_S and other unsupported kinds, `deepseek4`/`deepseek41` on HIP, vision, and real-file evidence for model files no longer present. Those paths remain unmeasured where the docs say so.

## Implementation status (2026-12-28)

All ADR 0060 correctness packages are integrated on `main` at `651b1d72`:

- switch registry: `4fb54cda`;
- bounded, panic-safe MPMC coordinator and CPU completion guard: `19de5e6a`;
- interdependent main+vendored C kernels (typed errors, one-wait CPU join, shape/product/grid guards): `d54a2e9e`;
- direct-C group-cap and RowSel guards: `77e5fa9e`;
- public buffer/device-content contracts and preserve-on-error allocation handling: `696d022d`;
- CPU-join recovery and source/destination staging lifetime preservation: `651b1d72`.

Parent review found and fixed additional issues beyond the initial report: worker and payload-destructor recursion, a missing-closure silent skip, early-layer error erasure, pinned source-chunk reuse, triple/IQ/`small_grid` overflows, a ROWS==1 spare-block regression, Q2_0 scale undercount, nonzero-offset expert stacks, and packed host mirrors. `Hip::embed` intentionally changed to a checked host-token API (a public breaking change); device-content wrappers now have explicit unsafe contracts and compile-fail doctests. These decisions are recorded in ADR 0060.

Host gates passed on the integrated trees: 23 coordinator + 7 spin-pool + 5 CPU-pool tests and all external coordinator repros; 19 API-guard + 4 join-target + 9 vendored-target invocations, then 21 API-guard + 9 vendored-target invocations after the direct-C follow-ups; workspace compilation and 16 compile-fail doctests; 18 host-cache + 11 shape + 4 KV-format + 21 expert-placement tests; 19 recovery host-cache + 1 join-status + 3 staging-plan tests; formatting, both Clippy policies and the unsafe policy. Host fault-injection cases passed. Device-gated cases were skipped in those host runs and were not hardware evidence.

The subsequent serial hardware run exposed two wrapper over-rejections. `636f87a3` corrected `hc_norm_rows` to require `rows*h*e` residual/output values but only shared `h*e` norm weights; `db08be52` corrected `mamba2_scan` to require the actual `di+cd+nh` projection width rather than `di*cd+nh`. Their scoped device tests passed. The final post-fix serial run on the code at `35c111d1` (docs checkpoint `7aa1817a`) then passed **542 tests, 0 failed, 58 ignored across 82 result summaries**, including the CPU-join, recovery, boundary, ROWS==1 spare-block and 16 doctest targets. A focused read-only review of the HC-norm/Mamba2 formulas and their siblings reported no finding. The broader boundary audit also found no additional correctness blockers; its stale `# Errors` contracts were corrected at `618ddaeb` (comments only, formatting and all 16 doctests pass). Ignored real-file, exhaustive and timing probes were not run. Full `scripts/ci.sh` subsequently passed at docs checkpoint `8b65bd40` in 570 s: **2,745 default tests passed (192 skipped) and 1,037 device-feature tests passed (8 skipped)**, with all other CI steps and spec coverage 760/780. **Real-file/timing A/B and ADR 0060 D8 lockless measurements remain unrun. No performance claim is made.**

Next gates, in order: separate real-file and join-launch A/B measurements, then the separately designed lockless candidates with contention evidence, output parity and A/B measurements. The user requested `sudo shutdown -h now` only after all work and background agents are complete.
