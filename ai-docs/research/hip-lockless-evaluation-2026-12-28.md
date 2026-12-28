# HIP lockless candidate evaluation, 2026-12-28

Status: **design review complete; measurements in progress**. This note evaluates ADR 0060 D8 separately from the integrated correctness work. No lockless prototype is integrated on `main`, and no performance claim is made. The authorized server has one sequence; a multi-sequence server subsystem and a public `Sync`-breaking redesign are not authorized.

## Evidence status

- Correctness integration, serial HIP tests, full CI, and two read-only boundary/formula audits are complete; see `hip-kernel-sweep-2026-12-28.md` and ADR 0060.
- Real-file parity passed on the hardened tree for Bonsai Q2_0 (64/64 layers, 5/5 top-1, worst relative 7.706881500780582e-3 under 13,824 MiB), Qwen4 UD-Q5_K_XL (21/40 layers, all five rows bit-identical, 0/5 top-1 mismatches under 13,824 MiB), and NemoChonk HIP replies/slots. NemoChonk known replies and automatic store passed; slot save/restore/rewind/cold replies and all slot hashes matched, with zero failed device calls and device products confirmed in every arm.
- Three isolated read-only design reviews covered residency/leases, RoPE/GEMM ownership, and NemoChonk `try_lock`. Their concerns and proposed gates are recorded below. Reviewers ran no device tests or benchmarks.
- Join-old arm `8fc8d34d` was parent-reviewed and its device oracle ran serially: **1 passed, 3 failed**. Pre-deadline inclusion passed; CPU-failure omission, combine failure/timeout behavior, and the >256 publication race failed as predicted. This is evidence of the old arm's known defects, not a new regression in the hardened tree. The identical hardened-arm oracle then passed **4/4** (149.77 s), including the >256 publication/reset race. The paired result is old-fused **1/4** versus hardened **4/4**, confirming the D3 correctness fix on the same oracle. Any parity-valid A/B remains pending. Real-file parity logs are under `/tmp/opencode/hip60-real/`; old log is `/home/falcon/.local/share/opencode/shell/38df9d6de049271a1ae2d33d2e61eaa2e9ac00e0/sh_2bad96520001cCBK8csJjobNWY.out`, hardened log is `/home/falcon/.local/share/opencode/shell/38df9d6de049271a1ae2d33d2e61eaa2e9ac00e0/sh_2badbdd470015epF3wIIaXk1hz.out`.
- Prototype implementation/review outcomes: NemoChonk's forced device test failed at `offload_fault_tests.rs:231` because the FFN case returned false before incrementing contention (left 2, expected 3); independent review also blocks real-file opt-in use on poison/in-flight quiesce and missing mixed/prompt parity. RoPE independent review says not safe to run as written (failed-sync poisoning/test cleanup, runtime transitions, real lease/cap tests, counters, and off-path overhead). Residency independent review says do not enable leases or D8 benchmarks (ABA epoch, mutating release errors, integrated tests, default-off O(slots) scans, and stats accuracy). All remain unintegrated; candidate-specific contention/parity/A/B results are pending or blocked as stated, not claimed.
- Candidate-specific contention counters, candidate parity, and candidate A/B timings are **not yet results** until their logs are linked here.

## Candidate 1: residency snapshots and slot leases

**Design finding.** A crate-private lease-first prototype is technically possible in `mat.rs`, `host_cache.rs`, `expert_stage.rs`, and `cpu_pool.rs`, without changing the public API. An atomic address alone is insufficient: eviction and reuse need a lease/ABA protocol. A per-request snapshot is not sufficient for host-cache reads because residency can change between layers inside a request; snapshots must refresh at each mutation or use per-entry generations. Stager source lifetimes and D6 preserve/poison behavior must remain intact.

**Contention question.** The server holds `Loaded.seq` for a request. CPU-pool guards can be long, but a long guard with no waiter is not contention. Measure per-matrix table/cache and engine policy lock acquisitions, contended attempts, wait/hold time, thread overlap, CPU-pool on/off, warm/cold cache, staged prefill, and swap/shrink pressure. Distinguish the single-owner stager/event protocol from a mutex bottleneck.

**Required parity gate.** Existing staged-vs-zero-copy, preload/swap, CPU-pool deterministic/spin-vs-rayon, host-cache victim/drop-plan, and D6 recovery tests must retain their bit/tolerance contracts. Any lease prototype also needs leased-slot eviction/shrink/reuse refusal, release on panic/error, stale-generation/ABA rejection, and poison preservation tests.

**A/B gate.** Compare the unmodified and prototype arms on the same real Qwen4 file, fixed profile/placement, int8 KV, 16 threads, and documented VRAM budget. Measure decode and staged prefill separately with rotated paired repetitions and a null twin. Record lease/snapshot counts, peak leased bytes, eviction skips, and lock waits. Reject if there is no material contention, no repeatable gain above noise, a parity/recovery failure, or a design that requires unauthorized concurrent sequences.

**Current decision:** pending measurement; no prototype integrated.

## Candidate 2: RoPE tables and GEMM/BLAS contexts

**Design finding.** Full sequence-owned RoPE plus GEMM/BLAS contexts are not a minimal lockless change. `Hip` has one stream; `GemmState` owns mutable scratch, a BLAS handle/workspace, and plan state. Separate contexts need stream dependencies and additional workspace/scratch accounted by the VRAM planner. Threading contexts through engines or adding independent server sequences exceeds D8's authorized scope. The existing single-sequence lock is expected to be uncontended, but that is not yet measured.

A narrow RoPE-only immutable-generation prototype is technically possible behind the existing public API. It would key tables by scaling generation and the existing table key, use launch-scoped leases, and retire buffers only after successful stream sync; failed quiescence must preserve allocations. It would not make GEMM/BLAS scratch concurrent or make arbitrary concurrent `Hip` calls safe. The review also identified a possible old-scaling table insertion because config and table locks are separate and `TableKey` lacks a scaling generation; this is a lifetime/correctness question, not evidence of a performance win.

**Contention question.** Instrument `rope_args`, `rope`, `rope_tables`, and `gemm.inner` acquisitions, contended attempts, wait/hold time, table grows/rewrites/uploads, GEMM scratch growth and handle creation. Measure representative dense/Bonsai and Qwen4 prefill/decode on the authorized single-sequence server. Do not use an illegal concurrent-`Hip` microbenchmark as evidence that the current API is safe.

**Required parity gate.** Existing exact RoPE/CPU tests, all row/indexer/MLA call paths, scaling changes, GEMM shared/unshared bit identity, MMQ tests, and whole-model logits must remain unchanged. Any new retirement path needs event/order tests proving no free before successful sync, plus allocation/leak accounting and failed-sync preservation.

**A/B gate.** Measure any narrow RoPE prototype against the unmodified arm with rotated paired prompt/decode runs, table/retirement bytes and sync counts, and a null twin. Full per-sequence GEMM/BLAS contexts are rejected by scope unless separately authorized; do not claim an A/B result for an unbuilt subsystem. Reject a narrow prototype if it has no demonstrated contention/lifetime benefit, adds hot-path sync or unbounded memory, changes bits, or loses in paired timing.

**Current decision:** full contexts rejected by authorized scope; narrow RoPE generation and contention measurements pending.

## Candidate 3: NemoChonk dense-offload `try_lock`

**Design finding.** `HipOffload::scratch` is a mutex around shared dense scratch and the shared stream. A `WouldBlock` result can return `false` before touching outputs, counters, the stream, or device-failure state, allowing the existing CPU fallback. Contention must not increment `failed_calls`, which the real-file harness uses to detect actual device failures. Poisoned-lock behavior needs an explicit recovery/refusal policy. The server FIFO and sequence lock serialize normal requests; the review found no normal single-request path that contends this dense scratch mutex, so the expected fallback rate is zero but is unmeasured.

**Contention question.** Count `WouldBlock` attempts separately from actual device failures and measure blocking-lock wait time in the baseline. Run the real NemoChonk file with identical config/reserve in both arms, plus a deterministic synthetic contention test that holds scratch and verifies fallback. Record device products, actual failed calls, contention fallbacks, and thread overlap.

**Required parity gate.** Forced-contention tests must prove false leaves output untouched, actual failure counters do not increase, the contention counter increases, CPU fallback logits are bit-identical, and poisoned-lock behavior is defined. Existing all-device/CPU synthetic tests and real-file known replies/slot hashes must pass. Real-file equality with zero fallbacks does not prove mixed-path parity; label that distinction.

**A/B gate.** Compare blocking-lock and `try_lock` binaries on the same real file/config with rotated paired prompt/decode measurements. Record fallback rate and actual device-failure count. Reject if fallback is never exercised outside the synthetic test, there is no repeatable gain, or mixed-path parity/poison behavior is not proven.

**Current decision:** pending measurement; no prototype integrated.

## Join-launch measurement (correctness cost, not a lockless candidate)

The whole-series `d5d5acf0` versus hardened `e94e9246` comparison must be labeled as such. A join-specific experimental old-fused arm must differ only in the old `k_cpu_join`/`k_combine_join_gate` bodies and launch sequences, with parent diff review and parity before timing. Use identical Qwen4 model/profile/KV/CPU-pool/VRAM settings, rotated paired repetitions, reply hashes, and launch counts if available. The old arm's known race must be reported; invalid or non-parity runs cannot support a performance claim.

## Close-out rule

Link exact commands, binary hashes, logs, parity results, contention counters, and paired timing summaries here. Mark every unrun or invalid arm honestly. Update ADR 0060, the sweep report, architecture/README/history, and `.claude/session-state.md` with the final accept/reject decisions. Confirm every test, build, and subagent has finished before the requested `sudo shutdown -h now`.
