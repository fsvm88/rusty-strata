# ADR 0060: HIP kernel hardening and operation ownership

Status: **accepted; correctness packages integrated at `651b1d72` (2026-12-28), serial HIP gate passed at `35c111d1` (542 passed, 0 failed, 58 ignored), full CI passed at `8b65bd40` (2,745 default + 1,037 device tests), real-file A/B and D8 evaluation pending; both read-only audits found no further correctness blockers**. Supersedes no earlier ADR; implements the findings in `research/hip-kernel-sweep-2026-12-28.md`.

## Context

The HIP sweep found one reproduced multi-producer job-loss failure and several code-confirmed defects in CPU/GPU joining, IQ error handling, public shape validation and failure recovery. The active suite passes 447 tests, but it does not cover those interleavings and boundaries. The same review found that mutex removal is unsafe without an operation-ownership design: streams, scratch buffers, expert tables and sequence state have lifetime and dependency requirements that atomic loads alone do not solve.

The user authorized DeepSeek sub-agents in independent worktrees to fix the findings. The parent reviews every diff and runs integration gates. Correctness changes and lockless experiments are deliberately separate.

## Decisions

### D1. Tests before code, small packages, parent integration

Every package starts with a failing regression test or a characterisation test that demonstrates the old defect. Packages own disjoint files where possible. Agents do not run device tests or the full CI script concurrently; the parent runs scoped tests, device tests serially, formatting, Clippy and finally `scripts/ci.sh`. Every numerical kernel change keeps its existing bit-identity or tolerance contract. Unmeasured performance claims are forbidden.

### D2. The coordinator uses one bounded MPMC queue

Replace the check-then-act `ready` slot with `crossbeam-queue = "0.3.14"` and its bounded `ArrayQueue`, retaining one process-global consumer so CPU oversubscription does not increase. Producers retry a full queue with `spin_loop`/`yield_now`, preserving backpressure instead of dropping jobs. Parking uses a recheck after announcing the parked state, so a push between the empty check and the park cannot be missed. Shutdown rejects new **queue** submissions and runs them on the caller, while accepted queued jobs drain before the worker exits; no accepted job may be silently discarded.

Alternatives considered:

- **Producer mutex:** smallest correct patch, but does not meet the lockless goal.
- **Coordinator per engine:** simple SPSC, but multiplies worker threads and DRAM contention.
- **`SegQueue`:** MPMC but unbounded and allocates segments on the hot path.
- **A new hand-written sequence queue:** avoidable concurrency risk.

`ArrayQueue` was selected because it is bounded, MPMC and lock-free, with fixed allocation and explicit full-queue backpressure. Version 0.3.14 is pinned. Its API and lock-free classification were checked against crates.io and docs.rs on 2026-12-28.

The external stress test becomes a permanent test: multiple producers, every accepted job executed exactly once, no duplicate or lost id, and no `Inflight` left waiting. Single-producer ordering and idle-parking tests remain.

A submission from the coordinator worker itself runs inline, depth-first, rather than waiting for space in the queue that only that worker drains. This deliberately runs recursive work before the outer job returns and ahead of already queued jobs; external producers retain MPMC queue order and backpressure. Shutdown rejects new **queue** submissions and runs them on the caller, while accepted queued jobs drain before the worker exits. Every execution path contains job unwinds and panic-payload destruction so one bad job cannot kill the sole consumer or bypass later accepted work.

`cpu_pool::spawn` also has an armed completion guard: any unwind before normal publication zeroes the result, publishes status `2` and the generation with release order, and sets the `Inflight` done flag. Multi-task `SpinPool::par_for` contains caller and worker task panics, accounts for every claimed index, clears the region and erased closure before re-raising the first panic on the caller, and records a defensive panic rather than silently skipping an index if the closure is unexpectedly absent. These are correctness semantics, not a claim that panicking numerical work produces a usable partial result.

### D3. CPU join has one wait decision and one status word

Do not use a grid barrier: workgroups are not guaranteed to be co-resident. Split each joining operation into:

1. a one-workgroup wait kernel that polls the pinned generation until publication or the existing bounded deadline; and
2. the existing stream-ordered combine/join kernel, which reads one consistent status and therefore includes or omits the CPU result uniformly in every workgroup.

The pinned error word is the status: `0` includes the result, `1` is a device timeout, `2` is a CPU-job failure. The wait kernel writes `1` only on timeout and otherwise leaves a CPU-written `2` intact. The combine reads the status with system-scope acquire order. No new grid-wide counter or cooperative launch is needed.

Before each new spawn, the host reads the previous join's status **after the previous join's consume acknowledgment**. A nonzero status is returned immediately and left untouched; only status zero may be cleared for the new job. In the normal layer sequence, the next router publish/download is stream-ordered after the previous join and is awaited before the next spawn; that is the acknowledgment. This check-before-clear rule is essential: an unconditional clear at the next layer would erase a non-final layer's timeout or CPU failure before `step_rows` reads it. Reset takes the old `Inflight`, synchronises, and only then clears both join words and the fused-route counter. This avoids stale-error retries, lost early-layer failures, and clearing a word a previous kernel still reads.

The extra wait launch is a correctness-first cost. Compare it against the old fused launch on the real harness before deciding whether a more complicated single-launch status protocol is justified. The old per-workgroup polling and block-0-only error store are removed.

Tests cover publication before, at and after the deadline, more than 256 outputs, CPU failure, timeout, and reset followed by a successful step. Recovery tests also prove that a non-final-layer failure is reported rather than erased by the next spawn. Every workgroup must make the same include/omit decision, and every timeout must be visible to the caller.

### D4. Library errors are values, never process exits

No library path may call `std::exit`, `abort` or an equivalent process-termination shortcut. `validate.h` gains a small typed `HipFailure` carrying the actual HIP or validation code. IQ and native launch helpers throw that type; C entry points catch it before their generic fallback and return its code. Unsupported kinds and malformed arguments retain the existing `2001..=2011` classes instead of being collapsed into `hipErrorInvalidValue`.

`blas.hip` destruction is null-safe, and every partial construction destroys the resources already created. The split-K Q8_128 pipeline assigns its next step only when that step exists (or initializes it), removing the last-iteration uninitialised read.

Fault-injection tests run in subprocesses where process survival itself is asserted. Existing numerical parity tests remain unchanged.

### D5. One shape contract at every boundary

- GDN delta accepts only `1..=128` head width in the shared Rust shape rule, public wrappers and C entries. The model loaders' existing refusal remains as defense in depth.
- QK norm/rope requires non-null gains and `hd <= 256` in C as well as Rust. Exact and fast routers require `k <= 64` in C as well as Rust.
- Safe public Rust wrappers validate every source and destination range they expose, starting with `embed`, `rms_norm`, `router`, `route_ds2`, `silu_mul` and `argmax`, then their sibling forms. Existing `shapes` helpers are reused rather than adding another arithmetic convention.
- `Hip::embed` intentionally makes a **public breaking API change**: the old device-resident token-id buffer plus count became host `tokens: &[i32]` plus a device staging buffer `token_buf` (with `kind`, `table`, `out`, `e`). Every host id is validated against the actual table row count before uploading its exact little-endian bytes into `token_buf` and launching the gather, with no download or host synchronisation. Production call sites are migrated to the new signature; this intended break must not be reverted silently.
- C launch-size arithmetic is checked before it can overflow, and zero-work grids are either documented no-ops or rejected before launch. `logits_topk_scratch_ints` validates its input like the other capacity queries.
- Device-produced ids either have a documented trusted-producer proof at the caller or a device-side bounds/error path. A comment alone is not considered validation.
- Device-resident ids, cell lists, expert scales and pointer/tile tables that a host wrapper cannot range-check without a synchronisation are explicit `pub unsafe fn` APIs with rustdoc `# Safety` contracts and internal `SAFETY:` proofs (`RowSel::with_experts`/`with_table`, `Hip::matvec_rows`, `matvec_q8k_pair_rows`, `mmvq_ids`, `mmvq_grouped`, `bucket_matvec`, `expert_split`, `scale_wts_by_expert`, `swiglu_oai_ids`/`swiglu_oai_pairs`, `moe_combine`/`moe_combine_rows`, `attention`, `attention_cell_rows`, `mla_attention_split`), as are the raw-address `upload_from_pinned`/`download_to_pinned` copies. Host-checkable shapes, buffer lengths and table lengths stay validated in those wrappers. Safe route-table builders (`group_build`, `bucket_build`, `RouteCounts::note`) keep device-side bounds/skip guards, and the crate-private trusted fast paths (`Mat` launches, `HipOffload::launch`, `GroupBufs::experts`, `ExpertStager::tables`) carry their producer invariants and audited callers. Compile-fail doctests pin the unsafe boundary.

Each fix gets a short-buffer, bad-shape or extreme-integer regression test; host-checkable table/cell cases also exercise the unsafe wrappers' remaining checks, and safe builders' negative/out-of-range ids stay covered. No numerical path is changed merely to make validation easier.

### D6. Failure readback and destruction are quiesced

The CPU error word is read only after the relevant join is known complete; the `want_logits = false` path can no longer return before that proof. Reset has an explicit recovery contract: wait for old work, synchronise, clear state, then allow a successful new step. If the intended contract is instead “this model must reload,” that must be explicit and tested rather than leaving a sticky accidental failure.

A failed quiesce must not free **or reuse** memory a queued copy or kernel may still read or write. `Buffer` gains an internal preserve-on-error flag: normal destruction is unchanged, while the failed path deliberately leaks the allocation and leaves its accounting allocated. `PinnedFetch`, bounce buffers and expert-staging slots use it on failed waits/synchronization. Expert staging must preserve the pinned host-cache **source** chunks referenced by pending copies as well as its destination scratch and pointer tables, and poison the affected cache/stager against eviction, reuse or new work until explicit reload/recovery; preserving only the destination leaves a source use-after-free. This is an intentional, logged error-path leak, not a normal-memory regression.

### D7. Dead code and the environment registry are closed

Remove the uncalled `strata_hip_memcpy_d2d` export rather than adding a new unused API. Register all 12 currently unregistered kernel-read switches with their real defaults and meanings, and extend the registry completeness test to scan the HIP/C++ source extensions as well as `.rs`, so this cannot drift again. Update the sweep report, HIP README and S13-R007 with the measured new count.

### D8. Lockless work is a separate measured follow-up

The correctness packages above do not remove stream, scratch, expert-resize or sequence serialization. In particular, `Hip`/`Buffer` thread-safety comments must not be used as evidence that arbitrary concurrent calls are safe. This ADR does not authorize a public `Sync`-breaking redesign in the correctness series.

After the correctness gate, evaluate independently:

1. atomic per-request residency snapshots and per-slot leases for staged experts;
2. sequence-owned RoPE tables and GEMM/BLAS contexts, or immutable table generations retired after stream sync;
3. NemoChonk dense-offload `try_lock` with CPU fallback, measuring fallback rate, output equality and speed.

Each needs a design note, contention evidence, output-parity gate and A/B measurement. A candidate that does not pay is recorded and rejected. Multiple independent server sequences are a new subsystem and are not authorized here. The isolated reviews and live evidence ledger are in `research/hip-lockless-evaluation-2026-12-28.md`; design review is complete, measurements and final decisions are pending.

## Alternatives considered

- **Only patch the reproduced coordinator failure:** leaves the join race, process exits and public memory-safety gaps intact.
- **Make everything lockless immediately:** confuses atomic data access with operation ownership and would introduce use-after-free and stream-order races.
- **A grid-wide join barrier:** can deadlock when not all workgroups are resident.
- **Keep process exit as a device-loss policy:** prevents the embedder from handling the error and contradicts the crate's typed-error API.

## What would invalidate this ADR

- The MPMC queue or join protocol loses/reorders an accepted job, permits mixed workgroup decisions, or deadlocks under the stress tests.
- A supposedly typed error still terminates the process or loses its actual code.
- A public safe wrapper can still reach an out-of-bounds device access with a short buffer or unsupported shape.
- A failed quiesce frees memory that a later kernel write can reach.
- A lockless candidate changes numerical output beyond its existing contract or loses in the measured A/B without another correctness benefit.
