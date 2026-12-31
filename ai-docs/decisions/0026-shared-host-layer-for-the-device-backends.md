# 0026: One request path above the device engine

Status: **accepted; the two-backend premise ended with [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)**, and
what survives is below.
[0062](0062-one-vulkan-engine-trait.md) replaces "there is no generic device engine".

**Context:** the two former backends implemented the same request algorithm twice (reuse, drafting, prefill, snapshots),
while their kernel code shared nothing.

**Decision:**
- **Stage 1:** synthetic GGUF writers for device tests are neutral, in `strata-testkit/src/device`.
- **Stage 2:** `ExpertStats` is defined once in `strata-engine` (`expert_plan.rs`).
- **Stage 3:** the request path is written once in `strata-server/src/device_seq.rs`: `trait DeviceSeq` (one live
  sequence: step, prefill, window, rollback, slots, KV and stats) and `run_request` (prefix reuse, MTP and lookup
  drafting, chunked prefill around a `strata_prefix` pin, checkpoints, session save). `vulkan.rs` implements it for
  `VkSeq`. The trait is server-local because its error mapping targets server types. There is no generic device engine;
  load, unload, locking and the expert tier stay in `vulkan.rs`.
- **Stage 4:** `--device auto` tries Vulkan, then the CPU engine, and reports why it skipped Vulkan (S19-R117).

**Why the trait stays with one backend:** the "invalidated if one backend remains" condition has happened. The trait is
kept because its mock drives the rollback, damaged-session and checkpoint branches in unit tests that a real device cannot
inject.

**Alternatives:** merge the backend crates (no code saved); one kernel trait (the execution models differ); implement
the trait on model types (backend calls need downcasting).

**Invalidated if** the trait stops being used by the mock tests, or an engine needs several live sequences per model
(`DeviceSeq` assumes one).
