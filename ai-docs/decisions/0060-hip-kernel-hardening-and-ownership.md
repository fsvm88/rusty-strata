# ADR 0060: HIP kernel hardening and operation ownership

Status: the HIP decisions are retired (ADR 0061). D2 is live.

Decided after a sweep of the HIP crate: tests first; typed errors instead of process exits (D4); one shape contract at
every public boundary (D5); quiesce before freeing memory a queued kernel may touch (D6); a complete environment
registry (D7, live as S13-R007: every variable read is listed in `strata-config/src/env.rs`). D8, lockless experiments on
the HIP engine, was not evaluated by measurement. D3 was a HIP join protocol.

**D2, live:** the CPU coordinator (`strata-engine/src/spin_pool.rs`, used by the Vulkan Qwen4 CPU-miss path) is one
process-global consumer behind a bounded MPMC `crossbeam-queue` `ArrayQueue` (capacity 256). A full queue backpressures
producers, no accepted job is dropped, shutdown drains accepted jobs and runs late submissions on the caller, a job
submitted by the worker runs inline, and a panicking job does not kill the consumer
(`strata-engine/tests/coordinator_regression.rs`). Alternatives: a producer mutex; a coordinator per engine (more
threads contending for DRAM); an unbounded queue.
