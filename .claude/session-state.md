# Session state (crash-resume journal)

Updated (S19 G2c and G3a: typed errors and device-loss state, shared arena, N-layer stack with head and argmax).
HEAD `941ca54` (the G2b part 2 commit). **Everything below is uncommitted, by request.** `scripts/ci.sh` exit 0 with a GPU
adapter and exit 0 with `STRATA_TEST_GPU=0` (572 passed, 0 failed, 25 ignored; spec coverage 360/373, S19 41/46).

**Uncommitted now:** `ai-docs/specs/S19-gpu-backend.md` (R035..R046 with status and test plan), `S11`, `architecture.md`,
`ai-docs/README.md`, `ai-docs/decisions/0012-*.md` (new), `glossary.md`, `CLAUDE.md` (state line and counts); crate
`strata-gpu`: `src/gpu.rs` (errors, scopes, device-loss state, buffer checks), `src/scratch.rs` (new arena), `src/stack.rs`
(new), `src/graph.rs` (copy nodes, checked execute), `src/attn.rs`, `src/layer.rs`, `src/moe_layer.rs` (device types, arena),
`src/ops.rs` (argmax op and host runner), `src/shaders/argmax.wgsl` (new), `src/act.rs` deleted, `src/lib.rs`, `src/matvec.rs`;
tests: `tests/gpu_errors.rs` (new), `tests/stack.rs` (new), `tests/vram.rs` (new, ignored), `tests/common/check.rs` (new, the
quant-flip and routing checks moved out of `dense_layer.rs` and `moe_layer.rs`), `tests/bench.rs` (`bench_stack`, ignored).

**Resume with:** `scripts/ci.sh`, then read `ai-docs/specs/S19-gpu-backend.md` ("G2c and G3a status"), then pick from Open.

## Current state
- Working (test-only, not a backend): CPU reference engine for `qwen35moe`, `qwen4exp` (real files), `qwen3moe`, `qwen2moe`,
  `mixtral` (synthetic); server; CLI; AVX2 kernels; `strata-gpu` spike, G1 dense layer, G2 MoE layer, G2b integer kernels for
  every type with a CPU integer kernel, and G2c/G3a: typed errors, device-loss state, shared arena, `Stack` (N layers, head,
  argmax, one submission and one readback per token).
- Not built: model loader (G3b), residency with a RAM fallback (G3c), prefill, sampling beyond greedy, device embedding,
  HIP backend, expert offload/cache, KV resident window, adaptive expert tier, VRAM elastic reserve, connect apps.

## Open (none blocked on the user unless marked)
- GPU (S19): G3b (loader and real file runs), G3c (residency, RAM fallback), G4 (full-model greedy parity over a corpus), G5
  (`--device` in config). Open decisions for the maintainer: whether WGSL counts as non-Rust code (ADR 0002); the IQ2_S layout
  (aligned reads, a format decision); flip bound across seeds (S19-R034).
- Memory finding (S19-R040): after dropping four separate bench layers, process VRAM kept a ~72 MB plateau (30 -> 102 MB; 106 MB
  after a second cycle). Cause not identified. Dropping a buffer the GPU still reads (in flight) is not tested.
- Device loss: forced with `Gpu::destroy` only; the wgpu callback path and a real driver loss are not tested.
- The stack test has no quant-flip token (24 tokens at 512 hidden): the flip-aware path is covered by the single-layer tests only.
- S17c-U12 (qwen2moe Q8_0 seed deviation), MTP speed, SPM O7/O8/O9, S12/S14 leftovers: unchanged from before.

## Findings to remember
- `Graph::execute` now returns `Result`; mid-graph copies end a compute pass (test traces only; timing covers the first pass).
- Argmax needs finite logits (WGSL leaves NaN unspecified); the tests assert finiteness.
- Process VRAM (`drm-memory-vram` in `/proc/self/fdinfo`) is the per-process view; `/sys/class/drm/card1/device/mem_info_vram_used`
  is card-wide and includes `strata.service`. The service stayed `active` with `loaded: false` through every run.
