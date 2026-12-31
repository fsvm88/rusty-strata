# 0016: `qwen4exp` and `qwen35moe` on the wgpu device

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)**. Both families have Vulkan engines
(`strata-vulkan`, `qwen4.rs` and `qwen35.rs`).

**Decided:** keep the embedding and per-layer-embedding block on the host, and run a layer prefix on the device.

**Lesson that holds:** device attention can be dense inside the engine's `dense_limit`; beyond it the sparse indexer is
needed.
