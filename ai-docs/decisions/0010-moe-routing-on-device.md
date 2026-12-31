# 0010: MoE routing on the device: tie order and margin

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)** (wgpu harness deleted).

**Decided:** the device top-k uses the CPU's tie order (larger probability first, lower index on equal values,
`strata_engine::moe`), and a device selection is accepted when it is a top-k of the CPU probabilities within 1e-5.

**Lesson that holds:** an f32 softmax cannot promise the CPU's exact selection on near-ties. A device test should check
the selection on its own (with a margin), not hide a wrong expert behind an output tolerance.
