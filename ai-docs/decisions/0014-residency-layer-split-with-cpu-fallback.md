# 0014: CPU fallback by layer split

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)** (the split engine was wgpu; the Vulkan
engines have no layer split).

**Decided:** when a model does not fit, run a prefix of layers on the device and the rest on the CPU, instead of
streaming experts inside a token.

**Lesson that holds:** fetching a missing expert inside one device submission needs a readback between layers. The
Vulkan `qwen4exp` engine pays that on its partial-cache path and keeps an expert slot pool ([0021](0021-hip-per-expert-placement.md)).
