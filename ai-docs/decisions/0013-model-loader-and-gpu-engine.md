# 0013: Device model loader and engine (wgpu)

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)** (`strata-gpu` deleted).

**Decided:** the CPU engine's loader validates a file and the device only uploads; the VRAM budget is checked before
anything is allocated; the F16/BF16 router input is rounded as the CPU does.

**Lesson that holds:** reusing the CPU loader keeps refusals identical between engines.
