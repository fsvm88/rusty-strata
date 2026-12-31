# 0029: Fast native matvec mode on HIP

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)**.

**Decided:** a default "fast" kernel mode within tolerance of the CPU engine, with an exact mode for tests.

**Lessons that hold:** one thread per row with the CPU's arithmetic order used about a fifth of the card's bandwidth;
kernels with whole warps per row and coalesced loads doubled decode speed. Device speed and bit equality with the CPU are
separate goals, so keep the exactness tests on their own path.
