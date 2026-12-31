# 0025: Device paths for gpt-oss and the DeepSeek architectures

Status: **the HIP engines are retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)**; the architectures
have Vulkan engines. The seam below is live.

**Context:** some architectures keep a stateful core (compressors, hyper-connection mixes, caches) that is small and hard
to port, while the dense matrices are where device work pays.

**Decision (live):** the **matrix products made elsewhere** seam. `strata_engine::offload` lets a device run chosen
weight matrices while the CPU engine runs unchanged, and `gptoss`/`deepseek2` can take a layer's attention state from
products computed by a device engine. Vulkan uses it for `deepseek4`/`deepseek41` (host-stateful matvec offload) and for
`nemochonk`.

**Alternatives:** hand-split the engine between host and device (two copies of the logic to keep in step); offload for
every architecture (per-token round trips cost more than they save where the core is not stateful).

**Lesson:** on a disk-bound model the offload was slower than the CPU engine (2.89 against 3.44 tok/s on V4-Flash, HIP).

**Invalidated if** the seam stops being used by any device engine.
