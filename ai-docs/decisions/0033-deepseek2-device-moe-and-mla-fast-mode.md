# ADR 0033: deepseek2 routing, experts and MLA attention on the HIP device

Status: retired (HIP removed, ADR 0061). The Vulkan `deepseek2`/`deepseek32` engine replaces this path.

Decided: routing, routed experts and latent-cache MLA attention ran on the device in fast mode; the legacy unsplit
`attn_kv_b` was split at load (its key half requantised to Q8_0, not bit-identical).

Still holds: a one-block-per-head attention with a serial loop over cells is latency bound and falls with context;
splitting the cells across blocks removes that.
