# ADR 0035: HIP engines for the recurrent and small MoE architectures

Status: retired (HIP removed, ADR 0061). `lfm2moe`, `granitehybrid`, `bailingmoe3`, `nemotron_h_moe` and `gemma4` have
Vulkan engines.

Decided: one HIP engine per architecture, fast mode only, whole model on the device, tolerance against the CPU engine
instead of bit identity, slot files in the CPU engine's format, refusals by name so `auto` could fall back.

Still holds: device allocations are not zeroed, so recurrent state buffers (convolution windows, Mamba2 and KDA state)
must be cleared before the first token; an engine that starts clean without it does so by luck.
