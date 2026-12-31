# ADR 0032: gpt-oss attention and KV cache on the HIP device

Status: retired (HIP removed, ADR 0061). The Vulkan `gpt-oss` engine replaces this path.

Decided: attention with sinks and the sliding window ran over a device KV cache in fast mode; slot files stayed the CPU
engine's format.

Still holds: a device cache must save and restore as the host `SeqState`, so a slot moves between engines.
