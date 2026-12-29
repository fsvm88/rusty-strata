# `deepseek4` / `deepseek41` on Vulkan (queue items 17 and 18)

Status 2026-12-29: **first device path built on the CPU engines, synthetic-only; server/CLI wiring and a native
Vulkan graph remain open.** The CPU engines (`strata-engine::deepseek4`, `deepseek41`) own the whole stateful graph
exactly: hyper-connections with Sinkhorn, sliding window plus compressed blocks (ratio 4/128), lightning indexer and
block selection, attention sinks, grouped output projection, sqrt-softplus/hash routing, shared expert and clamped
SwiGLU; deepseek41 adds Engram/ngram hashing and candidate selection. Their real packs are 155 GB / 233 GB and absent
here, so the gate is synthetic parity and the speed/memory question is explicitly open.

## First device path (2026-12-29)

`crates/strata-vulkan/src/deepseek4_offload.rs` adds `Deepseek4Vk` and `Deepseek41Vk`:

- `VkF32Offload` implements the existing `strata_engine::offload::MatvecOffload` hook (no CPU engine or server API
  changes), lazily uploads an F32 matrix on its first product, caches it by data slice/geometry (512 MiB budget,
  matrices over budget stay on the CPU), and runs `matvec_f32_t` on Vulkan; matrices not held return `false` and the
  CPU path is untouched. Device products count in `calls`.
- The wrappers keep the CPU model/state and expose the `strata-vulkan` engine surface (`open`, `step`, `prefill`,
  `reset`, `positions`, `state`/`install_state`, `slot_bytes`/`load_slot` using `Slot::encode_deepseek4` /
  `encode_deepseek41`, `vocab`, `n_layer`, `n_expert`, `kv_bytes`, `slot_bytes_estimate`, `device_calls`).
  `prefill` steps tokens sequentially so every matrix product sees the offload; context/token validation is in the
  wrapper. `kv_bytes` reports the host state layers; `KvUsage` wiring in the server is still open.
- Only F32 matrices are offloaded (the synthetic fixtures are all F32 except the hash table); quantised real-pack
  kinds would need the native kernels and expert store.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek4_offload`: **2 passed**.
  - synthetic `deepseek4` (seed 2): prefill 5 tokens + next token vs CPU worst rel **6.954e-7** (top-1 equal),
    **1,008 device calls**, slot encode/restore next token parity <2e-4.
  - synthetic `deepseek41` (seed 7): prefill 5 tokens + next token vs CPU worst rel **8.539e-7** (top-1 equal),
    **973 device calls**, slot encode/restore next token parity <2e-4.
- clippy clean on `strata-vulkan` lib/tests (scoped).
- Not yet done: server `VulkanModel`/`device_select`/CLI wiring and server tests, native Vulkan kernels for the
  graph (currently host exact with F32 matvec offload), non-F32 kinds, real-file parity/speed (packs absent), memory
  planning for the real 155/233 GB packs. Full `scripts/ci.sh` for items 17/18 is pending until those close.
