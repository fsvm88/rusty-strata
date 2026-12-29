# `deepseek4` / `deepseek41` on Vulkan (queue items 17 and 18)

Status 2026-12-29: **done on the first device-path gate: synthetic-only host-stateful CPU graphs with F32 Vulkan
matvec offload, engine/server/device_select wired; a native Vulkan graph, non-F32 kinds and real-file/speed/memory
evidence remain open/documented.** The CPU engines (`strata-engine::deepseek4`, `deepseek41`) own the whole stateful graph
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


## Server and device-selection wiring (2026-12-29)

The `VulkanModel` enum, `VulkanBackedEngine::build`, `open_with` architecture/f32-KV checks and `device.rs`
`vulkan_attempt` accept `Arch::Deepseek4` and `Arch::Deepseek41` (f32 KV only; qwen4 expert/profile/governor options
stay refused by name; `slot_encoder` saves the CPU `deepseek4`/`deepseek41` kinds; `KvUsage` reports host bytes).
No CLI code change was needed: `--device vulkan`/`auto` reach the server engine through the shared device policy.
Added `crates/strata-server/tests/vulkan_deepseek4.rs` and updated `device_select.rs`:

- deepseek4 engine greedy 8 tokens vs CPU: `[88, 88, 88, 88, 63, 69, 21, 34]` equal; deepseek41:
  `[69, 79, 66, 59, 76, 37, 3, 78]` equal.
- slots save / restore / resave identical for both.
- deepseek4 context overflow is the typed `ContextFull { pos: 5, max: 4 }`.
- `cargo test -p strata-server --features vulkan --test vulkan_deepseek4 -- --nocapture`: **5 passed**;
  `cargo test -p strata-server --features vulkan --test device_select -- --test-threads=1`: **41 passed**; scoped
  clippy clean.
- Closure caveats: the engine is a host-stateful F32 matrix offload (not native Vulkan graph kernels); non-F32 kinds
  and expert store are not wired; the real 155 GB/233 GB packs are absent and speed/memory are unmeasured.

- Full `scripts/ci.sh` green on `7a91095a` (after server wiring + device_select test fix): **511 s, 2,910 default passed
  (1 slow, 207 skipped), 1,122 device passed (8 skipped), 760/780 requirements**.
