# 0015: Device selection at start

Status: accepted. The backend is Vulkan ([0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)).

**Context:** the server needs `--device` without linking a GPU stack into every build and without changing engines
behind the user's back.

**Decision:**
1. The choice is made at start and says why. `cpu` (the default) never probes the GPU. `vulkan` starts the device engine
   or refuses with one reason. `auto` starts the device engine when it can, else the CPU engine with the reason
   (S19-R117). The server does not switch engines while running. The one exception is `nemochonk`'s matvec offload under
   `auto`, which is retried at every load (S27-R011).
2. The policy (`strata-server/src/device.rs`: `DeviceKind`, typed `Refusal`s, `choose`) is compiled in every build; the
   engine (`vulkan.rs`) is behind the `vulkan` feature.
3. The Vulkan engine shares the request path with its tests' mock through `device_seq.rs` (0026).
4. The server leaks the mapped GGUF once per Vulkan engine (`Box::leak`) to get a `'static` engine without `unsafe`;
   unload and load reuse the mapping and rebuild the device state.

**Alternatives:** switching engines per request (caches and slots are per engine, and output would change with no visible
reason); a GPU stack in the default build; a self-referential struct with `unsafe` (the CPU engine's pattern).

**Invalidated if** one process loads and unloads many model files (then the leak matters).
