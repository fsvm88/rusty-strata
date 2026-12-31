# 0025 - Device paths for gpt-oss and the DeepSeek architectures (HIP only)

Status: **superseded by ADR 0061** (HIP backend retired 2026-12-31; these architectures now have Vulkan engines in
`research/vulkan-port-queue.md` items 9-11 and 17-18). Historical status: accepted (user: "Lets do the device paths for gpt-oss and deepseek"). Supersedes the "no device path until a later
decision says otherwise" clause of ADR 0024.

**Decision.**
1. **HIP only.** `strata-hip` (gfx1201) gets the new architectures, one at a time, in this order: `deepseek2` (V2/V3, with `deepseek32`
   after it, the indexer's top-k on the host first), `gpt-oss`, then `deepseek4` / `deepseek41`. The wgpu engine (`--device gpu`) keeps
   refusing them by name; WGSL is a follow-up only if asked for.
2. **Evidence bar** (the one the five existing architectures meet, ADR 0019): HIP logits equal the CPU engine **bit for bit** on the
   synthetic `tiny_*` fixtures (every variant fixture, not only the default) and on a few real-file tokens. No llama.cpp run is needed:
   the CPU engine is the oracle, and is itself checked against llama.cpp (S17e-S17i). Device `exp`/`sigmoid`/`softplus`/`sqrt`/`cos`/`sin`
   must give the host libm's bits (the cause of the earlier `cosf` mismatch, ADR 0019 14th/16th).
3. **Same layering as the existing engines:** the largest leading layer prefix that fits the VRAM budget runs on the device, the rest
   and the head on the CPU (layer split); the 12 GB test cap applies; real-file tests run one at a time with `--exact`.
4. **V4/V4.1 seam:** the matrices (`project`, `out_proj`, router, experts) go to the device, the stateful core (compressors, Engram,
   kv sources, candidate groups, hyper-connection mixes) stays on the host. Expected gain is small or none: the real files are disk
   bound (about 1.4 tok/s, 62 GB RAM, S17i U2); the device path is for completeness and for smaller files.
5. **Every step is hand-measured honestly:** the HIP tests need a device (CI builds the HIP crate with and without the feature and runs
   its tests where a device exists); speeds are recorded only when measured on the real file.

**Alternatives considered.** WGSL as well (rejected for now: twice the kernels, and the wgpu engine cannot match the CPU's order
bit for bit on K-quants); a host-driven "matvecs only" device path for every architecture (rejected for deepseek2/gpt-oss: per-token
round trips would cost more than they save; kept for V4/V4.1 where the core is stateful and small).

**Invalidated if** a kernel cannot reproduce the CPU's summation order (then that tensor type stays on the CPU and the engine refuses
the file by name, as the legacy Q4_0..Q5_1 kinds do today), or if the layer split gives no speed-up on any real file.

**Outcome.** All five built; V4/V4.1 use a generic matvec offload (`strata_engine::offload`) instead of the planned hand-split seam: the CPU engine runs unchanged, so bit-identity holds by construction and there is nothing to keep in step with the CPU code. It is slower than the CPU engine on the real V4-Flash file (2.89 vs 3.44 tok/s), as the decision predicted; it stayed as a correctness path behind `--device hip` only until 2026-12-27, when it was removed (the user's cleanup; last in `25b1a013`). `HipOffload` itself serves `nemochonk` (ADR 0058).

**Progress.**: `deepseek2`/`deepseek32` done on HIP (S24-R001..R004); `gpt-oss` done (S24-R005..R007).
