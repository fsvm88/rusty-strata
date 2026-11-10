# S24 HIP device paths for gpt-oss and the DeepSeek architectures (ADR 0025)

Status: **in progress** (deepseek2, deepseek32 and gpt-oss done; deepseek4 and deepseek41 not). Built: the shared kernels (R001) and the `deepseek2` / `deepseek32` engine in `strata-hip` (R002, R003) wired into the server and `--device hip` (R004). Everything under "Plan" is not built.

HIP only (`strata-hip`, gfx1201); the wgpu engine keeps refusing these architectures by name. Evidence bar: HIP logits equal the CPU engine
bit for bit on every synthetic variant fixture and on real-file tokens (ADR 0025). The CPU engine is the oracle (it is checked against
llama.cpp in S17e-S17i).

- **S24-R001 Q8_0-activation kernels:** the exact matvecs for `Q4_0`, `Q5_0` and `MXFP4` weights (the `k_matvec_q80act_exact` kernel, kind
  codes 42, 43, 44, next to IQ4_NL and Q2_0) return the CPU engine's bits (`strata_gguf::vecdot::vec_dot_q8_0`) for every row, on
  shapes from one block to 9216 columns; `Mat` accepts the three kinds. `Q4_1`, `Q5_1` and `IQ1_S` still have no HIP kernel and are refused by
  name.
- **S24-R002 deepseek2 engine, synthetic:** `HipDeepseek2` (`crates/strata-hip/src/deepseek2.rs`) runs the first `split` layers' matrix products on the device
  (query and latent key/value projections, the V3.2 indexer's, `wo`, router, dense, shared and routed experts, through `Mat`'s exact kernels)
  and the stateful attention core and the routing on the host through the CPU engine's own code (`Deepseek2::attend_projected`,
  `Deepseek2::route_logits`; the latent cache is the host `SeqState`); the CPU engine runs the remaining layers and the head. Every logit is
  bit-identical to the CPU engine's on the synthetic V2, lite, V3, V3.2 and legacy-`attn_kv_b` fixtures at splits 1, 2, 4 and all layers
  (`deepseek2_hip.rs`; skips without a device).
- **S24-R003 deepseek2 engine, real file:** the real DeepSeek-Coder-V2-Lite Q4_K_M file (Q4_K attention and experts, Q5_0/Q8_0 down experts,
  Q6_K head) with all 27 layers on the device (`plan_split`, 11000 MiB budget) is bit-identical to the CPU engine on five tokens, worst logit
  difference 0 (`deepseek2_real_hip.rs`, hand-run).
- **S24-R004 deepseek2 in the server:** `HipEngine` loads `deepseek2` and `deepseek32` files (`LoadedModel::Deepseek2`, layer split by `plan_split`
  under the VRAM budget), serves them through the `Engine` trait with greedy text equal to the CPU engine's, prefix reuse by position rollback
  (`truncate_to` on the host cache) and slot files (the host `SeqState`, `Slot::encode_deepseek2`) on the synthetic V2, lite, V3 and V3.2
  files (`crates/strata-server/tests/hip_deepseek2.rs`). The wgpu engine (`--device gpu`) still refuses these architectures by name.
  No per-expert placement, KV window or lookup/MTP drafts for them (those options are refused or ignored as for the other HIP families
  where they do not apply).
- **Measured (`strata bench`, DeepSeek-Coder-V2-Lite Q4_K_M, 128-token prompt, 32 generated, 2 reps, RX 9070 XT, 8 threads
  pinned to one CCD, all 27 layers on the device):** decode 29.9 tok/s against the CPU engine's 15.1; prefill 39.4 tok/s against the CPU
  engine's 22.6. The device path runs the prompt one token at a time (no token batching yet); the attention core and the routing are on
  the host, so each layer costs two host round trips. A 1.7-2x gain on this file; no further tuning done.
- **S24-R005 gpt-oss engine, synthetic:** `HipGptOss` (`crates/strata-hip/src/gptoss.rs`) runs the first `split` layers' matrix products on the device
  (attention projections, `wo` with its bias, the router, the routed experts' gate, up and down: MXFP4 through the exact kernels of R001),
  and with every layer on the device the output head too. The attention core (rotation, cache, sinks, window), the routing, the experts'
  biases with `swiglu_oai` (an `expf`, kept on the host so it gives the host libm's bits) and the weighted sum are the CPU engine's own code
  (`GptOss::attend_projected`, `route_logits`, `expert_activation`, `moe_combine`). Bit-identical to the CPU engine on the synthetic F32
  and MXFP4 fixtures at splits 1, 2 and all layers over 40 tokens (past the window): `gptoss_hip.rs`.
- **S24-R006 gpt-oss engine, real file:** the real gpt-oss-20b MXFP4 file (Q8_0 attention and head, MXFP4 experts, F32 biases) with all 24
  layers and the head on the device (`plan_split`, 11000 MiB budget) is bit-identical to the CPU engine on five tokens, worst logit
  difference 0 (`gptoss_real_hip.rs`, hand-run).
- **S24-R007 gpt-oss in the server:** `HipEngine` serves `gpt-oss` (greedy text equal to the CPU engine's, prefix reuse by rollback, slot
  files) on the synthetic F32 and MXFP4 files: `crates/strata-server/tests/hip_gptoss.rs`. Measured (`strata bench`, gpt-oss-20b,
  128-token prompt, 32 generated, 2 reps, all 24 layers on the device): decode 23.7 tok/s against the CPU engine's 11.3; prefill 28.0 tok/s,
  level with the CPU engine's batched prefill (28.3), because the device path feeds one token at a time. The device could read a token's
  weights in a few milliseconds; the 42 ms per token are the host round trips (about four syncs per layer) and the host-side core, not
  the kernels. Not tuned.

## Plan (not built beyond the items above)

1. `deepseek2` and `deepseek32`: built (R002-R004). Open: token-batched prefill on the device, a real V3.2 file (only synthetic and the 16 GB
   4-layer Q8_0 file exist locally; the 4-layer file has not been run on the device), moving the head to the device.
3. `gpt-oss`: built (R005-R007). Open: fewer host round trips per layer, token-batched prefill.
4. `deepseek4` / `deepseek41`: matrices on the device, the compressors, Engram, kv sources and hyper-connection on the host.
