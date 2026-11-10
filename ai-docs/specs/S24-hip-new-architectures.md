# S24 HIP device paths for gpt-oss and the DeepSeek architectures (ADR 0025)

Status: **built for all five architectures** (deepseek2, deepseek32, gpt-oss with matrices on the device and the stateful core on the host; deepseek4 and deepseek41 through a matvec offload that does not speed them up). Open items are listed at the end. Built: the shared kernels (R001) and the `deepseek2` / `deepseek32` engine in `strata-hip` (R002, R003) wired into the server and `--device hip` (R004). Everything under "Plan" is not built.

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
  difference 0 (`deepseek2_real_hip.rs`, hand-run). The real V3.2 4-layer Q8_0 file (16 GB; 3 of 4 layers fit the 11000 MiB budget, the indexer's
  matrices included) is bit-identical on five tokens, and on a 2100-token prompt (seed 32) at positions 2047, 2048, 2060 and 2099, where the indexer
  selects 2048 of the cells on the host (`the_real_v32_indexer_selects_on_the_device_past_its_window_bit_for_bit`, 358 s).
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
  files) on the synthetic F32 and MXFP4 files: `crates/strata-server/tests/hip_gptoss.rs`. Measured (`strata bench`, gpt-oss-20b, 128-token prompt, 32 generated, 2 reps, all 24 layers on the
  device): decode **45.9 tok/s** against the CPU engine's 11.3, prefill 54.0 against its batched 28.3. Two changes took it there from 23.7 / 28.0, both
  bit-identical: the exact Q8_0 matvec kernel now uses eight threads per row (one per accumulator lane of the CPU's dot, the lanes combined in the CPU's
  order through shuffles), and a layer makes seven transfers instead of about twenty-two (the projections, every expert's gate and up, and every expert's
  down come back in one readback each, through sub-buffer views; the experts' activations go up in one upload and are quantised in one launch).
  `rocprofv3` before the change: 12.5 ms of kernels in a 36 ms step, the rest launch and copy latency. The activation (`swiglu_oai`) stays on
  the host on purpose: the device `expf` was checked against the host's on 60 million inputs and one differed, so a device activation would not be
  bit-identical.

## Open
(Done since: the deepseek2 output head moved to the device when every layer is on it,: real DeepSeek-Coder-V2-Lite decode 29.9 -> 34.3 tok/s, still bit-identical; V4.1 offload measured warm and alternating at 1.33 tok/s decode against the CPU engine's 1.62, about 18% slower, like V4.)
- Token-batched prefill on the device for deepseek2/32/gpt-oss (they feed one token at a time; the device prefill is still faster than the CPU's: 54 vs 28 tok/s for gpt-oss, 40 vs 23 for dsv2-lite).
- gpt-oss: the remaining time per token (about 22 ms) is launch latency (about 500 launches) and the seven transfers per layer; fusing the small kernels would be the next step.

## Plan notes (kept from the start; see the items above for what was built)

1. `deepseek2` and `deepseek32`: built (R002-R004). Open: token-batched prefill on the device, a real V3.2 file (only synthetic and the 16 GB
   4-layer Q8_0 file exist locally; the 4-layer file has not been run on the device), moving the head to the device.
3. `gpt-oss`: built (R005-R007). Open: fewer host round trips per layer, token-batched prefill.
4. `deepseek4` / `deepseek41`: built as a matvec offload (R008-R010) rather than a hand-split engine: the CPU code is unchanged, so there is no host/device seam to keep in step.
