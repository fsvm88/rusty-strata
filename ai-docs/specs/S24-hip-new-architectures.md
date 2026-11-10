# S24 HIP device paths for gpt-oss and the DeepSeek architectures (ADR 0025)

Status: **in progress.** Built: the shared kernels (R001) and the `deepseek2` / `deepseek32` engine in `strata-hip` (R002, R003; not yet
wired into the server or `--device hip`). Everything under "Plan" is not built.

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
  difference 0 (`deepseek2_real_hip.rs`, hand-run). Speed is not yet measured.

## Plan (not built beyond the items above)

1. `deepseek2` and `deepseek32`: engine built (R002, R003); to do: the server and `--device hip` wiring, speed.
3. `gpt-oss`: biased matvecs, sink attention and the window on the host core or a device kernel, `swiglu_oai`.
4. `deepseek4` / `deepseek41`: matrices on the device, the compressors, Engram, kv sources and hyper-connection on the host.
