# S24 HIP device paths for gpt-oss and the DeepSeek architectures (ADR 0025)

Status: **started.** Only the shared kernels (R001) are built; no architecture is on the device yet. Everything below this line is
planned, not built, and says so.

HIP only (`strata-hip`, gfx1201); the wgpu engine keeps refusing these architectures by name. Evidence bar: HIP logits equal the CPU engine
bit for bit on every synthetic variant fixture and on real-file tokens (ADR 0025). The CPU engine is the oracle (it is checked against
llama.cpp in S17e-S17i).

- **S24-R001 Q8_0-activation kernels:** the exact matvecs for `Q4_0`, `Q5_0` and `MXFP4` weights (the `k_matvec_q80act_exact` kernel, kind
  codes 42, 43, 44, next to IQ4_NL and Q2_0) return the CPU engine's bits (`strata_gguf::vecdot::vec_dot_q8_0`) for every row, on
  shapes from one block to 9216 columns; `Mat` accepts the three kinds. `Q4_1`, `Q5_1` and `IQ1_S` still have no HIP kernel and are refused by
  name.

## Plan (not built)

1. `deepseek2` (V2, lite, V3; the legacy `attn_kv_b` layout): matrices on the device (query, latent key/value, `wo`, router, dense, shared
   and routed experts), the stateful attention core on the host from the CPU engine, layer split with the CPU tail.
2. `deepseek32` on top of 1 (indexer matrices on the device, top-k on the host).
3. `gpt-oss`: biased matvecs, sink attention and the window on the host core or a device kernel, `swiglu_oai`.
4. `deepseek4` / `deepseek41`: matrices on the device, the compressors, Engram, kv sources and hyper-connection on the host.
