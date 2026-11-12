# S24 HIP device paths for gpt-oss and the DeepSeek architectures (ADR 0025)

Status: **built for all five architectures, with chunked prefill for deepseek2/32 and gpt-oss** (deepseek2, deepseek32, gpt-oss with matrices on the device and the stateful core on the host; deepseek4 and deepseek41 through a matvec offload that does not speed them up). Open items are listed at the end. Built: the shared kernels (R001) and the `deepseek2` / `deepseek32` engine in `strata-hip` (R002, R003) wired into the server and `--device hip` (R004). Everything under "Plan" is not built.

HIP only (`strata-hip`, gfx1201); the wgpu engine keeps refusing these architectures by name. Evidence bar: HIP logits equal the CPU engine
bit for bit on every synthetic variant fixture and on real-file tokens (ADR 0025). The CPU engine is the oracle (it is checked against
llama.cpp in S17e-S17i).

- **S24-R001 Q8_0-activation kernels:** the exact matvecs for `Q4_0`, `Q5_0` and `MXFP4` weights (the `k_matvec_q80act_exact` kernel, kind
  codes 42, 43, 44, next to IQ4_NL and Q2_0) return the CPU engine's bits (`strata_gguf::vecdot::vec_dot_q8_0`) for every row, on
  shapes from one block to 9216 columns; `Mat` accepts the three kinds. `IQ1_S` still has no HIP kernel (Q4_1 and Q5_1 gained one, S01-R034) and are refused by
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
- **S24-R008 deepseek4 / deepseek41 on the device (matvec offload, synthetic):** `strata_engine::offload` (a registry of `MatvecOffload`s that
  `Matrix::matvec` / `matvec_seq` consult first; `matmul`, so the batched prefill, stays on the CPU) and `strata_hip::offload::HipOffload` (the
  exact-kernel matrices of the leading layers that fit the budget, recognised by the address of their weight bytes in the mapped file; a
  fused stack or the grouped `wo_a` by copy; a view that is not exactly one copy, and tensors of a kind with no exact kernel, stay on the CPU).
  `HipDeepseek4x` runs the unchanged CPU engine with the offload registered. Bit-identical to the CPU engine on the synthetic V4 and V4.1
  fixtures over 150 tokens (100 by batched prefill, 50 single tokens through the device), with thousands of products computed on the device
  (`deepseek4x_hip.rs`).
- **S24-R009 real files:** V4-Flash 0731 UD-Q4_K_XL (155 GB): the first 3 of 43 layers (50 matrices, 10.3 GiB, 11000 MiB budget) on the device,
  and the V4.1 UD-IQ1_S pack (233 GB): the exact-kernel matrices of the first 26 of 40 layers (317 matrices, 10.7 GiB; its IQ1_S routed experts
  have no kernel and stay on the CPU) on the device: five tokens each, every logit bit-identical to the CPU engine's, 570 and 2626 products
  computed on the device (`deepseek4x_real_hip.rs`, hand-run, one file at a time).
- **S24-R010 deepseek4 / deepseek41 in the server:** `HipEngine` serves both through `HipDeepseek4x` (greedy text equal to the CPU engine's, session
  reuse by snapshot, slot files) on the synthetic files: `crates/strata-server/tests/hip_deepseek4x.rs`. Only `--device hip` selects it;
  `--device auto` tries the HIP engine first since ADR 0026 stage 4 (S19-R117) except for these two architectures, which keep the CPU engine under `auto`.
- **Measured, and not a gain (`strata bench`, real V4-Flash UD-Q4_K_XL, 32-token prompt, 8 generated, 1 rep, warm page cache, alternating,
  repeated twice with identical numbers):** CPU engine 3.44 tok/s decode and 5.97 prefill; with the offload (3 of 43 layers on the device)
  2.89 decode and 5.64 prefill, i.e. **about 16% slower for decode**. The file is disk and memory-bandwidth bound (155 GB in 62 GB of RAM);
  the offload moves 3 layers' weights into video memory but adds a host round trip per product (about 114 per token). The V4.1 pack was
  not benchmarked. The offload exists so that the architectures are on the device as asked and checked bit for bit; it is not a speed
  feature, and a model small enough to sit mostly in video memory (none is on this machine) would be the case to measure.
- **S24-R011 gpt-oss chunked prefill:** `HipGptOss::prefill` runs the tokens in chunks of up to 16: every dense product of a chunk is one launch
  (`matvec_rows`, the routed experts through per-row expert ids), the attention core, routing and activation stay per token on the host; nine
  transfers a layer for any chunk size. The state it leaves, and the logits of the tokens after it, are bit-identical to feeding the tokens one at a
  time (`gptoss_hip.rs`, F32 and MXFP4 fixtures, splits 1, 2 and all layers, a prefill of 37 tokens = 16 + 16 + 5; and on the real gpt-oss-20b). Measured: gpt-oss-20b
  prefill 78.0 tok/s (54.0 token by token, CPU 28.3); decode unchanged at 44.5-45.9.
- **S24-R012 deepseek2 / deepseek32 chunked prefill:** `HipDeepseek2::prefill` runs chunks of up to 16 tokens: every product of a chunk is one launch
  (`matvec_rows`; the routed experts through per-row expert ids, the weighted sum, the shared and the dense experts all on the device), the attention
  core runs per token on the host; about nine transfers a layer for any chunk size. Bit-identical to feeding the tokens one at a time on the synthetic
  V2, lite, V3, V3.2 and legacy fixtures (splits 1, 2 and all layers, 37 tokens) and on the real DeepSeek-Coder-V2-Lite. Measured: prefill
  79.6 tok/s (39.9 token by token, CPU 22.6).

## Open
(Done since: the deepseek2 output head moved to the device when every layer is on it,: real DeepSeek-Coder-V2-Lite decode 29.9 -> 34.3 tok/s, still bit-identical; V4.1 offload measured warm and alternating at 1.33 tok/s decode against the CPU engine's 1.62, about 18% slower, like V4.)
- gpt-oss: the remaining time per token (about 22 ms) is launch latency (about 500 launches) and the seven transfers per layer; fusing the small kernels would be the next step.
  - the routed experts' weighted sum moved to the device (`k_moe_combine`: down bias add, routing-weight multiply, slot-order sum and the residual add with plain, not fused, operations, the same order as `GptOss::moe_combine`; the routing weights ride in the ids upload). It removes the down-products readback and the sum upload of every layer (2 of the ~4 host round trips a layer). Bit-identical on the synthetic variants and on the real 20b file (5 tokens, worst 0e0). `strata bench` 128/32, 12 GiB budget, 3 reps, alternating with the previous binary, twice: decode 46.2/46.5 -> 49.3/48.7 tok/s (about +6%), prefill unchanged (78.8-80.0). The activation (`swiglu_oai`, host `expf`) and the attention core and routing stay on the host: a device `expf` is not bit-identical to the host's, so moving them would give up the bit-identity this path is checked by; the remaining host round trips are the qkv readback and the router/gate-up pair.
  - (after a machine crash, so the machine was slower than the figures above): decode now issues one grouped launch for all selected experts' gate, one for up and one for down (`matvec_slots`/`matvec_rows`, as qwen3moe) instead of one per slot. Bit-identical on the synthetic variants and the real 20b file (5 tokens, worst 0e0). `strata bench` 128/32, 12 GiB budget: decode 33.4 vs 32.5 tok/s's HEAD (+3%, 2 reps, small), prefill unchanged. Tried and DROPPED: replacing the MXFP4 table lookup in `k_matvec_q80act_exact` with a packed-nibble shift (`mxfp4_value`): decode 29.4 and prefill 51.9 tok/s, slower on both.

The remaining gpt-oss fusion and the large-pack device runs are recorded as not feasible on this machine in `ai-docs/README.md` ("Not feasible on this machine").

## Plan notes (kept from the start; see the items above for what was built)

1. `deepseek2` and `deepseek32`: built (R002-R004). Open: token-batched prefill on the device, a real V3.2 file (only synthetic and the 16 GB
   4-layer Q8_0 file exist locally; the 4-layer file has not been run on the device), moving the head to the device.
3. `gpt-oss`: built (R005-R007). Open: fewer host round trips per layer, token-batched prefill.
4. `deepseek4` / `deepseek41`: built as a matvec offload (R008-R010) rather than a hand-split engine: the CPU code is unchanged, so there is no host/device seam to keep in step.
- **S24-R012 gpt-oss fast-mode device routing** (ADR 0031): in fast mode the decode path of `HipGptOss` adds the router bias, routes (`router_rows`) and applies `swiglu_oai` with the expert biases on the device (`k_swiglu_oai_ids`), leaving one readback per layer (the attention inputs). Tolerance, not bit-identity (`the_fast_mode_routes_and_activates_on_the_device_within_tolerance_of_the_cpu_engine`: worst 4e-6 of scale on the synthetic model); `STRATA_HIP_EXACT=1` keeps the R005 path. **Evidence (one run each, gpt-oss-20b MXFP4, 12288 MiB cap):** decode 62.6 to 76.8 tok/s at 64 context, 38 to 44 at 544. **Not done:** device attention, device prefill routing.
- **S24-R013 gpt-oss device attention** (ADR 0032): in fast mode with R012 on, an f32 unwindowed device KV cache and a head size dividing 256, the device layers run biases, rope, KV append and the sink-softmax attention (`k_attention_sink`, sliding window as a range start) on the device for decode and chunked prefill; slot state, `truncate_to`, `reset` and `kv_usage` go through `dense_seq`. Tolerance, not bit-identity (synthetic worst 3e-6; `the_device_attention_prefills_saves_restores_and_rolls_back_like_the_cpu_engine`). **Evidence (one run each, gpt-oss-20b MXFP4, 12288 MiB cap):** decode 124/119/96 tok/s at 64/512/2048 prompt tokens, prefill 215-231 tok/s. **Not done:** packed KV formats and the KV window (host core), device prefill routing, the VRAM planner does not count the cache.
- **S24-R014 deepseek2 fast-mode device routing, experts and MLA attention** (ADR 0033): in fast mode `HipDeepseek2` routes on the device (`k_route_ds2`: softmax or sigmoid gating, selection bias, expert groups, normalisation, scale), runs the selected experts as expert-indexed launches with `combine_pairs`, and, for the split `attn_k_b`/`attn_v_b` layout without an indexer, runs the MLA attention on the device (latent cache per layer, `k_mla_q`, per-head absorption and expansion through the indexed launch, a split-cells attention kernel with a merge); slot state, `truncate_to`, `kv_usage` through the device cache. Tolerance, not bit-identity (`the_fast_mode_routes_and_runs_the_experts_on_the_device_within_tolerance_of_the_cpu_engine`: 1e-6 to 3e-3 of scale over seven synthetic variants, including the new `wide_mla` ones; `the_device_mla_attention_prefills_saves_restores_and_rolls_back_like_the_cpu_engine`). **Evidence (one run each, GLM-4.7-Flash UD-IQ2_M, 12288 MiB cap):** decode 62/60/50 tok/s at 64/512/2048 prompt tokens, prefill 112-133 tok/s. **Not done:** V3.2 indexer, packed KV formats and window (legacy `attn_kv_b` since R022).
- **S24-R015 gpt-oss grouped prompt chunks** (ADR 0034): with R012/R013 on and MXFP4 (or another grouped kind) experts, `HipGptOss` takes prefill chunks of 256 rows: device routing, grouped experts, `swiglu_oai` per pair, weighted combine with the down biases and the residual (`k_moe_combine_rows`), attention in pieces of 16 rows. **Evidence (gpt-oss-20b MXFP4, 12288 MiB cap, 2 reps):** prefill 231 to about 1000 tok/s, decode unchanged. **Not done:** the exact-mode prefill keeps 16-row chunks.
- **S24-R016 deepseek2 grouped prompt chunks** (ADR 0034): with R014's device MLA attention and routing on and grouped-capable experts and fast matrices everywhere, `HipDeepseek2` takes prefill chunks of 256 rows: batched MLA (`k_mla_cache_rows`, row-wise `k_mla_q`, grouped per-head absorption and expansion, split attention over rows in pieces of 16) and grouped routed experts. **Evidence (GLM-4.7-Flash UD-IQ2_M, 12288 MiB cap, 2 reps):** prefill 130 to 527 tok/s at 512 tokens, 380 at 2048; synthetic `wide_mla` 2e-7 of scale. **Not done:** the V3.2 indexer (legacy `attn_kv_b` since R022).
- **S24-R017 lfm2moe on HIP** (ADR 0035): `HipLfm2` runs the whole model on the device in fast mode (short convolution kernel, QK-norm rope, device KV cache, sink-softmax attention, device routing, expert-indexed launches), refuses exact mode, a KV window, non-f32 KV, unsupported expert kinds and models that do not fit (`plan_fit`), has no rollback, and shares the CPU engine's slot format. `HipLoadError::Unsupported` makes `--device auto` use the CPU engine. Tolerance, not bit identity (`tests/lfm2_hip.rs`: 3.6e-4 of scale on the synthetic Q8_0-expert fixture). **Evidence (LFM2.5-8B-A1B Q4_K_M, 12288 MiB cap, one run):** decode 254 tok/s (CPU engine 27), prefill 176 to 274 tok/s token by token. **Batched prompt path (same day):** prefill 920-1150 tok/s (512/2048-token prompts, 2 reps). **Not done:** none beyond ADR 0035's list.
- **S24-R018 granitehybrid on HIP** (ADR 0035): `HipGranite` (`granite.rs`) with the shared device Mamba2 mixer (`mamba2.rs`), same contract as R017 (whole model, fast mode only, `plan_fit`, no rollback, CPU slot format, `Unsupported` falls back to the CPU engine). Tolerance (`tests/granite_hip.rs`: 1.2e-6 of scale on the synthetic Q8_0-expert fixture). **Evidence (Granite-4.0-H-Tiny Q4_K_M, 12288 MiB cap, one run):** decode 123 tok/s (CPU engine 27), prefill 103 to 127 tok/s token by token, 64-token text identical to the CPU engine's. **Batched prompt path (same day):** prefill 380-460 tok/s.
- **S24-R019 bailingmoe3 on HIP** (ADR 0035): `HipBailing` (`bailing.rs`, with `mla.rs`), same contract as R017/R018, KDA layers through `k_kda_step`/`k_kda_out`, MLA layers through the device MLA step with the per-head sigmoid gate, MoE with groups. Tolerance (`tests/bailing_hip.rs`: 5e-3 of scale on the synthetic Q8_0 fixture). **Evidence (Ling-3.0-tiny Q4_K_M, 12288 MiB cap, one run):** decode 127 tok/s (CPU engine 37), prefill 118 to 133 tok/s token by token. **Batched prompt path (same day):** prefill 890-980 tok/s. **Not done:** `nemotron_h` and `gemma4` have no HIP engine (they do not fit this card).
- **S24-R020 nemotron_h_moe on HIP** (ADR 0035): `HipNemotron` (`nemotron.rs`) on the shared Mamba2 mixer, same contract as R017..R019. Tolerance (`tests/nemotron_hip.rs`: 1.8e-7 of scale on the synthetic Q8_0-expert fixture). **Not run on a real file** (23.6 GB needed, 14.8 GB available: `plan_fit` refuses it); latent projections and dense-FFN blocks are untested. Token-by-token prefill only.
- **S24-R021 gemma4 on HIP** (ADR 0035): `HipGemma4` (`gemma4.rs`), same contract as R017..R020 (whole model, fast mode only, `plan_fit`, no rollback, CPU slot format, `Unsupported` falls back to the CPU engine). Tolerance (`tests/gemma4_hip.rs`: 2.2e-3 of scale on the synthetic Q8_0-expert fixture, dominated by the binary16-rounded GELU). **Not run on a real file** (the 16.9 GB file does not fit the 14.8 GB available: `plan_fit` refuses it); only synthetic layers are covered. Token-by-token prefill only.
- **S24-R022 deepseek2 legacy `attn_kv_b` on the device MLA attention** (ADR 0033 addendum): the unsplit tensor is split at load (value half as stored, key half requantised to Q8_0), then the R014/R016 device path runs unchanged. Tolerance (`legacy wide` synthetic variant: 1.8e-2 of scale, threshold 5e-2). **Evidence (DeepSeek-Coder-V2-Lite Q4_K_M, 12288 MiB cap, 2 reps):** decode 32 to 127/118 tok/s, prefill 63 to 477/707 tok/s at 64/512 prompt tokens; greedy chat diverges from the CPU engine after about 170 tokens at a near tie. **Not done:** the V3.2 indexer, packed KV formats and window.
- **S24-R023 split-KV attention in fast mode** (ADR 0036): decode and prompt-chunk attention over f32 caches with at least 384 cells run as per-chunk partials plus a merge (`k_attn_split_part`, `k_attn_tile_part`, `k_attn_split_merge`), for every engine that calls `attention`, `attention_rows(_gated)` or `attention_sink`. Tolerance, not bit-identity (`tests/attention_split_hip.rs`: 3e-7 of scale against an f64 reference over six head layouts, decode, chunks, window, sinks, gate). **Evidence (12288 MiB cap, 2048-token prompt, 2 reps):** Qwen3-4B decode 72.5 to 96, prefill 1825 to about 2270 tok/s; gpt-oss-20b decode 96 to 121 tok/s. **Matrix-core prompt chunks (same day, ADR 0036 addendum):** gfx12 WMMA attention for chunks of 16 rows or more (`k_attn_wmma_part`, binary16 operands, 3e-4 of scale in the test), Qwen3-4B prefill 2610 to 3400 tok/s; `STRATA_HIP_NO_WMMA_ATTN=1` disables it.
