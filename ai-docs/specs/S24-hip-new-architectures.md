# S24 HIP device paths for gpt-oss and the DeepSeek architectures (ADR 0025)

Status: **retired by ADR 0061 (2026-12-31)**: the HIP backend `strata-hip` was deleted; the corresponding architectures
are on the Vulkan engine (`research/vulkan-port-queue.md` items 9-11 and 17-18). Historical status: **built for deepseek2,
deepseek32 and gpt-oss, with chunked prefill** (matrices on the device and the stateful core on the host); the matvec
offload of deepseek4 and deepseek41 did not speed them up and was removed on 2026-12-27. Open items are listed at the end. Built: the shared kernels (R001) and the `deepseek2` / `deepseek32` engine in `strata-hip` (R002, R003) wired into the server and `--device hip` (R004). Everything under "Plan" is not built.

Requirements not individually marked retired still describe behaviour that applies to Vulkan, pending review
(`../research/spec-coverage-after-retirement.md`).

HIP only (`strata-hip`, gfx1201); the wgpu engine keeps refusing these architectures by name. **Plan accounting:** every `plan_fit`/`plan_split` counts the device caches and prompt-chunk scratch before a load: the three whole-model plans (`granitehybrid`, `lfm2moe`, `bailingmoe3`) add the batched 16-row score block and the recurrent state and expose `plan_fit_bytes` (tests load a 1M-context model and compare it with `live_device_bytes`); `deepseek2` and `gptoss` take the context and count the latent/KV cache and chunk scratch (a 1M context that used to pass on weights alone is refused); `nemotron_h` counts its Mamba2 state, and `qwen35moe`/`moe` their chunk score blocks. Evidence bar: HIP logits equal the CPU engine
bit for bit on every synthetic variant fixture and on real-file tokens (ADR 0025). The CPU engine is the oracle (it is checked against
llama.cpp in S17e-S17i).

- **S24-R001 Q8_0-activation kernels:** the exact matvecs for `Q4_0`, `Q5_0` and `MXFP4` weights (the `k_matvec_q80act_exact` kernel, kind
  codes 42, 43, 44, next to IQ4_NL and Q2_0) return the CPU engine's bits (`strata_gguf::vecdot::vec_dot_q8_0`) for every row, on
  shapes from one block to 9216 columns; `Mat` accepts the three kinds. `IQ1_S` still has no HIP kernel (Q4_1 and Q5_1 gained one, S01-R034) and are refused by
  name.
- S24-R002 (retired, ADR 0061) **deepseek2 engine, synthetic:** `HipDeepseek2` (`crates/strata-hip/src/deepseek2.rs`) runs the first `split` layers' matrix products on the device
  (query and latent key/value projections, the V3.2 indexer's, `wo`, router, dense, shared and routed experts, through `Mat`'s exact kernels)
  and the stateful attention core and the routing on the host through the CPU engine's own code (`Deepseek2::attend_projected`,
  `Deepseek2::route_logits`; the latent cache is the host `SeqState`); the CPU engine runs the remaining layers and the head. Every logit is
  bit-identical to the CPU engine's on the synthetic V2, lite, V3, V3.2 and legacy-`attn_kv_b` fixtures at splits 1, 2, 4 and all layers
  (`deepseek2_hip.rs`; skips without a device).
- S24-R003 (informative) **deepseek2 engine, real file:** the real DeepSeek-Coder-V2-Lite Q4_K_M file (Q4_K attention and experts, Q5_0/Q8_0 down experts,
  Q6_K head) with all 27 layers on the device (`plan_split`, 11000 MiB budget) is bit-identical to the CPU engine on five tokens, worst logit
  difference 0 (`deepseek2_real_hip.rs`, hand-run). The real V3.2 4-layer Q8_0 file (16 GB; 3 of 4 layers fit the 11000 MiB budget, the indexer's
  matrices included) is bit-identical on five tokens, and on a 2100-token prompt (seed 32) at positions 2047, 2048, 2060 and 2099, where the indexer
  selects 2048 of the cells on the host (`the_real_v32_indexer_selects_on_the_device_past_its_window_bit_for_bit`, 358 s).
- S24-R004 (retired, ADR 0061) **deepseek2 in the server:** `HipEngine` loads `deepseek2` and `deepseek32` files (`LoadedModel::Deepseek2`, layer split by `plan_split`
  under the VRAM budget), serves them through the `Engine` trait with greedy text equal to the CPU engine's, prefix reuse by position rollback
  (`truncate_to` on the host cache) and slot files (the host `SeqState`, `Slot::encode_deepseek2`) on the synthetic V2, lite, V3 and V3.2
  files (`crates/strata-server/tests/hip_deepseek2.rs`). The wgpu engine (`--device gpu`) still refuses these architectures by name.
  No per-expert placement, KV window or lookup/MTP drafts for them (those options are refused or ignored as for the other HIP families
  where they do not apply).
- **Measured (`strata bench`, DeepSeek-Coder-V2-Lite Q4_K_M, 128-token prompt, 32 generated, 2 reps, RX 9070 XT, 8 threads
  pinned to one CCD, all 27 layers on the device):** decode 29.9 tok/s against the CPU engine's 15.1; prefill 39.4 tok/s against the CPU
  engine's 22.6. The device path runs the prompt one token at a time (no token batching yet); the attention core and the routing are on
  the host, so each layer costs two host round trips. A 1.7-2x gain on this file; no further tuning done.
- S24-R005 (retired, ADR 0061) **gpt-oss engine, synthetic:** `HipGptOss` (`crates/strata-hip/src/gptoss.rs`) runs the first `split` layers' matrix products on the device
  (attention projections, `wo` with its bias, the router, the routed experts' gate, up and down: MXFP4 through the exact kernels of R001),
  and with every layer on the device the output head too. The attention core (rotation, cache, sinks, window), the routing, the experts'
  biases with `swiglu_oai` (an `expf`, kept on the host so it gives the host libm's bits) and the weighted sum are the CPU engine's own code
  (`GptOss::attend_projected`, `route_logits`, `expert_activation`, `moe_combine`). Bit-identical to the CPU engine on the synthetic F32
  and MXFP4 fixtures at splits 1, 2 and all layers over 40 tokens (past the window): `gptoss_hip.rs`.
- S24-R006 (retired, ADR 0061) **gpt-oss engine, real file:** the real gpt-oss-20b MXFP4 file (Q8_0 attention and head, MXFP4 experts, F32 biases) with all 24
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
- **deepseek4 / deepseek41 (S24-R008 to R010), removed on 2026-12-27** (the user's cleanup; last in `25b1a013`). `HipDeepseek4x` ran the unchanged CPU
  engine with the matrices of the leading layers on the device: bit-identical on the synthetic files and on five tokens of V4-Flash 0731 UD-Q4_K_XL
  (3 of 43 layers) and V4.1 UD-IQ1_S (26 of 40), and slower. Measured with `strata bench` on V4-Flash (32-token prompt, 8 generated, 1 rep, warm page
  cache, alternating, repeated twice with identical numbers): CPU engine 3.44 tok/s decode and 5.97 prefill, with the offload 2.89 and 5.64. The file is
  disk and memory-bandwidth bound (155 GB in 62 GB of RAM), and the offload adds a host round trip per product (about 114 a token). V4.1 was not
  benchmarked. The HIP engine now refuses both by name from the file header, before `lifecycle.before_load` runs (S19-R117). What was general in it, the
  `MatvecOffload` registry and `HipOffload`, serves `nemochonk` (S27).
- **S24-R011 gpt-oss chunked prefill.** Prompt tokens run in chunks; a prompt over one chunk matches the CPU within 2e-4.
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
4. `deepseek4` / `deepseek41`: built as a matvec offload (R008-R010), slower than the CPU engine, removed.
- **S24-R012 gpt-oss fast-mode device routing** (ADR 0031): in fast mode the decode path of `HipGptOss` adds the router bias, routes (`router_rows`) and applies `swiglu_oai` with the expert biases on the device (`k_swiglu_oai_ids`), leaving one readback per layer (the attention inputs). Tolerance, not bit-identity (`the_fast_mode_routes_and_activates_on_the_device_within_tolerance_of_the_cpu_engine`: worst 4e-6 of scale on the synthetic model); `STRATA_HIP_EXACT=1` keeps the R005 path. **Evidence (one run each, gpt-oss-20b MXFP4, 12288 MiB cap):** decode 62.6 to 76.8 tok/s at 64 context, 38 to 44 at 544. **Not done:** device attention, device prefill routing.
- **S24-R013 gpt-oss device attention.** Biases, rope, KV append and sink-softmax attention run on the device for decode and prefill; slot state round-trips.
- **S24-R014 deepseek2 device routing, experts and MLA attention.** Routing, experts and MLA run on the device within 2e-4 of the CPU.
- **S24-R015 gpt-oss MXFP4 prompt chunks.** Grouped MXFP4 experts take prompt chunks and match the CPU within 2e-4.
- **S24-R016 deepseek2 grouped prompt chunks** (ADR 0034): with R014's device MLA attention and routing on and grouped-capable experts and fast matrices everywhere, `HipDeepseek2` takes prefill chunks of 256 rows: batched MLA (`k_mla_cache_rows`, row-wise `k_mla_q`, grouped per-head absorption and expansion, split attention over rows in pieces of 16) and grouped routed experts. **Evidence (GLM-4.7-Flash UD-IQ2_M, 12288 MiB cap, 2 reps):** prefill 130 to 527 tok/s at 512 tokens, 380 at 2048; synthetic `wide_mla` 2e-7 of scale. **Not done:** the V3.2 indexer (legacy `attn_kv_b` since R022).
- **S24-R017 lfm2moe on the device.** The whole model runs on the Vulkan device with the CPU engine's greedy tokens (synthetic file); non-f32 KV and `qwen4exp`-only options are refused.
- **S24-R018 granitehybrid on the device.** The whole model runs on the Vulkan device with the CPU engine's greedy tokens (synthetic file); non-f32 KV and `qwen4exp`-only options are refused.
- **S24-R019 bailingmoe3 on the device.** The whole model runs on the Vulkan device with the CPU engine's greedy tokens (synthetic file); non-f32 KV and `qwen4exp`-only options are refused.
- **S24-R020 nemotron_h_moe on the device.** The whole model runs on the Vulkan device with the CPU engine's greedy tokens (synthetic file); non-f32 KV and `qwen4exp`-only options are refused.
- **S24-R021 gemma4 on the device.** The whole model runs on the Vulkan device with the CPU engine's greedy tokens (synthetic file); non-f32 KV and `qwen4exp`-only options are refused.
- **S24-R022 deepseek2 legacy `attn_kv_b`.** The unsplit tensor is split at load and runs the device MLA path.
- **S24-R023 Split-KV attention.** Decode and chunk attention over long f32 caches run as partials plus a merge, within 2e-4 of an f64 CPU softmax.
- S24-R024 (retired, ADR 0061) **gpt-oss packed KV on the device attention** (ADR 0036 addendum): `k_attention_sink` reads f16/int8/q4/k8v4 caches; `HipGptOss` keeps its device attention for them. Tolerance against the CPU engine with the same format (`the_device_attention_runs_packed_kv_formats_like_the_cpu_engine`: 1.5e-5 of scale). **Evidence (gpt-oss-20b, 12288 MiB cap, 2048-token prompt):** `--kv f16` decode 14.1 to 93.6 tok/s, prefill 29 to 602; `--kv int8` 13.6 to 90.9 / 27 to 612. **Not done:** deepseek2's MLA latent cache (f32 only), the KV window.
- S24-R025 (retired, ADR 0061) **deepseek2 packed latent cache on the device MLA attention** (ADR 0036 addendum): f16/int8/q4/k8v4 latent caches are packed on write (`k_kv_pack_rows`) and read through `mla_at` in `k_mla_attn_part`; the device attention, slot state and rollback stay on. Tolerance against the CPU engine with the same format (`the_device_mla_attention_runs_packed_latent_caches_like_the_cpu_engine`: 1e-7 to 2.8e-3 of scale). **Evidence (GLM-4.7-Flash UD-IQ2_M, 12288 MiB cap, 512 tokens):** decode 41 to 44 tok/s with a packed cache (host core about 15 before; f32 55.8), prefill 317 to 369. **Not done:** the KV window, the V3.2 indexer.
- **S24-R026 deepseek32 indexer on the device.** The device key cache, scoring and top-k select the cells the CPU engine attends; slots round-trip.
- S24-R027 (retired, ADR 0061) **layer split for gemma4 and nemotron_h_moe** (ADR 0038): `load_split` (its planner `plan_split` was replaced by R028's and removed); the CPU engine runs the layers after the device prefix and the head. Tolerance on the synthetic fixtures at every split (2.1e-3 / 1.9e-7 of scale). **Real files (12288 MiB cap):** Gemma 4 26B-A4B UD-Q4_K_M 23 of 30 layers on the device, decode 17.7 vs CPU 8.0 tok/s; Nemotron-3-Nano Q4_K_M 29 of 52, decode 11.5 vs 6.2; greedy text identical to the CPU engine (64 tokens). R020/R021's "not run on a real file" now holds only for a whole-model run. **Not done:** batched prompt chunks; cost-based layer choice.
- S24-R028 (retired, ADR 0061) **cost-based device layers for gemma4 and nemotron_h_moe** (ADR 0038 addendum): `plan_layers` (`whole_model.rs`) + `load_masked` run any subset of layers on the device. Synthetic masks match the CPU engine (`an_arbitrary_set_of_device_layers_matches_the_cpu_engine`). **Real Nemotron-3-Nano (12288 MiB cap):** 42 of 52 layers on the device (was 29 as a prefix), decode 11.5 to 17.5 tok/s, prefill 9.0 to 21.4, text identical to the CPU engine; Gemma 4 unchanged (uniform layers). **Not done:** batched prompt chunks (the CPU tail is token by token).
- **S24-R029 batched prompt chunks for the split engines** (ADR 0039): `HipNemotron` / `HipGemma4` with host layers prefill in chunks of 64 (device runs per token, host runs one batched CPU forward, `forward_layers_batch`); bit-identical batching on the CPU engines (`nemotron_h_chunked_batches_equal_one_token_at_a_time_bit_for_bit`, `gemma4_chunked_batches_...`, 150 tokens) and AVX2 Q4_0/Q5_0/Q4_1/Q5_1 kernels (`simd_parity`). **Real files:** hybrid Nemotron-3 prefill 21.4 to 50.3 tok/s (decode 29.0), hybrid Gemma 4 prefill 25 to 45 (decode 20.3); CPU-only Nemotron decode 12.9, prefill 18.5; text identical to the earlier outputs.
- **S24-R030 batched CPU forward for granitehybrid and lfm2moe** (ADR 0039 addendum): `forward_layers_batch` on both CPU engines, bit-identical to the one-token path (150-token test); CPU prefill LFM2.5-8B 23.4 to 44.7 tok/s, Granite-4.0-H-Tiny 24.4 to 29.3. The HIP engines for them (whole model, own batched paths) are unchanged.
- **S24-R031 packed KV in the split-KV decode attention** (ADR 0036 addendum): the single-row split form (`k_attn_split_part`, reached from `attention` and from `attention_rows` with `rows = 1`) reads packed f16/int8/q4 caches through `kv_load4`; the f16 read uses the hardware conversion (the split path is fast mode only; the exact `k_attention` keeps the CPU's conversion), and the f16 append converts every value in parallel instead of one thread per head row. The packed crossover is 128 cells (f32 stays 384). **Evidence (Qwen3-4B Q4_K_M, 12288 MiB cap, 2048 ctx, 512-token prompt, 1 rep):** `--kv f16` decode 49.5 to 98.3 tok/s (f32 92.8); prefill 527 to 984 f32. The local-setup harness (f16, its own prompts and chunk counting): 8k/32k/64k rows 62.1/62.2/19.0 to 86.2/86.4/86.5 tok/s (the 64k row also includes the earlier `plan_split` fix, 58.6 after it), 128k/256k 14.4/13.0 to 19.0/14.2. Tolerance (`tests/attention_split_hip.rs::the_packed_split_attention_matches_the_f32_cache`): 1.7e-4 f16, 3.6e-3 int8, 7.6e-2 q4 of scale at 1000 and 300 cells. **Not done:** the tiled prompt path stays f32 (a packed prompt chunk takes the generic row kernel), and the gpt-oss sink split stays f32.

## Hardening

- `qwen35moe` and `qwen4exp` size the Q8_0 activation scratch with the routed and shared FFN widths; a model whose expert FFN width exceeded every other dimension wrote past the scratch (device out-of-bounds). Wide-FFN synthetic fixtures now compare the device engine with the CPU engine (`strata-hip/tests/recurrent_seq_hip.rs`).
- `install_slot_state` validates every device layer before writing any, so a refused slot cannot leave the first layers holding one sequence and the rest another; a K-quant row matvec refuses more rows than its 16-row `q8_k` scratch holds; and a device matvec error in the DeepSeek V4/V4.1 offload is counted (`HipOffload::failed_calls`) and logged once instead of silently becoming a full CPU run.

- **Hardening,:** `quantize_q8_0`/`quantize_q8_k` check their destination buffers and refuse a short one, and the single-token expert scratch is sized for `max(chunk_capacity, expert_used)` rows (a long context could shrink the chunk capacity below `used` and let the Q8 quantiser write past its buffer). `HipQwen4::step_rows` advances the PLE token history on a local view and commits it only after every device layer succeeded, so a device error no longer leaves `cpu_state.prev` ahead of the device KV. `HipMoe::kv_usage` reports the CPU tail's KV (`split < n_layer`, not `< layers.len`, which is always false for a split model). `HipMoe::expert_shrink_pass` already refreshed `offloaded`; the audit note that said otherwise was wrong. **Not fixed, open:** `install_slot_state` in the split engines validates layer by layer while writing, so a late refusal can leave earlier layers overwritten (the server's path validates through the CPU binder first); the per-layer fault switches (`fail_swap_copy_after`, `fail_segment_allocs_from`) still have no test for a mid-pass failure.
