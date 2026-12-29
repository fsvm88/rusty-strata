# `deepseek2` / `deepseek32` on the native Vulkan engine (queue items 10 and 11)

Status: **item 10 (`deepseek2`) done 2026-12-29 on synthetic and real-file engine runs; item 11 (`deepseek32`) done
2026-12-29 on synthetic files (no real `deepseek32` indexer file on disk).** CPU engine
`strata-engine/src/deepseek2.rs` (S17f/S17g) is the oracle; HIP `deepseek2.rs`/`mla.rs` is the arithmetic reference;
real files fetched: `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` (10.36 GB, legacy `attn_kv_b` layout) and
`DeepSeek-V3.2-UD-TQ1_0.gguf` (161.28 GB, `deepseek2` arch key with IQ1_S etc., no indexer tensors per S17f-U4).

## Graph differences from the earlier MoE engines

- **MLA attention (absorbed form):** query is `wq_b . rms(wq_a . x)` (`wq . x` in the lite variant, `q_lora == 0`),
  `nope + rope` wide per head. Key/value input `wkv_a_mqa . x` splits into latent `c` (`kv_lora`, RMS-normed with
  `attn_kv_a_norm`) and rotary `k_pe` (`rope`). The query `nope` part is absorbed per head by `attn_k_b[h]`
  (`nope -> kv_lora`); attention scores `[q_abs, q_pe]` against cached `[c, k_pe]` rows with one KV head, softmax
  with `mscale`-adjusted scale (`1/sqrt(nope+rope)` with llama.cpp YaRN pre-scaling), weights the cached latents,
  then each head expands the latent result with `attn_v_b[h]` (`kv_lora -> v_dim`) before `attn_output`.
- **RoPE:** NORM pairing over the `rope` tail of each query head and `k_pe` (not the full head); YaRN/frequency
  scaling through `RopeScaling` and `yarn_log_mul`; `mscale` in the score scale.
- **FFN:** first `leading_dense_block_count` layers are dense SwiGLU; the rest are a routed MoE plus a shared expert
  (`expert_shared_count * expert_feed_forward_length` wide), outputs added.
- **Routing:** `expert_gating_func` 1 (softmax, V2) or 2 (sigmoid, V3), optional selection bias `exp_probs_b.bias`
  (selection only), expert groups (`group_count`, `group_used_count`: group score is the sum of its two best
  selection scores, best groups keep only their experts), top `expert_used_count`, weights from unbiased probabilities,
  optional normalisation (floor `6.1035e-5`) and `expert_weights_scale`.
- Legacy files (`attn_kv_b.weight` instead of split `attn_k_b`/`attn_v_b`, no `*_mla` keys, real Coder-V2-Lite
  Q4_K_M with Q5_0 experts): split at load; key half dequantised once to F32, value half stored per head.
- `deepseek32` (item 11): the same graph plus the lightning indexer (`indexer.{proj,attn_k,attn_q_b,k_norm}`,
  2 heads of 64, top-k 3 in the synthetic fixture): indexer query/key keys appended to the cache row, indexer scores
  select sparse attention cells. `deepseek32` also uses V3 sigmoid routing without expert groups.

## Planned slices

- **D0 (synthetic V2/V3/lite F32):** new `crates/strata-vulkan/src/deepseek2.rs` (`Deepseek2Vk`) on shared
  `Pipes`/`ActScratch`; MLA absorbed attention with per-head `k_b`/`v_b` matrices, NORM rope over the rotated tail
  (`rope_norm_at` rust-gpu kernel), f32 latent cache, dense lead layers, routed MoE + shared expert, V2/V3 routing,
  chunk prefill + decode, CPU parity against `tiny_deepseek2_opts` (V2, V3, lite, legacy_kv_b, wide_mla).
- **D1 (RoPE scale + routing kernel):** `rope_pair_cos_sin` table with `RopeScaling`/YaRN and `yarn_log_mul` score
  `mscale`; rust-gpu route kernel (or extension of shared `route` kernels) for gating func, selection bias, groups,
  unbiased weights, normalisation and weight scale; shared expert batched SwiGLU.
- **D2 (deepseek32):** lightning indexer projections, key cache extension, indexer top-k cell selection kernel and
  sparse MLA attention; CPU parity against `tiny_deepseek2_opts { dsa: true }`.
- **D3 (server/slots):** `VulkanModel::Deepseek2` for `Arch::Deepseek2`/`Deepseek32` with f32 latent KV, slots
  (`Slot::encode_deepseek2`/`into_deepseek2`), lazy load, sessions/lookup snapshots, typed context overflow,
  `device_select`, synthetic server tests; real-file engine runs on the fetched V2-Lite Q4_K_M (legacy) and
  V3.2 UD-TQ1_0 files (`deepseek2`, IQ1_S/IQ4_NL/etc. mix needs the corresponding matrix kinds; TQ1_0 is a
  ternary packed type whose Vulkan support must be checked before the V3.2 real run).

## Open questions at implementation start

- Matrix kinds for the real files: DeepSeek-Coder-V2-Lite Q4_K_M has Q5_0 (CPU-only? Vulkan weights currently supports
  F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL; Q5_0 needs a kernel or dequant fallback), V3.2 UD-TQ1_0 mixes
  IQ1_S/IQ2_XXS/IQ3_XXS/... and TQ1_0; native Vulkan kernels for those are not built yet (the synthetic F32 fixture
  comes first).
- Device memory for V3.2 (161 GB) on 16 GB VRAM: needs the Qwen4 expert store/LRU or a CPU-pool path; the synthetic
  engine is all-resident first and the real-file run is gated on the store.
- `mscale`/YaRN exact host f64 vs device f32 score scale; compare against the CPU oracle on a YaRN synthetic case.


## Implemented (items D0 + D3, 2026-12-29)

`crates/strata-vulkan/src/deepseek2.rs` (`Deepseek2Vk`) follows the exact host-stateful split of the HIP reference
(ADR 0033/S24): the device runs the RMS norms, query (`wq_b . rms(wq_a . x)` or the lite `wq . x`), latent
`attn_kv_a_mqa` projection, `wo`, dense lead FFN and the routed + shared experts through the shared `Pipes`/`ActScratch`
kernels; the stateful MLA core and routing stay on the host and call the CPU engine's own
`Deepseek2::attend_projected` / `Deepseek2::route_logits`, so the f32 latent cache, NORM RoPE with `RopeScaling`/YaRN
and `mscale`, absorbed per-head `k_b`/`v_b`, grouped/bias/normalised/weight-scaled routing are exact by construction.
Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 (via the shared repack to signed-int8 Q8_0 layout in `weights.rs`) and
Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL. Prefill and decode are a sequential token loop today (one device submission for the
projections + one for `wo`/norm + one for the FFN per layer, with a host readback for the MLA core and router per MoE
layer); no batched chunk path yet. Slots use the CPU `Slot::encode_deepseek2`/`into_deepseek2` kind; the server
`VulkanModel::Deepseek2` serves `Arch::Deepseek2` with f32 KV only, lazy load, repeat sessions, slots/resave,
lookup snapshots and typed context overflow; `deepseek32` is refused until item 11.

Evidence (synthetic `tiny_deepseek2_opts`, 2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek2`: **3 passed**. V2/V3/lite decode worst rel **1.05e-6 / 7.56e-7 /
  3.10e-6**, greedy equal; V3 prefill/slot round trip and resave identical; bad-token/context/empty/indexer refusals.
- `cargo test -p strata-server --features vulkan --test vulkan_deepseek2 --test device_select`: **6 passed** server
  tests (CPU greedy parity, context-full, lazy load, slots/resave, repeat reuse, lookup drafts) and **35 passed**
  `device_select` tests (f32 KV only, qwen4-only options refused, other architecture reason updated).

Real-file engine run (`STRATA_REAL_DEEPSEEK2=.../dsv2-lite/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf`, legacy
`attn_kv_b`, ctx 2048, f32 KV, `tests/moe_real.rs`):
- `STRATA_REAL_TOKENS=760,6511,314,9338`: prefill **rel 1.851e-2** of row max, top-1 **3883** equal, **4 greedy
  continuation tokens equal**; calibrated **46.84 ms/token** -> 213 steps/run, 3x **10.780 / 12.507 / 15.852 s =
  50.61 / 58.72 / 74.42 ms/token (19.76 / 17.03 / 13.44 tok/s)**.
- The shared 5-token default prompt (`760,6511,314,9338,369`) hits a near tie: CPU top-1 `1758` (**8.607**) over
  `5915` (**8.390**, gap 0.217); Vulkan gives `5915` **8.599** over `1758` **8.562** at rel **3.569e-2**, so the top-1
  flips on quantisation noise. Shorter prompts 1/2/3 tokens (`760`; `760,6511`; `760,6511,314`) match top-1 and 4
  greedy tokens with rel 2.347e-2 / 3.940e-2 / 3.632e-2. This is recorded honestly, not hidden by a looser assertion.
- DeepSeek-V3.2 (`deepseek32/DeepSeek-V3.2-UD-TQ1_0.gguf`, 161.28 GB) is not runnable yet: it needs the IQ1_S /
  IQ2_XXS / IQ3_XXS / TQ1_0 family and a resident store/LRU for the 16 GB card (plus item 11 indexer).

Open for item 10: batched piece prefill and device MLA/route kernels to cut the ~47-74 ms/token host round trips
(HIP real V2-Lite measured ~34 tok/s decode, ~80 tok/s prefill); DeepSeek-V3.2 quant kernels and expert store;
f32 KV only; no device mark. Next: item 11 `Vulkan-Deepseek32` (lightning indexer on the same engine).


## Item 11 (`deepseek32`) implemented (2026-12-29)

The same `Deepseek2Vk` engine now accepts `deepseek32` files: each layer loads the three lightning-indexer matrices
(`indexer.attn_q_b.weight` on the RMS-normed `q_a` output, `indexer.attn_k.weight` and `indexer.proj.weight` on the
attention-normed input) and computes them in the same device projection submission as the query/latent matrices. The
indexer key is part of the host `SeqState` cache rows (`cache_row_width = kv_lora + rope + indexer.head_dim`), and the
CPU engine's `attend_projected` still does the indexer LayerNorm, NEOX rotation on the first `rope` elements, head-weight
scaling and `top_k` selection, so sparse attention is exact by construction. `kv_bytes`/`slot_bytes_estimate` include the
wider cache row; slots use the same CPU `Slot::encode_deepseek2` kind and carry the indexer keys. The server
`VulkanModel::Deepseek2` now serves `Arch::Deepseek32` as well (f32 KV only, lazy load, slots/sessions/lookup snapshots,
typed context overflow); `device_select` accepts `deepseek32` with f32 KV only. `KvUsage` for both architectures reports
the latent/indexer cache as host memory (`device: None, host: Some(kv_bytes)`).

Evidence (synthetic `tiny_deepseek2_opts { dsa: true }`, 4 layers, 2 indexer heads x 64, top-k 3):
- `cargo test -p strata-vulkan --lib deepseek2`: **4 passed**; `dsa` decode worst rel **8.05e-7** vs CPU (greedy equal);
  `synthetic_deepseek32_sparse_selection_and_slots_match_cpu` runs 6 prompt tokens (three times top-k) + continuation,
  passes prefill, slot decode/restore/resave identity and next-token parity <2e-4.
- `cargo test -p strata-server --features vulkan --test vulkan_deepseek2 --test device_select`: **8 passed** server
  tests (including `deepseek32_vulkan_engine_matches_the_cpu_engine_tokens` with 4 device layers and
  `deepseek32_vulkan_slots_save_restore_and_resave_identically`) and **36 passed** `device_select` tests
  (`vulkan_deepseek32_accepts_f32_and_refuses_other_kv_or_qwen4_options`).
- Full `scripts/ci.sh` on the item-10 commit `a7f3cd56` passed every step through `test-default` and
  `clippy-device`, then failed `test-device` with 18 SIGABRTs: `VulkanBackedEngine::build` kept every engine's local
  value on one frame (~1.07 MB after `Deepseek2Vk`'s 111 KB was added), and the Qwen35 open chain (~1 MB) crossed the
  2 MiB test-thread stack, aborting all `vulkan_qwen4`/`vulkan_qwen35` tests. Fixed by moving each engine constructor
  into its own `#[inline(never)]` helper returning `VulkanModel` (`build_qwen4`, `build_qwen35`, ..., `build_bonsai`);
  focused `vulkan_qwen4` 11, `vulkan_qwen35` 7, `vulkan_deepseek2` 8 and `device_select` 36 tests pass again. The
  merged item 11 + stack fix (`fbd5df55`) full `scripts/ci.sh` was green: **537 s, 2,874 default tests passed
  (203 skipped), 1,082 device tests passed (8 skipped), 760/780 requirements**.
- Real-file `deepseek32`: **none available/run.** `README` S17g notes no real indexer file; the fetched
  `DeepSeek-V3.2-UD-TQ1_0.gguf` is arch key `deepseek2` without indexer tensors, and its IQ1_S/IQ2_XXS/IQ3_XXS/IQ4_NL/
  Q2_K mix plus 161 GB size are blocked by missing Vulkan quant kernels and an expert store. This real-file gap and the
  sequential decode/prefill host round trips remain open.


## Decode transport/fusion pass (2026-12-29)

The first engine submitted four command buffers per layer and made a separate staging-buffer upload/download submission for
each host readback/write (projections, attention values, router logits, route weights, residual for the head), i.e. about 230
submissions per token on V2-Lite.

- **Persistent mapped host I/O:** `HostIo` holds the embedding, the attention output and routing-weight writer buffers plus one
  readback region (projections, indexer projections, router logits, final logits) in host-visible coherent memory. They are
  written directly by the CPU and filled by `copy_range` inside the layer command buffers, so no per-token staging buffer is
  allocated and no extra copy submission is issued.
- **Fused submissions:** the token embedding copy and layer 0's projections are submission 0. Each dense layer then takes one
  submission (`wo`, residual, post-attention norm, dense FFN, residual, and the next layer's projections or the head); each MoE
  layer takes two (projection/attention is already done, `wo`/norm/router + logits readback, then experts + shared + combine +
  residual + next layer's projections/head). The head now runs in the last layer's submission and the final logits are read
  from the mapped buffer, so the residual download/upload and head submission are gone (~53 submissions per token on V2-Lite).
  The host MLA attention and routing are unchanged CPU-exact `attend_projected`/`route_logits` calls.
- **Quantised activation reuse:** new `qwen35::{act_fmt_code, quantize_act_for, matvec_rows_prepared}` let `Deepseek2Vk::mv_pre`
  cache the quantised input per activation scratch and format. The norm-fed attention projections share one quantisation; the
  low-rank query norm gets its own cache; MoE gate/up of every selected expert and the shared expert share one quantisation of
  `norm2` in the first scratch while the down projections use the second scratch for their per-slot activation. F32 matrices
  bypass the cache, and a format change re-quantises.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek2`: **4 passed**; synthetic worst rel unchanged (V2 `1.0467e-6`, V3 `7.5553e-7`,
  lite `3.0975e-6`, dsa `8.0544e-7`), greedy equal, slot round trips and refusals pass.
- Real `dsv2-lite/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` (`STRATA_REAL_TOKENS=760,6511,314,9338`, ctx 2048): prefill
  rel **1.851e-2**, top-1 `3883` equal, 4 greedy continuation tokens equal (unchanged). Calibrated low-context decode
  **46.84 -> 19.54 ms/token**. Fixed 213-step A/B at the same context trajectory: old **10.780 / 12.507 / 15.852 s =
  50.61 / 58.72 / 74.42 ms/token (19.76 / 17.03 / 13.44 tok/s)** -> new **5.276 / 6.853 / 8.796 s = 24.77 / 32.18 /
  41.29 ms/token (40.37 / 31.08 / 24.22 tok/s)**, 1.80-2.04x faster.
- Reset-per-run ~10 s workload (511 steps x3, `STRATA_REAL_RESET=1`): **14.380 / 14.837 / 14.490 s = 28.14 / 29.04 /
  28.36 ms/token (35.54 / 34.44 / 35.27 tok/s)**. Without reset the auto-calibrated run still slows sharply as context grows
  (154 / 264 ms/token by contexts ~1000-1500) because the host MLA attention is O(context) per layer; device MLA attention and
  device routing/expert launches (the HIP fast-mode gap, S24-R014/R022/R026) remain open, as do batched prompt chunks and
  DeepSeek-V3.2 quant kinds/store.
- `crates/strata-vulkan/tests/moe_real.rs` gained optional `STRATA_REAL_RESET=1` (reset before each of the three runs, same
  workload) and `STRATA_REAL_STEPS=N` (fixed token count instead of calibrating).


## Local CPU-exact MLA attention core (2026-12-29)

After the transport pass the host MLA core was still the CPU engine's `attend_projected`, which builds a full f32 `kbuf`
copy of the layer cache and fresh `kbuf`/`vt`/per-head buffers on every layer and token; at longer contexts that dominated
and slowed each successive benchmark run. For non-indexer models (`deepseek2`, not `deepseek32`) `Deepseek2Vk` now loads the
per-head `attn_k_b`/`attn_v_b` weights (or splits the legacy `attn_kv_b` key half into f32 and keeps the value half as the
stored type, exactly as the CPU loader does) and runs a local `attend_local` core:

- It reads the layer's f32 cache through `KvStore::as_f32()` without copying the whole cache, and reuses `vt` (the transposed
  latent rows), per-head score/latent buffers and the absorbed query scratch in an `AttnScratch` kept on the engine.
- It uses the same `rope_text_interleaved_scaling`, `rms_norm_weighted`, `dot`, `softmax`, ray-per-head schedule and per-head
  `matvec_seq` as the CPU engine, so the result is bit-identical to `attend_projected` on the synthetic fixtures.
- `deepseek32` keeps the CPU engine's indexer path unchanged.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek2`: **4 passed**, worst rel unchanged (V2 `1.0467e-6`, V3 `7.5553e-7`, lite
  `3.0975e-6`, dsa `8.0544e-7`).
- Real V2-Lite Q4_K_M: parity unchanged (**rel 1.851e-2**, top-1 `3883`, 4 greedy equal). Fixed 213-step A/B at the same
  context trajectory: transport pass **5.276 / 6.853 / 8.796 s = 24.77 / 32.18 / 41.29 ms/token (40.37 / 31.08 /
  24.22 tok/s)** -> with the local core **4.692 / 5.974 / 7.207 s = 22.03 / 28.05 / 33.84 ms/token (45.40 / 35.65 /
  29.56 tok/s)** (from the original host split 10.780 / 12.507 / 15.852 s = 50.61 / 58.72 / 74.42 ms/token). About 18% of
  `matvec_q8_0` work also moves to the shared bit-identical coalesced Q8_0 kernel for matrices with more than 512 rows
  (`qwen35::matvec_rows`; the MoE gate/up/down matrices qualify).
- Reset-per-run 536 steps x3 (~13.6 s each, `STRATA_REAL_RESET=1`): **13.661 / 13.630 / 13.671 s = 25.49 / 25.43 /
  25.51 ms/token (39.24 / 39.33 / 39.21 tok/s)**, from 28.14 / 29.04 / 28.36 ms/token (35.54 / 34.44 / 35.27 tok/s).
- Remaining gap: HIP fast-mode device MLA attention, device routing and slot-indexed expert launches (S24-R014/R022/R026,
  ~127 tok/s on V2-Lite) are still open; the host core is still O(context), as are batched prompt chunks and the
  DeepSeek-V3.2 quant kinds/store. Full `scripts/ci.sh` pending.


## Attention v2 trial, long-prompt synthetic test and final numbers (2026-12-29)

A v2 of `attend_local` that scored positions across all heads in one pass (`scores_t` position-major) and computed the
latent dots dimension-major across all heads (`lat_t`) was tried to cut KV re-reads; it measured slightly slower at low
context (fixed 213 steps: 23.03 / 28.56 / 33.48 ms/token vs v1 22.03 / 28.05 / 33.84; reset 536 steps:
26.17 / 26.10 / 26.20 ms vs v1 25.49 / 25.43 / 25.51) and was reverted, keeping v1. A new
`synthetic_deepseek2_long_prompt_matches_cpu` test runs a 24-token prompt (beyond the 16-position chunk sizes probed
before) through prefill vs CPU (`5` deepseek2 lib tests passed; V2 1.0467e-6, V3 7.5553e-7, lite 3.0975e-6, dsa
8.0544e-7).

- `f4f58e30` (gpt-oss coalesced pass + DeepSeek2 local attention) full `scripts/ci.sh`: **541 s, 2,902 default passed
  (1 slow, 206 skipped), 1,117 device passed (8 skipped), 760/780 requirements**.
- With v1 + stack-allocated dispatch descriptors (the next commit): real V2-Lite Q4_K_M parity unchanged (rel 1.851e-2,
  top-1 `3883`, 4 greedy equal); fixed 213-step A/B **4.654 / 5.915 / 7.219 s = 21.85 / 27.77 / 33.89 ms/token
  (45.76 / 36.01 / 29.50 tok/s)**; reset 536 steps x3 **13.724 / 13.609 / 13.708 s = 25.60 / 25.39 / 25.58 ms/token
  (39.06 / 39.39 / 39.10 tok/s)**. Remaining: HIP fast-mode device MLA attention/routing/slot-indexed experts (~127 tok/s
  on V2-Lite), batched prompt chunks, DeepSeek-V3.2 quant kinds/store. Full CI on `f4268a36` (stack descriptors +
  24-token test): **526 s, 2,903 default passed (1 slow, 206 skipped), 1,117 device passed (8 skipped), 760/780
  requirements**.


## Device routing and indexed expert kernels (2026-12-29)

The host router still forced a readback and a second submission per MoE layer and ran each selected expert as three
separate matvecs. For models whose routed expert matrices have supported quantised layouts (`Q8_0` or `Q4_K/Q5_K/Q6_K/
IQ4_XS`) and the device has `bufferDeviceAddress`, `Deepseek2Vk` now runs routing and the routed experts on the device:

- `route::route_ds2` (new rust-gpu kernel, parallel over 256 threads): sigmoid or softmax (CPU `exp_ggml`/f64 sum),
  selection bias, expert groups (group score = sum of its two best selection scores, top `group_used` kept), top-k and
  weight normalisation/scale, writing `route_ids` and `wts` device buffers. Limits `n <= 512`, `k <= 16`,
  `groups <= 64`, `group_used <= 16`.
- `ExpertIds` builds one `uvec2` address table (per layer, expert, gate/up/down) from the existing expert buffers; no
  weight repacking. `matvec_q8_0_ids.comp` is the new device-id indexed Q8_0 kernel (same FMA order/reduction as
  `matvec_q8_0_coalesced`/`exact`, bit-identical on the synthetic wide fixture); Q4_K/Q5_K/Q6_K/IQ4_XS reuse the existing
  Qwen4 `kquant_matvec_ids` shader with the same address table.
- The layer now records router -> route -> gate/up/down (all `k` slots in three dispatches, shared `norm2` quantised once)
  -> shared expert -> combine -> residual -> next projections/head in **one submission per MoE layer** (28 submissions per
  token for V2-Lite instead of 53, and 2 for the previous transport pass before that). The host attention core is
  unchanged. A dense layer or unsupported kinds/no BDA keep the previous host-routing fallback.
- `route_ds2` first measured 319 us/layer single-threaded (local arrays) and 90 us with partial parallelism; the fully
  parallel tree version takes **21.8 us/layer** at position 100 (profile: route 21.8 us, two `kquant_matvec_ids` 54.6 us,
  one `matvec_q8_0_ids` 39.2 us, shared `kquant_matvec_t` 67.6 us, quantisers ~33 us).

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek2`: **6 passed**; the new `synthetic_deepseek2_device_routed_experts_match_cpu`
  runs the Q8_0 `wide_mla` V2 and V3 fixtures through the device path (`device_routing` asserted true) with worst rel
  **4.229e-7** (V2) and **1.555e-7** (V3); the four F32/indexer tests unchanged.
- Real V2-Lite Q4_K_M: prefill **rel 2.676e-2** (was 1.851e-2 with the host router; top-1 `3883` equal and 4 greedy
  continuation tokens equal; the device routing/quantised kernels shift a near-tie/expert choice slightly, recorded
  honestly). Fixed 213-step A/B **4.077 / 5.287 / 6.473 s = 19.14 / 24.82 / 30.39 ms/token (52.24 / 40.29 / 32.91
  tok/s)**, from 21.85 / 27.77 / 33.89 ms (45.76 / 36.01 / 29.50 tok/s) without device routing. Reset 536 steps x3
  **12.013 / 12.065 / 11.816 s = 22.41 / 22.51 / 22.04 ms/token (44.62 / 44.42 / 45.36 tok/s)**, from 25.60 / 25.39 /
  25.58 ms (39.06 / 39.39 / 39.10 tok/s).
- Remaining gap: HIP fast mode's device MLA attention over a device latent cache (~127 tok/s on V2-Lite), batched prompt
  chunks and the V3.2 quant kinds/store stay open. Full `scripts/ci.sh` on `03f11839`: **536 s, 2,904 default passed
  (2 slow, 206 skipped), 1,117 device passed (8 skipped), 760/780 requirements**.


## Chunked prompt prefill (2026-12-29)

`Deepseek2Vk::prefill` no longer runs one token at a time when the model has no indexer and every MoE layer uses the
device-routed experts (the real V2/V3 files and the Q8_0 synthetic `wide_mla` fixture): it takes chunks of `CHUNK = 16`
tokens (`chunk_rows()` returns 16). Per chunk:

- one initial submission copies the embeddings and records batched layer-0 projections (`matvec_rows` rows = t, below the
  32-row cooperative-GEMM threshold so the exact single-row arithmetic is kept); the query/latent readback regions of
  `HostIo` are widened to `16` tokens.
- for each layer, the CPU-exact attention core runs over the 16 readback rows in token order (single-token call per row,
  same arithmetic as `attend_local`; `deepseek32` keeps its sequential indexer path and any F32/synthetic model keeps the
  old loop).
- one submission per layer records batched `wo`/residual/post-attention norm, batched dense FFN or the MoE router, the
  device route kernel (`route::route_ds2` now uses `workgroup_id.x` as the token index and handles `t` tokens in one
  launch), the row-batched device-id expert kernels for all `(token, slot)` pairs in three dispatches (new
  `matvec_q8_0_rows_ids.comp` and `kquant_matvec_rows_ids.comp`, same exact arithmetic as the decode id kernels), the
  batched shared expert, `moe_combine_t` over `t` tokens, batched adds, and the next layer's batched projections or the
  head on the last row (`head` copies the last row into `head_in` first).
- legacy `wk_b` f32 absorption uses the AVX2 `axpy4` helper (same bits) and the latent transpose is cache-tiled; a
  position-major/`qa_batch` chunk attention rewrite was tried and measured no faster (reverted).

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek2`: **6 passed**; `synthetic_deepseek2_device_routed_experts_match_cpu` now
  also runs a 24-token `prefill` through two chunks (16 + 8) on the `wide_mla` V2/V3 fixtures vs the CPU engine:
  worst rel **3.885e-7** (V2) and **1.097e-7** (V3), and asserts `chunk_rows() == 16`.
- Real V2-Lite Q4_K_M, `STRATA_REAL_PREFILL_SPEED=1 STRATA_REAL_PREFILL_TOKENS=512` (three runs, each from `reset()`):
  **7.420 / 7.552 / 7.144 s = 14.49 / 14.75 / 13.95 ms/token = 69.00 / 67.80 / 71.66 tok/s**, from the
  token-by-token loop's **11.391 / 11.337 / 11.369 s = 22.25 / 22.14 / 22.21 ms/token = 44.95 / 45.16 / 45.03 tok/s**
  (~1.53x; the 4-token prefill parity/greedy check stays rel **2.676e-2**, top-1 3883 equal and 4 greedy tokens equal).
  A 256-token run measured ~80-89 tok/s. HIP's exact token-by-token prefill is 39.9 tok/s and its 16-row chunked
  prefill 79.6 tok/s (S24-R012), so this is on par with the batched host-attention reference; HIP fast mode's device MLA
  attention reaches 477-707 tok/s and remains open.
- `crates/strata-vulkan/tests/moe_real.rs` gained `STRATA_REAL_PREFILL_SPEED=1` and `STRATA_REAL_PREFILL_TOKENS=N`.
- Full `scripts/ci.sh` on `94666dda`: **584 s, 2,904 default passed (1 slow, 207 skipped), 1,117 device passed (8 skipped),
  760/780 requirements**. (The previous commit `066e3469` failed three `strata-vulkan offload_fault_tests` because the
  rewritten `expert_mxfp4.comp` is also used by `VkOffload`; fixed in `94666dda` by keeping the original shader and moving
  the coalesced gpt-oss chunk kernel to `expert_mxfp4_chunk.comp`.)


## Legacy key transpose and row-dot absorption (2026-12-29)

For files with the legacy unsplit `attn_kv_b` tensor, the host attention core had kept the dequantised key half as
`[head][nope][kv_lora]` f32 and applied it with per-column `axpy` passes (writing each output vector 128 times). It now
stores the host key matrix transposed as `[head][kv_lora][nope]`, so each output value is one contiguous `dot_f32` row
dot (the same `ops::dot` vector kernel the CPU engine uses for other products), and the load-time transpose is done once.
A synthetic `legacy_kv_b` fixture was added to `synthetic_deepseek2_decodes_match_cpu_v2_v3_lite` (worst rel
**1.0467e-6**).

Evidence (2026-12-29):
- Real V2-Lite Q4_K_M: prefill rel **1.482e-2** (was 2.676e-2; top-1 `3883`, 4 greedy continuation tokens equal).
  Prefill 512 tokens x3 `STRATA_REAL_PREFILL_TOKENS=512`: **7.538 / 7.265 / 7.290 s = 14.72 / 14.19 / 14.24 ms/token =
  67.92 / 70.47 / 70.23 tok/s** (essentially unchanged). Decode reset 536 steps x3: **11.457 / 11.343 / 11.451 s =
  21.38 / 21.16 / 21.36 ms/token = 46.78 / 47.25 / 46.81 tok/s**, from 22.41 / 22.51 / 22.04 ms/token
  (44.62 / 44.42 / 45.36 tok/s), ~5% faster.
- A chunk-batched key-absorption variant (position-major `qa_batch` across the 16 prompt tokens with the transposed
  matrix, still one read per head per chunk) measured **14.17 / 14.23 / 15.04 ms/token (70.58 / 70.26 / 66.51 tok/s)** —
  no gain over the simpler per-token loop — and was reverted.
- Remaining gap: HIP fast-mode device MLA attention over a device latent cache (~127 tok/s V2-Lite decode, 477-707 tok/s
  prefill), V3.2 quant kinds/store. Full `scripts/ci.sh` pending on the transpose commit.


## Chunk-persistent transposed latent cache (2026-12-29)

The chunked prefill attention still rebuilt the transposed latent cache (`vt`) from scratch for every token of every
layer (O(kl * n) work per token, growing with context). `attend_chunk_local` now builds the transposed cache once per
layer/chunk into a fixed-stride `vt_chunk` buffer: existing rows are transposed once with the tiled loop, each token's
new cache row appends its `kv_lora` latent values at column `pos` in O(kl), and every token still runs the same
per-head score/softmax/latent/value-expansion arithmetic as `attend_local` (bit-identical; synthetic chunk parity
unchanged). `AttnScratch` gained `vt_chunk`; decode keeps the per-token path.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek2`: **6 passed** (chunked `wide_mla` V2/V3 parity unchanged
  **3.885e-7 / 1.097e-7**); `cargo test -p strata-server --features vulkan --test vulkan_deepseek2`: **8 passed**;
  clippy clean.
- Real V2-Lite Q4_K_M prefill 512 tokens x3 (`STRATA_REAL_PREFILL_TOKENS=512`): **6.492 / 6.389 / 6.312 s = 12.68 /
  12.48 / 12.33 ms/token = 78.86 / 80.13 / 81.11 tok/s**, from 7.538 / 7.265 / 7.290 s = 14.72 / 14.19 / 14.24
  ms/token (67.92 / 70.47 / 70.23 tok/s). This is on par with HIP's 16-row chunked host-attention reference
  (79.6 tok/s, S24-R012) and ~2x its token-by-token 39.9 tok/s; parity unchanged (**rel 1.482e-2**, top-1 `3883`,
  4 greedy continuation tokens equal).
- Longer prefill workload 1024 tokens x3 (~16 s per run): **16.296 / 16.811 / 16.581 s = 15.91 / 16.42 / 16.19
  ms/token = 62.84 / 60.91 / 61.76 tok/s**.
- Remaining gap: HIP fast-mode device MLA attention over a device latent cache (~127 tok/s decode, 477-707 tok/s
  prefill on V2-Lite), decode still uses the host attention core, and DeepSeek-V3.2 quant kinds/store stay open.


## Device MLA attention and 128-row chunks (2026-12-29)

The chunked prefill now runs MLA attention on the device for non-indexer models that fit the device gate (head width
<= 64 for rope, `nope <= 128`, `kl <= 512`, `rp <= 64`, `w <= 576`, total cache+weights+scratch <= 1 GiB; the
host exact core stays the fallback for the indexer/other shapes and for decode `step`).

- New rust-gpu kernels in `shaders/rust/src/ds2.rs`: `cache_rows` (RMS-norm + interleaved rope into the f32 latent
  cache), `prepare_q` (split query nope + rotated rope), `absorb` and `expand` (per-head f32 weight products with
  weight reuse across chunk tokens), `attention_score` (8 subgroups split cells), `attention_softmax` (in-place
  stable max/exp/sum over visible cells), `attention_value` (coalesced dim-map latent weighted sum).
- New `DeviceMla` owns per-layer f32 dequantised `att_k_b` / `att_v_b` weights and `[max_ctx][kl + rope]` f32 caches
  plus chunk scratch; the device cache is synced back to the host `SeqState` after a prefill (so `state()`, slots,
  and the host-attention decode path stay valid), invalidated on host steps, and uploaded again before a device
  prefill after host steps or `install_state`.
- Non-indexer chunk prefill records the whole chunk (all layers, MLA attention, FFN/experts, next projections and
  final logits copy) in **one command buffer**, removing the per-layer host readbacks and syncs; chunks are 128 rows.
  The host path keeps its exact CPU attention and per-layer submission.
- Accuracy: f32-MLA synthetic (`wide_mla` with F32 `k_b`/`v_b`, Q8_0 experts, 144 tokens across two device chunks):
  worst **1.14e-6** vs CPU, next-token and slot/restore next-token <2e-4. With Q8_0 `k_b`/`v_b` the CPU one-row
  matvec quantises its activation while these kernels multiply dequantised f32 weights by f32 activations: synthetic
  Q8_0 fixture worst **9.42e-2** (top-1 equal; documented tolerance test) and real V2-Lite 4-token parity **rel
  2.395e-2** (was 1.482e-2; top-1 `3883`, 4 greedy continuation tokens equal). This is not bit-identity; a quantised
  activation path for absorb/expand is still open.
- `strata-testkit::Deepseek2Opts` gained `mla_f32` for the F32 per-head MLA fixture.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek2`: **8 passed**; `cargo test -p strata-server --features vulkan --test
  vulkan_deepseek2`: **8 passed**; clippy clean.
- Real `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` prefill with the device path:
  - 64 tokens x3: **0.136 / 0.132 / 0.132 s = 2.13 / 2.06 / 2.06 ms/token = 469.6 / 486.6 / 486.1 tok/s**
    (HIP fast reference 477 tok/s at 64-token prompt).
  - 512 tokens x3: **0.978 / 0.704 / 0.708 s = 1.91 / 1.38 / 1.38 ms/token = 523.6 / 726.9 / 723.6 tok/s**
    (from 80.8 tok/s; HIP fast reference 707 tok/s at 512-token prompt).
  - 2048 tokens x3 (~4.1-4.5 s per run): **4.482 / 4.124 / 4.135 s = 2.19 / 2.01 / 2.02 ms/token = 456.9 / 496.6 /
    495.3 tok/s**.
- Open: decode still uses the host attention core (device MLA kernels exist for t=1 but `step` is not wired to them),
  the 1 GiB gate disables device MLA for large max_ctx/indexer models, f32 per-head weights add ~226 MB VRAM on
  V2-Lite and differ from the CPU quantised-activation path on quantised `k_b`/`v_b`, and DeepSeek-V3.2 quant
  kinds/store stay open.


## Device MLA decode and split-cell attention (2026-12-29)

`step` (and single-token `prefill`) now takes a one-command-buffer device path when chunk prefill/device routing and
`DeviceMla` are available: embedding copy, layer 0 projections, per layer device MLA attention + FFN/experts (dense or
device-routed MoE via `record_moe_device`/`record_tail` with `readback=false`), and the head/logits copy. There are no
host attention readbacks per layer; each layer's new latent cache row is copied device-to-host in the same command
buffer (`row_host` mapped buffer) and appended to the host `SeqState` after the submit, keeping `state()`/slot files
current without a second submission.

To use all CUs for the small `t = 1` grids, decode splits attention work:

- `attention_score` takes an `n_blocks` push field; decode uses `ceil((pos+1)/64)` cell blocks (up to 32) over grid
  `[pairs, n_blocks]`, prefill keeps 1.
- `attention_softmax` is now a 256-thread workgroup with shared subgroup partial max/sum reductions (32-lane
  strided passes over cells).
- `attention_value` takes `n_splits`; decode uses `ceil((pos+1)/64)` splits (up to 32) into `lat_part`, then
  `attention_value_merge` sums the partials; prefill keeps `n_splits=1` and writes `lat` directly.
- The host-attention fallback and `run_token` still record their q/kv/router readbacks when used.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib deepseek2`: **8 passed** (F32 device MLA 144-token multi-chunk prefill
  **1.31e-7**, next step and slot/restore next <2e-4; Q8_0 `k_b`/`v_b` tolerance **9.42e-2** top-1 equal; wide
  device-routed v2/v3 decode 5.28e-7 / 1.57e-7); `cargo test -p strata-server --features vulkan --test
  vulkan_deepseek2`: **8 passed**; clippy clean.
- Real V2-Lite decode reset 720 steps x3: **5.378 / 5.181 / 5.161 s = 7.47 / 7.20 / 7.17 ms/token = 133.9 / 139.0 /
  139.5 tok/s** (from 21.3 ms/46.8 tok/s host attention; HIP fast reference ~127 tok/s at short context).
- Real V2-Lite prefill re-checked with the new softmax/attention kernels: 64 tokens x3 **0.132 / 0.131 / 0.131 s =
  2.06 / 2.05 / 2.04 ms/token = 486.5 / 487.4 / 489.8 tok/s**; 512 tokens x3 **0.915 / 0.710 / 0.711 s = 1.79 /
  1.39 / 1.39 ms/token = 559.4 / 720.7 / 720.4 tok/s** (parity unchanged rel **2.395e-2**, top-1 `3883`, 4 greedy
  continuation tokens equal).
- Open: the quantised-activation mismatch on quantised `k_b`/`v_b`, the 1 GiB device gate/indexer fallback, and
  DeepSeek-V3.2 quant kinds/store remain.
- Full `scripts/ci.sh` green on `ec635e51`: **597 s, 2,907 default passed (2 slow, 207 skipped), 1,117 device passed
  (8 skipped), 760/780 requirements** (includes the `unsafe_policy` allowlist entries for the shader IndexUnchecked
  accesses).
