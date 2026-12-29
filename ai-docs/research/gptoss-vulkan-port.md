# `gpt-oss` on the native Vulkan engine (queue item 9)

Status: **done on synthetic files 2026-12-29** (F32 and MXFP4 experts) and **real-file engine parity/speed run
on `gpt-oss-20b-MXFP4.gguf` 2026-12-29** (24 layers, width 2880, 64 query / 8 KV heads of 64, 32 experts top-4,
window 128; file at `/var/lib/strata/Strata-data/models/gpt-oss-20b/`). RoPE scaling in the real file is now
handled through `rope_pair_cos_sin`; the server tokenizer's gpt-4o pre-tokenizer is still not built (S17e-R012),
so the real-file run is engine-level, and Vulkan decode is ~30 tok/s against HIP's ~77-100+ tok/s (speed gap
open).

## What differs from the earlier MoE engines

`gpt-oss` has optional Q/K/V biases plus a required `attn_output.bias`, a per-head attention sink logit
(`attn_sinks.weight`), a sliding window on every other layer (`attention.sliding_window_pattern`, default 2;
`attention.sliding_window` cells; CPU rule `p - p0 < n_swa`), NEOX RoPE without QK-norm, a post-attention RMS
norm (`post_attention_norm.weight`), a biased router (`ffn_gate_inp.bias`), per-expert gate/up/down biases and
the clipped `swiglu_oai` activation (`alpha=1.702`, `limit=7.0`), and MXFP4 experts in the real file (17-byte
GGUF blocks: one E8M0 scale byte + 16 nibble bytes per 32 values).

## What was built

- **Engine (`crates/strata-vulkan/src/gptoss.rs`, `GptOssVk`):** load `GptOss::load`; F32/F16/BF16 and the existing
  quantised matrix kinds for non-expert matrices, F32 router (with `router_b` added before routing), optional QKV
  biases, required output bias, per-head sinks and per-expert expert-major gate/up/down biases; dense SwiGLU experts
  F32/F16/BF16/Q8_0/K-quants, or native MXFP4 experts; 64-token chunk prefill and one-token decode on the shared
  layer path; `expert_weights_scale` 0/1 accepted and other values refused; non-none RoPE scaling and foreign
  architectures refused; untied `output.weight` required.
- **New rust-gpu kernels (`shaders/rust/src/gptoss.rs`):**
  - `attention_sink_window`: causal GQA over the f32 KV cache with the sink logit included in the softmax
    denominator (zero-value entry) and an optional sliding window (`window > 0`, full attention uses 0); one
    workgroup per (head, token), 256 threads, shared query/score/row reduction arrays.
  - `swiglu_oai`: the clipped `x * sigmoid(1.702*x) * (y+1)` activation.
  - `bias::add_bias_rows_at` (in `bias.rs`): adds a bias slice at an expert offset for per-expert gate/up/down
    biases.
  Both new `Pipes` kernels are optional (`gptoss_attention` when attention is built; `swiglu_oai` and the
  integer-dot `expert_mxfp4` pipeline when MoE is built).
- **MXFP4 experts:** repacked at load from 17-byte GGUF blocks to the 20-byte packed form read by the existing
  GLSL integer-dot `expert_mxfp4` kernel (named integer-dot exception, ADR 0061): f32 bits of the E8M0-half scale,
  then 16 nibble bytes per 32-value block; activations quantised with `q8k::quant_q8_0`; one item table
  `(expert id, row-in-group)` uploaded before recording (`Bind::range` slices it per expert group) so gate/up/down
  dispatches read the correct expert.
- **Slots/state/server:** `state`/`install_state`/`slot_bytes`/`load_slot` use CPU `SeqState` and
  `Slot::encode_gptoss` / `into_gptoss` (attention-only KV); `VulkanModel::GptOss(Box<GptOssVk<'static>>)` serves
  `Arch::GptOss` with f32 KV only, lazy load, slots/sessions/lookup snapshots (`mark` false), typed context overflow;
  `device_select` accepts `gpt-oss` on Vulkan with f32 KV only and keeps wgpu's refusal; the old `auto` test now
  expects Vulkan skipped (NoAdapter) then wgpu's architecture refusal as the final CPU fallback reason.
- **Docs/queue:** queue row 9, README index and architecture summary updated.

## Evidence (synthetic `tiny_gptoss_opts`, seed 11, 4 layers, width 64, 4 query / 2 kv heads, window 4 on layers
0 and 2, sinks/biases, 8 experts top-2)

- `cargo test -p strata-vulkan --lib gptoss::tests`: **7 passed**
  - F32 decode 4 tokens vs CPU worst rel **7.39e-6**, top-1 equal; reset reproduces token 0
  - MXFP4 decode vs CPU across seeds 7/11/13/42 worst rel **1.01e-6** (seed 11) / all <2e-5, top-1 equal; MXFP4
    prefill vs CPU <2e-4
  - F32 3-token prefill/slot round-trip (device -> CPU `into_gptoss`, restored next token, CPU slot on device),
    66-token multi-chunk prefill <2e-4
  - Bad tokens/context/empty-prefill refusals, untied-output requirement, foreign-architecture refusal
- `cargo test -p strata-server --features vulkan --test vulkan_gptoss`: **6 passed** (MXFP4 synthetic file: greedy
  tokens equal CPU engine with 4 device layers, typed context overflow, lazy load, slot save/restore/resave, repeat
  prompt session reuse, lookup drafts keep text)
- `device_select`: **34 passed** with the Vulkan feature, including gpt-oss acceptance with f32 KV and
  f16/int8/q4_0/k8v4 refusals
- clippy lib (panic policy) and all-targets clean for both crates; fmt clean
- full `scripts/ci.sh` green after the item-9 commit plus `bcc66cef` (the no-Vulkan-feature fix in the
  `device_select` test): **594 s, 2,868 default tests passed (194 skipped), 1,072 device tests passed (8 skipped),
  760/780 requirements**.

## Real-file evidence (`gpt-oss-20b-MXFP4.gguf`, 12,109,566,624 bytes, seed prompt `[760, 6511, 314, 9338, 369]`)

- `crates/strata-vulkan/tests/gptoss_real.rs` (`--ignored`, `--release`): `gptoss_real_matches_cpu_and_measures`
  - Vulkan open 8.69 s; 5-token prefill vs CPU last logits: **rel 2.820e-2 of the row max** (real-file float-order
    noise floor on this model not separately measured), **top-1 equal** (`13`), 4 greedy continuation tokens equal
    between CPU and Vulkan; Vulkan prefill 84.3 ms (59.3 tok/s) vs CPU 279.6 ms (17.9 tok/s)
  - `gptoss_real_decode_speed`, 300-token workload (~10 s) repeated 3x after 8-token warmup at context 916, f32 KV:
    **10.02 / 9.61 / 9.91 s = 29.93 / 31.21 / 30.26 tok/s** (33.41 / 32.04 / 33.05 ms/token); open 9.08 s in
    that run. HIP's fast-mode gpt-oss-20b reference is ~77-124 tok/s depending on context (ADR 0031/0032), so the
    Vulkan decode speed gap is open (one-workgroup-per-head/token attention, per-expert group launches and host
    item-table setup are the visible levers; unprofiled).
- Synthetic evidence above remains valid after adding `rope_pair_cos_sin` support for the real file's RoPE scaling;
  focused gptoss lib 7 / server 6 tests and clippy re-run after that change. Full `scripts/ci.sh` green after the
  real-file follow-up commit (`c424606a`): **548 s, 2,868 default tests passed (196 skipped), 1,072 device tests
  passed (8 skipped), 760/780 requirements**.

## Open

- Vulkan real-file decode speed (~54 tok/s after the MXFP4 fast path vs HIP ~77-124 tok/s) and prefill speed on long prompts; resident
  experts with no cache; server real-file requests need the gpt-4o pre-tokenizer (S17e-R012).
- f32 KV only; no device mark/rewind (lookup drafts use slot snapshots).
- Router uses the shared `route_fast`/`route_t` softmax-all + top-k + renormalise order; the real-file logits are
  within 2.82e-2 of the CPU row max with equal top-1/greedy tokens, not a CPU bit-identity check.


## MXFP4 decode fast path (2026-12-29, perf pass)

The old `step` called `forward_chunk(..., 1)` per layer: each layer uploaded the hidden vector, recorded attention and
the router, submitted and downloaded the route ids, recorded the grouped MXFP4 experts, submitted again, and downloaded
the output for the next layer (two submissions plus uploads/downloads per layer, ~100 host-device fences per token).

The new all-MXFP4 decode path (`GptOssVk::step_fast_mx`, used when every layer has MXFP4 experts; prefill and dense
models keep the existing chunk path) records the whole token (all layers and the head) in one command buffer:

- `expert_mxfp4_ids.comp` (new GLSL integer-dot kernel) reads each slot's expert id from the device `route_ids` buffer
  (instead of a host-built item table); gate/up share the token's quantised activation, down reads the per-slot
  quantised activation. `gptoss::expert_bias_ids` (new rust-gpu kernel) adds the per-slot gate/up/down biases from the
  same device ids. One dispatch computes all `k` slots of each projection.
- The hidden vector moves between layers with `copy_range` device-to-device (with barriers), route ids never leave the
  device, and the embedding upload / logits readback use persistent mapped `HostBuffer`s. One submit and one host
  readback per token (plus the mapped host writes).

Evidence (2026-12-29):

- `cargo test -p strata-vulkan --lib gptoss`: **7 passed** after the change (MXFP4 synthetic decode now runs the fast
  path; CPU worst rel 1.01e-6 seed 11 / <2e-5 all seeds, prefill/slots/F32/refusals unchanged). The fast path's
  first-layer output was checked bit-identical to the old per-layer path (`rel 0e0`) before removing the debug probe.
- Real `gpt-oss-20b-MXFP4.gguf`: parity unchanged (**rel 2.820e-2**, top-1 `13`, 4 greedy continuation tokens equal;
  prefill 85.5 ms vs CPU 265.2 ms). `gptoss_real_decode_speed` at 300 tokens x3 (context 916, f32 KV):
  **5.558 / 5.649 / 5.524 s = 53.98 / 53.11 / 54.31 tok/s (18.53 / 18.83 / 18.41 ms/token)**, from
  **29.93 / 31.21 / 30.26 tok/s (33.4 / 32.0 / 33.0 ms/token)**, a **1.75-1.77x** decode speedup. HIP's fast-mode
  reference (~77-124 tok/s) is still higher; the remaining gap is unprofiled (attention kernel, per-layer dispatch
  count/record overhead, resident-weight reads). Prefill speed on long prompts is unchanged. Full `scripts/ci.sh`
  green on `77420e0a`: **536 s, 2,902 default passed (1 slow, 206 skipped), 1,117 device passed (8 skipped),
  760/780 requirements**.


## Coalesced MXFP4 decode kernel and shared Q8_0 coalesced matvec (2026-12-29)

The one-submission fast path left the MXFP4 expert matvec uncoalesced: `expert_mxfp4_ids` gave each thread one weight row
and walked its blocks serially, so the 32 lanes of a warp read 32 rows far apart. The kernel now launches one 64-thread
workgroup per (row, slot): lanes spread the row's blocks (coalesced weight reads), each computes the exact per-block term
into shared memory, and lane 0 adds the terms in block order, so the `precise` f32 result stays bit-identical to the
serial sum. A 4-rows-per-256-thread variant measured the same/slightly slower (13.90 vs 13.82 ms/token) and was not kept.
The shared `Pipes` now also loads the existing bit-identical `matvec_q8_0_coalesced` kernel (Qwen4's large-row layout) for
Q8_0 matrices with more than 512 rows; gpt-oss attention/head products take that path in both `matvec_rows` and
`matvec_rows_prepared` (all engines get it). Profiling the real model at position 100 (wall 14.05 ms/token) gave:
`expert_mxfp4_ids` 4.40 ms (72 launches), Q8_0 coalesced 2.23 + exact 0.81 ms (97), `attention_sink_window` 1.42 ms,
`quant_q8_0` 0.61 ms (145), `rmsnorm` 0.57 ms, `bias_rows` 0.39 ms, `expert_bias_ids` 0.27 ms, the rest under 0.2 ms
each; ~2.7 ms is host recording/submission/readback of ~755 dispatches.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib gptoss`: **7 passed**; MXFP4 worst rel still `1.0133e-6`, F32 `7.3910e-6`.
- Real `gpt-oss-20b-MXFP4.gguf`: prefill parity unchanged (**rel 2.820e-2**, top-1 `13`, 4 greedy continuation tokens
  equal), prefill 82.7 ms vs CPU 272.2 ms.
- `gptoss_real_decode_speed` 300 tokens x3 (same harness as before): **4.410 / 4.953 / 5.478 s = 14.70 / 16.51 /
  18.26 ms/token = 68.03 / 60.57 / 54.77 tok/s** (prior fast path 5.558 / 5.649 / 5.524 s = 53.98 / 53.11 / 54.31 tok/s;
  pre-fast-path 33.4 / 32.0 / 33.0 ms/token = 29.93 / 31.21 / 30.26 tok/s). The run-to-run growth is the full-attention
  layers reading a longer cache as context accumulates.
- Reset-per-run ~10 s workload (`STRATA_REAL_GPTOSS_RESET=1`, 720 steps x3): **10.620 / 10.608 / 10.623 s = 14.75 / 14.73
  / 14.75 ms/token = 67.80 / 67.87 / 67.78 tok/s**. `gptoss_real.rs` gained the `STRATA_REAL_GPTOSS_RESET` option.
- Remaining gap: HIP's ~77-124 tok/s is still higher; the named leftovers are per-token host recording of ~755 dispatches
  (~2.7 ms), the still-largest MXFP4 read (~4.4 ms, ~270 GB/s effective), attention/head matvecs, and prefill speed.
  Full `scripts/ci.sh` pending.


## Descriptor-stack dispatch and current state (2026-12-29)

`Vulkan::dispatch` allocated two `Vec`s (`[DescriptorBufferInfo; 1]` and `WriteDescriptorSet`) on every recorded dispatch.
They are now fixed stack arrays of up to 16 bindings (every pipeline has at most 8), with the descriptor writes referring
into the same arrays; no arithmetic or command changed (all tests and real parity unchanged). gpt-oss's fast path records
~755 dispatches per token, so this is host overhead only.

Evidence:
- `expert_mxfp4_ids` coalescing + shared Q8_0 coalesced pass (`648fec31`) and DeepSeek2 local attention (`f4f58e30`) full
  CI on `f4f58e30`: **541 s, 2,902 default passed (1 slow, 206 skipped), 1,117 device passed (8 skipped), 760/780
  requirements**.
- Real gpt-oss `gptoss_real_decode_speed` 300 tokens x3 after the stack change: **4.063 / 4.567 / 5.097 s = 13.54 /
  15.22 / 16.99 ms/token = 73.83 / 65.69 / 58.86 tok/s** (prior coalesced pass 14.70 / 16.51 / 18.26 ms = 68.03 /
  60.57 / 54.77 tok/s; ~8% lower per run). Reset-per-run 720 steps x3: **10.611 / 10.639 / 10.630 s = 14.74 / 14.78 /
  14.76 ms/token = 67.86 / 67.68 / 67.73 tok/s**, flat within noise against the 14.75 ms from before the stack change
  (longer per-run context is dominated by GPU attention/experts). Real parity re-checked unchanged (rel 2.820e-2,
  top-1 `13`, 4 greedy equal, prefill 85.8 ms); synthetic gptoss lib 7 passed.
- Full `scripts/ci.sh` green on the stack-change commit `f4268a36`: **526 s, 2,903 default passed (1 slow, 206
  skipped), 1,117 device passed (8 skipped), 760/780 requirements**.
- Remaining open: prefill kernel coalescing/speed, the remaining gap to HIP's ~77-124 tok/s, per-token host recording
  and device MLA/routing for DeepSeek2.


## Coalesced MXFP4 chunk expert prefill (2026-12-29)

`expert_mxfp4_chunk.comp` (the new chunk-prefill MXFP4 kernel used by `mx_mv` grouped by expert; the offload path keeps
the original `expert_mxfp4.comp` unchanged so its fault-injection tests and bit-exactness are unaffected) had the same uncoalesced
one-thread-per-row layout as the old decode kernel. It now uses one 256-thread workgroup for four rows of an item
(64 lanes per row), spreading the row's blocks over the lanes and adding the exact per-block terms in block order in lane
0 (bit-identical to the old serial sum), with `mx_mv` dispatching `[ceil(rows / 4), n_rows]`. Combined with the earlier
decode fast path, this accelerates prompt chunks while keeping the exact arithmetic.

Evidence:
- `cargo test -p strata-vulkan --lib gptoss`: **7 passed** (MXFP4/F32 decode and chunk prefill parity unchanged).
- Real `gpt-oss-20b-MXFP4.gguf`: 5-token prefill parity unchanged (**rel 2.820e-2**, top-1 `13`, 4 greedy tokens
  equal), 63.4 ms vs CPU 290.2 ms; `gptoss_real_prefill_speed` 512 tokens x3: **1.966 / 1.542 / 1.540 s = 3.84 / 3.01
  / 3.01 ms/token = 260.4 / 332.0 / 332.5 tok/s**, from 2.343 / 1.812 / 1.674 s = 4.58 / 3.54 / 3.27 ms/token =
  218.5 / 282.5 / 305.8 tok/s (~15-20% faster per run). A ~10 s workload, 2048 tokens x3: **7.806 / 7.426 / 7.324 s =
  3.81 / 3.63 / 3.58 ms/token = 262.4 / 275.8 / 279.6 tok/s**.
- `tests/gptoss_real.rs` gained `gptoss_real_prefill_speed` (`STRATA_REAL_GPTOSS_PREFILL_TOKENS`, default 1024).
- Remaining prefill gap: HIP fast mode's device attention + device routing + grouped 256-row chunks reaches ~1000 tok/s
  with tolerance arithmetic; this exact split still routes on the host per chunk.
- Full `scripts/ci.sh` on `94666dda`: **584 s, 2,904 default passed (1 slow, 207 skipped), 1,117 device passed (8 skipped),
  760/780 requirements**. The new coalesced chunk kernel lives in `expert_mxfp4_chunk.comp` (the original `expert_mxfp4.comp`
  stays for `VkOffload`, whose fault-injection tests caught the shared-kernel break in the previous commit).


## Host-mapped chunk prefill I/O (2026-12-29)

`GptOssLayer::forward_chunk` previously used staging `vk.upload`/`vk.download` calls per layer for the chunk input, RoPE
table, route ids, grouped-expert index/item tables and the chunk output — several extra blocking submissions per layer —
and round-tripped the hidden state through the host between layers. The chunked prefill path now keeps all of it on the
device inside the two layer submissions:

- `ChunkIo` holds persistent mapped host buffers for the chunk input/RoPE table (CPU write), route ids and final hidden
  row readback, and the expert index/item tables (CPU write after the host routing step). `chunk_hidden` and
  `chunk_cs_dev` are shared device buffers: the first layer of a chunk copies `x` and the RoPE table from the mapped host
  buffers into device memory, and each layer copies its `final_out` into `chunk_hidden` for the next layer's `cs.x`
  (all inside its own command buffer, no extra submit). The second layer submission copies the mapped index/item tables
  into the layer's `cs.expert_idx`/`cs.items` before the grouped kernels.
- Route ids are copied from the device into the mapped readback buffer at the end of the first submission; host routing
  still groups experts by id (device routing for prefill is a separate open item). `run_layers` (the non-MXFP4 step
  path) uses the same chunk machinery with `t = 1`.
- Evidence: synthetic gptoss lib **7 passed** (F32/MXFP4 decode, MXFP4 chunk prefill, 66-token multi-chunk, slots,
  refusals unchanged); server `vulkan_gptoss` **6 passed**; real `gpt-oss-20b-MXFP4.gguf` 5-token prefill parity
  unchanged (**rel 2.820e-2**, top-1 `13`, 4 greedy tokens equal), **49.3 ms** vs CPU 340.7 ms (was 63.4 ms).
  `gptoss_real_prefill_speed` 512 tokens x3: **1.790 / 1.466 / 1.473 s = 3.50 / 2.86 / 2.88 ms/token = 286.0 / 349.2
  / 347.5 tok/s**, from 260.4 / 332.0 / 332.5 tok/s (1.966 / 1.542 / 1.540 s) after the coalesced chunk kernel.
- Remaining prefill gap: host routing/grouping per chunk and per-expert `mx_mv` calls; HIP fast mode's device attention +
  routing + 256-row chunks reaches ~1000 tok/s (`S24-R015`), the exact host-attention reference in `S24-R011` is 78 tok/s.
  Full `scripts/ci.sh` pending on this commit.


## Device-routed MXFP4 chunk prefill (2026-12-29)

For all-MXFP4 models `GptOssVk::prefill` now records an entire 64-token chunk (all layers and the hidden state
propagation) in **one command buffer**, removing the per-layer host routing readback/grouping loop:

- `record_moe_prep` already runs `route_t` on the device; its token-major `route_ids`/`wts` stay in device memory.
  `record_moe_routed_mx_rows_dev` quantises `norm2` for `t` rows once, runs the new
  `expert_mxfp4_rows_ids.comp` for gate/up/down across all `t * k` (token, slot) pairs (4 rows per 256-thread
  workgroup, 64 lanes per row, exact block-order lane-0 sum with the expert bias fused, same bits as the separate
  matvec+bias kernels), `swiglu_oai` over `t * k * n_ff_exp`, quantises the activations for all pairs, and runs
  `moe_combine_t` with the residual over all `t` tokens.
- The rows kernel is dispatched as `[tokens * k, ceil(rows / 4), 1]` (pair axis outer in the workgroup
  linearization) so all token/slot pairs for a row group run together and reuse the active experts' weight rows in L2;
  the earlier `[rows, pairs]` order streamed each expert's full matrix per pair and measured ~1.6x slower prefill.
- Each layer's `final_out` is copied to `chunk_hidden` device-to-device and into the next layer's `cs.x` inside the same
  command buffer; the host only provides the chunk's embedding rows/RoPE table in mapped buffers and receives the last
  hidden row of the last chunk for the head. `prefill_chunk_mx` handles this path; the old host-grouped `forward_chunk`
  stays for F32/mixed models. `GptOssLayer::scratch` rows were raised to `CHUNKG * n_expert_used` so down activations
  of all pairs can be quantised in one dispatch, and `ChunkGptScratch` `g`/`u`/`act` were sized for `t * k` rows.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib gptoss`: **7 passed** (F32/MXFP4 decode, MXFP4 chunk prefill, multi-chunk, slots,
  refusals unchanged); `cargo test -p strata-server --features vulkan --test vulkan_gptoss`: **6 passed**; clippy clean.
- Real `gpt-oss-20b-MXFP4.gguf` 5-token prefill parity unchanged (**rel 2.820e-2**, top-1 `13`, 4 greedy tokens
  equal), **40.6 ms** vs CPU 272.8 ms (host-mapped I/O path: 49.3 ms).
- Real prefill 512 tokens x3: **1.563 / 1.302 / 1.298 s = 3.05 / 2.54 / 2.54 ms/token = 327.6 / 393.2 / 394.4 tok/s**
  (host-mapped I/O path: 1.790 / 1.466 / 1.473 s = 286.0 / 349.2 / 347.5 tok/s; coalesced chunk before: 260.4 / 332.0
  / 332.5 tok/s).
- Longer workload, 4096 tokens x3 (cold/warm, ~16 s per run): **16.091 / 15.772 / 15.811 s = 3.93 / 3.85 / 3.86
  ms/token = 254.6 / 259.7 / 259.1 tok/s** (full-attention layers dominate as context grows). Remaining gap to HIP fast
  (~1000 tok/s with grouped 256-row chunks and device attention) is the lack of cross-token weight reuse inside one
  expert matvec and the host attention core's quadratic context growth.


## Device-grouped weight-reuse MXFP4 expert prefill (2026-12-29)

The row-batched MXFP4 kernel read each expert weight block once per `(token, slot)` pair and dispatched one workgroup
per four rows and pair. `moe_group.comp` (count, prefix, atomic scatter on device) buckets the chunk's `t * k` pairs
by expert once per layer, and `expert_mxfp4_grouped_rows.comp` (32-thread single-wave workgroup, one output row,
grid `[rows, experts]`) loops over the expert's buckets eight pairs at a time. Each weight block is decoded once and
dotted against all eight pairs' quantised activations (`K = power of two`, `nb <= 90`, 2,880-wide production shape;
other shapes keep the old kernel); the 32 lanes then sum up to eight pairs' stored block terms in parallel, each in
block order plus the bias, bit-identical to `expert_mxfp4_rows_ids`. A 256-thread/4-row variant and 16-pair batch
were measured slower (342 / 480 vs 806 tok/s at 512) from lower lane use / shared-memory occupancy; the 4-pair batch
was neutral (795 tok/s). The final kernel uses shared `terms[8 * 90]` (2.8 KB) and the `k_shift` instead of integer
division.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib gptoss`: **8 passed** (added
  `synthetic_gptoss_mxfp4_multi_chunk_prefill_matches_cpu`, 66 tokens over two chunks with >8 pairs per expert);
  `cargo test -p strata-server --features vulkan --test vulkan_gptoss`: **6 passed**; clippy clean.
- Real `gpt-oss-20b-MXFP4.gguf` 64-token prefill parity (multiple chunks, several experts over the 8-pair batch):
  **rel 1.872e-2**, top-1 `220` equal, 4 greedy continuation tokens equal; 123.9 ms vs CPU 1.93 s.
- Real prefill 512 tokens x3: **0.906 / 0.643 / 0.635 s = 1.77 / 1.25 / 1.24 ms/token = 565.1 / 796.9 / 806.5
  tok/s** (from 327.6 / 393.2 / 394.4 tok/s; cold first run includes load/first-touch).
- Longer workload, 4096 tokens x3 (~11 s per run, ~38 s total): **11.184 / 10.950 / 10.945 s = 2.73 / 2.67 / 2.67
  ms/token = 366.2 / 374.1 / 374.3 tok/s** (from 254.6 / 259.7 / 259.1 tok/s). Remaining gap at long context is the
  full-attention `attention_sink_window` kernel's quadratic per-token work (one workgroup per head/token with
  repeated 256-thread barriers); HIP fast targets ~1000 tok/s with its device attention.


## Fast attention kernels for `gpt-oss` (2026-12-29)

The original `gptoss::attention_sink_window` workgroup (one per head/token, 256 threads) processed 256-cell chunks
with ~20 workgroup barriers each and scalar per-cell dots. Two rust-gpu kernels replace it for head width `<= 64`:

- **Prefill / prompt chunks (`attention_sink_window_fast`):** one 256-thread workgroup per `(KV head, token)` with one
  32-lane subgroup per query head of the GQA group (unused subgroups return when the group is smaller). Each lane owns
  two dims (`lane`, `lane + 32`, clamped past narrower heads with zero query), the score dot is reduced with unrolled
  subgroup shuffles, online softmax uses the hardware `Exp`, and the inner loop uses `IndexUnchecked` storage loads
  plus a running row offset instead of per-load bounds checks and index multiplies (no shared memory/barriers in the
  cell loop). Grid `[n_kv, T, 1]`, subgroup size 32.
- **Single-token decode (`attention_sink_window_split`):** one 256-thread workgroup (eight 32-lane subgroups) per
  `(head, token)`; each subgroup handles a strided slice of cells with the same branch-light online softmax, then
  the eight partial softmaxes merge through shared memory (2 barriers). Grid `[n_head, 1, 1]`, subgroup size 32.
- The original kernel remains the fallback for `hd > 64` or GQA group > 8. Sinks and sliding windows are handled in
  both new kernels exactly as in the old one.

Evidence (2026-12-29):
- `cargo test -p strata-vulkan --lib gptoss`: **8 passed** (F32 decode worst rel `4.71e-6`, MXFP4 decode
  `1.25e-6`; all prefill/slot/refusal tests unchanged); `cargo test -p strata-server --features vulkan --test
  vulkan_gptoss`: **6 passed**; clippy clean.
- Real `gpt-oss-20b-MXFP4.gguf` 64-token prefill parity: **rel 1.839e-2**, top-1 `220` equal, 4 greedy continuation
  tokens equal; 120.7 ms vs CPU 1.89 s.
- Real prefill 512 tokens x3: **0.786 / 0.540 / 0.531 s = 1.53 / 1.05 / 1.04 ms/token = 651.5 / 948.2 / 963.4
  tok/s** (from 565.1 / 796.9 / 806.5; HIP grouped reference 985 tok/s at 512).
- Real prefill 4096 tokens x3 (~5.7 s per run, ~23 s total): **5.956 / 5.688 / 5.691 s = 1.45 / 1.39 / 1.39
  ms/token = 687.7 / 720.2 / 719.7 tok/s** (from 366.2 / 374.1 / 374.3 tok/s).
- Real decode reset 720 steps x3 (same session): **10.788 / 10.814 / 10.755 s = 14.98 / 15.02 / 14.94 ms/token
  (66.74 / 66.58 / 66.94 tok/s)**; the old kernel in the same session measured 18.6 ms/token (the earlier recorded
  14.75 ms run was under different machine conditions; the split kernel recovers that level). Tried and not kept:
  8-subgroup split kernel for prompt chunks (same prefill speed, worse parity), 16-pair batch, exp polynomial in
  the cell loop (no speed gain vs hardware `Exp`). Remaining gap: HIP fast long-context prefill still uses
  cooperative-matrix/WMMA attention; at 4096 tokens our attention core still scales with context (~1.4 s of 5.7 s).
- Full `scripts/ci.sh` green on `ec635e51`: **597 s, 2,907 default passed (2 slow, 207 skipped), 1,117 device passed
  (8 skipped), 760/780 requirements**.
