# Vulkan port queue: every architecture on `strata-vulkan`, retiring HIP and wgpu

Status: **queued, not started** (2026-12-28). This is the work-item queue for the port the user asked for:
Qwen4 and every other architecture on the native Vulkan engine, then retire `strata-hip` and the other device
paths. One architecture per work item, in the order below, one at a time, each closed with its own gate and
docs before the next starts. Statuses stay in this file; the resumable pointer is `.claude/session-state.md`.

## Decisions settled 2026-12-28 (ADR 0061, user answers)

1. **Kernel source language.** The Vulkan crate is **not** "full Rust" today: the host runtime
   (`crates/strata-vulkan/src/*.rs`, ~6.7k lines, `ash 0.38`, allowlisted `unsafe`) is Rust, but the kernels are
   92 GLSL files (`crates/strata-vulkan/shaders/*.comp|*.glsl`, ~2.9k lines) compiled to SPIR-V by `glslc` in
   `build.rs`. User decision: **port most kernels to rust-gpu** (Rust to SPIR-V) where its features and speed
   allow, and keep **GLSL as a deliberate "unsafe" escape hatch** where no rust-gpu/Vulkan equivalent exists.
   W0 below is the capability/build spike that names the exceptions; ADR 0061 records the decision.
2. **What "other paths" means.** Retire **both** `strata-hip` (`--device hip`, feature `hip`, `xtask hip-layout`)
   and `strata-gpu`/wgpu (`--device gpu`, feature `gpu`, WGSL) once Vulkan covers every item; keep the CPU engine
   and `strata-reference` (the oracle) and the Vulkan matvec/expert offload of `nemochonk`. GPU paths become
   CPU + Vulkan only.
3. **ADR.** ADR 0061 written (accepted). ADR 0002's purity note and ADR 0019/0021/0026/0047 are amended when item
   19 deletes the old backends.

## W0: rust-gpu capability and build spike — DONE (2026-12-28)

Status: **done**; full results are in ADR 0061's "W0 spike addendum". Summary:
- rust-gpu 0.11.0, target `spirv-unknown-vulkan1.3`, on the RX 9070 XT through the existing `strata-vulkan` host.
- Works on the device: storage buffers + push constants + global id, subgroup intrinsics (pipeline it with
  `Some(subgroup)`), workgroup shared memory + barrier + atomics, f16, f64, cooperative matrix 16x16x16
  f16 x f16 -> f32 (`spirv_std::cooperative_matrix`).
- Fails: integer dot product — no safe `spirv-std` API and inline `OpSDot` asm ICEs rust-gpu 0.11's linker
  (also on `main`). **GLSL exception:** the integer-dot matvec kernels stay GLSL until a Rust replacement
  (shifts/multiplies, unmeasured) is designed. Everything else probed is feasible in rust-gpu.
- Build: `cargo-gpu-install` 0.11 in `strata-vulkan`'s build script installs the pinned nightly
  (`nightly-2026-08-15`) and codegen backend in `~/.cache/rust-gpu` (~39 MB); stable host build; cold first build
  ~2 min, incremental <1 s; cold build needs network (offline/CI cache untested). Chosen build path; precompiled
  SPIR-V assets kept as fallback.
- Entry point: use `entry_point_name = "main"` (host `pipeline` requires `main`; a non-`main` module segfaulted
  RADV in `vkCreateComputePipelines` in the probe). Host entry-name plumbing is item 1 work.
- Not measured: real-kernel speed vs the GLSL kernels (measure at item 1).

Next: item 1 `Vulkan-Qwen4`.

## Current device-path matrix (at `b05ee991`, 2026-12-28)

| Architecture (GGUF name) | CPU | HIP | wgpu | Vulkan today |
|---|---|---|---|---|
| `qwen4exp` (Qwen4-35B-A3B, Swift) | yes | yes (`model4.rs`) | yes | no |
| `nemochonk` (Mistral 5 Nano) | yes | yes (offload) | no | matvec offload + MXFP4 expert store (`VkOffload`) |
| `qwen35moe` | yes | yes (`model35.rs`) | yes | no |
| `qwen3moe` | yes | yes (`moe.rs`) | yes | no |
| `qwen2moe` | yes | yes (`moe.rs`) | yes | no |
| `mixtral` (`llama` + experts) | yes | yes (`moe.rs`) | yes | no |
| `qwen3` (dense) | yes | yes (`moe.rs`) | yes | no |
| `qwen35` (dense, folded Bonsai) | yes | yes (`model35.rs`) | yes | yes (`VkBonsai`); non-folded dense not |
| `gpt-oss` | yes | yes (`gptoss.rs`) | no | no |
| `deepseek2` | yes | yes (`deepseek2.rs`) | no | no |
| `deepseek32` | yes | yes (`deepseek2.rs`) | no | no |
| `deepseek4` | yes | no | no | no |
| `deepseek41` | yes | no | no | no |
| `gemma4` | yes | yes (`gemma4.rs`) | no | no |
| `nemotron_h_moe` | yes | yes (`nemotron.rs`, `mamba2.rs`) | no | no |
| `lfm2moe` | yes | yes (`lfm2.rs`) | no | no |
| `granitehybrid` | yes | yes (`granite.rs`) | no | no |
| `bailingmoe3` | yes | yes (`bailing.rs`) | no | no |

Model files present on this machine (`/var/lib/strata/Strata-data/models/`): `bonsai25/`, `nemochonk-nano-q4/`,
`qwen4-35b-a3b/` (UD-Q4_K_M, UD-Q5_K_XL, UD-Q6_K). Real-file gates are possible for those three architectures
only; every other item is synthetic-fixture + CPU-reference evidence (as the HIP evidence for most of them
already is). The files of the older real models (Qwen3-30B, Swift, gpt-oss-20b, DeepSeek-Coder-V2-Lite, etc.) are
gone and a download needs the user's go-ahead.

## Shared foundation (built during item 1, reused by the rest)

`strata-vulkan` already has the reusable device layer (`Vulkan`, buffers, pipelines, recorded `Recorder` command
buffers, `HostBuffer`, timestamps, cooperative-matrix probe, push descriptors) and the two engine shapes: the
Bonsai dense engine (`src/engine.rs`, `src/engine/mtp.rs`) and the NemoChonk offload/store (`src/offload.rs`,
`src/experts.rs`, `src/plan.rs`). What the port still needs, built with the first item that needs it and then
shared, not copied per family:

- a per-architecture engine (or a common `VkSeq` engine) beside `VkBonsai`; the server side already shares the
  request path (`device_seq.rs`, `DeviceSeq`), so `VulkanBackedEngine` in `strata-server/src/vulkan.rs` has to
  become multi-architecture (today it refuses anything but folded dense `qwen35`);
- upload/load paths for the GGUF kinds each family uses, with the existing tests and parity rules;
- MoE router/expert kernels (dense matvec for decode, grouped/tiled for prompt chunks) and, where the model
  does not fit, the expert store/placement/governor/host-LRU/CPU-pool machinery that today is HIP-only
  (`expert_place.rs`, `host_cache.rs`, `cpu_pool.rs`, `vram_governor.rs`, ADR 0021/0056/0058);
- KV formats and attention variants (`strata-vulkan` has f32/f16/int8/q4_0/k8v4, split-KV decode, coop-matrix
  prompt attention, gated attention, sinks/window are still to add where a family needs them);
- slots, prefix/snapshot reuse, verify windows/MTP, `/v1/vram`, device-loss handling (unload/reload, no CPU
  fallback), and the CLI/server `--device vulkan` acceptance per architecture;
- the shared tests: synthetic parity against the CPU engine (bit-exact where the CPU path is exact, tolerance
  where the format itself is not), slot round trips, server request tests, speed measurement against the
  current HIP numbers where a real file exists.

Every item's gate: new tests written first, `cargo test -p strata-vulkan` plus the server device tests (one GPU
job at a time), real-file checks where a file exists, docs updated, and `scripts/ci.sh` green before the item
is closed. Speed is measured and recorded; a port that is correct but much slower than HIP stays open with the
gap named.

## Work items (one architecture each, in order)

Status legend: `queued` — not started; `in progress` — current; `done` — gate passed.

| # | Item | Architecture | Reference on HIP / wgpu | Evidence on this machine | Status |
|---|---|---|---|---|---|
| 0 | `W0-RustGpuSpike` | (kernel stack) | GLSL kernels in `strata-vulkan/shaders`, rust-gpu 0.11 | a first kernel through the ash host + feature/build table (ADR 0061 addendum) | done |
| 1 | `Vulkan-Qwen4` | `qwen4exp` (Qwen4-35B-A3B, Swift, Qwen3.8) | HIP `model4.rs` (5.1k lines), `expert_path`/`host_cache`/`cpu_pool`; wgpu `engine4.rs`/`layer4.rs`/`hc.rs`/`qsa.rs`/`ple.rs`/`delta.rs`/`gattn.rs` | real files UD-Q4_K_M, UD-Q5_K_XL, UD-Q6_K; CPU parity and HIP speed numbers exist | **in progress, not closed.** Built and tested: whole-model decode and token-batched prefill (512-row chunks, bit-equal to token steps and matching CPU on synthetic base/PLE/QSA/quant fixtures; rust-gpu HC/PLE/QSA/route/MoE/attention kernels plus GLSL int-dot kquant/Q8_0 matvecs with device activation quantisation); QSA radix cell selection and cell-list attention (O(n) per pass, exact against `strata_reference::qsa::selection`, tested to 64k cells); fixed-slot expert pool in segments with batched per-layer uploads of quant bytes straight from the mapped GGUF (no copy into a host vec), mapped host weights for router/MoE weights, route-count/adaptive slot-pool pass (every `device.expert_adapt_every` tokens, decaying 7/8 counts), profile save/counts persistence and seeding, `device.expert_segment_mib` segment sizing, CPU expert pool (`STRATA_CPU_EXPERTS`/server auto 3; decode-only host SwiGLU on the mapped GGUF, counters; measured ~73-76 ms/token with k = 1-2 vs ~70 ms without on UD-Q5_K_XL, slightly slower), opt-in host-memory LRU (default off: the OS page cache already holds the mapped GGUF, and a retained copy measured ~2x slower on cold decode), profile preload, host cache stats, `expert_cache_mib`/`vram_budget_mib`/`vram_governor` sizing and in-place `POST /v1/vram`; f32, f16, int8, q4_0 and k8v4 KV caches (rust-gpu f16 and quantised attention/cell kernels, generic Qwen4 int8/q4 store kernels, per-cell/head scales, readback/slot support and cross-format loads; tested against CPU same-format states, exact chunk/token parity for every format); CPU-format slot save/restore/prefix snapshots, device mark/rollback, lookup drafts and MTP residuals/drafting; server `VulkanBackedEngine` Qwen4 path (`tests/vulkan_qwen4.rs`: CPU token parity, context-full, lazy load, cache resize, slots/resave, prefix reuse, lookup/MTP drafts); real UD-Q5_K_XL decode after the speed passes (parallel expert staging, inline upload copies, split MoE overlap with resident/shared experts during staging, host-mapped router logits, per-token RoPE/PLE/QSA uploads, batched profile preload, cached activation quantisation, fused SiLU+Q8_K down quantisation `swiglu_quant_k_exp`, small-row Q8_0 split-K matvec, large-row Q8_0 coalesced matvec (decode only; bit-identical to the exact kernel), chunk MoE gather/scatter, chunk size 512, chunk activation-quant reuse with fused routed-down SwiGLU+Q8_K, tiled f32 Q8_0 prompt GEMM `gemm_q8_0_f32` for production-width matrices (rows >= 32, cols >= 2048; relative 2.2e-7 vs scalar in `tests/q8_gemm.rs`), full HIP-governor transpose in `vram_governor.rs`/`vulkan.rs` with shared budget helpers, free-memory-before-open sizing, `held_by_others` EWMA sampling, overshoot correction, resize ranking and `preload_hottest` slot filling, device-side routing via `route::route`/`route_t` (CPU-exact softmax), `bufferDeviceAddress` slot-indexed k-quant expert kernels `kquant_matvec_slots.comp` / `kquant_matvec_ids.comp` for decode and chunk pairs, fully-resident device-id decode path with a per-(layer,expert) address table, `STRATA_VK_SLOTS=0` opt-out, `tests/kquant_slots.rs`, batched prompt attention/QSA row kernels `attention_rows`/`attention_cells_rows`/`qsa_key_rows`/`qsa_score_rows`/`qsa_select_rows`, split-KV f32 decode attention `attention_decode_part`/`attention_cells_part`+`attention_merge` with `tests/qwen4_rows_kernels.rs`): decode 10 tokens **26.1-26.4 ms/token (38.0-38.3 tok/s) at 8 GiB** and **27.9-28.1 ms (35.6-35.9 tok/s) at 6 GiB** (fallback `STRATA_VK_SLOTS=0`: 28.2-28.3 ms/35.4 tok/s; was 27.3/29.4 ms before routing); parity 5 tokens rel 2.43e-2..7.68e-2 top-1 5/5; 8-token prefill cold **128.9 ms (62.0 tok/s)**, warm **38.3 ms (208.9 tok/s)**; 2,060-token prefill **12.89 s (159.8 tok/s)** (was 27.9 s/73.8; 22.89 s before chunk size 512; 16.29 s before batched rows), 90 QSA selections, final-logit rel 7.737e-2 top-1 equal to CPU (CPU batch 145.9 s); full 65,536-token real prefill after batched attention/QSA rows + profile-pinned eviction: **472.6 s (138.7 tok/s)** (was 902.5 s/72.6 after chunk 512; 498.2 s/131.5 after batched rows), 215,528 hits / 490,432 misses (1.11 TB read), 634,850 QSA selections, KV 2,960 MiB, peak device 12,920,795,968 bytes under the 13.5 GB cap, finite logits; 5 teacher-forced tokens top-1 4/5, worst rel 6.5e-2; context 65,536 opens at 12.82 GB device bytes under the 13.5 GB cap; four-pair same-expert chunk kernel `kquant_matvec_slots4.comp` + `kquant_items.glsl` (bit-exact Q4_K/Q5_K/Q6_K tests at 4/5/6/7 pairs with padded-tail non-write) and adaptive profile pinning (`pin_rank`/`pin_limit`: short <64-row chunks pin 50%, decode and >=64-row chunks pin 95%; fixed 2/3 gave 547.1 s/119.8 tok/s on 64k and fixed 95% regressed the repeated 8-token prompt to 125 ms): 2,060-token prefill **10.02-10.13 s (203-206 tok/s)** (hits 6,721 / misses 14,203 / 32.0 GiB; slots4 off in the same session 11.79 s/174.8), final-logit rel 7.737e-2 top-1 equal to CPU (231; CPU 147.1 s), 8-token prefill cold **128.0 ms (62.5 tok/s)** and warm **38.7-39.1 ms (205-207 tok/s), 0 misses**; 5-token parity unchanged rel 2.425e-2..7.677e-2 top-1 5/5; 64k with adaptive pinning + slots4 **528.5 s (124.0 tok/s)**, 215,528 hits / 490,432 misses (1.11 TB), device 12,920,795,968 bytes under the 13.5 GB cap, finite logits (identical cache counts to the 472.6 s run; 56 s slower run, cause unmeasured). Open before close: decode and prefill remain slower than HIP (~83-86 tok/s decode, ~2,000 tok/s prefill in the parity harness; remaining ~13-15 ms/token GPU compute with one router wait per layer plus 10-19 ms parallel staging partly overlapped); the CPU pool is slower (55.7 vs 35.9 ms/token at k=2, 8 GiB) and unoverlapped; chunk weight-reuse kernels (`kquant_matvec_t4`, `matvec_q8_0_exact4`) measured no prefill gain and were removed (the chunk MoE gather/scatter kernels were kept, 2,060-token prefill 87.1 -> 90.0 tok/s; full 64k after chunk 512: 902.5 s / 72.6 tok/s); the chunk activation reuse + Q8_0 f32 GEMM were added on 2026-12-28 (8-token warm 76.9 -> 68.8 ms, 2060 cold unchanged ~16.85 s, storage-read bound) and the HIP kernel diff is in `qwen4-vulkan-port.md` (`device routing/ids`, dense GEMM, next-layer staging prefetch, Q8_1 mmvq/Q6_K row16, fused producers/pairs, split-KV for f16/quant KV, async CPU pool remain open; four-pair grouped tiles and chunk staging/compute overlap are in; 16-pair tiles and precomputed Q8_K sums were tried and not kept); `VK_EXT_external_memory_host` zero-copy was tried and removed (RADV refuses file-backed mmaps; an imported anonymous host tier worked functionally but GPU host reads measured 36-431 us/matrix warm / 190 us-14.6 ms first touch against 5.7 us in VRAM, 643 ms/token in a real decode); user decision 2026-12-28: keep item 1 open and continue speed work rather than close with the gap; KV formats are built and tested on synthetic fixtures; real-file parity is approximate/noise-floor on long teacher-forced runs; full `scripts/ci.sh` passed after the split-K, gather/scatter and dispatch passes (508 s, 2,791 default + 1,051 device tests), then after chunk 512 + governor transpose + chunk activation reuse + Q8_0 f32 GEMM (522 s, 2,792 default + 1,051 device tests, 760/780 requirements); then after device routing + slot-indexed kernels (577 s, 2,793 default + 1,051 device tests), then after batched prompt attention/QSA rows + split-KV f32 decode attention (505 s, 2,798 default + 1,051 device tests), then after profile-pinned eviction (522 s, 2,798 default + 1,051 device tests, 760/780 requirements), then after four-pair grouping + adaptive pinning (567 s: 2,799 default + 1,051 device tests, 760/780 requirements), then after chunk staging/compute overlap (534 s: 2,800 default + 1,051 device tests, 760/780 requirements). Chunk staging/compute overlap: `moe_chunk` split into shared / routed subset / finish; indexed chunks mixing resident and missing experts run shared + resident routed pairs in phase 0 while the host stages missing experts and records copies into phase 1 (tables 0..2 / 3..5), compact gate/up rows, down writes original pair rows; new `qwen4_overlap` small-cache Q5_K/Q6_K chunk test matches full cache at 0.000e0. Real UD-Q5_K_XL 6 GiB: 2,060-token prefill **8.55 s (241.1 tok/s)** (from 10.02-10.13 s; same 6,721 hits / 14,203 misses / 32.0 GiB), final-logit rel 7.737e-2 top-1 equal to CPU (231; CPU 151.3 s); 8-token cold 121.6 ms (65.8 tok/s), warm 41.4 ms (0 misses); full 65,536-token prefill **368.2 s (178.0 tok/s)** (from 528.5 s/124.0 and earlier 472.6 s/138.7), same 215,528 hits / 490,432 misses (1.11 TB), 634,850 QSA selections, KV 2,960 MiB, device 12,920,795,968 bytes under the 13.5 GB cap, finite logits. Tried and not kept: 16-pair slot kernel (10.57 s vs 10.14 s four-pair) and precomputed Q8_K activation sums (no material gain). Open: next-layer HIP-style staging prefetch/side queue, K-quant/cooperative prompt GEMM, 8/16-pair grouped tiles and precomputed Q8_K activation sums, Q8_1/Q6_K specializations, fused epilogue/pair launches, split-KV for f16/quant KV, async CPU pool; docs of the HIP diff and open list in `qwen4-vulkan-port.md`. **2026-12-29 update:** prefill reached HIP parity on the 8,192-token real UD-Q5_K_XL prompt (6 GiB profile, f32 KV): **4.52-4.54 s = 1,805-1,814 tok/s** (three runs; HIP server late about 1,740-1,768, reference 1,700-2,049) after vectorised QSA score rows, 4096-row chunks, vec4 GQA cell attention, warp-shuffle Q8_0 quant, wider cooperative tiles (128-pair K-quant groups, 128-token Q8_0 GEMM), cooperative f16 PLE/indexer/router GEMMs, 128-pair K-step staging in `kquant_matvec_coop`, and f16 pre-conversion of Q8_0 chunk activations; 2,060-token prefill 1.53 s = 1,347 tok/s; 64-token parity unchanged (rel 1.311e-1 top-1 10248), 5-token decode parity unchanged; peak device 13,327,184,704 bytes at ctx 8,192. Tried and reverted: f16 activation pre-conversion for the K-quant cooperative kernel (4.52 -> 4.67 s). Full 64k run not repeated after this pass. **2026-12-29 decode pass:** steady 300-token decode benchmark (tokens 10..309, ctx 512, f32 KV, 8,192 MiB cache, 3x) went from 21.0-21.6 ms/token (46.2-47.6 tok/s) to **18.1 ms/token (55.1-55.3 tok/s)**, and **17.3-17.4 ms (57.6-57.7 tok/s)** at a 9,216 MiB cache budget (13,105,555,264 device bytes) via vectorised dense decode attention, fast route/norm/producer quant fusions, two-workgroup GDN, aligned Q8_0 weight layout and aligned K-quant block loads; 5-token decode top-1 5/5 (rel 2.2e-2..8.4e-2), 64-token prefill parity and 8k prefill speed unchanged. Still below HIP's ~69.5 server / 81.9-86 harness decode; dense Q8_0 matvecs, slot experts and per-layer host staging/recording remain the gap. Full `scripts/ci.sh` green after this decode pass: **511 s, 2,807 default + 1,051 device tests, 760/780 requirements**. Follow-up fast Q8_K quantisation, barrier-reduced split-K reduction and Q6_K word loads take the 300-token decode to **17.6 ms (56.7-57.0 tok/s) at 8,192 MiB** and **16.9-17.0 ms (58.8-59.0 tok/s) at 9,216 MiB** (5-token parity unchanged); CI green after these three commits (**512 s, 2,808 default + 1,051 device tests, 760/780 requirements**). **2026-12-29 decode overlap pass (`11319797`..`85639e66`):** overlap of independent dispatch chains (matvecs, gates/conv, attention norms/rope, expert shared/routed stages via separate scratch), fused rust-gpu HC gate+Q8_0 quant (`hc_gate_q8`, bit-exact test), FFN prequantisation beside `route_fast`, pooled command buffers/fences, single-submit mapped logits readback, next-layer prefix recording overlapped with expert submissions via a binary semaphore, 50% decode profile pin (cache half dynamic), fence-free chained expert submit, fused head gate Q8 quant; steady 300-token decode at ctx 512, f32 KV, `q5xl-profile.bin` (3x) **14.7-14.8 ms/token (67.6-68.1 tok/s) at 8,192 MiB** (306.8 hits / 13.2 misses/token) and **14.4-14.5 ms (69.0-69.4 tok/s) at 9,216 MiB** (308.6 hits / 11.4 misses; device 13,105,579,840 bytes), from 55.1-55.3 / 57.6-57.7 at pass start; 5-token parity unchanged (top-1 5/5, rel 2.213e-2, 8.357e-2, 4.450e-2, 4.653e-2, 4.921e-2); 8,192-token prefill re-checked 4.512-4.534 s = 1,806-1,815 tok/s. This is level with HIP's ~69.5 server figure and still ~2 ms behind the 81.9-86 tok/s parity harness; per-layer route readback, staging bandwidth (~2.2 ms for 25 MiB), async CPU pool and dispatch floors remain open. Tried/reverted: 32-thread coalesced Q8_0, shuffle reductions/16-lane slots, small-row coalesced routing, coalesced split-K variants, serial route top-k, packed matrix slot offsets (layers 32-39 gate/up are Q6_K), 64 KiB chunked staging copies, rust-gpu `moe_combine_hc` (1-ulp). Full `scripts/ci.sh` green after the pass: **568 s, 2,809 default passed (195 skipped in that run: 194 plus one temporary ignored probe removed after) + 1,051 device tests, 760/780 requirements**. **2026-12-29 HC combine+norm fusion (`00d8b053`):** `hc_gate_q8` precomputes HC combine weights beside the gate, the FFN gate writes the shared expert Q8_0 activation directly, and GLSL `hc_combine_norm_q8` fuses combine+norm bit-identically; 5-token parity unchanged; 300-token decode **14.4 ms (69.3-69.7 tok/s) at 9,216 MiB** and **14.5-14.6 ms (68.6-68.7 tok/s) at 8,192 MiB** (hits/misses unchanged); full `scripts/ci.sh` green: **511 s, 2,810 default passed (194 skipped) + 1,051 device tests, 760/780 requirements**. Tried/reverted: 4-lane `uvec2` coalesced Q8_0, compute-only barriers, and a rust-gpu fused HC norm (slower + ulp drift). **2026-12-29 decode producer fusions/pairs:** `delta_head_gate_q8`/`sigmoid_gate_q8` remove the quantise dispatch before delta/attention output projections, the shared gate scalar rides with the router matvec, `matvec_q8_0_splitk2`/`matvec_q8_0_pair` merge same-input Q8_0 pairs bit-exactly (`tests/matvec_q8_pair.rs`, `tests/qwen4_decode_fusions.rs`), and `hc_combine_norm_q8`/`hc_silu_q8` drop shared quant buffers (bit-exact); 5-token parity unchanged; 300-token decode **14.1-14.2 ms (70.3-70.8 tok/s) at 9,216 MiB** and **14.4 ms (69.3-69.5 tok/s) at 8,192 MiB**, hits/misses unchanged; full CI pending after this commit. Tried/reverted: paired gate+up slot kernel (slower), fused up+SiLU matvec (slower + 6-hit drift), fused MoE combine into HC norm (bit-exact but neutral), precomputed Q8_K sums in slots (slower microbench), one-barrier/warp-shuffle slot/f32 reductions (slower/neutral). Full `scripts/ci.sh` green: **514 s, 2,813 default passed (194 skipped) + 1,051 device tests, 760/780 requirements**. **2026-12-29 decode pair submission + fused HC SiLU+up+gate:** `start_pair` submits `[experts, next prefix]` in one queue submission with one fence (no chain semaphore, pre-recorded prefix has a drop guard; recorder pair test covers ordering and invalid-second refusal), and `matvec_q8_0_up_gate.comp` fuses bottleneck SiLU+Q8_0 quant, coalesced Q8_0 up matvec, `hc_gate_q8` weighted sigmoid combination, gate Q8_0 quant and inject transform (bit-exact over four activation cases in `tests/qwen4_decode_fusions.rs`); 5-token parity unchanged, steady 300-token decode **13.6 ms/token (73.3 tok/s) at 9,216 MiB** and **13.8 ms (72.6 tok/s) at 8,192 MiB**, hits/misses unchanged; full `scripts/ci.sh` green: **523 s, 2,815 default tests passed (194 skipped) + 1,051 device tests (8 skipped), 760/780 requirements**. **2026-12-29 decode wait/Q6/template/HC pass:** spin-then-block `Vulkan::wait` (2 ms), Q6_K block-alignment hoist in `kquant_items.glsl`, reused per-layer no-miss expert command buffers (`expert_templates` with Drop cleanup), warp-shuffle reduction in `matvec_q8_0_up_gate`, and no second barrier in `hc_combine_norm_q8`; all bit-exact tests and 5-token parity unchanged; steady 300-token decode **12.85 ms/token (77.8 tok/s) at 9,216 MiB** and **13.1 ms (76.1 tok/s) at 8,192 MiB**, hits/misses unchanged; full `scripts/ci.sh` green: **532 s, 2,815 default tests passed (194 skipped) + 1,051 device tests (8 skipped), 760/780 requirements**. |
| 2 | `Vulkan-Nemochonk` | `nemochonk` | Vulkan `VkOffload` + `experts.rs`; HIP path to retire | real UD-Q4_K_XL file; freshbench HIP/Vulkan results exist | **done (2026-12-29).** The server's `nemochonk` HIP offload is retired (`76891989`): `--device auto` tries Vulkan then the CPU, `--device hip` on a `nemochonk` file returns a retired refusal, S27-R011 and ADR 0058/0026 amended, CLI/test/docs updated. `VkOffload` + `experts::Store` already run the model with bit-exact CPU products; Vulkan-only real-file `scripts/real-files.sh nemochonk vulkan` passed (`REAL_EXIT=0`): replies equal (`651008b22b23`, `bdfbeb6fc90b`, `e92f6bccf1aa`, automatic store `{experts: 2079, mib: 7808, automatic: true}`), zero failed device calls, slots save/restore/rewind/cold hashes all equal (`df997ff2bded04a2`, `80a1ccb4701bac3a`, `9eacd4fdaa2f7909`). Tests: 12 `offload_device` lib, 30 `offload_auto`, 6 `offload_reporting`, 21 `offload_guard` (44 s), 12 CLI `offload_auto`; clippy default/panic-policy/device clean. Full `scripts/ci.sh` green after the item-2 commits: **497 s, 2,815 default tests passed (194 skipped) + 1,034 device tests (8 skipped; 17 removed with the HIP offload tests), 760/780 requirements**. |
| 3 | `Vulkan-Qwen35Moe` | `qwen35moe` | HIP `model35.rs`; wgpu `engine35.rs`/`layer35.rs`/`delta.rs`/`gattn.rs` | synthetic; real file gone | **in progress (starting 2026-12-29).** Design and slice plan in `research/qwen35moe-vulkan-port.md`: reuse the Bonsai mixer/delta/attention kernels and Qwen4 Q8_0/k-quant/router/MoE kernels; V0 shared weight loader/refusal tests, V1 one mixer layer vs CPU, V2 shared+routed MoE/dense SwiGLU, V3 whole-model decode+chunk prefill, V4 slots/server wiring, V5 MTP only if `nextn` fixture passes; synthetic fixtures only (real file absent, speed/reply real-file gate open). V0 done 2026-12-29: shared `strata-vulkan/src/weights.rs` extracted from `qwen4.rs` with synthetic `Cfg35` layout/refusal unit tests. V1 done 2026-12-29 (test-only `#[cfg(test)]` `src/qwen35.rs`): `Q35Role` type-policy refusals and `Qwen35MixerLayer` for a delta-net or gated-attention mixer (`rmsnorm`, projections, conv/GDN or Q/K norm/IMRoPE/attention/gate, residual, reset) against the CPU `attn_residual-{il}` trace over 3 tokens on synthetic `Cfg35`: worst rel **2.62e-6** delta, **1.55e-6** attention; F32/F16/BF16 projections only (quantised refused), delta `ssm.state_size` 128, no FFN/engine wiring yet. V2 done 2026-12-29 (test-only): `Qwen35Layer` runs dense SwiGLU and MoE (F32 router `route_fast`, shared sigmoid gate + SwiGLU, resident routed gate/up/SwiGLU/down, `moe_combine`) with full layer vs CPU `l_out` tests on `Cfg35`: worst rel 2.62e-6 MoE delta, 1.55e-6 MoE attention, 2.62e-6 dense; 45 lib tests, clippy clean. V3a done 2026-12-29: non-test `src/qwen35.rs` with shared `Vulkan`/`Pipes` device for all layers and public `Qwen35Vk` (`open`/`step`/`prefill`/`reset`/`positions`), CPU embedding-row lookup + device `output_norm`/head, quantised matrices Q8_0 + Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (rust-gpu `q8k` quantisers + GLSL exact/kquant matvecs); synthetic `Cfg35` whole-model decode vs CPU: F32 worst rel 2.77e-5 (4 greedy tokens top-1 equal), dense F32 5.54e-6, mixed quantised 0e0; sequential `prefill` API vs CPU `forward_batch` 1.31e-6, continuation 2.86e-6; reset/reproducibility and bad token/context/empty/unsupported-kind/router refusals pass; **50 lib tests**, clippy lib/all-targets clean. V3b done 2026-12-29: `prefill` splits into 64-token `CHUNK35` chunks and runs batched T-row paths: multi-row F32/Q8_0/k-quant matvecs with shared activation quantisation, T-row delta/attention kernels, batched dense/shared FFN, `route_t` + expert-id grouped `rows::gather_scatter` batched routed experts + `moe_combine_t`, fixed shared-expert width (`sh_ff`); one route-id readback per layer/chunk. Evidence: 3-token quantised prefill 1.61e-6 / continuation 2.86e-6, dense prefill 4.44e-6, 66-token multi-chunk quantised prefill vs CPU 8.08e-6 (top-1 equal), chunk vs device token path 1.07e-6 prefill / 0e0 next token; 52 lib tests, clippy clean. V4 done 2026-12-29 (synthetic): `Qwen35Vk` state/install_state/slot_bytes/load_slot via CPU `SeqState`/`Slot::encode_qwen35`/`into_qwen35` (delta conv/recurrent + f32 KV cells, damaged/shape refusals); `VulkanBackedEngine` runs `Qwen35Vk` for `Arch::Qwen35Moe` and non-folded dense `Arch::Qwen35` (folded stays Bonsai, f32 KV only, qwen4-only options refused), with lazy load, slot save/restore/resave, repeat-session reuse, lookup-draft snapshots and typed context overflow; `device_select` accepts qwen35moe. Evidence: qwen35 lib **53 passed** incl slot roundtrip restored 0e0 / device-vs-CPU 2.86e-6 / CPU-slot 2.86e-6; `tests/vulkan_qwen35.rs` **7 passed** (greedy tokens equal CPU for qwen35moe and dense qwen35) + `device_select` 29 passed; clippy clean. Still resident experts, no placement/cache, no cooperative-matrix prompt GEMMs, layer chunks host round-trip, no MTP (V5), no real file; full `scripts/ci.sh` green after V4 (**517 s, 2,833 default passed (194 skipped), 1,042 device passed (8 skipped), 760/780 requirements**). Next V5 MTP/open real-file or cooperative prompt GEMMs. |
| 4 | `Vulkan-Qwen3Moe` | `qwen3moe` | HIP `moe.rs`; wgpu `engine.rs`/`layer.rs`/`moe_layer.rs` | synthetic; real file gone | queued |
| 5 | `Vulkan-Qwen2Moe` | `qwen2moe` | HIP `moe.rs`, wgpu `engine.rs` (QKV biases, shared expert) | synthetic; real file gone | queued |
| 6 | `Vulkan-Mixtral` | `mixtral` | HIP `moe.rs`, wgpu `engine.rs` (NORM rope, biased/renormalised experts) | synthetic; real file gone | queued |
| 7 | `Vulkan-Qwen3Dense` | `qwen3` (dense) | HIP `moe.rs` one-expert path; wgpu dense `engine.rs` | synthetic; real file gone | queued |
| 8 | `Vulkan-Qwen35Dense` | `qwen35` (non-folded dense) | HIP `model35.rs`; generalise `VkBonsai` (Hadamard on/off, all kinds) | synthetic; Bonsai real files stay the gate | queued |
| 9 | `Vulkan-GptOss` | `gpt-oss` | HIP `gptoss.rs` (sink attention, window, biased router/experts, swiglu_oai, MXFP4) | synthetic; real file gone | queued |
| 10 | `Vulkan-Deepseek2` | `deepseek2` | HIP `deepseek2.rs`, `mla.rs` (MLA, grouped routing, shared expert, YaRN) | synthetic; real file gone | queued |
| 11 | `Vulkan-Deepseek32` | `deepseek32` | HIP `deepseek2.rs` + `qsa_plan.rs` (lightning indexer) | synthetic; real file gone | queued |
| 12 | `Vulkan-Gemma4` | `gemma4` | HIP `gemma4.rs` (sliding/full attention, GELU MLP, parallel routed branch) | synthetic; real file gone | queued |
| 13 | `Vulkan-NemotronH` | `nemotron_h_moe` | HIP `nemotron.rs`, `mamba2.rs` | synthetic; real file gone | queued |
| 14 | `Vulkan-Lfm2` | `lfm2moe` | HIP `lfm2.rs` | synthetic; real file gone | queued |
| 15 | `Vulkan-Granite` | `granitehybrid` | HIP `granite.rs`, `mamba2.rs` | synthetic; real file gone | queued |
| 16 | `Vulkan-Bailing` | `bailingmoe3` | HIP `bailing.rs` (KDA + MLA + MoE) | synthetic; real file gone | queued |
| 17 | `Vulkan-Deepseek4` | `deepseek4` | CPU engine only today (`deepseek4.rs`); no device reference | synthetic; real file gone | queued |
| 18 | `Vulkan-Deepseek41` | `deepseek41` | CPU engine only today (`deepseek41.rs`); no device reference | synthetic; real file gone | queued |
| 19 | `Retire-HIP-and-wgpu` | all | delete after 1-18 pass; final cleanup item | full CI + real-file regression | queued |

### Item notes

**1. `Vulkan-Qwen4` (`qwen4exp`).** The biggest and the one that matters daily. Port the graph (hyper-connections
with Sinkhorn, QSA indexer with radix/CPU-order selection, PLE streaming, gated attention and GDN, 512-expert
MoE with shared expert, `fuse3`/Q8_0/K-quant expert kinds, in-file MTP block ignored as ADR 0049) and the
storage machinery (expert placement, in-place `/v1/vram` resize, VRAM governor, host LRU cold-expert tier, CPU
expert pool overlap) onto `strata-vulkan`; write its kernels in rust-gpu where W0 found support, with GLSL only
for the exceptions W0 names and documents. The real Qwen4 file is 40 GB+ against a 16 GB card, so the expert
store/LRU is not optional. Gate: synthetic whole-model parity, real UD-Q5_K_XL parity (top-1 and error vs the
pack's noise floor as the HIP evidence uses), slot save/restore, prefix reuse, server `--device vulkan` at 64k
context under the 13.5 GB cap, and a speed record against HIP's ~83-86 tok/s decode and ~2,000 tok/s prefill
(7 GB expert cache).

**2. `Vulkan-Nemochonk`.** Already runs on Vulkan through `VkOffload` + the MXFP4 expert store under the CPU
engine (`S27-R019/R020`, freshbench HIP vs Vulkan parity). Close the HIP version out of the server path, check
`--device auto` / `--device vulkan` behaviour and slots/profile/save, fold any shared expert-store code into
item 1's store instead of copying it, and record the Vulkan-only speed/reply parity.

**3. `Vulkan-Qwen35Moe`.** Gated delta-net + attention + shared-expert MoE. The `VkBonsai` delta-net/attention
kernels cover the mixer side; add the non-folded weights, router (softmax/top-k/normalisation) and shared-expert
MoE, chunked prefill, slots (recurrent state) and MTP if the file carries one. wgpu `engine35.rs` is the
structural reference; HIP gives the bit-exact orders.

**4-8. The original five and dense families.** `strata-ip-gpu` (wgpu) already has device graphs for `qwen3moe`,
`qwen2moe`, `mixtral`, `qwen35moe` and `qwen4exp`; use those layer layouts and tests as the behaviour reference
and the HIP kernels/tests for exact arithmetic. `qwen3` is the dense one-expert form of `qwen3moe`; `qwen35`
generalises `VkBonsai` from Hadamard-folded Bonsai to plain dense (non-folded) weights and the quant kinds it
lacks.

**9-18. HIP-only and CPU-only families.** For `gpt-oss`, `deepseek2/32`, `gemma4`, `nemotron_h_moe`, `lfm2moe`,
`granitehybrid`, `bailingmoe3` the HIP fast-mode engines and their synthetic tests are the reference (S24,
S27); port the kernels and engines, keep the same synthetic fixtures. `deepseek4` and `deepseek41` never had a
device path (their HIP matvec offload was slower than the CPU engine and removed); they are Vulkan ports from
the CPU engine's structure and give them a first device path where memory allows (both real packs are
155/233 GB and absent here, so synthetic-only evidence, with the speed/memory question explicitly open). Add
each family to `Arch` dispatch and to the Vulkan server engine as it lands; do not remove the HIP/wgpu
implementations yet — they stay as the working fallbacks until item 19.

**19. `Retire-HIP-and-wgpu`.** Only after items 1-18 have passed: delete `crates/strata-hip` (and its `hip`
feature from `strata-server`/`strata-cli`, `scripts/ci.sh`/CI steps, `xtask hip-layout`, kernel tests and
layout checks), delete `crates/strata-gpu` and its WGSL kernels (decision settled: CPU + Vulkan only), remove
`--device hip|gpu` and their options, make `--device auto` try Vulkan then CPU (and the Vulkan offload for
`nemochonk`), update config docs, `README.md`, `AGENTS.md`, `architecture.md`, ADRs 0002/0019/0021/0026/0047
(amended or superseded), `ai-docs/README.md` indexes, and run full `scripts/ci.sh` plus real-file checks for
Bonsai, Qwen4 and NemoChonk. Until then both old backends remain buildable and tested.

## Not in this queue (unless the user adds them)

- New model downloads for the architectures whose files are gone.
- Changing the CPU engine, the server API, or the `strata-reference` oracle.
- Reviving the unbuilt proposals (HIP graphs, software PDL, Qwen4 expert split, etc.) — they belong to the old
  backend and are not ported unless separately requested.
- `krnl` (rust-gpu 0.9, 2023 nightly, no cooperative matrix/int-dot API) stays rejected; rust-gpu itself is W0.
