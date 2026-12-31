# Qwen4 (`qwen4exp`) on `strata-vulkan`: concrete port inventory

Status: **inventory + implementation progress** (2026-12-28), queue item `Vulkan-Qwen4` (ADR 0061). The inventory
below was written before the port; the current state is in this block and in `vulkan-port-queue.md`:

- **Built, tested on synthetic fixtures:** `Qwen4Vk` whole-model decode and token-batched prefill (`CHUNK = 512`, exact
  logits/state against token-by-token on base, PLE layers 0/1, QSA and quant-expert fixtures); rust-gpu kernels for
  HC/PLE rows, delta-net, QSA key/score, gated attention, router, MoE combine and residual attention; GLSL int-dot
  Q8_0 and Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL multi-token matvecs with device `quant_q8_0`/`quant_q8_k`; radix QSA block
  selection (`qsa_select`, one dispatch, exact vs `strata_reference::qsa::selection` through 64k cells) and
  `attention_cells` (cell list, bit-equal to dense decode for dense lists); 512-row prefill scratch (~360 MiB).
- **Expert storage / adaptation:** routed-expert use counters per layer/expert, `adapt_from_counts` loads the hottest non-resident experts into free/LRU slots (decayed 7/8 at each due pass, server `device.expert_adapt_every`/`max_swaps`), `device.expert_profile_save` writes the learned profile and `.counts` lifetime totals atomically (re-read on load, saved on unload/drop/periodically); fixed-slot device pool in segment buffers (shared slot layout, batched per-layer upload of quant bytes direct
  from the mapped GGUF with padded staging writes, mapped host weights for the small router/MoE vectors, LRU
  eviction), optional per-expert segment sizing (`device.expert_segment_mib`, S08-R016: each segment buffer holds
  `floor(bytes / slot bytes)` experts, min 64 MiB, needs the profile or adaptive tier), opt-in host LRU
  (`STRATA_HOST_EXPERT_CACHE=1`; 65% `MemTotal` soft limit, 2 GiB `MemAvailable` reserve; default off because the
  OS page cache already holds the mapped GGUF and retaining a second copy measured ~2x slower on cold decode),
  profile preload, hit/miss/read-byte counters, dynamic grow/shrink by whole segments, and server
  `expert_cache_mib`/`vram_budget_mib`/`vram_governor` sizing with `POST /v1/vram` and 2 s governor ticks.
- **CPU expert pool:** decode-only (`STRATA_CPU_EXPERTS=k`, `set_cpu_experts`/`set_cpu_experts_auto`): the highest
  selected slots (a fixed rule on the ids) compute their SwiGLU FFN on the host from the mapped GGUF views with
  `strata-engine`'s matrix kernels, the device computes the rest and the shared expert; the CPU weighted sum is
  uploaded into the first CPU slot with weight 1 and the other CPU slots are zeroed, so the result is deterministic and
  the CPU experts are still counted as routed uses. Layer/routed/taken/time counters (`CpuPoolCounts`) are exposed on
  the engine and server. Prompt chunks stay on the device. The server's automatic default is **off on Vulkan**
  (`set_cpu_experts_auto` sets 0; an explicit `STRATA_CPU_EXPERTS`, 0 included, still wins): measured before the decode
  speed pass ~70 ms/token without the pool vs ~73-76 ms with k = 1-2, and at the current decode speed the synchronous
  host matvecs are far slower (on the real 8,377-token prompt, 3 host experts gave 24.2 tok/s against 35.7 pool-off
  before the later kernel passes). Kept as an option with the slowdown recorded; the HIP server default (3) was not
  changed.
- **Decode/prefill speed pass (2026-12-28):**
  - Expert uploads are written in parallel across the staging buffer (the single-threaded mapping copy was the
    decode bottleneck), the staging buffer prefers card-local host-visible memory (`device_buffer_mapped`), and the
    decode upload copies are recorded into the layer's own recorder instead of a separate submit/wait; the chunk
    path does the same.
  - Decode splits MoE into a first submission (shared + already-resident routed experts) that runs while the host
    stages this layer's missing experts, then the missing-expert compute + combine; the overlap hides part of the
    staging.
  - Decode router logits write into a mapped readback buffer (no per-layer copy submission), the RoPE table, PLE
    embedding and QSA query table are uploaded once per token (previously per layer), and profile preload batches
    its ranked experts per layer (`open` ~1.7-2.3 s).
  - Measured on UD-Q5_K_XL (profile `q5xl-profile.bin`, f32 KV, 5 teacher-forced decode tokens): 6 GiB cache
    71.9 ms/token (13.9 tok/s) before -> 38.2 ms/token (26.2 tok/s); 8 GiB cache 35.9 ms/token (27.8 tok/s).
    8-token prefill cold 280.6 ms (28.5 tok/s) -> **170.6 ms (46.9 tok/s)**, warm 80.4 -> 76.8 ms (104.1 tok/s).
    2,060-token long prefill 27.9 s (73.8 tok/s) -> 23.66 s (87.1 tok/s), and with the gather/scatter kernels
    below 22.89 s (90.0 tok/s); final logits relative 7.509e-2, top-1 equal to CPU.
  - **Large-row Q8_0 coalesced matvec (same day):** the exact Q8_0 kernel also ran one thread per row for the large
    dense matrices (output head 248320x2048 measured 2.09 ms, 8192x2048 42 us, 12288x2048 75 us). A new GLSL
    `matvec_q8_0_coalesced` (8 lanes per row, 64 threads = 8 rows per workgroup, each lane owns one of the eight
    accumulators; same arithmetic and reduction order as the exact kernel, verified bit-for-bit in
    `tests/matvec_q8_splitk.rs`) brings those to 1.36 ms, 22 us and 48 us. It is used for Q8_0 matrices with rows > 512
    in decode only: in the chunk path it slowed the 2,060-token prefill (23.8 s -> 30.6 s), so chunks keep the exact
    kernel (bit-identical outputs per token). Decode (10 tokens): 6 GiB **29.4 ms/token (34.0 tok/s)** (from 31.5 ms /
    31.8) and 8 GiB **27.2 ms/token (36.7 tok/s)** (from 27.3 ms / 36.6); 5-token parity stays rel 1.7e-2..8.3e-2,
    top-1 5/5. 8-token prefill cold 181.0 ms (44.2 tok/s), warm 76.9 ms (104.0 tok/s); the current chunk path is
    unchanged from the 64k run below (1,003.8 s / 65.3 tok/s before chunk 512; 902.5 s / 72.6 tok/s with it).
  - **Small-row Q8_0 split-K matvec (same day):** Q8_0 dense matrices with few rows and long columns (rows <= 512,
    cols >= 2048: HC down/inject, beta/alpha, shared gate/up, attention k/v) ran one thread per row with too few
    threads to fill the card (a 256x8192 matvec measured 154 us at idle clocks vs 26 us for 8192x2048). A new GLSL
    `matvec_q8_0_splitk` gives each row a 256-thread workgroup and reduces the eight accumulators in a worktree;
    it is used by both decode and chunk for those shapes (the chunk/step outputs stay bit-equal, while its summation
    order is not the CPU-exact `matvec_q8_0_exact` order; `nemochonk` keeps the exact kernel). 8 GiB cache, 10
    tokens: 30.1 ms/token (33.2 tok/s) -> **27.3 ms/token (36.6 tok/s)**; 6 GiB: 31.5 -> **31.5 ms/token
    (31.8 tok/s)**; 5-token 8 GiB: 30.5 ms/token (32.8 tok/s), parity rel 1.7e-2..8.3e-2 top-1 5/5 (improved from
    4/5). New `tests/matvec_q8_splitk.rs` checks it against the exact kernel within f32 rounding. The 64k prefill
    re-run with it (and gather/scatter) is in the full-prompt bullet below: 1,003.8 s / 65.3 tok/s (902.5 s / 72.6
    tok/s after chunk 512).
  - **Chunk size 512 (same day):** the prompt chunk was raised from 256 to 512 rows (scratch +~176 MiB, still
    fitting the 64k context at 12.82 GB device bytes under the 13.5 GB cap), and the upload staging buffer now grows in
    16 MiB steps above 16 MiB instead of doubling (saves up to ~150 MiB of host-visible BAR memory). The 2,060-token
    prefill dropped from 23.79 s (86.6 tok/s, 33,791 misses / 75.9 GiB read) to **16.82 s (122.5 tok/s, 20,385
    misses / 45.7 GiB read)**; 8-token prefill is unchanged (one chunk): cold 181.0 ms, warm 76.9 ms. The full 64k
    run with chunk 512 dropped from 1,003.8 s (65.3 tok/s, 1,222,617 misses / 2.76 TB) to **902.5 s = 72.6 tok/s**
    (698,447 misses / 1.58 TB), 634,850 QSA selections, KV 2,960 MiB, device 12,822,436,672 bytes under the 13.5 GB
    cap, finite logits.
  - **Chunk MoE gather/scatter (same day):** the chunked prefill path gathered each expert group's token rows and
    scattered its outputs with one copy per token use (~1.3M copy commands for 2,060 tokens); a new rust-gpu
    `rows::gather_scatter` kernel replaces them with one gather and one scatter dispatch per expert group (the
    indices live in one host-visible buffer per layer chunk, written before the submission that uses them).
    2,060-token prefill 23.66 s (87.1 tok/s) -> **22.89 s (90.0 tok/s)**; 8-token prefill cold 185.7 ms (43.1 tok/s),
    warm 77.5 ms (103.2 tok/s); the full 65,536-token run was not repeated after this change.
  - **Decode dispatch pass (same day):** activation quantisation is now cached per shared input (hc down/inject,
    delta qkv/gate/beta/alpha, attention q/k/v, shared gate/up, and routed gate/up across all experts), and the routed
    down activation fuses SiLU + Q8_K quantisation in the new rust-gpu `swiglu_quant_k_exp` (the standard `exp` of
    `silu_mul`, so the logits stay bit-identical). This removes ~1.4k of ~4.1k dispatches per token. 5-token decode:
    **35.3 ms/token (28.3 tok/s) at 6 GiB** and **33.2 ms/token (30.1 tok/s) at 8 GiB**; the 5-token teacher-forced
    prompt keeps relative 2.3e-2..6.5e-2 and top-1 4/5. Tried and removed: chunk weight-reuse kernels (4-token
    `kquant_matvec_t4` and `matvec_q8_0_exact4` in the chunk path) were bit-identical but did not speed up the
    2,060-token prefill and slowed the 8-token warm prefill, so the chunk path stays on the existing kernels.
  - **Chunk activation reuse and routed-down fusion (same day):** the chunk path now caches the activation quantisation
    per shared input exactly as decode does (`quantize_chunk_act`/`mv_chunk_preq`: delta qkv/gate/beta/alpha, attention
    q/k/v, HC down+inject (inject moved right after down, same output), shared gate/up, routed gate/up per expert group),
    and fuses the routed down projection's SwiGLU + Q8_K quantisation with `swiglu_quant_k_exp` for Q6_K/Q5_K/Q4_K down
    matrices when the row width is whole 256-blocks (real packs: 512), removing `silu_mul` and a quant dispatch per
    expert group. The synthetic fixtures stay bit-identical to token steps.
  - **Tiled f32 Q8_0 prompt GEMM (same day):** new GLSL `gemm_q8_0_f32` ports the weight-reuse idea of HIP's prompt GEMM
    without a BLAS: a 128-thread workgroup computes a 64-token x 64-row output tile from shared-memory 64x32 tiles, one
    dequantised Q8_0 weight block serving 64 tokens; f32 throughout. Used by `mv_chunk` for Q8_0 matrices with
    `rows >= 32 && cols >= 2048` (production-width dense/shared matrices; narrower matrices and the synthetic fixtures
    stay on the exact matvec path because the GEMM's f32 reassociation is not bit-identical to decode). New
    `tests/q8_gemm.rs` checks partial tiles (70x69x96, 33x260x128, 5x64x64) against a scalar Q8_0 dot: relative
    `1.0e-7..2.2e-7`. Real UD-Q5_K_XL, 6 GiB profile: 8-token warm prefill 76.9 -> **68.8 ms (116.4 tok/s)**, cold
    181.0 -> **170.3 ms (47.0 tok/s)**; 2,060-token cold prefill 16.85 s = 122.3 tok/s (misses/storage read dominate,
    unchanged from 16.82 s); 8-token parity unchanged rel 3.400e-2 top-1 match; the 2,060-token teacher-forced final
    logits relative 1.103e-1 with top-1 equal to the CPU batch (CPU 150.1 s; test limit 7.24e-1; previously 7.509e-2
    before the f32 GEMM/preq changes, still inside the long-prompt drift floor). Full `scripts/ci.sh` run after these
    changes is recorded below.
  - **VRAM governor transposed from HIP (same day, ADR 0056):** the shared GGUF budget helpers (`expert_split_bytes`,
    `device_non_expert_bytes`, `GOVERNED_LOAD_ALLOWANCE`, `governed_kv_estimate` for all five KV formats) now live in
    `vram_governor.rs` and serve both engines. Vulkan `build` sizes a governed load *before* opening from the card's
    free memory minus the reserve, non-expert weights, KV estimate and 2.5 GiB allowance (capped by `expert_cache_mib`,
    `vram_budget_mib` and the expert bytes), then settles to the measured free memory after open and corrects grow
    overshoot with `up_to_reserve`; `governor_tick` now computes other programs' usage with
    `held_by_others(free,total,ours)` (new `Vulkan::memory_budget_now` exposes the heap budget; EWMA/variance term is no
    longer sampled as 0), applies `up_to_reserve`/`grow_above_reserve`, logs `others_mib`, counts resizes
    (`governor_resizes`), and `POST /v1/vram` settles through `settle` plus overshoot correction. A grow's newly added
    slots are filled from the hottest ranking (`Qwen4Vk::preload_hottest`, batched per layer: recent counts, else the
    profile's ranking, else saved lifetime counts), instead of staying empty until an adaptive pass; the server keeps
    the parsed profile for that. Server `tests/vulkan_qwen4.rs` (11 tests) passes with the transposed governor; its
    real-device benefit is unmeasured (the real-file speed runs use fixed cache budgets).
  - **Device-side routing and slot-indexed expert kernels (same day):** wired `route::route` / `route::route_t` into
    the decode and chunk layer prefixes; their softmax matches the CPU's `exp_ggml` f32 and f64 sum (parallel f64
    workgroup sum; the shader crate enables the Float64 capability, present on the test card). Router logits stay in
    device buffers; decode reads only the selected ids (and weights only when the CPU pool is on), chunk reads ids only
    and keeps weights in a device-mapped buffer. `Vulkan` enables `bufferDeviceAddress` when supported
    (`Buffer::device_address`); new GLSL `kquant_matvec_slots.comp` (`GL_EXT_buffer_reference`) takes a table of active
    slots (matrix device address, output slot, activation block base). Decode gate/up run one launch each over all
    active slots and down one launch with per-slot activations; the two-phase hit/miss overlap uses separate tables.
    The chunk path runs the same kernel over every token-slot pair: one gate, one up, one fused SwiGLU+Q8_K and one
    down launch with pair-major outputs feeding `moe_combine_t` directly (no host expert groups or gather/scatter);
    `STRATA_VK_SLOTS=0` opts out. A fully-resident expert cache (all experts preloaded at open when capacity >= total
    experts) also uses `kquant_matvec_ids.comp` with a per-(layer,expert) address table and the on-device route ids
    (`moe_routed_indexed_device`), recording a whole decode token in one command buffer with no per-layer host
    readback; partial caches (all real 6-8 GiB runs) still read the 8 ids per layer to stage missing experts, as HIP's
    host-cache path does. New `tests/kquant_slots.rs` checks `bufferDeviceAddress` and the slot table against
    `vec_dot` on two slots (relative < 1e-5). Evidence: real 5-token parity rel 2.43e-2..7.68e-2 top-1 5/5; 8-token
    prefill cold **134.2 ms (59.6 tok/s)** and warm **42.1 ms (189.9 tok/s)** (from 68.8 ms / 116.4); 2,060-token long
    prefill **16.29 s (126.5 tok/s)** with final logits rel 7.737e-2 top-1 CPU (from 16.85 s / 122.3 / 1.103e-1);
    decode 10 tokens at 8 GiB **26.1-26.4 ms/token (38.0-38.3 tok/s)** against `STRATA_VK_SLOTS=0` 28.2-28.3 ms
    (35.4 tok/s), and at 6 GiB **27.9-28.1 ms/token (35.6-35.9 tok/s)**. Synthetic full-cache quant fixtures exercise
    the device-id path; full `scripts/ci.sh` after these changes is recorded below.
  - **Batched prompt attention and QSA rows (same day):** the chunk path no longer dispatches QSA key/query/selection or
    attention per token for f32 KV. New rust-gpu kernels: `qsa_key_rows` (one workgroup per indexer block completed in
    the chunk, using the layer's key-rope table), `qsa_score_rows`, `qsa_select_rows` (one 1024-thread workgroup per
    sparse row, per-row plan derived from `cells0 + row`), `attention_rows` (dense f32 attention tiled by rows, same
    per-row arithmetic as `attention_decode`, score scratch sized by a row tile), and `attention_cells_rows` (cell-list
    attention over the selected lists). The chunk path batches the QSA key projection/append (`k_proj` over all rows,
    one copy into the cache, `qsa_key_rows`), dense attention rows in tiles, and for the sparse suffix batches `q_proj`
    (`mv_chunk_any_at`, covering f32 and quantised indexer projections), per-head RMS norm, rope, block scores, radix
    selection and cell-list attention rows. New `tests/qwen4_rows_kernels.rs` checks `qsa_select_rows`,
    `qsa_score_rows`, `attention_cells_rows` and the split-KV pieces against the per-token kernels. Evidence: 8-token
    prefill warm **38.3 ms (208.9 tok/s)** (from 42.1 ms / 189.9), cold 128.9 ms (62.0 tok/s); 2,060-token prefill
    **12.89 s (159.8 tok/s)** (from 16.29 s / 126.5), final logits rel 7.737e-2 top-1 CPU; and the full 65,536-token
    prefill **498.2 s (131.5 tok/s)** (from 902.5 s / 72.6).
  - **Profile-pinned expert eviction (same day):** profile preload filled the slot pool with the hottest ranked experts,
    but sequential layer order with a working set larger than the cache evicted them; the 2,060/64k prefill hit rates
    were near zero (547 hits / 20,377 misses; 100 hits / 705,860 misses). `Qwen4Vk` now pins the top 95% of profile-
    ranked experts that fit the pool (`pinned` flat vector): eviction takes the LRU unpinned slot first, falling back
    to pinned only when every candidate is pinned; the remaining 5% stream slots serve cold selected experts. On the
    2,060-token prefill hits rose 547 -> **6,732**, misses 20,377 -> **14,192**, read 45.7 -> **32.0 GiB**, and time
    **12.89 -> 12.02 s (171.3 tok/s)**. On the full 65,536-token prefill hits rose 100 -> **215,528**, misses
    705,860 -> **490,432** (read 1.59 TB -> **1.11 TB**) and time 498.2 -> **472.6 s (138.7 tok/s)**, device
    12,920,795,968 under the 13.5 GB cap, finite logits. Short-context decode (8 GiB 26.1 ms/token, 6 GiB 28.3 ms/token)
    and 5-token parity are unchanged. This fixed 95% pin left only 5% of the pool for streaming and starved the repeated
    8-token prompt (same 627 misses, 125 ms instead of 38 ms); adaptive pinning below fixes that.
  - **Split-KV decode attention (same day):** new rust-gpu `attention_decode_part` + `attention_merge` and
    `attention_cells_part` (+ the same merge) for f32 KV: at `n_cells` / `n_sel` >= 1024, decode attention splits
    the cells into `clamp(n/512, 2, 32)` KV splits (score scratch indexed by the original cell/index so splits stay
    disjoint), each part writes `[m, l, acc[hd]]`, and the merge reweights partials by `exp(m_s - m_max)`. Short
    contexts keep the existing single-workgroup kernels (bit-identical); f16 and quantised KV keep their existing
    kernels. `Scratch` gets a `nh * 32 * (hd + 2)` partial buffer. `tests/qwen4_rows_kernels.rs` also checks the
    dense and cell-list split kernels against the base kernels at splits=4 (relative `1.5e-6` and `1.6e-6`); a real
    2,060-token prefill followed by a decode step at context 4,096 (sparse cell-list split path) is finite.
  - **Four-pair same-expert chunk kernel and adaptive pinning (same day):** `kquant_items.glsl` now holds the shared
    Q4_K/Q5_K/Q6_K/IQ item functions; new `kquant_matvec_slots4.comp` decodes each weight block once for up to four
    same-expert token pairs (table groups of four `uvec4`; padded entries carry output bit 31 and never write), and
    `moe_chunk_routed_indexed` sorts pairs by cache slot and uses it while gate/up/down are K-quant and group padding
    stays under 50% (`groups * 4 <= np * 3 / 2`). `tests/kquant_slots.rs` checks Q4_K/Q5_K/Q6_K at 4/5/6/7 pairs and
    the padded tail bit-for-bit against `kquant_matvec_slots`. Pinning became adaptive (`pin_rank`/`pin_limit`): short
    chunks (<64 rows) pin the top 50% so the repeated 8-token prompt keeps its cold experts, while decode and chunks
    >=64 rows pin 95% for cross-chunk profile hits. Fixed pin fractions were swept on the 2,060-token prefill: 0% 10.96 s,
    50% 10.60 s, 60% 10.53 s, 67% 10.43 s, 95% 10.02-10.13 s; 75% already regressed the repeated 8-token prompt
    (133.9 ms, 507 hits / 722 misses) and fixed 2/3 gave 547.1 s / 119.8 tok/s on 64k (155,445 hits / 550,515 misses /
    1.24 TB). With adaptive pinning: 2,060-token prefill **10.02-10.13 s (203-206 tok/s)**, hits 6,721 / misses 14,203 /
    32.0 GiB; same-session slots4 off 11.79 s (174.8 tok/s), so grouping is a 14% gain; final-logits parity rel 7.737e-2,
    top-1 equal to CPU (231), CPU batch 147.1 s; 8-token prefill cold 128.0 ms / 62.5 tok/s, warm 38.7-39.1 ms / 205-207 tok/s with 1,229 hits /
    0 misses (from 125 ms before adaptive pin); 5-token parity unchanged (rel 2.425e-2..7.677e-2, top-1 5/5); 64k with
    adaptive pinning + slots4 **528.5 s = 124.0 tok/s**, hits 215,528 / misses 490,432 / 1.11 TB, device
    12,920,795,968 bytes, finite logits — identical cache counts to the earlier 472.6 s run but 56 s slower (cause
    unmeasured, likely machine load or clock variance; a cleaner rerun is open). Full `scripts/ci.sh` after this change:
    **567 s: 2,799 default + 1,051 device tests, 760/780 requirements**.
  - **Chunk staging/compute overlap (same day):** `moe_chunk` is split into `moe_chunk_shared`, `moe_chunk_routed_subset`
    and `moe_chunk_finish`, and an indexed (K-quant) chunk whose selected pairs mix resident and missing experts runs
    the shared expert plus the already-resident routed pairs in phase 0 while the host stages the missing experts and
    records their copy commands into the phase-1 recorder; after phase 0's fence the missing pairs, combine and
    residual fold run (the two phases use slot tables 0..2 and 3..5 and pack gate/up rows compactly in pair order while
    down still writes `moe_combine_t`'s pair rows). `tests/qwen4_overlap.rs` adds a Q5_K/Q6_K small-cache chunk test
    (mixed residency) that matches the full-cache engine at `0.000e0`. Real UD-Q5_K_XL, 6 GiB: 2,060-token prefill
    **10.02-10.13 -> 8.55 s (241.1 tok/s)** with the same 6,721 hits / 14,203 misses / 32.0 GiB read; 8-token prefill
    cold 121.6 ms (65.8 tok/s), warm 41.4 ms (0 misses; within run noise); the full 65,536-token run dropped from
    528.5 s (124.0 tok/s; earlier 472.6 s before the grouping/pinning changes) to **368.2 s = 178.0 tok/s** with the
    same 215,528 hits / 490,432 misses / 1.11 TB read, 634,850 QSA selections, KV 2,960 MiB, device 12,920,795,968
    bytes under the 13.5 GB cap and finite logits; final-logits parity rel 7.737e-2, top-1 equal to CPU (231), CPU batch 151.3 s; full `scripts/ci.sh`:
    **534 s: 2,800 default + 1,051 device tests, 760/780 requirements**.
  - **Prompt speed pass, 2026-12-29 (commits `cc868f3d`..`48103abe`):** vectorised `qsa_score_rows_fast`, 4096-row
    chunks under the VRAM cap (dense-attention scratch caps, PLE buffer alias), vec4 sparse GQA cell attention and the
    tiled f32 QSA projection, warp-shuffle Q8_0 activation quantisation, wider cooperative tiles (128-pair K-quant
    groups, 128-token Q8_0 GEMM; fixed a missed 128-entry group offset caught by extending the `kquant_slots` test to
    200 pairs), cooperative f16 GEMMs for BF16-rounded (PLE/indexer) and F32 router projections, eight Q8_0 blocks per
    quantisation workgroup, staging all 128 activation pairs per K step in `kquant_matvec_coop` (barriers 16 -> 2 per
    K step), and pre-converting Q8_0 chunk activations once to f16 (`quant_f16.comp`) for `gemm_q8_0_coop`. Real
    UD-Q5_K_XL, 6 GiB profile, f32 KV, 8,192-token prefill: **5.86-5.92 s (1,390 tok/s)** after warp-shuffle quant ->
    **5.15 s (1,590)** after wider tiles -> **5.08 s (1,613)** after the BF16/projection GEMM -> **4.98-4.99 s (1,641)**
    after the 8-block quant workgroup -> **4.86-4.90 s (1,678)** after the router GEMM -> **4.71-4.73 s (1,735)** after
    the K-quant barrier cut -> **4.52-4.54 s = 1,805-1,814 tok/s** after the f16 activation pre-conversion (three runs;
    HIP's late server measurement on an 8k prompt was about 1,740-1,768 tok/s, the reference 1,700-2,049). 2,060-token
    prefill 1.53 s = 1,347 tok/s (from 1.73 s / 1,190 after the earlier passes). This is to the prefill-parity target;
    the full 64k run has not been repeated after these kernels. Peak device bytes at ctx 8,192: 13,327,184,704 (13.33 GB,
    under the 13.5 GB cap; the f16 activation scratch adds ~67 MB). Real 64-token warm prefill 295 ms (217 tok/s), parity
    unchanged rel 1.311e-1 top-1 10248; 5-token decode parity unchanged (rel 2.425e-2..7.677e-2, top-1 5/5); 8k expert
    counts moved slightly (3,936/9,209 -> 3,932/9,240) from the f16 router approximation. Tried and reverted: feeding
    the K-quant cooperative kernel a pre-converted f16 activation buffer (scalar f16 gather and 2x activation bytes
    outweighed the saved decode: 8k 4.52 -> 4.67 s, profile `kquant_matvec_coop` 899 -> 1,114 ms; the Q8_0 activation
    pre-conversion above is kept). The synthetic fixtures keep the exact kernels. Full `scripts/ci.sh` green after this
    pass: **512 s: 2,806 default tests passed (194 skipped) + 1,051 device tests passed (8 skipped), 760/780
    requirements** (fixed two clippy lints in the new code on the way).
  - **Decode speed pass, 2026-12-29:** a steady 300-token decode workload (tokens 10..309, ctx 512, 8,192 MiB expert
    cache, f32 KV, `q5xl-profile.bin`, 300 tokens about 10 s with the open, repeated 3x) read **21.0-21.6 ms/token
    (46.2-47.6 tok/s)**, 301.1 hits / 18.9 misses per token (42 MiB staged), against the earlier 10-token cold figure of
    26.1 ms. After this pass it reads **18.1 ms/token (55.1-55.3 tok/s)** at 8,192 MiB and **17.3-17.4 ms (57.6-57.7
    tok/s)** with the cache budget at 9,216 MiB (device 13,105,555,264 bytes under the cap; 307.1 hits / 12.9 misses).
    Kernel changes: vectorised dense GQA decode attention `attention_decode_fast` (coalesced warp-per-cell QK, shared
    value-part reduction; `attention_decode` 0.90 -> 0.16 ms/token), warp-shuffle `route_fast` (0.84 -> 0.35-0.37),
    fast inline Q8_0 activation quantisation in `mv_ref`, `hc_norm_fast` and fused `hc_norm_q8` (norm + Q8_0 for the
    HC down/inject; ~0.8 + 0.4 quant -> 0.57 ms), `hc_silu_q8` and `silu_mul_q8` producer+quant fusions, two-workgroup
    `gdn_decode_fast` (0.51 -> 0.35), aligned per-row Q8_0 weight layout across `prep_rows`/`offload.rs` and the dense
    matvec/GEMM shaders, aligned K-quant block loads (`k4_scale_min`/`q4`/`q5` item reads as words), and AHEAD 8 in
    `matvec_q8_0_coalesced`. The 8k prompt is unchanged after the layout (4.54 s = 1,805 tok/s); 64-token warm prefill
    295 ms and rel 1.311e-1 top-1 10248 unchanged; 5-token decode top-1 5/5 (rel 2.2e-2..8.4e-2 after the
    approximate decode attention/router/norm kernels; token 1 is 8.36e-2 of the 1e-1 check). Tried and reverted:
    coalesced warp-reduced split-K Q8_0 (top-1 drift on the 5-token check: rel 1.013e-1; the original reduction order
    was restored), shared-staged coalesced split-K (slightly slower, 18.5 vs 18.0 ms), `matvec_f32_fast` (slower than
    `matvec_f32_t` in isolation), and a fused GLSL `moe_combine_hc` (exp rounding changed token 0 top-1; reverted).
    Decode remains below HIP's ~69.5 tok/s server / 81.9-86 parity harness; the remaining gap is the dense Q8_0
    circulation (coalesced ~4.5 ms, split-K ~2.1 ms), slot experts (~2.9 ms), per-layer host recording/staging
    (~2 ms), PLE f32 matvec (~0.8) and small-kernel launch floors. The synthetic fixtures keep the exact kernels. Full
    `scripts/ci.sh` green after this decode pass: **511 s: 2,807 default tests passed (194 skipped) + 1,051 device tests
    passed (8 skipped), 760/780 requirements**. Follow-up 2026-12-29 commits `37d9aa3b` (warp-shuffle fast Q8_K
    activation quantisation, bit-identical in `tests/q8k_rust.rs`), `ddd3b951` (barrier-reduced split-K Q8_0
    reduction: h=128/64/32 shared, h=16..1 warp-0 butterfly, bit-identical to the old tree) and `804ab092` (word-based
    Q6_K scale/offset loads) bring the same 300-token benchmark to **17.6 ms/token (56.7-57.0 tok/s) at 8,192 MiB** and
    **16.9-17.0 ms (58.8-59.0 tok/s) at 9,216 MiB**; 5-token parity values are unchanged. The fast Q8_K quantiser and
    split-K reduction keep their synthetic-exact gates (production only for the Q8_K shader). Full `scripts/ci.sh` green
    after these three commits: **512 s, 2,808 default + 1,051 device tests, 760/780 requirements** (the previous 511 s
    decode-pass run covered through `57a8866e`).
  - **Decode overlap pass, 2026-12-29 (`11319797`..`85639e66`):** overlap independent decode matvecs; overlap
    gates/conv and attention norms/rope; interleave shared and routed expert dispatches; fuse HC gate + Q8_0
    quantisation in rust-gpu (`hc::hc_gate_q8`, bit-identical to `hc_gate` + `quant_q8_0_fast` in
    `tests/qwen4_moe_rust.rs`), prequantise the FFN input beside `route_fast`, reuse pooled command buffers/fences;
    separate shared/routed expert scratch stages and single-submit mapped logits readback; overlap next-layer prefix
    recording with expert submissions through a binary semaphore; keep half the expert cache dynamic during decode
    (50% profile pin instead of 95%); fence-free chained expert submit and fused head gate Q8 quant. Steady
    300-token decode (tokens 10..309, ctx 512, f32 KV, `q5xl-profile.bin`, 3x) reads **14.7-14.8 ms/token
    (67.6-68.1 tok/s) at 8,192 MiB** (306.8 hits / 13.2 misses per token, 29.2 MiB staged) and **14.4-14.5 ms/token
    (69.0-69.4 tok/s) at 9,216 MiB** (308.6 hits / 11.4 misses, 25.2 MiB; device 13,105,579,840 bytes), from
    17.6 ms/56.7-57.0 and 16.9-17.0 ms/58.8-59.0 at the start of the pass. That is within ~1% of HIP's ~69.5 tok/s
    server figure (14.4 ms) but still behind the 81.9-86 tok/s parity harness (~11.6-12.2 ms); the remaining listed
    gaps are per-layer route readback, host staging bandwidth (~2.2 ms/token for 25 MiB into the BAR staging
    buffer), the asynchronous CPU pool and dispatch floors. Parity unchanged: 5 teacher-forced tokens top-1 5/5,
    rel 2.213e-2, 8.357e-2, 4.450e-2, 4.653e-2, 4.921e-2. 8,192-token prefill re-checked: 4.512-4.534 s =
    1,806-1,815 tok/s, device 13,327,209,280 bytes under cap. Tried and reverted: 32-thread/4-row warp-shuffle
    coalesced Q8_0 (17.6-17.9 ms vs 17.6), warp-shuffle K-quant/f32 reductions with a 16-lane slot kernel (17.8 ms),
    coalesced routing for small rows (18.3-18.5 ms, token sequence drift), coalesced split-K variants (21.7 and
    18.1 ms), serial top-k `route_fast` (29.4 ms; the single-barrier double-buffered variant was neutral), packed
    per-matrix expert slot offsets (no saving: layers 32-39 gate/up are Q6_K like down, so the 256-byte aligned max
    stride stays 860,416 bytes), 64 KiB chunked host staging copies (15.1 vs 14.6 ms; fewer larger copies are faster)
    and a rust-gpu `moe_combine_hc` fusion (1-ulp differences from the two kernels even with an explicit non-FMA
    multiply; not wired). Full `scripts/ci.sh` green after the pass: **568 s: 2,809 default tests passed (195 skipped
    in that run: 194 plus one temporary ignored probe removed afterwards), 1,051 device tests passed (8 skipped),
    760/780 requirements**.
  - **HC combine+norm fusion, 2026-12-29 (`00d8b053`):** `hc_gate_q8` now also turns the raw `inject` projections
    into the HC combine weights (`2 * sigmoid(inject * scale)`, same libm `exp` bits as `hc_combine`) when its `eps`
    push word is set; the FFN gate writes the shared expert's Q8_0 activation directly (removing that quantise
    dispatch); a GLSL `hc_combine_norm_q8.comp` fuses the residual combine update with `hc_norm_q8` using those
    weights (bit-identical to `hc_combine` + `hc_norm_q8` in
    `tests/qwen4_moe_rust.rs::hc_combine_norm_q8_glsl_matches_the_two_kernels_bit_for_bit`; PLE layers keep the
    standalone combine before PLE). 5-token parity values are bit-identical to before (top-1 5/5, rel 2.213e-2,
    8.357e-2, 4.450e-2, 4.653e-2, 4.921e-2). Steady 300-token decode: **14.4 ms/token (69.3-69.7 tok/s) at
    9,216 MiB** (from 14.4-14.5 / 69.0-69.4) and **14.5-14.6 ms (68.6-68.7 tok/s) at 8,192 MiB** (from 14.7-14.8 /
    67.6-68.1); hits/misses unchanged. Tried and reverted: 4-lane/row aligned `uvec2` coalesced Q8_0 (14.5-14.6 vs
    14.4 ms at 9,216), compute-only pipeline barriers (neutral), and a rust-gpu `hc_combine_norm_q8` (slower,
    14.8 ms, and ulp drift at production e=2048). Full `scripts/ci.sh` green after this fusion: **511 s:
    2,810 default tests passed (194 skipped), 1,051 device tests passed (8 skipped), 760/780 requirements**.
  - **Decode producer fusions and paired Q8_0 matvecs, 2026-12-29:** `delta_head_gate_q8` (gated head norm +
    Q8_0 quantisation) and `sigmoid_gate_q8` remove the separate `quant_q8_0_fast` stage before the delta/attention
    output projections (bit-exact against the two-kernel sequences in
    `tests/qwen4_decode_fusions.rs`); the shared-expert gate scalar matvec now rides with the router matvec
    (`mv_f32_nb`), removing a single-workgroup dispatch from the expert stage; `matvec_q8_0_splitk2` and
    `matvec_q8_0_pair` merge same-input Q8_0 decode pairs (HC down+inject, qkv+gate, beta+alpha, shared gate+up,
    attention k+v) by row range into one dispatch each with the original kernels' arithmetic (bit-exact in
    `tests/matvec_q8_pair.rs`); `hc_combine_norm_q8` and `hc_silu_q8` drop the shared `shx`/`qs` buffers and the
    shared quantisation barrier by quantising from registers / warp shuffles (still bit-exact; neutral on their own).
    5-token parity values are bit-identical (top-1 5/5, rel 2.213e-2, 8.357e-2, 4.450e-2, 4.653e-2, 4.921e-2);
    steady 300-token decode (ctx 512, f32 KV, `q5xl-profile.bin`, 3x): **14.1-14.2 ms/token (70.3-70.8 tok/s) at
    9,216 MiB** (from 14.4 / 69.3-69.7) and **14.4 ms (69.3-69.5 tok/s) at 8,192 MiB** (from 14.5-14.6 / 68.6-68.7),
    hits/misses unchanged (308.6/11.4 and 306.8/13.2). Tried and reverted: paired gate+up slot kernel
    `kquant_matvec_slots2` (slower 14.3 despite sharing activation loads/sums; bit-exact), fused
    SiLU+quantisation inside the up matvec (slower and 6-hit drift over 300 tokens), fused `moe_combine` into the
    next HC combine+norm (`hc_moe_combine_norm_q8` with the shared sigmoid precomputed in the swiglu rust kernel;
    bit-exact but neutral because four stream workgroups recompute the MoE sum), precomputed 16-value Q8_K
    activation sums in the slot kernel (slower in the slot microbenchmark), one-barrier lane-0 slot reduction and
    warp-shuffle reductions for the slot/f32 matvecs (slower/neutral on this GPU). Full `scripts/ci.sh` green after
    this pass: **514 s: 2,813 default tests passed (194 skipped), 1,051 device tests passed (8 skipped), 760/780
    requirements**.
  - **Decode pair submission and fused HC SiLU+up+gate, 2026-12-29:** `Vulkan::start_pair` submits two finished
    command buffers in order in one queue submission with one fence (tested by
    `tests/recorder.rs::a_pair_submission_orders_buffers_and_refuses_an_invalid_second`: the second recorder observes
    the first's output after its initial barrier, and a bad second recorder refuses the pair without running the
    first); Qwen4's partial-cache decode now submits `[experts, next prefix]` through `start_pair` instead of the
    `chain_sem` semaphore (removed), recording the following layer's prefix during the wait where QSA key tables do
    not conflict, with a drop guard freeing a pre-recorded prefix on error paths. New GLSL `matvec_q8_0_up_gate.comp`
    fuses the rank-256 HC bottleneck SiLU+Q8_0 quantisation (in shared memory per workgroup), the coalesced Q8_0 up
    matvec, the `hc_gate_q8` weighted sigmoid combination (plain GLSL `exp`, matching rust-gpu's
    `GLSL.std.450 Exp`), the gate Q8_0 quantisation and the inject projection transform; bit-exact against
    `hc_silu_q8` + `matvec_q8_0_coalesced` + `hc_gate_q8` across random, zero, negative and near-zero activation
    cases (`tests/qwen4_decode_fusions.rs::up_gate_matvec_matches_silu_up_then_hc_gate_q8`). 5-token parity values
    are bit-identical (top-1 5/5, rel 2.213e-2, 8.357e-2, 4.450e-2, 4.653e-2, 4.921e-2). Steady 300-token decode
    (ctx 512, f32 KV, `q5xl-profile.bin`, 3x): **13.6 ms/token (73.30-73.33 tok/s) at 9,216 MiB** (from 14.1-14.2 /
    70.3-70.8) and **13.8 ms/token (72.55-72.71 tok/s) at 8,192 MiB** (from 14.4 / 69.3-69.5); hits/misses unchanged
    (308.6/11.4 and 306.8/13.2). Pair submission alone measured 14.0 ms (71.4-71.7 tok/s) at 9,216 MiB before the
    fused kernel. Full `scripts/ci.sh` green after this change: **523 s: 2,815 default tests passed (194 skipped),
    1,051 device tests passed (8 skipped), 760/780 requirements**.
  - **Decode wait, Q6_K, expert-template and HC barrier pass, 2026-12-29:** `Vulkan::wait` now spins on the fence
    status for up to 2 ms before blocking on `wait_for_fences`, so the ~200 us per-layer decode waits return without the
    blocking-wait wake-up latency (prompt waits still sleep after 2 ms). `q6_k_item` in `kquant_items.glsl` branches
    once on the Q6_K block's 4-byte alignment (0 or 2 mod 4) instead of per load inside the four-word loop, and the
    no-miss indexed decode path reuses a per-layer recorded expert command buffer (`expert_templates`, freed on drop):
    only the host-written slot tables change between tokens. `matvec_q8_0_up_gate` reduces each row with 8-lane
    subgroup shuffles instead of shared `red`/barrier (bit-exact), and `hc_combine_norm_q8` has every warp repeat the
    32-value norm sum and broadcast lane 0's scale with a shuffle, removing the second workgroup barrier and shared
    scale (bit-exact tests `qwen4_decode_fusions.rs` and `qwen4_moe_rust.rs` pass). 5-token parity is bit-identical
    (top-1 5/5, rel 2.213e-2, 8.357e-2, 4.450e-2, 4.653e-2, 4.921e-2). Steady 300-token decode (ctx 512, f32 KV,
    `q5xl-profile.bin`, 3x): **12.85 ms/token (77.8 tok/s, runs 12.8-12.9 ms) at 9,216 MiB** (from 13.6 / 73.3) and
    **13.1 ms/token (76.1 tok/s) at 8,192 MiB** (from 13.8 / 72.6), hits/misses unchanged (308.6/11.4 and 306.8/13.2).
    Tried and reverted: 32-thread `moe_combine` grid (neutral), 8-way unrolled `moe_combine` (neutral/slower and 19
    changed hits from contraction), batch fence resets (neutral), warp-shuffle `matvec_q8_0_coalesced` reduction
    (neutral), rank-scan top-k in `route_fast` (much slower 13.5 ms), `delta_head_gate_q8` one-barrier shuffle
    reduction (neutral), and a 2048-column slot-kernel specialization (neutral). Full `scripts/ci.sh` green after this
    pass: **532 s: 2,815 default tests passed (194 skipped), 1,051 device tests passed (8 skipped), 760/780
    requirements**.
  - **Full 65,536-token real prefill after batched prompt attention and QSA rows** (same file, 6 GiB cache, f32 KV,
    context 65,536, cold, `STRATA_QWEN4_SPEED_ONLY=1`; includes chunk 512, chunk activation reuse, Q8_0 f32 GEMM,
    device routing/slot-indexed experts and the batched attention/QSA rows; split-KV decode attention does not run in
    prefill): **498.2 s = 131.5 tok/s** (from 902.5 s / 72.6 with chunk 512; 1,116.9 s / 58.7 before the speed
    passes), 705,860 expert misses (1.59 TB read), 634,850 QSA cell selections, KV 2,960 MiB, peak device bytes
    12,920,267,584 (12.92 GB, under the 13.5 GB cap), finite logits. With profile-pinned eviction (below) the same run
    is **472.6 s = 138.7 tok/s**, 215,528 hits / 490,432 misses (1.11 TB read), device 12,920,795,968 bytes.
  - Tried and not kept (same day): a 16-pair `kquant_matvec_slots16.comp` (exact bit-for-bit tests at 16/17/31/33
    pairs, padded tail non-write) measured **10.57 s** on the 2,060-token prefill against **10.14 s** for the four-pair
    kernel in the same session, and precomputed Q8_K 16-value activation sums (`q8k_sums.comp` plus `ds` in every
    k-quant slot kernel) changed neither time materially (10.14 s; 10 tokens decode 27.0 ms/token vs 26.6-27.5 ms
    noise), so both were reverted rather than kept for no gain.
  - Tried and removed: `VK_EXT_external_memory_host` for zero-copy reads of non-resident experts. RADV imports
    anonymous memory but refuses file-backed mmaps (`ERROR_INVALID_EXTERNAL_HANDLE`, both read-only and copy/shared
    maps). A host-RAM expert tier in 2 GiB of imported anonymous memory (CPU copies an expert once, decode reads it
    over the bus) was built and functional, but GPU access to imported host memory is far too slow on this driver:
    one 512x2048 Q5_K matrix takes 36-431 us (warm) depending on region size and 190 us to 14.6 ms first touch
    (64 MiB to 2 GiB region) against 5.7 us from VRAM; a real decode token through a 2 GiB host tier took 643 ms
    against 35 ms, so the whole path was removed. Not kept.
  - A 10-token decode run with the same code and profile: 31.8 ms/token (31.5 tok/s) at 6 GiB and 30.1 ms/token
    (33.2 tok/s) at 8 GiB (the longer run warms the per-layer routing; 5-token figures above stay the comparable
    ones).
- **KV cache:** all five formats (`--kv f32|f16|int8|q4_0|k8v4`): f16 uses `rope_neox_f16`/`copy_rows_f16` plus
  rust-gpu `attention_f16` kernels; int8/q4/k8v4 use the f32 rope into scratch then the generic `qwen4_kv_store_i8`/
  `qwen4_kv_store_q4` kernels with per-(cell, KV head) scales and rust-gpu `attention_quant` decode/cell kernels
  (u32-word cell reads); slots save/restore each `KvStore` and convert across formats. Tested on synthetic
  PLE/QSA/base/quant fixtures against CPU same-format states with exact chunk-vs-step parity.
- **Server:** `VulkanBackedEngine` runs `qwen4exp` (`VulkanModel::Qwen4`) with CPU-format slot save/restore/resave,
  prefix/session snapshots, deferred slot encoding and size estimate, device mark/rollback, verify windows, lookup
  drafts, MTP residual streams and CPU draft head, lazy open, `Probe::Absent`, context-full mapping, KV usage with
  indexer keys and accurate per-key option refusals (`tests/vulkan_qwen4.rs`, `tests/device_select.rs`).
- **Real UD-Q5_K_XL measurements (RX 9070 XT, 6 GiB profile placement, f32 KV, host cache):** 2-token decode top-1
  2/2, relative 4.8e-2 / 8.0e-2, 64-70 ms/token (~14-15 tok/s, profile `q5xl-profile.bin`; ~70-80 ms with 10 GiB
  and `q5xl-learned.bin` before the later upload changes); 8-token prefill cold 281 ms (782 misses, 1.7 GiB read)
  and warm 80 ms = 99.5 tok/s with 0 misses. The real-file gate still checks 2 teacher-forced tokens; longer
  teacher-forced runs drift to the noise floor (top-1 can flip at 5 tokens, as CPU vs llama.cpp does).
  Five teacher-forced tokens `[760, 6511, 314, 9338, 369]` (the HIP parity prompt): relative 2.3e-2, 5.0e-2, 3.4e-2,
  5.6e-2, 6.5e-2, top-1 4/5 (one near-tie) and all under the 1e-1 check. A 2,060-token prompt past the 2,051-cell
  dense width (`qwen4_real_long_prefill`, cold, 6 GiB profile): 27.9 s (73.8 tok/s), 33,322 misses / 74.8 GiB read,
  90 QSA selections (9 tokens x 10 sparse layers), final logits relative 7.5e-2 and top-1 equal to CPU (CPU batch
  145.7 s). Opening the same file with context 65,536 and a 6 GiB cache holds 12,637,865,792 device bytes
  (12.64 GB, under the 13.5 GB cap); a 2,060-token prompt at that context with q4 KV and an 8 GiB cache held
  12,447,139,648 device bytes and prefill 70.2 tok/s. **Full 65,536-token real prefill** (same file, 6 GiB cache,
  f32 KV, context 65,536, cold, `STRATA_QWEN4_SPEED_ONLY=1`): 1,116.9 s = 58.7 tok/s, 1,228,001 expert misses
  (2.77 TB read), 634,850 QSA cell selections (10 sparse layers x tokens past the 2,051-cell dense width), KV
  2,960 MiB, peak device bytes 12,637,865,792 (12.64 GB, under the 13.5 GB cap), finite logits.
- **Long-context decode and non-f32 KV pass (2026-12-30):** the 300-token short-context benchmark above hid the
  long-context decode path; at position 8,192 (ctx 16,384, cache 6,144 MiB, f32 KV, protocol `qwen4_real` style)
  decode was only **46.3 tok/s (21.6 ms)** with `attention_cells_part` (rust-gpu, scalar per-thread dot, 8x GQA KV
  re-reads) + `qsa_score` (one thread per block with strided loads) taking **2.73 + 1.05 ms/token** across the 10
  attention layers. New GLSL kernels:
  - `attention_cells_gqa_part.comp` (one workgroup per KV head and split, eight warps = eight query heads sharing
    K/V tiles in shared memory, online softmax, split count `n_sel.div_ceil(64).clamp(2, 32)`, reusing
    `attention_merge`; test `tests/attention_cells_gqa.rs` rel **1.36e-6** vs `attention_cells`): 46.3 -> **57.2
    tok/s (17.5 ms)** at pos 8,192.
  - `qsa_score_fast.comp` (8 lanes per block, coalesced pooled loads, exact same accumulator/reduction tree; test
    `tests/qsa_score_fast.rs` bit-identical to `qsa::qsa_score` for 7..2,051 blocks): qsa_score fell from 104.7 to
    under ~18 us per layer; decode **64.5 tok/s (15.5 ms)** at pos 8,192 (cyclic tokens, 20.8 misses/token).
  - `attention_quant_cells_gqa_rows.comp` (batched dense+sparse GQA rows over int8/q4/k8v4/f16 KV, K/V dequantised
    into shared tiles; test `tests/attention_quant_rows.rs` dense and sparse < 2e-4 vs the single-row kernels) and
    `attention_quant_cells_gqa_part.comp` (same split-KV online-softmax layout for non-f32 sparse decode; test
    < 2e-4 vs `attention_quant_cells`/`attention_cells_f16`). Non-f32 prompt chunks previously recomputed the QSA query
    (f32 `q_proj` per row, score and select) and ran single-row attention per token inside one chunk command buffer;
    on the real 8,377-token prompt at ctx 16,384 with int8 KV the 2,048-row sparse chunk exceeded the GPU ring timeout
    and lost the device. With the batched kernels the server harness (cache 6,144 MiB, int8 KV, ctx 16,384, three
    8,377-token prompts / 200 generated) completes: prefill **9.3-9.9 s (~850-900 tok/s)**, decode **54-55 tok/s**
    (42-48 before the non-f32 sparse decode kernel; 22-24 before the quant rows kernel and server CPU-pool default
    off). Direct real-text probe (8,200 tokens, learned profile, cache 6,144, int8): prefill 8.3 s, decode 52.5 tok/s,
    44.9 misses/token.
  - Decode expert pinning set to **none** (chunk prefill keeps 95% for >= 64-row chunks and 50% for short chunks):
    the static half pin hurt real routing; 8,200-token int8 real-text probe pin 50% -> 0: misses **44.9 -> 35.0/token**,
    decode **53.3 -> 57.4 tok/s**; 300-token synthetic benchmark at 9,216 MiB (3 alternating pairs): misses 11.38 ->
    10.37/token and **77.85/75.99/76.80 -> 78.53/77.73/77.68 tok/s**.
  - Server: the Vulkan server's automatic CPU expert pool default is now off (explicit `STRATA_CPU_EXPERTS` still
    applies; test updated), and `build_qwen4` blends saved `<expert_profile_save>.counts` over `device.expert_profile`
    with `Profile::blend(counts, 0.5)` (or ranks by counts when no profile is set), matching the HIP learned placement.
  - `slot_tabs` sizing margin fixed from `63 * n_expert` to `127 * n_expert` entries after a 4,096-row chunk table
    overflow (860,160 bytes into a 782,336-byte host buffer); `chunk_rows_for` keeps 2,048 rows at ctx 16,384 (a
    4,096-row chunk reached 13.25 GB device bytes near the 13.5 GB cap and only made 8,200-token prefill 8.27 -> 7.80 s).
  - Open after this pass: real-prompt harness decode is still below HIP (54 vs ~74-79 tok/s at cache 6,144) because real
    text misses 35 experts/token (~77 MiB/token, ~2.6 ms host staging at the ~29 GB/s PCIe write limit), only partly
    hidden behind the resident-expert submission; prefill at ctx 16,384 is ~880 vs ~1,700-2,000 tok/s (2,048-row chunks
    and expert staging; the 8k f32 parity number above was at ctx 8,192/4,096-row chunks). `qsa_select` remains ~48 us
    per attention layer.
- **Long-context prefill pass (2026-12-30):** at ctx 16,384, cache 6,144 MiB, int8 KV the 8,342-token real prompt
  probe was 9.0-9.9 s (~850-900 tok/s; f32 ~8.5 s) because 2,048-row chunks re-read each layer's ~236-expert set
  per chunk and staged it serially, and the server's chunked prefill split at `chunk_rows()` = 2,048 and never
  reached the layer-major path. New work:
  - **Layer-major macro-chunk prefill** (`Qwen4Vk::prefill`, production width, chunk <= 2,048, context <= 16,384,
    cache <= 7 GiB): macro chunks up to 12,288 rows (bounded by a 384 MiB temporary residual buffer in `res_all`)
    run all subchunks of a layer before the next; the residual copies between `res_all` and `csc.res` per subchunk.
    Deterministic repeats are bit-identical; the cooperative f16 kernel mix differs from the integer-dot slots mix
    by the same production-approximation margin as before (top-1 unchanged).
  - **Next-layer expert prefetch:** when every routed expert is a k-quant, the host expert cache is off and the slot
    store holds a whole layer, all `n_expert` experts of layer `il+1` are staged from the GGUF into the shared upload
    staging buffer in pieces during the prefix and MoE GPU windows of layer `il`'s substantial subchunks after
    subchunk 0; subchunk 0 then loads all 256 into slots from the staged layout (`ensure_experts_prestaged_into`, copy
    commands only) so later subchunks are all-hit. `Vulkan::upload_many_separate` uses a second staging buffer so the
    per-chunk QSA/PLE uploads cannot overwrite the prefetched layer; `stage_upload_parts`/`record_staged_copies` split
    the host write from the copy commands (unit test in `src/lib.rs`). `ensure_experts_inner` uses a bool protection
    mask (the linear `Vec::contains` scan over up to 256 slots cost ~1 s of CPU per prompt), and `moe_chunk` returns
    through the indexed path before building the unused host group/index buffers. The prefetch path stages all
    `n_expert` experts of each layer per macro chunk (~23 GB for 40 layers of an 8k prompt; stats report 10,150 slot
    misses / 22,826 MiB for the real 8,342-token prompt, with 90 profile-preloaded experts already resident), so
    "misses" is no longer a selected-only count in this mode.
  - **Sparse cooperative attention for production-width non-f32 KV:** `qsa_attn_cells_coop_qk.comp` (128 threads, four
    32-lane subgroups each one 16-cell tile, K dequantised in four 64-dim chunks into f16 shared memory, f16
    cooperative matrix with f32 accumulation against `q_pack`'s f16 rows), `qsa_attn_softmax_f16.comp` (f32 max/sum,
    unnormalised f16 exponentials and inverse row sums) and `qsa_attn_cells_coop_pv.comp` (three subgroups per
    64-dim output slice, V staged per 16-cell tile, P from f16 scratch, inverse-sum scaling on store) support
    int8/q4/k8v4/f16 KV and batch 127 rows at the 2,051-cell width (stride 2,064). `tests/qsa_attn_cells_coop.rs`
    matches `attention_quant_cells_gqa_rows` at rel 4.2e-5 (int8), 2.4e-5 (q4), 3.9e-5 (k8v4), 2.3e-4 (f16).
    `ChunkScratch` adds `cells_probs` (+8.4 MiB) and `qsa_sums`, and pads `qg` by 16 rows (device bytes 11,619,763,008
    int8 / 12,120,458,048 f32 at ctx 16,384). Isolated 16 x 127-row sparse batches took 32.8 ms with the scalar rows
    kernel against QK 8.4 + softmax 0.6 + PV 7.3 = 15.2-16.3 ms; the int8 attention-layer prefix fell 1.67 -> 1.14 s
    (f32 path unchanged at ~1.4 s, KV-bandwidth bound).
  - **Server piece:** `Qwen4Vk::prefill_piece()` returns the macro-chunk height (12,288 when layer-major is on) and
    `VulkanModel::prefill_piece` uses it, so the server's chunked prefill passes pieces large enough for layer-major
    and prefetch instead of 2,048 (cancellation is checked between pieces).
  - **Measurements:** direct real-prompt probe (`realprompt.txt`, 8,342 tokens, ctx 16,384, cache 6,144 MiB, int8 KV,
    learned profile + counts blend) **4.08/4.11/4.12 s = 2,025-2,047 tok/s** (three runs; f32 4.20 s = 1,988 tok/s).
    Server real-prompt harness (same context/cache/KV, learned profile, `/tmp/opencode/harn.bin.counts`, 3 x 8,377
    tokens / 200 generated): ttft **4.15/4.30/4.37 s (prefill ~1,915-2,020 tok/s)**, decode 47.8-47.9 tok/s (same
    reply hash 94219ba94c87 all three reps; the earlier 54-55 tok/s figure was another profile/run), from 9.3-9.9 s
    (~850-900 tok/s) before this pass. 13,000 tokens speed-only at ctx 16,384 int8 (two macro chunks 12,288 + 712):
    6.52 s = 1,995 tok/s, 15,155 misses / 34,081 MiB, peak device 12,022,416,192 bytes, finite logits, 109,490 QSA
    selections. 2,060-token `qwen4_real_long_prefill` at ctx 16,384 int8: 2.41 s (854 tok/s; the second subchunk has
    12 rows so the prefetch windows are mostly serial), final logits rel 9.101e-2 top-1 equal CPU (231; CPU 139.8 s,
    limit 7.24e-1), 90 QSA selections. Reference: recorded HIP harness figure ~4.7 s (~1,700-2,000 tok/s at 8,377
    tokens), so prefill is at or above it at ctx 16,384.
  - Open after this pass: the 2-subchunk prompt (2,060 tokens at ctx 16,384) has almost no prefetch overlap window
    (854 tok/s vs 1,347 at the shorter-context 4,096-row chunk); int8 sparse attention is still ~2x above the
    bandwidth floor (QK 254 GB/s); decode remains the item-1 gap (real-prompt harness 47.8-55 tok/s against HIP
    ~74-79). Full `scripts/ci.sh` has not yet run for this pass (scoped tests/clippy/fmt green); item 1 stays open.
- **Decode placement and CPU-miss pass (2026-12-30):**
  - `adapt_from_counts` now follows the HIP swap-pass semantics: `plan_swaps` over every layer with `max_swaps` **per
    layer** (strictly hotter nonresident replaces colder resident; ties stay), empty slots filled first up to
    `max_swaps`, swaps applied per layer in one staged batch, and `pin_rank` refreshed resident-first (by counts, then
    old profile rank) so the layer-major prefetch preserves the adapted placement. Test
    `adaptive_pass_swaps_up_to_max_per_layer` (`qwen4_adapt`); the server now reports 370-420 swaps per pass instead of
    32.
  - Layer-major prefetch sets the pin limit to `capacity - n_expert` (256 slots for Qwen4) so each scanned layer's
    all-`n_expert` prefetch fits in the unpinned slots and the hottest `capacity - n_expert` profile/adapted experts
    survive into decode: the 8,342-token int8 prefill now reports 7,989 misses / 17,968 MiB (was 10,150 / 22,826) and
    token 0 decode hits ~213 / 320 (was 72).
  - Production-width decode missing experts are computed on the **CPU** instead of staged over PCIe (`n_embd >= 1024`,
    explicit CPU expert pool off, indexed k-quant experts, cache full): `layer_prefix` copies `cur` to a host buffer,
    the GPU submission computes the shared and resident experts while the main thread computes the missing experts from
    lazy GGUF `CpuLayer` views, combines their weighted output into one slot via the upload staging buffer (8 KiB),
    rewrites the layer weights host buffer and combines on the GPU. Synthetic fixtures (`e < 1024`), explicit
    `STRATA_CPU_EXPERTS` and non-indexed shapes keep the old paths. Real 5-token CPU parity after the pass: top-1 5/5,
    rel 2.213e-2, 8.357e-2, 4.450e-2, 4.653e-2, 4.921e-2 (`qwen4_real_matches_cpu`, ctx 64, no profile).
  - Server real-prompt harness (8,377 tokens, 200 generated, ctx 16,384, cache 6,144 MiB, int8, learned profile +
    `harn.bin.counts`): prefill ttft **4.05-4.32 s (~1,940-2,070 tok/s)**, decode **54.8 / 46.0 / 49.2 tok/s** (mean
    ~50; the same-session staging path 46.9-47.2 tok/s; the committed baseline 47.8-47.9). Reply hashes depend on
    placement and which experts ran on the CPU (`30383cf6228e`, `d8e23a7a7c70`, `94219ba94c87`).
  - Decode profile after this pass: per token CPU miss compute ~6.0 ms for ~60 misses (~100 us/expert at the host's
    ~23 GB/s page-cache/DRAM read rate), GPU resident-experts phase ~2.1 ms (hidden under the CPU work), GPU pair wait
    (combine + next prefix) ~8.8 ms, head ~1.1 ms, submission/recording/route ~1.4 ms; total ~18.2 ms =54.8 tok/s.
    With the CPU miss compute skipped the same path measures ~13.3-14.2 ms (~70-75 tok/s). Open decode gap against
    HIP/reference (~74-79 tok/s): the CPU path needs the ~6 ms miss work hidden under the ~2 ms resident phase (i.e.
    <=20-30 misses/token or a faster miss path); slot layout still wastes 12% on layers 0-31 (their Q5_K gate/up
    matrices are 720,896 B padded to the 860,160 B Q6_K stride, so two size classes would fit ~2,730 experts in the
    same 6,144 MiB instead of 2,496), and the ~11.3 ms GPU base (prefix/head/launch overhead) is ~1 ms above the
    reference's busy time. Full `scripts/ci.sh` has not run since the prefill pass; scoped tests/fmt/clippy are green.
- **Decode placement, slot packing and post-prefill restore pass (2026-12-30):**
  - **Per-class slot packing.** The expert pool now keeps one `SlotLayout` per distinct per-layer matrix layout (Q4_K_M and
    Q5_K_XL have two: layers 0-31 with Q5_K gate/up plus Q6_K down, and layers 32-39 all Q6_K) instead of padding every
    layer's slot to the largest matrix stride. `plan_class_slots` gives each class a floor of `min_slots` experts, shares
    the rest in proportion to layer demand, and fills leftover bytes with the smallest slot class: at the 6,144 MiB
    budget the server reports **2,731 slots** instead of 2,496 (+9.4%). `ExpertCache` resolves every slot's segment and
    per-matrix offset, and eviction/free-slot search only considers the layer's class (`slot_fits`). A multi-class
    `resize_expert_cache_bytes` rebuilds the segments and starts empty (the server's `preload_new_slots` then refills from
    the ranking; the resize server test still passes); the single-class resize path is unchanged. Test:
    `mixed_layer_layouts_pack_per_class_and_preload_all_slots` (`qwen4_adapt`, using new `Cfg4::layer_kinds` in
    `strata-testkit`): mixed Q5_K/Q6_K layers pack more slots than a uniform max-stride pool, preload fills every slot,
    and decode/prefill match the full-cache engine.
  - **Class-aware placement and pinning.** Profile preload, `preload_hottest` and `adapt_from_counts`' empty-slot fill
    now respect each class's free slots, so the profile ranking no longer overfills class A and leaves class B slots
    empty (before the fix the server logged 43 slots loaded after open, churning class A while class B had free slots).
    `pin_rank` is now a per-class rank and `pin_limit` a per-class vector: profile preload fills each class's slots with
    its own top ranked experts, the layer-major prefill pins `class_slots - n_expert` experts in **each** class (leaving
    one whole layer of evictable slots per class for the prefetch scan), and `adapt_from_counts` re-ranks within each
    class resident-first by counts.
  - **Post-prefill restore.** The layer-major prefill scan necessarily leaves the last scanned layer's experts in the
    unpinned slots. New `Qwen4Vk::restore_profile_placement()` reloads the missing top `class_slots` experts of each
    class (protected with `pin_limit = class_slots`, evicting only unranked slots), and the server calls it once from a
    new default-no-op `DeviceSeq::finish_prefill()` hook after prompt prefill and before decode (Vulkan `Q4` only; debug
    log reports the expert count and milliseconds). It adds ~0.1-0.2 s to ttft; prefill stays at ~1,900-2,000 tok/s,
    still above the recorded HIP harness figure (~1,700-2,000 tok/s).
  - **Measurements.** Clean server real-prompt harness (8,377 tokens, 200 generated, ctx 16,384, cache 6,144 MiB, int8
    KV, learned profile blended with a reset copy of `q5xl-learned.bin.counts`, 1,157,760 routed): ttft
    **4.25 / 4.26 / 4.50 s (~1,861-1,972 tok/s)**, decode **57.1 / 58.1 / 54.8 tok/s** (mean 56.7; reply hashes
    `5493d633b129`, `5493d633b129`, `c7739522e05c`). With the same reset counts the pre-fix class-pack run measured
    53.6 / 56.1 / 46.2 tok/s (mean 52.0). Temporary per-token instrumentation (removed) measured **45.7 misses/token**
    and **4.86 ms/token CPU-miss time at 106.5 us/miss**; the GPU resident-expert phase (~2.1 ms) is hidden under it.
  - **Tried and reverted:** online expert promotion during decode (promoting experts missed on 2 consecutive tokens into
    LRU slots, batched into one submission) cut misses only to ~49.8/token while promoting ~20 experts/token at
    ~157 us/expert (12,170 experts over the 3-rep run, 1.9 s for 600 tokens), giving 47.0 / 46.6 / 51.5 tok/s; server
    `threads = 32` gave ~48 tok/s and `threads = 8` ~55 tok/s against `threads = 16` ~57 tok/s.
  - **Open after this pass:** decode remains below HIP (~74-79 tok/s): ~4.9 ms exposed CPU-miss time over the ~2.1 ms
    GPU resident phase and the ~13 ms GPU base (prefix/combine ~8.8 ms, head ~1.1 ms, submission/recording ~1.5 ms,
    route/init ~0.3 ms). Next levers are cheaper/batched host miss math and a closer look at the pair-wait/dispatch
    base. Scoped tests/clippy/fmt green (`qwen4_adapt` 4, `qwen4_prefill` 2, `qwen4_slot` 2, `qwen4_kv` 5,
    `qwen4_overlap` 2, `qwen4_cpu_pool` 2, server `device_seq` lib 33); full `scripts/ci.sh` not run while item 1 stays
    open.
- **Pipelined decode, host RAM cache policy and adaptive cold-start pass (2026-12-30):**
  - **Pipelined decode (`run_token_pipelined`):** each layer is one submission (prefix + host-visible route flag
    (`route_flag.comp`) + device-id routed experts + interleaved shared expert); the host polls the flag while the
    GPU continues, queues the next layer before the GPU drains, and handles CPU misses through the layer event and the
    spin-pool `run_many` job. `run_token` stays as the fallback. `kquant_matvec_ids_fast.comp` (paired Q5_K hi nibbles,
    16-byte loads) is bit-identical to `kquant_matvec_ids` (`tests/kquant_ids_fast`); the split-K Q8 kernels keep the
    exact warp-tree arithmetic order; `hc_combine_moe_norm_q8.comp` fuses combine + HC norm + Q8_0 (bit-identical,
    `qwen4_moe_rust`), as do `route_quant`/`matvec_f32_router` and the `qsa_select`/`attention_merge_part` layout
    changes. Real 5-token CPU parity unchanged: top-1 5/5, rel 2.213e-2, 8.357e-2, 4.450e-2, 4.653e-2, 4.921e-2;
    the pipelined path with a 4 GiB cache + profile: top-1 5/5, rel 2.027e-2, 6.737e-2, 6.455e-2, 5.258e-2,
    7.048e-2.
  - **Prefill fixes:** gapped staging (`Vulkan::stage_upload_parts_at`) skips resident experts, the prefetch path
    calls `moe_chunk` directly instead of scanning slots, `moe_chunk_routed_indexed` precomputes per-expert addresses
    and sorts by `gslot`, `write_slot_table` writes through `HostBuffer::part_mut`, and `chunk_rows_for` keeps the
    2,048-row chunk above an 8 GiB governor budget when free memory leaves room (the old 8,192 MiB cliff fell to 512
    rows and slowed prefill to ~6 s). The governed load also reserves `QWEN4_PREFILL_RESERVE = 768 MiB` of extra
    prefill headroom (`effective_reserve`, logged as `prefill_reserve_mib`). Prefill is now 3.5-3.9 s (~2,150-2,365
    tok/s) on the 8,377-token real prompt.
  - **Host RAM cache policy (`crates/strata-vulkan/src/qwen4_host_cache.rs`):** the HIP `HostExpertPolicy` ported with
    the same env switches and defaults: `STRATA_HOST_EXPERT_CACHE` default-on, soft 65% of `MemTotal` (41,728 MiB on
    this 62 GiB host), hard 85% only under the 80% hit-rate threshold after the warm-up lookups, 2,048 MiB
    `MemAvailable` reserve, force/release/grant with the `MemAvailable - reserve` headroom, LRU replacement and
    pressure shrink with a floor of 8 live experts. Storage is owned raw GGUF bytes per expert for k-quant layers
    (prepared device bytes for other kinds), not HIP's pinned per-matrix chunks: the CPU-miss `HostCpuJob` holds an
    `Arc` across the spin-pool threads and device staging copies from the same bytes; there are no chunk slots or
    `SPARE_SLOTS` reservation. The server preloads non-resident experts in profile order at load
    (`STRATA_HOST_EXPERT_PRELOAD_MIB`, default 16384; the paired runs logged 6,794 experts / 15,274 MiB in 5.6-5.7 s)
    and logs the policy at load and hits/misses/resident/staged bytes at request end. Unit tests: 9 policy/LRU/shrink
    tests in the module, `qwen4_adapt::host_cache_preloads_nonresident_experts_once_and_keeps_decode_working`.
    Device staging checks cached entries only (so the device profile preload and prefill never fill host RAM with
    resident duplicates and layer-major prefetch stays enabled); CPU-miss decode uses host-cache entries when present
    and otherwise falls back to the mapped GGUF without blocking. On-demand admission in the miss path was tried and
    removed: synchronous file copies on the main thread slowed steady decode from 94 to 65-75 tok/s (and duplicate
    caching of device-resident experts filled host RAM to 23 GB), while a miss fallback leaves decode at 94-99 tok/s.
    On the warm-page-cache desktop, paired `STRATA_HOST_EXPERT_CACHE=0` vs default measured 68.6/99.4/99.1 against
    67.9/99.5/101.0 tok/s (within noise; the RAM tier's cold/loaded-memory benefit is not separately measured).
  - **One-shot cold-start adaptation:** a request that was not adapted at its start (the first request after load,
    where `adapt_tokens < expert_adapt_every`) runs one adaptive pass after `expert_adapt_every` decoded tokens (32)
    using the route counts accumulated so far; later requests keep the request-start pass and skip the mid-request
    one. It raises cold rep0 decode from ~63 to ~68 tok/s; swap count logged (`expert tier adapted during decode`,
    1,230 swaps on the first pass), test `adapt_tests::the_one_shot_adapt_runs_once_at_its_scheduled_token`. Placement
    (and which experts run on CPU vs device) moves the reply hash; finite/logit parity is unchanged.
  - **Paired real-prompt benchmark** (`/tmp/opencode/q4/run.sh`, 8,377 prompt tokens, 200 generated, ctx 16,384,
    int8 KV, same session 2026-12-30 20:13, both arms' governors + host caches on; Vulkan `cfgVgov2.toml` reserve
    500 MiB + 768 MiB prefill headroom, HIP `cfgHip.toml` reserve 500 MiB): Vulkan ttft **3.84 / 3.89 / 3.54 s**
    (prefill ~2,153-2,365 tok/s), decode **68.5 / 99.5 / 100.3 tok/s**; HIP ttft **4.13 / 4.25 / 4.04 s**
    (~1,971-2,073 tok/s), decode **68.5 / 89.6 / 90.2 tok/s**. Vulkan is level on cold rep0 and ahead on steady
    decode and prefill.
  - **CI:** full `scripts/ci.sh` exit 0 (526 s): 2,940 default tests passed (2 slow, 207 skipped), 1,123 device
    tests passed (8 skipped), spec coverage 760/780 requirements. New/changed tests include the 9 `qwen4_host_cache`
    unit tests, `qwen4_adapt::host_cache_preloads_nonresident_experts_once_and_keeps_decode_working`,
    `adapt_tests::the_one_shot_adapt_runs_once_at_its_scheduled_token`, `kquant_ids_fast`, and the corrected
    staged-parts and fused hc-gate tests.
- **Bit-exact CPU-offload placement pass (2026-12-30):** production CPU misses now give placement-invariant replies.
  - **Exact expert kernels:** `kquant_matvec_ids_cpu.comp` (Qwen4 production `Pipes.kquant_ids`) has one 8-lane group per
    row and reproduces the CPU `vecdot` float accumulation order: Q5_K uses the same 16-byte `W4` loads as
    `kquant_matvec_ids_fast`, Q6_K preloads each block byte once per lane and uses signed byte-pair
    `dotPacked4x8`; bit-identical to `strata_gguf::vecdot::vec_dot` for Q4_K/Q5_K/Q6_K at 512/2048 columns, two
    expert slots and per-slot activations (`tests/qwen4_bit_exact.rs`). Temporary kernel timing showed about
    1.1-1.7x the old `kquant_matvec_ids_fast` per launch (Q5_K ~0.010 vs ~0.008-0.009 ms; Q6_K gate/up ~0.027 vs
    ~0.016-0.017 ms; Q6_K down ~0.025 vs ~0.017-0.019 ms at 8 slots), adding roughly 0.6 ms/token. The new
    `q8k::swiglu_quant_k_cpu` matches CPU `silu_mul` + `quantize_q8_k` act/qa/da bit for bit (including the `expf_ggml`
    special branches and signed-zero/extreme inputs). RADV did not fuse f32 `Fma` and folded back-to-back
    double->float->double conversions used as f32 rounding points, so the CPU fused multiply-add is evaluated in
    f64 and the f32 cast passes through a bitcast that keeps a NaN-payload select opaque; exact f32 division takes
    the neighbour with the smallest double remainder, ties to even (the `expert_act_q8` approach). `route_quant.comp`
    uses that exact division for the Q8_K block scale; its test now checks qa/da against CPU `quantize_q8_k`.
    `q8k::quant_q8_k`, `quant_q8_k_fast`, `q8k::swiglu_quant_k_exp` and `kquant_matvec_ids_fast` keep their older
    fast bits for chunk prefill, narrow synthetic shapes and non-pipeline fallbacks.
  - **Unweighted per-slot misses:** the CPU-miss job now returns unweighted outputs per missing slot; the decode
    `miss_stage` buffer holds `n_expert_used * e * 4` bytes, each slot is written at its own `slot * e * 4` offset and
    copied to the matching `down_out` slot after the host event; router weights stay untouched and the device combine
    applies them in slot order. The pipeline path, `run_token` cache-miss path and explicit CPU pool uploads use this
    layout. `tests/qwen4_bit_exact.rs::full_cache_and_cpu_miss_replies_are_bit_identical` runs a production-shape mixed
    Q5_K/Q6_K fixture with a full cache against a 2-slot cache that misses (6 tokens
    `3,17,41,8,55,9`): logits and residuals are bit-identical on every token, full cache has 0 misses and the small
    cache has misses >0.
  - **Scope:** the exact path covers production-shape pipelined decode and the production full-cache device-id
    fallback. Prompt chunks keep their existing approximate but faster kernels (the direct 2,060-token real prefill
    re-check is unchanged at 2.41 s = 854 tok/s, ctx 16,384 / int8 / 6 GiB cache); narrow/non-indexed shapes and the
    explicit `STRATA_CPU_EXPERTS` pool still use the older `run_token`/slot kernels, so full Vulkan-vs-CPU-engine
    logits remain approximate from dense/prompt kernels (the placement invariance is exact, CPU order vs the CPU
    engine's other kernels is not).
  - **Real parity and paired benchmark:** real 5-token CPU parity after the exact kernels: top-1 5/5, rel 2.317e-2,
    4.785e-2, 5.510e-2, 5.322e-2, 6.788e-2 (tokens 760,6511,314,9338,369; 4 GiB cache + frozen profile; 26.5-30.4 ms
    per decode step). Same-session paired real-prompt harness (ctx 16,384, int8 KV, governors + host caches on):
    Vulkan ttft **4.92 / 4.85 / 4.74 s** (~1,704-1,766 tok/s), decode **63.2 / 78.2 / 90.4 tok/s**; HIP ttft
    **4.54 / 4.39 / 4.68 s** (~1,789-1,910 tok/s), decode **64.7 / 86.4 / 83.9 tok/s**: decode is at parity in the
    steady reps (mean 84.3 vs 85.2 tok/s; cold rep0 63.2 vs 64.7) and prefill is noisy/behind in this pair (the
    direct engine 2,060-token prefill check is unchanged at 2.41 s; the governed server budget moved with free memory,
    3,454 slots here against 3,446 in the earlier `V16` run whose prefill was 3.84 vs HIP 4.13 s). Reply hashes under
    Vulkan are stable per placement (`ce713d6ec531`, `d8e23a7a7c70`, `f035a9f16aed` here).
  - **64k direct prefill result (run before this pass, prefill kernels unchanged):** `STRATA_QWEN4_LONG=65536
    STRATA_QWEN4_CTX=65536 STRATA_QWEN4_CACHE_MIB=6144 STRATA_QWEN4_KV=f32 STRATA_QWEN4_SPEED_ONLY=1` on
    `qwen4_real_long_prefill`: **159.175 s = 411.7 tok/s**, hits 0 / misses 697,324 / 1,573,169 MiB read, KV 2,960 MiB,
    device 13,013,677,392 bytes, QSA selections 634,850, finite logits. Fixed 6,144 MiB cache/f32 KV/no profile and no
    decode step (`long == ctx`); the governed 64k run with decode at the end is still unmeasured.
  - **One-shot adaptation accepted:** the user accepted the one-shot first-request adaptive pass after 32 decoded
    tokens (no mid-request pass when the request started adapted); it stays as built in the previous pass.
  - **CI:** full `scripts/ci.sh` exit 0 (591 s): 2,943 default tests passed (1 slow, 207 skipped), 1,123 device
    tests passed (8 skipped), spec coverage 760/780 requirements; fmt, both clippy policies, doc tests, device
    clippy/tests and HIP layout check green.
- **What is left for item 1 (2026-12-30, after `fa0ebbf9`):**
  - **The cost and CI gates are met in the paired real-prompt run** (Vulkan prefill 3.54-3.89 s vs HIP 4.04-4.25 s;
    decode 68.5/99.5/100.3 vs 68.5/89.6/90.2 tok/s) and full `scripts/ci.sh` is green. The remaining items are closure
    checks and residual caveats, not a known speed gap on the tested production shape:
    1. **Long context (>16,384) not re-measured after the later passes.** Layer-major macro-chunk prefill and the
       768 MiB prefill headroom apply only `8k < ctx <= 16k` (and the cache/free-memory condition). The earlier
       65,536-token run (65.3 tok/s, 12.64 GB under the 13.5 GB cap) predates layer-major prefill, pipelining and
       the host cache. A direct 65,536-token f32 prefill was re-run before this pass on the current prefill path:
       **159.175 s = 411.7 tok/s**, 0 hits / 697,324 misses / 1,573,169 MiB read, KV 2,960 MiB, 13,013,677,392 device
       bytes, 634,850 QSA selections, finite logits (`long == ctx`, so no decode step; fixed 6,144 MiB cache, f32
       KV, no profile, not the server governor). A governed 64k server prefill+decode run is still needed before
       claiming long-context parity.
    2. **Other `qwen4exp` variants have no real-file evidence here.** The real gates use only UD-Q5_K_XL (40 layers,
       256 experts, top-8); the Swift/Qwen3.8 files are no longer on the machine. Synthetic fixtures cover their
       shapes, and pipelining is restricted to production shapes (`n_embd >= 1024`, `n_embd % 256 == 0`,
       `n_expert <= 256`, `n_expert_used <= 8`, all indexed k-quant layers, full cache), so other variants fall back
       to the older paths until measured.
    3. **Host RAM cache differences from HIP are documented, not identical.** Entries are owned raw/prepared byte
       vectors rather than pinned per-matrix chunks, there are no chunk slots or `STRATA_HOST_EXPERT_SPARE_SLOTS`,
       admission happens only during the load preload (on-demand admission was removed: it blocked decode on file
       copies), the preload is serial (~5.6 s for 15.3 GiB), and the cold/loaded-memory benefit is unmeasured (warm
       page cache showed no decode difference vs `STRATA_HOST_EXPERT_CACHE=0`).
    4. **One-shot cold-start adaptation accepted (2026-12-30):** the user accepted the one-shot first-request
       adaptive pass after 32 decoded tokens even though it changes placement and reply bits inside the first
       request; later requests adapt at request start (the server tests cover the schedule and numeric parity).
    5. **CPU pool path:** the explicit `STRATA_CPU_EXPERTS` pool remains synchronous and slower than off (server
       default 0 on Vulkan), with no HIP-style async/overlapped pool; the pipelined decode path requires the pool
       off. Its per-slot outputs and combine now match the placement rule, but the GPU experts it leaves on device
       use the older `moe_routed` kernels, so the pool remains approximate against the exact pipelined decode path.
    6. **Bit-exactness scope:** production pipelined decode now reproduces CPU `vecdot`/`silu_mul`/`quantize_q8_k`
       order and placement (full cache vs CPU-miss replies are bit-identical in `tests/qwen4_bit_exact.rs`); chunk
       prefill, narrow/non-indexed shapes and non-pipeline fallback paths keep the older fast kernels, and production
       dense/prompt kernels remain f16-approximate (chunk-vs-step exact only on synthetic fixtures; real CPU parity
       is top-1/drift floor, not full-engine bit-for-bit). Non-production/narrow shapes, non-full caches and
       non-indexed kinds keep the older `run_token`/`moe_chunk` paths (including single-row non-f32 dense decode
       attention).
    7. **Optional kernel-diff leftovers** from the HIP list are still unported: Q8_1 mmvq, Q6_K wave/row16, fused
       HC/shared epilogues and pair/triple launches, and a side-stream next-layer staging prefetch for partial-cache
       paths. Current paired numbers are ahead without them; they are not needed for the tested gate.
    8. **Real-file tests remain ignored/manual** (`qwen4_real` takes `STRATA_REAL_QWEN4` and is not in CI), matching
       the repository's real-file convention.

## HIP vs Vulkan kernel diff (2026-12-28)

A code-level diff of the Qwen4 paths (Vulkan `qwen4.rs` and shaders against HIP `model4.rs`, `mat.rs`, `gemm.rs`,
`chunk.rs`, `batch.rs`, `expert_path.rs`, `expert_stage.rs`, `hip/kernels.hip`) found these mechanisms still absent or
different on Vulkan, highest priority first:

1. **Device routing and expert ids/tables.** HIP keeps router ids, weights and route counts on the device (`k_router_fast`,
   fused `k_route_pub`/`k_pub_words3`, `k_count_routes`) and feeds them to indexed expert kernels (`native_mmvq_ids_kernel`,
   `Mat::matvec_slots`). Vulkan submits and reads router logits to the host every layer, routes on the CPU, writes `wts`
   back, stages experts, then launches one slot-bound matvec per expert. The rust-gpu `route.rs` kernel exists but is not
   wired into `Pipes`; no matvec takes a slot-id table. Highest decode cost per layer (sync + ~24 expert launches).
   **Update 2026-12-28:** the route kernels are wired, the chunk path is slot-indexed, and a fully-resident decode
   path reads ids from the device; partial caches still read the 8 ids per layer to stage misses (as HIP's host cache),
   and the per-layer shared/staging overlap remains.
2. **Dense prompt GEMM.** HIP uses `Hip::gemm_f16` (dequant to fp16 + `rocBLAS`, `MIN_ROWS = 32`, shared input fp16
   scratch, int8 matrix cores for ternary Q2_0/PQ2_0). Vulkan had no prompt GEMM; a tiled f32 Q8_0 GEMM was added on
   2026-12-28 (below); K-quants, cooperative-matrix f16 tiles and fp16 activation scratch are still open.
3. **Grouped/bucketed expert chunk kernels.** HIP groups pairs on the device (`iq_group_build`/`k_bucket_build`) and runs
   grouped tile kernels (`mmvq_grouped`, `k_bucket_q8k_tiled4`, `k_bucket_q6k_lanes4`, up to 4 token rows per weight
   decode) with shared Q8_1/Q8_K activation rows. Vulkan groups on the host, gathers rows with `rows::gather_scatter`,
   and calls three `mv_chunk`s per expert group; gate/up now share activation quantisation and routed Q6_K down is fused
   with SwiGLU+Q8_K (below), but the grouped tile kernels are not ported.
4. **Batched prompt attention and QSA rows.** HIP runs batched/tiled/WMMA attention (`k_attn_split_part`,
   `k_attn_tile_part`, `k_attn_wmma_part`, `k_attn_wmma2_part`, `k_attn_dec_part`, merge) and batched indexer rows
   (`indexer_scores_rows`, `qsa_select_rows`, `indexer_pool_chunk`). Vulkan's chunk path loops tokens: per token a
   `copy_range` + barrier, per-token `qsa_step_with` kernels, then a per-token decode attention dispatch (`grid [nh,1,1]`)
   and gate. Highest long-context prefill and QSA-layer cost after expert staging.
5. **Expert staging overlap (prompt).** HIP stages the next layer's host-cached experts into double-buffered device
   scratch on a side stream (`ExpertStager`: events/pointer tables/`STRATA_PREFILL_STAGE_MIB`). Vulkan decode has one
   resident/shared-vs-missing overlap, but chunk `ensure_experts_into` uploads all misses inline in the layer recorder with
   no next-layer prefetch; the 64k run is storage-read bound (~1.6-2.8 TB read).
6. **Q8_1 native mmvq and Q6_K specialisations.** HIP quantises to Q8_1 (fp16 scale + fp16 sum) and runs per-kind native
   kernels, plus `k_matvec_q6k_wave<2>/<0>`, `k_matvec_q6k_row16`, `k_matvec_q6k_wave_pair`, `k_matvec_q8k_kfast_pair`,
   `k_matvec_q8_0_exact8` (eight activations per read). Vulkan uses GLSL Q8_0/Q8_K int-dot kernels (`kquant_matvec*`,
   `matvec_q8_0_exact/splitk/coalesced`), with no Q6_K wave/row16 or `exact8` form.
7. **Fused quant producers / epilogues and pair/triple launches.** HIP fuses `k_silu_mul_quantize_q8_1`,
   `k_silu_mul_quantize_q8_k`, `k_quant3`, HC sum/combine + norm + Q8_1, GDN delta/norm gate + Q8_1, and launches gate/up
   or q/k/v pairs (`matvec_pre_pair`/`triple`, Q8_0 `matvec_pre_q81_pair`, Q6_K pair). Vulkan caches activation quantisation
   per input and fuses routed down SwiGLU+Q8_K, but dense/HC/shared epilogues and pair launches remain separate dispatches.
8. **Decode attention split/vector loads.** HIP `k_attention`/`k_attn_dec_part` use float4 KV loads, DPP reductions and
   split-KV partials with `k_attn_split_merge2`; Vulkan rust-gpu decode attention loops scalar dimensions and bytes.
9. **Asynchronous CPU expert pool.** HIP spawns host jobs before device launches and joins with a device kernel
   (`cpu_join`, `combine_join_gate`); Vulkan computes host experts synchronously (measured slower than pool off).

## Inventory (original, 2026-12-28)

Sources read: HIP
`model4.rs`, `hc_path.rs`, `qsa_plan.rs`, `expert_path.rs`, `expert_place.rs`, `host_cache.rs`, `cpu_pool.rs`,
`mat.rs`; wgpu `engine4.rs`, `layer4.rs`, `hc.rs`, `qsa.rs`, `ple.rs`, `delta.rs`, `gattn.rs`, `moe_block.rs`,
`ops.rs`, `graph.rs` and its WGSL; CPU `strata-engine/src/model4.rs` (plus `blocks.rs`, `qsa.rs`, `moe.rs`,
`attention.rs`, `deltanet.rs`, `ngram.rs`); current `strata-vulkan` host/shaders and its uncommitted W0 rust-gpu
kernel crate (`shaders/rust`); ADR 0049, 0061 and `vulkan-port-queue.md`. Real GGUF metadata was read without
loading tensors into GPU. No code was changed.

## 1. Forward graph (per token, per layer)

Hyperparameters of the real files (`qwen4exp`, Qwen4-35B-A3B): `block_count=41`, `nextn_predict_layers=1`, so
**40 main layers** (0..39) and one in-file MTP block (blk.40, ignored by the main graph, ADR 0049). `E=2048`,
`HC=4`, `hc_rank=256`, `DH=HC*E=8192`; `n_head=16`, `n_head_kv=2`, `head_dim=256`, `n_rot=64`,
`rope_base=1e7`, `eps=1e-6`, IMRoPE `rope.dimension_sections=[11,11,10,0]`; `n_expert=256`, `n_expert_used=8`,
`n_ff_exp=512`, `n_ff_shexp=512`; `vocab=248320`; `full_attention_interval=4` and
`attention.recurrent_layers` → layers `3,7,11,...,39` are gated attention (10), the other 30 are delta-net;
`attention.compress_ratios=4` on those 10 attention layers (0 elsewhere); QSA indexer `4` heads × `128` dim,
`top_k=2048` (dense-equivalent width `top_k + ratio - 1 = 2051` cells); delta net `head_dim=128`,
`n_k_heads=16` (`group_count`), `n_v_heads=32` (`time_step_rank`), `conv_kernel=4`; PLE block on **layer 1**
(`ple.ngram_size=3`, `heads_per_ngram=8` → 16 hash heads, `row_dim=128`, `conv_kernel=4`, `eos=248044`).

Per token `t` at `pos`:

1. **Embedding / stream init.** Host dequantises `token_embd.weight[token]` (E f32) and repeats it `HC` times
   into `res`, the `HC*E=8192` residual streams. Layer 0 has no PLE block here (the file's PLE layer is 1).
2. For each main layer `il = 0..39`:
   - **PLE hook (only `il==1`).** Host computes the hashed n-gram embedding `emb[E]` from the last
     `ngram-1=2` tokens + current token (`ngram::context/rows`, EOS cuts older tokens; 16 heads of row_dim 128)
     by reading 16 rows of `per_layer_token_embd.weight` (host/SSD table, not on GPU). Device block:
     `key = ple_key(BF16) * emb` (DH), `value = ple_value(BF16) * emb` (E); per-stream RMS norm of `key` with
     `norm_key` and of `res` with `norm_query`; per stream `c`, `s = dot(key_c, query_c)/sqrt(E)`,
     `gate_c = sigmoid(sign(s)*sqrt(max(|s|,1e-6)))`, `gated_c = value * gate_c`; per-stream RMS norm of `gated`
     with `norm_conv`; dilated depthwise causal conv (`conv_kernel=4`, dilation `ngram=3`, 9 history columns),
     then SiLU; `res += gated + conv`; history shifts by one column (`normalized` appended).
   - **Hyper-connection read (`hc_attn`).** Per-stream weighted RMS norm of `res` (`norm`, H slices of E), down
     projection `[HC*E→256]`, `silu(v / HC)`, up projection `[256→HC*E]`; `mixed = sum_c xn_c * sigmoid(gate_c) / HC`;
     `inject = inject_proj(xn)` `[HC]` (merged `hc_*_down_inject` stores down rows first, then 4 inject rows).
     Returns `cur=mixed [E]`, `inject [HC]`.
   - **Mixer**, on `cur`:
     - *Delta-net layer (`recurrent[il]`):* `qkv` projection (`conv_dim = 2*16*128 + 32*128 = 8192`: q,k,v),
       `gate` projection `z` (`n_v*head_dim=4096`; these two are merged as `attn_qkv_gate`, qkv rows then gate
       rows), `beta`/`alpha` projections `[32]` each (merged `ssm_beta_alpha`, beta rows then alpha rows). Gates
       `beta=sigmoid(beta_raw)`, `g=softplus(alpha_raw + dt_bias) * ssm_a`; causal depthwise conv kernel 4 over
       qkv with SiLU; q/k per key-head L2 normalisation (q also scaled by `1/sqrt(128)` as in `deltanet`);
       per value head recurrence `S *= exp(g); d=(v - S·k)*beta; S += k⊗d; o=S·q` (state `32×128×128`);
       gated per-head RMS norm of `o` with `ssm_norm`, multiplied channel-wise by **sigmoid(z)** (qwen4 uses
       sigmoid, not SiLU); `ssm_out` projection `[4096→2048]` -> `mixed_out`.
     - *Gated attention layer:* QSA indexer on `cur`: `k_proj` (BF16 `[2048→128]`) appended raw at `pos`; if
       `pos+1` completes a ratio-4 block, pool the 4 raw keys by ordered mean, apply RMS norm with `k_norm` and
       partial NEOX RoPE (`n_rot=64`) at the block's first position (no IMRoPE sections on keys); `q_proj`
       (BF16 `[2048→512]`) only when `pos+1 > 2051`, per-head RMS norm `q_norm` + RoPE at `pos` with the
       model's IMRoPE sections; score each complete block `sum_h max(dot(q_h, pooled_b), 0)`; select cells by
       score descending (ties lower block index; NaN last), fill budget 2051 cells: always-visible tail cells
       plus best whole blocks plus first `rest` cells of the boundary block, returned ascending. Inside 2051
       cells the selection is all cells (plain dense attention). Main attention: `q_proj [2048→2*16*256=8192]`
       (per head query then gate), `k_proj [2048→512]`, `v_proj [2048→512]`; split each head's query/gate;
       per-head RMS norm q/k with `q_norm`/`k_norm` + partial NEOX RoPE (`n_rot=64`, IMRoPE sections) at `pos`;
       append K,V to KV at `pos`; causal GQA softmax attention (16 query heads over 2 KV heads, group 8,
       `1/sqrt(256)` scale) over selected cells (or all cells in dense range); multiply each head output by
       `sigmoid(gate)` after the value sum; `attn_output` projection `[4096→2048]` -> `mixed_out`.
   - **HC write (`hc_attn`):** `res[c*E+i] += mixed_out[i] * 2*sigmoid(inject[c]/HC)`.
   - **Hyper-connection read (`hc_ffn`)** on the updated `res` -> `cur_ffn [E]`, `inject_ffn [HC]`.
   - **MoE block:** router `ffn_gate_inp` F32 `[2048→256]`, softmax over 256 logits, top-8, weights normalised
     by `max(sum, 6.1035e-5)`; each selected expert `gate`/`up` `[2048→512]` -> `silu(gate)*up` -> `down`
     `[512→2048]`, weighted sum in router order; shared expert `ffn_gate_shexp`/`up`/`down` `[2048↔512]` with
     scalar `gate = shared_expert_gate(dot(ffn_gate_inp_shexp, cur_ffn))` (`silu(z)/z`, `0.5` at `z==0`) added to
     the routed sum -> `moe_out [E]`.
   - **HC write (`hc_ffn`):** `res += moe_out * 2*sigmoid(inject_ffn/HC)`.
3. **Head.** `hc_mix` with `output_hc` (norm, down, up, no inject) -> `fin [E]`; `output.weight` matvec
   `[2048→248320]` -> logits; finite check.
4. **Advance.** `pos += 1`; remember token in the PLE 2-token ring (`prev`).

**MTP block.** `blk.40` (`nextn.*` plus its own attention/MoE weights) is not part of the main forward (ADR 0049).
If a draft head is added later: `eh_proj([enorm(embed(tok)), hnorm(h_c)])` per stream -> one full Qwen4
attention+MoE hyper-connected layer with its own KV cache -> `nextn.hc_head_*` mixer -> main output matrix
(see `strata_engine/src/mtp.rs::bind_nextn`; `VkBonsai::arm_mtp` is the shape to follow).

**State held.** Per recurrent layer: conv history `[3][8192]` f32 (24,576 f32) and recurrent state
`[32][128][128]` f32 (524,288 f32; ~2.09 MiB/layer, ~62.9 MiB over 30 layers). Per attention layer: KV cache
`max_ctx × 2 heads × 256` f32 for K and V (4096 B/cell f32), plus QSA raw keys `[max_ctx][128]`, pooled keys
`[max_ctx/4][128]`, and block-score/selection scratch (`max_ctx/4` f32/u32). At 64k f32: 2.5 GiB KV + ~400 MiB
indexer state over 10 layers. Sequence-level: PLE convolution history `[9][8192]` f32 (288 KiB), `prev` ring of
2 token ids (host), `pos`; per-token `res` is not persisted. Batch/prefill: projections and MoE may be run over
all rows at once, but the delta recurrence, PLE history/conv and QSA selection must stay in token order (CPU
`forward_batch` is bit-identical to token-by-token).

## 2. Kernel / operation inventory

Existing `strata-vulkan` kernels are GLSL under `shaders/`; at read time `shaders/rust` had the W0 rust-gpu
ports (`rmsnorm`, `add`, `silu_mul`, `sigmoid_gate`, `argmax_f32`; host `rust_shader`/`pipeline_named`), with
concurrent item-1 work starting `hc_*`/`ple_*` Rust kernels (re-check the tree before implementing).
**Classification:** rust-gpu by default; GLSL only for integer-dot-product (int-dot) matvec kernels (W0:
no `OpSDot` in rust-gpu 0.11) — marked `GLSL-intdot`. Existing GLSL kernels stay until their architecture
item ports them.

| Op / proposed kernel | Computes | Reference sources | Bindings / push constants | Quants | Existing Vulkan | Class |
|---|---|---|---|---|---|---|
| Token embedding gather | row of `token_embd` -> f32 E, repeated HC | HIP `embed_rows`; CPU `tok_embd.row_into` | host (no kernel needed initially) | Q5_K/Q6_K (real) | Bonsai does host embedding | host |
| Stream RMS norm (HC/PLE shared) | y[c,i]=(x[c,i]*s_c)*g[c,i], one WG/row | HIP `k_hc_norm`; wgpu `hc_norm` | [x,g,y], pc {e,h,eps}; 1 WG per stream | f32 | `rmsnorm.comp` is per-row with one shared gain; can launch per stream with bind ranges or add fused kernel | reused `rmsnorm` or new rust-gpu |
| HC down/up/inject GEMM/GEMV | `lo=down(xn)`, `gate=up(lo)`, `inject=inj(xn)` | HIP `Mat::matvec`/`hc_mix`; wgpu `matvec_dense16` | weight, x, y; pc {rows,cols,T} | Q8_0/Q6_K/Q5_K (real); or BF16/F16/F32 dequantised | generic quant matvec missing; `matvec_f32_t` (3 binds, pc {n,k,T}) only f32 | new matvec, see kinds below |
| HC silu scale / sum / combine | `silu(lo/H)`; `mixed=sum_c xn_c*sigmoid(gate_c)/H`; `res += block*2*sigmoid(inj/H)` | HIP `k_silu_scale`,`k_hc_sum`,`k_hc_combine`,`k_hc_sum_inject`; wgpu `hc_silu`,`hc_gate`,`hc_combine` | [xn,gate,out], [res,block,inj], pc {e,h,inv} | f32 | none | new rust-gpu (can fuse sum+inject) |
| Dense16 input round / BF16-F16 matvec | round activation to BF16/F16, matvec on exact dequantised values | HIP `k_matvec_bf16/f16_exact`; wgpu `Ops::round_act`+`matvec_dense16` | w,x,y; pc {rows,cols,T,bf16} | BF16/F16 weights, f32 act | none (needs `round_act` + f32 matvec or native kernel) | new rust-gpu |
| PLE n-gram table gather | hash 16 heads, dequant 16 rows of 128 | CPU `ngram::rows`, `PleTable::row_read` | host + optional pread/row cache | table: IQ4_NL / Q5_1 / Q8_0 | none | host (port PLE stream/row cache) |
| PLE key/value projection | key `[DH][E]`, value `[E][E]` | HIP `k_ple` projections; wgpu `ple.rs` | w,x,y | BF16 (real) | reuse dense16 path (new kernel above) | rust-gpu |
| PLE gate/gated | per-stream `s=dot/sqrt(E)`, sqrt-sign gate, gated value | HIP `k_ple_gates`,`k_ple_gated`; wgpu `ple_gate` | [key,query,gates], [value,gates,gated], pc {e,h,scale} | f32 | none | new rust-gpu |
| PLE conv + SiLU + add | dilated depthwise conv over history, shift, `res += gated+conv` | HIP `k_ple_conv`,`k_ple_add`; wgpu `ple_conv` | [hist,norm,w,out], pc {dh,kern,dil}, history `[(kern-1)*dil][dh]` | f32 | none (`delta_conv` has kernel-1, no dilation) | new rust-gpu |
| Delta projections | qkv, gate z, beta/alpha, out | HIP/wgpu generic matvec | weight,x,y | Q8_0 (all real packs); generic Q4_K/Q5_K/Q6_K | `matvec_q8_0_exact/exact4` (repacked 9-word blocks, CPU order) usable for Q8_0; no fast/other kinds | Q8_0 reuse or new; k-quants GLSL-intdot |
| Delta conv | causal depthwise kernel + SiLU, shifting history | HIP `k_gdn_conv`; wgpu `delta_conv.wgsl`; Vulkan `delta_conv.comp` | [hist,qkv,w,out,snap], pc {conv_dim,kernel,T,snap} | f32 | **reuse** `delta_conv.comp` (and `delta_conv_par`+`delta_conv_hist` for chunks) | reused GLSL (port later) |
| Delta gates | beta=sigmoid, g=softplus* a | HIP host / `delta_gates`; Vulkan `delta_gates.comp` | [beta,alpha,dt,a,gb], pc {n,T} | f32 | **reuse** `delta_gates.comp` | reused GLSL |
| Delta recurrence (GDN) | L2 norms, decay, delta rule, state update | HIP `k_gdn_delta`; wgpu `gdn_step128`; Vulkan `gdn.comp` | [st,conv,gb,out,snap], pc {n_k,n_v,T,eps,snap} | f32 | **reuse** `gdn.comp` (hd=128 = qwen4 state); chunk `gdn_norm`+`gdn_pre` (float-rounding variant) | reused GLSL |
| Gated head norm | per value head RMS norm × sigmoid(z) | HIP `k_gdn_norm_gate`; wgpu `delta_head_gate.wgsl`; Vulkan `delta_head_gate.comp` | [o,z,norm,out], pc {silu=0,eps} | f32 | **reuse** `delta_head_gate.comp` with `silu=0` | reused GLSL |
| QSA k/q projection | BF16 `[E→128]`, `[E→512]` | `qsa::IndexCache::append/select_with`; wgpu `QsaMatrix::Dense16` | dense16 matvec | BF16 | reuse dense16 path | rust-gpu |
| Indexer append/pool | raw[pos]=k; mean over ratio; RMSnorm(k_norm)+RoPE at block start | HIP `k_indexer_append`,`k_indexer_pool` | [raw,k], [raw,out], pc {pos/ratio,first,dim} | f32 | none | new rust-gpu |
| QSA query norm/rope + score | per-head RMSnorm+IMRoPE query; `sum_h relu(dot(q_h,pool_b))` | HIP `k_qk_norm_rope`,`k_indexer_scores`; wgpu `qsa_key`,`qsa_score` | [qnorm,q,cs], [qn,pooled,scores], pc {n_blocks,n_head,dim} | f32 | `rmsnorm`+`rope_neox` reusable for prep; score new | new rust-gpu |
| QSA cell selection | rank/radix select blocks (score desc, index tie, NaN last), budget 2051, ascending cell list | HIP `k_qsa_select`/`k_qsa_select_rows`; CPU `qsa::selection` | [scores,cells], pc {n_blocks,ratio,whole,rest,rem,budget}; row form per token | f32/u32 | none | new rust-gpu |
| Gated/sparse attention | causal GQA softmax + sigmoid output gate over selected/all cells; decode and prompt variants | HIP `k_attention`, `k_attn_*`; wgpu `attention_decode/flash`; Vulkan `attention_prompt/split/coop/merge` | q,kc,vc,out(+scales for quant); pc includes n_head,n_kv,hd,pos0,scale,T,cells/mask | f32,f16,int8,q4,k8v4 | formats exist but `attention_split/coop` hardcode `G=6,HD=256`, dense prefix and no cell list; generalize G + gate + cells (or new variants) | reused quant layouts + new/generalized |
| Attention split/gate/unpack | split qfull into q+gate; apply sigmoid gate | Vulkan `attn_split.comp`, `sigmoid_gate.comp`, `attn_unpack.comp` | see shaders | f32 | **reuse** `attn_split.comp`, `sigmoid_gate.comp`; `attn_unpack` for coop | reused GLSL |
| Router matvec + top-k | F32 `[256][2048]` logits, softmax, top-8, renorm, ids+wts (+counts) | HIP `k_route_pub`,`k_router_fast`; wgpu `route.wgsl` | [w,x,logits,probs,ids,wts], pc {n,k,norm}; optional route-count output | F32 router | `matvec_f32_t` can do logits; top-k/softmax none | new rust-gpu |
| MoE shared gate + expert gate/up/down | shared scalar `silu(z)/z`; routed/shared SwiGLU FFN | HIP `shared_expert`, `k_matvec_q8k_exact`; wgpu `moe_block.rs`,`moe_combine.wgsl` | weight(s)/x/y; expert stack selected by id/slot table | routed: Q5_K/Q6_K/Q4_K/IQ4_XS (real), Q8_0 (MTP); shared Q8_0/Q5_K/Q6_K | no MoE kernels in Vulkan; only `matvec_q8_0_exact` and `expert_mxfp4` | k-quant/IQ matvec GLSL-intdot; glue rust-gpu |
| MoE activation quant | `silu(gate)*up` to Q8_K (k-quants) / Q8_0 | HIP `k_quantize_q8_k`,`k_swiglu_quant_k`,`k_quantize_q8_0`; wgpu `swiglu_quant_k` | [gate,up,q,meta], pc {n} | Q8_K / Q8_0 blocks | `silu_mul.comp` + `quant_q8.comp` exist for Q8_1-like; no Q8_K | new rust-gpu |
| MoE combine | weighted sum of 8 down results in router order + shared*gate; optional CPU experts | HIP `k_combine_pairs`,`k_axpy_weight`,`k_moe_combine`; wgpu `moe_combine.wgsl` | [down_i,ids,wts,out], [out,shared,scalar] | f32 | none | new rust-gpu |
| Quantised matvecs (dense/expert) | decode GEMV for GGUF kinds | HIP `k_matvec_q8k_exact/pair/kfast`, `k_bucket_q8k_tiled4`, `k_matvec_q80act_exact`; wgpu `kq_q4_k/q5_k/q6_k/iq4_xs/iq4_nl/q8_0` | weight(block-packed), xq/meta, y; pc {rows,cols,T,expert/slot}; existing `matvec_q8_0_exact` 4 binds/8B (4 rows) | Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL (also Q2_0/IQ2_S/IQ3_S/IQ2_XXS for synthetic fixtures) | only 2-bit/PQ2X/PTQ1, Q4_0 and exact Q8_0 | **GLSL-intdot** (or plain-mul rust-gpu if measured acceptable, ADR 0061) |
| Prompt GEMM / grouped expert GEMM | multi-row projection and expert chunk, weights read once | HIP `k_bucket_q8k_tiled4`, `k_matvec_q8k_tiled4`; wgpu `kquant_main_t`, `expert_matvec_kind_t`, coop matrix `gemm_pq2x_f16` (Bonsai) | weight blocks, xq/meta, y; grouped [expert,token] lists | same kinds; dequant-to-f16 cooperative matrix or int-dot grouped GEMM | coop-matrix GLSL only for 2-bit Bonsai; no quant-kind GEMM | rust-gpu cooperative-matrix dequant GEMM, or GLSL-intdot exception |
| Output head | `output.weight` matvec `[2048→248320]` | Bonsai host/device matvec `matvec_q4_q8`; CPU `output.matvec` | weight,x,y | Q8_0 (all real packs) | `matvec_q8_0_exact` usable; host logits possible initially | reuse/new |
| KV store / state copy | append K/V, quantise cells, save/restore state | Vulkan `rope_neox[_f16]`, `copy_rows[_f16]`, `kv_store_i8/q4`, `copy_range` | see shaders | f32,f16,int8,q4,k8v4 | **reuse** existing KV/quant/copy kernels (shape check for 16 heads/2 KV heads) | reused GLSL |

Also reusable pure/device pieces: `Vulkan` buffers/pipelines/recorded `Recorder`/push descriptors/timestamps,
`VkOffload` and `experts::Store` patterns (see §4), `plan.rs` (`coop_rows`, `readbacks`, `rewind_to`), host
sampling/argmax (`argmax_f32.comp`), `rmsnorm.comp`/`rope_neox.comp`/`silu_mul.comp`/`add.comp`.

## 3. Real files: dimensions, formats, kinds

`/var/lib/strata/Strata-data/models/qwen4-35b-a3b/` has three 2-shard packs (all `qwen4exp`, 41 blocks ×
5 tensors layers, 911 tensors in shard 1 + `per_layer_token_embd.weight` in shard 2, 912 total):

| Pack | Size (2 shards) | Token embd | Output/attn/ssm/hc/shared | Routed gate+up | Routed down | PLE table | PLE key/value | Indexer q/k |
|---|---|---|---|---|---|---|---|---|
| UD-Q4_K_M | 35.2 GB | Q5_K | Q8_0 (MTP blk.40 Q5_K) | 24 Q4_K + 8 IQ4_XS + 9 Q5_K | 33 Q5_K + 8 Q6_K | IQ4_NL | BF16, conv F16 | BF16 |
| UD-Q5_K_XL | 43.2 GB | Q6_K | Q8_0 (MTP Q6_K) | 32 Q5_K + 9 Q6_K | 41 Q6_K | Q5_1 | BF16, conv F16 | BF16 |
| UD-Q6_K | 50.9 GB | Q6_K | Q8_0 (MTP Q8_0 for some) | 16 Q5_K + 24 Q6_K (+1 Q8_0 MTP) | 40 Q6_K (+1 Q8_0 MTP) | Q8_0 | BF16, conv F16 | BF16 |

Common tensor shapes (GGUF `[cols, rows, …]`): `token_embd.weight [2048,248320]`, `output.weight [2048,248320]`;
per layer `ffn_gate_exps.weight [2048,512,256]`, `ffn_up_exps [2048,512,256]`, `ffn_down_exps [512,2048,256]`,
`ffn_gate/up/down_shexp` `[2048,512]`/`[512,2048]`, router `ffn_gate_inp [2048,256]` F32, shared gate
`ffn_gate_inp_shexp [2048]` F32; `hc_*_norm [8192]` F32, `hc_*_down_inject [8192,260]`,
`hc_*_up [256,8192]`, `output_hc_down [8192,256]`, `output_hc_up [256,8192]`, `output_hc_norm [8192]` F32;
delta layers `attn_qkv_gate [2048,12288]`, `ssm_beta_alpha [2048,64]`, `ssm_out [4096,2048]`, `ssm_conv1d [4,8192]`
F32, `ssm_a [32]`, `ssm_dt.bias [32]`, `ssm_norm [128]` F32; attention layers `attn_q [2048,8192]`,
`attn_k/v [2048,512]`, `attn_output [4096,2048]`, `attn_q/k_norm [256]` F32, `indexer.q_proj [2048,512]` BF16,
`indexer.k_proj [2048,128]` BF16, `indexer.q/k_norm [128]` F32; PLE layer 1 `ple_key [2048,8192]` BF16,
`ple_value [2048,2048]` BF16, `ple_conv1d [4,8192]` F16, three `ple_norm_* [8192]` F32; PLE table
`per_layer_token_embd [128,160003584]` (shared shard 2, 11–22 GB, never uploaded; read host side);
in-file MTP block `blk.40.nextn.{eh_proj [4096,2048], enorm [2048], hnorm [8192], hc_head_norm [8192],
hc_head_down [8192,256], hc_head_up [256,8192]}` (skipped by main loader).

**Kinds the kernels must support:** decode GEMV and prefill GEMM for `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`,
`IQ4_NL` (real packs); dense `BF16`/`F16`/`F32` paths for PLE key/value/conv, indexer projections, norms, router;
host row dequant for `Q5_1`, `IQ4_NL`, `Q8_0` (PLE table) and `Q5_K`/`Q6_K` (token embedding). Synthetic
fixtures use the extra kinds `Q2_0`, `IQ2_S`, `IQ2_XXS`, `IQ3_S` (keep the loader generic if cheap). Delta/attn
projections in the real packs are Q8_0, so a Q8_0 fast path is mandatory; hc/shared/routed span Q4_K/Q5_K/Q6_K/IQ4_XS.

## 4. Expert storage / placement and milestones

**HIP machinery to port** (`model4.rs`, `expert_place.rs`, `host_cache.rs`, `cpu_pool.rs`, `expert_stage.rs`,
server `vram_governor.rs`, engine `expert_plan.rs`, ADR 0021/0056/0058/0060):
- `expert_place`: profile-ranked per-expert placement (`expert_plan::plan`) into device **segments** (default
  512 MiB, slot stride padded to 256 B, one segment per matrix gate/up/down, all three matrices share a layer's
  slot order); every non-resident expert has a pinned **home** row; device **expert table** (8 B per expert) is
  read by routed kernels to find a slot or home; route-count accounting (`Account`, hits/misses, profile fold),
  swap pass, preload, in-place grow/shrink resize (ADR 0021 stage 5), replan on allocation failure.
- `host_cache` (ported to Vulkan as `crates/strata-vulkan/src/qwen4_host_cache.rs`; see the final 2026-12-30 pass for the storage and integration differences): process-wide policy, on by default (`STRATA_HOST_EXPERT_CACHE`): soft 65% of `MemTotal`, hard 85%
  only below 80% host hit rate, 2048 MiB reserve of `MemAvailable`; per-matrix chunked pinned slots
  (`CHUNK_SLOTS=8`), LRU eviction, chunked staging from GGUF/device, reserve/shrink checks, poisoning on
  failed staging.
- `cpu_pool`: `STRATA_CPU_EXPERTS` per layer (server automatic default off on Vulkan), picks highest host-resident
  routed slots, computes their SwiGLU FFN on CPU (rayon or spin pool) into a pinned join cell while the device
  computes the rest; combine in router order (deterministic; different sum order from device-only).
- `expert_stage`: prompt-chunk staging of host-cached experts to a device scratch on a side stream
  (`STRATA_PREFILL_STAGE_MIB`, default 0), plus shadow split check.
- Server: `vram_governor` settles the cache to `vram_reserve_mib` at load and ticks every 2 s, `POST /v1/vram`
  resizes in place, `device.vram_governor`/`expert_profile`/`expert_adapt_every`; no CPU fallback on device loss.

**What `strata-vulkan` already has:** `VkOffload` (CPU-engine Q8_0 matvec/FFN offload, `matvec_q8_0_exact`,
optional `Store`), `experts::Store` (device slot store using `strata_engine::residency::ExpertStore`,
`preload`/`release`/`run`, MXFP4 only, two matrices `up`/`down`, `STAGED=4` chunked copies, profile upload,
guard sizing via server `StoreGuard`), `plan.rs` pure geometry, `Vulkan` memory queries/`HostBuffer` mapped
buffers/recorder; server `VulkanBackedEngine` is dense folded `qwen35` only, no `/v1/vram`, no expert stats,
no CPU pool, no Qwen4 slots.

**Needed for Qwen4 Vulkan:** (a) quantised expert stacks for gate/up/down in the real kinds with per-expert
slot/table indirection (Vulkan shaders cannot dereference host pointers, so either copy host-cached experts into
device slots via chunked copies, or bind host-visible memory as a storage buffer; a layer's three matrices need
consistent slot mapping); (b) profile-driven placement + segments + route counts + resize; (c) host LRU with
chunked staging and reserve/shrink; (d) prompt staging and batched/grouped expert launches; (e) optional CPU
pool with a Vulkan fence/flag join (replace HIP system-scope atomics/side stream); (f) server governor,
`POST /v1/vram`, expert stats, slot save/restore and prefix snapshots; (g) multi-architecture dispatch in
`VulkanBackedEngine` and `--device vulkan` config.

**Staged milestones (each independently testable):**
- **M0 — synthetic whole-model decode (dense range).** Loader (`qwen4exp`, merged-row splits, skip `nextn`, PLE
  table host), HC/PLE/delta/attention-dense/QSA-dense/MoE kernels, f32 KV, all weights on device, synthetic
  fixtures (`strata_testkit::device::qwen4::Cfg4` kinds a/b, PLE, QSA, packed, packed parts; `tiny_qwen4_*`).
  Gate: token-by-token logits vs CPU `Qwen4Exp::forward`/`forward_batch` within tolerance (stage kernels with
  tolerance like wgpu `hc/ple/delta/gattn/layer4` tests; exact where the format is exact).
- **M1 — prefill/chunk.** Multi-row projections (`matvec_*_t` / cooperative-matrix dequant GEMM), chunk delta
  (`delta_conv_par`/hist, `gdn_norm`+`gdn_pre` or sequential), batched PLE conv, gated prompt attention,
  batched/grouped MoE; synthetic chunk equals token-by-token; real-file short-prompt parity.
- **M2 — QSA long context.** Sparse selection (decode radix/rank + row forms, exact tie/NaN order), cell-list
  decode and prompt attention, indexer state save/restore, chunks crossing the 2051-cell width. Gate: selected
  cells equal `strata_reference::qsa::selection` and attention logits match dense reference on masked cells.
- **M3 — expert store/placement/cache/governor.** Add expert-table kernels, slot store, profile placement,
  host LRU/staging, resize, CPU pool, route counts/stats, `/v1/vram`; real `UD-Q5_K_XL` on the 16 GB card with
  a 7 GB expert cache, top-1 and error vs the pack's noise floor (HIP `qwen4-35b-a3b.md` method), load/memory
  accounting; `UD-Q4_K_M`/`UD-Q6_K` spot checks.
- **M4 — server/slots/speed.** `VulkanBackedEngine` multi-arch, slots, prefix/snapshot reuse, verify windows and
  rewind (conv/state/PLE/KV/indexer), optional MTP later; server `--device vulkan`, 64k context under the
  13.5 GB cap, device loss unload/reload; speed vs HIP (~83–86 tok/s decode, ~2,000 tok/s prefill at 7 GB cache).

## 5. Risks / unknowns and test gates

- **rust-gpu gaps:** integer dot is a hard GLSL exception (all k-quant/IQ matvec and grouped prompt GEMM unless
  plain-multiply rust-gpu is measured acceptable). Subgroup/atomics/cooperative-matrix compile in W0 but no
  Qwen4 kernel has been timed in rust-gpu yet; measure per kernel against the GLSL/HIP reference (ADR 0061).
- **Existing attention kernels are not Qwen4-shaped:** `attention_split/coop` hardcode group `G=6`, head 256,
  dense causal prefix and no cell list; Qwen4 has `G=8`, head 256, gating and arbitrary ascending QSA cells (and
  row-varying selection in chunks). Generalise or add variants; keep all five KV formats working.
- **Memory at 64k:** f32 KV (2.5 GiB) + indexer state (~400 MiB) + recurrent state (~63 MiB) + PLE history is
  large under the 13.5 GB cap with an expert cache; quantised KV (f16/int8/q4/k8v4) and indexer/key storage
  choices matter, as does the QSA pooled-key layout (blocks vs cells).
- **Host LRU over Vulkan:** no shader dereference of pinned host pointers; device slot copy bandwidth and
  synchronization on slot-table updates, slow prompt chunks with `STAGED=4`, and memory accounting between
  `VkOffload`/`Store` and the Qwen4 engine must be designed (reuse one store rather than copying `experts.rs`).
- **Numerics:** CPU RMS norms use f64 sum vs device f32 tree (wgpu documents a few-ulp/rounding gap); Qwen4
  dense threshold is 2051 cells (CPU engine refuses past it, so QSA logits beyond 2051 need selection oracle +
  masked-reference or HIP/wgpu comparison); QSA selection ties/NaN/order, `shared_expert_gate` at `z==0`,
  sigmoid vs SiLU in delta/head gates, and `silu(v/H)` scaling must match exactly. Synthetic fixtures and stage
  readbacks (wgpu `tests/{hyper_conn,ple_block,delta_mixer,gated_attention,qsa,qsa_layer,moe_block,layer4}.rs`,
  HIP `tests/{qwen4_synth_qsa,qwen4_packed,qsa_*,hc_*,gdn*,moe_*,expert_place_hip,cpu_pool_hip}.rs`) are the
  reference gates.
- **Loader/format:** `UD-Q4_K_M` needs IQ4_XS/IQ4_NL and Q4_K paths; PLE table lives in shard 2 with `Q5_1`
  (Q5_K_XL); `blk.40` tensors must never be treated as layer 40; merged tensors split by rows; `hc_*` packs are
  Q8_0/Q6_K/Q5_K (decide quantised matvec vs dequantised f32; wgpu dequantises and rounds to 16-bit, HIP keeps
  quantised, which changes bits).
- **Vulkan/server plumbing:** shared device ordering between engine and expert store, host-visible buffers and
  fences, multiple sequences/slots sharing one store, device-loss unload/reload, server `vram_governor` currently
  refuses non-HIP, `VulkanBackedEngine` rejects `qwen4exp`; all need explicit tests.
- **Suggested test gates:** synthetic parity (token decode, batch, PLE, QSA selection, packed fixtures), kernel
  tests in `strata-vulkan/tests/` in the style of `kernels_mixer.rs`/`kernels.rs`/`rust_shaders.rs`, slot
  round-trip (`SeqState4` fields incl. PLE hist/prev/indexer raw+pooled/conv/state/KV) and rewind, server
  device tests (`device_select.rs`, `gpu_backed.rs`, `prefix_hints.rs`, `speculation_accept.rs`), real-file
  `qwen4_real` parity/speed, `scripts/ci.sh` green (one GPU job at a time; no GPU tests run for this inventory).

## Device top-K (2026-12-31, S05-R014)

The `topk::topk` kernel returns the best candidates of each logit slice and the host merges them, so decode does not
read the full row back. `STRATA_DEVICE_TOPK` switches it. Qwen4-35B-A3B Q5_K_XL at `vram_budget_mib=13824`, three alternated rounds: greedy and
sampled reply hashes identical on and off, decode 72.3 to 74.4 tok/s (+2.9%, ahead in every round).
