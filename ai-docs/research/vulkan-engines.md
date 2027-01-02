# The Vulkan engines, per architecture

`strata-vulkan` (feature `vulkan`, ADR [0047](../decisions/0047-native-vulkan-backend.md),
[0061](../decisions/0061-vulkan-only-backend-and-rust-gpu-kernels.md)) is the only GPU backend. The CPU engine is the
reference. All figures below were measured on one machine (RX 9070 XT 16 GB, RADV) and are evidence, not guarantees.

## Shared facts

**Kernels.** Two sources, both compiled by `strata-vulkan/build.rs`:

- GLSL (`shaders/*.comp`, 154 files, through `glslc`);
- rust-gpu (`shaders/rust/src`, 83 compute entry points, pinned nightly installed by `cargo-gpu-install`; a cold
  build needs network, offline builds are untested).

GLSL is not a small set of exceptions. It holds the ADR 0061 exceptions (integer dot product, which rust-gpu 0.11
cannot express) **and every kernel not yet ported**, including many attention, QSA, GEMM and fused decode kernels.
Without `glslc` the GLSL table is empty (the crate still builds).

**Matrix weight kinds** (`weights.rs`, all engines except Bonsai): F32, F16, BF16, Q8_0, Q5_0 (repacked to the Q8_0
layout), Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL. IQ2_XXS and IQ3_XXS only in the `qwen35` loader. Q2_K (kernel
kind 7) and Q3_K (repacked exactly to Q6_K) only in the Mixtral loader (S17d-R016, R017; run on the card 2027-01-02). Q5_1,
IQ1_S and TQ1_0 have no kernel. `gpt-oss` also runs MXFP4 experts.

**KV cache.** `f32`, `f16`, `int8`, `q4_0`, `k8v4` for `qwen4exp` and folded Bonsai. Every other device engine is `f32`
only and refuses another `--kv`. `nemochonk` keeps its KV in the CPU engine, so it takes the CPU engine's formats.
`qwen3`/`qwen3moe`, `qwen2moe` and Mixtral take `--kv-resident N` (newest `N` cells on the card, all cells in host
memory; S19-R195, ADR 0068). One real-file run (`qwen3-4b`, 512 cells: same reply, 5,360 MiB against 7,442, decode 23-24 against 30-38 tok/s; ADR 0068).

**Server path.** All engines except `nemochonk` sit behind `VulkanBackedEngine` (`strata-server/src/vulkan.rs`) and the shared request path
(`device_seq.rs`): lazy load, slot save/restore in the CPU engine's slot format, session reuse, prompt-lookup drafts,
typed context overflow. Only Bonsai and `qwen4exp` roll back verify windows with a device mark; the others use slot
snapshots. A lost device unloads the engine, which reloads on the next request; there is no CPU fallback.
`nemochonk` is the CPU engine with a matvec offload (`offload_device.rs`): a failed device product is counted and the
CPU computes it. With `STRATA_NEMOCHONK_GRAPH=1` and `--device vulkan` the whole model runs as a device graph instead
(opt-in, about half the offload's speed; [design](nemochonk-device-graph.md)).

**Device selection** (`device.rs`): `--device cpu|auto|vulkan` (default `cpu`). `auto` tries Vulkan, then the CPU engine,
and logs why Vulkan was skipped. Refused on `VulkanBackedEngine`: `device.kv_resident` (except on the four architectures above), rope-scaling flags,
and, outside `qwen4exp`,
`--mtp` and the expert profile/segment/adapt keys. `device.expert_cache_mib`, `vram_budget_mib` and `vram_governor = true`
are also accepted by the engines with an expert pool (`device.rs` `has_expert_pool`), where the governor is on by default.
`nemochonk` differs: it accepts `device.expert_cache_mib` (store ceiling, 0 for no store), `vram_budget_mib`,
`vram_governor` (its store guard) and `expert_profile`, and refuses `kv_resident`, `expert_adapt_every` and `--mtp`. Rope scaling stored
in a file is refused by the `qwen2moe`, `qwen3`/`qwen3moe`, Mixtral, `qwen35`/`qwen35moe` and `qwen4exp` engines.

**Residency.** `qwen4exp` (expert slot pool), `nemochonk` (expert store) and the engines with an expert pool (below) can
keep experts off the card. `nemochonk` and `deepseek4`/`deepseek41` keep part of the work on the host (table
below). The other engines hold the whole model in device memory, and those with a pool the non-expert weights, so a file
without a pool that is larger than the card does not load on them.

**Running out of card memory** (ADR [0066](../decisions/0066-every-vram-allocation-is-admitted.md),
[0067](../decisions/0067-the-governor-keeps-the-card-from-running-out.md)). Every device-local allocation is admitted
against the free figure and refused below a 768 MiB floor; a reserve below the floor plus 256 MiB is raised to it.
Expert pools then give way and retry; what has nothing to give back fails its load or request. Most figures on this
page are older than this rule and its larger reserve.

## Without the card (lavapipe)

`vulkan-swrast` (2027-01-02: Mesa 26.3.3, installed on testbox) runs part of the device code on the CPU:
`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo nextest run -p strata-vulkan`. The engine takes a discrete
card first, so the installed driver does not change what a normal run uses. One run: 262 passed, 120 failed, 53
skipped in 400 s. The failures are not sorted out. Seen most: storage offsets that are not multiples of 16 (lavapipe
requires it, RADV does not), routed expert ids read as -1.0's bits, and lost devices; its subgroups are 8 wide, not 64.
A pass there says little about the card, and a failure there is not a bug on the card.

## Coverage and evidence

"Synthetic" means tiny generated files compared with the CPU engine (tests in the module or `tests/`, and
`strata-server/tests/vulkan_*.rs`). "Real" means a run on a real GGUF with the `#[ignore]`d tests.

| Architecture | Engine (`src/`) | Where the work runs | Prefill chunk | Evidence |
| --- | --- | --- | --- | --- |
| `qwen4exp` | `qwen4.rs` | device; some expert misses on CPU | 512 to 4096 | real |
| `nemochonk` | `offload.rs`, `experts.rs` | CPU engine; Q8_0 matvecs and MXFP4 experts on device | CPU engine's | real |
| `qwen35`, Hadamard-folded (Bonsai) | `engine.rs` (`VkBonsai`) | device | 256 | real |
| `qwen35` dense, `qwen35moe` | `qwen35.rs` | device | 64 | real |
| `qwen3` dense, `qwen3moe` | `qwen3.rs` | device | 64 | `qwen3` real; `qwen3moe` synthetic parity (real file: chat and speed only) |
| `qwen2moe` | `qwen2.rs` | device | 64 | real |
| `mixtral` | `mixtral.rs` | device | 64 | real (one short reply) |
| `gpt-oss` | `gptoss.rs` | device | 64 | real |
| `deepseek2`, `deepseek32` | `deepseek2.rs` | split, see below | 128, or 1 | `deepseek2` real; `deepseek32` synthetic |
| `deepseek4`, `deepseek41` | `deepseek4_offload.rs` | CPU graph, F32 matvecs on device | 1 | synthetic |
| `gemma4` | `gemma4.rs` | device | 64 (S19-R193) | real |
| `nemotron_h_moe` | `nemotron.rs` | device | 64 (S19-R193) | real (one reply) |
| `lfm2moe` | `lfm2.rs` | device | 64 (S19-R193) | real |
| `bailingmoe3` | `bailing.rs` | mixers, routing and FFNs on device, one wait per routed layer (S19-R192) | 1 | real |
| `granitehybrid` | `granite.rs` | device | 64 (S19-R193) | real |

### Chat comparison, 2026-12-31

The `VkEngine` refactor (ADR 0062) against `main`: the same greedy text from the release server on the real files of
`qwen3`, `qwen2moe`, `qwen3moe`, `qwen35` (9B and 35B), `gpt-oss`, `deepseek2`, `granitehybrid`, `lfm2moe`,
`bailingmoe3`, Bonsai and `qwen4exp`. Only `qwen4exp` accepts a VRAM cap (13.5 GB); the others ran uncapped. It compares
the two builds with each other, not with the CPU engine. Details are in ADR 0062.

### Expert pools, 2026-12-31

Every MoE engine keeps its routed experts in a resizable pool (`deepseek4`/`deepseek41` excepted: their quantised
experts stay on the CPU) sized from free card
memory (ADR 0063, which has the real-file speeds). `qwen3moe-30b` holds 9.6 of its 16.7 GB of experts on this card.

### Real-file figures

Engine-level crate tests unless noted, f32 KV. "rel" is the largest logit difference from the CPU engine as a fraction
of the row maximum. "Parity" means equal top-1 and four equal greedy tokens. The speeds predate the work items of
[execution-plans.md](execution-plans.md) and ADR 0064, which have newer `strata bench` figures (for example `qwen3-4b` 99,
`qwen2moe` 105, Qwen3.6-35B 57, Ling 17.5 tok/s; other conditions, so not directly comparable).

| File | Parity and rel | Speed |
| --- | --- | --- |
| Qwen3.5-9B Q4_K_M | parity, 2.7e-2 | decode ~46 tok/s (ctx 2048) |
| Qwen3.6-35B-A3B UD-IQ2_M | parity, 5.0e-2 (ctx 256) | unmeasured: the speed run ran the card out of memory |
| Qwen3-4B Q4_K_M | parity, 3.0e-2 | decode 36-43 tok/s (ctx 2048) |
| Qwen1.5-MoE-A2.7B Q4_K_M (`qwen2moe`) | parity, 5.5e-2 | decode 26-32 tok/s (ctx 2048, other load) |
| gpt-oss-20b MXFP4 | parity, 1.8e-2 (64 tokens) | decode ~67 tok/s; prefill ~950 tok/s at 512, ~720 at 4,096 |
| DeepSeek-Coder-V2-Lite Q4_K_M | parity, 2.4e-2 (4-token prompt) | decode ~139 tok/s; prefill ~720 tok/s at 512, ~495 at 2,048 |
| LFM2.5-8B-A1B Q4_K_M | parity, **3.2e-1** | decode 68-72 tok/s (ctx 4096) |
| Granite-4.0-h-tiny Q4_K_M | parity, **1.2e-1** | decode 26-27 tok/s (ctx 4096) |
| Ling-3.0-tiny Q4_K_M | parity, 3.1e-2 (4-token prompt) | decode **~2.8 tok/s** (ctx 2048) |
| Ternary Bonsai 2.5 27B Q2_0 | 8/8 top-1 and a chunk, 7.1e-3 | not recorded here |
| NemoChonk-Nano UD-Q4_K_XL | replies and slot round-trip hashes match | store 1,937 experts / 7,275 MiB, automatic |
| Qwen4-35B-A3B UD-Q5_K_XL | top-1 5/5, 2.3e-2 to 6.8e-2 | see the Qwen4 section |

Near ties can flip with quantised weights: on a 5-token prompt, DeepSeek-V2-Lite's top-1 differs from the CPU's, and
Ling's greedy continuation diverges at step 2.

### Model files

Under `/var/lib/strata/Strata-data/models/`. A file on disk is not evidence that it runs.

- Run on Vulkan: the files in the table above (`bonsai25/` also holds PQ2_0 and PTQ1_0 packs).
- `nemotron-3-nano` loads since 2027-01-02 (its `Q5_1` shared expert is uploaded as f32): greedy replies follow the CPU
  engine's (one of two differed in spacing), at 3.8 tok/s against the CPU's 6.9: its `Q5_0` experts take 1.6 times their file size once repacked, so the pool holds
  11.7 of 31.5 GB (hit rate 72%). `--device auto` picks Vulkan all the same: use `--device cpu` for this file.
- `gemma4-26b` loads since 2027-01-02 (a 512-wide attention kernel; `Q5_1` experts uploaded as f32, 36.5 GB of which the
  pool holds 9.9): a correct greedy reply at 3.5 tok/s against the CPU's 5.6, and `--device auto` picks Vulkan.
- Mixtral 8x7B `Q2_K` loads since 2027-01-02: the same greedy sentence as the CPU, 2.6 tok/s against 3.7 (expert hit
  rate 72%).
- Present, cannot run on Vulkan: the second Qwen1.5-MoE file (Q2_K/Q3_K; only the Mixtral loader takes those).
- `qwen3moe-30b` (18.6 GB) was listed here before; on 2026-12-31 it loaded and answered without a VRAM cap. The log's
  "48 of 48 layers" is the model's layer count, not a measurement of what is in video memory.
- Present, never run on Vulkan: `deepseek4/` (V4-Flash UD-Q4_K_XL, five shards, 145 GiB), `deepseek41/`
  (V4.1-Flash UD-IQ1_S, five shards, 217 GiB), and `deepseek32/` (V3.2 UD-TQ1_0, 161 GB; its architecture key is
  `deepseek2`, it has no indexer, and it uses kinds without a kernel).
- `qwen4-35b-a3b/` also holds UD-Q4_K_M and UD-Q6_K; current figures are UD-Q5_K_XL only.

## Per-family notes and limits

- **`qwen35` / `qwen35moe`.** One router-id readback per MoE layer and chunk; `qwen35moe` experts are pooled (ADR 0063). K-quant prompt products are
  integer-exact (below). Cooperative-matrix GEMMs (Q8_0, F32/BF16; `n_embd >= 1024`) are f16-approximate. The `nextn`
  MTP block is not run (the CPU engine has no draft head for it either).
- **Folded Bonsai.** Dense only (`n_expert == 0`), 2-bit packings PTQ1_0, PQ2_0 and Q2_0. The file's MTP head is armed
  by default (`STRATA_QWEN35_MTP`, default 3, 0 off). `STRATA_VK_PTQ1=repack` converts PTQ1_0 to the 36-byte form:
  about 5% faster prompt GEMM, about 12% slower decode, more memory.
- **`qwen3`, `qwen3moe`, `qwen2moe`, `mixtral`.** One path for prefill and decode. Tied output is supported except in
  `qwen2moe`, which requires `output.weight` as the CPU engine does.
- **K-quant prompt products (S19-R194).** On the shared layer path, 4 or more rows of a k-quant matrix go to
  `kquant_matvec_tiled`, which decodes a weight item once for 8 rows; Prompt pieces stay at 64
  rows: 128 (commit `7acb6a31`, reverted) doubles the attention work of a submission, which dense files record for all
  layers with no depth cap like `deepseek2`'s (S24-R031). On real files (2027-01-02) a 1.9k-token prompt's time to first token fell from 8.5 to 6.2 s
  (`qwen3-4b`) and 7.8 to 3.8 s (`qwen35` 9B), about 8-10% on `qwen2moe` and `qwen3moe`. A card run of the bit-parity test
  against the one-token kernel is not recorded.
- **`gpt-oss`.** All-MXFP4 files with every expert resident record a whole decode token or prefill chunk in one command
  buffer, routing on the device. F32/mixed experts, or a pool that is short, use the host-grouped path. Decode slows as context grows.
- **`deepseek2`.** With device-routed experts (Q8_0 or Q4_K/Q5_K/Q6_K/IQ4_XS and `bufferDeviceAddress`) prefill is
  chunked. MLA attention also runs on the device when `nope <= 128`, `kv_lora <= 512`, `rope <= 64` and cache plus
  weights plus scratch fit 1 GiB (2.5 GiB if every expert still fits beside them; S24-R031; device expert routing
  only up to 256 experts, S24-R034); otherwise the host runs the CPU-exact attention core token by token. Its prompt chunk
  shrinks from 128 rows as the position grows, to keep a submission near 0.5 s. The device MLA
  path multiplies dequantised f32 `attn_k_b`/`attn_v_b` where the CPU quantises the activation, so it is not
  bit-identical on quantised weights (synthetic Q8_0: rel up to 9.4e-2, top-1 equal).
- **`deepseek32`.** The lightning-indexer projections run on the device; its selection and the attention stay on the
  host, one token at a time.
- **`deepseek4` / `deepseek41`.** Not a native graph: the CPU engine runs, and F32 matrices up to a 512 MiB budget are
  multiplied on the card. Quantised matrices stay on the CPU, so the real packs gain nothing that has been measured.
- **`gemma4`, `nemotron_h_moe`, `lfm2moe`, `granitehybrid`.** One host route-id readback per MoE layer and token.
  All four take a prompt in pieces of 64 rows with one readback a layer and piece (S19-R193). Real files, a 1.5k to
  1.9k-token prompt, the same reply as token by token, time to first token (2027-01-02, one run each): `lfm2` 15.8 to
  2.0 s, `granite` 38 to 5.2 s, `gemma4` 582 to 325 s and Nemotron 3 Nano 493 to 282 s (the last two are held back by
  expert misses). Logits against token by token were not compared on the real files.
- **Mixtral 8x7B `Q2_K`** (one tensor per expert, `F16` router, `Q3_K` output projections): loads on both engines since
  2027-01-02; see above.
- **`bailingmoe3`.** Rewritten 2027-01-02 (S19-R192): one wait per routed layer. Real Ling, decode 11 to 57-58 tok/s;
  five-token prefill rel 2.5e-2 against the CPU with the same top token. Prompts still go token by token.
- **`nemochonk`.** `VkOffload` computes with the CPU engine's bits; the expert store (`experts.rs`, MXFP4 only) is sized
  to free memory with its own guard (ADR [0058](../decisions/0058-nemochonk-on-hip.md) for the decisions;
  [freshbench](nemochonk-freshbench-2026-12-24.md) for older measurements). Under `auto`, the Vulkan offload is retried
  at every load.

## Qwen4 (`qwen4exp`)

Qwen4-35B-A3B: 40 main layers (30 gated delta-net, 10 gated attention with a QSA indexer), 4 hyper-connection streams,
PLE on layer 1 (rows read on the host through the CPU engine's table), MoE with 256 experts top-8 plus a shared expert.
The in-file block 40 is the MTP head; the draft head runs on the CPU. Past 2,051 cells attention uses the QSA
selection, which is exact against `strata_reference::qsa::selection` in tests. See
[qwen4-35b-a3b.md](qwen4-35b-a3b.md) for the model.

### Decode and placement invariance

The fast path (`run_token_pipelined`) records one submission per layer and computes experts that are not in the slot
pool on the CPU from the GGUF or the host cache. It needs: `n_embd >= 1024` and a multiple of 256, at most 256 experts
and top-8, indexed k-quant experts, Q8_0 shared expert, fused HC reads, `bufferDeviceAddress`, a full slot pool and no
explicit CPU expert pool.

On this path, and in the full-cache device-id fallback, expert arithmetic reproduces the CPU order bit for bit, so
logits do not depend on which experts are on the card (`tests/qwen4_bit_exact.rs`: full cache against a two-slot cache).
This costs about 0.6 ms per token. It is **not** whole-engine identity with the CPU: dense and prompt kernels are
f16/f32 approximate, prompt chunks, narrow shapes and the CPU expert pool use faster non-exact kernels, and server reply
hashes still differ between placements.

### Prefill

Chunk rows depend on context, cache budget and free memory (`chunk_rows_for`): 4096 up to ctx 8k with a cache of at most
7 GiB, 2048 up to 16k (cache at most 8 GiB, or enough free memory), 1024 up to 32k, else 512; narrow fixtures use 512.
With chunks of at most 2,048 rows and ctx at most 128k (`LAYER_MAJOR_MAX_CTX`; 16k until 2026-12-31, 64k until 2027-01-01; figures in
[execution-plans.md](execution-plans.md)), layer-major prefill runs macro chunks of up to 12,288 rows and
prefetches the next layer's experts. The governor then keeps 800 MiB extra free.

### Storage tiers and memory

1. **Card:** an expert slot pool packed per matrix-layout class, sized by `device.expert_cache_mib` (default 4 GiB) or
   the governor (`device.vram_reserve_mib`, `POST /v1/vram`, 2 s sampler, and a shrink-only check inside a request, S19-R159;
   ADR [0056](../decisions/0056-vram-reserve-governor.md)). A profile preloads and ranks it;
   `device.expert_adapt_every` swaps experts by routed counts; `expert_profile_save` keeps profile and counts. The first
   request that did not adapt at its start adapts once during decode. Chunk prefill pins top-ranked experts; decode
   pins none, and the placement is restored after prefill.
2. **Host RAM:** `qwen4_host_cache.rs`, on unless `STRATA_HOST_EXPERT_CACHE=0`: soft 65% of `MemTotal`, hard 85% only
   under an 80% hit rate, 2,048 MiB `MemAvailable` reserve. It is filled by the load-time preload from a profile
   (`STRATA_HOST_EXPERT_PRELOAD_MIB`, default 16384). With a warm page cache it made no measurable difference; its
   value under memory pressure is unmeasured.
3. **SSD:** experts stay in the mapped GGUF. PLE streaming is the CPU engine's (`STRATA_PLE_STREAM`, on by default).

`STRATA_CPU_EXPERTS=k` runs `k` experts per layer synchronously on the host; the server default is off because it was
slower. For the routed GQA engines (`qwen3moe`, `qwen2moe`, Mixtral), `STRATA_VK_CPU_MISSES=1` computes the experts
missing at decode on the host beside the card (S19-R196; off by default: no gain on `qwen3moe` 30B). `STRATA_VK_SLOTS=0` disables the slot-indexed expert kernels. `STRATA_DEVICE_TOPK` (on) selects sampling
candidates on the card (S05-R014): 72.3 to 74.4 tok/s decode with equal reply hashes.

### Measured speed (UD-Q5_K_XL)

- Server, 8,377-token prompt, 200 generated, ctx 16,384, int8 KV, governor-sized expert cache (3,454 slots),
  host cache on: time to first token 4.74-4.92 s (~1,700-1,770 tok/s prefill); decode 63 tok/s on the first request, 78 and 90
  after.
- Direct engine, 2,060-token prefill, ctx 16,384, int8: 2.41 s (854 tok/s; too short a tail for the prefetch).
- Direct engine, 65,536-token prefill, f32 KV, fixed 6 GiB cache, no profile: 159 s = 412 tok/s, 697,324 expert misses
  (1.5 TiB read), 13.0 GB of device memory.
- Unmeasured: a governed 64k prefill followed by decode; decode at 64k with the current kernels.
- Only UD-Q5_K_XL backs the current figures. Other `qwen4exp` shapes fall back to the older paths when they miss a
  fast-path condition.

## Tried and not kept

- `VK_EXT_external_memory_host` for experts: RADV refuses file-backed maps, and imported anonymous memory read far too
  slowly (643 ms per token against 35 ms).
- On-demand admission to the host cache: file copies on the decode thread cut decode from 94 to 65-75 tok/s.
- Promoting missed experts to the card during decode: fewer misses, lower throughput.
- Wider expert tiles (16 pairs) and precomputed Q8_K activation sums: no gain.

## "queue item N" in code comments

The numbers come from the finished port queue: 1-2 Qwen4 and `nemochonk`, 3 `qwen35`, 4 `qwen3moe`, 5 `qwen2moe`,
6 Mixtral, 7 dense `qwen3`, 8 dense `qwen35`, 9 gpt-oss, 10-11 `deepseek2`/`32`, 12 Gemma 4, 13 Nemotron-H, 14 LFM2,
15 Granite, 16 Bailing, 17-18 `deepseek4`/`41`, 19 the HIP/wgpu retirement.
