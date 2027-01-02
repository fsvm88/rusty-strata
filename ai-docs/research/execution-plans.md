# Fastest execution per model: structure, budgets, pseudocode, choke points

Question: what is the fastest way to run each model's layers on this machine, and how far is each engine from it?
A design analysis; section 0 says which items have been built since, and
[execution-audit-2027-01-01.md](execution-audit-2027-01-01.md) what the audit of 2027-01-01 corrected and queued. Written 2026-12-31 from the GGUF headers of the files on disk, the hardware,
and a read of the engines on branch `refactor/shared-vk-engine`.

How to read the figures: **measured** = run on this machine (date and source given); **derived** = arithmetic from tensor
shapes or code; **estimate** = a model of the above, not tested. Predicted gains are estimates.

## 0. Answer in short

This summary, and the "Current"/"Today" paragraphs of section 6, are the state on 2026-12-31, before the work items; the table below has the results.

- **The weights are not the limit for most engines; sync is.** The per-layer engines submit and wait 4-7 times per
  layer (~120 us each) and move the hidden row over PCIe between layers.
- **Prompts are the worst case.** Five engines prefill one token at a time; the k-quant engines re-read each matrix per
  token.
- **`qwen4exp` decode already has the target shape.** Its long-context prefill did not; it now does up to 131,072
  (~4x at 32k tokens; 2x at 128k, audit M7).
- Bonsai's decode is at the target shape; DeepSeek V2-Lite submits once but runs at 2-3x its floor, and `gpt-oss`
  submits once only when the governor leaves all its experts on the card.

### Work items, cheapest first

The user asked for this order: work the list from the top, measuring each item against the baseline of section 4.
Effort is a judgement of code size and risk. Gains are estimates until the "Result" column says otherwise.

| # | Item | Effort | Models | Estimated gain | Result |
|---|---|---|---|---|---|
| 1 | Read `gpt-oss` logits from host-cached memory | one line | `gpt-oss` decode | ~3 ms of ~14 per token | **done**: fast path 84-85 to 131-135 tok/s (engine test, experts all on the card). The host-routed path, which the governor-on default takes, is unchanged |
| 2 | `Vulkan::upload`/`download` use a kept staging buffer | one file | every per-layer engine | 3-8% decode | **done** (copies up to 1 MiB): `qwen3-4b` decode 48 to 57 tok/s, `qwen2moe` 32 to 52; prompt 0-12% (256-token prompt, old and new alternating). Larger than estimated; the old copy also blocked on the fence without spinning (cause not isolated) |
| 3 | `qwen4exp`: large layer-major prefill above 16k context | few lines, unknown constraint | the daily driver | 2-5x long prompts (5x seen between 64k and 16k context) | **done** (limit 65,536, governor headroom with it): see below |
| 4 | Keep the hidden row and rope tables on the card between layers | small per engine | `qwen3`, `qwen2moe`, Mixtral, `qwen35` | 30-60% decode | **done** for `qwen3`, `qwen2moe`, Mixtral, `qwen35`: see below |
| 5 | One command buffer per token, routing on the card | medium per engine | the same, resident files | to within barriers of the floor | **done for dense files only** (`qwen3`, `qwen35`): see below. Routed models and `lfm2`/`granite`/`gemma4`/`nemotron`: one wait per routed layer, routing on the host (ADR 0064 step A); routing on the card built and measured for `qwen3moe`, `qwen2moe` and Mixtral (ADR 0064 step B), not for the others |
| 6 | Chunked prefill (scan shaders, chunk router and combine) | large | `lfm2`, `granite`, `gemma4`, `nemotron` | 10x or more prompt speed | **done** (S19-R193): time to first token on a 1.5k-token prompt 7 to 8x lower on `lfm2` and `granite`, 1.8x on `gemma4` and Nemotron, whose expert misses dominate |
| 7 | Tiled k-quant prompt GEMM and large chunks | large | `qwen3`, `qwen2moe`, `qwen35` | 3x or more prompt speed | **kernel done** (S19-R194), pieces still 64 rows: 1.9k-token prompt, time to first token 8.5 to 6.2 s (`qwen3-4b`), 7.8 to 3.8 s (`qwen35` 9B), about 8-10% better on `qwen2moe` and `qwen3moe` |
| 8 | CPU computes missed experts behind a flag and event | large | `qwen3moe` | unknown, measure first | **built, no gain** (S19-R196, `STRATA_VK_CPU_MISSES=1`, off by default): `qwen3moe` 30B, three alternations, 49.8-51.9 tok/s off against 47.9-50.7 on, 7% of routed experts on the CPU, another reply |
| 9 | `bailingmoe3` device graph | rewrite | Ling | 55 ms to a few ms | **done** (S19-R192): one wait per routed layer, Ling decode 11 to 58 tok/s (17 ms a token) |
| 10 | `nemochonk` native device graph | very large | NemoChonk | 2-3x decode, more for prompts | **built (opt-in), gain not met**: same bits as the CPU; decode 17.6 tok/s against the offload's 28-34, prompts 65 against 107-123. Tiled attention not built (`research/nemochonk-device-graph.md`) |

**Item 4 results** (2027-01-01; `strata bench`, 256-token prompt, 64 generated, no cap; decode tok/s before and after):
`qwen3-4b` 57 to 88, `qwen3moe` 30B 21 to 25, `qwen2moe` 52-54 to 72, `qwen35` 9B 61 to 72, `qwen35` 35B 32 to 44
(single runs for the two MoE 30B+ files). Prompt speed rose too (`qwen3-4b` 330 to 440, `qwen2moe` 380 to 506). Parity
figures are unchanged. Mixtral has synthetic tests only.

`lfm2`, `granite`, `gemma4` and `nemotron` were listed here by mistake: they already keep the hidden row on the card.
What they pay per layer is one submit (three for a MoE layer), which is item 5.

**Item 5 results, dense files** (2027-01-01, same bench, alternating): `qwen3-4b` decode 88 to 99 tok/s, `qwen35` 9B 73
to 78. Layers and head are one submission; positions advance only after it completes. The 9B figure is still well above
its 8.5 ms floor (12.8 ms a token): not explained.

**Item 5, routed engines** (2027-01-01): one wait per routed layer, figures and a profile of what is left in
[ADR 0064](../decisions/0064-one-submission-per-moe-layer.md). Mixtral, `nemotron` and `gemma4` have synthetic
evidence only.

Two real-file checks fail, both the same at `034da2c2` before this work: `qwen35` 9B on a 70-token prompt (top-1 after
prefill, 65 against 77, rel 3.8e-2) and `qwen35moe` 35B (greedy step 1).

**Item 3 results** (UD-Q5_K_XL, int8 KV, context 65,536, 2026-12-31):

- Engine test, fixed 6,144 MiB cache: 8,192-token prompt 411-497 to 1,930 tok/s (expert reads 176 to 23 GB); 32,768
  tokens 456 to 1,893 tok/s (747 to 69 GB; the remaining time is mostly card time: audit M1). At 8,192 the final logits differ from the CPU engine's by the same 9.16e-2
  before and after, with the same top token.
- Server with the service's config (governor, profile), old and new alternating: 27,862-token prompt, time to first
  token 61 s to 16-18 s; 7,148 tokens, 16.8 s to 7-12 s (varies between runs, not explained). Decode 76-89 before,
  83-93 after. The governor keeps 768 MiB more free. The expert budgets recorded for it, 7,191 and 6,996 MiB, differ by only
  195 MiB; the load log applies the whole 768 MiB (audit M4).
- Since 2027-01-01 layer-major runs to 131,072 (audit M7); above that it is 512-row chunks, not measured.

## 1. Machine constants

| Resource | Value | Source |
|---|---|---|
| VRAM bandwidth, cold matvec | 590-628 GB/s (spec 640) | measured, ADR 0047 |
| Infinity Cache | 64 MB | spec |
| VRAM heap / budget with desktop | 15.9 / 14.1 GiB; all of it host-visible (ReBAR) | `vulkaninfo`, 2026-12-31 |
| Prefill GEMM throughput (f16 cooperative matrix) | ~80 TFLOP/s | measured, ADR 0047 |
| PCIe host to card (4.0 x16) | ~26-28 GB/s | measured earlier (HIP), link speed read 2026-12-31 |
| DRAM read, 8 / 16 threads | 44 / 46 GB/s | `scripts/membw.c`, 2026-12-31 |
| NVMe (990 PRO, dm-crypt) | 4.6-7 GB/s | older runs / spec; not re-measured |
| Queues | one graphics, four compute; **no transfer queue** (none even with `RADV_PERFTEST=transfer_queue`, Mesa 26.3.3) | `vulkaninfo` |
| Submit + fence wait, recorded command buffer | ~38 us; ~160 us after 2 ms of idle | measured, temporary probe |
| Dispatch + barrier, tiny kernel | ~0.9 us (~0.09 us without barrier); recording ~0.45 us | measured |
| `Vulkan::upload` / `download` (own staging buffer, record, submit, wait) | 120 / 134 us at 8 KB; 250 / 305 us at 1 MiB | measured |
| `upload_many` (kept staging buffer) | 100-108 us | measured |
| Reading 804 KB from a mapped buffer: host-cached / not | 0.02 ms / **3.13 ms** | measured |

## 2. Cost model

Decode token (one row), everything on the card:

```
T = weight_bytes/600GBs + state_bytes/600GBs + W * t_wait + D * t_barrier + host_work_not_overlapped
    W = submit-and-wait count (~100-135 us each in the per-layer engines)
    D = barriers (~1 us, plus the drain of in-flight work; 2.3 ms of 16 ms on Bonsai, ADR 0047)
```

Compute never limits decode: a matvec needs 2 FLOP per weight, so even f32 weights need 0.5 FLOP per byte read.

Prefill chunk of C tokens:

```
T_chunk = max(flops_per_token * C / 80T, weight_bytes_touched / 600GBs, nonresident_expert_bytes / 26GBs)
          + W * t_wait
```

The weight term is **per chunk, not per token**, when a kernel reads each matrix once per chunk (tiled GEMM). A repeated
matvec reads it up to C times (from the Infinity Cache when the matrix fits). For MoE, a chunk of a few hundred tokens
routes to nearly every expert, so the touched bytes are *all* experts and the rate is `C / pass_time`: chunk size is the
lever.

## 3. Per-token budgets

Derived from the headers of the files on disk. GB = 1e9 bytes. "Floor" is weight bytes at 600 GB/s with every routed
expert on the card: no state, no sync, no compute.

| Model | Dense + head GB | Routed experts GB | All experts GB | Floor ms | Resident GiB (no embeddings) | GFLOP/token | KV MB per 1k cells |
|---|---:|---:|---:|---:|---:|---:|---|
| qwen3-4b | 2.49 | - | - | 4.2 | 2.3 | 7.3 | 295 (f32) |
| qwen35-9b | 5.09 | - | - | 8.5 | 4.7 | 13.8 | 66 (f32) |
| Bonsai 27B | 7.31 | - | - | 12.2 | 6.8 | 48.7 | 66 (f16) |
| qwen2moe | 1.02 | 0.55 | 8.3 | 2.6 | 8.7 | 4.1 | 393 (f32) |
| qwen3moe 30B | 0.83 | 1.10 | 17.6 | 3.2 | 17.1 | 5.5 | 197 (f32) |
| qwen35 35B | 1.40 | 0.31 | 9.8 | 2.8 | 10.4 | 4.9 | 41 (f32) |
| **qwen4 35B** | 2.56 | 0.75 | 24.1 | 5.5 | 24.9 | 5.6 | 11 (int8), at most 2,048 cells read |
| Mixtral 8x7B | 0.81 | 3.70 | 14.8 | 7.5 | 14.5 | 25.2 | 262 (f32) |
| gpt-oss 20B | 1.33 | 1.27 | 10.2 | 4.3 | 10.7 | 6.1 | 49 (f32), half the layers windowed |
| DeepSeek V2-Lite | 0.72 | 0.89 | 9.5 | 2.7 | 9.5 | 4.5 | 62 (f32 latent) |
| LFM2 8B | 0.49 | 0.58 | 4.7 | 1.8 | 4.8 | 2.8 | 25 (f32) |
| Granite tiny | 0.60 | 0.34 | 3.7 | 1.6 | 4.0 | 2.6 | 16 (f32) |
| Ling 3.0 tiny | 0.49 | 0.26 | 4.2 | 1.3 | 4.4 | 1.8 | 14 (f32 latent) |
| gemma4 26B | 2.57 | 0.90 | 14.4 | 5.8 | 15.8 | 6.2 | 41 + 420 MB window |
| Nemotron 3 Nano | 1.49 | 1.07 | 22.8 | 4.3 | 22.7 | 5.8 | 12 (f32) |
| NemoChonk 95B | 4.59 | 0.94 | 47.9 | 9.2 | 48.9 | 10.3 | 20 (f32, on the host) |
| DeepSeek V4 Flash | 7.35 | 3.45 | 147 | 18 | 144 | 25.5 | not computed |
| DeepSeek V4.1 Flash | 6.60 | 1.80 | 115 | 14 | 114 (+ 105 n-gram table) | 30.9 | not computed |
| DeepSeek V3.2 | 8.08 | 4.77 | 153 | 21 | 150 | 71.4 | not computed |

Byte columns are file bytes; GFLOP leaves out the output head. What is loaded can be larger: `gpt-oss` experts take 20
bytes per 32 values on the card against 17 in the file, 11.1 GiB instead of 9.5.

**f32 KV is a bandwidth problem of its own.** At 8k cells, `qwen3-4b` reads 2.4 GB of KV per token beside 2.5 GB of
weights, `qwen2moe` 3.2 GB beside 1.6, Mixtral 2.1 beside 4.5. Every device engine except `qwen4exp` and Bonsai stores
f32 only.

## 4. Calibration: does the model explain today's speeds?

Baseline, 2026-12-31: `strata bench --device vulkan`, release build of this branch at `034da2c2`, f32 KV, 1,024-token
prompt unless noted, 64 generated, 2 repetitions, context ~1.1k, service unloaded first. No VRAM cap (these engines
accept none). "Predicted" is floor + KV read + waits x 0.12 ms (+ barriers for one-submit engines).

The wait counts are those of that build; items 4, 5 and ADR 0064 have removed most of them since.

| Model | Prompt tok/s | Decode tok/s | Decode ms measured | Predicted ms | Waits per token (from code) |
|---|---:|---:|---:|---:|---:|
| qwen3-4b | 278 | 36.6 | 27 | 22 | 147 |
| qwen35-9b | 232 | 44.3 | 23 | 21 | 107 |
| qwen2moe | 327 | 25.9 | 39 | 24 | 171 |
| qwen3moe 30B | 44 (20-67) | 8.9 | 113 | 44 | 339 + misses |
| qwen35 35B | 121 | 11.7 | 86 | 29 | 213 + misses |
| gpt-oss 20B | 242 | 71.3 | 14 | 10 | 51: host-routed path (see below) |
| DeepSeek V2-Lite | 548 | 114.8 | 8.7 | 3.4 | 1 |
| LFM2 8B | 69 | 62.5 | 16 | 10 | ~72 |
| Granite tiny (512 prompt) | 26 | 26.1 | 38 | 17 | ~124 |
| Ling tiny (256 prompt) | 19 | 17.5 | 57 | ~97 (does not hold: 71 us a wait here) | 804 |
| Bonsai 27B | 1,198 (1,016-1,380) | 150 | - | - | 1; **MTP drafting is on by default**, so not comparable with the 12 ms floor |

`qwen4exp` (13,824 MiB cap, int8 KV, 8,192-token prompt, 128 generated, no expert profile) and `nemochonk` (2,048-token
prompt, automatic store):

| Run | Prompt tok/s | Decode tok/s |
|---|---:|---:|
| `qwen4exp`, context 65,536 (the service's) | **479** (445-513) | 51.5 (49-54) |
| `qwen4exp`, context 16,384 | **2,465** (2,307-2,623) | 41.2 |
| `nemochonk` | 86 (57-114) | 30.3 |

The two `qwen4exp` contexts differ 5x in prompt speed with everything else equal, which is the 512-row chunk of 6.1.
Why decode differs between them was not looked at.

Checked afterwards: `strata bench` ran `gpt-oss` on the **host-routed** path (2L + 3 waits), because the governor leaves
the expert pool short on this card. With every expert resident the same build decodes at 84-85 tok/s (engine test) and
the one-submit path applies. So the default configuration costs `gpt-oss` nearly half its decode speed on this card.
DeepSeek V2-Lite's run took its one-submit path (inferred from the code and its 8.7 ms, not logged).

What this says:

- The dense per-layer engines are explained: waits dominate them.
- The MoE engines and `lfm2`/`granite` are **under-predicted by 40-70%**. Something besides waits costs as much again;
  it is not identified.
- Chunk-1 engines prefill at decode speed, as the code says (`lfm2`, `granite`, Ling).
- K-quant prefill sits at 230-330 tok/s.
- `qwen35` 35B reads 11.7 tok/s here against 19.5 in ADR 0063 (server, other prompt). Not explained.

## 5. The target shape (common to all models)

Legend: `[G]` compute queue, `[C]` host thread, `[W]` host wait, `||` overlapped.

### 5.1 Decode, everything resident

```
once at load: allocate and record ONE command buffer per (model, decode), reading pos and token from a small
              mapped buffer; kept staging and readback buffers; readback memory HOST_CACHED
per token:
  [C] write token id (or embedding row), pos, rope row into the mapped input        (~bytes, no submit)
  [G] one submit:
        for layer in layers:
            norm+quantise x        ── fused, one dispatch
            {q,k,v} matvecs        ── no barrier between independent matvecs
            barrier
            [qk-norm, rope, kv-append] ; attention ; o matvec
            add+norm+quantise      ── fused with the FFN pre-norm
            dense: {gate,up} ; barrier ; silu_mul ; down
            MoE:   router matvec ; route(shader) → ids, weights
                   {gate,up}(slot_of[ids]) ; barrier ; activation ; down(slot_of[ids]) ; combine
        final norm ; head ; top-K(shader)
  [W] one fence wait
  [C] sample from the top-K list                                                    || next token's record
```

No host round trip for routing when every routed expert is on the card: the shader reads a `slot_of[expert]` table and
binds weights by device address (indirect dispatch where the group count depends on the route). This is what
`gpt-oss` (all MXFP4) and `deepseek2` already do.

### 5.2 Decode, some experts missing

The route of layer L depends on layer L-1, so a miss costs one round trip **in that layer only**. The pattern
`qwen4exp` already has is the right one:

```
per layer L:
  [G] dense work, router, route → ids                       ── end of this layer's chain writes a flag
  [C] spin on flag, read ids, split hits / misses
  [C] record + submit layer L+1's prefix                    || [G] layer L hits
  [C] misses on the spin pool, from RAM, into miss_stage    || [G] layer L hits
  [C] set event                                             ── L+1 waits for it, adds miss_stage, continues
```

Rules that make it safe (all hold in `qwen4exp` today):

- Slot table and weight slots never change while any submitted command buffer can read them; placement changes happen
  between tokens or between requests.
- One writer (the job coordinator) to `miss_stage`; a release fence before `vkSetEvent`.
- Never leave the queue idle for more than ~200 us inside a token: record the next layer while this one runs.
- Never read the model file from the decode thread for bookkeeping (on-demand host-cache admission cost 94 to 65-75
  tok/s, `vulkan-engines.md`).

### 5.3 Prefill

```
choose C from scratch budget (as large as fits; MoE: thousands)
for macro chunk of C tokens:                                residual [C, e] stays on the card
  for layer in layers:                                      (layer-major: each weight is read once per macro chunk)
    attention:   [G] q,k,v GEMM in tiles ; append KV for all C rows ; flash attention, causal, per 128-row tile
    recurrent:   [G] projections GEMM ; conv (finite window: parallel over t) ;
                     state update: one thread per independent state row/element, loops over t in order
    dense FFN:   [G] GEMM in tiles
    MoE:         [G] router GEMM ; route ; group rows by expert (shader or [C])
                 [C] copy non-resident experts of THIS layer into staging      || [G] previous layer / residents
                 [G] per expert: gather rows, tiled GEMM up/gate, activation, down, scatter ; combine
  head for the last row only
```

Tile size trades Infinity Cache reuse against occupancy; the rule is that a weight block leaves VRAM once per tile of
activations, not once per token.

**Recurrence does not force chunk 1.** Every recurrent kind here decomposes into many independent chains:

| Kind | Independent chain | Chains |
|---|---|---|
| Mamba2 (`granite`, `nemotron`) | one (inner channel) with its `d_state` vector | 3,072 / 4,096 |
| Gated delta net (`qwen35`, `qwen4`, Bonsai) | one state row per head | heads x inner |
| Kimi delta attention (`bailingmoe3`) | one state row: `S_i *= g; d = (v_i - S_i.k) beta; S_i += d k` | heads x 128 |
| GDP (`nemochonk`) | one state row, three Householder steps in order | 24 x 64 |
| Short convolution (`lfm2`) | no recurrence: a 3-tap window | all |

One thread per chain walking `t` in order keeps the CPU engine's operation order, so no parallel prefix scan (and no
float reordering) is needed. `gdn_chunk` in the `qwen35`/`qwen4` engines is this already.

## 6. Per model

The "Current:" notes in this section describe the engines as analysed on 2026-12-31, before the work items of section 0.

### 6.1 `qwen4exp` (Qwen4-35B-A3B, the daily driver)

Structure: 40 layers = 30 gated delta net + 10 sparse attention (QSA, at most 2,048 cells), 4 hyper-connection streams,
PLE on layer 1, 256 experts top-8 of 512 hidden, Q8_0 dense, Q5_K/Q6_K experts.

Per layer (derived): delta layer ~65 MiB read (qkv+gate 25.5, ssm_out 8.5, hyper-connections ~8.6, router 2, shared 3.2,
8 experts 17.6); attention layer ~61 MiB. Head 540 MB.

**Decode, derived from scratch.** Experts are 24 GB against ~8.7 GiB of slots (3,886 of 10,240 in the running service), so
misses are permanent and the ideal is 5.2: flag, host computes misses in parallel with the card's hits, event. Floor
5.5 ms + miss time on the critical path: a layer's card work is ~0.1 ms, and three missed experts cost ~0.25 ms of CPU
time, so misses set the pace. 11-16 ms per token (63-90 tok/s measured) is what this predicts.

**Comparison: the current engine matches.** One command buffer per layer, one submit per layer without per-layer fence
waits, a flag per layer, misses on a spin pool overlapped with the hits and the next layer's recording, device top-K.
The only structural difference from 5.1 is that routing goes through the host every layer even when all 8 experts hit
(route ids are needed to know that). An on-card `slot_of` check could skip the round trip on all-hit layers, but with a
~38% resident share most layers miss at least one expert: not worth it (estimate).

Decode levers left, all bytes: a higher expert hit rate (slots), fewer bytes per missed expert (quantisation), and the
~40 MiB of dense weights per layer. No restructuring.

**Prefill was not at the target.** (Written before item 3; the text and the table below describe the old 16k limit.
Layer-major now runs up to 131,072, audit M7.) Non-resident experts per pass ~14 GB, so the transfer-bound ceiling is
`C / 0.55 s`:

| Chunk C | Ceiling tok/s |
|---:|---:|
| 512 | ~900 |
| 4,096 | ~7,500 |
| 12,288 | ~22,000 (compute, 14,000, binds first) |

`chunk_rows_for` gives **512 rows at any context above 32k**, and layer-major prefill is off above 16k
(`qwen4.rs`, `layer_major_rows`). The running service uses context 65,536, so it prefills at 512 rows. The measured 65k
prefill (412 tok/s, 697,324 expert misses, 1.5 TiB read) matches: 128 chunks x 40 layers x ~135 misses.
The target is 5.3 at any context: residual (`[C, 8192 f32]`, 400 MB at C = 12,288) on the card, one layer's missing
experts staged once per macro chunk. KV for layer L is complete for the macro chunk before layer L+1 starts, so causality
is unchanged; QSA selection per row already works that way at 16k. No reason for the 16k limit
was recorded; raising it needed only the governor to keep the same headroom free (measured, section 0).

Second-order prefill items: three waited submits per layer per subchunk, five blocking uploads per chunk, and expert
copies on the same compute queue as the GEMMs. A second compute queue for copies is possible (four exist) but **unmeasured**
on RADV.

### 6.2 Dense GQA: `qwen3`

36 layers, Q4_K. Target 5.1: one submit per token. Floor 4.2 ms plus KV.

Current: 4 submit-and-waits per layer (upload hidden, upload rope, run, download hidden) + 3 = **147 per token**; the
hidden state crosses PCIe twice per layer. 147 x ~120 us = 18 ms of the measured 27. Prefill: the same 4L waits per
chunk of 64, 278 tok/s measured.

Diff: keep the hidden state on the card across layers, one command buffer per token (all layers), rope table as one
persistent buffer, head with device top-K. No new kernels. `gpt-oss`'s fast path is the model to copy.

### 6.3 MoE GQA: `qwen2moe`, `qwen3moe`, Mixtral

Current: 7 submit-and-waits per layer + 3 (`qwen2moe` 171, `qwen3moe` 339 per token). Routing is on the card but the ids
come back to the host, which records the expert batch with the right bindings.

- All experts resident (`qwen2moe`, Mixtral): target 5.1, one submit, shader routing with a slot table. Experts need
  buffer device addresses (as in `deepseek2`) instead of per-expert bindings.
- `qwen3moe` (17.6 GB of experts, ~9.6 resident): target 5.2 (flag and event per layer, misses on the CPU from the
  Q4_K/Q6_K CPU kernels, which exist) in place of "upload three tensors per missed expert, then compute on the card". A
  missed expert is ~2.7 MiB: 0.12 ms to upload against ~0.15-0.3 ms to compute on the CPU **while the card works**; the
  CPU path also stops the eviction churn (estimate; which wins needs a measurement).
- Prefill: chunk 64 with host-grouped experts and repeated matvec (K-quants have no prompt GEMM here). Target 5.3 with
  `kquant_matvec_coop`/slot kernels, which `qwen4exp` already has, and chunks of 512-4,096.
- Mixtral: the file on disk does not load on Vulkan (Q2_K, per-expert tensor layout). The CPU engine loads it since 2027-01-02 (S17d-R013). Not worth Vulkan work without a usable file.

### 6.4 `gpt-oss`

24 layers, sink attention, window on every other layer, 32 experts top-4 of 2,880, MXFP4 experts, Q8_0 dense.

With every expert on the card, decode has the target shape (one submit, on-card routing). Gaps:

- Logits were read from uncached mapped memory (~3.1 ms by probe). Fixed: 11.8 to 7.5 ms per token.
- ~2.5 ms more than the floor plus barriers is **not explained**. Candidates: the MXFP4 decode cost per block, the
  gather of three biases, barrier drain over ~800 dispatches. Needs per-dispatch timestamps (only Bonsai records them).
- With the governor on, this card drops to the host-routed path (2L + 3 waits): the pool is short by ~2 GB. Smaller
  scratch, or the flag/event pattern for the missing experts, would avoid the cliff.

Prefill: chunk 64, grouped MXFP4 rows sharing a weight read across up to 8 uses. With 32 experts and top-4, 64 tokens
read all experts (10 GB) for 64 tokens. The target is chunks of 512+ and a tiled GEMM over the decoded MXFP4 block.

### 6.5 Delta-net hybrids: `qwen35`, `qwen35moe`, Bonsai

- **Bonsai** (dense, 2-bit, Hadamard): one submit per token, 12.2 ms floor, 16.2 ms measured, of which ~2.3 ms barrier
  drain (ADR 0047). **At the target shape.** Only fewer barriers or fewer weight bytes (drafting) help.
- **`qwen35` dense (9B):** 3L + A + 3 = ~107 waits per token; `qwen35moe` 5L + A + 3 = ~213. Same fix as 6.2 and 6.3: the
  layer kernels exist; join them into one command buffer, keep the hidden state on the card, route on the card (the 35B
  experts are 9.3 GB and nearly all fit).
- Prefill: chunk 64, 6L + A waits per chunk for the MoE, k-quant GEMM missing (repeated matvec). Target 5.3 with the
  `qwen4exp` chunk kernels (same delta net).

### 6.6 MLA: `deepseek2` / `deepseek32`, `bailingmoe3`

- **V2-Lite:** fast path is one submit per token; ~7 ms measured against 2.7 ms floor + ~1 ms barriers. Host MLA paths
  apply only when the device MLA allocation (1 GiB) or the pool does not fit. Prefill chunk 128 with device MLA is near
  the target shape; its expert work is still grouped matvec.
- **V3.2** (`deepseek32`): 153 GB of experts on a 62 GB machine: disk-bound. ~4.8 GB routed per token; with the hit
  rate the card and page cache can reach, NVMe reads of gigabytes per token mean seconds per token (estimate). Indexer
  selection and attention are on the host, one token at a time. No execution plan changes the order of magnitude.
- **`bailingmoe3`:** (since built as far as one wait per routed layer, S19-R192) every matrix product was its
  own submit-and-wait (~800 per token), with norms, the KDA recurrence, MLA and routing on the host. Target: 5.1 and 5.3 with a KDA scan kernel (5.3 table), the MLA attention `deepseek2`
  already has, and the shared router. Predicted from 55 ms to a few ms per token (estimate); it is a rewrite of the
  engine, for a 4.5 GB model.

### 6.7 Convolution and SSM hybrids: `lfm2`, `granitehybrid`, `nemotron_h_moe`

Current: 1 submit per dense layer, 3 per MoE layer, and **prefill is a loop of single tokens** (T x all of that). Prompt
speed equals decode speed. (Item 6 has since given prefill 64-row pieces, S19-R193.)

Target: 5.1 for decode (one submit; state buffers stay on the card as now); 5.3 for prefill. Missing kernels: the
conv and Mamba2 scan taking a token count `t` (they update state in place for one token), a router and combine over `t`
rows, and row-grouped experts (exist in `pooled.rs`). The attention and RoPE shaders already take `t`.

`granitehybrid` decodes ~20 ms slower than waits plus floor predict: **not explained** (its Mamba scan and the
expert path are the places to time). `nemotron` has no usable file here (Q5_1); evidence would be synthetic.

### 6.8 `gemma4`

30 layers, window 1,024 with a global layer every 6th, 128 experts top-8 of 704, parallel dense MLP and MoE branches.
Target: 5.1/5.3; the two branches are independent after attention (no barrier between them). The KV window is 420 MB,
and the global layers' head width 512 exceeds the attention kernel's 256, so **the real file does not load** (also Q5_1
experts). Blockers first; then the same three changes as 6.7.

### 6.9 `nemochonk` (95B, MoE 512 top-10, three residual streams)

Today: CPU engine, card as a matvec coprocessor: ~141-149 synchronous submits per token, CPU delta rule, CPU attention,
CPU expert misses, 4.8 MB read back. 27 tok/s at 7k, 19 at 65k (ADR 0058).

Target (native device graph, 5.2 shape):

```
per block:
  [G] stream mix (3 x 3, trivial) ; RMS norm
  [G] mixer:  GDP:  q,k,v,beta,alpha,gate matvecs ; conv (history on card) ; delta rule (24 heads x 64 rows) ; o
              attn: q,k,v ; indexer score over all cells ; top-2048 ; attention ; o
  [G] routed chain (independent of this block's mixer: record beside it, no barrier between them)
              router ; top-10 → flag ; latent_down ; experts in slots
  [C] misses from RAM with the MXFP4 CPU kernels → miss_stage → event
  [G] sum ; routed norm ; latent_up ; + shared FFN ; stream write
```

Derived floor: ~4.6 GB dense (7.7 ms) + hits; misses at a 55% hit rate are ~0.42 GB, ~9 ms of DRAM, mostly overlappable
with the mixer and dense work of the same block. So ~12-16 ms per token against 37 ms (estimate, 2-3x). Memory: dense
4.6 GB + GDP state 25 MB + KV (1.3 GB at 64k, f32) leaves a ~6-7 GB expert store as today. **Risk:** 44.6 GiB of experts
exceed the ~40 GiB of RAM free on a desktop, so cold misses can reach the SSD; this bounds the CPU path today too.

Prefill (114 to 79 tok/s measured): 32-token chunks, ~4.5 submits per token. Target 5.3 with experts streamed per layer:
47.9 GB over PCIe per pass = 1.8 s, so `C / 1.8 s`: 4,096-token passes give a ~2,000 tok/s ceiling against 79-114 tok/s
measured today (chunk 32; the store and CPU misses do not re-stream every expert).
The host's RAM must hold (or the SSD supply at 4.6-7 GB/s: 7-10 s per pass) the experts. The user has already ordered
prompt processing on the card first (ADR 0058, open work).

### 6.10 `deepseek4`, `deepseek41`

144 and 217 GiB. The CPU engine with F32 matvecs on the card; each offloaded product costs 3 submits. With 3.5 / 1.8 GB
of routed experts per token on a 62 GB machine, the SSD sets the speed; execution structure is secondary. The only cheap
item is the 3-submit matvec (one kept mapped buffer each way, as `bailing` got). Not worth a native graph.

## 7. Parallelism, locking and memory rules for any new engine path

Constraints found in the code afterwards, which the cost model and targets above leave out, are listed in the
[audit](execution-audit-2027-01-01.md): per-layer prompt scratch, descriptor-bound experts, `pos` as a push constant,
the 1 GiB device-MLA cap and others.

| Concern | Rule |
|---|---|
| Queues | One compute queue runs the token. Copies that must overlap compute need a second compute queue (unmeasured) or CPU writes through ReBAR (slow for large blocks on one thread; `upload_staging` is multi-threaded today) |
| Host waits | Spin up to 2 ms, then block (`Vulkan::wait`). Fewer waits beat faster waits |
| Command buffers | Record decode once per model and reuse (`pos` in a buffer); re-recording 1,000 dispatches costs ~0.5 ms |
| Staging | Kept, mapped, allocated at load. No allocation on the token path |
| Readback | `HOST_CACHED` for anything the host reads; ReBAR only for writes |
| Expert slots | Immutable while any in-flight buffer may read them. Evict between tokens (decode) or after the fence of the phase that used them (prefill) |
| Governor | Resizes between requests only (`try_lock`); adjustment between tokens is open item S19-R159 |
| Recurrent state | Lives on the card; verify windows need a mark/rollback copy (today `qwen4exp` and Bonsai only) |
| CPU threads | Miss kernels on a pinned spin pool; DRAM tops out ~46 GB/s, 8 physical cores reach 95% of it |

## 8. What this analysis did not cover

- No per-dispatch GPU timing: the unexplained residuals (`gpt-oss`, `granite`, V2-Lite) stay open.
- Kernel efficiency (bytes per second reached by each quantised matvec and GEMM) was not measured per kind.
- A second compute queue and overlap of copies are unmeasured. CPU-miss against upload for `qwen3moe` was measured
  later (audit M6); the overlapped form of S19-R196 is not.
- The engine descriptions come from code reads (partly by sub-agents); spot checks confirmed the chunk-size and
  layer-major limits and the logit buffer, not every submit count. The counts mostly explain the measured times of the
  dense engines (section 4); they under-predict the MoE engines and over-predict Ling. The
  [audit](execution-audit-2027-01-01.md) recounted them from the code as it is now.
