# Audit of the execution analysis against the code

2027-01-01, branch `refactor/shared-vk-engine` at `d7681539`. Checks [execution-plans.md](execution-plans.md),
[vulkan-engines.md](vulkan-engines.md) and [../architecture.md](../architecture.md). Sources: GGUF headers of the files on
disk, code reading (partly by sub-agents, the items marked "checked" re-read afterwards), one service journal line.
**Nothing was built, run or measured.** Factual errors in the three documents were corrected in place; everything that
needs code or a measurement is queued below. Paths are under `crates/strata-vulkan/src/` unless they say otherwise.

## What holds

Only what is listed here was verified; "Not checked" below is the rest.

- The byte columns of section 3 (dense and head, routed, all experts, floor) match the headers within a few percent.
- The crate list, crate dependencies (one omission, fixed), kernel counts and module list of `architecture.md` match.
- `qwen4exp` decode has the target shape (one command buffer per layer, flag, misses overlapped), and the chunk table of
  `vulkan-engines.md` matches `chunk_rows_for`.
- The dense and GQA MoE wait counts of section 4 agree with the code as it was before items 4, 5 and ADR 0064.

## Not checked

- The per-layer MiB figures of section 6.1.
- The `gemma4` head-width refusal (6.8).
- `nemochonk`'s 141-149 submits a token and 4.8 MB readback (6.9).
- Section 3's KV column was checked by hand from the header keys for `qwen3`, `qwen35` 9B and 35B, `qwen2moe`,
  `qwen3moe`, `qwen4`, Mixtral, `gpt-oss`, DeepSeek V2-Lite and `granite`; not for Bonsai, `lfm2`, Ling, `gemma4`,
  `nemotron` or `nemochonk`.
- The wait counts and most `file:line` references below come from sub-agent code reads; only those marked "checked" were
  read again.

## The engines as they are now

Waits are submit-and-waits, every expert resident, L = layers. Read from the code, not measured.

| Engine | Decode waits a token | Prompt waits | Chunk | Routing | One-submit or fast path needs |
|---|---|---|---:|---|---|
| `qwen3`, `qwen35` dense | 3 | 2 a chunk, +1 a call for logits | 64 | none | - |
| Bonsai | 1 (drafting adds some) | 1 a chunk | 256 | none | - |
| `qwen3moe`, `qwen2moe`, Mixtral, `qwen35moe` | L+3 | L+2 a chunk, +1 | 64 | card, host reads ids | short pool adds waits per extra batch and three per missed expert |
| `gpt-oss` | 1 | 1 a chunk, +3 for the head | 64 | card | every expert resident, all MXFP4; else 2L+3 (51) plus batches |
| `deepseek2` | 1 | 1 a chunk with device MLA, else 1+L | 128 | card | device MLA, every expert resident; else L+1 (28), pool short 54+ |
| `deepseek32` | per token | per token | 1 | host selection and attention | - |
| `lfm2`, `granite`, `nemotron`, `gemma4` | 3 + expert batches of all routed layers | 2 + batches a token | 1 | card, host reads ids | - |
| `bailingmoe3` | 804 on Ling | as decode | 1 | host | - |
| `deepseek4`, `deepseek41` | 3 per offloaded product | as decode | 1 | host (CPU graph) | - |
| `qwen4exp` | 1 submit a layer, no fence wait between | 3 a layer and 512-row subchunk (layer-major) | 512-4096 | card, host reads ids | full slot pool, no CPU expert pool, shape conditions (`qwen4.rs:4212`) |
| `nemochonk` | CPU engine with device matvecs | same | 32 | CPU | - |

Smaller costs the analysis does not carry:

- Ling's MLA runs on the host and copies and rescans the whole key cache of each MLA layer every token, so it grows with
  context (`bailing.rs`).
- V2-Lite's device MLA reads `kv_b` as dequantised f32, about 227 MB a token against about 32 MB in the file.
- `gpt-oss` with a short pool re-uploads at least about 2.2 GB per 64-token prompt chunk (derived), so the shortfall
  costs prompt speed as well as decode.
- `gpt-oss` and `deepseek2` record their one-submit command buffer again every token.
- `gpt-oss` allocates KV at full context for all 24 layers, about 98 MB per 1k cells; section 3's 49 is bytes read.

## Constraints the analysis did not model

| Constraint | Where | Effect on the plan |
|---|---|---|
| Prompt scratch is allocated **per layer** (`ChunkGptScratch`/`ActScratch`, `qwen3` and `qwen35` chunk scratch) | `gptoss.rs:349,475`, `qwen3.rs:89`, `qwen35.rs:389` (checked: `gptoss`, `qwen3`) | 5.3 chunks of 512+ and items 6, 7 need shared scratch first, else VRAM grows as layers x chunk |
| `gpt-oss` experts take 20 bytes per 32 values on the card, 17 in the file | `mx_pool.rs:88` | 11.1 GiB of experts loaded (11,391 MiB), not 9.5 GiB; the pool does not fit today |
| Pooled experts are bound as descriptors, so a layer cannot be recorded before its ids are known | `pooled.rs`, `hybrid.rs:174` | ADR 0064 step B and "record once" need id-taking kernels with buffer device addresses |
| `pos` is a push constant in rope, KV copy and attention | `qwen3.rs`, `qwen35.rs` | "record once per model" (5.1, section 7) needs it in a buffer |
| Device MLA only when cache, weights and scratch fit 1 GiB | `deepseek2.rs:1022` (checked) | above roughly 11.9k context (computed) V2-Lite decodes on the 28-wait host-attention path |
| The `qwen4exp` fast path needs a full slot pool | `qwen4.rs:4212` | empty slots after a resize fall back to the slower path |
| `qwen4exp` prefill: the delta-net scan walks tokens in order per state row, K-quant experts have no cooperative GEMM | `shaders/gdn_chunk.comp:36` (checked) | 80 TFLOP/s is not the compute rate of the whole pass |
| `nemochonk` must stay bit-identical to the CPU engine (ADR 0057, 0058), and its expert store is on a second logical device | `experts.rs` | item 10 is larger than the graph alone |
| Cooperative GEMMs need 32+ rows and dimensions divisible by 64 | `qwen35.rs:821,862` | small per-expert row groups fall back to repeated matvec |

## Queue

**Done 2027-01-01:** P1, P3, P4, P7 and M5. P4 on `qwen3-4b`: 14.11 against 14.22-14.33 ms a token (speed harness, two
alternations against the build without it). M5 on the real `gpt-oss` 20B MXFP4 (4k context, 1,024 MiB reserve, 13.5 GB VRAM cap: `vram_budget_mib = 13824`): experts 11,390 MiB,
free 10,559 MiB before sizing, 355 MiB already in the pool. Before P1 the pool took 9,254 MiB (624 experts, 51.7 tok/s
decode), after it 9,610 MiB (648 experts, 54.4 tok/s), one run each. Still short by about 1,500 MiB (arithmetic:
11,390 - (355 + 10,559 - 1,024)), so **P2's 1.1 GiB alone does not restore the one-submit path at this reserve**; at a
500 MiB reserve it would (computed, not run). The rows below are kept as found.

Effects are estimates. "Order" says whether the item moves anything in the work list of `execution-plans.md` section 0.

### Defects and cheap fixes

| ID | Finding | Where | Expected effect | Order |
|---|---|---|---|---|
| P1 | `size_pool` budgets `free - reserve` without adding what the pool already holds; `MxPool` opens with one slot per layer (about 373 MB on `gpt-oss`). The other two sizing paths pass `current` to `settle`. With `vram_budget_mib`, `expert_ceiling(total, 0)` errs the same way. Whether a later resize recovers it was not checked. Checked by reading. | `strata-server/src/vulkan.rs:908-922`, `mx_pool.rs:146` | up to about one slot a layer more of `gpt-oss` experts | M5 first |
| P2 | `gpt-oss` allocates chunk and activation scratch once per layer (about 1.1 GiB over 24, computed; layers run one after another) | `gptoss.rs:349,475` | frees about 1.1 GiB, and is a prerequisite for larger chunks. **Whether it restores the one-submit path (about 71 to 130 tok/s decode) is open**, see below | ahead of item 6 only if M5 shows it is enough |
| P3 | A missed expert is loaded with one submit-and-wait per matrix (three), plus a read and repack from the file | `pooled.rs:183-210` | fewer waits when the pool is short (`qwen3moe` 30B) | ahead of item 8 |
| P4 | Dense decode is three waits (row upload, layers and head, logits copy); the hybrids have the same two extra waits. Bonsai already uses mapped input and output | `qwen3.rs:800`, `seq.rs:432`, `hybrid.rs:160` | about 0.2 ms a token | small, any time |
| P5 | No device top-K outside `qwen4exp`; the whole logit row is copied back and sampled on the host | `vk_engine.rs` | unmeasured | none |
| P6 | A barrier follows every dispatch, independent q/k/v and gate/up products included (they also share one activation scratch). `qwen35moe` decode runs experts one by one with a copy and barrier each | `qwen35.rs:705`, `qwen35.rs:1611-1690` | candidate for the one-submit engines running near 2x their floor (M2) | do M2 first |
| P7 | Stale comments and text: "prefill is a sequential token loop" and "all expert stacks are resident" (`qwen35.rs:4,2539`); "up to 256 MiB" (`qwen4.rs:7349`, the cap is 384); "context <= 16k" (`strata-server/src/vulkan.rs:40`, now 64k). Outside this repo: local-setup's `strata.toml` says auto means 3 CPU experts a layer; on Vulkan it is 0 (`qwen4.rs:2730`, checked) | as listed | none | none |

P2's open question: the computed table says shared scratch fits every expert with about 0.6 GiB to spare; ADR 0063's
observed residency says about 0.5 GiB would still be missing even with P1. Either way the spare is for a context of about
1.1k cells: at 98 MB of KV per 1k cells it would be gone at roughly 7k.

### Measurements needed

| ID | Question | Probe | Why it matters |
|---|---|---|---|
| M1 | A 32k layer-major `qwen4exp` prefill takes about 17 s; reads (2.7 s), f16 compute (2.3 s) and about 7,700 waits (1 s) explain about 6 s | per-phase host timers and GPU timestamps | the daily driver; may outrank items 6-10 |
| M2 | One-submit engines run well above their floor (`qwen3-4b` 10 ms against about 4.7, `qwen35` 9B 12.8 against 8.5, `qwen2moe` 8.6 ms of card time against 2.6); is 600 GB/s reached by each quantised kernel? | per-dispatch timestamps (only Bonsai has them), bytes per second per kernel kind | the floor column of section 3 assumes one rate for all kinds |
| M3 | How often does `qwen4exp` leave the fast path with a partly empty pool? | counter or log line on the fallback | silent speed loss |
| M4 | What did the `qwen4exp` expert budget drop by for the layer-major headroom? The recorded 7,191 to 6,996 MiB is 195, not 768 | compare the "governed expert budget" and "settled" log lines of both builds | governor headroom claim |
| M5 | **Before P1/P2:** how much does `gpt-oss` lack? ADR 0063 saw 9.3 of 11.4 "GB" resident (apparently thousands of MiB, inferred), so about 2 GiB short, while P1 and P2 together free about 1.5 GiB. The allocation table computed from the code would leave 0.6 GiB spare and does not reproduce the 9.3 | log free bytes in `size_pool` | decides P2's rank |
| M6 | CPU compute against upload for a missed `qwen3moe` expert (2.7 MiB) | real 30B file | decides item 8 |
| M7 | Layer-major above 64k context, and macro chunks above 12,288 rows (both limits have no reason beyond "largest measured" and a chosen 384 MiB cap) | real `qwen4exp` run | 5.3 "at any context" |
| M8 | Is device MLA's 1 GiB cap needed? No reason is recorded | real V2-Lite at 16k and 32k context | long-context decode |

### M1, M3 and M4, measured 2027-01-01

Real `qwen4exp` Q5_K_XL, the service's config and profile, 13.5 GB VRAM cap (`vram_budget_mib = 13824`), temporary host
timers (not committed), one run.

**M1.** A 36,350-token prompt: 26.0 s to the first token, 23.2 s of it in the layer-major loop (macro chunks of 12,288,
12,288 and 11,769 rows, 512-row subchunks).

| Macro chunk | Loop | Host staging experts | Waiting for the card after staging | Other synchronous submits | Recording the experts |
|---|---:|---:|---:|---:|---:|
| 1 (first, colder) | 8.71 s | 5.27 s | 1.78 s | 1.07 s | 0.39 s |
| 2 | 7.79 s | 1.69 s | 4.49 s | 1.10 s | 0.34 s |
| 3 | 6.68 s | 1.22 s | 3.87 s | 1.10 s | 0.33 s |

Uploads of per-chunk inputs and route readbacks are under 0.1 s a chunk. So in a warm chunk about 70% of the time is the
host waiting for the card (waits after staging plus synchronous submits, both including the fence overhead), and the
unexplained part of the old figure is card time, not host work. **Not measured:** which kernels take it; that needs
per-dispatch timestamps (M2's probe applied here).

**M3.** No fallback from the fast path for a partly empty pool: 0 across the load, that prompt, a shrink to a 4,000 MiB
reserve and the grow back to 500, with a short reply after each. A separate run confirmed the fast path was taken (64 of
64 decode tokens). Not tried: other programs taking VRAM while decoding.

**M4.** The load's log line is `budget = free - reserve - prefill reserve - fixed`: 13,689 - 500 - 768 - 6,190 = 6,231
MiB, so the whole 768 MiB headroom comes off. The older pair (7,191 and 6,996) is not reproducible; a difference in
free memory between those two loads would explain it (not checked).

### M6 and P3, measured 2027-01-01

Real `qwen3moe` 30B Q4_K_M, 13.5 GB VRAM cap, 3,582 of the experts resident (9,711 of 16,740 MiB), file in the page
cache, temporary timers (not committed).

| | P3 on (one submission a miss) | P3 off |
|---|---:|---:|
| Decode, 200 tokens, later two runs | 32.9-33.1 tok/s | 29.7-29.8 tok/s |
| Upload per miss (mean over 8,000) | 231-240 us | 544 us |
| Read and repack per miss | 330-717 us | 396 us |

**M6.** One expert on the CPU engine (layer 0 to 47, a different expert each call): 680-790 us. A miss loaded to the card
costs about 560 us warm plus a small share of card compute, so computing misses on the CPU (work item 8) would not be
faster on this host. The read-and-repack figure varies too much between runs to split it further.

### M8, partly measured 2027-01-01: do not raise the cap

Real DeepSeek-Coder-V2-Lite Q4_K_M, 13.5 GB VRAM cap, one run each.

| Context, prompt | Attention | Result |
|---|---|---|
| 16k, 12,712 tokens | host (default cap; the device path needs 1,325 MiB) | first token after 585 s, then 1.7 tok/s |
| 16k, 12,712 tokens | device (cap raised) | `ERROR_DEVICE_LOST`: the compute ring timed out and the driver reset it |
| 32k, 30,020 tokens | host | no reply within 900 s |
| 32k | device (needs 2,425 MiB) | stopped before it could run into the same reset |

The kernel log (`ring comp_1.0.1 timeout`, `Ring comp_1.0.1 reset succeeded`) shows a device-path submission ran past the
driver's limit. **Under the default cap too:** contexts up to about 11.9k use the device path, and the longest
submission of a prompt grew with its position: 0.23, 0.35 and 0.68 s at 1k, 2k and 4k tokens, 1.17 s at 7.5k (about 2 s
extrapolated to 12k; the driver's job timeout is believed to be 2 s, not confirmed for this kernel). Since 2027-01-01
the prompt chunk shrinks with the position (`device_chunk_rows`): longest 0.51 s at 4k and 0.59 s at 7.5k, same reply
text, prompts read 6-12% slower. Not run near 12k. The 1 GiB cap stays.

**Since 2027-01-02** (the user asked for a higher cap): up to 2.5 GiB where the experts still fit beside it, and a
chunk budget of 0.35 s instead of 0.5 (figures in S24-R031).

### P6, second part, done 2027-01-02

Two alternating server runs of three rounds each, the same reply before and after. `qwen35moe` decode: every routed slot
has its own scratch, so the experts of a layer share one activation quantise and four barriers instead of four each:
Qwen3.6-35B IQ2_M 42.7-46.4 to 51.8-58.5 tok/s (mean +23%). `gpt-oss` all-resident decode: gate and up share a barrier,
and their biases one: 124.7-130.6 to 134.4-135.1 tok/s (+5%). The routed GQA engine does the same as `qwen35moe` for a
single token (three alternations): `qwen3moe` 30B 37.5-40.9 to 50.7-53.8 tok/s (+33%), `qwen2moe` 89.1-89.9 to
95.8-99.0 (+9%). Left, not measured, each estimated at 2% or less: the
`qwen35` dense mixer (gates beside convolution), `deepseek2` device MoE, the barrier after a readback copy. Also left, not measured: the per-expert barriers of `granite` and `lfm2`
(`hybrid.rs::gated_experts`).

### P2, done 2027-01-01

`gpt-oss` layers share one chunk and activation scratch; only the KV cache is per layer. Real 20B MXFP4, 13.5 GB VRAM
cap, 4k context, 1,024 MiB reserve: free memory before the pool is sized went from 10,559 to 11,857 MiB, and the pool
from 648-672 to 744 experts (11,034 of 11,390 MiB), with the same reply text. Decode speed unchanged within noise
(three alternations: 40.0-54.5 tok/s before, 53.2-54.9 after). Still 356 MiB short of every expert at this reserve, so
the one-submit path is not back; at 500 MiB it would be (computed, not run).

### M2, measured 2027-01-01

Per-dispatch timestamps (temporary, not committed) over whole submissions, 13.5 GB card, one run each; prefill
submissions are mixed into the averages, and timestamps add overhead.

| Model | GPU time a submission | `kquant_matvec_t` | activation quantise | norms | attention |
|---|---:|---:|---:|---:|---:|
| `qwen3-4b` Q4_K_M | 12.67 ms | 7.89 ms, 253 dispatches | 1.51 ms, 253 | 1.24 ms | 1.27 ms |
| `qwen35` 9B Q4_K_M | 18.03 ms | 13.22 ms, 201 | 1.20 ms, 201 | 1.16 ms | 0.38 ms |

The matvec kernel dominates. Against the file sizes (2.5 and 5.7 GB, as a rough count of the bytes read a token) it moves
about 300 to 400 GB/s, under the 600 the floor column assumes. There is one quantise dispatch per matrix product, so an
input shared by q/k/v or gate/up is quantised again for each. `qwen2moe` submits per layer and was not comparable.

### P6, first part, done 2027-01-01

q, k and v, and the gate and up of each feed-forward, quantise their shared input once and overlap (`qwen3`, `qwen2`,
`mixtral`, `qwen35`; `matvec_rows_shared`, bit-equal to one at a time). Real files, two prebuilt test binaries
alternated, undisturbed runs (some runs of both builds spike by 30-60%, cause not looked for): `qwen3-4b` 9.45-9.56
against 10.07-10.20 ms a token, `qwen35` 9B 12.35-12.57 against 12.70-12.99. CPU parity figures unchanged on both and on
`qwen2moe`. Then the hybrids (`lfm2`, the Mamba engines' attention, routed expert gate and up): `lfm2` 6.28-6.48
against 6.76-6.87 ms a token and `granite` 16.04-16.11 against 17.33-17.45, same prefill figures. `gpt-oss` is MXFP4,
which the shared path does not cover. **Left:** other barriers, and batching the `qwen35moe` decode experts.

### M7, done 2027-01-01

Layer-major prefill now runs up to a 131,072 context, the governor keeping its prompt headroom to match. Macro chunks
stay at 12,288 rows. Real `qwen4exp`, service config and profile, 13.5 GB VRAM cap, a 43,545-token prompt at a 128k
context, time to first token: 66.8 s with layer-major off against 33.4 s with it (one binary; `main` before the change
gave 67.2 and once 97.2 s).

Tried and dropped: 24,576-row macro chunks (768 MiB of residual) took 32.0-32.1 s against 33.7-33.8 s at 12,288 (two
alternations), about 5%; a first unalternated run had suggested 1.9x. At 64k nothing changed (34.3 against 32.7 s).
Final prefill logits of 26,000 tokens are bit-identical at 512-row chunks, 12,288 and 24,576 (32k context); reply texts
differ between the runs because decode follows expert placement. Not measured above 128k.

### Effect on items 6-10 and ADR 0064 step B

| Item | Effect |
|---|---|
| 6 (chunked prefill, hybrids) | No constraint against it found. Needs shared scratch from the start |
| 7 (k-quant prompt GEMM) | Needs the kernel **and** shared scratch before large chunks; more work than listed |
| 8 (CPU misses, `qwen3moe`) | Do P3 and M6 first. Since done; the item is built, off by default and not run on a card (S19-R196) although M6 predicts no gain per expert |
| 9 (`bailingmoe3` graph) | Confirmed: 804 waits a token. The 57 ms measured means 71 us a wait, not the 120 us of the cost model |
| 10 (`nemochonk` graph) | Prompt gain is against 79-114 tok/s measured, not 35, so about 20x at the ceiling rather than 60x; bit identity and the second device raise the effort |
| ADR 0064 step B | Nothing here argues against deferring it |
