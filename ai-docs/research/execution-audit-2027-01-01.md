# Audit of the execution analysis against the code

2027-01-01, branch `refactor/shared-vk-engine` at `d7681539`. Checks [execution-plans.md](execution-plans.md),
[vulkan-engines.md](vulkan-engines.md) and [../architecture.md](../architecture.md). Sources: GGUF headers of the files on
disk, code reading (partly by sub-agents, the items marked "checked" re-read afterwards), one service journal line.
**Nothing was built, run or measured.** Factual errors in the three documents were corrected in place; everything that
needs code or a measurement is queued below. Paths are under `crates/strata-vulkan/src/` unless they say otherwise.

## What holds

- The byte columns of section 3 (dense and head, routed, all experts, floor) match the headers within a few percent.
- The crate list, crate dependencies (one omission, fixed), kernel counts and module list of `architecture.md` match.
- `qwen4exp` decode has the target shape (one command buffer per layer, flag, misses overlapped), and the chunk table of
  `vulkan-engines.md` matches `chunk_rows_for`.
- The dense and GQA MoE wait counts of section 4 agree with the code as it was before items 4, 5 and ADR 0064.

## Constraints the analysis did not model

| Constraint | Where | Effect on the plan |
|---|---|---|
| Prompt scratch is allocated **per layer** (`ChunkGptScratch`/`ActScratch`, `qwen3` and `qwen35` chunk scratch) | `gptoss.rs:349,475`, `qwen3.rs:89`, `qwen35.rs:389` (checked: `gptoss`, `qwen3`) | 5.3 chunks of 512+ and items 6, 7 need shared scratch first, else VRAM grows as layers x chunk |
| `gpt-oss` experts take 20 bytes per 32 values on the card, 17 in the file | `mx_pool.rs:88` | 11.4 GiB of experts loaded, not 9.5 GiB; the pool does not fit today |
| Pooled experts are bound as descriptors, so a layer cannot be recorded before its ids are known | `pooled.rs`, `hybrid.rs:174` | ADR 0064 step B and "record once" need id-taking kernels with buffer device addresses |
| `pos` is a push constant in rope, KV copy and attention | `qwen3.rs`, `qwen35.rs` | "record once per model" (5.1, section 7) needs it in a buffer |
| Device MLA only when cache, weights and scratch fit 1 GiB | `deepseek2.rs:1022` (checked) | above roughly 11.9k context (computed) V2-Lite decodes on the 28-wait host-attention path |
| The `qwen4exp` fast path needs a full slot pool | `qwen4.rs:4212` | empty slots after a resize fall back to the slower path |
| `qwen4exp` prefill: the delta-net scan walks tokens in order per state row, K-quant experts have no cooperative GEMM | `shaders/gdn_chunk.comp:36` (checked) | 80 TFLOP/s is not the compute rate of the whole pass |
| `nemochonk` must stay bit-identical to the CPU engine (ADR 0057, 0058), and its expert store is on a second logical device | `experts.rs` | item 10 is larger than the graph alone |
| Cooperative GEMMs need 32+ rows and dimensions divisible by 64 | `qwen35.rs:821,862` | small per-expert row groups fall back to repeated matvec |

## Queue

Effects are estimates. "Order" says whether the item moves anything in the work list of `execution-plans.md` section 0.

### Defects and cheap fixes

| ID | Finding | Where | Expected effect | Order |
|---|---|---|---|---|
| P1 | `size_pool` budgets `free - reserve` without adding what the pool already holds; `MxPool` opens with one slot per layer (about 373 MB on `gpt-oss`). The other two sizing paths pass `current` to `settle`. With `vram_budget_mib`, `expert_ceiling(total, 0)` errs the same way. Whether a later resize recovers it was not checked. Checked by reading. | `strata-server/src/vulkan.rs:908-922`, `mx_pool.rs:146` | more `gpt-oss` experts resident | first, with P2 |
| P2 | `gpt-oss` allocates chunk and activation scratch once per layer (about 1.1 GB over 24; layers run one after another). Shared scratch would, by arithmetic, let all experts fit beside the 1 GiB reserve, with about 0.6 GiB to spare | `gptoss.rs:349,475` | one-submit path in the default config: about 71 to 130 tok/s decode, and no expert re-uploads in prefill | **ahead of item 6** |
| P3 | A missed expert is loaded with one submit-and-wait per matrix (three), plus a read and repack from the file | `pooled.rs:183-210` | fewer waits when the pool is short (`qwen3moe` 30B) | ahead of item 8 |
| P4 | Dense decode is three waits (row upload, layers and head, logits copy); the hybrids have the same two extra waits. Bonsai already uses mapped input and output | `qwen3.rs:800`, `seq.rs:432`, `hybrid.rs:160` | about 0.2 ms a token | small, any time |
| P5 | No device top-K outside `qwen4exp`; the whole logit row is copied back and sampled on the host | `vk_engine.rs` | unmeasured | none |
| P6 | A barrier follows every dispatch, independent q/k/v and gate/up products included (they also share one activation scratch). `qwen35moe` decode runs experts one by one with a copy and barrier each | `qwen35.rs:705`, `qwen35.rs:1611-1690` | candidate for the one-submit engines running near 2x their floor (M2) | do M2 first |
| P7 | Stale comments and text: "prefill is a sequential token loop" and "all expert stacks are resident" (`qwen35.rs:4,2539`); "up to 256 MiB" (`qwen4.rs:7349`, the cap is 384); "context <= 16k" (`strata-server/src/vulkan.rs:40`, now 64k). Outside this repo: local-setup's `strata.toml` says auto means 3 CPU experts a layer; on Vulkan it is 0 (`qwen4.rs:2730`, checked) | as listed | none | none |

### Measurements needed

| ID | Question | Probe | Why it matters |
|---|---|---|---|
| M1 | A 32k layer-major `qwen4exp` prefill takes about 17 s; reads (2.7 s), f16 compute (2.3 s) and about 7,700 waits (1 s) explain about 6 s | per-phase host timers and GPU timestamps | the daily driver; may outrank items 6-10 |
| M2 | One-submit engines run well above their floor (`qwen3-4b` 10 ms against about 4.7, `qwen35` 9B 12.8 against 8.5, `qwen2moe` 8.6 ms of card time against 2.6); is 600 GB/s reached by each quantised kernel? | per-dispatch timestamps (only Bonsai has them), bytes per second per kernel kind | the floor column of section 3 assumes one rate for all kinds |
| M3 | How often does `qwen4exp` leave the fast path with a partly empty pool? | counter or log line on the fallback | silent speed loss |
| M4 | What did the `qwen4exp` expert budget drop by for the layer-major headroom? The recorded 7,191 to 6,996 MiB is 195, not 768 | compare the "governed expert budget" and "settled" log lines of both builds | governor headroom claim |
| M5 | After P1/P2, what does `gpt-oss` still lack, if anything? ADR 0063's 9.3 GB resident is not fully explained by the tables plus reserve | log free bytes in `size_pool` | confirms P2 |
| M6 | CPU compute against upload for a missed `qwen3moe` expert (2.7 MiB) | real 30B file | decides item 8 |
| M7 | Layer-major above 64k context, and macro chunks above 12,288 rows (both limits have no reason beyond "largest measured" and a chosen 384 MiB cap) | real `qwen4exp` run | 5.3 "at any context" |
| M8 | Is device MLA's 1 GiB cap needed? No reason is recorded | real V2-Lite at 16k and 32k context | long-context decode |

### Effect on items 6-10 and ADR 0064 step B

| Item | Effect |
|---|---|
| 6 (chunked prefill, hybrids) | No constraint against it found. Needs shared scratch from the start |
| 7 (k-quant prompt GEMM) | Needs the kernel **and** shared scratch before large chunks; more work than listed |
| 8 (CPU misses, `qwen3moe`) | Do P3 and M6 first |
| 9 (`bailingmoe3` graph) | Confirmed: 804 waits a token. The 57 ms measured means 71 us a wait, not the 120 us of the cost model |
| 10 (`nemochonk` graph) | Prompt gain is against 79-114 tok/s measured, not 35, so about 20x at the ceiling rather than 60x; bit identity and the second device raise the effort |
| ADR 0064 step B | Nothing here argues against deferring it |
