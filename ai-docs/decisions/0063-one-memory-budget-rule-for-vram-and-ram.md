# ADR 0063: one memory budget rule for VRAM and RAM

Status: **accepted** (user, 2026-12-31). Part 1 is built; part 2 is being built, engine by engine.

## Context

The same question is asked about two memories: how does what this process holds have to change so that a reserve stays
free for others? Before this ADR it had two identical answer types (`Settle`, `Action`), three `/proc/meminfo` parsers,
and the host expert cache computed its own shortfall. ADR 0056 (the `qwen4exp` VRAM governor) and S27-R025 (the
`nemochonk` store guard) stay as they are.

## Part 1: shared, no behaviour change

- `strata_engine::budget`: `Verdict` (`Shrink(bytes)`, `Grow(bytes)`, `Hold`) and the pure rules `settle`,
  `to_reserve`, `up_to_reserve`, `grow_above_reserve`, `held_by_others`. None knows whether `free` is card or host
  memory. `vram_governor` uses them and keeps the stateful `Governor` and `StoreGuard`.
- The host cache's `relief` is `up_to_reserve` on `MemAvailable`.
- `strata_engine::meminfo`: the one parser. It reads the first number after `Key:`, in kiB. The three old parsers agreed
  on everything the kernel writes; they differed on lines without ` kB` or with trailing text.
- `StoreAction` stays: a store is one allocation, so it has no byte count.

Real file, 2026-12-31: `qwen4exp` gave the same text, slot file and `/v1/vram` shrink and grow figures as `main`.

## Part 2: a resizable expert pool in every MoE engine, a warning for the rest

User's decision: every engine that routes experts keeps them in a resizable pool, so the governor can size it at load and
between requests. An engine that cannot (dense models, and those below) warns when its model looks too big and loads
anyway.

**Why it needs no new kernels.** The engines already read the route ids back before they record the expert work. The
pool sits in that gap: make the routed experts resident, record, submit.

- `strata-vulkan/src/expert_pool.rs`: the bookkeeping, with no device code (LRU by expert, byte budget, batching).
  The engine supplies a loader that fills a slot, reusing the evicted one's buffers where the layout matches.
- A chunk may need more experts than fit. They run in batches, each submitted before the next overwrites a slot; the
  combine step comes last. With everything resident it is one batch, the commands recorded today.
- Misses re-read the model file (through the page cache) and repeat any load-time repacking.
- `qwen4exp` keeps its own cache (`ExpertCache`), which has a host tier the others do not get.
- The server loads an engine's other weights first and then fills the pool from the card's measured free memory less the
  reserve. With room for everything, every expert is resident, as before this change.
- The same kernels run on the same bytes, so the logits are bit-identical at any pool size. The contract test asserts it.

| Engine | Pool |
| --- | --- |
| `qwen3moe`, `qwen2moe`, `mixtral`, `qwen35moe`, `nemotron_h_moe`, `lfm2moe`, `granitehybrid`, `gemma4`, `bailingmoe3`, `deepseek2`, `gpt-oss` | to build, in this order of work: `qwen3moe` first (its real file exceeds the card), then the others, `gpt-oss` last (its MXFP4 path routes on the device) |
| dense `qwen3` and `qwen35`, Bonsai | warning: no experts |
| `deepseek4`, `deepseek41` | warning: only F32 matrix products reach the card, quantised experts stay on the CPU |
| `nemochonk` | unchanged: its store is dropped or rebuilt whole (S27-R025), not resized by slot |

**`qwen3moe`, built.** Real file (30B A3B Q4_K_M, 18.6 GB; 16.7 GB of experts) on the RX 9070 XT, 2026-12-31, three
chat turns of 128 tokens, same text in every arm. The pool held 3,537 of 6,144 experts (9.6 GB). Decode: 8.8 to 8.9
tok/s with the build before the pool, 13 to 16 with it, about 12.8 with the governor off (every expert loaded, now
after the other buffers). The first request's first token took 1.7 to 2.6 s against 0.5 s, the misses. Two runs of each
arm; where the driver put the spilled bytes was not measured.

`nemotron_h_moe`, `mixtral` and `gemma4` have no real file that starts on Vulkan here, so their pools will have
synthetic evidence only.

## Alternatives

Moving `Governor` into `strata-engine` as well: nothing outside the server calls it.

## Invalidation

A pool that is slower than the driver's own placement of a too-large model.
