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
| `qwen3moe`, `qwen2moe`, `mixtral`, `qwen35moe`, `nemotron_h_moe`, `lfm2moe`, `granitehybrid`, `gemma4`, `bailingmoe3` | built |
| `deepseek2`, `deepseek32`, `gpt-oss` | **not built**: see below. They load everything and warn (S19-R175) |
| dense `qwen3` and `qwen35`, Bonsai | warning: no experts |
| `deepseek4`, `deepseek41` | warning: only F32 matrix products reach the card, quantised experts stay on the CPU |
| `nemochonk` | unchanged: its store is dropped or rebuilt whole (S27-R025), not resized by slot |

**Why `deepseek2` and `gpt-oss` are not built.** Their faster paths pick experts in the shader, without the host
readback the pool sits in. `deepseek2` indexes a table of each expert's buffer address, so a pool has to rebuild the
table after every load and use the readback path whenever an expert is missing; a stale address can lose the device.
`gpt-oss` MXFP4 (the layout of the real 20B file) keeps all experts of a projection in one stacked buffer indexed by
expert id, so shrinking it needs a new slot layout and a way to map ids to slots.

**Real files**, RX 9070 XT, 2026-12-31: three greedy chat turns, the same text as the build before the pool in every
case. Decode in tok/s:

| File | Before | With the pool | Experts on the card |
| --- | --- | --- | --- |
| `qwen3moe` 30B Q4_K_M (18.6 GB) | 8.8 | 13 to 16 | 3,537 of 6,144 (9.6 of 16.7 GB) |
| `qwen35moe` 35B IQ2_M | 11.5 | 19.5 | about 10,000 (9.1 of 9.3 GB) |
| `qwen2moe` Q4_K_M | 33 | 39 | all |
| `granitehybrid` tiny, `lfm2moe` 8B | 26, 75 | the same within run-to-run noise | all |
| `bailingmoe3` tiny | 3.0 | 18 | all |

- `bailing`'s gain is not the pool: each matrix product now runs in one submission with mapped buffers instead of
  three with fresh staging buffers. The pool alone had cost it 10%, because each of those allocations got slower.
- `qwen3moe`'s first request waits 1.7 to 2.6 s for its first token against 0.5 s, loading missing experts.
- With the governor off and every expert loaded, `qwen3moe` decoded at about 12.8 tok/s. Experts are now allocated
  after the other buffers; why that helps was not measured.
- `/v1/vram` on `qwen3moe`: reserves of 6,000 and 9,000 MiB freed 4.5 and 7.6 GB (5.4 and 7.5 GB then free), 1,024
  grew it back, the text was the same each time and the grow reloaded the most used experts.
- `nemotron_h_moe`, `mixtral` and `gemma4` have no real file that starts on Vulkan here: synthetic evidence only.

**Limits.** Adaptive swaps and expert profiles stay `qwen4exp` only. The governor is on by default for pooled engines
and keeps `device.vram_reserve_mib` (1,024 MiB by default) free; `device.vram_governor = false` turns it off.

## Alternatives

Moving `Governor` into `strata-engine` as well: nothing outside the server calls it.

## Invalidation

A pool that is slower than the driver's own placement of a too-large model.
