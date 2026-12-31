# ADR 0063: one memory budget rule for VRAM and RAM

Status: **part 1 accepted and built; part 2 is a proposal that needs the user's decision.**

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

## Part 2: proposal, not built

Today only `qwen4exp` can give memory back: it has a pool of expert slots. The other Vulkan engines upload the whole
model, fail when it does not fit, and refuse `device.vram_budget_mib`. A shared governor can only do something for them
**at load**.

| Option | What it does | Cost |
| --- | --- | --- |
| A. Admission check (recommended) | Before a load, estimate the device bytes (`device_non_expert_bytes`, expert bytes, KV estimate) and compare with free memory less the reserve. Over it: refuse with the figures (`--device auto` then takes the CPU engine). Honour `vram_budget_mib` the same way. | Small. The estimate errs high (ADR 0056 G1), so it can refuse a model that loads today. |
| B. Per-engine expert pools | Give the other MoE engines a resizable expert pool, so the existing governor drives them. | Large: each engine's kernels read its experts in place. |
| C. Nothing | Keep the reserve a `qwen4exp` setting. | None. |

With A, `governor_tick` stays `qwen4exp` only. S19-R159 (the in-request guard) is independent of all three.

## Alternatives

Moving `Governor` into `strata-engine` as well: nothing outside the server calls it.

## Invalidation

A second engine with a resizable pool (then the stateful governor needs a trait, not only the rules).
