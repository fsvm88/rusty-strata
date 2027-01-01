# ADR 0062: Vulkan is the shared engine; one trait for its architectures

Status: **accepted**. The order of work is built (`strata-vulkan/src/vk_engine.rs`,
`strata-vulkan/tests/engine_contract.rs`).

Real files, `main` against this branch, 2026-12-31 on the RX 9070 XT: two greedy chats (48 tokens each) gave the same
text (only `qwen4exp` accepts a VRAM cap; the others ran uncapped) on `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35` (9B and 35B), `gpt-oss`, `deepseek2` (V2-Lite), `granite`, `lfm2`,
`bailingmoe3`, Bonsai (PTQ1_0 and Q2_0) and `qwen4exp` (13.5 GB cap). The only `/metrics` differences in KV, layer and
expert-cache series were the split of decision 8 (`granite` 57.6 to 2.25 MiB of `kv_bytes`, `ling` 20.6 to 1.29, `lfm2`
2.23 to 1.95). On Bonsai and `qwen4exp` a run with MTP drafting (`DraftHead` and `ResidualStream`; `--lookup-draft 4`) and a slot save
and restore also matched, with byte-identical slot files, and so did a `qwen4exp` shrink and grow through `/v1/vram` with the governor on. Not run on a
real file: `nemotron_h_moe`, `mixtral` and `gemma4` (both builds refuse the files here: weight type, missing tensor,
head width), `deepseek4`, `deepseek41` and `deepseek32` (too large to try here).

## Context

Vulkan is the one device engine across all vendors and platforms (user decision, 2026-12-31; ADR 0061). Only an
RX 9070 XT on RADV has been tested.

The architectures have their own engine types with matching method names and no trait. The server holds them in a
15-variant `VulkanModel` enum (`strata-server/src/vulkan.rs`) and repeats a `match` for nearly every operation. A new
model or a new measurement means editing all of them, and there is no place to write one test for every engine.

## Decision

1. `strata-vulkan` defines `VkEngine: Send` (the server keeps it behind a mutex; `Qwen4Vk` uses `RefCell`, so not
   `Sync`). The server holds `Box<dyn VkEngine>` in place of the enum. This replaces one line of ADR 0026, "there is no
   generic device engine; ... the expert tier stay[s] in `vulkan.rs`". Load, unload and locking stay in `vulkan.rs`, and
   `DeviceSeq` stays as it is.
2. The core every engine implements: `step`, `prefill`, `window` (default: a step per token), `prefill_piece`,
   `window_piece`, `finish_prefill` (default: nothing), `reset`, `vocab`, `layer_count`, `kv_usage`,
   `slot_estimate`, `slot_snapshot`, `slot_bytes`, `load_slot`.
3. What only some engines do is a capability: an accessor returning `Option`, with a `&self` and a `&mut self` form
   because callers read through `&self`. Default `None`, so no downcasting.

   | Capability | Engines | Covers |
   | --- | --- | --- |
   | `ExpertTier` | `qwen4exp`, and every MoE engine with a resizable expert pool (ADR 0063): `qwen3`, `qwen2moe`, Mixtral, `qwen35`, `gpt-oss`, `deepseek2`, `gemma4`, `nemotron`, `lfm2`, `granite`, `bailing`; `None` when the model has no pool | routed experts per layer, cache size and resize, slots, preload, route counts, adapt, residency, device memory, expert counters |
   | `HostTier` | `qwen4exp` | host expert cache (enabled, preload), CPU expert pool |
   | `Rollback` | `qwen4exp`, Bonsai | mark, rollback; rewind rows (Bonsai) |
   | `DraftHead` | Bonsai | length, ready, propose |
   | `ResidualStream` | `qwen4exp` | step and prefill with residuals |
   | `DeviceTopK` | `qwen4exp` | `step_top`, `last_row` |

4. Every `VulkanModel::Qwen4` use outside the enum (governor tick, resize, residency, device top-K, `has_residual`) goes
   through a capability. An engine without a rollback point now reports one common error text instead of one per
   architecture. `build_qwen4` stays a concrete constructor, as the other `build_*` do. `mtp_model` is the CPU
   draft model held by the server and is not an engine capability.
5. `SlotEncoder` moves from `strata-server` to `strata-engine` (`device_seq.rs` also builds without the `vulkan`
   feature, so it cannot take it from `strata-vulkan`).
6. **Metrics:** one struct in `strata-engine` (`strata-vulkan` cannot see the server's `StepStats`) with every metric
   any engine has, filled by each engine. A metric an engine does not measure stays `None` and is not rendered, as
   S23-R010 requires. Rendering it as 0 instead would change `/metrics` and S23; it is left out of this refactor.
   Amended with ADR 0063: a pooled engine whose shader-routed path counted nothing reports the expert counters as
   absent, not zero.
7. **No functional change** in the trait steps: the same output and the same `/metrics`. The memory governor's logic is
   out of scope; only the way it reaches the engine changes.
8. **One deliberate exception, in its own commit with an S23 update:** split recurrent-state bytes from attention KV.
   `kv_bytes` of `granite`, `nemotron`, `lfm2` and `bailing` adds recurrent state today, against the "attention KV"
   wording of `StepStats` (`qwen35` counts attention only). After the split the KV figure of those four drops and a
   new figure reports the rest.

## Order of work

1. The trait with its core, the enum kept and forwarding to it.
2. Capabilities, one commit each, removing the matching `Qwen4`/Bonsai arms.
3. `Box<dyn VkEngine>` replaces the enum.
4. One parity, slot and refusal test harness over the trait, replacing the per-engine copies. Built: it replaces the 11
   copies of the refusal test and adds parity, slot and capability checks for every engine. The per-engine parity tests
   (quantised kinds, long prompts, mixer and layer checks) stay. For Bonsai it first checked refusals, KV placement and
   capabilities only: the synthetic folded file gave all-zero device logits. Found 2027-01-01: its Hadamard block was 16,
   and the decode kernels quantise 32-value units inside a block. Such a file is now refused at load, and with block 32
   Bonsai runs the parity and slot checks against the CPU engine.
5. The metrics struct (decision 6). Built: `strata_engine::metrics::EngineMetrics`, returned by `VkEngine::take_metrics`.
   `DeviceSeq` takes it in one `take_metrics` call in place of `take_expert_stats`, `layers_on_device` and `kv_usage`
   (an exception to "`DeviceSeq` stays as it is"). Everything in it is on `/metrics` (S23-R018), as are the governor
   resizes, expert swaps and device top-K steps, which the server reads at the scrape through
   `Engine::device_counters`. No engine reports phase times, so the struct has no field for them.
6. The recurrent-state split (decision 8). Built: the new series is `strata:recurrent_state_bytes{place}` (S23-R018). The
   CPU engine already left recurrent state out of `kv_bytes`, so the two backends now agree. Both report the new series
   for every model with recurrent state, `qwen35`, `qwen35moe`, Bonsai and `qwen4exp` (with its PLE history) included.
   Seen on real files: `qwen4exp` 63.1 MiB, Bonsai 149.6, `qwen35` 9B 50.2, `granite` 55.4.

## Alternatives

- Keep the enum and generate the arms with a macro: less change, but still one list per operation and no shared tests.
- One wide trait with no-op defaults for everything: a missing implementation would then pass silently.

## Invalidation

A second device backend, or an engine that needs several live sequences per model.
