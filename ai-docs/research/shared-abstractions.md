# Shared structs and traits across model engines: proposal

Status: **item 1 is mostly done** (`strata-vulkan/src/seq.rs`: token checks, matrix loading, attention state, the head
of `qwen2`/`qwen3`/`mixtral`/`gptoss`, test `argmax`). Left: `load_mat` (a thin wrapper), `prefill` (belongs with the
trait), and the identical `head` of `lfm2`/`nemotron` (open). Item 2 is decided in
[ADR 0062](../decisions/0062-one-vulkan-engine-trait.md) and built, with the engine side of item 6
(`EngineMetrics`), and the shared rules of item 5 are [ADR 0063](../decisions/0063-one-memory-budget-rule-for-vram-and-ram.md);
the rest is proposal. The text below describes the code before item 1. Survey of 2026-12-31 (codebase-memory index, grep, method-body
hashing). Line counts are approximate and signatures are sketches, not compiled. A picked item gets an ADR before code.

## What already exists

`Engine` (`strata-server/src/engine.rs:372`), `DeviceSeq` (`device_seq.rs:119`), `SeqLm` (`strata-engine/src/seq_lm.rs`),
`Drafter`/`Decoder` (`speculate.rs`), `MatvecOffload` (`offload.rs`), `MoeBlock`/`Dims`/`HasDims` (`moe_lm.rs`).
The main gap is **below `DeviceSeq`**: the Vulkan engines share method names but no trait.

Order: 1, 2, 3, 4, 5, 6. Move 5 up if S19-R159 is next.

## 1. Extract the identical bodies (no design decisions needed)

| Method | Identical copies | Lines each |
| --- | --- | --- |
| `validate_tokens` | 11 engines | 20 |
| `install_state`, `state`, `head` | `qwen2`, `qwen3`, `mixtral`, `gptoss` | 52, 34, 33 |
| `load_mat`, `prefill` | 5 each, mostly `bailing`/`gemma4`/`granite`/`lfm2`/`nemotron` | 8-9 |
| `argmax` (inside `#[cfg(test)]`, so it belongs in testkit) | 12 | 7 |

`load_mat_ex` (11 copies, about 47 lines) is not byte-identical. `qwen2` and `gemma4` differ only in a `base_row`
argument, the allowed-type check (a `Role` enum against a function) and the error text, so one function with those as
parameters should do (only that pair was compared). `weights.rs` already holds `prep_rows`, which it calls.

Risk: low. Guard: the per-engine synthetic parity, slot and refusal tests (GPU, serial).

## 2. A trait for the Vulkan engines

`VulkanModel` (`strata-server/src/vulkan.rs:116-1037`) is a 15-variant enum with about 30 methods, each a `match`, plus
13 near-identical `build_*` functions.

```rust
// strata-vulkan
pub trait VkEngine {
    fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError>;
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), VkError>;
    /// Default: a step per token. Bonsai overrides it (one weight read per window).
    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> { /* loop */ }
    fn window_piece(&self) -> usize { usize::MAX }
    fn reset(&mut self) -> Result<(), VkError>;
    fn sizes(&self) -> Sizes;               // vocab, layers, experts, prefill piece
    fn kv_usage(&self) -> KvUsage;          // strata-engine type; each engine says host or device
    fn slot_estimate(&self) -> usize;
    fn slot_snapshot(&self, ids: &[u32], logits: &[f32]) -> Result<SlotEncoder, VkError>;
    fn load_slot(&mut self, b: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError>;

    // Capabilities: a shared and a mutable accessor each, because callers read through `&self`.
    fn experts(&self) -> Option<&dyn ExpertTier> { None }            // qwen4
    fn experts_mut(&mut self) -> Option<&mut dyn ExpertTier> { None }
    fn rollback(&self) -> Option<&dyn Rollback> { None }             // qwen4, Bonsai (+ rollback_mut)
    fn draft_head(&self) -> Option<&dyn DraftHead> { None }          // Bonsai only (+ draft_head_mut)
    fn residual(&mut self) -> Option<&mut dyn ResidualStream> { None } // qwen4
}

/// The methods the governor and resize code call today.
pub trait ExpertTier {
    fn device_memory(&self) -> Option<(u64 /*free*/, u64 /*budget*/)>;
    fn capacity_bytes(&self) -> u64;
    fn total_bytes(&self) -> u64;
    fn slots(&self) -> (usize /*total*/, usize /*resident*/);
    fn resize_bytes(&mut self, target: u64) -> Result<(u64 /*freed*/, u64 /*added*/), VkError>;
    fn preload_hottest(&self, ranking: &[u64], max: usize) -> Result<usize, VkError>;
    fn finish_prefill(&mut self) -> Result<usize, VkError>;
    // plus route counts, adapt_from_counts, take_expert_stats, host cache, CPU pool
}
```

- `SlotEncoder` is defined in the server and has to move down (to `strata-engine`).
- Removes: most of the ~900 lines of `match`, and the `let VulkanModel::Qwen4(e) = … else` sites in the governor and
  resize paths. 14 of the `window` arms repeat `DeviceSeq`'s default step loop.
- **Changes a prior decision:** ADR 0026 says "There is no generic device engine; load, unload, locking and the expert
  tier stay in `vulkan.rs`". Load, unload and locking would stay there; the calls would go through a trait.
- Payoff for tests: one generic parity/slot/refusal harness instead of per-engine copies (the CPU side has
  `strata-testkit/src/moe_trio.rs`).
- Risk: medium. Mechanical, one virtual call per step, but it touches every engine.

## 3. Submission and execution

`Recorder` and `Vulkan::submit`/`submit_signalled` (`strata-vulkan/src/lib.rs`) are already the shared layer. The five
engine `submit` functions are 3-line wrappers. `offload.rs` (`submit_once`) and `qwen4.rs` (`HeldRecorder`) have their own
lifetime rules and should stay. What is left to share is scratch buffers:

- `struct Work` in `gemma4`, `granite`, `nemotron`, `lfm2` and `deepseek2` all have `x`, `norm`, `att`, `wts`, `down_all`,
  `route_ids`, `router_logits`, `zero`.
- Candidate sub-structs: `MoeBufs { router_logits, probs, route_ids, wts, down_all }`,
  `AttnBufs { qraw, kraw, vraw, qrot, att }` (not `deepseek2`), `MambaBufs { zxbcdt, conv_out, y, yn }` (`granite`,
  `nemotron`).
- Buffer sizes and alias rules differ per engine and were not compared. Do this only after 1, or not at all: the gain is
  modest.

`qwen2`/`qwen3`/`mixtral` could become one generic model over a layer trait: after normalising names, `qwen2` differs from
`qwen3` in 182 of 1,339 lines and from `mixtral` in 113.

## 4. Parameter structs

- Extend `Dims` (today only `mixtral`, `qwen2moe`, `qwen3moe`), or embed it as `hp.dims`. Common: `n_layer`, `n_embd`,
  `n_head`, `n_head_kv`, `head_dim`, `n_vocab`, `eps`.
- Grouped optionals: `Experts { n_expert, n_expert_used, n_ff_exp, n_ff_shexp }`, `Rope { rope_base, n_rot }`,
  `ExpertScale { weights_scale, weights_norm }`, `Indexer { heads, dim, top_k }`, `HyperConn { hc_mult, … }`
  (`deepseek4`/`41`).
- Counterexamples: `gemma4` has no scalar `n_head_kv` and has two head dimensions; `deepseek2` has no `head_dim`;
  `deepseek*` and `nemochonk` have no scalar `n_head_kv`. So `head_dim`/`n_head_kv` may not belong in the common part.
  `qwen4exp`'s hparams were not surveyed.
- Share fields, **not reading**: fallbacks and refusals are per architecture (ADR 0059, `load_golden.rs`).

## 5. Memory governors (VRAM and RAM)

- `Settle` and `Action` (`strata-server/src/vram_governor.rs`) are the same enum: `Shrink(u64) | Grow(u64) | Hold`. Merge
  them into one `Verdict`. `StoreAction` (`Drop`/`Rebuild`/`Hold`) is all-or-nothing and can stay or map onto it.
- `Governor::observe(now, free, others, reserve, room_to_ceiling) -> Action` and
  `StoreGuard::observe(now, free, state) -> StoreAction` take different inputs. A common shape:

```rust
pub struct MemSample { pub now: f64, pub free: Option<u64>, pub reserve: u64 }
pub trait Budget { type State; fn observe(&mut self, s: MemSample, state: Self::State) -> Verdict; }
```

- The acting side is `ExpertTier::resize_bytes` (item 2) and the offload store (`StoreMemory`, drop/rebuild).
- RAM: `HostExpertPolicy` (`qwen4_host_cache.rs:46`) grants on demand rather than ticking; only its `relief` looks like
  `Shrink`. `snapshot_budget` (`device_seq.rs`) is a one-off figure. Leave both, but use one `/proc/meminfo` parser
  (three today: `hardware.rs`, `doctor.rs`, `qwen4_host_cache.rs`), placed in `strata-engine`.
- Crates: `Governor` is in the server and `HostExpertPolicy` in `strata-vulkan`; a shared `Verdict` goes in
  `strata-engine`.
- S19-R159 (governor acting at decode steps and prompt pieces) should shape this. Risk: medium; the pure policies have
  unit tests, the live resize does not.

## 6. Metrics and counters

- Name the tuples: `host_expert_cache_stats() -> (u64,u64,u64,u64)`, Bonsai's `memory() -> (u64,u64,u64)`,
  `device_memory_bytes() -> (u64,u64)`, `take_host_copy() -> (u64,u64,u64)`.
- `ExpertStats` and `OffloadStats` share hit/miss/bytes notions, but `take_expert_stats` drains and `OffloadStats` looks
  cumulative (not traced). `CpuPoolCounts` (`layers`, `routed`, `taken`, `job_ns`) measures something else: leave it.
- `StepStats` stays in the server; engines hand it the named structs above.
- Open inconsistency: `StepStats::kv_device_bytes` is documented as attention KV and `None` for recurrent device engines,
  but `granite`'s `kv_bytes` adds Mamba state and the server reports it. `qwen4`'s counts attention cells and QSA keys.
  Settle the meaning before sharing the signature.
- Keep `None` = not measured (S23-R010) and the `/metrics` names.

## Leave alone

- `DeviceSeq` (its mock drives rollback and damaged-slot tests), `SeqLm`, `Drafter`/`Decoder`, `MatvecOffload`.
- `Slot::encode_<arch>`: thin wrappers over `encode_seq` with a kind byte; low value.
- A loader trait or declarative schema (rejected, ADR 0059). Shader duplication: separate topic.
- All architectures stay (user decision). Most families have synthetic test evidence only.
