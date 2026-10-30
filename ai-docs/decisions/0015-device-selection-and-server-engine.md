# 0015: Device selection at start, and the device engine as a server engine

Status: **accepted for plain generation on synthetic files** (spec S19 R068..R074, G5 partial). Real files
and the speed exit of G5 are not done, so the choice is provisional until a real-file run is recorded.

## Context

G3c gave a hybrid engine (`HybridEngine`, layers `0..K` on the device) that is test-only. The server and the CLI only
know `CpuEngine`. G5 needs `--device cpu|gpu|auto` and a way for the server to serve the device engine, without linking
wgpu into the default binary and without a silent change of engine.

## Decisions

1. **The choice is made once, at start, and says why.** `cpu` (default) never probes the GPU. `gpu` starts the device
   engine or refuses to start with one reason. `auto` starts the device engine when every check passes, and otherwise
   the CPU engine with the reason on stderr (S19-R069). Nothing switches engines while the server runs.
2. **The policy is always compiled, the engine is not.** `strata-server/src/device.rs` holds `DeviceKind`, the typed
   `Refusal`s and `choose()`, with no wgpu. `strata-server/src/gpu.rs` (`GpuBackedEngine`) is behind the `gpu` feature
   (`strata-server/gpu`, forwarded by `strata-cli/gpu`). The default `strata-cli` and `strata-server` trees contain no
   wgpu (checked with `cargo tree`). Without the feature, `gpu` and `auto` refuse with "this build has no GPU support".
3. **The decode loop is reused, not rewritten.** The device engine calls the CPU engine's `speculate::decode` with
   `max_draft = 0`, so the stop tokens, the cancel flag, the sampler and the Gumbel switch are the same code. The device
   error travels in a side slot, because the `Decoder` trait returns `ModelError`. `Checkpoint = ()`: with no drafts
   `checkpoint` and `restore` are never called, and `restore` is `unreachable!`, so a misuse is loud.
4. **The mapped file is leaked once per engine.** `HybridEngine<'a>` borrows the `GgufSet`, and the server's `Engine`
   trait needs `'static`. `CpuEngine` solves the same problem with a self-referential `unsafe` block, which needs an
   allowlist entry (S11-R011). The device engine leaks one mapping instead: no `unsafe`, and the server keeps one
   engine per process. Unload and load reuse the leaked mapping and rebuild only the device stack.
5. **Fit rules.** `gpu` needs the whole model on the device (`Split::Refuse`). `auto` takes the largest prefix that fits
   (`Split::Auto`), and falls back when that prefix is empty. Unreadable free VRAM refuses both, because the fit cannot be
   checked; the alternative (try the whole model and rely on the out-of-memory retry) was rejected.
6. **What the device engine refuses.** Speculative decoding, KV formats other than f32, slot files, and any architecture
   other than `qwen3moe`, `qwen2moe` and `mixtral`. Prefix reuse is not refused: it is off, and `cached_tokens` is 0.
   Prefill is not refused: the prompt is fed one token per step and the text does not change.

## Alternatives considered

- A `Box<dyn Engine>` that switches between engines per request. Rejected: the cache, the slots and the counters are
  per engine, and a switch mid-session would change the text users see without a visible reason.
- Making `strata-server` depend on wgpu by default. Rejected: the default binary would link a GPU stack for every user,
  against the S19 rule that the device path is optional.
- Owning the `GgufSet` in a self-referential struct with `unsafe` (the CPU engine's pattern). Rejected for this step:
  it needs a new allowlist entry; the leak costs one mapping per process.

## What would invalidate this

- A real-file run that shows the leaked mapping matters (for example, a server that loads and unloads many models in one
  process). Then the device engine should own its file through the self-referential pattern with an allowlist entry.
- Device prefill (a batched prompt on the device) or speculation on the device. Then the decode loop may need a batched
  `feed` and the refusal in decision 6 changes.
- A GPU stack in the default build that the maintainer wants (then decision 2 changes; the policy code would stay).
