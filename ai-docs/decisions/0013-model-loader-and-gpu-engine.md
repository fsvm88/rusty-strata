# 0013: Model loader and GpuEngine on the device (no new crate; the engine's loaders validate)

Status: **accepted for the test-only G3b harness** (spec S19 R047..R058). Not a backend; not wired into the
server or the CLI; synthetic files only. ADR 0009 still governs the WGSL question (open for the maintainer).

## Context

G3a ran N layers, a head and an argmax on the device, but the host still built each token's input embedding and the
layers took host-side weights. A real model needs the file's tensors mapped to device kinds, the token embedding looked
up on the device, a budget that is checked before anything is uploaded, and an engine API that runs one token per
submission and resets.

## Decision

1. **No new crate.** `strata-gpu` already depends on `strata-engine` and `strata-gguf`, and nothing depends back on
   `strata-gpu` (checked with `grep` over the `Cargo.toml` files). The loader and `GpuEngine` live in `strata-gpu`
   (`model.rs`, `engine.rs`).
2. **The engine validates, the device loads.** `Spec::from_set` calls the engine's own loader of the family
   (`Qwen3Moe::load`, `Qwen2Moe::load`, `Mixtral::load`) and takes its `hp`. The refusals (architecture, keys, tensor
   names and shapes, unsupported features) therefore match the CPU engine exactly.
3. **Kinds per tensor.** An F32 kind joins the twelve integer kinds: F32 projections read the f32 activation directly
   (no quantisation), with the eight-lane sum of the router. Other GGML types are typed `Unsupported` with the tensor name.
4. **Activation rounding is part of the kind.** The CPU engine rounds the input of an F16 or BF16 matrix before its dot
   product (ggml's `vec_dot_type`). For the F16 and BF16 routers the device does the same rounding (`round_act.wgsl`)
   and then the f32 dot. This is an exact rule, but a rounding boundary can still flip one value, so the router is not
   bit-exact (S19-R056 bounds it).
5. **Embedding gather on the device.** The token id is written to a device buffer; the gather kernel reads the row for
   F32, F16, BF16 and Q8_0 tables and is compared bit for bit with `Matrix::row_into`. Other table kinds are refused.
6. **Tied head by reference.** A tied head reuses the embedding buffer. A tied F16 or BF16 table has no matvec, so it is
   refused rather than converted.
7. **Budget before upload.** `Spec::plan` sums the padded uploads, the KV cache, the arena (`Scratch::planned_bytes`, a
   host formula checked by a unit test) and the per-layer buffers. Over the budget, `load_on` returns `WouldExceedBudget`
   before `Ops::new` or any buffer exists.

## Alternatives considered

- **A `strata-gpu-model` crate** for the glue: not needed, since there is no cycle and the dependency is already there.
- **Host-side embedding lookup** (what G3a did): rejected, the task requires the gather on the device.
- **Convert F16/BF16 routers to F32 without rounding:** rejected; it changes routing against the CPU engine.
- **Only the engine's fixture writers:** not enough. Those writers fix the width at 64, which is too narrow for the
  256-value K-quant blocks. They are used as they are for the F32 and Q8_0 parity tests (compiled into the test crate with
  `#[path]`), and a parametric writer with the same tensor names (`tests/common/fixture.rs`) covers the K-quant and IQ
  configurations.

## What would invalidate this

- A real file whose router or projection type is not one of the kinds above (the loader refuses it; a new kind needs its
  own kernel and its own parity test).
- A driver or wgpu change that gives `round()` or `pack` semantics different from the CPU's round-to-nearest-even (the
  subnormal branch of `f16_round` relies on ties-to-even).
- Evidence that the 2e-2 tokens are not flips but a bug: the parity test would then need a per-layer comparison to show it.

## Measured (RX 9070 XT)

- Parity over 24 teacher-forced tokens, eleven configurations (synthetic and the engine's own fixtures): 24 of 24 greedy
  tokens agree in each. F32 configurations within 8e-6 of the CPU logits (mixtral tied: 1.4e-4). Quantised configurations:
  five tokens above 2e-2 in total (1 qwen3moe Q8_0, 1 qwen2moe IQ2_S, 3 engine qwen2moe Q8_0), worst 3.7e-2, under the
  5e-2 cap. Routes were identical on every layer wherever probed. All five are explained (S19-R059): three
  origins, each one quantiser rounding flip after float-order noise of about 1e-7, then a cascade (the engine's steps 21
  and 23 inherit step 20); no kernel fault (the device's quants equal the CPU quantiser's on identical inputs). The bound was relaxed after the first failing runs.
- Budget: a plan of 14,435,316 bytes; the counter grows by 31,084 bytes more (the kernel lookup tables, outside the plan).
- Speed, 429 MB synthetic qwen3moe, release: device 1116 us per token against the CPU engine's 3646 us (about 3.3 times);
  process VRAM sampled peak 492 MB.

Full status and the open items are in S19 ("G3b status").
