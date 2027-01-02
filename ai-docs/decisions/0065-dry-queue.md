# ADR 0065: removing duplicated code after the engine trait

Status: **accepted** (queue set by the user, 2027-01-01). Progress is marked per item below.

## Context

ADR 0062 and 0063 gave the Vulkan engines one trait and one memory budget rule. A duplicate-block scan (8 normalised
lines, test modules excluded) and spot diffs showed what is still copied. Effort is an estimate. So is any line count:
no trial refactor was made.

## Queue, ascending effort

| # | Item | Effort | Evidence | Status |
| --- | --- | --- | --- | --- |
| 1 | `nemotron` `attn_step` takes an `eps` it discards | trivial | read | done |
| 2 | One copy of the Rust kernels' `exp_ggml` and `sync_all` (`shaders/rust/src/ggml.rs`) | small | stripped disassembly of the 14 affected modules is the same, ignoring ids and order; `q8k.rs` rounds differently and keeps its own | done |
| 3 | One weight role and type list for the engines' `load_mat` (`seq.rs`: `Role`, `load_role`) | small | ten engines; `qwen35` accepts more types and keeps its own role; `qwen4` checks types its own way and is not touched | done |
| 4 | One helper for `dev.pipes.x.as_ref().ok_or_else(..)` (`qwen35::need`, error texts unchanged) | small, many sites | 103 sites; `qwen4` uses another form and is not touched | done |
| 5 | Shared test helpers in `strata-testkit` (`parity::set_of`, `worst_per_value`, `worst_of_row`) | medium-small | `model_bytes` and `cpu_logits` are per architecture and stay | done |
| 6 | `deepseek2`: `step_fast_mla` and `run_token` share `record_post_attention` | medium | synthetic tests reach both paths; real V2-Lite file gives the same figures before and after (prefill rel 4.648e-2, 4 tokens equal) | done |
| 7 | Shared code for `granite`, `nemotron`, `lfm2`, `gemma4` (`hybrid.rs`, `mamba_row.rs`, `row_state.rs`, `seq::Head`; `granite` and `lfm2` share the gated-expert loop, `gemma4` and `nemotron` keep their own) | medium | real `granite` and `lfm2` files give the same figures before and after (prefill rel 1.239e-1 and 3.177e-1, 4 tokens equal); `nemotron` and `gemma4` synthetic only | done |
| 8 | One routed GQA engine for `qwen2moe`, Mixtral, `qwen3` | large | diffs | done 2027-01-02 (`routed_gqa.rs`); same replies on real `qwen3-4b`, `qwen3moe`, `qwen2moe`, Mixtral synthetic |
| 9 | `qwen4.rs` internal repetition (prefix and routed-expert recording, pipelined against plain `run_token`) | large, high risk | scan only, not read | partly (2027-01-02, nine extractions, -101 lines; real Qwen4 replies unchanged) |

Item 7 comes before chunked prefill (execution plans item 6), which targets the same four engines.

## Found on the way, queued as fixes

Not part of the de-duplication: these change behaviour, so the "no functional change" rule does not apply to them. Each
gets its failing test or check first.

| # | Item | Effort | Evidence | Status |
| --- | --- | --- | --- | --- |
| 10 | Session slot estimate of `granite`, `nemotron`, `lfm2` counts recurrent state at 8 bytes per byte (`row_state::slot_estimate`) | small | found by reading | done 2027-01-01 (`bailingmoe3` counted it twice over, fixed too; `tests/engine_contract.rs`) |
| 11 | Prefill logits of the real `lfm2` and `granite` files differ from the CPU engine (rel 3.177e-1 and 1.239e-1, 5-token prompt; greedy tokens agree) | unknown until the cause is found | measured, same before the refactor | closed 2027-01-01, no defect found: the gaps match the CPU engine's own drift under a 2e-7 perturbation, `granite`'s 5-token figure just above its sampled maximum ([lessons](../research/lessons.md)) |

**Run order**, by ascending effort: 10, 11, then 8 and 9. Item 11's place is a guess: its cause has not been looked for.

## Rules

- No functional change: same logits, `/metrics` and slot files.
- One item at a time, each reviewed and committed.
- `mixtral`, `nemotron` and `gemma4` have no real-file run (ADR 0062): their evidence is synthetic parity only.
- Items 6, 8 and 9 get their design written here before code.

## Not queued

The three expert pools (`Experts`, `MxPool`, the `qwen4` cache) manage memory differently. Unifying `build_qwen4`'s
budget sizing with `build_pooled` would change behaviour. The `VkEngine` forwarding macros and `build_*` wrappers leave
little to gain.

## Designs

**Item 6.** `step_fast_mla` records a whole token in one command buffer and `run_token` submits several times per layer;
that difference stays. Both record the same block after attention (`wo`, residual add, norm, then a dense FFN with the
layer's tail, or the router product). That block becomes one method, `record_post_attention`, which says whether the
layer is routed. Each caller keeps its own expert handling.

**Item 7.** New module `strata-vulkan/src/hybrid.rs`. The four engines decode one row at a time and keep their own
`record_block`; what surrounds it is shared. Three steps, each committed:

- **7a, all four:** trait `RoutedRow`. The engine gives `record_block`, `record_head` and `record_routed` (the experts of
  one batch, and the combine with the last). The trait's `run_layers` does the submissions: the first span, then for each
  routed layer the route read-back, the expert batches and the next span (ADR 0064 step A, unchanged). Also one residual
  add and one output head.
- **7b, `granite` and `nemotron`:** the Mamba2 and attention weights, their loading and their recording (the two bodies
  are identical apart from names).
- **7c, `granite`, `nemotron`, `lfm2`:** reset, state read-back and install, and the KV and recurrent byte counts, over a
  per-layer view (attention, recurrent, or stateless). `gemma4`'s state differs and stays.

Not a single engine: the block layouts differ. `lfm2`'s attention (QK norm, NEOX RoPE) and `gemma4`'s stay their own.

**Item 8** (design, 2027-01-01, from diffs of `qwen3.rs`, `qwen2.rs` and `mixtral.rs`; built 2027-01-02). The three have the
same method set and differ in six places. One engine, `RoutedGqaVk`, holds the shared code; each architecture keeps its
public type as a thin constructor that builds a description of the differences.

| Difference | `qwen3`/`qwen3moe` | `qwen2moe` | Mixtral |
|---|---|---|---|
| Q/K/V after projection | RMS QK-norm | optional biases | optional biases |
| RoPE kernel | `rope_neox` | `rope_neox` | `rope_norm` |
| Router renormalises | yes | no | yes |
| Shared expert (sigmoid gate) | none | yes | none |
| Dense FFN variant | yes (`qwen3`) | no | no |
| Tied output | allowed | refused | allowed |

- The description is data and two enums (`QkStep::{Norm, Bias}`, `Ffn::{Dense, Routed { shared }}`), not a trait: the
  differences are tensor names, one optional block and push constants.
- The expert width key and the slot-file kind stay per architecture, so slot files and fingerprints do not change.
- Order: (1) move the scratch struct and `record_attn`, (2) the routed path, (3) the engine struct and `run_chunk`. Each
  step keeps all three public types and is committed alone.
- Check: same bits as before on each engine's synthetic parity, slot and wait-count tests, and the real `qwen3-4b`,
  `qwen3moe` and `qwen2moe` files. The Mixtral file on disk is refused at load, so Mixtral stays synthetic. (Update 2027-01-02: the CPU engine loads that file's per-expert layout since S17d-R013; the Vulkan engine takes it since S17d-R014 and gave a short reply on the card.)

**Item 9, left** (2027-01-02): `layer_prefix` against `layer_chunk_prefix`, `mv_ref` against `mv_chunk_any_at`, the QSA
sparse batch, the `moe_chunk_*` bodies; the three prefix pre-recording sites and the two CPU-miss branches differ in
cleanup or error order. A second pass found no further extraction that is plainly equivalent, so they stay. The two
CPU-miss error paths, which returned with a recording or a submission still held, are fixed.

