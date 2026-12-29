# `qwen35moe` on the native Vulkan engine (queue item 3)

Status: **V0-V4 done 2026-12-29 (synthetic files; V4 slots and server wiring included) plus Q8_0/F32 cooperative prompt GEMMs; V5 MTP is documented open (no synthetic full nextn block or CPU draft reference), K-quant cooperative GEMMs, expert cache and real-file parity/speed remain open.** This is the plan for item 3 of
`research/vulkan-port-queue.md`. V0 extracted the device-free matrix loader (`crates/strata-vulkan/src/weights.rs`:
`round_mode`/`row_bytes`/`quant_kind_of`/`mat_geom`/`prep_rows`/`PreparedMat`/`WKind`, shared with `qwen4.rs`) and
added unit tests over the synthetic `Cfg35` file (`weights::tests::synthetic_qwen35_*`) for Q8_0 aligned rows, F32
router, BF16 `ssm_alpha` dequantisation, Q5_K/Q6_K expert rows with the word pad, shared IQ4_XS/IQ4_NL kinds, and
refusals (missing tensor, wrong first dim, non-whole block columns, wrong expert count, an expert index outside the
count, rows past the tensor, and F16 router retained with round mode for the V1 policy refusal). V1 added the
`Q35Role::{Matrix,Half,Router}` type policy (`q35_prep_rows`: supported matrix kinds, 16-bit only `ssm_alpha`/`ssm_beta`,
F32-only router; tests pass/refuse F16/BF16/Q8_0 routers, F32 half, IQ2_S projections naming tensor and type) and the
first mixer layer `src/qwen35.rs` (`#[cfg(test)]` module for now): `Qwen35MixerLayer` loads `attn_norm`, the gated
delta-net (`attn_qkv`, `attn_gate`, `ssm_alpha/beta`, `ssm_out`, `ssm_conv1d`, `ssm_dt.bias`, `ssm_a`, `ssm_norm`,
conv/recurrent state) or gated attention (`attn_q/k/v/output`, Q/K norms, IMRoPE sections, f32 KV), runs
`rmsnorm -> projections/convolution/gdn_gate -> output projection -> residual add` on Vulkan (`matvec_f32_t` with
`round_act` for BF16/F16 weights, `delta_gates`, `delta_conv`, `gdn_gate`, `attn_split`, `rope_neox`, `copy_rows`,
`attention_prompt`, `sigmoid_gate`, `add`), resets state, and compares against the CPU `Qwen35Moe::forward_layers`
trace `attn_residual-{il}` over three tokens on `Cfg35` (`mix=F32`, `state=128`, `groups=2`, `nv=2`, BF16 half; attention
with `sections=[8,4,4,0]`): worst relative error **2.62e-6** (delta, layer 0) and **1.55e-6** (attention, layer 1),
and reset reproduces token 0. V1 supports F32/F16/BF16 projections only (a quantised projection is refused with the
tensor name and `V1`), and the delta kernel requires `ssm.state_size` 128; quantised projections/`ssm_*` and FFN are
V2+. Module and type policy are `#[cfg(test)]` until the engine wiring in V3. V2 added the FFN of the layer (F32/F16/BF16
weights, test-only): `Qwen35Layer` loads `post_attention_norm`, the dense `ffn_gate/up/down` weights or the MoE
`ffn_gate_inp` F32 router, shared expert (`ffn_gate/up/down_shexp` and its `ffn_gate_inp_shexp` scalar vector) and all
`n_expert` resident routed gate/up/down stacks, and runs post-norm -> router matvec + `route_fast` (softmax/top-k/normalise)
-> host readback of the selected ids (2 submissions per MoE token for now) -> shared SwiGLU + sigmoid gate scalar ->
each selected expert's gate/up/SwiGLU/down -> `moe_combine` -> residual add, or the dense gate/up/SwiGLU/down path.
Synthetic `Cfg35` full-layer tests against CPU `l_out-{il}` over 3 tokens pass: MoE delta layer 0 worst **2.62e-6**,
MoE attention layer 1 **1.55e-6**, dense FFN layer **2.62e-6**; at V2 a F16 router and a Q8_0 expert were refused by
the layer load (V3a adds Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL; IQ2_S and other kinds without a Vulkan kernel remain
refused), and reset reproduces token 0. `cargo test -p strata-vulkan --lib` **45 passed**; clippy lib and all-targets
clean at V2. V3a made `src/qwen35.rs` a non-test module with the shared `Pipes`/`Dev` (one `Vulkan` device for all
layers), a public `Qwen35Vk` (`lib.rs` re-export) with `open`, `step`, `prefill`, `reset`, `positions`, CPU
embedding-row lookup (any GGUF row type via `Qwen35Moe::embed`) + device `output_norm`/`output.weight` head, and
quantised matrices: Q8_0 (`quant_q8_0` + `matvec_q8_0_exact`) and Q4_K/Q5_K/Q6_K/IQ4_XS (`quant_q8_k` +
`kquant_matvec`) plus IQ4_NL (`quant_q8_0` + `kquant_matvec`, kinds 0..4). At V3a `prefill` was a sequential token
loop (V3b below replaces it); expert stacks are resident, with no placement/cache. Tests on `Cfg35`
(`state=128`, `groups=2`, `nv=2`, BF16 half, 4 layers alternating delta/attention, greedy decode of 4 tokens against
CPU `Qwen35Moe::forward`): whole model F32 worst rel **2.77e-5** (all 4 greedy tokens top-1 equal), dense F32 **5.54e-6**,
mixed quantised (mix Q6_K, experts IQ4_XS/Q4_K, shared Q5_K/IQ4_NL, head Q8_0) **0e0**; prefill API (Q8_0 mix,
Q5_K/Q6_K experts, IQ4_XS/IQ4_NL shared, IMRoPE sections) matches CPU `forward_batch`: **1.31e-6** prefill, **2.86e-6**
on the next token after continuation; reset reproduces token 0; bad token/context/empty-prefill and unsupported kind/
router refusals pass. `cargo test -p strata-vulkan --lib` **50 passed**; clippy lib (panic policy) and all-targets clean.
V3b adds the batched T-row chunk path (64-token `CHUNK35` chunks) to `Qwen35Vk::prefill` and
`Qwen35Layer::forward_chunk`: one `matvec_rows` handles F32/F16/BF16 rounding, Q8_0 (exact grid fixed to
`ceil(rows/64) x T x 1`) and k-quant/Q8_0 activation quantisation across T rows (`kquant_matvec_t`); RMS norm/add/SwiGLU/
sigmoid gate fold T rows; delta-net runs the existing T-token kernels (`delta_gates`, `delta_conv`, `gdn_gate`); gated
attention runs T-token `attn_split`, Q/K row norms, per-position `rope_neox` tables, `copy_rows` and `attention_prompt`;
dense FFN and the MoE shared expert are batched; routed experts are grouped by expert id on the host after one
`route_t` id readback per layer per chunk, gathered with `rows::gather_scatter`, run through batched gate/up/SwiGLU/down
and scattered into `down_all`, then `moe_combine_t` and the residual add. Also fixed the single-token shared-expert
width to `hp.n_ff_shexp` (was `max(n_ff_exp, n_ff_shexp)` when the two differ). Evidence: existing 3-token quantised
prefill test now exercises the chunk path (**1.61e-6** prefill, **2.86e-6** continuation); dense prefill **4.44e-6**;
66-token multi-chunk quantised prefill (Q8_0 mix, Q5_K/Q6_K experts, IQ4_XS/IQ4_NL shared, IMRoPE) vs CPU
`forward_batch` **8.08e-6 prefill** (top-1 equal), and the device chunk path vs the device token path **1.07e-6** on
prefill logits / **0e0** on the next token; the next token's CPU logit drift after 66 quantised tokens is 2.81e-2 with
the greedy token still equal. `cargo test -p strata-vulkan --lib` **52 passed**; clippy lib (panic policy) and
all-targets clean. Cooperative prompt GEMMs are now wired for Q8_0 and F32/BF16 matrices on production widths
(`n_embd >= 1024`, `rows >= 32`, rows/cols multiples of 64): `quant_f16` converts the chunk Q8_0 activation once,
`gemm_q8_0_coop` and `gemm_f32_coop` run the matrix-core tiles, and chunk scratch is padded to `PAD_ROWS = 128` rows for
the partial-tile stores; K-quant dense and expert projections still use the exact `kquant_matvec_t`/`matvec_q8_0_exact`
paths. Evidence: a direct 32x1024-by-64 Q8_0 cooperative matvec matches the exact device path to **2.11e-4** relative;
a 32-token synthetic e=1024 dense F32 model prefill (all-Attention layers) gives cooperative vs exact **1.20e-2**
relative with the same greedy top-1 (f16 rounding of weights/activations), while the exact path matches CPU. Speed is
**not measured** (no real qwen35moe file here; the synthetic fixture is not a meaningful throughput benchmark, and the
~10 s 3x rule will apply once a real file is available). A device-resident layer-to-layer chunk chain is not built
(yet); layers still round-trip the residual chunk through the host, and all experts are resident. V5 MTP stays **open**:
the synthetic `Cfg35 { nextn: true }` fixture carries only the `nextn.*` tensors (no full `blk.n_layer` attention/FFN
block) and the CPU `Qwen35Moe` reference does not run the nextn block or expose a draft head, so there is no CPU parity
target; a test `synthetic_qwen35_nextn_block_is_ignored_until_a_draft_head_is_built` checks the trunk still loads its 4
layers and matches CPU with the block present. The HIP `model35/mtp.rs` head is the reference if a real file/full
synthetic block is supplied later. Full `scripts/ci.sh` after the cooperative GEMM pass is green (**535 s, 2,836 default
passed (194 skipped), 1,042 device passed (8 skipped), 760/780 requirements**; qwen35 lib 56 passed).
V4 adds sequence state, slots and server wiring: `Qwen35Vk::{state, install_state, slot_bytes, load_slot}` encode the
delta conv/recurrent states and first `pos` f32 KV cells through `Slot::encode_qwen35`/`Slot::into_qwen35` (a CPU slot
in f16/int8/q4 is decoded to f32; foreign/damaged/wrong-shape states are refused). The server's `VulkanModel` has a
`Qwen35` arm: `Arch::Qwen35Moe` and dense non-folded `Arch::Qwen35` open on `Qwen35Vk` (folded dense qwen35 stays on
`VkBonsai`), f32 KV only (other `--kv` refused), `device_select` accepts the architecture, lazy load, slot
save/restore/resave, repeat-prompt session reuse, lookup-draft snapshot rollback (`device_mark` false, slot snapshots)
and typed context-overflow mapping work. `--mtp`, the qwen4-only expert/profile/cache options and `/v1/vram` stay
refused for qwen35. Evidence: `qwen35` lib test slot round trip restores next-token logits **0e0**, device state vs CPU
next token **2.86e-6**, CPU slot installed on device next token **2.86e-6**; server tests `tests/vulkan_qwen35.rs`
**7 passed** (synthetic `qwen35moe` and dense `qwen35` greedy tokens equal CPU, typed context overflow, lazy load, slot
save/restore/resave, repeated-prompt reuse, lookup drafts keep text), `device_select` 29 passed, qwen35 lib **53
passed**, clippy lib panic-policy clean; full `scripts/ci.sh` green after V4 (**517 s, 2,833 default passed (194 skipped), 1,042 device passed (8 skipped), 760/780 requirements**). Earlier full `scripts/ci.sh` was green
after V3a (538 s, 2,829 default tests passed, 194 skipped, 1,034 device tests passed, 8 skipped, 760/780 requirements)
and after V3b (541 s, 2,831 default tests passed, 194 skipped, 1,034 device tests passed, 8 skipped, 760/780
requirements). Real `qwen35moe` files are gone from
this machine (see the queue's model note), so the gate is synthetic fixtures against the CPU engine
(`strata_engine::model::Qwen35Moe`) plus the existing fixture builders in `strata_testkit::device::qwen35`; a real-file
speed/reply run is open until a file is supplied.

## What the architecture needs

The CPU reference is `strata_engine::model::Qwen35Moe` (`Hparams`, `Layer`, `Mixer`, `LayerFfn`). Shared-machinery
evidence against llama.cpp is in `specs/S04-qwen4exp-forward.md` (the real Qwen3.6-35B-A3B IQ2_M file was checked
before the cleanup; it is not here now). Per `S04` the differences from `qwen4exp` are:

- one `n_embd` residual stream (no hyper-connections, no PLE, no indexer/QSA);
- plain `attn_norm` / `post_attention_norm` and `output_norm` RMS norms;
- alternating gated delta-net (SiLU output gate, not qwen4exp's sigmoid) and gated attention (`attn_qkv_gate`,
  doubled Q/gate, Q/K RMS norm, IMRoPE sections, output gate) by `full_attention_interval`;
- an ordinary MoE FFN (`ffn_gate_inp` router, F32 on the real pack; `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`
  routed experts; `ffn_gate_inp_shexp` sigmoid-gated shared expert `ffn_gate_shexp`/`ffn_up_shexp`/
  `ffn_down_shexp`) or a dense SwiGLU FFN for the `qwen35` sibling;
- optional next-token (`nextn`) block / MTP if the file carries one (the CPU model has `nextn_predict_layers`; the
  HIP engine has `model35/mtp.rs`; the wgpu engine does not arm MTP on qwen35moe);
- weight kinds seen in the real pack: quantised projections/experts/shared experts (Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL/
  Q8_0), F16/BF16 `ssm_alpha`/`ssm_beta` (loaded as f32 on the CPU), F32 router and norms, F32 or quantised
  `output.weight`. The synthetic builder (`Cfg35`) writes the same shapes at width 256 and supports F32/BF16/F16
  refusal cases, IMRoPE sections, and the dense/non-dense switch.

## What already exists to reuse

- **`strata-vulkan` Bonsai engine (`src/engine.rs`)**: the dense Ternary Bonsai `qwen35` engine already has the
  mixer side of `qwen35`: gated delta-net and gated attention kernels (`gdn*`, `delta_*`, `attn_*`, `attention_*`,
  `kv_store_*`, `rope_neox*`, `rmsnorm`, `hadamard*`), chunked prefill (`CHUNK = 256`), f32/f16/int8/q4_0/k8v4 KV,
  recurrent state, slots, rewind windows and an MTP head (`engine/mtp.rs`). It refuses MoE (`hp.n_expert != 0` in
  `VkBonsai::load`) and only accepts `PTQ1_0`/`PQ2X` packed weights; its Hadamard-folded path is not used by
  non-folded `qwen35moe`.
- **`strata-vulkan` Qwen4 engine (`src/qwen4.rs`)**: production decode/prefill kernels for Q8_0 and k-quant dense
  matrices (`matvec_q8_0_*`, `kquant_matvec*`, `gemm_q8_0_*`, `kquant_matvec_coop`), activation quantisation
  (`quant_q8_0_fast`, `quant_q8_k_fast`), router (`route_fast`, 256 experts / top-k <= 8 with CPU order),
  shared-expert SwiGLU and combine (`moe::moe_combine`, `swiglu_quant_k_exp`, `silu_mul_q8`) and slot-indexed
  MoE/expert-store machinery (`ExpertCache`, `experts::Store` is the separate MXFP4 NemoChonk store). The
  Qwen4-specific HC/PLE/QSA layers and `matvec_q8_0_up_gate` do not apply.
- **Structural references**: `strata-gpu/src/engine35.rs` + `layer35.rs` + `delta.rs` + `gattn.rs` +
  `moe_block.rs` (device layer split, ordering, state); `strata-hip/src/model35.rs` (bit-exact device orders,
  expert placement/chunk paths, MTP); `strata-engine/src/model.rs` (the CPU reference and its exact arithmetic).
- **Tests/fixtures**: `strata_testkit::device::qwen35::{Cfg35, write}` builds tiny 4-layer alternating files with
  configurable kinds, router/projection refusal cases, IMRoPE sections and `nextn`; `strata-engine/tests/
  qwen35moe_*` and `strata-testkit/src/device/qwen35.rs` hold the CPU/synthetic expectations. `tests/qwen35_synth`
  style fixtures can be driven through `Qwen35Moe::load` without a real file.

## Proposed slices (docs/tests before each code slice)

1. **V0 — shared weight loading and exact kernels.** Extract/share the Qwen4 loader helpers for Q8_0 and k-quant
   row packing (and BF16/F16 `ssm_alpha`/`ssm_beta` conversion to f32) in a device-free module, with unit tests for
   shapes, padding, refusals (wrong dims/type, router F16/BF16/quantised refused) and the synthetic `Cfg35` file.
   Keep the arithmetic exact to the CPU/HIP orders; reuse `kquant_items.glsl` for the k-quant kernels.
2. **V1 — one `Layer35` and token decode without MoE.** Load `attn_norm`/`post_attention_norm`, a delta-net or gated
   attention mixer (Q/K norm, IMRoPE sections, gated output), state (conv history, recurrent state, KV), and the
   residual; a tiny synthetic parity test binds every mixer op against the CPU layer (or the CPU `forward_layers`
   for a two-token sequence). The Bonsai engine's delta/attention kernels are the starting points; the differences
   are SiLU vs sigmoid out-gate and the plain residual/norm order.
3. **V2 — MoE FFN (and dense SwiGLU).** Add F32 router matvec, softmax/top-k/normalisation with the CPU order
   (`route_fast` for <=256 experts/top-k<=8; general path otherwise), shared-expert sigmoid gate and SwiGLU,
   routed gate/up/down with the Q8_0/k-quant matvecs, and combine; synthetic parity for one MoE layer, then four
   layers alternating delta/attention. Dense `ffn_gate/up/down` uses the same dense matvec path.
4. **V3 — whole-model token decode and chunked prefill.** Embedding/output head and device stack; chunk path for
   `T > 1` (delta/attention batched rows, routed expert rows as in the CPU/HIP chunk order, cooperative prompt
   GEMMs where measured); parity CPU vs device on the synthetic fixture for greedy tokens and a chunk.
   **V3a (done):** one shared `Vulkan` device and pipeline set for all layers, a public `Qwen35Vk`
   (`open`, `step`, `prefill`, `reset`, `positions`), CPU embedding-row lookup (any GGUF row type) + `output_norm`
   + `output.weight` head on the device, and quantised matrix support for Q8_0 and Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL with
   the existing Q8_0/Q8_K activation quantisers and exact/k-quant matvecs (rust-gpu quantisers, GLSL integer-dot
   matvecs per ADR 0061). At V3a `prefill` was a sequential token loop; tests cover whole-model decode on synthetic
   `Cfg35` against CPU `Qwen35Moe` (F32 and a mixed quantised fixture exercising Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS,
   IQ4_NL + the head), prefill continuation and reset, refusals.
   **V3b (done):** `prefill` splits input into up to `CHUNK35 = 64` token chunks and each layer runs a batched
   T-row path: multi-row F32/Q8_0/k-quant projections with one activation quantisation per input, `rmsnorm`/`add`/
   `silu_mul`/`sigmoid_gate` folded over T, the delta kernels at T tokens (`delta_gates`, `delta_conv`, `gdn_gate`),
   attention at T tokens (`attn_split`, Q/K row norms, `rope_neox` per-position tables, `copy_rows`,
   `attention_prompt`), dense SwiGLU, and MoE: `route_t` for all tokens, shared expert batched, routed experts grouped
   by expert id with `rows::gather_scatter` and batched multi-row gate/up/SwiGLU/down, then `moe_combine_t` (one
   route-id readback per layer per chunk). Tests: existing prefill + a 66-token multi-chunk synthetic prefill against
   CPU `forward_batch`, continuation and reset. Cooperative Q8_0/F32 prompt GEMMs were added after V4 (see the status
   paragraph; measured on synthetic e=1024 only, K-quant coop and real-file speed unmeasured). The device-resident
   layer-to-layer chunk chain remains open (layers currently round-trip the residual chunk through the host).
5. **V4 — sequence state, slots, and server/CLI wiring.** Done for synthetic files 2026-12-29:
   `Qwen35Vk::state`/`install_state`/`slot_bytes`/`load_slot` use the CPU `SeqState` and `Slot::encode_qwen35` /
   `into_qwen35` layouts for delta conv/recurrent state and f32 KV cells; the server's `VulkanModel::Qwen35` arm runs
   `Arch::Qwen35Moe` and non-folded dense `Arch::Qwen35` (folded dense qwen35 stays Bonsai), with lazy load, slots,
   session reuse, lookup-draft snapshots and `device_select` checks (`tests/vulkan_qwen35.rs`,
   `tests/device_select.rs`). Expert placement/cache for a real file remains open (all experts are resident; the
   synthetic test files are small; a real file would need the Qwen4 store or a resident path once a file exists), as
   does device-mark rewind (lookup drafts use slot snapshots here).
6. **V5 — MTP (if the file carries `nextn`).** Open 2026-12-29: the synthetic `Cfg35 { nextn: true }` fixture carries
   only `nextn.*` tensors and no full MTP block, and the CPU `Qwen35Moe` reference ignores nextn/no draft head, so there
   is no CPU parity oracle; the trunk-with-nextn load/equal-logits test is present, and a real/full file plus the HIP
   `model35/mtp.rs` reference are needed before wiring the head.

## Queue item 8 (`Vulkan-Qwen35Dense`) closure

Queue item 8's scope (non-folded dense `qwen35`) was implemented by V4 through `Qwen35Vk` instead of generalising
`VkBonsai`; folded Bonsai stays on `VkBonsai`. Dense synthetic evidence in the tree: qwen35 lib dense tests
(`synthetic_qwen35_whole_model_dense_f32_decode_matches_cpu` **5.543e-6**, `synthetic_qwen35_dense_prefill_matches_cpu`
**4.44e-6**, `synthetic_qwen35_dense_ffn_matches_cpu` **2.62e-6**), server
`dense_qwen35_vulkan_engine_matches_the_cpu_engine_tokens` (greedy tokens equal CPU, arch `qwen35`) in
`tests/vulkan_qwen35.rs` (7 passed), and `device_select` accepting non-folded dense `qwen35` with f32 KV only.
Real-file dense `qwen35` evidence (`Qwen3.5-9B-Q4_K_M.gguf`, 5,680,522,464 bytes; its `ssm_alpha`/`ssm_beta` are
Q8_0, so `Q35Role::Half` was extended to accept Q8_0): `tests/moe_real.rs` (`qwen35_dense_real_matches_cpu`,
5-token prompt `[760, 6511, 314, 9338, 369]`): Vulkan vs CPU rel **2.713e-2** of row max, top-1 equal (`11751`),
4 greedy continuation tokens equal; calibrated 422 steps/run at ~23.65 ms/token (context 2048, f32 KV):
**9.08 / 9.20 / 9.33 s = 46.46 / 45.86 / 45.21 tok/s**. Item 8 is closed with this real-file engine run. The
`qwen35moe` real file `Qwen3.6-35B-A3B-UD-IQ2_M.gguf` is fetched but still blocked by unsupported IQ2_XXS/IQ3_XXS
expert kinds (needs kernels; resident size fits the card).

## Gate and open questions

- Gate for closing item 3 in this checkout: `scripts/ci.sh` green; new synthetic tests for V0-V4 (bit-exact where the
  CPU kernels are exact, documented tolerance where the quantised format only matches to its CPU dot-product
  order); CLI/server dispatch; no regression in existing Bonsai/Qwen4/NemoChonk tests. Real-file speed/reply parity
  is **open/unmeasured** because the file is absent, and must be marked so in the queue.
- Open decisions to settle when V1/V2 start: whether the new engine is a sibling of `VkBonsai` (`Qwen35Vk`) or a
  generalised `VkBonsai` (non-folded + MoE); whether the first path is all-resident (synthetic and an 11.5 GB file
  might fit the 13.5 GB cap) or uses the Qwen4 expert slot store from the start; and whether the prompt path keeps
  exact k-quant decode kernels or adds cooperative GEMMs (measure with a ~10 s synthetic/real workload, 3x, per the
  working rules).


## IQ2_XXS/IQ3_XXS K-quant kernels and real-file run (2026-12-29)

`Qwen3.6-35B-A3B-UD-IQ2_M.gguf` (11,522,702,304 bytes, 40 layers, no `nextn` tensors) stores its routed expert
gate/up stacks as IQ2_XXS (type 16) and most down stacks as IQ3_XXS (type 18), with Q4_K/Q5_K/Q6_K/IQ4_XS/F32
elsewhere and F32 `ssm_alpha`/`ssm_beta`. Added both kinds to the GLSL K-quant kernels (`kquant_matvec.glsl` and
`kquant_matvec_t.glsl`, item functions ported from the existing `strata-gpu` WGSL and `strata_gguf::vecdot` scalar
semantics: 0.125 factor for IQ2_XXS, 0.25 for IQ3_XXS, exact integer block sums). The single `kvt` table binding now
holds 16 IQ4_NL values, 256 IQ2_XXS grid entries (two words), 256 IQ3_XXS grid entries and 128 sign masks, built by
`weights::kquant_tables_words` and uploaded by `Pipes::load` (and Qwen4's table buffer, widened for consistency; Qwen4's
`prep_rows` policy is unchanged). `Q35Role::Matrix` accepts the two kinds; `Q35Role::Half` now accepts F32 as well as
F16/BF16/Q8_0 (the real pack has F32 SSM gates). `prep_rows_impl` enables kinds 5/6 only for the Qwen35 loader.

Evidence:
- `cargo test -p strata-vulkan --test kquant_matvec --test kquant_matvec_t`: passed; both tests now cover kinds 5
  (IQ2_XXS) and 6 (IQ3_XXS) on 3x256 and 10x1536 shapes against `strata_gguf::vecdot` and multi-vs-single bit
  equality.
- `cargo test -p strata-vulkan --lib synthetic_qwen35_whole_model_iq2xxs_iq3xxs_matches_cpu`: passed, whole-model
  decode vs CPU worst rel **1.694e-6** (mix Q6_K, experts IQ2_XXS/IQ3_XXS, shared IQ2_XXS/IQ3_XXS); qwen35 lib
  **21 passed**, weights policy **3 passed**, clippy clean.
- Real `qwen35-35b/Qwen3.6-35B-A3B-UD-IQ2_M.gguf` engine run (`STRATA_REAL_QWEN35=... STRATA_REAL_CTX=256
  STRATA_REAL_TOKENS=760,6511,314,9338 cargo test --release -p strata-vulkan --test moe_real
  qwen35moe_real_matches_cpu -- --ignored --nocapture`): 40 layers loaded resident, prefill 4 tokens **rel
  4.975e-2**, top-1 `369` equal, **4 greedy continuation tokens equal**. No nextn tensors are present, so the
  conditional V5 MTP slice does not apply to this file.
- Real-file speed is **unmeasured**: the resident 11.5 GB model leaves almost no VRAM headroom on the 16 GB card
  alongside the desktop; a speed/prefill workload was launched and drove the card into an unrecoverable OOM, so it
  was abandoned and no qwen35moe real speed number is claimed. Item 3 is closed on the synthetic + real-file parity
  gate with that speed caveat, resident experts, host chunk chain and K-quant cooperative GEMM still listed as open
  engineering limits.
- Full `scripts/ci.sh` green on `8fad7597`: **699 s, 2,908 default passed (2 slow, 207 skipped), 1,117 device passed
  (8 skipped), 760/780 requirements**.
