# `granitehybrid` on the native Vulkan engine (queue item 15)

Status: **done synthetic + real-file gate 2026-12-29.** CPU engine `strata-engine/src/granitehybrid.rs` (S17-R011) is
the oracle; the HIP reference is `strata-hip/src/granite.rs` + `mamba2.rs`. Real file
`granite-4-tiny/granite-4.0-h-tiny-Q4_K_M.gguf` (4.25 GB, Q4_K/Q5_K/Q6_K/F32) fits the card and was tested.

## Graph and implementation (`strata-vulkan/src/granite.rs`, `GraniteVk`)

One token at a time through the shared `Pipes`/`ActScratch`, reusing existing kernels (no new shader file needed):

- Pre-norm around a Mamba2 or GQA attention mixer; mixer output scaled by `residual_scale` when nonzero
  (`gemma4::scale`), added to the residual; pre-norm; dense SwiGLU or softmax-routed SwiGLU MoE FFN; FFN output
  scaled by `residual_scale` and added to the residual.
- **Mamba2** layers reuse `nemotron::{mamba2_conv, mamba2_scan, group_rms_norm}` with per-layer conv/state buffers.
- **Attention** layers: q/k/v projections, optional interleaved RoPE over the first `n_rot` values via
  `rope::rope_norm` with `rope_pair_cos_sin` tables from the file's `RopeScaling` (when `hp.rope`), otherwise raw
  projections; shared `gptoss::attention_sink_window` with `-inf` sink, scale = `attention.scale` or `1/sqrt(head_dim)`,
  no window; `o` projection.
- **MoE**: `ffn_gate_inp` router, one-thread `lfm2::route_lfm2` in softmax mode with a zero selection bias, weights
  renormalised (floor `6.1035e-5`), expert output scaled by `expert_weights_scale`, optional SwiGLU shared expert
  (`_shexp`) added; dense FFN is SwiGLU.
- Embedding uses CPU `GraniteHybrid::embed` (applies `embedding_scale`); device output norm/head with host
  `logit_scale` division.
- Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 repack, Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL.
- Slots use the CPU `Slot::encode_granitehybrid`/`into_granitehybrid` kind; `state`/`install_state` read/upload Mamba2
  conv/state and attention f32 KV caches.
- Server: `VulkanModel::Granite` for `Arch::Granitehybrid` (f32 KV only, lazy load, slots/resave, repeat sessions,
  lookup snapshots, typed context overflow); `device_select` accepts `granitehybrid` with f32 KV only.

## Evidence

- `cargo test -p strata-vulkan --lib granite`: **5 passed**.
  - F32 decode 4 tokens worst rel **4.62e-7**, prefill 3 tokens **3.70e-7**, greedy equal.
  - `tiny_granitehybrid_q8` (Q8_0 routed experts) worst rel **2.82e-7**.
  - Interleaved RoPE (`rope.scaling.finetuned = true`) worst rel **5.14e-7**.
  - 70-token prefill (Mamba2 + attention + MoE) vs CPU, slot decode/restore/resave identity, next-token continuation
    <2e-4, bad-token/context/empty-prefill refusals.
- `cargo test -p strata-server --features vulkan --test vulkan_granite --test device_select`: **6 passed** server
  tests (CPU greedy parity with 4 device layers, context-full, lazy load, slot save/restore/resave identity, repeat
  reuse, lookup drafts) and **40 passed** `device_select` tests. Clippy clean.
- Real file `granite-4-tiny/granite-4.0-h-tiny-Q4_K_M.gguf` (`STRATA_REAL_GRANITE`, `STRATA_REAL_CTX=4096`, f32 KV):
  prefill 5 tokens **rel 1.239e-1** of row max, top-1 equal, **4 greedy continuation tokens equal**; calibrated
  **39.62 ms/token** -> 252 steps/run, 3x **9.281 / 9.432 / 9.633 s = 36.83 / 37.43 / 38.23 ms/token
  (27.15 / 26.72 / 26.16 tok/s)**.

## Open

- Sequential one-token loop (no batched prefill), one host route-id readback per MoE layer, resident experts, f32 KV
  only, no device mark. Combined item 14 + 15 full `scripts/ci.sh` green on `ec210303`: **552 s, 2,897 default tests
  passed (205 skipped), 1,110 device tests passed (8 skipped), 760/780 requirements**.