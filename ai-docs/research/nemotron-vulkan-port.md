# `nemotron_h_moe` on the native Vulkan engine (queue item 13)

Status: **done on synthetic files 2026-12-29; real-file run blocked.** CPU engine `strata-engine/src/nemotron_h.rs` + `mamba2.rs`
(S17-R011) is the oracle; the HIP reference is `strata-hip/src/nemotron.rs` + `mamba2.rs` (fast mode only, layer split).
The fetched real file `nemotron-3-nano/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf` (24.57 GB) mixes Q4_K/Q8_0/Q5_0/**Q5_1**/F32
and exceeds the 16 GB card; Q5_1 has no Vulkan matrix kernel and the whole-model engine is resident only, so no
real-file parity or speed number is claimed.

## Graph and implementation (`strata-vulkan/src/nemotron.rs`, `NemotronVk`)

One token at a time through the shared `Pipes`/`ActScratch`:

- Pre-norm and residual around one block per layer:
  - **Mamba2** (`shaders/rust/src/nemotron.rs`): `mamba2_conv` (depthwise causal conv + bias + SiLU, sliding window
    state), `mamba2_scan` (per-head scalar decay, `[d_inner][d_state]` selective state update, `silu(z) * (y + x D)`),
    `group_rms_norm` (weighted per-group RMS, unlike the shared single-gain `rmsnorm`), then the `ssm_out` projection.
  - **Attention**: q/k/v projections, optional interleaved RoPE via `rope::rope_norm` with `rope_pair_cos_sin` tables
    from the file's `RopeScaling` (when `hp.rope`), otherwise raw projections, shared `gptoss::attention_sink_window`
    with `-inf` sink, scale = `attention.scale` or `1/sqrt(head_dim)`, no window, then `o` projection.
  - **Dense**: squared-ReLU FFN (`up`, `gemma4`-style in-place `nemotron::relu_sq`, `down`).
  - **MoE**: sigmoid router with selection bias via `nemotron::route_sigmoid` (one thread, lower-index ties, weights
    from unbiased probabilities, optional normalisation with `6.1035e-5` floor and scale), optional latent
    down/up projections around the experts, squared-ReLU up/down experts without a gate, slot-order `moe_combine`,
    then the shared squared-ReLU expert added to the routed branch and residual.
- Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 repack, Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL; Q5_1 and other kinds refused.
- Slots use the CPU `Slot::encode_nemotron_h`/`into_nemotron_h` kind; `state`/`install_state` read/upload Mamba2
  convolution + recurrent state and attention f32 KV caches, keeping empty attention caches for dense/MoE layers as the
  CPU state does. `kv_bytes` counts attention KV cells plus the fixed Mamba2 states.
- Server: `VulkanModel::Nemotron` for `Arch::NemotronHMoe` (f32 KV only, lazy load, slots/resave, repeat sessions,
  lookup snapshots, typed context overflow); `device_select` accepts `nemotron_h_moe` with f32 KV only.

## Evidence (synthetic, 2026-12-29)

- `cargo test -p strata-vulkan --lib nemotron`: **5 passed**.
  - F32 decode 4 tokens worst rel **4.42e-7**, prefill 3 tokens **3.26e-7**, greedy equal.
  - `tiny_nemotron_h_q8` (Q8_0 routed experts) worst rel **1.44e-7**.
  - Interleaved RoPE (`rope.scaling.finetuned = true`) decode worst rel **4.78e-7**.
  - 70-token prefill (Mamba2 + attention + MoE) vs CPU, slot decode/restore/resave identity, next-token
    continuation <2e-4, bad-token/context/empty-prefill refusals.
- `cargo test -p strata-server --features vulkan --test vulkan_nemotron --test device_select`: **6 passed** server
  tests (CPU greedy parity with 6 device layers, context-full, lazy load, slot save/restore/resave identity, repeat
  reuse, lookup drafts) and **38 passed** `device_select` tests
  (`vulkan_nemotron_accepts_f32_and_refuses_other_kv_or_qwen4_options`).
- Clippy clean for `strata-vulkan` and `strata-server --features vulkan` (CI test-lint allowances).
- Full `scripts/ci.sh` green on `68d90e51`: **558 s, 2,885 default tests passed (203 skipped), 1,096 device
  tests passed (8 skipped), 760/780 requirements**; this run also closed item 12's earlier flaky `offload_auto` test.

## Open

- Real-file run: `Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf` needs Q5_1 matrix support and an expert store/offload
  (24.57 GB whole-resident exceeds the 16 GB card); no real parity, reply or ~10 s x3 speed number was run.
- Sequential one-token loop (no batched chunk prefill), one host route-id readback per MoE layer, resident experts,
  f32 KV only, no device mark.
